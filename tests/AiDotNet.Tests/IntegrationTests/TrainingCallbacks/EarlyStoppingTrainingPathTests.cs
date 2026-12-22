using AiDotNet.ActivationFunctions;
using AiDotNet.Data.Loaders;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.KnowledgeDistillation.Privileged;
using AiDotNet.KnowledgeDistillation.Strategies;
using AiDotNet.KnowledgeDistillation.Teachers;
using AiDotNet.LossFunctions;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.NeuralRadianceFields.Data;
using AiDotNet.NeuralRadianceFields.Interfaces;
using AiDotNet.NeuralRadianceFields.Models;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Training;
using AiDotNet.Training.Configuration;
using Xunit;

namespace AiDotNet.Tests.IntegrationTests.TrainingCallbacks;

/// <summary>
/// Early stopping on the training loops that run outside the optimizer: streaming, distillation, grouped, image-space
/// and the recipe trainer. Each must stop at a plateau, keep going while the loss falls, and never stop when the option is off.
/// </summary>
public class EarlyStoppingTrainingPathTests
{
    private const int InDim = 4;
    private const int Rows = 48;
    private const int Planned = 12;
    private const int Patience = 3;

    // The first epoch sets the reference and the next three use up the patience.
    private const int StoppedAt = 1 + Patience;

    private static double Plateau(int epoch) => 1.0;

    private static double Falling(int epoch) => 10.0 - 0.5 * epoch;

    private static AdamOptimizer<float, Tensor<float>, Tensor<float>> Optimizer(
        bool earlyStopping, int maxIterations = Planned, double minDelta = 0.0, int batchSize = 8)
        => new(null, new AdamOptimizerOptions<float, Tensor<float>, Tensor<float>>
        {
            InitialLearningRate = 0.01,
            MaxIterations = maxIterations,
            BatchSize = batchSize,
            UseAdaptiveLearningRate = false,
            UseEarlyStopping = earlyStopping,
            EarlyStoppingPatience = Patience,
            EarlyStoppingMinDelta = minDelta,
            Tolerance = 0.0,
            Seed = 7,
        });

    private static NeuralNetworkArchitecture<float> Architecture() => new(
        inputType: InputType.OneDimensional,
        taskType: NeuralNetworkTaskType.Regression,
        inputSize: InDim,
        outputSize: 1,
        layers: new List<ILayer<float>>
        {
            new InputLayer<float>(InDim),
            new DenseLayer<float>(8, activationFunction: new ReLUActivation<float>()),
            new DenseLayer<float>(1, activationFunction: new IdentityActivation<float>()),
        })
    {
        RandomSeed = 7,
    };

    private static (Tensor<float>[] X, Tensor<float>[] Y) LinearRows()
    {
        var rng = AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(1234);
        var x = new Tensor<float>[Rows];
        var y = new Tensor<float>[Rows];
        for (int i = 0; i < Rows; i++)
        {
            var row = new float[InDim];
            for (int d = 0; d < InDim; d++) row[d] = (float)(rng.NextDouble() * 2 - 1);
            x[i] = new Tensor<float>(new[] { InDim }, new Vector<float>(row));
            y[i] = new Tensor<float>(new[] { 1 },
                new Vector<float>(new[] { 0.5f * row[0] - 0.3f * row[1] + 0.2f * row[2] - 0.1f * row[3] + 1f }));
        }

        return (x, y);
    }

    // ---- Streaming ----

    // The whole set is one batch, so every epoch is one full-gradient step and its loss falls smoothly.
    private static async Task<int> StreamingEpochs(bool earlyStopping, double minDelta, bool validation)
    {
        var (x, y) = LinearRows();
        StreamingDataLoader<float, Tensor<float>, Tensor<float>> Loader() => new(
            sampleCount: Rows,
            sampleReader: (i, _) => Task.FromResult((x[i], y[i])),
            batchSize: Rows,
            prefetchCount: 1,
            numWorkers: 1);
        var optimizer = Optimizer(earlyStopping, minDelta: minDelta, batchSize: Rows);
        int epochs = 0;
        await new AiModelBuilder<float, Tensor<float>, Tensor<float>>()
            .ConfigureModel(new FeedForwardNeuralNetwork<float>(
                Architecture(), optimizer: optimizer, lossFunction: new MeanSquaredErrorLoss<float>()))
            .ConfigureOptimizer(optimizer)
            .ConfigureDataLoader(Loader(), new StreamingTrainingOptions<float, Tensor<float>, Tensor<float>>
            {
                Seed = 7,
                ValidationLoader = validation ? Loader() : null,
                ValidateEveryNSteps = validation ? 1 : 0,
            })
            .ConfigureTrainingCallback(_ => { epochs++; return true; })
            .BuildAsync();
        return epochs;
    }

    [Theory(Timeout = 120000)]
    [InlineData(false)]
    [InlineData(true)]
    public async Task Streaming_StopsAtAPlateau_ButNotWhileImproving_NorWhenOff(bool validation)
    {
        await Task.Yield();
        // No change can reach a threshold of 1e6, so every epoch after the first counts as a plateau.
        Assert.Equal(StoppedAt, await StreamingEpochs(earlyStopping: true, minDelta: 1e6, validation));
        Assert.Equal(Planned, await StreamingEpochs(earlyStopping: true, minDelta: 0.0, validation));
        Assert.Equal(Planned, await StreamingEpochs(earlyStopping: false, minDelta: 1e6, validation));
    }

    // ---- Knowledge distillation ----

    // Not the optimizer's patience, so the count shows whose settings the loop applied.
    private const int DistillationPatience = Patience + 2;

    private static NeuralNetworkArchitecture<float> TwoOutputs() => new(
        inputType: InputType.OneDimensional,
        taskType: NeuralNetworkTaskType.Regression,
        inputSize: InDim,
        outputSize: 2,
        layers: new List<ILayer<float>>
        {
            new InputLayer<float>(InDim),
            new DenseLayer<float>(8, activationFunction: new ReLUActivation<float>()),
            new DenseLayer<float>(2, activationFunction: new IdentityActivation<float>()),
        })
    {
        RandomSeed = 7,
    };

    private static Tensor<float> TeacherLogits(Tensor<float> input)
    {
        int rows = input.Rank > 1 ? input.Shape[0] : 1;
        var logits = new Tensor<float>(new[] { rows, 2 });
        for (int i = 0; i < rows; i++)
        {
            logits[i, 0] = 2f;
            logits[i, 1] = -2f;
        }

        return logits;
    }

    private static async Task<int> DistillationEpochs(
        bool streaming, bool earlyStopping, double minDelta, bool optimizerEarlyStopping = true)
    {
        int epochs = 0;
        var kd = new KnowledgeDistillationOptions<float, Tensor<float>, Tensor<float>>
        {
            TeacherForward = TeacherLogits,
            Alpha = 0.0,
            BatchSize = Rows,
            UseEarlyStopping = earlyStopping,
            EarlyStoppingPatience = DistillationPatience,
            EarlyStoppingMinDelta = minDelta,
            OnEpochComplete = (_, _) => epochs++,
        };
        var builder = new AiModelBuilder<float, Tensor<float>, Tensor<float>>()
            .ConfigureModel(new NeuralNetwork<float>(TwoOutputs()))
            .ConfigureOptimizer(Optimizer(optimizerEarlyStopping, batchSize: Rows))
            .ConfigureKnowledgeDistillation(kd);

        var (x, _) = LinearRows();
        if (streaming)
        {
            await builder
                .ConfigureDataLoader(new StreamingDataLoader<float, Tensor<float>, Tensor<float>>(
                    sampleCount: Rows,
                    sampleReader: (i, _) => Task.FromResult((x[i], new Tensor<float>(new[] { 2 }))),
                    batchSize: Rows,
                    prefetchCount: 1,
                    numWorkers: 1))
                .BuildAsync();
        }
        else
        {
            await builder.BuildAsync(WithColumns(x, InDim), new Tensor<float>(new[] { Rows, 2 }));
        }

        return epochs;
    }

    // The rows as one table; columns past the inputs stay zero.
    private static Tensor<float> WithColumns(Tensor<float>[] rows, int columns)
    {
        var table = new Tensor<float>(new[] { rows.Length, columns });
        for (int i = 0; i < rows.Length; i++)
        {
            for (int d = 0; d < InDim; d++) table[i, d] = rows[i][d];
        }

        return table;
    }

    [Theory(Timeout = 120000)]
    [InlineData(false)]
    [InlineData(true)]
    public async Task Distillation_AppliesItsOwnEarlyStoppingOptions(bool streaming)
    {
        await Task.Yield();
        Assert.Equal(1 + DistillationPatience, await DistillationEpochs(streaming, earlyStopping: true, minDelta: 1e6));
        Assert.Equal(Planned, await DistillationEpochs(streaming, earlyStopping: true, minDelta: 0.0));
        Assert.Equal(Planned, await DistillationEpochs(streaming, earlyStopping: false, minDelta: 1e6));
        // The optimizer's switch still turns stopping off.
        Assert.Equal(Planned, await DistillationEpochs(
            streaming, earlyStopping: true, minDelta: 1e6, optimizerEarlyStopping: false));
    }

    // Fitted once per batch, and an epoch is one batch, so it counts the epochs.
    private sealed class CountingProbe : IImitationGapProbe<float>
    {
        public int Fits { get; private set; }

        public float Fit(Tensor<float> studentFeatures, Tensor<float> teacherLogits)
        {
            Fits++;
            return 0f;
        }

        public Tensor<float> EstimateGap(Tensor<float> studentFeatures, Tensor<float> teacherLogits)
            => new(new[] { teacherLogits.Shape[0] });
    }

    private static async Task<int> PrivilegedEpochs(bool earlyStopping)
    {
        var probe = new CountingProbe();
        var (x, _) = LinearRows();
        var targets = new Tensor<float>(new[] { Rows, 2 });
        for (int i = 0; i < Rows; i++) targets[i, i % 2] = 1f;

        await new AiModelBuilder<float, Tensor<float>, Tensor<float>>()
            .ConfigureModel(new NeuralNetwork<float>(TwoOutputs()))
            .ConfigureOptimizer(Optimizer(earlyStopping: true, batchSize: Rows))
            .ConfigureKnowledgeDistillation(new KnowledgeDistillationOptions<float, Tensor<float>, Tensor<float>>
            {
                PrivilegedTeacher = new PrivilegedResidualTeacherModel<float>(
                    observableInputSize: InDim, privilegedInputSize: 1, outputDimension: 2, seed: 3),
                PrivilegedFeatureCount = 1,
                PrivilegedDistillation = new PrivilegedDistillationOptions
                {
                    TeacherEpochs = 0,
                    ProbeWarmupEpochs = 0,
                    ProbeStepsPerBatch = 1,
                    StudentEpochs = Planned,
                    BatchSize = Rows,
                    Seed = 5,
                },
                UseEarlyStopping = earlyStopping,
                EarlyStoppingPatience = DistillationPatience,
                EarlyStoppingMinDelta = 1e6,
            })
            .ConfigureDistillationStrategy(new AdvisorDistillationStrategy<float>(probe: probe))
            .BuildAsync(WithColumns(x, InDim + 1), targets);
        return probe.Fits;
    }

    [Fact(Timeout = 120000)]
    public async Task PrivilegedDistillation_StopsAtAPlateau_ButNotWhenOff()
    {
        await Task.Yield();
        Assert.Equal(1 + DistillationPatience, await PrivilegedEpochs(earlyStopping: true));
        Assert.Equal(Planned, await PrivilegedEpochs(earlyStopping: false));
    }

    // ---- Grouped ----

    private sealed class ScriptedNetwork : FeedForwardNeuralNetwork<float>
    {
        private readonly Func<int, double> _lossOfEpoch;

        public ScriptedNetwork(Func<int, double> lossOfEpoch)
            : base(Architecture(), lossFunction: new MeanSquaredErrorLoss<float>()) => _lossOfEpoch = lossOfEpoch;

        public int TrainCalls { get; private set; }

        public override void Train(Tensor<float> input, Tensor<float> expectedOutput) => TrainCalls++;

        // Two groups an epoch, one above and one below the epoch's mean: only the mean follows the script.
        public override float GetLastLoss()
            => (float)(_lossOfEpoch((TrainCalls - 1) / 2) + (TrainCalls % 2 == 0 ? 3.0 : -3.0));
    }

    private static async Task<int> GroupedEpochs(bool earlyStopping, Func<int, double> lossOfEpoch)
    {
        var (rowsX, rowsY) = LinearRows();
        var x = new Tensor<float>(new[] { Rows, InDim }, new Vector<float>(rowsX.SelectMany(r => r.ToArray()).ToArray()));
        var y = new Tensor<float>(new[] { Rows, 1 }, new Vector<float>(rowsY.SelectMany(r => r.ToArray()).ToArray()));
        var network = new ScriptedNetwork(lossOfEpoch);
        var builder = new AiModelBuilder<float, Tensor<float>, Tensor<float>>();
        builder.ConfigureTrainingGroups(new IReadOnlyList<int>[]
        {
            Enumerable.Range(0, 10).ToArray(), Enumerable.Range(10, 10).ToArray(),
        });
        await builder
            .ConfigureModel(network)
            .ConfigureOptimizer(Optimizer(earlyStopping))
            .ConfigureDataLoader(new InMemoryDataLoader<float, Tensor<float>, Tensor<float>>(x, y))
            .BuildAsync();
        Assert.Equal(0, network.TrainCalls % 2);
        return network.TrainCalls / 2;
    }

    [Fact(Timeout = 120000)]
    public async Task Grouped_StopsAtAPlateau_ButNotWhileImproving_NorWhenOff()
    {
        await Task.Yield();
        Assert.Equal(StoppedAt, await GroupedEpochs(earlyStopping: true, Plateau));
        Assert.Equal(Planned, await GroupedEpochs(earlyStopping: true, Falling));
        Assert.Equal(Planned, await GroupedEpochs(earlyStopping: false, Plateau));
    }

    // ---- Image space ----

    private sealed class ScriptedNeRF : NeRF<float>, IImageTrainable<float>
    {
        private readonly Func<int, double> _lossOfPass;

        public ScriptedNeRF(Func<int, double> lossOfPass)
            : base(options: new NeRFOptions
            {
                PositionEncodingLevels = 2,
                DirectionEncodingLevels = 2,
                HiddenDim = 8,
                NumLayers = 1,
                ColorHiddenDim = 4,
                ColorNumLayers = 1,
                UseHierarchicalSampling = false,
                RenderSamples = 2,
                RenderNearBound = 1.0,
                RenderFarBound = 3.0,
                LearningRate = 1e-3,
            }) => _lossOfPass = lossOfPass;

        public int Iterations { get; private set; }

        // Two iterations of 8 rays cover the 16 pixels once; the ray noise cancels only over that pass.
        float IImageTrainable<float>.TrainOnImageBatch(
            IDataLoader<ImageView<float>, PixelBatch<float>> loader,
            int raysPerBatch,
            OptimizationAlgorithmOptions<float, Tensor<float>, Tensor<float>>? optimizerOptions,
            ImageTrainingOptions? imageTrainingOptions)
        {
            Assert.Equal(8, raysPerBatch);
            int iteration = Iterations++;
            return (float)(_lossOfPass(iteration / 2) + (iteration % 2 == 0 ? 3.0 : -3.0));
        }
    }

    private static async Task<int> ImageIterations(bool earlyStopping, Func<int, double> lossOfPass)
    {
        var rotation = new Matrix<float>(3, 3);
        rotation[0, 0] = 1f;
        rotation[1, 1] = 1f;
        rotation[2, 2] = 1f;
        var view = new ImageView<float>(
            new Tensor<float>(new[] { 4, 4, 3 }), new Vector<float>(new float[3]), rotation, focalLength: 0f);
        var model = new ScriptedNeRF(lossOfPass);
        await new AiModelBuilder<float, Tensor<float>, Tensor<float>>()
            .ConfigureModel(model)
            .ConfigureDataLoader(ImageTrainingDataLoaders.FromViews(new[] { view }, seed: 42))
            .ConfigureOptimizer(Optimizer(earlyStopping, maxIterations: 2 * Planned))
            .BuildAsync();
        return model.Iterations;
    }

    [Fact(Timeout = 120000)]
    public async Task ImageSpace_StopsAtAPlateau_ButNotWhileImproving_NorWhenOff()
    {
        await Task.Yield();
        Assert.Equal(2 * StoppedAt, await ImageIterations(earlyStopping: true, Plateau));
        Assert.Equal(2 * Planned, await ImageIterations(earlyStopping: true, Falling));
        Assert.Equal(2 * Planned, await ImageIterations(earlyStopping: false, Plateau));
    }

    // ---- Recipe trainer ----

    private sealed class ScriptedTrainer : TrainerBase<double>
    {
        private readonly Func<int, double> _lossOfEpoch;

        public ScriptedTrainer(Func<int, double> lossOfEpoch)
            : base(new TrainingRecipeConfig
            {
                Model = new ModelConfig { Name = "ExponentialSmoothing" },
                Optimizer = new OptimizerConfig { Name = "Adam" },
                Trainer = new TrainerSettings { Epochs = Planned, EnableLogging = false },
            }) => _lossOfEpoch = lossOfEpoch;

        protected override double TrainEpoch(Matrix<double> features, Vector<double> labels, int epoch) => _lossOfEpoch(epoch);
    }

    private static int TrainerEpochs(bool earlyStopping, Func<int, double> lossOfEpoch)
    {
        var trainer = new ScriptedTrainer(lossOfEpoch);
        var options = trainer.Optimizer?.GetOptions();
        Assert.NotNull(options);
        options.UseEarlyStopping = earlyStopping;
        options.EarlyStoppingPatience = Patience;
        trainer.SetData(new Matrix<double>(4, 1), new Vector<double>(4));
        return trainer.Run().TotalEpochs;
    }

    [Fact(Timeout = 120000)]
    public async Task RecipeTrainer_StopsAtAPlateau_ButNotWhileImproving_NorWhenOff()
    {
        await Task.Yield();
        Assert.Equal(StoppedAt, TrainerEpochs(earlyStopping: true, Plateau));
        Assert.Equal(Planned, TrainerEpochs(earlyStopping: true, Falling));
        Assert.Equal(Planned, TrainerEpochs(earlyStopping: false, Plateau));
    }
}
