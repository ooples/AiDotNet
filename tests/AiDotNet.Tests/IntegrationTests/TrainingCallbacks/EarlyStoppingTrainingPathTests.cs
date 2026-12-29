using AiDotNet.ActivationFunctions;
using AiDotNet.Data.Loaders;
using AiDotNet.Enums;
using AiDotNet.FitnessCalculators;
using AiDotNet.Interfaces;
using AiDotNet.KnowledgeDistillation.Privileged;
using AiDotNet.KnowledgeDistillation.Strategies;
using AiDotNet.KnowledgeDistillation.Teachers;
using AiDotNet.LossFunctions;
using AiDotNet.Models;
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

    private static NeuralNetworkArchitecture<float> Architecture(double? normMomentum = null) => new(
        inputType: InputType.OneDimensional,
        taskType: NeuralNetworkTaskType.Regression,
        inputSize: InDim,
        outputSize: 1,
        layers: new ILayer<float>?[]
        {
            new InputLayer<float>(InDim),
            new DenseLayer<float>(8, activationFunction: new ReLUActivation<float>()),
            normMomentum is { } momentum ? new BatchNormalizationLayer<float>(1e-5, momentum) : null,
            new DenseLayer<float>(1, activationFunction: new IdentityActivation<float>()),
        }.OfType<ILayer<float>>().ToList())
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

    // ---- The builder's loop for a network that trains with its own optimizer ----

    private static async Task<(int Epochs, int? Returned)> OwnOptimizerEpochs(
        bool norm, bool earlyStopping, double minDelta, int planned, double momentum = 0.9,
        AdamOptimizer<float, Tensor<float>, Tensor<float>>? optimizer = null, Func<bool>? onEpoch = null)
    {
        var (rows, targets) = LinearRows();
        var x = new Tensor<float>(new[] { Rows, InDim });
        var y = new Tensor<float>(new[] { Rows, 1 });
        for (int i = 0; i < Rows; i++)
        {
            for (int d = 0; d < InDim; d++) x[i, d] = rows[i][d];
            y[i, 0] = targets[i][0];
        }

        var layers = new List<ILayer<float>>
        {
            new InputLayer<float>(InDim),
            new DenseLayer<float>(8, activationFunction: new IdentityActivation<float>()),
        };
        if (norm) layers.Add(new BatchNormalizationLayer<float>(1e-5, momentum));
        layers.Add(new DenseLayer<float>(1, activationFunction: new IdentityActivation<float>()));
        var architecture = new NeuralNetworkArchitecture<float>(
            inputType: InputType.OneDimensional, taskType: NeuralNetworkTaskType.Regression,
            inputSize: InDim, outputSize: 1, layers: layers) { RandomSeed = 7 };
        int epochs = 0;
        var result = await new AiModelBuilder<float, Tensor<float>, Tensor<float>>()
            .ConfigureModel(new FeedForwardNeuralNetwork<float>(architecture,
                optimizer: optimizer ?? Optimizer(earlyStopping, planned, minDelta), lossFunction: new MeanSquaredErrorLoss<float>()))
            .ConfigureDataLoader(DataLoaders.FromTensors(x, y))
            .ConfigureTrainingCallback(_ => { epochs++; return onEpoch?.Invoke() ?? true; })
            .BuildAsync();
        return (epochs, result.ReturnedEpoch);
    }

    /// <summary>A run that fails gives the optimizer its usual patience back for the next one.</summary>
    [Fact(Timeout = 120000)]
    public async Task OwnOptimizer_AfterAFailedRun_HasItsUsualPatience()
    {
        await Task.Yield();
        var optimizer = Optimizer(true, 40, 1e6);
        int during = 0;
        await Assert.ThrowsAnyAsync<Exception>(() => OwnOptimizerEpochs(norm: true, earlyStopping: true, minDelta: 1e6, planned: 40,
            optimizer: optimizer, onEpoch: () => { during = optimizer.PatienceStartsAt; throw new InvalidOperationException("stop here"); }));
        Assert.Equal(11, during);
        Assert.Equal(0, optimizer.PatienceStartsAt);
    }

    /// <summary>Without batch normalization the patience counts from the first epoch.</summary>
    [Fact(Timeout = 120000)]
    public async Task OwnOptimizer_WithoutBatchNorm_StopsAtAPlateau_ButNotWhenOff()
    {
        await Task.Yield();
        Assert.Equal(StoppedAt, (await OwnOptimizerEpochs(norm: false, earlyStopping: true, minDelta: 1e6, planned: 40)).Epochs);
        Assert.Equal(40, (await OwnOptimizerEpochs(norm: false, earlyStopping: false, minDelta: 1e6, planned: 40)).Epochs);
    }

    /// <summary>
    /// With batch normalization it counts from the epoch in which less than 1% of the running statistics' start is left. The
    /// best epoch is still chosen among all, so a run shorter than that returns its best epoch as before.
    /// </summary>
    [Fact(Timeout = 120000)]
    public async Task OwnOptimizer_WithBatchNorm_WaitsForItsStatistics()
    {
        await Task.Yield();
        // 33 of the 48 rows train, in batches of 8. The last batch is a single row, which has no variance and leaves the
        // statistics as they are, so four steps an epoch count. A keep of 0.9 settles in 44 steps, 0.5 in 7.
        Assert.Equal(11 + StoppedAt, (await OwnOptimizerEpochs(norm: true, earlyStopping: true, minDelta: 1e6, planned: 40)).Epochs);
        Assert.Equal(2 + StoppedAt, (await OwnOptimizerEpochs(norm: true, earlyStopping: true, minDelta: 1e6, planned: 40, momentum: 0.5)).Epochs);
        var brief = await OwnOptimizerEpochs(norm: true, earlyStopping: true, minDelta: 0.0, planned: 3);
        Assert.Equal(3, brief.Epochs);
        Assert.InRange(brief.Returned ?? 0, 1, 3);
    }

    // ---- Streaming ----

    // The whole set is one batch, so every epoch is one full-gradient step and its loss falls smoothly.
    private static async Task<int> StreamingEpochs(
        bool earlyStopping, double minDelta, bool validation, int validateEvery = 1, double? normMomentum = null, int planned = Planned,
        int microBatches = 1)
    {
        var (x, y) = LinearRows();
        StreamingDataLoader<float, Tensor<float>, Tensor<float>> Loader() => new(
            sampleCount: Rows,
            sampleReader: (i, _) => Task.FromResult((x[i], y[i])),
            batchSize: Rows / microBatches,
            prefetchCount: 1,
            numWorkers: 1);
        var optimizer = Optimizer(earlyStopping, planned, minDelta, batchSize: Rows);
        int epochs = 0;
        await new AiModelBuilder<float, Tensor<float>, Tensor<float>>()
            .ConfigureModel(new FeedForwardNeuralNetwork<float>(
                Architecture(normMomentum), optimizer: optimizer, lossFunction: new MeanSquaredErrorLoss<float>()))
            .ConfigureOptimizer(optimizer)
            .ConfigureDataLoader(Loader(), new StreamingTrainingOptions<float, Tensor<float>, Tensor<float>>
            {
                Seed = 7,
                ValidationLoader = validation ? Loader() : null,
                ValidateEveryNSteps = validation ? validateEvery : 0,
                GradientAccumulationSteps = microBatches,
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

    /// <summary>With batch normalization the patience counts from the epoch in which its statistics have settled.</summary>
    [Fact(Timeout = 120000)]
    public async Task Streaming_WithBatchNorm_WaitsForItsStatistics()
    {
        await Task.Yield();
        // One step an epoch, and a keep of 0.5 settles in 7 steps.
        Assert.Equal(7 + StoppedAt, await StreamingEpochs(earlyStopping: true, minDelta: 1e6, validation: false, normMomentum: 0.5, planned: 40));
    }

    /// <summary>Accumulated micro-batches make one update, but each of them moves the statistics.</summary>
    [Fact(Timeout = 120000)]
    public async Task Streaming_WithBatchNormAndAccumulation_CountsEveryMicroBatch()
    {
        await Task.Yield();
        // Six forwards an epoch, so the 7 steps are over in the second one.
        Assert.Equal(2 + StoppedAt, await StreamingEpochs(
            earlyStopping: true, minDelta: 1e6, validation: false, normMomentum: 0.5, planned: 40, microBatches: 6));
    }

    /// <summary>Every epoch is validated and judged, however rarely validation also runs between steps.</summary>
    [Theory(Timeout = 120000)]
    [InlineData(0)]
    [InlineData(1000)]
    public async Task Streaming_JudgesEveryEpoch_WhateverTheValidationInterval(int validateEvery)
    {
        await Task.Yield();
        Assert.Equal(StoppedAt, await StreamingEpochs(earlyStopping: true, minDelta: 1e6, validation: true, validateEvery));
        Assert.Equal(Planned, await StreamingEpochs(earlyStopping: true, minDelta: 0.0, validation: true, validateEvery));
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

    private sealed class PredictionCountingNetwork : NeuralNetwork<float>
    {
        public PredictionCountingNetwork() : base(TwoOutputs())
        {
        }

        public int Predictions { get; private set; }

        public override Tensor<float> Predict(Tensor<float> input)
        {
            Predictions++;
            return base.Predict(input);
        }
    }

    // This optimizer takes no gradients, so the loop computes and applies them itself. The gradient step already has the
    // loss, and reading it must not cost another forward pass.
    [Fact(Timeout = 120000)]
    public async Task Distillation_ReadsTheLossFromTheGradientStep()
    {
        await Task.Yield();
        var student = new PredictionCountingNetwork();
        var losses = new List<float>();
        var predictions = new List<int>();
        await new AiModelBuilder<float, Tensor<float>, Tensor<float>>()
            .ConfigureModel(student)
            .ConfigureOptimizer(new NormalOptimizer<float, Tensor<float>, Tensor<float>>(
                null, new GeneticAlgorithmOptimizerOptions<float, Tensor<float>, Tensor<float>>
                {
                    MaxIterations = Planned,
                    InitialLearningRate = 0.05,
                }))
            .ConfigureKnowledgeDistillation(new KnowledgeDistillationOptions<float, Tensor<float>, Tensor<float>>
            {
                TeacherForward = TeacherLogits,
                Alpha = 0.0,
                BatchSize = Rows,
                UseEarlyStopping = false,
                OnEpochComplete = (_, loss) =>
                {
                    losses.Add(loss);
                    predictions.Add(student.Predictions);
                },
            })
            .BuildAsync(WithColumns(LinearRows().X, InDim), new Tensor<float>(new[] { Rows, 2 }));

        Assert.Equal(Planned, losses.Count);
        Assert.True(losses[Planned - 1] < losses[0], $"Loss went from {losses[0]} to {losses[Planned - 1]}.");
        Assert.Equal(predictions[0], predictions[Planned - 1]);
    }

    // Fitted once per batch, and an epoch is one batch, so it counts the epochs.
    private sealed class CountingProbe : IImitationGapProbe<float>
    {
        public int Fits { get; private set; }

        public int Estimates { get; private set; }

        public float Fit(Tensor<float> studentFeatures, Tensor<float> teacherLogits)
        {
            Fits++;
            return 0f;
        }

        public Tensor<float> EstimateGap(Tensor<float> studentFeatures, Tensor<float> teacherLogits)
        {
            Estimates++;
            return new Tensor<float>(new[] { teacherLogits.Shape[0] });
        }
    }

    private static async Task<CountingProbe> PrivilegedRun(bool earlyStopping, bool validation)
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
                ValidationInputs = validation ? new[] { WithColumns(x, InDim + 1) } : null,
                ValidationLabels = validation ? new[] { targets } : null,
            })
            .ConfigureDistillationStrategy(new AdvisorDistillationStrategy<float>(probe: probe))
            .BuildAsync(WithColumns(x, InDim + 1), targets);
        return probe;
    }

    [Theory(Timeout = 120000)]
    [InlineData(false)]
    [InlineData(true)]
    public async Task PrivilegedDistillation_StopsAtAPlateau_ButNotWhenOff(bool validation)
    {
        await Task.Yield();
        var stopped = await PrivilegedRun(earlyStopping: true, validation);
        Assert.Equal(1 + DistillationPatience, stopped.Fits);
        // Each loss reads the gap once: one per training epoch, and one more when it also scores the held-out rows.
        Assert.Equal((validation ? 2 : 1) * stopped.Fits, stopped.Estimates);
        Assert.Equal(Planned, (await PrivilegedRun(earlyStopping: false, validation)).Fits);
    }

    // A held-out point in the middle of the training inputs, where the teacher wants the opposite of what it teaches
    // everywhere else: the training loss falls every epoch while the validation loss rises.
    private const float HeldOutMark = 0.125f;

    private static Tensor<float> HeldOutPoint()
    {
        var point = new Tensor<float>(new[] { InDim });
        point[0] = HeldOutMark;
        return point;
    }

    private static Tensor<float> ContradictoryTeacher(Tensor<float> input)
    {
        var logits = TeacherLogits(input);
        for (int i = 0; i < logits.Shape[0]; i++)
        {
            if (input[i, 0] != HeldOutMark) continue;
            logits[i, 0] = -2f;
            logits[i, 1] = 2f;
        }

        return logits;
    }

    private static KnowledgeDistillationOptions<float, Tensor<float>, Tensor<float>> ValidatedDistillation(
        bool validate, Action onEpoch) => new()
        {
            TeacherForward = ContradictoryTeacher,
            Alpha = 0.0,
            BatchSize = Rows,
            EarlyStoppingPatience = DistillationPatience,
            EarlyStoppingMinDelta = 0.0,
            ValidateAfterEpoch = validate,
            ValidationInputs = new[] { HeldOutPoint(), HeldOutPoint() },
            ValidationLabels = new[] { new Tensor<float>(new[] { 2 }), new Tensor<float>(new[] { 2 }) },
            OnEpochComplete = (_, _) => onEpoch(),
        };

    private static IAiModelBuilder<float, Tensor<float>, Tensor<float>> DistillationBuilder(
        KnowledgeDistillationOptions<float, Tensor<float>, Tensor<float>> kd)
        => new AiModelBuilder<float, Tensor<float>, Tensor<float>>()
            .ConfigureModel(new NeuralNetwork<float>(TwoOutputs()))
            .ConfigureOptimizer(Optimizer(earlyStopping: true, batchSize: Rows))
            .ConfigureKnowledgeDistillation(kd);

    [Fact(Timeout = 120000)]
    public async Task Distillation_JudgesTheValidationLossWhenItIsGiven()
    {
        await Task.Yield();
        var features = WithColumns(LinearRows().X, InDim);
        var labels = new Tensor<float>(new[] { Rows, 2 });

        int validated = 0;
        var validationLosses = new List<float>();
        await DistillationBuilder(ValidatedDistillation(validate: true, () => validated++))
            .ConfigureTrainingCallback(progress =>
            {
                Assert.NotNull(progress.Metrics);
                validationLosses.Add(progress.Metrics["validation_loss"]);
                return true;
            })
            .BuildAsync(features, labels);
        Assert.Equal(1 + DistillationPatience, validated);
        Assert.Equal(validated, validationLosses.Count);
        Assert.True(validationLosses[^1] > validationLosses[0]);

        // The same run judged on its training loss keeps going.
        int unvalidated = 0;
        await DistillationBuilder(ValidatedDistillation(validate: false, () => unvalidated++)).BuildAsync(features, labels);
        Assert.Equal(Planned, unvalidated);
    }

    private sealed class ImprovingCalculator()
        : FitnessCalculatorBase<float, Tensor<float>, Tensor<float>>(isHigherScoreBetter: true)
    {
        public int Calls { get; private set; }

        protected override float GetFitnessScore(DataSetStats<float, Tensor<float>, Tensor<float>> dataSet)
        {
            Assert.Equal(new[] { 2, 2 }, dataSet.Actual.Shape.ToArray());
            Assert.Equal(new[] { 2, 2 }, dataSet.Predicted.Shape.ToArray());
            return ++Calls;
        }
    }

    /// <summary>The validation loss of this run rises from the first epoch on, but the calculator says it gets better.</summary>
    [Fact(Timeout = 120000)]
    public async Task Distillation_ComparesItsEpochsByTheChosenCalculator()
    {
        await Task.Yield();
        var calculator = new ImprovingCalculator();
        int trained = 0;
        var scores = new List<float>();
        var result = await DistillationBuilder(ValidatedDistillation(validate: true, () => trained++))
            .ConfigureFitnessCalculator(calculator)
            .ConfigureTrainingCallback(progress => { scores.Add(progress.Metrics["score"]); return true; })
            .BuildAsync(WithColumns(LinearRows().X, InDim), new Tensor<float>(new[] { Rows, 2 }));

        Assert.Equal(Planned, trained);
        Assert.Equal(Planned, calculator.Calls);
        Assert.Equal(Planned, result.ReturnedEpoch);
        Assert.Equal(Planned, scores.Count);
        Assert.True(scores[^1] > scores[0]);
    }

    [Fact(Timeout = 120000)]
    public async Task Distillation_RejectsValidationDataItCannotUse()
    {
        await Task.Yield();
        var features = WithColumns(LinearRows().X, InDim);
        var labels = new Tensor<float>(new[] { Rows, 2 });

        var unlabelled = ValidatedDistillation(validate: true, () => { });
        unlabelled.ValidationLabels = null;
        await Assert.ThrowsAnyAsync<ArgumentException>(() => DistillationBuilder(unlabelled).BuildAsync(features, labels));

        var mismatched = ValidatedDistillation(validate: true, () => { });
        mismatched.ValidationLabels = new[] { new Tensor<float>(new[] { 2 }) };
        await Assert.ThrowsAnyAsync<ArgumentException>(() => DistillationBuilder(mismatched).BuildAsync(features, labels));

        var (x, _) = LinearRows();
        await Assert.ThrowsAsync<NotSupportedException>(() =>
            DistillationBuilder(ValidatedDistillation(validate: true, () => { }))
                .ConfigureDataLoader(new StreamingDataLoader<float, Tensor<float>, Tensor<float>>(
                    sampleCount: Rows,
                    sampleReader: (i, _) => Task.FromResult((x[i], new Tensor<float>(new[] { 2 }))),
                    batchSize: Rows,
                    prefetchCount: 1,
                    numWorkers: 1))
                .BuildAsync());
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

        // Four equal groups: the first two train, the others validate and test.
        var groups = new AiDotNet.Models.Inputs.TrainingRowData<float, Tensor<float>, Tensor<float>>
        {
            QueryGroups = Enumerable.Range(0, Rows).Select(row => row * 4 / Rows).ToArray(),
        };
        await builder
            .ConfigureModel(network)
            .ConfigureOptimizer(Optimizer(earlyStopping))
            .ConfigureDataLoader(new InMemoryDataLoader<float, Tensor<float>, Tensor<float>>(x, y, groups))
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
