using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Threading.Tasks;
using AiDotNet;
using AiDotNet.ActivationFunctions;
using AiDotNet.Attributes;
using AiDotNet.Data.Loaders;
using AiDotNet.DistributedTraining;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.LearningRateSchedulers;
using AiDotNet.LossFunctions;
using AiDotNet.Models;
using AiDotNet.Models.Inputs;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;
using Adam = AiDotNet.Optimizers.AdamOptimizer<float, AiDotNet.Tensors.LinearAlgebra.Tensor<float>, AiDotNet.Tensors.LinearAlgebra.Tensor<float>>;
using AdamOptions = AiDotNet.Models.Options.AdamOptimizerOptions<float, AiDotNet.Tensors.LinearAlgebra.Tensor<float>, AiDotNet.Tensors.LinearAlgebra.Tensor<float>>;
using Builder = AiDotNet.AiModelBuilder<float, AiDotNet.Tensors.LinearAlgebra.Tensor<float>, AiDotNet.Tensors.LinearAlgebra.Tensor<float>>;
using Result = AiDotNet.Models.Results.AiModelResult<float, AiDotNet.Tensors.LinearAlgebra.Tensor<float>, AiDotNet.Tensors.LinearAlgebra.Tensor<float>>;

namespace AiDotNetTests.IntegrationTests.Training;

/// <summary>
/// A build returns the model of its best validation epoch and says which one that was, and trains for the epochs that
/// were set, else for the length the model's paper records, else for a general default that it reports. It used to return
/// the last epoch, however much worse, and to train for 100 epochs without a word.
/// </summary>
public sealed class ReturnedEpochTests
{
    private const int Inputs = 3;
    private const int Rows = 40;
    private const int TrainRows = 28; // the builder keeps 70% for training
    private const int BatchSize = 7;
    private const int Epochs = 6;
    private const int GoodEpochs = 3;

    private class PlainNetwork : FeedForwardNeuralNetwork<float>
    {
        public PlainNetwork(Adam own, bool batchNorm = false)
            : base(Architecture(batchNorm), optimizer: own, lossFunction: new MeanSquaredErrorLoss<float>())
        {
        }

        private static NeuralNetworkArchitecture<float> Architecture(bool batchNorm)
        {
            var layers = new List<ILayer<float>>
            {
                new InputLayer<float>(Inputs),
                new DenseLayer<float>(6, activationFunction: new TanhActivation<float>()),
            };
            if (batchNorm) layers.Add(new BatchNormalizationLayer<float>(6));
            layers.Add(new DenseLayer<float>(1, activationFunction: new IdentityActivation<float>()));
            return new NeuralNetworkArchitecture<float>(
                InputType.OneDimensional, NeuralNetworkTaskType.Regression, inputSize: Inputs, outputSize: 1, layers: layers);
        }
    }

    [PaperOptimizer(OptimizerKind.Adam, Epochs = 3, Source = "Test recipe: a run length in epochs.")]
    private sealed class PaperEpochsNetwork(Adam own) : PlainNetwork(own);

    [PaperOptimizer(OptimizerKind.Adam, Epochs = Epochs, Source = "Test recipe: long enough to diverge.")]
    private sealed class PaperDivergingNetwork(Adam own) : PlainNetwork(own);

    [PaperOptimizer(OptimizerKind.Adam, TrainingSteps = 6, Source = "Test recipe: a run length in steps.")]
    private sealed class PaperStepsNetwork(Adam own) : PlainNetwork(own);

    /// <summary>A copy keeps the choice of returned epoch, and a default length does not become one that was set.</summary>
    [Fact]
    public void CopiedOptions_KeepWhatWasSetAndOnlyThat()
    {
        var unset = new AdamOptions(new AdamOptions { RestoreBestModel = false });
        Assert.False(unset.RestoreBestModel);
        Assert.Null(unset.ConfiguredMaxIterations);
        Assert.Equal(100, unset.MaxIterations);
        Assert.Equal(7, new AdamOptions(new AdamOptions { MaxIterations = 7 }).ConfiguredMaxIterations);
    }

    /// <summary>Saving or cloning options does not turn a default length into one that was set; 100 can be set too.</summary>
    [Theory]
    [InlineData(null)]
    [InlineData(100)]
    [InlineData(7)]
    public void SavedAndClonedOptions_KeepWhetherTheLengthWasSet(int? length)
    {
        var options = new AdamOptions();
        if (length is int count) options.MaxIterations = count;

        string json = Newtonsoft.Json.JsonConvert.SerializeObject(options);
        Assert.Equal(length is not null, json.Contains("\"MaxIterations\""));
        var loaded = Newtonsoft.Json.JsonConvert.DeserializeObject<AdamOptions>("{\"MaxIterations\":" + (length ?? 0) + "}")
            ?? throw new InvalidOperationException("Nothing was loaded.");
        if (length is not null) Assert.Equal(length, loaded.ConfiguredMaxIterations);

        var clone = Assert.IsType<AdamOptions>(AiDotNet.Models.CloneEngine.CopyConfiguration(options));
        Assert.Equal(length, clone.ConfiguredMaxIterations);
        Assert.Equal(length ?? 100, clone.MaxIterations);
    }

    /// <summary>With the training loss as fitness, Adam returns the model as training left it: the last epoch.</summary>
    [Fact(Timeout = 120000)]
    public async Task TrainingLossAsFitness_ReportsTheLastEpoch()
    {
        await Task.Yield();
        var network = new PlainNetwork(Optimizer(Epochs, diverges: true));
        var options = new AdamOptions(Optimizer(Epochs, diverges: true).GetOptions() as AdamOptions
            ?? throw new InvalidOperationException("Adam has its own options.")) { UseTrainingLossAsFitness = true };
        var optimizer = new Adam(network, options);
        var (x, y) = Data();
        optimizer.Optimize(new OptimizationInputData<float, Tensor<float>, Tensor<float>>
        {
            XTrain = x, YTrain = y, XValidation = x, YValidation = y, XTest = x, YTest = y,
        });
        Assert.Equal(Epochs, optimizer.ReturnedEpoch);
    }

    [Fact]
    public void EveryOptimizersOptions_TellASetLengthFromADefault_AlsoWhenCopied()
    {
        var root = typeof(OptimizationAlgorithmOptions<,,>);
        var checkedTypes = 0;
        var copied = 0;
        foreach (var definition in root.Assembly.GetTypes())
        {
            if (!definition.IsClass || definition.IsAbstract || !definition.IsGenericTypeDefinition
                || definition.GetGenericArguments().Length != 3)
            {
                continue;
            }

            var ancestor = definition;
            while (ancestor is not null && !(ancestor.IsGenericType && ancestor.GetGenericTypeDefinition() == root))
                ancestor = ancestor.BaseType;
            if (ancestor is null) continue;

            var type = definition.MakeGenericType(typeof(float), typeof(Tensor<float>), typeof(Tensor<float>));
            if (type.GetConstructor(Type.EmptyTypes) is not { } create) continue;
            var options = Assert.IsAssignableFrom<OptimizationAlgorithmOptions<float, Tensor<float>, Tensor<float>>>(create.Invoke(null));
            int byDefault = options.MaxIterations;
            Assert.True(byDefault > 0, type.Name);
            Assert.True(options.ConfiguredMaxIterations is null, $"{type.Name} counts its default as set.");
            checkedTypes++;

            var copy = type.GetConstructor(new[] { type });
            if (copy is not null)
            {
                var unset = Assert.IsAssignableFrom<OptimizationAlgorithmOptions<float, Tensor<float>, Tensor<float>>>(
                    copy.Invoke(new object[] { options }));
                Assert.True(unset.ConfiguredMaxIterations is null, $"A copied {type.Name} counts its default as set.");
                Assert.Equal(byDefault, unset.MaxIterations);
            }

            // Setting the default value itself still counts as setting it.
            options.MaxIterations = byDefault;
            options.RestoreBestModel = false;
            Assert.Equal(byDefault, options.ConfiguredMaxIterations);
            if (copy is not null)
            {
                var set = Assert.IsAssignableFrom<OptimizationAlgorithmOptions<float, Tensor<float>, Tensor<float>>>(
                    copy.Invoke(new object[] { options }));
                Assert.Equal(byDefault, set.ConfiguredMaxIterations);
                Assert.False(set.RestoreBestModel, type.Name);
                copied++;
            }
        }

        Assert.True(checkedTypes > 30 && copied > 10, $"{checkedTypes} option types checked, {copied} copied.");
    }

    [Fact]
    public void AnOptimizersOwnDefaultLength_IsNotTakenForOneTheUserSet()
    {
        var sgd = new StochasticGradientDescentOptimizerOptions<float, Tensor<float>, Tensor<float>>();
        Assert.Equal(1000, sgd.MaxIterations);
        Assert.Null(sgd.ConfiguredMaxIterations);
        var annealing = new SimulatedAnnealingOptions<float, Tensor<float>, Tensor<float>>();
        Assert.Equal(10000, annealing.MaxIterations);
        Assert.Null(annealing.ConfiguredMaxIterations);
        sgd.MaxIterations = 5;
        Assert.Equal(5, sgd.ConfiguredMaxIterations);
    }

    /// <param name="epochs">Null leaves the epochs unset.</param>
    /// <param name="diverges">Whether the rate jumps after <see cref="GoodEpochs"/> epochs, which ruins the model.</param>
    private static Adam Optimizer(int? epochs, bool diverges = false, bool restoreBest = true)
    {
        var options = new AdamOptions
        {
            InitialLearningRate = 0.02,
            BatchSize = BatchSize,
            UseAdaptiveLearningRate = false,
            UseEarlyStopping = false,
            RestoreBestModel = restoreBest,
            LearningRateScheduler = diverges
                ? new LambdaLRScheduler(0.02, epoch => epoch < GoodEpochs ? 1.0 : 250.0)
                : null,
            SchedulerStepMode = SchedulerStepMode.StepPerEpoch,
        };
        if (epochs is int count) options.MaxIterations = count;
        return new Adam(null, options);
    }

    private static (Tensor<float> X, Tensor<float> Y) Data(int seed = 1)
    {
        var random = AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(seed);
        var x = new Tensor<float>(new[] { Rows, Inputs });
        var y = new Tensor<float>(new[] { Rows, 1 });
        for (int r = 0; r < Rows; r++)
        {
            for (int d = 0; d < Inputs; d++) x[r, d] = (float)(random.NextDouble() * 2 - 1);
            y[r, 0] = 0.5f * x[r, 0] - 0.3f * x[r, 1] + 0.1f;
        }

        return (x, y);
    }

    private static StreamingDataLoader<float, Tensor<float>, Tensor<float>> Stream(int seed)
    {
        var (x, y) = Data(seed);
        return new StreamingDataLoader<float, Tensor<float>, Tensor<float>>(Rows, (i, _) =>
        {
            var input = new Tensor<float>(new[] { Inputs });
            for (int d = 0; d < Inputs; d++) input[d] = x[i, d];
            var target = new Tensor<float>(new[] { 1 });
            target[0] = y[i, 0];
            return Task.FromResult((input, target));
        }, batchSize: 8);
    }

    private static Task<Result> Build(IAiModelBuilder<float, Tensor<float>, Tensor<float>> builder, bool streaming)
    {
        if (streaming)
        {
            return builder.ConfigureDataLoader(Stream(1), new StreamingTrainingOptions<float, Tensor<float>, Tensor<float>>
            {
                Seed = 5,
                ValidationLoader = Stream(2),
            }).BuildAsync();
        }

        var (x, y) = Data();
        return builder.ConfigureDataLoader(DataLoaders.FromTensors(x, y)).BuildAsync();
    }

    private static float[] Outputs(PlainNetwork network)
    {
        network.SetTrainingMode(false);
        float[] outputs = network.Predict(Data(3).X).ToArray();
        network.SetTrainingMode(true);
        return outputs;
    }

    [Theory(Timeout = 120000)]
    [InlineData(false, false)]
    [InlineData(false, true)]
    [InlineData(true, false)]
    [InlineData(true, true)]
    public async Task TheBestValidationEpochIsReturned_WithItsRunningStatistics(bool streaming, bool batchNorm)
    {
        var network = new PlainNetwork(Optimizer(Epochs, diverges: true), batchNorm);
        var outputs = new List<float[]>();

        var result = await Build(((Builder)new Builder().ConfigureModel(network))
            .ConfigureTrainingCallback(_ => { outputs.Add(Outputs(network)); return true; }), streaming);

        Assert.Equal(Epochs, outputs.Count);
        int returned = result.ReturnedEpoch ?? 0;
        Assert.InRange(returned, 1, GoodEpochs);
        Assert.Equal(outputs[returned - 1], Outputs(network));
        Assert.NotEqual(outputs[Epochs - 1], Outputs(network));
        Assert.Empty(result.TrainingNotices);
    }

    // Counts its calls and calls every epoch worse, or better, than the one before.
    private sealed class OrderedCalculator(bool improves, DataSetType split = DataSetType.Validation)
        : AiDotNet.FitnessCalculators.FitnessCalculatorBase<float, Tensor<float>, Tensor<float>>(isHigherScoreBetter: true, split)
    {
        public List<int> ScoredRows { get; } = new();

        protected override float GetFitnessScore(DataSetStats<float, Tensor<float>, Tensor<float>> dataSet)
        {
            Assert.Equal(dataSet.Actual.Shape[0], dataSet.Predicted.Shape[0]);
            ScoredRows.Add(dataSet.Actual.Shape[0]);
            return improves ? ScoredRows.Count : -ScoredRows.Count;
        }
    }

    /// <summary>
    /// Streaming training compared its epochs by the validation loss whatever calculator was configured. In the first
    /// case the learning rate jumps after the third epoch, so the loss alone would return an earlier one than the last.
    /// </summary>
    [Theory(Timeout = 120000)]
    [InlineData(true, true)]
    [InlineData(true, false)]
    [InlineData(false, true)]
    [InlineData(false, false)]
    public async Task StreamingTraining_ReturnsTheEpochTheCalculatorPrefers(bool improves, bool onOptimizer)
    {
        var calculator = new OrderedCalculator(improves);
        var optimizer = Optimizer(Epochs, diverges: improves);
        if (onOptimizer) optimizer = new Adam(null, new AdamOptions
        {
            InitialLearningRate = 0.02, BatchSize = BatchSize, UseAdaptiveLearningRate = false, UseEarlyStopping = false,
            MaxIterations = Epochs, FitnessCalculator = calculator,
        });
        var scores = new List<float>();
        IAiModelBuilder<float, Tensor<float>, Tensor<float>> builder = ((Builder)new Builder()
            .ConfigureModel(new PlainNetwork(optimizer)))
            .ConfigureTrainingCallback(progress => { scores.Add(progress.Metrics["score"]); return true; });
        if (!onOptimizer) builder = builder.ConfigureFitnessCalculator(calculator);

        var result = await Build(builder, streaming: true);

        Assert.Equal(improves ? Epochs : 1, result.ReturnedEpoch);
        // All validation rows together, once per epoch.
        Assert.Equal(System.Linq.Enumerable.Repeat(Rows, Epochs), calculator.ScoredRows);
        Assert.Equal(System.Linq.Enumerable.Range(1, Epochs).Select(epoch => (float)(improves ? epoch : -epoch)), scores);
        Assert.Empty(result.TrainingNotices);
    }

    /// <summary>A calculator for another split was given the validation rows, as if they were the ones it asked for.</summary>
    [Theory(Timeout = 120000)]
    [InlineData(DataSetType.Training)]
    [InlineData(DataSetType.Testing)]
    public async Task StreamingTraining_DoesNotScoreValidationRowsForACalculatorOfAnotherSplit(DataSetType split)
    {
        var calculator = new OrderedCalculator(improves: false, split);
        IAiModelBuilder<float, Tensor<float>, Tensor<float>> builder = new Builder().ConfigureModel(new PlainNetwork(Optimizer(Epochs)));

        var result = await Build(builder.ConfigureFitnessCalculator(calculator), streaming: true);

        Assert.Empty(calculator.ScoredRows);
        Assert.Contains(result.TrainingNotices, notice => notice.Contains("OrderedCalculator was not used")
            && notice.Contains(split.ToString().ToLowerInvariant()));
    }

    [Theory(Timeout = 120000)]
    [InlineData(false)]
    [InlineData(true)]
    public async Task RestoreBestModelOff_ReturnsTheLastEpoch(bool streaming)
    {
        var network = new PlainNetwork(Optimizer(Epochs, diverges: true, restoreBest: false));
        var outputs = new List<float[]>();

        var result = await Build(((Builder)new Builder().ConfigureModel(network))
            .ConfigureTrainingCallback(_ => { outputs.Add(Outputs(network)); return true; }), streaming);

        Assert.Equal(Epochs, result.ReturnedEpoch);
        Assert.Equal(outputs[Epochs - 1], Outputs(network));
        Assert.Contains("RestoreBestModel", Assert.Single(result.TrainingNotices));
    }

    private sealed class ReportingNetwork(Adam own) : PlainNetwork(own), ITrainingNoticeSource
    {
        public IReadOnlyList<string> TrainingNotices { get; } = new[] { "The columns were not centred." };
    }

    [Theory(Timeout = 120000)]
    [InlineData(false)]
    [InlineData(true)]
    public async Task AModelsOwnNotices_ReachTheResult(bool streaming)
    {
        var result = await Build(new Builder().ConfigureModel(new ReportingNetwork(Optimizer(1))), streaming);
        Assert.Equal("The columns were not centred.", Assert.Single(result.TrainingNotices));
    }

    [Fact(Timeout = 120000)]
    public async Task TheEpochAndNotices_SurviveCopyingSavingAndLoading()
    {
        var network = new FeedForwardNeuralNetwork<float>(
            new NeuralNetworkArchitecture<float>(InputType.OneDimensional, NeuralNetworkTaskType.Regression,
                inputSize: Inputs, outputSize: 1,
                layers: new List<ILayer<float>> { new DenseLayer<float>(1, activationFunction: new IdentityActivation<float>()) }),
            optimizer: Optimizer(2, restoreBest: false), lossFunction: new MeanSquaredErrorLoss<float>());
        var result = await Build(new Builder().ConfigureModel(network), streaming: false);
        string notice = Assert.Single(result.TrainingNotices);

        var copy = Assert.IsType<Result>(result.Clone());
        var loaded = new Builder().DeserializeModel(result.Serialize());
        foreach (var other in new[] { copy, loaded })
        {
            Assert.Equal(2, other.ReturnedEpoch);
            Assert.Equal(notice, Assert.Single(other.TrainingNotices));
        }
    }

    [Fact(Timeout = 120000)]
    public async Task StreamingWithoutValidationData_ReturnsTheLastEpochAndSaysWhy()
    {
        var result = await new Builder().ConfigureModel(new PlainNetwork(Optimizer(2)))
            .ConfigureDataLoader(Stream(1)).BuildAsync();

        Assert.Equal(2, result.ReturnedEpoch);
        Assert.Contains("no validation data", Assert.Single(result.TrainingNotices));
    }

    [Fact(Timeout = 120000)]
    public async Task DistributedStreaming_ReturnsTheBestEpoch()
    {
        var backend = new InMemoryCommunicationBackend<float>(0, 1, "returned-epoch-" + Guid.NewGuid().ToString("N"));
        try
        {
            var result = await Build(new Builder().ConfigureModel(new PlainNetwork(Optimizer(Epochs, diverges: true)))
                .ConfigureDistributedTraining(backend, DistributedStrategy.DDP), streaming: true);

            Assert.InRange(result.ReturnedEpoch ?? 0, 1, GoodEpochs);
        }
        finally
        {
            backend.Shutdown();
        }
    }

    [Fact(Timeout = 120000)]
    public async Task Gan_ReturnsItsLastEpochAndSaysWhy()
    {
        NeuralNetworkArchitecture<float> Side(int inputs, int outputs, NeuralNetworkTaskType task, IActivationFunction<float> last)
            => new(InputType.OneDimensional, task, inputSize: inputs, outputSize: outputs,
                layers: new List<ILayer<float>> { new DenseLayer<float>(outputs, activationFunction: last) });
        var gan = new GenerativeAdversarialNetwork<float>(
            Side(Inputs, 1, NeuralNetworkTaskType.Generative, new TanhActivation<float>()),
            Side(1, 1, NeuralNetworkTaskType.BinaryClassification, new SigmoidActivation<float>()),
            InputType.OneDimensional, Optimizer(3), Optimizer(3));

        var result = await Build(new Builder().ConfigureModel(gan), streaming: false);

        Assert.Equal(3, result.ReturnedEpoch);
        Assert.Contains("no validation score", Assert.Single(result.TrainingNotices));
    }

    [Theory(Timeout = 120000)]
    [InlineData(false)]
    [InlineData(true)]
    public async Task UnsetEpochs_TrainForTheDefaultAndSaySoOnce(bool streaming)
    {
        using var trace = new StringWriter();
        using var listener = new TextWriterTraceListener(trace);
        var own = Optimizer(epochs: null);
        Trace.Listeners.Add(listener);
        Result result;
        try
        {
            result = await Build(new Builder().ConfigureModel(new PlainNetwork(own)), streaming);
        }
        finally
        {
            Trace.Listeners.Remove(listener);
        }

        Assert.Equal(100 * (streaming ? Rows / 8 : TrainRows / BatchSize), own.CurrentStep);
        string notice = Assert.Single(result.TrainingNotices);
        Assert.Contains("PlainNetwork records no training length", notice);
        Assert.Contains("MaxIterations", notice);
        Assert.Equal(2, trace.ToString().Split(new[] { notice }, StringSplitOptions.None).Length);
    }

    [Theory(Timeout = 120000)]
    [InlineData(false)]
    [InlineData(true)]
    public async Task APaperLengthIsUsedWithoutANotice_AndDoesNotStayOnTheOptions(bool streaming)
    {
        int stepsPerEpoch = streaming ? Rows / 8 : TrainRows / BatchSize;
        var epochs = Optimizer(epochs: null);
        var byEpochs = await Build(new Builder().ConfigureModel(new PaperEpochsNetwork(epochs)), streaming);
        Assert.Equal(3 * stepsPerEpoch, epochs.CurrentStep);
        Assert.Empty(byEpochs.TrainingNotices);
        Assert.Null(epochs.GetOptions().ConfiguredMaxIterations);

        // The best epoch is an earlier one, so its saved state is put back, the optimizer's options with it.
        var diverging = new PaperDivergingNetwork(Optimizer(epochs: null, diverges: true));
        var restored = await Build(new Builder().ConfigureModel(diverging), streaming);
        Assert.InRange(restored.ReturnedEpoch ?? 0, 1, GoodEpochs);
        Assert.Null(diverging.ResolveTrainingOptimizer().GetOptions().ConfiguredMaxIterations);

        var steps = Optimizer(epochs: null);
        var bySteps = await Build(new Builder().ConfigureModel(new PaperStepsNetwork(steps)), streaming);
        Assert.Equal(6, steps.CurrentStep);
        Assert.Empty(bySteps.TrainingNotices);
    }

    [Theory(Timeout = 120000)]
    [InlineData(false)]
    [InlineData(true)]
    public async Task EpochsTheUserSets_WinOverThePaper_EvenWhenTheyEqualTheDefault(bool streaming)
    {
        int stepsPerEpoch = streaming ? Rows / 8 : TrainRows / BatchSize;
        foreach (int count in new[] { 2, 100 })
        {
            var own = Optimizer(count);
            var result = await Build(new Builder().ConfigureModel(new PaperEpochsNetwork(own)), streaming);
            Assert.Equal(count * stepsPerEpoch, own.CurrentStep);
            Assert.Empty(result.TrainingNotices);
        }
    }
}
