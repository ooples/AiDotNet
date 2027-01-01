using System;
using System.Linq;
using System.Reflection;
using System.Threading.Tasks;
using AiDotNet.Data.Loaders;
using AiDotNet.Enums;
using AiDotNet.Finance.Base;
using AiDotNet.Finance.Forecasting.Foundation;
using AiDotNet.Finance.Forecasting.Neural;
using AiDotNet.Finance.Graph;
using AiDotNet.Finance.Portfolio;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.NER.Options;
using AiDotNet.NER.SequenceLabeling;
using AiDotNet.NeuralNetworks;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Video.Denoising;
using AiDotNet.Video.Options;
using Xunit;

namespace AiDotNet.Tests.IntegrationTests.NeuralNetworks;

/// <summary>
/// A model whose family overrides <c>Train</c> and that declares its own training objective trains on that objective when
/// AiModelBuilder drives it from data in memory, exactly as a direct <c>Train</c> call does. The optimizer used to
/// compute the gradient of the plain prediction error for these models instead.
/// </summary>
[Collection("TrainingDiagnosticsSequential")]
public class DeclaredObjectiveFacadeTests
{
    [Fact(Timeout = 60000)]
    public async Task A_cloned_InfoGAN_can_replay_the_generator_after_Q_updates()
    {
        await Task.Yield();
        var generator = new NeuralNetworkArchitecture<float>(InputType.OneDimensional,
            NeuralNetworkTaskType.Regression, inputSize: 6, outputSize: 4);
        var discriminator = new NeuralNetworkArchitecture<float>(InputType.OneDimensional,
            NeuralNetworkTaskType.BinaryClassification, inputSize: 4, outputSize: 1);
        var q = new NeuralNetworkArchitecture<float>(InputType.OneDimensional,
            NeuralNetworkTaskType.Regression, inputSize: 4, outputSize: 2);
        using var source = new InfoGAN<float>(generator, discriminator, q, latentCodeSize: 2, inputType: InputType.OneDimensional);
        var input = new Tensor<float>(new[] { 0.1f, 0.5f, -0.2f, 0.3f }, new[] { 1, 4 });
        var target = new Tensor<float>(new[] { 0.4f, -0.6f, 0.3f, 0.7f }, new[] { 1, 4 });
        source.Predict(input);
        var original = source.QNetwork.GetParameters().ToArray();
        using var clone = Assert.IsType<InfoGAN<float>>(source.Clone());
        clone.Train(input, target);
        clone.Train(input, target);
        Assert.NotEqual(original, clone.QNetwork.GetParameters().ToArray());
        Assert.Equal(original, source.QNetwork.GetParameters().ToArray());
    }

    private static NeuralNetworkArchitecture<double> Series(int inputs, int outputs)
        => new(InputType.OneDimensional, NeuralNetworkTaskType.Regression, inputSize: inputs, outputSize: outputs);

    private static NeuralNetworkArchitecture<double> Clip(int frames, int size)
        => new(InputType.FourDimensional, NeuralNetworkTaskType.Regression, inputFrames: frames, inputDepth: 3,
            inputHeight: size, inputWidth: size, outputSize: 4);

    private static readonly string[] Names =
    {
        "CCDM", "TEST", "TFC", "TS2Vec", "TSDiff", "TimeDiff", "DeepAR", "DeepFactor", "DeepState", "LagLlama", "MQCNN", "MOMENT",
        "LSTNet", "ChronosBolt", "FloRNN", "ShiftNet", "UDVD",
    };

    public static TheoryData<string> ModelNames()
    {
        var data = new TheoryData<string>();
        foreach (string name in Names) data.Add(name);
        return data;
    }

    // Every model draws from its own seed, so two of them take the same random draws. The shapes are those of one example.
    private static (NeuralNetworkBase<double> Model, int[] Input, int[] Target) Create(string name) => name switch
    {
        "CCDM" => (new CCDM<double>(Series(12, 4), new CCDMOptions<double>
        {
            ContextLength = 12, ForecastHorizon = 4, HiddenDimension = 16, NumLayers = 1, NumHeads = 2, EmbeddingLayers = 1,
            DiffusionSteps = 10, NumSamples = 2, TrainingBatchSize = 4, NumNegatives = 2, DropoutRate = 0.0,
            AttentionDropoutRate = 0.0, Seed = 42,
        }), new[] { 12, 1 }, new[] { 4 }),
        "LagLlama" => (new LagLlama<double>(Series(12, 4), new LagLlamaOptions<double>
        {
            ContextLength = 12, ForecastHorizon = 4, HiddenDimension = 16, NumLayers = 1, NumHeads = 2,
            IntermediateSize = 16, DropoutRate = 0.0, Seed = 42,
        }), new[] { 12, 1 }, new[] { 4 }),
        "TEST" => (new TEST<double>(Series(64, 16), new TESTOptions<double>
        {
            ContextLength = 64, ForecastHorizon = 16, PatchLength = 8, HiddenDimension = 32, TextEmbeddingDimension = 32,
            NumPrototypes = 8, NumLayers = 1, NumHeads = 2, DropoutRate = 0.0, Seed = 42,
        }), new[] { 64, 1 }, new[] { 16 }),
        "TFC" => (new TFC<double>(Series(16, 4), new TFCOptions<double>
        {
            ContextLength = 16, ForecastHorizon = 4, HiddenDimension = 16, ProjectionDimension = 8, NumTimeLayers = 1,
            NumFreqLayers = 1, DropoutRate = 0.0, Seed = 42,
        }), new[] { 16, 1 }, new[] { 4 }),
        "TS2Vec" => (new TS2Vec<double>(Series(16, 4), new TS2VecOptions<double>
        {
            ContextLength = 16, ForecastHorizon = 4, HiddenDimension = 8, OutputDimension = 8, NumLayers = 2, DropoutRate = 0.0, Seed = 42,
        }), new[] { 16, 1 }, new[] { 4 }),
        "TSDiff" => (new TSDiff<double>(Series(16, 4), new TSDiffOptions<double>
        {
            SequenceLength = 16, ForecastHorizon = 4, HiddenDimension = 16, NumResidualBlocks = 1,
            NumDiffusionSteps = 10, NumSamples = 2, TrainingBatchSize = 4, DropoutRate = 0.0, Seed = 42,
        }), new[] { 16, 1 }, new[] { 4 }),
        "TimeDiff" => (new TimeDiff<double>(Series(16, 4), new TimeDiffOptions<double>
        {
            ContextLength = 16, ForecastHorizon = 4, HiddenDimension = 16, NumLayers = 1, DiffusionSteps = 10,
            TrainingBatchSize = 4, DropoutRate = 0.0, Seed = 42,
        }), new[] { 16, 1 }, new[] { 4 }),
        "DeepAR" => (new DeepAR<double>(Series(1, 1), new DeepAROptions<double>
        {
            LookbackWindow = 12, ForecastHorizon = 4, HiddenSize = 8, NumLayers = 1, NumSamples = 4, DropoutRate = 0.0, Seed = 42,
        }), new[] { 12, 1 }, new[] { 4 }),
        "DeepFactor" => (new DeepFactor<double>(Series(1, 4), new DeepFactorOptions<double>
        {
            LookbackWindow = 12, ForecastHorizon = 4, NumFactors = 3, FactorHiddenDimension = 8, LocalHiddenDimension = 4,
            DropoutRate = 0.0, Seed = 42,
        }), new[] { 12, 1 }, new[] { 4 }),
        "DeepState" => (new DeepState<double>(Series(1, 3), new DeepStateOptions<double>
        {
            LookbackWindow = 8, ForecastHorizon = 3, HiddenDimension = 4, NumRnnLayers = 1, SeasonalPeriods = new[] { 4 },
            DropoutRate = 0.0, Seed = 42,
        }), new[] { 8, 1 }, new[] { 3 }),
        "MQCNN" => (new MQCNN<double>(Series(1, 12), new MQCNNOptions<double>
        {
            Quantiles = new[] { 0.1, 0.5, 0.9 },
            LookbackWindow = 16, ForecastHorizon = 4, EncoderChannels = 8, DecoderChannels = 8, NumEncoderLayers = 1,
            NumDecoderLayers = 1, DropoutRate = 0.0, Seed = 42,
        }), new[] { 16, 1 }, new[] { 4 }),
        // Only the imputation task declares an objective: it hides patches and scores the hidden values.
        "MOMENT" => (new MOMENT<double>(Series(16, 16), new MOMENTOptions<double>
        {
            ContextLength = 16, ForecastHorizon = 4, PatchLength = 4, HiddenDimension = 8, NumLayers = 1, NumHeads = 2,
            IntermediateSize = 16, MaskRatio = 0.5, Task = TimeSeriesFoundationModelTask.Imputation, DropoutRate = 0.0, Seed = 42,
        }), new[] { 16, 1 }, new[] { 16, 1 }),
        "LSTNet" => (new LSTNet<double>(Series(1, 4), new LSTNetOptions<double>
        {
            LookbackWindow = 16, ForecastHorizon = 4, HiddenRecurrentSize = 8, HiddenSkipSize = 2, ConvolutionKernelSize = 3,
            ConvolutionFilters = 8, SkipPeriod = 4, AutoregressiveWindow = 4, DropoutRate = 0.0, Seed = 42,
        }), new[] { 16, 1 }, new[] { 4 }),
        "ChronosBolt" => (new ChronosBolt<double>(Series(16, 4), new ChronosBoltOptions<double>
        {
            ContextLength = 16, ForecastHorizon = 4, PatchLength = 4, EncoderHiddenDim = 16, DecoderHiddenDim = 16,
            NumEncoderLayers = 1, NumDecoderLayers = 1, NumHeads = 2, NumQuantiles = 3, DropoutRate = 0.0, Seed = 42,
        }), new[] { 16, 1 }, new[] { 4 }),
        "FloRNN" => (new FloRNN<double>(Clip(4, 16), new FloRNNOptions
        {
            Seed = 1, NumFeatures = 8, NumResBlocks = 1, ForwardCount = 1, FlowPyramidLevels = 3,
        }), new[] { 4, 3, 16, 16 }, new[] { 4, 3, 16, 16 }),
        "ShiftNet" => (new ShiftNet<double>(Clip(2, 16), new ShiftNetOptions
        {
            Seed = 1, NumFeatures = 16, RefinementFeatures = 8, UNetGrowth = 4, NumUNets = 1,
        }), new[] { 2, 3, 16, 16 }, new[] { 2, 3, 16, 16 }),
        "UDVD" => (new UDVD<double>(Clip(4, 16), new UDVDOptions
        {
            Seed = 1, EncoderFeatures = 8, DecoderFeatures = 8, FirstStageFeatures = 8,
        }), new[] { 4, 3, 16, 16 }, new[] { 4, 3, 16, 16 }),
        _ => throw new ArgumentOutOfRangeException(nameof(name), name, "Unknown model."),
    };

    // The same example in every row, so the facade's split and shuffling do not matter.
    private static Tensor<double> Repeated(int rows, int[] example, double shift)
    {
        var data = new Tensor<double>(new[] { rows }.Concat(example).ToArray());
        int length = data.Length / rows;
        for (int i = 0; i < data.Length; i++) data[i] = 0.5 + 0.3 * Math.Sin(0.7 * (i % length) + shift) + 0.05 * Math.Cos(2.3 * (i % length));
        return data;
    }

    private static AdamOptimizerOptions<double, Tensor<double>, Tensor<double>> StepOptions()
        => new()
        {
            MaxIterations = 1, BatchSize = 1, UseEarlyStopping = false, InitialLearningRate = 1e-3, Seed = 5,
        };

    private static AdamOptimizer<double, Tensor<double>, Tensor<double>> Optimizer(NeuralNetworkBase<double> model)
        => new(model, StepOptions());

    // Adam clears the per-fit counter when the builder starts over on all rows.
    // Record completed work at the reset boundary without changing optimizer state.
    private sealed class ObservedAdam(NeuralNetworkBase<double> model)
        : AdamOptimizer<double, Tensor<double>, Tensor<double>>(model, StepOptions())
    {
        public int StepsBeforeReset { get; private set; }

        public override void Reset()
        {
            StepsBeforeReset += ModelOwnStepCount;
            base.Reset();
        }
    }

    /// <summary>
    /// Finds every model that declares its own objective. One whose <c>Train</c> is the shared step needs no entry above:
    /// the builder takes that step. Any other must be listed and compared below, so a new model cannot be missed.
    /// </summary>
    [Fact(Timeout = 60000)]
    public async Task Every_model_with_its_own_objective_and_an_overridden_Train_is_compared()
    {
        await Task.Yield();
        const BindingFlags instance = BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic;
        var arguments = new[] { typeof(Tensor<double>), typeof(Tensor<double>) };
        bool IsShared(Type type, string method)
        {
            var declaring = type.GetMethod(method, instance, null, arguments, null)?.DeclaringType
                ?? throw new InvalidOperationException($"{type} has no {method}(Tensor, Tensor).");
            return declaring == typeof(NeuralNetworkBase<double>) || declaring == typeof(NeuralNetwork<double>);
        }

        var networks = typeof(NeuralNetworkBase<>).Assembly.GetTypes()
            .Where(type => type.IsClass && !type.IsAbstract && type.IsGenericTypeDefinition && type.GetGenericArguments().Length == 1)
            .Where(DerivesFromNetwork)
            .Select(type => type.MakeGenericType(typeof(double)))
            .Where(type => !IsShared(type, "DefineTrainingObjectives"))
            .ToList();
        Assert.True(networks.Count > Names.Length, $"found only {networks.Count} models that declare an objective");

        var compared = networks.Where(type => !IsShared(type, "Train"))
            .Select(type => type.Name.Split('`')[0]).OrderBy(name => name, StringComparer.Ordinal);
        Assert.Equal(Names.Append("GraphAttentionPortfolio").OrderBy(name => name, StringComparer.Ordinal), compared);
    }

    private static bool DerivesFromNetwork(Type type)
    {
        for (var current = type.BaseType; current is not null; current = current.BaseType)
            if (current.IsGenericType && current.GetGenericTypeDefinition() == typeof(NeuralNetworkBase<>)) return true;
        return false;
    }

    [Theory(Timeout = 300000)]
    [MemberData(nameof(ModelNames))]
    public async Task Builder_steps_in_memory_equal_Train_steps(string name)
    {
        await Task.Yield();
        var previousEngine = AiDotNetEngine.Current;
        try
        {
            AiDotNetEngine.ResetToCpu();
            const int rows = 3;
            var (built, inputShape, targetShape) = Create(name);
            var (direct, _, _) = Create(name);
            var x = Repeated(1, inputShape, 0.0);
            var y = Repeated(1, targetShape, 0.4);
            // The first forward materializes the lazily shaped layers; both models then start from the same weights.
            built.Predict(x);
            direct.Predict(x);
            var start = built.GetParameters();
            direct.SetParameters(start);

            var optimizer = new ObservedAdam(built);
            await new AiModelBuilder<double, Tensor<double>, Tensor<double>>()
                .ConfigureModel(built)
                .ConfigureOptimizer(optimizer)
                .ConfigureDataLoader(DataLoaders.FromTensors(Repeated(rows, inputShape, 0.0), Repeated(rows, targetShape, 0.4)))
                .BuildAsync();
            Assert.True(optimizer.ModelOwnStepCount > 0, $"the declared objective was not trained: {optimizer.LastModelStepDeclineReason}");

            direct.SetBaseTrainOptimizer(Optimizer(direct));
            int steps = StepsBehind(built, optimizer, rows);
            for (int step = 0; step < steps; step++) direct.Train(x, y);

            AssertSameTraining(start, direct, built);
        }
        finally
        {
            AiDotNetEngine.Current = previousEngine;
        }
    }

    // A forecaster starts over after the first fit and learns from every row, so only the steps of that second fit count.
    private static int StepsBehind(
        NeuralNetworkBase<double> built, ObservedAdam optimizer, int rows)
    {
        if (built is not ForecastingModelBase<double>) return optimizer.ModelOwnStepCount;
        Assert.True(optimizer.StepsBeforeReset > 0, "The initial fit took no model steps before the final refit.");
        Assert.Equal(rows, optimizer.ModelOwnStepCount);
        return optimizer.ModelOwnStepCount;
    }

    private static void AssertSameTraining(Vector<double> start, NeuralNetworkBase<double> direct, NeuralNetworkBase<double> built)
    {
        var expected = direct.GetParameters();
        var actual = built.GetParameters();
        Assert.Equal(expected.Length, actual.Length);
        Assert.Contains(Enumerable.Range(0, start.Length), i => start[i] != expected[i]);
        double difference = Enumerable.Range(0, expected.Length).Max(i => Math.Abs(expected[i] - actual[i]));
        Assert.True(difference <= 1e-9, $"a weight differs by {difference:E2} from direct training");
    }

    // The portfolio model reads one [days, assets] window per step and accepts no batch of windows, so the facade cannot
    // split a data set for it. This compares the step the optimizer asks of the network.
    [Fact(Timeout = 300000)]
    public async Task An_optimizers_step_equals_a_Train_step_for_a_portfolio()
    {
        await Task.Yield();
        var previousEngine = AiDotNetEngine.Current;
        try
        {
            AiDotNetEngine.ResetToCpu();
            GraphAttentionPortfolio<double> Portfolio() => new(new GraphAttentionPortfolioOptions<double>
            {
                NumAssets = 6, CorrelationWindow = 40, VolatilityLookback = 5, DropoutRate = 0.0, Seed = 42,
            });
            var built = Portfolio();
            var direct = Portfolio();
            var window = Returns(40, 6, 0.0);
            var holding = Returns(20, 6, 0.004);
            built.Predict(window);
            direct.Predict(window);
            var start = built.GetParameters();
            direct.SetParameters(start);

            built.TrainStepWithOptimizer(window, holding, Optimizer(built));
            direct.SetBaseTrainOptimizer(Optimizer(direct));
            direct.Train(window, holding);
            AssertSameTraining(start, direct, built);
        }
        finally
        {
            AiDotNetEngine.Current = previousEngine;
        }
    }

    /// <summary>
    /// Every class that overrides <c>Train</c> either only adds bookkeeping around the shared step, and is listed here, or
    /// declares that its step is its own, so a setting that cannot take that step is refused instead of training something else.
    /// </summary>
    [Fact(Timeout = 60000)]
    public async Task Every_overridden_Train_says_whether_its_step_is_its_own()
    {
        await Task.Yield();
        // Checks, training mode and a loss history around the declared objective or the standard step.
        var sharedStep = new[] { "FinancialModelBase" };
        var own = NetworkTypes().Select(type => (Train: Declaring(type, "Train"), Own: Declaring(type, "TrainTakesOwnStep")))
            .Where(pair => !IsBase(pair.Train)).Distinct().ToList();
        Assert.True(own.Count >= 12, $"found only {own.Count} families that override Train");

        var silent = own.Where(pair => pair.Own != pair.Train && !pair.Own.IsSubclassOf(pair.Train))
            .Select(pair => pair.Train.Name.Split('`')[0]).Distinct().OrderBy(name => name, StringComparer.Ordinal);
        Assert.Equal(sharedStep, silent);
    }

    private static System.Collections.Generic.IEnumerable<Type> NetworkTypes()
        => typeof(NeuralNetworkBase<>).Assembly.GetTypes()
            .Where(type => type.IsClass && !type.IsAbstract && type.IsGenericTypeDefinition && type.GetGenericArguments().Length == 1)
            .Where(DerivesFromNetwork)
            .Select(type => type.MakeGenericType(typeof(double)));

    private static Type Declaring(Type type, string method)
        // A private protected base method does not show on types derived in several steps, so the chain is walked.
    {
        for (var current = type; current is not null; current = current.BaseType)
        {
            var declared = current.GetMethod(method,
                BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic | BindingFlags.DeclaredOnly, null,
                new[] { typeof(Tensor<double>), typeof(Tensor<double>) }, null);
            if (declared is not null) return current;
        }

        throw new InvalidOperationException($"{type} has no {method}(Tensor, Tensor).");
    }

    private static bool IsBase(Type type)
        => type == typeof(NeuralNetworkBase<double>) || type == typeof(NeuralNetwork<double>);

    // A learning rule, a family's own Train, a target Train rescales, and hooks that draw noise or feed the target back: the
    // builder takes each model's own step, whatever Train does around the gradient.
    [Theory(Timeout = 300000)]
    [InlineData("RestrictedBoltzmannMachine")]
    [InlineData("HopfieldNetwork")]
    [InlineData("BiLSTMCRF")]
    [InlineData("FastDVDNet")]
    [InlineData("MGTSD")]
    public async Task Builder_takes_the_models_own_step_in_memory(string name)
    {
        await Task.Yield();
        await OnCpu(async () =>
        {
            const int rows = 3;
            var (built, inputShape, targetShape) = CreateWithOwnStep(name);
            var (direct, _, _) = CreateWithOwnStep(name);
            var x = Example(name, 1, inputShape, input: true);
            var y = Example(name, 1, targetShape, input: false);
            built.Predict(x);
            direct.Predict(x);
            var start = built.GetParameters();
            direct.SetParameters(start);

            var optimizer = new ObservedAdam(built);
            await new AiModelBuilder<double, Tensor<double>, Tensor<double>>()
                .ConfigureModel(built)
                .ConfigureOptimizer(optimizer)
                .ConfigureDataLoader(DataLoaders.FromTensors(
                    Example(name, rows, inputShape, input: true), Example(name, rows, targetShape, input: false)))
                .BuildAsync();
            Assert.True(optimizer.ModelOwnStepCount > 0, $"the model's own step was not taken: {optimizer.LastModelStepDeclineReason}");

            direct.SetBaseTrainOptimizer(Optimizer(direct));
            int steps = StepsBehind(built, optimizer, rows);
            for (int step = 0; step < steps; step++) direct.Train(x, y);
            AssertSameTraining(start, direct, built);
        });
    }

    // DCRNN reads one [nodes, steps, features] window per step and accepts no batch of windows, as the portfolio above.
    [Fact(Timeout = 300000)]
    public async Task An_optimizers_step_equals_a_Train_step_for_teacher_forcing()
    {
        await Task.Yield();
        await OnCpu(() =>
        {
            var (built, inputShape, targetShape) = CreateWithOwnStep("DCRNN");
            var (direct, _, _) = CreateWithOwnStep("DCRNN");
            var x = Varied(inputShape[0], inputShape[1], 0.0).Reshape(inputShape);
            var y = Varied(targetShape[0], targetShape[1], 0.4);
            built.Predict(x);
            direct.Predict(x);
            var start = built.GetParameters();
            direct.SetParameters(start);

            var outer = Optimizer(built);
            direct.SetBaseTrainOptimizer(Optimizer(direct));
            for (int step = 0; step < 3; step++)
            {
                built.TrainStepWithOptimizer(x, y, outer);
                direct.Train(x, y);
            }

            AssertSameTraining(start, direct, built);
            return Task.CompletedTask;
        });
    }

    // Training reads the history in one piece; forecasting read it value by value, which replaced the trained projection.
    [Fact(Timeout = 300000)]
    public async Task MGTSD_forecasts_with_the_weights_it_trained()
    {
        await Task.Yield();
        await OnCpu(() =>
        {
            var (model, inputShape, targetShape) = CreateWithOwnStep("MGTSD");
            var x = Example("MGTSD", 1, inputShape, input: true);
            model.Train(x, Example("MGTSD", 1, targetShape, input: false));
            var trained = model.GetParameters().ToArray();
            model.Predict(x);
            Assert.Equal(trained, model.GetParameters().ToArray());
            return Task.CompletedTask;
        });
    }

    private static (NeuralNetworkBase<double> Model, int[] Input, int[] Target) CreateWithOwnStep(string name)
    {
        NeuralNetworkArchitecture<double> Seeded(NeuralNetworkArchitecture<double> architecture)
        {
            architecture.RandomSeed = 7;
            return architecture;
        }

        switch (name)
        {
            case "RestrictedBoltzmannMachine":
                return (new RestrictedBoltzmannMachine<double>(Seeded(Series(6, 4)), 6, 4, (IActivationFunction<double>?)null), new[] { 6 }, new[] { 6 });
            case "HopfieldNetwork":
                return (new HopfieldNetwork<double>(Seeded(Series(6, 6)), 6), new[] { 6 }, new[] { 6 });
            case "BiLSTMCRF":
                return (new BiLSTMCRF<double>(Seeded(Series(8, 4)), new BiLSTMCRFOptions
                {
                    EmbeddingDimension = 8, HiddenDimension = 8, NumLSTMLayers = 1, NumLabels = 4, MaxSequenceLength = 6,
                    LabelNames = new[] { "O", "B-PER", "I-PER", "B-LOC" }, DropoutRate = 0.0,
                }), new[] { 6, 8 }, new[] { 6 });
            case "MGTSD":
                return (new MGTSD<double>(Seeded(Series(168, 24)), new MGTSDOptions<double> { DropoutRate = 0.0, Seed = 42 }), new[] { 168, 1 }, new[] { 24 });
            case "DCRNN":
                return (new DCRNN<double>(Seeded(Series(4, 6)), new DCRNNOptions<double>
                {
                    SequenceLength = 2, ForecastHorizon = 3, NumNodes = 2, NumFeatures = 1, HiddenDimension = 4,
                }), new[] { 2, 2, 1 }, new[] { 2, 3 });
            default:
                return (new FastDVDNet<double>(Seeded(new NeuralNetworkArchitecture<double>(InputType.ThreeDimensional,
                    NeuralNetworkTaskType.Regression, inputHeight: 16, inputWidth: 16, inputDepth: 3, outputSize: 3))),
                    new[] { 3, 16, 16 }, new[] { 3, 16, 16 });
        }
    }

    private static Tensor<double> Example(string name, int rows, int[] shape, bool input)
    {
        var data = Repeated(rows, shape, input ? 0.0 : 0.4);
        if (name == "BiLSTMCRF" && !input)
            for (int i = 0; i < data.Length; i++) data[i] = i % shape[0] % 4;
        return data;
    }

    // Line searches and population searches evaluate a model many times per update, so they take no training step.
    [Theory(Timeout = 120000)]
    [InlineData("LBFGS", "LBFGSOptimizer")]
    [InlineData("Genetic", "GeneticAlgorithmOptimizer")]
    public async Task Builder_refuses_a_setting_that_ignores_the_declared_objective(string setting, string named)
    {
        await Task.Yield();
        await OnCpu(async () =>
        {
            var (model, input, target) = Create("CCDM");
            var error = await RefusedAsync(model, CreateOptimizer(model, setting), input, target);
            Assert.Contains("CCDM", error.Message, StringComparison.Ordinal);
            Assert.Contains(named, error.Message, StringComparison.Ordinal);
        });
    }

    /// <summary>
    /// A network whose declared objective is exactly the standard prediction error, so every optimizer must leave it where
    /// the same optimizer leaves a plain network, with every setting: the two only take different paths.
    /// </summary>
    private sealed class DeclaredRegression : NeuralNetwork<double>
    {
        public DeclaredRegression(NeuralNetworkArchitecture<double> architecture) : base(architecture) { }

        public int TrainCalls { get; private set; }
        public int Nested { get; private set; }
        public System.Collections.Generic.List<bool> TrainingDuringStep { get; } = new();
        private int _depth;

        public override void Train(Tensor<double> input, Tensor<double> expectedOutput)
        {
            TrainCalls++;
            Nested = Math.Max(Nested, ++_depth);
            try
            {
                base.Train(input, expectedOutput);
            }
            finally
            {
                _depth--;
            }
        }

        protected override System.Collections.Generic.IReadOnlyList<AiDotNet.Training.TrainingObjective<double>>? DefineTrainingObjectives(
            Tensor<double> input, Tensor<double> target)
        {
            TrainingDuringStep.Add(IsTrainingMode);
            var loss = new AiDotNet.LossFunctions.MeanSquaredErrorLoss<double>();
            return new[]
            {
                new AiDotNet.Training.TrainingObjective<double>(
                    new[] { input, target }, data => loss.ComputeTapeLoss(ForwardForTraining(data[0]), data[1])),
            };
        }
    }

    private static (NeuralNetwork<double> Model, Vector<double> Start) Regression(bool declared, Vector<double>? start)
    {
        var architecture = Series(4, 2);
        architecture.RandomSeed = 7;
        var model = declared ? new DeclaredRegression(architecture) : new NeuralNetwork<double>(architecture);
        model.Predict(Repeated(1, new[] { 4 }, 0.0));
        if (start is not null) model.SetParameters(start);
        return (model, model.GetParameters());
    }

    private static Tensor<double> Varied(int rows, int width, double phase)
    {
        var data = new Tensor<double>(new[] { rows, width });
        for (int i = 0; i < data.Length; i++) data[i] = Math.Sin(1.3 * i + phase);
        return data;
    }

    [Theory(Timeout = 120000)]
    [InlineData("Adam")]
    [InlineData("L1")]
    [InlineData("ByValue")]
    [InlineData("ASGD")]
    [InlineData("SGD")]
    [InlineData("GradientDescent")]
    [InlineData("MiniBatch")]
    [InlineData("RMSProp")]
    [InlineData("Nesterov")]
    public async Task A_declared_standard_loss_trains_like_the_standard_loss(string setting)
    {
        await Task.Yield();
        await OnCpu(() =>
        {
            Vector<double> Trained(bool declared, Vector<double>? start, out Vector<double> from)
            {
                (var model, from) = Regression(declared, start);
                var x = Varied(8, 4, 0.0);
                var y = Varied(8, 2, 0.4);
                var result = CreateOptimizer(model, setting).Optimize(new AiDotNet.Models.Inputs.OptimizationInputData<double, Tensor<double>, Tensor<double>>
                {
                    XTrain = x, YTrain = y, XValidation = x, YValidation = y, XTest = x, YTest = y,
                });
                if (model is DeclaredRegression own) Assert.True(own.TrainCalls > 0, "the declared objective was not trained");
                var best = result.BestSolution as NeuralNetworkBase<double>;
                return (best ?? model).GetParameters();
            }

            var expected = Trained(false, null, out var start);
            var actual = Trained(true, start, out _);
            Assert.NotEqual(start.ToArray(), expected.ToArray());
            double difference = Enumerable.Range(0, expected.Length).Max(i => Math.Abs(expected[i] - actual[i]));
            Assert.True(difference <= 1e-9, $"{setting}: a weight differs by {difference:E2}");
            return Task.CompletedTask;
        });
    }

    // One call of Train and one optimizer step per batch, moments that carry over, and Train's own mode before and after.
    [Fact(Timeout = 120000)]
    public async Task An_optimizer_calls_Train_once_per_batch_and_keeps_its_state()
    {
        await Task.Yield();
        await OnCpu(() =>
        {
            var (built, start) = Regression(declared: true, null);
            var (direct, _) = Regression(declared: true, start);
            var x = Varied(2, 4, 0.0);
            var y = Varied(2, 2, 0.4);
            var outer = Optimizer(built);
            direct.SetBaseTrainOptimizer(Optimizer(direct));
            for (int step = 1; step <= 4; step++)
            {
                built.TrainStepWithOptimizer(x, y, outer);
                direct.Train(x, y);
                // A step that ran twice, or moments that started over, would part the two from the second step on.
                AssertSameTraining(start, direct, built);
                var counted = Assert.IsType<DeclaredRegression>(built);
                Assert.Equal(step, counted.TrainCalls);
                Assert.Equal(1, counted.Nested);
                Assert.Equal(direct.IsTrainingMode, built.IsTrainingMode);
            }

            Assert.All(Assert.IsType<DeclaredRegression>(built).TrainingDuringStep, Assert.True);
            // The outer optimizer drives only its own steps: the network's own takes over again afterwards.
            var trained = built.GetParameters();
            built.SetBaseTrainOptimizer(new AdamOptimizer<double, Tensor<double>, Tensor<double>>(built,
                new AdamOptimizerOptions<double, Tensor<double>, Tensor<double>> { InitialLearningRate = 1e-300 }));
            built.Train(x, y);
            Assert.Equal(trained.ToArray(), built.GetParameters().ToArray());
            return Task.CompletedTask;
        });
    }

    // Settings that switch a model's extra work off leave it the standard step, which every setting may train.
    [Fact(Timeout = 120000)]
    public async Task A_model_whose_extra_work_is_off_has_no_step_of_its_own()
    {
        await Task.Yield();
        await OnCpu(() =>
        {
            string? Own(double fraction, int rows)
            {
                // One output: value at risk alone, without the shortfall head and its joint objective.
                var architecture = new NeuralNetworkArchitecture<double>(InputType.OneDimensional, NeuralNetworkTaskType.Regression,
                    inputSize: 6, outputSize: 1, layers: new System.Collections.Generic.List<ILayer<double>>
                    {
                        new AiDotNet.NeuralNetworks.Layers.DenseLayer<double>(1,
                            new AiDotNet.ActivationFunctions.IdentityActivation<double>() as IActivationFunction<double>),
                    });
                var model = new AiDotNet.Finance.Risk.NeuralVaR<double>(architecture, new NeuralVaROptions<double>
                {
                    NumFeatures = 6, ValidationFraction = fraction,
                });
                model.Predict(Varied(rows, 6, 0.0));
                return model.DescribeOwnTrainingStep(Varied(rows, 6, 0.0), Varied(rows, 1, 0.4));
            }

            // A tenth of five rows is no row to hold out; of ten rows it is one.
            Assert.Null(Own(0.0, 5));
            Assert.Null(Own(0.1, 5));
            Assert.NotNull(Own(0.1, 10));
            return Task.CompletedTask;
        });
    }

    // Reset drops the momentum of the training before it, and with it the reference to that network's weights.
    [Fact(Timeout = 120000)]
    public async Task Reset_forgets_the_momentum_of_a_networks_own_steps()
    {
        await Task.Yield();
        await OnCpu(() =>
        {
            var (model, start) = Regression(declared: true, null);
            var x = Varied(4, 4, 0.0);
            var y = Varied(4, 2, 0.4);
            // Whole batches: the order of the rows then only changes the rounding.
            var optimizer = new StochasticGradientDescentOptimizer<double, Tensor<double>, Tensor<double>>(model,
                new StochasticGradientDescentOptimizerOptions<double, Tensor<double>, Tensor<double>>
                {
                    MaxIterations = 3, BatchSize = 4, UseEarlyStopping = false, Seed = 5,
                })
            {
                // A second run of an optimizer starts over by itself; a warm start continues the last run.
                WarmStartFromBoundModel = true,
            };

            // The momentum is held by the optimizer or by the compiled plan; the steps show it in both cases.
            double[] TrainFromStart()
            {
                model.SetParameters(start);
                optimizer.Optimize(new AiDotNet.Models.Inputs.OptimizationInputData<double, Tensor<double>, Tensor<double>>
                {
                    XTrain = x, YTrain = y, XValidation = x, YValidation = y, XTest = x, YTest = y,
                });
                return model.GetParameters().ToArray();
            }

            static double Difference(double[] a, double[] b) => a.Zip(b, (p, q) => Math.Abs(p - q)).Max();

            var first = TrainFromStart();
            Assert.True(Difference(start.ToArray(), first) > 1e-6, "the model was not trained");
            var continued = TrainFromStart();
            Assert.True(Difference(first, continued) > 1e-6, "the momentum did not carry over without a reset");

            optimizer.Reset();
            var field = typeof(GradientBasedOptimizerBase<double, Tensor<double>, Tensor<double>>)
                .GetField("_tapeLoopVelocity", BindingFlags.Instance | BindingFlags.NonPublic);
            Assert.Empty(Assert.IsAssignableFrom<System.Collections.IDictionary>(field?.GetValue(optimizer)));
            double left = Difference(first, TrainFromStart());
            Assert.True(left <= 1e-9, $"after a reset a weight differs by {left:E2}");
            return Task.CompletedTask;
        });
    }

    // A rule without gradients has no use for the configured optimizer, and says so.
    [Fact(Timeout = 120000)]
    public async Task A_rule_that_ignores_the_optimizer_is_reported()
    {
        await Task.Yield();
        await OnCpu(() =>
        {
            var (model, input, target) = CreateWithOwnStep("HopfieldNetwork");
            using var trace = new System.IO.StringWriter();
            using var listener = new System.Diagnostics.TextWriterTraceListener(trace);
            System.Diagnostics.Trace.Listeners.Add(listener);
            try
            {
                for (int step = 0; step < 2; step++)
                    model.TrainStepWithOptimizer(Repeated(1, input, 0.0), Repeated(1, target, 0.4), Optimizer(model));
                listener.Flush();
            }
            finally
            {
                System.Diagnostics.Trace.Listeners.Remove(listener);
            }

            string text = trace.ToString();
            int first = text.IndexOf("HopfieldNetwork`1 trains with a rule of its own", StringComparison.Ordinal);
            Assert.True(first >= 0, $"no report in: {text}");
            Assert.Equal(first, text.LastIndexOf("HopfieldNetwork`1 trains with a rule of its own", StringComparison.Ordinal));
            return Task.CompletedTask;
        });
    }

    // The same settings train a model whose loss is the plain prediction error.
    [Theory(Timeout = 120000)]
    [InlineData("ASGD")]
    [InlineData("L1")]
    [InlineData("ByValue")]
    public async Task Builder_still_trains_a_model_without_its_own_objective(string setting)
    {
        await Task.Yield();
        await OnCpu(async () =>
        {
            var model = new NeuralNetwork<double>(Series(4, 2));
            model.Predict(Repeated(1, new[] { 4 }, 0.0));
            var start = model.GetParameters();
            await TrainAsync(model, CreateOptimizer(model, setting), new[] { 4 }, new[] { 2 });
            Assert.NotEqual(start.ToArray(), model.GetParameters().ToArray());
        });
    }

    [Theory(Timeout = 120000)]
    [InlineData(false)]
    [InlineData(true)]
    public async Task Builder_trains_on_an_explicitly_chosen_loss_and_reports_it(bool onTheBuilder)
    {
        await Task.Yield();
        await OnCpu(async () =>
        {
            var (model, input, target) = Create("CCDM");
            model.Predict(Repeated(1, input, 0.0));
            var start = model.GetParameters();
            using var trace = new System.IO.StringWriter();
            using var listener = new System.Diagnostics.TextWriterTraceListener(trace);
            System.Diagnostics.Trace.Listeners.Add(listener);
            try
            {
                if (onTheBuilder)
                    await new AiModelBuilder<double, Tensor<double>, Tensor<double>>()
                        .ConfigureModel(model)
                        .ConfigureOptimizer(Optimizer(model))
                        .ConfigureLossFunction(new AiDotNet.LossFunctions.MeanAbsoluteErrorLoss<double>())
                        .ConfigureDataLoader(DataLoaders.FromTensors(Repeated(3, input, 0.0), Repeated(3, target, 0.4)))
                        .BuildAsync();
                else
                    await TrainAsync(model, CreateOptimizer(model, "Loss"), input, target);
                listener.Flush();
            }
            finally
            {
                System.Diagnostics.Trace.Listeners.Remove(listener);
            }

            Assert.NotEqual(start.ToArray(), model.GetParameters().ToArray());
            Assert.Contains("CCDM`1 has a training objective of its own. It is trained on MeanAbsoluteErrorLoss`1 instead",
                trace.ToString(), StringComparison.Ordinal);
        });
    }

    // The accumulated streaming step minimizes the plain prediction error; without accumulation the loop calls Train.
    [Fact(Timeout = 120000)]
    public async Task Streaming_with_gradient_accumulation_refuses_a_declared_objective()
    {
        await Task.Yield();
        await OnCpu(async () =>
        {
            async Task Stream(int accumulation)
            {
                var (model, input, target) = Create("CCDM");
                var x = Repeated(1, input, 0.0);
                var y = Repeated(1, target, 0.4);
                await new AiModelBuilder<double, Tensor<double>, Tensor<double>>()
                    .ConfigureModel(model)
                    .ConfigureOptimizer(Optimizer(model))
                    .ConfigureDataLoader(
                        new StreamingDataLoader<double, Tensor<double>, Tensor<double>>(
                            sampleCount: 4, sampleReader: (_, _) => Task.FromResult((x.Reshape(input), y.Reshape(target))),
                            batchSize: 1, prefetchCount: 1, numWorkers: 1),
                        new StreamingTrainingOptions<double, Tensor<double>, Tensor<double>>
                        {
                            Seed = 3, MaxSteps = 2, GradientAccumulationSteps = accumulation,
                        })
                    .BuildAsync();
            }

            var error = await Assert.ThrowsAsync<NotSupportedException>(() => Stream(2));
            Assert.Contains("gradient accumulation", error.Message, StringComparison.Ordinal);
            await Stream(1);
        });
    }

    // Models with a learning rule that no generated model test covers.
    [Theory(Timeout = 120000)]
    [InlineData("GOGGLE")]
    [InlineData("TVAE")]
    [InlineData("MisGAN")]
    [InlineData("UniversalDifferentialEquation")]
    [InlineData("NeuralCVaR")]
    public async Task An_optimizers_step_equals_a_Train_step_for_a_learning_rule(string name)
    {
        await Task.Yield();
        await OnCpu(() =>
        {
            NeuralNetworkBase<double> CreateRule()
            {
                var architecture = name switch
                {
                    "UniversalDifferentialEquation" => Series(3, 2),
                    "NeuralCVaR" => Series(6, 1),
                    _ => Series(6, 6),
                };
                architecture.RandomSeed = 7;
                return name switch
                {
                    "GOGGLE" => new AiDotNet.NeuralNetworks.SyntheticData.GOGGLEGenerator<double>(architecture, new GOGGLEOptions<double> { Seed = 7 }),
                    "TVAE" => new AiDotNet.NeuralNetworks.SyntheticData.TVAEGenerator<double>(architecture, new TVAEOptions<double> { Seed = 7 }),
                    "MisGAN" => new AiDotNet.NeuralNetworks.SyntheticData.MisGANGenerator<double>(architecture, new MisGANOptions<double> { Seed = 7 }),
                    "UniversalDifferentialEquation" => new AiDotNet.PhysicsInformed.ScientificML.UniversalDifferentialEquation<double>(
                        architecture, 2, (state, time) => new[] { -state[0], time }),
                    _ => new AiDotNet.Finance.Risk.NeuralCVaR<double>(architecture, new NeuralCVaROptions<double> { NumFeatures = 6 }),
                };
            }

            var built = CreateRule();
            var direct = CreateRule();
            int width = built.Architecture.InputSize;
            const int rows = 4;
            var x = Varied(rows, width, 0.0);
            var probe = built.Predict(x);
            direct.Predict(x);
            var y = Varied(rows, probe.Length / rows, 0.4);
            var start = built.GetParameters();
            direct.SetParameters(start);

            var outer = Optimizer(built);
            direct.SetBaseTrainOptimizer(Optimizer(direct));
            for (int step = 0; step < 3; step++)
            {
                built.TrainStepWithOptimizer(x, y, outer);
                direct.Train(x, y);
            }

            AssertSameTraining(start, direct, built);
            return Task.CompletedTask;
        });
    }

    // An autoencoder configured with epochs takes that many steps per batch; the optimizer's step takes as many.
    [Fact(Timeout = 120000)]
    public async Task An_optimizers_step_takes_the_autoencoders_configured_epochs()
    {
        await Task.Yield();
        await OnCpu(() =>
        {
            Autoencoder<double> Create() => new(Series(8, 8), options: new AiDotNet.NeuralNetworks.Options.AutoencoderOptions { Epochs = 3 });
            var built = Create();
            var direct = Create();
            var x = Repeated(1, new[] { 8 }, 0.0);
            built.Predict(x);
            direct.Predict(x);
            var start = built.GetParameters();
            direct.SetParameters(start);

            built.TrainStepWithOptimizer(x, x, Optimizer(built));
            direct.SetBaseTrainOptimizer(Optimizer(direct));
            direct.Train(x, x);
            AssertSameTraining(start, direct, built);
            return Task.CompletedTask;
        });
    }

    private static async Task<NotSupportedException> RefusedAsync(
        NeuralNetworkBase<double> model, IOptimizer<double, Tensor<double>, Tensor<double>> optimizer, int[] input, int[] target)
    {
        model.Predict(Repeated(1, input, 0.0));
        var start = model.GetParameters().ToArray();
        var error = await Assert.ThrowsAsync<NotSupportedException>(() => TrainAsync(model, optimizer, input, target));
        Assert.Equal(start, model.GetParameters().ToArray());
        return error;
    }

    private static Task TrainAsync(
        NeuralNetworkBase<double> model, IOptimizer<double, Tensor<double>, Tensor<double>> optimizer, int[] input, int[] target)
        => new AiModelBuilder<double, Tensor<double>, Tensor<double>>()
            .ConfigureModel(model)
            .ConfigureOptimizer(optimizer)
            .ConfigureDataLoader(DataLoaders.FromTensors(Repeated(3, input, 0.0), Repeated(3, target, 0.4)))
            .BuildAsync();

    private static IOptimizer<double, Tensor<double>, Tensor<double>> CreateOptimizer(NeuralNetworkBase<double> model, string setting)
    {
        if (setting == "ASGD")
            return new ASGDOptimizer<double, Tensor<double>, Tensor<double>>(model,
                new ASGDOptimizerOptions<double, Tensor<double>, Tensor<double>> { MaxIterations = 1, BatchSize = 1, UseEarlyStopping = false });
        if (setting == "SGD")
            return new StochasticGradientDescentOptimizer<double, Tensor<double>, Tensor<double>>(model,
                new StochasticGradientDescentOptimizerOptions<double, Tensor<double>, Tensor<double>> { MaxIterations = 3, BatchSize = 2, UseEarlyStopping = false, Seed = 5 });
        if (setting == "GradientDescent")
            return new GradientDescentOptimizer<double, Tensor<double>, Tensor<double>>(model,
                new GradientDescentOptimizerOptions<double, Tensor<double>, Tensor<double>> { MaxIterations = 3, UseEarlyStopping = false, Seed = 5 });
        if (setting == "MiniBatch")
            return new MiniBatchGradientDescentOptimizer<double, Tensor<double>, Tensor<double>>(model,
                new MiniBatchGradientDescentOptions<double, Tensor<double>, Tensor<double>> { UseEarlyStopping = false, BatchSize = 2, Seed = 5 });
        if (setting == "RMSProp")
            return new RootMeanSquarePropagationOptimizer<double, Tensor<double>, Tensor<double>>(model,
                new RootMeanSquarePropagationOptimizerOptions<double, Tensor<double>, Tensor<double>> { MaxIterations = 3, BatchSize = 2, UseEarlyStopping = false, Seed = 5 });
        if (setting == "Nesterov")
            return new NesterovAcceleratedGradientOptimizer<double, Tensor<double>, Tensor<double>>(model,
                new NesterovAcceleratedGradientOptimizerOptions<double, Tensor<double>, Tensor<double>> { MaxIterations = 3, BatchSize = 2, UseEarlyStopping = false, Seed = 5 });
        if (setting == "LBFGS")
            return new LBFGSOptimizer<double, Tensor<double>, Tensor<double>>(model,
                new LBFGSOptimizerOptions<double, Tensor<double>, Tensor<double>> { MaxIterations = 1, UseEarlyStopping = false });
        if (setting == "Genetic")
            return new GeneticAlgorithmOptimizer<double, Tensor<double>, Tensor<double>>(model,
                new GeneticAlgorithmOptimizerOptions<double, Tensor<double>, Tensor<double>> { MaxIterations = 1, UseEarlyStopping = false });

        var options = new AdamOptimizerOptions<double, Tensor<double>, Tensor<double>>
        {
            MaxIterations = 1, BatchSize = 1, UseEarlyStopping = false, InitialLearningRate = 1e-3, Seed = 5,
        };
        if (setting == "L1") options.Regularization = new AiDotNet.Regularization.L1Regularization<double, Tensor<double>, Tensor<double>>();
        if (setting == "ByValue") options.EnableGradientClipping = true;
        if (setting == "ByValue") options.GradientClippingMethod = GradientClippingMethod.ByValue;
        if (setting == "Loss") options.LossFunction = new AiDotNet.LossFunctions.MeanAbsoluteErrorLoss<double>();
        return new AdamOptimizer<double, Tensor<double>, Tensor<double>>(model, options);
    }

    private static async Task OnCpu(Func<Task> test)
    {
        var previousEngine = AiDotNetEngine.Current;
        try
        {
            AiDotNetEngine.ResetToCpu();
            await test();
        }
        finally
        {
            AiDotNetEngine.Current = previousEngine;
        }
    }

    private static Tensor<double> Returns(int days, int assets, double mean)
    {
        var returns = new Tensor<double>(new[] { days, assets });
        for (int i = 0; i < returns.Length; i++) returns[i] = mean + 0.02 * Math.Sin(1.7 * i) + 0.01 * Math.Cos(0.31 * i);
        return returns;
    }
}
