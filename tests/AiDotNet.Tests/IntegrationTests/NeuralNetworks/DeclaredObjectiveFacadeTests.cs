using System;
using System.Linq;
using System.Reflection;
using System.Threading.Tasks;
using AiDotNet.Data.Loaders;
using AiDotNet.Enums;
using AiDotNet.Finance.Forecasting.Foundation;
using AiDotNet.Finance.Forecasting.Neural;
using AiDotNet.Finance.Portfolio;
using AiDotNet.Models.Options;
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
    private static NeuralNetworkArchitecture<double> Series(int inputs, int outputs)
        => new(InputType.OneDimensional, NeuralNetworkTaskType.Regression, inputSize: inputs, outputSize: outputs);

    private static NeuralNetworkArchitecture<double> Clip(int frames, int size)
        => new(InputType.FourDimensional, NeuralNetworkTaskType.Regression, inputFrames: frames, inputDepth: 3,
            inputHeight: size, inputWidth: size, outputSize: 4);

    private static readonly string[] Names =
    {
        "CCDM", "TEST", "TFC", "TSDiff", "TimeDiff", "DeepAR", "DeepFactor", "DeepState", "MQCNN",
        "CSDI", "ChronosBolt", "LLMTime", "LagLlama", "MOIRAI", "TS2Vec", "TimesFM", "TinyTimeMixers",
        "FloRNN", "ShiftNet", "UDVD",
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
        "CSDI" => (new CSDI<double>(Series(16, 16), new CSDIOptions<double>
        {
            SequenceLength = 16, HiddenDimension = 8, NumResidualLayers = 1, NumDiffusionSteps = 5, NumSamples = 2, NumHeads = 2,
            TimeEmbeddingDim = 8, FeatureEmbeddingDim = 4, DropoutRate = 0.0, Seed = 42,
        }), new[] { 16, 1 }, new[] { 16 }),
        "ChronosBolt" => (new ChronosBolt<double>(Series(16, 4), new ChronosBoltOptions<double>
        {
            ContextLength = 16, ForecastHorizon = 4, PatchLength = 4, EncoderHiddenDim = 8, DecoderHiddenDim = 8,
            NumEncoderLayers = 1, NumDecoderLayers = 1, NumHeads = 2, DropoutRate = 0.0, Seed = 42,
        }), new[] { 16, 1 }, new[] { 4 }),
        "LLMTime" => (new LLMTime<double>(Series(8, 2), new LLMTimeOptions<double>
        {
            ContextLength = 8, ForecastHorizon = 2, HiddenDimension = 16, NumLayers = 1, NumHeads = 2, NumDecimalPlaces = 1,
            NumSamples = 2, DropoutRate = 0.0, Seed = 42,
        }), new[] { 8, 1 }, new[] { 2 }),
        "LagLlama" => (new LagLlama<double>(Series(16, 4), new LagLlamaOptions<double>
        {
            ContextLength = 16, ForecastHorizon = 4, HiddenDimension = 8, NumLayers = 1, NumHeads = 2, IntermediateSize = 8,
            LagIndices = new[] { 1, 3 }, DropoutRate = 0.0, Seed = 42,
        }), new[] { 16, 1 }, new[] { 4 }),
        "MOIRAI" => (new MOIRAI<double>(Series(16, 4), new MOIRAIOptions<double>
        {
            ContextLength = 16, ForecastHorizon = 4, HiddenDimension = 8, NumLayers = 1, NumHeads = 2, IntermediateSize = 8,
            PatchSize = 4, PatchSizes = new[] { 4 }, MaskRatio = 0, DropoutRate = 0.0, Seed = 42,
        }), new[] { 16, 1 }, new[] { 4 }),
        "TS2Vec" => (new TS2Vec<double>(Series(16, 4), new TS2VecOptions<double>
        {
            ContextLength = 16, ForecastHorizon = 4, HiddenDimension = 6, OutputDimension = 8, NumLayers = 2, DropoutRate = 0.0,
            Seed = 42,
        }), new[] { 16, 1 }, new[] { 4 }),
        "TimesFM" => (new TimesFM<double>(Series(16, 4), new TimesFMOptions<double>
        {
            ContextLength = 16, ForecastHorizon = 4, PatchLength = 4, OutputPatchLength = 4, HiddenDimension = 8, NumLayers = 1,
            NumHeads = 2, NumQuantiles = 9, QuantileHeadDimension = 16, DropoutRate = 0.0, Seed = 42,
        }), new[] { 16, 1 }, new[] { 4 }),
        "TinyTimeMixers" => (new TinyTimeMixers<double>(Series(16, 4), new TinyTimeMixersOptions<double>
        {
            ContextLength = 16, ForecastHorizon = 4, PatchLength = 4, HiddenDimension = 8, NumMixerLayers = 1, ExpansionFactor = 2,
            QuantileLevels = new[] { 0.1, 0.5, 0.9 }, DropoutRate = 0.0, Seed = 42,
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

    private static AdamOptimizer<double, Tensor<double>, Tensor<double>> Optimizer(NeuralNetworkBase<double> model)
        => new(model, new AdamOptimizerOptions<double, Tensor<double>, Tensor<double>>
        {
            MaxIterations = 1, BatchSize = 1, UseEarlyStopping = false, InitialLearningRate = 1e-3, Seed = 5,
        });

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

            var optimizer = Optimizer(built);
            await new AiModelBuilder<double, Tensor<double>, Tensor<double>>()
                .ConfigureModel(built)
                .ConfigureOptimizer(optimizer)
                .ConfigureDataLoader(DataLoaders.FromTensors(Repeated(rows, inputShape, 0.0), Repeated(rows, targetShape, 0.4)))
                .BuildAsync();
            Assert.True(optimizer.ModelOwnStepCount > 0, $"the declared objective was not trained: {optimizer.LastModelStepDeclineReason}");

            direct.SetBaseTrainOptimizer(Optimizer(direct));
            for (int step = 0; step < optimizer.ModelOwnStepCount; step++) direct.Train(x, y);

            AssertSameTraining(start, direct, built);
        }
        finally
        {
            AiDotNetEngine.Current = previousEngine;
        }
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

            Assert.True(built.TryTrainStepWithOptimizer(window, holding, Optimizer(built), out string? reason), reason);
            direct.SetBaseTrainOptimizer(Optimizer(direct));
            direct.Train(window, holding);
            AssertSameTraining(start, direct, built);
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
