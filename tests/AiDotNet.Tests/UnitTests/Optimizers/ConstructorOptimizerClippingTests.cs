using System;
using System.Collections.Generic;
using System.Linq;
using System.Reflection;
using System.Threading;
using System.Threading.Tasks;
using AiDotNet.ComputerVision.Segmentation.Panoptic;
using AiDotNet.DistributedTraining;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.ComputerVision.Segmentation.Medical;
using AiDotNet.Finance.Forecasting.Foundation;
using AiDotNet.Models.Options;
using AiDotNet.NER.Options;
using AiDotNet.NER.SequenceLabeling;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Options;
using AiDotNet.Optimizers;
using AiDotNet.ReinforcementLearning.Agents;
using AiDotNet.ReinforcementLearning.Agents.A2C;
using AiDotNet.ReinforcementLearning.Agents.A3C;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Optimization;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Video.Enhancement;
using AiDotNet.Video.FrameInterpolation;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Optimizers;

/// <summary>
/// An optimizer handed to a network's constructor clips as its options say when the network trains through
/// <c>Train</c>. The network clips at norm 1 unless told otherwise, and that default used to override every looser
/// setting: <c>MaxGradientNorm</c> 5 and clipping switched off both trained at norm 1. One plain SGD step moves the
/// weights by the learning rate times the gradient it was given, so the move shows the norm that was applied.
/// </summary>
[Collection("FusedOptimizerGlobalState")]
public sealed class ConstructorOptimizerClippingTests : IDisposable
{
    private readonly IEngine _originalEngine = AiDotNetEngine.Current;

    public ConstructorOptimizerClippingTests() => AiDotNetEngine.Current = new CpuEngine();

    public void Dispose() => AiDotNetEngine.Current = _originalEngine;

    private const double LearningRate = 1e-6;
    private const double Tolerance = 1e-4;

    [Theory]
    [InlineData("feed-forward", true, StreamingTrainingMode.ForceOff)]
    [InlineData("feed-forward", false, StreamingTrainingMode.ForceOff)]
    [InlineData("feed-forward", false, StreamingTrainingMode.ForceOn)]
    [InlineData("MOMENT", true, StreamingTrainingMode.ForceOff)]
    [InlineData("MOMENT", false, StreamingTrainingMode.ForceOff)]
    public void Train_ClipsAtTheNormTheOptimizerStates(string model, bool compile, StreamingTrainingMode streaming)
    {
        double Applied(Action<StochasticGradientDescentOptimizerOptions<double, Tensor<double>, Tensor<double>>> configure)
            => AppliedNorm(model, configure, compile, streaming);

        double unclipped = Applied(o => o.EnableGradientClipping = false);
        Assert.True(unclipped > 10.0, $"The gradient's norm {unclipped:R} is too small for a clip at 5 to act.");
        AssertClose(unclipped, Applied(o => o.MaxGradientNorm = 1e9));

        // Looser than the network's default, equal to it, and tighter.
        AssertClose(5.0, Applied(o => o.MaxGradientNorm = 5.0));
        AssertClose(1.0, Applied(o => o.MaxGradientNorm = 1.0));
        AssertClose(0.1, Applied(o => o.MaxGradientNorm = 0.1));

        // Options that say nothing about clipping keep clipping at 1.
        AssertClose(1.0, Applied(_ => { }));
    }

    [Theory]
    [InlineData(true, 0.5, 0.5)]
    [InlineData(false, 0.5, 0.5)]
    [InlineData(true, 1.0, 1.0)] // equal to the default, but chosen
    [InlineData(false, 1.0, 1.0)]
    [InlineData(true, 8.0, 5.0)]
    [InlineData(false, 8.0, 5.0)]
    public void Train_AppliesTheSmallerNorm_WhenTheNetworksOptionsStateOneToo(bool compile, double networkNorm, double expected)
    {
        AssertClose(expected, AppliedNorm("feed-forward", o => o.MaxGradientNorm = 5.0, compile,
            StreamingTrainingMode.ForceOff, networkNorm: networkNorm));
    }

    /// <summary>An optimizer whose update reads the loss gets it from a streaming step, clipped or not.</summary>
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void StreamingStep_HandsTheOptimizerItsLoss(bool clips)
    {
        var optimizer = new LossReadingSgd(new StochasticGradientDescentOptimizerOptions<double, Tensor<double>, Tensor<double>>
        {
            InitialLearningRate = LearningRate, UseAdaptiveLearningRate = false, EnableGradientClipping = clips,
        });
        using var network = new FeedForwardNeuralNetwork<double>(
            new NeuralNetworkArchitecture<double>(
                inputType: InputType.OneDimensional, taskType: NeuralNetworkTaskType.Regression,
                complexity: NetworkComplexity.Simple, inputSize: 3, outputSize: 1),
            optimizer: optimizer, options: new FeedForwardNeuralNetworkOptions { Seed = 7 });
        network.StreamingTraining = StreamingTrainingMode.ForceOn;

        network.Train(new Tensor<double>(new[] { 1, 3 }, new Vector<double>(new[] { 1.0, 2.0, 3.0 })),
            new Tensor<double>(new[] { 1, 1 }, new Vector<double>(new[] { 50.0 })));

        Assert.NotEmpty(optimizer.Losses);
        Assert.All(optimizer.Losses, loss => Assert.Equal(network.GetLastLoss(), loss));
        Assert.True(network.GetLastLoss() > 1.0);
    }

    private sealed class LossReadingSgd : StochasticGradientDescentOptimizer<double, Tensor<double>, Tensor<double>>
    {
        public LossReadingSgd(StochasticGradientDescentOptimizerOptions<double, Tensor<double>, Tensor<double>> options)
            : base(null, options)
        {
        }

        public List<double> Losses { get; } = new();

        protected override void StepCore(TapeStepContext<double> context)
        {
            Losses.Add(context.Loss);
            base.StepCore(context);
        }
    }

    /// <summary>
    /// Every way to copy options, for every options type that has the shared norm. A copy that marks an untouched norm as
    /// assigned would make the network clip at 1 whatever its optimizer states, and one that drops an assigned norm would
    /// train at another than the one chosen.
    /// </summary>
    [Fact]
    public void EveryCopyOfOptions_RemembersWhetherTheNormWasAssigned()
    {
        var types = typeof(NeuralNetworkOptions).Assembly.GetTypes()
            .Where(type => type is { IsClass: true, IsAbstract: false } && typeof(NeuralNetworkOptions).IsAssignableFrom(type))
            .Where(type => type.GetGenericArguments().Length < 2)
            .Select(type => type.IsGenericTypeDefinition ? type.MakeGenericType(typeof(double)) : type)
            .Where(type => type.GetConstructor(Type.EmptyTypes) is not null && SharedNorm(type) is not null)
            .ToList();
        Assert.True(types.Count > 100, $"Only {types.Count} options types were found.");

        var wrong = new List<string>();
        foreach (var type in types)
        {
            var untouched = Create(type);
            var assigned = Create(type);
            var chosen = Create(type);
            SharedNorm(type)!.SetValue(assigned, 1.0);
            SharedNorm(type)!.SetValue(chosen, 0.25);
            foreach (var (way, copy) in Copies(untouched))
                if (copy.MaxGradNormWasSet != untouched.MaxGradNormWasSet) wrong.Add($"{type.Name}, {way}, untouched");
            foreach (var (way, copy) in Copies(assigned))
                if (!copy.MaxGradNormWasSet) wrong.Add($"{type.Name}, {way}, assigned");
            foreach (var (way, copy) in Copies(chosen))
                if (!Equals(SharedNorm(type)!.GetValue(copy), 0.25)) wrong.Add($"{type.Name}, {way}, chosen");
        }

        Assert.True(wrong.Count == 0, string.Join(Environment.NewLine, wrong));
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void ODISE_HandsItsInnerOptions_WhetherTheNormWasAssigned(bool assigned)
    {
        var options = new ODISEOptions();
        if (assigned) options.MaxGradNorm = 1.0;
        Assert.Equal(assigned, ODISE<double>.SegmentationOptions(options).MaxGradNormWasSet);
    }

    /// <summary>A copy constructor that forgets a setting hands the model a default, or a size of zero.</summary>
    [Fact]
    public void EveryCopyConstructorOfOptions_KeepsEverySetting()
    {
        var copied = 0;
        var wrong = new List<string>();
        foreach (var type in typeof(NeuralNetworkOptions).Assembly.GetTypes()
            .Where(type => type is { IsClass: true, IsAbstract: false } && typeof(ModelOptions).IsAssignableFrom(type))
            .Where(type => type.GetGenericArguments().Length < 2)
            .Select(type => type.IsGenericTypeDefinition ? type.MakeGenericType(typeof(double)) : type)
            .Where(type => typeof(NeuralNetworkOptions).IsAssignableFrom(type)
                || typeof(TimeSeriesRegressionOptions<double>).IsAssignableFrom(type)
                || typeof(ReinforcementLearningOptions<double>).IsAssignableFrom(type))
            .Where(type => type.GetConstructor(Type.EmptyTypes) is not null))
        {
            if (type.GetConstructor(new[] { type }) is not { } copyConstructor) continue;
            copied++;
            foreach (var property in type.GetProperties().Where(p => p.CanRead && p.SetMethod is { IsPublic: true } && p.GetIndexParameters().Length == 0))
            {
                var source = Assert.IsAssignableFrom<ModelOptions>(Activator.CreateInstance(type));
                if (Changed(property.PropertyType, property.GetValue(source)) is not { } value) continue;
                property.SetValue(source, value);
                var copy = copyConstructor.Invoke(new object[] { source });
                if (!Equals(property.GetValue(source), property.GetValue(copy))) wrong.Add($"{type.Name}.{property.Name}");
            }
        }

        Assert.True(copied > 100, $"Only {copied} copy constructors were found.");
        Assert.True(wrong.Count == 0, string.Join(Environment.NewLine, wrong));
    }

    /// <summary>Another value of a simple type, or null for the types this test leaves out.</summary>
    private static object? Changed(Type type, object? value)
    {
        var plain = Nullable.GetUnderlyingType(type) ?? type;
        if (plain == typeof(bool)) return !(value as bool? ?? false);
        if (plain == typeof(int)) return (value as int? ?? 0) + 1;
        if (plain == typeof(long)) return (value as long? ?? 0) + 1;
        if (plain == typeof(double)) return (value as double? ?? 0) + 0.125;
        if (plain == typeof(string)) return value + "x";
        return plain.IsEnum ? Enum.GetValues(plain).Cast<object>().FirstOrDefault(other => !other.Equals(value)) : null;
    }

    private static NeuralNetworkOptions Create(Type type)
        => Assert.IsAssignableFrom<NeuralNetworkOptions>(Activator.CreateInstance(type));

    /// <summary>The norm that remembers its assignment; some options types declare their own instead.</summary>
    private static PropertyInfo? SharedNorm(Type type)
    {
        var norm = type.GetProperties().FirstOrDefault(property => property.Name == "MaxGradNorm");
        return norm?.DeclaringType == typeof(ModelHyperparameterOptions) || norm?.DeclaringType == typeof(NeuralNetworkDefaultOptions)
            ? norm : null;
    }

    private static IEnumerable<(string Way, NeuralNetworkOptions Copy)> Copies(NeuralNetworkOptions source)
    {
        var type = source.GetType();
        yield return ("configuration copy", (NeuralNetworkOptions)AiDotNet.Models.CloneEngine.CopyConfiguration(source));
        if (type.GetConstructor(new[] { type }) is { } copyConstructor)
            yield return ("copy constructor", (NeuralNetworkOptions)copyConstructor.Invoke(new object[] { source }));
        if (type.GetMethod("Clone", Type.EmptyTypes) is { } clone && clone.Invoke(source, null) is NeuralNetworkOptions cloned)
            yield return ("Clone", cloned);
    }

    /// <summary>
    /// SwinUNETR is copied with the options it was built with and then takes its current ones, and a file holds every
    /// option's value. Either way each option is assigned, which must not turn the untouched default into a choice.
    /// </summary>
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void CopiedAndReloadedNetworks_RememberWhetherTheNormWasAssigned(bool assigned)
    {
        var options = new SwinUNETROptions { NumClasses = 2, ModelSize = SwinUNETRModelSize.Tiny, SpatialDimensions = 2 };
        if (assigned) options.MaxGradNorm = 1.0;
        using var network = new SwinUNETR<double>(new NeuralNetworkArchitecture<double>(
            InputType.ThreeDimensional, NeuralNetworkTaskType.ImageSegmentation,
            inputHeight: 32, inputWidth: 32, inputDepth: 1, outputSize: 2), options: options);
        using var copy = Assert.IsType<SwinUNETR<double>>(network.Clone());
        Assert.Equal(assigned, NormWasSet(network));
        Assert.Equal(assigned, NormWasSet(copy));

        var plainOptions = new FeedForwardNeuralNetworkOptions();
        if (assigned) plainOptions.MaxGradNorm = 1.0;
        using var plain = new FeedForwardNeuralNetwork<double>(new NeuralNetworkArchitecture<double>(
            inputType: InputType.OneDimensional, taskType: NeuralNetworkTaskType.Regression,
            complexity: NetworkComplexity.Simple, inputSize: 12, outputSize: 1), options: plainOptions);
        plain.Predict(new Tensor<double>(new[] { 1, 12 }));
        byte[] saved = plain.Serialize();
        using var file = new System.IO.MemoryStream(saved, writable: false);
        using var reloaded = Assert.IsType<FeedForwardNeuralNetwork<double>>(
            ModelTypeRegistry.CreateInstance<double>(plain.GetType(), file));
        Assert.Equal(assigned, NormWasSet(plain));
        Assert.Equal(assigned, NormWasSet(reloaded));
        reloaded.Deserialize(saved);
        Assert.Equal(assigned, NormWasSet(reloaded));
    }

    private static bool NormWasSet(NeuralNetworkBase<double> network)
        => Assert.IsAssignableFrom<NeuralNetworkOptions>(network.GetOptions()).MaxGradNormWasSet;

    [Fact(Timeout = 120000)]
    public async Task ShardedTraining_ClipsByTheNormOfAllTheGradients()
    {
        // Each process updates its own part of the weights. Clipping a part by its own norm would let the whole move by
        // more than 5, by up to 5 times the root of the number of processes.
        const int processes = 2;
        string group = "sharded_clip_" + Guid.NewGuid().ToString("N");
        var norms = await Task.WhenAll(Enumerable.Range(0, processes).Select(rank => Task.Factory.StartNew(
            () => ShardedNorm(rank, processes, group), CancellationToken.None, TaskCreationOptions.LongRunning,
            TaskScheduler.Default)));
        Assert.All(norms, norm => AssertClose(5.0, norm));
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void Train_KeepsTheOptimizersNorm_AfterTheOptimizerIsAttachedToTheNetwork(bool compile)
    {
        AssertClose(5.0, AppliedNorm("feed-forward", o => o.MaxGradientNorm = 5.0, compile,
            StreamingTrainingMode.ForceOff, attach: true));
    }

    /// <summary>
    /// An optimizer the model builds for itself counts as much as one the caller hands over: a BiLSTM-CRF's own descent
    /// steps clip at 5, as in its paper, on its CRF objective and on the plain loss.
    /// </summary>
    [Theory]
    [InlineData(true, true)]
    [InlineData(true, false)]
    [InlineData(false, true)]
    [InlineData(false, false)]
    public void Train_ClipsAtTheNormOfTheOptimizerTheModelBuilt(bool useCrf, bool compile)
    {
        var originalOptions = TensorCodecOptions.Current;
        try
        {
            TensorCodecOptions.SetCurrent(new TensorCodecOptions { EnableCompilation = compile });
            using var network = new BiLSTMCRF<double>(
                new NeuralNetworkArchitecture<double>(InputType.TwoDimensional, NeuralNetworkTaskType.SequenceClassification,
                    inputHeight: 8, inputWidth: 6, outputSize: 5),
                new BiLSTMCRFOptions
                {
                    EmbeddingDimension = 6, HiddenDimension = 8, NumLSTMLayers = 1, NumLabels = 5, MaxSequenceLength = 8,
                    LabelNames = new[] { "O", "A", "B", "C", "D" }, DropoutRate = 0.0, UseCRF = useCrf, LearningRate = LearningRate, Seed = 7,
                });
            var tokens = new Tensor<double>(new[] { 8, 6 });
            var labels = new Tensor<double>(new[] { 8 });
            for (int i = 0; i < tokens.Length; i++) tokens.SetFlat(i, 200.0 * Math.Sin(1.7 * i));
            for (int i = 0; i < labels.Length; i++) labels.SetFlat(i, i % 5);

            network.Predict(tokens);
            var before = network.GetParameters().ToArray();
            network.Train(tokens, labels);
            var after = network.GetParameters().ToArray();
            double applied = Math.Sqrt(before.Zip(after, (x, y) => (y - x) * (y - x)).Sum()) / LearningRate;
            // Without the CRF the gradient is smaller than 5, so the optimizer leaves it as it is. The network's own clip
            // would have cut it to 1.
            if (useCrf) AssertClose(5.0, applied);
            else Assert.InRange(applied, 1.5, 5.0);
        }
        finally
        {
            TensorCodecOptions.SetCurrent(originalOptions);
        }
    }

    /// <summary>
    /// The clip norm the paper's training code uses, 0 for none: 5 in Lample et al. 2016 and Ma and Hovy 2016, none in the
    /// released BasicVSR and IFRNet training code. These models used to train at the network's default of 1.
    /// </summary>
    [Fact]
    public void ModelsTrainAtTheNormOfTheirPaper()
    {
        var tokens = new NeuralNetworkArchitecture<double>(
            InputType.TwoDimensional, NeuralNetworkTaskType.SequenceClassification, inputHeight: 8, inputWidth: 100, outputSize: 9);
        var frames = new NeuralNetworkArchitecture<double>(
            InputType.ThreeDimensional, NeuralNetworkTaskType.Regression, inputHeight: 64, inputWidth: 64, inputDepth: 3, outputSize: 3);
        Assert.Equal(5.0, StepNorm(new BiLSTMCRF<double>(tokens)));
        Assert.Equal(5.0, StepNorm(new CNNBiLSTMCRF<double>(tokens)));
        Assert.Equal(5.0, StepNorm(new LSTMCRF<double>(tokens)));
        Assert.Equal(0.0, StepNorm(new BasicVSR<double>(frames)));
        Assert.Equal(0.0, StepNorm(new IFRNet<double>(frames)));
    }

    /// <summary>
    /// The policy clips as the value network does: at 0.5 in openai/baselines' A2C, and at the library's norm in A3C, whose
    /// paper clips without naming one. Only the value networks used to clip.
    /// </summary>
    [Fact]
    public void ActorCriticAgents_ClipTheirPolicyNetwork()
    {
        var a2c = new A2CAgent<double>(new A2COptions<double>
        {
            StateSize = 3, ActionSize = 2, PolicyHiddenLayers = new List<int> { 4 }, ValueHiddenLayers = new List<int> { 4 },
        });
        var a3c = new A3CAgent<double>(new A3COptions<double>
        {
            StateSize = 3, ActionSize = 2, PolicyHiddenLayers = new List<int> { 4 }, ValueHiddenLayers = new List<int> { 4 },
        });

        // The policy steps with the optimizer the agent gave to its constructor, whose own norm is 0.5.
        var policy = Assert.IsAssignableFrom<GradientBasedOptimizerBase<double, Tensor<double>, Tensor<double>>>(
            Network(a2c, "_policyNetwork").ResolveTrainingOptimizer());
        Assert.Equal(0.5, policy.TapeStepGradientClipNorm);
        Assert.Equal(0.5, StepNorm(Network(a2c, "_policyNetwork")));
        Assert.Equal(1.0, StepNorm(Network(a3c, "_globalPolicyNetwork")));
    }

    private static NeuralNetworkBase<double> Network(object agent, string field)
        => Assert.IsAssignableFrom<NeuralNetworkBase<double>>(
            agent.GetType().GetField(field, BindingFlags.Instance | BindingFlags.NonPublic)?.GetValue(agent));

    // The network's clip and the optimizer's both act, so the tighter one holds.
    private static double StepNorm(NeuralNetworkBase<double> network)
    {
        using (network)
        {
            var optimizer = Assert.IsAssignableFrom<GradientBasedOptimizerBase<double, Tensor<double>, Tensor<double>>>(
                network.ResolveTrainingOptimizer());
            double[] norms = { network.StepMaxGradNorm(optimizer), optimizer.TapeStepGradientClipNorm };
            return norms.Where(norm => norm > 0.0).DefaultIfEmpty(0.0).Min();
        }
    }

    private static double ShardedNorm(int rank, int processes, string group)
    {
        var backend = new InMemoryCommunicationBackend<double>(rank, processes, group);
        backend.Initialize();
        try
        {
            using var coordinator = new DistributedTapeCoordinator<double>(backend, DistributedStrategy.ZeRO2);
            return AppliedNorm("feed-forward", o => o.MaxGradientNorm = 5.0, compile: false,
                StreamingTrainingMode.ForceOff, coordinator: coordinator);
        }
        finally
        {
            backend.Shutdown();
        }
    }

    private static void AssertClose(double expected, double actual)
        => Assert.True(Math.Abs(actual - expected) <= Tolerance * expected, $"expected norm {expected:R}, applied {actual:R}");

    private static double AppliedNorm(
        string model,
        Action<StochasticGradientDescentOptimizerOptions<double, Tensor<double>, Tensor<double>>> configure,
        bool compile, StreamingTrainingMode streaming, double? networkNorm = null, bool attach = false,
        DistributedTapeCoordinator<double>? coordinator = null)
    {
        var originalOptions = TensorCodecOptions.Current;
        try
        {
            TensorCodecOptions.SetCurrent(new TensorCodecOptions { EnableCompilation = compile });

            var options = new StochasticGradientDescentOptimizerOptions<double, Tensor<double>, Tensor<double>>
            {
                InitialLearningRate = LearningRate,
                UseAdaptiveLearningRate = false,
            };
            configure(options);
            var optimizer = new StochasticGradientDescentOptimizer<double, Tensor<double>, Tensor<double>>(null, options);
            var architecture = new NeuralNetworkArchitecture<double>(
                inputType: InputType.OneDimensional, taskType: NeuralNetworkTaskType.Regression,
                complexity: NetworkComplexity.Simple, inputSize: 12, outputSize: 1);

            bool forecaster = model == "MOMENT";
            var networkOptions = new FeedForwardNeuralNetworkOptions { Seed = 7 };
            if (networkNorm is { } norm) networkOptions.MaxGradNorm = norm;
            using NeuralNetworkBase<double> network = forecaster
                ? new MOMENT<double>(architecture, optimizer: optimizer, options: new MOMENTOptions<double>
                {
                    ContextLength = 12, ForecastHorizon = 1, PatchLength = 4, HiddenDimension = 16, NumLayers = 1,
                    NumHeads = 2, IntermediateSize = 32, DropoutRate = 0.0, NumFeatures = 1, Seed = 7,
                })
                : new FeedForwardNeuralNetwork<double>(architecture, optimizer: optimizer, options: networkOptions);
            network.StreamingTraining = streaming;
            if (attach) optimizer.SetModel(network);

            const int rows = 8;
            var input = new Tensor<double>(forecaster ? new[] { rows, 12, 1 } : new[] { rows, 12 });
            var target = new Tensor<double>(new[] { rows, 1 });
            for (int i = 0; i < input.Length; i++) input.SetFlat(i, 50.0 + 20.0 * Math.Sin(1.7 * i));
            for (int i = 0; i < rows; i++) target.SetFlat(i, 300.0 + 10.0 * i);

            network.Predict(input);
            if (coordinator is not null) network.DistributedCoordinator = coordinator;
            var before = network.GetParameters().ToArray();
            network.Train(input, target);
            var after = network.GetParameters().ToArray();
            string route = streaming == StreamingTrainingMode.ForceOn ? "memory-bounded streaming (optimizer-in-backward)"
                : compile ? "compiled fused plan" : "eager tape";
            Assert.True(network.LastTrainingRoute == route,
                $"Expected '{route}', took '{network.LastTrainingRoute}' ({network.LastFusedGateMissReason}).");

            double squared = 0.0;
            for (int i = 0; i < before.Length; i++)
                squared += (after[i] - before[i]) * (after[i] - before[i]);
            return Math.Sqrt(squared) / LearningRate;
        }
        finally
        {
            TensorCodecOptions.SetCurrent(originalOptions);
        }
    }
}
