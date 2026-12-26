using System;
using System.Linq;
using System.Reflection;
using System.Threading.Tasks;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.TextToSpeech.CodecBased;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Optimizers;

/// <summary>
/// A speech model that trains its networks in stages, or builds its optimizer on first use, must say which optimizer
/// steps before it has trained. The network default was reported instead, with another algorithm and rate.
/// </summary>
public class StageTrainingOptimizerTests
{
    /// <remarks>The small networks of the family tests train at a rate of their own, so the recipe's rate is read from the
    /// model's default options, and the optimizer must have the rate of the options its network was built with.</remarks>
    /// <param name="model">The model's name.</param>
    /// <param name="rate">The peak rate of its recipe; null for SPEAR-TTS, whose Adafactor sets the rate itself.</param>
    [Theory(Timeout = 300000)]
    [InlineData("Pheme", 5e-4)]
    [InlineData("SoundStorm", 3e-4)]
    [InlineData("SPEARTTS", null)]
    [InlineData("VALLE", 5e-4)]
    [InlineData("ChatTTS", 1e-4)]
    [InlineData("CSM", 5e-5)]
    [InlineData("Dia", 5e-5)]
    [InlineData("Zonos", 5e-5)]
    [InlineData("CosyVoice", 1e-3)]
    public async Task ResolveTrainingOptimizer_IsTheModelsRecipe(string model, double? rate)
    {
        await Task.Yield();
        using var network = Create(model);
        var optimizer = network.ResolveTrainingOptimizer();
        string kind = optimizer.GetType().Name.Split('`')[0].Replace("Optimizer", string.Empty);
        var declared = network.GetType().GetCustomAttributes<PaperOptimizerAttribute>(inherit: true).Select(recipe => recipe.Optimizer.ToString()).ToList();

        Assert.NotEmpty(declared);
        // ChatTTS's authors state no optimizer; its declaration names AdamW as the library's own choice.
        Assert.Contains(kind, declared.Select(name => name == nameof(OptimizerKind.Unspecified) ? "AdamW" : name));
        var settings = Assert.IsAssignableFrom<GradientBasedOptimizerOptions<float, Tensor<float>, Tensor<float>>>(optimizer.GetOptions());
        if (rate is { } expected)
        {
            var options = network.GetOptions();
            var defaults = Activator.CreateInstance(options.GetType()) ?? throw new MissingMethodException(options.GetType().Name, ".ctor");
            Assert.Equal(expected, LearningRate(defaults), 12);
            Assert.Equal(LearningRate(options), settings.InitialLearningRate, 12);
        }
        else Assert.True(Assert.IsType<AdafactorOptimizerOptions<float, Tensor<float>, Tensor<float>>>(settings).UseRelativeStepSize);
        Assert.Same(optimizer, network.ResolveTrainingOptimizer());
        Assert.Same(optimizer, network.ActiveStepOptimizer);
    }

    /// <summary>A loaded model trained on with the rate it had before it was loaded.</summary>
    [Fact(Timeout = 300000)]
    public async Task ZonosLoadedWithAnotherRate_TrainsWithIt()
    {
        await Task.Yield();
        using var saved = Create("Zonos");
        using var loaded = Create("Zonos");
        Assert.IsType<ZonosOptions>(saved.GetOptions()).LearningRate = 2e-5;
        var before = loaded.ResolveTrainingOptimizer();

        loaded.Deserialize(saved.Serialize());

        var after = Assert.IsAssignableFrom<GradientBasedOptimizerOptions<float, Tensor<float>, Tensor<float>>>(
            loaded.ResolveTrainingOptimizer().GetOptions());
        Assert.NotSame(before, loaded.ResolveTrainingOptimizer());
        Assert.Equal(2e-5, after.InitialLearningRate, 12);
    }

    /// <summary>
    /// The optimizers of the stages kept the rate the network had before it was loaded. Two networks that differ in nothing
    /// but the rate of the model they load must train to other weights in every stage.
    /// </summary>
    [Theory(Timeout = 600000)]
    [InlineData("Pheme")]
    [InlineData("SoundStorm")]
    [InlineData("SPEARTTS")]
    [InlineData("VALLE")]
    [InlineData("ChatTTS")]
    [InlineData("CSM")]
    [InlineData("Dia")]
    [InlineData("Zonos")]
    [InlineData("CosyVoice")]
    [InlineData("Chatterbox")]
    [InlineData("AudioLM")]
    public async Task ALoadedRate_TrainsEveryStage(string model)
    {
        await Task.Yield();
        PropertyInfo? stage;
        using (var sample = Create(model)) stage = sample.GetType().GetProperty("CurrentStage");
        var stages = stage is null ? new object?[] { null } : Enum.GetValues(stage.PropertyType).Cast<object?>().ToArray();
        foreach (object? current in stages)
        {
            float[] slow = TrainAfterLoading(model, stage, current, 1e-3), fast = TrainAfterLoading(model, stage, current, 2e-3);
            Assert.Equal(slow.Length, fast.Length);
            Assert.All(slow.Concat(fast), value => Assert.False(float.IsNaN(value) || float.IsInfinity(value)));
            Assert.False(slow.SequenceEqual(fast), $"{model}, stage {current}: the loaded learning rate does not reach the weights.");
        }
    }

    [Fact]
    public void AnotherStagesSetting_KeepsThisStagesOptimizer()
    {
        using var network = Create("Pheme");
        var options = (AiDotNet.TextToSpeech.CodecBased.PhemeOptions)network.GetOptions();
        var text = network.ResolveTrainingOptimizer();
        options.AcousticTrainingSteps++;
        Assert.Same(text, network.ResolveTrainingOptimizer());
        options.TextTrainingSteps++;
        Assert.NotSame(text, network.ResolveTrainingOptimizer());
    }

    [Fact]
    public void ARefusedSetting_LeavesTheStagesTrainingAsItWas()
    {
        float[] Weights(bool refuse)
        {
            using var network = Create("Pheme");
            var options = (AiDotNet.TextToSpeech.CodecBased.PhemeOptions)network.GetOptions();
            network.SetTrainingMode(true);
            Train(Fixture("Pheme"), network, steps: 3);
            if (refuse)
            {
                double rate = options.LearningRate;
                options.LearningRate = -1;
                Assert.ThrowsAny<Exception>(() => network.ResolveTrainingOptimizer());
                options.LearningRate = rate;
            }

            Train(Fixture("Pheme"), network, steps: 3);
            return network.GetParameterChunks().SelectMany(chunk => chunk.ToArray()).ToArray();
        }

        Assert.Equal(Weights(refuse: false), Weights(refuse: true));
    }

    [Fact]
    public void ResettingTheOptimizerState_ReachesTheStagesOptimizer()
    {
        using var network = Create("Pheme");
        var optimizer = Assert.IsAssignableFrom<AiDotNet.Optimizers.GradientBasedOptimizerBase<float, Tensor<float>, Tensor<float>>>(network.ResolveTrainingOptimizer());
        double start = optimizer.GetCurrentLearningRate();
        network.SetTrainingMode(true);
        Train(Fixture("Pheme"), network, steps: 2);
        Assert.NotEqual(start, optimizer.GetCurrentLearningRate());
        network.ResetBaseTrainOptimizerState();
        Assert.Equal(start, optimizer.GetCurrentLearningRate());
    }

    private static float[] TrainAfterLoading(string model, PropertyInfo? stage, object? current, double rate)
    {
        var fixture = Fixture(model);
        using var saved = Create(model);
        using var network = Create(model);
        SetRate(saved, rate);
        stage?.SetValue(network, current);
        // The optimizer of the old rate exists when the model is loaded.
        _ = network.ResolveTrainingOptimizer();
        Train(fixture, network, steps: 1);
        network.Deserialize(saved.Serialize());
        stage?.SetValue(network, current);
        network.SetTrainingMode(true);
        // The first step of a warm-up has the rate zero, and SoundStorm draws no masked position of the short sample in
        // the first three steps, so they have a loss of zero.
        Train(fixture, network, steps: 6);
        return network.GetParameterChunks().SelectMany(chunk => chunk.ToArray()).ToArray();
    }

    private static void SetRate(NeuralNetworkBase<float> network, double rate)
    {
        object options = network.GetOptions();
        (options.GetType().GetProperty("LearningRate") ?? throw new MissingMemberException(options.GetType().Name, "LearningRate")).SetValue(options, rate);
    }

    private static void Train(object fixture, NeuralNetworkBase<float> network, int steps)
    {
        var random = AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(11);
        object? Call(string name, params object[] arguments)
        {
            for (var type = fixture.GetType(); type is not null; type = type.BaseType)
            {
                var method = type.GetMethods(BindingFlags.Instance | BindingFlags.Static | BindingFlags.NonPublic | BindingFlags.Public | BindingFlags.DeclaredOnly)
                    .FirstOrDefault(m => m.Name == name && m.GetParameters().Length == arguments.Length
                        && m.GetParameters().Zip(arguments, (p, a) => p.ParameterType.IsInstanceOfType(a)).All(fits => fits));
                if (method is null) continue;
                try { return method.Invoke(fixture, arguments); }
                catch (TargetInvocationException error) when (error.InnerException is { } cause)
                {
                    System.Runtime.ExceptionServices.ExceptionDispatchInfo.Capture(cause).Throw();
                }
            }

            throw new MissingMethodException(fixture.GetType().Name, name);
        }

        var input = Assert.IsType<Tensor<float>>(Call("CreateRandomTensor", Call("get_EffectiveInputShape")!, random));
        var target = Assert.IsType<Tensor<float>>(Call("CreateLossCompatibleTarget", network, Call("get_ShapeCheckedOutputShape")!, random));
        // The vocoder stage trains on a recording and computes the pitch itself.
        if (network is AiDotNet.TextToSpeech.CodecBased.CosyVoiceBase<float> { CurrentStage: AiDotNet.TextToSpeech.CodecBased.CosyVoiceTrainingStage.Vocoder } vocoder)
        {
            var tone = Enumerable.Range(0, 30000).Select(i => (float)(0.3 * Math.Sin(2 * Math.PI * 220 * i / 22050))).ToArray();
            var recording = new AiDotNet.TextToSpeech.TtsTrainingSample<float>
            {
                Tokens = new Tensor<float>(new[] { 1 }), Audio = new Tensor<float>(tone, new[] { tone.Length }), CodecTokens = new Tensor<float>(new[] { 1 }),
            };
            for (int i = 0; i < steps; i++) vocoder.Train(recording);
            return;
        }

        for (int i = 0; i < steps; i++) Call("TrainOn", network, input, target);
    }

    private static double LearningRate(object options)
        => Assert.IsType<double>(options.GetType().GetProperty("LearningRate")?.GetValue(options));

    // The small network of the model's own generated family test.
    private static NeuralNetworkBase<float> Create(string model)
    {
        object fixture = Fixture(model);
        var create = fixture.GetType().GetMethod("CreateNetwork", BindingFlags.Instance | BindingFlags.NonPublic | BindingFlags.Public)
            ?? throw new MissingMethodException(fixture.GetType().Name, "CreateNetwork");
        var network = Assert.IsAssignableFrom<NeuralNetworkBase<float>>(create.Invoke(fixture, null));
        object options = network.GetOptions();
        // The family fixture leaves out the discriminators, which the vocoder stage trains with.
        if (options.GetType().GetProperty("IncludeDiscriminators") is not { } discriminators || Equals(discriminators.GetValue(options), true))
            return network;
        discriminators.SetValue(options, true);
        // Nor does it leave them enough samples: Chatterbox's 32 give no finite loss.
        var segment = options.GetType().GetProperty("VocoderSegmentLength")!;
        segment.SetValue(options, Math.Max(2048, (int)segment.GetValue(options)!));
        using (network)
        {
            var constructor = network.GetType().GetConstructors().Single(c => c.GetParameters() is { Length: >= 2 } p
                && p[0].ParameterType.IsInstanceOfType(network.Architecture) && p[1].ParameterType.IsInstanceOfType(options)
                && p.Skip(2).All(optional => optional.IsOptional));
            var arguments = constructor.GetParameters().Select((_, i) => i == 0 ? network.Architecture : i == 1 ? options : Type.Missing).ToArray();
            return (NeuralNetworkBase<float>)constructor.Invoke(BindingFlags.OptionalParamBinding, null, arguments, null);
        }
    }

    private static object Fixture(string model)
    {
        var fixture = typeof(StageTrainingOptimizerTests).Assembly.GetTypes()
            .Single(type => type.Name == model + "Tests" && type.Namespace?.Contains("ModelFamilyTests") == true && !type.IsAbstract);
        return Activator.CreateInstance(fixture) ?? throw new MissingMethodException(fixture.Name, ".ctor");
    }
}
