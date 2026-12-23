using System;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet.Enums;
using AiDotNet.NeuralNetworks;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.TextToSpeech;
using AiDotNet.TextToSpeech.FlowDiffusion;
using Xunit;

namespace AiDotNet.Tests.TextToSpeech;

/// <summary>
/// E2 TTS and F5-TTS train and sample as their papers specify (Eskimez et al. 2024; Chen et al. 2024): characters padded
/// with filler tokens, the text-guided infilling flow-matching loss over a masked span, classifier-free guidance and
/// sway-sampled Euler steps, with a voice prompt prefixing the condition and the text.
/// </summary>
/// <remarks>
/// Before this change both were declared codec language models; neither had a flow-matching objective or sampler, and
/// synthesis ran their layer stacks once.
/// </remarks>
public class FlowMatchingInfillingPaperTests
{
    private const int MelBins = 8;

    private static NeuralNetworkArchitecture<double> Architecture() =>
        new(InputType.OneDimensional, NeuralNetworkTaskType.Regression, inputSize: 8, outputSize: MelBins) { RandomSeed = 11 };

    private static F5TTS<double> CreateF5() => new(Architecture(), new F5TTSOptions
    {
        HiddenDim = 16, NumHeads = 2, HeadDim = 8, NumLayers = 2, TextDim = 8, TextConvLayers = 1, VocabSize = 32,
        MelChannels = MelBins, DropoutRate = 0.0, NumFunctionEvaluations = 4,
    }, new AiDotNet.Optimizers.AdamOptimizer<double, Tensor<double>, Tensor<double>>(null));

    private static E2TTS<double> CreateE2() => new(Architecture(), new E2TTSOptions
    {
        HiddenDim = 16, NumHeads = 2, HeadDim = 8, NumLayers = 2, VocabSize = 32, MelChannels = MelBins, DropoutRate = 0.0,
        NumFunctionEvaluations = 4,
    }, new AiDotNet.Optimizers.AdamOptimizer<double, Tensor<double>, Tensor<double>>(null));

    /// <summary>F5-TTS v1's <c>text_mask_padding</c>: the frames after the text are zero, also when guidance drops the text.</summary>
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void TextMaskPadding_KeepsTheFillerFramesAtZero(bool drop)
    {
        var tokens = new Tensor<double>(new[] { 1.0, 2.0, 3.0 }, new[] { 3 });
        double[] Encode(bool mask, int frames)
        {
            var layers = new System.Collections.Generic.List<AiDotNet.NeuralNetworks.Layers.LayerBase<double>>();
            var text = new FlowTextEmbedding<double>(AiDotNet.Tensors.Engines.AiDotNetEngine.Current, layers, 5, 4, 2, 2, mask);
            // The same weights in every encoder.
            var random = new Random(5);
            _ = text.Forward(tokens, frames, drop);
            foreach (var layer in layers)
                layer.SetParameters(new Vector<double>(Enumerable.Range(0, layer.GetParameters().Length).Select(_ => random.NextDouble() - 0.5).ToArray()));
            return text.Forward(tokens, frames, drop).ToArray();
        }
        var masked = Encode(true, 7);
        var open = Encode(false, 7);
        Assert.All(masked.Skip(3 * 4), value => Assert.Equal(0.0, value));
        Assert.Contains(open.Skip(3 * 4), value => Math.Abs(value) > 1e-9);
        Assert.Contains(masked.Take(3 * 4), value => Math.Abs(value) > 1e-9);
        // Text that fills every frame has nothing to mask.
        Assert.Equal(Encode(false, 3), Encode(true, 3));
    }

    private static (Tensor<double> Tokens, Tensor<double> Mel) Example()
    {
        var tokens = new Tensor<double>(new[] { 5 });
        for (int i = 0; i < 5; i++) tokens[i] = 3 + i * 5;
        var mel = new Tensor<double>(new[] { 16, MelBins });
        for (int f = 0; f < 16; f++)
            for (int c = 0; c < MelBins; c++) mel[f, c] = Math.Sin(0.4 * f + 0.3 * c);
        return (tokens, mel);
    }

    private static double Objective(TtsModelBase<double> model, Tensor<double> tokens, Tensor<double> mel)
        => ((AiDotNet.Interfaces.ITrainingObjectiveProvider<double>)model).EvaluateTrainingObjective(tokens, mel);

    [Fact(Timeout = 240000)]
    public async Task F5_Training_ReducesTheInfillingObjective()
    {
        await Task.Yield();
        var model = CreateF5();
        var (tokens, mel) = Example();
        double before = Objective(model, tokens, mel);
        for (int i = 0; i < 40; i++) model.Train(tokens, mel);
        double after = Objective(model, tokens, mel);
        Assert.True(after < before, $"Objective did not fall ({before} -> {after}).");
    }

    [Fact(Timeout = 240000)]
    public async Task E2_Training_ReducesTheInfillingObjective()
    {
        await Task.Yield();
        var model = CreateE2();
        var (tokens, mel) = Example();
        double before = Objective(model, tokens, mel);
        for (int i = 0; i < 40; i++) model.Train(tokens, mel);
        double after = Objective(model, tokens, mel);
        Assert.True(after < before, $"Objective did not fall ({before} -> {after}).");
    }

    /// <summary>The released trainer keeps <c>ema_pytorch.EMA</c> of the weights and synthesizes with it. The decays at steps
    /// 4, 6 and 8 are that package's (0.8.5) for <c>update_after_step=2, update_every=2</c>.</summary>
    [Theory(Timeout = 240000)]
    [InlineData(true)]
    [InlineData(false)]
    public async Task Synthesis_UsesTheAveragedWeights(bool f5)
    {
        await Task.Yield();
        TtsModelBase<double> Create(double decay, int after = 2) => f5
            ? new F5TTS<double>(Architecture(), new F5TTSOptions
            {
                HiddenDim = 16, NumHeads = 2, HeadDim = 8, NumLayers = 2, TextDim = 8, TextConvLayers = 1, VocabSize = 32, MelChannels = MelBins,
                DropoutRate = 0.0, NumFunctionEvaluations = 4, EmaDecay = decay, EmaUpdateEvery = 2, EmaUpdateAfterStep = after,
            }, new AiDotNet.Optimizers.AdamOptimizer<double, Tensor<double>, Tensor<double>>(null))
            : new E2TTS<double>(Architecture(), new E2TTSOptions
            {
                HiddenDim = 16, NumHeads = 2, HeadDim = 8, NumLayers = 2, VocabSize = 32, MelChannels = MelBins, DropoutRate = 0.0,
                NumFunctionEvaluations = 4, EmaDecay = decay, EmaUpdateEvery = 2, EmaUpdateAfterStep = after,
            }, new AiDotNet.Optimizers.AdamOptimizer<double, Tensor<double>, Tensor<double>>(null));

        var model = Create(0.9999);
        var (tokens, mel) = Example();
        double[]? average = null;
        for (int step = 0; step < 9; step++)
        {
            model.Train(tokens, mel);
            if (step is not (4 or 6 or 8)) continue;
            double decay = step == 4 ? 0.5192501432 : step == 6 ? 0.6580048106 : 0.7267241167;
            var weights = model.GetParameters().ToArray();
            average = average is null ? weights : average.Zip(weights, (a, w) => decay * a + (1 - decay) * w).ToArray();
        }
        if (average is null) throw new InvalidOperationException("No average was taken.");
        var trained = model.GetParameters();
        var spoken = model.Synthesize("hello").ToArray();
        Assert.Equal(trained.ToArray(), model.GetParameters().ToArray());

        var expected = Create(0);
        _ = expected.Synthesize("hello");
        expected.SetParameters(new Vector<double>(average));
        var reference = expected.Synthesize("hello").ToArray();
        for (int i = 0; i < reference.Length; i++) Assert.Equal(reference[i], spoken[i], 6);

        // The average travels with a saved model.
        var loaded = Create(0.9999);
        loaded.Deserialize(model.Serialize());
        Assert.Equal(spoken, loaded.Synthesize("hello").ToArray());

        // Weights set from outside replace it, and before it starts the trained weights speak.
        expected.SetParameters(trained);
        var online = expected.Synthesize("hello").ToArray();
        Assert.Contains(Enumerable.Range(0, online.Length), i => Math.Abs(online[i] - spoken[i]) > 1e-9);
        model.SetParameters(trained);
        Assert.Equal(online, model.Synthesize("hello").ToArray());
        var early = Create(0.9999, after: 100);
        for (int step = 0; step < 9; step++) early.Train(tokens, mel);
        Assert.Equal(online, early.Synthesize("hello").ToArray());
    }

    [Fact(Timeout = 120000)]
    public async Task Synthesis_WithoutAPrompt_UsesTheCharacterRate_AndIsRepeatable()
    {
        await Task.Yield();
        var model = CreateF5();
        var mel = model.Synthesize("hello");
        Assert.Equal(2, mel.Rank);
        Assert.Equal(MelBins, mel.Shape[1]);
        Assert.Equal((int)Math.Ceiling(5 * 6.0), mel.Shape[0]);
        Assert.Equal(mel.ToVector().ToArray(), model.Synthesize("hello").ToVector().ToArray());
    }

    [Fact(Timeout = 120000)]
    public async Task Synthesis_WithAPrompt_FollowsThePromptsSpeakingRate()
    {
        await Task.Yield();
        var model = CreateE2();
        var (tokens, reference) = Example();
        // 16 prompt frames for 5 prompt characters: "hello" (5 characters) gets 16 generated frames.
        model.Voice = new TtsVoice<double> { Reference = reference, ReferenceTokens = tokens };
        var mel = model.Synthesize("hello");
        Assert.Equal(16, mel.Shape[0]);
        for (int i = 0; i < mel.Length; i++) Assert.True(AiDotNet.Helpers.NumericalStabilityHelper.IsFinite(mel[i]));
    }
}
