using System;
using System.Linq;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.VisionLanguage.Editing;
using Xunit;

namespace AiDotNet.Tests.ComputerVision;

/// <summary>
/// Issue #3028 items 1-2: Emu Edit and SmartEdit condition every denoising step on the source latent (extra U-Net
/// channels) and the encoded instruction (cross-attention), as InstructPix2Pix, Emu Edit and SmartEdit do and as MGIE
/// already did. Sampling is seeded, so the same model, image and instruction reproduce exactly; a different
/// instruction or a different image must change the edit, and a cross-attention width other than the latent width
/// must not throw.
/// </summary>
public class InstructionEditConditioningTests
{
    private static Tensor<double> Image(int seed)
    {
        var x = new Tensor<double>(new[] { 3, 16, 16 });
        var rng = new Random(seed);
        for (int i = 0; i < x.Length; i++) x[i] = rng.NextDouble() * 2 - 1;
        return x;
    }

    private static double MaxAbsDiff(Tensor<double> a, Tensor<double> b)
    {
        Assert.Equal(a.Shape.ToArray(), b.Shape.ToArray());
        double m = 0;
        for (int i = 0; i < a.Length; i++) m = Math.Max(m, Math.Abs(a[i] - b[i]));
        return m;
    }

    // A fresh U-Net predicts exactly zero whatever it is conditioned on: its output convolution starts at zero (Ho et
    // al. 2020, init_scale 0; LDM's zero_module), so before training no conditioning reaches the noise prediction (the two
    // instructions' guidance contexts differed by 2.24 while every prediction was 0). A seeded perturbation
    // of every U-Net weight stands in for training, so each conditioning path the sampler wires up is live.
    private static void PerturbUNet(AiDotNet.Interfaces.INoisePredictor<double> unet)
    {
        var parameters = unet.GetParameters();
        var rng = AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(17);
        for (int i = 0; i < parameters.Length; i++) parameters[i] += 0.02 * (2 * rng.NextDouble() - 1);
        unet.SetParameters(parameters);
    }

    private static EmuEditOptions<double> EmuOptions(int crossAttentionDim) => new()
    {
        UNetBaseChannels = 32, UNetChannelMultipliers = new[] { 1, 1 }, UNetNumResBlocks = 1, UNetAttentionResolutions = new[] { 1 },
        CrossAttentionDim = crossAttentionDim, NumHeads = 2, EditHeadLayers = 1, VaeBaseChannels = 32, VaeChannelMultipliers = new[] { 1, 1 },
        VaeNumResBlocksPerLevel = 1, ImageSize = 16, OutputImageSize = 16, NumDiffusionSteps = 2, VocabSize = 512, MaxSequenceLength = 32,
    };

    // One image patch of 14 pixels; the conversation of about 600 byte tokens is the smallest the default tokenizer gives.
    private static SmartEditOptions<double> SmartOptions(int crossAttentionDim) => new()
    {
        UNetBaseChannels = 32, UNetChannelMultipliers = new[] { 1, 1 }, UNetNumResBlocks = 1, UNetAttentionResolutions = new[] { 1 },
        CrossAttentionDim = crossAttentionDim, VaeBaseChannels = 32, VaeChannelMultipliers = new[] { 1, 1 }, VaeNumResBlocksPerLevel = 1,
        ImageSize = 14, VisionDim = 16, NumVisionLayers = 2, DecoderDim = 16, NumHeads = 2, NumDecoderLayers = 1, EditHeadLayers = 1,
        LoraRank = 2, OutputImageSize = 16, NumDiffusionSteps = 2, VocabSize = 512, MaxGenerationLength = 3,
    };

    [Theory(Timeout = 600000)]
    [InlineData(8)]
    [InlineData(32)]
    public async System.Threading.Tasks.Task EmuEdit_UsesImageAndInstruction(int crossAttentionDim)
    {
        await System.Threading.Tasks.Task.Yield();
        var m = new EmuEdit<double>(options: EmuOptions(crossAttentionDim), seed: 3);
        PerturbUNet(m.NoisePredictor);
        var a = m.EditImage(Image(1), "make the sky red");
        var again = m.EditImage(Image(1), "make the sky red");
        var b = m.EditImage(Image(1), "turn the dog into a cat");
        var c = m.EditImage(Image(2), "make the sky red");
        Assert.Equal(new[] { 3, 16, 16 }, a.Shape.ToArray());
        Assert.Equal(0.0, MaxAbsDiff(a, again));
        Assert.True(MaxAbsDiff(a, b) > 0, "the instruction must change the edit");
        Assert.True(MaxAbsDiff(a, c) > 0, "the source image must change the edit");
    }

    [Theory(Timeout = 600000)]
    [InlineData(8)]
    [InlineData(32)]
    public async System.Threading.Tasks.Task SmartEdit_UsesImageAndInstruction(int crossAttentionDim)
    {
        await System.Threading.Tasks.Task.Yield();
        var m = new SmartEdit<double>(options: SmartOptions(crossAttentionDim), seed: 3);
        PerturbUNet(m.NoisePredictor);
        var a = m.EditImage(Image(1), "make the sky red");
        var again = m.EditImage(Image(1), "make the sky red");
        var b = m.EditImage(Image(1), "turn the dog into a cat");
        var c = m.EditImage(Image(2), "make the sky red");
        Assert.Equal(new[] { 3, 16, 16 }, a.Shape.ToArray());
        Assert.Equal(0.0, MaxAbsDiff(a, again));
        Assert.True(MaxAbsDiff(a, b) > 0, "the instruction must change the edit");
        Assert.True(MaxAbsDiff(a, c) > 0, "the source image must change the edit");
    }

    [Fact(Timeout = 600000)]
    public async System.Threading.Tasks.Task SmartEdit_ACloneOrASecondModelWithTheSameSeed_EditsAlike()
    {
        await System.Threading.Tasks.Task.Yield();
        SmartEdit<double> Build(int seed)
        {
            var model = new SmartEdit<double>(options: SmartOptions(8), seed: seed);
            PerturbUNet(model.NoisePredictor);
            return model;
        }

        // Copied before the first edit has allocated any of the language path.
        var original = Build(3);
        var copy = Assert.IsType<SmartEdit<double>>(original.Clone());
        var twin = Build(3);
        Assert.Equal(LanguagePath(original).NullText.ToArray(), LanguagePath(copy).NullText.ToArray());
        Assert.Equal(LanguagePath(original).NullText.ToArray(), LanguagePath(twin).NullText.ToArray());
        Assert.NotEqual(LanguagePath(original).NullText.ToArray(), LanguagePath(Build(4)).NullText.ToArray());
        var edit = original.EditImage(Image(1), "make the sky red");
        Assert.Equal(0.0, MaxAbsDiff(edit, copy.EditImage(Image(1), "make the sky red")));
        Assert.Equal(0.0, MaxAbsDiff(edit, twin.EditImage(Image(1), "make the sky red")));
    }

    [Fact(Timeout = 600000)]
    public async System.Threading.Tasks.Task SmartEdit_KeepsRoomForItsWholeAnswer()
    {
        await System.Threading.Tasks.Task.Yield();
        const string instruction = "make the sky red";
        var options = SmartOptions(8);
        var network = LanguagePath(new SmartEdit<double>(options: options, seed: 3));
        var conversation = SmartEditConversation.Create(instruction, 0, null, network);
        options.MaxSequenceLength = conversation.Before.Length + network.ImagePositions + conversation.After.Length
            + options.MaxGenerationLength + network.Configuration.ImageTokens;
        Assert.Equal(new[] { 3, 16, 16 }, new SmartEdit<double>(options: options, seed: 3).EditImage(Image(1), instruction).Shape.ToArray());
        options.MaxSequenceLength--;
        Assert.Throws<ArgumentException>(() => new SmartEdit<double>(options: options, seed: 3).EditImage(Image(1), instruction));
        // Without an answer of its own the shorter conversation is enough.
        options.EnableComplexReasoning = false;
        Assert.Equal(new[] { 3, 16, 16 }, new SmartEdit<double>(options: options, seed: 3).EditImage(Image(1), instruction).Shape.ToArray());
    }

    private static InstructionEditGuidance<double> Guidance(object model) =>
        (InstructionEditGuidance<double>)(model.GetType()
            .GetField("_guidance", System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Instance)!
            .GetValue(model) ?? throw new InvalidOperationException("_guidance"));

    private static SmartEditNetwork<double> LanguagePath(SmartEdit<double> model) =>
        model.GetType().GetField("_network", System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Instance)?.GetValue(model)
            as SmartEditNetwork<double> ?? throw new InvalidOperationException("_network");

    [Fact(Timeout = 120000)]
    public async System.Threading.Tasks.Task DefaultTokenizer_KeepsDigitsDistinct()
    {
        await System.Threading.Tasks.Task.Yield();
        var guidance = Guidance(new EmuEdit<double>(options: EmuOptions(8), seed: 3));
        Assert.NotEqual(guidance.Tokenize("make the digit 1"), guidance.Tokenize("make the digit 2"));
        Assert.NotEqual(guidance.Tokenize("make the sky red"), guidance.Tokenize("make the sky blue"));
        var network = LanguagePath(new SmartEdit<double>(options: SmartOptions(8), seed: 3));
        Assert.NotEqual(SmartEditConversation.Create("make the digit 1", 0, null, network).After,
            SmartEditConversation.Create("make the digit 2", 0, null, network).After);
    }

    [Fact(Timeout = 600000)]
    public async System.Threading.Tasks.Task EmuEdit_TrainEdit_TrainsTheInstructionPath()
    {
        await System.Threading.Tasks.Task.Yield();
        var model = new EmuEdit<double>(options: EmuOptions(8), seed: 3);
        var guidance = Guidance(model);
        var tokens = guidance.TokenEmbedding.GetParameters().ToArray();
        var block = guidance.Blocks[0].GetParameters().ToArray();

        // The U-Net's output convolution starts at zero, so the first step's gradient stops there; later steps reach
        // the instruction path.
        for (int step = 0; step < 3; step++) model.TrainEdit(Image(1), "make the sky red", Image(2));

        Assert.NotEqual(tokens, guidance.TokenEmbedding.GetParameters().ToArray());
        Assert.NotEqual(block, guidance.Blocks[0].GetParameters().ToArray());
    }

    [Fact(Timeout = 600000)]
    public async System.Threading.Tasks.Task SmartEdit_TrainEdit_TrainsTheSecondStagesPartsOnly()
    {
        await System.Threading.Tasks.Task.Yield();
        var options = SmartOptions(8);
        // No example drops its instruction, so every step reaches the language path.
        options.ConditionDropoutProbability = 0;
        // Four patches: attention to a single one is 1 whatever its query and key are, so those could not learn.
        options.ImageSize = 28;
        var model = new SmartEdit<double>(options: options, seed: 3);
        PerturbUNet(model.NoisePredictor);
        // The weights are allocated at first use.
        model.EditImage(Image(1), "make the sky red");
        var network = LanguagePath(model);
        double[][] Values(System.Collections.Generic.IEnumerable<AiDotNet.NeuralNetworks.Layers.LayerBase<double>> layers) =>
            layers.Select(layer => layer.GetParameters().ToArray()).Where(values => values.Length > 0).ToArray();
        var frozen = Values(network.FrozenLayers);
        var trainable = Values(network.TrainableLayers);
        var denoiser = model.NoisePredictor.GetParameters().ToArray();

        // The interaction module's outputs start at zero, so what lies behind them moves from the second step on.
        for (int step = 0; step < 3; step++) model.TrainEdit(Image(1), "make the sky red", Image(2));

        Assert.Equal(frozen, Values(network.FrozenLayers));
        Assert.NotEqual(denoiser, model.NoisePredictor.GetParameters().ToArray());
        var after = Values(network.TrainableLayers);
        Assert.Equal(trainable.Length, after.Length);
        string[] names = network.TrainableLayers.Where(layer => layer.GetParameters().Length > 0)
            .Select((layer, i) => $"{i}: {layer.GetType().Name} with {layer.GetParameters().Length} weights").ToArray();
        Assert.Empty(names.Where((_, i) => trainable[i].SequenceEqual(after[i])));
    }

    // A word-level vocabulary distinct from the byte ids: "1" and "2" are their own tokens, everything else unknown.
    private static AiDotNet.Tokenization.Algorithms.WordPieceTokenizer CustomTokenizer()
    {
        var ids = new System.Collections.Generic.Dictionary<string, int>
        {
            ["[UNK]"] = 0, ["[PAD]"] = 1, ["[CLS]"] = 2, ["[SEP]"] = 3, ["[MASK]"] = 4,
            ["make"] = 10, ["the"] = 11, ["digit"] = 12, ["1"] = 13, ["2"] = 14, ["sky"] = 15, ["red"] = 16,
        };
        return new AiDotNet.Tokenization.Algorithms.WordPieceTokenizer(
            new AiDotNet.Tokenization.Vocabulary.Vocabulary(ids, "[UNK]"),
            AiDotNet.Tokenization.Models.SpecialTokens.Bert());
    }

    [Fact(Timeout = 600000)]
    public async System.Threading.Tasks.Task EmuEdit_CustomInstructionTokenizer_SurvivesSaveAndLoad()
    {
        await System.Threading.Tasks.Task.Yield();
        EmuEdit<double> Build() => new(options: EmuOptions(8), seed: 3);
        var model = Build();
        model.InstructionTokenizer = CustomTokenizer();
        var expectedIds = Guidance(model).Tokenize("make the digit 1");
        Assert.NotEqual(Guidance(Build()).Tokenize("make the digit 1"), expectedIds);
        var expectedEdit = model.EditImage(Image(1), "make the digit 1");

        var restored = Build();
        restored.Deserialize(model.Serialize());

        Assert.NotNull(restored.InstructionTokenizer);
        Assert.Equal(expectedIds, Guidance(restored).Tokenize("make the digit 1"));
        Assert.Equal(0.0, MaxAbsDiff(expectedEdit, restored.EditImage(Image(1), "make the digit 1")));
    }

    [Fact(Timeout = 600000)]
    public async System.Threading.Tasks.Task SmartEdit_CustomInstructionTokenizer_SurvivesSaveLoadAndClone()
    {
        await System.Threading.Tasks.Task.Yield();
        var model = new SmartEdit<double>(options: SmartOptions(8), seed: 3);
        PerturbUNet(model.NoisePredictor);
        var withBytes = model.EditImage(Image(1), "make the digit 1");
        model.InstructionTokenizer = CustomTokenizer();
        var expected = model.EditImage(Image(1), "make the digit 1");
        Assert.True(MaxAbsDiff(withBytes, expected) > 0, "the tokenizer must change the conversation");

        var restored = new SmartEdit<double>(options: SmartOptions(8), seed: 4);
        restored.Deserialize(model.Serialize());
        Assert.NotNull(restored.InstructionTokenizer);
        Assert.Equal(0.0, MaxAbsDiff(expected, restored.EditImage(Image(1), "make the digit 1")));

        var copy = Assert.IsType<SmartEdit<double>>(model.Clone());
        Assert.Equal(0.0, MaxAbsDiff(expected, copy.EditImage(Image(1), "make the digit 1")));
    }

    [Fact(Timeout = 60000)]
    public async System.Threading.Tasks.Task InstructionTokenizer_RejectsATypeItCannotSave()
    {
        // xUnit enforces Timeout only on async tests; a synchronous [Fact(Timeout)] fails before it runs.
        await System.Threading.Tasks.Task.Yield();
        var model = new SmartEdit<double>(options: SmartOptions(8), seed: 3);
        // Published tokenizers can be saved; one of the user's own type cannot.
        var bpe = AiDotNet.Tokenization.LanguageModelTokenizerFactory.CreateForBackbone(
            AiDotNet.Enums.LanguageModelBackbone.OPT, vocabSize: 300);
        model.InstructionTokenizer = bpe;
        Assert.Same(bpe, model.InstructionTokenizer);
        var restored = new SmartEdit<double>(options: SmartOptions(8), seed: 3);
        restored.Deserialize(model.Serialize());
        Assert.NotNull(restored.InstructionTokenizer);
        Assert.Equal(bpe.Encode("make the digit 1").TokenIds, restored.InstructionTokenizer!.Encode("make the digit 1").TokenIds);
        model.InstructionTokenizer = null;
        Assert.Throws<NotSupportedException>(() => model.InstructionTokenizer = new OwnTokenizer());
        Assert.Null(model.InstructionTokenizer);
    }

    private static Vector<double> WeightsAfterOneEditStep(Action<EmuEditOptions<double>> change)
    {
        var options = EmuOptions(8);
        options.DropoutRate = 0;
        options.Seed = 3;
        change(options);
        using var model = new EmuEdit<double>(options: options);
        PerturbUNet(model.NoisePredictor);
        model.TrainEdit(Image(1), "make the sky red", Image(2));
        return model.GetParameters();
    }

    private static double LargestDifference(Vector<double> a, Vector<double> b)
    {
        Assert.Equal(a.Length, b.Length);
        double largest = 0;
        for (int i = 0; i < a.Length; i++) largest = Math.Max(largest, Math.Abs(a[i] - b[i]));
        return largest;
    }

    [Fact(Timeout = 600000)]
    public async System.Threading.Tasks.Task TrainingSettings_ChangeTheTrainedWeights()
    {
        await System.Threading.Tasks.Task.Yield();
        var baseline = WeightsAfterOneEditStep(_ => { });

        Assert.Equal(0.0, LargestDifference(baseline, WeightsAfterOneEditStep(_ => { })));
        Assert.True(LargestDifference(baseline, WeightsAfterOneEditStep(o => o.LearningRate = 1e-3)) > 1e-5);
        Assert.True(LargestDifference(baseline, WeightsAfterOneEditStep(o => o.WeightDecay = 0)) > 1e-9);
        Assert.Throws<InvalidOperationException>(() => WeightsAfterOneEditStep(o => o.WeightDecay = -1));
    }

    [Fact(Timeout = 600000)]
    public async System.Threading.Tasks.Task WithoutPreciseEditing_TheTaskPartsAreLeftOut()
    {
        await System.Threading.Tasks.Task.Yield();
        var options = EmuOptions(8);
        using var full = new EmuEdit<double>(options: options, seed: 3);
        using var plain = new EmuEdit<double>(options: new EmuEditOptions<double>(options) { EnablePreciseEditing = false }, seed: 3);

        // Sixteen tasks at width 8: a classifier of 16 x 8 weights and 16 biases, and a 16 x 8 embedding table.
        Assert.Equal(16 * 8 + 16 + 16 * 8, full.ParameterCount - plain.ParameterCount);
        Assert.Equal(new[] { 3, 16, 16 }, plain.EditImage(Image(1), "make the sky red").Shape.ToArray());

        using var copy = Assert.IsType<EmuEdit<double>>(plain.Clone());
        Assert.Equal(plain.ParameterCount, copy.ParameterCount);
    }

    [Fact]
    public void Defaults_AreThePublishedStableDiffusionProcessWithAdamW()
    {
        foreach (var options in new AiDotNet.Models.Options.DiffusionModelOptions<double>[]
                 { new EmuEditOptions<double>(), new SmartEditOptions<double>(), new MGIEOptions<double>() })
        {
            // SmartEdit's second stage trains at 1e-5 without weight decay (scripts/SmartEdit_7b.sh).
            Assert.Equal(options is SmartEditOptions<double> ? 1e-5 : 1e-4, options.LearningRate);
            Assert.Equal(1000, options.TrainTimesteps);
            Assert.Equal(0.00085, options.BetaStart);
            Assert.Equal(0.012, options.BetaEnd);
            Assert.Equal(AiDotNet.Enums.BetaSchedule.ScaledLinear, options.BetaSchedule);
        }

        Assert.Equal(0.01, new EmuEditOptions<double>().WeightDecay);
        Assert.Equal(0.0, new SmartEditOptions<double>().WeightDecay);
        Assert.Equal(0.01, new MGIEOptions<double>().WeightDecay);
    }

    [Fact]
    public void TheModelUsesTheObjectItReports_AndItsNoiseSchedule()
    {
        var emuOptions = EmuOptions(8);
        emuOptions.TrainTimesteps = 500;
        using var emu = new EmuEdit<double>(options: emuOptions, seed: 3);
        Assert.Same(emuOptions, emu.GetOptions());
        Assert.Equal(500, emu.Scheduler.Config.TrainTimesteps);

        var smartOptions = SmartOptions(8);
        using var smart = new SmartEdit<double>(options: smartOptions, seed: 3);
        Assert.Same(smartOptions, smart.GetOptions());
    }

    private sealed class OwnTokenizer : AiDotNet.Tokenization.Algorithms.CharacterTokenizer
    {
        public OwnTokenizer() : base(new AiDotNet.Tokenization.Vocabulary.Vocabulary(), new AiDotNet.Tokenization.Models.SpecialTokens()) { }
    }
}
