using System;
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

    private static EmuEditOptions EmuOptions(int crossAttentionDim) => new()
    {
        UNetBaseChannels = 32, UNetChannelMultipliers = new[] { 1, 1 }, UNetNumResBlocks = 1, UNetAttentionResolutions = new[] { 1 },
        CrossAttentionDim = crossAttentionDim, NumHeads = 2, EditHeadLayers = 1, VaeBaseChannels = 32, VaeChannelMultipliers = new[] { 1, 1 },
        VaeNumResBlocksPerLevel = 1, ImageSize = 16, OutputImageSize = 16, NumDiffusionSteps = 2, VocabSize = 512, MaxSequenceLength = 32,
    };

    private static SmartEditOptions SmartOptions(int crossAttentionDim) => new()
    {
        UNetBaseChannels = 32, UNetChannelMultipliers = new[] { 1, 1 }, UNetNumResBlocks = 1, UNetAttentionResolutions = new[] { 1 },
        CrossAttentionDim = crossAttentionDim, NumHeads = 2, EditHeadLayers = 1, VaeBaseChannels = 32, VaeChannelMultipliers = new[] { 1, 1 },
        VaeNumResBlocksPerLevel = 1, ImageSize = 16, OutputImageSize = 16, NumDiffusionSteps = 2, VocabSize = 512, MaxSequenceLength = 32,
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

    private static InstructionEditGuidance<double> Guidance(object model) =>
        (InstructionEditGuidance<double>)(model.GetType()
            .GetField("_guidance", System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Instance)!
            .GetValue(model) ?? throw new InvalidOperationException("_guidance"));

    [Fact(Timeout = 120000)]
    public async System.Threading.Tasks.Task DefaultTokenizer_KeepsDigitsDistinct()
    {
        await System.Threading.Tasks.Task.Yield();
        var guidance = Guidance(new SmartEdit<double>(options: SmartOptions(8), seed: 3));
        Assert.NotEqual(guidance.Tokenize("make the digit 1"), guidance.Tokenize("make the digit 2"));
        Assert.NotEqual(guidance.Tokenize("make the sky red"), guidance.Tokenize("make the sky blue"));
    }

    [Theory(Timeout = 600000)]
    [InlineData(false)]
    [InlineData(true)]
    public async System.Threading.Tasks.Task TrainEdit_TrainsTheInstructionPath(bool emu)
    {
        await System.Threading.Tasks.Task.Yield();
        object model = emu
            ? new EmuEdit<double>(options: EmuOptions(8), seed: 3)
            : new SmartEdit<double>(options: SmartOptions(8), seed: 3);
        var guidance = Guidance(model);
        var tokens = guidance.TokenEmbedding.GetParameters().ToArray();
        var block = guidance.Blocks[0].GetParameters().ToArray();

        // The U-Net's output convolution starts at zero, so the first step's gradient stops there; later steps reach
        // the instruction path.
        for (int step = 0; step < 3; step++)
        {
            if (emu) ((EmuEdit<double>)model).TrainEdit(Image(1), "make the sky red", Image(2));
            else ((SmartEdit<double>)model).TrainEdit(Image(1), "make the sky red", Image(2));
        }

        Assert.NotEqual(tokens, guidance.TokenEmbedding.GetParameters().ToArray());
        Assert.NotEqual(block, guidance.Blocks[0].GetParameters().ToArray());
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

    [Theory(Timeout = 600000)]
    [InlineData(false)]
    [InlineData(true)]
    public async System.Threading.Tasks.Task CustomInstructionTokenizer_SurvivesSaveAndLoad(bool emu)
    {
        await System.Threading.Tasks.Task.Yield();
        AiDotNet.Diffusion.LatentDiffusionModelBase<double> Build() => emu
            ? new EmuEdit<double>(options: EmuOptions(8), seed: 3)
            : new SmartEdit<double>(options: SmartOptions(8), seed: 3);
        void SetTokenizer(object m, AiDotNet.Tokenization.Interfaces.ITokenizer t)
        {
            if (m is EmuEdit<double> e) e.InstructionTokenizer = t;
            else ((SmartEdit<double>)m).InstructionTokenizer = t;
        }
        AiDotNet.Tokenization.Interfaces.ITokenizer? GetTokenizer(object m) =>
            m is EmuEdit<double> e ? e.InstructionTokenizer : ((SmartEdit<double>)m).InstructionTokenizer;
        Tensor<double> Edit(object m) => m is EmuEdit<double> e
            ? e.EditImage(Image(1), "make the digit 1")
            : ((SmartEdit<double>)m).EditImage(Image(1), "make the digit 1");

        var model = Build();
        SetTokenizer(model, CustomTokenizer());
        var expectedIds = Guidance(model).Tokenize("make the digit 1");
        Assert.NotEqual(Guidance(Build()).Tokenize("make the digit 1"), expectedIds);
        var expectedEdit = Edit(model);

        var restored = Build();
        restored.Deserialize(model.Serialize());

        Assert.NotNull(GetTokenizer(restored));
        Assert.Equal(expectedIds, Guidance(restored).Tokenize("make the digit 1"));
        Assert.Equal(0.0, MaxAbsDiff(expectedEdit, Edit(restored)));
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

    private sealed class OwnTokenizer : AiDotNet.Tokenization.Algorithms.CharacterTokenizer
    {
        public OwnTokenizer() : base(new AiDotNet.Tokenization.Vocabulary.Vocabulary(), new AiDotNet.Tokenization.Models.SpecialTokens()) { }
    }
}
