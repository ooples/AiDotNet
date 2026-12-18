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
}
