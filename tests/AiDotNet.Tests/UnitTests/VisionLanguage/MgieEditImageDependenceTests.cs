using AiDotNet.Diffusion.NoisePredictors;
using AiDotNet.Diffusion.VAE;
using AiDotNet.Models.Options;
using AiDotNet.VisionLanguage.Editing;
using Xunit;

namespace AiDotNet.Tests.UnitTests.VisionLanguage;

/// <summary>
/// #2576 / #3028: with a fixed seed, MGIE's edit must depend on both the instruction and the source image
/// (Fu et al. 2024; the InstructPix2Pix three-branch guidance it builds on).
/// The U-Net's output convolution starts at zero (LDM zero_module), so an untrained denoiser predicts zero
/// noise for every branch and its edit is the decoded starting noise whatever the inputs. These tests give the
/// output convolution nonzero weights, as any trained or imported checkpoint has, before checking the dependence.
/// </summary>
public sealed class MgieEditImageDependenceTests
{
    public MgieEditImageDependenceTests() => TestModuleInitializer.EnsureInitialized();

    [Fact]
    public void EditImage_DependsOnInstructionAndSourceImage()
    {
        using var mgie = CreateModel(out var unet);
        // The first edit materializes the lazily built weights; then replace the zero-initialized ones.
        mgie.EditImage(Image(0), "make the sky red", 5);
        var parameters = unet.GetParameters();
        int zeros = 0;
        for (int i = 0; i < parameters.Length; i++)
            if (parameters[i] == 0.0) parameters[i] = 0.05 * Math.Sin(1.0 + 0.37 * zeros++);
        Assert.True(zeros > 0, "Expected the U-Net's zero-initialized output convolution.");
        unet.SetParameters(parameters);

        var reference = mgie.EditImage(Image(0), "make the sky red", 5);
        var repeated = mgie.EditImage(Image(0), "make the sky red", 5);
        var otherInstruction = mgie.EditImage(Image(0), "turn the dog into a cat", 5);
        var otherImage = mgie.EditImage(Image(99), "make the sky red", 5);

        Assert.Equal(0.0, MaxDifference(reference, repeated));
        double instructionChange = MaxDifference(reference, otherInstruction);
        double imageChange = MaxDifference(reference, otherImage);
        Assert.True(instructionChange > 1e-6, $"A different instruction changed the edit by only {instructionChange}.");
        Assert.True(imageChange > 1e-6, $"A different source image changed the edit by only {imageChange}.");
    }

    private static MGIE<double> CreateModel(out UNetNoisePredictor<double> unet)
    {
        unet = new UNetNoisePredictor<double>(inputChannels: 8, outputChannels: 4, baseChannels: 32,
            channelMultipliers: new[] { 1, 1 }, numResBlocks: 1, attentionResolutions: new[] { 1 }, contextDim: 768,
            numHeads: 2, inputHeight: 8, seed: 3);
        var vae = new StandardVAE<double>(inputChannels: 3, latentChannels: 4, baseChannels: 32,
            channelMultipliers: new[] { 1, 1 }, numResBlocksPerLevel: 1, latentScaleFactor: 0.18215, seed: 3);
        return new MGIE<double>(options: new MGIEOptions<double>
        {
            ImageSize = 16, OutputImageSize = 16, VisionPatchSize = 8, VisionDim = 16, DecoderDim = 16,
            NumVisionLayers = 1, NumDecoderLayers = 1, NumHeads = 2, EditHiddenDim = 16, EditNumHeads = 2,
            EditTokenCount = 2, EditQueryCount = 4, EditHeadLayers = 1, MaxSequenceLength = 64,
            MaxGenerationLength = 2, NumDiffusionSteps = 2, DropoutRate = 0,
        }, unet: unet, vae: vae, seed: 3);
    }

    private static Tensor<double> Image(int offset)
    {
        var image = new Tensor<double>(new[] { 1, 3, 16, 16 });
        for (int i = 0; i < image.Length; i++)
            image.SetFlat(i, 0.5 + 0.4 * Math.Sin(0.3 + 0.7548776662466927 * (i + offset)));
        return image;
    }

    private static double MaxDifference(Tensor<double> left, Tensor<double> right)
    {
        Assert.Equal(left.Shape.ToArray(), right.Shape.ToArray());
        double max = 0;
        for (int i = 0; i < left.Length; i++) max = Math.Max(max, Math.Abs(left.GetFlat(i) - right.GetFlat(i)));
        return max;
    }
}
