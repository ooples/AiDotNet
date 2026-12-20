using AiDotNet.Diffusion;
using AiDotNet.Diffusion.NoisePredictors;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Diffusion.SizeOptions;

/// <summary>
/// Kolors, the Stable Diffusion x4 upscaler and CycleGAN-Turbo: each default U-Net has exactly the parameter count of
/// the released checkpoint's diffusers <c>UNet2DConditionModel</c> (built from the repository's unet/config.json with
/// diffusers 0.36).
/// </summary>
public class DiffusionUNetReferenceCountFollowUpTests
{
    /// <summary>Model, reference checkpoint, diffusers U-Net parameter count.</summary>
    internal static readonly (string Model, string Reference, long Count)[] Verified =
    {
        // encoder_hid_proj 4096 -> 2048 and an add-embedding over the 4096-wide pooled ChatGLM3 state (input 5632).
        ("AiDotNet.Diffusion.TextToImage.KolorsModel", "Kwai-Kolors/Kolors-diffusers", 2_579_458_820L),
        // block_out_channels [256, 512, 512, 1024], attention at the inner three levels, only_cross_attention
        // [true, true, true, false], num_class_embeds 1000.
        ("AiDotNet.Diffusion.SuperResolution.SDUpscalerModel", "stabilityai/stable-diffusion-x4-upscaler", 473_398_020L),
        // GaParmar/img2img-turbo loads the stabilityai/sd-turbo U-Net.
        ("AiDotNet.Diffusion.ImageEditing.CycleGANTurboModel", "stabilityai/sd-turbo", 865_910_724L),
    };

    public static IEnumerable<object[]> VerifiedRows => Verified.Select(v => new object[] { v.Model, v.Reference, v.Count });

    [Theory]
    [MemberData(nameof(VerifiedRows))]
    public void DefaultUNet_EqualsTheReferenceCheckpoint(string model, string reference, long count)
    {
        using var built = DiffusionModelCatalog.Build(DiffusionModelCatalog.Find(model), options: null);
        var latent = Assert.IsAssignableFrom<LatentDiffusionModelBase<float>>(built);
        long actual = latent.NoisePredictor.ParameterCount;
        Assert.True(count == actual, $"{model}'s U-Net has {actual:N0} parameters; {reference}'s diffusers U-Net has {count:N0}.");
    }

    [Fact]
    public void OnlyCrossAttention_ReadsTheContextInTheFirstAttention()
    {
        UNetNoisePredictor<float> Build(bool onlyCross) => new(
            inputChannels: 4, outputChannels: 4, baseChannels: 32, channelMultipliers: new[] { 1 }, numResBlocks: 1,
            attentionResolutions: new[] { 1 }, contextDim: 16, numHeads: 2, inputHeight: 8, seed: 3,
            onlyCrossAttention: new[] { onlyCross });
        using var onlyCrossUNet = Build(true);
        using var selfUNet = Build(false);

        // At each of the level's transformers (one encoder block, numResBlocks + 1 = 2 decoder blocks; the middle block
        // never reads the context in its first attention) the first attention's keys and values read the 16-wide
        // context: 2 x 32 x 16 weights instead of 2 x 32 x 32.
        Assert.Equal(3L * 2 * 32 * (32 - 16), selfUNet.ParameterCount - onlyCrossUNet.ParameterCount);
    }

    [Fact]
    public void ClassLabel_SelectsTheClassEmbeddingRow()
    {
        UNetNoisePredictor<float> Build(int label, int rows) => new(
            inputChannels: 4, outputChannels: 4, baseChannels: 32, channelMultipliers: new[] { 1 }, numResBlocks: 1,
            attentionResolutions: Array.Empty<int>(), contextDim: 0, numHeads: 2, inputHeight: 8, seed: 3,
            numClassEmbeds: rows, classLabel: label);
        using var level0 = Build(0, 10);
        using var level7 = Build(7, 10);
        using var none = Build(0, 0);
        Assert.Equal(10L * 4 * 32, level0.ParameterCount - none.ParameterCount);
        Assert.Throws<ArgumentOutOfRangeException>(() => Build(10, 10));

        // Same weights (the zero-initialized output convolution included, so set them all), different rows.
        var weights = new Vector<float>((int)level0.ParameterCount);
        for (int i = 0; i < weights.Length; i++) weights[i] = (float)(0.05 * Math.Sin(0.618 * i));
        level0.SetParameters(weights);
        level7.SetParameters(weights);
        var sample = new Tensor<float>(new[] { 1, 4, 8, 8 });
        for (int i = 0; i < sample.Length; i++) sample[i] = (float)Math.Sin(0.3 * i);
        var a = level0.PredictNoise(sample, 10, null);
        var b = level7.PredictNoise(sample, 10, null);
        Assert.Contains(Enumerable.Range(0, a.Length), i => a[i] != b[i]);
    }
}
