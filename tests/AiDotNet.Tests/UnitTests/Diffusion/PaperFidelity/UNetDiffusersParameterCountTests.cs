using AiDotNet.Diffusion.NoisePredictors;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Diffusion.PaperFidelity;

/// <summary>
/// The U-Net built with a released model's configuration has exactly the parameters diffusers'
/// <c>UNet2DConditionModel</c> has for that configuration (counted with diffusers 0.36 from each repository's
/// unet/config.json on the meta device).
/// </summary>
/// <remarks>
/// Building the predictor allocates no weights (every paper-scale layer is lazy), so these run at full size.
/// </remarks>
public class UNetDiffusersParameterCountTests
{
    private static UNetNoisePredictor<float> StableDiffusion15(int[] attentionResolutions) =>
        new(
            inputChannels: 4, baseChannels: 320, channelMultipliers: new[] { 1, 2, 4, 4 }, numResBlocks: 2,
            attentionResolutions: attentionResolutions, contextDim: 768, numHeads: 8, inputHeight: 64, seed: 1);

    [Fact]
    public void StableDiffusion15_MatchesDiffusers()
    {
        // stable-diffusion-v1-5/stable-diffusion-v1-5 unet: 859,520,964.
        Assert.Equal(859_520_964L, StableDiffusion15(new[] { 4, 2, 1 }).ParameterCount);
    }

    [Fact]
    public void StableDiffusion15_FullResolutionTransformers_MatchDiffusers()
    {
        // diffusers down_blocks.0.attentions (2 x 2,546,240 = 5,092,480) + up_blocks.3.attentions (3 x 2,546,240 =
        // 7,638,720): each Transformer2DModel at 320 channels is norm 640 + proj_in 102,720 + one BasicTransformerBlock
        // 2,340,160 + proj_out 102,720.
        long withLevel0 = StableDiffusion15(new[] { 4, 2, 1 }).ParameterCount;
        long withoutLevel0 = StableDiffusion15(new[] { 4, 2 }).ParameterCount;
        Assert.Equal(5L * 2_546_240L, withLevel0 - withoutLevel0);
    }

    [Fact]
    public void StableDiffusionXL_MatchesDiffusers()
    {
        // stabilityai/stable-diffusion-xl-base-1.0 unet: 2,567,463,684, including add_embedding over 2816 inputs
        // (pooled 1280 + 6 x 256 size/crop sinusoids): 5,245,440.
        var unet = new UNetNoisePredictor<float>(
            inputChannels: 4, baseChannels: 320, channelMultipliers: new[] { 1, 2, 4 }, numResBlocks: 2,
            attentionResolutions: new[] { 4, 2 }, contextDim: 2048, numHeads: 8, inputHeight: 128, seed: 1,
            architectureOptions: new UNetArchitectureOptions
            {
                TransformerDepth = new[] { 1, 2, 10 },
                LinearProjection = true,
                HeadDim = 64,
                AdditionEmbeddingInputDim = 2816
            });

        Assert.Equal(2_567_463_684L, unet.ParameterCount);
    }

    [Fact]
    public void StableDiffusion2_MatchesDiffusers()
    {
        // sd2-community/stable-diffusion-2-1 (and stabilityai/sd-turbo) unet: 865,910,724.
        var unet = new UNetNoisePredictor<float>(
            inputChannels: 4, baseChannels: 320, channelMultipliers: new[] { 1, 2, 4, 4 }, numResBlocks: 2,
            attentionResolutions: new[] { 4, 2, 1 }, contextDim: 1024, numHeads: 8, inputHeight: 96, seed: 1,
            architectureOptions: UNetArchitectureOptions.StableDiffusion2());

        Assert.Equal(865_910_724L, unet.ParameterCount);
    }

    [Fact]
    public void StableDiffusion15Inpainting_MatchesDiffusers()
    {
        // sd-legacy/stable-diffusion-inpainting unet (9 input channels): 859,535,364.
        var unet = new UNetNoisePredictor<float>(
            inputChannels: 9, outputChannels: 4, baseChannels: 320, channelMultipliers: new[] { 1, 2, 4, 4 },
            numResBlocks: 2, attentionResolutions: new[] { 4, 2, 1 }, contextDim: 768, numHeads: 8, inputHeight: 64,
            seed: 1);

        Assert.Equal(859_535_364L, unet.ParameterCount);
    }

    [Fact]
    public void StableDiffusionXLInpainting_MatchesDiffusers()
    {
        // diffusers/stable-diffusion-xl-1.0-inpainting-0.1 unet (9 input channels): 2,567,478,084.
        var unet = new UNetNoisePredictor<float>(
            inputChannels: 9, outputChannels: 4, baseChannels: 320, channelMultipliers: new[] { 1, 2, 4 },
            numResBlocks: 2, attentionResolutions: new[] { 4, 2 }, contextDim: 2048, numHeads: 8, inputHeight: 128,
            seed: 1, architectureOptions: UNetArchitectureOptions.StableDiffusionXL(additionEmbeddingInputDim: 2816));

        Assert.Equal(2_567_478_084L, unet.ParameterCount);
    }

    [Fact]
    public void SmallSpatialTransformerUNet_PredictsTheInputShape_WithAndWithoutConditioning()
    {
        var unet = new UNetNoisePredictor<float>(
            inputChannels: 4, baseChannels: 32, channelMultipliers: new[] { 1, 2 }, numResBlocks: 1,
            attentionResolutions: new[] { 1, 2 }, contextDim: 16, numHeads: 4, inputHeight: 8, seed: 3);
        var sample = new Tensor<float>(new[] { 1, 4, 8, 8 });
        for (int i = 0; i < sample.Length; i++) sample[i] = (float)Math.Sin(i * 0.37);
        var context = new Tensor<float>(new[] { 1, 5, 16 });
        for (int i = 0; i < context.Length; i++) context[i] = (float)Math.Cos(i * 0.11);

        var conditioned = unet.PredictNoise(sample, 10, context);
        var unconditioned = unet.PredictNoise(sample, 10, null);

        Assert.Equal(sample.Shape.ToArray(), conditioned.Shape.ToArray());
        Assert.Equal(sample.Shape.ToArray(), unconditioned.Shape.ToArray());
    }
}
