using AiDotNet.Diffusion.NoisePredictors;
using AiDotNet.Diffusion.VAE;
using AiDotNet.Diffusion.VirtualTryOn;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.Tests.ModelFamilyTests.Base;

namespace AiDotNet.Tests.ModelFamilyTests.Diffusion;

/// <summary>
/// The shared diffusion checks on a small CatVTON. They train on latents without a garment, the prediction that guidance
/// compares with; CatVTONModelPaperTests covers the try-on itself.
/// </summary>
[Xunit.Collection("FoundationScaleSerial")]
public class CatVTONModelTests : DiffusionModelTestBase<float>
{
    protected override int[] InputShape => [1, 4, 16, 16];
    protected override int[] OutputShape => [1, 4, 16, 16];

    protected override IDiffusionModel<float> CreateModel()
        => new CatVTONModel<float>(
            options: new CatVTONOptions<float> { Seed = 42 },
            predictor: new UNetNoisePredictor<float>(
                inputChannels: 9, outputChannels: 4, baseChannels: 32,
                channelMultipliers: new[] { 1, 2 }, numResBlocks: 1,
                attentionResolutions: new[] { 1 }, contextDim: 0, numHeads: 4, inputHeight: 16,
                seed: 42, attentionContextDims: new[] { -1 }),
            vae: new StandardVAE<float>(
                inputChannels: 3, latentChannels: 4, baseChannels: 16,
                channelMultipliers: new[] { 1, 2 }, numResBlocksPerLevel: 1, seed: 42),
            seed: 42);
}
