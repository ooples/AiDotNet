using AiDotNet.Diffusion.NoisePredictors;
using AiDotNet.Diffusion.VAE;
using AiDotNet.Diffusion.Video;
using AiDotNet.Interfaces;
using AiDotNet.Tests.ModelFamilyTests.Base;

namespace AiDotNet.Tests.ModelFamilyTests.Diffusion;

/// <summary>The video model of this name; <see cref="LuminaT2XModelTests"/> checks the text-to-image one.</summary>
public class VideoLuminaT2XModelTests : DiffusionModelTestBase<float>
{
    protected override int[] InputShape => [1, 4, 32, 32];
    protected override int[] OutputShape => [1, 4, 32, 32];

    // The published 30 layers of width 1536 are far too large for a unit test; latent channels and context width stay.
    protected override IDiffusionModel<float> CreateModel()
        => new LuminaT2XModel<float>(
            dit: new DiTNoisePredictor<float>(
                inputChannels: 4, hiddenSize: 64, numLayers: 2, numHeads: 2, contextDim: 2048, latentSpatialSize: 32, seed: 42),
            vae: new StandardVAE<float>(
                inputChannels: 3, latentChannels: 4, baseChannels: 16,
                channelMultipliers: new[] { 1, 2 }, numResBlocksPerLevel: 1, seed: 42),
            seed: 42);
}
