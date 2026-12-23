using AiDotNet.Interfaces;
using AiDotNet.Diffusion.TextToImage;
using AiDotNet.Diffusion.NoisePredictors;
using AiDotNet.Diffusion.VAE;
using AiDotNet.Enums;
using AiDotNet.Tests.ModelFamilyTests.Base;

namespace AiDotNet.Tests.ModelFamilyTests.Diffusion;

[Xunit.Collection("FoundationScaleSerial")]
// #2087 / #1706: out of the HeavyTimeout lane. The default foundation-scale config is too large for
// the PR gate, so per the #1706 out-of-memory ladder the test caps the latent at 16x16 and injects
// a small Flux2TransformerPredictor and StandardVAE. Channel counts, context
// widths, patch sizes and scale factors keep the model's defaults; only width and depth shrink.
public class Flux2ModelTests : DiffusionModelTestBase<float>
{
    protected override int[] InputShape => [1, 32, 16, 16];
    protected override int[] OutputShape => [1, 32, 16, 16];

    protected override IDiffusionModel<float> CreateModel()
        => new Flux2Model<float>(
            predictor: new Flux2TransformerPredictor<float>(
                new Flux2TransformerOptions
                {
                    NumHeads = 2, HeadDimension = 32, RotaryAxisDimensions = new[] { 8, 8, 8, 8 }, NumJointLayers = 1, NumSingleLayers = 1,
                },
                seed: 42),
            vae: new StandardVAE<float>(
                inputChannels: 3, latentChannels: 32, baseChannels: 16,
                channelMultipliers: new[] { 1, 2 }, numResBlocksPerLevel: 1,
                latentScaleFactor: 1.0, seed: 42),
            seed: 42);
}
