using System.Linq;
using AiDotNet.Diffusion.Control;
using AiDotNet.Diffusion.NoisePredictors;
using AiDotNet.Diffusion.VAE;
using AiDotNet.NeuralNetworks.Layers;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Diffusion;

/// <summary>
/// <c>new ControlNetModel(seed: 42)</c> names its seed only through the constructor parameter, not the options or the
/// architecture. The encoder for a second control type is built on first use and resumes the model's construction
/// sequence, so that sequence must be seeded from the constructor seed: otherwise the encoder's layers get no seed and
/// initialize differently on every run, whatever model the thread built last.
/// </summary>
[Collection("NonParallelIntegration")]
public sealed class ControlNetLazyEncoderSeedTests
{
    private static int?[] LazyEncoderSeeds(int modelSeed, int foreignSeed)
    {
        LayerInitializationSeedScope.ResetForModelConstruction(foreignSeed);
        var model = new ControlNetModel<float>(
            baseUNet: new UNetNoisePredictor<float>(
                inputChannels: 4, outputChannels: 4, baseChannels: 32,
                channelMultipliers: new[] { 1, 2 }, numResBlocks: 1,
                attentionResolutions: new[] { 1 }, contextDim: 768, numHeads: 4, inputHeight: 16,
                seed: modelSeed),
            vae: new StandardVAE<float>(
                inputChannels: 3, latentChannels: 4, baseChannels: 16,
                channelMultipliers: new[] { 1, 2 }, numResBlocksPerLevel: 1, seed: modelSeed),
            controlType: ControlType.Canny,
            seed: modelSeed);

        // Another model's scope is armed when the encoder is first needed.
        LayerInitializationSeedScope.ResetForModelConstruction(foreignSeed + 1);
        var encoder = model.GetOrCreateEncoder(ControlType.Depth);
        return encoder.ZeroConvolutions.Select(c => c.RandomSeed).ToArray();
    }

    [Fact]
    public void LazyEncoder_DrawsItsSeedsFromTheConstructorSeed()
    {
        try
        {
            var first = LazyEncoderSeeds(modelSeed: 42, foreignSeed: 7);
            var second = LazyEncoderSeeds(modelSeed: 42, foreignSeed: 1234);
            var otherSeed = LazyEncoderSeeds(modelSeed: 43, foreignSeed: 7);

            Assert.NotEmpty(first);
            Assert.All(first, s => Assert.NotNull(s));
            Assert.Equal(first, second);
            Assert.NotEqual(first, otherSeed);
        }
        finally
        {
            LayerInitializationSeedScope.ResetForModelConstruction(null);
        }
    }
}
