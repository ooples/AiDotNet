using System.Linq;
using AiDotNet.Diffusion.Control;
using AiDotNet.Diffusion.NoisePredictors;
using AiDotNet.Diffusion.VAE;
using AiDotNet.NeuralNetworks.Layers;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Diffusion;

/// <summary>
/// <c>new ControlNetModel(seed: 42)</c> names its seed only through the constructor parameter, not the options or the
/// architecture. The ControlNet for a second control type (declared through <c>additionalControlTypes</c>) must draw its
/// layer seeds from that constructor seed: otherwise its layers initialize differently on every run, whatever model the
/// thread built last.
/// </summary>
[Collection("NonParallelIntegration")]
public sealed class ControlNetLazyEncoderSeedTests
{
    private static int?[] SecondControlNetSeeds(int modelSeed, int foreignSeed)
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
            additionalControlTypes: new[] { ControlType.Depth },
            seed: modelSeed);

        // Another model's scope is armed afterwards; the second ControlNet's seeds must not depend on it.
        LayerInitializationSeedScope.ResetForModelConstruction(foreignSeed + 1);
        var branch = model.ControlNetFor(ControlType.Depth);
        return branch.ZeroConvolutions.Select(c => c.RandomSeed).ToArray();
    }

    [Fact]
    public void SecondControlNet_DrawsItsSeedsFromTheConstructorSeed()
    {
        try
        {
            var first = SecondControlNetSeeds(modelSeed: 42, foreignSeed: 7);
            var second = SecondControlNetSeeds(modelSeed: 42, foreignSeed: 1234);
            var otherSeed = SecondControlNetSeeds(modelSeed: 43, foreignSeed: 7);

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

    private static int?[] StandaloneEncoderSeeds(int? encoderSeed, int foreignSeed)
    {
        LayerInitializationSeedScope.ResetForModelConstruction(foreignSeed);
        var encoder = new ControlNetEncoder<float>(
            inputChannels: 1, baseChannels: 8, channelMultipliers: new[] { 1, 2 }, imageSize: 16, seed: encoderSeed);
        return encoder.ZeroConvolutions.Select(c => c.RandomSeed).ToArray();
    }

    [Fact]
    public void StandaloneEncoder_DrawsItsSeedsFromItsOwnSeed()
    {
        try
        {
            var first = StandaloneEncoderSeeds(encoderSeed: 42, foreignSeed: 7);
            var second = StandaloneEncoderSeeds(encoderSeed: 42, foreignSeed: 1234);
            var otherSeed = StandaloneEncoderSeeds(encoderSeed: 43, foreignSeed: 7);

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
