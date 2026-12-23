using System;
using AiDotNet.Diffusion;
using AiDotNet.Diffusion.NoisePredictors;
using AiDotNet.Diffusion.TextToImage;
using AiDotNet.Diffusion.ThreeD;
using AiDotNet.Diffusion.VAE;
using AiDotNet.Models.Options;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Diffusion.Transformers;

/// <summary>A tensor of the wrong shape is refused instead of being filled up or handed back.</summary>
public class LatentShapeTests
{
    [Theory]
    [InlineData(4)]
    [InlineData(9)]
    public void PredictNoise_RefusesALatentWithMissingChannels(int networkChannels)
    {
        var unet = new UNetNoisePredictor<float>(inputChannels: networkChannels, outputChannels: 4, baseChannels: 32, channelMultipliers: [1, 2],
            numResBlocks: 1, attentionResolutions: [1], contextDim: 16, numHeads: 2, inputHeight: 8, seed: 1);
        var vae = new StandardVAE<float>(inputChannels: 3, latentChannels: 4, baseChannels: 8, channelMultipliers: [1, 2], numResBlocksPerLevel: 1, seed: 1);
        var model = new StableDiffusion15Model<float>(options: new DiffusionModelOptions<float>(), unet: unet, vae: vae, seed: 1);

        var error = Assert.Throws<ArgumentException>(() => model.PredictNoise(new Tensor<float>(new[] { 1, 3, 8, 8 }), 10));
        Assert.Contains("[1, 3, 8, 8]", error.Message);
        Assert.Equal(new[] { 1, 4, 8, 8 }, model.PredictNoise(new Tensor<float>(new[] { 1, 4, 8, 8 }), 10).Shape.ToArray());
    }

    [Fact]
    public void DecodeFromLatent_OfAThreeDimensionalModel_RefusesWhatIsNeitherASampleNorAnImageLatent()
    {
        LatentDiffusionModelBase<float> pointE = new PointEModel<float>(), shapE = new ShapEModel<float>();
        foreach (var (model, channels) in new[] { (pointE, 6), (shapE, 1024) })
        {
            var sample = new Tensor<float>(new[] { 1, 2, channels });
            Assert.Same(sample, model.DecodeFromLatent(sample));
            var error = Assert.Throws<ArgumentException>(() => model.DecodeFromLatent(new Tensor<float>(new[] { 1, 5, 8, 8 })));
            Assert.Contains("[1, 5, 8, 8]", error.Message);
        }
    }
}
