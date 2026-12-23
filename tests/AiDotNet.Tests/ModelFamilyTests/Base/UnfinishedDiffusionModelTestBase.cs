using System;
using AiDotNet.Diffusion;
using AiDotNet.Models.Options;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.ModelFamilyTests.Base;

/// <summary>
/// A model that does not compute what its paper describes yet: it refuses to train and to generate, and says what is missing.
/// Rebuilding the model means deriving its tests from <see cref="DiffusionModelTestBase{TNum}"/> again.
/// </summary>
public abstract class UnfinishedDiffusionModelTestBase
{
    protected abstract LatentDiffusionModelBase<float> CreateModel();

    protected static DiffusionModelOptions<float> SmallOptions
    {
        get
        {
            var options = new DiffusionModelOptions<float> { Seed = 1 };
            options.NoisePredictor.BaseChannels = 32;
            options.NoisePredictor.NumResBlocks = 1;
            options.Vae.BaseChannels = 32;
            options.Vae.NumResBlocksPerLevel = 1;
            return options;
        }
    }

    [Fact]
    public void UsingIt_SaysWhatIsMissing()
    {
        using var model = CreateModel();
        var latent = new Tensor<float>(new[] { 1, model.LatentChannels, 8, 8 });
        var image = new Tensor<float>(new[] { 1, 3, 64, 64 });
        var mask = new Tensor<float>(new[] { 1, 1, 64, 64 });
        var uses = new Action[]
        {
            () => model.Predict(latent),
            () => model.PredictNoise(latent, 1),
            () => model.Generate(new[] { 1, 3, 64, 64 }, 1),
            () => model.GenerateFromText("a cat"),
            () => model.GenerateFromImages(new DiffusionImageConditions<float> { SourceImage = image, Mask = mask }, "a cat"),
            () => model.ImageToImage(image, "a cat"),
            () => model.Inpaint(image, mask, "a cat"),
            () => model.Train(image, image)
        };
        Assert.All(uses, use =>
        {
            string message = Assert.Throws<NotSupportedException>(use).Message;
            Assert.StartsWith(model.GetType().Name.Split('`')[0] + " can't be used yet", message);
            Assert.Contains("arXiv:", message);
        });
    }
}
