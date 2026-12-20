using AiDotNet.Interfaces;
using AiDotNet.Diffusion.ThreeD;
using AiDotNet.Diffusion.NoisePredictors;
using AiDotNet.Tests.ModelFamilyTests.Base;

namespace AiDotNet.Tests.ModelFamilyTests.Diffusion;

public class ShapEModelTests : DiffusionModelTestBase<float>
{
    // Shap-E's latent is a 1024-dim shape vector (SHAPE_LATENT_DIM), i.e. a single 1024-channel token,
    // not a [4,32,32] image latent. The canonical DiT input is therefore [1, 1024, 1, 1].
    protected override int[] InputShape => [1, 1024, 1, 1];
    protected override int[] OutputShape => [1, 1024, 1, 1];

    // Shap-E defaults to a foundation-scale latent DiT (hidden 768, 16 layers): a single forward exceeds
    // the 120s model-family budget. Inject a tiny same-architecture DiT — the 1024-d shape latent
    // (inputChannels), patchSize (1) and contextDim (1024) stay paper-correct; only hidden width / depth /
    // head count shrink.
    protected override IDiffusionModel<float> CreateModel()
        => new ShapEModel<float>(
            latentPredictor: new DiTNoisePredictor<float>(
                inputChannels: 1024, hiddenSize: 128, numLayers: 2, numHeads: 4,
                patchSize: 1, contextDim: 1024, latentSpatialSize: 1, seed: 42));

    // #2576: a pixel-shape Generate decoded the 1024-channel sample through the 4-channel image VAE, which (since
    // the VAE rejects latents of another width) threw "This VAE decodes 4-channel latents; got 1024 channels".
    // The sample is the model's own output, so it comes back undecoded.
    [Xunit.Fact]
    public void Generate_WithAPixelShape_ReturnsTheSampleWithoutTheImageVae()
    {
        using var model = (AiDotNet.Diffusion.DiffusionModelBase<float>)CreateModel();
        var result = model.Generate([1, 3, 8, 8], numInferenceSteps: 2, seed: 1);
        Xunit.Assert.Equal(1024, result.Shape[1]);
        for (int i = 0; i < result.Length; i++)
            Xunit.Assert.True(!float.IsNaN(result[i]) && !float.IsInfinity(result[i]), $"Non-finite value at {i}.");
    }

    /// <summary>An image encoded through the image VAE still decodes back to an image of the same size.</summary>
    [Xunit.Fact]
    public void ImageLatent_RoundTripsThroughTheImageVae()
    {
        using var model = (AiDotNet.Diffusion.LatentDiffusionModelBase<float>)CreateModel();
        var image = new AiDotNet.Tensors.LinearAlgebra.Tensor<float>(new[] { 1, 3, 32, 32 });
        for (int i = 0; i < image.Length; i++) image[i] = (float)Math.Sin(0.1 * i);
        var latent = model.EncodeToLatent(image, sampleMode: false);
        Xunit.Assert.Equal(model.VAE.LatentChannels, latent.Shape[1]);
        var decoded = model.DecodeFromLatent(latent);
        Xunit.Assert.Equal(image.Shape.ToArray(), decoded.Shape.ToArray());
    }
}
