using AiDotNet.Interfaces;
using AiDotNet.Diffusion.ThreeD;
using AiDotNet.Tests.ModelFamilyTests.Base;

namespace AiDotNet.Tests.ModelFamilyTests.Diffusion;

// #1714: back in the default gate. The HeavyTimeout deferral here was measured away: in the
// nightly lane (run 38117342722, one class per process under a managed heap cap of 70% of
// runner RAM) this class ran 13 of 13 tests green, slowest 3.8 s and no OutOfMemoryException
// -- far inside the 120 s per-test gate. Re-defer only against a fresh measurement.
public class PointEModelTests : DiffusionModelTestBase<float>
{
    protected override int[] InputShape => [1, 6, 32, 32];
    protected override int[] OutputShape => [1, 6, 32, 32];

    // Build the point-cloud DiT predictor at a REDUCED scale instead of the default (hiddenSize 512 x
    // 12 layers), whose train-then-forward loop tips over the 120s gate under shard load. Shape-critical
    // dims preserved (inputChannels = POINTE_LATENT_CHANNELS 6, contextDim 1024, latentSpatialSize 32).
    protected override IDiffusionModel<float> CreateModel()
        => new PointEModel<float>(
            pointCloudPredictor: new AiDotNet.Diffusion.NoisePredictors.DiTNoisePredictor<float>(
                inputChannels: 6, hiddenSize: 64, numLayers: 2, numHeads: 2,
                patchSize: 2, contextDim: 1024, latentSpatialSize: 32, seed: 42),
            seed: 42);

    // #2576: a pixel-shape Generate decoded the 6-channel sample through the 4-channel image VAE, which (since
    // the VAE rejects latents of another width) threw "This VAE decodes 4-channel latents; got 6 channels".
    // The sample is the model's own output, so it comes back undecoded.
    [Xunit.Fact]
    public void Generate_WithAPixelShape_ReturnsTheSampleWithoutTheImageVae()
    {
        using var model = (AiDotNet.Diffusion.DiffusionModelBase<float>)CreateModel();
        var result = model.Generate([1, 3, 256, 256], numInferenceSteps: 2, seed: 1);
        Xunit.Assert.Equal(6, result.Shape[1]);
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
