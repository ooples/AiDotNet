using System.Linq;
using AiDotNet.Diffusion.Control;
using AiDotNet.Diffusion.NoisePredictors;
using AiDotNet.Diffusion.ThreeD;
using AiDotNet.Diffusion.VAE;
using AiDotNet.Models.Options;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Diffusion.PaperFidelity;

/// <summary>
/// Zero-1-to-3 (Liu et al. 2023, section 3.2): the conditioning is the input view's CLIP embedding concatenated with the
/// relative camera pose (delta polar, sin and cos of delta azimuth, delta radius), passed through a learned linear
/// projection back to the embedding width.
/// </summary>
public class Zero123CameraConditioningTests
{
    internal const int Width = 32;

    internal static Zero123Model<float> SmallModel(out UNetNoisePredictor<float> unet, out StandardVAE<float> vae)
    {
        var options = new DiffusionModelOptions<float>();
        options.ImageEncoder.HiddenSize = Width;
        options.ImageEncoder.NumLayers = 1;
        options.ImageEncoder.NumHeads = 2;
        unet = new UNetNoisePredictor<float>(
            inputChannels: 8, outputChannels: 4, baseChannels: 32, channelMultipliers: new[] { 1, 2 },
            numResBlocks: 1, attentionResolutions: new[] { 1 }, contextDim: Width, numHeads: 4, inputHeight: 16, seed: 1);
        vae = new StandardVAE<float>(
            inputChannels: 3, latentChannels: 4, baseChannels: 16, channelMultipliers: new[] { 1, 2 },
            numResBlocksPerLevel: 1, seed: 1);
        return new Zero123Model<float>(options: options, unet: unet, vae: vae, seed: 1);
    }

    [Fact]
    public void CameraProjection_MapsTheEmbeddingPlusFourPoseValuesBackToTheEmbeddingWidth()
    {
        var model = SmallModel(out var unet, out var vae);
        long imageEncoder = new ImageEncoder<float>(
            imageSize: 224, patchSize: 16, embedDim: Width, numLayers: 1, numHeads: 2, seed: 1).ParameterCount;

        // One linear layer from [embedding, delta polar, sin delta azimuth, cos delta azimuth, delta radius] to the
        // embedding width, with its bias.
        long projection = (Width + 4L) * Width + Width;

        Assert.Equal(unet.ParameterCount + vae.ParameterCount + imageEncoder + projection, model.ParameterCount);
    }

    private static AiDotNet.Tensors.LinearAlgebra.Tensor<float> Embedding(int tokens, int seed)
    {
        var e = new AiDotNet.Tensors.LinearAlgebra.Tensor<float>(new[] { tokens, Width });
        var random = new System.Random(seed);
        for (int t = 0; t < tokens; t++)
            for (int k = 0; k < Width; k++)
                e[t, k] = (float)(random.NextDouble() * 2 - 1);
        return e;
    }

    [Fact]
    public void FreshProjection_IsTheIdentityOnTheEmbedding()
    {
        // As the reference cc_projection is initialized: the base model's image conditioning passes through unchanged
        // until fine-tuning teaches it to read the pose.
        var projection = new Zero123CameraProjection<float>(Width);
        var embedding = Embedding(3, 1);

        var combined = projection.Combine(embedding, polarAngle: 30, azimuthAngle: 45, radiusChange: 0.5);

        Assert.Equal(embedding.Shape.ToArray(), combined.Shape.ToArray());
        var expected = embedding.ToArray();
        var actual = combined.ToArray();
        for (int i = 0; i < expected.Length; i++) Assert.Equal(expected[i], actual[i], 5);
    }

    [Fact]
    public void Combine_IsOneLinearMapOfTheEmbeddingAndPose_NotASum()
    {
        var projection = new Zero123CameraProjection<float>(Width);
        int inputs = Width + Zero123CameraProjection<float>.PoseSize;
        var weights = new float[projection.ParameterCount];
        for (int i = 0; i < weights.Length; i++) weights[i] = 0.05f * (float)System.Math.Cos(i * 0.71 + 0.3);
        projection.SetParameters(new AiDotNet.Tensors.LinearAlgebra.Vector<float>(weights));

        var embedding = Embedding(2, 2);
        var combined = projection.Combine(embedding, polarAngle: 20, azimuthAngle: 120, radiusChange: -0.3).ToArray();

        // Reference: y = [e, polar, sin az, cos az, dr] W + b, with W stored [inputs, Width] and the bias after it.
        double polar = 20 * System.Math.PI / 180, azimuth = 120 * System.Math.PI / 180;
        var pose = new[] { polar, System.Math.Sin(azimuth), System.Math.Cos(azimuth), -0.3 };
        for (int t = 0; t < 2; t++)
        {
            for (int o = 0; o < Width; o++)
            {
                double y = weights[inputs * Width + o];
                for (int i = 0; i < Width; i++) y += embedding[t, i] * weights[i * Width + o];
                for (int k = 0; k < 4; k++) y += pose[k] * weights[(Width + k) * Width + o];
                Assert.Equal(y, combined[t * Width + o], 4);
            }
        }

        // The old combination added a pose embedding to the image embedding; a learned projection mixes the embedding's
        // features, so the result is not the embedding plus anything that depends on the pose alone.
        var poseOnly = projection.Combine(
            new AiDotNet.Tensors.LinearAlgebra.Tensor<float>(new[] { 2, Width }), 20, 120, -0.3).ToArray();
        var e = embedding.ToArray();
        double gap = 0;
        for (int i = 0; i < combined.Length; i++) gap = System.Math.Max(gap, System.Math.Abs(combined[i] - (e[i] + poseOnly[i])));
        Assert.True(gap > 1e-3, "The conditioning was a plain sum of the image embedding and a pose term.");
    }

    [Fact]
    public void Clone_CarriesTheCameraProjection()
    {
        var model = SmallModel(out _, out _);
        ControlNetResidualInjectionTests.SetTrainedLikeWeights(model);
        var clone = Assert.IsType<Zero123Model<float>>(model.Clone());

        Assert.Equal(model.GetParameters().ToArray(), clone.GetParameters().ToArray());
        var embedding = Embedding(3, 3);
        Assert.Equal(
            model.CombineEmbeddings(embedding, 10, 90, 0.2).ToArray(),
            clone.CombineEmbeddings(embedding, 10, 90, 0.2).ToArray());
    }

    [Fact]
    public void SerializeRoundTrip_CarriesTheCameraProjection()
    {
        var model = SmallModel(out _, out _);
        ControlNetResidualInjectionTests.SetTrainedLikeWeights(model);
        var restored = SmallModel(out _, out _);

        restored.Deserialize(model.Serialize());

        Assert.Equal(model.CameraProjection.GetParameters().ToArray(), restored.CameraProjection.GetParameters().ToArray());
        var embedding = Embedding(3, 4);
        Assert.Equal(
            model.CombineEmbeddings(embedding, 10, 90, 0.2).ToArray(),
            restored.CombineEmbeddings(embedding, 10, 90, 0.2).ToArray());
    }
}
