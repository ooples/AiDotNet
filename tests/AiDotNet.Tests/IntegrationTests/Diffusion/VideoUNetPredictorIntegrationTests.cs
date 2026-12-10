using System;
using System.Reflection;
using AiDotNet.Diffusion.NoisePredictors;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors;
using AiDotNet.Tensors.Engines;
using Xunit;

namespace AiDotNet.Tests.IntegrationTests.Diffusion;

/// <summary>
/// Unit tests for <see cref="VideoUNetPredictor{T}"/>'s temporal-processing and
/// FiLM-conditioning helpers. Tests exercise the private helpers directly via
/// reflection — the full 5D forward pass has pre-existing architectural issues
/// in the channel-tracking between SpatialResBlock (Dense layer on 4D image) and
/// the decoder's concat-then-FiLM sequence, which are outside the scope of the
/// timestep FiLM / temporal-mixing PR under review. Testing the helpers
/// directly isolates the fixes this PR introduces from those broader issues.
/// </summary>
public class VideoUNetPredictorIntegrationTests
{
    private static Tensor<float> MakeVideo(int batch, int channels, int frames, int h, int w, int seed = 42)
    {
        var shape = new[] { batch, channels, frames, h, w };
        int length = 1;
        foreach (var d in shape) length *= d;
        var data = new float[length];
        var rng = AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(seed);
        for (int i = 0; i < length; i++) data[i] = (float)(rng.NextDouble() * 2 - 1);
        return new Tensor<float>(data, shape);
    }

    private static Tensor<float> Make2D(int rows, int cols, int seed = 42)
    {
        int length = rows * cols;
        var data = new float[length];
        var rng = AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(seed);
        for (int i = 0; i < length; i++) data[i] = (float)(rng.NextDouble() * 2 - 1);
        return new Tensor<float>(data, new[] { rows, cols });
    }

    /// <summary>
    /// The temporal ResNet block (diffusers <c>TemporalResnetBlock</c>) convolves over the frame axis, so one block
    /// returns a clip of the input's shape at every frame count: the property that lets Stable Video Diffusion's
    /// U-Net generate clips of any length from the same weights.
    /// </summary>
    [Fact(Timeout = 60000)]
    public async System.Threading.Tasks.Task TemporalResnetBlock_PreservesShapeAtEveryFrameCount()
    {
        await System.Threading.Tasks.Task.CompletedTask;
        var block = new TemporalResnetBlock3DLayer<float>(channels: 4, timeEmbeddingDim: 8);
        var time = Make2D(rows: 1, cols: 8, seed: 7);
        Assert.Equal(3, block.TemporalKernelDepth);
        foreach (int frames in new[] { 1, 3, 14, 25 })
        {
            var video = MakeVideo(batch: 2, channels: 4, frames: frames, h: 3, w: 2, seed: frames);
            var output = block.Forward(video, time);
            Assert.Equal(video.Shape.ToArray(), output.Shape.ToArray());
        }
    }

    /// <summary>
    /// The block's convolutions are (3, 1, 1): they mix values across frames but never across height or width. A
    /// clip whose every frame is a constant plane therefore stays constant within each frame, while the frames
    /// still differ from one another.
    /// </summary>
    [Fact(Timeout = 60000)]
    public async System.Threading.Tasks.Task TemporalResnetBlock_MixesAcrossFramesOnly()
    {
        await System.Threading.Tasks.Task.CompletedTask;
        int B = 1, C = 2, F = 4, H = 2, W = 2;
        var data = new float[B * C * F * H * W];
        for (int c = 0; c < C; c++)
        for (int f = 0; f < F; f++)
        for (int i = 0; i < H * W; i++)
            data[(c * F + f) * H * W + i] = (f + 1) * (c + 1); // constant within each frame
        var video = new Tensor<float>(data, new[] { B, C, F, H, W });

        var block = new TemporalResnetBlock3DLayer<float>(channels: C, timeEmbeddingDim: 4);
        var output = block.Forward(video, Make2D(rows: 1, cols: 4, seed: 3));

        for (int c = 0; c < C; c++)
        for (int f = 0; f < F; f++)
        {
            float p00 = output[0, c, f, 0, 0];
            Assert.Equal(p00, output[0, c, f, 0, 1], precision: 4);
            Assert.Equal(p00, output[0, c, f, 1, 0], precision: 4);
            Assert.Equal(p00, output[0, c, f, 1, 1], precision: 4);
        }
        Assert.NotEqual(output[0, 0, 0, 0, 0], output[0, 0, F - 1, 0, 0]);
    }

    /// <summary>
    /// Verifies FiLM conditioning actually modulates the feature map — without
    /// modulation, the output would equal the input. Apply FiLM via reflection
    /// with a timestep embedding that produces non-zero scale and shift; output
    /// should differ from input.
    /// </summary>
    [Fact(Timeout = 60000)]
    public async System.Threading.Tasks.Task ApplyFiLMConditioning_ModulatesFeatureMap()
    {
        await System.Threading.Tasks.Task.CompletedTask;
        var predictor = new VideoUNetPredictor<float>(
            inputChannels: 1, outputChannels: 1, baseChannels: 8,
            channelMultipliers: new[] { 1 }, numResBlocks: 1,
            attentionResolutions: new int[0], numTemporalLayers: 1,
            contextDim: 0, numHeads: 1, supportsImageConditioning: false,
            inputHeight: 2, inputWidth: 2, numFrames: 2, clipTokenLength: 1);

        // 2D feature map: batch=1, channels=4, H=2, W=2. All values = 1 so any
        // non-zero FiLM scale/shift produces a detectable delta.
        int channels = 4;
        int H = 2, W = 2;
        var xData = new float[1 * channels * H * W];
        for (int i = 0; i < xData.Length; i++) xData[i] = 1.0f;
        var x = new Tensor<float>(xData, new[] { 1, channels, H, W });

        // Projection Dense(16 timeEmbedDim, channels*2=8).
        int timeEmbedDim = 16;
        var projection = new DenseLayer<float>( outputSize: channels * 2);
        projection.Forward(Make2D(rows: 1, cols: timeEmbedDim)); // force lazy init

        // 1D timeEmbed [timeEmbedDim] — covers the broadcast-to-all-batches case.
        var timeEmbed = new Tensor<float>(new float[timeEmbedDim], new[] { timeEmbedDim });
        for (int i = 0; i < timeEmbedDim; i++) timeEmbed[i] = 0.5f;

        var method = typeof(VideoUNetPredictor<float>).GetMethod(
            "ApplyFiLMConditioning",
            BindingFlags.Instance | BindingFlags.NonPublic);
        Assert.NotNull(method);

        var output = (Tensor<float>)(method.Invoke(predictor, new object[] { projection, x, timeEmbed, /*isVideo*/ false }) ?? throw new InvalidOperationException("(Tensor<float>)method.Invoke(predictor, new object[] { projection, x, timeEmb... is null where it is required."));

        // Output shape must match input shape.
        Assert.Equal(x.Shape.Length, (output ?? throw new InvalidOperationException("output is null where it is required.")).Shape.Length);
        for (int i = 0; i < x.Shape.Length; i++) Assert.Equal(x.Shape[i], output.Shape[i]);

        // FiLM: x = x * (1 + scale) + shift. With x=1 everywhere, output must
        // differ from x (unless scale=0 and shift=0, which is statistically
        // improbable for random-init Dense weights). Assert at least ONE element
        // differs by more than a tiny tolerance.
        bool anyDifference = false;
        for (int i = 0; i < output.Length; i++)
        {
            if (Math.Abs(output[i] - x[i]) > 1e-4f) { anyDifference = true; break; }
        }
        Assert.True(anyDifference,
            "FiLM conditioning did not modulate the feature map — output identical to input. " +
            "The timestep embedding is not threading through the projection path correctly.");
    }
}
