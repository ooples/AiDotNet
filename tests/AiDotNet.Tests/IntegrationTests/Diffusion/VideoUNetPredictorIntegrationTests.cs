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
        var time = Make2D(rows: 1, cols: 4, seed: 3);
        var output = block.Forward(video, time);

        for (int c = 0; c < C; c++)
        for (int f = 0; f < F; f++)
        {
            float p00 = output[0, c, f, 0, 0];
            Assert.Equal(p00, output[0, c, f, 0, 1], precision: 4);
            Assert.Equal(p00, output[0, c, f, 1, 0], precision: 4);
            Assert.Equal(p00, output[0, c, f, 1, 1], precision: 4);
        }
        Assert.NotEqual(output[0, 0, 0, 0, 0], output[0, 0, F - 1, 0, 0]);

        // Mixing across frames: with frame 0 and the timestep unchanged, changing only its neighbour frame 1 changes
        // frame 0's output (an identity or per-frame block would leave it as it was).
        var neighbourData = (float[])data.Clone();
        for (int c = 0; c < C; c++)
        for (int i = 0; i < H * W; i++)
            neighbourData[(c * F + 1) * H * W + i] += 5f;
        var neighbourOutput = block.Forward(new Tensor<float>(neighbourData, new[] { B, C, F, H, W }), time);
        double frame0Change = 0;
        for (int c = 0; c < C; c++)
        for (int h = 0; h < H; h++)
        for (int w = 0; w < W; w++)
            frame0Change += Math.Abs(neighbourOutput[0, c, 0, h, w] - output[0, c, 0, h, w]);
        Assert.True(frame0Change > 1e-4, $"Frame 0's output did not change when frame 1 did (total change {frame0Change}).");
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

    /// <summary>
    /// The image condition is added per channel to every frame of the channels-first features: frame 0 at full
    /// strength, the others at 0.1. Two channels, three frames, one pixel, image values [10, 20]: channel 0 gains
    /// [10, 1, 1] and channel 1 [20, 2, 2] (flattening frames and channels together gave [10, 20, 1] and [2, 1, 2]).
    /// </summary>
    [Fact(Timeout = 60000)]
    public async System.Threading.Tasks.Task AddImageCondition_AddsEachChannelsImageValueToEveryFrame()
    {
        await System.Threading.Tasks.Task.Yield();
        var predictor = new VideoUNetPredictor<float>(
            inputChannels: 1, outputChannels: 1, baseChannels: 8,
            channelMultipliers: new[] { 1 }, numResBlocks: 1,
            attentionResolutions: new int[0], numTemporalLayers: 1,
            contextDim: 0, numHeads: 1, supportsImageConditioning: false,
            inputHeight: 2, inputWidth: 2, numFrames: 2, clipTokenLength: 1);
        var method = typeof(VideoUNetPredictor<float>).GetMethod("AddImageCondition", BindingFlags.NonPublic | BindingFlags.Instance)
            ?? throw new InvalidOperationException("AddImageCondition not found.");

        var features = new Tensor<float>(new[] { 1, 2, 3, 1, 1 });
        var image = new Tensor<float>(new float[] { 10f, 20f }, new[] { 1, 2, 1, 1 });
        var result = (Tensor<float>)method.Invoke(predictor, new object[] { features, image, 3 })!;

        Assert.Equal(new[] { 1, 2, 3, 1, 1 }, result.Shape.ToArray());
        var expected = new[,] { { 10f, 1f, 1f }, { 20f, 2f, 2f } };
        for (int c = 0; c < 2; c++)
        for (int f = 0; f < 3; f++)
            Assert.Equal(expected[c, f], result[0, c, f, 0, 0], precision: 4);
    }

    /// <summary>
    /// A batch of two clips with a batch of two text contexts and one timestep is predicted clip by clip. The spatial
    /// cross-attention runs on the [batch * frames] frame batch, so each clip's context is repeated once per frame, as
    /// diffusers' UNet3DConditionModel does (<c>encoder_hidden_states.repeat_interleave(num_frames, dim=0)</c>).
    /// Before the fix the conditioned call threw "Context batch dimension (2) must match query batch (4) or be 1."
    /// </summary>
    [Fact(Timeout = 120000)]
    public async System.Threading.Tasks.Task PredictNoise_ConditionedBatchOfTwo_EqualsEachClipAlone()
    {
        await System.Threading.Tasks.Task.CompletedTask;
        static Tensor<double> Wave(int[] shape, int phase, int offset = 0)
        {
            var t = new Tensor<double>(shape);
            for (int i = 0; i < t.Length; i++) t.SetFlat(i, 0.5 * Math.Sin(phase + (0.7548776662466927 * (i + offset))));
            return t;
        }

        var unet = new VideoUNetPredictor<double>(inputChannels: 4, baseChannels: 32, channelMultipliers: new[] { 1, 2 },
            numResBlocks: 1, attentionResolutions: new[] { 1, 2 }, numTemporalLayers: 1, contextDim: 16, numHeads: 2,
            supportsImageConditioning: false, inputHeight: 8, inputWidth: 8, numFrames: 2, clipTokenLength: 3, seed: 1);
        int clipSize = 4 * 2 * 8 * 8, contextSize = 3 * 16;
        var batch = unet.PredictNoise(Wave(new[] { 2, 4, 2, 8, 8 }, 1), 500, Wave(new[] { 2, 3, 16 }, 2)).ToArray();
        Assert.Equal(2 * clipSize, batch.Length);

        for (int clip = 0; clip < 2; clip++)
        {
            var alone = unet.PredictNoise(Wave(new[] { 1, 4, 2, 8, 8 }, 1, clip * clipSize), 500,
                Wave(new[] { 1, 3, 16 }, 2, clip * contextSize)).ToArray();
            double worst = 0;
            for (int i = 0; i < clipSize; i++) worst = Math.Max(worst, Math.Abs(alone[i] - batch[(clip * clipSize) + i]));
            Assert.True(worst < 1e-9, $"clip {clip}: batched prediction differs from the clip alone by {worst:G3}");
        }

        // The two contexts differ, so the two clips' predictions must too (each clip reads its own context).
        var swapped = unet.PredictNoise(Wave(new[] { 1, 4, 2, 8, 8 }, 1), 500, Wave(new[] { 1, 3, 16 }, 2, contextSize)).ToArray();
        double contextEffect = 0;
        for (int i = 0; i < clipSize; i++) contextEffect = Math.Max(contextEffect, Math.Abs(swapped[i] - batch[i]));
        Assert.True(contextEffect > 1e-6, $"the context did not change the prediction ({contextEffect:G3})");
    }
}
