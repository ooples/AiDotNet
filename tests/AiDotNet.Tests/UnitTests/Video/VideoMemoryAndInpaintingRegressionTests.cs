using System;
using System.Collections.Generic;
using System.Linq;
using AiDotNet.ComputerVision.Segmentation.Common;
using AiDotNet.Enums;
using AiDotNet.NeuralNetworks;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Video.Enhancement;
using AiDotNet.Video.Inpainting;
using AiDotNet.Video.Matting;
using AiDotNet.Video.Options;
using AiDotNet.Video.Restoration;
using AiDotNet.Video.Segmentation;
using AiDotNet.Video.Understanding;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Video;

/// <summary>
/// Regression tests for issue #3002: XMem memory reading, RVM ResetState, ProPainter, E2FGVI and BasicVSR++.
/// </summary>
public class VideoMemoryAndInpaintingRegressionTests
{
    private static NeuralNetworkArchitecture<double> Frame(int size) => new(
        inputType: InputType.ThreeDimensional, taskType: NeuralNetworkTaskType.Regression,
        inputHeight: size, inputWidth: size, inputDepth: 3, outputSize: 2);

    private static Tensor<double> Random(int seed, params int[] shape)
    {
        var r = AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(seed);
        var t = new Tensor<double>(shape);
        for (int i = 0; i < t.Length; i++) t[i] = r.NextDouble();
        return t;
    }

    [Fact]
    public void VideoInpaintingOptions_KeepTheMaskSeedWhenCopied()
    {
        Assert.Equal(17, new FlowLensOptions(new FlowLensOptions { Seed = 17 }).Seed);
        Assert.Equal(17, new AVIDOptions(new AVIDOptions { Seed = 17 }).Seed);
        Assert.Equal(17, new FuseFormerOptions(new FuseFormerOptions { Seed = 17 }).Seed);
        Assert.Equal(17, new STTNOptions(new STTNOptions { Seed = 17 }).Seed);
    }

    [Fact]
    public void FlowLens_TrainingMasksReplayTheModelSeedAndAdvanceEachStep()
    {
        var options = new FlowLensOptions { Seed = 17, NumFeatures = 8 };
        using var first = new MaskProbe(options);
        using var second = new MaskProbe(new FlowLensOptions(options));
        using var different = new MaskProbe(new FlowLensOptions(options) { Seed = 23 });
        using var explicitSeed = new MaskProbe(new FlowLensOptions(options) { Seed = 23 }, architectureSeed: 17);

        var firstStep = first.NextMask();
        Assert.Equal(firstStep, second.NextMask());
        Assert.Equal(firstStep, explicitSeed.NextMask());
        Assert.NotEqual(firstStep, different.NextMask());
        var secondStep = first.NextMask();
        Assert.NotEqual(firstStep, secondStep);
        Assert.Equal(secondStep, second.NextMask());
    }

    private sealed class MaskProbe : FlowLens<float>
    {
        public MaskProbe(FlowLensOptions options, int? architectureSeed = null)
            : base(new NeuralNetworkArchitecture<float>(InputType.FourDimensional, NeuralNetworkTaskType.Regression,
                inputFrames: 4, inputHeight: 32, inputWidth: 32, inputDepth: 3, outputSize: 4)
            { RandomSeed = architectureSeed }, options)
        {
        }

        public float[] NextMask() => CreateTrainingMask(4, 32, 32).ToArray();
    }

    // ---- Item 1: XMem reads memory by key-query affinity ----

    [Fact]
    public void ReadMemory_MatchesXMemGetAffinityTopKSoftmax()
    {
        // Expected: XMem memory_util get_affinity + do_softmax(top_k=3) + readout, replayed in torch 2.x on
        // K[c,m] = sin(0.3(cM+m)+0.1), V[c,m] = cos(0.7(cM+m)), Q[c,j] = sin(0.5(cHW+j)+0.2), Ck=4, M=10, Cv=3, HW=5.
        const int ck = 4, m = 10, cv = 3, hw = 5;
        var keys = new Tensor<double>(new[] { ck, m });
        var values = new Tensor<double>(new[] { cv, m });
        var query = new Tensor<double>(new[] { ck, hw });
        for (int c = 0; c < ck; c++)
            for (int i = 0; i < m; i++) keys[c, i] = Math.Sin(0.3 * (c * m + i) + 0.1);
        for (int c = 0; c < cv; c++)
            for (int i = 0; i < m; i++) values[c, i] = Math.Cos(0.7 * (c * m + i));
        for (int c = 0; c < ck; c++)
            for (int j = 0; j < hw; j++) query[c, j] = Math.Sin(0.5 * (c * hw + j) + 0.2);

        double[] expected =
        {
            0.8343690451206056, 0.7604530409554482, 0.65529118547183, 0.12685188416730142, -0.43886070579746705,
            0.427779867969766, 0.30280522177068503, 0.13552067766439727, -0.4573626600230103, -0.8077606741915311,
            -0.1893606314704302, -0.30388196231576103, -0.4509524966691875, -0.8164653650548979, -0.7790844806882599,
        };

        var readout = VideoTrackingOps.ReadMemory(keys, values, query, 3);

        Assert.Equal(new[] { cv, hw }, readout.Shape.ToArray());
        for (int i = 0; i < expected.Length; i++) Assert.Equal(expected[i], readout[i], 12);
    }

    // ---- Item 4: RVM ResetState through the base type ----

    [Fact]
    public void RVM_ResetStateThroughBaseType_ClearsTheRecurrentState()
    {
        var model = new RVM<double>(new NeuralNetworkArchitecture<double>(
            inputType: InputType.ThreeDimensional, taskType: NeuralNetworkTaskType.BinaryClassification,
            inputHeight: 32, inputWidth: 32, inputDepth: 3, outputSize: 1));
        var frame = Random(1, 3, 32, 32);

        var first = model.Predict(frame);
        model.Predict(Random(2, 3, 32, 32));
        ((NeuralNetworkBase<double>)model).ResetState();   // used to call the hidden base method
        var afterReset = model.Predict(frame);

        for (int i = 0; i < first.Length; i++) Assert.Equal(first[i], afterReset[i], 12);
    }

    // ---- Item 7: ProPainter ----

    private static ProPainter<double> SmallProPainter(int size)
        => new(Frame(size), new ProPainterOptions { NumFeatures = 8, NumTransformerBlocks = 1, NumHeads = 2 });

    private static Tensor<double> CenterMask(int size)
    {
        var mask = new Tensor<double>(new[] { 1, size, size });
        for (int y = size / 4; y < 3 * size / 4; y++)
            for (int x = size / 4; x < 3 * size / 4; x++) mask[0, y, x] = 1.0;
        return mask;
    }

    [Theory]
    [InlineData(16)]
    [InlineData(32)]
    public void ProPainter_ListInpaint_RunsAndKeepsUnmaskedPixels(int size)
    {
        // It threw at every size: the completed flow came back 8x the frame size.
        var model = SmallProPainter(size);
        var frames = Enumerable.Range(0, 3).Select(i => Random(10 + i, 3, size, size)).ToList();
        var masks = Enumerable.Range(0, 3).Select(_ => CenterMask(size)).ToList();

        var output = model.Inpaint(frames, masks);

        Assert.Equal(3, output.Count);
        for (int f = 0; f < 3; f++)
        {
            Assert.Equal(new[] { 3, size, size }, output[f].Shape.ToArray());
            for (int c = 0; c < 3; c++)
                for (int y = 0; y < size; y++)
                    for (int x = 0; x < size; x++)
                        if (masks[f][0, y, x] < 0.5) Assert.Equal(frames[f][c, y, x], output[f][c, y, x]);
        }
    }

    [Fact]
    public void ProPainter_Propagation_FillsHolesFromTheKnownNeighbor()
    {
        // Zero flow: a hole pixel takes the previous frame where that is known, else the next frame; pixels both
        // neighbors miss stay in the remaining mask.
        var model = SmallProPainter(4);
        var frame = Random(1, 1, 3, 4, 4);
        var prev = Random(2, 1, 3, 4, 4);
        var next = Random(3, 1, 3, 4, 4);
        var mask = new Tensor<double>(new[] { 1, 1, 4, 4 });
        mask[0, 0, 0, 0] = 1; mask[0, 0, 1, 1] = 1; mask[0, 0, 2, 2] = 1;
        var prevKnown = Tensor<double>.CreateDefault(new[] { 1, 1, 4, 4 }, 1.0);
        var nextKnown = Tensor<double>.CreateDefault(new[] { 1, 1, 4, 4 }, 1.0);
        prevKnown[0, 0, 1, 1] = 0; prevKnown[0, 0, 2, 2] = 0;
        nextKnown[0, 0, 2, 2] = 0;

        var (filled, remaining) = model.PropagateFromNeighbors(frame, mask, prev, prevKnown, next, nextKnown);

        for (int c = 0; c < 3; c++)
        {
            Assert.Equal(prev[0, c, 0, 0], filled[0, c, 0, 0]);
            Assert.Equal(next[0, c, 1, 1], filled[0, c, 1, 1]);
            Assert.Equal(frame[0, c, 2, 2], filled[0, c, 2, 2]);
            Assert.Equal(frame[0, c, 3, 3], filled[0, c, 3, 3]);
        }

        for (int i = 0; i < 16; i++) Assert.Equal(i == 10 ? 1.0 : 0.0, remaining[i]);
    }

    [Fact]
    public void ProPainter_TensorInpaint_ReturnsTheClip()
    {
        // It returned a [3, 3, 1, 1] tensor.
        const int size = 16;
        var model = SmallProPainter(size);
        var frames = Random(4, 3, 3, size, size);
        var masks = new Tensor<double>(new[] { 3, 1, size, size });
        for (int i = 0; i < 3; i++)
        {
            var m = CenterMask(size);
            for (int p = 0; p < size * size; p++) masks[i * size * size + p] = m[p];
        }

        var output = model.Inpaint(frames, masks);

        Assert.Equal(new[] { 3, 3, size, size }, output.Shape.ToArray());
        Assert.Equal(frames[0, 0, 0, 0], output[0, 0, 0, 0]);
    }

    // ---- Item 8: E2FGVI tensor overload ----

    [Fact]
    public void E2FGVI_TensorInpaint_AcceptsDocumentedMasks_AndMatchesTheListPath()
    {
        const int size = 16;
        var model = new E2FGVI<double>(Frame(size), new E2FGVIOptions { NumFeatures = 8 });
        var frames = Random(5, 3, 3, size, size);
        var masks = new Tensor<double>(new[] { 3, 1, size, size });
        for (int i = 0; i < 3; i++)
            for (int y = 4; y < 12; y++)
                for (int x = 4; x < 12; x++) masks[i, 0, y, x] = 1.0;

        var output = model.Inpaint(frames, masks);   // threw with [N, 1, H, W] masks

        Assert.Equal(new[] { 3, 3, size, size }, output.Shape.ToArray());
        var frameList = Enumerable.Range(0, 3).Select(i => Slice(frames, i)).ToList();
        var maskList = Enumerable.Range(0, 3).Select(i => Slice(masks, i)).ToList();
        var listOutput = model.Inpaint(frameList, maskList);
        for (int f = 0; f < 3; f++)
            for (int i = 0; i < listOutput[f].Length; i++)
                Assert.Equal(listOutput[f][i], output[f * listOutput[f].Length + i], 10);
    }

    private static Tensor<double> Slice(Tensor<double> t, int index)
    {
        int per = t.Length / t.Shape[0];
        var shape = t.Shape.ToArray().Skip(1).ToArray();
        var s = new Tensor<double>(shape);
        for (int i = 0; i < per; i++) s[i] = t[index * per + i];
        return s;
    }

    // ---- Item 9: BasicVSR++ Upscale ----

    [Fact]
    public void BasicVSRPlusPlus_Upscale_RunsThePropagationGraph()
    {
        const int size = 16;
        var model = new BasicVSRPlusPlus<double>(Frame(size),
            options: new BasicVSRPlusPlusOptions { ScaleFactor = 2, NumFeatures = 8, NumResidualBlocks = 1, NumPropagations = 1 });
        var clip = Random(6, 3, 3, size, size);

        var upscaled = model.Upscale(clip);   // threw for every input

        Assert.Equal(new[] { 3, 3, size * 2, size * 2 }, upscaled.Shape.ToArray());
        Assert.All(upscaled.ToArray(), v => Assert.False(double.IsNaN(v)));
    }

    // ---- Item 10: VRT temporal interaction and [B, T, C, H, W] clips ----

    private static VRT<double> SmallVrt()
        => new(Frame(16), new VRTOptions { EmbedDim = 8, NumFrames = 3, NumBlocks = 4, ScaleFactor = 2 });

    [Fact]
    public void VRT_OutputFrameDependsOnItsNeighbors()
    {
        // Each output frame used to depend only on its own input frame.
        var model = SmallVrt();
        var clip = Random(7, 3, 3, 16, 16);
        var changed = clip.Clone();
        for (int i = 3 * 16 * 16; i < 2 * 3 * 16 * 16; i++) changed[i] = 1.0 - changed[i];   // invert frame 1

        var a = model.Restore(clip);
        var b = model.Restore(changed);

        Assert.Equal(new[] { 3, 3, 32, 32 }, a.Shape.ToArray());
        int per = 3 * 32 * 32;
        double frame0 = 0;
        for (int i = 0; i < per; i++) frame0 = Math.Max(frame0, Math.Abs(a[i] - b[i]));
        Assert.True(frame0 > 1e-9, "Frame 0's output must depend on frame 1.");
    }

    [Fact]
    public void VRT_BatchedClip_MatchesEachClip()
    {
        var model = SmallVrt();
        var clip = Random(8, 2, 3, 16, 16);
        var batched = new Tensor<double>(new[] { 1, 2, 3, 16, 16 });
        for (int i = 0; i < clip.Length; i++) batched[i] = clip[i];

        var single = model.Restore(clip);
        var output = model.Restore(batched);   // threw

        Assert.Equal(new[] { 1, 2, 3, 32, 32 }, output.Shape.ToArray());
        for (int i = 0; i < single.Length; i++) Assert.Equal(single[i], output[i], 10);
    }

    // ---- Items 2-3: Cutie reads content-dependent memory; XMem and Cutie return the first-frame mask exactly ----

    private static NeuralNetworkArchitecture<double> SegArch(int size) => new(
        inputType: InputType.ThreeDimensional, taskType: NeuralNetworkTaskType.BinaryClassification,
        inputHeight: size, inputWidth: size, inputDepth: 3, outputSize: 1);

    private static Tensor<double> DiskMask(int size)
    {
        // A disk is not aligned to the stride-16 grid, so snapping it to the feature grid changes hundreds of pixels.
        var mask = new Tensor<double>(new[] { 1, size, size });
        for (int y = 0; y < size; y++)
            for (int x = 0; x < size; x++)
                if ((y - 27.3) * (y - 27.3) + (x - 35.1) * (x - 35.1) < 19.0 * 19.0) mask[0, y, x] = 1.0;
        return mask;
    }

    [Fact]
    public void XMem_ReturnsTheFirstFrameMaskExactly()
    {
        var model = new XMem<double>(SegArch(64), new XMemOptions { NumFeatures = 16 });
        var frames = Enumerable.Range(0, 2).Select(i => Random(20 + i, 3, 64, 64)).ToList();
        var mask = DiskMask(64);

        var masks = model.TrackObjectLongTerm(frames, mask);

        for (int i = 0; i < mask.Length; i++) Assert.Equal(mask[i], masks[0][i]);
    }

    [Fact]
    public void Cutie_ReturnsTheFirstFrameMaskExactly_AndLaterMasksDependOnTheFrame()
    {
        var model = new Cutie<double>(SegArch(64), options: new CutieOptions { NumFeatures = 16, MemorySize = 4 });
        var mask = DiskMask(64);
        var first = Random(30, 3, 64, 64);

        var a = model.TrackObject(new List<Tensor<double>> { first, Random(31, 3, 64, 64) }, mask);
        var b = model.TrackObject(new List<Tensor<double>> { first, Random(32, 3, 64, 64) }, mask);

        for (int i = 0; i < mask.Length; i++) Assert.Equal(mask[i], a[0][i]);

        // With one memory frame the old per-pixel softmax over memory frames had weight 1, so frame 1's mask was the
        // same whatever its content.
        double diff = 0;
        for (int i = 0; i < a[1].Length; i++) diff = Math.Max(diff, Math.Abs(a[1][i] - b[1][i]));
        Assert.True(diff > 1e-12, "Frame 1's mask must depend on frame 1's content.");
    }

    // ---- Item 5: InternVideo2 mixes frames and pools to one clip embedding ----

    [Fact]
    public void InternVideo2_EncodeVideo_PoolsToOneEmbeddingThatDependsOnEveryFrame()
    {
        var model = new InternVideo2<double>(
            new NeuralNetworkArchitecture<double>(InputType.ThreeDimensional, NeuralNetworkTaskType.Regression,
                inputHeight: 32, inputWidth: 32, inputDepth: 3, outputSize: 32),
            new InternVideo2Options { EmbedDim = 32, NumHeads = 2, NumEncoderLayers = 1, NumFrames = 4, PatchSize = 8 });
        var clip = Random(40, 4, 3, 32, 32);
        var changed = clip.Clone();
        for (int i = 3 * 3 * 32 * 32; i < changed.Length; i++) changed[i] = 1.0 - changed[i];   // invert frame 3

        var a = model.EncodeVideo(clip);   // was [4, 32, 1, 512]: one token map per frame
        var b = model.EncodeVideo(changed);

        Assert.Equal(1, a.Rank);
        double diff = 0;
        for (int i = 0; i < a.Length; i++) diff = Math.Max(diff, Math.Abs(a[i] - b[i]));
        Assert.True(diff > 1e-12);
    }
}
