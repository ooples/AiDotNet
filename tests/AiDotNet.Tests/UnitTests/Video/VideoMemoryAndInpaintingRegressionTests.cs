using System;
using System.Collections.Generic;
using System.Linq;
using AiDotNet.ComputerVision.Segmentation.Common;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Video.Enhancement;
using AiDotNet.Video.FrameInterpolation;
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
    private readonly Xunit.Abstractions.ITestOutputHelper _output;

    public VideoMemoryAndInpaintingRegressionTests(Xunit.Abstractions.ITestOutputHelper output) => _output = output;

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

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void VRT_ResidualLayersWithOneChannel_RefuseAClipButRestoreAFrame(bool customLayers)
    {
        // The normalized single-channel features are all zero, so the frames silently stopped seeing each other.
        const int size = 16;
        using var model = customLayers
            ? new VRT<float>(PixelArch(size, new ILayer<float>[]
            {
                new ConvolutionalLayer<float>(1, 3, 1, 1),
                new ResidualLayer<float>(new ConvolutionalLayer<float>(1, 3, 1, 1), (IActivationFunction<float>?)null),
                new ConvolutionalLayer<float>(3, 3, 1, 1),
            }))
            : new VRT<float>(PixelArch(size), new VRTOptions { EmbedDim = 1, NumFrames = 2, NumBlocks = 2, ScaleFactor = 2 });
        var clip = Pixels(size, 0, 1);

        var refusal = Assert.Throws<InvalidOperationException>(() => model.Predict(clip));
        Assert.Contains("one output channel", refusal.Message);
        Assert.Contains("one output channel", Assert.Throws<InvalidOperationException>(() => model.Train(clip, clip)).Message);

        var frame = Pixels(size, 0).Reshape(new[] { 3, size, size });
        int restored = customLayers ? size : size * 2;
        Assert.Equal(new[] { 3, restored, restored }, model.Predict(frame).Shape.ToArray());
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

    // ---- Training and prediction share one pixel scale ----

    private static NeuralNetworkArchitecture<float> PixelArch(int size, IEnumerable<ILayer<float>>? layers = null) => new(
        inputType: InputType.ThreeDimensional, taskType: NeuralNetworkTaskType.Regression,
        inputHeight: size, inputWidth: size, inputDepth: 3, outputSize: 3, layers: layers?.ToList());

    // A smooth moving pattern in 0-255 pixels, so the frames between two frames are predictable.
    private static Tensor<float> Pixels(int size, params double[] times)
    {
        var clip = new Tensor<float>(new[] { times.Length, 3, size, size });
        for (int t = 0; t < times.Length; t++)
            for (int c = 0; c < 3; c++)
                for (int y = 0; y < size; y++)
                    for (int x = 0; x < size; x++)
                        clip[t, c, y, x] = (float)(60 + 25 * c + 50 * Math.Sin(6.28 * ((x + 0.5) / size + 0.05 * times[t]))
                            * Math.Cos(6.28 * (y + 0.5) / size));
        return clip;
    }

    private static (NeuralNetworkBase<float> Model, Tensor<float> Input, Tensor<float> Target) PixelCase(string name)
    {
        const int size = 16;
        var pair = Pixels(size, 0, 2).Reshape(new[] { 6, size, size });
        var middle = Pixels(size, 1).Reshape(new[] { 3, size, size });
        var clip = Pixels(size, 0, 1);
        var upscaled = Pixels(size * 2, 0, 1);
        return name switch
        {
            "RIFE" => (new RIFE<float>(PixelArch(size), new RIFEOptions { NumFeatures = 8, NumFlowBlocks = 1 }), pair, middle),
            "FILM" => (new FILM<float>(PixelArch(size), options: new FILMOptions { NumScales = 3, NumFeatures = 16 }), pair, middle),
            "E2FGVI" => (new E2FGVI<float>(PixelArch(size), new E2FGVIOptions { NumFeatures = 8 }), clip, clip),
            "ProPainter" => (new ProPainter<float>(PixelArch(size),
                new ProPainterOptions { NumFeatures = 8, NumTransformerBlocks = 1, NumHeads = 2 }), clip, clip),
            "VRT" => (new VRT<float>(PixelArch(size),
                new VRTOptions { EmbedDim = 8, NumFrames = 2, NumBlocks = 4, ScaleFactor = 2 }), clip, upscaled),
            "BasicVSRPlusPlus" => (new BasicVSRPlusPlus<float>(PixelArch(size), options: new BasicVSRPlusPlusOptions
                { ScaleFactor = 2, NumFeatures = 8, NumResidualBlocks = 1, NumPropagations = 1 }), clip, upscaled),
            "VideoGigaGAN" => (new VideoGigaGAN<float>(PixelArch(size), new VideoGigaGANOptions
                { ScaleFactor = 2, NumFeatures = 8, NumResBlocks = 1, NumStyleLayers = 1, FlowPyramidLevels = 1 }), clip, upscaled),
            "MIAVSR" => (new MIAVSR<float>(PixelArch(size), new MIAVSROptions
                {
                    NumFeatures = 8, NumHeads = 2, WindowSize = 4, FeedForwardRatio = 2, NumPropagationBranches = 2,
                    BlocksPerBranch = 1, ScaleFactor = 2, ReconstructionChannels = 8, Seed = 1234
                }), clip.Reshape(new[] { 1, 2, 3, size, size }), upscaled.Reshape(new[] { 1, 2, 3, size * 2, size * 2 })),
            "ABME-custom" => (new ABME<float>(PixelArch(size, CustomLayers())), pair.Reshape(new[] { 1, 6, size, size }),
                middle.Reshape(new[] { 1, 3, size, size })),
            "STTN" or "FuseFormer" or "FlowLens" => (Inpainter(name, size), clip, clip),
            "StableVideoSR-custom" => (new StableVideoSR<float>(PixelArch(size, CustomLayers())), clip, clip),
            "BasicVSR-custom" => (new BasicVSR<float>(PixelArch(size, CustomLayers())), clip, clip),
            _ => throw new ArgumentOutOfRangeException(nameof(name)),
        };
    }

    [Theory]
    [InlineData(2)]
    [InlineData(1)]
    public void BasicVSRPlusPlus_NamedActivations_BelongToThePredictionOfTheSameFrames(int frames)
    {
        // The activations came from raw 0-255 frames while Predict divides them by 255; a single frame was refused.
        const int size = 16;
        var (model, clip, _) = PixelCase("BasicVSRPlusPlus");
        using var owned = model;
        var input = frames == 1 ? Pixels(size, 0).Reshape(new[] { 3, size, size }) : clip;

        var predicted = model.Predict(input).ToArray();
        var activations = model.GetNamedLayerActivations(input);

        int per = 3 * size * 2 * size * 2;
        Assert.Equal(frames * per, predicted.Length);
        for (int f = 0; f < frames; f++)
        {
            Assert.Contains($"FeatExtract_Frame{f}", activations.Keys);
            Assert.Contains($"Propagated_Frame{f}", activations.Keys);
            var output = activations[$"Output_Frame{f}"].ToArray();
            Assert.Equal(per, output.Length);
            for (int i = 0; i < per; i++)
                Assert.Equal(predicted[f * per + i], Math.Min(255f, Math.Max(0f, output[i] * 255f)), 0.01f);
        }
        Assert.Equal(frames > 1, activations.ContainsKey("Flow_Forward_0"));
    }

    [Theory]
    [InlineData(7, 598922)]
    [InlineData(5, 404116)]
    [InlineData(3, 259682)]
    public void FuseFormerTransformer_HasTheWidthsOfThePaper_AndTakesOtherFrameSizes(int patchSize, int parameters)
    {
        // Tokens of 128 values, one block, 8 x 8 encoded frames and a stride of 3, so 3 x 3 patches a frame. F3N holds
        // 10 x floor(4d / (10 k^2)) values per pixel (Liu et al. 2021, Sec. 3.3): 10, 20 and 50.
        using var layer = new FuseFormerTransformerLayer<float>(32, 1, 4, patchSize, 8, 8);

        Assert.Equal(parameters, layer.GetParameters().Length);
        foreach (var (height, width) in new[] { (8, 8), (9, 12), (1, 2) })
        {
            var frames = new Tensor<float>(new[] { 2, 32, height, width });
            for (int i = 0; i < frames.Length; i++) frames[i] = (float)Math.Sin(0.7 * i);
            var output = layer.Forward(frames);
            Assert.Equal(frames.Shape.ToArray(), output.Shape.ToArray());
            Assert.All(output.ToArray(), v => Assert.False(float.IsNaN(v) || float.IsInfinity(v)));
        }
    }

    [Fact]
    public void FuseFormerTransformer_FramesOfOneClipAttendToEachOther()
    {
        // Attention mixes the frames it is given: changing frame 1 must change frame 0's output. A layer that passed its
        // input through, or attended within each frame only, would leave frame 0 as it was.
        using var layer = new FuseFormerTransformerLayer<float>(32, 1, 4, 3, 8, 8);
        var first = new Tensor<float>(new[] { 2, 32, 8, 8 });
        for (int i = 0; i < first.Length; i++) first[i] = (float)Math.Sin(0.7 * i);
        var second = first.Clone();
        int perFrame = 32 * 8 * 8;
        for (int i = perFrame; i < 2 * perFrame; i++) second[i] = (float)Math.Cos(1.3 * i);

        var a = layer.Forward(first).ToArray();
        var b = layer.Forward(second).ToArray();

        double frame0Change = 0, frame0Input = 0;
        for (int i = 0; i < perFrame; i++)
        {
            frame0Change += Math.Abs(a[i] - b[i]);
            frame0Input += Math.Abs(first[i] - second[i]);
        }
        Assert.Equal(0.0, frame0Input);
        Assert.True(frame0Change > 1e-4, $"frame 0 did not change when frame 1 did ({frame0Change})");
    }

    [Theory]
    [InlineData(16)]
    [InlineData(32)]
    public void FuseFormer_KeepsItsPositionsAndBias_WhenClonedAndSaved(int frameSize)
    {
        // Built for frames of 16; those of 32 get the positions and the bias resized.
        const int size = 16;
        using var model = Inpainter("FuseFormer", size);
        var trained = Pixels(size, 0, 1);
        model.Train(trained, trained);
        var clip = Pixels(frameSize, 0, 1);
        var expected = model.Predict(clip).ToArray();

        using var restored = Inpainter("FuseFormer", size);
        restored.Deserialize(model.Serialize());

        Assert.Equal(model.GetParameters().ToArray(), restored.GetParameters().ToArray());
        Assert.Equal(expected, restored.Predict(clip).ToArray());
        Assert.Equal(expected, model.Clone().Predict(clip).ToArray());
    }

    /// <summary>
    /// A loss that weighs only the first clip of a batch gives the same gradient whatever the second clip shows. This is the
    /// path of an explicit loss, which the release's own objectives don't take.
    /// </summary>
    [Fact]
    public void FuseFormer_GradientOfOneClip_DoesNotDependOnTheOtherClipOfItsBatch()
    {
        const int size = 16;
        using var start = new FuseFormer<float>(SeededArch(size), new FuseFormerOptions { NumFeatures = 8 });
        start.Predict(Pixels(size, 0, 1));
        byte[] weights = start.Serialize();

        float[] Gradient(double otherClip)
        {
            // A new model each time, so that both draw the same holes.
            using var model = new FuseFormer<float>(SeededArch(size), new FuseFormerOptions { NumFeatures = 8 });
            model.Deserialize(weights);
            var frames = Pixels(size, 0, 1, otherClip, otherClip + 1);
            var weight = new Tensor<float>(new[] { 2, 2, 3, size, size });
            // The target is put on the network's scale of [-1, 1]: 255 becomes a weight of 1, and 127.5 one of 0.
            for (int i = 0; i < weight.Length; i++) weight[i] = i < weight.Length / 2 ? 255f : 127.5f;
            return model.ComputeGradients(frames.Reshape(new[] { 2, 2, 3, size, size }), weight, new WeightedOutputLoss()).ToArray();
        }

        var expected = Gradient(5);
        Assert.Contains(expected, g => g != 0f);
        Assert.Equal(expected, Gradient(5));
        Assert.Equal(expected, Gradient(9));
    }

    private static NeuralNetworkArchitecture<float> SeededArch(int size) => new(
        inputType: InputType.ThreeDimensional, taskType: NeuralNetworkTaskType.Regression,
        inputHeight: size, inputWidth: size, inputDepth: 3, outputSize: 3) { RandomSeed = 7 };

    /// <summary>The mean of output times target, so the target holds the weight of every output.</summary>
    private sealed class WeightedOutputLoss : AiDotNet.LossFunctions.LossFunctionBase<float>
    {
        public override float CalculateLoss(Vector<float> predicted, Vector<float> actual)
            => (float)Enumerable.Range(0, predicted.Length).Average(i => (double)predicted[i] * actual[i]);

        public override Tensor<float> ComputeTapeLoss(Tensor<float> predicted, Tensor<float> target)
        {
            var product = Engine.TensorMultiply(predicted, target);
            return Engine.ReduceMean(product, Enumerable.Range(0, product.Shape.Length).ToArray(), keepDims: false);
        }
    }

    private static AiDotNet.Video.VideoInpaintingBase<float> Inpainter(string name, int size) => name switch
    {
        "STTN" => new STTN<float>(PixelArch(size), new STTNOptions { NumFeatures = 8 }),
        "AVID" => new AVID<float>(PixelArch(size), new AVIDOptions { NumFeatures = 8 }),
        "FlowLens" => new FlowLens<float>(PixelArch(size), new FlowLensOptions { NumFeatures = 8 }),
        _ => new FuseFormer<float>(PixelArch(size), new FuseFormerOptions { NumFeatures = 8 }),
    };

    private static ILayer<float>[] CustomLayers() => new ILayer<float>[]
    {
        new ConvolutionalLayer<float>(8, 3, 1, 1), new ConvolutionalLayer<float>(3, 3, 1, 1),
    };

    private static double MeanAbsoluteError(Tensor<float> a, Tensor<float> b)
    {
        Assert.Equal(b.Length, a.Length);
        double sum = 0;
        for (int i = 0; i < a.Length; i++) sum += Math.Abs((double)a[i] - b[i]);
        return sum / a.Length;
    }

    [Theory]
    [InlineData("RIFE")]
    [InlineData("FILM")]
    [InlineData("E2FGVI")]
    [InlineData("ProPainter")]
    public void TrainingOnPixels_ChangesTheWeights_AndLowersTheLossAndThePredictionError(string name)
    {
        var (model, input, target) = PixelCase(name);
        using var owned = model;
        double errorBefore = MeanAbsoluteError(model.Predict(input), target);
        var weightsBefore = model.GetParameters().ToArray();

        var losses = new List<double>();
        for (int step = 0; step < 40; step++)
        {
            model.Train(input, target);
            losses.Add(Convert.ToDouble(model.GetLastLoss()));
        }

        var weightsAfter = model.GetParameters().ToArray();
        double errorAfter = MeanAbsoluteError(model.Predict(input), target);
        string measured = $"{name}: loss {losses[0]:G5} -> {losses.Last():G5}, prediction error {errorBefore:G5} -> {errorAfter:G5}";
        _output.WriteLine(measured);

        Assert.True(weightsBefore.Where((w, i) => w != weightsAfter[i]).Any(), measured);
        // The masks are drawn anew every step for the inpainting models, so compare the ends as averages.
        Assert.True(losses.Skip(35).Average() < 0.97 * losses.Take(5).Average(), measured);
        Assert.True(errorAfter < 0.97 * errorBefore, measured);
    }

    [Theory]
    [InlineData("VRT")]
    [InlineData("BasicVSRPlusPlus")]
    [InlineData("VideoGigaGAN")]
    [InlineData("MIAVSR")]
    [InlineData("ABME-custom")]
    [InlineData("BasicVSR-custom")]
    public void TrainingForward_IsThePredictionOnTheNetworkScale(string name)
    {
        // Training used to run these networks on 0-255 pixels while Upscale or Interpolate ran them on 0-1.
        var (model, input, _) = PixelCase(name);
        using var owned = model;
        var predicted = model.Predict(input);
        if (model is AiDotNet.Video.VideoSuperResolutionBase<float> upscaler)
            Assert.True(MeanAbsoluteError(upscaler.Upscale(input), predicted) < 1e-3, "Upscale and Predict disagree.");

        // MIA-VSR samples its masks in training, so only its scale can be compared, against a gray that a raw-pixel
        // forward (255 times too large, so clamped to black and white) is far from.
        var trained = model.ForwardForTraining(input);
        var pixels = new Tensor<float>(trained.Shape.ToArray());
        for (int i = 0; i < pixels.Length; i++) pixels[i] = Math.Min(255f, Math.Max(0f, trained[i] * 255f));
        double difference = MeanAbsoluteError(pixels, predicted);
        Assert.True(difference < (name == "MIAVSR" ? 60.0 : 1e-2), $"{name}: training and prediction differ by {difference} pixels.");
    }

    [Theory]
    [InlineData("RIFE", 0.0)]
    [InlineData("FILM", 0.0)]
    [InlineData("VRT", 0.0)]
    [InlineData("BasicVSRPlusPlus", 0.0)]
    [InlineData("E2FGVI", -1.0)]
    [InlineData("ProPainter", -1.0)]
    [InlineData("STTN", -1.0)]
    [InlineData("FuseFormer", -1.0)]
    [InlineData("FlowLens", -1.0)]
    [InlineData("StableVideoSR-custom", -1.0)]
    public void Network_SeesFramesOnTheScaleOfTheOfficialCode(string name, double black)
    {
        // Black is 0 or -1 and white is 1, as in each release: hzwer/ECCV2022-RIFE train.py, google-research
        // frame-interpolation eval/util.py, KAIR dataset_video_train.py, BasicVSR_PlusPlus configs, E2FGVI, ProPainter,
        // STTN, FuseFormer and FlowLens core/dataset.py, Upscale-A-Video inference_upscale_a_video.py. Those with -1 used to
        // get 0 to 1.
        var (model, input, _) = PixelCase(name);
        using var owned = model;
        int width = input.Shape[input.Rank - 1];
        for (int i = 0; i < input.Length; i++) input[i] = i % width < width / 2 ? 0f : 255f;

        foreach (bool training in new[] { false, true })
        {
            Tensor<float> seen;
            using (var trace = new AiDotNet.NeuralNetworks.Graph.LayerForwardObserver<float>())
            {
                _ = training ? model.ForwardForTraining(input) : model.Predict(input);
                seen = trace.Calls[0].Input;
            }

            // The frames come first; a mask or a time step, both within 0 to 1, may follow them.
            var values = seen.ToArray();
            Assert.Equal(black, values.Min(), 3);
            Assert.Equal(1.0, values.Max(), 3);
        }
    }

    [Theory]
    [InlineData("E2FGVI")]
    [InlineData("ProPainter")]
    [InlineData("STTN")]
    [InlineData("FuseFormer")]
    [InlineData("FlowLens")]
    public void InpaintingNetworks_TrainOnTheScaleTheyPredictOn(string name)
    {
        // The training output and its target were pixels, so the loss was 127.5 times the released one.
        var (model, input, target) = PixelCase(name);
        using var owned = model;

        Assert.All(model.ForwardForTraining(input).ToArray(), v => Assert.InRange(v, -1f, 1f));
        model.Train(input, target);
        Assert.InRange(Convert.ToDouble(model.GetLastLoss()), 0.0, 2.0);
    }

    [Theory]
    [InlineData("E2FGVI", false)]
    [InlineData("E2FGVI", true)]
    [InlineData("ProPainter", false)]
    [InlineData("ProPainter", true)]
    [InlineData("STTN", false)]
    [InlineData("STTN", true)]
    [InlineData("FuseFormer", false)]
    [InlineData("FuseFormer", true)]
    [InlineData("FlowLens", false)]
    [InlineData("FlowLens", true)]
    public void InpaintingNetworks_CompareWithTheSignedTarget_OnTheScaleOfThePair(string name, bool darkTarget)
    {
        // With all weights at zero the tanh output is zero, so against one gray the L1 in the hole and the L1 around it are
        // both the distance of that gray from zero, wherever the hole is. A target without a value above 1 was taken for a
        // [0, 1] one although its input holds pixels.
        var (model, input, target) = PixelCase(name);
        using var owned = model;
        float gray = darkTarget ? 1f : 200f;
        target = target.Clone();
        for (int i = 0; i < target.Length; i++) target[i] = gray;

        model.SetParameters(new Vector<float>(model.GetParameters().Length));
        Assert.All(model.ForwardForTraining(input).ToArray(), v => Assert.Equal(0f, v));

        double loss = ((ITrainingObjectiveProvider<float>)model).EvaluateTrainingObjective(input, target);
        Assert.Equal(2.0 * Math.Abs(2.0 * gray / 255.0 - 1.0), loss, 4);
    }

    [Theory]
    [InlineData("E2FGVI")]
    [InlineData("ProPainter")]
    [InlineData("STTN")]
    [InlineData("FuseFormer")]
    [InlineData("FlowLens")]
    public void InpaintingNetworks_TakeDarkFramesForPixels_WhenTheTargetHoldsPixels(string name)
    {
        var (model, input, target) = PixelCase(name);
        using var owned = model;
        input = input.Clone();
        for (int i = 0; i < input.Length; i++) input[i] = 1f;
        _ = model.GetParameters(); // Resolves the layer shapes with a pass over black frames, which is not to be traced.

        using var trace = new AiDotNet.NeuralNetworks.Graph.LayerForwardObserver<float>();
        model.Train(input, target);

        Assert.Equal(2.0 / 255.0 - 1.0, trace.Calls[0].Input.ToArray().Min(), 3);
    }

    [Fact]
    public void E2FGVI_DoesNotSeeTheContentOfTheHole()
    {
        // Predict handed the network the pixels it has to fill in; the release blanks them first.
        const int size = 16;
        using var model = new E2FGVI<float>(PixelArch(size), new E2FGVIOptions { NumFeatures = 8 });
        var masked = new Tensor<float>(new[] { 1, 4, size, size });
        for (int c = 0; c < 3; c++)
            for (int i = 0; i < size * size; i++) masked[c * size * size + i] = 40f + i % 200;
        for (int i = 100; i < 140; i++) masked[3 * size * size + i] = 1f;
        var other = masked.Clone();
        for (int c = 0; c < 3; c++)
            for (int i = 100; i < 140; i++) other[c * size * size + i] = 7f;

        Assert.Equal(model.Predict(masked).ToArray(), model.Predict(other).ToArray());
    }

    [Theory]
    [InlineData("STTN")]
    [InlineData("FuseFormer")]
    [InlineData("FlowLens")]
    public void InpaintingModel_DoesNotSeeTheContentOfTheHole(string name)
    {
        // The hole's pixels went into the network next to the mask; the releases blank them first.
        const int size = 16;
        using var model = Inpainter(name, size);
        var clip = Pixels(size, 0, 1);
        var other = clip.Clone();
        var masks = new Tensor<float>(new[] { 2, 1, size, size });
        for (int f = 0; f < 2; f++)
            for (int i = 100; i < 140; i++)
            {
                masks[f * size * size + i] = 1f;
                for (int c = 0; c < 3; c++) other[(3 * f + c) * size * size + i] = 7f;
            }

        Assert.Equal(model.Inpaint(clip, masks).ToArray(), model.Inpaint(other, masks).ToArray());
    }

    [Theory]
    [InlineData("STTN")]
    [InlineData("FuseFormer")]
    [InlineData("FlowLens")]
    [InlineData("E2FGVI")]
    public void AHiddenPixel_DoesNotChooseTheScaleOfTheVisibleOnes(string name)
    {
        // A bright pixel in the hole turned visible ones from white (1 of 1) into black (1 of 255).
        const int size = 16;
        using NeuralNetworkBase<float> model = name == "E2FGVI"
            ? new E2FGVI<float>(PixelArch(size), new E2FGVIOptions { NumFeatures = 8 })
            : Inpainter(name, size);
        var frame = new Tensor<float>(new[] { 1, 3, size, size });
        for (int i = 0; i < frame.Length; i++) frame[i] = 1f;
        var mask = new Tensor<float>(new[] { 1, 1, size, size });
        mask[100] = 1f;
        var hiding = frame.Clone();
        hiding[100] = 255f;

        Assert.Equal(Fill(frame), Fill(hiding));

        float[] Fill(Tensor<float> pixels)
        {
            if (model is not E2FGVI<float>)
                return ((AiDotNet.Video.VideoInpaintingBase<float>)model).Inpaint(pixels, mask).ToArray();
            var joined = new Tensor<float>(new[] { 1, 4, size, size });
            for (int i = 0; i < pixels.Length; i++) joined[i] = pixels[i];
            for (int i = 0; i < mask.Length; i++) joined[pixels.Length + i] = mask[i];
            return model.Predict(joined).ToArray();
        }
    }

    [Theory]
    [InlineData("E2FGVI")]
    [InlineData("ProPainter")]
    public void AHiddenPixelOfAClip_DoesNotChooseTheScaleOfTheVisibleOnes(string name)
    {
        const int size = 16;
        var (model, _, _) = PixelCase(name);
        using var owned = model;
        var frames = new List<Tensor<float>>();
        var masks = new List<Tensor<float>>();
        for (int f = 0; f < 2; f++)
        {
            var frame = new Tensor<float>(new[] { 3, size, size });
            for (int i = 0; i < frame.Length; i++) frame[i] = 1f;
            var mask = new Tensor<float>(new[] { 1, size, size });
            frame[100] = 255f;
            mask[100] = 1f;
            frames.Add(frame);
            masks.Add(mask);
        }

        using var trace = new AiDotNet.NeuralNetworks.Graph.LayerForwardObserver<float>();
        _ = model is E2FGVI<float> e2fgvi ? e2fgvi.Inpaint(frames, masks) : ((ProPainter<float>)model).Inpaint(frames, masks);

        // The frame joined with its mask is what the encoder reads; its first pixel is visible and white. The last such call
        // is certainly one of this clip and not of a pass that resolves the layer shapes.
        var encoded = trace.Calls.Select(call => call.Input).Last(input => input.Rank == 4 && input.Shape[1] == 4);
        Assert.Equal(1f, encoded[0]);
    }

    [Fact]
    public void BasicVSRPlusPlus_FlowNetwork_SeesImageNetStandardizedFrames()
    {
        // The released SPyNet subtracts ImageNet's mean and divides by its deviation; ours got the plain 0-1 frames.
        const int size = 16;
        var (model, clip, _) = PixelCase("BasicVSRPlusPlus");
        using var owned = model;
        double[] mean = { 0.485, 0.456, 0.406 }, deviation = { 0.229, 0.224, 0.225 };
        Tensor<float> Standardized(int frame)
        {
            var result = new Tensor<float>(new[] { 3, size, size });
            for (int i = 0; i < result.Length; i++)
            {
                int c = i / (size * size);
                result[i] = (float)((clip[frame * result.Length + i] / 255.0 - mean[c]) / deviation[c]);
            }
            return result;
        }

        // Keep the original single-layer comparison for models saved with the historical layout.
        var archived = AiDotNet.Helpers.LayerHelper<float>.CreateBasicVSRPlusPlusLayers(
            channels: 3, height: size, width: size, numFeatures: 8, scaleFactor: 2,
            numResidualBlocks: 1, numPropagations: 1, numLevels: 5, deformGroups: 8,
            growthChannels: 32);
        using var legacy = new BasicVSRPlusPlus<float>(PixelArch(size, archived), options: new BasicVSRPlusPlusOptions
            { ScaleFactor = 2, NumFeatures = 8, NumResidualBlocks = 1, NumPropagations = 1 });
        var legacyFlow = legacy.GetNamedLayerActivations(clip)["Flow_Forward_0"].ToArray();
        var original = ((SpyNetLayer<float>)legacy.Layers[0]).EstimateFlow(Standardized(0), Standardized(1)).ToArray();
        Assert.Equal(original.Length, legacyFlow.Length);
        for (int i = 0; i < legacyFlow.Length; i++) Assert.Equal(original[i], legacyFlow[i], 1e-3f);

        // The released six-level SPyNet uses a multiple-of-32 input. Normalize by
        // hand before interpolation and run the learned filters through the fixed
        // pyramid independently of the estimator's preprocessing and frame pairing.
        var flow = model.GetNamedLayerActivations(clip)["Flow_Forward_0"].ToArray();
        var engine = AiDotNetEngine.Current;
        Tensor<float>[] Pyramid(int frame)
        {
            var levels = new Tensor<float>[6];
            var normalized = Standardized(frame).Reshape(new[] { 1, 3, size, size });
            levels[5] = engine.Interpolate(normalized, new[] { 32, 32 }, InterpolateMode.Bilinear, false);
            for (int i = 4; i >= 0; i--) levels[i] = engine.AvgPool2D(levels[i + 1], 2, 2, 0, false);
            return levels;
        }
        var reference = Pyramid(0);
        var support = Pyramid(1);
        var displacement = new Tensor<float>(new[] { 1, 2, 1, 1 });
        for (int level = 0; level < 6; level++)
        {
            int side = 1 << level;
            if (level != 0)
                displacement = engine.TensorMultiplyScalar(engine.Interpolate(
                    displacement, new[] { side, side }, InterpolateMode.Bilinear, true), 2f);
            var aligned = BasicVsrBlocks.FlowWarp(engine, support[level], displacement, GridSamplePadding.Border);
            var residual = engine.TensorConcatenate(new[] { reference[level], aligned, displacement }, 1);
            for (int k = 0; k < 5; k++)
                residual = Assert.IsType<ConvolutionalLayer<float>>(model.Layers[level * 5 + k]).Forward(residual);
            displacement = engine.TensorAdd(displacement, residual);
        }

        var expected = engine.TensorMultiplyScalar(engine.Interpolate(
            displacement, new[] { size, size }, InterpolateMode.Bilinear, false), size / 32f).ToArray();

        Assert.Equal(expected.Length, flow.Length);
        for (int i = 0; i < flow.Length; i++) Assert.Equal(expected[i], flow[i], 1e-3f);
    }

    [Theory]
    [InlineData("STTN", 48)]
    [InlineData("AVID", 48)]
    [InlineData("FlowLens", 48)]
    [InlineData("FuseFormer", 48)]
    [InlineData("STTN", 16)]
    public void FreshInpaintingModel_TrainsAtAnyFrameSize(string name, int size)
    {
        // The 32x32 shape probe pinned its own size on the upsampling layers, and the first training step threw.
        using var model = Inpainter(name, size);
        var clip = Pixels(size, 0, 1);

        model.Train(clip, clip);

        Assert.False(float.IsNaN(model.GetLastLoss()) || float.IsInfinity(model.GetLastLoss()));
        Assert.Equal(clip.Shape.ToArray(), model.Predict(clip).Shape.ToArray());
    }

    [Theory]
    [InlineData("STTN", 18, 18)]
    [InlineData("AVID", 18, 18)]
    [InlineData("FlowLens", 18, 18)]
    [InlineData("FuseFormer", 18, 18)]
    [InlineData("E2FGVI", 18, 18)]
    [InlineData("E2FGVI", 32, 16)]
    [InlineData("ProPainter", 18, 18)]
    [InlineData("ProPainter", 32, 16)]
    public void InpaintingModel_KeepsTheFrameSize(string name, int architectureSize, int size)
    {
        // The encoder rounds its halvings up, so 18 came back as 20 or 24; E2FGVI blew smaller frames up to the size of
        // the architecture. The loss and the blend with the known pixels then met tensors of two sizes.
        using NeuralNetworkBase<float> model = name switch
        {
            "E2FGVI" => new E2FGVI<float>(PixelArch(architectureSize), new E2FGVIOptions { NumFeatures = 8 }),
            "ProPainter" => new ProPainter<float>(PixelArch(architectureSize),
                new ProPainterOptions { NumFeatures = 8, NumTransformerBlocks = 1, NumHeads = 2 }),
            _ => Inpainter(name, architectureSize),
        };
        var clip = Pixels(size, 0, 1);
        var masks = new Tensor<float>(new[] { 2, 1, size, size });
        for (int f = 0; f < 2; f++)
            for (int i = 100; i < 140; i++) masks[f * size * size + i] = 1f;

        model.Train(clip, clip);

        Assert.False(float.IsNaN(model.GetLastLoss()) || float.IsInfinity(model.GetLastLoss()));
        Assert.Equal(clip.Shape.ToArray(), model.Predict(clip).Shape.ToArray());
        Assert.Equal(clip.Shape.ToArray(),
            ((AiDotNet.Video.VideoInpaintingBase<float>)model).Inpaint(clip, masks).Shape.ToArray());
    }

    [Fact]
    public void E2FGVI_FillsASmallFrame_AsANetworkOfThatSizeDoes()
    {
        // The convolutions fit any size, so the architecture's size must not change the picture.
        const int size = 16;
        using var small = new E2FGVI<float>(PixelArch(size), new E2FGVIOptions { NumFeatures = 8 });
        using var large = new E2FGVI<float>(PixelArch(2 * size), new E2FGVIOptions { NumFeatures = 8 });
        var clip = Pixels(size, 0, 1);
        _ = small.Predict(clip);
        _ = large.Predict(clip);
        large.SetParameters(small.GetParameters());

        Assert.Equal(small.Predict(clip).ToArray(), large.Predict(clip).ToArray());
    }

    [Fact]
    public void E2FGVI_FillsAClip_AfterItsWeightsWereRead()
    {
        // Reading the weights gave every flow layer four input channels; the first one gets two RGB frames.
        const int size = 16;
        using var model = new E2FGVI<float>(PixelArch(size), new E2FGVIOptions { NumFeatures = 8 });
        _ = model.GetParameters();
        var frames = Enumerable.Range(0, 2).Select(_ => new Tensor<float>(new[] { 3, size, size })).ToList();
        var masks = Enumerable.Range(0, 2).Select(_ => new Tensor<float>(new[] { 1, size, size })).ToList();

        Assert.Equal(2, model.Inpaint(frames, masks).Count);
    }

    [Fact]
    public void E2FGVI_FlowNetwork_SeesAGrayHole()
    {
        // The flow network read the pixels to remove, so they steered the fill of a clip.
        const int size = 16;
        var (model, clip, _) = PixelCase("E2FGVI");
        using var owned = (E2FGVI<float>)model;
        var other = clip.Clone();
        var masks = new Tensor<float>(new[] { 2, 1, size, size });
        for (int f = 0; f < 2; f++)
            for (int i = 100; i < 140; i++)
            {
                masks[f * size * size + i] = 1f;
                for (int c = 0; c < 3; c++) other[(3 * f + c) * size * size + i] = 7f;
            }

        Tensor<float> filled;
        Tensor<float> flowInput;
        using (var trace = new AiDotNet.NeuralNetworks.Graph.LayerForwardObserver<float>())
        {
            filled = owned.Inpaint(clip, masks);
            flowInput = trace.Calls.Select(call => call.Input).Last(input => input.Rank == 4 && input.Shape[1] == 6);
        }

        for (int c = 0; c < 6; c++)
        {
            Assert.Equal(0.5f, flowInput[c * size * size + 100]);
            Assert.Equal(clip[c * size * size] / 255f, flowInput[c * size * size], 1e-5f);
        }
        Assert.Equal(filled.ToArray(), owned.Inpaint(other, masks).ToArray());
    }

    [Fact]
    public void ProPainter_AtItsDefaultSize_LearnsInsteadOfSaturating()
    {
        // Without pre-norm and at ten times the released learning rate, three steps pushed the bounded head to its limits
        // everywhere, where it has no gradient, and the loss stayed there. The released step (Adam without momentum, against
        // a discriminator that starts anew) needs more steps than a plain L1 for the same error.
        using var model = new ProPainter<float>(PixelArch(16));
        var clip = Pixels(16, 0, 1);
        double before = MeanAbsoluteError(model.Predict(clip), clip);

        for (int step = 0; step < 48; step++) model.Train(clip, clip);

        var output = model.Predict(clip);
        int saturated = output.ToArray().Count(v => v < 1f || v > 254f);
        string measured = $"{saturated} of {output.Length} saturated, prediction error {before:G5} -> {MeanAbsoluteError(output, clip):G5}";
        _output.WriteLine(measured);
        Assert.True(saturated < output.Length / 4, measured);
        Assert.True(MeanAbsoluteError(output, clip) < 0.5 * before, measured);
    }

    [Fact]
    public void VRT_AtTheDefaultDepth_Learns()
    {
        // Every temporal block used to double its features: the first output was above 1e8 and no weight ever changed.
        using var model = new VRT<float>(PixelArch(16), new VRTOptions { EmbedDim = 16, NumFrames = 2, NumBlocks = 8, ScaleFactor = 4 });

        var clip = Pixels(16, 0, 1);
        var target = Pixels(64, 0, 1);

        var losses = new List<double>();
        for (int step = 0; step < 12; step++)
        {
            model.Train(clip, target);
            losses.Add(Convert.ToDouble(model.GetLastLoss()));
        }

        string measured = $"loss {losses[0]:G5} -> {losses.Last():G5}";
        _output.WriteLine(measured);
        Assert.True(losses.Last() < 0.1 * losses[0], measured);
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
