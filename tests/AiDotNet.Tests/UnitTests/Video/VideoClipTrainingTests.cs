using System;
using System.Linq;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Options;
using AiDotNet.Tensors.Engines.Optimization;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Training;
using AiDotNet.Video;
using AiDotNet.Video.ActionRecognition;
using AiDotNet.Video.Denoising;
using AiDotNet.Video.Inpainting;
using AiDotNet.Video.Options;
using AiDotNet.Video.Understanding;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Video;

/// <summary>
/// Video models trained on a different clip each step. The models here copied (part of) the clip
/// outside the engine, so compiled training replayed the first clip in every later step and the classifiers never got
/// past guessing; a test that trains on one clip cannot see that.
/// </summary>
[Collection("FusedTrainingSerial")]
public class VideoClipTrainingTests
{
    private const int Classes = 3, Side = 32;

    private static NeuralNetworkArchitecture<double> Architecture(int frames, int outputs, int seed = 1) => new(
        inputType: InputType.FourDimensional, taskType: NeuralNetworkTaskType.MultiClassClassification,
        inputFrames: frames, inputDepth: 3, inputHeight: Side, inputWidth: Side, outputSize: outputs) { RandomSeed = seed };

    private static NeuralNetworkBase<double> Create(string model, int seed = 1) => model switch
    {
        "TimeSformer" => new TimeSformer<double>(Architecture(8, Classes, seed), new TimeSformerOptions
        {
            NumClasses = Classes, EmbedDim = 64, NumHeads = 4, NumLayers = 2, PatchSize = 8
        }),
        "SlowFast" => new SlowFast<double>(Architecture(8, Classes, seed), new SlowFastOptions
        {
            NumClasses = Classes, SlowFrames = 2, Alpha = 4, SlowChannels = 8, FastChannels = 2
        }),
        "VideoMAE" => new VideoMAE<double>(Architecture(4, Classes, seed), new VideoMAEOptions
        {
            NumClasses = Classes, NumFrames = 4, NumFeatures = 16
        }),
        "VideoCLIP" => new VideoCLIP<double>(Architecture(4, 16, seed), new VideoCLIPVideoOptions
        {
            HiddenDimension = 24, EmbeddingDim = 16, NumFrames = 4, NumSpatialBlocks = 1, NumTemporalBlocks = 1,
            NumTextBlocks = 1, TextMaxLength = 8, VocabSize = 64,
            WarmupSteps = 0 // the default 1000-step warmup moves no weight measurably in three steps
        }),
        "VideoCLIPNeuralNetwork" => new VideoCLIPNeuralNetwork<double>(Architecture(4, 16, seed), new VideoCLIPOptions
        {
            ImageSize = Side, VocabSize = 64, MaxSequenceLength = 8, EmbeddingDimension = 16, VisionDim = 32,
            TextHiddenDim = 16, NumFrameEncoderLayers = 1, NumTemporalLayers = 1, NumTextLayers = 1, NumHeads = 2,
            NumFrames = 4
        }),
        _ => throw new ArgumentOutOfRangeException(nameof(model))
    };

    private static bool IsClip(string model) => model.StartsWith("VideoCLIP", StringComparison.Ordinal);

    private static int Frames(string model) => IsClip(model) || model == "VideoMAE" ? 4 : 8;

    /// <summary>A bright square that moves in a direction set by <paramref name="kind"/> over a faint texture.</summary>
    private static Tensor<double> Clip(int kind, int frames)
    {
        var clip = new Tensor<double>(new[] { frames, 3, Side, Side });
        for (int t = 0; t < frames; t++)
            for (int c = 0; c < 3; c++)
                for (int y = 0; y < Side; y++)
                    for (int x = 0; x < Side; x++)
                    {
                        int left = 8 + (kind == 0 ? t : 0), top = 8 + (kind == 1 ? t : 0);
                        bool inside = x >= left && x < left + 10 && y >= top && y < top + 10;
                        clip[t, c, y, x] = inside ? 0.6 + 0.1 * ((c + kind) % 3) : 0.3 + 0.1 * Math.Sin(0.7 * (x + kind) + 0.4 * y);
                    }

        return clip;
    }

    private static Tensor<double> Target(int kind, int length)
    {
        var target = new Tensor<double>(new[] { length });
        target[kind] = 1;
        return target;
    }

    /// <summary>
    /// Trains a new model on a different batch each step, from the same weights, on the compiled plan (twice) and on the
    /// eager tape. A tensor the forward builds outside the engine keeps its first value in the plan, so the weights part.
    /// </summary>
    /// <param name="compiles">
    /// Whether the model's step has a compiled plan. Without one every step has to run on the tape although compilation is on.
    /// </param>
    internal static void AssertCompiledTrainingReadsEveryBatch(
        Func<NeuralNetworkBase<double>> create, (Tensor<double> Input, Tensor<double> Target)[] batches, bool compiles = true)
    {
        var probe = create();
        probe.Predict(batches[0].Input);
        var start = probe.GetParameters().ToArray();

        var compiled = TrainOnBatches(create, batches, compiled: true, start, out long fusedSteps);
        var repeated = TrainOnBatches(create, batches, compiled: true, start, out _);
        var eager = TrainOnBatches(create, batches, compiled: false, start, out _);

        Assert.Equal(compiles ? batches.Length : 0, fusedSteps);
        Assert.Equal(compiled, repeated);
        Assert.Equal(eager.Length, compiled.Length);
        double moved = start.Zip(eager, (a, b) => Math.Abs(a - b)).Max();
        double divergence = compiled.Zip(eager, (a, b) => Math.Abs(a - b)).Max();
        Assert.True(moved > 1e-6, $"Training moved no parameter (max {moved:G4}).");
        Assert.True(divergence < 1e-3 * moved, $"Compiled training diverged from the eager tape by {divergence:G4} (moved {moved:G4}).");
    }

    private static double[] TrainOnBatches(Func<NeuralNetworkBase<double>> create,
        (Tensor<double> Input, Tensor<double> Target)[] batches, bool compiled, double[] start, out long fusedSteps)
    {
        var previous = TensorCodecOptions.Current;
        try
        {
            TensorCodecOptions.SetCurrent(new TensorCodecOptions { EnableCompilation = compiled });
            CompiledTapeTrainingStep<double>.Invalidate();
            CompiledTapeTrainingStep<double>.ResetFusedStepCount();
            var model = create();
            model.Predict(batches[0].Input);
            model.UpdateParameters(new Vector<double>(start));
            foreach (var (input, target) in batches)
                model.Train(input, target);

            fusedSteps = CompiledTapeTrainingStep<double>.GetFusedStepCount();
            return model.GetParameters().ToArray();
        }
        finally
        {
            CompiledTapeTrainingStep<double>.Invalidate();
            CompiledTapeTrainingStep<double>.ResetFusedStepCount();
            TensorCodecOptions.SetCurrent(previous);
        }
    }

    [Theory]
    [InlineData("TimeSformer")]
    [InlineData("SlowFast")]
    [InlineData("VideoMAE")]
    [InlineData("VideoCLIP")]
    [InlineData("VideoCLIPNeuralNetwork")]
    public void CompiledTraining_SeesTheClipOfEachStep(string kind)
    {
        int outputs = IsClip(kind) ? 16 : Classes;
        AssertCompiledTrainingReadsEveryBatch(() => Create(kind), Enumerable.Range(0, Classes).Select(k =>
        {
            var target = Target(k, outputs);
            return (Clip(k, Frames(kind)), IsClip(kind) ? target.Reshape(1, outputs) : target);
        }).ToArray());
    }

    private static NeuralNetworkBase<double> CreateInpainting(string model) => model switch
    {
        "STTN" => new STTN<double>(Architecture(4, 3), new STTNOptions { NumFeatures = 8, NumTransformerLayers = 1, NumHeads = 2 }),
        "AVID" => new AVID<double>(Architecture(4, 3), new AVIDOptions { NumFeatures = 8, NumResBlocks = 1, NumHeads = 2, DropoutRate = 0 }),
        "FuseFormer" => new FuseFormer<double>(Architecture(4, 3), new FuseFormerOptions { NumFeatures = 8, NumTransformerLayers = 1, NumHeads = 2 }),
        "FlowLens" => new FlowLens<double>(Architecture(4, 3), new FlowLensOptions { NumFeatures = 8, NumResBlocks = 1 }),
        "E2FGVI" => new E2FGVI<double>(Architecture(4, 3), new E2FGVIOptions { NumFeatures = 8 }),
        _ => throw new ArgumentOutOfRangeException(nameof(model))
    };

    // The hole mask is drawn at every step from the model's seeded generator, so compiled and eager training must draw the
    // same masks. The clip stays the same in the "mask only" cases: there the masks are all that changes between steps.
    [Theory]
    [InlineData("STTN", true)]
    [InlineData("AVID", true)]
    [InlineData("FuseFormer", true)]
    [InlineData("FlowLens", true)]
    [InlineData("E2FGVI", true)]
    [InlineData("STTN", false)]
    [InlineData("AVID", false)]
    [InlineData("FuseFormer", false)]
    [InlineData("FlowLens", false)]
    [InlineData("E2FGVI", false)]
    public void CompiledInpaintingTraining_SeesTheClipAndMaskOfEachStep(string kind, bool newClips)
        => AssertCompiledTrainingReadsEveryBatch(() => CreateInpainting(kind), Enumerable.Range(0, Classes)
            .Select(k => Clip(newClips ? k : 0, 4)).Select(clip => (clip, clip)).ToArray(), compiles: !TrainsAgainstADiscriminator(kind));

    // The releases of these four train against a discriminator whose spectral normalization moves on at every pass. A plan
    // would freeze it, so their steps are never compiled.
    private static bool TrainsAgainstADiscriminator(string kind) => kind is "STTN" or "FuseFormer" or "FlowLens" or "E2FGVI";

    [Fact]
    public void CompiledE2fgviTraining_SeesEachUnbatchedFrame()
        => AssertCompiledTrainingReadsEveryBatch(() => CreateInpainting("E2FGVI"), Enumerable.Range(0, Classes)
            .Select(k => Clip(k, 1).Reshape(3, Side, Side)).Select(frame => (frame, frame)).ToArray(), compiles: !TrainsAgainstADiscriminator("E2FGVI"));

    // Default optimizers. TimeSformer's is the paper's SGD at 0.005, which needs more steps on three clips from scratch.
    [Theory]
    [InlineData("TimeSformer", 1, 1200)]
    [InlineData("TimeSformer", 2, 1200)]
    [InlineData("TimeSformer", 3, 1200)]
    [InlineData("SlowFast", 1, 240)]
    [InlineData("SlowFast", 2, 240)]
    [InlineData("SlowFast", 3, 240)]
    public void Classifier_LearnsThreeClipsOneAtATime(string kind, int seed, int steps)
    {
        var model = Create(kind, seed);
        var clips = Enumerable.Range(0, Classes).Select(k => Clip(k, 8)).ToArray();
        for (int step = 0; step < steps; step++)
            model.Train(clips[step % Classes], Target(step % Classes, Classes));

        for (int k = 0; k < Classes; k++)
        {
            double probability = model.Predict(clips[k]).GetFlat(k);
            Assert.True(probability > 0.9, $"Clip {k} got probability {probability:F3} for its own class.");
        }

        var expected = model.Predict(clips[1]).ToArray();
        var restored = Create(kind, seed + 10);
        restored.Deserialize(model.Serialize());
        Assert.Equal(expected, restored.Predict(clips[1]).ToArray());
        Assert.Equal(expected, model.Clone().Predict(clips[1]).ToArray());
    }

    [Theory]
    [InlineData(36, 32)]
    [InlineData(32, 39)]
    public void TimeSformer_TokensAreThePatchesInRowOrder(int height, int width)
    {
        // 8 x 8 patches; pixels beyond the last whole patch are dropped.
        var model = (TimeSformer<double>)Create("TimeSformer");
        var clip = new Tensor<double>(new[] { 2, 3, height, width });
        for (int i = 0; i < clip.Length; i++) clip.SetFlat(i, i);

        var tokens = model.TokenizeVideo(clip, out int frames);

        Assert.Equal(2, frames);
        Assert.Equal(new[] { 1, 2 * 16, 3 * 64 }, tokens.Shape.ToArray());
        for (int f = 0; f < 2; f++)
            for (int patch = 0; patch < 16; patch++)
                for (int value = 0; value < 3 * 64; value++)
                    Assert.Equal(
                        clip[f, value / 64, patch / 4 * 8 + value % 64 / 8, patch % 4 * 8 + value % 8],
                        tokens[0, f * 16 + patch, value]);
    }

    [Fact]
    public void VideoClip_DefaultHeadCount_BuildsAndTrains()
    {
        // The defaults that did not fit together: 12 heads for the 768-wide vision tower and a 512-wide text tower.
        var defaults = new VideoCLIPOptions();
        var model = new VideoCLIPNeuralNetwork<float>(
            new NeuralNetworkArchitecture<float>(inputType: InputType.ThreeDimensional,
                taskType: NeuralNetworkTaskType.MultiClassClassification,
                inputHeight: Side, inputWidth: Side, inputDepth: 3, outputSize: 16) { RandomSeed = 1 },
            new VideoCLIPOptions
            {
                ImageSize = Side, VocabSize = 64, MaxSequenceLength = 8, EmbeddingDimension = 16,
                NumFrameEncoderLayers = 1, NumTemporalLayers = 1, NumTextLayers = 1, NumFrames = 2
            });
        Assert.Equal((12, 768, 512), (defaults.NumHeads, defaults.VisionDim, defaults.TextHiddenDim));

        var clip = new Tensor<float>(new[] { 2, 3, Side, Side });
        for (int i = 0; i < clip.Length; i++) clip.SetFlat(i, (float)Math.Sin(i));
        var target = new Tensor<float>(new[] { 1, 16 });
        target.SetFlat(3, 1f);
        float before = model.Predict(clip).GetFlat(3);
        for (int step = 0; step < 10; step++) model.Train(clip, target);

        Assert.True(model.Predict(clip).GetFlat(3) > before, "Ten steps toward the target did not raise the cosine similarity.");
    }

    [Fact]
    public void VideoClip_TextWidthThatFitsNoHeadCount_IsRejected()
        => Assert.Throws<ArgumentException>(() => LayerHelper<float>.CreateVideoCLIPLayers(textHiddenDim: 100, numHeads: 12).First());

    [Theory]
    [InlineData(0)]
    [InlineData(-2)]
    public void VideoClip_HeadCountThatIsNotPositive_IsNamedInTheError(int numHeads)
        => Assert.Equal("numHeads", Assert.Throws<ArgumentOutOfRangeException>(
            () => LayerHelper<float>.CreateVideoCLIPLayers(numHeads: numHeads).First()).ParamName);

    [Fact]
    public void VideoClip_WithoutTextLayers_TakesAnyTextWidth()
    {
        ILayer<float>[] Build(int textLayers, int textWidth) => LayerHelper<float>.CreateVideoCLIPLayers(
            imageSize: Side, visionHiddenDim: 24, textHiddenDim: textWidth, embeddingDimension: 16, numFrameEncoderLayers: 1,
            numTemporalLayers: 1, numTextLayers: textLayers, numHeads: 12, vocabularySize: 64, maxSequenceLength: 8).ToArray();
        // One text layer less than the same network with a text width that has a head count.
        Assert.Equal(Build(1, 24).Length - 1, Build(0, 100).Length);
    }

    [Theory]
    [InlineData("AVID")]
    [InlineData("FlowLens")]
    [InlineData("FuseFormer")]
    [InlineData("STTN")]
    public void Inpainting_RejectsAMaskWithSeveralChannels_AndStillTakesOneAfterIt(string kind)
    {
        var model = (VideoInpaintingBase<double>)CreateInpainting(kind);
        var clip = Clip(0, 4);
        Assert.Equal("masks", Assert.Throws<ArgumentException>(
            () => model.Inpaint(clip, new Tensor<double>(new[] { 4, 3, Side, Side }))).ParamName);
        Assert.Equal(clip.Shape.ToArray(), model.Inpaint(clip, new Tensor<double>(new[] { 4, 1, Side, Side })).Shape.ToArray());
    }

    private static BSVD<double> CreateBsvd(int frames, int seed) => new(
        new NeuralNetworkArchitecture<double>(inputType: InputType.FourDimensional, taskType: NeuralNetworkTaskType.Regression,
            inputFrames: frames, inputDepth: 3, inputHeight: Side, inputWidth: Side, outputSize: 3) { RandomSeed = seed },
        new BSVDOptions { NumFeatures = 8 });

    [Theory]
    [InlineData(1)]
    [InlineData(2)]
    [InlineData(3)]
    public void Bsvd_ReturnsEveryFrameItWasGiven(int seed)
    {
        var model = CreateBsvd(8, seed);
        var clip = Clip(0, 8);
        for (int i = 0; i < clip.Length; i++) clip.SetFlat(i, clip.GetFlat(i) * 255);

        Assert.Equal(clip.Shape.ToArray(), model.Predict(clip).Shape.ToArray());
        Assert.Equal(clip.Shape.ToArray(), model.ForwardForTraining(clip).Shape.ToArray());

        double Error()
        {
            var output = model.Predict(clip);
            return Enumerable.Range(0, clip.Length).Average(i => Math.Pow((output.GetFlat(i) - clip.GetFlat(i)) / 255, 2));
        }

        double before = Error();
        for (int step = 0; step < 60; step++) model.Train(clip, clip);
        double after = Error();
        Assert.True(after < 0.5 * before, $"Mean squared error went from {before:G4} to {after:G4}.");

        var expected = model.Predict(clip).ToArray();
        var restored = CreateBsvd(8, seed + 10);
        restored.Deserialize(model.Serialize());
        Assert.Equal(expected, restored.Predict(clip).ToArray());
        Assert.Equal(expected, model.Clone().Predict(clip).ToArray());
    }

    [Fact]
    public void Bsvd_EachFrameSeesItsNeighbors()
    {
        // The temporal shifts reach other frames only while the frames have an axis of their own.
        var model = CreateBsvd(8, 1);
        var clip = Clip(0, 8);
        for (int i = 0; i < clip.Length; i++) clip.SetFlat(i, clip.GetFlat(i) * 255);
        var original = model.ForwardForTraining(clip).ToArray();

        int frame = clip.Length / 8;
        for (int i = 0; i < frame; i++) clip.SetFlat(i, 255 - clip.GetFlat(i));
        var changed = model.ForwardForTraining(clip).ToArray();

        Assert.NotEqual(original.Skip(frame).Take(frame), changed.Skip(frame).Take(frame));
    }
}
