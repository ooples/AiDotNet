using System;
using System.Linq;
using AiDotNet.Audio.Fingerprinting;
using AiDotNet.Enums;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.Audio;

/// <summary>
/// GraFPrint (Bhattacharjee, Singh and Benetos 2025). The expected values come from the authors' PyTorch network and loss (float64), with one graph
/// block in each stage and every parameter set to a formula of its name; the spectrogram's from librosa with torchaudio's settings.
/// </summary>
[Collection("FusedTrainingSerial")]
public class GraFPrintPaperTests
{
    internal static GraFPrint<double> Create(params (string Option, object Value)[] changes) => new(
        new NeuralNetworkArchitecture<double>(inputType: InputType.TwoDimensional, taskType: NeuralNetworkTaskType.Regression, inputHeight: 16, inputWidth: 8,
            inputDepth: 1, outputSize: 4) { RandomSeed = 17 },
        BandSplitRNNReference.Changed(new GraFPrintOptions
        {
            NumMels = 16, EmbeddingDim = 4, GnnHiddenDim = 16, NumGnnLayers = 1, KNeighbors = 2, PeakFilters = 4, EncoderEmbeddingDim = 16, ProjectionExpansion = 2,
            SegmentDurationSec = 0.224,
        }, changes));

    private static double[] Weight(string name, int[] shape) => BandSplitRNNReference.Weight(name, shape.Aggregate(1, (a, b) => a * b),
        shape.Length == 1 && (name.EndsWith(".weight") || name.EndsWith("running_var")));

    private static Tensor<double> Spectrograms(int from, int count)
    {
        var x = new Tensor<double>(new[] { count, 1, 16, 8 });
        for (int b = 0; b < count; b++)
            for (int i = 0; i < 16; i++)
                for (int j = 0; j < 8; j++) x[b, 0, i, j] = Math.Sin((0.3 * i * (from + b + 1)) + (0.7 * j) + from + b) + (0.4 * Math.Cos((0.21 * i * j) + from + b));
        return x;
    }

    private static Tensor<double> Recording(int samples)
    {
        var audio = new Tensor<double>(new[] { samples });
        for (int t = 0; t < samples; t++) audio[t] = (0.5 * Math.Sin(2 * Math.PI * 440 * t / 16000)) + (0.2 * Math.Sin(2 * Math.PI * 1500 * (t / 16000.0) * (t / 16000.0)));
        return audio;
    }

    [Fact]
    public void Embeddings_MatchTheReference()
    {
        double[] expected =
        {
            -0.13109141077997774, -0.13024168958423252, -0.007715173776803981, 0.0720858719796194, -0.1310972579476044, -0.13023373462325416, -0.00772427710064711, 0.07206831579954494,
            -0.13110862723297395, -0.13022139571511768, -0.007742639931523226, 0.07207659421637551, -0.13111920630293777, -0.13021307145919575, -0.007761335047831736, 0.07208262987921651,
        };
        using var model = Create();
        model.LoadTorchWeights(Weight);
        var y = model.Predict(Spectrograms(0, 4));
        Assert.Equal(new[] { 4, 4 }, y.Shape.ToArray());
        for (int k = 0; k < expected.Length; k++) Assert.InRange(y.ToArray()[k] - expected[k], -1e-11, 1e-11);
    }

    [Fact]
    public void ContrastiveTraining_MatchesTheReference()
    {
        using var model = Create();
        model.LoadTorchWeights(Weight);
        var (first, second) = (Spectrograms(0, 2), Spectrograms(2, 2));
        // The authors run the network once for each view, so each is normalized with its own statistics.
        Assert.InRange(model.ComputeContrastiveLoss(first, second) - 0.625618474198156, -1e-9, 1e-9);
        Assert.InRange(model.TrainContrastive(first, second) - 0.625618474198156, -1e-9, 1e-9);
        double[] mean =
        {
            0.08905237826246717, 0.007712318745196047, -0.04855339617405552, -0.0934369868504746, -0.0805091967595137, -0.003931973721838003, 0.07495458589659655, 0.09115183252594874,
        };
        var actual = model.NativeLayers.OfType<BatchNormalizationLayer<double>>().First().GetRunningMean().ToArray();
        for (int k = 0; k < mean.Length; k++) Assert.InRange(actual[k] - mean[k], -1e-11, 1e-11);
    }

    [Fact]
    public void Segments_MatchTheReference()
    {
        double[] expected =
        {
            28.356965841568524, -58.603367536963276, -63.69990717534164, -56.03588203555997, -64.32540198581266, -97.54542853061633, -50.093741729239355, -51.72775222371699, -100.0,
            -43.48228641349551, -40.47911824728685, 29.50390381849769, -38.78257320724151, -74.79877034401619, -82.53183451002221, -27.37147955851804, -79.50275349186767, -100.0,
        };
        using var model = Create(("NumMels", 64), ("SegmentDurationSec", 1.0));
        // One and a half seconds are 47 steps: six segments of 32 that start three steps apart.
        var x = model.Segments(Recording(24000));
        Assert.Equal(new[] { 6, 1, 64, 32 }, x.Shape.ToArray());
        // Down to -100 dB the values are rounding noise of the transform.
        for (int k = 0; k < expected.Length; k++) Assert.InRange(x.ToArray()[701 * k] - expected[k], -1e-3, 1e-3);
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void NodeShapeResolution_FlattensThePeakMapBeforeTheGraph(bool batched)
    {
        var layer = new GraFPrintNodesLayer<float>();
        int[] map = batched ? [5, 4, 8, 16] : [4, 8, 16];
        layer.ResolveFromShape(map);
        Assert.Equal(new[] { 4, 8, 16 }, layer.GetInputShape());
        Assert.Equal(new[] { 4, 128, 1 }, layer.GetOutputShape());
        var values = Enumerable.Range(0, batched ? 5 * 512 : 512).Select(i => (float)i).ToArray();
        var nodes = layer.Forward(new Tensor<float>(values, map));
        Assert.Equal(batched ? new[] { 5, 4, 128, 1 } : new[] { 4, 128, 1 }, nodes.Shape.ToArray());
        Assert.Equal(values, nodes.ToArray());
    }

    [Fact]
    public void Nodes_HalveInNumberFromStageToStage()
    {
        using var model = Create();
        model.Predict(Spectrograms(0, 1));
        var blocks = model.NativeLayers.OfType<GraFPrintGraphBlockLayer<double>>().ToArray();
        Assert.Equal(new[] { 64, 32, 16, 8 }, blocks.Select(b => (b.LastNeighborIndices ?? throw new InvalidOperationException("The graph was not built.")).GetLength(1)));
        Assert.All(blocks, b => Assert.Equal((1, 0.0), (b.Dilation, b.DropPathRate)));
    }

    [Fact]
    public void Recordings_AreFoundByTheirSegments()
    {
        using var model = Create();
        var recording = Recording(12000);
        // 24 steps are six segments of eight that start three steps apart (with an overlap of 0.625); the excerpt's start with the third.
        using var apart = Create(("SegmentOverlap", 0.625), ("MatchThreshold", 1 - 1e-9));
        var whole = apart.Fingerprint(recording);
        Assert.Equal((6, 24), (whole.FrameCount, whole.Data.Length));
        for (int s = 0; s < 6; s++) Assert.Equal(1, whole.Data.Skip(4 * s).Take(4).Sum(v => v * v), 9);
        Assert.Equal(1, apart.ComputeSimilarity(whole, whole), 9);
        var part = new AiDotNet.Interfaces.AudioFingerprint<double> { Data = whole.Data.Skip(8).ToArray(), FrameCount = 4, SampleRate = 16000, Algorithm = whole.Algorithm, Duration = 0.5 };
        Assert.Contains(apart.FindMatches(part, whole, 4), m => m.Confidence > 1 - 1e-9 && Math.Abs(m.ReferenceStartTime - (2 * 3 * 512 / 16000.0)) < 1e-9);
        // Four segments that start three steps apart; the excerpt itself ends after half a second.
        Assert.All(apart.FindMatches(part, whole, 4), m => Assert.Equal(0.5, m.Duration, 9));
        // The default overlap moves by one step here, and less than a segment is filled up with silence.
        Assert.Equal(17, model.Fingerprint(recording).FrameCount);
        Assert.Equal(1, model.Fingerprint(Recording(1000)).FrameCount);
    }

    [Fact]
    public void EmbeddingDim_IsTheWidthUnlessTheArchitectureGivesOne()
    {
        foreach (var (output, option, width) in new[] { (4, 8, 4), (0, 8, 8) })
        {
            using var model = new GraFPrint<double>(new NeuralNetworkArchitecture<double>(inputType: InputType.TwoDimensional, taskType: NeuralNetworkTaskType.Regression, inputHeight: 16, inputWidth: 8, inputDepth: 1, outputSize: output),
                new GraFPrintOptions { EmbeddingDim = option, NumMels = 16, GnnHiddenDim = 16, NumGnnLayers = 1, KNeighbors = 2, PeakFilters = 4, EncoderEmbeddingDim = 16, ProjectionExpansion = 2, SegmentDurationSec = 0.224 });
            Assert.Equal(width, model.FingerprintLength);
            Assert.Equal(width, model.Fingerprint(new Tensor<double>(new[] { 8000 })).Data.Length / model.Fingerprint(new Tensor<double>(new[] { 8000 })).FrameCount);
        }
    }

    [Theory]
    [InlineData(36)]
    [InlineData(50)]
    public void GnnHiddenDim_NeedNotBeAPowerOfTwo(int width)
    {
        using var model = Create(("GnnHiddenDim", width));
        Assert.Equal(1, model.Fingerprint(Recording(1000)).FrameCount);
    }

    [Fact]
    public void LearningRate_FallsAlongTheReleasedCosine()
    {
        var o = new GraFPrintOptions();
        var schedule = new AiDotNet.LearningRateSchedulers.CosineAnnealingLRScheduler(o.LearningRate, o.LRSchedulerTMax, o.MinimumLearningRate);
        using var model = Create(("LRSchedulerTMax", 2), ("MinimumLearningRate", 1e-5), ("LearningRate", 1e-3));
        var optimizer = (AiDotNet.Interfaces.IOptimizer<double, Tensor<double>, Tensor<double>>)typeof(GraFPrint<double>)
            .GetField("_optimizer", System.Reflection.BindingFlags.Instance | System.Reflection.BindingFlags.NonPublic)!.GetValue(model)!;
        var options = (AiDotNet.Models.Options.AdamOptimizerOptions<double, Tensor<double>, Tensor<double>>)optimizer.GetOptions();
        var own = options.LearningRateScheduler!;
        Assert.Equal(1e-3, own.CurrentLearningRate, 12);
        own.Step();
        Assert.Equal((1e-3 + 1e-5) / 2, own.CurrentLearningRate, 12);
        own.Step();
        Assert.Equal(1e-5, own.CurrentLearningRate, 12);
        for (int i = 0; i < 400; i++) schedule.Step();
        Assert.Equal(7e-7, schedule.CurrentLearningRate, 12);
    }
}
