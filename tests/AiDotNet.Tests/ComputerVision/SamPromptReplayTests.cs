using AiDotNet.ComputerVision.Segmentation.Foundation;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Training;
using Xunit;

namespace AiDotNet.Tests.ComputerVision;

[Collection("EngineCurrentGlobalState")]
public class SamPromptReplayTests : IDisposable
{
    private readonly IEngine _previousEngine = AiDotNetEngine.Current;
    public SamPromptReplayTests() => AiDotNetEngine.Current = new CpuEngine();
    public void Dispose() => AiDotNetEngine.Current = _previousEngine;

    [Theory]
    [InlineData(false, false)]
    [InlineData(true, false)]
    [InlineData(true, true)]
    public void IgnoredSlotsMatchRaggedPromptsAndKeepLearnedNotAPoint(bool hasBox, bool allIgnored)
    {
        using var fixture = new TinySam();
        var net = fixture.Network;
        var embedding = net.EncodeImage(net.Preprocess(Image(0.3)));
        var positional = net.DensePositional();
        var box = hasBox ? new Tensor<double>(new[] { 1.0, 1.0, 6.0, 6.0 }, [1, 4]) : null;
        var points = allIgnored ? null : new Tensor<double>(new[] { 2.0, 3.0, double.NaN, double.NaN }, [1, 2, 2]);
        var labels = allIgnored ? null : new Tensor<double>(new[] { 1.0, -1.0 }, [1, 2]);
        var paddedPoints = new Tensor<double>(new[] { 2.0, 3.0, double.NaN, double.PositiveInfinity,
            double.NaN, double.NaN, double.NegativeInfinity, double.NaN }, [1, 4, 2]);
        var paddedLabels = new Tensor<double>(allIgnored ? new[] { -2.0, -2.0, -2.0, -2.0 }
            : new[] { 1.0, -2.0, -1.0, -2.0 }, [1, 4]);
        var (sparse, dense) = net.EncodePrompts(points, labels, box, null);
        var (paddedSparse, paddedDense) = net.EncodePrompts(paddedPoints, paddedLabels, box, null);
        foreach (bool multimask in new[] { false, true })
        {
            var expected = net.DecodeMasks(embedding, positional, sparse, dense, multimask);
            var actual = net.DecodeMasks(embedding, positional, paddedSparse, paddedDense, multimask,
                net.SparsePromptValidity(paddedLabels, hasBox));
            Close(expected.Logits.ToArray(), actual.Logits.ToArray());
            Close(expected.Iou.ToArray(), actual.Iou.ToArray());
        }
        // -1 is a real learned token, not the ignored-slot sentinel.
        var validity = net.SparsePromptValidity(new Tensor<double>(new[] { -1.0, -2.0 }, [1, 2]), hasBox)!.ToArray();
        Assert.Equal(1.0, validity[0]);
        Assert.Equal(0.0, validity[1]);
    }

    [Fact]
    public void EfficientPromptsCutAbsentSlotsBeforeABoxCorner()
    {
        // Four prompt slots: three absent corrections and a box make five entries. Both corners must survive the cut,
        // so the decoder sees what it sees for the box with two absent corrections (the same tokens, reordered).
        using var fixture = new TinySam(efficient: true, maxPromptPoints: 4);
        var net = fixture.Network;
        var embedding = net.EncodeImage(net.Preprocess(Image(0.3)));
        var positional = net.DensePositional();
        var box = new Tensor<double>(new[] { 1.0, 1.0, 6.0, 6.0 }, [1, 4]);
        Tensor<double> Absent(int count) => new(Enumerable.Range(0, 2 * count).Select(i => 0.5 + i).ToArray(), [1, count, 2]);
        Tensor<double> AbsentLabels(int count) => new(Enumerable.Repeat(-2.0, count).ToArray(), [1, count]);
        var (crowdedSparse, crowdedDense) = net.EncodePrompts(Absent(3), AbsentLabels(3), box, null);
        var (fittingSparse, fittingDense) = net.EncodePrompts(Absent(2), AbsentLabels(2), box, null);
        var crowdedValidity = net.SparsePromptValidity(AbsentLabels(3), hasBox: true)!;
        Assert.Equal(new[] { 1.0, 1.0, 0.0, 0.0 }, crowdedValidity.ToArray());
        var expected = net.DecodeMasks(embedding, positional, fittingSparse, fittingDense, false,
            net.SparsePromptValidity(AbsentLabels(2), hasBox: true));
        var actual = net.DecodeMasks(embedding, positional, crowdedSparse, crowdedDense, false, crowdedValidity);
        Close(expected.Logits.ToArray(), actual.Logits.ToArray());
        Close(expected.Iou.ToArray(), actual.Iou.ToArray());
    }

    [Fact]
    public void BoxPromptCoordinatesMatchCompiledReplayExactlyAfterRebinding()
    {
        var layers = new List<LayerBase<float>>();
        try
        {
            var network = new SamNetwork<float>(AiDotNetEngine.Current, layers, new SamConfiguration
            {
                ImageSize = 128, PatchSize = 16, EncoderDim = 8, EncoderDepth = 1, EncoderHeads = 2,
                WindowSize = 2, GlobalAttention = new[] { 0 }, OutChannels = 64, MaskInChannels = 4,
                DecoderDepth = 1, DecoderHeads = 2, DecoderMlp = 16, IouHidden = 8,
            });
            network.InitializeLikeReference(new Random(17));
            var box = new Tensor<float>(new[] { 4.25f, 10.75f, 110.125f, 123.625f }, [1, 4]);
            Tensor<float> Sparse(Tensor<float> coordinates) => network.EncodePrompts(null, null, coordinates, null).Sparse;
            var expected = Sparse(box).ToArray();
            CompiledInferencePlan<float> plan;
            using (var scope = GraphMode.Enable())
            {
                plan = scope.CompileInference(Sparse(box), new[] { box });
            }
            using (plan)
            {
                Assert.Equal(expected, plan.Execute().ToArray());
                var next = new Tensor<float>(new[] { 12.3f, 17.7f, 103.6f, 119.9f }, [1, 4]);
                plan.SetInputs(new[] { next });
                Assert.Equal(Sparse(next).ToArray(), plan.Execute().ToArray());
            }
        }
        finally
        {
            foreach (var layer in layers) layer.Dispose();
        }
    }

    [Fact]
    public void ErrorPointPlanRebindsErrorsAndDrawsAndRepresentsAnEmptyRegion()
    {
        var engine = AiDotNetEngine.Current;
        var error = new Tensor<double>(new[] { 0.0, 1.0, 0.0, -1.0 }, [4]);
        var draw = new Tensor<double>(new[] { 0.0 }, [1]);
        CompiledInferencePlan<double> plan;
        using (var scope = GraphMode.Enable())
        {
            var point = SamTraining<double>.SampleErrorPoint(engine, error, draw, width: 2);
            plan = scope.CompileInference(point, new[] { error, draw });
        }
        using (plan)
        {
            Assert.Equal(new[] { 1.0, 0.0, 1.0 }, plan.Execute().ToArray());
            plan.SetInputs(new[] { error, new Tensor<double>(new[] { 0.75 }, [1]) });
            Assert.Equal(new[] { 1.0, 1.0, 0.0 }, plan.Execute().ToArray());
            plan.SetInputs(new[] { new Tensor<double>(new[] { -1.0, 0.0, 0.0, 0.0 }, [4]), draw });
            Assert.Equal(new[] { 0.0, 0.0, 0.0 }, plan.Execute().ToArray());
            plan.SetInputs(new[] { new Tensor<double>([4]), draw });
            Assert.Equal(new[] { 0.0, 0.0, -2.0 }, plan.Execute().ToArray());
        }
    }

    [Fact]
    public void IouUsesTheMaskUnionAndDefinesTheEmptyUnionAsOne()
    {
        var engine = AiDotNetEngine.Current;
        var logits = new Tensor<double>(new[] { 1.0, 1.0, -1.0, -1.0 }, [1, 1, 2, 2]);
        var truth = new Tensor<double>(new[] { 1.0, 0.0, 1.0, 0.0 }, [1, 1, 2, 2]);
        Assert.Equal(1.0 / 3.0, SamTraining<double>.ActualIou(engine, logits, truth)[0], 12);
        Assert.Equal(1.0, SamTraining<double>.ActualIou(engine,
            Tensor<double>.CreateDefault([1, 1, 2, 2], -1.0), new Tensor<double>([1, 1, 2, 2]))[0]);
    }

    [Fact]
    public void DoubleIouTraceDoesNotMaterializePredicatesAndReplaysChangedMasks()
    {
        var engine = AiDotNetEngine.Current;
        var logits = new Tensor<double>(new[] { 1.0, 1.0, -1.0, -1.0 }, [1, 1, 2, 2]);
        var truth = new Tensor<double>(new[] { 1.0, 0.0, 1.0, 0.0 }, [1, 1, 2, 2]);
        CompiledInferencePlan<double> plan;
        using (var scope = GraphMode.Enable())
        {
            var iou = SamTraining<double>.ActualIou(engine, logits, truth);
            Assert.Null(scope.HostReadOp);
            plan = scope.CompileInference(iou, new[] { logits, truth });
        }
        using (plan)
        {
            Assert.Equal(1.0 / 3.0, plan.Execute()[0], 12);
            plan.SetInputs(new[] { Tensor<double>.CreateDefault([1, 1, 2, 2], -1.0), new Tensor<double>([1, 1, 2, 2]) });
            Assert.Equal(1.0, plan.Execute()[0]);
            // SetInputs refills the original leaves in place; use fresh truth data after the empty-mask replay.
            plan.SetInputs(new[] { Tensor<double>.CreateDefault([1, 1, 2, 2], 1.0),
                new Tensor<double>(new[] { 1.0, 0.0, 1.0, 0.0 }, [1, 1, 2, 2]) });
            Assert.Equal(0.5, plan.Execute()[0]);
        }
    }

    [Fact]
    public void HalfIouCountsWithoutOverflowingTheImageArea()
    {
        var ones = Tensor<Half>.CreateDefault([1, 1, 256, 256], (Half)1);
        Assert.Equal((Half)1, SamTraining<Half>.ActualIou(AiDotNetEngine.Current, ones, ones)[0]);
    }

    [Fact]
    public void InteractiveObjectiveReplaysCurrentDataAndBackpropagatesThroughTheImageEncoder()
    {
        using var fixture = new TinySam();
        var engine = AiDotNetEngine.Current;
        var training = new SamTraining<double>(engine, fixture.Network, 20.0, 1.0, 2.0, 0.25);
        var random = new CountingRandom(7);
        var objective = training.Objective(Image(0.3), Mask(false), random);
        int drawsAfterConstruction = random.Draws;
        var parameters = TapeTrainingStep<double>.CollectParameters(fixture.Layers).ToArray();
        var encoderWeight = ((SamViTImageEncoder<double>)fixture.Network.ImageEncoder).PatchProjection.GetTrainableParameters().Single(p => p.Rank == 4);
        int encoderIndex = Array.IndexOf(parameters, encoderWeight);
        Assert.True(encoderIndex >= 0);
        CompiledTrainingPlan<double> plan;
        ClosureObjectiveGuard<double>? guard;
        using (ClosureObjectiveGuard<double>.BeginRecording())
        {
            using (var scope = GraphMode.EnableTraining(parameters))
            {
                var loss = objective();
                Assert.Null(scope.HostReadOp);
                plan = scope.CompileTraining(parameters, loss);
            }
            guard = ClosureObjectiveGuard<double>.TakeRecorded(out var reason);
            Assert.True(guard is not null, reason);
        }
        using (plan)
        {
            double expected = objective()[0];
            Close(new[] { expected }, plan.Step().ToArray());
            var gradient = plan.Gradients[encoderIndex].ToArray();
            Assert.All(gradient, value => Assert.True(!double.IsNaN(value) && !double.IsInfinity(value)));
            Assert.Contains(gradient, value => value != 0.0);
            Assert.Equal(drawsAfterConstruction, random.Draws);

            var next = training.Objective(Image(0.7), Mask(true), new Random(7));
            Assert.Equal(ClosureGuardResult.Matched, guard!.TryRebind(next, parameters, out _));
            double nextExpected = next()[0];
            Close(new[] { nextExpected }, plan.Step().ToArray());
            Assert.NotEqual(expected, nextExpected);
        }
    }

    [Fact]
    public void BatchObjectiveIsTheMeanOfEachImagesObjectiveAndABatchOfOneIsTheObjective()
    {
        using var fixture = new TinySam();
        var engine = AiDotNetEngine.Current;
        var training = new SamTraining<double>(engine, fixture.Network, 20.0, 1.0, 2.0, 0.25);
        var images = engine.TensorConcatenate(new[] { Image(0.3), Image(0.7) }, 0);
        var masks = new Tensor<double>(Mask(false).ToArray().Concat(Mask(true).ToArray()).ToArray(), [2, 1, 8, 8]);
        double batch = training.BatchObjective(images, masks, new Random(7))()[0];
        var random = new Random(7);
        var first = training.Objective(Image(0.3), Mask(false), random);
        var second = training.Objective(Image(0.7), Mask(true), random);
        Close(new[] { (first()[0] + second()[0]) / 2 }, new[] { batch });

        double single = training.Objective(Image(0.3), Mask(false), new Random(7))()[0];
        Assert.Equal(single, training.BatchObjective(Image(0.3), Mask(false), new Random(7))()[0]);
    }

    [Fact]
    public void TrainingPromptsMoveIntoTheSquareTheImageIsResizedTo()
    {
        using var fixture = new TinySam();
        var engine = AiDotNetEngine.Current;
        var point = new Tensor<double>(new[] { 2.0, 3.0 }, [1, 1, 2]);
        var box = new Tensor<double>(new[] { 1.0, 1.0, 6.0, 3.0 }, [1, 4]);
        // A 4x8 image resized to the 8x8 square: y doubles, x stays.
        var square = new SamTraining<double>(engine, fixture.Network, 20.0, 1.0, 2.0, 0.25,
            new SamPredictor<double>(engine, fixture.Network, SamImageTransform.SquareBilinear));
        Assert.Equal(new[] { 2.0, 6.0 }, Assert.IsType<Tensor<double>>(square.EncoderFramePrompt(point, 4, 8)).ToArray());
        Assert.Equal(new[] { 1.0, 2.0, 6.0, 6.0 }, Assert.IsType<Tensor<double>>(square.EncoderFramePrompt(box, 4, 8)).ToArray());
        Assert.Equal(new[] { 2.0, 3.0 }, point.ToArray());
        // SAM's training pads without resizing: the prompts stay in the image's pixels.
        var padded = new SamTraining<double>(engine, fixture.Network, 20.0, 1.0, 2.0, 0.25,
            new SamPredictor<double>(engine, fixture.Network, SamImageTransform.LongestSide));
        Assert.Same(box, padded.EncoderFramePrompt(box, 4, 8));
    }

    [Fact]
    public void AFailedSetImageKeepsThePreviousImageAndItsGeometry()
    {
        using var fixture = new TinySam();
        var predictor = new SamPredictor<double>(AiDotNetEngine.Current, fixture.Network, SamImageTransform.LongestSide);
        var points = new Tensor<double>(new[] { 5.0, 2.0 }, [1, 2]);
        var labels = new Tensor<double>(new[] { 1.0 }, [1]);
        predictor.SetImage(Image(0.3));
        var before = predictor.SegmentFromPoints(points, labels);
        var embedding = predictor.Embedding;
        // A differently sized image with the wrong channel count: the encoder rejects it.
        Assert.ThrowsAny<Exception>(() => predictor.SetImage(new Tensor<double>([1, 2, 4, 16])));
        Assert.Same(embedding, predictor.Embedding);
        var after = predictor.SegmentFromPoints(points, labels);
        Assert.Equal(before.Masks.Shape.ToArray(), after.Masks.Shape.ToArray());
        Close(before.Masks.ToArray(), after.Masks.ToArray());
        Close(before.Scores, after.Scores);
    }

    [Fact]
    public void AMaskPromptIsToldApartFromLowResolutionLogitsByItsShape()
    {
        using var fixture = new TinySam();
        var predictor = new SamPredictor<double>(AiDotNetEngine.Current, fixture.Network, SamImageTransform.LongestSide);
        // A 4x16 image holds as many pixels as the 8x8 low-resolution logits plane.
        predictor.SetImage(new Tensor<double>(Enumerable.Range(0, 3 * 4 * 16).Select(i => 0.4 * Math.Sin(i * 0.11)).ToArray(), [1, 3, 4, 16]));
        var values = Enumerable.Range(0, 64).Select(i => i % 16 < 5 ? 3.0 : -3.0).ToArray();
        Assert.Equal(new[] { 1, 4, 16 }, predictor.SegmentFromMask(new Tensor<double>(values, [4, 16])).Masks.Shape.ToArray());
        Assert.Equal(new[] { 1, 4, 16 }, predictor.SegmentFromMask(new Tensor<double>(values, [8, 8])).Masks.Shape.ToArray());
        // As many values as both, in neither shape: not taken for either by its count.
        Assert.Throws<ArgumentException>(() => predictor.SegmentFromMask(new Tensor<double>(values, [2, 32])));
        Assert.Throws<ArgumentException>(() => predictor.SegmentFromMask(new Tensor<double>(values, [64])));
    }

    private static Tensor<double> Image(double scale) => new(
        Enumerable.Range(0, 3 * 8 * 8).Select(i => scale * Math.Sin(i * 0.13)).ToArray(), [1, 3, 8, 8]);

    private static Tensor<double> Mask(bool shifted) => new(
        Enumerable.Range(0, 64).Select(i => ((i % 8 >= (shifted ? 3 : 1)) && i / 8 < 5) ? 1.0 : 0.0).ToArray(), [64]);

    private static void Close(double[] expected, double[] actual)
    {
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++)
            Assert.True(Math.Abs(expected[i] - actual[i]) <= 1e-9 * Math.Max(1.0, Math.Abs(expected[i])),
                $"[{i}]: expected {expected[i]:R}, got {actual[i]:R}");
    }

    private sealed class CountingRandom(int seed) : Random(seed)
    {
        public int Draws { get; private set; }
        public override int Next(int maxValue) { Draws++; return base.Next(maxValue); }
        public override double NextDouble() { Draws++; return base.NextDouble(); }
    }

    private sealed class TinySam : IDisposable
    {
        public List<LayerBase<double>> Layers { get; } = new();
        public SamNetwork<double> Network { get; }
        public TinySam(bool efficient = false, int maxPromptPoints = 6)
        {
            Network = new SamNetwork<double>(AiDotNetEngine.Current, Layers, new SamConfiguration
            {
                ImageSize = 8, PatchSize = 4, EncoderDim = 8, EncoderDepth = 1, EncoderHeads = 2,
                WindowSize = 2, GlobalAttention = new[] { 0 }, OutChannels = 8, MaskInChannels = 4,
                DecoderDepth = 2, DecoderHeads = 2, DecoderMlp = 16, IouHidden = 8,
                DecoderStyle = efficient ? SamDecoderStyle.EfficientSam : SamDecoderStyle.Sam,
                MaxPromptPoints = maxPromptPoints,
            });
            Network.InitializeLikeReference(new Random(17));
        }
        public void Dispose() { foreach (var layer in Layers) layer.Dispose(); }
    }
}
