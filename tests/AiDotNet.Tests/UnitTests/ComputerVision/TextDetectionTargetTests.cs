using AiDotNet.ComputerVision.Detection.TextDetection;
using AiDotNet.ComputerVision.OCR;
using AiDotNet.ComputerVision.OCR.Recognition;
using AiDotNet.Helpers;
using AiDotNet.Models.Options;
using AiDotNet.Models.Results;
using AiDotNet.Tests.ModelFamilyTests.Base;
using Xunit;

namespace AiDotNet.Tests.UnitTests.ComputerVision;

/// <summary>
/// The text detectors' paper target encoders, checked against values worked out by hand from each paper's
/// definition. Each map is one pixel per image pixel, so map coordinates equal image coordinates.
/// </summary>
public class TextDetectionTargetTests
{
    private static TextPolygonTarget[] One(TextPolygonTarget target) => new[] { target };

    [Fact]
    public void Geometry_OffsetMovesEveryEdgeByTheDistance()
    {
        var square = new[] { (0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (0.0, 10.0) };
        var shrunk = TextTargetGeometry.Offset(square, 2.0);
        var grown = TextTargetGeometry.Offset(square, -1.0);
        Assert.NotNull(shrunk);
        Assert.NotNull(grown);
        Assert.Equal(36.0, TextTargetGeometry.Area(shrunk), 9);
        Assert.Equal(144.0, TextTargetGeometry.Area(grown), 9);
        Assert.Null(TextTargetGeometry.Offset(square, 6.0));
    }

    [Fact]
    public void Geometry_MinAreaRectangleOfADiamondIsTheDiamond()
    {
        var diamond = new[] { (5.0, 0.0), (10.0, 5.0), (5.0, 10.0), (0.0, 5.0) };
        Assert.Equal(50.0, TextTargetGeometry.Area(TextTargetGeometry.MinAreaRectangle(diamond)), 9);
    }

    [Fact]
    public void Geometry_InverseQuadMappingSendsTheCornersToTheUnitSquare()
    {
        var quad = new[] { (1.0, 2.0), (9.0, 1.0), (10.0, 7.0), (2.0, 8.0) };
        var inverse = TextTargetGeometry.InverseQuadMapping(quad);
        Assert.NotNull(inverse);
        var expected = new[] { (0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0) };
        for (int i = 0; i < 4; i++)
        {
            var (u, v) = inverse(quad[i].Item1, quad[i].Item2);
            Assert.Equal(expected[i].Item1, u, 9);
            Assert.Equal(expected[i].Item2, v, 9);
        }
    }

    [Fact]
    public void DBNet_KernelIsShrunkByTheVattiDistance_AndBorderIsOneMinusDistanceOverD()
    {
        // A = 800 and L = 120, so D = A (1 - 0.4^2) / L = 5.6, and the kernel is (5.6, 5.6)..(34.4, 14.4).
        var (kernel, mask, border, borderMask) = DBNet<double>.BuildTargets(
            One(TextPolygonTarget.FromBox(0, 0, 40, 20)), 40, 40, 40, 40);
        Assert.Equal(1.0, kernel[6, 6]);
        Assert.Equal(0.0, kernel[5, 5]);
        // Pixel centres: (33.5, 13.5) is inside, (34.5, 13.5) and (33.5, 14.5) are past the 34.4 / 14.4 edges.
        Assert.Equal(1.0, kernel[13, 33]);
        Assert.Equal(0.0, kernel[13, 34]);
        Assert.Equal(0.0, kernel[14, 33]);
        Assert.Equal(1.0, mask[0, 0]);

        // Pixel centre (20.5, 0.5) is 0.5 from the top edge: 1 - 0.5 / 5.6, mapped into [0.3, 0.7].
        Assert.Equal(((1.0 - (0.5 / 5.6)) * 0.4) + 0.3, border[0, 20], 9);
        Assert.Equal(1.0, borderMask[0, 20]);
        // The middle is farther than D from every edge, so it gets the band's floor and is still supervised.
        Assert.Equal(0.3, border[10, 20], 9);
        Assert.Equal(1.0, borderMask[10, 20]);
        // Outside the dilated polygon: unsupervised.
        Assert.Equal(0.0, borderMask[30, 20]);
    }

    [Fact]
    public void DBNet_PolygonTooSmallToShrinkIsMaskedOut()
    {
        var (kernel, mask, _, _) = DBNet<double>.BuildTargets(
            One(TextPolygonTarget.FromBox(10, 10, 10.5, 10.5)), 40, 40, 40, 40);
        Assert.All(kernel.Cast<double>(), value => Assert.Equal(0.0, value));
        Assert.Equal(1.0, mask[0, 0]);
    }

    [Fact]
    public void EAST_RboxGeometryIsTheDistanceToEachEdge_InsideTheShrunkQuad()
    {
        // Shortest edge 16, so the score region is the box moved in by 0.3 * 16 = 4.8: (4.8, 4.8)..(27.2, 11.2).
        var (score, geometry, norm) = EAST<double>.BuildTargets(
            One(TextPolygonTarget.FromBox(0, 0, 32, 16)), 32, 32, 32, 32, rotatedBoxes: true);
        Assert.Equal(1.0, score[8, 10]);
        Assert.Equal(0.0, score[8, 2]);
        Assert.Equal(0.0, score[2, 10]);
        // Either side of the 4.8 inset: centre x 4.5 is outside it, 5.5 inside.
        Assert.Equal(0.0, score[8, 4]);
        Assert.Equal(1.0, score[8, 5]);

        // Pixel centre (10.5, 8.5): top, right, bottom, left, angle.
        Assert.Equal(8.5, geometry[0][8, 10], 9);
        Assert.Equal(21.5, geometry[1][8, 10], 9);
        Assert.Equal(7.5, geometry[2][8, 10], 9);
        Assert.Equal(10.5, geometry[3][8, 10], 9);
        Assert.Equal(0.0, geometry[4][8, 10], 9);
        Assert.Equal(1.0 / (8.0 * 16.0), norm[8, 10], 12);
        Assert.Equal(0.0, geometry[1][8, 2]);
    }

    [Fact]
    public void EAST_QuadGeometryIsTheOffsetToEachVertex_FromTheTopLeftOne()
    {
        var (_, geometry, _) = EAST<double>.BuildTargets(
            One(TextPolygonTarget.FromBox(0, 0, 32, 16)), 32, 32, 32, 32, rotatedBoxes: false);
        Assert.Equal(8, geometry.Length);
        var expected = new[] { -10.5, -8.5, 21.5, -8.5, 21.5, 7.5, -10.5, 7.5 };
        for (int i = 0; i < expected.Length; i++) Assert.Equal(expected[i], geometry[i][8, 10], 9);
    }

    [Theory]
    [InlineData("HI")]
    [InlineData("H I")]
    [InlineData(null)]
    public void CRAFT_SplitsTheWordIntoCharacterGaussians_AndLinksNeighbours(string? transcription)
    {
        // Two 12 x 12 characters (from the transcription, or from the 2:1 aspect ratio without one).
        var (region, affinity) = CRAFT<double>.BuildTargets(
            One(TextPolygonTarget.FromBox(0, 0, 24, 12, transcription)), 24, 12, 24, 12);

        // Each character's Gaussian peaks at its centre: pixel centre (5.5, 5.5) is (0.458, 0.458) in the box.
        double nearCentre = Math.Exp(-2 * Math.Pow((5.5 / 12) - 0.5, 2) / (2 * 0.25 * 0.25));
        Assert.Equal(nearCentre, region[5, 5], 9);
        Assert.Equal(nearCentre, region[5, 17], 9);
        // Between the characters the region map dips.
        Assert.True(region[5, 11] < 0.25, $"region between the characters is {region[5, 11]}");

        // The affinity box joins the triangle centres (6, 2), (18, 2), (18, 10), (6, 10), so it peaks between
        // the characters and is empty over their centres.
        Assert.True(affinity[5, 11] > 0.9, $"affinity between the characters is {affinity[5, 11]}");
        Assert.Equal(0.0, affinity[5, 5]);
    }

    [Fact]
    public void CRAFT_SingleCharacterHasNoAffinity()
    {
        var (region, affinity) = CRAFT<double>.BuildTargets(
            One(TextPolygonTarget.FromBox(0, 0, 12, 12, "H")), 12, 12, 12, 12);
        Assert.True(region[5, 5] > 0.95);
        Assert.All(affinity.Cast<double>(), value => Assert.Equal(0.0, value));
    }

    private static AiModelResult<double, Tensor<double>, Tensor<double>> Train<TSample>(
        AiDotNet.Interfaces.IFullModel<double, Tensor<double>, Tensor<double>> model, params TSample[] samples)
    {
        var result = new AiModelBuilder<double, Tensor<double>, Tensor<double>>()
            .ConfigureModel(model)
            .ConfigureSampleObjectiveTraining(new SampleObjectiveTrainingOptions { Epochs = 1, ValidationFraction = 0 })
            .Build(samples);
        double loss = Assert.Single(result.GetTrainingMetricsHistory()?["train_loss"] ?? new List<double>());
        Assert.True(loss > 0 && !double.IsNaN(loss) && !double.IsInfinity(loss), $"loss {loss}");
        return result;
    }

    // A reopened result rebuilds the model from its options, so its weights fit only when those were saved.
    private static void AssertReopensTheSame(AiModelResult<double, Tensor<double>, Tensor<double>> result, Tensor<double> image,
        double relative = 0)
    {
        var reopened = new AiModelResult<double, Tensor<double>, Tensor<double>>();
        using (ModelPersistenceGuard.InternalOperation())
            reopened.Deserialize(result.Serialize());
        Assert.NotNull(result.Model);
        Assert.NotNull(reopened.Model);
        // The weights and running statistics come back bit for bit.
        Assert.Equal(result.Model.GetParameters().ToArray(), reopened.Model.GetParameters().ToArray());
        var expected = result.Model.Predict(image).ToArray();
        var answered = reopened.Model.Predict(image).ToArray();
        Assert.Equal(expected.Length, answered.Length);
        double limit = relative * expected.Max(value => Math.Abs(value));
        for (int i = 0; i < expected.Length; i++)
            Assert.True(Math.Abs(expected[i] - answered[i]) <= limit, $"[{i}] {expected[i]:R} against {answered[i]:R} after reopening.");
    }

    [Theory(Timeout = 600000)]
    [InlineData(TextDetectionArchitecture.CRAFT)]
    [InlineData(TextDetectionArchitecture.DBNet)]
    [InlineData(TextDetectionArchitecture.EAST)]
    public async Task BuildSamples_TrainsATextDetector_AndReopensTheSame(TextDetectionArchitecture architecture)
    {
        await Task.Yield();
        var options = new TextDetectionOptions<double> { InputSize = new[] { 64, 64 }, Size = ModelSize.Nano };
        using TextDetectorBase<double> model = architecture switch
        {
            TextDetectionArchitecture.CRAFT => new CRAFT<double>(options),
            TextDetectionArchitecture.DBNet => new DBNet<double>(options),
            _ => new EAST<double>(options),
        };
        var image = new Tensor<double>(new[] { 1, 3, 64, 64 });
        var word = SyntheticTextImages.Draw(image, 0, "HI", 6, 6, 3, 255);
        IReadOnlyList<TextPolygonTarget> texts = One(TextPolygonTarget.FromBox(word.Left, word.Top, word.Right, word.Bottom, "HI"));
        IReadOnlyList<TextPolygonTarget> none = Array.Empty<TextPolygonTarget>();

        var result = Train(model, (Image: image, Texts: texts), (Image: new Tensor<double>(new[] { 3, 64, 64 }), Texts: none));

        // CRAFT's two answers differed in the 17th digit (0.0023363489428369754 and ...741). The saved values are compared
        // exactly above, so that is rounding in the arithmetic, not a value lost in the file.
        AssertReopensTheSame(result, image, architecture == TextDetectionArchitecture.CRAFT ? 1e-9 : 0);
    }

    private sealed class ObservedDbNet : DBNet<double>
    {
        internal ObservedDbNet() : base(new TextDetectionOptions<double> { InputSize = new[] { 64, 64 }, Size = ModelSize.Nano }) { }
        internal List<int> Batches { get; } = new();
        protected override List<Tensor<double>> Forward(Tensor<double> input)
        {
            if (IsTrainingMode) Batches.Add(input.Shape[0]);
            return base.Forward(input);
        }
    }

    private sealed class ObservedCrnn : CRNN<double>
    {
        internal ObservedCrnn() : base(new OCROptions<double>()) { }
        internal List<(int Batch, int Width)> Batches { get; } = new();
        protected override Tensor<double> ForwardLogits(Tensor<double> image)
        {
            if (IsTrainingMode) Batches.Add((image.Shape[0], image.Shape[3]));
            return base.ForwardLogits(image);
        }
    }

    /// <summary>Pictures of different sizes are resized before they are batched, so they share one training step.</summary>
    [Fact(Timeout = 600000)]
    public async Task BuildSamples_TextPicturesOfDifferentSizesShareAStep()
    {
        await Task.Yield();
        IReadOnlyList<TextPolygonTarget> texts = One(TextPolygonTarget.FromBox(6, 6, 40, 30, "HI"));
        using var detector = new ObservedDbNet();
        Train(detector, (Image: new Tensor<double>(new[] { 3, 48, 96 }), Texts: texts), (Image: new Tensor<double>(new[] { 3, 64, 64 }), Texts: texts),
            (Image: new Tensor<double>(new[] { 1, 3, 100, 50 }), Texts: texts));
        Assert.NotEmpty(detector.Batches);
        Assert.All(detector.Batches, batch => Assert.Equal(3, batch));

        using var recognizer = new ObservedCrnn();
        Train(recognizer, (Image: new Tensor<double>(new[] { 3, 32, 100 }), Text: "TILE"), (Image: new Tensor<double>(new[] { 3, 64, 120 }), Text: "HI"),
            (Image: new Tensor<double>(new[] { 3, 16, 30 }), Text: "A"));
        Assert.NotEmpty(recognizer.Batches);
        Assert.All(recognizer.Batches, batch => Assert.Equal((3, 100), batch));
    }

    /// <summary>The polygons move with the picture: the loss is the one of the model's own step on the original picture.</summary>
    [Theory(Timeout = 600000)]
    [InlineData(TextDetectionArchitecture.CRAFT)]
    [InlineData(TextDetectionArchitecture.DBNet)]
    [InlineData(TextDetectionArchitecture.EAST)]
    public async Task BuildSamples_ResizingThePictureKeepsItsPolygonsInPlace(TextDetectionArchitecture architecture)
    {
        await Task.Yield();
        TextDetectorBase<double> Create()
        {
            var options = new TextDetectionOptions<double> { InputSize = new[] { 64, 64 }, Size = ModelSize.Nano };
            return architecture switch
            {
                TextDetectionArchitecture.CRAFT => new CRAFT<double>(options),
                TextDetectionArchitecture.DBNet => new DBNet<double>(options),
                _ => new EAST<double>(options),
            };
        }

        var image = new Tensor<double>(new[] { 1, 3, 48, 96 });
        var word = SyntheticTextImages.Draw(image, 0, "HI", 10, 6, 4, 255);
        IReadOnlyList<TextPolygonTarget> texts = One(TextPolygonTarget.FromBox(word.Left, word.Top, word.Right, word.Bottom, "HI"));
        using var direct = Create();
        direct.TrainTextDetections(image, new TextDetectionTrainingBatch(new[] { texts }));
        using var built = Create();
        double loss = Assert.Single(Train(built, (Image: image, Texts: texts)).GetTrainingMetricsHistory()?["train_loss"] ?? new List<double>());
        double expected = direct.GetLastLoss();
        Assert.InRange(loss, expected - (1e-6 * Math.Abs(expected)), expected + (1e-6 * Math.Abs(expected)));
    }

    [Fact(Timeout = 600000)]
    public async Task BuildSamples_TrainsATextRecognizer_AndReopensTheSame()
    {
        await Task.Yield();
        using var model = new CRNN<double>(new OCROptions<double>());
        var image = new Tensor<double>(new[] { 1, 3, 32, 100 });
        SyntheticTextImages.Draw(image, 0, "TILE", 4, 5, 3, 255);

        var result = Train(model, (Image: image, Text: "TILE"));

        AssertReopensTheSame(result, image);
    }
}
