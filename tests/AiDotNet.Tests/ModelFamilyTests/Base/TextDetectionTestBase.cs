using AiDotNet.ComputerVision.Detection.TextDetection;
using AiDotNet.ComputerVision.OCR.EndToEnd;
using AiDotNet.Metrics;
using AiDotNet.Models.Options;
using AiDotNet.Models.Parameters;
using Xunit;
using System.Threading.Tasks;
using AiDotNet.Tensors.Helpers;

namespace AiDotNet.Tests.ModelFamilyTests.Base;

/// <summary>
/// Base test class for text detectors (CRAFT, DBNet, EAST).
/// </summary>
/// <remarks>
/// <para>
/// Text detectors localise words and lines as polygons rather than axis-aligned boxes, because
/// scene and document text is routinely rotated or curved. The ICDAR evaluation protocol scores
/// polygon overlap, so these invariants pin what a scorable polygon looks like: enough vertices
/// to enclose area, a positive area once enclosed, finite coordinates, and a bounding box that
/// actually bounds it. A region failing any of these is silently unscoreable.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type the detector is expressed in.</typeparam>
public abstract class TextDetectionTestBase<T> : DetectionModelTestBase<T>
    where T : struct
{
    /// <summary>
    /// The model under test as a text detector. Family resolution guarantees the cast.
    /// </summary>
    protected TextDetectorBase<T> CreateTextDetector() => (TextDetectorBase<T>)CreateModel();

    /// <summary>Generated factory for a bounded, controlled positive fixture; normal defaults stay unchanged.</summary>
    protected abstract TextDetectorBase<T> CreatePositiveTextDetector(TextDetectionOptions<T> options);

    /// <summary>Confidence threshold used when the test does not vary it.</summary>
    protected virtual double DetectConfidenceThreshold => 0.05;

    private static List<(double X, double Y)> PolygonOf(TextRegion<T> region)
    {
        var polygon = new List<(double X, double Y)>();
        if (region.Polygon is not null)
        {
            foreach (var vertex in region.Polygon)
            {
                polygon.Add((ToD(vertex.X), ToD(vertex.Y)));
            }
        }

        return polygon;
    }

    /// <summary>
    /// Exercises actual neural forwards and decoders using live trainable heads with analytically
    /// known outputs. This is a numerical pipeline fixture, not a trained text-recognition claim.
    /// </summary>
    [ScaledFact(120000)]
    public async Task Detect_ControlledPositiveHead_ShouldProduceScorableRegions()
    {
        await Task.Yield();
        using var arena = TensorArena.Create();
        using var detector = CreatePositiveTextDetector(new TextDetectionOptions<T>
        {
            InputSize = new[] { 64, 64 }
        });
        detector.SetTrainingMode(false);
        var image = new Tensor<T>(new[] { 1, 3, 64, 64 });
        // A deterministic "HI" bitmap avoids font, platform, and image-file dependencies.
        // Controlled heads below make this a decoder contract, not a recognition-accuracy claim.
        byte[][] glyphs =
        {
            new byte[] { 0b10001, 0b10001, 0b10001, 0b11111, 0b10001, 0b10001, 0b10001 },
            new byte[] { 0b11111, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b11111 }
        };
        for (int glyph = 0; glyph < glyphs.Length; glyph++)
            for (int row = 0; row < 7; row++)
                for (int column = 0; column < 5; column++)
                    if ((glyphs[glyph][row] & (1 << (4 - column))) != 0)
                        for (int dy = 0; dy < 4; dy++)
                            for (int dx = 0; dx < 4; dx++)
                                for (int channel = 0; channel < 3; channel++)
                                    image[0, channel, 18 + 4 * row + dy, 8 + 24 * glyph + 4 * column + dx] = ToT(1);

        detector.Predict(image); // Resolve actual lazy layer shapes before accessing live weights.
        var trainable = detector.GetParameterStateChunks()
            .Where(chunk => chunk.Role == ParameterSlotRole.Trainable).ToArray();
        Assert.NotEmpty(trainable);
        Assert.All(trainable, chunk => Assert.True(chunk.IsWritableInPlace, chunk.StableId));
        foreach (var chunk in trainable) chunk.Tensor.Fill(ToT(0));

        // These typed contracts describe distinct real decoders. Unknown future architectures must
        // add an explicit positive oracle; they must not silently inherit an empty-output pass.
        switch (detector)
        {
            case CRAFT<T>:
                // CRAFT's scores are raw convolution outputs, so the zeroed network scores 0 everywhere. The last convolution's
                // bias, the only one with two elements, sets both scores of every pixel to 0.5, above the thresholds 0.4 for
                // characters and links: the whole 32x32 map is one text. Its pixels grow by int(sqrt(1024 * 32 / 1024) * 2) = 11
                // and stay within the map, whose corners 0 and 31 lie at 0 and 62 pixels of the image.
                Assert.Single(trainable, chunk => chunk.Tensor.Rank == 1 && chunk.Tensor.Length == 2).Tensor.Fill(ToT(0.5));
                AssertPositiveTextResult(detector.Detect(image, DetectConfidenceThreshold), 1, (0, 0, 62, 62));
                break;
            case DBNet<T>:
                // The uniform head marks the whole 64x64 map as one kernel, whose border runs from pixel 0 to 63. It grows by
                // D' = A' r' / L' = 63^2 * 1.5 / 252 = 23.625 pixels, to [-23.625, 86.625], which Clipper rounds to whole pixels.
                AssertPositiveTextResult(detector.Detect(image, DetectConfidenceThreshold), 1, (-24, -24, 87, 87));
                break;
            case EAST<T>:
                // The actual RBOX head is the unique trainable five-element bias. A changed or
                // ambiguous layout fails here instead of guessing which equal-shaped tensor to edit.
                var geometryBias = Assert.Single(trainable,
                    chunk => chunk.Tensor.Rank == 1 && chunk.Tensor.Length == 5).Tensor;
                // Each distance is 512 * sigmoid(raw) pixels and the angle is (sigmoid(raw) - 0.5) * pi. The biases are the
                // inverse of the geometry wanted.
                double DistanceBias(double distance) => Math.Log(distance / (512.0 - distance));
                var overlappingGeometry = new[] { 8.0, 11.6, 8.0, 11.6, 0.0 };
                for (int index = 0; index < 4; index++)
                    geometryBias[index] = ToT(DistanceBias(overlappingGeometry[index]));
                geometryBias[4] = ToT(0);
                var raw = detector.Predict(image);
                // Public Predict flattens/concatenates every head per image: 256 score cells,
                // followed by five geometry channels with the same 16-by-16 row-major grid.
                Assert.Equal(new[] { 1, 6 * 16 * 16 }, raw.Shape.ToArray());
                for (int row = 0; row < 16; row++)
                    for (int column = 0; column < 16; column++)
                    {
                        int cell = row * 16 + column;
                        Assert.Equal(0.5, ToD(raw[0, cell]), 10);
                        for (int index = 0; index < overlappingGeometry.Length; index++)
                            Assert.Equal(overlappingGeometry[index], ToD(raw[0, (index + 1) * 256 + cell]), 10);
                    }
                // Locality-aware NMS, worked by hand. Each cell's box is 23.2x16 px around the pixel (4x, 4y). A box with two
                // corners outside the 64x64 image is dropped, which leaves columns 3-13 and rows 2-13. Walking a row, the
                // running score-weighted merge absorbs columns 3-9: column 9 is 14 px from the mean of columns 3-8, IoU
                // 9.2 / 37.2 = 0.247. Column 10 is 16 px from the mean (column 6) of columns 3-9, IoU 7.2 / 39.2 = 0.184, below
                // the 0.2 threshold, so columns 10-13 form a second group. The groups are centred at x 24 and 46 px, overlap by
                // 1.2 / 45.2 = 0.027 and have summed scores 3.5 and 2. Standard NMS: rows k apart overlap by
                // (16 - 4k) / (16 + 4k), 0.333 at k = 2 and 0.143 at k = 3, so rows 2, 5, 8 and 11 of each group stay:
                // 2 x 4 = 8 regions, the first being row 2's left group, x 24 +- 11.6, y 8 +- 8.
                AssertPositiveTextResult(detector.Detect(image, DetectConfidenceThreshold), 8, (12.4, 0, 35.6, 16));

                // Boxes of 2x2 px do not touch each other. Those of the first row and the first column lose two corners.
                for (int index = 0; index < 4; index++) geometryBias[index] = ToT(DistanceBias(1.0));
                geometryBias[4] = ToT(0);
                var separated = detector.Detect(image, DetectConfidenceThreshold);
                AssertPositiveTextResult(separated, 225, (3, 3, 5, 5));
                for (int index = 0; index < separated.TextRegions.Count; index++)
                {
                    double left = 4 * (index % 15) + 3;
                    double top = 4 * (index / 15) + 3;
                    AssertBoxEquals(separated.TextRegions[index], (left, top, left + 2, top + 2));
                }
                break;
            case ABCNet<T>:
                // Zero weights give every location the confidence sqrt(0.5 * 0.5). Distances of half a stride make each box its
                // location's own cell, and the curves run along the cell's upper and lower side. Boxes of one level only touch, those of
                // different levels overlap by a quarter at most, and the one cell of stride 128 is, within the image, the one of
                // stride 64 again: 64 + 16 + 4 + 1 texts, the first in the corner.
                Assert.Single(trainable, chunk => chunk.Tensor.Rank == 1 && chunk.Tensor.Length == 4).Tensor.Fill(ToT(0.5));
                var curves = Assert.Single(trainable, chunk => chunk.Tensor.Rank == 1 && chunk.Tensor.Length == 16).Tensor;
                for (int point = 0; point < 8; point++)
                {
                    curves[2 * point] = ToT(point % 4 / 3.0);
                    curves[(2 * point) + 1] = ToT(point / 4);
                }
                var cells = detector.Detect(image, DetectConfidenceThreshold);
                AssertPositiveTextResult(cells, 85, (0, 0, 8, 8));
                Assert.All(cells.TextRegions, region => Assert.NotNull(region.Text));
                break;
            default:
                throw new InvalidOperationException("This text detector has no typed positive-fixture oracle.");
        }

        // The same initialized model and known image must reject those exact 0.5 scores when
        // the caller raises the threshold; this is not a second randomly initialized fixture.
        Assert.Empty(detector.Detect(image, 0.75).TextRegions);
    }

    /// <summary>
    /// A batch of N images must give exactly the N results of detecting each image alone.
    /// </summary>
    /// <remarks>
    /// Every text detector used to decode batch position 0 of a batched forward and return it as the
    /// whole answer, so the other images vanished without an error. The two images differ and the check
    /// requires them to give different results, so a decoder that reads item 0 for every item fails here
    /// rather than passing on two identical answers.
    /// </remarks>
    /// <summary>Training steps the overfit test may take before it must reach <see cref="OverfitHMeanFloor"/>.</summary>
    protected virtual int OverfitStepBudget => 60;

    /// <summary>The ICDAR H-mean (IoU 0.5) that the overfit test requires after training.</summary>
    protected virtual double OverfitHMeanFloor => 0.99;

    /// <summary>
    /// The paper objective has to fit: trained through <c>TrainTextDetections</c> on one image of two words, the
    /// detector must come to find exactly those words. That means ICDAR H-mean 1.0 at IoU 0.5, from a start
    /// that does not already find them. A loss with the wrong sign, targets in the wrong place or a head the
    /// update never reaches cannot pass this. A loss that only shrinks also cannot pass, because H-mean is
    /// measured on the decoded detections at the model's configured threshold, not on the loss.
    /// </summary>
    // EAST takes 160 updates (see the generator). EAST's full VGG16 stem measured 2.2-3.9 s per update on
    // this fixture and 0.5-1.6 s per H-mean evaluation (32 of them), the same at 8fc2a895ee as at this head, so a run
    // that needs most of its budget takes 6-7 minutes. It stops at H-mean 1.0 (from step 120 on), which passed in 4m02s.
    [ScaledFact(600000)]
    public async Task TrainTextDetections_OverfitsOneImage_ToFullHMean()
    {
        await Task.Yield();
        using var arena = TensorArena.Create();
        using var detector = CreatePositiveTextDetector(new TextDetectionOptions<T>
        {
            InputSize = new[] { 64, 64 }
        });
        var image = new Tensor<T>(new[] { 1, 3, 64, 64 });
        var words = new[]
        {
            // White text in the detectors' [0, 255] pixel domain; drawn at 1 it was 1/255 after preprocessing, a
            // contrast only a backbone that normalizes its first layer could see.
            SyntheticTextImages.Draw(image, 0, "HI", 6, 6, 3, 255),
            SyntheticTextImages.Draw(image, 0, "TEL", 8, 38, 3, 255),
        };
        var batch = new TextDetectionTrainingBatch(new[]
        {
            words.Select((w, i) => new TextPolygonTarget(
                new[] { (w.Left, w.Top), (w.Right, w.Top), (w.Right, w.Bottom), (w.Left, w.Bottom) }, i == 0 ? "HI" : "TEL", ignore: false,
                // Five pixels wide and one apart, each drawn as a 3x3 block. Only CRAFT reads the characters.
                Enumerable.Range(0, i == 0 ? 2 : 3).Select(c => new[]
                {
                    (w.Left + (18.0 * c), w.Top), (w.Left + (18.0 * c) + 15, w.Top), (w.Left + (18.0 * c) + 15, w.Bottom), (w.Left + (18.0 * c), w.Bottom),
                })))
        });
        var groundTruth = words.Select(w => TextRegion<T>.FromPolygon(new List<(T X, T Y)>
        {
            (ToT(w.Left), ToT(w.Top)), (ToT(w.Right), ToT(w.Top)), (ToT(w.Right), ToT(w.Bottom)), (ToT(w.Left), ToT(w.Bottom)),
        }, ToT(1))).ToList();
        var metrics = new TextDetectionMetrics<T>();
        double HMean()
        {
            detector.SetTrainingMode(false);
            // update_bn: eval-mode statistics for the current weights, not the momentum average of earlier ones.
            BatchNormRecalibration.Recalibrate<T>(detector, () => detector.Predict(image));
            var found = detector.Detect(image).TextRegions;
            return ToD(metrics.Evaluate(new[] { found }, new[] { groundTruth }).HMean);
        }

        double initial = HMean();
        var trajectory = new List<string> { $"0: hmean {initial:F3}" };
        double final = initial;
        for (int step = 1; step <= OverfitStepBudget && final < OverfitHMeanFloor; step++)
        {
            detector.TrainTextDetections(image, batch);
            double loss = ToD(detector.GetLastLoss());
            Assert.False(double.IsNaN(loss) || double.IsInfinity(loss), $"Step {step} reported a non-finite loss {loss}.");
            if (step % 5 == 0 || step == OverfitStepBudget)
            {
                final = HMean();
                trajectory.Add($"{step}: loss {loss:G4} hmean {final:F3}");
            }
        }

        Assert.True(initial < OverfitHMeanFloor,
            $"The untrained detector already scores H-mean {initial:F3}, so this fixture cannot show learning.");
        Assert.True(final >= OverfitHMeanFloor,
            $"After {OverfitStepBudget} steps H-mean is {final:F3}, below {OverfitHMeanFloor}. " + string.Join("; ", trajectory));
    }
    [ScaledFact(120000)]
    public async Task DetectBatch_EqualsDetectingEachImageAlone()
    {
        await Task.Yield();
        using var _arena = TensorArena.Create();
        var rng = ModelTestHelpers.CreateSeededRandom();
        using var detector = CreateTextDetector();
        detector.SetTrainingMode(false);

        var first = CreateRandomImage(rng);
        var second = CreateRandomImage(rng);
        var batchShape = first.Shape.ToArray();
        batchShape[0] = 2;
        var batch = new Tensor<T>(batchShape);
        for (int i = 0; i < first.Length; i++)
        {
            batch[i] = first[i];
            batch[first.Length + i] = second[i];
        }

        if (detector is CRAFT<T>) CenterCraftScores(detector, first);
        if (detector is EAST<T>) ShortenEastDistances(detector);
        if (detector is DBNet<T>) CenterDbnetProbability(detector, first);

        // Zero keeps every scored region, so the comparison sees as much decoder output as it can.
        var aloneFirst = detector.Detect(first, 0.0);
        var aloneSecond = detector.Detect(second, 0.0);
        var batched = detector.DetectBatch(batch, 0.0);

        Assert.Equal(2, batched.Count);
        AssertSameRegions(aloneFirst, batched[0], "batch item 0");
        AssertSameRegions(aloneSecond, batched[1], "batch item 1");
        Assert.True(aloneFirst.TextRegions.Count + aloneSecond.TextRegions.Count > 0,
            "Neither image produced a region, so this fixture cannot tell batch items apart.");
        Assert.NotEqual(RegionSignature(aloneFirst), RegionSignature(aloneSecond));

        // One result cannot describe two images, so Detect refuses a batch instead of dropping one.
        Assert.Throws<ArgumentException>(() => detector.Detect(batch));
    }

    // An untrained EAST predicts distances around 256 pixels, half its largest one, so every box has its corners outside a small
    // image and is dropped, as the published decoder does. Around 8 pixels they fit.
    private static void ShortenEastDistances(TextDetectorBase<T> detector)
    {
        var bias = Assert.Single(detector.GetParameterStateChunks(), chunk => chunk.Role == ParameterSlotRole.Trainable
            && chunk.Tensor.Rank == 1 && chunk.Tensor.Length == 5).Tensor;
        for (int index = 0; index < 4; index++) bias[index] = ToT(Math.Log(8.0 / (512.0 - 8.0)));
        AiDotNet.Tensors.Engines.AiDotNetEngine.Current.InvalidatePersistentTensor(bias);
    }

    // An untrained DBNet's probabilities lie around 0.5, all above the map's threshold, so the whole image is one region. Shifting
    // the heads' last biases puts the image's median probability on that threshold.
    private static void CenterDbnetProbability(TextDetectorBase<T> detector, Tensor<T> image)
    {
        static double Logit(double p) => Math.Log(p / (1 - p));
        // Predict concatenates the probability, the threshold and the binary map, each of the same size.
        var maps = detector.Predict(image);
        var probability = Enumerable.Range(0, maps.Length / 3).Select(i => ToD(maps[i])).OrderBy(v => v).ToArray();
        double shift = Logit(0.3) - Logit(probability[probability.Length / 2]);
        var biases = detector.GetParameterStateChunks()
            .Where(chunk => chunk.Role == ParameterSlotRole.Trainable && chunk.Tensor.Rank == 1 && chunk.Tensor.Length == 1)
            .ToArray();
        Assert.Equal(2, biases.Length);
        foreach (var bias in biases)
        {
            bias.Tensor[0] = ToT(ToD(bias.Tensor[0]) + shift);
            AiDotNet.Tensors.Engines.AiDotNetEngine.Current.InvalidatePersistentTensor(bias.Tensor);
        }
    }

    // CRAFT's scores are raw convolution outputs, and its decoder ignores every pixel below the reference's 0.4 text and
    // link thresholds, so an untrained network usually gives no region. Shifting both score biases by one constant puts
    // the image's median region score on the threshold: half of its map becomes text, and which half depends on the image.
    private static void CenterCraftScores(TextDetectorBase<T> detector, Tensor<T> image)
    {
        // Predict concatenates the character map and the link map, each of the same size.
        const double characterThreshold = 0.4;
        var scores = detector.Predict(image);
        var region = Enumerable.Range(0, scores.Length / 2).Select(i => ToD(scores[i])).OrderBy(v => v).ToArray();
        double shift = characterThreshold - region[region.Length / 2];
        var bias = Assert.Single(detector.GetParameterStateChunks(), chunk => chunk.Role == ParameterSlotRole.Trainable
            && chunk.Tensor.Rank == 1 && chunk.Tensor.Length == 2).Tensor;
        for (int i = 0; i < 2; i++) bias[i] = ToT(ToD(bias[i]) + shift);
        AiDotNet.Tensors.Engines.AiDotNetEngine.Current.InvalidatePersistentTensor(bias);
    }

    private static void AssertSameRegions(TextDetectionResult<T> expected, TextDetectionResult<T> actual, string label)
    {
        Assert.True(expected.TextRegions.Count == actual.TextRegions.Count,
            $"{label}: {actual.TextRegions.Count} regions batched, {expected.TextRegions.Count} alone.");
        for (int r = 0; r < expected.TextRegions.Count; r++)
        {
            var (el, et, er, eb) = expected.TextRegions[r].Box.ToXYXY();
            var (al, at, ar, ab) = actual.TextRegions[r].Box.ToXYXY();
            // A batched forward may reduce in a different order than a single one, hence a tolerance.
            Assert.Equal(el, al, 6); Assert.Equal(et, at, 6); Assert.Equal(er, ar, 6); Assert.Equal(eb, ab, 6);
            Assert.Equal(ToD(expected.TextRegions[r].Confidence), ToD(actual.TextRegions[r].Confidence), 6);
        }
    }

    private static string RegionSignature(TextDetectionResult<T> result)
        => string.Join(";", result.TextRegions.Select(region =>
        {
            var (left, top, right, bottom) = region.Box.ToXYXY();
            return $"{left:F4},{top:F4},{right:F4},{bottom:F4},{ToD(region.Confidence):F6}";
        }));

    internal static void AssertPositiveTextResult(TextDetectionResult<T> result, int expectedCount,
        (double Left, double Top, double Right, double Bottom) expectedFirstBox)
    {
        Assert.NotNull(result);
        Assert.NotNull(result.TextRegions);
        Assert.Equal(expectedCount, result.TextRegions.Count);
        Assert.NotEmpty(result.TextRegions);
        Assert.Equal(64, result.ImageWidth);
        Assert.Equal(64, result.ImageHeight);
        foreach (var region in result.TextRegions)
        {
            Assert.NotEmpty(PolygonOf(region));
            AssertPolygonEnclosesArea(region);
            AssertBoxGeometricallyValid(region);
            AssertBoxBoundsPolygon(region);
            var (left, top, right, bottom) = region.Box.ToXYXY();
            Assert.All(new[] { left, top, right, bottom },
                coordinate => Assert.False(double.IsInfinity(coordinate), "Positive text box has an infinite coordinate."));
            Assert.InRange(ToD(region.Confidence), 0.0, 1.0);
            Assert.Equal(0.5, ToD(region.Confidence), 10);
        }
        AssertBoxEquals(result.TextRegions[0], expectedFirstBox);
    }

    private static void AssertBoxEquals(TextRegion<T> region,
        (double Left, double Top, double Right, double Bottom) expected)
    {
        var (left, top, right, bottom) = region.Box.ToXYXY();
        Assert.Equal(expected.Left, left, 10);
        Assert.Equal(expected.Top, top, 10);
        Assert.Equal(expected.Right, right, 10);
        Assert.Equal(expected.Bottom, bottom, 10);
    }

    private static void AssertPolygonEnclosesArea(TextRegion<T> region)
    {
        var polygon = PolygonOf(region);
        if (polygon.Count == 0) return; // Existing random-input invariants permit box-only regions.
        Assert.True(polygon.Count >= 4,
            $"Text polygon has only {polygon.Count} vertices; a quadrilateral is the minimum the ICDAR protocol accepts.");
        foreach (var (x, y) in polygon)
        {
            Assert.False(double.IsNaN(x) || double.IsNaN(y), "Text polygon has a NaN vertex.");
            Assert.False(double.IsInfinity(x) || double.IsInfinity(y), "Text polygon has an infinite vertex.");
        }
        Assert.True(ToD(TextDetectionMetrics<T>.PolygonArea(region.Polygon)) > 0.0,
            "Text polygon encloses zero area, so every IoU against it is zero and the region can never be scored as a match.");
    }

    internal static void AssertBoxGeometricallyValid(TextRegion<T> region)
    {
        Assert.NotNull(region.Box);
        var (xMin, yMin, xMax, yMax) = region.Box.ToXYXY();
        foreach (double coordinate in new[] { xMin, yMin, xMax, yMax })
        {
            Assert.False(double.IsNaN(coordinate) || double.IsInfinity(coordinate),
                "Text region box has a non-finite coordinate.");
        }
        Assert.True(xMax > xMin, $"Text region box has inverted or zero width: {xMin} to {xMax}.");
        Assert.True(yMax > yMin, $"Text region box has inverted or zero height: {yMin} to {yMax}.");
    }

    private static void AssertBoxBoundsPolygon(TextRegion<T> region)
    {
        var polygon = PolygonOf(region);
        if (polygon.Count == 0) return;
        var (xMin, yMin, xMax, yMax) = region.Box.ToXYXY();
        foreach (var (x, y) in polygon)
        {
            Assert.InRange(x, xMin - 1e-6, xMax + 1e-6);
            Assert.InRange(y, yMin - 1e-6, yMax + 1e-6);
        }
    }

    [ScaledFact(120000)]
    public async Task Detect_PolygonsShouldEncloseArea()
    {
        await Task.Yield();
        using var _arena = TensorArena.Create();
        var rng = ModelTestHelpers.CreateSeededRandom();
        using var detector = CreateTextDetector();

        var result = detector.Detect(CreateRandomImage(rng), DetectConfidenceThreshold);

        Assert.NotNull(result);
        Assert.NotNull(result.TextRegions);
        foreach (var region in result.TextRegions)
        {
            AssertPolygonEnclosesArea(region);
        }
    }

    [ScaledFact(120000)]
    public async Task Detect_BoxesShouldBeGeometricallyValid()
    {
        await Task.Yield();
        using var _arena = TensorArena.Create();
        var rng = ModelTestHelpers.CreateSeededRandom();
        using var detector = CreateTextDetector();

        var result = detector.Detect(CreateRandomImage(rng), DetectConfidenceThreshold);

        foreach (var region in result.TextRegions)
        {
            AssertBoxGeometricallyValid(region);
        }
    }

    [ScaledFact(120000)]
    public async Task Detect_BoxShouldBoundItsPolygon()
    {
        await Task.Yield();
        using var _arena = TensorArena.Create();
        var rng = ModelTestHelpers.CreateSeededRandom();
        using var detector = CreateTextDetector();

        var result = detector.Detect(CreateRandomImage(rng), DetectConfidenceThreshold);

        foreach (var region in result.TextRegions)
        {
            // Consumers that cannot handle polygons fall back to the box. If the box does not
            // contain the polygon, that fallback silently crops the detected word.
            AssertBoxBoundsPolygon(region);
        }
    }

    [ScaledFact(120000)]
    public async Task Detect_ConfidencesShouldBeInUnitRange()
    {
        await Task.Yield();
        using var _arena = TensorArena.Create();
        var rng = ModelTestHelpers.CreateSeededRandom();
        using var detector = CreateTextDetector();

        var result = detector.Detect(CreateRandomImage(rng), DetectConfidenceThreshold);

        foreach (var region in result.TextRegions)
        {
            Assert.InRange(ToD(region.Confidence), 0.0, 1.0);
        }
    }

    [ScaledFact(120000)]
    public async Task Detect_ShouldRespectMaxDetections()
    {
        await Task.Yield();
        using var _arena = TensorArena.Create();
        var rng = ModelTestHelpers.CreateSeededRandom();
        using var detector = CreateTextDetector();

        var result = detector.Detect(CreateRandomImage(rng), 0.0);

        Assert.True(
            result.TextRegions.Count <= detector.MaxDetections,
            $"Detector returned {result.TextRegions.Count} regions, above its MaxDetections "
            + $"of {detector.MaxDetections}.");
    }

    [ScaledFact(120000)]
    public async Task Detect_RaisingTheConfidenceThresholdCannotAddRegions()
    {
        await Task.Yield();
        using var _arena = TensorArena.Create();
        var rng = ModelTestHelpers.CreateSeededRandom();
        using var detector = CreateTextDetector();
        var image = CreateRandomImage(rng);

        int lenient = detector.Detect(image, 0.05).TextRegions.Count;
        int strict = detector.Detect(image, 0.9).TextRegions.Count;

        Assert.True(
            strict <= lenient,
            $"Raising the confidence threshold increased the region count: {lenient} at 0.05, "
            + $"{strict} at 0.9.");
    }

    [ScaledFact(120000)]
    public async Task Detect_ShouldReportTheSourceImageDimensions()
    {
        await Task.Yield();
        using var _arena = TensorArena.Create();
        var rng = ModelTestHelpers.CreateSeededRandom();
        using var detector = CreateTextDetector();

        var image = CreateRandomImage(rng);
        var result = detector.Detect(image, DetectConfidenceThreshold);

        Assert.Equal(image.Shape[3], result.ImageWidth);
        Assert.Equal(image.Shape[2], result.ImageHeight);
    }

    [ScaledFact(120000)]
    public async Task Detect_ShouldBeDeterministic()
    {
        await Task.Yield();
        using var _arena = TensorArena.Create();
        var rng = ModelTestHelpers.CreateSeededRandom();
        using var detector = CreateTextDetector();
        var image = CreateRandomImage(rng);

        var first = detector.Detect(image, DetectConfidenceThreshold).TextRegions;
        var second = detector.Detect(image, DetectConfidenceThreshold).TextRegions;

        Assert.Equal(first.Count, second.Count);
        for (int i = 0; i < first.Count; i++)
        {
            Assert.Equal(ToD(first[i].Confidence), ToD(second[i].Confidence), 10);

            var (x1, y1, x2, y2) = first[i].Box.ToXYXY();
            var (u1, v1, u2, v2) = second[i].Box.ToXYXY();
            Assert.Equal(x1, u1, 8);
            Assert.Equal(y1, v1, 8);
            Assert.Equal(x2, u2, 8);
            Assert.Equal(y2, v2, 8);
        }
    }
}

/// <summary>Default-precision alias used by the generated fixtures.</summary>
public abstract class TextDetectionTestBase : TextDetectionTestBase<double> { }
