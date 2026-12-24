using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text.Json;
using System.Threading.Tasks;
using AiDotNet.ComputerVision.Detection.Backbones;
using AiDotNet.ComputerVision.Detection.TextDetection;
using AiDotNet.Enums;
using AiDotNet.ModelLoading;
using AiDotNet.Models.Options;
using AiDotNet.Models.Parameters;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.ComputerVision;

/// <summary>
/// DBNet against MMOCR's implementation, which is independent of the authors' own (tools/reference-data/dbnet_reference.py). Both sides fill every state-dict tensor from the
/// same formula by name; the maps, the training loss and its gradients for two sets of settings, several training steps and the
/// detections of a non-square image as rectangles and as polygons must then agree, and the published checkpoints must find the
/// same words in a drawn image. The polygon geometry is compared with OpenCV and Clipper on its own as well.
/// </summary>
public class DbnetReferenceTests
{
    private static readonly Lazy<JsonElement> Data = new(() =>
        JsonDocument.Parse(File.ReadAllText(PublishedDetectionCheckpoints.DataFile("dbnet_reference.json"))).RootElement);

    private static double[] Doubles(JsonElement e) => e.EnumerateArray().Select(v => v.GetDouble()).ToArray();

    private static int[] Ints(JsonElement e) => e.EnumerateArray().Select(v => v.GetInt32()).ToArray();

    private static int[] Ints(string name) => Ints(Data.Value.GetProperty(name));

    private static int Int(string name) => Data.Value.GetProperty(name).GetInt32();

    private static (int X, int Y)[] Points(JsonElement e)
    {
        var values = Ints(e);
        return Enumerable.Range(0, values.Length / 2).Select(i => (values[2 * i], values[(2 * i) + 1])).ToArray();
    }

    private static double Factor(string table, string name, double otherwise)
        => Data.Value.GetProperty(table).TryGetProperty(name, out var value) ? value.GetDouble() : otherwise;

    private static double[] Weights(string name, int[] shape)
    {
        // One-dimensional weights are normalization scales.
        string role = shape.Length == 1 && name.EndsWith(".weight", StringComparison.Ordinal)
            ? name.Substring(0, name.Length - "weight".Length) + "bn.weight"
            : name;
        double spread = Factor("spread", name, 1.0), shift = Factor("shift", name, 0.0);
        return YoloSegmentationReferenceTests.Weights(role, shape, Data.Value.GetProperty("gain").GetDouble()).Select(v => (v * spread) + shift).ToArray();
    }

    /// <summary>The reference's network, whose images of the size "input" are neither resized nor padded.</summary>
    private static DBNetOptions<double> Small() => new()
    {
        Backbone = BackboneType.ResNet18,
        ShortestSide = Ints("input")[0],
        LongestSide = Ints("input")[1],
        LearningRateDecaySteps = Int("total_steps"),
    };

    private static DBNet<double> Loaded(DBNetOptions<double> options)
    {
        var model = new DBNet<double>(options);
        model.LoadTorchWeights(TorchTensorSource.From((name, shape) => Weights(name, shape)));
        return model;
    }

    private static Tensor<double> Wave(int[] size, params double[] phases)
    {
        var image = new Tensor<double>(new[] { phases.Length, 3, size[0], size[1] });
        int count = 3 * size[0] * size[1];
        for (int b = 0; b < phases.Length; b++)
            for (int i = 0; i < count; i++) image[(b * count) + i] = 255.0 * (0.5 + (0.5 * Math.Sin((0.1 * i) + phases[b])));
        return image;
    }

    private static Tensor<double> Images(params double[] phases) => Wave(Ints("input"), phases);

    private static Tensor<double> Pixels()
    {
        var image = Wave(Ints("image"), 0.3);
        for (int i = 0; i < image.Length; i++) image[i] = Math.Round(image[i]);
        return image;
    }

    private static TextDetectionTrainingBatch Targets() => new(Data.Value.GetProperty("texts").EnumerateArray().Select(image =>
        image.EnumerateArray().Select(text => new TextPolygonTarget(text.EnumerateArray().Select(Doubles).Select(p => (p[0], p[1])).ToArray()))));

    private static void AssertClose(double expected, double actual, double tolerance, string what)
        => Assert.True(Math.Abs(expected - actual) <= tolerance * Math.Max(1.0, Math.Abs(expected)), $"{what}: reference {expected:R}, AiDotNet {actual:R}.");

    private static void AssertMaps(JsonElement expected, DBNet<double> model, double tolerance, string what)
    {
        int stride = Int("stride");
        var sampled = model.Predict(Images(0.3)).ToArray().Where((_, i) => i % stride == 0).ToArray();
        var reference = Doubles(expected);
        Assert.Equal(reference.Length, sampled.Length);
        for (int i = 0; i < reference.Length; i++) AssertClose(reference[i], sampled[i], tolerance, $"{what}, value {i}");
    }

    /// <summary>Compares the regions in order. A polygon may start at another corner.</summary>
    private static void AssertRegions(JsonElement expected, IReadOnlyList<TextRegion<double>> actual, double tolerance)
    {
        for (int i = 0; i < expected.GetArrayLength(); i++)
        {
            var row = Doubles(expected[i]);
            var corners = Enumerable.Range(0, row.Length / 2).Select(k => (X: row[(2 * k) + 1], Y: row[(2 * k) + 2])).ToArray();
            var polygon = actual[i].Polygon;
            AssertClose(row[0], actual[i].Confidence, tolerance, $"region {i}, confidence");
            Assert.Equal(corners.Length, polygon.Count);
            double Distance((double X, double Y) a, (double X, double Y) b) => Math.Max(Math.Abs(a.X - b.X), Math.Abs(a.Y - b.Y));
            Assert.All(corners, corner => Assert.True(polygon.Min(p => Distance(p, corner)) <= tolerance * 100, $"region {i} has no corner at {corner}."));
            Assert.All(polygon, corner => Assert.True(corners.Min(p => Distance(p, corner)) <= tolerance * 100, $"region {i} has a corner at {corner}."));
        }
    }

    [Fact]
    public void Maps_MatchTheReference()
    {
        using var model = Loaded(Small());
        AssertMaps(Data.Value.GetProperty("maps"), model, 1e-9, "maps");
    }

    [Theory]
    [InlineData("Default")]
    [InlineData("Weights")]
    public void LossAndGradients_MatchTheReference(string name)
    {
        var expected = Data.Value.GetProperty("losses").GetProperty(name);
        var options = Small();
        double Setting(string key) => expected.GetProperty("settings").GetProperty(key).GetDouble();
        if (name != "Default")
        {
            (options.ProbabilityLossWeight, options.ThresholdLossWeight, options.BinaryLossWeight) = (Setting("probability"), Setting("threshold"), Setting("binary"));
            (options.ShrinkRatio, options.MinimumThreshold, options.MaximumThreshold) = (Setting("shrink"), Setting("minimum"), Setting("maximum"));
            (options.MinimumTextSize, options.NegativeRatio, options.BinarizationFactor) = (Setting("side"), Setting("ratio"), Setting("k"));
        }
        using var model = Loaded(options);
        model.SetTrainingMode(true);
        var parameters = model.GetParameterStateChunks().Where(c => c.Role == ParameterSlotRole.Trainable).Select(c => c.Tensor).ToArray();
        var size = Ints("input");

        using var tape = new GradientTape<double>();
        var loss = model.TrainingLoss(Images(0.3, 1.1), Targets(), size[1], size[0]);
        var gradients = tape.ComputeGradients(loss, sources: parameters);

        // The reference keeps its targets in single precision.
        AssertClose(expected.GetProperty("loss").GetDouble(), loss[0], 1e-7, "loss");
        double absolute = 0, square = 0, weighted = 0;
        foreach (var parameter in parameters)
        {
            var gradient = gradients[parameter];
            for (int i = 0; i < parameter.Length; i++)
            {
                absolute += Math.Abs(gradient[i]);
                square += gradient[i] * gradient[i];
                weighted += gradient[i] * parameter[i];
            }
        }
        AssertClose(expected.GetProperty("gradient_abs_sum").GetDouble(), absolute, 1e-7, "sum of the gradients' sizes");
        AssertClose(expected.GetProperty("gradient_square_sum").GetDouble(), square, 1e-7, "sum of the gradients' squares");
        AssertClose(expected.GetProperty("gradient_weight_sum").GetDouble(), weighted, 1e-7, "sum of the gradients times the weights");
    }

    [Fact]
    public void Training_MatchesTheReferenceStepByStep()
    {
        var expected = Data.Value.GetProperty("training");
        using var model = Loaded(Small());
        int step = 0;
        foreach (double loss in Doubles(expected.GetProperty("losses")))
        {
            model.TrainTextDetections(Images(0.3, 1.1), Targets());
            AssertClose(loss, model.GetLastLoss(), 1e-6, $"loss of step {++step}");
        }
        AssertMaps(expected.GetProperty("maps"), model, 1e-5, "maps after training");
    }

    [Theory]
    [InlineData("quad")]
    [InlineData("poly")]
    public void Detect_OnANonSquareImage_MatchesTheReference(string form)
    {
        var expected = Data.Value.GetProperty("detections").GetProperty(form);
        DBNetOptions<double> Options() => new()
        {
            Backbone = BackboneType.ResNet18, ShortestSide = Int("short"), LongestSide = Int("long"), ReturnPolygons = form == "poly", MaxDetections = 5000,
        };
        using var model = Loaded(Options());

        var regions = model.Detect(Pixels()).TextRegions;

        Assert.Equal(expected.GetProperty("count").GetInt32(), regions.Count);
        AssertRegions(expected.GetProperty("first"), regions, 1e-6);
        var limited = Options();
        limited.MaxDetections = 1;
        using var first = Loaded(limited);
        Assert.Equal(regions[0].Polygon, Assert.Single(first.Detect(Pixels()).TextRegions).Polygon);
        double middle = regions[regions.Count / 2].Confidence;
        Assert.Equal(regions.Count(r => r.Confidence >= middle), model.Detect(Pixels(), middle).TextRegions.Count);
    }

    [Theory]
    [InlineData("Resnet18Icdar", "dbnet_resnet18_fpnc_1200e_icdar2015/")]
    [InlineData("Resnet50Icdar", "dbnet_resnet50_1200e_icdar2015/")]
    [InlineData("Resnet18Totaltext", "dbnet_resnet18_fpnc_1200e_totaltext/")]
    public async Task PublishedCheckpoint_FindsTheWordsTheReferenceFinds(string name, string folder)
    {
        var expected = Data.Value.GetProperty("published").GetProperty(name);
        string checkpoint = await PublishedDetectionCheckpoints.CheckpointAsync(
            "https://download.openmmlab.com/mmocr/textdet/dbnet/" + folder, "DBNET_CHECKPOINTS",
            expected.GetProperty("file").GetString() ?? string.Empty, expected.GetProperty("sha256").GetString() ?? string.Empty);
        // Only what the checkpoint's name says is set; for ResNet-50 that is nothing.
        using var model = new DBNet<double>(expected.GetProperty("depth").GetInt32() == 50
            ? new TextDetectionOptions<double>()
            : new DBNetOptions<double> { Backbone = BackboneType.ResNet18, ReturnPolygons = expected.GetProperty("form").GetString() == "poly" });
        await model.LoadWeightsAsync(checkpoint);

        // The image drawn for EAST: "Platform" is turned 14 degrees counterclockwise.
        using var drawn = JsonDocument.Parse(File.ReadAllText(PublishedDetectionCheckpoints.DataFile("east_reference.json")));
        var source = drawn.RootElement.GetProperty("published");
        int[] size = Ints(source.GetProperty("image"));
        byte[] gray = Convert.FromBase64String(source.GetProperty("gray").GetString() ?? string.Empty);
        var image = new Tensor<double>(new[] { 1, 3, size[0], size[1] });
        for (int i = 0; i < image.Length; i++) image[i] = gray[i % gray.Length];

        var regions = model.Detect(image).TextRegions;

        Assert.Equal(expected.GetProperty("detections").GetArrayLength(), regions.Count);
        AssertRegions(expected.GetProperty("detections"), regions, 1e-4);
        if (name == "Resnet50Icdar") Assert.Contains(regions, r => Math.Abs(r.RotationAngle + 14) < 2);
    }

    [Fact]
    public void Contours_MatchOpenCv()
    {
        foreach (var mask in Data.Value.GetProperty("geometry").GetProperty("masks").EnumerateArray())
        {
            int[] size = Ints(mask.GetProperty("size"));
            var pixels = (mask.GetProperty("mask").GetString() ?? string.Empty).Select(c => c == '1').ToArray();
            var borders = mask.GetProperty("borders").EnumerateArray().ToArray();
            string Text(IEnumerable<(int X, int Y)> points) => string.Join(" ", points);

            var contours = TextContourGeometry.Contours(pixels, size[0], size[1]);

            Assert.Equal(borders.Select(b => Text(Points(b.GetProperty("contour")))).OrderBy(t => t, StringComparer.Ordinal),
                contours.Select(Text).OrderBy(t => t, StringComparer.Ordinal));
            foreach (var border in borders)
            {
                var contour = Points(border.GetProperty("contour"));
                var simple = TextContourGeometry.Simplify(contour, 0.03 * TextContourGeometry.Perimeter(contour));
                Assert.Equal(Points(border.GetProperty("simple")), simple);
                AssertFilled(border, TextContourGeometry.Fill(simple, 0, 0, size[1], size[0]));
            }
        }
    }

    [Fact]
    public void Outlines_MatchClipper()
    {
        int[] size = Ints("input");
        foreach (var outline in Data.Value.GetProperty("geometry").GetProperty("outlines").EnumerateArray())
        {
            var found = TextContourGeometry.Outline(Points(outline.GetProperty("polygon")), outline.GetProperty("distance").GetDouble());
            Assert.Equal(outline.GetProperty("paths").GetInt32() == 1, found is not null);
            if (found is not null) AssertFilled(outline, TextContourGeometry.Fill(found, 0, 0, size[1], size[0]));
        }
    }

    private static void AssertFilled(JsonElement expected, bool[] filled)
    {
        Assert.Equal(expected.GetProperty("filled").GetInt32(), filled.Count(f => f));
        Assert.Equal(expected.GetProperty("filled_moment").GetInt32(), filled.Select((f, i) => f ? i : 0).Sum());
    }

    [Fact]
    public void Defaults_AreThePublishedOnes()
    {
        var s = DBNetSettings.Create(new TextDetectionOptions<double>());
        Assert.Equal((ResNetVariant.ResNet50, 256, 50.0, 736, 1333), (s.ResNet, s.Channels, s.Factor, s.ShortestSide, s.LongestSide));
        Assert.Equal(new[] { 123.675, 116.28, 103.53 }, s.Mean);
        Assert.Equal(new[] { 58.395, 57.12, 57.375 }, s.Deviation);
        Assert.Equal((0.3, 1.5, 0.01, false, 5.0), (s.MapThreshold, s.UnclipRatio, s.Tolerance, s.Polygons, s.MinimumTextWidth));
        Assert.Equal((0.4, 0.3, 0.7, 8.0, 3.0), (s.ShrinkRatio, s.MinimumThreshold, s.MaximumThreshold, s.MinimumTextSize, s.NegativeRatio));
        Assert.Equal((5.0, 10.0, 1.0), (s.ProbabilityWeight, s.ThresholdWeight, s.BinaryWeight));
        Assert.Equal((0.007, 0.9, 0.0001, 100000, 0.9, 1e-7), (s.LearningRate, s.Momentum, s.WeightDecay, s.DecaySteps, s.DecayPower, s.MinimumLearningRate));
        using var model = new DBNet<double>(new DBNetOptions<double> { Backbone = BackboneType.ResNet18 });
        Assert.Equal(0.3, model.ConfidenceThreshold);
    }

    [Fact]
    public void Options_ChangeWhatTheySay()
    {
        var image = Images(0.3);
        double[] standard;
        int found;
        using (var model = Loaded(Small()))
        {
            standard = model.Predict(image).ToArray();
            found = model.Detect(image).TextRegions.Count;
        }
        void AssertChanged(Action<DBNetOptions<double>> configure, Func<DBNet<double>, bool> changed)
        {
            var options = Small();
            configure(options);
            using var model = Loaded(options);
            Assert.True(changed(model));
        }

        bool Maps(DBNet<double> model) => !model.Predict(image).ToArray().SequenceEqual(standard);
        AssertChanged(o => o.Mean = new[] { 100.0, 116, 103 }, Maps);
        AssertChanged(o => o.StandardDeviation = new[] { 58.0, 57, 40 }, Maps);
        AssertChanged(o => o.BinarizationFactor = 10, Maps);
        AssertChanged(o => o.InputSize = new[] { 96, 64 }, Maps);
        AssertChanged(o => (o.ShortestSide, o.LongestSide) = (96, 144), model => model.Predict(image).Length == 3 * 96 * 160);
        AssertChanged(o => o.MapThreshold = 0.999, model => model.Detect(image).TextRegions.Count != found);
        AssertChanged(o => o.MinimumTextWidth = 40, model => model.Detect(image).TextRegions.Count < found);
        AssertChanged(o => o.SimplificationTolerance = 0.2, model => model.Detect(image).TextRegions.Count != found);
        AssertChanged(o => (o.UnclipRatio, o.MinimumTextWidth) = (4, 5), model => model.Detect(image).TextRegions.Count > found);

        foreach (var options in new[]
                 {
                     new DBNetOptions<double> { InputSize = new[] { 64, 96 }, Backbone = BackboneType.ResNet34, PyramidChannels = 32 },
                     new DBNetOptions<double> { InputSize = new[] { 64, 96 }, PyramidChannels = 64, LearningRate = 1e-3, Momentum = 0, WeightDecay = 0 },
                 })
        {
            using var model = new DBNet<double>(options);
            model.TrainTextDetections(image, new TextDetectionTrainingBatch(new[] { new[] { TextPolygonTarget.FromBox(8, 8, 80, 48) } }));
            Assert.InRange(model.GetLastLoss(), 1e-6, 1e6);
        }
    }

    [Theory]
    [InlineData(0.02, 0.9, 0.0001, 0.9)]
    [InlineData(0.007, 0.0, 0.0001, 0.9)]
    [InlineData(0.007, 0.9, 0.1, 0.9)]
    [InlineData(0.007, 0.9, 0.0001, 3.0)]
    public void OptimizerSettings_ChangeTheTraining(double rate, double momentum, double decay, double power)
    {
        double Last(DBNetOptions<double> options)
        {
            using var model = Loaded(options);
            for (int step = 0; step < 3; step++) model.TrainTextDetections(Images(0.3, 1.1), Targets());
            return model.GetLastLoss();
        }

        var changed = Small();
        (changed.LearningRate, changed.Momentum, changed.WeightDecay, changed.LearningRateDecayPower) = (rate, momentum, decay, power);
        Assert.NotEqual(Last(Small()), Last(changed));
    }

    [Fact]
    public void ABatchWithoutText_HasAFiniteLoss()
    {
        using var model = Loaded(Small());
        model.TrainTextDetections(Images(0.3), new TextDetectionTrainingBatch(new[] { Array.Empty<TextPolygonTarget>() }));
        // Without a text pixel, no other counts either, and there is no border to learn; the Dice loss of the binary map is left.
        Assert.Equal(1.0, model.GetLastLoss(), 9);
    }

    [Fact]
    public async Task LoadedWeights_SurviveCopyingSavingAndTheBuilder()
    {
        using var model = Loaded(Small());
        model.TrainTextDetections(Images(0.3, 1.1), Targets());
        var input = Images(0.3);
        var expected = model.Predict(input).ToArray();
        Assert.Equal(expected, Assert.IsType<DBNet<double>>(model.DeepCopy()).Predict(input).ToArray());
        Assert.Equal(expected, Assert.IsType<DBNet<double>>(model.Clone()).Predict(input).ToArray());

        string path = Path.Combine(Path.GetTempPath(), Guid.NewGuid().ToString("N") + ".weights");
        try
        {
            model.SaveWeights(path);
            using var loaded = new DBNet<double>(Small());
            await loaded.LoadWeightsAsync(path);
            Assert.Equal(expected, loaded.Predict(input).ToArray());

            // Another layout and earlier versions are refused by name, not misread.
            using var other = new DBNet<double>(new DBNetOptions<double> { Backbone = BackboneType.ResNet18, PyramidChannels = 64 });
            Assert.Contains("256 pyramid channels", (await Assert.ThrowsAsync<InvalidDataException>(() => other.LoadWeightsAsync(path))).Message);
            byte[] bytes = File.ReadAllBytes(path);
            foreach (var (version, writer) in new[] { (1, "0.232.0 or earlier"), (2, "0.233.0 or later") })
            {
                bytes[4] = (byte)version;
                File.WriteAllBytes(path, bytes);
                Assert.Contains($"version {version}, written by AiDotNet {writer}",
                    (await Assert.ThrowsAsync<InvalidDataException>(() => loaded.LoadWeightsAsync(path))).Message);
            }
            Assert.Equal(expected, loaded.Predict(input).ToArray());
        }
        finally
        {
            File.Delete(path);
        }

        var result = new AiModelBuilder<double, Tensor<double>, Tensor<double>>().ConfigureModel(model).BuildForInference();
        Assert.Equal(expected, result.Predict(input).ToArray());
        var restored = new AiDotNet.Models.Results.AiModelResult<double, Tensor<double>, Tensor<double>>();
        restored.Deserialize(result.Serialize());
        Assert.Equal(expected, restored.Predict(input).ToArray());
    }

    [Fact]
    public void InvalidSettings_AreRefused()
    {
        AssertRefused<ArgumentOutOfRangeException>(o => o.PyramidChannels = 30);
        AssertRefused<ArgumentOutOfRangeException>(o => o.BinarizationFactor = 0);
        AssertRefused<ArgumentOutOfRangeException>(o => o.ShortestSide = 0);
        AssertRefused<ArgumentOutOfRangeException>(o => o.MapThreshold = 1.1);
        AssertRefused<ArgumentOutOfRangeException>(o => o.ConfidenceThreshold = -0.1);
        AssertRefused<ArgumentOutOfRangeException>(o => o.UnclipRatio = double.NaN);
        AssertRefused<ArgumentOutOfRangeException>(o => o.UnclipRatio = 0);
        AssertRefused<ArgumentOutOfRangeException>(o => o.SimplificationTolerance = -1);
        AssertRefused<ArgumentOutOfRangeException>(o => o.MinimumTextWidth = -1);
        AssertRefused<ArgumentOutOfRangeException>(o => o.ShrinkRatio = 1);
        AssertRefused<ArgumentOutOfRangeException>(o => o.ShrinkRatio = 0);
        AssertRefused<ArgumentOutOfRangeException>(o => o.MinimumTextSize = double.PositiveInfinity);
        AssertRefused<ArgumentOutOfRangeException>(o => o.NegativeRatio = 0);
        AssertRefused<ArgumentOutOfRangeException>(o => o.ThresholdLossWeight = -1);
        AssertRefused<ArgumentOutOfRangeException>(o => o.LearningRate = 0);
        AssertRefused<ArgumentOutOfRangeException>(o => o.Momentum = 1);
        AssertRefused<ArgumentOutOfRangeException>(o => o.LearningRateDecaySteps = 0);
        AssertRefused<ArgumentOutOfRangeException>(o => o.StandardDeviation = new[] { 1.0, 0, 1 });
        AssertRefused<ArgumentException>(o => o.Mean = new[] { 0.5 });
        AssertRefused<ArgumentException>(o => o.LongestSide = 500);
        AssertRefused<ArgumentException>(o => o.MinimumThreshold = 0.7);
        AssertRefused<ArgumentException>(o => o.MinimumLearningRate = 0.01);
        AssertRefused<ArgumentException>(o => o.Backbone = BackboneType.CSPDarknet);
        using var model = new DBNet<double>(new DBNetOptions<double> { Backbone = BackboneType.ResNet18, InputSize = new[] { 60, 64 } });
        Assert.Throws<ArgumentException>(() => model.Predict(Images(0.3)));
    }

    private static void AssertRefused<TException>(Action<DBNetOptions<double>> configure) where TException : Exception
    {
        var options = new DBNetOptions<double>();
        configure(options);
        Assert.Throws<TException>(() => new DBNet<double>(options));
    }
}
