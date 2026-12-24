using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text.Json;
using System.Threading.Tasks;
using AiDotNet.ComputerVision.Detection.TextDetection;
using AiDotNet.ComputerVision.OCR.EndToEnd;
using AiDotNet.Enums;
using AiDotNet.Metrics;
using AiDotNet.ModelLoading;
using AiDotNet.Models.Options;
using AiDotNet.Models.Parameters;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.ModelFamilyTests.Base;
using Xunit;

namespace AiDotNet.Tests.ComputerVision;

/// <summary>
/// ABCNet against a network put together from the paper and torchvision (tools/reference-data/abcnet_reference.py). The authors' code may
/// not be used commercially, so this is no comparison with it. Both sides fill every state-dict tensor from the same formula by name; the
/// outputs, the matched locations, the losses and their gradients for several sets of settings, several training steps and the texts found
/// in a non-square image must then agree.
/// </summary>
public class AbcNetReferenceTests
{
    private static readonly Lazy<JsonElement> Data = new(() =>
        JsonDocument.Parse(File.ReadAllText(PublishedDetectionCheckpoints.DataFile("abcnet_reference.json"))).RootElement);

    private static double[] Doubles(JsonElement e) => e.EnumerateArray().Select(v => v.GetDouble()).ToArray();

    private static int[] Ints(string name) => Data.Value.GetProperty(name).EnumerateArray().Select(v => v.GetInt32()).ToArray();

    private static int Int(string name) => Data.Value.GetProperty(name).GetInt32();

    private static double Factor(JsonElement table, string name, double otherwise)
        => table.TryGetProperty(name, out var factor) ? factor.GetDouble() : otherwise;

    private static double[] Weights(string name, int[] shape)
    {
        var values = Weights(Data.Value, string.Empty, name, shape);
        if (name != "head.regression_head.bezier.bias") return values;
        return values.Zip(Doubles(Data.Value.GetProperty("curve_shift")), (value, more) => value + more).ToArray();
    }

    // The reference's fill() with the gain, the spreads and the shifts of one part of its data.
    private static double[] Weights(JsonElement part, string salt, string name, int[] shape)
    {
        // One-dimensional weights are normalization scales.
        string role = shape.Length == 1 && name.EndsWith(".weight", StringComparison.Ordinal)
            ? name.Substring(0, name.Length - "weight".Length) + "bn.weight"
            : name;
        double spread = Factor(part.GetProperty("spread"), name, 1.0), shift = Factor(part.GetProperty("shift"), name, 0.0);
        return YoloSegmentationReferenceTests.Weights(salt + role, shape, part.GetProperty("gain").GetDouble()).Select(v => (v * spread) + shift).ToArray();
    }

    /// <summary>The reference's settings.</summary>
    private static ABCNetOptions<double> Small() => new()
    {
        Backbone = BackboneType.ResNet18,
        FeatureChannels = Int("channels"),
        RecognitionHiddenSize = Int("hidden"),
        Characters = Data.Value.GetProperty("characters").GetString(),
        BezierSampleHeight = Ints("sample")[0],
        BezierSampleWidth = Ints("sample")[1],
        ShortestSide = Ints("input")[0],
        LongestSide = Ints("input")[1],
        LearningRateMilestones = Ints("milestones"),
        MaxDetections = 1000,
    };

    private static ABCNet<double> Loaded(ABCNetOptions<double> options)
    {
        var model = new ABCNet<double>(options);
        model.LoadTorchWeights(TorchTensorSource.From(Weights));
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

    private static (double X, double Y)[] Points(JsonElement e) => e.EnumerateArray().Select(Doubles).Select(p => (p[0], p[1])).ToArray();

    private static TextDetectionTrainingBatch Targets() => new(Data.Value.GetProperty("texts").EnumerateArray().Select(image => image.EnumerateArray()
        .Select(text => new TextPolygonTarget(Points(text.GetProperty("points")), text.GetProperty("text").GetString())).ToList()));

    private static TextDetectionTrainingBatch Nothing() => new(new[] { Array.Empty<TextPolygonTarget>(), Array.Empty<TextPolygonTarget>() });

    private static void AssertClose(double expected, double actual, double tolerance, string what)
        => Assert.True(Math.Abs(expected - actual) <= tolerance * Math.Max(1.0, Math.Abs(expected)), $"{what}: reference {expected:R}, AiDotNet {actual:R}.");

    private static void AssertSampled(JsonElement expected, IEnumerable<double> actual, double tolerance, string what)
    {
        int stride = Int("stride");
        var sampled = actual.Where((_, i) => i % stride == 0).ToArray();
        var reference = Doubles(expected);
        Assert.Equal(reference.Length, sampled.Length);
        for (int i = 0; i < reference.Length; i++) AssertClose(reference[i], sampled[i], tolerance, $"{what}, value {i}");
    }

    [Fact]
    public void Outputs_MatchTheReference()
    {
        var expected = Data.Value.GetProperty("network");
        using var model = Loaded(Small());

        var output = model.Predict(Images(0.3)).ToArray();

        Assert.Equal(expected.GetProperty("sizes").EnumerateArray().Sum(v => v.GetInt32()), output.Length);
        AssertSampled(expected.GetProperty("values"), output, 1e-9, "outputs");
    }

    [Fact]
    public void ControlPoints_AreTheReferencesLeastSquaresFit()
    {
        foreach (var row in Data.Value.GetProperty("curves").EnumerateArray())
        {
            var polygon = Points(row[0]);
            var expected = Doubles(row[1]);

            var points = AbcTargets.ControlPoints(polygon).SelectMany(p => new[] { p.X, p.Y }).ToArray();

            Assert.Equal(expected.Length, points.Length);
            for (int i = 0; i < expected.Length; i++) AssertClose(expected[i], points[i], 1e-6, $"polygon of {polygon.Length} points, coordinate {i}");
        }
    }

    private static ABCNetOptions<double> LossOptions(JsonElement settings)
    {
        double? Setting(string key) => settings.TryGetProperty(key, out var value) ? value.GetDouble() : null;
        var options = Small();
        (options.CenterSamplingRadius, options.FocalAlpha, options.FocalGamma) = (Setting("radius"), Setting("alpha"), Setting("gamma"));
        (options.BezierLossWeight, options.BezierLossBeta, options.RecognitionLossWeight) = (Setting("curve_weight"), Setting("beta"), Setting("recognition_weight"));
        return options;
    }

    [Theory]
    [InlineData("Default")]
    [InlineData("Settings")]
    [InlineData("DetectorAlone")]
    [InlineData("NoText")]
    public void MatchesLossAndGradients_MatchTheReference(string name)
    {
        var expected = Data.Value.GetProperty("losses").GetProperty(name);
        var options = LossOptions(expected.GetProperty("settings"));
        var targets = name == "NoText" ? Nothing() : Targets();
        var size = Ints("input");
        var settings = ABCNetSettings.Create(options);
        var locations = AbcTargets.Locations(size[0], size[1]);
        for (int b = 0; b < targets.ImageCount; b++)
            Assert.Equal(expected.GetProperty("matches")[b].EnumerateArray().Select(v => v.GetInt32()),
                AbcTargets.Match(locations, AbcTargets.Texts(targets[b], 1, 1, settings), settings.Radius));

        using var model = Loaded(options);
        model.SetTrainingMode(true);
        var parameters = model.GetParameterStateChunks().Where(c => c.Role == ParameterSlotRole.Trainable).Select(c => c.Tensor).ToArray();
        using var tape = new GradientTape<double>();
        var loss = model.TrainingLoss(Images(0.3, 1.1), targets, size[1], size[0]);
        var gradients = tape.ComputeGradients(loss, sources: parameters);

        AssertClose(expected.GetProperty("loss").GetDouble(), loss[0], 1e-6, "loss");
        double absolute = 0, square = 0, weighted = 0;
        foreach (var parameter in parameters)
        {
            // Without texts, or without a weight for the reading, some parameters take no part in the loss.
            if (!gradients.TryGetValue(parameter, out var gradient)) continue;
            for (int i = 0; i < parameter.Length; i++)
            {
                absolute += Math.Abs(gradient[i]);
                square += gradient[i] * gradient[i];
                weighted += gradient[i] * parameter[i];
            }
        }
        AssertClose(expected.GetProperty("gradient_abs_sum").GetDouble(), absolute, 1e-6, "sum of the gradients' sizes");
        AssertClose(expected.GetProperty("gradient_square_sum").GetDouble(), square, 1e-6, "sum of the gradients' squares");
        AssertClose(expected.GetProperty("gradient_weight_sum").GetDouble(), weighted, 1e-6, "sum of the gradients times the weights");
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
            AssertClose(loss, model.GetLastLoss(), 1e-5, $"loss of step {++step}");
        }
        AssertSampled(expected.GetProperty("values"), model.Predict(Images(0.3)).ToArray(), 1e-4, "outputs after training");
    }

    /// <summary>
    /// The shared overfit test's image, from the same weights as the reference. Training from random weights magnifies rounding: in the
    /// reference, weights changed by 1e-10 of themselves move the loss by less than 1e-6 during the first 10 steps and by several percent
    /// after 20. The losses are therefore compared over these 10 steps. After all steps both must have found the two words and nothing
    /// else, which the reference also does from the changed weights. What it reads by then still changes from step to step;
    /// <see cref="Detect_OnANonSquareImage_FindsAndReadsTheReferencesTexts"/> compares the reading.
    /// </summary>
    [Fact]
    public void LearningTwoWords_FollowsTheReferencesLossesAndFindsTheSameWords()
    {
        var expected = Data.Value.GetProperty("learning");
        int side = expected.GetProperty("side").GetInt32();
        var options = new ABCNetOptions<double>
        {
            Backbone = BackboneType.ResNet18,
            FeatureChannels = expected.GetProperty("channels").GetInt32(),
            RecognitionHiddenSize = expected.GetProperty("hidden").GetInt32(),
            Characters = expected.GetProperty("characters").GetString(),
            InputSize = new[] { side, side },
        };
        using var model = new ABCNet<double>(options);
        string salt = expected.GetProperty("salt").GetString() ?? string.Empty;
        model.LoadTorchWeights(TorchTensorSource.From((name, shape) => Weights(expected, salt, name, shape)));
        var image = new Tensor<double>(new[] { 1, 3, side, side });
        var boxes = new[] { SyntheticTextImages.Draw(image, 0, "HI", 6, 6, 3, 255), SyntheticTextImages.Draw(image, 0, "TEL", 8, 38, 3, 255) };
        var words = new TextDetectionTrainingBatch(new[]
        {
            boxes.Select((b, i) => new TextPolygonTarget(
                new[] { (b.Left, b.Top), (b.Right, b.Top), (b.Right, b.Bottom), (b.Left, b.Bottom) }, i == 0 ? "HI" : "TEL")).ToArray(),
        });

        var losses = Doubles(expected.GetProperty("losses"));
        for (int step = 0; step < losses.Length; step++)
        {
            model.TrainTextDetections(image, words);
            if (step < 10) AssertClose(losses[step], model.GetLastLoss(), 1e-6, $"loss of step {step + 1}");
        }

        double HMean(List<TextRegion<double>> found) => new TextDetectionMetrics<double>().Evaluate(new[] { found }, new[]
        {
            boxes.Select(b => TextRegion<double>.FromPolygon(new List<(double X, double Y)>
            {
                (b.Left, b.Top), (b.Right, b.Top), (b.Right, b.Bottom), (b.Left, b.Bottom),
            }, 1.0)).ToList(),
        }).HMean;
        var reference = expected.GetProperty("found").EnumerateArray().Select(text => Doubles(text.GetProperty("points")))
            .Select(p => TextRegion<double>.FromPolygon(new List<(double X, double Y)>
            {
                (p[0], p[1]), (p[6], p[7]), (p[14], p[15]), (p[8], p[9]),
            }, 1.0)).ToList();
        Assert.Equal(1.0, HMean(reference));
        Assert.Equal(1.0, HMean(model.Detect(image).TextRegions));
    }

    private static ABCNetOptions<double> DetectionOptions(JsonElement settings)
    {
        var options = Small();
        if (settings.TryGetProperty("threshold", out var threshold)) options.ConfidenceThreshold = threshold.GetDouble();
        if (settings.TryGetProperty("overlap", out var overlap)) options.NmsThreshold = overlap.GetDouble();
        if (settings.TryGetProperty("candidates", out var candidates)) options.CandidatesPerLevel = candidates.GetInt32();
        if (settings.TryGetProperty("limit", out var limit)) options.MaxDetections = limit.GetInt32();
        return options;
    }

    [Theory]
    [InlineData("Default")]
    [InlineData("Threshold")]
    [InlineData("Overlap")]
    [InlineData("Candidates")]
    [InlineData("Limit")]
    public void Detect_OnANonSquareImage_FindsAndReadsTheReferencesTexts(string name)
    {
        var expected = Data.Value.GetProperty("detections").GetProperty(name);
        using var model = Loaded(DetectionOptions(expected.GetProperty("settings")));

        var regions = model.Detect(Wave(Ints("image"), 0.3)).TextRegions;

        Assert.Equal(expected.GetProperty("count").GetInt32(), regions.Count);
        int index = 0;
        foreach (var text in expected.GetProperty("first").EnumerateArray())
        {
            var region = regions[index++];
            AssertClose(text.GetProperty("score").GetDouble(), region.Confidence, 1e-6, $"text {index}, confidence");
            Assert.Equal(text.GetProperty("text").GetString(), region.Text);
            var points = (region.ControlPoints ?? Array.Empty<(double X, double Y)>()).SelectMany(p => new[] { p.X, p.Y }).ToArray();
            var reference = Doubles(text.GetProperty("points"));
            Assert.Equal(reference.Length, points.Length);
            for (int i = 0; i < reference.Length; i++) AssertClose(reference[i], points[i], 1e-5, $"text {index}, coordinate {i}");
            // The outline runs along the upper curve and back along the lower one.
            Assert.Equal(20, region.Polygon.Count);
            AssertClose(reference[0], region.Polygon[0].X, 1e-5, $"text {index}, start of the outline");
            AssertClose(reference[8], region.Polygon[19].X, 1e-5, $"text {index}, end of the outline");
        }
    }

    [Fact]
    public void Decoding_MergesRepetitionsBeforeItDropsTheBlanks()
    {
        var settings = ABCNetSettings.Create(new ABCNetOptions<double> { Characters = "HELO" });
        string Decode(params int[] columns)
        {
            var scores = new double[columns.Length * settings.Classes];
            for (int i = 0; i < columns.Length; i++) scores[(i * settings.Classes) + columns[i]] = 1.0;
            return ABCNet<double>.Decode(scores, 0, columns.Length, settings);
        }

        int blank = settings.Blank, other = settings.Other;
        Assert.Equal("HELLO", Decode(0, 0, 1, 2, 2, blank, 2, 3, 3));
        Assert.Equal("HELO", Decode(0, 1, 2, 2, 3));
        Assert.Equal("", Decode(blank, blank, blank));
        Assert.Equal("H\uFFFD", Decode(0, other, other));
    }

    [Fact]
    public void Defaults_AreThePapersAndFcoss()
    {
        var s = ABCNetSettings.Create(new TextDetectionOptions<double>());
        Assert.Equal((95, 256, 256, 8, 32, 10), (s.Characters.Length, s.Channels, s.Hidden, s.SampleHeight, s.SampleWidth, s.PointsPerCurve));
        Assert.Equal(new[] { 123.675, 116.28, 103.53 }, s.Mean);
        Assert.Equal(new[] { 58.395, 57.12, 57.375 }, s.Deviation);
        Assert.Equal((800, 1333, 0.6, 1000), (s.ShortestSide, s.LongestSide, s.NmsThreshold, s.Candidates));
        Assert.Equal((1.5, 0.25, 2.0, 1.0, 1.0, 1.0), (s.Radius, s.Alpha, s.Gamma, s.BezierWeight, s.BezierBeta, s.RecognitionWeight));
        Assert.Equal((0.01, 0.1, 0.9, 1e-4), (s.LearningRate, s.DecayFactor, s.Momentum, s.WeightDecay));
        Assert.Equal(new[] { 70000, 120000 }, s.Milestones);
        using var model = Loaded(new ABCNetOptions<double> { Backbone = BackboneType.ResNet18, FeatureChannels = 32, RecognitionHiddenSize = 16 });
        Assert.Equal(0.2, model.ConfidenceThreshold);
    }

    [Fact]
    public void EveryNetworkOption_ChangesTheResult()
    {
        var image = Wave(Ints("image"), 0.3);
        using var usual = Loaded(Small());
        var standard = usual.Predict(image).ToArray();
        string Read(ABCNet<double> model) => string.Join("|", model.Detect(image).TextRegions.Select(r => r.Text));
        string words = Read(usual);

        void AssertChanged(Action<ABCNetOptions<double>> configure, Func<ABCNet<double>, bool> changed)
        {
            var options = Small();
            configure(options);
            using var model = Loaded(options);
            Assert.True(changed(model));
        }

        bool Outputs(ABCNet<double> model) => !model.Predict(image).ToArray().SequenceEqual(standard);
        AssertChanged(o => o.Mean = new[] { 100.0, 116, 103 }, Outputs);
        AssertChanged(o => o.StandardDeviation = new[] { 58.0, 57, 40 }, Outputs);
        AssertChanged(o => o.InputSize = new[] { 96, 64 }, Outputs);
        AssertChanged(o => o.ShortestSide = 96, Outputs);
        AssertChanged(o => (o.ShortestSide, o.LongestSide) = (96, 96), Outputs);
        AssertChanged(o => o.FeatureChannels = 64, Outputs);
        AssertChanged(o => o.Backbone = BackboneType.ResNet34, Outputs);
        AssertChanged(o => o.RecognitionHiddenSize = 24, model => Read(model) != words);
        AssertChanged(o => o.Characters = "ABCDEF", model => Read(model) != words);
        AssertChanged(o => o.BezierSampleHeight = 12, model => Read(model) != words);
        AssertChanged(o => o.BezierSampleWidth = 20, model => Read(model) != words);
        AssertChanged(o => o.PointsPerCurve = 4, model => model.Detect(image).TextRegions.All(r => r.Polygon.Count == 8));
    }

    public static IEnumerable<object[]> TrainingSettings()
        => new[] { "LearningRate", "LearningRateMilestones", "LearningRateDecayFactor", "Momentum", "WeightDecay" }.Select(name => new object[] { name });

    [Theory]
    [MemberData(nameof(TrainingSettings))]
    public void TrainingSettings_ChangeTheTraining(string name)
    {
        static ABCNetOptions<double> Options()
        {
            var options = Small();
            options.LearningRateMilestones = new[] { 1 };
            return options;
        }

        double Last(ABCNetOptions<double> options)
        {
            using var model = Loaded(options);
            for (int step = 0; step < 3; step++) model.TrainTextDetections(Images(0.3, 1.1), Targets());
            return model.GetLastLoss();
        }

        var changed = Options();
        if (name == "LearningRate") changed.LearningRate = 0.002;
        if (name == "LearningRateMilestones") changed.LearningRateMilestones = Array.Empty<int>();
        if (name == "LearningRateDecayFactor") changed.LearningRateDecayFactor = 0.5;
        if (name == "Momentum") changed.Momentum = 0.5;
        if (name == "WeightDecay") changed.WeightDecay = 0.05;
        Assert.NotEqual(Last(Options()), Last(changed));
    }

    [Fact]
    public void AnIgnoredText_IsNeitherLearnedNorBackground()
    {
        double Loss(params TextPolygonTarget[] texts)
        {
            using var model = Loaded(Small());
            model.SetTrainingMode(true);
            var size = Ints("input");
            return model.TrainingLoss(Images(0.3), new TextDetectionTrainingBatch(new[] { texts }), size[1], size[0])[0];
        }

        var size = Ints("input");
        var everything = new[] { (-1.0, -1.0), (size[1] + 1.0, -1.0), (size[1] + 1.0, size[0] + 1.0), (-1.0, size[0] + 1.0) };
        var word = new TextPolygonTarget(new[] { (20.0, 30.0), (140.0, 30.0), (140.0, 70.0), (20.0, 70.0) }, "HELLO");
        Assert.Equal(0.0, Loss(new TextPolygonTarget(everything, "HELLO", ignore: true)), 12);
        Assert.True(Loss() > 0);
        Assert.True(Loss(word, new TextPolygonTarget(everything, null, ignore: true)) < Loss(word));
    }

    [Fact]
    public void TextsTheModelCannotLearn_AreRefusedBeforeAnythingChanges()
    {
        using var model = Loaded(Small());
        var before = model.Predict(Images(0.3)).ToArray();
        void AssertRefused(string expected, params TextPolygonTarget[] texts)
        {
            var error = Assert.ThrowsAny<ArgumentException>(() => model.TrainTextDetections(Images(0.3), new TextDetectionTrainingBatch(new[] { texts })));
            Assert.Contains(expected, error.Message, StringComparison.Ordinal);
            Assert.Equal(before, model.Predict(Images(0.3)).ToArray());
        }

        // Fourteen columns hold at most seven equal letters, because CTC needs a blank between two of them.
        AssertRefused("BezierSampleWidth", TextPolygonTarget.FromBox(8, 8, 180, 60, "LLLLLLLL"));
        AssertRefused("as many points", new TextPolygonTarget(new[] { (10.0, 10.0), (60.0, 5.0), (110.0, 10.0), (110.0, 40.0), (10.0, 40.0) }, "HOT"));
    }

    [Fact]
    public async Task LoadedWeights_SurviveCopyingSavingAndTheBuilder()
    {
        using var model = Loaded(Small());
        model.TrainTextDetections(Images(0.3, 1.1), Targets());
        var input = Wave(Ints("image"), 0.3);
        string Everything(ABCNet<double> m) => string.Join(";", m.Predict(input).ToArray().Select(v => BitConverter.DoubleToInt64Bits(v)))
            + string.Join("|", m.Detect(input).TextRegions.Select(r => r.Text));
        string expected = Everything(model);
        Assert.Equal(expected, Everything(Assert.IsType<ABCNet<double>>(model.DeepCopy())));
        Assert.Equal(expected, Everything(Assert.IsType<ABCNet<double>>(model.Clone())));

        string path = Path.Combine(Path.GetTempPath(), "abcnet_" + Guid.NewGuid().ToString("N") + ".weights");
        try
        {
            model.SaveWeights(path);
            using var loaded = new ABCNet<double>(Small());
            await loaded.LoadWeightsAsync(path);
            Assert.Equal(expected, Everything(loaded));

            var others = Small();
            others.Characters = "XTOLEH";
            using var different = new ABCNet<double>(others);
            string before = Everything(different);
            var error = await Assert.ThrowsAsync<InvalidDataException>(() => different.LoadWeightsAsync(path));
            Assert.Contains("HELOTX", error.Message, StringComparison.Ordinal);
            Assert.Equal(before, Everything(different));

            var bytes = File.ReadAllBytes(path);
            bytes[4] = 9;
            File.WriteAllBytes(path, bytes);
            Assert.Contains("version 9", (await Assert.ThrowsAsync<InvalidDataException>(() => loaded.LoadWeightsAsync(path))).Message, StringComparison.Ordinal);
            Assert.Equal(expected, Everything(loaded));
        }
        finally
        {
            File.Delete(path);
        }

        var predictions = model.Predict(input).ToArray();
        var result = await new AiModelBuilder<double, Tensor<double>, Tensor<double>>().ConfigureModel(model).BuildAsync();
        Assert.Equal(predictions, result.Predict(input).ToArray());
    }

    [Fact]
    public void Validate_NamesTheSetting()
    {
        void AssertRefused(Action<ABCNetOptions<double>> configure, string setting)
        {
            var options = new ABCNetOptions<double>();
            configure(options);
            Assert.Contains(setting, Assert.ThrowsAny<ArgumentException>(options.Validate).Message, StringComparison.Ordinal);
            Assert.ThrowsAny<ArgumentException>(() => new ABCNet<double>(options));
        }

        AssertRefused(o => o.Characters = "", "Characters");
        AssertRefused(o => o.Characters = "ABA", "Characters");
        AssertRefused(o => o.FeatureChannels = 48, "FeatureChannels");
        AssertRefused(o => o.RecognitionHiddenSize = 0, "RecognitionHiddenSize");
        AssertRefused(o => o.BezierSampleHeight = 0, "BezierSampleHeight");
        AssertRefused(o => o.BezierSampleWidth = 0, "BezierSampleWidth");
        AssertRefused(o => o.PointsPerCurve = 1, "PointsPerCurve");
        AssertRefused(o => o.Mean = new[] { 1.0 }, "Mean");
        AssertRefused(o => o.StandardDeviation = new[] { 1.0, 0, 1 }, "StandardDeviation");
        AssertRefused(o => o.ShortestSide = 2000, "ShortestSide");
        AssertRefused(o => o.LongestSide = 0, "LongestSide");
        AssertRefused(o => o.NmsThreshold = 1.1, "NmsThreshold");
        AssertRefused(o => o.CandidatesPerLevel = 0, "CandidatesPerLevel");
        AssertRefused(o => o.ConfidenceThreshold = -0.1, "ConfidenceThreshold");
        AssertRefused(o => o.CenterSamplingRadius = 0, "CenterSamplingRadius");
        AssertRefused(o => o.FocalAlpha = double.NaN, "FocalAlpha");
        AssertRefused(o => o.FocalGamma = -1, "FocalGamma");
        AssertRefused(o => o.BezierLossWeight = double.PositiveInfinity, "BezierLossWeight");
        AssertRefused(o => o.BezierLossBeta = -1, "BezierLossBeta");
        AssertRefused(o => o.RecognitionLossWeight = -1, "RecognitionLossWeight");
        AssertRefused(o => o.LearningRate = 0, "LearningRate");
        AssertRefused(o => o.LearningRateMilestones = new[] { 5, 5 }, "LearningRateMilestones");
        AssertRefused(o => o.LearningRateDecayFactor = 0, "LearningRateDecayFactor");
        AssertRefused(o => o.Momentum = 1, "Momentum");
        AssertRefused(o => o.WeightDecay = -1, "WeightDecay");
        Assert.ThrowsAny<ArgumentException>(() => new ABCNet<double>(new ABCNetOptions<double> { Backbone = BackboneType.VGG16 }));
        var uneven = Small();
        uneven.InputSize = new[] { 60, 96 };
        using var model = new ABCNet<double>(uneven);
        Assert.Contains("multiples of 32", Assert.ThrowsAny<ArgumentException>(() => model.Detect(Images(0.3))).Message, StringComparison.Ordinal);
    }
}
