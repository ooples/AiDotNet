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
/// CRAFT against its authors' code, clovaai/CRAFT-pytorch for the network, the link refiner and the decoding, and EasyOCR's CRAFT
/// trainer for the targets, the loss and the weak supervision (tools/reference-data/craft_reference.py). Both sides fill every
/// state-dict tensor from the same formula by name; the maps, the loss and its gradients for several sets of settings, several training
/// steps and the detections of a non-square image must then agree, and the published checkpoints must find the same words in a drawn
/// image.
/// </summary>
public class CraftReferenceTests
{
    private static readonly Lazy<JsonElement> Data = new(() =>
        JsonDocument.Parse(File.ReadAllText(PublishedDetectionCheckpoints.DataFile("craft_reference.json"))).RootElement);

    private static double[] Doubles(JsonElement e) => e.EnumerateArray().Select(v => v.GetDouble()).ToArray();

    private static int[] Ints(string name) => Data.Value.GetProperty(name).EnumerateArray().Select(v => v.GetInt32()).ToArray();

    private static int Int(string name) => Data.Value.GetProperty(name).GetInt32();

    private static double Factor(string table, string name, double otherwise)
        => Data.Value.GetProperty(table).TryGetProperty(name, out var factor) ? factor.GetDouble() : otherwise;

    private static double[] Weights(string name, int[] shape)
    {
        // One-dimensional weights are normalization scales.
        string role = shape.Length == 1 && name.EndsWith(".weight", StringComparison.Ordinal)
            ? name.Substring(0, name.Length - "weight".Length) + "bn.weight"
            : name;
        double spread = Factor("spread", name, 1.0), shift = Factor("shift", name, 0.0);
        return YoloSegmentationReferenceTests.Weights(role, shape, Data.Value.GetProperty("gain").GetDouble()).Select(v => (v * spread) + shift).ToArray();
    }

    /// <summary>The reference's settings, with which an image of the size "input" is neither resized nor padded.</summary>
    private static CRAFTOptions<double> Small() => new() { Magnification = 1.0, LearningRateDecaySteps = Int("decay_steps") };

    private static CRAFT<double> Loaded(CRAFTOptions<double> options)
    {
        var model = new CRAFT<double>(options);
        model.LoadTorchWeights(TorchTensorSource.From(Weights));
        if (options.UseLinkRefiner == true) model.LoadRefinerTorchWeights(TorchTensorSource.From(Weights));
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

    private static (double X, double Y)[] Corners(JsonElement e) => e.EnumerateArray().Select(Doubles).Select(p => (p[0], p[1])).ToArray();

    /// <summary>The reference's texts with its confidences, given in the order of the texts that are not ignored.</summary>
    private static TextDetectionTrainingBatch Targets(JsonElement? confidence = null)
    {
        if (confidence is { } given && given.GetArrayLength() == 0)
            return new TextDetectionTrainingBatch(new[] { Array.Empty<TextPolygonTarget>(), Array.Empty<TextPolygonTarget>() });
        return new TextDetectionTrainingBatch(Data.Value.GetProperty("texts").EnumerateArray().Select((image, b) =>
        {
            int counted = 0;
            return image.EnumerateArray().Select(text =>
            {
                if (text.TryGetProperty("ignore", out _)) return new TextPolygonTarget(Corners(text.GetProperty("points")), null, ignore: true);
                double trust = confidence is { } values ? values[b][counted++].GetDouble() : 1.0;
                return new TextPolygonTarget(Corners(text.GetProperty("points")), null, ignore: false,
                    text.GetProperty("characters").EnumerateArray().Select(Corners)) { CharacterConfidence = trust };
            }).ToList();
        }));
    }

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

    /// <summary>Compares texts in order: the score, then the corners, which start at the same one.</summary>
    private static void AssertTexts(JsonElement expected, IReadOnlyList<(double Score, IReadOnlyList<(double X, double Y)> Points)> actual, double tolerance)
    {
        for (int i = 0; i < expected.GetArrayLength(); i++)
        {
            var row = Doubles(expected[i]);
            AssertClose(row[0], actual[i].Score, tolerance, $"text {i}, confidence");
            Assert.Equal(row.Length / 2, actual[i].Points.Count);
            for (int k = 0; k < actual[i].Points.Count; k++)
            {
                AssertClose(row[(2 * k) + 1], actual[i].Points[k].X, tolerance, $"text {i}, x of point {k}");
                AssertClose(row[(2 * k) + 2], actual[i].Points[k].Y, tolerance, $"text {i}, y of point {k}");
            }
        }
    }

    private static (double, IReadOnlyList<(double X, double Y)>)[] Texts(IEnumerable<TextRegion<double>> regions)
        => regions.Select(r => (r.Confidence, (IReadOnlyList<(double X, double Y)>)r.Polygon)).ToArray();

    [Fact]
    public void Scores_MatchTheReference()
    {
        var expected = Data.Value.GetProperty("network");
        var options = Small();
        options.UseLinkRefiner = true;
        using var model = Loaded(options);
        var size = Ints("input");
        int pixels = size[0] / 2 * (size[1] / 2);

        var output = model.Predict(Images(0.3)).ToArray();

        Assert.Equal(3 * pixels, output.Length);
        AssertSampled(expected.GetProperty("scores"), output.Take(2 * pixels), 1e-9, "scores");
        AssertSampled(expected.GetProperty("refined"), output.Skip(2 * pixels), 1e-9, "refined link scores");
    }

    [Fact]
    public void Backbone_GivesTheReferencesFeatureMaps()
    {
        var backbone = new VGG16BNBackbone<double>();
        using var noGradient = new NoGradScope<double>();
        backbone.ExtractFeatures(new Tensor<double>(new[] { 1, 3, 32, 32 }));
        backbone.LoadTorchWeights(TorchTensorSource.From(Weights).WithPrefix("basenet."));
        backbone.SetTrainingMode(false);
        double[] mean = { 123.675, 116.28, 103.53 }, deviation = { 58.395, 57.12, 57.375 };
        var input = Images(0.3);
        int plane = input.Length / 3;
        for (int i = 0; i < input.Length; i++) input[i] = (input[i] - mean[i / plane]) / deviation[i / plane];

        var maps = backbone.ExtractFeatures(input);

        var expected = Data.Value.GetProperty("network").GetProperty("taps").EnumerateArray().ToArray();
        Assert.Equal(expected.Length, maps.Count);
        for (int i = 0; i < maps.Count; i++)
        {
            Assert.Equal(expected[i].GetProperty("shape").EnumerateArray().Select(v => v.GetInt32()), maps[i].Shape.ToArray());
            AssertClose(expected[i].GetProperty("sum").GetDouble(), maps[i].ToArray().Sum(), 1e-8, $"map {i}, sum");
            AssertClose(expected[i].GetProperty("square_sum").GetDouble(), maps[i].ToArray().Sum(v => v * v), 1e-8, $"map {i}, sum of squares");
        }
    }

    private static CRAFTOptions<double> LossOptions(JsonElement settings)
    {
        double? Setting(string key) => settings.TryGetProperty(key, out var value) ? value.GetDouble() : null;
        var options = Small();
        (options.NegativeRatio, options.MinimumNegatives) = (Setting("ratio"), (int?)Setting("minimum"));
        (options.GaussianDeviation, options.PositiveThreshold) = (Setting("deviation"), Setting("positive"));
        (options.CharacterEnlargement, options.LinkEnlargement) = (Setting("characters"), Setting("links"));
        return options;
    }

    [Theory]
    [InlineData("Default")]
    [InlineData("Settings")]
    [InlineData("AllNegatives")]
    [InlineData("NoText")]
    public void TargetsLossAndGradients_MatchTheReference(string name)
    {
        var expected = Data.Value.GetProperty("losses").GetProperty(name);
        var options = LossOptions(expected.GetProperty("settings"));
        var targets = Targets(expected.GetProperty("settings").GetProperty("confidence"));
        var size = Ints("input");
        var settings = CRAFTSettings.Create(options);
        // The reference draws in single precision.
        AssertSampled(expected.GetProperty("targets"), Enumerable.Range(0, 2).SelectMany(b =>
        {
            var (characters, links, confidence) = CRAFT<double>.BuildTargets(targets[b], 1, 1, size[1], size[0], CraftTargets.Gaussian(settings.GaussianDeviation), settings);
            return characters.Cast<double>().Concat(links.Cast<double>()).Concat(confidence.Cast<double>());
        }), 1e-6, "targets");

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
            var gradient = gradients[parameter];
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
        var targets = Targets(Data.Value.GetProperty("losses").GetProperty("Default").GetProperty("settings").GetProperty("confidence"));
        using var model = Loaded(Small());
        int step = 0;
        foreach (double loss in Doubles(expected.GetProperty("losses")))
        {
            model.TrainTextDetections(Images(0.3, 1.1), targets);
            AssertClose(loss, model.GetLastLoss(), 1e-5, $"loss of step {++step}");
        }
        AssertSampled(expected.GetProperty("scores"), model.Predict(Images(0.3)).ToArray(), 1e-4, "scores after training");
    }

    [Theory]
    [InlineData("Boxes")]
    [InlineData("Polygons")]
    [InlineData("Refined")]
    [InlineData("Smaller")]
    [InlineData("Larger")]
    public void Detect_OnANonSquareImage_MatchesTheReference(string name)
    {
        var expected = Data.Value.GetProperty("detections").GetProperty(name);
        CRAFTOptions<double> Options() => new()
        {
            MaxDetections = 5000,
            ReturnPolygons = name == "Polygons",
            UseLinkRefiner = name == "Refined",
            LongestSide = name == "Smaller" ? 150 : null,
            Magnification = name == "Larger" ? 2.0 : null,
        };
        using var model = Loaded(Options());

        var regions = model.Detect(Pixels()).TextRegions;

        Assert.Equal(expected.GetProperty("count").GetInt32(), regions.Count);
        AssertTexts(expected.GetProperty("first"), Texts(regions), 1e-5);
        Assert.All(regions, r => Assert.Equal(name == "Refined" ? TextRegionType.Line : TextRegionType.Word, r.RegionType));
        var limited = Options();
        limited.MaxDetections = 1;
        using var first = Loaded(limited);
        Assert.Equal(regions[0].Polygon, Assert.Single(first.Detect(Pixels()).TextRegions).Polygon);
    }

    private static double[] Drawn(JsonElement spots, int height, int width)
    {
        var map = new double[height * width];
        foreach (var spot in spots.EnumerateArray().Select(Doubles))
            for (int i = 0; i < map.Length; i++)
            {
                double dx = (i % width) - spot[0], dy = (i / width) - spot[1];
                map[i] = Math.Max(map[i], spot[3] * Math.Exp(-((dx * dx) + (dy * dy)) / (2 * spot[2] * spot[2])));
            }
        return map;
    }

    public static IEnumerable<object[]> DecodingCases()
        => new[] { "Straight", "Turned", "Arch", "Wave", "Bowl", "Steep", "AtTheEdge", "Several" }.SelectMany(name => new[] { new object[] { name, false }, new object[] { name, true } });

    [Theory]
    [MemberData(nameof(DecodingCases))]
    public void Decoding_FindsTheReferencesTexts(string name, bool polygons)
    {
        var expected = Data.Value.GetProperty("decoding").GetProperty(name);
        int height = expected.GetProperty("size")[0].GetInt32(), width = expected.GetProperty("size")[1].GetInt32();

        var texts = CraftDecoder.Decode(Drawn(expected.GetProperty("characters"), height, width), Drawn(expected.GetProperty("links"), height, width),
            height, width, 0.7, 0.4, 0.4, 10, polygons).OrderByDescending(t => t.Score).ToArray();

        var rows = expected.GetProperty(polygons ? "polygons" : "boxes");
        Assert.Equal(rows.GetArrayLength(), texts.Length);
        AssertTexts(rows, texts.Select(t => (t.Score, (IReadOnlyList<(double X, double Y)>)(t.Outline ?? t.Box))).ToArray(), 1e-4);
    }

    [Theory]
    [InlineData("Found")]
    [InlineData("OneMissing")]
    [InlineData("TooFew")]
    [InlineData("Vertical")]
    [InlineData("Empty")]
    [InlineData("Outside")]
    public void CharactersOfAWord_AreThoseTheReferenceFinds(string name)
    {
        var data = Data.Value.GetProperty("characters");
        var expected = data.GetProperty("cases").GetProperty(name);
        int height = data.GetProperty("size")[0].GetInt32(), width = data.GetProperty("size")[1].GetInt32();
        var drawn = Drawn(data.GetProperty("spots"), height, width);
        var plane = new double[height, width];
        for (int i = 0; i < drawn.Length; i++) plane[i / width, i % width] = Math.Round(255 * drawn[i]);

        // The stand-in for the network returns every second pixel of the word itself.
        var found = CraftCharacterFinder.Find(new[] { plane, plane, plane }, Corners(expected.GetProperty("word")), expected.GetProperty("text").GetString() ?? "",
            (planes, columns) => Enumerable.Range(0, 64 * (columns / 2)).Select(i => planes[(2 * (i / (columns / 2)) * columns) + (2 * (i % (columns / 2)))] / 255).ToArray(),
            0.75, 0.05, 0.5);

        Assert.NotNull(found);
        AssertCharacters(expected, found, 1e-4);
    }

    private static void AssertCharacters(JsonElement expected, CraftCharacters? found, double tolerance)
    {
        Assert.Equal(expected.GetProperty("confidence").GetDouble(), found?.Confidence ?? -1, 12);
        var corners = (found?.Boxes ?? Array.Empty<(double X, double Y)[]>()).SelectMany(b => b).SelectMany(p => new[] { p.X, p.Y }).ToArray();
        var reference = Doubles(expected.GetProperty("boxes"));
        Assert.Equal(reference.Length, corners.Length);
        for (int i = 0; i < reference.Length; i++) AssertClose(reference[i], corners[i], tolerance, $"coordinate {i}");
    }

    private static Tensor<double> DrawnImage()
    {
        var stored = JsonDocument.Parse(File.ReadAllText(PublishedDetectionCheckpoints.DataFile("east_reference.json"))).RootElement.GetProperty("published");
        int height = stored.GetProperty("image")[0].GetInt32(), width = stored.GetProperty("image")[1].GetInt32();
        byte[] gray = Convert.FromBase64String(stored.GetProperty("gray").GetString() ?? string.Empty);
        var image = new Tensor<double>(new[] { 1, 3, height, width });
        for (int i = 0; i < image.Length; i++) image[i] = gray[i % gray.Length];
        return image;
    }

    private static Task<string> CheckpointAsync(string kind, string address)
    {
        var file = Data.Value.GetProperty("published").GetProperty(kind);
        return PublishedDetectionCheckpoints.CheckpointAsync(address, "CRAFT_CHECKPOINTS", file.GetProperty("file").GetString() ?? "", file.GetProperty("sha256").GetString() ?? "");
    }

    // The authors' own links are gone. The detector's copy has the hash of the file in EasyOCR's release.
    private static Task<string> DetectorAsync() => CheckpointAsync("detector",
        "https://huggingface.co/Manbehindthemadness/craft_mlt_25k/resolve/31829d3ed627880337df7c4a5c12804f08ce7d2a/");

    private static Task<string> RefinerAsync() => CheckpointAsync("refiner", "https://huggingface.co/Manbehindthemadness/craft_mlt_25k/resolve/31829d3ed627880337df7c4a5c12804f08ce7d2a/");

    [Theory]
    [InlineData("Boxes")]
    [InlineData("Polygons")]
    [InlineData("Lines")]
    public async Task PublishedCheckpoint_FindsTheWordsTheReferenceFinds(string name)
    {
        var expected = Data.Value.GetProperty("published").GetProperty("detections").GetProperty(name);
        using var model = new CRAFT<double>(new CRAFTOptions<double> { ReturnPolygons = name == "Polygons" ? true : null, UseLinkRefiner = name == "Lines" });
        await model.LoadWeightsAsync(await DetectorAsync());
        if (name == "Lines") await model.LoadWeightsAsync(await RefinerAsync());

        var regions = model.Detect(DrawnImage()).TextRegions;

        Assert.Equal(expected.GetArrayLength(), regions.Count);
        AssertTexts(expected, Texts(regions), 1e-4);
    }

    [Fact]
    public async Task PublishedCheckpoint_FindsTheCharactersOfATranscribedWord()
    {
        var expected = Data.Value.GetProperty("published").GetProperty("words").EnumerateArray().ToArray();
        using var model = new CRAFT<double>(new CRAFTOptions<double>());
        await model.LoadWeightsAsync(await DetectorAsync());
        model.SetTrainingMode(true);

        var completed = model.CompleteTargets(DrawnImage(), new TextDetectionTrainingBatch(new[]
        {
            expected.Select(word => new TextPolygonTarget(Corners(word.GetProperty("word")), word.GetProperty("text").GetString())),
        }));

        for (int i = 0; i < expected.Length; i++)
        {
            var target = completed[0][i];
            Assert.NotNull(target.Characters);
            AssertCharacters(expected[i], new CraftCharacters((target.Characters ?? Array.Empty<IReadOnlyList<(double X, double Y)>>())
                .Select(b => b.ToArray()).ToList(), target.CharacterConfidence), 1e-4);
        }

        // Without weak supervision the word is divided evenly.
        using var plain = new CRAFT<double>(new CRAFTOptions<double> { UseWeakSupervision = false });
        var word = Corners(expected[0].GetProperty("word"));
        var divided = plain.CompleteTargets(DrawnImage(), new TextDetectionTrainingBatch(new[] { new[] { new TextPolygonTarget(word, "STATION") } }))[0][0];
        Assert.Equal((7, 0.5), (divided.Characters?.Count, divided.CharacterConfidence));
        Assert.Equal(word[0].X + ((word[1].X - word[0].X) / 7), divided.Characters?[1][0].X ?? 0, 6);
    }

    [Fact]
    public void Defaults_AreThePublishedOnes()
    {
        var s = CRAFTSettings.Create(new TextDetectionOptions<double>());
        Assert.Equal((512, 1280, 1.5), (s.Width, s.LongestSide, s.Magnification));
        Assert.Equal(new[] { 123.675, 116.28, 103.53 }, s.Mean);
        Assert.Equal(new[] { 58.395, 57.12, 57.375 }, s.Deviation);
        Assert.Equal((0.4, 0.4, 10, false, false), (s.CharacterThreshold, s.LinkThreshold, s.MinimumPixels, s.Polygons, s.LinkRefiner));
        Assert.Equal((true, 0.75, 0.05, 0.5), (s.WeakSupervision, s.Foreground, s.Background, s.MinimumWordConfidence));
        Assert.Equal((0.2, 0.5, 0.5, 0.1, 1.0, 1000), (s.GaussianDeviation, s.CharacterEnlargement, s.LinkEnlargement, s.PositiveThreshold, s.NegativeRatio, s.MinimumNegatives));
        Assert.Equal((1e-4, 15000, 0.2, 1e-5), (s.LearningRate, s.DecaySteps, s.DecayFactor, s.WeightDecay));
        Assert.True(CRAFTSettings.Create(new CRAFTOptions<double> { UseLinkRefiner = true }).Polygons);
        Assert.False(CRAFTSettings.Create(new CRAFTOptions<double> { UseLinkRefiner = true, ReturnPolygons = false }).Polygons);
        using var model = new CRAFT<double>(new TextDetectionOptions<double>());
        Assert.Equal(0.7, model.ConfidenceThreshold);
    }

    [Fact]
    public void EveryNetworkOption_ChangesTheResult()
    {
        var image = Images(0.3);
        using var usual = Loaded(Small());
        var standard = usual.Predict(image).ToArray();
        int found = usual.Detect(image).TextRegions.Count;

        void AssertChanged(Action<CRAFTOptions<double>> configure, Func<CRAFT<double>, bool> changed)
        {
            var options = Small();
            configure(options);
            using var model = Loaded(options);
            Assert.True(changed(model));
        }

        bool Scores(CRAFT<double> model) => !model.Predict(image).ToArray().SequenceEqual(standard);
        AssertChanged(o => o.Mean = new[] { 100.0, 116, 103 }, Scores);
        AssertChanged(o => o.StandardDeviation = new[] { 58.0, 57, 40 }, Scores);
        AssertChanged(o => o.InputSize = new[] { 96, 64 }, Scores);
        AssertChanged(o => o.Magnification = 2, model => model.Predict(image).Length == 2 * 64 * 96);
        AssertChanged(o => o.LongestSide = 48, model => model.Predict(image).Length == 2 * 16 * 32);
        AssertChanged(o => o.ConfidenceThreshold = 0.0, model => model.Detect(image).TextRegions.Count >= found && model.ConfidenceThreshold == 0.0);

        using var narrow = new CRAFT<double>(new CRAFTOptions<double> { InputSize = new[] { 64, 96 }, DecoderWidth = 64, UseLinkRefiner = true });
        Assert.Equal(3 * 32 * 48, narrow.Predict(image).Length);
        narrow.TrainTextDetections(image, new TextDetectionTrainingBatch(new[] { new[] { TextPolygonTarget.FromBox(8, 8, 80, 48, "WORD") } }));
        Assert.InRange(narrow.GetLastLoss(), 1e-6, 1e6);
    }

    [Fact]
    public void DecodingOptions_ChooseTheTexts()
    {
        var several = Data.Value.GetProperty("decoding").GetProperty("Several");
        int height = several.GetProperty("size")[0].GetInt32(), width = several.GetProperty("size")[1].GetInt32();
        var characters = Drawn(several.GetProperty("characters"), height, width);
        var links = Drawn(several.GetProperty("links"), height, width);
        int Count(double text = 0.7, double character = 0.4, double link = 0.4, int pixels = 10)
            => CraftDecoder.Decode(characters, links, height, width, text, character, link, pixels, false).Count;

        Assert.True(Count(text: 0.5) > Count());
        Assert.True(Count(text: 0.8) < Count());
        Assert.True(Count(character: 0.6, link: 2.0) > Count());
        Assert.True(Count(pixels: 1) > Count());
    }

    [Theory]
    [InlineData(1e-3, 1e-5, 5, 0.2)]
    [InlineData(1e-4, 1e-1, 5, 0.2)]
    [InlineData(1e-4, 1e-5, 1, 0.2)]
    [InlineData(1e-4, 1e-5, 2, 0.9)]
    public void TrainingSettings_ChangeTheTraining(double rate, double decay, int steps, double factor)
    {
        var targets = new TextDetectionTrainingBatch(new[] { new[] { TextPolygonTarget.FromBox(8, 8, 88, 40, "LETTERS") } });
        double Last(CRAFTOptions<double> options)
        {
            using var model = Loaded(options);
            for (int step = 0; step < 3; step++) model.TrainTextDetections(Images(0.3), targets);
            return model.GetLastLoss();
        }

        var changed = Small();
        (changed.LearningRate, changed.WeightDecay, changed.LearningRateDecaySteps, changed.LearningRateDecayFactor) = (rate, decay, steps, factor);
        Assert.NotEqual(Last(Small()), Last(changed));
    }

    [Theory]
    [InlineData(0.98, 0.05, 0.5)]
    [InlineData(0.75, 0.6, 0.5)]
    [InlineData(0.75, 0.05, 0.9)]
    public void WeakSupervisionSettings_ChangeTheCharacters(double foreground, double background, double fallback)
    {
        var data = Data.Value.GetProperty("characters");
        int height = data.GetProperty("size")[0].GetInt32(), width = data.GetProperty("size")[1].GetInt32();
        var drawn = Drawn(data.GetProperty("spots"), height, width);
        var plane = new double[height, width];
        for (int i = 0; i < drawn.Length; i++) plane[i / width, i % width] = Math.Round(255 * drawn[i]);
        // Of the word's six letters the network finds five.
        var word = data.GetProperty("cases").GetProperty("OneMissing");
        string Found(double fore, double back, double least)
        {
            var found = CraftCharacterFinder.Find(new[] { plane, plane, plane }, Corners(word.GetProperty("word")), "HELLOS",
                (planes, columns) => Enumerable.Range(0, 64 * (columns / 2)).Select(i => planes[(2 * (i / (columns / 2)) * columns) + (2 * (i % (columns / 2)))] / 255).ToArray(),
                fore, back, least);
            return string.Join(";", (found?.Boxes ?? Array.Empty<(double X, double Y)[]>()).SelectMany(b => b)) + found?.Confidence;
        }

        Assert.NotEqual(Found(0.75, 0.05, 0.5), Found(foreground, background, fallback));
    }

    [Fact]
    public async Task LoadedWeights_SurviveCopyingSavingAndTheBuilder()
    {
        var options = Small();
        options.UseLinkRefiner = true;
        using var model = Loaded(options);
        model.TrainTextDetections(Images(0.3, 1.1), Targets());
        var input = Images(0.3);
        var expected = model.Predict(input).ToArray();
        Assert.Equal(expected, Assert.IsType<CRAFT<double>>(model.DeepCopy()).Predict(input).ToArray());
        Assert.Equal(expected, Assert.IsType<CRAFT<double>>(model.Clone()).Predict(input).ToArray());

        string path = Path.Combine(Path.GetTempPath(), "craft_" + Guid.NewGuid().ToString("N") + ".weights");
        try
        {
            model.SaveWeights(path);
            using var loaded = new CRAFT<double>(options);
            await loaded.LoadWeightsAsync(path);
            Assert.Equal(expected, loaded.Predict(input).ToArray());

            using var plain = new CRAFT<double>(Small());
            var before = plain.Predict(input).ToArray();
            var shape = await Assert.ThrowsAsync<InvalidDataException>(() => plain.LoadWeightsAsync(path));
            Assert.Contains("link refiner", shape.Message, StringComparison.Ordinal);
            Assert.Equal(before, plain.Predict(input).ToArray());
        }
        finally
        {
            File.Delete(path);
        }

        var result = await new AiModelBuilder<double, Tensor<double>, Tensor<double>>().ConfigureModel(model).BuildAsync();
        Assert.Equal(expected, result.Predict(input).ToArray());
    }

    [Theory]
    [InlineData(1, "0.233.0 or earlier")]
    [InlineData(2, "0.234.0 or later")]
    [InlineData(4, "4")]
    public async Task WeightFilesOfOtherVersions_AreRefusedBeforeAnythingChanges(int version, string writer)
    {
        string path = Path.Combine(Path.GetTempPath(), "craft_" + Guid.NewGuid().ToString("N") + ".weights");
        try
        {
            using (var file = new BinaryWriter(File.Create(path)))
            {
                file.Write(0x43524146);
                file.Write(version);
                file.Write("CRAFT");
            }
            using var model = Loaded(Small());
            var before = model.Predict(Images(0.3)).ToArray();
            var error = await Assert.ThrowsAsync<InvalidDataException>(() => model.LoadWeightsAsync(path));
            Assert.Contains(writer, error.Message, StringComparison.Ordinal);
            Assert.Equal(before, model.Predict(Images(0.3)).ToArray());
        }
        finally
        {
            File.Delete(path);
        }
    }

    [Fact]
    public void TheRefinersWeights_NeedAModelWithTheRefiner()
    {
        using var model = new CRAFT<double>(Small());
        var error = Assert.Throws<InvalidOperationException>(() => model.LoadRefinerTorchWeights(TorchTensorSource.From(Weights)));
        Assert.Contains("UseLinkRefiner", error.Message, StringComparison.Ordinal);
    }

    [Fact]
    public void Validate_NamesTheSettingAndItsRange()
    {
        void AssertRefused(Action<CRAFTOptions<double>> configure, string setting)
        {
            var options = new CRAFTOptions<double>();
            configure(options);
            Assert.Contains(setting, Assert.ThrowsAny<ArgumentException>(options.Validate).Message, StringComparison.Ordinal);
            Assert.ThrowsAny<ArgumentException>(() => new CRAFT<double>(options));
        }

        AssertRefused(o => o.DecoderWidth = 48, "DecoderWidth");
        AssertRefused(o => o.Mean = new[] { 1.0 }, "Mean");
        AssertRefused(o => o.StandardDeviation = new[] { 1.0, 0, 1 }, "StandardDeviation");
        AssertRefused(o => o.Magnification = 0, "Magnification");
        AssertRefused(o => o.LongestSide = 0, "LongestSide");
        AssertRefused(o => o.ConfidenceThreshold = 1.1, "ConfidenceThreshold");
        AssertRefused(o => o.CharacterThreshold = double.NaN, "CharacterThreshold");
        AssertRefused(o => o.LinkThreshold = -0.1, "LinkThreshold");
        AssertRefused(o => o.MinimumPixels = 0, "MinimumPixels");
        AssertRefused(o => o.CharacterForeground = 1.5, "CharacterForeground");
        AssertRefused(o => o.CharacterBackground = 0.8, "CharacterBackground");
        AssertRefused(o => o.MinimumWordConfidence = -1, "MinimumWordConfidence");
        AssertRefused(o => o.GaussianDeviation = 0, "GaussianDeviation");
        AssertRefused(o => o.CharacterEnlargement = -1, "CharacterEnlargement");
        AssertRefused(o => o.LinkEnlargement = double.PositiveInfinity, "LinkEnlargement");
        AssertRefused(o => o.PositiveThreshold = 0, "PositiveThreshold");
        AssertRefused(o => o.NegativeRatio = 0, "NegativeRatio");
        AssertRefused(o => o.MinimumNegatives = 0, "MinimumNegatives");
        AssertRefused(o => o.LearningRate = 0, "LearningRate");
        AssertRefused(o => o.LearningRateDecaySteps = 0, "LearningRateDecaySteps");
        AssertRefused(o => o.LearningRateDecayFactor = 0, "LearningRateDecayFactor");
        AssertRefused(o => o.WeightDecay = -1, "WeightDecay");
        Assert.ThrowsAny<ArgumentException>(() => new CRAFT<double>(new CRAFTOptions<double> { Backbone = BackboneType.ResNet18 }));
        using var uneven = new CRAFT<double>(new CRAFTOptions<double> { InputSize = new[] { 60, 96 } });
        Assert.Contains("multiples of 32", Assert.ThrowsAny<ArgumentException>(() => uneven.Detect(Pixels())).Message, StringComparison.Ordinal);
    }

    [Fact]
    public void AnIgnoredText_LeavesNoTraceInTheLoss()
    {
        double Loss(params TextPolygonTarget[] texts)
        {
            using var model = Loaded(Small());
            model.SetTrainingMode(true);
            var size = Ints("input");
            return model.TrainingLoss(Images(0.3), new TextDetectionTrainingBatch(new[] { texts }), size[1], size[0])[0];
        }

        var everything = new TextPolygonTarget(new[] { (0.0, 0.0), (96.0, 0.0), (96.0, 64.0), (0.0, 64.0) }, null, ignore: true);
        Assert.Equal(0.0, Loss(everything), 12);
        Assert.True(Loss() > 0);
    }
}
