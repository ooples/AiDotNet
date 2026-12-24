using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text;
using System.Text.Json;
using System.Threading.Tasks;
using AiDotNet.ComputerVision.Detection.TextDetection;
using AiDotNet.ModelLoading;
using AiDotNet.Models.Options;
using AiDotNet.Models.Parameters;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.ComputerVision;

/// <summary>
/// EAST against an MIT-licensed implementation of the paper, which has no code of its own (tools/reference-data/east_reference.py).
/// Both sides fill every state-dict tensor from the same formula by name; the maps, the training loss and its gradients for each
/// setting of the loss, several training steps and the detections of a non-square image must then agree. The published checkpoint
/// must find the same words in a drawn image.
/// </summary>
public class EastReferenceTests
{
    private static readonly Lazy<JsonElement> Data = new(() =>
        JsonDocument.Parse(File.ReadAllText(PublishedDetectionCheckpoints.DataFile("east_reference.json"))).RootElement);

    /// <summary>Numbers in [0, 1) from a hash of the name and the index, which other reference scripts draw their weights from.</summary>
    internal static double[] Uniforms(string name, int count)
    {
        uint h = 2166136261;
        foreach (byte c in Encoding.ASCII.GetBytes(name)) h = unchecked((h ^ c) * 16777619);
        var u = new double[count];
        for (int j = 0; j < count; j++)
        {
            uint x = h ^ unchecked((uint)j * 2654435761u);
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            u[j] = x / 4294967296.0;
        }
        return u;
    }

    private static double[] Doubles(JsonElement e) => e.EnumerateArray().Select(v => v.GetDouble()).ToArray();

    private static int[] Ints(string name) => Data.Value.GetProperty(name).EnumerateArray().Select(v => v.GetInt32()).ToArray();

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

    private static EAST<double> Loaded(EASTOptions<double>? options = null)
    {
        var model = new EAST<double>(options ?? new EASTOptions<double>());
        model.LoadTorchWeights(TorchTensorSource.From((name, shape) => Weights(name, shape)));
        return model;
    }

    private static Tensor<double> Wave(int[] size, double scale, params double[] phases)
    {
        var image = new Tensor<double>(new[] { phases.Length, 3, size[0], size[1] });
        int count = 3 * size[0] * size[1];
        for (int b = 0; b < phases.Length; b++)
            for (int i = 0; i < count; i++) image[(b * count) + i] = scale * (0.5 + (0.5 * Math.Sin((0.1 * i) + phases[b])));
        return image;
    }

    // Not whole pixel values, so the resize to the image's own size leaves them as they are.
    private static Tensor<double> Images(params double[] phases) => Wave(Ints("input"), 255.0, phases);

    private static Tensor<double> Pixels()
    {
        var image = Wave(Ints("image"), 255.0, 0.3);
        for (int i = 0; i < image.Length; i++) image[i] = Math.Round(image[i]);
        return image;
    }

    private static TextDetectionTrainingBatch Targets() => new(Data.Value.GetProperty("texts").EnumerateArray().Select(image =>
        image.EnumerateArray().Select(text =>
        {
            var v = Doubles(text);
            double angle = v[4] * Math.PI / 180, cos = Math.Cos(angle), sin = Math.Sin(angle);
            (double X, double Y) Corner(double x, double y) => (v[0] + (x * cos) - (y * sin), v[1] + (x * sin) + (y * cos));
            double w = v[2] / 2, h = v[3] / 2;
            return new TextPolygonTarget(new[] { Corner(-w, -h), Corner(w, -h), Corner(w, h), Corner(-w, h) });
        })));

    /// <summary>The model's outputs in the reference's order and with the sign of its angle.</summary>
    private static double[] ReferenceMaps(EAST<double> model)
    {
        var output = model.Predict(Images(0.3)).ToArray();
        int cells = output.Length / 6;
        return new[] { 0, 1, 3, 4, 2, 5 }.SelectMany(c => output.Skip(c * cells).Take(cells).Select(v => c == 5 ? -v : v)).ToArray();
    }

    private static void AssertMaps(JsonElement expected, EAST<double> model, double tolerance, string what)
    {
        var maps = ReferenceMaps(model);
        int stride = Data.Value.GetProperty("stride").GetInt32();
        var sampled = maps.Where((_, i) => i % stride == 0).ToArray();
        var reference = Doubles(expected);
        Assert.Equal(reference.Length, sampled.Length);
        for (int i = 0; i < reference.Length; i++) AssertClose(reference[i], sampled[i], tolerance, $"{what}, value {i}");
    }

    private static void AssertClose(double expected, double actual, double tolerance, string what)
        => Assert.True(Math.Abs(expected - actual) <= tolerance * Math.Max(1.0, Math.Abs(expected)), $"{what}: reference {expected:R}, AiDotNet {actual:R}.");

    private static void AssertRegions(JsonElement expected, IReadOnlyList<TextRegion<double>> actual, double tolerance)
    {
        Assert.Equal(expected.GetArrayLength(), actual.Count);
        for (int i = 0; i < actual.Count; i++)
        {
            var row = Doubles(expected[i]);
            for (int k = 0; k < 4; k++)
            {
                AssertClose(row[2 * k], actual[i].Polygon[k].X, tolerance, $"region {i}, corner {k}, x");
                AssertClose(row[(2 * k) + 1], actual[i].Polygon[k].Y, tolerance, $"region {i}, corner {k}, y");
            }
            AssertClose(row[8], actual[i].Confidence, tolerance, $"region {i}, confidence");
        }
    }

    [Fact]
    public void Maps_MatchTheReference()
    {
        using var model = Loaded();
        AssertMaps(Data.Value.GetProperty("maps"), model, 1e-9, "maps");
    }

    [Theory]
    [InlineData("Default")]
    [InlineData("Dice")]
    [InlineData("Weights")]
    public void LossAndGradients_MatchTheReference(string name)
    {
        var expected = Data.Value.GetProperty("losses").GetProperty(name);
        var settings = expected.GetProperty("settings");
        using var model = Loaded(name == "Default" ? null : new EASTOptions<double>
        {
            ScoreLoss = settings.GetProperty("score").GetString() == "Dice" ? EASTScoreLoss.Dice : EASTScoreLoss.BalancedCrossEntropy,
            AngleLossWeight = settings.GetProperty("angle_weight").GetDouble(),
            GeometryLossWeight = settings.GetProperty("geometry_weight").GetDouble(),
        });
        model.SetTrainingMode(true);
        var parameters = model.GetParameterStateChunks().Where(c => c.Role == ParameterSlotRole.Trainable).Select(c => c.Tensor).ToArray();
        var size = Ints("input");

        using var tape = new GradientTape<double>();
        var loss = model.TrainingLoss(Images(0.3, 1.1), Targets(), size[1], size[0]);
        var gradients = tape.ComputeGradients(loss, sources: parameters);

        AssertClose(expected.GetProperty("loss").GetDouble(), loss[0], 1e-9, "loss");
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
        using var model = Loaded();
        int step = 0;
        foreach (double loss in Doubles(expected.GetProperty("losses")))
        {
            model.TrainTextDetections(Images(0.3, 1.1), Targets());
            AssertClose(loss, model.GetLastLoss(), 1e-6, $"loss of step {++step}");
        }
        AssertMaps(expected.GetProperty("maps"), model, 1e-5, "maps after training");
    }

    [Fact]
    public void Detect_OnANonSquareImage_MatchesTheReference()
    {
        using var model = Loaded(new EASTOptions<double> { ConfidenceThreshold = Data.Value.GetProperty("confidence").GetDouble() });
        var expected = Data.Value.GetProperty("detections");
        var regions = model.Detect(Pixels()).TextRegions;
        AssertRegions(expected, regions, 1e-8);

        using var strict = Loaded(new EASTOptions<double> { ConfidenceThreshold = Data.Value.GetProperty("confidence").GetDouble(), NmsThreshold = 0.01 });
        Assert.True(strict.Detect(Pixels()).TextRegions.Count < regions.Count);
        using var limited = Loaded(new EASTOptions<double> { ConfidenceThreshold = Data.Value.GetProperty("confidence").GetDouble(), MaxDetections = 1 });
        Assert.Equal(regions[0].Polygon, Assert.Single(limited.Detect(Pixels()).TextRegions).Polygon);
    }

    [Fact]
    public async Task PublishedCheckpoint_FindsTheWordsTheReferenceFinds()
    {
        var expected = Data.Value.GetProperty("published");
        // The address the implementation's README gives for its VGG16-BN weights.
        string checkpoint = await PublishedDetectionCheckpoints.CheckpointAsync(
            "https://drive.usercontent.google.com/download?id=1AFABkJgr5VtxWnmBU3XcfLJvpZkC2TAg&export=download&confirm=t", "EAST_CHECKPOINTS",
            expected.GetProperty("file").GetString() ?? string.Empty, expected.GetProperty("sha256").GetString() ?? string.Empty, appendFile: false);
        // Every option stays at its default.
        using var model = new EAST<double>(new TextDetectionOptions<double>());
        await model.LoadWeightsAsync(checkpoint);

        int height = expected.GetProperty("image")[0].GetInt32(), width = expected.GetProperty("image")[1].GetInt32();
        byte[] gray = Convert.FromBase64String(expected.GetProperty("gray").GetString() ?? string.Empty);
        var image = new Tensor<double>(new[] { 1, 3, height, width });
        for (int i = 0; i < image.Length; i++) image[i] = gray[i % gray.Length];

        var regions = model.Detect(image).TextRegions;

        AssertRegions(expected.GetProperty("detections"), regions, 1e-4);
        // "Platform" is drawn 14 degrees counterclockwise.
        Assert.Contains(regions, r => Math.Abs(r.RotationAngle + 14) < 2);
    }

    [Fact]
    public void Defaults_AreThePapersAndTheCheckpoints()
    {
        var settings = EASTSettings.Create(new TextDetectionOptions<double>());
        Assert.Equal((true, true, 512.0, 0.2, 0.3), (settings.RotatedBoxes, settings.BatchNormalization, settings.MaximumDistance, settings.NmsThreshold, settings.ShrinkRatio));
        Assert.Null(settings.ResNet);
        Assert.Equal((EASTScoreLoss.BalancedCrossEntropy, 1.0, 10.0), (settings.ScoreLoss, settings.GeometryWeight, settings.AngleWeight));
        Assert.Equal((1e-3, 27300, 0.1, 1e-5), (settings.LearningRate, settings.DecaySteps, settings.DecayFactor, settings.MinimumLearningRate));
        using var model = new EAST<double>(new TextDetectionOptions<double>());
        Assert.Equal(0.9, model.ConfidenceThreshold);
        // 50 x 90 becomes 32 x 64: a quarter of that per map, one score and five geometry values per cell.
        Assert.Equal(new[] { 1, 6 * 8 * 16 }, model.Predict(Wave(new[] { 50, 90 }, 255, 0.3)).Shape.ToArray());
    }

    [Fact]
    public void Options_ChangeWhatTheySay()
    {
        var image = Images(0.3);
        double[] standard;
        using (var model = Loaded()) standard = model.Predict(image).ToArray();
        int cells = standard.Length / 6;

        using (var model = Loaded(new EASTOptions<double> { MaximumDistance = 256 }))
        {
            var halved = model.Predict(image).ToArray();
            for (int i = 0; i < halved.Length; i++)
                AssertClose(i / cells is >= 1 and <= 4 ? standard[i] / 2 : standard[i], halved[i], 1e-12, $"value {i}");
        }
        foreach (var options in new[]
                 {
                     new EASTOptions<double> { Mean = new[] { 0.4, 0.5, 0.5 } }, new EASTOptions<double> { StandardDeviation = new[] { 0.5, 0.5, 0.25 } },
                     new EASTOptions<double> { InputSize = new[] { 96, 64 } },
                 })
            using (var model = Loaded(options))
                Assert.NotEqual(standard, model.Predict(image).ToArray());

        // The networks without published weights: eight offsets per cell, VGG16 without batch normalization, a ResNet.
        using (var quads = new EAST<double>(new EASTOptions<double> { UseRotatedBoxes = false }))
            Assert.Equal(new[] { 1, 9 * cells }, quads.Predict(image).Shape.ToArray());
        using (var normalized = new EAST<double>(new EASTOptions<double>()))
        using (var plain = new EAST<double>(new EASTOptions<double> { BackboneBatchNormalization = false }))
            Assert.Equal(2 * (64 + 64 + 128 + 128 + (3 * 256) + (6 * 512)), normalized.GetParameterCount() - plain.GetParameterCount());
        foreach (var options in new[] { new EASTOptions<double> { UseRotatedBoxes = false }, new EASTOptions<double> { BackboneBatchNormalization = false },
                     new EASTOptions<double> { Backbone = BackboneType.ResNet18, ShrinkRatio = 0.1, LearningRate = 1e-4 } })
        {
            using var model = new EAST<double>(options);
            model.TrainTextDetections(image, new TextDetectionTrainingBatch(new[] { new[] { TextPolygonTarget.FromBox(8, 8, 80, 48) } }));
            Assert.InRange(model.GetLastLoss(), 1e-6, 1e6);
        }
    }

    [Fact]
    public void AnIgnoredText_LeavesNoTraceInTheLoss()
    {
        double Loss(params TextPolygonTarget[] texts)
        {
            using var model = Loaded();
            model.SetTrainingMode(true);
            var size = Ints("input");
            return model.TrainingLoss(Images(0.3), new TextDetectionTrainingBatch(new[] { texts }), size[1], size[0])[0];
        }

        double height = Ints("input")[0], width = Ints("input")[1];
        var everything = new TextPolygonTarget(new[] { (0.0, 0.0), (width, 0.0), (width, height), (0.0, height) }, null, ignore: true);
        Assert.Equal(0.0, Loss(everything), 9);
        Assert.True(Loss() > 1e-6);
    }

    [Fact]
    public void ABatchWithoutText_HasAFiniteLoss()
    {
        foreach (var loss in new[] { EASTScoreLoss.BalancedCrossEntropy, EASTScoreLoss.Dice })
        {
            using var model = Loaded(new EASTOptions<double> { ScoreLoss = loss });
            model.TrainTextDetections(Images(0.3), new TextDetectionTrainingBatch(new[] { Array.Empty<TextPolygonTarget>() }));
            Assert.InRange(model.GetLastLoss(), 0, 10);
        }
    }

    [Fact]
    public async Task LoadedWeights_SurviveCopyingSavingAndTheBuilder()
    {
        using var model = Loaded();
        model.TrainTextDetections(Images(0.3, 1.1), Targets());
        var input = Images(0.3);
        var expected = model.Predict(input).ToArray();
        Assert.Equal(expected, Assert.IsType<EAST<double>>(model.DeepCopy()).Predict(input).ToArray());
        Assert.Equal(expected, Assert.IsType<EAST<double>>(model.Clone()).Predict(input).ToArray());

        string path = Path.Combine(Path.GetTempPath(), Guid.NewGuid().ToString("N") + ".weights");
        try
        {
            model.SaveWeights(path);
            using var loaded = new EAST<double>(new TextDetectionOptions<double>());
            await loaded.LoadWeightsAsync(path);
            Assert.Equal(expected, loaded.Predict(input).ToArray());

            // Another layout and an earlier version are refused by name, not misread.
            using var other = new EAST<double>(new EASTOptions<double> { UseRotatedBoxes = false });
            Assert.Contains("quadrilaterals", (await Assert.ThrowsAsync<InvalidDataException>(() => other.LoadWeightsAsync(path))).Message);
            byte[] bytes = File.ReadAllBytes(path);
            bytes[4] = 2;
            File.WriteAllBytes(path, bytes);
            Assert.Contains("version 2, written by AiDotNet 0.236.0 or later", (await Assert.ThrowsAsync<InvalidDataException>(() => loaded.LoadWeightsAsync(path))).Message);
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
    public void PublishedWeights_AreRefusedByAnotherLayout()
    {
        foreach (var options in new[] { new EASTOptions<double> { UseRotatedBoxes = false }, new EASTOptions<double> { BackboneBatchNormalization = false },
                     new EASTOptions<double> { Backbone = BackboneType.ResNet18 } })
            Assert.Contains("VGG16-BN", Assert.Throws<InvalidOperationException>(() => Loaded(options)).Message);
    }

    [Fact]
    public void InvalidSettings_AreRefused()
    {
        AssertRefused<ArgumentOutOfRangeException>(o => o.MaximumDistance = 0);
        AssertRefused<ArgumentOutOfRangeException>(o => o.NmsThreshold = 1.1);
        AssertRefused<ArgumentOutOfRangeException>(o => o.ConfidenceThreshold = -0.1);
        AssertRefused<ArgumentOutOfRangeException>(o => o.ShrinkRatio = 0.5);
        AssertRefused<ArgumentOutOfRangeException>(o => o.ScoreLoss = (EASTScoreLoss)7);
        AssertRefused<ArgumentOutOfRangeException>(o => o.GeometryLossWeight = double.NaN);
        AssertRefused<ArgumentOutOfRangeException>(o => o.AngleLossWeight = -1);
        AssertRefused<ArgumentOutOfRangeException>(o => o.LearningRate = 0);
        AssertRefused<ArgumentOutOfRangeException>(o => o.LearningRateDecaySteps = 0);
        AssertRefused<ArgumentOutOfRangeException>(o => o.LearningRateDecayFactor = 2);
        AssertRefused<ArgumentOutOfRangeException>(o => o.StandardDeviation = new[] { 1.0, 0, 1 });
        AssertRefused<ArgumentException>(o => o.Mean = new[] { 0.5 });
        AssertRefused<ArgumentException>(o => o.MinimumLearningRate = 0.01);
        AssertRefused<ArgumentException>(o => o.Backbone = BackboneType.CSPDarknet);
        AssertRefused<ArgumentException>(o => (o.Backbone, o.BackboneBatchNormalization) = (BackboneType.ResNet18, true));
        using var model = new EAST<double>(new EASTOptions<double> { InputSize = new[] { 60, 64 } });
        Assert.Throws<ArgumentException>(() => model.Predict(Images(0.3)));
    }

    private static void AssertRefused<TException>(Action<EASTOptions<double>> configure) where TException : Exception
    {
        var options = new EASTOptions<double>();
        configure(options);
        Assert.Throws<TException>(() => new EAST<double>(options));
    }
}
