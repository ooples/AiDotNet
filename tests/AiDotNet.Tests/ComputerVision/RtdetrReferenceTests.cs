using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Reflection;
using System.Text.Json;
using System.Threading.Tasks;
using AiDotNet.ComputerVision;
using AiDotNet.ComputerVision.Detection;
using AiDotNet.ComputerVision.Detection.ObjectDetection;
using AiDotNet.ComputerVision.Detection.ObjectDetection.DETR;
using AiDotNet.Enums;
using AiDotNet.ModelLoading;
using AiDotNet.Models.Options;
using AiDotNet.Models.Parameters;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.ComputerVision;

/// <summary>
/// RT-DETR against the authors' code (tools/reference-data/rtdetr_reference.py). Both sides fill every state-dict tensor from
/// the same formula by name and draw the same noise; the predictions, the training loss with its denoising queries, its
/// gradients, the losses, weights and moving average of several training steps and the detections of a non-square image must
/// then agree, for the default layout and with each option changed. Published checkpoints must detect the same objects in a
/// photograph.
/// </summary>
public class RtdetrReferenceTests
{
    private const string Release = "https://github.com/lyuwenyu/storage/releases/download/v0.1/";

    private static readonly Lazy<JsonElement> Data = new(() =>
    {
        string relative = Path.Combine("tests", "AiDotNet.Tests", "ComputerVision", "ReferenceData", "rtdetr_reference.json");
        var dir = new DirectoryInfo(AppContext.BaseDirectory);
        while (dir is not null && !File.Exists(Path.Combine(dir.FullName, relative))) dir = dir.Parent;
        string path = Path.Combine(dir?.FullName ?? throw new FileNotFoundException(relative), relative);
        return JsonDocument.Parse(File.ReadAllText(path)).RootElement;
    });

    private static JsonElement Model(string name) => Data.Value.GetProperty("models").GetProperty(name);

    private static double[] Doubles(JsonElement e) => e.EnumerateArray().Select(v => v.GetDouble()).ToArray();

    private static int[] Ints(string name) => Data.Value.GetProperty(name).EnumerateArray().Select(v => v.GetInt32()).ToArray();

    private static RTDETROptions<double> Options(string name)
    {
        var settings = Model(name).GetProperty("settings");
        int Int(string key) => settings.GetProperty(key).GetInt32();
        double Double(string key) => settings.GetProperty(key).GetDouble();
        string groups = settings.GetProperty("groups").GetString() ?? string.Empty;
        var options = new RTDETROptions<double>
        {
            // The size decides the optimizer's parameter groups; everything it stands for otherwise is set below.
            Size = groups == "r18" ? ModelSize.Nano : groups == "r50" ? ModelSize.Medium : ModelSize.Large,
            Backbone = BackboneType.ResNet18,
            NumClasses = Data.Value.GetProperty("num_classes").GetInt32(),
            InputSize = Ints("sides"),
            ConfidenceThreshold = Data.Value.GetProperty("confidence").GetDouble(),
            EncoderHiddenDimension = Int("encoder_width"),
            NumHeads = Int("heads"),
            EncoderFeedForwardDimension = Int("encoder_feed_forward"),
            EncoderLayers = Int("encoder_layers"),
            EncoderExpansion = Double("expansion"),
            EncoderDepthMultiplier = Double("depth"),
            PositionalTemperature = Double("temperature"),
            DecoderHiddenDimension = Int("width"),
            DecoderFeedForwardDimension = Int("feed_forward"),
            DecoderLayers = Int("layers"),
            EvaluationDecoderLayer = Int("evaluation") < 0 ? null : Int("evaluation"),
            FeatureLevels = Int("levels"),
            NumSamplingPoints = Int("points"),
            NumQueries = Int("queries"),
            LearnedInitialQueries = settings.GetProperty("learned").GetBoolean(),
            DenoisingQueries = Int("denoising"),
            LabelNoiseRatio = Double("label_noise"),
            BoxNoiseScale = Double("box_noise"),
            AuxiliaryLosses = settings.GetProperty("auxiliary").GetBoolean(),
            TrainingSizes = Int("size") == 0 ? Array.Empty<int>() : new[] { Int("size") },
        };
        if (groups != "r50") return options;
        // freeze_at: 0 and freeze_norm: True, which this library applies to ResNet-50 and deeper by itself.
        options.FreezeBackboneNormalization = true;
        options.TrainableBackboneLayers = 4;
        return options;
    }

    private static double[] Weights(string name, int[] shape)
    {
        // One-dimensional weights are normalization scales.
        string role = shape.Length == 1 && name.EndsWith(".weight", StringComparison.Ordinal)
            ? name.Substring(0, name.Length - "weight".Length) + "bn.weight"
            : name;
        double spread = Data.Value.GetProperty("spread").EnumerateObject()
            .Where(p => name.StartsWith(p.Name, StringComparison.Ordinal)).Select(p => p.Value.GetDouble()).DefaultIfEmpty(1.0).First();
        return YoloSegmentationReferenceTests.Weights(role, shape, Data.Value.GetProperty("gain").GetDouble()).Select(v => v * spread).ToArray();
    }

    /// <summary>The model of a case with its weights and the case's constant random draws, or its own generator, which can be saved.</summary>
    private static RTDETR<double> Loaded(string name, Action<RTDETROptions<double>>? configure = null, bool ownRandom = false)
    {
        var options = Options(name);
        configure?.Invoke(options);
        var model = new RTDETR<double>(options);
        model.LoadTorchWeights(TorchTensorSource.From((key, shape) => Weights(key, shape)));
        var draws = Data.Value.GetProperty("draws").GetProperty(Model(name).GetProperty("settings").GetProperty("draws").GetString() ?? string.Empty);
        if (!ownRandom) (typeof(RTDETR<double>).GetField("_trainingRandom", BindingFlags.Instance | BindingFlags.NonPublic) ?? throw new MissingFieldException("_trainingRandom"))
            .SetValue(model, new ConstantRandom(draws[0].GetDouble(), draws[1].GetInt32(), draws[2].GetInt32()));
        model.SetTrainingMode(false);
        return model;
    }

    /// <summary>The generator's draws: one uniform value, one label and one sign bit.</summary>
    private sealed class ConstantRandom : Random
    {
        private readonly double _uniform;
        private readonly int _label, _bit;

        public ConstantRandom(double uniform, int label, int bit) => (_uniform, _label, _bit) = (uniform, label, bit);

        public override double NextDouble() => _uniform;

        public override int Next(int maxValue) => maxValue == 2 ? _bit : Math.Min(_label, maxValue - 1);
    }

    private static Tensor<double> Wave(int[] size, double scale, params double[] phases)
    {
        var image = new Tensor<double>(new[] { phases.Length, 3, size[0], size[1] });
        int count = 3 * size[0] * size[1];
        for (int b = 0; b < phases.Length; b++)
            for (int i = 0; i < count; i++)
                image[(b * count) + i] = scale * (0.5 + (0.5 * Math.Sin((0.1 * i) + phases[b])));
        return image;
    }

    private static Tensor<double> Input(params double[] phases) => Wave(Ints("input"), 1.0, phases);

    private static Tensor<double> Image()
    {
        var image = Wave(Ints("image"), 255.0, 0.3);
        for (int i = 0; i < image.Length; i++) image[i] = Math.Round(image[i]);
        return image;
    }

    private static DetectionTrainingBatch<double> Targets()
    {
        int height = Ints("input")[0], width = Ints("input")[1];
        return new(Data.Value.GetProperty("objects").EnumerateArray().Select(image => image.EnumerateArray().Select(Doubles).Select(o =>
            new DetectionTrainingTarget<double>((int)o[0], (o[1] + o[3]) / 2 / width, (o[2] + o[4]) / 2 / height,
                (o[3] - o[1]) / width, (o[4] - o[2]) / height)).ToArray()).ToArray());
    }

    private static void AssertClose(double expected, double actual, double tolerance, string what)
        => Assert.True(Math.Abs(expected - actual) <= tolerance * Math.Max(1.0, Math.Abs(expected)),
            $"{what}: reference {expected:R}, AiDotNet {actual:R}.");

    /// <summary>For sums that can be far below 1.</summary>
    private static void AssertRatio(double expected, double actual, double tolerance, string what)
        => Assert.True(Math.Abs(expected - actual) <= tolerance * Math.Abs(expected), $"{what}: reference {expected:R}, AiDotNet {actual:R}.");

    /// <summary>Predict's class logits, and its raw boxes after their sigmoid.</summary>
    private static void AssertOutputs(JsonElement expected, string name, RTDETR<double> model, double tolerance, string what)
    {
        var actual = model.Predict(Input(0.3)).ToArray();
        int logits = Model(name).GetProperty("settings").GetProperty("queries").GetInt32() * model.NumClasses;
        int stride = Data.Value.GetProperty("stride").GetInt32();
        var samples = Doubles(expected);
        Assert.Equal((actual.Length + stride - 1) / stride, samples.Length);
        for (int k = 0; k < samples.Length; k++)
        {
            int i = k * stride;
            AssertClose(samples[k], i < logits ? actual[i] : 1 / (1 + Math.Exp(-actual[i])), tolerance, $"{what} output {i}");
        }
    }

    private static void AssertDetections(JsonElement expected, IReadOnlyList<Detection<double>> actual, string what)
    {
        var rows = expected.EnumerateArray().Select(Doubles).ToArray();
        Assert.NotEmpty(rows);
        Assert.Equal(rows.Length, actual.Count);
        for (int i = 0; i < rows.Length; i++)
        {
            var (x1, y1, x2, y2) = actual[i].Box.ToXYXY();
            double[] values = { x1, y1, x2, y2, actual[i].Confidence };
            Assert.Equal((int)rows[i][5], actual[i].ClassId);
            for (int k = 0; k < values.Length; k++) AssertClose(rows[i][k], values[k], 1e-8, $"{what} detection {i} value {k}");
        }
    }

    [Theory]
    [InlineData("Default")]
    [InlineData("KeptLabels")]
    [InlineData("NoNoise")]
    [InlineData("NoDenoising")]
    [InlineData("MoreLevels")]
    [InlineData("LearnedQueries")]
    [InlineData("EarlierLayer")]
    [InlineData("NoAuxiliaryLosses")]
    [InlineData("NoEncoderLayer")]
    [InlineData("OtherSizes")]
    [InlineData("TrainingSize")]
    [InlineData("MediumOptimizer")]
    public void OutputsLossAndGradients_WithTheSameWeights_MatchTheAuthorsCode(string name)
    {
        var expected = Model(name);
        using var model = Loaded(name);
        AssertOutputs(expected.GetProperty("outputs"), name, model, 1e-8, name);

        model.SetTrainingMode(true);
        using var tape = new GradientTape<double>();
        var targets = Targets();
        var total = model.Objective(model.PrepareTrainingForward(targets)(Input(0.3, 1.1)), targets);
        var parameters = TensorModelTrainer<double>.LiveTrainableTensors(model);
        var gradients = tape.ComputeGradients(total, parameters);
        AssertClose(expected.GetProperty("loss").GetDouble(), total.ToArray()[0], 1e-8, $"{name} loss");
        double absolute = 0, squares = 0, weighted = 0;
        foreach (var parameter in parameters)
        {
            if (!gradients.TryGetValue(parameter, out var gradient)) continue;
            double[] g = gradient.ToArray(), w = parameter.ToArray();
            absolute += g.Sum(v => Math.Abs(v));
            squares += g.Sum(v => v * v);
            weighted += g.Zip(w, (a, b) => a * b).Sum();
        }
        AssertClose(expected.GetProperty("gradient_abs_sum").GetDouble(), absolute, 1e-6, $"{name} sum |gradient|");
        AssertClose(expected.GetProperty("gradient_square_sum").GetDouble(), squares, 1e-6, $"{name} sum gradient^2");
        AssertClose(expected.GetProperty("gradient_weight_sum").GetDouble(), weighted, 1e-6, $"{name} sum gradient * weight");
    }

    [Theory]
    [InlineData("Default")]
    [InlineData("TrainingSize")]
    [InlineData("MediumOptimizer")]
    [InlineData("LargeOptimizer")]
    public void TrainingSteps_UpdateTheWeightsAndTheirAverageAsTheAuthorsCodeDoes(string name)
    {
        var expected = Model(name);
        using var trained = Loaded(name, o => o.WeightAveraging = new WeightAveragingOptions { Enabled = false });
        using var averaged = Loaded(name);
        var trainable = new HashSet<Tensor<double>>(TensorModelTrainer<double>.TrainableTensors((IParameterChunkSource<double>)trained), TensorIdentity.Instance);
        var before = State(trained);

        foreach (var (loss, step) in Doubles(expected.GetProperty("trained_losses")).Select((loss, i) => (loss, i + 1)))
        {
            trained.TrainDetections(Input(0.3, 1.1), Targets());
            averaged.TrainDetections(Input(0.3, 1.1), Targets());
            AssertClose(loss, trained.GetLastLoss(), 1e-7, $"{name} loss of step {step}");
            // The average is only kept, not trained on.
            Assert.Equal(trained.GetLastLoss(), averaged.GetLastLoss());
        }

        var after = State(trained);
        foreach (string part in new[] { "backbone", "rest" })
        {
            double absolute = 0, squares = 0, weighted = 0;
            foreach (var (id, tensor, values) in after)
            {
                if (!trainable.Contains(tensor) || id.Contains("Backbone") != (part == "backbone")) continue;
                var start = before.Single(b => b.Id == id).Values;
                for (int i = 0; i < values.Length; i++)
                {
                    double update = values[i] - start[i];
                    absolute += Math.Abs(update);
                    squares += update * update;
                    weighted += update * start[i];
                }
            }
            AssertRatio(expected.GetProperty(part + "_update_abs_sum").GetDouble(), absolute, 1e-5, $"{name} {part} sum |update|");
            AssertRatio(expected.GetProperty(part + "_update_square_sum").GetDouble(), squares, 1e-5, $"{name} {part} sum update^2");
            AssertClose(expected.GetProperty(part + "_update_weight_sum").GetDouble(), weighted, 1e-6, $"{name} {part} sum update * weight");
        }

        double lag = State(averaged).Zip(after, (a, t) => a.Values.Zip(t.Values, (x, y) => Math.Abs(x - y)).Sum()).Sum();
        AssertRatio(expected.GetProperty("average_lag_abs_sum").GetDouble(), lag, 1e-4, $"{name} sum |average - weights|");
        AssertOutputs(expected.GetProperty("trained_outputs"), name, trained, 1e-6, name + " trained");
        AssertOutputs(expected.GetProperty("averaged_outputs"), name, averaged, 1e-6, name + " averaged");
    }

    /// <summary>Every weight and running statistic of the model.</summary>
    private static List<(string Id, Tensor<double> Tensor, double[] Values)> State(RTDETR<double> model)
        => model.GetParameterStateChunks().Select(chunk => (chunk.StableId, chunk.Tensor, chunk.Tensor.ToArray())).ToList();

    private sealed class TensorIdentity : IEqualityComparer<Tensor<double>>
    {
        internal static readonly TensorIdentity Instance = new();
        public bool Equals(Tensor<double>? x, Tensor<double>? y) => ReferenceEquals(x, y);
        public int GetHashCode(Tensor<double> tensor) => System.Runtime.CompilerServices.RuntimeHelpers.GetHashCode(tensor);
    }

    [Fact]
    public void Detect_OnANonSquareImage_MatchesTheAuthorsCode()
    {
        using var model = Loaded("Default", o => o.MaxDetections = o.NumQueries);
        var expected = Model("Default").GetProperty("detections");
        AssertDetections(expected, model.Detect(Image()).Detections, "Default");

        // Suppression runs only when the options ask for it.
        Assert.Equal(1.0, model.EffectiveNmsThreshold(0.1));
        using var suppressing = Loaded("Default", o => (o.MaxDetections, o.NmsThreshold, o.AgnosticNms) = (o.NumQueries, 0.01, true));
        Assert.Equal(0.01, suppressing.EffectiveNmsThreshold(0.01));
        // The boxes above don't overlap; a larger width and height bias in every layer's box head makes them.
        foreach (var detector in new[] { model, suppressing })
        {
            detector.LoadTorchWeights(TorchTensorSource.From((key, shape) =>
            {
                var values = Weights(key, shape);
                if (System.Text.RegularExpressions.Regex.IsMatch(key, @"dec_bbox_head\.\d+\.layers\.2\.bias$")) (values[2], values[3]) = (values[2] + 3, values[3] + 3);
                return values;
            }));
        }

        var all = model.Detect(Image()).Detections;
        var kept = suppressing.Detect(Image()).Detections;
        Assert.InRange(kept.Count, 1, all.Count - 1);
        for (int i = 0; i < kept.Count; i++)
            for (int j = 0; j < i; j++) Assert.True(kept[i].Box.IoU(kept[j].Box) <= 0.01);
    }

    [Theory]
    [InlineData("Nano")]
    [InlineData("MediumFast")]
    public async Task PublishedCheckpoint_DetectsWhatTheAuthorsCodeDetects(string name)
    {
        var expected = Data.Value.GetProperty("published").GetProperty(name);
        string checkpoint = await PublishedDetectionCheckpoints.CheckpointAsync(Release, "RTDETR_CHECKPOINTS",
            expected.GetProperty("file").GetString() ?? string.Empty, expected.GetProperty("sha256").GetString() ?? string.Empty);
        // Every option not named here stays at its default.
        using var model = new RTDETR<double>(name == "Nano"
            ? new RTDETROptions<double> { Size = ModelSize.Nano }
            : new RTDETROptions<double> { Size = ModelSize.Medium, EncoderExpansion = 0.5, EvaluationDecoderLayer = 2 });
        await model.LoadWeightsAsync(checkpoint);
        model.SetTrainingMode(false);

        var detections = model.Detect(PublishedDetectionCheckpoints.Photograph()).Detections;

        PublishedDetectionCheckpoints.AssertDetections(expected.GetProperty("detections"), detections, "RT-DETR " + name);
        Assert.All(detections, d => Assert.Equal(model.ClassNames[d.ClassId], d.ClassName));
    }

    [Theory]
    [InlineData(ModelSize.Nano, ResNetVariant.ResNet18, 256, 1024, 0.5, 3, 1e-5)]
    [InlineData(ModelSize.Small, ResNetVariant.ResNet34, 256, 1024, 0.5, 4, 1e-5)]
    [InlineData(ModelSize.Medium, ResNetVariant.ResNet50, 256, 1024, 1.0, 6, 1e-5)]
    [InlineData(ModelSize.Large, ResNetVariant.ResNet101, 384, 2048, 1.0, 6, 1e-6)]
    public void Defaults_AreTheAuthors(ModelSize size, ResNetVariant backbone, int width, int feedForward, double expansion, int layers, double backboneRate)
    {
        var settings = RtdetrSettings.Create(new ObjectDetectionOptions<double> { Size = size });
        Assert.Equal((backbone, width, feedForward, expansion, layers, layers - 1), (settings.Backbone, settings.EncoderHidden,
            settings.EncoderFeedForward, settings.EncoderExpansion, settings.DecoderLayers, settings.EvaluationLayer));
        Assert.Equal((backboneRate, 1e-4, 1e-4, 0.1), (settings.BackboneLearningRate, settings.LearningRate, settings.WeightDecay, settings.MaxGradientNorm));
        Assert.Equal((1, 3, 0.0, 0.0, 3, false, true), (settings.EncoderLayers, settings.EncoderBlocks, settings.EncoderDropout,
            settings.DecoderDropout, settings.Levels, settings.LearnedQueries, settings.AuxiliaryLosses));
        Assert.Equal(new[] { 480, 512, 544, 576, 608, 640, 640, 640, 672, 704, 736, 768, 800 }, settings.TrainingSizes);
        Assert.Equal(size is ModelSize.Medium or ModelSize.Large, settings.PublishedFreezesStem);
        Assert.Throws<ArgumentException>(() => RtdetrSettings.Create(new ObjectDetectionOptions<double> { Size = ModelSize.XLarge }));
    }

    [Fact]
    public void Dropout_ActsInTrainingOnly()
    {
        foreach (var configure in new Action<RTDETROptions<double>>[] { o => o.EncoderDropout = 0.5, o => o.DecoderDropout = 0.5 })
        {
            using var model = Loaded("Default", configure);
            AssertOutputs(Model("Default").GetProperty("outputs"), "Default", model, 1e-8, "dropout off");
            model.SetTrainingMode(true);
            Assert.NotEqual(model.Predict(Input(0.3)).ToArray(), model.Predict(Input(0.3)).ToArray());
        }
    }

    [Fact]
    public void BackboneLearningRate_OfZero_FreezesTheBackbone()
    {
        using var model = Loaded("Default", o => o.BackboneLearningRate = 0);
        var before = State(model);
        model.TrainDetections(Input(0.3, 1.1), Targets());
        var changed = State(model).Zip(before, (a, b) => (a.Id, Moved: !a.Values.SequenceEqual(b.Values))).Where(c => c.Moved).ToList();
        Assert.NotEmpty(changed);
        Assert.DoesNotContain(changed, c => c.Id.Contains("Backbone"));
    }

    [Fact]
    public void WeightAveraging_ContinuesFromTheTrainedWeights_AndRestartsWhenWeightsAreReplaced()
    {
        // Without a warmup a decay of 1 keeps the first weights, and training continues underneath.
        using var held = Loaded("Default", o => o.WeightAveraging = new WeightAveragingOptions { Decay = 1, WarmupSteps = 0 });
        using var plain = Loaded("Default", o => o.WeightAveraging = new WeightAveragingOptions { Enabled = false });
        var start = held.GetParameters().ToArray();
        for (int step = 0; step < 2; step++)
        {
            held.TrainDetections(Input(0.3, 1.1), Targets());
            plain.TrainDetections(Input(0.3, 1.1), Targets());
            Assert.Equal(start, held.GetParameters().ToArray());
            Assert.Equal(plain.GetLastLoss(), held.GetLastLoss());
        }

        // Replaced weights are where training and the average start again.
        var replaced = plain.GetParameters();
        held.SetParameters(replaced);
        held.TrainDetections(Input(0.3, 1.1), Targets());
        Assert.Equal(replaced.ToArray(), held.GetParameters().ToArray());

        // d(n) = Decay * (1 - exp(-n / WarmupSteps)): 1 - 1/e of the decay after as many steps as the warmup has.
        Assert.Equal(0.9999 * (1 - (1 / Math.E)), new WeightAveragingOptions().DecayAt(2000), 12);
        Assert.Equal(0.9, new WeightAveragingOptions { Decay = 0.9, WarmupSteps = 0 }.DecayAt(1));

        Assert.Throws<ArgumentOutOfRangeException>(() => new WeightAveragingOptions { Decay = 1.1 }.Validate());
        Assert.Throws<ArgumentOutOfRangeException>(() => new WeightAveragingOptions { WarmupSteps = -1 }.Validate());
    }

    [Fact]
    public async Task LoadedWeights_SurviveCopyingSavingAndTheBuilder()
    {
        using var model = Loaded("Default", ownRandom: true);
        var input = Input(0.3);
        // After a step the model holds the averaged weights; every copy must carry those.
        model.TrainDetections(Input(0.3, 1.1), Targets());
        var expected = model.Predict(input).ToArray();
        Assert.Equal(expected, Assert.IsType<RTDETR<double>>(model.DeepCopy()).Predict(input).ToArray());
        Assert.Equal(expected, Assert.IsType<RTDETR<double>>(model.Clone()).Predict(input).ToArray());

        string path = Path.Combine(Path.GetTempPath(), Guid.NewGuid().ToString("N") + ".weights");
        try
        {
            model.SaveWeights(path);
            using var loaded = new RTDETR<double>(Options("Default"));
            await loaded.LoadWeightsAsync(path);
            loaded.SetTrainingMode(false);
            Assert.Equal(expected, loaded.Predict(input).ToArray());

            // Another layout and an earlier version are refused by name, not misread.
            using var other = new RTDETR<double>(Options("MoreLevels"));
            Assert.Contains("3 levels", (await Assert.ThrowsAsync<InvalidDataException>(() => other.LoadWeightsAsync(path))).Message);
            byte[] bytes = File.ReadAllBytes(path);
            bytes[4] = 2;
            File.WriteAllBytes(path, bytes);
            Assert.Contains("version 2, written by AiDotNet 0.234.0 or later", (await Assert.ThrowsAsync<InvalidDataException>(() => loaded.LoadWeightsAsync(path))).Message);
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

        using var trained = Loaded("Default");
        using var built = Loaded("Default");
        trained.TrainDetections(Input(0.3, 1.1), Targets());
        new AiModelBuilder<double, Tensor<double>, Tensor<double>>().ConfigureModel(built).TrainDetections(Input(0.3, 1.1), Targets());
        Assert.Equal(trained.GetParameters().ToArray(), built.GetParameters().ToArray());
    }

    [Fact]
    public void InvalidSettings_AreRefused()
    {
        AssertRefused<NotSupportedException>(o => o.TaskAlignedLoss = new());
        AssertRefused<NotSupportedException>(o => o.TwoStageLoss = new());
        AssertRefused<NotSupportedException>(o => o.Rcnn = new());
        AssertRefused<NotSupportedException>(o => o.Detr = new());
        AssertRefused<NotSupportedException>(o => o.UseMultiScale = true);
        AssertRefused<ArgumentException>(o => o.AgnosticNms = true);
        AssertRefused<ArgumentException>(o => o.PaddingValue = 114);
        AssertRefused<ArgumentException>(o => o.Architecture = DetectionArchitecture.YOLOv8);
        AssertRefused<ArgumentOutOfRangeException>(o => o.WeightAveraging = new() { Decay = 2 });
        AssertRefused<ArgumentException>(o => o.NumHeads = 5);
        AssertRefused<ArgumentException>(o => o.EncoderHiddenDimension = 30);
        AssertRefused<ArgumentException>(o => o.EvaluationDecoderLayer = 3);
        AssertRefused<ArgumentException>(o => o.EncoderExpansion = 0.001);
        AssertRefused<ArgumentException>(o => o.TrainingSizes = new[] { 100 });
        AssertRefused<ArgumentException>(o => o.Backbone = BackboneType.CSPDarknet);
        AssertRefused<ArgumentOutOfRangeException>(o => o.NumQueries = 0);
        AssertRefused<ArgumentOutOfRangeException>(o => o.DecoderLayers = 0);
        AssertRefused<ArgumentOutOfRangeException>(o => o.EncoderLayers = -1);
        AssertRefused<ArgumentOutOfRangeException>(o => o.FeatureLevels = 2);
        AssertRefused<ArgumentOutOfRangeException>(o => o.DecoderDropout = 1);
        AssertRefused<ArgumentOutOfRangeException>(o => o.EncoderDropout = -0.1);
        AssertRefused<ArgumentOutOfRangeException>(o => o.LearningRate = 0);
        AssertRefused<ArgumentOutOfRangeException>(o => o.WeightDecay = -1);
        AssertRefused<ArgumentOutOfRangeException>(o => o.MaxGradientNorm = double.NaN);
        AssertRefused<ArgumentOutOfRangeException>(o => o.LabelNoiseRatio = 2);
        AssertRefused<ArgumentOutOfRangeException>(o => o.PositionalTemperature = 0);
    }

    private static void AssertRefused<TException>(Action<RTDETROptions<double>> configure) where TException : Exception
    {
        var options = Options("Default");
        configure(options);
        Assert.Throws<TException>(() => new RTDETR<double>(options));
    }

    [Fact]
    public void Checkpoint_WithOtherClasses_NamesTheClassCount()
    {
        var options = Options("Default");
        options.NumClasses = 7;
        using var model = new RTDETR<double>(options);
        var state = new Dictionary<string, Tensor<float>> { ["decoder.enc_score_head.weight"] = new(new[] { 5, 24 }) };
        Assert.Contains("NumClasses = 5", Assert.Throws<InvalidDataException>(() => model.LoadTorchWeights(TorchTensorSource.From(state))).Message);
    }
}
