using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Reflection;
using System.Text.Json;
using System.Threading.Tasks;
using AiDotNet.ComputerVision;
using AiDotNet.ComputerVision.Detection;
using AiDotNet.ComputerVision.Detection.Backbones;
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
/// DINO against the authors' code (tools/reference-data/dino_reference.py). Both sides fill every state-dict tensor from the
/// same formula by name and draw the same noise; the predictions, the training loss with its denoising queries, its gradients,
/// the losses and weights of several training steps and the detections of a non-square image must then agree, on ResNet and
/// Swin backbones, for the default layout and with each option changed. The published 4-scale checkpoint must detect the same
/// objects in a photograph.
/// </summary>
public class DinoReferenceTests
{
    // checkpoint0011_4scale.pth in the list of the authors' README.
    private const string Published = "https://drive.usercontent.google.com/download?id=1eeAHgu-fzp28PGdIjeLe-pzGPMG2r2G_&export=download&confirm=t";

    private static readonly Lazy<JsonElement> Data = new(() =>
    {
        string relative = Path.Combine("tests", "AiDotNet.Tests", "ComputerVision", "ReferenceData", "dino_reference.json");
        var dir = new DirectoryInfo(AppContext.BaseDirectory);
        while (dir is not null && !File.Exists(Path.Combine(dir.FullName, relative))) dir = dir.Parent;
        string path = Path.Combine(dir?.FullName ?? throw new FileNotFoundException(relative), relative);
        return JsonDocument.Parse(File.ReadAllText(path)).RootElement;
    });

    private static JsonElement Model(string name) => Data.Value.GetProperty("models").GetProperty(name);

    private static double[] Doubles(JsonElement e) => e.EnumerateArray().Select(v => v.GetDouble()).ToArray();

    private static int[] Ints(string name) => Data.Value.GetProperty(name).EnumerateArray().Select(v => v.GetInt32()).ToArray();

    private static DINOOptions<double> Options(string name)
    {
        var settings = Model(name).GetProperty("settings");
        int Int(string key) => settings.GetProperty(key).GetInt32();
        double Double(string key) => settings.GetProperty(key).GetDouble();
        bool swin = settings.GetProperty("backbone").GetString() == "swin";
        return new DINOOptions<double>
        {
            Backbone = swin ? BackboneType.SwinT : BackboneType.ResNet18,
            BackboneWindowSize = swin ? Int("window") : null,
            BackboneStochasticDepth = swin ? 0 : null,
            NumClasses = Data.Value.GetProperty("num_classes").GetInt32(),
            InputSize = Ints("sides"),
            ConfidenceThreshold = Data.Value.GetProperty("confidence").GetDouble(),
            BackboneFeatureLevels = Int("backbone_levels"),
            FeatureLevels = Int("levels"),
            HiddenDimension = Int("width"),
            NumHeads = Int("heads"),
            FeedForwardDimension = Int("feed_forward"),
            NumEncoderLayers = Int("encoder_layers"),
            NumDecoderLayers = Int("layers"),
            EncoderSamplingPoints = Int("encoder_points"),
            NumSamplingPoints = Int("points"),
            NumQueries = Int("queries"),
            PositionalTemperature = Double("temperature"),
            SharedDecoderHeads = settings.GetProperty("shared").GetBoolean(),
            DenoisingQueries = Int("denoising"),
            LabelNoiseRatio = Double("label_noise"),
            BoxNoiseScale = Double("box_noise"),
            AuxiliaryLosses = settings.GetProperty("auxiliary").GetBoolean(),
            EncoderLossWeight = Double("encoder_loss"),
        };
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
    private static DINO<double> Loaded(string name, Action<DINOOptions<double>>? configure = null, bool ownRandom = false)
    {
        var options = Options(name);
        configure?.Invoke(options);
        var model = new DINO<double>(options);
        model.LoadTorchWeights(TorchTensorSource.From((key, shape) => Weights(key, shape)));
        if (!ownRandom) SetDraws(model, name);
        model.SetTrainingMode(false);
        return model;
    }

    private static void SetDraws(DINO<double> model, string name)
    {
        var draws = Data.Value.GetProperty("draws").GetProperty(Model(name).GetProperty("settings").GetProperty("draws").GetString() ?? string.Empty);
        (typeof(DINO<double>).GetField("_denoisingRandom", BindingFlags.Instance | BindingFlags.NonPublic) ?? throw new MissingFieldException("_denoisingRandom"))
            .SetValue(model, new ConstantRandom(draws[0].GetDouble(), draws[1].GetInt32(), draws[2].GetInt32()));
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
    private static void AssertOutputs(JsonElement expected, string name, DINO<double> model, double tolerance, string what)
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
    [InlineData("ManyDenoisingQueries")]
    [InlineData("FiveLevels")]
    [InlineData("MoreLevels")]
    [InlineData("SeparateHeads")]
    [InlineData("NoAuxiliaryLosses")]
    [InlineData("NoEncoderLayer")]
    [InlineData("OtherSizes")]
    [InlineData("Swin")]
    [InlineData("SwinFiveLevels")]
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
    [InlineData("SeparateHeads")]
    [InlineData("Swin")]
    public void TrainingSteps_UpdateTheWeightsAsTheAuthorsCodeDoes(string name)
    {
        var expected = Model(name);
        using var trained = Loaded(name);
        var trainable = new HashSet<Tensor<double>>(TensorModelTrainer<double>.TrainableTensors((IParameterChunkSource<double>)trained), TensorIdentity.Instance);
        var before = State(trained);

        foreach (var (loss, step) in Doubles(expected.GetProperty("trained_losses")).Select((loss, i) => (loss, i + 1)))
        {
            trained.TrainDetections(Input(0.3, 1.1), Targets());
            AssertClose(loss, trained.GetLastLoss(), 1e-7, $"{name} loss of step {step}");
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

        AssertOutputs(expected.GetProperty("trained_outputs"), name, trained, 1e-6, name + " trained");
    }

    /// <summary>Every weight and running statistic of the model.</summary>
    private static List<(string Id, Tensor<double> Tensor, double[] Values)> State(DINO<double> model)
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
        Assert.True(suppressing.Detect(Image()).Detections.Count < expected.GetArrayLength());
    }

    [Fact]
    public async Task PublishedCheckpoint_DetectsWhatTheAuthorsCodeDetects()
    {
        var expected = Data.Value.GetProperty("published");
        string checkpoint = await PublishedDetectionCheckpoints.CheckpointAsync(Published, "DINO_CHECKPOINTS",
            expected.GetProperty("file").GetString() ?? string.Empty, expected.GetProperty("sha256").GetString() ?? string.Empty, appendFile: false);
        // Every option not named here stays at its default; the authors number the classes by COCO category id.
        using var model = new DINO<double>(new DINOOptions<double> { NumClasses = 91 });
        await model.LoadWeightsAsync(checkpoint);
        model.SetTrainingMode(false);

        var detections = model.Detect(PublishedDetectionCheckpoints.Photograph()).Detections;

        PublishedDetectionCheckpoints.AssertDetections(expected.GetProperty("detections"), detections, "DINO");
        Assert.All(detections, d => Assert.Equal(model.ClassNames[d.ClassId], d.ClassName));
    }

    [Theory]
    [InlineData(ModelSize.Medium, null, 0, 0.0, 3)]
    [InlineData(ModelSize.Large, SwinVariant.SwinLarge, 12, 0.2, 3)]
    [InlineData(ModelSize.XLarge, SwinVariant.SwinLarge, 12, 0.2, 4)]
    public void Defaults_AreTheAuthors(ModelSize size, SwinVariant? swin, int window, double stochasticDepth, int backboneLevels)
    {
        var settings = DinoSettings.Create(new ObjectDetectionOptions<double> { Size = size });
        Assert.Equal((swin, backboneLevels, backboneLevels + 1, stochasticDepth), (settings.Swin, settings.BackboneLevels, settings.Levels, settings.StochasticDepth));
        if (swin is null) Assert.Equal(ResNetVariant.ResNet50, settings.ResNet);
        else Assert.Equal(window, settings.WindowSize);
        Assert.Equal((256, 8, 2048, 6, 6, 900, 4, 4, 20.0, 0.0), (settings.Hidden, settings.Heads, settings.FeedForward, settings.EncoderLayers,
            settings.DecoderLayers, settings.Queries, settings.EncoderPoints, settings.DecoderPoints, settings.PositionalTemperature, settings.Dropout));
        Assert.Equal((100, 0.5, 0.4, true, true, 1.0), (settings.DenoisingQueries, settings.LabelNoiseRatio, settings.BoxNoiseScale,
            settings.SharedHeads, settings.AuxiliaryLosses, settings.EncoderLossWeight));
        Assert.Equal((1e-4, 1e-5, 1e-4, 0.1), (settings.LearningRate, settings.BackboneLearningRate, settings.WeightDecay, settings.MaxGradientNorm));
    }

    [Fact]
    public void DropoutAndStochasticDepth_ActInTrainingOnly()
    {
        foreach (var (name, configure) in new (string, Action<DINOOptions<double>>)[]
        {
            ("Default", o => o.Dropout = 0.5), ("Swin", o => o.BackboneStochasticDepth = 0.9)
        })
        {
            using var model = Loaded(name, configure);
            AssertOutputs(Model(name).GetProperty("outputs"), name, model, 1e-8, name + " off");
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

    [Theory]
    [InlineData("Default")]
    [InlineData("Swin")]
    public async Task LoadedWeights_SurviveCopyingSavingAndTheBuilder(string name)
    {
        using var model = Loaded(name, ownRandom: true);
        var input = Input(0.3);

        // A copy also trains like its original: from published weights the stem, first stage and batch norms stay fixed.
        using var copy = Assert.IsType<DINO<double>>(model.Clone());
        copy.TrainDetections(Input(0.3, 1.1), Targets());
        model.TrainDetections(Input(0.3, 1.1), Targets());
        Assert.Equal(model.GetParameters().ToArray(), copy.GetParameters().ToArray());
        var expected = model.Predict(input).ToArray();
        Assert.Equal(expected, Assert.IsType<DINO<double>>(model.DeepCopy()).Predict(input).ToArray());
        Assert.Equal(expected, Assert.IsType<DINO<double>>(model.Clone()).Predict(input).ToArray());

        string path = Path.Combine(Path.GetTempPath(), Guid.NewGuid().ToString("N") + ".weights");
        try
        {
            model.SaveWeights(path);
            using var loaded = new DINO<double>(Options(name));
            await loaded.LoadWeightsAsync(path);
            loaded.SetTrainingMode(false);
            Assert.Equal(expected, loaded.Predict(input).ToArray());

            // Another layout and an earlier version are refused by name, not misread.
            using var other = new DINO<double>(Options("MoreLevels"));
            Assert.Contains("width 32/48", (await Assert.ThrowsAsync<InvalidDataException>(() => other.LoadWeightsAsync(path))).Message);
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

        using var trained = Loaded(name);
        using var built = Loaded(name);
        trained.TrainDetections(Input(0.3, 1.1), Targets());
        new AiModelBuilder<double, Tensor<double>, Tensor<double>>().ConfigureModel(built).TrainDetections(Input(0.3, 1.1), Targets());
        Assert.Equal(trained.GetParameters().ToArray(), built.GetParameters().ToArray());
    }

    /// <summary>
    /// The start of a file that DINO of the AiDotNet 0.236.1 package saved (tools/reference-data/README.md). The whole file is
    /// 90 MB; the version is refused before anything after it is read.
    /// </summary>
    [Fact]
    public async Task WeightsSavedByAnEarlierRelease_AreRefusedBeforeAnythingChanges()
    {
        string directory = AppContext.BaseDirectory, relative = Path.Combine("tests", "AiDotNet.Tests", "ComputerVision", "ReferenceData", "dino_0_236_1_head.bin");
        while (!File.Exists(Path.Combine(directory, relative)))
            directory = Path.GetDirectoryName(directory) ?? throw new FileNotFoundException(relative);
        using var model = Loaded("Default");
        var before = State(model);
        var output = model.Predict(Input(0.3)).ToArray();

        string message = (await Assert.ThrowsAsync<InvalidDataException>(() => model.LoadWeightsAsync(Path.Combine(directory, relative)))).Message;

        Assert.Contains("version 2, written by AiDotNet 0.234.0 or later", message);
        Assert.Contains("this build reads version 3", message);
        Assert.Contains("Load the authors' published checkpoint with LoadWeightsAsync, train the model again", message);
        Assert.All(State(model).Zip(before, (a, b) => (a, b)), pair => Assert.Equal(pair.b.Values, pair.a.Values));
        Assert.Equal(output, model.Predict(Input(0.3)).ToArray());
    }

    [Theory]
    [InlineData(null, false)]
    [InlineData(true, false)]
    [InlineData(false, true)]
    public void FreezeBackboneNormalization_SetByTheUser_OutlivesPublishedWeights(bool? freeze, bool moves)
    {
        // Loaded reads a state dict of the authors' format, as a published checkpoint would.
        using var model = Loaded("Default", o => o.FreezeBackboneNormalization = freeze);
        var before = State(model);
        model.TrainDetections(Input(0.3, 1.1), Targets());
        // The backbone's convolutions have no bias, so its one-dimensional tensors belong to the batch norms.
        bool moved = State(model).Zip(before, (a, b) => a.Id.Contains("Backbone") && a.Tensor.Rank == 1 && !a.Values.SequenceEqual(b.Values)).Any(m => m);
        Assert.Equal(moves, moved);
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
        AssertRefused<ArgumentException>(o => o.HiddenDimension = 48);
        AssertRefused<ArgumentException>(o => o.FeatureLevels = 2);
        AssertRefused<ArgumentException>(o => o.Backbone = BackboneType.CSPDarknet);
        AssertRefused<ArgumentException>(o => o.BackboneWindowSize = 7);
        AssertRefused<ArgumentException>(o => o.BackboneStochasticDepth = 0.1);
        AssertRefused<ArgumentException>(o => (o.Backbone, o.FreezeBackboneNormalization) = (BackboneType.SwinT, true));
        AssertRefused<ArgumentException>(o => o.SetPredictionLoss = new() { ClassificationLoss = SetPredictionClassificationLoss.SoftmaxCrossEntropy });
        AssertRefused<ArgumentOutOfRangeException>(o => o.NumQueries = 0);
        AssertRefused<ArgumentOutOfRangeException>(o => o.NumDecoderLayers = 0);
        AssertRefused<ArgumentOutOfRangeException>(o => o.NumEncoderLayers = -1);
        AssertRefused<ArgumentOutOfRangeException>(o => o.BackboneFeatureLevels = 5);
        AssertRefused<ArgumentOutOfRangeException>(o => o.Dropout = 1);
        AssertRefused<ArgumentOutOfRangeException>(o => o.LearningRate = 0);
        AssertRefused<ArgumentOutOfRangeException>(o => o.WeightDecay = -1);
        AssertRefused<ArgumentOutOfRangeException>(o => o.MaxGradientNorm = double.NaN);
        AssertRefused<ArgumentOutOfRangeException>(o => o.EncoderLossWeight = -1);
        AssertRefused<ArgumentOutOfRangeException>(o => o.LabelNoiseRatio = 2);
        AssertRefused<ArgumentOutOfRangeException>(o => o.PositionalTemperature = 0);

        // The message names the option and its range.
        string message = Assert.Throws<ArgumentOutOfRangeException>(() => new DINOOptions<double> { BackboneFeatureLevels = 5 }.Validate()).Message;
        Assert.Contains("BackboneFeatureLevels must be from 1 to 4", message);
    }

    private static void AssertRefused<TException>(Action<DINOOptions<double>> configure) where TException : Exception
    {
        var options = Options("Default");
        configure(options);
        Assert.Throws<TException>(() => new DINO<double>(options));
    }

    [Fact]
    public void Checkpoint_WithOtherClasses_NamesTheClassCount()
    {
        var options = Options("Default");
        options.NumClasses = 7;
        using var model = new DINO<double>(options);
        var state = new Dictionary<string, Tensor<float>> { ["transformer.enc_out_class_embed.weight"] = new(new[] { 5, 32 }) };
        Assert.Contains("NumClasses = 5", Assert.Throws<InvalidDataException>(() => model.LoadTorchWeights(TorchTensorSource.From(state))).Message);
    }
}
