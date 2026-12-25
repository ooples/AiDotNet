using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Net.Http;
using System.Reflection;
using System.Text.Json;
using System.Threading.Tasks;
using AiDotNet.ComputerVision;
using AiDotNet.ComputerVision.Detection;
using AiDotNet.ComputerVision.Detection.ObjectDetection;
using AiDotNet.ComputerVision.Detection.ObjectDetection.DETR;
using AiDotNet.ComputerVision.Detection.ObjectDetection.YOLO;
using AiDotNet.ComputerVision.Weights;
using AiDotNet.ModelLoading;
using AiDotNet.Models.Options;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.ComputerVision;

/// <summary>
/// DETR against the authors' code (tools/reference-data/detr_reference.py). Both sides fill every state-dict tensor from the
/// same formula by name; the outputs of every decoder layer, the training loss, its gradients, the losses and weights of 20
/// training steps and the detections of a non-square image must then agree, for the default layout and with each option changed. The
/// published detr-r50 must detect the same objects in a photograph.
/// </summary>
public class DetrReferenceTests
{
    private const string Release = "https://dl.fbaipublicfiles.com/detr/";

    private static readonly Lazy<JsonElement> Data = new(() =>
    {
        string relative = Path.Combine("tests", "AiDotNet.Tests", "ComputerVision", "ReferenceData", "detr_reference.json");
        var dir = new DirectoryInfo(AppContext.BaseDirectory);
        while (dir is not null && !File.Exists(Path.Combine(dir.FullName, relative))) dir = dir.Parent;
        string path = Path.Combine(dir?.FullName ?? throw new FileNotFoundException(relative), relative);
        return JsonDocument.Parse(File.ReadAllText(path)).RootElement;
    });

    private static JsonElement Model(string name) => Data.Value.GetProperty("models").GetProperty(name);

    private static double[] Doubles(JsonElement e) => e.EnumerateArray().Select(v => v.GetDouble()).ToArray();

    private static int[] Ints(string name) => Data.Value.GetProperty(name).EnumerateArray().Select(v => v.GetInt32()).ToArray();

    private static ObjectDetectionOptions<double> Options(string name)
    {
        var settings = Model(name).GetProperty("settings");
        int Int(string key) => settings.GetProperty(key).GetInt32();
        return new ObjectDetectionOptions<double>
        {
            Backbone = BackboneType.ResNet18,
            NumClasses = Data.Value.GetProperty("num_classes").GetInt32(),
            InputSize = Ints("sides"),
            ConfidenceThreshold = Data.Value.GetProperty("confidence").GetDouble(),
            Detr = new DetrOptions
            {
                HiddenDimension = Int("hidden"),
                AttentionHeads = Int("heads"),
                EncoderLayers = Int("encoder"),
                DecoderLayers = Int("decoder"),
                FeedForwardDimension = Int("feed_forward"),
                Queries = Int("queries"),
                PreNorm = settings.GetProperty("pre_norm").GetBoolean(),
                LearnedPositionEmbedding = settings.GetProperty("learned").GetBoolean(),
                AuxiliaryLosses = settings.GetProperty("auxiliary").GetBoolean(),
                Dropout = 0, // random draws differ between libraries
            },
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

    private static DETR<double> Loaded(string name)
    {
        var model = new DETR<double>(Options(name));
        model.LoadTorchWeights(TorchTensorSource.From((key, shape) => Weights(key, shape)));
        model.SetTrainingMode(false);
        return model;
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

    /// <summary>The logits and boxes of every decoder layer, the last layer first.</summary>
    private static void AssertOutputs(JsonElement expected, string name, DETR<double> model, double tolerance, string what)
    {
        // The generator records every layer; a model without auxiliary losses only runs the heads it needs.
        var layers = model.ForwardTrainingLayers(Input(0.3));
        var actual = layers.SelectMany((tensor, i) => tensor.ToArray().Select(v => i % 2 == 0 ? v : 1 / (1 + Math.Exp(-v)))).ToArray();
        int stride = Data.Value.GetProperty("stride").GetInt32();
        var samples = Doubles(expected);
        bool every = Model(name).GetProperty("settings").GetProperty("auxiliary").GetBoolean();
        if (every) Assert.Equal((actual.Length + stride - 1) / stride, samples.Length);
        else Assert.Equal(2, layers.Count);
        for (int k = 0; k * stride < actual.Length; k++) AssertClose(samples[k], actual[k * stride], tolerance, $"{what} output {k * stride}");
    }

    private static void AssertDetections(JsonElement expected, IReadOnlyList<Detection<double>> actual, string what)
    {
        var rows = expected.EnumerateArray().Select(Doubles).ToArray();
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
    [InlineData("PreNorm")]
    [InlineData("LearnedPositions")]
    [InlineData("NoAuxiliaryLosses")]
    [InlineData("NoEncoder")]
    [InlineData("OtherSizes")]
    public void OutputsLossAndGradients_WithTheSameWeights_MatchTheAuthorsCode(string name)
    {
        var expected = Model(name);
        using var model = Loaded(name);
        AssertOutputs(expected.GetProperty("outputs"), name, model, 1e-8, name);

        // Predict gives the last layer's logits and raw boxes.
        var last = model.ForwardTrainingLayers(Input(0.3)).Take(2).SelectMany(t => t.ToArray()).ToArray();
        Assert.Equal(last, model.Predict(Input(0.3)).ToArray());

        model.SetTrainingMode(true);
        using var tape = new GradientTape<double>();
        var total = model.DetectionLoss(model.ForwardTrainingLayers(Input(0.3, 1.1)), Targets());
        var parameters = TensorModelTrainer<double>.LiveTrainableTensors(model);
        var gradients = tape.ComputeGradients(total, parameters);
        AssertClose(expected.GetProperty("loss").GetDouble(), total[0], 1e-8, $"{name} loss");
        double absolute = 0, squares = 0, weighted = 0;
        foreach (var parameter in parameters)
        {
            if (!gradients.TryGetValue(parameter, out var gradient)) continue;
            for (int i = 0; i < parameter.Length; i++)
            {
                absolute += Math.Abs(gradient[i]);
                squares += gradient[i] * gradient[i];
                weighted += gradient[i] * parameter[i];
            }
        }
        AssertClose(expected.GetProperty("gradient_abs_sum").GetDouble(), absolute, 1e-6, $"{name} sum |gradient|");
        AssertClose(expected.GetProperty("gradient_square_sum").GetDouble(), squares, 1e-6, $"{name} sum gradient^2");
        AssertClose(expected.GetProperty("gradient_weight_sum").GetDouble(), weighted, 1e-6, $"{name} sum gradient * weight");
    }

    [Theory]
    [InlineData("Default")]
    [InlineData("PreNorm")]
    public void Detect_OnANonSquareImage_MatchesTheAuthorsCode(string name)
    {
        using var model = Loaded(name);
        var expected = Model(name).GetProperty("detections");
        AssertDetections(expected, model.Detect(Image()).Detections, name);

        // Suppression runs only when the options ask for it.
        Assert.Equal(1.0, model.EffectiveNmsThreshold(0.1));
        var options = Options(name);
        options.NmsThreshold = 0.1;
        using var suppressing = new DETR<double>(options);
        suppressing.LoadTorchWeights(TorchTensorSource.From((key, shape) => Weights(key, shape)));
        suppressing.SetTrainingMode(false);
        Assert.Equal(0.1, suppressing.EffectiveNmsThreshold(0.1));
        Assert.True(suppressing.Detect(Image()).Detections.Count < expected.GetArrayLength());
    }

    [Theory]
    [InlineData("Default")]
    [InlineData("PreNorm")]
    public void TwentyTrainingSteps_UpdateTheWeightsAsTheAuthorsOptimizerDoes(string name)
    {
        var expected = Model(name);
        using var model = Loaded(name);
        var parameters = TensorModelTrainer<double>.LiveTrainableTensors(model);
        var backbone = new HashSet<Tensor<double>>(TensorModelTrainer<double>.TrainableTensors(
            (AiDotNet.Models.Parameters.IParameterChunkSource<double>)(BackboneOf(model))), ReferenceEqualityComparer<Tensor<double>>.Instance);
        var before = parameters.Select(p => p.ToArray()).ToArray();

        var losses = Doubles(expected.GetProperty("trained_losses"));
        Assert.Equal(20, losses.Length);
        for (int step = 0; step < losses.Length; step++)
        {
            model.TrainDetections(Input(0.3, 1.1), Targets());
            AssertClose(losses[step], model.GetLastLoss(), 1e-7, $"{name} loss of step {step + 1}");
        }

        double backboneUpdate = 0, transformerUpdate = 0, backboneSquares = 0, transformerSquares = 0;
        for (int p = 0; p < parameters.Length; p++)
        {
            var updates = parameters[p].ToArray().Zip(before[p], (after, start) => after - start).ToArray();
            double sum = updates.Sum(u => Math.Abs(u)), squares = updates.Sum(u => u * u);
            if (backbone.Contains(parameters[p])) (backboneUpdate, backboneSquares) = (backboneUpdate + sum, backboneSquares + squares);
            else (transformerUpdate, transformerSquares) = (transformerUpdate + sum, transformerSquares + squares);
        }
        AssertClose(1.0, backboneUpdate / expected.GetProperty("backbone_update_abs_sum").GetDouble(), 1e-5, $"{name} backbone |update|");
        AssertClose(1.0, transformerUpdate / expected.GetProperty("transformer_update_abs_sum").GetDouble(), 1e-5, $"{name} transformer |update|");
        AssertClose(1.0, backboneSquares / expected.GetProperty("backbone_update_square_sum").GetDouble(), 1e-5, $"{name} backbone update^2");
        AssertClose(1.0, transformerSquares / expected.GetProperty("transformer_update_square_sum").GetDouble(), 1e-5, $"{name} transformer update^2");
        model.SetTrainingMode(false);
        AssertOutputs(expected.GetProperty("trained_outputs"), name, model, 1e-6, name + " trained");
    }

    private static object BackboneOf(DETR<double> model)
    {
        for (var type = typeof(DETR<double>).BaseType; type is not null; type = type.BaseType)
            if (type.GetProperty("Backbone", BindingFlags.Instance | BindingFlags.NonPublic | BindingFlags.Public | BindingFlags.DeclaredOnly) is { } property)
                return property.GetValue(model) ?? throw new InvalidOperationException("The detector has no backbone.");
        throw new MissingMemberException("Backbone");
    }

    private sealed class ReferenceEqualityComparer<TItem> : IEqualityComparer<TItem> where TItem : class
    {
        internal static readonly ReferenceEqualityComparer<TItem> Instance = new();
        public bool Equals(TItem? x, TItem? y) => ReferenceEquals(x, y);
        public int GetHashCode(TItem item) => System.Runtime.CompilerServices.RuntimeHelpers.GetHashCode(item);
    }

    [Fact]
    public async Task PublishedDetr_DetectsWhatTheAuthorsCodeDetects()
    {
        var expected = Data.Value.GetProperty("published");
        string checkpoint = await PublishedDetectionCheckpoints.CheckpointAsync(Release, "DETR_CHECKPOINTS",
            expected.GetProperty("file").GetString() ?? string.Empty, expected.GetProperty("sha256").GetString() ?? string.Empty);
        // The classes are COCO category ids. Every other option stays at its default.
        using var model = new DETR<double>(new ObjectDetectionOptions<double> { NumClasses = 91 });
        await model.LoadWeightsAsync(checkpoint);
        model.SetTrainingMode(false);

        var detections = model.Detect(PublishedDetectionCheckpoints.Photograph()).Detections;

        PublishedDetectionCheckpoints.AssertDetections(expected.GetProperty("detections"), detections, "DETR");
        Assert.All(detections, d => Assert.Equal(model.ClassNames[d.ClassId], d.ClassName));
    }

    /// <summary>
    /// The layout files have the names and shapes of every tensor in the authors' two releases, in the same old PyTorch format.
    /// Tensor i holds the value i + 1 throughout, so each value must arrive in the model as often as its tensor has elements.
    /// </summary>
    [Theory]
    [InlineData(ModelSize.Medium, "detr-r50-e632da11.pth", "detr_r50_layout.pth")]
    [InlineData(ModelSize.Large, "detr-r101-2c7b67e5.pth", "detr_r101_layout.pth")]
    public async Task PublishedLayout_FillsTheModel(ModelSize size, string release, string layout)
    {
        Assert.Equal(Release + release, PretrainedRegistry.GetUrl(PretrainedRegistry.GetDetectionModelKey(DetectionArchitecture.DETR, size)));
        string file = PublishedDetectionCheckpoints.DataFile(layout);
        using var model = new DETR<float>(new ObjectDetectionOptions<float> { Size = size, NumClasses = 91, WeightsUrl = file });
        await model.LoadPretrainedWeightsAsync();

        var counts = new Dictionary<float, int>();
        foreach (float value in model.GetParameters().ToArray())
            counts[value] = counts.TryGetValue(value, out int count) ? count + 1 : 1;
        var stored = new WeightLoader().LoadWeights(file);
        Assert.NotEmpty(stored);
        // The running statistics of the batch norms are buffers, not parameters.
        foreach (var tensor in stored.Where(entry => !entry.Key.Contains(".running_")))
            Assert.True(counts.TryGetValue(tensor.Value[0], out int count) && count == tensor.Value.Length, $"{tensor.Key} did not arrive whole.");
    }

    [Fact]
    public async Task PublishedLayout_InAnotherModel_NamesWhatDiffers()
    {
        string file = PublishedDetectionCheckpoints.DataFile("detr_r50_layout.pth");
        using var coco80 = new DETR<float>(new ObjectDetectionOptions<float> { WeightsUrl = file });
        Assert.Contains("NumClasses = 91", (await Assert.ThrowsAsync<InvalidDataException>(() => coco80.LoadPretrainedWeightsAsync())).Message);

        using var fewer = new DETR<float>(new ObjectDetectionOptions<float> { NumClasses = 91, WeightsUrl = file, Detr = new DetrOptions { Queries = 50 } });
        Assert.Contains("'model.query_embed.weight' is [100, 256]", (await Assert.ThrowsAsync<InvalidDataException>(() => fewer.LoadPretrainedWeightsAsync())).Message);
    }

    [Fact]
    public async Task Download_ThatFailsOrDiffers_SaysSo()
    {
        // Nothing listens on port 1 of this computer.
        const string unreachable = "http://127.0.0.1:1/detr-r50-e632da11.pth";
        using var model = new DETR<double>(new ObjectDetectionOptions<double> { NumClasses = 91, WeightsUrl = unreachable + "?token=secret" });
        string message = (await Assert.ThrowsAsync<HttpRequestException>(() => model.LoadPretrainedWeightsAsync())).Message;
        Assert.Contains($"Could not download the weights from {unreachable}:", message);
        Assert.DoesNotContain("secret", message);

        string path = Path.Combine(Path.GetTempPath(), Guid.NewGuid().ToString("N") + ".pth");
        try
        {
            File.WriteAllText(path, "abc");
            // SHA-256("abc") starts with ba7816bf. A name without such an ending promises nothing.
            DetectorCheckpoint.VerifyDownload(Release + "detr-ba7816bf.pth", path);
            DetectorCheckpoint.VerifyDownload(Release + "detr.pth", path);
            Assert.True(File.Exists(path));
            message = Assert.Throws<InvalidDataException>(() => DetectorCheckpoint.VerifyDownload(Release + "detr-r50-e632da11.pth", path)).Message;
            Assert.Contains("starts with ba7816bf, not e632da11", message);
            Assert.False(File.Exists(path));
        }
        finally
        {
            File.Delete(path);
        }
    }

    [Fact]
    public void Defaults_AreTheAuthors()
    {
        var options = new ObjectDetectionOptions<double> { NumClasses = 91 };
        var settings = DetrSettings.Create(options);
        Assert.Equal((256, 8, 6, 6, 2048, 100), (settings.HiddenDimension, settings.AttentionHeads, settings.EncoderLayers,
            settings.DecoderLayers, settings.FeedForwardDimension, settings.Queries));
        Assert.Equal((0.1, false, false, true, 1e-5, 0.1), (settings.Dropout, settings.PreNorm, settings.LearnedPositionEmbedding,
            settings.AuxiliaryLosses, settings.BackboneLearningRate, settings.MaxGradientNorm));
        Assert.Equal(AiDotNet.Enums.ResNetVariant.ResNet50, settings.Backbone);
        options.Size = ModelSize.Large;
        Assert.Equal(AiDotNet.Enums.ResNetVariant.ResNet101, DetrSettings.Create(options).Backbone);

        options = Options("Default");
        options.ConfidenceThreshold = null;
        options.NumClasses = 91;
        using var model = new DETR<double>(options);
        Assert.Equal(0.7, model.ConfidenceThreshold);
        Assert.Equal("N/A", model.ClassNames[0]);
        Assert.Equal("person", model.ClassNames[1]);
        Assert.Equal("toothbrush", model.ClassNames[90]);
    }

    [Fact]
    public void Resize_GivesTheAuthorsSizes()
    {
        var published = DetectorDefaults.Detr;
        foreach (var sizes in Data.Value.GetProperty("resized").EnumerateArray().Select(row => row.EnumerateArray().Select(v => v.GetInt32()).ToArray()))
        {
            var transform = DetectionImageTransform.Create(published.Resize, sizes[0], sizes[1], published.InputHeight, published.InputWidth,
                published.Interpolation);
            Assert.Equal((sizes[2], sizes[3]), (transform.ResizedHeight, transform.ResizedWidth));
            Assert.Equal((0, 0), (transform.Bottom, transform.Right));
        }
    }

    [Fact]
    public void Dropout_ActsInTrainingOnly()
    {
        var options = Options("Default");
        if (options.Detr is { } detr) detr.Dropout = 0.5;
        using var model = new DETR<double>(options);
        model.LoadTorchWeights(TorchTensorSource.From((key, shape) => Weights(key, shape)));
        model.SetTrainingMode(false);
        AssertOutputs(Model("Default").GetProperty("outputs"), "Default", model, 1e-8, "dropout off");

        model.SetTrainingMode(true);
        var first = model.ForwardTrainingLayers(Input(0.3))[0].ToArray();
        Assert.NotEqual(first, model.ForwardTrainingLayers(Input(0.3))[0].ToArray());
    }

    [Fact]
    public void BackboneLearningRate_OfZero_FreezesTheBackbone()
    {
        var options = Options("Default");
        if (options.Detr is { } detr) detr.BackboneLearningRate = 0;
        using var model = new DETR<double>(options);
        model.LoadTorchWeights(TorchTensorSource.From((key, shape) => Weights(key, shape)));
        var backbone = TensorModelTrainer<double>.TrainableTensors((AiDotNet.Models.Parameters.IParameterChunkSource<double>)BackboneOf(model)).ToArray();
        var before = backbone.Select(p => p.ToArray()).ToArray();
        model.TrainDetections(Input(0.3, 1.1), Targets());
        for (int p = 0; p < backbone.Length; p++) Assert.Equal(before[p], backbone[p].ToArray());
    }

    [Fact]
    public void AClone_TrainsItsOwnTensors_AtTheRatesOfTheirGroup()
    {
        // The per-parameter rates name the tensors they belong to, and a clone has tensors of its own.
        var options = Options("Default");
        if (options.Detr is { } detr) detr.BackboneLearningRate = 0;
        using var model = new DETR<double>(options);
        model.LoadTorchWeights(TorchTensorSource.From((key, shape) => Weights(key, shape)));
        model.TrainDetections(Input(0.3, 1.1), Targets());
        var trained = model.GetParameters().ToArray();

        using var clone = Assert.IsType<DETR<double>>(model.Clone());
        var backbone = TensorModelTrainer<double>.TrainableTensors((AiDotNet.Models.Parameters.IParameterChunkSource<double>)BackboneOf(clone)).ToArray();
        var before = backbone.Select(p => p.ToArray()).ToArray();
        clone.TrainDetections(Input(0.3, 1.1), Targets());

        for (int p = 0; p < backbone.Length; p++) Assert.Equal(before[p], backbone[p].ToArray());
        Assert.NotEqual(trained, clone.GetParameters().ToArray());
        Assert.Equal(trained, model.GetParameters().ToArray());
    }

    [Fact]
    public async Task LoadedWeights_SurviveCopyingSavingAndTheBuilder()
    {
        using var model = Loaded("LearnedPositions");
        var input = Input(0.3);
        var expected = model.Predict(input).ToArray();
        Assert.Equal(expected, Assert.IsType<DETR<double>>(model.DeepCopy()).Predict(input).ToArray());
        Assert.Equal(expected, Assert.IsType<DETR<double>>(model.Clone()).Predict(input).ToArray());

        string path = Path.Combine(Path.GetTempPath(), Guid.NewGuid().ToString("N") + ".weights");
        try
        {
            model.SaveWeights(path);
            using var loaded = new DETR<double>(Options("LearnedPositions"));
            await loaded.LoadWeightsAsync(path);
            loaded.SetTrainingMode(false);
            Assert.Equal(expected, loaded.Predict(input).ToArray());
            // The fine-tuning recipe follows the weights.
            loaded.TrainDetections(Input(0.3, 1.1), Targets());
            using var direct = Loaded("LearnedPositions");
            direct.TrainDetections(Input(0.3, 1.1), Targets());
            Assert.Equal(direct.GetParameters().ToArray(), loaded.GetParameters().ToArray());

            // Another layout and an earlier version are refused by name, not misread.
            using var other = new DETR<double>(Options("OtherSizes"));
            Assert.Contains("width 32", (await Assert.ThrowsAsync<InvalidDataException>(() => other.LoadWeightsAsync(path))).Message);
            byte[] bytes = File.ReadAllBytes(path);
            bytes[4] = 1;
            File.WriteAllBytes(path, bytes);
            Assert.Contains("version: 1", (await Assert.ThrowsAsync<InvalidDataException>(() => loaded.LoadWeightsAsync(path))).Message);
        }
        finally
        {
            File.Delete(path);
        }

        var result = new AiModelBuilder<double, Tensor<double>, Tensor<double>>().ConfigureModel(model).BuildForInference();
        Assert.Equal(expected, result.Predict(input).ToArray());
        using var restored = new AiDotNet.Models.Results.AiModelResult<double, Tensor<double>, Tensor<double>>();
        restored.Deserialize(result.Serialize());
        Assert.IsType<DETR<double>>(restored.Model);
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
        AssertRefused<ArgumentException>(o => o.Detr = new DetrOptions { HiddenDimension = 32, AttentionHeads = 5 });
        AssertRefused<ArgumentOutOfRangeException>(o => o.Detr = new DetrOptions { Queries = 0 });
        AssertRefused<ArgumentOutOfRangeException>(o => o.Detr = new DetrOptions { DecoderLayers = 0 });
        AssertRefused<ArgumentOutOfRangeException>(o => o.Detr = new DetrOptions { EncoderLayers = -1 });
        AssertRefused<ArgumentOutOfRangeException>(o => o.Detr = new DetrOptions { Dropout = 1 });
        AssertRefused<ArgumentOutOfRangeException>(o => o.Detr = new DetrOptions { BackboneLearningRate = -1 });
        AssertRefused<ArgumentOutOfRangeException>(o => o.Detr = new DetrOptions { MaxGradientNorm = -1 });

        // A size without a published model lists exactly the settings that are missing.
        var options = Options("Default");
        options.Size = ModelSize.Nano;
        options.Detr = new DetrOptions { HiddenDimension = 32, AttentionHeads = 4, EncoderLayers = 1, DecoderLayers = 1 };
        var error = Assert.Throws<ArgumentException>(() => new DETR<double>(options));
        Assert.Contains("ObjectDetectionOptions.Detr: FeedForwardDimension, Queries.", error.Message);

        // A detector that does not read the settings says so.
        var yolo = new ObjectDetectionOptions<double> { Size = ModelSize.Nano, NumClasses = 2, Detr = new DetrOptions() };
        Assert.Throws<NotSupportedException>(() => new YOLOv8<double>(yolo));
    }

    private static void AssertRefused<TException>(Action<ObjectDetectionOptions<double>> configure) where TException : Exception
    {
        var options = Options("Default");
        configure(options);
        Assert.Throws<TException>(() => new DETR<double>(options));
    }

    [Fact]
    public void Checkpoint_WithOtherClasses_NamesTheClassCount()
    {
        using var model = new DETR<double>(Options("Default"));
        var state = new Dictionary<string, Tensor<float>> { ["class_embed.weight"] = new(new[] { 92, 32 }) };
        var error = Assert.Throws<InvalidDataException>(() => model.LoadTorchWeights(TorchTensorSource.From(state)));
        Assert.Contains("NumClasses = 91", error.Message);
    }
}
