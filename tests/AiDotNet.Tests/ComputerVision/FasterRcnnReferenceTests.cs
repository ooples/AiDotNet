using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Reflection;
using System.Text.Json;
using System.Threading.Tasks;
using AiDotNet.ComputerVision;
using AiDotNet.ComputerVision.Detection;
using AiDotNet.ComputerVision.Detection.Losses;
using AiDotNet.ComputerVision.Detection.ObjectDetection;
using AiDotNet.ComputerVision.Detection.ObjectDetection.RCNN;
using AiDotNet.ComputerVision.Detection.ObjectDetection.YOLO;
using AiDotNet.ModelLoading;
using AiDotNet.Models.Options;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.ComputerVision;

/// <summary>
/// Faster R-CNN against torchvision 0.29 (tools/reference-data/faster_rcnn_reference.py). Both sides fill every state-dict
/// tensor from the same formula by name; the raw outputs, the detections of a non-square image, the training loss, its
/// gradients and the weights after two training steps must then agree, with the published settings and with a set in which
/// every option differs.
/// </summary>
public class FasterRcnnReferenceTests
{
    [Fact]
    public void TorchvisionSnapshot_ValidatesResolvedValuesAndPreservesTheSource()
    {
        var options = new TwoStageDetectionLossOptions { StageForegroundIoU = new[] { 0.05 } };
        var snapshot = options.TorchvisionSnapshot();
        Assert.Equal(0.0, snapshot.RoiBackgroundIoULow);
        Assert.Equal(0.1, options.RoiBackgroundIoULow);
        Assert.NotSame(options.StageForegroundIoU, snapshot.StageForegroundIoU);
        options.RoiBackgroundIoULow = 0.1;
        Assert.Throws<ArgumentOutOfRangeException>(() => options.TorchvisionSnapshot());
    }

    [Fact]
    public void AnchorValidation_RejectsCollapsedAndOverflowingDimensionsAfterPresetRounding()
    {
        var options = new RcnnOptions { AnchorSizes = Enumerable.Repeat(0.1, 5).ToArray(), AnchorAspectRatios = new[] { 1.0 } };
        Assert.Throws<ArgumentException>(() => RcnnSettings.Create(options));
        options.Preset = RcnnPreset.MMDetection;
        Assert.False(RcnnSettings.Create(options).TorchvisionAnchors);
        options.AnchorSizes = Enumerable.Repeat(double.MaxValue, 5).ToArray();
        options.AnchorAspectRatios = new[] { 4.0 };
        Assert.Throws<ArgumentException>(() => RcnnSettings.Create(options));
        Assert.True(RcnnSettings.Create(new RcnnOptions()).TorchvisionAnchors);
    }

    [Theory]
    [InlineData(RcnnPreset.MMDetection, 2)]
    [InlineData(RcnnPreset.Torchvision, 1)]
    public void CoincidentObjects_AreMatchedByTheSelectedPreset(RcnnPreset preset, int secondClass)
    {
        using var model = new FasterRCNN<double>(new ObjectDetectionOptions<double>
        {
            Size = ModelSize.Nano, NumClasses = 2, InputSize = new[] { 64, 64 }, Rcnn = new RcnnOptions { Preset = preset }
        });
        double[] box = { 1.0, 2.0, 12.0, 14.0 };
        var sample = model.SampleRegions(Array.Empty<double>(), new[] { box, box }, new[] { 0, 1 }, new Random(42));
        Assert.Equal(new[] { 1, secondClass }, sample.Classes);
    }

    [Theory]
    [InlineData(false, 1)]
    [InlineData(true, 2)]
    public void MmdetectionsLowQualityMatches_MoveAProposalToTheObjectItCoversBest(bool matchLowQuality, int expected)
    {
        // The proposal overlaps the first object by 10/11 and the second by 11/16, and is the best proposal of both. MMDetection's
        // configurations switch the low-quality matches off for Faster R-CNN's box head and on for Mask R-CNN's.
        double[] proposal = { 0, 0, 10, 11 };
        var gold = new[] { new double[] { 0, 0, 10, 10 }, new double[] { 0, 0, 10, 16 } };
        var classes = new[] { 0, 1 };

        var sample = RcnnBoxHead<double>.Sample(proposal, gold, classes, new TwoStageDetectionLossOptions().TorchvisionSnapshot(), new Random(42), matchLowQuality);

        Assert.Equal(new[] { expected, 1, 2 }, sample.Classes);
        if (matchLowQuality) return;
        using var model = new FasterRCNN<double>(new ObjectDetectionOptions<double>
        {
            Size = ModelSize.Nano, NumClasses = 2, InputSize = new[] { 64, 64 }, Rcnn = new RcnnOptions { Preset = RcnnPreset.MMDetection }
        });
        Assert.Equal(sample.Classes, model.SampleRegions(proposal, gold, classes, new Random(42)).Classes);
    }

    [Fact]
    public void RawBatchTraining_UsesOneProposalLimitPerImage()
    {
        using var model = new FasterRCNN<double>(new ObjectDetectionOptions<double>
        {
            Size = ModelSize.Nano, NumClasses = 2, InputSize = new[] { 64, 64 }, Rcnn = new RcnnOptions { InferenceProposals = 1 }
        });
        var images = new Tensor<double>(new[] { 2, 3, 64, 64 });
        var targets = model.Predict(images);
        Assert.Equal(2, targets.Shape[0]);
        model.Train(images, targets);
    }

    [Fact]
    public void ReferenceSgd_MomentumSurvivesAnArenaRewind()
    {
        var optimizer = new ReferenceSgdOptimizer<double>(null, learningRate: 0.1, momentum: 0.9, weightDecay: 0);
        var parameter = new Tensor<double>(new[] { 256 });
        var gradient = new Tensor<double>(new[] { 256 });
        parameter.AsWritableSpan().Fill(1);
        gradient.AsWritableSpan().Fill(1);
        var gradients = new Dictionary<Tensor<double>, Tensor<double>> { [parameter] = gradient };
        var step = new TapeStepContext<double>(new[] { parameter }, gradients, loss: 0.0);

        using var arena = TensorArena.Create();
        optimizer.Step(step);
        Assert.Equal(0.9, parameter[0], 12);
        arena.Reset();
        for (int i = 0; i < 8; i++)
            _ = AiDotNetEngine.Current.TensorMultiplyScalar(gradient, 42.0);
        gradient.AsWritableSpan().Clear();
        optimizer.Step(step);
        Assert.Equal(0.81, parameter[0], 12);
    }

    private const double RawTolerance = 1e-8;

    // torchvision scales the boxes back to the image by a single-precision ratio.
    private const double DetectionTolerance = 1e-6;

    private static readonly Lazy<JsonElement> Data = new(() =>
    {
        string relative = Path.Combine("tests", "AiDotNet.Tests", "ComputerVision", "ReferenceData", "faster_rcnn_reference.json");
        var dir = new DirectoryInfo(AppContext.BaseDirectory);
        while (dir is not null && !File.Exists(Path.Combine(dir.FullName, relative))) dir = dir.Parent;
        string path = Path.Combine(dir?.FullName ?? throw new FileNotFoundException(relative), relative);
        return JsonDocument.Parse(File.ReadAllText(path)).RootElement;
    });

    private static JsonElement Configuration(string name) => Data.Value.GetProperty("configurations").GetProperty(name);

    private static int[] Ints(string name) => Data.Value.GetProperty(name).EnumerateArray().Select(v => v.GetInt32()).ToArray();

    private static double[] Doubles(JsonElement e) => e.EnumerateArray().Select(v => v.GetDouble()).ToArray();

    // Nano is the ResNet-18 pyramid of the generator.
    private static ObjectDetectionOptions<double> Options(string name)
    {
        int sample = Data.Value.GetProperty("sample").GetInt32();
        var options = new ObjectDetectionOptions<double>
        {
            Size = ModelSize.Nano,
            NumClasses = Data.Value.GetProperty("num_classes").GetInt32(),
            InputSize = Ints("input_size"),
            TwoStageLoss = new TwoStageDetectionLossOptions { RpnBatchSizePerImage = sample, RoiBatchSizePerImage = sample },
        };
        var settings = Configuration(name).GetProperty("settings");
        if (!settings.TryGetProperty("beta", out _)) return options;

        options.Rcnn = new RcnnOptions
        {
            AnchorSizes = Doubles(settings.GetProperty("anchor_sizes")),
            AnchorAspectRatios = Doubles(settings.GetProperty("aspect_ratios")),
            TrainingProposals = settings.GetProperty("training_proposals").GetInt32(),
            InferenceProposals = settings.GetProperty("inference_proposals").GetInt32(),
            ProposalNmsThreshold = settings.GetProperty("proposal_nms").GetDouble(),
            SmoothL1Beta = settings.GetProperty("beta").GetDouble(),
        };
        options.TrainableBackboneLayers = settings.GetProperty("trainable_layers").GetInt32();
        options.ConfidenceThreshold = settings.GetProperty("score").GetDouble();
        options.NmsThreshold = settings.GetProperty("nms").GetDouble();
        options.MaxDetections = settings.GetProperty("max_detections").GetInt32();
        options.TwoStageLoss.RpnPositiveIoU = settings.GetProperty("rpn_foreground").GetDouble();
        options.TwoStageLoss.RpnNegativeIoU = settings.GetProperty("rpn_background").GetDouble();
        options.TwoStageLoss.StageForegroundIoU = new[] { settings.GetProperty("roi_foreground").GetDouble() };
        options.TwoStageLoss.StageBoxRegressionWeights = new[] { Doubles(settings.GetProperty("box_weights")) };
        return options;
    }

    private static double[] Weights(string name, int[] shape)
        => YoloSegmentationReferenceTests.Weights(
            // One-dimensional weights are batch-norm scales.
            shape.Length == 1 && name.EndsWith(".weight", StringComparison.Ordinal) ? name.Substring(0, name.Length - "weight".Length) + "bn.weight" : name,
            shape, Data.Value.GetProperty("gain").GetDouble());

    private static FasterRCNN<double> Loaded(string name) => Loaded(Options(name));

    private static FasterRCNN<double> Loaded(ObjectDetectionOptions<double> options)
    {
        var model = new FasterRCNN<double>(options);
        model.LoadTorchWeights(TorchTensorSource.From((key, shape) => Weights(key, shape)));
        model.SetTrainingMode(false);
        return model;
    }

    private static Tensor<double> Wave(int height, int width, double scale, params double[] phases)
    {
        var image = new Tensor<double>(new[] { phases.Length, 3, height, width });
        int size = 3 * height * width;
        for (int b = 0; b < phases.Length; b++)
            for (int i = 0; i < size; i++)
                image[(b * size) + i] = scale * (0.5 + (0.5 * Math.Sin((0.1 * i) + phases[b])));
        return image;
    }

    private static Tensor<double> Input(params double[] phases)
    {
        int[] size = Ints("input");
        return Wave(size[0], size[1], 1.0, phases);
    }

    private static Tensor<double> Image(params double[] phases)
    {
        int[] size = Ints("image");
        var image = Wave(size[0], size[1], 255.0, phases);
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
            $"{what}: torchvision {expected:R}, AiDotNet {actual:R}.");

    private static void AssertRaw(JsonElement expected, FasterRCNN<double> model, double tolerance, string what)
    {
        var method = typeof(FasterRCNN<double>).GetMethod("ForwardDetection", BindingFlags.Instance | BindingFlags.NonPublic)
            ?? throw new MissingMethodException("ForwardDetection");
        var outputs = (List<Tensor<double>>)(method.Invoke(model, new object[] { Input(0.3) }) ?? throw new InvalidOperationException());
        string[] names = { "logits", "deltas", "proposals", "objectness", "proposal deltas" };
        int stride = Data.Value.GetProperty("stride").GetInt32();
        for (int part = 0; part < names.Length; part++)
        {
            var reference = expected[part];
            var actual = outputs[part].ToArray();
            Assert.Equal(reference.GetProperty("rows").GetInt32(), actual.Length / outputs[part].Shape[outputs[part].Rank - 1]);
            var samples = Doubles(reference.GetProperty("values"));
            Assert.Equal((actual.Length + stride - 1) / stride, samples.Length);
            for (int k = 0; k < samples.Length; k++) AssertClose(samples[k], actual[k * stride], tolerance, $"{what} {names[part]} {k * stride}");
            AssertClose(reference.GetProperty("abs_sum").GetDouble(), actual.Sum(v => Math.Abs(v)), tolerance, $"{what} |{names[part]}|");
        }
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
            for (int k = 0; k < values.Length; k++) AssertClose(rows[i][k], values[k], DetectionTolerance, $"{what} detection {i} value {k}");
        }
    }

    [Fact]
    public void Detect_ReusingOptionsForDetectron2_KeepsTorchvisionPreprocessing()
    {
        var options = Options("published");
        options.Rcnn = new RcnnOptions { Preset = RcnnPreset.Torchvision };
        using var model = Loaded(options);

        options.Rcnn.Preset = RcnnPreset.Detectron2;
        AssertDetections(Configuration("published").GetProperty("detections"), model.Detect(Image(0.3)).Detections, "published");
    }

    [Theory]
    [InlineData("published")]
    [InlineData("custom")]
    public void ForwardAndDetect_WithTorchvisionWeights_MatchTorchvision(string name)
    {
        var expected = Configuration(name);
        using var model = Loaded(name);

        AssertRaw(expected.GetProperty("raw"), model, RawTolerance, name);
        Assert.Equal(expected.GetProperty("parameter_count").GetInt64(), model.TrainableParameterCount);
        Assert.Equal(expected.GetProperty("trained_parameter_count").GetInt64(),
            TensorModelTrainer<double>.LiveTrainableTensors(model).Sum(p => (long)p.Length));
        AssertDetections(expected.GetProperty("detections"), model.Detect(Image(0.3)).Detections, name);

        // In a batch every image keeps its own proposals and detections.
        var batch = model.DetectBatch(Image(1.1, 0.3)).Results;
        Assert.Equal(2, batch.Count);
        AssertDetections(expected.GetProperty("detections"), batch[1].Detections, name + " batch");
        var other = model.Detect(Image(1.1)).Detections;
        Assert.Equal(other.Select(d => d.ClassId), batch[0].Detections.Select(d => d.ClassId));
    }

    [Theory]
    [InlineData("published")]
    [InlineData("custom")]
    [InlineData("fresh")]
    public void LossAndGradients_OnAFixedBatch_MatchTorchvision(string name)
    {
        bool fresh = name == "fresh";
        var expected = fresh ? Data.Value.GetProperty("fresh") : Configuration(name);
        using var model = Loaded(fresh ? "published" : name);
        if (fresh)
        {
            // From random weights nothing is frozen and the batch norms use the batch's own statistics.
            var field = typeof(FasterRCNN<double>).GetField("_publishedBackbone", BindingFlags.Instance | BindingFlags.NonPublic)
                ?? throw new MissingFieldException("_publishedBackbone");
            field.SetValue(model, false);
        }
        model.SetTrainingMode(true);

        using var tape = new GradientTape<double>();
        var total = model.DetectionLoss(Input(0.3, 1.1), Targets(), new Random(0));
        var parameters = TensorModelTrainer<double>.LiveTrainableTensors(model);
        var gradients = tape.ComputeGradients(total, parameters);

        AssertClose(expected.GetProperty("loss").GetDouble(), total[0], 1e-9, $"{name} loss");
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
    [InlineData("published")]
    [InlineData("custom")]
    public void TwoTrainingSteps_UpdateTheWeightsAsTorchvisionDoes(string name)
    {
        var expected = Configuration(name);
        using var model = Loaded(name);
        var parameters = TensorModelTrainer<double>.LiveTrainableTensors(model);
        var before = parameters.Select(p => p.ToArray()).ToArray();

        foreach (double loss in Doubles(expected.GetProperty("trained_losses")))
        {
            model.TrainDetections(Input(0.3, 1.1), Targets());
            AssertClose(loss, model.GetLastLoss(), 1e-7, $"{name} step loss");
        }

        double absolute = 0, squares = 0;
        for (int p = 0; p < parameters.Length; p++)
        {
            var after = parameters[p].ToArray();
            for (int i = 0; i < after.Length; i++)
            {
                absolute += Math.Abs(after[i] - before[p][i]);
                squares += (after[i] - before[p][i]) * (after[i] - before[p][i]);
            }
        }
        AssertClose(1.0, absolute / expected.GetProperty("update_abs_sum").GetDouble(), 1e-6, $"{name} sum |update|");
        AssertClose(1.0, squares / expected.GetProperty("update_square_sum").GetDouble(), 1e-6, $"{name} sum update^2");
        model.SetTrainingMode(false);
        AssertRaw(expected.GetProperty("trained_raw"), model, 1e-6, name + " trained");
    }

    [Fact]
    public async Task LoadedWeights_SurviveCopyingSavingAndTheBuilder()
    {
        using var model = Loaded("custom");
        var expected = model.Detect(Image(0.3)).Detections;
        Assert.NotEmpty(expected);

        AssertSame(expected, model.DeepCopy(), "DeepCopy");
        AssertSame(expected, model.Clone(), "Clone");

        string path = Path.Combine(Path.GetTempPath(), Guid.NewGuid().ToString("N") + ".weights");
        try
        {
            model.SaveWeights(path);
            using var loaded = new FasterRCNN<double>(Options("custom"));
            await loaded.LoadWeightsAsync(path);
            loaded.SetTrainingMode(false);
            AssertSame(expected, loaded, "SaveWeights");
            // The fine-tuning recipe follows the weights.
            loaded.TrainDetections(Input(0.3, 1.1), Targets());
            using var direct = Loaded("custom");
            direct.TrainDetections(Input(0.3, 1.1), Targets());
            Assert.Equal(direct.GetParameters().ToArray(), loaded.GetParameters().ToArray());

            // A file of an earlier version is refused by name, not misread.
            byte[] bytes = File.ReadAllBytes(path);
            bytes[4] = 2;
            File.WriteAllBytes(path, bytes);
            var error = await Assert.ThrowsAsync<InvalidDataException>(() => loaded.LoadWeightsAsync(path));
            Assert.Contains("version: 2", error.Message);
        }
        finally
        {
            File.Delete(path);
        }

        var input = Input(0.3);
        var prediction = model.Predict(input).ToArray();
        var result = new AiModelBuilder<double, Tensor<double>, Tensor<double>>().ConfigureModel(model).BuildForInference();
        Assert.Equal(prediction, result.Predict(input).ToArray());
        using var restored = new AiDotNet.Models.Results.AiModelResult<double, Tensor<double>, Tensor<double>>();
        restored.Deserialize(result.Serialize());
        Assert.Equal(prediction, restored.Predict(input).ToArray());
        AssertSame(expected, restored.Model, "builder");

        using var trained = Loaded("published");
        using var built = Loaded("published");
        trained.TrainDetections(Input(0.3, 1.1), Targets());
        new AiModelBuilder<double, Tensor<double>, Tensor<double>>().ConfigureModel(built).TrainDetections(Input(0.3, 1.1), Targets());
        Assert.Equal(trained.GetParameters().ToArray(), built.GetParameters().ToArray());
    }

    private static void AssertSame(List<Detection<double>> expected, object? copy, string what)
    {
        var detector = Assert.IsType<FasterRCNN<double>>(copy);
        var actual = detector.Detect(Image(0.3)).Detections;
        Assert.Equal(expected.Count, actual.Count);
        for (int i = 0; i < expected.Count; i++)
        {
            Assert.Equal(expected[i].ClassId, actual[i].ClassId);
            Assert.True(expected[i].Confidence == actual[i].Confidence, $"{what}: confidence {i}");
            Assert.Equal(expected[i].Box.ToXYXY(), actual[i].Box.ToXYXY());
        }
    }

    [Fact]
    public void Defaults_AreTorchvisions()
    {
        using var model = new FasterRCNN<double>(new ObjectDetectionOptions<double> { Size = ModelSize.Nano, NumClasses = 90 });
        Assert.Equal(0.05, model.ConfidenceThreshold);
        Assert.Equal(0.5, model.NmsThreshold);
        Assert.Equal(100, model.MaxDetections);
        Assert.Equal("person", model.ClassNames[0]);
        Assert.Equal("N/A", model.ClassNames[11]);
        Assert.Equal("toothbrush", model.ClassNames[89]);

        var architecture = typeof(FasterRCNN<double>).GetConstructors().Single(c => c.GetParameters().Length == 3);
        Assert.Equal(ModelSize.Medium, (ModelSize)(architecture.GetParameters()[1].DefaultValue ?? ModelSize.Nano));
    }

    [Theory]
    [InlineData(0, 0)]
    [InlineData(1, 1)]
    [InlineData(5, 5)]
    public void TrainableBackboneLayers_AreCountedFromTheOutput(int layers, int trainedGroups)
    {
        var options = Options("published");
        options.TrainableBackboneLayers = layers;
        using var model = new FasterRCNN<double>(options);
        var trainable = TensorModelTrainer<double>.LiveTrainableTensors(model);
        // conv1 (with bn1), layer1, layer2, layer3 and layer4 of a ResNet-18, whose stages have 15 or 12 trainable tensors.
        int[] tensors = { 3, 12, 15, 15, 15 };
        options = Options("published");
        options.FreezeBackbone = true;
        using var frozen = new FasterRCNN<double>(options);
        int others = TensorModelTrainer<double>.LiveTrainableTensors(frozen).Length;
        Assert.Equal(others + tensors.Skip(5 - trainedGroups).Sum(), trainable.Length);
    }

    [Fact]
    public void InvalidSettings_AreRefused()
    {
        AssertRefused<ArgumentException>(o => o.Rcnn = new RcnnOptions { AnchorSizes = new[] { 32.0 } });
        AssertRefused<ArgumentException>(o => o.Rcnn = new RcnnOptions { AnchorAspectRatios = Array.Empty<double>() });
        AssertRefused<ArgumentOutOfRangeException>(o => o.Rcnn = new RcnnOptions { TrainingProposals = 0 });
        AssertRefused<ArgumentOutOfRangeException>(o => o.Rcnn = new RcnnOptions { InferenceProposals = 0 });
        AssertRefused<ArgumentOutOfRangeException>(o => o.Rcnn = new RcnnOptions { ProposalNmsThreshold = 1.5 });
        AssertRefused<ArgumentOutOfRangeException>(o => o.Rcnn = new RcnnOptions { SmoothL1Beta = -1 });
        AssertRefused<ArgumentOutOfRangeException>(o => o.TrainableBackboneLayers = 6);
        AssertRefused<ArgumentException>(o => { o.TrainableBackboneLayers = 3; o.FreezeBackbone = true; });

        // A detector that does not read the settings says so.
        var yolo = Options("published");
        yolo.Rcnn = new RcnnOptions();
        Assert.Throws<NotSupportedException>(() => new YOLOv8<double>(yolo));
        yolo.Rcnn = null;
        yolo.TrainableBackboneLayers = 3;
        Assert.Throws<NotSupportedException>(() => new YOLOv8<double>(yolo));
    }

    private static void AssertRefused<TException>(Action<ObjectDetectionOptions<double>> configure) where TException : Exception
    {
        var options = Options("published");
        configure(options);
        Assert.Throws<TException>(() => new FasterRCNN<double>(options));
    }

    [Fact]
    public void Checkpoint_WithOtherClasses_NamesTheClassCount()
    {
        using var model = new FasterRCNN<double>(Options("published"));
        var state = new Dictionary<string, Tensor<float>> { ["roi_heads.box_predictor.cls_score.weight"] = new(new[] { 91, 1024 }) };
        var error = Assert.Throws<InvalidDataException>(() => model.LoadTorchWeights(TorchTensorSource.From(state)));
        Assert.Contains("NumClasses = 90", error.Message);
    }

    [Fact]
    public void Sampler_KeepsTheRequestedBalance()
    {
        // 100 objects, 300 background boxes and 50 ignored ones.
        var matches = Enumerable.Range(0, 450).Select(i => i < 100 ? 3 : i < 400 ? -1 : -2).ToArray();
        var (positive, negative) = RcnnBoxes.Sample(matches, 64, 0.25, new Random(1));
        Assert.Equal(16, positive.Length);
        Assert.Equal(48, negative.Length);
        Assert.All(positive, i => Assert.InRange(i, 0, 99));
        Assert.All(negative, i => Assert.InRange(i, 100, 399));
        Assert.Equal(positive.OrderBy(i => i).Distinct(), positive);
        Assert.Equal(negative.OrderBy(i => i).Distinct(), negative);

        // Too few objects are made up for with background.
        (positive, negative) = RcnnBoxes.Sample(matches.Skip(95).ToArray(), 64, 0.25, new Random(1));
        Assert.Equal(5, positive.Length);
        Assert.Equal(59, negative.Length);
    }

    [Fact]
    public void SmoothL1_WithZeroBeta_IsL1()
    {
        var predicted = new Tensor<double>(new[] { 0.5, -2.0, 0.0 }, new[] { 3 });
        Assert.Equal(3.5, RcnnBoxLoss<double>.SmoothL1Sum(predicted, new[] { 0.0, 1.0, 0.0 }, 0.0)[0], 12);
        Assert.Equal(0.125 + 2.5, RcnnBoxLoss<double>.SmoothL1Sum(predicted, new[] { 0.0, 1.0, 0.0 }, 1.0)[0], 12);
    }
}
