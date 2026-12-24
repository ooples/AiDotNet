using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text.Json;
using System.Threading;
using System.Threading.Tasks;
using AiDotNet.ComputerVision;
using AiDotNet.ComputerVision.Detection;
using AiDotNet.ComputerVision.Detection.Losses;
using AiDotNet.ComputerVision.Detection.ObjectDetection;
using AiDotNet.ComputerVision.Detection.ObjectDetection.RCNN;
using AiDotNet.ComputerVision.Segmentation.InstanceSegmentation;
using AiDotNet.ComputerVision.Weights;
using AiDotNet.ModelLoading;
using AiDotNet.Models.Options;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.ComputerVision;

/// <summary>
/// Faster and Mask R-CNN with the MMDetection and Detectron2 presets against those projects' own code
/// (tools/reference-data/rcnn_preset_reference.py): with weights generated from a formula by the project's tensor names, the
/// detections and masks of a non-square image, the training loss, its gradients and two training steps; and with the published
/// COCO checkpoints, what they detect in a photograph.
/// </summary>
public class RcnnPresetReferenceTests
{
    // MMDetection adds an offset per class to the boxes before suppression and divides them by the resize ratio.
    private const double DetectionTolerance = 1e-6;

    private static readonly Lazy<JsonElement> Data = new(() =>
    {
        string relative = Path.Combine("tests", "AiDotNet.Tests", "ComputerVision", "ReferenceData", "rcnn_preset_reference.json");
        var dir = new DirectoryInfo(AppContext.BaseDirectory);
        while (dir is not null && !File.Exists(Path.Combine(dir.FullName, relative))) dir = dir.Parent;
        string path = Path.Combine(dir?.FullName ?? throw new FileNotFoundException(relative), relative);
        return JsonDocument.Parse(File.ReadAllText(path)).RootElement;
    });

    private static JsonElement Generated(string name) => Data.Value.GetProperty("generated").GetProperty(name);

    private static int[] Ints(string name) => Data.Value.GetProperty(name).EnumerateArray().Select(v => v.GetInt32()).ToArray();

    private static double[] Doubles(JsonElement e) => e.EnumerateArray().Select(v => v.GetDouble()).ToArray();

    private static TwoStageDetectionLossOptions Loss()
    {
        int sample = Data.Value.GetProperty("sample").GetInt32();
        return new TwoStageDetectionLossOptions { RpnBatchSizePerImage = sample, RoiBatchSizePerImage = sample };
    }

    private static RcnnOptions Settings(string configuration)
    {
        if (configuration == "Detectron2") return new RcnnOptions { Preset = RcnnPreset.Detectron2 };
        var options = new RcnnOptions { Preset = RcnnPreset.MMDetection };
        if (configuration == "MMDetection") return options;

        // Every setting a preset fills in, at a value MMDetection does not use.
        var custom = Data.Value.GetProperty("custom");
        options.ProposalSmoothL1Beta = custom.GetProperty("proposal_beta").GetDouble();
        options.SmoothL1Beta = custom.GetProperty("beta").GetDouble();
        options.RoiSamplingRatio = custom.GetProperty("sampling_ratio").GetInt32();
        options.AlignedRoiPooling = custom.GetProperty("aligned").GetBoolean();
        options.DownsampleInFirstConvolution = custom.GetProperty("first_convolution").GetBoolean();
        options.BgrInput = custom.GetProperty("bgr").GetBoolean();
        options.TrainBackboneNormWeights = custom.GetProperty("train_norms").GetBoolean();
        options.IgnoreAnchorsOutsideImage = custom.GetProperty("ignore_outside").GetBoolean();
        options.TrainingProposals = custom.GetProperty("training_proposals").GetInt32();
        return options;
    }

    /// <summary>The generator's weights by the project's own tensor names; its first convolution follows the pixels' scale.</summary>
    private static TorchTensorSource Weights(double pixelScale) => TorchTensorSource.From((name, shape) =>
    {
        string key = shape.Length == 1 && name.EndsWith(".weight", StringComparison.Ordinal)
            ? name.Substring(0, name.Length - "weight".Length) + "bn.weight" // one-dimensional weights are batch-norm scales
            : name;
        var values = YoloSegmentationReferenceTests.Weights(key, shape, Data.Value.GetProperty("gain").GetDouble());
        return name.EndsWith("stem.conv1.weight", StringComparison.Ordinal) ? Array.ConvertAll(values, v => v / pixelScale) : values;
    });

    private static double PixelScale(string configuration)
        => Generated(configuration + " FasterRCNN").GetProperty("pixel_scale").GetDouble();

    // Capture the selected location before the loader can contact a server or read a cached file.
    // Pre-cancel the calls so an accidental direct download cannot reach the network either.
    private sealed class CheckpointProbe : FasterRCNN<float>
    {
        internal CheckpointProbe(ObjectDetectionOptions<float> options) : base(options) { }

        internal string? Location { get; private set; }

        public override Task LoadWeightsAsync(string pathOrUrl, CancellationToken cancellationToken = default)
        {
            Location = pathOrUrl;
            return Task.CompletedTask;
        }
    }

    [Theory]
    [InlineData(RcnnPreset.MMDetection, null)]
    [InlineData(RcnnPreset.Detectron2, "  ")]
    public async Task AutomaticWeights_NonTorchvisionPresetRequiresMatchingUrl(RcnnPreset preset, string? missingUrl)
    {
        var settings = new RcnnOptions { Preset = preset };
        using var model = new CheckpointProbe(new ObjectDetectionOptions<float> { Rcnn = settings, WeightsUrl = missingUrl });
        settings.Preset = RcnnPreset.Torchvision; // The model still has its original checkpoint layout.

        var error = await Assert.ThrowsAsync<InvalidOperationException>(
            () => model.LoadPretrainedWeightsAsync(new CancellationToken(canceled: true)));
        Assert.Contains(preset.ToString(), error.Message);
        Assert.Contains(nameof(ObjectDetectionOptions<float>.WeightsUrl), error.Message);
        Assert.Null(model.Location);
    }

    [Theory]
    [InlineData(RcnnPreset.Torchvision, null)]
    [InlineData(RcnnPreset.MMDetection, "https://example.invalid/mm.pth")]
    [InlineData(RcnnPreset.Detectron2, "https://example.invalid/model.pkl")]
    public async Task AutomaticWeights_SelectsTheRegistryOrExplicitUrlBeforeCaching(RcnnPreset preset, string? url)
    {
        var options = new ObjectDetectionOptions<float>
        {
            NumClasses = preset == RcnnPreset.Torchvision ? 90 : 80,
            Rcnn = new RcnnOptions { Preset = preset },
            WeightsUrl = url,
        };
        using var model = new CheckpointProbe(options);

        await model.LoadPretrainedWeightsAsync(new CancellationToken(canceled: true));
        Assert.NotNull(model.Location);
        Assert.Equal(url ?? PretrainedRegistry.GetUrl("fasterrcnnm-coco"), model.Location);
    }

    private static ObjectDetectionOptions<double> FasterOptions(string configuration) => new()
    {
        NumClasses = Data.Value.GetProperty("num_classes").GetInt32(),
        InputSize = Ints("input_size"),
        MaxDetections = Data.Value.GetProperty("max_detections").GetInt32(),
        TwoStageLoss = Loss(),
        Rcnn = Settings(configuration),
    };

    private static InstanceSegmentationOptions<double> MaskOptions(string configuration) => new()
    {
        NumClasses = Data.Value.GetProperty("num_classes").GetInt32(),
        InputSize = Ints("input_size"),
        MaxDetections = Data.Value.GetProperty("max_detections").GetInt32(),
        TwoStageLoss = Loss(),
        Rcnn = Settings(configuration),
    };

    private static FasterRCNN<double> Faster(string configuration)
    {
        var model = new FasterRCNN<double>(FasterOptions(configuration));
        model.LoadTorchWeights(Weights(PixelScale(configuration)));
        model.SetTrainingMode(false);
        return model;
    }

    private static MaskRCNN<double> Mask(string configuration)
    {
        var model = new MaskRCNN<double>(MaskOptions(configuration));
        model.LoadTorchWeights(Weights(PixelScale(configuration)));
        return model;
    }

    private static Tensor<double> Wave(int[] size, double scale, bool whole, params double[] phases)
    {
        int length = 3 * size[0] * size[1];
        var values = new double[phases.Length * length];
        for (int i = 0; i < values.Length; i++)
        {
            double value = scale * (0.5 + (0.5 * Math.Sin((0.1 * (i % length)) + phases[i / length])));
            values[i] = whole ? Math.Round(value) : value;
        }
        return new Tensor<double>(values, new[] { phases.Length, 3, size[0], size[1] });
    }

    private static Tensor<double> Image() => Wave(Ints("image"), 255.0, true, 0.3);

    private static Tensor<double> Batch(string configuration) => Wave(Ints("input"), PixelScale(configuration), false, 0.3, 1.1);

    private static List<InstanceSegmentationTrainingTarget<double>>[] Targets()
    {
        int height = Ints("input")[0], width = Ints("input")[1];
        return Data.Value.GetProperty("objects").EnumerateArray().Select(image => image.EnumerateArray().Select(Doubles).Select(o =>
        {
            var mask = new double[height * width];
            for (int i = 0; i < mask.Length; i++)
            {
                double x = ((i % width) + 0.5 - ((o[1] + o[3]) / 2)) / ((o[3] - o[1]) / 2);
                double y = ((i / width) + 0.5 - ((o[2] + o[4]) / 2)) / ((o[4] - o[2]) / 2);
                mask[i] = (x * x) + (y * y) <= 1 ? 1 : 0;
            }
            var box = new DetectionTrainingTarget<double>((int)o[0], (o[1] + o[3]) / 2 / width, (o[2] + o[4]) / 2 / height,
                (o[3] - o[1]) / width, (o[4] - o[2]) / height);
            return new InstanceSegmentationTrainingTarget<double>(box, new Tensor<double>(mask, new[] { height, width }));
        }).ToList()).ToArray();
    }

    private static DetectionTrainingBatch<double> BoxTargets()
        => new(Targets().Select(image => image.Select(target => target.Box).ToArray()).ToArray());

    private static void AssertClose(double expected, double actual, double tolerance, string what)
        => Assert.True(Math.Abs(expected - actual) <= tolerance * Math.Max(1.0, Math.Abs(expected)),
            $"{what}: reference {expected:R}, AiDotNet {actual:R}.");

    private static void AssertDetections(JsonElement expected, IReadOnlyList<Detection<double>> actual, string what)
    {
        var rows = expected.EnumerateArray().Select(row => Doubles(row.GetProperty("detection"))).ToArray();
        Assert.Equal(rows.Length, actual.Count);
        for (int i = 0; i < rows.Length; i++)
        {
            var (x1, y1, x2, y2) = actual[i].Box.ToXYXY();
            double[] values = { x1, y1, x2, y2, actual[i].Confidence };
            Assert.Equal((int)rows[i][5], actual[i].ClassId);
            for (int k = 0; k < values.Length; k++) AssertClose(rows[i][k], values[k], DetectionTolerance, $"{what} detection {i} value {k}");
        }
    }

    private static void AssertInstances(JsonElement expected, MaskRCNN<double> model, Tensor<double> image, int stride, string what)
    {
        var actual = model.Segment(image).Instances;
        AssertDetections(expected, actual.Select(i => new Detection<double>(i.Box, i.ClassId, i.Confidence)).ToList(), what);
        int index = 0;
        foreach (var row in expected.EnumerateArray())
        {
            var mask = actual[index++].Mask.ToArray();
            Assert.Equal(row.GetProperty("mask_pixels").GetInt32(), (int)mask.Sum());
            var samples = Doubles(row.GetProperty("mask"));
            for (int k = 0; k < samples.Length; k++) Assert.Equal(samples[k], mask[k * stride]);
        }
    }

    [Theory]
    [InlineData("MMDetection")]
    [InlineData("Detectron2")]
    [InlineData("custom")]
    public void FasterRcnn_DetectsWhatTheProjectDetects(string configuration)
    {
        var expected = Generated(configuration + " FasterRCNN");
        using var model = Faster(configuration);
        AssertDetections(expected.GetProperty("detections"), model.Detect(Image()).Detections, configuration);
        Assert.Equal(expected.GetProperty("trained_parameter_count").GetInt64(),
            TensorModelTrainer<double>.LiveTrainableTensors(model).Sum(p => (long)p.Length));
    }

    [Theory]
    [InlineData("MMDetection")]
    [InlineData("Detectron2")]
    public void MaskRcnn_MasksWhatTheProjectMasks(string configuration)
    {
        var expected = Generated(configuration + " MaskRCNN");
        var model = Mask(configuration);
        AssertInstances(expected.GetProperty("detections"), model, Image(), Data.Value.GetProperty("mask_stride").GetInt32(), configuration);
        Assert.Equal(expected.GetProperty("trained_parameter_count").GetInt64(),
            TensorModelTrainer<double>.LiveTrainableTensors(model).Sum(p => (long)p.Length));
    }

    private static void AssertGradients(JsonElement expected, Tensor<double> loss, GradientTape<double> tape, Tensor<double>[] parameters, string what)
    {
        AssertClose(expected.GetProperty("loss").GetDouble(), loss[0], 1e-9, $"{what} loss");
        var gradients = tape.ComputeGradients(loss, parameters);
        double absolute = 0, squares = 0, weighted = 0;
        foreach (var parameter in parameters)
        {
            if (!gradients.TryGetValue(parameter, out var gradient)) continue;
            var g = gradient.ToArray();
            var w = parameter.ToArray();
            for (int i = 0; i < g.Length; i++)
            {
                absolute += Math.Abs(g[i]);
                squares += g[i] * g[i];
                weighted += g[i] * w[i];
            }
        }
        AssertClose(expected.GetProperty("gradient_abs_sum").GetDouble(), absolute, 1e-6, $"{what} sum |gradient|");
        AssertClose(expected.GetProperty("gradient_square_sum").GetDouble(), squares, 1e-6, $"{what} sum gradient^2");
        AssertClose(expected.GetProperty("gradient_weight_sum").GetDouble(), weighted, 1e-6, $"{what} sum gradient * weight");
    }

    [Theory]
    [InlineData("MMDetection")]
    [InlineData("Detectron2")]
    [InlineData("custom")]
    public void FasterRcnn_LossAndGradients_MatchTheProject(string configuration)
    {
        using var model = Faster(configuration);
        model.SetTrainingMode(true);
        using var tape = new GradientTape<double>();
        var loss = model.DetectionLoss(Batch(configuration), BoxTargets(), new Random(0));
        AssertGradients(Generated(configuration + " FasterRCNN"), loss, tape, TensorModelTrainer<double>.LiveTrainableTensors(model), configuration);
    }

    [Theory]
    [InlineData("MMDetection")]
    [InlineData("Detectron2")]
    public void MaskRcnn_LossAndGradients_MatchTheProject(string configuration)
    {
        var model = Mask(configuration);
        using var tape = new GradientTape<double>();
        var loss = model.InstanceLoss(Batch(configuration), Targets(), new Random(0));
        AssertGradients(Generated(configuration + " MaskRCNN"), loss, tape, TensorModelTrainer<double>.LiveTrainableTensors(model), configuration);
    }

    private static void AssertTwoSteps(JsonElement expected, Tensor<double>[] parameters, Func<double> step, string what)
    {
        var before = parameters.Select(p => p.ToArray()).ToArray();
        foreach (double loss in Doubles(expected.GetProperty("trained_losses"))) AssertClose(loss, step(), 1e-7, $"{what} step loss");
        double absolute = 0, squares = 0;
        for (int p = 0; p < parameters.Length; p++)
        {
            var after = parameters[p].ToArray();
            for (int i = 0; i < after.Length; i++)
            {
                double update = after[i] - before[p][i];
                absolute += Math.Abs(update);
                squares += update * update;
            }
        }
        AssertClose(1.0, absolute / expected.GetProperty("update_abs_sum").GetDouble(), 1e-6, $"{what} sum |update|");
        AssertClose(1.0, squares / expected.GetProperty("update_square_sum").GetDouble(), 1e-6, $"{what} sum update^2");
    }

    [Theory]
    [InlineData("MMDetection")]
    [InlineData("Detectron2")]
    [InlineData("custom")]
    public void FasterRcnn_TwoTrainingSteps_MatchTheProject(string configuration)
    {
        using var model = Faster(configuration);
        AssertTwoSteps(Generated(configuration + " FasterRCNN"), TensorModelTrainer<double>.LiveTrainableTensors(model), () =>
        {
            model.TrainDetections(Batch(configuration), BoxTargets());
            return model.GetLastLoss();
        }, configuration);
    }

    [Theory]
    [InlineData("MMDetection")]
    [InlineData("Detectron2")]
    public void MaskRcnn_TwoTrainingSteps_MatchTheProject(string configuration)
    {
        var model = Mask(configuration);
        AssertTwoSteps(Generated(configuration + " MaskRCNN"), TensorModelTrainer<double>.LiveTrainableTensors(model), () =>
        {
            model.TrainInstanceBatch(Batch(configuration), Targets());
            return model.GetLastLoss();
        }, configuration);
    }

    [Fact]
    public async Task Presets_SurviveCopyingAndSaving_AndAFileOfAnotherPresetIsRefused()
    {
        var expected = Generated("Detectron2 MaskRCNN").GetProperty("detections");
        int stride = Data.Value.GetProperty("mask_stride").GetInt32();
        var mask = Mask("Detectron2");
        AssertInstances(expected, Assert.IsType<MaskRCNN<double>>(mask.DeepCopy()), Image(), stride, "DeepCopy");
        AssertInstances(expected, Assert.IsType<MaskRCNN<double>>(mask.Clone()), Image(), stride, "Clone");
        using var faster = Faster("custom");
        AssertDetections(Generated("custom FasterRCNN").GetProperty("detections"),
            Assert.IsType<FasterRCNN<double>>(faster.DeepCopy()).Detect(Image()).Detections, "Faster R-CNN DeepCopy");

        string path = Path.Combine(Path.GetTempPath(), Guid.NewGuid().ToString("N") + ".weights");
        try
        {
            mask.SaveWeights(path);
            var loaded = new MaskRCNN<double>(MaskOptions("Detectron2"));
            await loaded.LoadWeightsAsync(path);
            AssertInstances(expected, loaded, Image(), stride, "SaveWeights");
            var other = new MaskRCNN<double>(MaskOptions("MMDetection"));
            var error = await Assert.ThrowsAsync<InvalidDataException>(() => other.LoadWeightsAsync(path));
            Assert.Contains("RcnnOptions.Preset = Detectron2", error.Message);

            faster.SaveWeights(path);
            using var detectron = new FasterRCNN<double>(FasterOptions("Detectron2"));
            error = await Assert.ThrowsAsync<InvalidDataException>(() => detectron.LoadWeightsAsync(path));
            Assert.Contains("RcnnOptions.Preset = MMDetection", error.Message);
        }
        finally
        {
            File.Delete(path);
        }
    }

    // The published files, pinned by SHA-256, from the directory RCNN_CHECKPOINTS or downloaded once.
    private static Task<string> CheckpointAsync(string name)
    {
        string release = name switch
        {
            "MMDetection FasterRCNN" => "https://download.openmmlab.com/mmdetection/v2.0/faster_rcnn/faster_rcnn_r50_fpn_1x_coco/",
            "MMDetection MaskRCNN" => "https://download.openmmlab.com/mmdetection/v2.0/mask_rcnn/mask_rcnn_r50_fpn_1x_coco/",
            "Detectron2 FasterRCNN" => "https://dl.fbaipublicfiles.com/detectron2/COCO-Detection/faster_rcnn_R_50_FPN_1x/137257794/",
            _ => "https://dl.fbaipublicfiles.com/detectron2/COCO-InstanceSegmentation/mask_rcnn_R_50_FPN_1x/137260431/",
        };
        var expected = Data.Value.GetProperty("checkpoints").GetProperty(name);
        return PublishedDetectionCheckpoints.CheckpointAsync(release, "RCNN_CHECKPOINTS",
            expected.GetProperty("file").GetString() ?? string.Empty, expected.GetProperty("sha256").GetString() ?? string.Empty);
    }

    [Theory]
    [InlineData(RcnnPreset.MMDetection)]
    [InlineData(RcnnPreset.Detectron2)]
    public async Task PublishedFasterRcnn_DetectsWhatTheProjectDetects(RcnnPreset preset)
    {
        string name = $"{preset} FasterRCNN";
        // Every other option stays at its default.
        using var model = new FasterRCNN<double>(new ObjectDetectionOptions<double> { NumClasses = 80, Rcnn = new RcnnOptions { Preset = preset } });
        await model.LoadWeightsAsync(await CheckpointAsync(name));
        model.SetTrainingMode(false);
        var detections = model.Detect(PublishedDetectionCheckpoints.Photograph()).Detections;
        AssertDetections(Data.Value.GetProperty("checkpoints").GetProperty(name).GetProperty("detections"), detections, name);
        Assert.Equal("person", detections[0].ClassName);
    }

    [Theory]
    [InlineData(RcnnPreset.MMDetection)]
    [InlineData(RcnnPreset.Detectron2)]
    public async Task PublishedMaskRcnn_MasksWhatTheProjectMasks(RcnnPreset preset)
    {
        string name = $"{preset} MaskRCNN";
        var model = new MaskRCNN<double>(new InstanceSegmentationOptions<double> { NumClasses = 80, Rcnn = new RcnnOptions { Preset = preset } });
        await model.LoadWeightsAsync(await CheckpointAsync(name));
        AssertInstances(Data.Value.GetProperty("checkpoints").GetProperty(name).GetProperty("detections"), model,
            PublishedDetectionCheckpoints.Photograph(), Data.Value.GetProperty("checkpoint_mask_stride").GetInt32(), name);
    }

    [Fact]
    public async Task ACheckpointOfAnotherProject_IsRefused()
    {
        using var model = new FasterRCNN<double>(new ObjectDetectionOptions<double> { NumClasses = 80 });
        string path = await CheckpointAsync("Detectron2 FasterRCNN");
        var error = await Assert.ThrowsAsync<InvalidDataException>(() => model.LoadWeightsAsync(path));
        Assert.Contains("preset Torchvision", error.Message);
    }

    [Fact]
    public void InvalidSettings_AreRefused()
    {
        AssertRefused<ArgumentOutOfRangeException>(new RcnnOptions { Preset = (RcnnPreset)3 });
        AssertRefused<ArgumentOutOfRangeException>(new RcnnOptions { ProposalSmoothL1Beta = -1 });
        AssertRefused<ArgumentOutOfRangeException>(new RcnnOptions { RoiSamplingRatio = -1 });

        var options = FasterOptions("MMDetection");
        options.Size = ModelSize.Nano; // a ResNet-18, which has no bottleneck blocks
        options.Rcnn = new RcnnOptions { DownsampleInFirstConvolution = false };
        Assert.Throws<NotSupportedException>(() => new FasterRCNN<double>(options));
        options.Rcnn = new RcnnOptions { Preset = RcnnPreset.Detectron2 };
        using var small = new FasterRCNN<double>(options);
    }

    private static void AssertRefused<TException>(RcnnOptions rcnn) where TException : Exception
    {
        var options = FasterOptions("MMDetection");
        options.Rcnn = rcnn;
        Assert.Throws<TException>(() => new FasterRCNN<double>(options));
        var segmentation = MaskOptions("MMDetection");
        segmentation.Rcnn = rcnn;
        Assert.Throws<TException>(() => new MaskRCNN<double>(segmentation));
    }

    [Fact]
    public void ProposalBeta_FollowsTheBoxBeta_UntilSet()
    {
        Assert.Equal(0.5, RcnnSettings.Create(new RcnnOptions { SmoothL1Beta = 0.5 }).ProposalBeta);
        var settings = RcnnSettings.Create(new RcnnOptions { ProposalSmoothL1Beta = 0.25 });
        Assert.Equal(0.25, settings.ProposalBeta);
        Assert.Equal(1.0 / 9, settings.BoxBeta);
    }
}
