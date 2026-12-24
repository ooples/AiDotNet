using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text.Json;
using System.Threading.Tasks;
using AiDotNet.ComputerVision;
using AiDotNet.ComputerVision.Detection;
using AiDotNet.ComputerVision.Detection.Losses;
using AiDotNet.ComputerVision.Segmentation.InstanceSegmentation;
using AiDotNet.ModelLoading;
using AiDotNet.Models.Options;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.ComputerVision;

/// <summary>
/// Mask R-CNN against torchvision 0.29 (tools/reference-data/mask_rcnn_reference.py). Both sides fill every state-dict tensor
/// from the same formula by name; the detections and masks of a non-square image, the training loss, its gradients and the
/// weights after two training steps must then agree.
/// </summary>
public class MaskRcnnReferenceTests
{
    // torchvision scales the boxes back to the image by a single-precision ratio.
    private const double DetectionTolerance = 1e-6;

    private static readonly Lazy<JsonElement> Data = new(() =>
    {
        string relative = Path.Combine("tests", "AiDotNet.Tests", "ComputerVision", "ReferenceData", "mask_rcnn_reference.json");
        var dir = new DirectoryInfo(AppContext.BaseDirectory);
        while (dir is not null && !File.Exists(Path.Combine(dir.FullName, relative))) dir = dir.Parent;
        string path = Path.Combine(dir?.FullName ?? throw new FileNotFoundException(relative), relative);
        return JsonDocument.Parse(File.ReadAllText(path)).RootElement;
    });

    private static double Number(string name) => Data.Value.GetProperty(name).GetDouble();

    private static int[] Ints(string name) => Data.Value.GetProperty(name).EnumerateArray().Select(v => v.GetInt32()).ToArray();

    private static double[] Doubles(JsonElement e) => e.EnumerateArray().Select(v => v.GetDouble()).ToArray();

    private static InstanceSegmentationOptions<double> Options()
    {
        int sample = Data.Value.GetProperty("sample").GetInt32();
        return new InstanceSegmentationOptions<double>
        {
            NumClasses = Data.Value.GetProperty("num_classes").GetInt32(),
            InputSize = Ints("input_size"),
            MaxDetections = Data.Value.GetProperty("max_detections").GetInt32(),
            TwoStageLoss = new TwoStageDetectionLossOptions { RpnBatchSizePerImage = sample, RoiBatchSizePerImage = sample },
        };
    }

    private static double[] Weights(string name, int[] shape)
        => YoloSegmentationReferenceTests.Weights(
            // One-dimensional weights are batch-norm scales.
            shape.Length == 1 && name.EndsWith(".weight", StringComparison.Ordinal) ? name.Substring(0, name.Length - "weight".Length) + "bn.weight" : name,
            shape, Number("gain"));

    private static MaskRCNN<double> Loaded(InstanceSegmentationOptions<double>? options = null)
    {
        var model = new MaskRCNN<double>(options ?? Options());
        model.LoadTorchWeights(TorchTensorSource.From((key, shape) => Weights(key, shape)));
        return model;
    }

    private static Tensor<double> Wave(int[] size, double scale, params double[] phases)
    {
        int length = 3 * size[0] * size[1];
        var values = new double[phases.Length * length];
        for (int i = 0; i < values.Length; i++)
        {
            double value = scale * (0.5 + (0.5 * Math.Sin((0.1 * (i % length)) + phases[i / length])));
            values[i] = scale > 1 ? Math.Round(value) : value;
        }
        return new Tensor<double>(values, new[] { phases.Length, 3, size[0], size[1] });
    }

    private static Tensor<double> Input(params double[] phases) => Wave(Ints("input"), 1.0, phases);

    private static Tensor<double> Image() => Wave(Ints("image"), 255.0, 0.3);

    /// <summary>The generator's objects, each with the ellipse inscribed in its box as mask.</summary>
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

    private static void AssertClose(double expected, double actual, double tolerance, string what)
        => Assert.True(Math.Abs(expected - actual) <= tolerance * Math.Max(1.0, Math.Abs(expected)),
            $"{what}: torchvision {expected:R}, AiDotNet {actual:R}.");

    private static void AssertInstances(string name, MaskRCNN<double> model)
    {
        var expected = Data.Value.GetProperty(name).EnumerateArray().ToArray();
        var actual = model.Segment(Image()).Instances;
        Assert.Equal(expected.Length, actual.Count);
        for (int i = 0; i < expected.Length; i++)
        {
            var row = Doubles(expected[i].GetProperty("detection"));
            var (x1, y1, x2, y2) = actual[i].Box.ToXYXY();
            double[] values = { x1, y1, x2, y2, actual[i].Confidence };
            Assert.Equal((int)row[5], actual[i].ClassId);
            for (int k = 0; k < values.Length; k++) AssertClose(row[k], values[k], DetectionTolerance, $"{name} {i} value {k}");

            // The generator refuses mask values on the threshold, so every pixel's side is well defined.
            Assert.Equal(Ints("image"), actual[i].Mask.Shape.ToArray());
            var mask = actual[i].Mask.ToArray();
            Assert.Equal(expected[i].GetProperty("mask_pixels").GetInt32(), (int)mask.Sum());
            var samples = Doubles(expected[i].GetProperty("mask"));
            int stride = Data.Value.GetProperty("mask_stride").GetInt32();
            for (int k = 0; k < samples.Length; k++) Assert.Equal(samples[k] > 0.5 ? 1.0 : 0.0, mask[k * stride]);
        }
    }

    [Fact]
    public void Segment_ReusingOptionsForDetectron2_KeepsTorchvisionPreprocessing()
    {
        var options = Options();
        using var model = Loaded(options);

        options.Rcnn = new RcnnOptions { Preset = RcnnPreset.Detectron2 };
        AssertInstances("detections", model);
    }

    [Fact]
    public void Segment_RejectsInvalidInputSizeIncludingInPlaceEdits()
    {
        var options = new InstanceSegmentationOptions<double> { NumClasses = 1 };
        using var model = new MaskRCNN<double>(options);
        var image = new Tensor<double>(new[] { 1, 3, 8, 8 });

        void AssertRejected()
        {
            var error = Assert.Throws<ArgumentException>(() => model.Segment(image));
            Assert.Equal(nameof(options.InputSize), error.ParamName);
        }

        options.InputSize[0] = 0;
        AssertRejected();
        foreach (var invalid in new int[][]
        {
            null!, Array.Empty<int>(), new[] { 800 }, new[] { 800, 1333, 1 },
            new[] { 0, 1333 }, new[] { 800, 0 }, new[] { -1, 1333 }, new[] { 800, -1 }
        })
        {
            options.InputSize = invalid;
            AssertRejected();
        }
    }

    [Fact]
    public void Segment_WithTorchvisionWeights_MatchesTorchvision()
    {
        var model = Loaded();
        AssertInstances("detections", model);
        Assert.Equal(Data.Value.GetProperty("trained_parameter_count").GetInt64(),
            TensorModelTrainer<double>.LiveTrainableTensors(model).Sum(p => (long)p.Length));
    }

    [Fact]
    public void LossAndGradients_OnAFixedBatch_MatchTorchvision()
    {
        var model = Loaded();
        using var tape = new GradientTape<double>();
        var total = model.InstanceLoss(Input(0.3, 1.1), Targets(), new Random(0));
        var parameters = TensorModelTrainer<double>.LiveTrainableTensors(model);
        var gradients = tape.ComputeGradients(total, parameters);

        AssertClose(Number("loss"), total[0], 1e-9, "loss");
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
        AssertClose(Number("gradient_abs_sum"), absolute, 1e-6, "sum |gradient|");
        AssertClose(Number("gradient_square_sum"), squares, 1e-6, "sum gradient^2");
        AssertClose(Number("gradient_weight_sum"), weighted, 1e-6, "sum gradient * weight");
    }

    [Fact]
    public void TwoTrainingSteps_UpdateTheWeightsAsTorchvisionDoes()
    {
        var model = Loaded();
        var parameters = TensorModelTrainer<double>.LiveTrainableTensors(model);
        var before = parameters.Select(p => p.ToArray()).ToArray();
        var losses = Doubles(Data.Value.GetProperty("trained_losses"));

        model.TrainInstanceBatch(Input(0.3, 1.1), Targets());
        AssertClose(losses[0], model.GetLastLoss(), 1e-7, "first step loss");
        AssertInstances("trained_detections", model);
        model.TrainInstanceBatch(Input(0.3, 1.1), Targets());
        AssertClose(losses[1], model.GetLastLoss(), 1e-7, "second step loss");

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
        AssertClose(1.0, absolute / Number("update_abs_sum"), 1e-6, "sum |update|");
        AssertClose(1.0, squares / Number("update_square_sum"), 1e-6, "sum update^2");
    }

    [Fact]
    public async Task LoadedWeights_SurviveCopyingSavingAndTheBuilder()
    {
        var model = Loaded();
        AssertInstances("detections", Assert.IsType<MaskRCNN<double>>(model.DeepCopy()));
        AssertInstances("detections", Assert.IsType<MaskRCNN<double>>(model.Clone()));

        string path = Path.Combine(Path.GetTempPath(), Guid.NewGuid().ToString("N") + ".weights");
        try
        {
            model.SaveWeights(path);
            var loaded = new MaskRCNN<double>(Options());
            await loaded.LoadWeightsAsync(path);
            AssertInstances("detections", loaded);
            // The fine-tuning recipe follows the weights.
            var direct = Loaded();
            loaded.TrainInstanceBatch(Input(0.3, 1.1), Targets());
            direct.TrainInstanceBatch(Input(0.3, 1.1), Targets());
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
        // Segment also uses the resize and score settings that a raw tensor prediction skips.
        AssertInstances("detections", Assert.IsType<MaskRCNN<double>>(restored.Model));
    }

    [Fact]
    public void RcnnOptions_ReachMaskRcnn_AndOtherSegmentersRefuseThem()
    {
        var options = Options();
        options.Rcnn = new RcnnOptions
        {
            InferenceProposals = 7,
            AnchorSizes = new[] { 16.0, 32.0, 64.0, 128.0, 256.0 },
            AnchorAspectRatios = new[] { 1.0, 2.0 },
        };
        var model = new MaskRCNN<double>(options);
        var (_, proposals, anchors, counts) = model.ProposeRegions(Input(0.3), 1000);
        Assert.InRange(proposals.Length / 4, 1, 7);
        int[] size = Ints("input");
        Assert.Equal(size[0] / 4 * (size[1] / 4) * 2, counts[0]);
        Assert.Equal(new[] { -8.0, -8.0, 8.0, 8.0 }, anchors.Take(4));

        options.Rcnn = new RcnnOptions { InferenceProposals = 0 };
        Assert.Throws<ArgumentOutOfRangeException>(() => new MaskRCNN<double>(options));
        Assert.Throws<NotSupportedException>(() => new SOLOv2<double>(options));
        Assert.Throws<NotSupportedException>(() => new YOLOSeg<double>(options));
    }

    [Fact]
    public void Checkpoint_WithOtherClasses_NamesTheClassCount()
    {
        var model = new MaskRCNN<double>(Options());
        var state = new Dictionary<string, Tensor<float>> { ["roi_heads.box_predictor.cls_score.weight"] = new(new[] { 91, 1024 }) };
        var error = Assert.Throws<InvalidDataException>(() => model.LoadTorchWeights(TorchTensorSource.From(state)));
        Assert.Contains("NumClasses = 90", error.Message);
    }
}
