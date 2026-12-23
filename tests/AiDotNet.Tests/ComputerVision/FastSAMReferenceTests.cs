using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text.Json;
using AiDotNet.ComputerVision.Segmentation.Efficient;
using AiDotNet.Enums;
using AiDotNet.ModelLoading;
using AiDotNet.NeuralNetworks;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.ComputerVision;

/// <summary>
/// FastSAM against ultralytics 8.4 (tools/reference-data/fastsam_reference.py). FastSAM-s and FastSAM-x are
/// yolov8s-seg and yolov8x-seg with one class; every state-dict tensor is filled from the YOLO reference tests' formula
/// on both sides, and the float64 forward pass must reproduce the Segment head's decoded predictions, the prototypes and
/// the parameter count. On FastSAM-s's output, everything mode must reproduce ultralytics' FastSAMPredictor (NMS, masks
/// at the image size, empty masks dropped) mask for mask, except that boxes near the border stay where the network puts
/// them; the box and point prompts must select the masks <c>FastSAMPredictor.prompt</c> selects.
/// </summary>
public class FastSAMReferenceTests
{
    private const double Tolerance = 1e-8;

    private static readonly Lazy<JsonElement> Data = new(() =>
    {
        const string name = "fastsam_reference.json";
        string relative = Path.Combine("ComputerVision", "ReferenceData", name);
        var dir = new DirectoryInfo(AppContext.BaseDirectory);
        while (dir is not null && !File.Exists(Path.Combine(dir.FullName, "tests", "AiDotNet.Tests", relative))) dir = dir.Parent;
        string path = Path.Combine(dir?.FullName ?? throw new FileNotFoundException(name), "tests", "AiDotNet.Tests", relative);
        return JsonDocument.Parse(File.ReadAllText(path)).RootElement;
    });

    private static JsonElement Model(string name) => Data.Value.GetProperty("models").GetProperty(name);

    private static double[] Values(JsonElement e) => e.EnumerateArray().Select(v => v.GetDouble()).ToArray();

    private static int[] Ints(JsonElement e) => e.EnumerateArray().Select(v => v.GetInt32()).ToArray();

    private static FastSAM<double> Build(string checkpoint, FastSAMOptions? options = null)
    {
        var expected = Model(checkpoint);
        int size = expected.GetProperty("size").GetInt32();
        options ??= new FastSAMOptions();
        options.ModelSize = checkpoint == "FastSAM-x" ? FastSAMModelSize.X : FastSAMModelSize.S;
        var model = new FastSAM<double>(new NeuralNetworkArchitecture<double>(InputType.ThreeDimensional,
            NeuralNetworkTaskType.ImageSegmentation, NetworkComplexity.Deep, inputSize: 0, inputHeight: size,
            inputWidth: size, inputDepth: 3, outputSize: 1), options: options);
        double gain = expected.GetProperty("gain").GetDouble();
        model.LoadTorchWeights(TorchTensorSource.From((name, shape) => YoloSegmentationReferenceTests.Weights(name, shape, gain)));
        return model;
    }

    // FastSAM-s with the predictor settings the fixture recorded.
    private static (FastSAM<double> Model, JsonElement Predictor, Tensor<double> Image) Predictor()
    {
        var predictor = Model("FastSAM-s").GetProperty("predictor");
        var model = Build("FastSAM-s", new FastSAMOptions
        {
            ConfidenceThreshold = predictor.GetProperty("confidence_threshold").GetDouble(),
            IouThreshold = predictor.GetProperty("iou_threshold").GetDouble(),
            MaxDetections = predictor.GetProperty("max_detections").GetInt32(),
        });
        return (model, predictor, YoloSegmentationReferenceTests.Image(Model("FastSAM-s").GetProperty("size").GetInt32()));
    }

    private static void AssertSampled(double[] expected, Tensor<double> actual, int stride, string what)
    {
        Assert.Equal((actual.Length + stride - 1) / stride, expected.Length);
        for (int k = 0; k < expected.Length; k++)
        {
            double a = actual[k * stride];
            Assert.True(Math.Abs(expected[k] - a) <= Tolerance * Math.Max(1.0, Math.Abs(expected[k])),
                $"{what}[{k * stride}]: ultralytics {expected[k]:R}, AiDotNet {a:R}.");
        }
    }

    private static void AssertSum(double expected, Tensor<double> actual, bool absolute, string what)
    {
        double sum = 0;
        for (int i = 0; i < actual.Length; i++) sum += absolute ? Math.Abs(actual[i]) : actual[i];
        Assert.True(Math.Abs(expected - sum) <= Tolerance * Math.Max(1.0, Math.Abs(expected)),
            $"{what}: ultralytics {expected:R}, AiDotNet {sum:R}.");
    }

    // numpy.packbits of the row-major mask, base64.
    private static bool[] Unpack(string packed, int pixels)
    {
        var bytes = Convert.FromBase64String(packed);
        return Enumerable.Range(0, pixels).Select(i => (bytes[i >> 3] >> (7 - (i & 7)) & 1) == 1).ToArray();
    }

    private static void AssertMask(bool[] expected, Tensor<double> masks, int index, string what)
    {
        int plane = expected.Length;
        for (int i = 0; i < plane; i++)
            Assert.True(expected[i] == masks[index * plane + i] > 0.5,
                $"{what}: pixel {i} is {(expected[i] ? 1 : 0)} in ultralytics, {masks[index * plane + i]} in AiDotNet.");
    }

    private static void AssertSelection(JsonElement predictor, int[] selected, AiDotNet.Interfaces.PromptedSegmentationResult<double> result,
        int pixels, string what)
    {
        var confidences = Values(predictor.GetProperty("confidences"));
        var masks = predictor.GetProperty("masks").EnumerateArray().Select(m => m.GetString()!).ToArray();
        Assert.Equal(selected.Length, result.Scores.Length);
        Assert.Equal(selected.Length, result.Masks.Shape[0]);
        for (int k = 0; k < selected.Length; k++)
        {
            Assert.True(Math.Abs(confidences[selected[k]] - result.Scores[k]) <= Tolerance,
                $"{what}: mask {k} should be everything-mode mask {selected[k]} (confidence {confidences[selected[k]]:R}), got {result.Scores[k]:R}.");
            AssertMask(Unpack(masks[selected[k]], pixels), result.Masks, k, $"{what} mask {k}");
        }
    }

    [Theory]
    [InlineData("FastSAM-s")]
    [InlineData("FastSAM-x")]
    public void Forward_WithUltralyticsWeights_MatchesTheSegmentHead(string checkpoint)
    {
        var expected = Model(checkpoint);
        var model = Build(checkpoint);
        Assert.Equal(expected.GetProperty("parameter_count").GetInt64(), model.TrainableParameterCount);
        var image = YoloSegmentationReferenceTests.Image(expected.GetProperty("size").GetInt32());
        int predictionStride = Data.Value.GetProperty("prediction_stride").GetInt32();
        int prototypeStride = Data.Value.GetProperty("prototype_stride").GetInt32();

        var predictions = model.Predict(image);
        Assert.Equal(Ints(expected.GetProperty("prediction_shape")), predictions.Shape.ToArray());
        AssertSampled(Values(expected.GetProperty("predictions")), predictions, predictionStride, $"{checkpoint} predictions");
        AssertSum(expected.GetProperty("prediction_sum").GetDouble(), predictions, false, $"{checkpoint} prediction sum");
        AssertSum(expected.GetProperty("prediction_abs_sum").GetDouble(), predictions, true, $"{checkpoint} prediction |sum|");

        // Evaluation mode, as Predict runs the network (batch-norm running statistics).
        model.SetTrainingMode(false);
        var prototypes = model.Network.Forward(image).Prototypes;
        Assert.Equal(Ints(expected.GetProperty("prototype_shape")), prototypes.Shape.ToArray());
        AssertSampled(Values(expected.GetProperty("prototypes")), prototypes, prototypeStride, $"{checkpoint} prototypes");
        AssertSum(expected.GetProperty("prototype_sum").GetDouble(), prototypes, false, $"{checkpoint} prototype sum");
        AssertSum(expected.GetProperty("prototype_abs_sum").GetDouble(), prototypes, true, $"{checkpoint} prototype |sum|");
    }

    [Fact]
    public void EverythingMode_MatchesFastSAMPredictor()
    {
        var (model, predictor, image) = Predictor();
        var boxes = Values(predictor.GetProperty("boxes"));
        var confidences = Values(predictor.GetProperty("confidences"));
        int size = image.Shape[2], pixels = size * size;

        var all = model.SegmentAll(image);
        Assert.Equal(confidences.Length, all.Instances.Count);
        int compared = 0;
        for (int i = 0; i < confidences.Length; i++)
        {
            var instance = all.Instances[i];
            Assert.True(Math.Abs(confidences[i] - instance.Confidence) <= Tolerance,
                $"mask {i}: ultralytics confidence {confidences[i]:R}, AiDotNet {instance.Confidence:R}.");
            var box = new[] { instance.Box.X1, instance.Box.Y1, instance.Box.X2, instance.Box.Y2 };
            // The recorded sides that lie on the image border were moved there; every other side is the network's own.
            for (int c = 0; c < 4; c++)
                if (boxes[4 * i + c] > 0 && boxes[4 * i + c] < size) compared++;
            for (int c = 0; c < 4; c++)
                Assert.True(boxes[4 * i + c] <= 0 || boxes[4 * i + c] >= size || Math.Abs(boxes[4 * i + c] - box[c]) <= Tolerance * Math.Max(1.0, Math.Abs(boxes[4 * i + c])),
                    $"mask {i} box[{c}]: ultralytics {boxes[4 * i + c]:R}, AiDotNet {box[c]:R}.");
        }

        Assert.True(compared > 10, $"Only {compared} box sides were compared.");

        model.SetImage(image.Reshape(new[] { 3, size, size }));
        var everything = model.SegmentEverything();
        var masks = predictor.GetProperty("masks").EnumerateArray().Select(m => m.GetString()!).ToArray();
        Assert.Equal(masks.Length, everything.Count);
        for (int i = 0; i < masks.Length; i++)
        {
            Assert.Equal(new[] { 1, size, size }, everything[i].Masks.Shape.ToArray());
            Assert.True(Math.Abs(confidences[i] - everything[i].Scores[0]) <= Tolerance, $"mask {i} confidence.");
            AssertMask(Unpack(masks[i], pixels), everything[i].Masks, 0, $"everything mask {i}");
        }
    }

    [Fact]
    public void BoxPrompts_SelectTheMasksFastSAMPredictorSelects()
    {
        var (model, predictor, image) = Predictor();
        int size = image.Shape[2];
        model.SetImage(image);
        foreach (var prompt in predictor.GetProperty("box_prompts").EnumerateArray())
        {
            var rows = prompt.GetProperty("boxes").EnumerateArray().Select(Values).ToArray();
            var boxes = rows.Length == 1
                ? new Tensor<double>(new[] { 4 }, new Vector<double>(rows[0]))
                : new Tensor<double>(new[] { rows.Length, 4 }, new Vector<double>(rows.SelectMany(r => r).ToArray()));
            var result = model.SegmentFromBox(boxes);
            AssertSelection(predictor, Ints(prompt.GetProperty("selected")), result, size * size,
                $"boxes {string.Join(" ", rows.Select(r => $"[{string.Join(", ", r)}]"))}");
        }
    }

    [Fact]
    public void PointPrompts_SelectTheMasksFastSAMPredictorSelects()
    {
        var (model, predictor, image) = Predictor();
        int size = image.Shape[2];
        model.SetImage(image);
        foreach (var prompt in predictor.GetProperty("point_prompts").EnumerateArray())
        {
            var rows = prompt.GetProperty("points").EnumerateArray().Select(Values).ToArray();
            var labels = Values(prompt.GetProperty("labels"));
            if (labels.All(v => v == 0)) continue;   // PromptsWithoutAnAnswer_GiveAClearError
            var result = model.SegmentFromPoints(
                new Tensor<double>(new[] { rows.Length, 2 }, new Vector<double>(rows.SelectMany(r => r).ToArray())),
                new Tensor<double>(new[] { labels.Length }, new Vector<double>(labels)));
            AssertSelection(predictor, Ints(prompt.GetProperty("selected")), result, size * size,
                $"points {string.Join(" ", rows.Select(r => $"[{string.Join(", ", r)}]"))} labels [{string.Join(", ", labels)}]");
        }
    }

    [Fact]
    public void PromptsWithoutAnAnswer_GiveAClearError()
    {
        var (model, _, image) = Predictor();
        model.SetImage(image);
        var background = Assert.Throws<NotSupportedException>(() => model.SegmentFromPoints(
            new Tensor<double>(new[] { 1, 2 }, new Vector<double>(new[] { 60.0, 80.0 })), new Tensor<double>(new[] { 1 })));
        Assert.Contains("foreground point", background.Message);
        // A box without area holds no mask pixel.
        var empty = Assert.Throws<NotSupportedException>(() => model.SegmentFromBox(
            new Tensor<double>(new[] { 4 }, new Vector<double>(new[] { 60.0, 80.0, 60.0, 80.0 }))));
        Assert.Contains("no mask that overlaps", empty.Message);
    }

    [Fact]
    public void Prompts_NeedAnImage_AndThereIsNoMaskPrompt()
    {
        var (model, _, image) = Predictor();
        Assert.False(model.SupportsMaskPrompts);
        Assert.Throws<InvalidOperationException>(() => model.SegmentFromBox(new Tensor<double>(new[] { 4 })));
        Assert.Throws<InvalidOperationException>(() => model.SegmentEverything());
        model.SetImage(image);
        Assert.Throws<NotSupportedException>(() => model.SegmentFromMask(new Tensor<double>(new[] { image.Shape[2], image.Shape[3] })));
        Assert.Throws<ArgumentException>(() => model.SegmentFromPoints(new Tensor<double>(new[] { 2, 2 }), new Tensor<double>(new[] { 3 })));
    }

    [Fact]
    public void DefaultOptions_AreThePapers()
    {
        var options = new FastSAMOptions();
        Assert.Equal(FastSAMModelSize.X, options.ModelSize);
        Assert.Equal(1, options.NumClasses);
        Assert.Equal(0.4, options.ConfidenceThreshold);
        Assert.Equal(0.9, options.IouThreshold);
        Assert.Equal(300, options.MaxDetections);
        var copy = new FastSAMOptions(new FastSAMOptions { ModelSize = FastSAMModelSize.S, ConfidenceThreshold = 0.25, IouThreshold = 0.7, MaxDetections = 10 });
        Assert.Equal((FastSAMModelSize.S, 0.25, 0.7, 10), (copy.ModelSize, copy.ConfidenceThreshold, copy.IouThreshold, copy.MaxDetections));
        Assert.Throws<ArgumentException>(() => new FastSAMOptions { IouThreshold = 1.5 }.Validate());
        Assert.Throws<ArgumentException>(() => new FastSAMOptions { IouThreshold = double.NaN }.Validate());
        Assert.Throws<ArgumentException>(() => new FastSAMOptions { ConfidenceThreshold = double.NaN }.Validate());
        new FastSAMOptions { ConfidenceThreshold = 0, IouThreshold = 0 }.Validate();
        new FastSAMOptions { ConfidenceThreshold = 1, IouThreshold = 1 }.Validate();
    }

    [Fact]
    public void ModelSize_IsTheBuiltNetworks_WhenTheOptionsChangeLater()
    {
        var options = new FastSAMOptions();
        var model = Build("FastSAM-s", options);
        long parameters = model.TrainableParameterCount;
        options.ModelSize = FastSAMModelSize.X;
        Assert.Equal(FastSAMModelSize.S, model.ModelSize);
        Assert.Equal("S", model.GetModelMetadata().AdditionalInfo["ModelSize"]);
        Assert.Equal(parameters, model.TrainableParameterCount);
    }

    private sealed class ReadinessProbe : FastSAM<double>
    {
        public ReadinessProbe(NeuralNetworkArchitecture<double> architecture, FastSAMOptions options)
            : base(architecture, options: options)
        {
        }

        public void Check() => EnsureImageSet();
    }

    [Fact]
    public void SetImage_SatisfiesTheBaseImageCheck()
    {
        const int size = 64;
        var probe = new ReadinessProbe(new NeuralNetworkArchitecture<double>(InputType.ThreeDimensional,
            NeuralNetworkTaskType.ImageSegmentation, NetworkComplexity.Deep, inputSize: 0, inputHeight: size,
            inputWidth: size, inputDepth: 3, outputSize: 1), new FastSAMOptions { ModelSize = FastSAMModelSize.S });
        Assert.Throws<InvalidOperationException>(() => probe.Check());
        probe.SetImage(YoloSegmentationReferenceTests.Image(size));
        probe.Check();
    }
}
