using System;
using System.IO;
using System.Linq;
using System.Text.Json;
using AiDotNet.ComputerVision.Segmentation.InstanceSegmentation;
using AiDotNet.Enums;
using AiDotNet.ModelLoading;
using AiDotNet.NeuralNetworks;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.ComputerVision;

/// <summary>
/// The YOLO instance segmenters against ultralytics 8.4 (tools/reference-data/yolo_seg_reference.py): each model is
/// built from its ultralytics YAML (yolov8n-seg, yolov9c-seg, yolo11n-seg, yolo12n-seg, yolo26n-seg; four classes),
/// every state-dict tensor is filled from the same formula on both sides (a 32-bit hash of the tensor's name and
/// index, scaled by its role), and the float64 forward pass on a 64x64 image must reproduce the Segment head's
/// decoded predictions <c>[1, 40, 84]</c> and prototypes <c>[1, 32, 16, 16]</c>. The parameter count is that of the
/// ultralytics inference network.
/// </summary>
public class YoloSegmentationReferenceTests
{
    private const double Tolerance = 1e-8;

    private static readonly Lazy<JsonElement> Data = new(() =>
    {
        const string name = "yolo_seg_reference.json";
        string relative = Path.Combine("ComputerVision", "ReferenceData", name);
        var dir = new DirectoryInfo(AppContext.BaseDirectory);
        while (dir is not null && !File.Exists(Path.Combine(dir.FullName, "tests", "AiDotNet.Tests", relative))) dir = dir.Parent;
        string path = Path.Combine(dir?.FullName ?? throw new FileNotFoundException(name), "tests", "AiDotNet.Tests", relative);
        return JsonDocument.Parse(File.ReadAllText(path)).RootElement;
    });

    private static JsonElement Model(string name) => Data.Value.GetProperty("models").GetProperty(name);

    private static double[] Values(JsonElement e) => e.EnumerateArray().Select(v => v.GetDouble()).ToArray();

    // sum((i + 1) * ord(c)) mod 9973, as the generator's name_hash.
    private static uint NameHash(string name)
    {
        long h = 0;
        for (int i = 0; i < name.Length; i++) h += (i + 1) * (long)name[i];
        return (uint)(h % 9973);
    }

    // The generator's uniform(): a murmur3-style 32-bit mix of (index, name), mapped to [-1, 1).
    private static double Uniform(uint nameHash, int index)
    {
        uint x = unchecked((uint)index * 0x9E3779B1u + nameHash * 0x85EBCA77u);
        x ^= x >> 16;
        x = unchecked(x * 0x85EBCA6Bu);
        x ^= x >> 13;
        x = unchecked(x * 0xC2B2AE35u);
        x ^= x >> 16;
        return x / 2147483648.0 - 1.0;
    }

    private static double[] Weights(string name, int[] shape, double gain)
    {
        int count = shape.Aggregate(1, (a, b) => a * b);
        int fanIn = shape.Length > 1 ? shape.Skip(1).Aggregate(1, (a, b) => a * b) : 1;
        uint hash = NameHash(name);
        var values = new double[count];
        for (int j = 0; j < count; j++)
        {
            double u = Uniform(hash, j);
            values[j] = name.EndsWith("running_var", StringComparison.Ordinal) ? 0.75 + 0.5 * u * u
                : name.EndsWith("running_mean", StringComparison.Ordinal) ? 0.1 * u
                : name.EndsWith("bn.weight", StringComparison.Ordinal) ? 1.0 + 0.2 * u
                : name.EndsWith("gamma", StringComparison.Ordinal) ? 0.5 + 0.1 * u
                : name.EndsWith(".bias", StringComparison.Ordinal) ? 0.1 * u
                : gain * Math.Sqrt(3.0 / fanIn) * u;
        }
        return values;
    }

    private static Tensor<double> Image(int size)
    {
        var image = new Tensor<double>(new[] { 1, 3, size, size });
        for (int i = 0; i < image.Length; i++) image[i] = 0.5 + 0.5 * Math.Sin(0.1 * i + 0.3);
        return image;
    }

    private static NeuralNetworkArchitecture<double> Architecture(int size, int classes) =>
        new(InputType.ThreeDimensional, NeuralNetworkTaskType.MultiClassClassification, NetworkComplexity.Deep,
            inputSize: 0, inputHeight: size, inputWidth: size, inputDepth: 3, outputSize: classes);

    // Default options (the paper's default scale: n, or c for YOLOv9) with the fixture's class count.
    private static (Func<Tensor<double>, Tensor<double>> Predict, YoloSegmentationNetwork<double> Network, long Parameters,
        Action<TorchTensorSource> Load, Func<Tensor<double>, InstanceSegmentationResult<double>> Detect) Build(string model, int size, int classes)
    {
        var arch = Architecture(size, classes);
        switch (model)
        {
            case "YOLOv8Seg":
            {
                var m = new YOLOv8Seg<double>(arch, options: new YOLOv8SegOptions { NumClasses = classes });
                return (m.Predict, m.Network, m.ParameterCount, m.LoadTorchWeights, m.DetectInstances);
            }
            case "YOLOv9Seg":
            {
                var m = new YOLOv9Seg<double>(arch, options: new YOLOv9SegOptions { NumClasses = classes });
                return (m.Predict, m.Network, m.ParameterCount, m.LoadTorchWeights, m.DetectInstances);
            }
            case "YOLO11Seg":
            {
                var m = new YOLO11Seg<double>(arch, options: new YOLO11SegOptions { NumClasses = classes });
                return (m.Predict, m.Network, m.ParameterCount, m.LoadTorchWeights, m.DetectInstances);
            }
            case "YOLOv12Seg":
            {
                var m = new YOLOv12Seg<double>(arch, options: new YOLOv12SegOptions { NumClasses = classes });
                return (m.Predict, m.Network, m.ParameterCount, m.LoadTorchWeights, m.DetectInstances);
            }
            case "YOLO26Seg":
            {
                var m = new YOLO26Seg<double>(arch, options: new YOLO26SegOptions { NumClasses = classes });
                return (m.Predict, m.Network, m.ParameterCount, m.LoadTorchWeights, m.DetectInstances);
            }
            default:
                throw new ArgumentOutOfRangeException(nameof(model), model, "Not a YOLO segmenter.");
        }
    }

    private static void AssertSampled(JsonElement expected, string key, Tensor<double> actual, int stride, string what)
    {
        var values = Values(expected.GetProperty(key));
        Assert.Equal((actual.Length + stride - 1) / stride, values.Length);
        for (int k = 0; k < values.Length; k++)
        {
            double a = actual[k * stride];
            Assert.True(Math.Abs(values[k] - a) <= Tolerance * Math.Max(1.0, Math.Abs(values[k])),
                $"{what}[{k * stride}]: ultralytics {values[k]:R}, AiDotNet {a:R}.");
        }
    }

    private static void AssertSum(double expected, Tensor<double> actual, bool absolute, string what)
    {
        double sum = 0;
        for (int i = 0; i < actual.Length; i++) sum += absolute ? Math.Abs(actual[i]) : actual[i];
        Assert.True(Math.Abs(expected - sum) <= Tolerance * Math.Max(1.0, Math.Abs(expected)),
            $"{what}: ultralytics {expected:R}, AiDotNet {sum:R}.");
    }

    [Theory]
    [InlineData("YOLOv8Seg")]
    [InlineData("YOLOv9Seg")]
    [InlineData("YOLO11Seg")]
    [InlineData("YOLOv12Seg")]
    [InlineData("YOLO26Seg")]
    public void Forward_WithUltralyticsWeights_MatchesTheSegmentHead(string model)
    {
        var expected = Model(model);
        int size = Data.Value.GetProperty("size").GetInt32(), classes = Data.Value.GetProperty("num_classes").GetInt32();
        double gain = expected.GetProperty("gain").GetDouble();
        var built = Build(model, size, classes);
        Assert.Equal(expected.GetProperty("parameter_count").GetInt64(), built.Parameters);

        built.Load(TorchTensorSource.From((name, shape) => Weights(name, shape, gain)));
        var image = Image(size);

        var predictions = built.Predict(image);
        Assert.Equal(expected.GetProperty("prediction_shape").EnumerateArray().Select(v => v.GetInt32()).ToArray(), predictions.Shape.ToArray());
        AssertSampled(expected, "predictions", predictions, Data.Value.GetProperty("prediction_stride").GetInt32(), $"{model} predictions");
        AssertSum(expected.GetProperty("prediction_sum").GetDouble(), predictions, false, $"{model} prediction sum");
        AssertSum(expected.GetProperty("prediction_abs_sum").GetDouble(), predictions, true, $"{model} prediction |sum|");

        var prototypes = built.Network.Forward(image).Prototypes;
        Assert.Equal(expected.GetProperty("prototype_shape").EnumerateArray().Select(v => v.GetInt32()).ToArray(), prototypes.Shape.ToArray());
        AssertSampled(expected, "prototypes", prototypes, Data.Value.GetProperty("prototype_stride").GetInt32(), $"{model} prototypes");
        AssertSum(expected.GetProperty("prototype_sum").GetDouble(), prototypes, false, $"{model} prototype sum");
        AssertSum(expected.GetProperty("prototype_abs_sum").GetDouble(), prototypes, true, $"{model} prototype |sum|");
    }

    [Fact]
    public void DetectInstances_MasksLieInsideTheirBoxes()
    {
        var expected = Model("YOLOv8Seg");
        int size = Data.Value.GetProperty("size").GetInt32(), classes = Data.Value.GetProperty("num_classes").GetInt32();
        var built = Build("YOLOv8Seg", size, classes);
        built.Load(TorchTensorSource.From((name, shape) => Weights(name, shape, expected.GetProperty("gain").GetDouble())));
        var result = built.Detect(Image(size));
        Assert.Equal(size, result.ImageHeight);
        Assert.Equal(size, result.ImageWidth);
        foreach (var instance in result.Instances)
        {
            Assert.InRange(instance.ClassId, 0, classes - 1);
            Assert.Equal(new[] { size, size }, instance.Mask.Shape.ToArray());
            double x1 = instance.Box.X1, y1 = instance.Box.Y1, x2 = instance.Box.X2, y2 = instance.Box.Y2;
            for (int y = 0; y < size; y++)
                for (int x = 0; x < size; x++)
                    if (instance.Mask[y * size + x] > 0.5)
                        Assert.True(x >= x1 && x < x2 && y >= y1 && y < y2, $"Mask pixel ({x}, {y}) lies outside its box.");
        }
    }
}
