using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text.Json;
using System.Text.RegularExpressions;
using AiDotNet.ComputerVision.Detection;
using AiDotNet.ComputerVision.Segmentation.InstanceSegmentation;
using AiDotNet.Enums;
using AiDotNet.ModelLoading;
using AiDotNet.NeuralNetworks;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.ComputerVision;

/// <summary>
/// The YOLO instance segmenters against ultralytics 8.4 (tools/reference-data/yolo_seg_reference.py): each model is
/// built from its ultralytics YAML (yolov8n-seg, yolov9c-seg, yolov9e-seg, yolo11n-seg, yolo12n-seg, yolo26n-seg; four
/// classes), every state-dict tensor is filled from the same formula on both sides (a 32-bit hash of the tensor's name
/// and index, scaled by its role), and the float64 forward pass on a 64x64 image must reproduce the Segment head's
/// decoded predictions <c>[1, 40, 84]</c> and prototypes <c>[1, 32, 16, 16]</c>, and the parameter count the ultralytics
/// model's (DFL's fixed integral excluded). The training loss on a fixed two-image batch must equal the model's
/// ultralytics criterion (<c>v8SegmentationLoss</c>; <c>E2ELoss</c> over <c>SegmentLoss26</c> for YOLO26), total and items.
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

    // The loss fixture's box- and class-branch output biases (2.0 and -4.0 plus the hash term), as the generator's
    // head_output_bias.
    private static readonly Regex BoxOutputBias = new(@"\.(one2one_)?cv2\.\d\.2\.bias$", RegexOptions.CultureInvariant);
    private static readonly Regex ClassOutputBias = new(@"\.(one2one_)?cv3\.\d\.2\.bias$", RegexOptions.CultureInvariant);

    private static double[] Weights(string name, int[] shape, double gain, bool loss = false)
    {
        double? offset = !loss ? null : BoxOutputBias.IsMatch(name) ? 2.0 : ClassOutputBias.IsMatch(name) ? -4.0 : null;
        int count = shape.Aggregate(1, (a, b) => a * b);
        int fanIn = shape.Length > 1 ? shape.Skip(1).Aggregate(1, (a, b) => a * b) : 1;
        uint hash = NameHash(name);
        var values = new double[count];
        for (int j = 0; j < count; j++)
        {
            double u = Uniform(hash, j);
            values[j] = offset.HasValue ? offset.Value + 0.1 * u
                : name.EndsWith("running_var", StringComparison.Ordinal) ? 0.75 + 0.5 * u * u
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

    // The loss batch: the image and its mirror (torch.flip(-1)).
    private static Tensor<double> LossImages(int size)
    {
        var one = Image(size);
        var batch = new Tensor<double>(new[] { 2, 3, size, size });
        int plane = size * size;
        for (int c = 0; c < 3; c++)
            for (int y = 0; y < size; y++)
                for (int x = 0; x < size; x++)
                {
                    double v = one[c * plane + y * size + x];
                    batch[c * plane + y * size + x] = v;
                    batch[3 * plane + c * plane + y * size + (size - 1 - x)] = v;
                }
        return batch;
    }

    private static NeuralNetworkArchitecture<double> Architecture(int size, int classes) =>
        new(InputType.ThreeDimensional, NeuralNetworkTaskType.MultiClassClassification, NetworkComplexity.Deep,
            inputSize: 0, inputHeight: size, inputWidth: size, inputDepth: 3, outputSize: classes);

    // Default options (the paper's default scale: n, or c for YOLOv9; YOLOv9SegE is the e scale) with the fixture's
    // class count.
    private static (Func<Tensor<double>, Tensor<double>> Predict, YoloSegmentationNetwork<double> Network, long Parameters,
        Action<TorchTensorSource> Load, Func<Tensor<double>, InstanceSegmentationResult<double>> Detect) Build(string model, int size, int classes)
    {
        var arch = Architecture(size, classes);
        switch (model)
        {
            case "YOLOv9SegE":
            {
                var m = new YOLOv9Seg<double>(arch, options: new YOLOv9SegOptions { NumClasses = classes, ModelSize = YOLOv9SegModelSize.E });
                return (m.Predict, m.Network, m.ParameterCount, m.LoadTorchWeights, m.DetectInstances);
            }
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
    [InlineData("YOLOv9SegE")]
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

    [Theory]
    [InlineData("YOLOv8Seg")]
    [InlineData("YOLOv9Seg")]
    [InlineData("YOLO11Seg")]
    [InlineData("YOLOv12Seg")]
    [InlineData("YOLO26Seg")]
    public void Loss_OnAFixedBatch_MatchesTheUltralyticsCriterion(string model)
    {
        var expected = Model(model);
        int size = Data.Value.GetProperty("size").GetInt32(), classes = Data.Value.GetProperty("num_classes").GetInt32();
        double gain = expected.GetProperty("gain").GetDouble();
        var built = Build(model, size, classes);
        built.Load(TorchTensorSource.From((name, shape) => Weights(name, shape, gain, loss: true)));

        var batch = Data.Value.GetProperty("loss_batch");
        int maskSize = batch.GetProperty("mask_size").GetInt32();
        var targets = new YoloSegmentationTargets(size, size, maskSize, maskSize,
            batch.GetProperty("classes").EnumerateArray().Select(c => c.EnumerateArray().Select(v => v.GetInt32()).ToArray()).ToArray(),
            batch.GetProperty("boxes").EnumerateArray().Select(Values).ToArray(),
            batch.GetProperty("masks").EnumerateArray().Select(m => m.EnumerateArray().Select(v => v.GetInt32()).ToArray()).ToArray());

        // The reference runs the network in evaluation mode (running batch-norm statistics); so does this.
        var network = built.Network;
        var outputs = network.ForwardTraining(LossImages(size));
        var loss = new YoloSegmentationLoss<double>(classes, network.Head.RegMax, network.Head.EndToEnd)
            .Compute(outputs, targets, out var items);

        double expectedLoss = expected.GetProperty("loss").GetDouble();
        Assert.True(Math.Abs(expectedLoss - loss[0]) <= 1e-9 * Math.Abs(expectedLoss),
            $"{model} loss: ultralytics {expectedLoss:R}, AiDotNet {loss[0]:R}.");
        var expectedItems = Values(expected.GetProperty("loss_items"));
        string[] names = { "box", "seg", "cls", "dfl", "sem" };
        for (int i = 0; i < expectedItems.Length; i++)
            Assert.True(Math.Abs(expectedItems[i] - items[i]) <= 1e-9 * Math.Max(1.0, Math.Abs(expectedItems[i])),
                $"{model} {names[i]} loss: ultralytics {expectedItems[i]:R}, AiDotNet {items[i]:R}.");

        // YOLO26: E2ELoss's one-to-many weight after 37 of 100 epochs, and the loss it gives on the same batch.
        if (expected.TryGetProperty("loss_schedule", out var schedule))
        {
            double weight = YoloSegmentationLoss<double>.OneToManyWeightAt(schedule.GetProperty("completed_epochs").GetInt32(),
                schedule.GetProperty("total_epochs").GetInt32());
            double expectedWeight = schedule.GetProperty("one_to_many").GetDouble();
            Assert.True(Math.Abs(expectedWeight - weight) <= 1e-15, $"one-to-many weight: ultralytics {expectedWeight:R}, AiDotNet {weight:R}.");
            var later = new YoloSegmentationLoss<double>(classes, network.Head.RegMax, network.Head.EndToEnd)
                .Compute(outputs, targets, out _, weight);
            double expectedLater = schedule.GetProperty("loss").GetDouble();
            Assert.True(Math.Abs(expectedLater - later[0]) <= 1e-9 * Math.Abs(expectedLater),
                $"{model} scheduled loss: ultralytics {expectedLater:R}, AiDotNet {later[0]:R}.");
        }
    }

    [Fact]
    public void OneToManyWeight_FollowsTheE2ELossDecay()
    {
        var schedule = Model("YOLO26Seg").GetProperty("loss_schedule").GetProperty("decay");
        foreach (var sample in schedule.EnumerateArray())
        {
            int done = sample[0].GetInt32(), total = sample[1].GetInt32();
            double expected = sample[2].GetDouble(), actual = YoloSegmentationLoss<double>.OneToManyWeightAt(done, total);
            Assert.True(Math.Abs(expected - actual) <= 1e-15, $"decay({done}) of {total} epochs: ultralytics {expected:R}, AiDotNet {actual:R}.");
        }
    }

    [Fact]
    public void TrainInstances_AdvancesTheYolo26LossSchedulePerEpoch()
    {
        int size = 64, classes = 4;
        var model = new YOLO26Seg<double>(Architecture(size, classes),
            options: new YOLO26SegOptions { NumClasses = classes, TrainingEpochs = 3, StepsPerEpoch = 2 });
        var images = LossImages(size);
        IReadOnlyList<IReadOnlyList<InstanceSegmentationTrainingTarget<double>>> targets = new[]
        {
            new[] { Circle(1, 22, 26, 14, size) },
            new[] { Circle(0, 30, 22, 14, size) },
        };
        // Epochs of two steps: 0.8 for epoch 0, 0.45 after one of three epochs, 0.1 after two.
        double[] expected = { 0.8, 0.8, 0.45, 0.45, 0.1 };
        for (int step = 0; step < expected.Length; step++)
        {
            Assert.True(Math.Abs(expected[step] - model.NextOneToManyWeight) <= 1e-12,
                $"Step {step}: expected weight {expected[step]:R}, got {model.NextOneToManyWeight:R}.");
            if (step < expected.Length - 1) model.TrainInstances(images, targets);
        }
    }

    [Fact]
    public void TrainInstances_TakesAStepThatLowersTheLoss()
    {
        int size = 64, classes = 4;
        var model = new YOLOv8Seg<double>(Architecture(size, classes), options: new YOLOv8SegOptions { NumClasses = classes });
        var images = LossImages(size);
        IReadOnlyList<IReadOnlyList<InstanceSegmentationTrainingTarget<double>>> targets = new[]
        {
            new[] { Circle(1, 22, 26, 14, size), Circle(3, 44, 38, 12, size) },
            new[] { Circle(0, 30, 22, 14, size) },
        };
        var batch = YoloSegmentationTargets.FromInstances<double>(targets, size, size, classes);
        Assert.Equal(new[] { 16, 16 }, new[] { batch.MaskHeight, batch.MaskWidth });

        // Scored in training mode (batch statistics), the mode the steps train in.
        double Evaluate()
        {
            model.SetTrainingMode(true);
            var outputs = model.Network.ForwardTraining(images);
            return new YoloSegmentationLoss<double>(classes, 16, false).Compute(outputs, batch, out _)[0];
        }

        double before = Evaluate();
        for (int step = 0; step < 3; step++) model.TrainInstances(images, targets);
        double after = Evaluate();
        Assert.True(double.IsFinite(after), "The loss is not finite after training.");
        Assert.True(after < before, $"Three steps did not lower the loss: {before:R} -> {after:R}.");
    }

    // A disc of the given class, centre and radius (pixels), with its normalized box.
    private static InstanceSegmentationTrainingTarget<double> Circle(int classId, double cx, double cy, double radius, int size)
    {
        var mask = new Tensor<double>(new[] { size, size });
        for (int y = 0; y < size; y++)
            for (int x = 0; x < size; x++)
            {
                double dx = x + 0.5 - cx, dy = y + 0.5 - cy;
                if (dx * dx + dy * dy <= radius * radius) mask[y * size + x] = 1;
            }
        var box = new DetectionTrainingTarget<double>(classId, cx / size, cy / size, 2 * radius / size, 2 * radius / size);
        return new InstanceSegmentationTrainingTarget<double>(box, mask);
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
