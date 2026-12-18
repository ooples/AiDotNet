using System;
using System.IO;
using System.Linq;
using System.Text.Json;
using AiDotNet.ComputerVision.Segmentation.InstanceSegmentation;
using AiDotNet.Enums;
using AiDotNet.NeuralNetworks;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.ComputerVision;

/// <summary>
/// ONNX mode of the YOLO instance-segmentation models against onnxruntime
/// (tools/reference-data/segmentation_onnx_reference.py): a tiny random-weight torch.onnx export of an image convolution
/// with stride 2, whose dense logits come out at half the input's size. It checks that the batch axis is added where the
/// export's declared input rank puts it (and removed again), that the coarser logits are resized back to the input's
/// height and width as <c>F.interpolate(mode="bilinear", align_corners=False)</c> resizes them, and that
/// <c>DetectInstances</c> then decodes at the image size.
/// </summary>
public class YoloSegmentationOnnxReferenceTests
{
    // onnxruntime computes in float32; the model reads its float32 output and resizes in double, as the reference does.
    private const double Tolerance = 1e-6;

    private static string FixturePath(string name)
    {
        string relative = Path.Combine("ComputerVision", "ReferenceData", name);
        var dir = new DirectoryInfo(AppContext.BaseDirectory);
        while (dir is not null && !File.Exists(Path.Combine(dir.FullName, "tests", "AiDotNet.Tests", relative))) dir = dir.Parent;
        return Path.Combine(dir?.FullName ?? throw new FileNotFoundException(name), "tests", "AiDotNet.Tests", relative);
    }

    private static readonly Lazy<JsonElement> Data = new(() =>
        JsonDocument.Parse(File.ReadAllText(FixturePath("segmentation_onnx_reference.json"))).RootElement);

    private static JsonElement Case(string name) => Data.Value.GetProperty("cases").GetProperty(name);

    private static int[] Ints(JsonElement e) => e.EnumerateArray().Select(v => v.GetInt32()).ToArray();

    private static double[] Values(JsonElement e) => e.EnumerateArray().Select(v => v.GetDouble()).ToArray();

    // The generator's input: 0.5 + 0.5 sin(0.1 i + 0.3), rounded to float32 as the export receives it.
    private static Tensor<double> Input(int[] shape)
    {
        int count = shape.Aggregate(1, (a, b) => a * b);
        var values = new double[count];
        for (int i = 0; i < count; i++) values[i] = (float)(0.5 + 0.5 * Math.Sin(0.1 * i + 0.3));
        return new Tensor<double>(values, shape);
    }

    private static Tensor<double> Sample(Tensor<double> batch, int index)
    {
        var shape = batch.Shape.ToArray().Skip(1).ToArray();
        int size = shape.Aggregate(1, (a, b) => a * b);
        return new Tensor<double>(batch.ToArray().Skip(index * size).Take(size).ToArray(), shape);
    }

    private static void AssertClose(double[] expected, Tensor<double> actual, int[] shape, string what)
    {
        Assert.Equal(shape, actual.Shape.ToArray());
        var values = actual.ToArray();
        for (int i = 0; i < expected.Length; i++)
            Assert.True(Math.Abs(values[i] - expected[i]) <= Tolerance, $"{what}[{i}]: onnxruntime {expected[i]:R}, AiDotNet {values[i]:R}.");
    }

    private static NeuralNetworkArchitecture<double> Architecture(int height, int width, int channels, int classes) =>
        new(InputType.ThreeDimensional, NeuralNetworkTaskType.MultiClassClassification, NetworkComplexity.Deep,
            inputSize: 0, inputHeight: height, inputWidth: width, inputDepth: channels, outputSize: classes);

    [Fact]
    public void YOLOv8Seg_DenseExport_IsBatched_ResizedToTheInput_AndDecodedAtTheImageSize()
    {
        var data = Case("Image");
        int[] inputShape = Ints(data.GetProperty("input_shape"));
        int[] resizedShape = Ints(data.GetProperty("resized_shape"));
        var resized = Values(data.GetProperty("resized"));
        var model = new YOLOv8Seg<double>(Architecture(inputShape[2], inputShape[3], 1, 3), FixturePath("segmentation_onnx_image.onnx"),
            new YOLOv8SegOptions { NumClasses = 3 });
        var input = Input(inputShape);

        AssertClose(resized, model.Predict(input), resizedShape, "batched");
        var image = Sample(input, 0);
        int plane = resized.Length / resizedShape[0];
        AssertClose(resized.Take(plane).ToArray(), model.Predict(image), resizedShape.Skip(1).ToArray(), "image 0");
        // Segment returns the dense map unfiltered; instance decoding is DetectInstances'.
        AssertClose(resized.Take(plane).ToArray(), model.Segment(image), resizedShape.Skip(1).ToArray(), "Segment");

        var result = model.DetectInstances(image);
        Assert.Equal(inputShape[2], result.ImageHeight);
        Assert.Equal(inputShape[3], result.ImageWidth);
        Assert.All(result.Instances, instance => Assert.Equal(new[] { inputShape[2], inputShape[3] }, instance.Mask.Shape.ToArray()));
    }

    [Fact]
    public void DenseInstances_AtIoUThresholdZero_KeepsDisjointMasks()
    {
        // Class 1 wins in two disjoint 3x3 squares of an 8x8 map; their mask IoU is 0, which is not above 0.
        const int side = 8;
        var logits = new Tensor<double>(new[] { 2, side, side });
        foreach (var (top, left) in new[] { (0, 0), (5, 5) })
            for (int y = top; y < top + 3; y++)
                for (int x = left; x < left + 3; x++)
                    logits[1, y, x] = 5.0;
        var result = YoloSegmentationRuntime<double>.DenseInstances(logits, 2, 10, 0.0, 0.0, "test");
        Assert.Equal(2, result.Instances.Count(instance => instance.ClassId == 1));
    }
}
