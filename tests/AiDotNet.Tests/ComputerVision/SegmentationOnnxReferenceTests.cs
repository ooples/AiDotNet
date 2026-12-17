using System;
using System.IO;
using System.Linq;
using System.Text.Json;
using AiDotNet.ComputerVision.Segmentation.InstanceSegmentation;
using AiDotNet.ComputerVision.Segmentation.Medical;
using AiDotNet.Enums;
using AiDotNet.NeuralNetworks;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.ComputerVision;

/// <summary>
/// ONNX mode of the segmentation models against onnxruntime (tools/reference-data/segmentation_onnx_reference.py): two
/// tiny random-weight torch.onnx exports, an image convolution with stride 2 (logits at half the input's size) and a
/// volume convolution. They check that the batch axis is added where the export's declared input rank puts it (and
/// removed again), and that an export's coarser dense logits are resized back to the input's height and width as
/// <c>F.interpolate(mode="bilinear", align_corners=False)</c> resizes them.
/// </summary>
public class SegmentationOnnxReferenceTests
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
    public void MedNeXt_ImageExport_IsBatchedByItsRank_AndItsLogitsAreResizedToTheInput()
    {
        var data = Case("Image");
        int[] inputShape = Ints(data.GetProperty("input_shape"));
        int[] resizedShape = Ints(data.GetProperty("resized_shape"));
        var resized = Values(data.GetProperty("resized"));
        var model = new MedNeXt<double>(Architecture(inputShape[2], inputShape[3], 1, 3), FixturePath("segmentation_onnx_image.onnx"),
            new MedNeXtOptions { NumClasses = 3, SpatialDimensions = 2 });
        var input = Input(inputShape);

        // A batch [B, 1, H, W] goes through as it is; the [B, 3, H/2, W/2] logits come back at H x W.
        AssertClose(resized, model.Predict(input), resizedShape, "batched");

        // One image [1, H, W] gains the batch axis for the rank-4 export and loses it again.
        int plane = resized.Length / resizedShape[0];
        for (int b = 0; b < inputShape[0]; b++)
            AssertClose(resized.Skip(b * plane).Take(plane).ToArray(), model.Predict(Sample(input, b)),
                resizedShape.Skip(1).ToArray(), $"image {b}");
    }

    [Fact]
    public void MedNeXt_VolumeExport_GetsTheBatchAxisItsRankDeclares()
    {
        var data = Case("Volume");
        int[] inputShape = Ints(data.GetProperty("input_shape"));
        int[] outputShape = Ints(data.GetProperty("output_shape"));
        var output = Values(data.GetProperty("output"));
        var model = new MedNeXt<double>(Architecture(inputShape[3], inputShape[4], 1, 2), FixturePath("segmentation_onnx_volume.onnx"),
            new MedNeXtOptions { NumClasses = 2, SpatialDimensions = 3 });
        var input = Input(inputShape);

        AssertClose(output, model.Predict(input), outputShape, "batched volumes");
        // One volume [1, D, H, W]: rank 4, which a 2D model would read as a batch of images, gains the batch axis
        // because the export declares a rank-5 input.
        int volume = output.Length / outputShape[0];
        for (int b = 0; b < inputShape[0]; b++)
            AssertClose(output.Skip(b * volume).Take(volume).ToArray(), model.Predict(Sample(input, b)),
                outputShape.Skip(1).ToArray(), $"volume {b}");
    }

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

        var result = model.DetectInstances(image);
        Assert.Equal(inputShape[2], result.ImageHeight);
        Assert.Equal(inputShape[3], result.ImageWidth);
        Assert.All(result.Instances, instance => Assert.Equal(new[] { inputShape[2], inputShape[3] }, instance.Mask.Shape.ToArray()));
    }
}
