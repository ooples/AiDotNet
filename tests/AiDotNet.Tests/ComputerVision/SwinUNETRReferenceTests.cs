using System;
using System.IO;
using System.Linq;
using System.Text.Json;
using AiDotNet.ComputerVision.Segmentation.Medical;
using AiDotNet.Enums;
using AiDotNet.ModelLoading;
using AiDotNet.NeuralNetworks;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.ComputerVision;

/// <summary>
/// Swin UNETR against MONAI's <c>SwinUNETR</c> (1.5.1, the implementation the authors trained;
/// tools/reference-data/swinunetr_reference.py) at feature size 12, for a 3D volume and a 2D image batch. Every
/// floating-point state-dict tensor is filled from the same formula on both sides (a 32-bit hash of the tensor's name and
/// index, scaled by its role) and the float64 logits must match. The inputs leave the first stages larger than a window
/// (padding and the shifted-window mask) and the last ones smaller (a shrunken window with the cut relative position
/// index). The default training loss is compared with MONAI's DiceCELoss as the BTCV script configures it.
/// </summary>
public class SwinUNETRReferenceTests
{
    private const double Tolerance = 1e-8;

    private static readonly Lazy<JsonElement> Data = new(() =>
    {
        const string name = "swinunetr_reference.json";
        string relative = Path.Combine("ComputerVision", "ReferenceData", name);
        var dir = new DirectoryInfo(AppContext.BaseDirectory);
        while (dir is not null && !File.Exists(Path.Combine(dir.FullName, "tests", "AiDotNet.Tests", relative))) dir = dir.Parent;
        string path = Path.Combine(dir?.FullName ?? throw new FileNotFoundException(name), "tests", "AiDotNet.Tests", relative);
        return JsonDocument.Parse(File.ReadAllText(path)).RootElement;
    });

    private static int[] Ints(JsonElement e) => e.EnumerateArray().Select(v => v.GetInt32()).ToArray();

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

    // The generator's value(): 1-D weights (norm scales) near 1, biases and relative position bias tables small, other
    // tensors uniform with variance 1 / fan_in.
    private static double[] Weights(string name, int[] shape)
    {
        int count = shape.Aggregate(1, (a, b) => a * b);
        int fanIn = shape.Length > 1 ? shape.Skip(1).Aggregate(1, (a, b) => a * b) : 1;
        uint hash = NameHash(name);
        bool scale = name.EndsWith(".weight", StringComparison.Ordinal) && shape.Length == 1;
        bool small = name.EndsWith(".bias", StringComparison.Ordinal) || name.EndsWith("relative_position_bias_table", StringComparison.Ordinal);
        var values = new double[count];
        for (int j = 0; j < count; j++)
        {
            double u = Uniform(hash, j);
            values[j] = scale ? 1.0 + 0.2 * u : small ? 0.1 * u : Math.Sqrt(3.0 / fanIn) * u;
        }
        return values;
    }

    // The generator's sample_input(): 0.5 + 0.5 sin(0.1 i + 0.3) over the flat index.
    private static Tensor<double> Input(int[] shape)
    {
        int count = shape.Aggregate(1, (a, b) => a * b);
        var values = new double[count];
        for (int i = 0; i < count; i++) values[i] = 0.5 + 0.5 * Math.Sin(0.1 * i + 0.3);
        return new Tensor<double>(values, shape);
    }

    private static SwinUNETR<double> Model(int dims, int[] inputShape, int classes, SwinUNETRModelSize size = SwinUNETRModelSize.Tiny) =>
        new(new NeuralNetworkArchitecture<double>(InputType.ThreeDimensional, NeuralNetworkTaskType.MultiClassClassification,
                NetworkComplexity.Deep, inputSize: 0, inputHeight: inputShape[^2], inputWidth: inputShape[^1], inputDepth: inputShape[1],
                outputSize: classes),
            options: new SwinUNETROptions { NumClasses = classes, ModelSize = size, SpatialDimensions = dims });

    [Theory]
    [InlineData("Volume64x32x32")]
    [InlineData("Image64x32Batch2")]
    public void SwinUNETR_MatchesMonai(string name)
    {
        var expected = Data.Value.GetProperty("cases").GetProperty(name);
        int dims = expected.GetProperty("spatial_dims").GetInt32();
        int[] inputShape = Ints(expected.GetProperty("input_shape"));
        int classes = expected.GetProperty("classes").GetInt32();
        var output = expected.GetProperty("output");
        int[] outputShape = Ints(output.GetProperty("shape"));

        var model = Model(dims, inputShape, classes);
        Assert.Equal(12, model.Network.Configuration.FeatureSize);
        model.LoadTorchWeights(TorchTensorSource.From(Weights));
        Assert.Equal(expected.GetProperty("parameter_count").GetInt64(), (long)model.GetParameters().Length);
        model.SetTrainingMode(false);
        var actual = model.Predict(Input(inputShape));

        Assert.Equal(outputShape, actual.Shape.ToArray());
        double[] values = actual.Contiguous().ToArray();
        int stride = Data.Value.GetProperty("sample_stride").GetInt32();
        double[] samples = output.GetProperty("samples").EnumerateArray().Select(v => v.GetDouble()).ToArray();
        for (int k = 0; k < samples.Length; k++)
            Assert.True(Math.Abs(samples[k] - values[k * stride]) <= Tolerance * Math.Max(1.0, Math.Abs(samples[k])),
                $"{name}[{k * stride}]: reference {samples[k]:R}, AiDotNet {values[k * stride]:R}.");
        double sum = output.GetProperty("sum").GetDouble(), absSum = output.GetProperty("abs_sum").GetDouble();
        Assert.True(Math.Abs(sum - values.Sum()) <= Tolerance * Math.Max(1.0, absSum), $"{name} sum: reference {sum:R}, AiDotNet {values.Sum():R}.");
        Assert.True(Math.Abs(absSum - values.Sum(v => Math.Abs(v))) <= Tolerance * Math.Max(1.0, absSum), $"{name} abs sum: reference {absSum:R}.");
    }

    [Theory]
    [InlineData("Image2Classes3")]
    [InlineData("Volume1Classes4")]
    public void SwinUNETR_TrainingLoss_MatchesMonaiDiceCELoss(string name)
    {
        var expected = Data.Value.GetProperty("loss").GetProperty(name);
        int[] shape = Ints(expected.GetProperty("shape"));
        int batch = shape[0], classes = shape[1], dims = shape.Length - 2;
        int voxels = shape.Skip(2).Aggregate(1, (a, b) => a * b);
        var logitValues = new double[batch * classes * voxels];
        for (int i = 0; i < logitValues.Length; i++) logitValues[i] = 2.0 * Math.Sin(0.37 * i + 0.1);
        var labelValues = new double[batch * voxels];
        var oneHotValues = new double[logitValues.Length];
        for (int j = 0; j < labelValues.Length; j++)
        {
            int label = (int)((long)j * 7 / 5 % classes);
            labelValues[j] = label;
            int n = j / voxels, voxel = j % voxels;
            oneHotValues[(n * classes + label) * voxels + voxel] = 1.0;
        }
        var logits = new Tensor<double>(logitValues, shape);
        var loss = new SwinUNETRDiceCrossEntropyLoss<double>(dims, classes);
        double reference = expected.GetProperty("loss").GetDouble();
        var spatial = shape.Skip(2).ToArray();

        var targets = new[]
        {
            ("labels", new Tensor<double>(labelValues, new[] { batch }.Concat(spatial).ToArray())),
            ("channel labels", new Tensor<double>(labelValues, new[] { batch, 1 }.Concat(spatial).ToArray())),
            ("one-hot", new Tensor<double>(oneHotValues, shape)),
        };
        foreach (var (kind, target) in targets)
        {
            double actual = loss.ComputeTapeLoss(logits, target).ToArray()[0];
            Assert.True(Math.Abs(actual - reference) <= 1e-10, $"{name} ({kind}): reference {reference:R}, AiDotNet {actual:R}.");
        }
    }

    [Fact]
    public void SwinUNETR_DefaultsAreThePapers()
    {
        // The papers' model is the 3D feature-size-48 network without dropout, trained with DiceCELoss.
        var options = new SwinUNETROptions();
        Assert.Equal(SwinUNETRModelSize.Base, options.ModelSize);
        Assert.Equal(3, options.SpatialDimensions);
        Assert.Equal(0.0, options.DropRate);
        Assert.Equal(14, options.NumClasses);

        // A small 2D model checks the wiring: the default loss, and an image whose sides are not multiples of 32
        // (zero-padded to 64x32, then cropped back).
        var model = Model(2, new[] { 1, 1, 40, 24 }, 3);
        Assert.IsType<SwinUNETRDiceCrossEntropyLoss<double>>(model.DefaultLossFunction);
        var configuration = model.Network.Configuration;
        Assert.Equal(new[] { 2, 2, 2, 2 }, configuration.Depths);
        Assert.Equal(new[] { 3, 6, 12, 24 }, configuration.Heads);
        Assert.Equal(7, configuration.Window);
        var output = model.Predict(Input(new[] { 1, 40, 24 }));
        Assert.Equal(new[] { 3, 40, 24 }, output.Shape.ToArray());
        Assert.All(output.ToArray(), v => Assert.False(double.IsNaN(v) || double.IsInfinity(v)));
    }
}
