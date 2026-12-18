using System;
using System.IO;
using System.Linq;
using System.Text.Json;
using AiDotNet.ComputerVision.Segmentation.Medical;
using AiDotNet.Enums;
using AiDotNet.ModelLoading;
using AiDotNet.NeuralNetworks;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.ComputerVision;

/// <summary>
/// UniverSeg against the official implementation (JJGO/UniverSeg, tools/reference-data/universeg_reference.py):
/// <c>universeg(version="v1")</c>, the released four-level CrossBlock U-Net with 64 features. Every state-dict tensor
/// is filled from the same formula on both sides (a 32-bit hash of the tensor's name and index, scaled by its role) and
/// the float64 logits must match for a batch of two 32x32 queries with three support pairs and a 48x48 query with two.
/// The default training loss is compared with the paper's soft Dice loss (Appendix B, Eq. 4), written out in the
/// generator because the repository has no training code.
/// </summary>
public class UniverSegReferenceTests
{
    private const double Tolerance = 1e-8;

    private static readonly Lazy<JsonElement> Data = new(() =>
    {
        const string name = "universeg_reference.json";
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

    // The generator's value(): biases small, other tensors uniform with variance 2 / fan_in.
    private static double[] Weights(string name, int[] shape)
    {
        int count = shape.Aggregate(1, (a, b) => a * b);
        int fanIn = shape.Skip(1).Aggregate(1, (a, b) => a * b);
        uint hash = NameHash(name);
        bool bias = name.EndsWith(".bias", StringComparison.Ordinal);
        var values = new double[count];
        for (int j = 0; j < count; j++)
        {
            double u = Uniform(hash, j);
            values[j] = bias ? 0.1 * u : Math.Sqrt(6.0 / fanIn) * u;
        }
        return values;
    }

    // The generator's pattern(): 0.5 + 0.5 sin(a i + b) over the flat index, optionally thresholded to a label map.
    private static Tensor<double> Pattern(int[] shape, double a, double b, double? threshold = null)
    {
        int count = shape.Aggregate(1, (x, y) => x * y);
        var values = new double[count];
        for (int i = 0; i < count; i++)
        {
            double v = 0.5 + 0.5 * Math.Sin(a * i + b);
            values[i] = threshold is double t ? (v > t ? 1.0 : 0.0) : v;
        }
        return new Tensor<double>(values, shape);
    }

    private static UniverSeg<double> Model(int size) =>
        new(new NeuralNetworkArchitecture<double>(InputType.ThreeDimensional, NeuralNetworkTaskType.BinaryClassification,
            NetworkComplexity.Deep, inputSize: 0, inputHeight: size, inputWidth: size, inputDepth: 1, outputSize: 1));

    [Theory]
    [InlineData("Batch2Support3Size32")]
    [InlineData("Batch1Support2Size48")]
    public void UniverSeg_MatchesOfficialImplementation(string name)
    {
        var expected = Data.Value.GetProperty("cases").GetProperty(name);
        int batch = expected.GetProperty("batch").GetInt32();
        int support = expected.GetProperty("support").GetInt32();
        int size = expected.GetProperty("size").GetInt32();
        var output = expected.GetProperty("output");
        int[] outputShape = Ints(output.GetProperty("shape"));

        var model = Model(size);
        model.LoadTorchWeights(TorchTensorSource.From(Weights));
        Assert.Equal(expected.GetProperty("parameter_count").GetInt64(), (long)model.GetParameters().Length);
        model.SetTrainingMode(false);
        model.SetSupportSet(Pattern(new[] { support, 1, size, size }, 0.07, 1.1), Pattern(new[] { support, 1, size, size }, 0.013, 0.5, 0.6));
        var actual = model.Predict(Pattern(new[] { batch, 1, size, size }, 0.1, 0.3));

        Assert.Equal(outputShape, actual.Shape.ToArray());
        double[] values = actual.Contiguous().ToArray();
        int stride = Data.Value.GetProperty("sample_stride").GetInt32();
        double[] samples = output.GetProperty("samples").EnumerateArray().Select(v => v.GetDouble()).ToArray();
        for (int k = 0; k < samples.Length; k++)
            Assert.True(Math.Abs(samples[k] - values[k * stride]) <= Tolerance * Math.Max(1.0, Math.Abs(samples[k])),
                $"{name}[{k * stride}]: reference {samples[k]:R}, AiDotNet {values[k * stride]:R}.");
        double sum = output.GetProperty("sum").GetDouble(), absSum = output.GetProperty("abs_sum").GetDouble();
        Assert.True(Math.Abs(sum - values.Sum()) <= Tolerance * Math.Max(1.0, absSum), $"{name} sum: reference {sum:R}, AiDotNet {values.Sum():R}.");
    }

    [Theory]
    [InlineData("Batch2")]
    [InlineData("Batch1Channels2")]
    public void UniverSeg_TrainingLoss_IsThePapersSoftDice(string name)
    {
        var expected = Data.Value.GetProperty("loss").GetProperty(name);
        int[] shape = Ints(expected.GetProperty("shape"));
        int count = shape.Aggregate(1, (a, b) => a * b);
        var logits = new double[count];
        for (int i = 0; i < count; i++) logits[i] = 2.0 * Math.Sin(0.37 * i + 0.1);
        var labels = Pattern(shape, 0.29, 0.7, 0.5);
        double reference = expected.GetProperty("loss").GetDouble();
        double actual = new UniverSegSoftDiceLoss<double>().ComputeTapeLoss(new Tensor<double>(logits, shape), labels).ToArray()[0];
        Assert.True(Math.Abs(actual - reference) <= 1e-12, $"{name}: reference {reference:R}, AiDotNet {actual:R}.");
        if (shape[1] == 1)
        {
            // A single-channel label map may drop its channel axis.
            var squeezed = new Tensor<double>(labels.ToArray(), new[] { shape[0], shape[2], shape[3] });
            double fromMap = new UniverSegSoftDiceLoss<double>().ComputeTapeLoss(new Tensor<double>(logits, shape), squeezed).ToArray()[0];
            Assert.True(Math.Abs(fromMap - reference) <= 1e-12, $"{name} (map): reference {reference:R}, AiDotNet {fromMap:R}.");
        }
    }

    [Fact]
    public void UniverSeg_DefaultsAreThePapers()
    {
        var options = new UniverSegOptions();
        Assert.Equal(new[] { 64, 64, 64, 64 }, options.EncoderFeatures);
        Assert.Equal(new[] { 64, 64, 64 }, options.DecoderFeatures);
        var model = Model(32);
        Assert.IsType<UniverSegSoftDiceLoss<double>>(model.DefaultLossFunction);
        var recipe = PaperOptimizerFactory.Find(model);
        Assert.NotNull(recipe);
        Assert.Equal(OptimizerKind.Adam, recipe?.Optimizer);
        Assert.Equal(1e-4, recipe?.LearningRate);
    }
}
