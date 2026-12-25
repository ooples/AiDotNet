using System;
using System.IO;
using System.Linq;
using System.Text.Json;
using AiDotNet.ModelLoading;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.ComputerVision;

/// <summary>
/// The reference fixtures of the #3064 stage 5 and 6 segmentation models, and the formulas the generators share
/// (tools/reference-data/_segmentation_reference.py): every state-dict tensor is filled from a hash of its name and
/// flat index, the input is a fixed sine pattern, and a fixture stores the reference outputs' shape, sum, absolute sum
/// and every <c>sample_stride</c>-th value.
/// </summary>
internal sealed class SegmentationReferenceData
{
    private readonly JsonElement _root;

    private SegmentationReferenceData(JsonElement root) { _root = root; }

    /// <summary>Loads <c>tests/AiDotNet.Tests/ComputerVision/ReferenceData/{name}</c>.</summary>
    internal static SegmentationReferenceData Load(string name)
    {
        string relative = Path.Combine("ComputerVision", "ReferenceData", name);
        string path = Path.Combine(AppContext.BaseDirectory, relative);
        if (!File.Exists(path))
        {
            var dir = new DirectoryInfo(AppContext.BaseDirectory);
            while (dir is not null && !File.Exists(Path.Combine(dir.FullName, "tests", "AiDotNet.Tests", relative))) dir = dir.Parent;
            path = Path.Combine(dir?.FullName ?? throw new FileNotFoundException(name), "tests", "AiDotNet.Tests", relative);
        }
        return new SegmentationReferenceData(JsonDocument.Parse(File.ReadAllText(path)).RootElement);
    }

    internal JsonElement Root => _root;

    internal JsonElement Case(string name) => _root.GetProperty("cases").GetProperty(name);

    internal static double[] Values(JsonElement e) => e.EnumerateArray().Select(v => v.GetDouble()).ToArray();

    internal static int[] Ints(JsonElement e) => e.EnumerateArray().Select(v => v.GetInt32()).ToArray();

    // sum((i + 1) * ord(c)) mod 9973, as the generator's name_hash.
    internal static uint NameHash(string name)
    {
        long h = 0;
        for (int i = 0; i < name.Length; i++) h += (i + 1) * (long)name[i];
        return (uint)(h % 9973);
    }

    // The generator's uniform(): a murmur3-style 32-bit mix of (index, name), mapped to [-1, 1).
    internal static double Uniform(uint nameHash, int index)
    {
        uint x = unchecked((uint)index * 0x9E3779B1u + nameHash * 0x85EBCA77u);
        x ^= x >> 16;
        x = unchecked(x * 0x85EBCA6Bu);
        x ^= x >> 13;
        x = unchecked(x * 0xC2B2AE35u);
        x ^= x >> 16;
        return x / 2147483648.0 - 1.0;
    }

    /// <summary>The generator's value(): norm scales and running variances near 1, biases and running means small,
    /// other tensors uniform with variance gain² / fan_in.</summary>
    internal static double[] Weights(string name, int[] shape, double gain = 1.0)
    {
        int count = shape.Aggregate(1, (a, b) => a * b);
        int fanIn = shape.Length > 1 ? shape.Skip(1).Aggregate(1, (a, b) => a * b) : 1;
        uint hash = NameHash(name);
        bool nearOne = name.EndsWith("norm.weight", StringComparison.Ordinal) || name.EndsWith("running_var", StringComparison.Ordinal)
            || name.EndsWith(".gamma", StringComparison.Ordinal);
        bool small = name.EndsWith(".bias", StringComparison.Ordinal) || name.EndsWith("running_mean", StringComparison.Ordinal);
        var values = new double[count];
        for (int j = 0; j < count; j++)
        {
            double u = Uniform(hash, j);
            values[j] = nearOne ? 1.0 + 0.2 * u : small ? 0.1 * u : gain * Math.Sqrt(3.0 / fanIn) * u;
        }
        return values;
    }

    /// <summary>The weights as a torch tensor source that knows every name.</summary>
    internal static TorchTensorSource Source(double gain = 1.0) => TorchTensorSource.From((n, shape) => Weights(n, shape, gain));

    /// <summary>The generator's sample_input(): 0.5 + 0.5 sin(0.1 i + 0.3) over the flat index.</summary>
    internal static Tensor<double> Input(int[] shape)
    {
        int count = shape.Aggregate(1, (a, b) => a * b);
        var values = new double[count];
        for (int i = 0; i < count; i++) values[i] = 0.5 + 0.5 * Math.Sin(0.1 * i + 0.3);
        return new Tensor<double>(values, shape);
    }

    /// <summary>Checks a tensor against a recorded reference output: its shape, sampled values, sum and absolute sum,
    /// each within <paramref name="tolerance"/> relative to the output's scale.</summary>
    internal void AssertMatches(string label, JsonElement expected, Tensor<double> actual, double tolerance)
    {
        Assert.Equal(Ints(expected.GetProperty("shape")), actual.Shape.ToArray());
        double[] values = actual.Contiguous().ToArray();
        int stride = _root.GetProperty("sample_stride").GetInt32();
        double[] samples = Values(expected.GetProperty("samples"));
        // Small outputs are recorded whole rather than at the file's stride.
        if (samples.Length == values.Length) stride = 1;
        Assert.Equal((values.Length + stride - 1) / stride, samples.Length);
        double scale = Math.Max(1.0, values.Max(v => Math.Abs(v)));
        for (int k = 0; k < samples.Length; k++)
            Assert.True(Math.Abs(samples[k] - values[k * stride]) <= tolerance * scale,
                $"{label}[{k * stride}]: reference {samples[k]:R}, AiDotNet {values[k * stride]:R}.");
        double sum = expected.GetProperty("sum").GetDouble(), absSum = expected.GetProperty("abs_sum").GetDouble();
        Assert.True(Math.Abs(sum - values.Sum()) <= tolerance * Math.Max(1.0, absSum), $"{label} sum: reference {sum:R}, AiDotNet {values.Sum():R}.");
        Assert.True(Math.Abs(absSum - values.Sum(v => Math.Abs(v))) <= tolerance * Math.Max(1.0, absSum),
            $"{label} |sum|: reference {absSum:R}, AiDotNet {values.Sum(v => Math.Abs(v)):R}.");
    }
}
