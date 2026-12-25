using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text.Json;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.NeuralNetworks;

/// <summary>What the tests of the tabular networks against their authors' code share.</summary>
internal static class TabularReference
{
    internal static Lazy<JsonElement> Load(string file) => new(() =>
    {
        string relative = Path.Combine("tests", "AiDotNet.Tests", "NeuralNetworks", "ReferenceData", file);
        var dir = new DirectoryInfo(AppContext.BaseDirectory);
        while (dir is not null && !File.Exists(Path.Combine(dir.FullName, relative))) dir = dir.Parent;
        return JsonDocument.Parse(File.ReadAllText(Path.Combine(dir?.FullName ?? throw new FileNotFoundException(relative), relative))).RootElement;
    });

    internal static double[] Values(JsonElement element) => element.EnumerateArray().Select(v => v.GetDouble()).ToArray();

    internal static int[] Integers(JsonElement element) => element.EnumerateArray().Select(v => v.GetInt32()).ToArray();

    internal static void AssertClose(double[] expected, double[] actual, double tolerance, string what)
    {
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++)
            Assert.True(Math.Abs(expected[i] - actual[i]) <= tolerance, $"{what}[{i}]: expected {expected[i]:G12}, got {actual[i]:G12}");
    }

    // The network's parameter vector also holds the running statistics of its batch norms, which no reference trains.
    private static IEnumerable<(int Start, int Length)> TrainedSlices(NeuralNetworkBase<double> network)
    {
        var segments = new List<(Tensor<double>? Tensor, int Length, bool IsBuffer)>();
        foreach (var layer in network.Layers) ((LayerBase<double>)layer).AppendFlatParameterLayout(segments);
        int start = 0;
        foreach (var (_, length, isBuffer) in segments)
        {
            if (!isBuffer) yield return (start, length);
            start += length;
        }
    }

    internal static double[] TrainedWeights(NeuralNetworkBase<double> network)
    {
        var all = network.GetParameters().ToArray();
        return TrainedSlices(network).SelectMany(slice => all.Skip(slice.Start).Take(slice.Length)).ToArray();
    }

    internal static void SetTrainedWeights(NeuralNetworkBase<double> network, double[] weights)
    {
        var all = network.GetParameters().ToArray();
        int position = 0;
        foreach (var (start, length) in TrainedSlices(network))
        {
            Assert.True(position + length <= weights.Length, $"The network has more than {weights.Length} weights.");
            Array.Copy(weights, position, all, start, length);
            position += length;
        }
        Assert.Equal(weights.Length, position);
        network.SetParameters(new Vector<double>(all));
    }
}
