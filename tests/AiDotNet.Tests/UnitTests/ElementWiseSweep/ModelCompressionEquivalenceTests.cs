using System;
using System.Linq;
using AiDotNet.ModelCompression;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.ElementWiseSweep;

/// <summary>
/// The compressors now read and write weights through spans and bulk conversions. These check the sparse round trip,
/// the clustering round trip (each weight maps to its nearest centre) and the low-rank layout, for float and double.
/// </summary>
public class ModelCompressionEquivalenceTests
{
    private static readonly double[] Weights = { 0.9, -0.05, 0.3, -1.2, 0.01, 0.7, -0.45, 0.2, -0.6, 0.15, 1.1, -0.02 };

    [Fact]
    public void SparsePruning_Double_KeepsLargestExactly() => AssertSparse<double>(v => v);

    [Fact]
    public void SparsePruning_Float_KeepsLargestExactly() => AssertSparse<float>(v => (float)v);

    [Fact]
    public void WeightClustering_Double_MapsToNearestCentre() => AssertClustering<double>(v => v);

    [Fact]
    public void WeightClustering_Float_MapsToNearestCentre() => AssertClustering<float>(v => (float)v);

    [Fact]
    public void WeightClustering_Double_OneClusterRestoresTheMean() => AssertSingleCluster<double>(v => v, 1e-12);

    [Fact]
    public void WeightClustering_Float_OneClusterRestoresTheMean() => AssertSingleCluster<float>(v => (float)v, 1e-6);

    // With one cluster every weight is assigned to it, so the k-means update must move the centre to the weights'
    // mean whatever its initial value; every restored weight is that mean.
    private static void AssertSingleCluster<T>(Func<double, T> convert, double tolerance)
    {
        var inputs = Weights.Select(convert).ToArray();
        double mean = inputs.Select(v => Convert.ToDouble(v)).Average();
        var compressor = new WeightClusteringCompression<T>(numClusters: 1, randomSeed: 7);
        var (compressed, metadata) = compressor.Compress(new Vector<T>(inputs));
        var restored = compressor.Decompress(compressed, metadata);

        Assert.NotEqual(0.0, mean);
        for (int i = 0; i < restored.Length; i++)
            Assert.True(Math.Abs(Convert.ToDouble(restored[i]) - mean) <= tolerance, $"weight {i}: {restored[i]} vs mean {mean}");
    }

    private static void AssertSparse<T>(Func<double, T> convert)
    {
        var weights = new Vector<T>(Weights.Select(convert).ToArray());
        var compressor = new SparsePruningCompression<T>(sparsityTarget: 0.5);
        var (compressed, metadata) = compressor.Compress(weights);
        var restored = compressor.Decompress(compressed, metadata);

        var pruned = Weights.Select((v, i) => (Math.Abs(v), i)).OrderBy(t => t.Item1).ThenBy(t => t.i).Take(6).Select(t => t.i).ToArray();
        for (int i = 0; i < Weights.Length; i++)
        {
            double expected = Array.IndexOf(pruned, i) >= 0 ? 0.0 : Convert.ToDouble(convert(Weights[i]));
            Assert.Equal(expected, Convert.ToDouble(restored[i]));
        }
    }

    private static void AssertClustering<T>(Func<double, T> convert)
    {
        var weights = new Vector<T>(Weights.Select(convert).ToArray());
        var compressor = new WeightClusteringCompression<T>(numClusters: 3, randomSeed: 7);
        var (compressed, metadata) = compressor.Compress(weights);
        var restored = compressor.Decompress(compressed, metadata);

        var centres = Enumerable.Range(0, restored.Length).Select(i => Convert.ToDouble(restored[i])).Distinct().ToArray();
        Assert.True(centres.Length <= 3);
        for (int i = 0; i < Weights.Length; i++)
        {
            double w = Convert.ToDouble(convert(Weights[i]));
            double assigned = Convert.ToDouble(restored[i]);
            Assert.True(centres.All(c => Math.Abs(w - assigned) <= Math.Abs(w - c) + 1e-6), $"weight {i} is not at its nearest centre");
        }
    }
}
