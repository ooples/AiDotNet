using System;
using System.IO;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet.CausalDiscovery;
using AiDotNet.CausalDiscovery.ContinuousOptimization;
using AiDotNet.CausalDiscovery.TimeSeries;
using AiDotNet.Models.Options;
using AiDotNet.Tensors.LinearAlgebra;
using Newtonsoft.Json.Linq;
using Xunit;

namespace AiDotNet.Tests.IntegrationTests.CausalDiscovery;

/// <summary>DYNOTEARS against causalnex, from scripts/reference-fixtures/causal_dynotears.py.</summary>
public class DynotearsReferenceTests
{
    /// <summary>causalnex's own weights move by up to 0.005 when the data are multiplied by 1 + 1e-12.</summary>
    private const double Tolerance = 0.01;

    private sealed class Run
    {
        public double[][] Data { get; set; } = Array.Empty<double[]>();
        public int Lags { get; set; }
        public double Lambda1 { get; set; }
        public double LaggedLambda1 { get; set; }
        public bool Centre { get; set; }
        public int[] Lengths { get; set; } = Array.Empty<int>();

        /// <summary>The weights by lag, one row per source.</summary>
        public double[][] Weights { get; set; } = Array.Empty<double[]>();

        /// <summary>A point where causalnex's function was read: the weights, and the sums of their two parts.</summary>
        public double[][] PointWeights { get; set; } = Array.Empty<double[]>();
        public double[] PointSum { get; set; } = Array.Empty<double>();
        public double Value { get; set; }

        /// <summary>The slope by the positive part of each weight minus that by the negative part.</summary>
        public double[][] GradientDifference { get; set; } = Array.Empty<double[]>();
    }

    private static Run Reference(int index)
    {
        var file = JObject.Parse(File.ReadAllText(Path.Combine(
            AppContext.BaseDirectory, "IntegrationTests", "CausalDiscovery", "ReferenceData", "causal_dynotears_reference.json")));
        return file["runs"]?[index]?.ToObject<Run>() ?? throw new InvalidDataException($"The fixture has no run {index}.");
    }

    private static Matrix<double> Table(double[][] rows)
    {
        var table = new Matrix<double>(rows.Length, rows[0].Length);
        for (int i = 0; i < table.Rows; i++)
            for (int j = 0; j < table.Columns; j++) table[i, j] = rows[i][j];
        return table;
    }

    [Theory(Timeout = 120000)]
    [InlineData(0)]
    [InlineData(1)]
    [InlineData(2)]
    [InlineData(3)]
    [InlineData(4)]
    public async Task Weights_AreThoseOfCausalnex(int index)
    {
        await Task.Yield();
        var run = Reference(index);
        var method = new DYNOTEARSAlgorithm<double>(new CausalDiscoveryOptions
        {
            MaxLag = run.Lags,
            SparsityPenalty = run.Lambda1,
            LaggedSparsityPenalty = run.LaggedLambda1 == run.Lambda1 ? (double?)null : run.LaggedLambda1,
            SeriesLengths = run.Lengths.Length == 1 ? null : run.Lengths,
            CentreSeries = run.Centre ? (bool?)null : false,
        });
        method.DiscoverStructure(Table(run.Data));
        var graph = method.LaggedGraph ?? throw new InvalidOperationException("DYNOTEARS reported no lagged graph.");
        int d = run.Data[0].Length;
        for (int lag = 0; lag <= run.Lags; lag++)
        {
            for (int i = 0; i < d; i++)
            {
                for (int j = 0; j < d; j++)
                {
                    double expected = run.Weights[(lag * d) + i][j];
                    Assert.InRange(graph.GetWeight(i, j, lag), expected - Tolerance, expected + Tolerance);
                }
            }
        }
    }

    [Theory]
    [InlineData(0)]
    [InlineData(1)]
    [InlineData(2)]
    [InlineData(3)]
    [InlineData(4)]
    public void Function_AndItsGradient_AreThoseOfCausalnex(int index)
    {
        var run = Reference(index);
        int n = run.Data.Length, d = run.Data[0].Length, half = d * d * (run.Lags + 1);
        var x = run.Data.SelectMany(row => row).ToArray();
        var recordings = new Recordings(n, run.Lengths, run.Lags);
        if (run.Centre) recordings.Centre(x, d);
        var model = new NotearsDynamicModel(x, n, d, run.Lags, recordings)
        {
            Lambda1 = run.Lambda1,
            LaggedLambda1 = run.LaggedLambda1,
        };

        // The parts of a weight are its positive and negative part here; the penalty on the rest of causalnex's sum is added.
        var weights = run.PointWeights.SelectMany(row => row).ToArray();
        var point = weights.Select(w => Math.Max(w, 0)).Concat(weights.Select(w => Math.Max(-w, 0))).ToArray();
        var gradient = new double[point.Length];
        double value = model.Lagrangian(point, gradient, 1, 0);
        double now = weights.Take(d * d).Sum(w => Math.Abs(w)), past = weights.Skip(d * d).Sum(w => Math.Abs(w));
        value += (run.Lambda1 * (run.PointSum[0] - now)) + (run.LaggedLambda1 * (run.PointSum[1] - past));
        Assert.Equal(run.Value, value, 8);
        var expected = run.GradientDifference.SelectMany(row => row).ToArray();
        for (int k = 0; k < half; k++) Assert.Equal(expected[k], gradient[k] - gradient[half + k], 8);
    }

    [Fact(Timeout = 120000)]
    public async Task Options_ThatMakeNoSense_Throw()
    {
        await Task.Yield();
        foreach (var options in new[]
                 {
                     new CausalDiscoveryOptions { SparsityPenalty = -1 },
                     new CausalDiscoveryOptions { EdgeThreshold = double.NaN },
                     new CausalDiscoveryOptions { MaxIterations = 0 },
                     new CausalDiscoveryOptions { MaxPenalty = 1 },
                     new CausalDiscoveryOptions { LaggedSparsityPenalty = -1 },
                     new CausalDiscoveryOptions { InnerIterations = 50 },
                 })
        {
            Assert.ThrowsAny<ArgumentException>(() => new DYNOTEARSAlgorithm<double>(options));
        }

        Assert.Throws<ArgumentException>(() => new DYNOTEARSAlgorithm<double>().DiscoverStructure(new Matrix<double>(4, 2)));
    }

    /// <summary>The notice about weak links appears only when no threshold is set and some link is weak.</summary>
    [Fact(Timeout = 120000)]
    public async Task WeakLinks_AreKeptWithANotice_UnlessAThresholdIsSet()
    {
        await Task.Yield();
        var data = Table(Reference(0).Data);
        var method = new DYNOTEARSAlgorithm<double>(new CausalDiscoveryOptions { MaxLag = 2 });
        method.DiscoverStructure(data);
        method.DiscoverStructure(data);
        Assert.Contains("EdgeThreshold = 0.3", Assert.Single(method.Notices));
        foreach (double threshold in new[] { 0, 0.3 })
        {
            method = new DYNOTEARSAlgorithm<double>(new CausalDiscoveryOptions { MaxLag = 2, EdgeThreshold = threshold });
            method.DiscoverStructure(data);
            Assert.Empty(method.Notices);
            var links = method.LaggedGraph?.GetLinks() ?? throw new InvalidOperationException("No lagged graph.");
            Assert.Equal(threshold == 0, links.Any(link => Math.Abs(link.Weight) < 0.3));
        }
    }
}
