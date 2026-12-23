using System;
using System.Collections.Generic;
using System.Linq;
using System.Reflection;
using AiDotNet.Enums;
using AiDotNet.Finance.Forecasting.Transformers;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Finance;

/// <summary>
/// PatchTST against the official network (github.com/yuqinie98/PatchTST: <c>PatchTST_backbone</c>, <c>TSTEncoderLayer</c>,
/// <c>series_decomp</c> and <c>RevIN</c>), written out here in plain loops over the model's own weights.
/// </summary>
public class PatchTSTOfficialNetworkTests
{
    private const int Window = 9, Horizon = 2, Features = 2, Patch = 4, Stride = 2, Width = 4, Heads = 2;
    private const double Epsilon = 1e-5;

    private static PatchTSTOptions<double> Options(string change = "")
    {
        var options = new PatchTSTOptions<double>
        {
            SequenceLength = Window, PredictionHorizon = Horizon, NumFeatures = Features, PatchSize = Patch, Stride = Stride,
            NumLayers = 2, NumHeads = Heads, ModelDimension = Width, FeedForwardDimension = 6, Dropout = 0, Seed = 5,
        };
        switch (change)
        {
            case "": break;
            case "no padding": options.PadEnd = false; break;
            case "layer norm": options.UseBatchNorm = false; break;
            case "plain attention": options.UseResidualAttention = false; break;
            case "pre-norm": options.UsePreNorm = true; break;
            case "individual": options.IndividualHead = true; break;
            case "subtract last": options.SubtractLast = true; break;
            case "affine": options.UseAffineScaling = true; break;
            case "decomposition": options.UseDecomposition = true; options.DecompositionKernelSize = 5; break;
            default: throw new ArgumentOutOfRangeException(nameof(change), change, "Unknown case.");
        }

        return options;
    }

    private static PatchTST<double> Model(PatchTSTOptions<double> options) => new(
        new NeuralNetworkArchitecture<double>(
            InputType.OneDimensional, NeuralNetworkTaskType.Regression, inputSize: Features, outputSize: 1),
        options: options);

    private static FieldInfo Field(string name) =>
        typeof(PatchTST<double>).GetField(name, BindingFlags.NonPublic | BindingFlags.Instance) ?? throw new MissingFieldException(name);

    private static double[] Values(PatchTST<double> model, string name) =>
        Assert.IsType<Tensor<double>>(Field(name).GetValue(model)).ToArray();

    private static double[][] Dense(double[][] x, object layer)
    {
        var dense = Assert.IsType<DenseLayer<double>>(layer);
        double[] w = dense.GetWeights().ToArray(), b = dense.GetBiases().ToArray();
        return x.Select(row => Enumerable.Range(0, b.Length)
            .Select(o => b[o] + row.Select((v, i) => v * w[i * b.Length + o]).Sum()).ToArray()).ToArray();
    }

    private static double[][] Add(double[][] a, double[][] b) =>
        a.Select((row, i) => row.Select((v, j) => v + b[i][j]).ToArray()).ToArray();

    /// <summary>An untrained norm: batch norm with mean 0 and variance 1, or layer norm with gain 1 and offset 0.</summary>
    private static double[][] Norm(double[][] x, bool batchNorm) => x.Select(row =>
    {
        double mean = batchNorm ? 0 : row.Average(), variance = batchNorm ? 1 : row.Average(v => (v - mean) * (v - mean));
        return row.Select(v => (v - mean) / Math.Sqrt(variance + Epsilon)).ToArray();
    }).ToArray();

    /// <summary>x times the standard normal CDF, by Simpson's rule.</summary>
    private static double Gelu(double x)
    {
        const int n = 2000;
        double h = x / n, sum = 0;
        for (int i = 0; i <= n; i++)
            sum += (i == 0 || i == n ? 1 : i % 2 == 1 ? 4 : 2) * Math.Exp(-0.5 * h * i * h * i);
        return x * (0.5 + sum * h / 3 / Math.Sqrt(2 * Math.PI));
    }

    /// <summary>One backbone on one channel's window.</summary>
    private static double[] Backbone(PatchTST<double> model, PatchTSTOptions<double> o, double[] series, int channel, int network)
    {
        var layers = model.Layers;
        int heads = o.IndividualHead ? Features : 1, first = network * (2 + 2 * 13 + 1 + heads);

        double mean = series.Average(), deviation = Math.Sqrt(series.Average(v => (v - mean) * (v - mean)) + Epsilon);
        double shift = o.SubtractLast ? series[^1] : mean;
        double gain = 1, offset = 0;
        if (o.UseAffineScaling)
        {
            gain = Values(model, "_scalingGain")[network * Features + channel];
            offset = Values(model, "_scalingOffset")[network * Features + channel];
        }

        var scaled = series.Select(v => (v - shift) / deviation * gain + offset).ToList();
        if (o.PadEnd) scaled.AddRange(Enumerable.Repeat(scaled[^1], Stride));
        int patches = (scaled.Count - Patch) / Stride + 1;
        Assert.Equal(o.CalculateNumPatches(), patches);

        double[] position = Values(model, "_positionEncoding");
        var tokens = Enumerable.Range(0, patches).Select(p => scaled.Skip(p * Stride).Take(Patch).ToArray()).ToArray();
        var x = Dense(tokens, layers[first])
            .Select((row, p) => row.Select((v, j) => v + position[(network * patches + p) * Width + j]).ToArray()).ToArray();

        const int size = Width / Heads;
        var previous = new double[Heads, patches, patches];
        for (int layer = 0; layer < 2; layer++)
        {
            int at = first + 2 + 13 * layer;
            if (o.UsePreNorm) x = Norm(x, o.UseBatchNorm);
            double[][] q = Dense(x, layers[at]), k = Dense(x, layers[at + 1]), v = Dense(x, layers[at + 2]);
            var attended = Enumerable.Range(0, patches).Select(_ => new double[Width]).ToArray();
            for (int h = 0; h < Heads; h++)
                for (int i = 0; i < patches; i++)
                {
                    var scores = new double[patches];
                    for (int j = 0; j < patches; j++)
                    {
                        for (int d = 0; d < size; d++) scores[j] += q[i][h * size + d] * k[j][h * size + d];
                        scores[j] = scores[j] / Math.Sqrt(size) + (o.UseResidualAttention ? previous[h, i, j] : 0);
                        previous[h, i, j] = scores[j];
                    }

                    double total = scores.Sum(Math.Exp);
                    for (int j = 0; j < patches; j++)
                        for (int d = 0; d < size; d++) attended[i][h * size + d] += Math.Exp(scores[j]) / total * v[j][h * size + d];
                }

            x = Add(x, Dense(attended, layers[at + 4]));
            x = Norm(x, o.UseBatchNorm);
            var wide = Dense(x, layers[at + 8]).Select(row => row.Select(Gelu).ToArray()).ToArray();
            x = Add(x, Dense(wide, layers[at + 10]));
            if (!o.UsePreNorm) x = Norm(x, o.UseBatchNorm);
        }

        var head = layers[first + 2 + 2 * 13 + 1 + (o.IndividualHead ? channel : 0)];
        return Dense(new[] { x.SelectMany(row => row).ToArray() }, head)[0]
            .Select(value => (value - offset) / (gain + Epsilon * Epsilon) * deviation + shift).ToArray();
    }

    [Theory]
    [InlineData("")]
    [InlineData("no padding")]
    [InlineData("layer norm")]
    [InlineData("plain attention")]
    [InlineData("pre-norm")]
    [InlineData("individual")]
    [InlineData("subtract last")]
    [InlineData("affine")]
    [InlineData("decomposition")]
    public void Forward_MatchesTheOfficialNetwork(string change)
    {
        var options = Options(change);
        var model = Model(options);
        if (options.UseAffineScaling)
        {
            Field("_scalingGain").SetValue(model, new Tensor<double>(new[] { 1.5, -0.7 }, new[] { 1, Features }));
            Field("_scalingOffset").SetValue(model, new Tensor<double>(new[] { 0.3, 0.2 }, new[] { 1, Features }));
        }

        // Two windows, so a mistake in how channels are folded into the batch shows.
        var input = new Tensor<double>(
            Enumerable.Range(0, 2 * Window * Features).Select(i => 5 + 2 * Math.Sin(1.3 * i) + 0.1 * i).ToArray(),
            new[] { 2, Window, Features });
        double[] raw = input.ToArray(), actual = model.Predict(input).ToArray();
        Assert.Equal(2 * Horizon * Features, actual.Length);

        for (int b = 0; b < 2; b++)
            for (int f = 0; f < Features; f++)
            {
                var series = Enumerable.Range(0, Window).Select(t => raw[(b * Window + t) * Features + f]).ToArray();
                double[] expected;
                if (options.UseDecomposition)
                {
                    var trend = Enumerable.Range(0, Window).Select(t => Enumerable.Range(t - 2, 5)
                        .Average(s => series[Math.Min(Math.Max(s, 0), Window - 1)])).ToArray();
                    var remainder = series.Zip(trend, (a, c) => a - c).ToArray();
                    expected = Backbone(model, options, remainder, f, 0)
                        .Zip(Backbone(model, options, trend, f, 1), (a, c) => a + c).ToArray();
                }
                else
                {
                    expected = Backbone(model, options, series, f, 0);
                }

                for (int h = 0; h < Horizon; h++)
                    Assert.Equal(expected[h], actual[(b * Horizon + h) * Features + f], 8);
            }
    }

    [Theory]
    [InlineData(ForecastDistribution.StudentT)]
    [InlineData(ForecastDistribution.Normal)]
    public void NegativeGain_KeepsQuantilesInOrder(ForecastDistribution distribution)
    {
        var options = Options("affine");
        options.DistributionOutput = distribution;
        var model = Model(options);
        Field("_scalingGain").SetValue(model, new Tensor<double>(new[] { -1.0, -2.0 }, new[] { 1, Features }));
        var input = new Tensor<double>(
            Enumerable.Range(0, Window * Features).Select(i => 5 + 2 * Math.Sin(1.3 * i)).ToArray(), new[] { 1, Window, Features });

        var q = model.Forecast(input, new[] { 0.1, 0.5, 0.9 }).ToArray();
        for (int i = 0; i < q.Length; i += 3)
            Assert.True(q[i] < q[i + 1] && q[i + 1] < q[i + 2]);
    }

    [Fact]
    public void Defaults_AreTheOfficialOnes()
    {
        var options = new PatchTSTOptions<double>();
        Assert.Empty(options.Validate());
        Assert.Equal(16, options.NumHeads);
        Assert.Equal((96 - 16) / 8 + 2, options.CalculateNumPatches());
    }

    [Fact]
    public void ConflictingOptions_AreRefused()
    {
        var changes = new List<Action<PatchTSTOptions<double>>>
        {
            o => { o.IndividualHead = true; o.ChannelIndependent = false; },
            o => { o.UseDecomposition = true; o.DecompositionKernelSize = 4; },
            o => { o.UseDecomposition = true; o.DistributionOutput = ForecastDistribution.Normal; },
        };
        foreach (var change in changes)
        {
            var options = Options();
            change(options);
            Assert.Single(options.Validate());
            Assert.Throws<ArgumentException>(() => Model(options));
        }
    }
}
