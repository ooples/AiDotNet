using System;
using System.Collections.Generic;
using System.Linq;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.NeuralNetworks.Tabular;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.NeuralNetworks;

/// <summary>SAINT against the authors' code (github.com/somepago/saint), written out here in plain loops.</summary>
public class SaintReleaseTests
{
    private static SAINTNetwork<double> Network(SAINTOptions<double> options, int columns = 3, int outputs = 2)
        => new(new NeuralNetworkArchitecture<double>(InputType.OneDimensional, NeuralNetworkTaskType.Regression,
            inputSize: columns, outputSize: outputs) { RandomSeed = 5 }, options);

    private static SAINTOptions<double> Small() => new()
    {
        Seed = 5, EmbeddingDimension = 4, HiddenDimension = 6, NumHeads = 2, MLPHiddenDimensions = [5], CategoricalCardinalities = [3],
    };

    // Two numbers and a category in each row.
    private static double[][] Rows() => [[0.4, -1.2, 2], [1.1, 0.3, 0], [-0.7, 0.9, 1], [0.2, 0.2, 2]];

    private static Tensor<double> Table(double[][] rows)
        => new([rows.Length, rows[0].Length], new Vector<double>(rows.SelectMany(row => row).ToArray()));

    /// <summary>Reads a layer's weights tensor by tensor.</summary>
    private sealed class Weights(ILayer<double> layer)
    {
        private readonly double[] _values = layer.GetParameters().ToArray();
        private int _next;

        public double[][] Matrix(int rows, int columns)
            => Enumerable.Range(0, rows).Select(_ => Vector(columns)).ToArray();

        public double[] Vector(int count) => _values.AsSpan((_next += count) - count, count).ToArray();

        public void AllRead() => Assert.Equal(_values.Length, _next);
    }

    private static double[] Linear(double[] x, double[][] weights, double[]? bias)
        => Enumerable.Range(0, weights[0].Length).Select(o => x.Select((v, i) => v * weights[i][o]).Sum() + (bias?[o] ?? 0)).ToArray();

    private static double[] Add(double[] a, double[] b) => a.Zip(b, (x, y) => x + y).ToArray();

    private static double[] Norm(double[] x, double[] scale, double[] shift)
    {
        double mean = x.Average(), deviation = Math.Sqrt(x.Average(v => (v - mean) * (v - mean)) + 1e-5);
        return x.Select((v, i) => (v - mean) / deviation * scale[i] + shift[i]).ToArray();
    }

    private static double Gelu(double x)
    {
        // The exact GELU: x times the normal distribution function, by Simpson's rule.
        const int steps = 2000;
        double h = x / steps, sum = 1 + Math.Exp(-x * x / 2);
        for (int i = 1; i < steps; i++) sum += (i % 2 == 1 ? 4 : 2) * Math.Exp(-(i * h) * (i * h) / 2);
        return x * (0.5 + sum * h / 3 / Math.Sqrt(2 * Math.PI));
    }

    /// <summary>One block on a sequence of vectors: attention between them, then the gated feed-forward network.</summary>
    private static double[][] Block(double[][] x, ILayer<double> layer, int heads, int headDimension, bool normalizeFirst)
    {
        int width = x[0].Length, inner = heads * headDimension;
        var read = new Weights(layer);
        var attentionNorm = (read.Vector(width), read.Vector(width));
        double[][] query = read.Matrix(width, inner), key = read.Matrix(width, inner), value = read.Matrix(width, inner);
        var outWeights = read.Matrix(inner, width);
        var outBias = read.Vector(width);
        var forwardNorm = (read.Vector(width), read.Vector(width));
        var inWeights = read.Matrix(width, 8 * width);
        var inBias = read.Vector(8 * width);
        var lastWeights = read.Matrix(4 * width, width);
        var lastBias = read.Vector(width);
        read.AllRead();

        x = Part(x, attentionNorm, Attend);
        return Part(x, forwardNorm, rows => rows.Select(row =>
        {
            var wide = Linear(row, inWeights, inBias);
            return Linear(Enumerable.Range(0, 4 * width).Select(i => wide[i] * Gelu(wide[4 * width + i])).ToArray(), lastWeights, lastBias);
        }).ToArray());

        double[][] Part(double[][] rows, (double[] Scale, double[] Shift) norm, Func<double[][], double[][]> part)
        {
            if (!normalizeFirst) return part(rows).Zip(rows, (made, row) => Add(Norm(made, norm.Scale, norm.Shift), row)).ToArray();
            var normalized = rows.Select(row => Norm(row, norm.Scale, norm.Shift)).ToArray();
            return part(normalized).Zip(normalized, Add).ToArray();
        }

        double[][] Attend(double[][] rows)
        {
            double[][] q = rows.Select(r => Linear(r, query, null)).ToArray(), k = rows.Select(r => Linear(r, key, null)).ToArray(),
                v = rows.Select(r => Linear(r, value, null)).ToArray();
            return Enumerable.Range(0, rows.Length).Select(i =>
            {
                var mixed = new double[inner];
                for (int h = 0; h < heads; h++)
                {
                    var part = Enumerable.Range(h * headDimension, headDimension).ToArray();
                    var scores = k.Select(other => Math.Exp(part.Sum(d => q[i][d] * other[d]) / Math.Sqrt(headDimension))).ToArray();
                    foreach (int d in part) mixed[d] = scores.Select((s, j) => s / scores.Sum() * v[j][d]).Sum();
                }
                return Linear(mixed, outWeights, outBias);
            }).ToArray();
        }
    }

    private static double[] Reference(SAINTNetwork<double> network, double[][] rows, bool intersample, bool normalizeFirst)
    {
        const int width = 4, hidden = 6, numbers = 2;
        var read = new Weights(network.Layers[0]);
        var classToken = read.Vector(width);
        var categories = read.Matrix(3, width);
        var missing = read.Matrix(3, width);
        double[][] inWeights = read.Matrix(numbers, hidden), inBias = read.Matrix(numbers, hidden);
        var outWeights = Enumerable.Range(0, numbers).Select(_ => read.Matrix(hidden, width)).ToArray();
        var outBias = read.Matrix(numbers, width);
        read.AllRead();
        // [CLS], the category, the numbers.
        var tokens = rows.Select(row => new[]
        {
            classToken,
            double.IsNaN(row[2]) ? missing[0] : categories[(int)row[2]],
            Number(row[0], 0),
            Number(row[1], 1),
        }).ToArray();

        double[] Number(double x, int c) => double.IsNaN(x)
            ? missing[1 + c]
            : Linear(Enumerable.Range(0, hidden).Select(h => Math.Max(0, x * inWeights[c][h] + inBias[c][h])).ToArray(), outWeights[c], outBias[c]);

        int next = 1;
        tokens = tokens.Select(row => Block(row, network.Layers[1], 2, 16, normalizeFirst)).ToArray();
        next++;
        if (intersample)
        {
            tokens = Block(tokens.Select(row => row.SelectMany(token => token).ToArray()).ToArray(), network.Layers[next++], 2, 64, normalizeFirst)
                .Select(row => Enumerable.Range(0, 4).Select(t => row.Skip(t * width).Take(width).ToArray()).ToArray()).ToArray();
        }

        var head = network.Layers.OfType<DenseLayer<double>>().Select(layer => new Weights(layer)).ToArray();
        var first = (head[0].Matrix(width, 5), head[0].Vector(5));
        var last = (head[1].Matrix(5, 2), head[1].Vector(2));
        return tokens.SelectMany(row => Linear(
            Linear(row[0], first.Item1, first.Item2).Select(v => Math.Max(0, v)).ToArray(), last.Item1, last.Item2)).ToArray();
    }

    private static void AssertClose(double[] expected, double[] actual, double tolerance = 1e-9)
    {
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++) Assert.InRange(Math.Abs(expected[i] - actual[i]), 0, tolerance);
    }

    [Theory]
    [InlineData(true, true)]
    [InlineData(true, false)]
    [InlineData(false, true)]
    public void Prediction_IsTheReleases(bool intersample, bool normalizeFirst)
    {
        var options = Small();
        options.UseIntersampleAttention = intersample;
        options.UsePreNorm = normalizeFirst;
        options.NumLayers = 1;
        using var network = Network(options);
        var rows = Rows();
        AssertClose(Reference(network, rows, intersample, normalizeFirst), network.Predict(Table(rows)).ToArray());
    }

    [Fact]
    public void MissingValues_GetTheirColumnsToken()
    {
        using var network = Network(Small());
        // The full table first, so a compiled prediction has to notice what is missing in the next one.
        network.Predict(Table(Rows()));
        var rows = Rows();
        rows[1][0] = double.NaN;
        rows[2][2] = double.NaN;
        AssertClose(Reference(network, rows, true, true), network.Predict(Table(rows)).ToArray());
    }

    [Fact]
    public void Defaults_AreTheReleases()
    {
        var saint = new SAINTOptions<double>();
        Assert.Equal((32, 1, 4, 0.8, 256), (saint.EmbeddingDimension, saint.NumLayers, saint.NumHeads, saint.DropoutRate, saint.BatchSize));
        var columnsOnly = new SAINTOptions<double> { UseIntersampleAttention = false };
        Assert.Equal((6, 8, 0.1), (columnsOnly.NumLayers, columnsOnly.NumHeads, columnsOnly.DropoutRate));

        using var network = Network(new SAINTOptions<double> { Seed = 5 }, columns: 3, outputs: 1);
        const int row = 4 * 32;
        // Embedding, attention between columns, attention between rows, [CLS], head.
        long[] expected =
        [
            32 + 3 * 32 + 3 * (200 + 100 * 32 + 32),
            2 * 64 + 3 * 32 * 64 + 65 * 32 + 33 * 256 + 129 * 32,
            2 * 2 * row + 3 * row * 256 + 257 * row + (row + 1) * 8 * row + (4 * row + 1) * row,
            0, 33 * 1000, 1001,
        ];
        Assert.Equal(expected, network.Layers.Select(layer => (long)layer.GetParameters().Length));
    }

    [Fact]
    public void AnotherWidth_IsRefused_AndTheWeightsStay()
    {
        using var network = Network(Small());
        var weights = network.GetParameters().ToArray();
        Assert.Throws<ArgumentException>(() => network.Predict(new Tensor<double>([2, 5])));
        Assert.Equal(weights, network.GetParameters().ToArray());
    }

    /// <summary>
    /// The published settings, dropout of 0.8 included, fit one row: in PyTorch the same network goes from errors of about
    /// 0.02 to 2 to below 0.01 in 100 steps, whatever the seed.
    /// </summary>
    [Theory(Timeout = 120000)]
    [InlineData(1)]
    [InlineData(2)]
    [InlineData(3)]
    public async System.Threading.Tasks.Task Defaults_FitOneRow(int seed)
    {
        await System.Threading.Tasks.Task.Yield();
        using var network = Network(new SAINTOptions<double> { Seed = seed }, columns: 10, outputs: 1);
        var random = new Random(seed);
        var row = Table([Enumerable.Range(0, 10).Select(_ => random.NextDouble()).ToArray()]);
        var target = Table([[random.NextDouble()]]);
        for (int i = 0; i < 100; i++) network.Train(row, target);
        Assert.InRange(Math.Abs(network.Predict(row).ToArray()[0] - target.ToArray()[0]), 0, 0.1);
    }

    [Fact]
    public void LongTable_IsPredictedInBatches()
    {
        var options = Small();
        options.BatchSize = 2;
        using var network = Network(options);
        var rows = Rows();
        var expected = network.Predict(Table(rows.Take(2).ToArray())).ToArray().Concat(network.Predict(Table(rows.Skip(2).ToArray())).ToArray());
        AssertClose(expected.ToArray(), network.Predict(Table(rows)).ToArray(), 1e-12);
    }

    /// <summary>The blocks of a long table stay connected to it, so every row has the gradient it has alone in its block.</summary>
    [Fact]
    public void LongTable_HasTheGradientsOfItsBlocks()
    {
        var options = Small();
        options.BatchSize = 2;
        using var network = Network(options);
        double[] Gradient(double[][] rows)
        {
            var table = Table(rows);
            using var tape = new AiDotNet.Tensors.Engines.Autodiff.GradientTape<double>();
            var engine = AiDotNet.Tensors.Engines.AiDotNetEngine.Current;
            var loss = engine.ReduceSum(engine.TensorSquare(network.PredictWithGradients(table)), null);
            return tape.ComputeGradients(loss, new[] { table })[table].ToArray();
        }

        var rows = Rows();
        var expected = Gradient(rows.Take(2).ToArray()).Concat(Gradient(rows.Skip(2).ToArray())).ToArray();
        Assert.All(Enumerable.Range(0, rows.Length), row => Assert.NotEqual(0.0, expected[3 * row]));
        AssertClose(expected, Gradient(rows), 1e-12);
    }

    [Theory]
    [InlineData(0)]
    [InlineData(-1)]
    public void BatchSizeWithoutRows_IsRefused(int batchSize)
        => Assert.Throws<ArgumentOutOfRangeException>(() =>
            AiDotNet.NeuralNetworks.Tabular.SaintArchitecture.InBlocks(Table(Rows()), batchSize, rows => rows));

    [Fact]
    public void Regressor_IsTheNetwork_AndLearns()
    {
        var options = Small();
        options.DropoutRate = 0.1;
        using var network = Network(options);
        var regressor = new SAINTRegression<double>(2, 2, options);
        Assert.Equal(network.ParameterCount, regressor.ParameterCount);
        regressor.SetParameters(network.GetParameters());

        var rows = Rows();
        var numbers = Table(rows.Select(row => row.Take(2).ToArray()).ToArray());
        var codes = new Matrix<int>(rows.Length, 1);
        for (int i = 0; i < rows.Length; i++) codes[i, 0] = (int)rows[i][2];
        AssertClose(network.Predict(Table(rows)).ToArray(), regressor.Predict(numbers, codes).ToArray());

        var targets = Table([[1, 0], [0, 1], [1, 1], [0, 0]]);
        double before = regressor.ComputeMSELoss(regressor.Predict(numbers, codes), targets);
        for (int i = 0; i < 100; i++) regressor.TrainStep(numbers, targets, 0.01, codes);
        Assert.True(regressor.ComputeMSELoss(regressor.Predict(numbers, codes), targets) < 0.5 * before);
    }
}
