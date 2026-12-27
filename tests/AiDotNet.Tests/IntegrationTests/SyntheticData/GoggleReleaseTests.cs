using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet.Enums;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.SyntheticData;
using AiDotNet.Tensors.Engines.Optimization;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Training;
using Xunit;

namespace AiDotNet.Tests.IntegrationTests.SyntheticData;

/// <summary>GOGGLE against the authors' release (github.com/vanderschaarlab/GOGGLE, src/goggle).</summary>
[Collection("FusedOptimizerGlobalState")]
public class GoggleReleaseTests
{
    private static GOGGLEGenerator<double> Create(int width, GOGGLEOptions<double>? options = null)
        => new(new NeuralNetworkArchitecture<double>(InputType.OneDimensional, NeuralNetworkTaskType.Regression,
            inputSize: width, outputSize: width) { RandomSeed = 5 }, options ?? new GOGGLEOptions<double> { Seed = 5 });

    private static Tensor<double> Rows(int rows, int width)
    {
        var values = Enumerable.Range(0, rows * width).Select(i => Math.Sin(1.3 * i) + 0.2 * Math.Cos(0.7 * i)).ToArray();
        return new Tensor<double>(new[] { rows, width }, new Vector<double>(values));
    }

    private static GoggleGraphDecoderLayer<double> Decoder(GOGGLEGenerator<double> model)
        => model.Layers.OfType<GoggleGraphDecoderLayer<double>>().Single();

    [Fact]
    public void Networks_HaveTheReleasesSizes_BeforeTheFirstInput()
    {
        const int d = 5, h = 64;
        var model = Create(d);
        // Encoder, two heads of one latent value per column, the graph, the nodes' input layers (a column code's weights
        // count once per column, the row the code selects), GraphConv(64, 32) and GraphConv(32, 1).
        int expected = (d + 1) * h + 2 * (h + 1) * d + d * d + 3 * d * h + (h * 32 + 32) + (32 + 1);
        Assert.Equal(expected, model.GetParameters().Length);
        Assert.All(Decoder(model).Graph.ToVector().ToArray(), entry => Assert.Equal(0.0, entry));
    }

    [Theory]
    [InlineData(1, true)]
    [InlineData(2, false)]
    public void Decoder_IsDglsGraphConvolutionOverTheLearnedGraph(int latentPerColumn, bool threshold)
    {
        const int n = 4, h = 6, batch = 3;
        var decoder = new GoggleGraphDecoderLayer<double>(n, latentPerColumn, h, 2);
        var parameters = decoder.GetTrainableParameters().ToArray();
        // An uneven graph; sigmoid(-3) = 0.047 is below the threshold, sigmoid(-2) = 0.119 above it.
        double[] logits = [9, -3, 0.5, 1, -2, 9, -3, 2, 0.1, -3, 9, -3, 1.5, 0.7, -3, 9];
        var values = parameters.Select(parameter => ReferenceEquals(parameter, decoder.Graph)
            ? new Tensor<double>(new[] { n, n }, new Vector<double>(logits))
            : parameter).ToArray();
        decoder.SetTrainableParameters(values);
        var latent = Rows(batch, n * latentPerColumn);

        var (kept, factor) = decoder.Edges(threshold);
        var actual = decoder.Decode(latent, decoder.Adjacency(kept), factor).ToVector().ToArray();

        double Edge(int i, int j)
        {
            double weight = i == j ? 1.0 : 1.0 / (1.0 + Math.Exp(-logits[i * n + j]));
            return threshold && weight <= 0.1 ? 0.0 : weight;
        }
        double[] Of(int[] shape, int skip = 0) => values.Where(tensor => tensor.Shape.ToArray().SequenceEqual(shape)).ElementAt(skip).ToVector().ToArray();
        double[] w = Of([n, latentPerColumn, h]), codes = Of([n, h]), biases = Of([n, h], 1);
        double[] w1 = Of([h, 3]), b1 = Of([3]), w2 = Of([3, 1]), b2 = Of([1]);
        var input = latent.ToVector().ToArray();
        for (int b = 0; b < batch; b++)
        {
            var nodes = Enumerable.Range(0, n).Select(i => Enumerable.Range(0, h).Select(k => Math.Tanh(
                Enumerable.Range(0, latentPerColumn).Sum(l => input[(b * n + i) * latentPerColumn + l] * w[(i * latentPerColumn + l) * h + k])
                + codes[i * h + k] + biases[i * h + k])).ToArray()).ToArray();
            var hidden = Convolve(nodes, w1, b1, 3).Select(row => row.Select(Math.Tanh).ToArray()).ToArray();
            var output = Convolve(hidden, w2, b2, 1);
            for (int i = 0; i < n; i++) Assert.Equal(output[i][0], actual[b * n + i], 10);
        }

        double[][] Convolve(double[][] nodes, double[] weight, double[] bias, int size) => Enumerable.Range(0, n).Select(j =>
            Enumerable.Range(0, size).Select(k => bias[k] + Enumerable.Range(0, n).Where(i => Edge(i, j) > 0).Sum(i =>
                Edge(i, j) * nodes[i].Select((value, f) => value * weight[f * size + k]).Sum()
                / Math.Sqrt((double)Enumerable.Range(0, n).Count(t => Edge(i, t) > 0) * Enumerable.Range(0, n).Count(s => Edge(s, j) > 0)))).ToArray()).ToArray();
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void Steps_TrainTheAutoencoderAndTheGraphInTurns(bool compile)
    {
        WithCompilation(compile, () =>
        {
            var model = Create(4);
            var rows = Rows(8, 4);
            for (int step = 0; step < 4; step++)
            {
                var (graph, others) = Weights(model);
                model.Train(rows, rows);
                var (newGraph, newOthers) = Weights(model);
                bool graphMoved = !graph.SequenceEqual(newGraph), othersMoved = !others.SequenceEqual(newOthers);
                Assert.Equal(step % 2 == 1, graphMoved);
                Assert.Equal(step % 2 == 0, othersMoved);
                // Adam's first step has the length of the learning rate; the diagonal has no gradient.
                if (step == 1)
                    for (int i = 0; i < graph.Length; i++)
                        Assert.Equal(i % 5 == 0 ? 0.0 : 5e-3, Math.Abs(newGraph[i] - graph[i]), 5);
            }
        });
    }

    [Fact]
    public void CompiledTraining_FollowsTheEagerSteps()
    {
        double[] Train(bool compile)
        {
            var model = Create(4);
            WithCompilation(compile, () =>
            {
                for (int step = 0; step < 8; step++)
                {
                    var rows = Rows(8, 4);
                    model.Train(rows, rows);
                }
            });
            return model.GetParameters().ToArray();
        }

        var eager = Train(false);
        var compiled = Train(true);
        for (int i = 0; i < eager.Length; i++) Assert.InRange(Math.Abs(eager[i] - compiled[i]), 0.0, 1e-6);
    }

    [Fact(Timeout = 240000)]
    public async Task FittedModel_KeepsTheColumnsRelation_AndTheSavedModelAnswersAlike()
    {
        await Task.Yield();
        var random = new Random(3);
        var data = new Matrix<double>(300, 3);
        for (int i = 0; i < data.Rows; i++)
        {
            double x = random.NextDouble() * 10 - 5;
            data[i, 0] = x;
            data[i, 1] = 3 * x + random.NextDouble();
            data[i, 2] = x > 0 ? 2 : 0;
        }
        var columns = new List<ColumnMetadata>
        {
            new("x", ColumnDataType.Continuous, columnIndex: 0),
            new("y", ColumnDataType.Continuous, columnIndex: 1),
            new("sign", ColumnDataType.Categorical, ["low", "unused", "high"], columnIndex: 2),
        };
        var model = Create(3);
        model.Fit(data, columns, epochs: 60);

        var made = model.Generate(500);
        double[] a = made.GetColumn(0).ToArray(), b = made.GetColumn(1).ToArray(), c = made.GetColumn(2).ToArray();
        Assert.All(c, value => Assert.True(value is 0.0 or 2.0, $"category {value} is not in the data"));
        Assert.True(Correlation(a, b) > 0.8, $"correlation of x and 3x: {Correlation(a, b)}");
        Assert.True(Correlation(a, c) > 0.4, $"correlation of x and its sign: {Correlation(a, c)}");

        var probe = Rows(4, 3);
        var expected = model.Predict(probe).ToVector().ToArray();
        var loaded = Create(3);
        using (AiDotNet.Helpers.ModelPersistenceGuard.InternalOperation())
        {
            loaded.Deserialize(model.Serialize());
        }
        Assert.Equal(expected, loaded.Predict(probe).ToVector().ToArray());
        Assert.True(loaded.IsFitted);
        Assert.All(loaded.Generate(50).GetColumn(2).ToArray(), value => Assert.True(value is 0.0 or 2.0));
    }

    /// <summary>With one batch an epoch, the turns go on from epoch to epoch, or the graph would never be trained.</summary>
    [Theory]
    [InlineData(20)]
    [InlineData(40)] // a fifth is held out: exactly one full batch of the default size
    public void Fit_TrainsTheGraph_WithOneBatchAnEpoch(int rows)
    {
        var (data, columns) = Small(rows);
        var model = Create(2);
        model.Fit(data, columns, epochs: 6);
        Assert.Contains(Decoder(model).Graph.ToVector().ToArray(), entry => entry != 0.0);
    }

    /// <summary>A cancelled fit leaves half-trained weights; the next one must not go on from them.</summary>
    [Fact]
    public void FitAfterACancelledOne_StartsOver()
    {
        var (data, columns) = Small(20);
        var model = Create(2);
        using var stop = new System.Threading.CancellationTokenSource();
        using (AiDotNet.Helpers.BuildCancellation.Enter(stop.Token))
            Assert.ThrowsAny<OperationCanceledException>(() => model.FitWithProgress(() => model.Fit(data, columns, epochs: 4), (_, _) =>
            {
                stop.Cancel();
                return true;
            }));
        Assert.False(model.IsFitted);
        var halfTrained = model.Layers[0];

        model.Fit(data, columns, epochs: 2);
        Assert.True(model.IsFitted);
        Assert.NotSame(halfTrained, model.Layers[0]);
    }

    [Theory]
    [InlineData(0)]
    [InlineData(2)]
    public void RefusedTable_LeavesTheFittedModelAsItWas(int modes)
    {
        var (data, columns) = Small(20);
        GOGGLEGenerator<double> Fitted()
        {
            var model = Create(2, new GOGGLEOptions<double> { Seed = 5, VGMModes = modes });
            model.Fit(data, columns, epochs: 2);
            return model;
        }

        var untouched = Fitted();
        var refused = Fitted();
        Assert.ThrowsAny<Exception>(() => refused.Fit(data, [.. columns, new("not in the data", ColumnDataType.Continuous, columnIndex: 2)], epochs: 2));
        Assert.True(refused.IsFitted);
        var expected = untouched.Generate(8);
        var actual = refused.Generate(8);
        Assert.Equal((8, 2), (actual.Rows, actual.Columns));
        // Looking for a column's modes draws random numbers, so what is generated next is then another sample.
        if (modes > 0) return;
        for (int c = 0; c < 2; c++) Assert.Equal(expected.GetColumn(c).ToArray(), actual.GetColumn(c).ToArray());
    }

    [Fact]
    public void Generation_MakesItsRowsInBlocks()
    {
        const int rows = SyntheticTensorOps<double>.GenerationBlockRows + 5;
        var asked = new List<int>();
        int made = 0;
        var result = SyntheticTensorOps<double>.GenerateInBlocks(rows, count =>
        {
            asked.Add(count);
            var block = new Matrix<double>(count, 1);
            for (int r = 0; r < count; r++) block[r, 0] = made++;
            return block;
        });
        Assert.Equal(new[] { SyntheticTensorOps<double>.GenerationBlockRows, 5 }, asked);
        Assert.Equal(Enumerable.Range(0, rows).Select(r => (double)r), result.GetColumn(0).ToArray());

        var (data, columns) = Small(20);
        var model = Create(2);
        model.Fit(data, columns, epochs: 1);
        var column = model.Generate(rows).GetColumn(0).ToArray();
        Assert.Equal(rows, column.Length);
        Assert.True(column.Skip(rows - 5).Distinct().Count() == 5, "the last block has rows of its own");
    }

    private static (Matrix<double> Data, List<ColumnMetadata> Columns) Small(int rows)
    {
        var data = new Matrix<double>(rows, 2);
        for (int i = 0; i < rows; i++) (data[i, 0], data[i, 1]) = (Math.Sin(i), 2 * Math.Sin(i) + 0.1 * Math.Cos(3 * i));
        return (data, [new("x", ColumnDataType.Continuous, columnIndex: 0), new("y", ColumnDataType.Continuous, columnIndex: 1)]);
    }

    [Fact]
    public void WeightsGivenBeforeTheFirstInput_AreKept()
    {
        var source = Create(4);
        var target = Create(4, new GOGGLEOptions<double> { Seed = 77 });
        target.SetParameters(source.GetParameters());
        var rows = Rows(2, 4);
        Assert.Equal(source.Predict(rows).ToVector().ToArray(), target.Predict(rows).ToVector().ToArray());
    }

    [Fact]
    public void Scaler_ScalesEveryColumn_AndSnapsBackToFittedValues()
    {
        var data = new Matrix<double>(4, 3);
        double[,] cells = { { 1, 3, 0 }, { 2, 5, 4 }, { 3, 9, 4 }, { 6, 7, 1 } };
        for (int r = 0; r < 4; r++)
            for (int c = 0; c < 3; c++) data[r, c] = cells[r, c];
        var scaler = new StandardTableScaler<double>();
        scaler.Fit(data, new List<ColumnMetadata>
        {
            new("a", ColumnDataType.Continuous), new("b", ColumnDataType.Discrete), new("c", ColumnDataType.Categorical, ["0", "1", "2", "3", "4"]),
        });

        var scaled = scaler.Transform(data);
        for (int c = 0; c < 3; c++)
        {
            var column = scaled.GetColumn(c).ToArray();
            Assert.Equal(0.0, column.Average(), 12);
            Assert.Equal(1.0, column.Average(value => value * value), 12);
        }
        var back = scaler.InverseTransform(scaled);
        for (int r = 0; r < 4; r++)
            for (int c = 0; c < 3; c++) Assert.Equal(cells[r, c], back[r, c], 12);

        var far = new Matrix<double>(1, 3);
        far[0, 0] = 10; far[0, 1] = 10; far[0, 2] = 0.1;
        var snapped = scaler.InverseTransform(far);
        Assert.Equal(9.0, snapped[0, 1]);
        Assert.Contains(snapped[0, 2], new[] { 0.0, 1.0, 4.0 });
    }

    [Theory]
    [InlineData(double.NaN)]
    [InlineData(double.PositiveInfinity)]
    public void Scaler_NamesTheColumnItCannotScale(double value)
    {
        var (data, columns) = Small(4);
        data[2, 1] = value;
        var scaler = new StandardTableScaler<double>();
        Assert.Contains("Column 1", Assert.Throws<ArgumentException>(() => scaler.Fit(data, columns)).Message);
    }

    [Fact]
    public void Scaler_RefusesDamagedStatistics_AndKeepsItsOwn()
    {
        var (data, columns) = Small(4);
        var scaler = new StandardTableScaler<double>();
        scaler.Fit(data, columns);
        byte[] saved = scaler.Serialize();
        var expected = scaler.Transform(data).GetColumn(1).ToArray();

        // The number of columns, then a column's type, mean, deviation and number of allowed values.
        byte[] With(int offset, byte[] bytes)
        {
            var damaged = (byte[])saved.Clone();
            bytes.CopyTo(damaged, offset);
            return damaged;
        }
        foreach (var damaged in new[]
        {
            With(0, BitConverter.GetBytes(int.MaxValue)), With(0, BitConverter.GetBytes(-1)), With(4, BitConverter.GetBytes(9)),
            With(8, BitConverter.GetBytes(double.NaN)), With(16, BitConverter.GetBytes(0.0)), With(24, BitConverter.GetBytes(int.MaxValue)),
        })
        {
            Assert.Throws<System.IO.InvalidDataException>(() => scaler.Deserialize(damaged));
            Assert.Equal(expected, scaler.Transform(data).GetColumn(1).ToArray());
        }
        scaler.Deserialize(saved);
        Assert.Equal(expected, scaler.Transform(data).GetColumn(1).ToArray());
    }

    private static (double[] Graph, double[] Others) Weights(GOGGLEGenerator<double> model)
    {
        var graph = Decoder(model).Graph;
        return (graph.ToVector().ToArray(),
            model.CollectTrainableParameters().Where(tensor => !ReferenceEquals(tensor, graph))
                .SelectMany(tensor => tensor.ToVector().ToArray()).ToArray());
    }

    private static double Correlation(double[] a, double[] b)
    {
        double ma = a.Average(), mb = b.Average();
        double Covariance(double[] p, double mp, double[] q, double mq) => p.Zip(q, (u, v) => (u - mp) * (v - mq)).Sum();
        return Covariance(a, ma, b, mb) / Math.Sqrt(Covariance(a, ma, a, ma) * Covariance(b, mb, b, mb));
    }

    private static void WithCompilation(bool compile, Action train)
    {
        var original = TensorCodecOptions.Current;
        try
        {
            TensorCodecOptions.SetCurrent(new TensorCodecOptions { EnableCompilation = compile });
            CompiledTapeTrainingStep<double>.Invalidate();
            train();
        }
        finally
        {
            TensorCodecOptions.SetCurrent(original);
            CompiledTapeTrainingStep<double>.Invalidate();
        }
    }
}
