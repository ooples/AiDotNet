using System;
using System.Collections.Generic;
using System.Linq;
using AiDotNet.Enums;
using AiDotNet.Finance.Forecasting.Transformers;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Finance;

/// <summary>
/// TFT's network against the official code (google-research/tft, <c>_build_base_graph</c>), written out here in plain loops
/// over the model's own weights, and the options that widen or simplify it.
/// </summary>
public class TftNetworkTests
{
    private const int Window = 5, Horizon = 3, Size = 4, Heads = 2, Targets = 2;
    private static readonly double[] Levels = { 0.1, 0.5, 0.9 };

    private static TemporalFusionTransformerOptions<double> Options(int known = 1, int constant = 2, bool selection = true, double dropout = 0) => new()
    {
        LookbackWindow = Window, ForecastHorizon = Horizon, HiddenSize = Size, NumAttentionHeads = Heads, NumLayers = 2,
        DropoutRate = dropout, QuantileLevels = Levels, UseVariableSelection = selection, StaticCovariateSize = constant,
        NumKnownFutureFeatures = known, Seed = 5,
    };

    private static NeuralNetworkArchitecture<double> Architecture(int columns, List<ILayer<double>>? layers = null) => new(
        InputType.OneDimensional, NeuralNetworkTaskType.Regression, inputSize: columns, outputSize: 0, layers: layers);

    private static TFT<double> Model(TemporalFusionTransformerOptions<double> options)
        => new(Architecture(Targets + options.NumKnownFutureFeatures + options.StaticCovariateSize), options);

    private static Tensor<double> Input(int rows, int columns, int seed = 1, int batch = 1)
    {
        var random = new Random(seed);
        return new Tensor<double>(
            Enumerable.Range(0, batch * rows * columns).Select(_ => 2 * random.NextDouble() - 0.5).ToArray(), new[] { batch, rows, columns });
    }

    /// <summary>The official network for one window, reading the model's layers in the order in which it lists them.</summary>
    private sealed class Reference
    {
        private readonly IReadOnlyList<ILayer<double>> _layers;
        private int _next;

        public Reference(IReadOnlyList<ILayer<double>> layers) => _layers = layers;

        private static double Sigmoid(double x) => 1 / (1 + Math.Exp(-x));

        private static double[] Add(double[] a, double[] b) => a.Zip(b, (x, y) => x + y).ToArray();

        private static double[] Softmax(IEnumerable<double> values)
        {
            var powers = values.Select(Math.Exp).ToArray();
            return powers.Select(p => p / powers.Sum()).ToArray();
        }

        private double[][] Dense(double[][] rows, bool bias = true)
        {
            var layer = Assert.IsType<DenseLayer<double>>(_layers[_next++]);
            var weights = layer.GetWeights().ToArray();
            int inputs = rows[0].Length, outputs = weights.Length / inputs;
            Assert.Equal(bias, layer.UseBias);
            var offsets = bias ? layer.GetBiases().ToArray() : new double[outputs];
            return rows.Select(x => Enumerable.Range(0, outputs)
                .Select(o => offsets[o] + Enumerable.Range(0, inputs).Sum(i => x[i] * weights[i * outputs + o])).ToArray()).ToArray();
        }

        private void Dropout() => Assert.IsType<DropoutLayer<double>>(_layers[_next++]);

        private double[][] Gate(double[][] rows, double[][] skip, bool dropout = true)
        {
            if (dropout) Dropout();
            double[][] value = Dense(rows), gate = Dense(rows);
            var norm = Assert.IsType<LayerNormalizationLayer<double>>(_layers[_next++]);
            double[] gamma = norm.GetGamma().ToArray(), beta = norm.GetBeta().ToArray();
            return rows.Select((_, t) =>
            {
                var sum = Add(skip[t], value[t].Zip(gate[t], (v, g) => v * Sigmoid(g)).ToArray());
                double mean = sum.Average(), scale = Math.Sqrt(sum.Average(v => (v - mean) * (v - mean)) + 1e-3);
                return sum.Select((v, i) => gamma[i] * (v - mean) / scale + beta[i]).ToArray();
            }).ToArray();
        }

        private double[][] Residual(double[][] rows, double[]? context = null, bool project = false)
        {
            var skip = project ? Dense(rows) : rows;
            var inner = Dense(rows);
            if (context is not null)
            {
                var shift = Dense(new[] { context }, bias: false)[0];
                inner = inner.Select(x => Add(x, shift)).ToArray();
            }

            return Gate(Dense(inner.Select(x => x.Select(v => v > 0 ? v : Math.Exp(v) - 1).ToArray()).ToArray()), skip);
        }

        private double[][] Select(double[][][] variables, double[]? context)
        {
            // The official weight of a single variable is a softmax over one value, always 1; the model has no network for it.
            if (variables.Length == 1) return Residual(variables[0]);
            int steps = variables[0].Length;
            var all = Enumerable.Range(0, steps).Select(t => variables.SelectMany(v => v[t]).ToArray()).ToArray();
            var weights = Residual(all, context, project: true).Select(Softmax).ToArray();
            var selected = Enumerable.Range(0, steps).Select(_ => new double[Size]).ToArray();
            for (int v = 0; v < variables.Length; v++)
            {
                var transformed = Residual(variables[v]);
                for (int t = 0; t < steps; t++)
                    for (int i = 0; i < Size; i++)
                        selected[t][i] += weights[t][v] * transformed[t][i];
            }

            return selected;
        }

        private double[][] Lstm(double[][] rows, ref double[] h, ref double[] c)
        {
            var fromInput = Dense(rows);
            int recurrent = _next;
            var outputs = new double[rows.Length][];
            for (int t = 0; t < rows.Length; t++)
            {
                _next = recurrent;
                var gates = Add(fromInput[t], Dense(new[] { h }, bias: false)[0]);
                var old = c;
                c = Enumerable.Range(0, Size).Select(i =>
                    Sigmoid(gates[Size + i] + 1) * old[i] + Sigmoid(gates[i]) * Math.Tanh(gates[2 * Size + i])).ToArray();
                h = c.Select((v, i) => Sigmoid(gates[3 * Size + i]) * Math.Tanh(v)).ToArray();
                outputs[t] = h;
            }

            return outputs;
        }

        private double[][] Attend(double[][] rows)
        {
            const int width = Size / Heads;
            double[][] query = Dense(rows, bias: false), key = Dense(rows, bias: false), value = Dense(rows, bias: false);
            Dropout();
            var averaged = rows.Select((_, t) =>
            {
                var sum = new double[width];
                for (int head = 0; head < Heads; head++)
                {
                    var weights = Softmax(Enumerable.Range(0, t + 1).Select(s => Enumerable.Range(0, width)
                        .Sum(i => query[t][head * width + i] * key[s][head * width + i]) / Math.Sqrt(width)));
                    for (int s = 0; s <= t; s++)
                        for (int i = 0; i < width; i++)
                            sum[i] += weights[s] * value[s][i] / Heads;
                }

                return sum;
            }).ToArray();
            var output = Dense(averaged, bias: false);
            Dropout();
            return output;
        }

        /// <summary>The columns are targets (window rows only), then one known feature, then the static ones.</summary>
        public double[][] Run(double[][] targets, double[][] known, double[] constant)
        {
            var statics = constant.Select(v => Dense(new[] { new[] { v } })).ToArray();
            var encoded = Select(statics, null);
            var selection = Residual(encoded)[0];
            var enrichment = Residual(encoded)[0];
            double[] h = Residual(encoded)[0], c = Residual(encoded)[0];

            var knownEmbedded = Dense(known);
            var past = new List<double[][]> { knownEmbedded.Take(Window).ToArray() };
            for (int i = 0; i < Targets; i++) past.Add(Dense(targets.Select(row => new[] { row[i] }).ToArray()));
            var pastFeatures = Select(past.ToArray(), selection);
            var futureFeatures = Select(new[] { knownEmbedded.Skip(Window).ToArray() }, selection);

            var encoder = Lstm(pastFeatures, ref h, ref c);
            var decoder = Lstm(futureFeatures, ref h, ref c);
            var temporal = Gate(encoder.Concat(decoder).ToArray(), pastFeatures.Concat(futureFeatures).ToArray());

            var current = Residual(temporal, enrichment);
            for (int layer = 0; layer < 2; layer++) current = Residual(Gate(Attend(current), current));
            var output = Dense(Gate(current, temporal, dropout: false).Skip(Window).ToArray());
            Assert.Equal(_layers.Count, _next);
            return output;
        }
    }

    [Fact]
    public void Forecast_MatchesTheOfficialNetwork()
    {
        var model = Model(Options());
        const int rows = Window + Horizon, columns = Targets + 1 + 2;
        var x = Input(rows, columns);
        var values = x.ToArray();

        // RevIN: each target is standardized over the window, and the forecast is brought back.
        var mean = new double[Targets];
        var scale = new double[Targets];
        for (int f = 0; f < Targets; f++)
        {
            var series = Enumerable.Range(0, Window).Select(t => values[t * columns + f]).ToArray();
            mean[f] = series.Average();
            scale[f] = Math.Sqrt(series.Average(v => (v - mean[f]) * (v - mean[f])) + 1e-5);
        }

        var targets = Enumerable.Range(0, Window)
            .Select(t => Enumerable.Range(0, Targets).Select(f => (values[t * columns + f] - mean[f]) / scale[f]).ToArray()).ToArray();
        var known = Enumerable.Range(0, rows).Select(t => new[] { values[t * columns + Targets] }).ToArray();
        var expected = new Reference(model.Layers).Run(targets, known, new[] { values[Targets + 1], values[Targets + 2] });

        var actual = model.Forecast(x, Levels).ToArray();

        Assert.Equal(Horizon * Targets * Levels.Length, actual.Length);
        for (int step = 0; step < Horizon; step++)
            for (int f = 0; f < Targets; f++)
                for (int q = 0; q < Levels.Length; q++)
                {
                    int column = f * Levels.Length + q;
                    Assert.Equal(expected[step][column] * scale[f] + mean[f], actual[step * Targets * Levels.Length + column], 9);
                }
    }

    [Theory]
    [InlineData(0, 0, true)]
    [InlineData(0, 0, false)]
    [InlineData(1, 0, true)]
    [InlineData(0, 2, false)]
    [InlineData(1, 2, false)]
    public void EveryCombination_TrainsAndForecasts(int known, int constant, bool selection)
    {
        var model = Model(Options(known, constant, selection, dropout: 0.1));
        var x = Input(known > 0 ? Window + Horizon : Window, Targets + known + constant, batch: 3);
        var before = model.GetParameters().ToArray();

        model.Train(x, Input(Horizon, Targets, seed: 2, batch: 3));

        Assert.Equal(new[] { 3, Horizon, Targets }, model.Predict(x).Shape.ToArray());
        Assert.Equal(model.Predict(x).ToArray(), model.Predict(x).ToArray());

        // Every layer takes part: no parameter tensor may stay as it was.
        var after = model.GetParameters().ToArray();
        int offset = 0;
        foreach (var layer in model.Layers)
        {
            int count = layer.GetParameters().Length;
            if (count > 0)
                Assert.True(
                    Enumerable.Range(offset, count).Any(i => before[i] != after[i]), $"A {layer.GetType().Name} at {offset} was not trained.");
            offset += count;
        }
    }

    [Fact]
    public void StaticCovariates_ChangeTheForecast()
    {
        var model = Model(Options(known: 0, constant: 1));
        var x = Input(Window, Targets + 1);
        var other = x.ToArray();
        for (int t = 0; t < Window; t++) other[t * (Targets + 1) + Targets] += 1;

        var changed = model.Predict(new Tensor<double>(other, new[] { 1, Window, Targets + 1 })).ToArray();

        Assert.Contains(model.Predict(x).ToArray().Zip(changed, (a, b) => Math.Abs(a - b)), d => d > 1e-6);
    }

    [Fact]
    public void LongForecast_ReadsTheCovariatesOfEveryRun()
    {
        var model = Model(Options());
        const int columns = Targets + 3;
        var x = Input(Window + 2 * Horizon, columns);
        var values = x.ToArray();

        var longer = model.AutoregressiveForecast(x, 5);

        // The second run by hand: the forecasts become the end of the window.
        var firstInput = new Tensor<double>(values.Take((Window + Horizon) * columns).ToArray(), new[] { 1, Window + Horizon, columns });
        var first = model.Predict(firstInput).ToArray();
        var moved = values.Skip(Horizon * columns).ToArray();
        for (int t = 0; t < Horizon; t++)
            for (int f = 0; f < Targets; f++)
                moved[(Window - Horizon + t) * columns + f] = first[t * Targets + f];
        for (int t = 0; t < Window + Horizon; t++)
            for (int s = 0; s < 2; s++)
                moved[t * columns + Targets + 1 + s] = values[t * columns + Targets + 1 + s];
        var second = model.Predict(new Tensor<double>(moved, new[] { 1, Window + Horizon, columns })).ToArray();

        Assert.Equal(new[] { 1, 5, Targets }, longer.Shape.ToArray());
        var expected = first.Concat(second).Take(5 * Targets).ToArray();
        var actual = longer.ToArray();
        for (int i = 0; i < expected.Length; i++) Assert.Equal(expected[i], actual[i], 10);
        Assert.ThrowsAny<ArgumentException>(() => model.AutoregressiveForecast(firstInput, 5));
    }

    [Fact]
    public void CustomLayers_AreCounted()
    {
        var error = Assert.Throws<ArgumentException>(() => new TFT<double>(
            Architecture(Targets, new List<ILayer<double>> { new DenseLayer<double>(4), new DenseLayer<double>(4) }), Options(0, 0)));

        Assert.Contains($"needs {Model(Options(0, 0)).Layers.Count} layers, got 2", error.Message, StringComparison.Ordinal);
    }

    [Fact]
    public void InvalidOptions_AreRefused()
    {
        foreach (var change in new Action<TemporalFusionTransformerOptions<double>>[]
        {
            o => o.LookbackWindow = 0,
            o => o.NumLayers = 0,
            o => o.NumAttentionHeads = Size + 1,
            o => o.DropoutRate = 1,
            o => o.StaticCovariateSize = -1,
            o => o.NumKnownFutureFeatures = -1,
        })
        {
            var options = Options();
            change(options);
            Assert.Throws<ArgumentException>(() => new TFT<double>(Architecture(9), options));
        }

        Assert.Throws<ArgumentException>(() => new TFT<double>(Architecture(3), Options()));
        Assert.Equal(1, new TemporalFusionTransformerOptions<double>(Options()).NumKnownFutureFeatures);
    }
}
