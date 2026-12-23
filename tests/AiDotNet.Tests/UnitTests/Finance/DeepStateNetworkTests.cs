using System;
using System.Linq;
using System.Reflection;
using AiDotNet.Enums;
using AiDotNet.Finance.Forecasting.Neural;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Finance;

/// <summary>
/// DeepState's network against GluonTS's <c>DeepStateNetwork</c> (LSTM cells, residual cells, bounded parameters), written
/// out here in plain loops over the model's own weights. The Kalman filter is covered by FinanceForecasterReferenceTests.
/// </summary>
public class DeepStateNetworkTests
{
    private const int Hidden = 3, Steps = 11;

    private static DeepStateOptions<double> Options(double dropout = 0) => new()
    {
        LookbackWindow = 8, ForecastHorizon = 3, HiddenDimension = Hidden, NumRnnLayers = 2, DropoutRate = dropout,
        SeasonalPeriods = new[] { 4, 6 }, SeasonalStepSizes = new[] { 1, 3 }, MaxNoiseStd = 0.7, MaxPriorVariance = 2,
        MaxInnovationStd = 0.05, UseTrend = true, Seed = 7,
    };

    private static DeepState<double> Model(DeepStateOptions<double> options) => new(
        new NeuralNetworkArchitecture<double>(InputType.OneDimensional, NeuralNetworkTaskType.Regression, inputSize: 1, outputSize: 0),
        options);

    private static double[] Dense(double[] x, ILayer<double> layer)
    {
        var dense = Assert.IsType<DenseLayer<double>>(layer);
        double[] w = dense.GetWeights().ToArray(), b = dense.GetBiases().ToArray();
        return b.Select((bias, o) => bias + x.Select((v, i) => v * w[i * b.Length + o]).Sum()).ToArray();
    }

    private static double Sigmoid(double x) => 1 / (1 + Math.Exp(-x));

    private static double[] Property(object parameters, string name) => Assert.IsType<Tensor<double>>(
        (parameters.GetType().GetProperty(name) ?? throw new MissingMemberException(name)).GetValue(parameters)).ToArray();

    [Fact]
    public void StepParameters_MatchTheOfficialNetwork()
    {
        var model = Model(Options());
        var layers = model.Layers;
        Assert.Equal(2 * 2 + 5, layers.Count);

        // Four seasons of one step, two seasons of three steps, scaled to [-0.5, 0.5], and the age log10(2 + t).
        var sequence = Enumerable.Range(0, Steps)
            .Select(t => new[] { t % 4 / 3.0 - 0.5, t / 3 % 2 - 0.5, Math.Log10(2 + t) }).ToArray();
        for (int layer = 0; layer < 2; layer++)
        {
            double[] h = new double[Hidden], c = new double[Hidden];
            var next = new double[Steps][];
            for (int t = 0; t < Steps; t++)
            {
                var gates = Dense(sequence[t], layers[2 * layer]).Zip(Dense(h, layers[2 * layer + 1]), (a, b) => a + b).ToArray();
                for (int i = 0; i < Hidden; i++)
                    c[i] = Sigmoid(gates[Hidden + i]) * c[i] + Sigmoid(gates[i]) * Math.Tanh(gates[2 * Hidden + i]);
                h = c.Select((v, i) => Sigmoid(gates[3 * Hidden + i]) * Math.Tanh(v)).ToArray();
                next[t] = layer == 0 ? h : h.Zip(sequence[t], (a, b) => a + b).ToArray();
            }

            sequence = next;
        }

        var method = typeof(DeepState<double>).GetMethod("StepParameters", BindingFlags.NonPublic | BindingFlags.Instance)
            ?? throw new MissingMethodException("StepParameters");
        var parameters = Assert.IsAssignableFrom<object>(method.Invoke(model, new object?[] { 1, Steps, null }));

        void AssertHead(string name, int head, double[][] inputs, double? bound)
        {
            var expected = inputs.SelectMany(x => Dense(x, layers[4 + head]))
                .Select(v => bound is double upper ? Sigmoid(v) * (upper - 1e-6) + 1e-6 : v).ToArray();
            var actual = Property(parameters, name);
            Assert.Equal(expected.Length, actual.Length);
            for (int i = 0; i < expected.Length; i++) Assert.Equal(expected[i], actual[i], 11);
        }

        AssertHead("Innovation", 0, sequence, 0.05);
        AssertHead("Noise", 1, sequence, 0.7);
        AssertHead("Residual", 2, sequence, null);
        AssertHead("PriorMean", 3, new[] { sequence[0] }, null);
        AssertHead("PriorVariance", 4, new[] { sequence[0] }, 2);
        Assert.Equal(2 + 4 + 2, model.StateDimension);
    }

    [Fact]
    public void LongForecast_ContinuesTheShortOne()
    {
        var model = Model(Options());
        var x = new Tensor<double>(new[] { 1.0, 2, 1.5, 0.5, 1.2, 2.2, 1.4, 0.6 }, new[] { 1, 8, 1 });

        var longer = model.AutoregressiveForecast(x, 7);

        Assert.Equal(new[] { 1, 7, 1 }, longer.Shape.ToArray());
        var first = model.Predict(x).ToArray();
        for (int h = 0; h < 3; h++) Assert.Equal(first[h], longer.ToArray()[h], 12);
    }

    [Fact]
    public void Zoneout_IsOffInForecasts()
    {
        var model = Model(Options(dropout: 0.5));
        var x = new Tensor<double>(new[] { 1.0, 2, 1.5, 0.5, 1.2, 2.2, 1.4, 0.6 }, new[] { 1, 8, 1 });

        Assert.Equal(model.Predict(x).ToArray(), model.Predict(x).ToArray());
        Assert.Equal(Model(Options()).GetParameters().Length, model.GetParameters().Length);
    }

    [Fact]
    public void InvalidOptions_AreRefused()
    {
        foreach (var change in new Action<DeepStateOptions<double>>[]
        {
            o => o.SeasonalStepSizes = new[] { 1 },
            o => o.SeasonalStepSizes = new[] { 1, 4 },
            o => o.SeasonalStepSizes = new[] { 4, 1 },
            o => o.MaxNoiseStd = 0,
            o => o.MaxPriorVariance = double.PositiveInfinity,
            o => o.MaxInnovationStd = double.NaN,
            o => o.NumKnownFutureFeatures = -1,
        })
        {
            var options = Options();
            change(options);
            Assert.Throws<ArgumentException>(() => Model(options));
        }

        Assert.Equal(new[] { 1, 3 }, new DeepStateOptions<double>(Options()).SeasonalStepSizes);
    }
}
