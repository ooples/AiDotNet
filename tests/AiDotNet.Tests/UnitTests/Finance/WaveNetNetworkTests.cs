using System;
using System.Collections.Generic;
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
/// The Finance WaveNet's network against the equations of van den Oord et al. 2016 (Eq. 2 and Fig. 4), written out here in
/// plain loops, and the options that change its structure.
/// </summary>
public class WaveNetNetworkTests
{
    private const int Residual = 3, SkipWidth = 4, Classes = 8;

    private static WaveNetOptions<double> Options(bool gated = true, int known = 0, double dropout = 0) => new()
    {
        LookbackWindow = 5, ForecastHorizon = 2, ResidualChannels = Residual, SkipChannels = SkipWidth, DilationDepth = 2, NumStacks = 1,
        KernelSize = 2, UseGatedActivations = gated, NumKnownFutureFeatures = known, DropoutRate = dropout, MuLawLevels = Classes,
        NumSamples = 50, Seed = 3,
    };

    private static NeuralNetworkArchitecture<double> Arch(int columns, List<ILayer<double>>? layers = null) =>
        new(InputType.OneDimensional, NeuralNetworkTaskType.Regression, inputSize: columns, outputSize: 0, layers: layers);

    private static double[,] Dense(double[,] x, ILayer<double> layer)
    {
        var dense = Assert.IsType<DenseLayer<double>>(layer);
        double[] w = dense.GetWeights().ToArray(), b = dense.GetBiases().ToArray();
        var y = new double[x.GetLength(0), b.Length];
        for (int t = 0; t < y.GetLength(0); t++)
            for (int o = 0; o < b.Length; o++)
            {
                y[t, o] = b[o];
                for (int i = 0; i < x.GetLength(1); i++) y[t, o] += x[t, i] * w[i * b.Length + o];
            }

        return y;
    }

    /// <summary>A causal dilated convolution with kernel size 2: steps before the first one are zero.</summary>
    private static double[,] Convolve(double[,] x, ILayer<double> layer, int dilation)
    {
        double[] p = Assert.IsType<Conv1DLayer<double>>(layer).GetParameters().ToArray();
        var y = new double[x.GetLength(0), Residual];
        for (int t = 0; t < y.GetLength(0); t++)
            for (int o = 0; o < Residual; o++)
            {
                y[t, o] = p[Residual * Residual * 2 + o];
                for (int i = 0; i < Residual; i++)
                    y[t, o] += (t >= dilation ? x[t - dilation, i] * p[(o * Residual + i) * 2] : 0) + x[t, i] * p[(o * Residual + i) * 2 + 1];
            }

        return y;
    }

    private static double[,] Combine(double[,] a, double[,] b, Func<double, double, double> f)
    {
        var y = new double[a.GetLength(0), a.GetLength(1)];
        for (int i = 0; i < y.GetLength(0); i++)
            for (int j = 0; j < y.GetLength(1); j++) y[i, j] = f(a[i, j], b[i, j]);
        return y;
    }

    [Theory]
    [InlineData(true, 0)]
    [InlineData(false, 0)]
    [InlineData(true, 2)]
    public void Logits_MatchThePaper(bool gated, int known)
    {
        var model = new WaveNet<double>(Arch(1 + known), Options(gated, known));
        const int steps = 6;
        var x = new double[steps, 1 + known];
        for (int t = 0; t < steps; t++)
            for (int c = 0; c <= known; c++) x[t, c] = Math.Sin(1.1 * t + 2 * c);
        var logits = typeof(WaveNet<double>).GetMethod("Logits", BindingFlags.NonPublic | BindingFlags.Instance)
            ?? throw new MissingMethodException("Logits");
        var input = new Tensor<double>(x.Cast<double>().ToArray(), new[] { 1, steps, 1 + known });
        double[] actual = Assert.IsType<Tensor<double>>(logits.Invoke(model, new object?[] { input, null, null })).ToArray();

        // Input projection; block 1 with its residual; block 2 without one; two output layers.
        var layers = model.Layers;
        Assert.Equal(gated ? 1 + 4 + 3 + 2 : 1 + 3 + 2 + 2, layers.Count);
        int next = 0;
        var residual = Dense(x, layers[next++]);
        var skips = new double[steps, SkipWidth];
        for (int block = 0; block < 2; block++)
        {
            int dilation = block + 1;
            var filter = Convolve(residual, layers[next++], dilation);
            var gate = gated ? Convolve(residual, layers[next++], dilation) : filter;
            var output = Combine(filter, gate, (f, g) => Math.Tanh(f) * (gated ? 1 / (1 + Math.Exp(-g)) : 1));
            skips = Combine(skips, Dense(output, layers[next++]), (a, b) => a + b);
            if (block == 0)
                residual = Combine(residual, Dense(output, layers[next++]), (a, b) => a + b);
        }

        var hidden = Dense(Combine(skips, skips, (a, _) => Math.Max(0, a)), layers[next++]);
        var expected = Dense(Combine(hidden, hidden, (a, _) => Math.Max(0, a)), layers[next]).Cast<double>().ToArray();
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++)
            Assert.Equal(expected[i], actual[i], 10);
    }

    [Fact]
    public void Dropout_AddsNoParametersAndIsOffInForecasts()
    {
        var window = new Tensor<double>(new[] { 1.0, 2, 1.5, 0.5, 1 }, new[] { 1, 5, 1 });
        WaveNet<double> with = new(Arch(1), Options(dropout: 0.5)), without = new(Arch(1), Options());
        with.Predict(window);
        without.Predict(window);

        Assert.Equal(without.GetParameters().Length, with.GetParameters().Length);
        Assert.Equal(with.Predict(window).ToArray(), with.Predict(window).ToArray());
    }

    [Fact]
    public void Temperature_ZeroMakesEveryPathTheSame()
    {
        var window = new Tensor<double>(new[] { 1.0, 2, 1.5, 0.5, 1 }, new[] { 1, 5, 1 });
        double Spread(double temperature)
        {
            var options = Options();
            options.Temperature = temperature;
            var q = new WaveNet<double>(Arch(1), options).Forecast(window, new[] { 0.1, 0.9 }).ToArray();
            return q[1] - q[0] + (q[3] - q[2]);
        }

        Assert.Equal(0.0, Spread(0));
        Assert.True(Spread(1) > 0);
        Assert.Equal(1.0, new WaveNetOptions<double>().Temperature);
        var negative = Options();
        negative.Temperature = -1;
        Assert.Throws<ArgumentException>(() => new WaveNet<double>(Arch(1), negative));
    }

    [Fact]
    public void CustomLayers_AreUsedAndCounted()
    {
        var window = new Tensor<double>(new[] { 1.0, 2, 1.5, 0.5, 1 }, new[] { 1, 5, 1 });
        var create = typeof(WaveNet<double>).GetMethod("CreateLayers", BindingFlags.NonPublic | BindingFlags.Instance)
            ?? throw new MissingMethodException("CreateLayers");
        List<ILayer<double>> Fresh() => Assert.IsAssignableFrom<IEnumerable<ILayer<double>>>(
            create.Invoke(new WaveNet<double>(Arch(1), Options()), null)).ToList();

        var layers = Fresh();
        var model = new WaveNet<double>(Arch(1, layers), Options());
        Assert.Equal(layers, model.Layers);
        var forecast = model.Predict(window);
        Assert.Equal(new[] { 1, 2, 1 }, forecast.Shape.ToArray());
        Assert.All(forecast.ToArray(), v => Assert.False(double.IsNaN(v) || double.IsInfinity(v)));

        Assert.Throws<ArgumentException>(() => new WaveNet<double>(Arch(1, Fresh().Take(6).ToList()), Options()));
    }
}
