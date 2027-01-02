using System;
using System.Linq;
using System.Reflection;
using AiDotNet.Enums;
using AiDotNet.Finance.Forecasting.Transformers;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.UnitTests.NeuralNetworks;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Finance;

/// <summary>
/// ETSformer was a plain transformer: no exponential smoothing, no level, growth or season, and K, the number of
/// frequencies, without effect.
/// </summary>
[Collection("FusedTrainingSerial")]
public sealed class EtsformerSmoothingTests
{
    private const int Context = 16;
    private const int Horizon = 4;

    private static ETSformer<double> Model(int frequencies = 2, double levelSmoothing = 0.5) => new(
        new NeuralNetworkArchitecture<double>(InputType.OneDimensional, NeuralNetworkTaskType.Regression,
            NetworkComplexity.Simple, inputSize: 2, outputSize: Horizon),
        new ETSformerOptions<double>
        {
            SequenceLength = Context, PredictionHorizon = Horizon, NumFeatures = 2, ModelDimension = 8,
            FeedForwardDimension = 16, NumHeads = 2, NumEncoderLayers = 2, NumDecoderLayers = 2, K = frequencies,
            LevelSmoothing = levelSmoothing, Dropout = 0, Seed = 5,
        });

    // Every row and feature is a wave of its own level and scale.
    private static Tensor<double> Rows(int rows, int from, int steps) => new(
        new[] { rows, steps, 2 },
        new Vector<double>(Enumerable.Range(0, rows * steps * 2).Select(i =>
        {
            int row = i / (steps * 2), t = from + (i / 2 % steps), feature = i % 2;
            return (20.0 * row) + feature + ((1 + row) * Math.Sin((0.4 + (0.3 * feature) + (0.1 * row)) * t)) + (0.05 * t);
        }).ToArray()));

    private static void Train(ETSformer<double> model, int steps)
    {
        for (int i = 0; i < steps; i++) model.Train(Rows(3, 0, Context), Rows(3, Context, Horizon));
    }

    private static object? Call(ETSformer<double> model, string name, params object?[] arguments)
        => typeof(ETSformer<double>).GetMethod(name, BindingFlags.NonPublic | BindingFlags.Instance)?.Invoke(model, arguments);

    [Fact]
    [Trait("category", "unit")]
    public void Training_reaches_every_layer_and_every_smoothing_weight()
    {
        var model = Model();
        string[] names = { "_growthStart", "_growthPrior", "_growthSmoothing", "_levelPrior", "_levelSmoothing", "_damping" };
        double[] Weights(string name) => Assert.IsType<Tensor<double>>(
            typeof(ETSformer<double>).GetField(name, BindingFlags.NonPublic | BindingFlags.Instance)?.GetValue(model)).ToArray();

        model.Predict(Rows(1, 0, Context));
        var before = names.Select(Weights).ToList();
        NetworkFaultChecks.AssertEveryLayerTrains(model, () => Train(model, 3));
        for (int i = 0; i < names.Length; i++) Assert.NotEqual(before[i], Weights(names[i]));
    }

    [Fact]
    [Trait("category", "unit")]
    public void The_smoothing_is_the_recursion_of_the_paper()
    {
        // One head of width 1 that keeps 0.75 of the past: s(t) = 0.25 x(t) + 0.75 (s(t - 1) + drift(t)).
        double[] values = { 1, -2, 4, 0.5, 3 }, drift = { 0.3, -0.1, 0.2, 0.4, -0.6 };
        Tensor<double> Column(double[] x) => new(new[] { 1, x.Length, 1, 1 }, new Vector<double>(x));
        var weight = new Tensor<double>(new[] { 1 }, new Vector<double>(new[] { Math.Log(3) / 100 }));
        var prior = new Tensor<double>(new[] { 1, 1 }, new Vector<double>(new[] { 2.0 }));
        var smoothed = Assert.IsType<Tensor<double>>(Call(Model(), "Smooth", Column(values), weight, prior, Column(drift))).ToArray();

        double state = 2;
        for (int t = 0; t < values.Length; t++)
        {
            state = (0.25 * values[t]) + (0.75 * (state + drift[t]));
            Assert.Equal(state, smoothed[t], 10);
        }
    }

    [Fact]
    [Trait("category", "unit")]
    public void The_season_continues_the_strongest_frequencies()
    {
        double Strong(int t) => 3 * Math.Sin((2 * Math.PI * 3 * t / Context) + 0.7);
        double Weak(int t) => 0.5 * Math.Cos(2 * Math.PI * 5 * t / Context);
        var series = new Tensor<double>(new[] { 1, Context, 1 },
            new Vector<double>(Enumerable.Range(0, Context).Select(t => 10 + Strong(t) + Weak(t)).ToArray()));
        foreach (int frequencies in new[] { 1, 2 })
        {
            var season = Assert.IsType<Tensor<double>>(Call(Model(frequencies), "Season", series)).ToArray();
            Assert.Equal(Context + Horizon, season.Length);
            for (int t = 0; t < season.Length; t++)
                Assert.Equal(frequencies == 1 ? Strong(t) : Strong(t) + Weak(t), season[t], 9);
        }
    }

    [Fact]
    [Trait("category", "unit")]
    public void Equally_strong_frequencies_give_one_frequency_per_choice()
    {
        // An impulse has every frequency at the same strength. K = 1 must still continue exactly one of them, the lowest:
        // its cosine coefficient is x(0) = 1 and its sine coefficient 0, so season(t) = (2 / n) cos(2 pi t / n).
        var impulse = new Tensor<double>(new[] { 1, Context, 1 },
            new Vector<double>(Enumerable.Range(0, Context).Select(t => t == 0 ? 1.0 : 0.0).ToArray()));
        var season = Assert.IsType<Tensor<double>>(Call(Model(1), "Season", impulse)).ToArray();
        Assert.Equal(Context + Horizon, season.Length);
        for (int t = 0; t < season.Length; t++)
            Assert.Equal(2.0 / Context * Math.Cos(2 * Math.PI * t / Context), season[t], 12);
    }

    [Fact]
    [Trait("category", "unit")]
    public void The_number_of_frequencies_and_the_smoothing_change_the_forecast()
    {
        var window = Rows(1, 0, Context);
        double[] forecast = Model().Predict(window).ToArray();
        Assert.Equal(Horizon * 2, forecast.Length);
        Assert.NotEqual(forecast, Model(frequencies: 1).Predict(window).ToArray());
        Assert.NotEqual(forecast, Model(levelSmoothing: 0.9).Predict(window).ToArray());
    }

    [Fact]
    [Trait("category", "unit")]
    public void A_batch_gets_the_forecast_of_each_window_alone()
        => NetworkFaultChecks.AssertBatchEqualsRows(Model().Predict, Rows(3, 0, Context), 1e-7);

    [Fact]
    [Trait("category", "unit")]
    public void The_same_seed_trains_the_same_model_and_a_saved_model_reopens_identically()
    {
        var first = Model();
        var second = Model();
        Train(first, 3);
        Train(second, 3);
        var window = Rows(2, 0, Context);
        NetworkFaultChecks.AssertClose(first.Predict(window).ToArray(), second.Predict(window).ToArray(), 1e-9, "same seed");
        NetworkFaultChecks.AssertReopensIdentically(first, Model(), window);
    }
}
