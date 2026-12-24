using System;
using System.Collections.Generic;
using System.Linq;
using AiDotNet.Enums;
using AiDotNet.Finance.Forecasting.Neural;
using AiDotNet.Interfaces;
using AiDotNet.LossFunctions;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Finance;

/// <summary>DLinear against the authors' code and its options; see <see cref="LinearForecasterReference"/>.</summary>
public class DLinearPaperTests
{
    private const int Length = 12;
    private const int Horizon = 5;

    private static DLinearOptions<double> Small() => new()
    {
        LookbackWindow = Length, ForecastHorizon = Horizon, MovingAverageKernel = 5, Seed = 3,
    };

    private static DLinear<double> Create(int series, DLinearOptions<double>? options = null, List<ILayer<double>>? layers = null)
        => new(LinearForecasterReference.Architecture(series, layers), options ?? Small());

    [Theory]
    [InlineData("dlinear")]
    [InlineData("dlinear_kernel_5")]
    [InlineData("dlinear_individual")]
    [InlineData("dlinear_one_variable")]
    public void Forecast_LossAndAdamStep_MatchTheOfficialCode(string name) => LinearForecasterReference.ForecastLossAndAdamStepMatch(name);

    [Theory]
    [InlineData("dlinear")]
    [InlineData("dlinear_kernel_5")]
    [InlineData("dlinear_individual")]
    [InlineData("dlinear_one_variable")]
    public void Gradients_MatchTheOfficialCode(string name) => LinearForecasterReference.GradientsMatch(name);

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void Weights_StartLikeTheOfficialOnes(bool individual) => LinearForecasterReference.StartWeightsAreTheOfficialOnes(start => Create(2,
        new DLinearOptions<double> { LookbackWindow = 48, ForecastHorizon = 40, Individual = individual, InitialWeights = start, Seed = 9 }));

    [Fact]
    public void Defaults_AreThoseOfTheOfficialCode()
    {
        var options = new DLinearOptions<double>();
        Assert.Equal((96, 96, 25, 10, 32), (options.LookbackWindow, options.ForecastHorizon, options.MovingAverageKernel, options.Epochs, options.BatchSize));
        Assert.Equal((1e-4, 0.0), (options.LearningRate, options.GradientClipNorm));
        Assert.False(options.Individual);
        Assert.Equal(LinearForecasterInitialization.Uniform, options.InitialWeights);
        Assert.Empty(options.Validate());
        using var model = new DLinear<double>();
        Assert.Equal(new[] { 2, 96, 1 }, model.Predict(LinearForecasterReference.Window(96, 1)).Shape.ToArray());
        Assert.IsType<MeanSquaredErrorLoss<double>>(model.DefaultLossFunction);
    }

    [Fact]
    public void EveryInputLayout_GivesTheSameForecast()
        => LinearForecasterReference.EveryInputLayoutGivesTheSameForecast(series => Create(series));

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void Series_DoNotMix(bool individual)
    {
        var options = Small();
        options.Individual = individual;
        using var model = Create(3, options);
        LinearForecasterReference.SeriesDoNotMix(model);
    }

    [Fact]
    public void CustomLayers_ReplaceTheMap()
    {
        var map = new DenseLayer<double>(Horizon, activationFunction: null);
        using var model = Create(3, layers: new List<ILayer<double>> { map });
        var x = LinearForecasterReference.Window(Length, 3);

        var forecast = model.Predict(x);

        var weights = map.GetWeights();
        Assert.Equal(new[] { 2 * Length, Horizon }, weights.Shape.ToArray());
        // The layer reads the remainder, then the trend: 12 + 12 columns.
        double[] window = Enumerable.Range(0, Length).Select(t => x[1, t, 2]).ToArray();
        double[] trend = Enumerable.Range(0, Length)
            .Select(t => Enumerable.Range(t - 2, 5).Average(j => window[Math.Min(Length - 1, Math.Max(0, j))])).ToArray();
        double[] read = window.Zip(trend, (w, m) => w - m).Concat(trend).ToArray();
        double expected = 0;
        expected += map.GetBiases()[4] + read.Select((value, i) => value * weights[i, 4]).Sum();
        Assert.Equal(expected, forecast[1, 4, 2], 12);

        double[] before = weights.ToArray();
        model.Train(x, new Tensor<double>(new[] { 2, Horizon, 3 }));
        Assert.NotEqual(before, map.GetWeights().ToArray());
    }

    [Fact]
    public void CustomLayers_OfTheWrongWidth_AreNamed()
    {
        using var model = Create(3, layers: new List<ILayer<double>> { new DenseLayer<double>(Horizon + 1, activationFunction: null) });
        var error = Assert.Throws<InvalidOperationException>(() => model.Predict(LinearForecasterReference.Window(Length, 3)));
        Assert.Contains("DLinear's layers must return [2, 3, 5]", error.Message);
    }

    /// <summary>The loss of the options is the one trained on, and the one passed to the model comes first.</summary>
    [Fact]
    public void TheLoss_ComesFromTheOptionsOrTheConstructor()
    {
        var options = Small();
        options.LossFunction = new MeanAbsoluteErrorLoss<double>();
        using var fromOptions = Create(3, options);
        using var fromConstructor = new DLinear<double>(
            LinearForecasterReference.Architecture(3), options, lossFunction: new MeanSquaredErrorLoss<double>());
        var x = LinearForecasterReference.Window(Length, 3);
        var y = new Tensor<double>(new[] { 2, Horizon, 3 });
        double[] forecast = fromOptions.Predict(x).ToArray();

        fromOptions.Train(x, y);
        fromConstructor.Train(x, y);

        Assert.Equal(forecast.Average(v => Math.Abs(v)), fromOptions.GetLastLoss(), 12);
        Assert.Equal(forecast.Average(v => v * v), fromConstructor.GetLastLoss(), 12);
    }

    [Fact]
    public void CopiedOptions_KeepEverySetting()
    {
        var options = new DLinearOptions<double>
        {
            LookbackWindow = 7, ForecastHorizon = 3, MovingAverageKernel = 9, Individual = true, InitialWeights = LinearForecasterInitialization.Average,
            LossFunction = new MeanAbsoluteErrorLoss<double>(), LearningRate = 0.5, Epochs = 2, BatchSize = 3, GradientClipNorm = 4, Seed = 5,
        };
        var copy = new DLinearOptions<double>(options);
        var defaults = new DLinearOptions<double>();
        foreach (var property in typeof(DLinearOptions<double>).GetProperties().Where(p => p.CanWrite))
        {
            Assert.Equal(property.GetValue(options), property.GetValue(copy));
            Assert.False(Equals(property.GetValue(options), property.GetValue(defaults)), $"{property.Name} is not set by this test.");
        }
    }

    [Fact]
    public void WrongOptions_AreRejected()
    {
        void Rejects(Action<DLinearOptions<double>> change)
        {
            var options = Small();
            change(options);
            Assert.NotEmpty(options.Validate());
            Assert.Throws<ArgumentException>(() => Create(1, options));
        }

        Rejects(o => o.LookbackWindow = 0);
        Rejects(o => o.ForecastHorizon = 0);
        Rejects(o => o.MovingAverageKernel = 4);
        Rejects(o => o.MovingAverageKernel = -1);
        Rejects(o => o.InitialWeights = (LinearForecasterInitialization)7);
        Rejects(o => o.LearningRate = 0);
        Rejects(o => o.LearningRate = double.NaN);
        Rejects(o => o.Epochs = 0);
        Rejects(o => o.BatchSize = 0);
        Rejects(o => o.GradientClipNorm = -1);
        Rejects(o => o.GradientClipNorm = double.NaN);
    }
}
