using System;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet.Enums;
using AiDotNet.Finance.Forecasting.Neural;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.TimeSeries;
using Xunit;

namespace AiDotNet.Tests.UnitTests.TimeSeries;

/// <summary>
/// The DeepAR models over the shared network; the network itself is checked against a PyTorch transcription of the
/// paper in <see cref="DeepARReferenceTests"/>.
/// </summary>
public class DeepARNetworkModelTests
{
    [Theory]
    [InlineData(1)]
    [InlineData(3)]
    public void BatchedUnivariateTargetsMayOmitTheSingletonSeriesAxis(int batch)
    {
        using var model = new DeepAR<double>(new NeuralNetworkArchitecture<double>(InputType.OneDimensional,
            NeuralNetworkTaskType.Regression, inputSize: 1, outputSize: 1), Small());
        var input = new Tensor<double>(new[] { batch, 12, 1 });
        var flatTarget = new Tensor<double>(new[] { batch, 4 });
        var explicitTarget = new Tensor<double>(new[] { batch, 4, 1 });
        for (int i = 0; i < input.Length; i++) input.SetFlat(i, 2 + Math.Sin(i * 0.3));
        for (int i = 0; i < flatTarget.Length; i++)
        {
            double value = 2 + Math.Cos(i * 0.3);
            flatTarget.SetFlat(i, value);
            explicitTarget.SetFlat(i, value);
        }
        var objective = (AiDotNet.Interfaces.ITrainingObjectiveProvider<double>)model;
        Assert.Equal(objective.EvaluateTrainingObjective(input, explicitTarget),
            objective.EvaluateTrainingObjective(input, flatTarget), 12);
        model.Train(input, flatTarget);
        Assert.All(model.GetParameters().ToArray(), value => Assert.False(double.IsNaN(value) || double.IsInfinity(value)));
    }

    private static DeepAROptions<double> Small(string likelihood = "Gaussian") => new()
    {
        LookbackWindow = 12, ForecastHorizon = 4, HiddenSize = 8, NumLayers = 2, DropoutRate = 0.0, Epochs = 3,
        BatchSize = 8, NumSamples = 60, LikelihoodType = likelihood, UseAgeFeature = false, Seed = 5,
    };

    [Fact(Timeout = 60000)]
    public async Task UnknownLikelihoods_AreRejected()
    {
        await Task.Yield();
        Assert.Throws<ArgumentException>(() => new DeepARModel<double>(Small("Spline")));
        Assert.Throws<ArgumentException>(() => new DeepAR<double>(new NeuralNetworkArchitecture<double>(InputType.OneDimensional,
            NeuralNetworkTaskType.Regression, inputSize: 1, outputSize: 1), Small("Poisson")));
    }

    [Fact(Timeout = 60000)]
    public async Task TimeSeriesAndFinanceDeepARs_AreOneNetwork()
    {
        await Task.Yield();
        // Same options and seed, no age feature: the same network, initialized and sampled identically.
        var series = new DeepARModel<double>(Small());
        var finance = new DeepAR<double>(new NeuralNetworkArchitecture<double>(InputType.OneDimensional,
            NeuralNetworkTaskType.Regression, inputSize: 1, outputSize: 1), Small());
        var history = new Vector<double>(12);
        var window = new Tensor<double>(new[] { 1, 12, 1 });
        for (int t = 0; t < 12; t++) window[0, t, 0] = history[t] = 2 + Math.Sin(t * 0.6);
        var a = series.ForecastWithQuantiles(history, new[] { 0.1, 0.5, 0.9 });
        var b = finance.Forecast(window, new[] { 0.1, 0.5, 0.9 });
        Assert.Equal(new[] { 1, 4, 3 }, b.Shape.ToArray());
        for (int h = 0; h < 4; h++)
        {
            Assert.Equal(a[0.1][h], b[0, h, 0], 12);
            Assert.Equal(a[0.5][h], b[0, h, 1], 12);
            Assert.Equal(a[0.9][h], b[0, h, 2], 12);
            Assert.True(a[0.1][h] <= a[0.5][h] && a[0.5][h] <= a[0.9][h]);
        }
    }

    [Fact(Timeout = 120000)]
    public async Task NegativeBinomial_ForecastsNonNegativeCounts()
    {
        await Task.Yield();
        var rng = new Random(2);
        var y = new Vector<double>(80);
        for (int i = 0; i < y.Length; i++) y[i] = Math.Round(5 + 3 * Math.Sin(i * 0.5) + rng.NextDouble());
        var model = new DeepARModel<double>(Small("NegativeBinomial"));
        model.Train(new Matrix<double>(y.Length, 1), y);
        var quantiles = model.ForecastWithQuantiles(y, new[] { 0.05, 0.5, 0.95 });
        foreach (var q in quantiles.Values)
            for (int h = 0; h < 4; h++)
            {
                Assert.True(q[h] >= 0, $"negative count {q[h]}");
                Assert.Equal(Math.Round(q[h]), q[h]);
            }
    }

    [Fact(Timeout = 120000)]
    public async Task Serialization_RoundTripsExactly()
    {
        await Task.Yield();
        var y = new Vector<double>(60);
        for (int i = 0; i < y.Length; i++) y[i] = 3 + Math.Sin(i * 0.4) + 0.02 * i;
        var options = Small();
        options.UseAgeFeature = true;
        var model = new DeepARModel<double>(options);
        model.Train(new Matrix<double>(y.Length, 1), y);
        // A fresh model of the same options: untrained weights, the same sampling seed.
        var restoredOptions = Small();
        restoredOptions.UseAgeFeature = true;
        var restored = new DeepARModel<double>(restoredOptions);
        Assert.NotEqual(model.GetParameters().ToArray(), restored.GetParameters().ToArray());
        restored.Deserialize(model.Serialize());
        var a = model.Predict(new Matrix<double>(6, 1));
        var b = restored.Predict(new Matrix<double>(6, 1));
        for (int h = 0; h < 6; h++) Assert.Equal(a[h], b[h]);
    }

    // A window with mean -2, whose 1 + mean(z) is -1.
    private static readonly double[] BelowZero = { -1, -3, -2, -2, -1, -3, -2, -2, -1, -3, -2, -2 };

    // A slow wave around zero: about a third of its windows have a mean below -1.
    private static DeepARModel<double> TrainedOnASignedSeries(out Vector<double> series)
    {
        series = new Vector<double>(120);
        for (int i = 0; i < series.Length; i++) series[i] = 3 * Math.Sin(i * 0.1);
        var model = new DeepARModel<double>(Small());
        model.Train(new Matrix<double>(series.Length, 1), series);
        return model;
    }

    [Fact(Timeout = 120000)]
    public async Task SignedSeries_ForecastsEveryWindow_AndReloadsToTheSameForecasts()
    {
        await Task.Yield();
        var model = TrainedOnASignedSeries(out var series);
        var restored = new DeepARModel<double>(Small());
        restored.Deserialize(model.Serialize());

        for (int start = 0; start + 12 <= series.Length; start += 6)
        {
            var window = new Vector<double>(series.ToArray().Skip(start).Take(12).ToArray());
            var forecast = model.Forecast(window, 2).ToArray();
            Assert.All(forecast, v => Assert.False(double.IsNaN(v) || double.IsInfinity(v)));
            Assert.Equal(forecast, restored.Forecast(window, 2).ToArray());
        }
    }

    [Fact(Timeout = 120000)]
    public async Task APayloadThatDoesNotNameItsScale_KeepsThePapers()
    {
        await Task.Yield();
        byte[] current = TrainedOnASignedSeries(out _).Serialize();
        byte[] earlier = NHiTSModelExactAnswerTests.WithoutStateFormat(current, DeepARModel<double>.ScaleMarker, 1);
        var below = new Vector<double>(BelowZero);
        var above = new Vector<double>(BelowZero.Select(v => -v).ToArray());
        var model = new DeepARModel<double>(Small());

        model.Deserialize(current);
        double positive = model.Forecast(above, 1)[0];
        Assert.False(double.IsNaN(model.Forecast(below, 1)[0]));

        // The same weights with 1 + mean(z): equal on non-negative values, undefined below a mean of -1.
        model.Deserialize(earlier);
        Assert.Equal(positive, model.Forecast(above, 1)[0]);
        Assert.Throws<ArgumentException>(() => model.Forecast(below, 1));

        // Saving it again keeps that.
        var again = new DeepARModel<double>(Small());
        again.Deserialize(model.Serialize());
        Assert.Throws<ArgumentException>(() => again.Forecast(below, 1));
    }

    [Fact]
    public void Scale_AveragesMagnitudes_AndIsThePapersForNonNegativeData()
    {
        var network = new DeepARNetwork<double>(AiDotNet.Tensors.Engines.AiDotNetEngine.Current,
            new System.Collections.Generic.List<AiDotNet.NeuralNetworks.Layers.LayerBase<double>>(),
            new DeepARConfiguration(0, 4, 1, 0.0, DeepARLikelihood.Gaussian, DeepARScaleHandling.PaperMean));
        var windows = new double[2, 12];
        var tensor = new Tensor<double>(new[] { 2, 12 });
        for (int t = 0; t < 12; t++)
        {
            tensor[0, t] = windows[0, t] = -BelowZero[t];
            tensor[1, t] = windows[1, t] = BelowZero[t];
        }

        // 1 + mean(z) is 3 and -1.
        Assert.Throws<ArgumentException>(() => network.Scale(windows));
        Assert.Throws<ArgumentException>(() => network.Scale(tensor));

        network.ScalesByMagnitude = true;
        Assert.Equal(new[] { 3.0, 3.0 }, network.Scale(windows));
        Assert.Equal(new[] { 3.0, 3.0 }, network.Scale(tensor).ToArray());
    }
}
