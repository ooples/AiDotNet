using System;
using System.Linq;
using AiDotNet.Enums;
using AiDotNet.Finance.Forecasting.Foundation;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Finance;

/// <summary>Two length-512 series: row 0 is 2 + sin(0.3 i), row 1 is 50 + 10 sin(0.3 i) = 10 * row 0 + 30.</summary>
internal static class ChronosFamilySeries
{
    public const int Length = 512;

    public static double[] Row(int row)
    {
        var values = new double[Length];
        for (int i = 0; i < Length; i++)
            values[i] = row == 0 ? 2 + Math.Sin(0.3 * i) : 50 + 10 * Math.Sin(0.3 * i);
        return values;
    }

    public static Tensor<double> Batch(params int[] rows)
        => new(rows.SelectMany(Row).ToArray(), new[] { rows.Length, Length, 1 });
}

public class ChronosBoltBatchForecastTests
{
    private const int Horizon = 8;

    private static ChronosBolt<double> Model()
        => new(
            new NeuralNetworkArchitecture<double>(InputType.OneDimensional, NeuralNetworkTaskType.Regression,
                inputSize: 1, outputSize: Horizon),
            new ChronosBoltOptions<double>
            {
                ContextLength = ChronosFamilySeries.Length,
                ForecastHorizon = Horizon,
                PatchLength = 16,
                EncoderHiddenDim = 16,
                DecoderHiddenDim = 16,
                NumEncoderLayers = 1,
                NumDecoderLayers = 1,
                NumHeads = 2,
                DropoutRate = 0.0,
            });

    [Fact]
    public void Forecast_ReturnsOneRowPerSeries_InTheInputScale()
    {
        var model = Model();

        var single = model.Forecast(ChronosFamilySeries.Batch(0));
        var batch = model.Forecast(ChronosFamilySeries.Batch(0, 1));

        Assert.Equal(new[] { 1, Horizon }, single.Shape.ToArray());
        Assert.Equal(new[] { 2, Horizon }, batch.Shape.ToArray());

        var alone = single.ToArray();
        var both = batch.ToArray();
        for (int h = 0; h < Horizon; h++)
            Assert.Equal(alone[h], both[h], 9);

        // Row 1 is the affine image 10 * row 0 + 30, and the instance normalization makes the model
        // affine-equivariant: its forecast must be 10 * row 0's forecast + 30, in tens, not normalized units.
        for (int h = 0; h < Horizon; h++)
            Assert.Equal(10 * both[h] + 30, both[Horizon + h], 6);
        double row1Mean = both.Skip(Horizon).Average();
        Assert.True(row1Mean > 10, $"Row 1's forecast mean {row1Mean} is not in the input's scale.");

        var quantiles = model.Forecast(ChronosFamilySeries.Batch(0, 1), new[] { 0.1, 0.5, 0.9 });
        Assert.Equal(new[] { 2, Horizon, 3 }, quantiles.Shape.ToArray());
        var q = quantiles.ToArray();
        for (int h = 0; h < Horizon; h++)
            Assert.Equal(both[Horizon + h], q[Horizon * 3 + h * 3 + 1], 9);
    }
}

public class ChronosSamplingAndTrendTests
{
    private const int Horizon = 4;

    private static Chronos<double> Create(AutoRegressiveTrend trend) => new(
        new NeuralNetworkArchitecture<double>(InputType.OneDimensional, NeuralNetworkTaskType.Regression,
            inputSize: 32, outputSize: Horizon),
        new ChronosFinanceOptions<double>
        {
            DropoutRate = 0.0, Seed = 5, Trend = trend,
            T5 = new ChronosT5Settings
            {
                ContextLength = 32, PredictionLength = Horizon, ModelDim = 16, FeedForwardDim = 32, KeyValueDim = 8,
                NumHeads = 2, NumLayers = 1, NumSamples = 7, TrainingSteps = 1, BatchSize = 2, MinPast = 16,
            },
        });

    private static double[] History(double slope) =>
        Enumerable.Range(0, 32).Select(t => 10 + 2 * Math.Sin(1.3 * t) + slope * (t - 31)).ToArray();

    [Fact]
    public void SamplesQuantilesAndForecast_DescribeTheSamePaths()
    {
        var model = Create(AutoRegressiveTrend.None);
        var history = new Vector<double>(History(0.5));
        var samples = model.SampleForecasts(history, Horizon);
        Assert.Equal((7, Horizon), (samples.Rows, samples.Columns));

        var quantiles = model.ForecastWithQuantiles(history, new[] { 0.0, 0.5, 1.0 }, Horizon);
        var forecast = model.Forecast(Tensor<double>.FromVector(history)).ToArray();
        for (int h = 0; h < Horizon; h++)
        {
            var sorted = Enumerable.Range(0, 7).Select(s => samples[s, h]).OrderBy(v => v).ToArray();
            Assert.Equal(sorted[0], quantiles[0.0][h], 10);
            Assert.Equal(sorted[3], quantiles[0.5][h], 10);
            Assert.Equal(sorted[6], quantiles[1.0][h], 10);
            Assert.Equal(sorted[3], forecast[h], 10);
        }

        Assert.Throws<ArgumentOutOfRangeException>(() => model.ForecastWithQuantiles(history, new[] { 1.5 }, Horizon));
        Assert.Throws<ArgumentException>(() => model.SampleForecasts(new Vector<double>(0), Horizon));
    }

    [Fact]
    public void Trend_IsTakenOutOfTheContextAndPutBackIntoTheForecast()
    {
        // A line is added to a series the least-squares line of which is not flat, so compare two slopes: whatever line
        // the context holds, what the network reads is the same.
        var model = Create(AutoRegressiveTrend.ConstantAndLinear);
        double[] Forecast(double slope) => model.Forecast(Tensor<double>.FromVector(new Vector<double>(History(slope)))).ToArray();
        var gentle = Forecast(0.5);
        var steep = Forecast(3.0);
        for (int h = 0; h < Horizon; h++) Assert.Equal(2.5 * (h + 1), steep[h] - gentle[h], 6);

        // One missing value stays missing and does not break the fit.
        var gap = History(0.5);
        gap[7] = double.NaN;
        Assert.All(model.Forecast(Tensor<double>.FromVector(new Vector<double>(gap))).ToArray(), v => Assert.False(double.IsNaN(v)));

        Assert.Equal(AutoRegressiveTrend.None, new ChronosFinanceOptions<double>().Trend);
        Assert.Equal(steep, ((Chronos<double>)model.DeepCopy())
            .Forecast(Tensor<double>.FromVector(new Vector<double>(History(3.0)))).ToArray());
        model.TrainOnSeries(Tensor<double>.FromVector(new Vector<double>(History(1.0))));
    }
}

public class ChronosPredictRawSeriesTests
{
    [Fact]
    public void Predict_AcceptsRawSeries_AndMatchesForecast()
    {
        var model = new Chronos<double>(
            new NeuralNetworkArchitecture<double>(InputType.OneDimensional, NeuralNetworkTaskType.Regression,
                inputSize: 1, outputSize: 4),
            new ChronosFinanceOptions<double>
            {
                DropoutRate = 0.0,
                T5 = new ChronosT5Settings
                {
                    ContextLength = ChronosFamilySeries.Length,
                    PredictionLength = 4,
                    ModelDim = 16,
                    FeedForwardDim = 32,
                    KeyValueDim = 8,
                    NumHeads = 2,
                    NumLayers = 1,
                    NumSamples = 3,
                },
            });
        var input = ChronosFamilySeries.Batch(0, 1);

        var predicted = model.Predict(input);
        var forecast = model.Forecast(input);

        Assert.Equal(new[] { 2, 4 }, predicted.Shape.ToArray());
        Assert.Equal(forecast.ToArray(), predicted.ToArray());
    }
}
