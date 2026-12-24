using System;
using System.Collections.Generic;
using System.Linq;
using AiDotNet.Finance.Forecasting;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Finance;

/// <summary>
/// A prediction interval is the one that was asked for, interpolated between the forecast quantiles, or an error. It
/// used to be the interval of the closest quantiles: 95% returned the 80% interval of a forecast with 0.1 to 0.9.
/// </summary>
public class QuantileForecastResultIntervalTests
{
    // The quantile q of step t is 10 t + 100 q, so every level inside the range has a known answer.
    private static QuantileForecastResult<double> Forecast(params double[] levels)
        => new(new Tensor<double>(new[] { 50.0, 60.0 }, new[] { 2 }),
            levels.ToDictionary(q => q, q => new Tensor<double>(new[] { 100 * q, 10 + 100 * q }, new[] { 2 })));

    private static readonly double[] Deciles = { 0.9, 0.1, 0.5, 0.3, 0.7, 0.2, 0.4, 0.6, 0.8 };

    [Theory]
    [InlineData(0.8, 10.0, 90.0)]
    [InlineData(0.6, 20.0, 80.0)]
    [InlineData(0.7, 15.0, 85.0)]
    [InlineData(0.5, 25.0, 75.0)]
    [InlineData(0.05, 47.5, 52.5)]
    public void Interval_IsTheOneAskedFor(double confidence, double lower, double upper)
    {
        var (low, high) = Forecast(Deciles).GetPredictionInterval(confidence);

        Assert.Equal(new[] { 2 }, low.Shape.ToArray());
        Assert.Equal(new[] { 2 }, high.Shape.ToArray());
        Assert.Equal(lower, low[0], 10);
        Assert.Equal(lower + 10, low[1], 10);
        Assert.Equal(upper, high[0], 10);
        Assert.Equal(upper + 10, high[1], 10);
    }

    [Fact]
    public void WithoutALevel_TheIntervalIsThe95PercentOne()
    {
        var forecast = Forecast(0.025, 0.5, 0.975);

        var (low, high) = forecast.GetPredictionInterval();

        Assert.Equal(2.5, low[0], 10);
        Assert.Equal(97.5, high[0], 10);
        Assert.Throws<ArgumentOutOfRangeException>(() => Forecast(Deciles).GetPredictionInterval());
    }

    [Fact]
    public void UnevenLevels_AreWeightedByTheirDistance()
    {
        var forecast = new QuantileForecastResult<double>(new Tensor<double>(new[] { 0.0 }, new[] { 1 }),
            new Dictionary<double, Tensor<double>>
            {
                [0.1] = new(new[] { -4.0 }, new[] { 1 }), [0.5] = new(new[] { 0.0 }, new[] { 1 }), [0.9] = new(new[] { 8.0 }, new[] { 1 }),
            });

        var (low, high) = forecast.GetPredictionInterval(0.6);

        Assert.Equal(-3.0, low[0], 10);
        Assert.Equal(6.0, high[0], 10);
    }

    [Theory]
    [InlineData(0.9)]
    [InlineData(0.95)]
    [InlineData(0.81)]
    public void AnIntervalBeyondTheQuantiles_IsRefusedAndNamesTheWidestOne(double confidence)
    {
        var error = Assert.Throws<ArgumentOutOfRangeException>(() => Forecast(Deciles).GetPredictionInterval(confidence));

        Assert.Equal("confidenceLevel", error.ParamName);
        Assert.Contains("0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9", error.Message, StringComparison.Ordinal);
        Assert.Contains("confidence level 0.8.", error.Message, StringComparison.Ordinal);
    }

    [Fact]
    public void OneSidedQuantiles_AllowTheIntervalOfTheirNearerEnd()
    {
        var forecast = Forecast(0.05, 0.5, 0.8);

        var (low, high) = forecast.GetPredictionInterval(0.6);
        var error = Assert.Throws<ArgumentOutOfRangeException>(() => forecast.GetPredictionInterval(0.7));

        Assert.Equal(20.0, low[0], 10);
        Assert.Equal(80.0, high[0], 10);
        Assert.Contains("confidence level 0.6.", error.Message, StringComparison.Ordinal);
    }

    [Fact]
    public void WithoutAnInterval_TheErrorSaysSo()
    {
        var median = Assert.Throws<ArgumentOutOfRangeException>(() => Forecast(0.5).GetPredictionInterval(0.5));
        Assert.Contains("no central interval", median.Message, StringComparison.Ordinal);
        Assert.Throws<InvalidOperationException>(() => Forecast().GetPredictionInterval(0.5));
    }

    [Theory]
    [InlineData(0.0)]
    [InlineData(1.0)]
    [InlineData(double.NaN)]
    public void ALevelThatIsNoProbability_IsRefused(double confidence)
        => Assert.Throws<ArgumentOutOfRangeException>(() => Forecast(Deciles).GetPredictionInterval(confidence));

    [Fact]
    public void QuantilesFromSamples_FollowTheSameRule()
    {
        var samples = Enumerable.Range(0, 101).Select(i => new Tensor<double>(new[] { (double)i }, new[] { 1 })).ToList();
        var forecast = new QuantileForecastResult<double>(samples, new[] { 0.1, 0.5, 0.9 });

        var (low, high) = forecast.GetPredictionInterval(0.4);

        Assert.Equal(30.0, low[0], 10);
        Assert.Equal(70.0, high[0], 10);
        Assert.Throws<ArgumentOutOfRangeException>(() => forecast.GetPredictionInterval(0.95));
    }
}
