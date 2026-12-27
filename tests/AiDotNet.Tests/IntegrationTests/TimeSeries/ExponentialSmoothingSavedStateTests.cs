using System;
using System.Collections.Generic;
using System.Linq;
using System.Reflection;
using AiDotNet.Enums;
using AiDotNet.Models.Options;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.TimeSeries;
using Xunit;

namespace AiDotNet.Tests.IntegrationTests.TimeSeries;

/// <summary>
/// A smoothing model saved by an earlier version holds the state after its training series instead of the series, and
/// other setting names. It keeps forecasting from that state. The expected values are the smoothing equations written
/// out here (Hyndman et al., "Forecasting with Exponential Smoothing", 2008, table 2.1).
/// </summary>
public class ExponentialSmoothingSavedStateTests
{
    private const int N = 72;

    private static double[] Series()
    {
        var random = new Random(23);
        return Enumerable.Range(0, N).Select(t => (100.0 + t) * (1.0 + 0.2 * Math.Sin(Math.PI * t / 6.0)) + random.NextDouble()).ToArray();
    }

    private static Matrix<double> Times(int start, int rows)
    {
        var x = new Matrix<double>(rows, 1);
        for (int t = 0; t < rows; t++) x[t, 0] = start + t;
        return x;
    }

    private static void Set(object model, string field, object value)
    {
        FieldInfo info = model.GetType().GetField(field, BindingFlags.Instance | BindingFlags.NonPublic)
            ?? throw new InvalidOperationException($"{model.GetType().Name} has no field {field}.");
        info.SetValue(model, value);
    }

    [Theory]
    [InlineData(TrendComponent.Additive, SeasonalComponent.Multiplicative)]
    [InlineData(TrendComponent.Additive, SeasonalComponent.Additive)]
    [InlineData(TrendComponent.None, SeasonalComponent.Multiplicative)]
    [InlineData(TrendComponent.Additive, null)]
    [InlineData(TrendComponent.None, null)]
    public void A_model_with_only_the_saved_state_forecasts_from_it(TrendComponent trendComponent, SeasonalComponent? seasonality)
    {
        double[] y = Series();
        int period = seasonality is null ? 0 : 12;
        bool additive = seasonality == SeasonalComponent.Additive;
        var options = new ExponentialSmoothingOptions<double>
        {
            TrendComponent = trendComponent, Seasonality = seasonality, SeasonalPeriod = period, FitHorizon = 12,
        };
        var saved = new ExponentialSmoothingModel<double>(options);
        saved.Train(Times(0, N), new Vector<double>(y));
        Dictionary<string, object> info = saved.GetModelMetadata().AdditionalInfo;
        double alpha = (double)info["Alpha"], beta = (double)info["Beta"], gamma = (double)info["Gamma"];
        double[] initial = Assert.IsType<Vector<double>>(info["InitialValues"]).ToArray();

        double level = initial[0], trend = initial[1];
        double[] season = initial.Skip(2).ToArray();
        var fitted = new double[N];
        double Joined(double value, int t) => period == 0 ? value : additive ? value + season[t % period] : value * season[t % period];
        for (int t = 0; t < N; t++)
        {
            double expected = level + trend;
            fitted[t] = Joined(expected, t);
            double plain = period == 0 ? y[t] : additive ? y[t] - season[t % period] : y[t] / season[t % period];
            double next = alpha * plain + (1.0 - alpha) * expected;
            if (period > 0)
            {
                double share = additive ? y[t] - expected : y[t] / expected;
                season[t % period] = gamma * share + (1.0 - gamma) * season[t % period];
            }

            if (trendComponent != TrendComponent.None) trend = beta * (next - level) + (1.0 - beta) * trend;
            level = next;
        }

        Set(saved, "_trainingSeries", Vector<double>.Empty());
        Set(saved, "_trainingLength", N);
        Set(saved, "_trainedLevel", level);
        Set(saved, "_trainedTrend", trend);
        Set(saved, "_trainedSeasonalFactors", new Vector<double>((double[])season.Clone()));
        Set(saved, "_fittedValues", new Vector<double>(fitted));
        // The settings of that version have other names, so the file tells nothing under these.
        (options.TrendComponent, options.Seasonality, options.SeasonalPeriod) = (TrendComponent.None, null, 0);

        var loaded = new ExponentialSmoothingModel<double>(new ExponentialSmoothingOptions<double>());
        loaded.Deserialize(saved.Serialize());
        double[] ahead = loaded.Predict(Times(N, 15)).ToArray();
        double[] afterHistory = loaded.Forecast(new Vector<double>(y), 15).ToArray();
        for (int h = 0; h < 15; h++)
        {
            double expected = Joined(level + (h + 1) * trend, N + h);
            Assert.Equal(expected, ahead[h], 8);
            Assert.Equal(expected, afterHistory[h], 8);
        }

        double[] inside = loaded.Predict(Times(0, N)).ToArray();
        for (int t = 0; t < N; t++) Assert.Equal(fitted[t], inside[t], 8);
        Assert.Equal(period, loaded.GetModelMetadata().AdditionalInfo["SeasonalPeriod"]);
        Assert.Contains("train the model again", Assert.Throws<InvalidOperationException>(() => loaded.PredictWithIntervals(Times(N, 3))).Message);

        // Training it again gives an ordinary model.
        loaded.Train(Times(0, N), new Vector<double>(y));
        loaded.PredictWithIntervals(Times(N, 3));
    }

    // An earlier version wrote Seasonality = Auto and SeasonalPeriod = 0 for a model without a season, and named its trend
    // setting UseTrend.
    [Theory]
    [InlineData(TrendComponent.Additive, 12)]
    [InlineData(TrendComponent.None, 12)]
    [InlineData(TrendComponent.Additive, 0)]
    [InlineData(TrendComponent.None, 0)]
    public void A_loaded_model_is_trained_further_with_the_trend_and_the_season_it_had(TrendComponent trendComponent, int period)
    {
        double[] y = Series();
        ExponentialSmoothingOptions<double> Settings() => new()
        {
            TrendComponent = trendComponent, Seasonality = period > 0 ? SeasonalComponent.Auto : null, SeasonalPeriod = period,
        };
        var fresh = new ExponentialSmoothingModel<double>(Settings());
        fresh.Train(Times(0, N), new Vector<double>(y));
        ExponentialSmoothingOptions<double> options = Settings();
        var saved = new ExponentialSmoothingModel<double>(options);
        saved.Train(Times(0, N), new Vector<double>(y));
        Set(saved, "_trainingSeries", Vector<double>.Empty());
        Set(saved, "_trainingLength", N);
        Set(saved, "_trainedLevel", y[^1]);
        Set(saved, "_trainedTrend", trendComponent == TrendComponent.None ? 0.0 : 1.0);
        Set(saved, "_trainedSeasonalFactors", new Vector<double>(Enumerable.Repeat(1.0, period).ToArray()));
        Set(saved, "_fittedValues", new Vector<double>(y));
        options.Seasonality = SeasonalComponent.Auto;
        byte[] old = ArimaSavedRecursionTests.Without(saved.Serialize(), "TrendComponent", "ExponentialSmoothingModel.Settings");

        var loaded = new ExponentialSmoothingModel<double>(new ExponentialSmoothingOptions<double>());
        loaded.Deserialize(old);
        var again = new ExponentialSmoothingModel<double>(new ExponentialSmoothingOptions<double>());
        again.Deserialize(loaded.Serialize());
        foreach (ExponentialSmoothingModel<double> each in new[] { loaded, again })
        {
            each.Train(Times(0, N), new Vector<double>(y));
            double[] expected = fresh.Forecast(new Vector<double>(y), 15).ToArray(), actual = each.Forecast(new Vector<double>(y), 15).ToArray();
            for (int h = 0; h < 15; h++) Assert.Equal(expected[h], actual[h], 9);
        }
    }

    [Fact]
    public void An_unset_fit_horizon_of_an_earlier_version_stays_one_season()
    {
        var options = new ExponentialSmoothingOptions<double> { SeasonalPeriod = 12, FitHorizon = 0 };
        ((AiDotNet.Models.ISavedOptionsUpgrade)options).UpgradeSaved(new[] { "FitHorizon", "SeasonalPeriod", "UseSeasonal", "UseTrend" });
        Assert.Equal(12, options.FitHorizon);

        var current = new ExponentialSmoothingOptions<double> { SeasonalPeriod = 12 };
        ((AiDotNet.Models.ISavedOptionsUpgrade)current).UpgradeSaved(new[] { "FitHorizon", "SeasonalPeriod", "TrendComponent" });
        Assert.Equal(1, current.FitHorizon);
    }
}
