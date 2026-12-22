using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text.Json;
using System.Threading.Tasks;
using AiDotNet.Enums;
using AiDotNet.Models.Options;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.TimeSeries;
using Xunit;

namespace AiDotNet.Tests.IntegrationTests.TimeSeries;

/// <summary>
/// Every form of exponential smoothing against statsmodels 0.15.0 at the optimum of its objective. The values are written
/// by <c>scripts/reference-fixtures/exponential_smoothing.py</c>, whose header says which statsmodels class each comes from.
/// </summary>
public class ExponentialSmoothingReferenceTests
{
    private static readonly Lazy<Dictionary<string, JsonElement>> Cases = new(() =>
    {
        string path = Path.Combine(
            AppContext.BaseDirectory, "ModelFamilyTests", "TimeSeries", "ReferenceData", "exponential_smoothing_reference.json");
        using JsonDocument document = JsonDocument.Parse(File.ReadAllText(path));
        return document.RootElement.Clone().GetProperty("cases").EnumerateArray()
            .ToDictionary(c => c.GetProperty("name").GetString() ?? string.Empty);
    });

    public static IEnumerable<object[]> Names() => Cases.Value.Keys.Select(name => new object[] { name });

    private static double[] Values(JsonElement c, string name)
        => c.GetProperty(name).EnumerateArray().Select(value => value.GetDouble()).ToArray();

    private static ExponentialSmoothingOptions<T> OptionsFor<T>(JsonElement c)
    {
        JsonElement lambda = c.GetProperty("boxcox_given");
        return new ExponentialSmoothingOptions<T>
        {
            TrendComponent = c.GetProperty("trend").GetString() switch
            {
                "add" => TrendComponent.Additive,
                "mul" => TrendComponent.Multiplicative,
                _ => TrendComponent.None,
            },
            DampedTrend = c.GetProperty("damped").GetBoolean(),
            Seasonality = c.GetProperty("seasonal").GetString() switch
            {
                "add" => SeasonalComponent.Additive,
                "mul" => SeasonalComponent.Multiplicative,
                _ => (SeasonalComponent?)null,
            },
            SeasonalPeriod = c.GetProperty("period").GetInt32(),
            UseBoxCox = c.GetProperty("boxcox").GetBoolean(),
            BoxCoxLambda = lambda.ValueKind == JsonValueKind.Number ? lambda.GetDouble() : (double?)null,
        };
    }

    private static Matrix<T> Times<T>(int first, int count, Func<double, T> convert)
    {
        var times = new Matrix<T>(count, 1);
        for (int i = 0; i < count; i++) times[i, 0] = convert(first + i);
        return times;
    }

    private static ExponentialSmoothingModel<double> Train(ExponentialSmoothingOptions<double> options, double[] y)
    {
        var model = new ExponentialSmoothingModel<double>(options);
        model.Train(Times(0, y.Length, value => value), new Vector<double>(y));
        return model;
    }

    private static void AssertClose(double[] expected, double[] actual, double tolerance, string what)
    {
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++)
        {
            Assert.True(Math.Abs(expected[i] - actual[i]) <= tolerance, $"{what}[{i}]: expected {expected[i]}, got {actual[i]}.");
        }
    }

    [Theory]
    [MemberData(nameof(Names))]
    public void Fit_forecast_intervals_and_criteria_are_statsmodels(string name)
    {
        JsonElement c = Cases.Value[name];
        double[] y = Values(c, "series");
        double tolerance = 1e-5 * (y.Max() - y.Min());
        var model = Train(OptionsFor<double>(c), y);

        double[] forecast = Values(c, "forecast");
        Matrix<double> future = Times(y.Length, forecast.Length, value => value);
        AssertClose(forecast, model.Predict(future).ToArray(), tolerance, "forecast");
        AssertClose(Values(c, "fitted"), model.Predict(Times(0, y.Length, value => value)).ToArray(), tolerance, "fitted");

        TimeSeriesFitStatistics statistics = model.GetFitStatistics();
        Assert.Equal(c.GetProperty("aic").GetDouble(), statistics.Aic, 5);
        Assert.Equal(c.GetProperty("aicc").GetDouble(), statistics.Aicc, 5);
        Assert.Equal(c.GetProperty("bic").GetDouble(), statistics.Bic, 5);
        Assert.True(double.IsNaN(statistics.Hqic));

        var (predictions, lower, upper) = model.PredictWithIntervals(future, 0.95);
        AssertClose(forecast, predictions.ToArray(), tolerance, "interval centre");
        if (c.TryGetProperty("lower95", out _))
        {
            AssertClose(Values(c, "lower95"), lower.ToArray(), tolerance, "lower");
            AssertClose(Values(c, "upper95"), upper.ToArray(), tolerance, "upper");
        }
        else
        {
            for (int h = 0; h < forecast.Length; h++) Assert.InRange(forecast[h], lower[h], upper[h]);
        }
    }

    [Theory]
    [MemberData(nameof(Names))]
    public void Saved_and_cloned_models_give_the_same_forecasts_and_intervals(string name)
    {
        JsonElement c = Cases.Value[name];
        double[] y = Values(c, "series");
        var model = Train(OptionsFor<double>(c), y);
        Matrix<double> future = Times(y.Length, 24, value => value);
        var expected = model.PredictWithIntervals(future, 0.8);

        // The file carries the options too: the model it is loaded into has the defaults.
        var loaded = new ExponentialSmoothingModel<double>();
        loaded.Deserialize(model.Serialize());
        var clone = Assert.IsType<ExponentialSmoothingModel<double>>(model.DeepCopy());

        foreach (ExponentialSmoothingModel<double> copy in new[] { loaded, clone })
        {
            var actual = copy.PredictWithIntervals(future, 0.8);
            Assert.Equal(expected.Predictions.ToArray(), actual.Predictions.ToArray());
            Assert.Equal(expected.LowerBound.ToArray(), actual.LowerBound.ToArray());
            Assert.Equal(expected.UpperBound.ToArray(), actual.UpperBound.ToArray());
        }
    }

    [Theory]
    [MemberData(nameof(Names))]
    public void Float_forecasts_are_statsmodels(string name)
    {
        JsonElement c = Cases.Value[name];
        double[] y = Values(c, "series");
        var model = new ExponentialSmoothingModel<float>(OptionsFor<float>(c));
        model.Train(Times(0, y.Length, value => (float)value), new Vector<float>(Array.ConvertAll(y, value => (float)value)));

        double[] forecast = Values(c, "forecast");
        double[] actual = model.Predict(Times(y.Length, forecast.Length, value => (float)value)).ToArray().Select(value => (double)value).ToArray();
        AssertClose(forecast, actual, 1e-3 * (y.Max() - y.Min()), "forecast");
    }

    [Fact]
    public void Default_model_is_simple_exponential_smoothing()
    {
        JsonElement c = Cases.Value["airline trend=none damped=False season=none"];
        double[] y = Values(c, "series");
        var model = Train(new ExponentialSmoothingOptions<double>(), y);

        AssertClose(Values(c, "forecast"), model.Predict(Times(y.Length, 24, value => value)).ToArray(), 1e-3, "forecast");
    }

    [Fact]
    public void Changed_parameters_change_forecast_history_and_statistics_together()
    {
        JsonElement c = Cases.Value["airline trend=add damped=False season=none"];
        double[] y = Values(c, "series");
        var model = Train(OptionsFor<double>(c), y);
        Vector<double> parameters = model.GetParameters();
        Assert.Equal(6, parameters.Length);
        parameters[0] = 0.4;

        model.SetParameters(parameters);

        // The recursion by hand with the new alpha: the forecast starts from the level it leaves, not a stored one.
        double beta = parameters[1], level = parameters[3], trend = parameters[4], squares = 0.0;
        foreach (double value in y)
        {
            double predicted = level + trend, next = 0.4 * value + 0.6 * predicted;
            squares += (value - predicted) * (value - predicted);
            trend = beta * (next - level) + (1.0 - beta) * trend;
            level = next;
        }

        double[] expected = Enumerable.Range(1, 12).Select(h => level + h * trend).ToArray();
        AssertClose(expected, model.Predict(Times(y.Length, 12, value => value)).ToArray(), 1e-8, "forecast");
        AssertClose(expected, model.Forecast(new Vector<double>(y), 12).ToArray(), 1e-8, "history forecast");
        Assert.Equal(y.Length * Math.Log(squares / y.Length) + 8.0, model.GetFitStatistics().Aic, 6);
    }

    [Theory]
    [InlineData(double.NaN)]
    [InlineData(double.PositiveInfinity)]
    public void A_missing_value_is_refused_with_its_position(double missing)
    {
        double[] y = Enumerable.Range(0, 40).Select(t => 10.0 + t).ToArray();
        y[7] = missing;

        var error = Assert.Throws<ArgumentException>(() => Train(new ExponentialSmoothingOptions<double>(), y));

        Assert.Contains("index 7", error.Message);
    }

    [Fact]
    public void Options_that_do_not_fit_together_or_the_series_are_refused()
    {
        double[] y = Enumerable.Range(0, 40).Select(t => t - 5.0).ToArray();
        foreach (var options in new[]
        {
            new ExponentialSmoothingOptions<double> { TrendComponent = TrendComponent.Multiplicative },
            new ExponentialSmoothingOptions<double> { Seasonality = SeasonalComponent.Multiplicative, SeasonalPeriod = 4 },
            new ExponentialSmoothingOptions<double> { UseBoxCox = true },
            new ExponentialSmoothingOptions<double> { DampedTrend = true },
            new ExponentialSmoothingOptions<double> { Seasonality = SeasonalComponent.Additive },
        })
        {
            Assert.Throws<ArgumentException>(() => Train(options, y));
        }
    }

    [Theory]
    [InlineData(0.0)]
    [InlineData(1.0)]
    [InlineData(double.NaN)]
    public void A_confidence_outside_zero_to_one_is_refused(double confidence)
    {
        var model = Train(new ExponentialSmoothingOptions<double>(), Enumerable.Range(0, 40).Select(t => 10.0 + t % 5).ToArray());

        Assert.Throws<ArgumentOutOfRangeException>(() => model.PredictWithIntervals(Times(40, 3, value => value), confidence));
    }

    [Fact]
    public void Intervals_hold_the_share_of_future_values_they_promise()
    {
        // 300 local-level series (alpha 0.3, unit errors): the 80% range of each step should hold about 80% of the futures.
        const int n = 200, steps = 5, runs = 300;
        var random = new Random(11);
        double Noise() => Math.Sqrt(-2.0 * Math.Log(1.0 - random.NextDouble())) * Math.Cos(2.0 * Math.PI * random.NextDouble());
        int inside = 0;
        for (int run = 0; run < runs; run++)
        {
            double level = 50.0;
            var all = new double[n + steps];
            for (int t = 0; t < all.Length; t++)
            {
                double error = Noise();
                all[t] = level + error;
                level += 0.3 * error;
            }

            var model = Train(new ExponentialSmoothingOptions<double>(), all.Take(n).ToArray());
            var (_, lower, upper) = model.PredictWithIntervals(Times(n, steps, value => value), 0.8);
            for (int h = 0; h < steps; h++) if (all[n + h] >= lower[h] && all[n + h] <= upper[h]) inside++;
        }

        Assert.InRange(inside / (double)(runs * steps), 0.75, 0.85);
    }

    [Fact]
    public async Task The_builder_gives_the_models_own_forecast()
    {
        JsonElement c = Cases.Value["airline trend=add damped=False season=mul"];
        double[] y = Values(c, "series");
        Matrix<double> times = Times(0, y.Length, value => value), future = Times(y.Length, 24, value => value);

        var result = await new AiModelBuilder<double, Matrix<double>, Vector<double>>()
            .ConfigureModel(new ExponentialSmoothingModel<double>(OptionsFor<double>(c)))
            .ConfigureDataLoader(AiDotNet.Data.Loaders.DataLoaders.FromMatrixVector(times, new Vector<double>(y)))
            .BuildAsync();

        // The builder may hold out the end of the series, so it is compared with itself: finite, and the same once reloaded.
        double[] forecast = result.Predict(future).ToArray();
        Assert.All(forecast, value => Assert.False(double.IsNaN(value) || double.IsInfinity(value)));
        Assert.True(forecast.Distinct().Count() > 1);
        var restored = new AiDotNet.Models.Results.AiModelResult<double, Matrix<double>, Vector<double>>();
        restored.Deserialize(result.Serialize());
        Assert.Equal(forecast, restored.Predict(future).ToArray());
    }
}
