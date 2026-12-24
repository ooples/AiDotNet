using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text.Json;
using System.Threading.Tasks;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.TimeSeries;
using Xunit;

namespace AiDotNet.Tests.IntegrationTests.TimeSeries;

/// <summary>
/// ARIMA and SARIMA against statsmodels 0.15.0's <c>ARIMA</c> and <c>SARIMAX</c> at the maximum of their likelihood. The
/// values are written by <c>scripts/reference-fixtures/arima.py</c>.
/// </summary>
/// <remarks>
/// statsmodels' <c>fit()</c> stops after 50 iterations, for (1,1,1)(1,0,1,12) on the airline data at a log-likelihood of 206.85
/// where 207.48 can be reached. The references are that same model at the higher likelihood, so a fit as good as statsmodels'
/// own is not enough to pass.
/// </remarks>
public class ArimaReferenceTests
{
    // In units of the innovations' standard deviation.
    private const double Tolerance = 2e-3;

    private static readonly Lazy<Dictionary<string, JsonElement>> Cases = new(() =>
    {
        string path = Path.Combine(AppContext.BaseDirectory, "ModelFamilyTests", "TimeSeries", "ReferenceData", "arima_reference.json");
        using JsonDocument document = JsonDocument.Parse(File.ReadAllText(path));
        return document.RootElement.Clone().GetProperty("cases").EnumerateArray()
            .ToDictionary(c => c.GetProperty("name").GetString() ?? string.Empty);
    });

    public static IEnumerable<object[]> Names() => Cases.Value.Keys.Select(name => new object[] { name });

    private static double[] Values(JsonElement c, string name)
        => c.GetProperty(name).EnumerateArray().Select(value => value.ValueKind == JsonValueKind.Null ? double.NaN : value.GetDouble()).ToArray();

    private static double[][] Regressors(JsonElement c)
        => c.GetProperty("exog").ValueKind == JsonValueKind.Null
            ? Array.Empty<double[]>()
            : c.GetProperty("exog").EnumerateArray().Select(column => column.EnumerateArray().Select(value => value.GetDouble()).ToArray()).ToArray();

    private static TimeSeriesModelBase<T> ModelFor<T>(JsonElement c)
    {
        int[] order = c.GetProperty("order").EnumerateArray().Select(value => value.GetInt32()).ToArray();
        int[] seasonal = c.GetProperty("seasonal").EnumerateArray().Select(value => value.GetInt32()).ToArray();
        int exogenous = Regressors(c).Length;
        AutoRegressiveTrend trend = c.GetProperty("trend").GetString() switch
        {
            "default" => AutoRegressiveTrend.Auto,
            "n" => AutoRegressiveTrend.None,
            "c" => AutoRegressiveTrend.Constant,
            _ => AutoRegressiveTrend.ConstantAndLinear,
        };
        if (c.GetProperty("model").GetString() == "ARIMA")
        {
            return new ARIMAModel<T>(new ARIMAOptions<T>
            {
                P = order[0], D = order[1], Q = order[2],
                SeasonalP = seasonal[0], SeasonalD = seasonal[1], SeasonalQ = seasonal[2], SeasonalPeriod = seasonal[3],
                Trend = trend, ExogenousCount = exogenous,
            });
        }

        return new SARIMAModel<T>(new SARIMAOptions<T>
        {
            P = order[0], D = order[1], Q = order[2],
            SeasonalP = seasonal[0], SeasonalD = seasonal[1], SeasonalQ = seasonal[2], SeasonalPeriod = seasonal[3],
            Trend = trend, ExogenousCount = exogenous,
        });
    }

    private static (Vector<T> Predictions, Vector<T> LowerBound, Vector<T> UpperBound) Intervals<T>(
        TimeSeriesModelBase<T> model, Matrix<T> input, double confidence)
        => model is ARIMAModel<T> arima
            ? arima.PredictWithIntervals(input, confidence)
            : Assert.IsType<SARIMAModel<T>>(model).PredictWithIntervals(input, confidence);

    private static TimeSeriesFitStatistics Statistics(TimeSeriesModelBase<double> model)
        => model is ARIMAModel<double> arima ? arima.GetFitStatistics() : Assert.IsType<SARIMAModel<double>>(model).GetFitStatistics();

    // The time in the first column, then the regressors at that time.
    private static Matrix<T> Input<T>(int first, int count, double[][] regressors, Func<double, T> convert)
    {
        var input = new Matrix<T>(count, regressors.Length + 1);
        for (int i = 0; i < count; i++)
        {
            input[i, 0] = convert(first + i);
            for (int k = 0; k < regressors.Length; k++) input[i, k + 1] = convert(regressors[k][first + i]);
        }

        return input;
    }

    private static Matrix<double> Times(int first, int count) => Input(first, count, Array.Empty<double[]>(), value => value);

    private static TimeSeriesModelBase<double> Trained(JsonElement c)
    {
        double[] y = Values(c, "series");
        TimeSeriesModelBase<double> model = ModelFor<double>(c);
        model.Train(Input(0, y.Length, Regressors(c), value => value), new Vector<double>(y));
        return model;
    }

    // The width of the one-step 95% interval is 2 * 1.96 standard deviations of the innovations.
    private static double Scale(JsonElement c) => (Values(c, "upper95")[0] - Values(c, "lower95")[0]) / (2.0 * 1.959964);

    private static void AssertClose(double[] expected, double[] actual, double tolerance, string what)
    {
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++)
        {
            Assert.True(Math.Abs(expected[i] - actual[i]) <= tolerance, $"{what}[{i}]: expected {expected[i]}, got {actual[i]}.");
        }
    }

    // An AR(1) around 20 with independent normal shocks of variance 1.
    private static double[] AutoRegression(int length, double phi, int seed)
    {
        var random = new Random(seed);
        var y = new double[length];
        double deviation = 0.0;
        for (int t = 0; t < length; t++)
        {
            double shock = Math.Sqrt(-2.0 * Math.Log(1.0 - random.NextDouble())) * Math.Cos(2.0 * Math.PI * random.NextDouble());
            deviation = phi * deviation + shock;
            y[t] = 20.0 + deviation;
        }

        return y;
    }

    [Theory]
    [MemberData(nameof(Names))]
    public void Fit_forecast_intervals_and_criteria_are_statsmodels(string name)
    {
        JsonElement c = Cases.Value[name];
        double[] y = Values(c, "series"), forecast = Values(c, "forecast");
        double tolerance = Tolerance * Scale(c);
        double[][] regressors = Regressors(c);
        TimeSeriesModelBase<double> model = Trained(c);

        Matrix<double> future = Input(y.Length, forecast.Length, regressors, value => value);
        AssertClose(forecast, model.Predict(future).ToArray(), tolerance, "forecast");
        AssertClose(Values(c, "fitted"), model.Predict(Input(0, y.Length, regressors, value => value)).ToArray(), tolerance, "fitted");
        var (_, lower, upper) = Intervals(model, future, 0.95);
        AssertClose(Values(c, "lower95"), lower.ToArray(), tolerance, "lower");
        AssertClose(Values(c, "upper95"), upper.ToArray(), tolerance, "upper");

        TimeSeriesFitStatistics statistics = Statistics(model);
        AssertClose(
            new[] { "llf", "aic", "aicc", "bic", "hqic" }.Select(key => c.GetProperty(key).GetDouble()).ToArray(),
            new[] { statistics.LogLikelihood, statistics.Aic, statistics.Aicc, statistics.Bic, statistics.Hqic }, 1e-4, "criterion");
    }

    [Theory]
    [MemberData(nameof(Names))]
    public void Saved_and_cloned_models_give_the_same_forecasts_and_intervals(string name)
    {
        JsonElement c = Cases.Value[name];
        double[] y = Values(c, "series");
        TimeSeriesModelBase<double> model = Trained(c);
        Matrix<double> future = Input(y.Length, 24, Regressors(c), value => value);
        var expected = Intervals(model, future, 0.8);

        // The file carries the options too: the model it is loaded into has the defaults.
        TimeSeriesModelBase<double> loaded = model is ARIMAModel<double> ? new ARIMAModel<double>() : new SARIMAModel<double>();
        loaded.Deserialize(model.Serialize());
        var clone = Assert.IsAssignableFrom<TimeSeriesModelBase<double>>(model.DeepCopy());

        foreach (TimeSeriesModelBase<double> copy in new[] { loaded, clone })
        {
            var actual = Intervals(copy, future, 0.8);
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
        double[] y = Values(c, "series"), forecast = Values(c, "forecast");
        double[][] regressors = Regressors(c);
        TimeSeriesModelBase<float> model = ModelFor<float>(c);
        model.Train(Input(0, y.Length, regressors, value => (float)value), new Vector<float>(Array.ConvertAll(y, value => (float)value)));

        double[] actual = model.Predict(Input(y.Length, forecast.Length, regressors, value => (float)value))
            .ToArray().Select(value => (double)value).ToArray();
        AssertClose(forecast, actual, 2e-2 * Scale(c), "forecast");
    }

    [Fact]
    public void Default_arima_forecasts_the_mean()
    {
        double[] y = AutoRegression(60, 0.5, 1);
        var model = new ARIMAModel<double>();
        model.Train(Times(0, y.Length), new Vector<double>(y));

        Assert.All(model.Predict(Times(60, 5)).ToArray(), value => Assert.Equal(y.Average(), value, 9));
    }

    [Fact]
    public void Default_sarima_is_an_autoregression_of_order_one_without_a_constant()
    {
        double[] y = AutoRegression(60, 0.5, 1);
        var model = new SARIMAModel<double>();
        model.Train(Times(0, y.Length), new Vector<double>(y));

        double phi = Assert.Single(model.GetARParameters().ToArray());
        double[] expected = Enumerable.Range(1, 5).Select(h => Math.Pow(phi, h) * y[59]).ToArray();
        AssertClose(expected, model.Predict(Times(60, 5)).ToArray(), 1e-9, "forecast");
    }

    [Fact]
    public void Changed_coefficients_change_forecast_and_history_forecast_together()
    {
        double[] y = AutoRegression(120, 0.5, 3);
        var model = new ARIMAModel<double>(new ARIMAOptions<double> { P = 1 });
        model.Train(Times(0, y.Length), new Vector<double>(y));
        double before = model.Predict(Times(120, 1))[0];

        // The coefficient, then the mean.
        model.SetParameters(new Vector<double>(new[] { 0.9, 18.0 }));

        double[] expected = Enumerable.Range(1, 6).Select(h => 18.0 + Math.Pow(0.9, h) * (y[119] - 18.0)).ToArray();
        double[] actual = model.Predict(Times(120, 6)).ToArray();
        Assert.NotEqual(before, actual[0]);
        AssertClose(expected, actual, 1e-9, "forecast");
        AssertClose(expected, model.Forecast(new Vector<double>(y), 6).ToArray(), 1e-9, "history forecast");
        Assert.Equal(0.1 * 18.0 + 0.9 * 7.0, model.PredictSingle(new Vector<double>(new[] { 7.0 })), 9);
    }

    [Fact]
    public void Sarima_single_step_includes_the_product_of_regular_and_seasonal_terms()
    {
        double[] y = AutoRegression(120, 0.5, 4);
        var model = new SARIMAModel<double>(new SARIMAOptions<double> { P = 1, Q = 1, SeasonalP = 1, SeasonalQ = 1, SeasonalPeriod = 2 });
        model.Train(Times(0, y.Length), new Vector<double>(y));
        model.SetParameters(new Vector<double>(new[] { 0.5, 0.3, 0.4, 0.2 }));

        // (1 - 0.5 L)(1 - 0.4 L^2) y = (1 + 0.3 L)(1 + 0.2 L^2) e: three values, then three errors, each newest first.
        double expected = 0.5 * 10 + 0.4 * 20 - 0.5 * 0.4 * 30 + 0.3 * 1 + 0.2 * 2 + 0.3 * 0.2 * 3;
        Assert.Equal(expected, model.PredictSingle(new Vector<double>(new[] { 10.0, 20.0, 30.0, 1.0, 2.0, 3.0 })), 9);
    }

    [Fact]
    public void A_missing_value_is_stepped_over_and_never_scored_as_an_anomaly()
    {
        double[] y = AutoRegression(150, 0.7, 5);
        y[60] = double.NaN;
        y[100] += 12.0;
        var model = new ARIMAModel<double>(new ARIMAOptions<double> { P = 1, EnableAnomalyDetection = true });
        model.Train(Times(0, y.Length), new Vector<double>(y));

        bool[] anomalies = model.DetectAnomalies(new Vector<double>(y));

        Assert.False(double.IsNaN(model.GetAnomalyThreshold()));
        Assert.True(anomalies[100]);
        Assert.False(anomalies[60]);
        Assert.InRange(model.Predict(Times(60, 1))[0], 15.0, 25.0);
    }

    [Fact]
    public void Regressors_must_be_complete_and_known_for_every_step_of_a_forecast()
    {
        const int n = 80;
        double[] y = AutoRegression(n, 0.5, 6);
        double[][] driver = { Enumerable.Range(0, n + 10).Select(t => Math.Sin(0.4 * t)).ToArray() };
        for (int t = 0; t < n; t++) y[t] += 5.0 * driver[0][t];
        var options = new ARIMAOptions<double> { P = 1, ExogenousCount = 1 };
        var model = new ARIMAModel<double>(options);
        model.Train(Input(0, n, driver, value => value), new Vector<double>(y));

        // Steps 1 to 10 are given out of order: each takes its own regressor. Without step 1 the rest cannot be reached.
        Matrix<double> future = Input(n, 10, driver, value => value), reversed = new(10, 2);
        for (int i = 0; i < 10; i++) reversed.SetRow(i, future.GetRow(9 - i));
        Assert.Equal(Enumerable.Reverse(model.Predict(future).ToArray()), model.Predict(reversed).ToArray());
        Assert.Throws<ArgumentException>(() => model.Predict(future.GetSubMatrix(1, 0, 9, 2)));
        Assert.Throws<ArgumentException>(() => model.Predict(Times(n, 3)));
        Assert.Throws<InvalidOperationException>(() => model.Forecast(new Vector<double>(y), 3));

        Matrix<double> gap = Input(0, n, driver, value => value);
        gap[7, 1] = double.NaN;
        var error = Assert.Throws<ArgumentException>(() => new ARIMAModel<double>(options).Train(gap, new Vector<double>(y)));
        Assert.Contains("row 7", error.Message);
    }

    [Fact]
    public void Settings_that_contradict_each_other_are_refused()
    {
        var y = new Vector<double>(AutoRegression(60, 0.5, 7));
        foreach (var options in new[]
        {
            new ARIMAOptions<double> { D = 1, Trend = AutoRegressiveTrend.Constant },
            new ARIMAOptions<double> { D = 2, Trend = AutoRegressiveTrend.ConstantAndLinear },
            new ARIMAOptions<double> { SeasonalP = 1 },
            new ARIMAOptions<double> { P = -1 },
            new ARIMAOptions<double> { ExogenousCount = 1 },
        })
        {
            Assert.Throws<ArgumentException>(() => new ARIMAModel<double>(options).Train(Times(0, y.Length), y));
        }

        Assert.Throws<ArgumentException>(
            () => new SARIMAModel<double>(new SARIMAOptions<double> { SeasonalQ = 1 }).Train(Times(0, y.Length), y));
        Assert.Throws<ArgumentException>(
            () => new ARIMAModel<double>().Train(Times(0, 20), new Vector<double>(Enumerable.Repeat(double.NaN, 20).ToArray())));
    }

    [Fact]
    public void Intervals_hold_the_share_of_future_values_they_promise()
    {
        const int n = 200, steps = 5, runs = 300;
        int inside = 0;
        for (int run = 0; run < runs; run++)
        {
            double[] all = AutoRegression(n + steps, 0.6, 1000 + run);
            var model = new ARIMAModel<double>(new ARIMAOptions<double> { P = 1 });
            model.Train(Times(0, n), new Vector<double>(all.Take(n).ToArray()));
            var (_, lower, upper) = model.PredictWithIntervals(Times(n, steps), 0.8);
            for (int h = 0; h < steps; h++) if (all[n + h] >= lower[h] && all[n + h] <= upper[h]) inside++;
        }

        Assert.InRange(inside / (double)(runs * steps), 0.75, 0.85);
    }

    [Fact]
    public void Arima_from_base_options_has_a_drift_only_when_the_trend_asks_for_it()
    {
        // Steps between 0 and 1: one difference, whose mean of about 0.5 is the drift.
        const int n = 200;
        var random = new Random(8);
        var y = new double[n];
        for (int t = 1; t < n; t++) y[t] = y[t - 1] + random.NextDouble();
        ITimeSeriesModel<double> Fitted(AutoRegressiveTrend trend)
        {
            var model = AiDotNet.Factories.TimeSeriesModelFactory<double, Matrix<double>, Vector<double>>.CreateModel(
                TimeSeriesModelType.ARIMA, new TimeSeriesRegressionOptions<double> { Trend = trend });
            model.Train(Times(0, n), new Vector<double>(y));
            return model;
        }

        Vector<double> Terms(ITimeSeriesModel<double> model)
            => Assert.IsType<Vector<double>>(model.GetModelMetadata().AdditionalInfo["RegressionCoefficients"]);

        ITimeSeriesModel<double> drifting = Fitted(AutoRegressiveTrend.ConstantAndLinear);
        Assert.InRange(Assert.Single(Terms(drifting).ToArray()), 0.4, 0.6);
        Vector<double> forecast = drifting.Predict(Times(n, 200));
        Assert.InRange(forecast[199] - forecast[149], 20.0, 30.0);
        Assert.Empty(Terms(Fitted(AutoRegressiveTrend.Auto)).ToArray());
    }

    [Theory]
    [InlineData("ARIMA (0,1,1)(0,1,1,12)")]
    [InlineData("SARIMAX (1,1,1)(1,0,1,12)")]
    public async Task The_builder_gives_the_same_forecast_after_saving_and_loading(string name)
    {
        JsonElement c = Cases.Value[name];
        double[] y = Values(c, "series");

        var result = await new AiModelBuilder<double, Matrix<double>, Vector<double>>()
            .ConfigureModel(ModelFor<double>(c))
            .ConfigureDataLoader(AiDotNet.Data.Loaders.DataLoaders.FromMatrixVector(Times(0, y.Length), new Vector<double>(y)))
            .BuildAsync();

        // The builder may hold out the end of the series, so it is compared with itself: finite, and the same once reloaded.
        double[] forecast = result.Predict(Times(y.Length, 24)).ToArray();
        Assert.All(forecast, value => Assert.False(double.IsNaN(value) || double.IsInfinity(value)));
        Assert.True(forecast.Distinct().Count() > 1);
        var restored = new AiDotNet.Models.Results.AiModelResult<double, Matrix<double>, Vector<double>>();
        restored.Deserialize(result.Serialize());
        Assert.Equal(forecast, restored.Predict(Times(y.Length, 24)).ToArray());
    }

    // Both ways to compute the likelihood of a series with missing values: an unknown per missing value, and a filter that
    // steps over them. They may differ by a constant only where the values do not determine every level.
    [Theory]
    [InlineData(1, 0, 1, 0, 0, 0, 0)]
    [InlineData(2, 1, 1, 0, 0, 0, 0)]
    [InlineData(1, 2, 0, 0, 0, 0, 0)]
    [InlineData(1, 1, 1, 1, 1, 1, 4)]
    [InlineData(0, 0, 2, 0, 1, 0, 3)]
    public void The_likelihood_with_missing_values_is_the_same_in_both_forms(int p, int d, int q, int sp, int sd, int sq, int period)
    {
        const int n = 80;
        double[] y = AutoRegression(n, 0.5, 11);
        for (int t = 1; t < n; t++) y[t] += 0.3 * t;
        foreach (int gap in new[] { 0, 7, 8, 9, 30, 41, 42, 43, 44, 79 }) y[gap] = double.NaN;
        double[][] regressors = { Enumerable.Range(0, n).Select(t => 100.0 + Math.Sin(0.7 * t)).ToArray() };
        var form = new SarimaxForm(p, d, q, sp, sd, sq, period);
        double[] ar = form.Product(new[] { 0.5, -0.2 }.Take(p).ToArray(), new[] { 0.3 }.Take(sp).ToArray(), -1.0);
        double[] ma = form.Product(new[] { 0.4, 0.1 }.Take(q).ToArray(), new[] { -0.3 }.Take(sq).ToArray(), 1.0);
        foreach (int[] intercepts in new[] { Array.Empty<int>(), new[] { 0, 1 } })
        {
            SarimaxLikelihood.Point unknowns = new SarimaxLikelihood(form, y, regressors, intercepts, filterLevels: false).Evaluate(ar, ma);
            SarimaxLikelihood.Point filtered = new SarimaxLikelihood(form, y, regressors, intercepts, filterLevels: true).Evaluate(ar, ma);

            Assert.Equal(1 + intercepts.Length, unknowns.Regression.Length);
            AssertClose(unknowns.Regression, filtered.Regression, 1e-6, "regression");
            Assert.Equal(unknowns.Variance, filtered.Variance, 9);
            Assert.Equal(unknowns.LogLikelihood, filtered.LogLikelihood, 7);
        }
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void A_season_that_is_never_observed_does_not_stop_the_fit(bool filterLevels)
    {
        double[] y = { double.NaN, 1, double.NaN, 4, double.NaN, 2, double.NaN, 8, double.NaN, 5, double.NaN, 9 };
        var form = new SarimaxForm(0, 0, 0, 0, 1, 0, 2);
        var likelihood = new SarimaxLikelihood(form, y, Array.Empty<double[]>(), Array.Empty<int>(), filterLevels);

        // The seasonal differences that are observed: 3, -2, 6, -3 and 4.
        Assert.Equal(5, likelihood.Observed);
        Assert.Equal((9.0 + 4.0 + 36.0 + 9.0 + 16.0) / 5.0, likelihood.Evaluate(new double[1], new double[1]).Variance, 9);

        var model = new SARIMAModel<double>(new SARIMAOptions<double> { P = 0, SeasonalD = 1, SeasonalPeriod = 2 });
        model.Train(Times(0, y.Length), new Vector<double>(y));
        Assert.Equal(14.8, Assert.IsType<double>(model.GetModelMetadata().AdditionalInfo["InnovationVariance"]), 6);
    }

    [Fact]
    public void A_long_series_with_many_missing_values_is_fitted()
    {
        const int n = 20000;
        double[] y = AutoRegression(n, 0.6, 12);
        for (int t = 5; t < n; t += 10) y[t] = double.NaN;
        var model = new ARIMAModel<double>(new ARIMAOptions<double> { P = 1 });
        model.Train(Times(0, n), new Vector<double>(y));

        double[] parameters = model.GetParameters().ToArray();
        Assert.InRange(parameters[0], 0.57, 0.63);
        Assert.InRange(parameters[1], 19.9, 20.1);
    }

    [Fact]
    public void A_series_fitted_without_error_has_an_unbounded_likelihood()
    {
        var model = new ARIMAModel<double>();
        model.Train(Times(0, 4), new Vector<double>(new[] { 2.0, 2.0, 2.0, 2.0 }));

        Assert.Equal(double.PositiveInfinity, model.GetFitStatistics().LogLikelihood);
        Assert.Equal(double.NegativeInfinity, model.GetFitStatistics().Aic);
        Assert.Equal(2.0, model.Predict(Times(4, 1))[0], 9);
    }

    [Fact]
    public void Single_steps_include_a_seasonal_drift_and_refuse_what_the_lags_do_not_give()
    {
        double[] line = Enumerable.Range(1, 20).Select(t => (double)t).ToArray();
        var drift = new ARIMAModel<double>(new ARIMAOptions<double>
        {
            SeasonalD = 1, SeasonalPeriod = 4, Trend = AutoRegressiveTrend.ConstantAndLinear,
        });
        drift.Train(Times(0, 20), new Vector<double>(line));
        Assert.Equal(4.0, drift.PredictSingle(new Vector<double>(0)), 9);

        const int n = 60;
        double[] y = AutoRegression(n, 0.5, 13);
        double[][] driver = { Enumerable.Range(0, n).Select(t => Math.Sin(0.4 * t)).ToArray() };
        var none = new Vector<double>(0);
        var arima = new ARIMAModel<double>(new ARIMAOptions<double> { ExogenousCount = 1 });
        arima.Train(Input(0, n, driver, value => value), new Vector<double>(y));
        Assert.Contains("regressors", Assert.Throws<InvalidOperationException>(() => arima.PredictSingle(none)).Message);
        var sloped = new ARIMAModel<double>(new ARIMAOptions<double> { Trend = AutoRegressiveTrend.ConstantAndLinear });
        sloped.Train(Times(0, n), new Vector<double>(y));
        Assert.Contains("linear trend", Assert.Throws<InvalidOperationException>(() => sloped.PredictSingle(none)).Message);

        var sarima = new SARIMAModel<double>(new SARIMAOptions<double> { P = 0, ExogenousCount = 1 });
        sarima.Train(Input(0, n, driver, value => value), new Vector<double>(y));
        Assert.Contains("regressors", Assert.Throws<InvalidOperationException>(() => sarima.PredictSingle(none)).Message);
        var rising = new SARIMAModel<double>(new SARIMAOptions<double> { P = 0, Trend = AutoRegressiveTrend.ConstantAndLinear });
        rising.Train(Times(0, n), new Vector<double>(y));
        Assert.Contains("linear trend", Assert.Throws<InvalidOperationException>(() => rising.PredictSingle(none)).Message);
    }

    [Fact]
    public void Anomalies_need_a_threshold_from_the_last_fit_or_from_the_caller()
    {
        var y = new Vector<double>(AutoRegression(80, 0.5, 14));
        var model = new ARIMAModel<double>(new ARIMAOptions<double> { P = 1, EnableAnomalyDetection = true });
        var options = Assert.IsType<ARIMAOptions<double>>(model.GetOptions());
        model.Train(Times(0, 80), y);
        Assert.True(model.GetAnomalyThreshold() > 0.0);

        options.EnableAnomalyDetection = false;
        model.Train(Times(0, 80), y);
        options.EnableAnomalyDetection = true;

        Assert.Throws<InvalidOperationException>(() => model.DetectAnomalies(y));
        Assert.Throws<InvalidOperationException>(() => model.DetectAnomaliesDetailed(y));
        Assert.Throws<InvalidOperationException>(() => model.GetAnomalyThreshold());
        model.SetAnomalyThreshold(100.0);
        Assert.DoesNotContain(true, model.DetectAnomalies(y));
    }
}
