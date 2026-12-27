using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Reflection;
using System.Text.Json;
using AiDotNet.Models.Options;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.TimeSeries;
using Xunit;

namespace AiDotNet.Tests.ModelFamilyTests.TimeSeries;

/// <summary>
/// Models whose parts belong to one likelihood, compared with reference fits of that likelihood
/// (scripts/reference-fixtures/timeseries_joint.py). They were fitted one part after the other: TBATS' ARMA errors to what
/// the smoothing left, without reaching the level they forecast, and the constant mean of GARCH as the plain average.
/// </summary>
public class JointEstimationReferenceTests
{
    private static readonly Lazy<JsonElement> Fixture = new(() =>
    {
        string path = Path.Combine(AppContext.BaseDirectory, "ModelFamilyTests", "TimeSeries", "ReferenceData", "joint_estimation_reference.json");
        using JsonDocument document = JsonDocument.Parse(File.ReadAllText(path));
        return document.RootElement.Clone();
    });

    private static double[] Values(JsonElement array) => array.EnumerateArray().Select(value => value.GetDouble()).ToArray();

    private static Matrix<double> Times(int first, int count)
    {
        var times = new Matrix<double>(count, 1);
        for (int t = 0; t < count; t++) times[t, 0] = first + t;
        return times;
    }

    private static double Spread(double[] series)
    {
        double mean = series.Average();
        return Math.Sqrt(series.Average(value => (value - mean) * (value - mean)));
    }

    [Theory]
    [InlineData(0)]
    [InlineData(1)]
    public void Tbats_with_arma_errors_is_that_of_the_tbats_package(int index)
    {
        JsonElement c = Fixture.Value.GetProperty("cases")[index];
        double[] series = Values(c.GetProperty("train"));
        double[] expected = Values(c.GetProperty("forecast"));
        using var model = new TBATSModel<double>(new TBATSModelOptions<double>
        {
            ARMAOrder = 1, SeasonalPeriods = Array.Empty<int>(), MaxIterations = 4000, Tolerance = 1e-10,
        });
        model.Train(Times(0, series.Length), new Vector<double>(series));

        double[] fitted = model.Predict(Times(0, series.Length)).ToArray();
        double squares = series.Zip(fitted, (value, fit) => (value - fit) * (value - fit)).Sum();
        double reference = c.GetProperty("sse").GetDouble();
        // Not above the package's; the billionth is for a search that stops at the same minimum.
        Assert.True(squares <= reference * (1.0 + 1e-9), $"sum of squared innovations {squares:R}, tbats {reference:R}");

        // On the sunspots the package's search stops 0.2% above the fit found here, so the two forecasts differ there.
        double tolerance = 0.01 * Spread(series);
        double[] own = model.Forecast(new Vector<double>(series), expected.Length).ToArray();
        if (squares > reference * (1.0 - 1e-6))
            for (int h = 0; h < expected.Length; h++)
                Assert.True(Math.Abs(expected[h] - own[h]) <= tolerance, $"step {h + 1}: tbats {expected[h]:R}, here {own[h]:R}");

        // With the package's coefficients the recursion gives the package's squares, fitted values and forecast.
        void Set(string field, object value) => (typeof(TBATSModel<double>).GetField(field, BindingFlags.Instance | BindingFlags.NonPublic)
            ?? throw new InvalidOperationException($"TBATSModel has no field {field}.")).SetValue(model, value);
        double Coefficient(string name) => c.GetProperty(name).GetDouble();
        Set("_smoothing", new[] { Coefficient("alpha"), Coefficient("beta") });
        Set("_arCoefficients", new Vector<double>(new[] { Coefficient("ar") }));
        Set("_maCoefficients", new Vector<double>(new[] { Coefficient("ma") }));
        fitted = model.Predict(Times(0, series.Length)).ToArray();
        Assert.Equal(1.0, series.Zip(fitted, (value, fit) => (value - fit) * (value - fit)).Sum() / reference, 10);
        double[] first = Values(c.GetProperty("fitted"));
        for (int t = 0; t < first.Length; t++) Assert.Equal(first[t], fitted[t], 8);
        double[] actual = model.Forecast(new Vector<double>(series), expected.Length).ToArray();
        double[] ahead = model.Predict(Times(series.Length, expected.Length)).ToArray();
        for (int h = 0; h < expected.Length; h++)
        {
            Assert.Equal(expected[h], actual[h], 8);
            Assert.Equal(expected[h], ahead[h], 8);
        }
    }

    [Fact]
    public void Garch_estimates_its_default_constant_mean_with_the_variance()
    {
        JsonElement c = Fixture.Value.GetProperty("garch");
        double[] series = Values(c.GetProperty("train"));
        double[] variance = Values(c.GetProperty("variance"));
        using var model = new GARCHModel<double>();
        model.Train(Times(0, series.Length), new Vector<double>(series));

        // The model's search stops at an improvement of the log-likelihood of 1e-6; the mean's standard error is about 0.28.
        double mean = c.GetProperty("mean").GetDouble();
        double[] forecast = model.Forecast(new Vector<double>(series), variance.Length).ToArray();
        double[] spread = model.ForecastVariance(variance.Length).ToArray();
        for (int h = 0; h < variance.Length; h++)
        {
            Assert.True(Math.Abs(mean - forecast[h]) <= 0.003, $"step {h + 1}: mean {mean:R}, here {forecast[h]:R}");
            Assert.True(Math.Abs(variance[h] - spread[h]) <= 0.01 * variance[h], $"step {h + 1}: variance {variance[h]:R}, here {spread[h]:R}");
        }

        Assert.Equal(forecast[0], model.Predict(Times(series.Length, 1))[0], 9);
    }

    [Fact]
    public void Training_again_on_a_longer_series_transforms_the_whole_series()
    {
        using var model = new SpectralAnalysisModel<double>();
        foreach (int n in new[] { 30, 45 })
        {
            // A cycle of 15: 2 of them in 30 values, 3 in 45, each exactly on a frequency of the series' own length.
            var y = new Vector<double>(Enumerable.Range(0, n).Select(t => 5.0 + Math.Sin(2 * Math.PI * t / 15.0)).ToArray());
            model.Train(Times(0, n), y);
            IDictionary<string, object> info = model.GetModelMetadata().AdditionalInfo;
            Assert.Equal(n, info["NFFT"]);
            Assert.Equal(1.0 / 15.0, Convert.ToDouble(info["DominantFrequency"]), 12);
        }
    }
}
