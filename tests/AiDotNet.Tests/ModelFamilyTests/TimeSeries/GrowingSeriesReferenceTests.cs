using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text.Json;
using AiDotNet.Enums;
using AiDotNet.Models.Options;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.TimeSeries;
using Xunit;

namespace AiDotNet.Tests.ModelFamilyTests.TimeSeries;

/// <summary>
/// Forecasts of series that keep growing or hardly return to their level, compared with statsmodels
/// (scripts/reference-fixtures/timeseries_growing_series.py). The autoregressive coefficient is close to 1 or above it there;
/// it used to be shrunk, and the forecast fell back at once: real GDP of 12965 was forecast at 12712 for the next quarter.
/// </summary>
public class GrowingSeriesReferenceTests
{
    // Conditional least squares is a closed form: only rounding separates the two.
    private const double ClosedForm = 1e-9;

    // Both sides maximise the same exact likelihood, which is flat near a coefficient of 1; relative to the series' spread.
    private const double Likelihood = 1e-3;

    private static readonly Lazy<JsonElement> Fixture = new(() =>
    {
        string path = Path.Combine(AppContext.BaseDirectory, "ModelFamilyTests", "TimeSeries", "ReferenceData", "growing_series_reference.json");
        using JsonDocument document = JsonDocument.Parse(File.ReadAllText(path));
        return document.RootElement.Clone();
    });

    public static IEnumerable<object[]> Cases()
        => Enumerable.Range(0, Fixture.Value.GetProperty("cases").GetArrayLength()).Select(index =>
        {
            JsonElement c = Fixture.Value.GetProperty("cases")[index];
            string label = $"{c.GetProperty("model").GetString()} {c.GetProperty("trend").GetString()} {c.GetProperty("series").GetString()}";
            return new object[] { index, label };
        });

    private static double[] Values(JsonElement array) => array.EnumerateArray().Select(value => value.GetDouble()).ToArray();

    private static TimeSeriesModelBase<double> ModelFor(JsonElement c)
    {
        string? trend = c.GetProperty("trend").GetString();
        AutoRegressiveTrend terms = trend == "c" ? AutoRegressiveTrend.Constant : AutoRegressiveTrend.ConstantAndLinear;
        return c.GetProperty("model").GetString() switch
        {
            "AutoReg" => new ARModel<double>(new ARModelOptions<double> { AROrder = 1, Trend = terms, AutoDetectSeasonality = false }),
            "STLForecast" => new STLDecomposition<double>(new STLDecompositionOptions<double>
            {
                SeasonalPeriod = c.GetProperty("period").GetInt32(), Trend = terms,
            }),
            // Without passes over the residuals the network adds nothing, which leaves the linear part of the hybrid.
            "ARIMA" => new NeuralNetworkARIMAModel<double>(new NeuralNetworkARIMAOptions<double>
            {
                AROrder = 1, MAOrder = 1, DifferencingOrder = c.GetProperty("d").GetInt32(), Trend = terms, TrainingEpochs = 0,
            }),
            var other => throw new InvalidOperationException($"No model for {other}."),
        };
    }

    [Theory]
    [MemberData(nameof(Cases))]
    public void Forecast_is_that_of_statsmodels(int index, string label)
    {
        JsonElement c = Fixture.Value.GetProperty("cases")[index];
        double[] series = Values(Fixture.Value.GetProperty("series").GetProperty(c.GetProperty("series").GetString() ?? ""));
        double[] expected = Values(c.GetProperty("forecast"));
        var times = new Matrix<double>(series.Length, 1);
        for (int t = 0; t < series.Length; t++) times[t, 0] = t;

        using TimeSeriesModelBase<double> model = ModelFor(c);
        model.Train(times, new Vector<double>(series));
        double[] actual = model.Forecast(new Vector<double>(series), expected.Length).ToArray();

        double mean = series.Average();
        double spread = Math.Sqrt(series.Average(value => (value - mean) * (value - mean)));
        double tolerance = (c.GetProperty("model").GetString() == "AutoReg" ? ClosedForm : Likelihood) * spread;
        for (int h = 0; h < expected.Length; h++)
        {
            Assert.True(Math.Abs(expected[h] - actual[h]) <= tolerance,
                $"{label}, step {h + 1}: statsmodels {expected[h]:R}, here {actual[h]:R}, allowed {tolerance:G3}.");
        }
    }
}
