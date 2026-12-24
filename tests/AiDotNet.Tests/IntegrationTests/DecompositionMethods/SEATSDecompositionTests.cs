using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text.Json;
using AiDotNet.DecompositionMethods.TimeSeriesDecomposition;
using AiDotNet.Enums;
using AiDotNet.Enums.AlgorithmTypes;
using AiDotNet.Models.Options;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.IntegrationTests.DecompositionMethods;

/// <summary>
/// SEATS against the tables of the U.S. Census Bureau's X-13ARIMA-SEATS (scripts/reference-fixtures/seats.py).
/// </summary>
public class SEATSDecompositionTests
{
    private const int Ahead = 12;

    private static readonly Lazy<JsonElement> Reference = new(() => JsonDocument.Parse(File.ReadAllText(Path.Combine(
        AppContext.BaseDirectory, "IntegrationTests", "DecompositionMethods", "ReferenceData", "seats.json"))).RootElement);

    private static readonly (string Table, DecompositionComponentType Type)[] Tables =
    {
        ("trend", DecompositionComponentType.Trend), ("seasonal", DecompositionComponentType.Seasonal),
        ("irregular", DecompositionComponentType.Irregular), ("transitory", DecompositionComponentType.Transitory),
    };

    private static IEnumerable<JsonElement> Cases(bool given)
        => Reference.Value.GetProperty("cases").EnumerateArray().Where(test => test.GetProperty("fixed").GetBoolean() == given);

    private static double[] Numbers(JsonElement values) => values.EnumerateArray().Select(v => v.GetDouble()).ToArray();

    private static double[] Numbers<T>(Vector<T> values) => values.ToArray().Select(v => Convert.ToDouble(v)).ToArray();

    private static double[] Airline => Numbers(Reference.Value.GetProperty("cases")[0].GetProperty("series"));

    /// <summary>The largest error, relative to <paramref name="size"/>.</summary>
    private static double Gap(IEnumerable<double> expected, IEnumerable<double> actual, double size)
    {
        double[] e = expected.ToArray(), a = actual.ToArray();
        Assert.Equal(e.Length, a.Length);
        double[] gaps = e.Zip(a, (x, y) => Math.Abs(x - y) / size).ToArray();
        // Max leaves NaN out.
        Assert.DoesNotContain(gaps, gap => double.IsNaN(gap));
        return gaps.Max();
    }

    private static string Name(JsonElement test) => $"{test.GetProperty("name")} {test.GetProperty("orders")} {(test.GetProperty("log").GetBoolean() ? "log" : "")}";

    private static SARIMAOptions<T> Sarima<T>(int[] orders, int period) => new()
    {
        P = orders[0], D = orders[1], Q = orders[2], SeasonalP = orders[3], SeasonalD = orders[4], SeasonalQ = orders[5],
        SeasonalPeriod = period < 2 ? 0 : period, AutoDetectSeasonality = false, Tolerance = 1e-13, MaxIterations = 5000,
    };

    private static SEATSDecompositionOptions<T> Options<T>(JsonElement test) => new()
    {
        SarimaOptions = Sarima<T>(test.GetProperty("orders").EnumerateArray().Select(v => v.GetInt32()).ToArray(), test.GetProperty("period").GetInt32()),
        Transformation = test.GetProperty("log").GetBoolean() ? SEATSTransformation.Log : SEATSTransformation.None,
        ForecastHorizon = Ahead,
        RootLimit = test.GetProperty("limit").GetDouble(),
        SeasonalFrequencyTolerance = test.GetProperty("tolerance").GetDouble(),
    };

    private static SeasonalArima Model(JsonElement test)
    {
        int[] orders = test.GetProperty("orders").EnumerateArray().Select(v => v.GetInt32()).ToArray();
        return new SeasonalArima(test.GetProperty("period").GetInt32(), Numbers(test.GetProperty("ar")), orders[1], Numbers(test.GetProperty("ma")),
            Numbers(test.GetProperty("sar")), orders[4], Numbers(test.GetProperty("sma")));
    }

    private static void AssertTables<T>(JsonElement test, SEATSDecomposition<T> decomposition, double limit, double forecastLimit)
    {
        double[] series = Numbers(test.GetProperty("series"));
        bool log = test.GetProperty("log").GetBoolean();
        double size = log ? 1.0 : series.Max(Math.Abs);
        foreach ((string table, DecompositionComponentType type) in Tables)
        {
            double[] actual = Numbers(decomposition.GetComponentAsVector(type));
            if (!test.TryGetProperty(table, out JsonElement values))
            {
                Assert.True(actual.All(v => v == (log ? 1.0 : 0.0)), $"{Name(test)}: {table} should be absent");
                continue;
            }

            double[] expected = Numbers(values);
            double unit = table == "trend" ? series.Max(Math.Abs) : size;
            double gap = Gap(expected.Take(series.Length), actual, unit);
            Assert.True(gap < limit, $"{Name(test)}: {table} is off by {gap:E1}");
            double ahead = Gap(expected.Skip(series.Length).Take(Ahead), Numbers(decomposition.GetForecast(type)), unit);
            Assert.True(ahead < forecastLimit, $"{Name(test)}: the forecast of {table} is off by {ahead:E1}");
        }

        double[] seasonal = Numbers(decomposition.GetComponentAsVector(DecompositionComponentType.Seasonal));
        Assert.True(Gap(series.Zip(seasonal, (y, s) => log ? y / s : y - s), Numbers(decomposition.SeasonallyAdjusted), series.Max(Math.Abs)) < limit);
    }

    [Fact]
    public void The_split_of_a_given_model_is_that_of_the_program()
    {
        foreach (JsonElement test in Cases(given: true))
        {
            double[] y = Numbers(test.GetProperty("series"));
            if (!test.GetProperty("split").GetBoolean())
            {
                string message = Assert.Throws<ArgumentException>(() => new SEATSDecomposition<double>(new Vector<double>(y), Options<double>(test), Model(test))).Message;
                Assert.Contains("negative variance", message);
                continue;
            }

            // Where a coefficient is so close to 1 that SEATS changes it, the program still forecasts the series with the given one.
            bool changed = new[] { "ar", "ma", "sar", "sma" }.Any(k => test.GetProperty(k).GetArrayLength() == 1 && Math.Abs(test.GetProperty(k)[0].GetDouble()) > 0.97);
            double ahead = changed ? 1.0 : 2e-5;
            AssertTables(test, new SEATSDecomposition<double>(new Vector<double>(y), Options<double>(test), Model(test)), 1e-8, ahead);
            AssertTables(test, new SEATSDecomposition<float>(new Vector<float>(y.Select(v => (float)v).ToArray()), Options<float>(test), Model(test)), 1e-6, ahead);
        }
    }

    [Fact]
    public void An_estimated_model_gives_the_components_of_the_program()
    {
        foreach (JsonElement test in Cases(given: false))
        {
            var decomposition = new SEATSDecomposition<double>(new Vector<double>(Numbers(test.GetProperty("series"))), Options<double>(test));
            AssertTables(test, decomposition, 1e-5, 2e-5);
        }
    }

    [Fact]
    public void The_defaults_are_the_airline_model_for_monthly_data_without_logarithms()
    {
        JsonElement test = Cases(given: false).First();
        Assert.Equal("airline", test.GetProperty("name").GetString());
        Assert.False(test.GetProperty("log").GetBoolean());
        var decomposition = new SEATSDecomposition<double>(new Vector<double>(Airline));
        Assert.False(decomposition.IsMultiplicative);
        double[] trend = Numbers(test.GetProperty("trend")).Take(Airline.Length).ToArray();
        Assert.True(Gap(trend, Numbers(decomposition.GetComponentAsVector(DecompositionComponentType.Trend)), 622.0) < 1e-3);
        Assert.Empty(decomposition.GetComponentAsVector(DecompositionComponentType.Transitory).ToArray());
    }

    [Fact]
    public void Auto_takes_logarithms_where_the_program_does()
    {
        foreach (JsonElement test in Reference.Value.GetProperty("choices").EnumerateArray())
        {
            double[] y = Numbers(test.GetProperty("series"));
            int[] o = test.GetProperty("orders").EnumerateArray().Select(v => v.GetInt32()).ToArray();
            (double plain, double log) = SeasonalArima.TransformationCriteria(y, 12, (o[0], o[1], o[2]), (o[3], o[4], o[5]), 5000, 1e-12)
                ?? throw new InvalidOperationException("The model could not be fitted.");
            Assert.Equal(test.GetProperty("plain").GetDouble(), plain, 3);
            Assert.Equal(test.GetProperty("log").GetDouble(), log, 3);
            var decomposition = new SEATSDecomposition<double>(new Vector<double>(y),
                new SEATSDecompositionOptions<double> { SarimaOptions = Sarima<double>(o, 12), Transformation = SEATSTransformation.Auto });
            Assert.Equal(test.GetProperty("name").GetString() == "airline", decomposition.IsMultiplicative);
            Assert.True(Gap(Numbers(test.GetProperty("trend")), Numbers(decomposition.GetComponentAsVector(DecompositionComponentType.Trend)), y.Max()) < 1e-5);
        }

        double[] negative = Airline.Select(v => v - 200.0).ToArray();
        Assert.False(new SEATSDecomposition<double>(new Vector<double>(negative),
            new SEATSDecompositionOptions<double> { Transformation = SEATSTransformation.Auto }).IsMultiplicative);
    }

    [Theory]
    [InlineData(2)]
    [InlineData(7)]
    [InlineData(24)]
    [InlineData(52)]
    public void Other_periods_separate_a_known_season(int period)
    {
        // A wave over a whole period and a straight line have no other explanation under the airline model.
        int n = 8 * period + 3;
        double[] season = Enumerable.Range(0, n).Select(t => 5.0 * Math.Cos(2.0 * Math.PI * t / period)).ToArray();
        double[] line = Enumerable.Range(0, n).Select(t => 1000.0 + 0.5 * t).ToArray();
        var options = new SEATSDecompositionOptions<double> { ForecastHorizon = period };
        var decomposition = new SEATSDecomposition<double>(new Vector<double>(line.Zip(season, (a, b) => a + b).ToArray()), options,
            new SeasonalArima(period, Array.Empty<double>(), 1, new[] { -0.4 }, Array.Empty<double>(), 1, new[] { -0.6 }));
        Assert.True(Gap(season, Numbers(decomposition.GetComponentAsVector(DecompositionComponentType.Seasonal)), 1.0) < 1e-7);
        Assert.True(Gap(line, Numbers(decomposition.GetComponentAsVector(DecompositionComponentType.Trend)), 1.0) < 1e-7);
        Assert.True(Gap(Enumerable.Range(n, period).Select(t => 1000.0 + 0.5 * t), Numbers(decomposition.GetForecast(DecompositionComponentType.Trend)), 1.0) < 1e-7);
        Assert.True(Gap(Enumerable.Range(n, period).Select(t => 5.0 * Math.Cos(2.0 * Math.PI * t / period)),
            Numbers(decomposition.GetForecast(DecompositionComponentType.Seasonal)), 1.0) < 1e-7);
    }

    [Theory]
    [InlineData(SEATSTransformation.None)]
    [InlineData(SEATSTransformation.Log)]
    public void The_components_make_up_the_series(SEATSTransformation transformation)
    {
        foreach (JsonElement test in Cases(given: true).Where(test => test.GetProperty("split").GetBoolean() && test.TryGetProperty("transitory", out _)).Take(3))
        {
            SEATSDecompositionOptions<double> options = Options<double>(test);
            options.Transformation = transformation;
            double[] y = Airline;
            var decomposition = new SEATSDecomposition<double>(new Vector<double>(y), options, Model(test));
            bool log = transformation == SEATSTransformation.Log;
            Assert.Equal(log, decomposition.IsMultiplicative);
            double[] whole = Enumerable.Range(0, y.Length).Select(t => Tables.Select(table => decomposition.GetComponentAsVector(table.Type)[t])
                .Aggregate(log ? 1.0 : 0.0, (a, b) => log ? a * b : a + b)).ToArray();
            Assert.True(Gap(y, whole, 622.0) < 1e-14);
            Assert.Equal(Airline, decomposition.TimeSeries.ToArray());
        }
    }

    [Fact]
    public void Forecasts_and_series_that_do_not_exist_are_refused()
    {
        var y = new Vector<double>(Airline);
        Assert.Contains("ForecastHorizon", Assert.Throws<InvalidOperationException>(
            () => new SEATSDecomposition<double>(y).GetForecast(DecompositionComponentType.Trend)).Message);
        var ahead = new SEATSDecomposition<double>(y, new SEATSDecompositionOptions<double> { ForecastHorizon = 3 });
        Assert.Equal(3, ahead.GetForecast(DecompositionComponentType.Trend).Length);
        Assert.Throws<ArgumentException>(() => ahead.GetForecast(DecompositionComponentType.Cycle));
        Vector<double> changed = ahead.GetForecast(DecompositionComponentType.Trend);
        changed[0] = -1.0;
        Assert.NotEqual(-1.0, ahead.GetForecast(DecompositionComponentType.Trend)[0]);

        Assert.Throws<ArgumentException>(() => new SEATSDecomposition<double>(new Vector<double>(Airline.Take(20).ToArray())));
        double[] zero = Airline, missing = Airline;
        zero[5] = 0.0;
        missing[5] = double.NaN;
        Assert.Contains("None", Assert.Throws<ArgumentException>(
            () => new SEATSDecomposition<double>(new Vector<double>(zero), new SEATSDecompositionOptions<double> { Transformation = SEATSTransformation.Log })).Message);
        Assert.Throws<ArgumentException>(() => new SEATSDecomposition<double>(new Vector<double>(missing)));
        Assert.Contains("difference", Assert.Throws<ArgumentException>(() => new SEATSDecomposition<double>(y,
            new SEATSDecompositionOptions<double> { SarimaOptions = Sarima<double>(new[] { 1, 0, 0, 0, 0, 0 }, 12) })).Message);
        double[] exact = Enumerable.Range(0, 60).Select(t => 2.0 * t + t % 12).ToArray();
        Assert.Contains("can't be fitted", Assert.Throws<ArgumentException>(() => new SEATSDecomposition<double>(new Vector<double>(exact))).Message);
    }

    [Fact]
    public void Settings_out_of_range_are_refused_and_copied()
    {
        foreach (var options in new[]
        {
            new SEATSDecompositionOptions<double> { ForecastHorizon = -1 },
            new SEATSDecompositionOptions<double> { RootLimit = 0.0 },
            new SEATSDecompositionOptions<double> { RootLimit = 1.1 },
            new SEATSDecompositionOptions<double> { RootLimit = double.NaN },
            new SEATSDecompositionOptions<double> { SeasonalFrequencyTolerance = -1.0 },
            new SEATSDecompositionOptions<double> { SeasonalFrequencyTolerance = 181.0 },
            new SEATSDecompositionOptions<double> { Transformation = (SEATSTransformation)5 },
            new SEATSDecompositionOptions<double> { SarimaOptions = new SARIMAOptions<double> { P = -1 } },
        })
        {
            Assert.ThrowsAny<ArgumentException>(() => new SEATSDecomposition<double>(new Vector<double>(Airline), options));
        }

        var all = new SEATSDecompositionOptions<double>
        {
            SarimaOptions = Sarima<double>(new[] { 0, 1, 1, 0, 1, 1 }, 4), Transformation = SEATSTransformation.Log, ForecastHorizon = 7,
            RootLimit = 0.7, SeasonalFrequencyTolerance = 3.0, Seed = 4,
        };
        var copy = new SEATSDecompositionOptions<double>(all);
        Assert.NotSame(all.SarimaOptions, copy.SarimaOptions);
        Assert.Equal(JsonSerializer.Serialize(all), JsonSerializer.Serialize(copy));
    }
}
