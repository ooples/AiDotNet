using System;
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
/// X-11 against the tables of the U.S. Census Bureau's X-13ARIMA-SEATS (scripts/reference-fixtures/x11.py).
/// </summary>
public class X11DecompositionTests
{
    private static readonly Lazy<JsonElement> Reference = new(() => JsonDocument.Parse(File.ReadAllText(Path.Combine(
        AppContext.BaseDirectory, "IntegrationTests", "DecompositionMethods", "ReferenceData", "x11.json"))).RootElement);

    private static double[] Numbers(JsonElement values) => values.EnumerateArray().Select(v => v.GetDouble()).ToArray();

    private static double[] Numbers<T>(Vector<T> values) => values.ToArray().Select(v => Convert.ToDouble(v)).ToArray();

    private static double[] Airline => Numbers(Reference.Value.GetProperty("cases")[0].GetProperty("series"));

    /// <summary>The largest error, relative to the value where that is above 1.</summary>
    private static double Gap(double[] expected, double[] actual)
    {
        Assert.Equal(expected.Length, actual.Length);
        double[] gaps = expected.Zip(actual, (e, a) => Math.Abs(e - a) / Math.Max(1.0, Math.Abs(e))).ToArray();
        // Max leaves NaN out.
        Assert.DoesNotContain(gaps, gap => double.IsNaN(gap));
        return gaps.Max();
    }

    private static X11DecompositionOptions<T> Options<T>(JsonElement test)
    {
        double[] sigma = Numbers(test.GetProperty("sigma"));
        JsonElement window = test.GetProperty("window");
        return new X11DecompositionOptions<T>
        {
            SeasonalPeriod = test.GetProperty("period").GetInt32(),
            FirstSeason = test.GetProperty("first").GetInt32(),
            AlgorithmType = (X11AlgorithmType)Enum.Parse(typeof(X11AlgorithmType), test.GetProperty("algorithm").GetString() ?? string.Empty),
            SeasonalFilter = (X11SeasonalFilter)Enum.Parse(typeof(X11SeasonalFilter), test.GetProperty("filter").GetString() ?? string.Empty),
            TrendWindow = window.ValueKind == JsonValueKind.Null ? null : window.GetInt32(),
            LowerSigma = sigma[0],
            UpperSigma = sigma[1],
        };
    }

    private static void AssertTables<T>(JsonElement test, X11Decomposition<T> decomposition, double limit)
    {
        string name = $"{test.GetProperty("name")}, {test.GetProperty("algorithm")}, filter {test.GetProperty("filter")}, window {test.GetProperty("window")}";
        foreach ((string table, Vector<T> actual) in new[]
        {
            ("seasonal", decomposition.GetComponentAsVector(DecompositionComponentType.Seasonal)),
            ("trend", decomposition.GetComponentAsVector(DecompositionComponentType.Trend)),
            ("irregular", decomposition.GetComponentAsVector(DecompositionComponentType.Irregular)),
            ("adjusted", decomposition.SeasonallyAdjusted),
        })
        {
            double gap = Gap(Numbers(test.GetProperty(table)), Numbers(actual));
            Assert.True(gap < limit, $"{name}: {table} is off by {gap:E1}");
        }
    }

    [Fact]
    public void The_components_are_those_of_the_program()
    {
        foreach (JsonElement test in Reference.Value.GetProperty("cases").EnumerateArray())
        {
            double[] y = Numbers(test.GetProperty("series"));
            var exact = new X11Decomposition<double>(new Vector<double>(y), Options<double>(test));
            AssertTables(test, exact, 1e-9);
            Assert.Equal(y, exact.TimeSeries.ToArray());
            // The series itself is rounded to 7 digits here.
            AssertTables(test, new X11Decomposition<float>(new Vector<float>(y.Select(v => (float)v).ToArray()), Options<float>(test)), 2e-6);
        }
    }

    [Fact]
    public void The_defaults_are_those_of_the_program()
        => AssertTables(Reference.Value.GetProperty("cases")[0], new X11Decomposition<double>(new Vector<double>(Airline)), 1e-9);

    [Fact]
    public void Auto_chooses_as_the_program_does()
    {
        foreach (JsonElement test in Reference.Value.GetProperty("choices").EnumerateArray())
        {
            double[] y = Numbers(test.GetProperty("series"));
            int period = test.GetProperty("period").GetInt32();
            (double plain, double log) = SeasonalArima.TransformationCriteria(y, period, (0, 1, 1), (0, 1, 1), 1000, 1e-10)
                ?? throw new InvalidOperationException("The model could not be fitted.");
            Assert.Equal(test.GetProperty("plain").GetDouble(), plain, 3);
            Assert.Equal(test.GetProperty("log").GetDouble(), log, 3);

            X11Decomposition<double> With(X11AlgorithmType algorithm) => new(new Vector<double>(y),
                new X11DecompositionOptions<double> { SeasonalPeriod = period, AlgorithmType = algorithm });
            bool multiplicative = test.GetProperty("multiplicative").GetBoolean();
            X11Decomposition<double> chosen = With(X11AlgorithmType.Auto);
            Assert.Equal(multiplicative, chosen.IsMultiplicative);
            Assert.Equal(
                With(multiplicative ? X11AlgorithmType.MultiplicativeAdjustment : X11AlgorithmType.AdditiveAdjustment).SeasonallyAdjusted.ToArray(),
                chosen.SeasonallyAdjusted.ToArray());
        }
    }

    [Fact]
    public void Auto_is_additive_where_logarithms_do_not_exist()
    {
        double[] y = Airline.Select(v => v - 200.0).ToArray();
        var options = new X11DecompositionOptions<double> { AlgorithmType = X11AlgorithmType.Auto };
        Assert.False(new X11Decomposition<double>(new Vector<double>(y), options).IsMultiplicative);
    }

    [Theory]
    [InlineData(X11AlgorithmType.AdditiveAdjustment)]
    [InlineData(X11AlgorithmType.MultiplicativeAdjustment)]
    [InlineData(X11AlgorithmType.LogAdditiveAdjustment)]
    public void Other_periods_give_back_a_known_season(X11AlgorithmType algorithm)
    {
        foreach (int period in new[] { 2, 3, 5, 6, 7, 13, 24, 52 })
        {
            foreach (int cycles in new[] { 3, 8 })
            {
                double[] pattern = Enumerable.Range(0, period).Select(i => 0.2 * Math.Cos(2.0 * Math.PI * i / period)).ToArray();
                double shift = pattern.Average();
                bool additive = algorithm == X11AlgorithmType.AdditiveAdjustment;
                double logShift = Math.Log(pattern.Average(Math.Exp));
                double[] season = Enumerable.Range(0, period * cycles + 1).Select(t => additive
                    ? pattern[t % period] - shift
                    : algorithm == X11AlgorithmType.LogAdditiveAdjustment ? Math.Exp(pattern[t % period] - shift) : Math.Exp(pattern[t % period] - logShift)).ToArray();
                double[] y = season.Select(s => additive ? 100.0 + s : 100.0 * s).ToArray();
                var decomposition = new X11Decomposition<double>(new Vector<double>(y),
                    new X11DecompositionOptions<double> { SeasonalPeriod = period, AlgorithmType = algorithm, LogAdditiveBiasCorrection = false });
                string what = $"period {period}, {cycles} cycles";
                Assert.True(Gap(season, Numbers(decomposition.GetComponentAsVector(DecompositionComponentType.Seasonal))) < 1e-9, what);
                Assert.True(Gap(y.Select(_ => 100.0).ToArray(), Numbers(decomposition.GetComponentAsVector(DecompositionComponentType.Trend))) < 1e-9, what);
            }
        }
    }

    [Fact]
    public void Without_the_correction_the_log_additive_trend_has_no_season()
    {
        X11Decomposition<double> With(bool correction) => new(new Vector<double>(Airline), new X11DecompositionOptions<double>
        {
            AlgorithmType = X11AlgorithmType.LogAdditiveAdjustment, LogAdditiveBiasCorrection = correction,
        });
        double[] corrected = Numbers(With(true).GetComponentAsVector(DecompositionComponentType.Trend));
        double[] plain = Numbers(With(false).GetComponentAsVector(DecompositionComponentType.Trend));
        double[] factor = corrected.Zip(plain, (a, b) => a / b).ToArray();
        Assert.InRange(factor.Max(), 1.06, 1.08);
        Assert.InRange(factor.Min(), 0.94, 0.96);
        Assert.Equal(With(true).SeasonallyAdjusted.ToArray(), With(false).SeasonallyAdjusted.ToArray());

        // The components make up the series either way.
        foreach (bool correction in new[] { true, false })
        {
            X11Decomposition<double> decomposition = With(correction);
            double[] product = Numbers(decomposition.GetComponentAsVector(DecompositionComponentType.Trend))
                .Zip(Numbers(decomposition.GetComponentAsVector(DecompositionComponentType.Seasonal)), (a, b) => a * b)
                .Zip(Numbers(decomposition.GetComponentAsVector(DecompositionComponentType.Irregular)), (a, b) => a * b).ToArray();
            Assert.True(Gap(Airline, product) < 1e-13);
        }
    }

    [Fact]
    public void The_weights_of_the_manual_only_change_the_ends_where_a_length_follows_another()
    {
        // The second pass of the airline series uses 9 terms. Fixed lengths never carry anything over.
        double[] Trend(bool carry, int? window) => Numbers(new X11Decomposition<double>(new Vector<double>(Airline), new X11DecompositionOptions<double>
        {
            CarryOverTrendEndRatio = carry, TrendWindow = window,
        }).GetComponentAsVector(DecompositionComponentType.Trend));
        Assert.Equal(Trend(true, 13), Trend(false, 13));

        int changed = 0;
        foreach (JsonElement test in Reference.Value.GetProperty("cases").EnumerateArray())
        {
            if (test.GetProperty("window").ValueKind != JsonValueKind.Null || test.GetProperty("period").GetInt32() != 12) continue;
            X11DecompositionOptions<double> options = Options<double>(test);
            options.CarryOverTrendEndRatio = false;
            var decomposition = new X11Decomposition<double>(new Vector<double>(Numbers(test.GetProperty("series"))), options);
            if (Gap(Numbers(test.GetProperty("trend")), Numbers(decomposition.GetComponentAsVector(DecompositionComponentType.Trend))) > 1e-6) changed++;
        }

        Assert.True(changed > 0);
    }

    [Fact]
    public void One_extreme_value_stays_in_the_irregular_component()
    {
        double[] y = Airline;
        double[] usual = Numbers(new X11Decomposition<double>(new Vector<double>(y)).GetComponentAsVector(DecompositionComponentType.Seasonal));
        y[70] *= 1.5;
        var decomposition = new X11Decomposition<double>(new Vector<double>(y));
        Assert.True(Gap(usual, Numbers(decomposition.GetComponentAsVector(DecompositionComponentType.Seasonal))) < 0.02);
        Assert.InRange(decomposition.GetComponentAsVector(DecompositionComponentType.Irregular)[70], 1.4, 1.6);
    }

    [Fact]
    public void Series_that_do_not_fit_are_refused()
    {
        static X11Decomposition<double> With(double[] y, X11AlgorithmType algorithm, int? window = null) => new(new Vector<double>(y),
            new X11DecompositionOptions<double> { AlgorithmType = algorithm, TrendWindow = window });

        Assert.Contains("36", Assert.Throws<ArgumentException>(() => With(Airline.Take(35).ToArray(), X11AlgorithmType.AdditiveAdjustment)).Message);
        Assert.Throws<ArgumentException>(() => With(Airline.Take(40).ToArray(), X11AlgorithmType.AdditiveAdjustment, 41));
        double[] zero = Airline, missing = Airline;
        zero[5] = 0.0;
        missing[5] = double.NaN;
        Assert.Contains("AdditiveAdjustment", Assert.Throws<ArgumentException>(() => With(zero, X11AlgorithmType.MultiplicativeAdjustment)).Message);
        Assert.Contains("AdditiveAdjustment", Assert.Throws<ArgumentException>(() => With(zero, X11AlgorithmType.LogAdditiveAdjustment)).Message);
        Assert.NotNull(With(zero, X11AlgorithmType.AdditiveAdjustment));
        Assert.Throws<ArgumentException>(() => With(missing, X11AlgorithmType.AdditiveAdjustment));

        // A trend that isn't positive can't divide the series.
        double[] spikes = Enumerable.Range(0, 60).Select(t => t % 24 == 7 ? 1e9 : 1e-3).ToArray();
        X11Decomposition<double>? result = null;
        try
        {
            result = With(spikes, X11AlgorithmType.MultiplicativeAdjustment);
        }
        catch (ArgumentException error)
        {
            Assert.Contains("not positive", error.Message);
        }

        if (result is not null) Assert.All(result.GetComponentAsVector(DecompositionComponentType.Trend).ToArray(), v => Assert.True(v > 0.0));
    }

    [Fact]
    public void Settings_out_of_range_are_refused()
    {
        foreach (var options in new[]
        {
            new X11DecompositionOptions<double> { SeasonalPeriod = 1 },
            new X11DecompositionOptions<double> { FirstSeason = 13 },
            new X11DecompositionOptions<double> { TrendWindow = 12 },
            new X11DecompositionOptions<double> { TrendWindow = 1 },
            new X11DecompositionOptions<double> { TrendWindow = 103 },
            new X11DecompositionOptions<double> { LowerSigma = 0.0 },
            new X11DecompositionOptions<double> { LowerSigma = double.NaN },
            new X11DecompositionOptions<double> { UpperSigma = 1.5 },
            new X11DecompositionOptions<double> { UpperSigma = double.PositiveInfinity },
            new X11DecompositionOptions<double> { AlgorithmType = (X11AlgorithmType)9 },
            new X11DecompositionOptions<double> { SeasonalFilter = (X11SeasonalFilter)9 },
        })
        {
            Assert.Throws<ArgumentOutOfRangeException>(() => new X11Decomposition<double>(new Vector<double>(Airline), options));
        }
    }

    [Fact]
    public void The_settings_are_copied()
    {
        var options = new X11DecompositionOptions<double>
        {
            SeasonalPeriod = 4, FirstSeason = 3, AlgorithmType = X11AlgorithmType.LogAdditiveAdjustment, TrendWindow = 7,
            SeasonalFilter = X11SeasonalFilter.S3x9, LowerSigma = 1.7, UpperSigma = 2.9, CarryOverTrendEndRatio = false,
            LogAdditiveBiasCorrection = false, Seed = 5,
        };
        Assert.Equal(JsonSerializer.Serialize(options), JsonSerializer.Serialize(new X11DecompositionOptions<double>(options)));
        Assert.Equal(3, new X11DecompositionOptions<double>(options).FirstSeason);
        var decomposition = new X11Decomposition<double>(new Vector<double>(Airline), options);
        options.SeasonalPeriod = 12;
        var same = (X11Decomposition<double>)decomposition.OnSeries(new Vector<double>(Airline));
        Assert.Equal(decomposition.SeasonallyAdjusted.ToArray(), same.SeasonallyAdjusted.ToArray());
    }
}
