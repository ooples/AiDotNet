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
using AiDotNet.TimeSeries;
using Xunit;

namespace AiDotNet.Tests.IntegrationTests.DecompositionMethods;

/// <summary>
/// The additive, multiplicative and STL decompositions against statsmodels (scripts/reference-fixtures/timeseries_decompositions.py).
/// </summary>
public class ClassicalDecompositionReferenceTests
{
    [Fact]
    public void Extreme_moving_average_settings_are_bounded_before_arithmetic()
    {
        var values = Enumerable.Range(1, 24).Select(i => (double)i).ToArray();
        var y = new Vector<double>(values);
        var fit = new AdditiveDecomposition<double>(y, new AdditiveDecompositionOptions<double> { ExtrapolateTrend = int.MaxValue });
        var trend = fit.GetComponentAsVector(DecompositionComponentType.Trend);
        for (int i = 0; i < values.Length; i++) Assert.Equal(values[i], trend[i], 11);
        const int largePeriod = 1 << 30;
        Assert.Throws<ArgumentException>(() => new AdditiveDecomposition<double>(y,
            new AdditiveDecompositionOptions<double> { SeasonalPeriod = largePeriod }));
        Assert.Throws<ArgumentException>(() => new MultiplicativeDecomposition<double>(y,
            new MultiplicativeDecompositionOptions<double> { SeasonalPeriod = largePeriod }));
    }

    [Fact]
    public void Multiplicative_filter_must_produce_a_nonzero_trend()
    {
        var y = new Vector<double>(Enumerable.Repeat(2.0, 24).ToArray());
        MultiplicativeDecomposition<double> Fit(params double[] weights) => new(y,
            new MultiplicativeDecompositionOptions<double> { SeasonalPeriod = 12, Filter = new Vector<double>(weights) });
        Assert.Throws<ArgumentException>(() => Fit(0.0));
        Assert.Throws<ArgumentException>(() => Fit(1.0, -1.0));
        var identity = Fit(1.0);
        Assert.Equal(y.ToArray(), identity.GetComponentAsVector(DecompositionComponentType.Trend).ToArray());
        Assert.All(identity.GetComponentAsVector(DecompositionComponentType.Seasonal).ToArray(), v => Assert.Equal(1.0, v, 12));
    }

    [Theory]
    [InlineData(double.NaN)]
    [InlineData(double.PositiveInfinity)]
    [InlineData(double.NegativeInfinity)]
    public void Nonfinite_filter_weights_are_rejected(double weight)
    {
        var y = new Vector<double>(Enumerable.Repeat(1.0, 24).ToArray());
        var filter = new Vector<double>(new[] { weight });
        Assert.Throws<ArgumentException>(() => new AdditiveDecomposition<double>(y, new AdditiveDecompositionOptions<double> { Filter = filter }));
        Assert.Throws<ArgumentException>(() => new MultiplicativeDecomposition<double>(y, new MultiplicativeDecompositionOptions<double> { Filter = filter }));
    }

    [Fact]
    public void Calendar_conversion_does_not_round_the_last_tick_up_to_tomorrow()
    {
        var date = new DateTime(2020, 1, 2).AddTicks(-1);
        var dates = new[] { date.AddTicks(-2), date.AddTicks(-1) };
        var step = CalendarAdjustment.FindStep(dates);
        Assert.Equal(date, CalendarAdjustment.After(dates[1], step, 1));
        Assert.Equal(date.AddTicks(1), CalendarAdjustment.After(dates[1], step, 2));
    }

    [Theory]
    [InlineData(STLAlgorithmType.Standard)]
    [InlineData(STLAlgorithmType.Robust)]
    public void Nonseasonal_STL_reports_one_inner_pass_and_rejects_prediction_after_a_failed_refit(STLAlgorithmType algorithm)
    {
        var model = new STLDecomposition<double>(new STLDecompositionOptions<double>
            { SeasonalPeriod = 0, InnerLoopPasses = 4, AlgorithmType = algorithm });
        var x = new Matrix<double>(24, 1);
        var y = new Vector<double>(Enumerable.Range(1, 24).Select(i => (double)i).ToArray());
        model.Train(x, y);
        Assert.Equal(1, model.GetModelMetadata().AdditionalInfo["InnerLoopPasses"]);
        y[4] = double.NaN;
        Assert.Throws<ArgumentException>(() => model.Train(x, y));
        Assert.Throws<InvalidOperationException>(() => model.Predict(x));
        Assert.Throws<InvalidOperationException>(() => model.PredictSingle(new Vector<double>(1)));
    }

    private static readonly Lazy<JsonElement> Cases = new(() => JsonDocument.Parse(File.ReadAllText(Path.Combine(
        AppContext.BaseDirectory, "IntegrationTests", "DecompositionMethods", "ReferenceData", "timeseries_decompositions.json")))
        .RootElement.GetProperty("cases"));

    private static readonly string[] Series = { "monthly", "quarterly", "weekly", "two_cycles", "with_outlier" };

    private static readonly string[] MovingAverages =
        { "default", "one_sided", "filter", "extrapolate_3", "extrapolate_period", "one_sided_extrapolate_2" };

    public static IEnumerable<object[]> MovingAverageCases()
        => Series.SelectMany(series => MovingAverages.Select(setting => new object[] { series, setting }));

    public static IEnumerable<object[]> LoessCases()
        => Series.SelectMany(series => new[] { "default", "robust", "all_settings" }.Select(setting => new object[] { series, setting }));

    private static double[] Numbers(JsonElement values)
        => values.EnumerateArray().Select(v => v.ValueKind == JsonValueKind.Null ? double.NaN : v.GetDouble()).ToArray();

    private static (int Period, double[] Y) Load(string series)
        => (Cases.Value.GetProperty(series).GetProperty("period").GetInt32(), Numbers(Cases.Value.GetProperty(series).GetProperty("series")));

    private static void Matches<T>(TimeSeriesDecompositionBase<T> actual, JsonElement expected, double tolerance, Func<double, double>? scale = null)
    {
        foreach (var (type, name) in new[]
            { (DecompositionComponentType.Trend, "trend"), (DecompositionComponentType.Seasonal, "seasonal"), (DecompositionComponentType.Residual, "residual") })
        {
            double[] want = Numbers(expected.GetProperty(name)).Select(v => scale is null ? v : scale(v)).ToArray();
            double[] got = actual.GetComponentAsVector(type).ToArray().Select(v => Convert.ToDouble(v)).ToArray();
            Assert.Equal(want.Length, got.Length);
            for (int t = 0; t < want.Length; t++)
            {
                Assert.True(double.IsNaN(want[t]) ? double.IsNaN(got[t]) : Math.Abs(want[t] - got[t]) <= tolerance,
                    $"{name}[{t}] is {got[t]:R}, statsmodels has {want[t]:R}.");
            }
        }
    }

    private static (Vector<double>? Filter, bool TwoSided, int Extrapolate) Setting(string name, int period) => name switch
    {
        "one_sided" => (null, false, 0),
        "filter" => (new Vector<double>(new[] { 1 / 15.0, 2 / 15.0, 3 / 15.0, 4 / 15.0, 5 / 15.0 }), true, 0),
        "extrapolate_3" => (null, true, 3),
        "extrapolate_period" => (null, true, period - 1),
        "one_sided_extrapolate_2" => (null, false, 2),
        _ => (null, true, 0),
    };

    [Theory]
    [MemberData(nameof(MovingAverageCases))]
    public void The_moving_average_gives_the_components_of_seasonal_decompose(string series, string setting)
    {
        (int period, double[] y) = Load(series);
        (Vector<double>? filter, bool twoSided, int extrapolate) = Setting(setting, period);
        double size = y.Max();

        var additive = new AdditiveDecomposition<double>(new Vector<double>(y), new AdditiveDecompositionOptions<double>
        {
            SeasonalPeriod = period, Filter = filter, TwoSided = twoSided, ExtrapolateTrend = extrapolate,
        });
        Matches(additive, Cases.Value.GetProperty(series).GetProperty("additive").GetProperty(setting), 1e-12 * size);

        var multiplicative = new MultiplicativeDecomposition<double>(new Vector<double>(y), new MultiplicativeDecompositionOptions<double>
        {
            SeasonalPeriod = period, Filter = filter, TwoSided = twoSided, ExtrapolateTrend = extrapolate,
        });
        Matches(multiplicative, Cases.Value.GetProperty(series).GetProperty("multiplicative").GetProperty(setting), 1e-12 * size);
    }

    [Theory]
    [MemberData(nameof(MovingAverageCases))]
    public void Float_gives_the_same_components_to_its_own_precision(string series, string setting)
    {
        (int period, double[] y) = Load(series);
        (Vector<double>? filter, bool twoSided, int extrapolate) = Setting(setting, period);
        float[] single = y.Select(v => (float)v).ToArray();

        var decomposition = new AdditiveDecomposition<float>(new Vector<float>(single), new AdditiveDecompositionOptions<float>
        {
            SeasonalPeriod = period,
            Filter = filter is null ? null : new Vector<float>(filter.ToArray().Select(v => (float)v).ToArray()),
            TwoSided = twoSided,
            ExtrapolateTrend = extrapolate,
        });

        Matches(decomposition, Cases.Value.GetProperty(series).GetProperty("additive").GetProperty(setting), 1e-6 * y.Max());
    }

    [Theory]
    [MemberData(nameof(LoessCases))]
    public void The_loess_decomposition_gives_the_components_of_STL(string series, string setting)
    {
        (int period, double[] y) = Load(series);
        var options = new STLDecompositionOptions<double> { SeasonalPeriod = period };
        if (setting == "robust") options.AlgorithmType = STLAlgorithmType.Robust;
        if (setting == "all_settings")
        {
            (options.SeasonalLoessWindow, options.TrendLoessWindow, options.LowPassFilterWindowSize) = (9, 2 * period + 1, period + 3 + period % 2);
            (options.SeasonalDegree, options.TrendDegree, options.LowPassDegree) = (0, 1, 0);
            (options.SeasonalJump, options.TrendJump, options.LowPassJump) = (2, 3, 4);
            (options.InnerLoopPasses, options.RobustIterations) = (3, 2);
        }

        Matches(new STLTimeSeriesDecomposition<double>(new Vector<double>(y), options),
            Cases.Value.GetProperty(series).GetProperty("stl").GetProperty(setting), 1e-9 * y.Max());
    }

    [Theory]
    [InlineData("monthly")]
    [InlineData("quarterly")]
    [InlineData("weekly")]
    [InlineData("two_cycles")]
    [InlineData("with_outlier")]
    public void Both_classes_offer_STL_at_its_defaults(string series)
    {
        (int period, double[] y) = Load(series);

        Matches(new AdditiveDecomposition<double>(new Vector<double>(y), new AdditiveDecompositionOptions<double>
            { SeasonalPeriod = period, Algorithm = AdditiveDecompositionAlgorithmType.STL }),
            Cases.Value.GetProperty(series).GetProperty("stl").GetProperty("default"), 1e-9 * y.Max());
        Matches(new MultiplicativeDecomposition<double>(new Vector<double>(y), new MultiplicativeDecompositionOptions<double>
            { SeasonalPeriod = period, Algorithm = MultiplicativeAlgorithmType.LogTransformedSTL }),
            Cases.Value.GetProperty(series).GetProperty("log_stl").GetProperty("default"), 1e-9 * y.Max(), Math.Exp);
    }

    [Fact]
    public void The_series_and_the_settings_stay_as_they_are()
    {
        (_, double[] y) = Load("monthly");
        var series = new Vector<double>(y);
        var options = new AdditiveDecompositionOptions<double> { Filter = new Vector<double>(new[] { 0.25, 0.5, 0.25 }) };

        var decomposition = new AdditiveDecomposition<double>(series, options);

        Assert.Equal(y, series.ToArray());
        Assert.Equal(new[] { 0.25, 0.5, 0.25 }, options.Filter.ToArray());
        double[] trend = decomposition.GetComponentAsVector(DecompositionComponentType.Trend).ToArray();
        Assert.Equal(0.25 * y[0] + 0.5 * y[1] + 0.25 * y[2], trend[1], 10);
    }

    [Fact]
    public void A_multiplicative_trend_must_stay_positive()
    {
        // statsmodels 0.15.0 continues the trend of the first series to -20.98 and that of the second to -16.58, and divides by it.
        double[] falling = Enumerable.Range(0, 24).Select(t => 100.0 - 99.0 * t / 23.0).Concat(Enumerable.Repeat(0.5, 12)).ToArray();
        string Message(double[] y, Action<MultiplicativeDecompositionOptions<double>> set)
        {
            var options = new MultiplicativeDecompositionOptions<double>();
            set(options);
            return Assert.Throws<ArgumentException>(() => new MultiplicativeDecomposition<double>(new Vector<double>(y), options)).Message;
        }

        foreach (double[] y in new[] { falling, Enumerable.Reverse(falling).ToArray() })
        {
            string message = Message(y, o => o.ExtrapolateTrend = 12);
            Assert.Contains("must be finite and positive, but is -", message);
            Assert.Contains("Set it to 0", message);
            Assert.Contains("AdditiveDecomposition", message);

            // Both ways out work.
            Assert.NotNull(new MultiplicativeDecomposition<double>(new Vector<double>(y)));
            Assert.NotNull(new AdditiveDecomposition<double>(new Vector<double>(y), new AdditiveDecompositionOptions<double> { ExtrapolateTrend = 12 }));
        }

        Assert.Contains("but is 0 at index 0. The weights", Message(falling, o => o.Filter = new Vector<double>(1)));
        Assert.Contains("but is -100 at index 0. The weights", Message(falling, o => o.Filter = new Vector<double>(new[] { -1.0 })));
    }

    [Fact]
    public void Settings_and_series_that_cannot_work_say_why()
    {
        (_, double[] y) = Load("monthly");

        string Additive(Action<AdditiveDecompositionOptions<double>> set, double[]? other = null)
        {
            var options = new AdditiveDecompositionOptions<double>();
            set(options);
            return Assert.ThrowsAny<ArgumentException>(() => new AdditiveDecomposition<double>(new Vector<double>(other ?? y), options)).Message;
        }

        Assert.Contains("at least 2 observations", Additive(o => o.SeasonalPeriod = 1));
        Assert.Contains("must not be negative", Additive(o => o.ExtrapolateTrend = -1));
        Assert.Contains("no weights", Additive(o => o.Filter = new Vector<double>(0)));
        Assert.Contains("only apply to the MovingAverage", Additive(o => { o.Algorithm = AdditiveDecompositionAlgorithmType.STL; o.TwoSided = false; }));
        Assert.Contains("two seasonal cycles", Additive(_ => { }, y.Take(23).ToArray()));
        Assert.Contains("index 3", Additive(_ => { }, y.Select((v, t) => t == 3 ? double.NaN : v).ToArray()));
        Assert.Contains("leaves no trend value", Additive(o => o.Filter = new Vector<double>(Enumerable.Repeat(1 / 70.0, 70).ToArray())));
        Assert.Contains("index 5 is 0", Assert.Throws<ArgumentException>(
            () => new MultiplicativeDecomposition<double>(new Vector<double>(y.Select((v, t) => t == 5 ? 0.0 : v).ToArray()))).Message);
    }
}
