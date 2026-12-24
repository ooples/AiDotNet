using System;
using System.Collections.Generic;
using System.Linq;
using AiDotNet.DecompositionMethods.TimeSeriesDecomposition;
using AiDotNet.Enums;
using AiDotNet.Enums.AlgorithmTypes;
using AiDotNet.Models.Options;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.TimeSeries;
using Xunit;

namespace AiDotNet.Tests.IntegrationTests.TimeSeries;

/// <summary>
/// Every option of the STL model changes its result as documented, and the calendar and outlier steps do what they say.
/// </summary>
public class STLOptionsTests
{
    private const int Count = 140;

    // A Wednesday.
    private static readonly DateTime Start = new(2020, 1, 1);

    private static readonly double[] WeekdayFactors = { 0.7, 1.0, 1.1, 0.9, 1.0, 1.25, 1.2 };

    // A line, a season of ten, and some noise.
    private static double Base(int t)
        => 200.0 + 0.4 * t + 20.0 * Math.Sin(2.0 * Math.PI * t / 10.0) + 2.0 * Math.Sin(12.9898 * t * t);

    private static Vector<double> Series(Func<int, double>? factor = null, int count = Count)
        => new(Enumerable.Range(0, count).Select(t => Base(t) * (factor is null ? 1.0 : factor(t))).ToArray());

    private static Matrix<double> Times(int count, int first = 0)
        => new(Enumerable.Range(first, count).Select(t => new[] { (double)t }).ToArray());

    private static STLDecomposition<double> Fit(Action<STLDecompositionOptions<double>>? set = null, Vector<double>? y = null)
    {
        var options = new STLDecompositionOptions<double> { SeasonalPeriod = 10 };
        set?.Invoke(options);
        var model = new STLDecomposition<double>(options);
        Vector<double> series = y ?? Series();
        model.Train(Times(series.Length), series);
        return model;
    }

    private static double[] Ahead(STLDecomposition<double> model, int steps = 14, int count = Count)
        => model.Predict(Times(steps, count)).ToArray();

    private static double LargestGap(double[] a, double[] b) => a.Zip(b, (x, y) => Math.Abs(x - y)).Max();

    public static IEnumerable<object[]> Changes()
    {
        static object[] Case(string name, Action<STLDecompositionOptions<double>> set, Action<STLDecompositionOptions<double>>? other = null)
            => new object[] { name, set, other ?? (_ => { }) };
        Action<STLDecompositionOptions<double>> robust = o => o.AlgorithmType = STLAlgorithmType.Robust;
        Action<STLDecompositionOptions<double>> dated = o => { o.StartDate = Start; };
        yield return Case("SeasonalPeriod", o => o.SeasonalPeriod = 7);
        yield return Case("SeasonalDegree", o => o.SeasonalDegree = 0);
        yield return Case("TrendDegree", o => o.TrendDegree = 0);
        yield return Case("SeasonalJump", o => o.SeasonalJump = 3);
        yield return Case("TrendJump", o => o.TrendJump = 4);
        yield return Case("InnerLoopPasses", o => o.InnerLoopPasses = 1);
        yield return Case("SeasonalLoessWindow", o => o.SeasonalLoessWindow = 15);
        yield return Case("TrendLoessWindow", o => o.TrendLoessWindow = 41);
        yield return Case("LowPassFilterWindowSize", o => o.LowPassFilterWindowSize = 31);
        yield return Case("AlgorithmType Robust", robust);
        yield return Case("RobustIterations", o => { robust(o); o.RobustIterations = 1; }, robust);
        yield return Case("RobustWeightThreshold", o => { robust(o); o.RobustWeightThreshold = 0.9; }, robust);
        yield return Case("LowPassDegree", o => { o.LowPassFilterWindowSize = 41; o.LowPassDegree = 0; }, o => o.LowPassFilterWindowSize = 41);
        yield return Case("LowPassJump", o => { o.LowPassFilterWindowSize = 41; o.LowPassJump = 40; }, o => o.LowPassFilterWindowSize = 41);
        yield return Case("RobustIterations without Robust", o => o.RobustIterations = 1);
        yield return Case("AdjustForDayOfWeek", o => { dated(o); o.AdjustForDayOfWeek = true; });
        yield return Case("AdjustForMonthOfYear", o =>
        {
            dated(o);
            o.AdjustForMonthOfYear = true;
            o.MonthOfYearFactors = new Vector<double>(new[] { 1.1, 1, 1, 1, 1.3, 1, 1, 1, 1, 1, 1, 1 });
        });
        yield return Case("StartDate", o => { Weekdays(o); o.StartDate = Start.AddDays(3); }, Weekdays);
        yield return Case("Interval", o => { Weekdays(o); o.Interval = TimeSpan.FromDays(3); }, Weekdays);
        yield return Case("Dates", o => { Weekdays(o); o.Dates = Enumerable.Range(1, Count).Select(t => Start.AddDays(t)).ToArray(); }, Weekdays);
        // Two holidays: one in the data and one in the forecast.
        yield return Case("AdjustForHolidays", o =>
        {
            dated(o);
            o.AdjustForHolidays = true;
            o.Holidays = new Dictionary<DateTime, double> { [Start.AddDays(50)] = 0.5, [Start.AddDays(Count + 2)] = 2.0 };
        });
        yield return Case("OutlierDetectionMethod", o => { o.OutlierDetectionMethod = OutlierDetectionMethod.IQR; o.IQRMultiplier = 0.2; });
        yield return Case("IQRMultiplier",
            o => { o.OutlierDetectionMethod = OutlierDetectionMethod.IQR; o.IQRMultiplier = 0.1; },
            o => { o.OutlierDetectionMethod = OutlierDetectionMethod.IQR; o.IQRMultiplier = 5.0; });
        yield return Case("ZScoreThreshold",
            o => { o.OutlierDetectionMethod = OutlierDetectionMethod.ZScore; o.ZScoreThreshold = 1.0; },
            o => { o.OutlierDetectionMethod = OutlierDetectionMethod.ZScore; o.ZScoreThreshold = 50.0; });

        void Weekdays(STLDecompositionOptions<double> o)
        {
            o.StartDate = Start;
            o.AdjustForDayOfWeek = true;
            o.DayOfWeekFactors = new Vector<double>(WeekdayFactors);
        }
    }

    [Theory]
    [MemberData(nameof(Changes))]
    public void Every_option_changes_the_forecast(string name, Action<STLDecompositionOptions<double>> set, Action<STLDecompositionOptions<double>> other)
        => Assert.True(LargestGap(Ahead(Fit(set)), Ahead(Fit(other))) > 1e-3, $"{name} does not change the forecast.");

    [Fact]
    public void The_robust_algorithm_gives_the_statsmodels_components()
    {
        // statsmodels 0.15.0, STL(y, period=12, robust=True).fit(), and with seasonal=11, trend=25, low_pass=15, both degrees 0,
        // seasonal_jump=2, trend_jump=3 and .fit(inner_iter=3, outer_iter=4), on the first ten years of airline passengers.
        double[] y = AiDotNet.Tests.ModelFamilyTests.Base.TimeSeriesReferenceFixture.Get("statsmodels.tsa.seasonal.STL(period=12, robust=False)").Train;
        var series = new Vector<double>(y.Take(120).ToArray());
        int[] at = { 0, 17, 64, 101, 119 };

        void Check(STLDecomposition<double> model, double[] trend, double[] seasonal)
        {
            Assert.True(LargestGap(trend, at.Select(t => model.GetTrend()[t]).ToArray()) < 1e-6);
            Assert.True(LargestGap(seasonal, at.Select(t => model.GetSeasonal()[t]).ToArray()) < 1e-6);
        }

        Check(Fit(o => { o.SeasonalPeriod = 12; o.AlgorithmType = STLAlgorithmType.Robust; }, series),
            new[] { 122.55558839625812, 139.58459854728056, 237.8529434871266, 361.53249771571706, 386.1730295857552 },
            new[] { -11.088164898017569, 11.268711846365168, -6.012594266047254, 49.91443798586635, -47.7053661480813 });
        Check(Fit(o =>
            {
                o.SeasonalPeriod = 12;
                o.AlgorithmType = STLAlgorithmType.Robust;
                (o.SeasonalLoessWindow, o.TrendLoessWindow, o.LowPassFilterWindowSize) = (11, 25, 15);
                (o.SeasonalDegree, o.TrendDegree, o.SeasonalJump, o.TrendJump) = (0, 0, 2, 3);
                (o.InnerLoopPasses, o.RobustIterations) = (3, 4);
            }, series),
            new[] { 129.4721093666897, 141.28275377428713, 236.99179982712394, 346.1148597653876, 359.69582733955457 },
            new[] { -15.888880464270333, 16.987940109006562, 0.16113292837489468, 25.030280913758773, -24.05123948735775 });
    }

    [Theory]
    [InlineData(1e200)]
    [InlineData(1e-200)]
    public void Combined_calendar_factors_must_not_overflow_or_underflow(double multiplier)
    {
        var error = Assert.Throws<ArgumentException>(() => Fit(o =>
        {
            o.StartDate = Start;
            o.AdjustForDayOfWeek = o.AdjustForMonthOfYear = true;
            o.DayOfWeekFactors = new Vector<double>(Enumerable.Repeat(multiplier, 7).ToArray());
            o.MonthOfYearFactors = new Vector<double>(Enumerable.Repeat(multiplier, 12).ToArray());
        }));
        Assert.Contains("combined calendar factor", error.Message);
    }

    [Fact]
    public void A_forecast_holiday_cannot_overflow_an_estimated_weekday_factor()
    {
        const int count = 700;
        var holiday = Start.AddDays(count + 2); // Friday has a factor above one.
        var model = Fit(o =>
        {
            o.StartDate = Start;
            o.AdjustForDayOfWeek = o.AdjustForHolidays = true;
            o.Holidays = new Dictionary<DateTime, double> { [holiday] = double.MaxValue };
        }, Series(t => WeekdayFactors[(int)Start.AddDays(t).DayOfWeek], count));

        var error = Assert.Throws<ArgumentException>(() => Ahead(model, 3, count));
        Assert.Contains("combined calendar factor", error.Message);
    }

    [Fact]
    public void Given_weekday_factors_are_divided_out_and_put_back()
    {
        double Factor(int t) => WeekdayFactors[(int)Start.AddDays(t).DayOfWeek];
        STLDecomposition<double> plain = Fit();
        STLDecomposition<double> adjusted = Fit(o =>
        {
            o.StartDate = Start;
            o.AdjustForDayOfWeek = true;
            o.DayOfWeekFactors = new Vector<double>(WeekdayFactors);
        }, Series(Factor));

        // The adjusted series is the plain one, so every part is, and the forecasts carry the factors.
        Assert.True(LargestGap(plain.GetTrend().ToArray(), adjusted.GetTrend().ToArray()) < 1e-9);
        Assert.True(LargestGap(plain.GetSeasonal().ToArray(), adjusted.GetSeasonal().ToArray()) < 1e-9);
        double[] expected = plain.Predict(Times(Count + 14)).ToArray().Select((value, t) => value * Factor(t)).ToArray();
        Assert.True(LargestGap(expected, adjusted.Predict(Times(Count + 14)).ToArray()) < 1e-6);
        Assert.True(LargestGap(expected.Skip(Count).ToArray(), adjusted.Forecast(Series(Factor), 14).ToArray()) < 1e-6);
    }

    [Fact]
    public void Weekday_factors_are_estimated_from_the_series()
    {
        const int n = 420;
        double mean = Math.Exp(WeekdayFactors.Average(Math.Log));
        STLDecomposition<double> model = Fit(o => { o.StartDate = Start; o.AdjustForDayOfWeek = true; },
            Series(t => WeekdayFactors[(int)Start.AddDays(t).DayOfWeek], n));

        double[] factors = Assert.IsType<double[]>(model.GetModelMetadata().AdditionalInfo["DayOfWeekFactors"]);

        for (int day = 0; day < 7; day++) Assert.Equal(WeekdayFactors[day] / mean, factors[day], 0.01);
        double[] ahead = Ahead(model, 14, n);
        for (int h = 0; h < 14; h++)
        {
            double expected = Base(n + h) * WeekdayFactors[(int)Start.AddDays(n + h).DayOfWeek];
            Assert.InRange(ahead[h], expected - 15.0, expected + 15.0);
        }
    }

    [Fact]
    public void Month_factors_are_estimated_from_daily_data()
    {
        const int n = 365 * 4;
        double[] months = { 0.8, 0.9, 1.0, 1.0, 1.1, 1.2, 1.3, 1.1, 1.0, 0.9, 0.9, 0.95 };
        double mean = Math.Exp(months.Average(Math.Log));
        STLDecomposition<double> model = Fit(o => { o.StartDate = Start; o.AdjustForMonthOfYear = true; },
            Series(t => months[Start.AddDays(t).Month - 1], n));

        double[] factors = Assert.IsType<double[]>(model.GetModelMetadata().AdditionalInfo["MonthOfYearFactors"]);

        for (int month = 0; month < 12; month++) Assert.Equal(months[month] / mean, factors[month], 0.02);
    }

    [Theory]
    [InlineData(false, 1000)]
    [InlineData(true, 1000)]
    [InlineData(false, 1)]
    [InlineData(true, 1)]
    public void Submillisecond_steps_preserve_the_exact_holiday_boundary(bool inferStep, int ticks)
    {
        const int count = 24;
        DateTime holiday = new(2020, 1, 2);
        DateTime start = holiday.AddTicks(-count * ticks);
        var model = Fit(o =>
        {
            o.AdjustForHolidays = true;
            o.Holidays[holiday] = 2.0;
            if (inferStep)
                o.Dates = Enumerable.Range(0, count).Select(t => start.AddTicks(t * ticks)).ToArray();
            else
            {
                o.StartDate = start;
                o.Interval = TimeSpan.FromTicks(ticks);
            }
        }, Series(count: count));
        Assert.Equal(1.0, model.CalendarFactorAt(count - 1));
        Assert.Equal(2.0, model.CalendarFactorAt(count));
    }

    [Fact]
    public void Monthly_and_working_day_dates_carry_on_past_the_end()
    {
        DateTime[] monthEnds = Enumerable.Range(0, 30).Select(i => new DateTime(2020, 1, 1).AddMonths(i + 1).AddDays(-1)).ToArray();
        CalendarAdjustment.Step monthly = CalendarAdjustment.FindStep(monthEnds);
        Assert.Equal(new DateTime(2022, 7, 31), CalendarAdjustment.After(monthEnds[29], monthly, 1));
        Assert.Equal(new DateTime(2023, 2, 28), CalendarAdjustment.After(monthEnds[29], monthly, 8));

        DateTime[] working = Enumerable.Range(0, 40).Select(i => Start.AddDays(i))
            .Where(date => date.DayOfWeek is not (DayOfWeek.Saturday or DayOfWeek.Sunday)).ToArray();
        CalendarAdjustment.Step step = CalendarAdjustment.FindStep(working);
        DateTime friday = new(2020, 2, 7);
        Assert.Equal(new DateTime(2020, 2, 10), CalendarAdjustment.After(friday, step, 1));
        Assert.Equal(new DateTime(2020, 2, 17), CalendarAdjustment.After(friday, step, 6));

        DateTime[] uneven = { Start, Start.AddDays(1), Start.AddDays(5) };
        Assert.Contains("Interval", Assert.Throws<InvalidOperationException>(
            () => CalendarAdjustment.After(uneven[2], CalendarAdjustment.FindStep(uneven), 1)).Message);
    }

    [Theory]
    [InlineData(OutlierDetectionMethod.ZScore)]
    [InlineData(OutlierDetectionMethod.IQR)]
    [InlineData(OutlierDetectionMethod.Combined)]
    public void An_outlier_is_left_out_of_the_fit_and_shows_in_the_residual(OutlierDetectionMethod method)
    {
        Vector<double> y = Series();
        y[Count - 1] += 400.0;
        STLDecomposition<double> clean = Fit(), hit = Fit(null, y);
        STLDecomposition<double> replaced = Fit(o => o.OutlierDetectionMethod = method, y);

        double before = LargestGap(Ahead(clean), Ahead(hit)), after = LargestGap(Ahead(clean), Ahead(replaced));

        Assert.True(after < 0.1 * before, $"The outlier moves the forecast by {before} when kept and by {after} when replaced.");
        Assert.InRange(replaced.GetResidual()[Count - 1], 380.0, 420.0);
        Assert.True((int)replaced.GetModelMetadata().AdditionalInfo["OutliersReplaced"] >= 1);
        Assert.True(LargestGap(Ahead(replaced), replaced.Forecast(y, 14).ToArray()) < 1e-9);
    }

    [Fact]
    public void Saved_and_cloned_models_keep_the_calendar_and_the_forecasts()
    {
        Vector<double> y = Series();
        y[70] += 300.0;
        var options = new STLDecompositionOptions<double>
        {
            SeasonalPeriod = 10, StartDate = Start, AdjustForDayOfWeek = true, AdjustForHolidays = true,
            Holidays = new Dictionary<DateTime, double> { [Start.AddDays(20)] = 1.5, [Start.AddDays(Count + 3)] = 2.0 },
            OutlierDetectionMethod = OutlierDetectionMethod.ZScore,
            AlgorithmType = STLAlgorithmType.Robust, SeasonalLoessWindow = 9, TrendLoessWindow = 21, LowPassFilterWindowSize = 13,
            LowPassDegree = 0, LowPassJump = 2, SeasonalJump = 3, InnerLoopPasses = 3, RobustIterations = 4,
        };
        var model = new STLDecomposition<double>(options);
        model.Train(Times(Count), y);
        double[] expected = model.Predict(Times(Count + 14)).ToArray();
        // Training writes nothing back into the caller's options.
        Assert.Null(options.DayOfWeekFactors);
        Assert.Empty(options.Dates);

        var loaded = new STLDecomposition<double>();
        loaded.Deserialize(model.Serialize());
        foreach (var copy in new[] { loaded, Assert.IsType<STLDecomposition<double>>(model.DeepCopy()) })
        {
            Assert.Equal(expected, copy.Predict(Times(Count + 14)).ToArray());
            Assert.Equal(model.Forecast(y, 14).ToArray(), copy.Forecast(y, 14).ToArray());
        }
    }

    [Fact]
    public void Float_gives_the_double_decomposition_near_one_thousand()
    {
        var y = new Vector<double>(Series().ToArray().Select(value => value + 1000.0).ToArray());
        var single = new Vector<float>(y.ToArray().Select(value => (float)value).ToArray());
        var x = new Matrix<float>(Count, 1);
        for (int t = 0; t < Count; t++) x[t, 0] = t;
        STLDecomposition<double> exact = Fit(null, y);
        var model = new STLDecomposition<float>(new STLDecompositionOptions<float> { SeasonalPeriod = 10 });
        model.Train(x, single);

        // The old code compared with an absolute 1e-5 and silently returned the series as its own trend.
        Assert.True(LargestGap(exact.GetSeasonal().ToArray(), model.GetSeasonal().ToArray().Select(value => (double)value).ToArray()) < 1e-3);
        Assert.True(LargestGap(exact.GetTrend().ToArray(), model.GetTrend().ToArray().Select(value => (double)value).ToArray()) < 1e-3);
    }

    [Fact]
    public void Settings_that_cannot_work_say_why()
    {
        string Message(Action<STLDecompositionOptions<double>> set, Vector<double>? y = null)
            => Assert.Throws<ArgumentException>(() => Fit(set, y)).Message;

        Assert.Contains("StartDate", Message(o => o.AdjustForDayOfWeek = true));
        Assert.Contains("Holidays", Message(o => { o.StartDate = Start; o.AdjustForHolidays = true; }));
        Assert.Contains("seasonal component already covers", Message(o => { o.StartDate = Start; o.AdjustForDayOfWeek = true; o.SeasonalPeriod = 7; }));
        Assert.Contains("must be positive", Message(o => { o.StartDate = Start; o.AdjustForDayOfWeek = true; o.DayOfWeekFactors = new Vector<double>(7); }));
        Assert.Contains("needs 7 factors", Message(o => { o.StartDate = Start; o.AdjustForDayOfWeek = true; o.DayOfWeekFactors = new Vector<double>(6); }));
        Assert.Contains("Dates has 3 entries", Message(o => { o.AdjustForDayOfWeek = true; o.Dates = Enumerable.Range(0, 3).Select(i => Start.AddDays(i)).ToArray(); }));
        Vector<double> low = Series();
        low[4] = 0.0;
        Assert.Contains("index 4", Message(o => { o.StartDate = Start; o.AdjustForDayOfWeek = true; }, low));
        low[4] = double.NaN;
        Assert.Contains("index 4 is missing", Message(_ => { }, low));
        Assert.Contains("must be 0 or 1", Message(o => o.TrendDegree = 2));
        Assert.Contains("must be 0 or 1", Message(o => o.LowPassDegree = 2));
        Assert.Contains("must be positive", Message(o => o.TrendLoessWindow = 0));
        Assert.Contains("must be positive", Message(o => o.InnerLoopPasses = 0));
        Assert.Contains("must be positive", Message(o => o.LowPassJump = 0));
    }

    [Fact]
    public void The_decomposition_class_uses_its_options()
    {
        Vector<double> y = Series();
        y[60] += 200.0;
        var options = new STLDecompositionOptions<double> { SeasonalPeriod = 10, AlgorithmType = STLAlgorithmType.Robust };

        var decomposition = new STLTimeSeriesDecomposition<double>(y, options);
        options.SeasonalPeriod = 5;

        Assert.Equal(Fit(o => o.AlgorithmType = STLAlgorithmType.Robust, y).GetTrend().ToArray(),
            decomposition.GetComponentAsVector(DecompositionComponentType.Trend).ToArray());
    }

    [Fact]
    public void Passes_left_to_the_model_are_those_of_statsmodels()
    {
        Vector<double> y = Series();
        y[60] += 200.0;

        void Same(Action<STLDecompositionOptions<double>> automatic, int inner, int robust)
        {
            var written = Fit(o => { automatic(o); o.InnerLoopPasses = inner; o.RobustIterations = robust; }, y);
            var chosen = Fit(automatic, y);
            Assert.Equal(written.GetTrend().ToArray(), chosen.GetTrend().ToArray());
            Assert.Equal(written.GetSeasonal().ToArray(), chosen.GetSeasonal().ToArray());
            Assert.Equal(inner, chosen.GetModelMetadata().AdditionalInfo["InnerLoopPasses"]);
            Assert.Equal(robust, chosen.GetModelMetadata().AdditionalInfo["RobustIterations"]);
        }

        Same(_ => { }, 5, 0);
        Same(o => o.AlgorithmType = STLAlgorithmType.Robust, 2, 15);
    }
}
