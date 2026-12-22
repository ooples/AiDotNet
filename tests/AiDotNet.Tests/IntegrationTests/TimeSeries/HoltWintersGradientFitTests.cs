using System;
using System.Collections.Generic;
using System.Linq;
using AiDotNet.Enums;
using AiDotNet.Models.Options;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.TimeSeries;
using Xunit;

namespace AiDotNet.Tests.IntegrationTests.TimeSeries;

/// <summary>
/// Holt-Winters is fitted by a box-constrained L-BFGS on the exact (reverse-mode) gradient of the forecast error,
/// from the best grid points, instead of restarted Nelder-Mead simplexes over all 17 values (#2953: 21-27x slower
/// than statsmodels' L-BFGS-B fit).
/// </summary>
public class HoltWintersGradientFitTests
{
    /// <summary>The issue's series: y = 10 + 0.01 t + 5 sin(2 pi t / 12) + AR(1) noise (phi 0.6).</summary>
    private static double[] IssueSeries(int n)
    {
        var rng = new Random(0);
        double Gauss() => Math.Sqrt(-2 * Math.Log(1 - rng.NextDouble())) * Math.Cos(2 * Math.PI * rng.NextDouble());
        var y = new double[n];
        double ar = 0;
        for (int t = 0; t < n; t++)
        {
            ar = 0.6 * ar + Gauss();
            y[t] = 10 + 0.01 * t + 5 * Math.Sin(2 * Math.PI * t / 12) + ar;
        }

        return y;
    }

    public static TheoryData<TrendComponent, bool, SeasonalComponent?, int> Forms()
    {
        var data = new TheoryData<TrendComponent, bool, SeasonalComponent?, int>();
        foreach (TrendComponent trend in new[] { TrendComponent.None, TrendComponent.Additive, TrendComponent.Multiplicative })
        {
            foreach (bool damped in trend == TrendComponent.None ? new[] { false } : new[] { false, true })
            {
                foreach (SeasonalComponent? season in new SeasonalComponent?[] { null, SeasonalComponent.Additive, SeasonalComponent.Multiplicative })
                {
                    data.Add(trend, damped, season, 1);
                    data.Add(trend, damped, season, 12);
                }
            }
        }

        return data;
    }

    [Theory]
    [MemberData(nameof(Forms))]
    public void Objective_gradient_matches_central_differences(TrendComponent trend, bool damped, SeasonalComponent? season, int horizon)
    {
        double[] y = IssueSeries(120).Select(value => value + 20.0).ToArray();
        var form = new HoltWintersForm(trend, damped, season is null ? 0 : 12, season != SeasonalComponent.Multiplicative);
        HoltWintersPoint start = HoltWintersEstimation.InitialState(y, form);
        var layout = new HoltWintersLayout();
        var values = new List<double>();
        int Slot(double value)
        {
            values.Add(value);
            return values.Count - 1;
        }

        layout.Alpha = Slot(0.3);
        if (form.HasTrend) layout.Beta = Slot(0.35);
        if (form.Period > 0) layout.Gamma = Slot(0.25);
        if (form.DampedTrend) layout.Phi = Slot(0.93);
        layout.Level = Slot(start.Level);
        if (form.HasTrend) layout.Trend = Slot(start.Trend);
        if (form.Period > 0)
        {
            layout.Seasonal = values.Count;
            values.AddRange(start.Seasonal);
        }

        double[] x = values.ToArray();
        var objective = new HoltWintersObjective(y, form, horizon, layout, start);
        var gradient = new double[x.Length];
        double value = objective.Evaluate(x, gradient);
        Assert.Equal(value, objective.Value(x));

        for (int i = 0; i < x.Length; i++)
        {
            double h = 1e-6 * Math.Max(1.0, Math.Abs(x[i]));
            var plus = (double[])x.Clone();
            var minus = (double[])x.Clone();
            plus[i] += h;
            minus[i] -= h;
            double numeric = (objective.Value(plus) - objective.Value(minus)) / (2 * h);
            Assert.True(
                Math.Abs(numeric - gradient[i]) <= 1e-5 * Math.Max(1e-3, Math.Abs(numeric)),
                $"d/dx[{i}]: analytic {gradient[i]}, central difference {numeric}.");
        }
    }

    [Fact]
    public void Starting_level_is_fitted_on_a_series_in_tiny_units()
    {
        // A fixed alpha of 0 and no trend: the best starting level for [1e-6, 3e-6] is their mean, 2e-6. An absolute
        // gradient floor stopped the search at the read-off 1e-6 (the gradient is ~1e-12 in these units).
        var form = new HoltWintersForm(TrendComponent.None, damped: false, period: 0, additiveSeason: true);
        var fit = HoltWintersEstimation.StateAfter(new[] { 1e-6, 3e-6 }, form, new HoltWintersPoint(), horizon: 1);

        Assert.Equal(2e-6, fit.Start.Level, 12);
    }

    [Fact]
    public void Seasonal_fit_on_the_issue_series_forecasts_within_the_reference_error()
    {
        // #2953, n = 500, additive trend and a 12-month season, scored on the next 24 points: statsmodels'
        // ExponentialSmoothing reached MAE 1.507; the simplex fit this replaces reached 1.238 on this series.
        const int n = 500;
        var all = IssueSeries(n + 24);
        var model = new ExponentialSmoothingModel<double>(new ExponentialSmoothingOptions<double>
        {
            TrendComponent = TrendComponent.Additive, Seasonality = SeasonalComponent.Auto, SeasonalPeriod = 12, FitHorizon = 12,
        });
        model.Train(new Matrix<double>(n, 1), new Vector<double>(all.Take(n).ToArray()));

        var forecast = model.Forecast(new Vector<double>(all.Take(n).ToArray()), 24).ToArray();
        double mae = forecast.Select((value, h) => Math.Abs(value - all[n + h])).Average();

        Assert.True(mae < 1.30, $"MAE over 24 steps {mae:F4}; the simplex fit reached 1.238 and statsmodels 1.507.");
    }

    [Fact]
    public void Gradient_fit_reaches_at_least_the_simplex_fits_error()
    {
        // The error the restarted simplex fit reached on the issue series (one-step objective, additive season).
        var y = IssueSeries(500);
        var form = new HoltWintersForm(TrendComponent.Additive, damped: false, period: 12, additiveSeason: true);
        var fit = HoltWintersEstimation.Estimate(y, form, 0.1, 0.3, 0.1, 0.1, 1);

        // The reported score is the error of the returned parameters, replayed from their starting state.
        double replayed = HoltWintersEstimation.StateFrom(y, form, fit.Start).SumOfSquares / y.Length;
        Assert.Equal(replayed, fit.Score, 12);
        Assert.True(replayed <= 1.2716928 + 1e-6, $"One-step MSE {replayed}; the simplex fit reached 1.2716928.");
        Assert.InRange(fit.Start.Alpha, 0.0, 1.0);
        Assert.InRange(fit.Start.Beta, 0.0, fit.Start.Alpha);
        Assert.InRange(fit.Start.Gamma, 0.0, 1.0 - fit.Start.Alpha);
    }

#if NET8_0_OR_GREATER
    [Fact]
    public void Seasonal_fit_allocation_does_not_grow_with_the_search()
    {
        // Every buffer of the gradient search is allocated once per fit (the recursion's tapes are O(n)); the simplex
        // allocated a point and a seasonal copy per evaluation, hundreds of thousands of them on a long series.
        const int n = 4000;
        var y = new Vector<double>(IssueSeries(n));
        var options = new ExponentialSmoothingOptions<double> { TrendComponent = TrendComponent.Additive, Seasonality = SeasonalComponent.Auto, SeasonalPeriod = 12, FitHorizon = 12 };
        new ExponentialSmoothingModel<double>(options).Train(new Matrix<double>(240, 1), new Vector<double>(IssueSeries(240)));

        long before = GC.GetAllocatedBytesForCurrentThread();
        new ExponentialSmoothingModel<double>(options).Train(new Matrix<double>(n, 1), y);
        long bytes = GC.GetAllocatedBytesForCurrentThread() - before;

        Assert.True(bytes < 32L * 1024 * 1024, $"A Holt-Winters fit on {n} points allocated {bytes / 1048576.0:F1} MB.");
    }
#endif
}
