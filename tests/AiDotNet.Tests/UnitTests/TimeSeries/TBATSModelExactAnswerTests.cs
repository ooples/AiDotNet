using System;
using AiDotNet.Models.Options;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.TimeSeries;
using Xunit;

namespace AiDotNet.Tests.UnitTests.TimeSeries;

/// <summary>
/// Exact answers for TBATS (De Livera, Hyndman and Snyder 2011) on series the model describes exactly. The
/// smoothing weights are fitted, but on a series that is exactly Box-Cox(level + trend + trigonometric season)
/// the seed regression recovers the state, every one-step error is zero, and the forecast is then the state
/// recursion run forward with no correction whatever weights the fit picked: on the transformed scale
/// z(t) = a + b·t + c·cos(2πt/m) + d·sin(2πt/m), so the forecast h steps past n observations is
/// InverseBoxCox(z(n + h - 1)). The recursion (level += trend, each harmonic pair rotated by its frequency)
/// is checked by stepping the state by hand in <see cref="Hand_rotated_state_reproduces_the_closed_form"/>.
/// </summary>
/// <remarks>
/// ARMAOrder = 0 so the forecast is the state recursion alone. Tolerance 1e-9: the only error is the round-off
/// of the seed least-squares fit (about 1e-13 on values of order 10-100) carried a few steps forward.
/// </remarks>
public class TBATSModelExactAnswerTests
{
    private const int N = 20;
    private const int Period = 5;
    private const int Horizon = 6;
    private const double A = 4.0, B = 0.3, C = 2.0, D = -1.5;
    private const double Tolerance = 1e-9;

    private static double Z(double t)
        => A + B * t + C * Math.Cos(2.0 * Math.PI * t / Period) + D * Math.Sin(2.0 * Math.PI * t / Period);

    private static double InverseBoxCox(double z, double lambda)
        => lambda == 0.0 ? Math.Exp(z) : Math.Pow(lambda * z + 1.0, 1.0 / lambda);

    private static Vector<double> Forecast(Func<double, double> observed, double lambda, double[] periods)
    {
        var x = new Matrix<double>(N, 1);
        var y = new Vector<double>(N);
        for (int t = 0; t < N; t++)
        {
            x[t, 0] = t;
            y[t] = observed(t);
        }

        var model = new TBATSModel<double>(new TBATSModelOptions<double>
        {
            BoxCoxLambda = lambda,
            TrendDampingFactor = 1.0,
            ARMAOrder = 0,
            SeasonalPeriods = periods,
        });
        model.Train(x, y);
        return model.Forecast(y, Horizon);
    }

    [Fact]
    public void Hand_rotated_state_reproduces_the_closed_form()
    {
        // Independent check of the closed form the other facts use: step the TBATS state
        // [level, trend, s, s*] from its value before t = 0 with zero errors, observing level + trend + s.
        double w = 2.0 * Math.PI / Period;
        double level = A - B, trend = B, s = C, sStar = D;
        for (int t = 0; t < N + Horizon; t++)
        {
            double observed = level + trend + s;
            Assert.Equal(Z(t), observed, Tolerance);
            level += trend;
            double next = s * Math.Cos(w) + sStar * Math.Sin(w);
            sStar = -s * Math.Sin(w) + sStar * Math.Cos(w);
            s = next;
        }
    }

    [Fact]
    public void Untransformed_trend_plus_season_is_continued_exactly()
    {
        var forecast = Forecast(t => Z(t), 1.0, new double[] { Period });

        Assert.Equal(Horizon, forecast.Length);
        for (int h = 1; h <= Horizon; h++)
        {
            Assert.Equal(Z(N + h - 1), forecast[h - 1], Tolerance);
        }
    }

    [Fact]
    public void Box_cox_half_series_is_continued_on_the_transformed_scale()
    {
        // y = (λz + 1)^(1/λ) with λ = 0.5, so BoxCox(y) = z exactly; z stays above 1, so y > 0.
        const double lambda = 0.5;
        var forecast = Forecast(t => InverseBoxCox(Z(t), lambda), lambda, new double[] { Period });

        for (int h = 1; h <= Horizon; h++)
        {
            double expected = Math.Pow(0.5 * Z(N + h - 1) + 1.0, 2.0);
            Assert.Equal(expected, forecast[h - 1], Tolerance);
        }
    }

    [Fact]
    public void Log_transformed_exponential_growth_is_continued_exactly()
    {
        // λ = 0: log y = 1 + 0.1 t is a line, so the forecast is exp(1 + 0.1 (n + h - 1)). No seasonal period.
        var forecast = Forecast(t => Math.Exp(1.0 + 0.1 * t), 0.0, Array.Empty<double>());

        for (int h = 1; h <= Horizon; h++)
        {
            double expected = Math.Exp(1.0 + 0.1 * (N + h - 1));
            Assert.Equal(expected, forecast[h - 1], Tolerance);
        }
    }

    [Fact]
    public void A_period_that_is_not_a_whole_number_is_continued_exactly()
    {
        // A cycle of 7.5 steps, which the whole-number periods of before could not express.
        Func<double, double> cycle = t => A + (B * t) + (C * Math.Cos(2.0 * Math.PI * t / 7.5)) + (D * Math.Sin(2.0 * Math.PI * t / 7.5));
        var forecast = Forecast(cycle, 1.0, new[] { 7.5 });

        for (int h = 1; h <= Horizon; h++) Assert.Equal(cycle(N + h - 1), forecast[h - 1], Tolerance);
    }

    [Fact]
    public void Without_periods_the_model_uses_the_seasonal_period_when_one_is_set()
    {
        var (x, y) = Observed();
        double[] Periods(TBATSModelOptions<double> options)
        {
            var model = new TBATSModel<double>(options);
            model.Train(x, y);
            return (double[])model.GetModelMetadata().AdditionalInfo["SeasonalPeriods"];
        }

        Assert.Empty(new TBATSModelOptions<double>().SeasonalPeriods);
        Assert.Empty(Periods(new TBATSModelOptions<double>()));
        Assert.Equal(new[] { 5.0 }, Periods(new TBATSModelOptions<double> { SeasonalPeriod = 5 }));
        Assert.Equal(new[] { 2.5, 5.0 }, Periods(new TBATSModelOptions<double> { SeasonalPeriod = 7, SeasonalPeriods = new[] { 5.0, 2.5 } }));
    }

    // A period the series does not complete twice used to be left out without a word.
    [Theory]
    [InlineData(1.5, "at least 2")]
    [InlineData(double.NaN, "at least 2")]
    [InlineData(10.5, "21")]
    public void A_period_the_model_cannot_use_is_refused(double period, string expected)
    {
        var (x, y) = Observed();
        var model = new TBATSModel<double>(new TBATSModelOptions<double> { SeasonalPeriods = new[] { period } });
        Assert.Contains(expected, Assert.Throws<ArgumentException>(() => model.Train(x, y)).Message);
    }

    private static (Matrix<double> X, Vector<double> Y) Observed()
    {
        var x = new Matrix<double>(N, 1);
        var y = new Vector<double>(N);
        for (int t = 0; t < N; t++)
        {
            x[t, 0] = t;
            y[t] = Z(t);
        }

        return (x, y);
    }
}
