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

    // Weights, ARMA errors and starting state fitted together. The expected optimum is scipy's: the same squared innovations
    // written independently in scripts/reference-fixtures/tbats.py, minimised by Nelder-Mead from eight starts within the
    // paper's forecastibility condition. The Python tbats 1.2.1 package stops at 141.16 and 141.85, because it keeps the starting
    // state it computed for its first guess of the weights.
    [Theory]
    [InlineData(0, 129.02360828, new[] { 78.913674, 76.723856, 73.419145, 69.847029, 66.926645, 65.4025, 65.644982, 67.551109, 70.572129, 73.860555, 76.497248, 77.737701 })]
    [InlineData(1, 127.86570389, new[] { 78.842171, 76.670354, 73.344914, 69.730676, 66.753718, 65.163108, 65.334016, 67.168679, 70.123164, 73.353344, 75.941165, 77.140669 })]
    public void The_fit_reaches_the_least_squared_innovations(int order, double squared, double[] ahead)
    {
        long state = 77;
        double Uniform() => (state = state * 16807 % 2147483647) / 2147483647.0;
        double w = 2.0 * Math.PI / 12, level = 50.0, trend = 0.2, s = 6.0, sStar = -3.0, error = 0.0;
        var x = new Matrix<double>(120, 1);
        var y = new Vector<double>(120);
        for (int t = 0; t < 120; t++)
        {
            double radius = Math.Sqrt(-2.0 * Math.Log(Uniform()));
            error = (0.5 * error) + (radius * Math.Cos(2.0 * Math.PI * Uniform()));
            x[t, 0] = t;
            y[t] = level + trend + s + error;
            level += trend + (0.3 * error);
            trend += 0.01 * error;
            (s, sStar) = ((s * Math.Cos(w)) + (sStar * Math.Sin(w)) + (0.05 * error), (sStar * Math.Cos(w)) - (s * Math.Sin(w)));
        }

        var model = new TBATSModel<double>(new TBATSModelOptions<double>
        {
            SeasonalPeriods = new[] { 12.0 }, ARMAOrder = order, MaxIterations = 20000, Tolerance = 1e-12,
        });
        model.Train(x, y);
        var fitted = model.Predict(x);
        double total = 0.0;
        for (int t = 0; t < 120; t++) total += (y[t] - fitted[t]) * (y[t] - fitted[t]);
        var forecast = model.Forecast(y, 12);
        string found = $"{total:R}: {string.Join(" ", forecast.ToArray())}";
        Assert.True(total < squared * 1.001, found);
        Assert.True(total > squared * 0.99, found);
        for (int h = 0; h < 12; h++) Assert.True(Math.Abs(forecast[h] - ahead[h]) < 0.05, found);
    }

    // Standard normal shocks from a fixed generator, run through 1 - phi L ... = 1 + theta L ....
    private static double[] ArmaSeries(double[] phi, double[] theta, long seed, int count)
    {
        long state = seed;
        double Uniform() => (state = state * 16807 % 2147483647) / 2147483647.0;
        var values = new double[count];
        var shocks = new double[count];
        for (int t = 0; t < count; t++)
        {
            double radius = Math.Sqrt(-2.0 * Math.Log(Uniform()));
            shocks[t] = values[t] = radius * Math.Cos(2.0 * Math.PI * Uniform());
            for (int i = 1; i <= Math.Min(phi.Length, t); i++) values[t] += phi[i - 1] * values[t - i];
            for (int i = 1; i <= Math.Min(theta.Length, t); i++) values[t] += theta[i - 1] * shocks[t - i];
        }

        return values;
    }

    // The orders the stepwise procedure of Hyndman and Khandakar (2008, section 3.2) reaches when each model is fitted by the
    // exact likelihood of statsmodels 0.15.0 (SARIMAX without a constant, the best of three starts).
    [Theory]
    [InlineData(new double[0], new double[0], 7, 2, 0)]
    [InlineData(new[] { 0.7 }, new double[0], 7, 1, 0)]
    [InlineData(new double[0], new[] { 0.6 }, 7, 1, 1)]
    [InlineData(new[] { 0.5, -0.4 }, new double[0], 7, 2, 3)]
    [InlineData(new[] { 0.6 }, new[] { 0.5 }, 7, 1, 1)]
    [InlineData(new double[0], new double[0], 21, 0, 0)]
    [InlineData(new[] { -0.7 }, new double[0], 77, 1, 0)]
    [InlineData(new double[0], new[] { -0.5, 0.4 }, 3, 0, 2)]
    public void The_error_orders_are_those_of_the_published_stepwise_procedure(double[] phi, double[] theta, long seed, int p, int q)
    {
        var (ar, ma) = TBATSModel<double>.ChooseErrorModel(ArmaSeries(phi, theta, seed, 200), 100);
        Assert.Equal((p, q), (ar.Length, ma.Length));
    }

    [Fact]
    public void The_model_adds_arma_errors_only_when_they_lower_its_aic()
    {
        const int count = 120;
        (double Aic, int P, int Q, double[] Ahead) Fit(double[] errors, int order)
        {
            var x = new Matrix<double>(count, 1);
            var y = new Vector<double>(count);
            for (int t = 0; t < count; t++)
            {
                x[t, 0] = t;
                y[t] = 50.0 + (0.2 * t) + (6.0 * Math.Cos(2.0 * Math.PI * t / 12)) - (3.0 * Math.Sin(2.0 * Math.PI * t / 12)) + errors[t];
            }

            var model = new TBATSModel<double>(new TBATSModelOptions<double> { SeasonalPeriods = new[] { 12.0 }, ARMAOrder = order });
            model.Train(x, y);
            var fitted = model.Predict(x);
            double squares = 0.0;
            for (int t = 0; t < count; t++) squares += (y[t] - fitted[t]) * (y[t] - fitted[t]);
            var info = model.GetModelMetadata().AdditionalInfo;
            int p = (int)info["AutoregressiveOrder"], q = (int)info["MovingAverageOrder"];
            return ((count * Math.Log(squares)) + (2.0 * (p + q)), p, q, model.Forecast(y, 12).ToArray());
        }

        Assert.Equal(-1, new TBATSModelOptions<double>().ARMAOrder);

        // Errors that swing back and forth, which a level cannot follow.
        double[] swinging = ArmaSeries(new[] { -0.7 }, Array.Empty<double>(), 77, count);
        var chosen = Fit(swinging, -1);
        var plain = Fit(swinging, 0);
        Assert.True(chosen.P + chosen.Q > 0);
        Assert.True(chosen.Aic < plain.Aic - 10.0, $"{chosen.Aic} against {plain.Aic}");

        // These have hardly any memory: an ARMA(1, 1) model fits them closer, but not by its two coefficients' worth.
        double[] weak = ArmaSeries(new[] { -0.5 }, new[] { 0.6 }, 5, count);
        chosen = Fit(weak, -1);
        plain = Fit(weak, 0);
        Assert.Equal((0, 0), (chosen.P, chosen.Q));
        Assert.Equal(plain.Ahead, chosen.Ahead);
        var configured = Fit(weak, 1);
        Assert.Equal((1, 1), (configured.P, configured.Q));
        Assert.InRange(configured.Aic, plain.Aic, plain.Aic + 4.0);

        var refused = new TBATSModel<double>(new TBATSModelOptions<double> { ARMAOrder = -2 });
        var (times, series) = Observed();
        Assert.Contains("ARMAOrder", Assert.Throws<InvalidOperationException>(() => refused.Train(times, series)).Message);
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
