using AiDotNet.Finance.Volatility;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Finance;

/// <summary>
/// EGARCH(1,1) multi-step variance forecasts and long-run variance against Nelson's (1991) exact Gaussian closed
/// form, E[σ²_(T+h)] = (σ²_(T+1))^(β^(h−1)) · exp(ω Σ_(i&lt;h−1) β^i) · Π_(i&lt;h−1) E[exp(β^i g(z))].
/// </summary>
/// <remarks>
/// <para>The model reverted the variance linearly to exp(ω/(1−β)), the exponential of the long-run mean of
/// ln σ², which lies below E[σ²]: at arch's fit of a 1500-return series it forecast 2.0238 at h = 20 against
/// an exact 2.1393 (arch's 20000-path simulation: 2.1351).</para>
/// <para>The reference here evaluates E[exp(c·g(z))] by numerical quadrature of the Gaussian density, not by the
/// Φ form the model uses, and is itself pinned to the issue's arch-derived values from the issue's one-step
/// variance of 2.2144.</para>
/// </remarks>
public class EGarchMultiStepForecastTests
{
    // arch's EGARCH(1,1) fit quoted in the issue: mu, omega, alpha, gamma, beta.
    private const double Mu = -0.028941;
    private const double Omega = 0.0069686;
    private const double Alpha = 0.159705;
    private const double Gamma = -0.0099733;
    private const double Beta = 0.983309;

    /// <summary>E[exp(c·g(z))], z ~ N(0,1), g(z) = α(|z| − √(2/π)) + γz, by composite Simpson on [−14, 0] and [0, 14].</summary>
    private static double ExpectedExpShock(double c)
    {
        const int intervals = 4000; // per half; even
        const double limit = 14.0;
        double h = limit / intervals;
        double centre = Alpha * Math.Sqrt(2.0 / Math.PI);
        double Integrand(double z) =>
            Math.Exp((c * ((Alpha * Math.Abs(z)) + (Gamma * z) - centre)) - (0.5 * z * z)) / Math.Sqrt(2.0 * Math.PI);

        double total = 0.0;
        foreach (double sign in new[] { -1.0, 1.0 })
        {
            double sum = Integrand(0.0) + Integrand(sign * limit);
            for (int k = 1; k < intervals; k++)
            {
                sum += ((k % 2 == 1) ? 4.0 : 2.0) * Integrand(sign * k * h);
            }

            total += sum * h / 3.0;
        }

        return total;
    }

    /// <summary>The closed form for horizons 1..steps from the one-step variance, by direct products.</summary>
    private static double[] ReferencePath(double firstVariance, int steps)
    {
        var path = new double[steps];
        double logProduct = 0.0;
        for (int horizon = 1; horizon <= steps; horizon++)
        {
            if (horizon >= 2)
            {
                double c = Math.Pow(Beta, horizon - 2);
                logProduct += (Omega * c) + Math.Log(ExpectedExpShock(c));
            }

            path[horizon - 1] = Math.Exp((Math.Pow(Beta, horizon - 1) * Math.Log(firstVariance)) + logProduct);
        }

        return path;
    }

    private static double ReferenceUnconditionalVariance()
    {
        double logVariance = Omega / (1.0 - Beta);
        for (int i = 0; i < 3000; i++)
        {
            logVariance += Math.Log(ExpectedExpShock(Math.Pow(Beta, i)));
        }

        return Math.Exp(logVariance);
    }

    // Percent-scale returns (variance about 1.7, as in the issue), simulated from a seeded EGARCH path.
    private static Vector<double> Returns()
    {
        var random = new Random(2978);
        var returns = new double[400];
        double logVariance = Math.Log(1.7);
        for (int t = 0; t < returns.Length; t++)
        {
            double u1 = 1.0 - random.NextDouble();
            double u2 = random.NextDouble();
            double z = Math.Sqrt(-2.0 * Math.Log(u1)) * Math.Cos(2.0 * Math.PI * u2);
            returns[t] = Mu + (Math.Exp(0.5 * logVariance) * z);
            logVariance = Omega + (Beta * logVariance) + (Alpha * (Math.Abs(z) - Math.Sqrt(2.0 / Math.PI))) + (Gamma * z);
        }

        return new Vector<double>(returns);
    }

    [Fact]
    public void ReferenceClosedFormReproducesTheIssueValues()
    {
        // The issue's table: one-step variance 2.2144, exact E[σ²] 2.2008 / 2.1393 / 1.8747 / 1.7547.
        var path = ReferencePath(2.2144, 500);
        Assert.Equal(2.2008, path[4], 5e-4);
        Assert.Equal(2.1393, path[19], 5e-4);
        Assert.Equal(1.8747, path[99], 5e-4);
        Assert.Equal(1.7547, path[499], 5e-4);
    }

    [Fact]
    public void MultiStepForecastIsNelsonsClosedForm()
    {
        var model = new EGarchModel<double>();
        model.SetParameters(new Vector<double>(new[] { Mu, Omega, Alpha, Gamma, Beta }));
        var returns = Returns();

        double oneStep = model.ForecastNextVariance(returns);
        var volatility = model.ForecastVolatility(Tensor<double>.FromVector(returns), 500);
        var expected = ReferencePath(oneStep, 500);

        Assert.Equal(oneStep, volatility[0] * volatility[0], 1e-12 * oneStep);
        foreach (int horizon in new[] { 2, 5, 20, 100, 500 })
        {
            double variance = volatility[horizon - 1] * volatility[horizon - 1];
            Assert.True(Math.Abs(variance - expected[horizon - 1]) <= 1e-8 * expected[horizon - 1],
                $"h = {horizon}: model {variance:R}, closed form {expected[horizon - 1]:R}");
        }
    }

    [Fact]
    public void ForecastMatchesArchSimulation()
    {
        // arch 9.0.0: arch_model(r, mean="Constant", vol="EGARCH", p=1, o=1, q=1, dist="normal", rescale=False)
        //   .fix([mu, omega, alpha, gamma, beta]).forecast(horizon=500, method="simulation", simulations=20000,
        //   random_state=RandomState(2978)), with r_t = 1.3 sin(0.7 t) + 0.4 cos(1.9 t), t = 0..599.
        // h = 1 is arch's deterministic one-step variance; later horizons are simulation means, compared within four
        // of arch's own Monte Carlo standard errors (sd / sqrt(20000)).
        var returns = new double[600];
        for (int t = 0; t < returns.Length; t++) returns[t] = (1.3 * Math.Sin(0.7 * t)) + (0.4 * Math.Cos(1.9 * t));
        var model = new EGarchModel<double>();
        model.SetParameters(new Vector<double>(new[] { Mu, Omega, Alpha, Gamma, Beta }));
        var volatility = model.ForecastVolatility(Tensor<double>.FromVector(new Vector<double>(returns)), 500);

        const double archOneStep = 1.1728932157335334;
        Assert.True(Math.Abs((volatility[0] * volatility[0]) - archOneStep) <= 1e-9 * archOneStep,
            $"one-step {volatility[0] * volatility[0]:R} against arch {archOneStep:R}");

        var arch = new (int Horizon, double Mean, double StandardError)[]
        {
            (5, 1.2138935007384708, 0.0017027772303973257),
            (20, 1.343832004206648, 0.003781380005627427),
            (100, 1.6712498080971974, 0.006893353294697406),
            (500, 1.7507862044879527, 0.007310984701067009),
        };
        foreach (var (horizon, mean, standardError) in arch)
        {
            double variance = volatility[horizon - 1] * volatility[horizon - 1];
            Assert.True(Math.Abs(variance - mean) <= 4.0 * standardError,
                $"h = {horizon}: model {variance:R}, arch simulation {mean:R} (s.e. {standardError:R})");
        }
    }

    [Fact]
    public void UnconditionalVarianceIsTheLongHorizonLimit()
    {
        var model = new EGarchModel<double>();
        model.SetParameters(new Vector<double>(new[] { Mu, Omega, Alpha, Gamma, Beta }));
        double unconditional = model.GetVolatilityMetrics()["UnconditionalVariance"];

        double reference = ReferenceUnconditionalVariance();
        Assert.True(Math.Abs(unconditional - reference) <= 1e-8 * reference,
            $"model {unconditional:R}, reference {reference:R}");

        // Strictly above exp(ω/(1−β)), the long-run mean of ln σ² the model used to report (1.5182 here).
        Assert.True(unconditional > Math.Exp(Omega / (1.0 - Beta)) * 1.1);

        // The forecast converges to it: far out, the one-step variance's weight β^(h−1) has vanished.
        var volatility = model.ForecastVolatility(Tensor<double>.FromVector(Returns()), 3000);
        double far = volatility[2999] * volatility[2999];
        Assert.True(Math.Abs(far - unconditional) <= 1e-8 * unconditional, $"h = 3000: {far:R}, limit {unconditional:R}");
    }
}
