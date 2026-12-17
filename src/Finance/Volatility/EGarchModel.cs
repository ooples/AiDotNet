using AiDotNet.Attributes;
using AiDotNet.Enums;

namespace AiDotNet.Finance.Volatility;

/// <summary>
/// EGARCH(1,1) — Nelson (1991, "Conditional Heteroskedasticity in Asset Returns: A New Approach",
/// Econometrica 59). Models LOG conditional variance, so positivity holds automatically and the leverage
/// effect enters linearly in the standardized shock z = ε/σ:
/// <code>ln σ²_t = ω + β·ln σ²_{t-1} + α·(|z_{t-1}| − E|z|) + γ·z_{t-1}</code>
/// with E|z| = √(2/π) for Gaussian innovations, and |β| &lt; 1 for stationarity. γ &lt; 0 captures the
/// leverage effect (negative returns raise vol more). Fit by maximum likelihood.
/// </summary>
[ModelDomain(ModelDomain.Finance)]
[ModelCategory(ModelCategory.TimeSeriesModel)]
[ModelTask(ModelTask.Forecasting)]
[ModelComplexity(ModelComplexity.Low)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("Conditional Heteroskedasticity in Asset Returns: A New Approach", "https://doi.org/10.2307/2938260", Year = 1991, Authors = "Daniel B. Nelson")]
public sealed class EGarchModel<T> : ClassicalVolatilityModelBase<T>
{
    private const double ExpAbsZ = 0.7978845608028654; // E|z| = √(2/π) for a standard normal

    /// <summary>arch's cap on ln σ² (ln of the largest double, less 0.1).</summary>
    private const double LogVarianceMax = 709.682712;

    /// <summary>ln(1e-18): the floor <see cref="NextVariance"/> puts on the previous variance.</summary>
    private const double LogVarianceMin = -41.446531673892821;

    /// <inheritdoc/>
    public override string ModelName => "EGARCH(1,1)";

    /// <inheritdoc/>
    public override int ParameterCount => 5; // μ, ω, α, γ, β

    /// <inheritdoc/>
    protected override Vector<T> InitialGuess(T sampleVariance)
        // ω chosen so the implied unconditional variance ≈ sample variance: ω = (1−β)·ln(sampleVar).
        => new(new[]
        {
            NumOps.Multiply(NumOps.FromDouble(0.05), NumOps.Log(Garch11Model<T>.Floor(sampleVariance, 1e-8))),
            NumOps.FromDouble(0.1),
            NumOps.FromDouble(-0.05),
            NumOps.FromDouble(0.95),
        });

    /// <inheritdoc/>
    protected override Vector<T> ToNatural(Vector<T> u)
    {
        // β = tanh(u3) = 2·sigmoid(2·u3) − 1 ∈ (−1, 1); ω, α, γ free
        T two = NumOps.FromDouble(2.0);
        T beta = NumOps.Subtract(NumOps.Multiply(two, Garch11Model<T>.Sigmoid(NumOps.Multiply(two, u[3]))), NumOps.One);
        return new Vector<T>(new[] { u[0], u[1], u[2], beta });
    }

    /// <inheritdoc/>
    protected override Vector<T> ToUnconstrained(Vector<T> p)
    {
        T low = NumOps.FromDouble(-1.0 + 1e-9);
        T high = NumOps.FromDouble(1.0 - 1e-9);
        T beta = NumOps.LessThan(p[3], low) ? low : NumOps.GreaterThan(p[3], high) ? high : p[3];
        T atanh = NumOps.Multiply(NumOps.FromDouble(0.5),
            NumOps.Log(NumOps.Divide(NumOps.Add(NumOps.One, beta), NumOps.Subtract(NumOps.One, beta))));
        return new Vector<T>(new[] { p[0], p[1], p[2], atanh });
    }

    /// <inheritdoc/>
    /// <remarks>arch's EGARCH backcasts ln σ²: the log of the GARCH backcast.</remarks>
    protected override T Backcast(Tensor<T> residuals) => NumOps.Log(base.Backcast(residuals));

    /// <inheritdoc/>
    protected override T NextVariance(T prevVariance, T prevResidual, Vector<T> p)
    {
        T variance = Garch11Model<T>.Floor(prevVariance, 1e-18);
        T z = NumOps.Divide(prevResidual, NumOps.Sqrt(variance));
        T lnNext = NumOps.Add(
            NumOps.Add(p[0], NumOps.Multiply(p[3], NumOps.Log(variance))),
            NumOps.Add(NumOps.Multiply(p[1], NumOps.Subtract(NumOps.Abs(z), NumOps.FromDouble(ExpAbsZ))),
                NumOps.Multiply(p[2], z)));
        return NumOps.Exp(lnNext);
    }

    /// <inheritdoc/>
    /// <remarks>
    /// <para>arch's <c>egarch_recursion</c>: ln σ²_0 = ω + β·backcast and, for t ≥ 1,
    /// ln σ²_t = ω + α·(|z_(t-1)| − √(2/π)) + γ·z_(t-1) + β·ln σ²_(t-1) with z = ε/σ.</para>
    /// <para>The shock of step t depends on ln σ²_(t-1) through z = ε·exp(−ln σ²/2), so unlike the GARCH and
    /// GJR paths this recursion is not linear in its state and has no whole-tensor closed form. It is evaluated
    /// as the one-pass causal recursion it is, in double, and the path is rounded to
    /// <typeparamref name="T"/> once. Solving it as a fixed point of whole-tensor sweeps costs one full
    /// linear-recurrence solve per sweep and needs up to n + 1 sweeps wherever the map is not a contraction,
    /// which the simplex search visits: a fit of 600 returns took 22 s and one of 1500 did not finish in
    /// two minutes, against milliseconds for the single pass.</para>
    /// <para>As in <see cref="NextVariance"/>, the previous variance enters each step floored at 1e-18, in both
    /// the standardized shock and the β term. The floor keeps z = ε·exp(−ln σ²/2) finite: without it a very
    /// negative ln σ² (or a −∞ backcast from an all-zero residual series) overflowed exp, and 0·∞ made the path
    /// NaN. As in arch, a ln σ² above the cap is stored capped and the capped value feeds the next step.</para>
    /// </remarks>
    protected override Tensor<T> VariancePath(Tensor<T> residuals, T backcast, Vector<T> p)
    {
        var engine = AiDotNetEngine.Current;
        int n = residuals.Length;
        double omega = NumOps.ToDouble(p[0]);
        double alpha = NumOps.ToDouble(p[1]);
        double gamma = NumOps.ToDouble(p[2]);
        double beta = NumOps.ToDouble(p[3]);
        double centre = alpha * ExpAbsZ;
        double presample = NumOps.ToDouble(backcast);

        // Contiguous() first: Cast on a narrowed view reads from the start of the backing storage.
        double[] shocks = residuals.Contiguous().Cast<double>().ToArray();
        var logVariance = new double[n];

        // ln σ²_0 = ω + β·backcast (no pre-sample shock); ln σ²_t = ω + shock_(t-1) + β·ln σ²_(t-1).
        double previous = presample > LogVarianceMin ? presample : LogVarianceMin;
        double shock = 0.0;
        for (int t = 0; t < n; t++)
        {
            double current = Math.Min(omega + shock + (beta * previous), LogVarianceMax);
            logVariance[t] = current;
            previous = Math.Max(current, LogVarianceMin);
            double z = shocks[t] * Math.Exp(-0.5 * previous);
            shock = (alpha * Math.Abs(z)) + (gamma * z) - centre;
        }

        return engine.TensorExp(new Tensor<double>(logVariance, new[] { n })).Cast<T>();
    }

    /// <inheritdoc/>
    /// <remarks>
    /// <para>E[σ²] of the stationary process: the h → ∞ limit of <see cref="ForecastVariancePath"/>'s closed form,
    /// exp(ω/(1−β)) · Π_(i≥0) E[exp(β^i·g(z))]. It is not exp(ω/(1−β)): that is the exponential of the long-run
    /// mean of ln σ², which Jensen's inequality and the variance of the shock g(z) put below E[σ²].</para>
    /// <para>For |β| ≥ 1 the log-variance is not stationary and the variance has no finite mean: the result is
    /// the cap on ln σ² (exp of 709.68).</para>
    /// </remarks>
    protected override T UnconditionalVariance(Vector<T> p)
    {
        double omega = NumOps.ToDouble(p[0]);
        double alpha = NumOps.ToDouble(p[1]);
        double gamma = NumOps.ToDouble(p[2]);
        double beta = NumOps.ToDouble(p[3]);
        return NumOps.FromDouble(Math.Exp(Math.Min(LogUnconditionalVariance(omega, alpha, gamma, beta), LogVarianceMax)));
    }

    /// <inheritdoc/>
    /// <remarks>
    /// <para>Nelson (1991), Gaussian z. Unrolling ln σ²_(T+h) = ω + β·ln σ²_(T+h−1) + g(z_(T+h−1)) from T+1, with
    /// g(z) = α(|z| − √(2/π)) + γz and the future shocks independent standard normals:</para>
    /// <code>E[σ²_(T+h)] = (σ²_(T+1))^(β^(h−1)) · exp(ω·Σ_(i&lt;h−1) β^i) · Π_(i&lt;h−1) E[exp(β^i·g(z))]</code>
    /// <para>with E[exp(c·g(z))] = exp(−cα√(2/π))·[e^((c(α+γ))²/2)·Φ(c(α+γ)) + e^((c(α−γ))²/2)·Φ(c(α−γ))]. The
    /// log-variance reverts geometrically at rate β; the variance does not, so the GARCH-style linear reversion the
    /// base class applies underestimates every horizon past the first.</para>
    /// <para>Evaluated in log space, in double: h = 1 is σ²_(T+1) itself, and each further horizon adds one term to
    /// the running sum. As in the variance path, ln σ² is capped at ln(double.MaxValue) − 0.1.</para>
    /// </remarks>
    protected override Tensor<T> ForecastVariancePath(T nextVariance, Vector<T> p, int steps)
    {
        double omega = NumOps.ToDouble(p[0]);
        double alpha = NumOps.ToDouble(p[1]);
        double gamma = NumOps.ToDouble(p[2]);
        double beta = NumOps.ToDouble(p[3]);
        double first = NumOps.ToDouble(nextVariance);
        double logFirst = Math.Log(first > 0.0 ? first : 1e-18);

        var variance = new double[steps];
        variance[0] = first;

        // ln E[σ²_(T+h)] = β^(h−1)·ln σ²_(T+1) + Σ_(i<h−1) (ω·β^i + ln E[exp(β^i·g(z))]).
        double accumulated = 0.0;
        double betaPower = 1.0; // β^(i) for the term i = h − 1 added at index h
        for (int h = 1; h < steps; h++)
        {
            accumulated += (omega * betaPower) + LogExpectedExpShock(betaPower, alpha, gamma);
            betaPower *= beta;
            // betaPower is now β^h: the exponent on σ²_(T+1) at index h (horizon h + 1).
            variance[h] = Math.Exp(Math.Min((betaPower * logFirst) + accumulated, LogVarianceMax));
        }

        return new Tensor<double>(variance, new[] { steps }).Cast<T>();
    }

    /// <summary>ln E[exp(c·g(z))] for z ~ N(0, 1) and g(z) = α(|z| − √(2/π)) + γz.</summary>
    /// <remarks>
    /// E[exp(c·g(z))] = exp(−cα√(2/π))·[e^(a²/2)·Φ(a) + e^(b²/2)·Φ(b)], a = c(α+γ), b = c(α−γ): the z &gt; 0 half
    /// is E[e^(az); z &gt; 0] = e^(a²/2)Φ(a) and the z &lt; 0 half E[e^(−bz); z &lt; 0] = e^(b²/2)Φ(b). The two are
    /// combined in log space so a large exponent cannot overflow before the sum.
    /// </remarks>
    private static double LogExpectedExpShock(double c, double alpha, double gamma)
    {
        double a = c * (alpha + gamma);
        double b = c * (alpha - gamma);
        double logA = (0.5 * a * a) + LogNormalCdf(a);
        double logB = (0.5 * b * b) + LogNormalCdf(b);
        double high = Math.Max(logA, logB);
        double low = Math.Min(logA, logB);
        double logSum = double.IsNegativeInfinity(high)
            ? double.NegativeInfinity
            : high + Math.Log(1.0 + Math.Exp(low - high));
        return (-c * alpha * ExpAbsZ) + logSum;
    }

    /// <summary>ln Φ(x), finite far into the lower tail where Φ itself underflows.</summary>
    private static double LogNormalCdf(double x)
    {
        if (x > -30.0)
        {
            return Math.Log(AiDotNet.Helpers.StatisticalSpecialFunctions.NormalCdf(x));
        }

        // Mills-ratio asymptote: Φ(x) ≈ φ(x)/|x| · (1 − 1/x² + 3/x⁴) for x → −∞.
        double inverseSquare = 1.0 / (x * x);
        return (-0.5 * x * x) - Math.Log(-x) - (0.5 * Math.Log(2.0 * Math.PI))
            + Math.Log(1.0 - inverseSquare + (3.0 * inverseSquare * inverseSquare));
    }

    /// <summary>
    /// ln E[σ²] of the stationary EGARCH(1,1): ω/(1−β) + Σ_(i≥0) ln E[exp(β^i·g(z))], or the cap on ln σ² when
    /// |β| ≥ 1 (no stationary mean).
    /// </summary>
    /// <remarks>
    /// The terms are summed exactly while |β^i| ≥ 1e-6. Below that the second-order expansion
    /// ln E[exp(c·g)] = c²·Var(g)/2 + O(c³), Var(g) = α²(1 − 2/π) + γ² (E[g] = 0 and Cov(|z|, z) = 0), is exact to
    /// about 1e-18 per term, and its geometric tail Var(g)/2 · β^(2k)/(1 − β²) closes the sum.
    /// </remarks>
    private static double LogUnconditionalVariance(double omega, double alpha, double gamma, double beta)
    {
        if (!(Math.Abs(beta) < 1.0))
        {
            return LogVarianceMax;
        }

        const double tailThreshold = 1e-6;
        const int maxTerms = 2_000_000; // reached only for |β| > 0.999993
        double sum = omega / (1.0 - beta);
        double power = 1.0;
        int terms = 0;
        while (Math.Abs(power) >= tailThreshold && terms < maxTerms)
        {
            sum += LogExpectedExpShock(power, alpha, gamma);
            power *= beta;
            terms++;
        }

        double shockVariance = (alpha * alpha * (1.0 - (ExpAbsZ * ExpAbsZ))) + (gamma * gamma);
        sum += 0.5 * shockVariance * power * power / (1.0 - (beta * beta));
        return sum;
    }

    /// <inheritdoc/>
    protected override T MeanReversionSpeed(Vector<T> p) => p[3];

    /// <inheritdoc/>
    protected override ClassicalVolatilityModelBase<T> CreateInstance() => new EGarchModel<T>();
}
