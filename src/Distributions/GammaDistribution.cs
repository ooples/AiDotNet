namespace AiDotNet.Distributions;

/// <summary>
/// Represents a Gamma probability distribution.
/// </summary>
/// <remarks>
/// <para>
/// The Gamma distribution is a two-parameter family of continuous probability distributions
/// commonly used to model waiting times, insurance claim amounts, and other positive-valued phenomena.
/// </para>
/// <para>
/// <b>For Beginners:</b> The Gamma distribution is for modeling positive values only (like time
/// until an event, or amounts of money). It's very flexible - with shape=1 it becomes an
/// exponential distribution, and with large shape it approaches a Normal distribution.
/// The shape controls how "peaked" the distribution is, while rate controls how spread out.
/// </para>
/// <para>
/// PDF: f(x) = (β^α / Γ(α)) * x^(α-1) * exp(-βx) for x > 0
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
public class GammaDistribution<T> : DistributionBase<T>
{
    private T _shape;  // α (alpha)
    private T _rate;   // β (beta)

    /// <summary>
    /// Initializes a new Gamma distribution with specified shape and rate.
    /// </summary>
    /// <param name="shape">The shape parameter (α, must be positive).</param>
    /// <param name="rate">The rate parameter (β, must be positive).</param>
    public GammaDistribution(T shape, T rate)
    {
        if (NumOps.Compare(shape, Zero) <= 0)
            throw new ArgumentOutOfRangeException(nameof(shape), "Shape must be positive.");
        if (NumOps.Compare(rate, Zero) <= 0)
            throw new ArgumentOutOfRangeException(nameof(rate), "Rate must be positive.");

        _shape = shape;
        _rate = rate;
    }

    /// <inheritdoc/>
    public override int NumParameters => 2;

    /// <inheritdoc/>
    public override Vector<T> Parameters
    {
        get => new Vector<T>(new[] { _shape, _rate });
        set
        {
            if (value.Length != 2)
                throw new ArgumentException("Gamma distribution requires exactly 2 parameters.");
            if (NumOps.Compare(value[0], Zero) <= 0)
                throw new ArgumentOutOfRangeException(nameof(value), "Shape must be positive.");
            if (NumOps.Compare(value[1], Zero) <= 0)
                throw new ArgumentOutOfRangeException(nameof(value), "Rate must be positive.");

            _shape = value[0];
            _rate = value[1];
        }
    }

    /// <inheritdoc/>
    public override string[] ParameterNames => ["shape", "rate"];

    /// <summary>
    /// Gets the shape parameter (α).
    /// </summary>
    public T Shape => _shape;

    /// <summary>
    /// Gets the rate parameter (β).
    /// </summary>
    public T Rate => _rate;

    /// <summary>
    /// Gets the scale parameter (1/β).
    /// </summary>
    public T Scale => NumOps.Divide(One, _rate);

    /// <inheritdoc/>
    public override T Mean => NumOps.Divide(_shape, _rate);

    /// <inheritdoc/>
    public override T Variance => NumOps.Divide(_shape, NumOps.Multiply(_rate, _rate));

    /// <inheritdoc/>
    public override T Pdf(T x)
    {
        if (NumOps.Compare(x, Zero) <= 0)
            return Zero;

        double xVal = NumOps.ToDouble(x);
        double alpha = NumOps.ToDouble(_shape);
        double beta = NumOps.ToDouble(_rate);

        double logPdf = alpha * Math.Log(beta) - LogGamma(alpha) +
                        (alpha - 1) * Math.Log(xVal) - beta * xVal;

        return NumOps.FromDouble(Math.Exp(logPdf));
    }

    /// <inheritdoc/>
    public override T LogPdf(T x)
    {
        if (NumOps.Compare(x, Zero) <= 0)
            return NumOps.MinValue;

        double xVal = NumOps.ToDouble(x);
        double alpha = NumOps.ToDouble(_shape);
        double beta = NumOps.ToDouble(_rate);

        return NumOps.FromDouble(alpha * Math.Log(beta) - LogGamma(alpha) +
                                 (alpha - 1) * Math.Log(xVal) - beta * xVal);
    }

    /// <inheritdoc/>
    public override T Cdf(T x)
    {
        if (NumOps.Compare(x, Zero) <= 0)
            return Zero;

        double xVal = NumOps.ToDouble(x);
        double alpha = NumOps.ToDouble(_shape);
        double beta = NumOps.ToDouble(_rate);

        return NumOps.FromDouble(GammaIncomplete(alpha, beta * xVal));
    }

    /// <inheritdoc/>
    public override T InverseCdf(T p)
    {
        double pVal = NumOps.ToDouble(p);
        if (double.IsNaN(pVal) || pVal < 0 || pVal > 1)
            throw new ArgumentOutOfRangeException(nameof(p), "Probability must be in [0, 1].");

        if (pVal == 0) return Zero;
        if (pVal == 1) return NumOps.MaxValue;

        double alpha = NumOps.ToDouble(_shape);
        double beta = NumOps.ToDouble(_rate);

        // Newton on log P(alpha, x) (or log Q in the upper half) with a bisection bracket, so the quantile
        // converges in relative terms however small p is (scipy.stats.gamma.ppf).
        // Far in the lower tail P(alpha, x) = x^alpha / Γ(alpha + 1) (1 + O(x)), so the unit-rate quantile is taken
        // in log form and the rate applied before exponentiating: the unit-rate value can underflow a double while
        // the scaled quantile is representable.
        double logUnitQuantile = (Math.Log(pVal) + StatisticalSpecialFunctions.LogGamma(alpha + 1.0)) / alpha;
        if (logUnitQuantile < -600.0)
        {
            return NumOps.FromDouble(Math.Exp(logUnitQuantile - Math.Log(beta)));
        }

        return NumOps.FromDouble(StatisticalSpecialFunctions.InverseRegularizedGammaP(alpha, pVal) / beta);
    }

    /// <inheritdoc/>
    public override Vector<T> GradLogPdf(T x)
    {
        if (NumOps.Compare(x, Zero) <= 0)
            return new Vector<T>(new[] { NumOps.FromDouble(double.NaN), NumOps.FromDouble(double.NaN) });

        double xVal = NumOps.ToDouble(x);
        double alpha = NumOps.ToDouble(_shape);
        double beta = NumOps.ToDouble(_rate);

        // d/d(shape) log(pdf) = log(beta) - digamma(alpha) + log(x)
        double gradShape = Math.Log(beta) - Digamma(alpha) + Math.Log(xVal);

        // d/d(rate) log(pdf) = alpha/beta - x
        double gradRate = alpha / beta - xVal;

        return new Vector<T>(new[] { NumOps.FromDouble(gradShape), NumOps.FromDouble(gradRate) });
    }

    /// <inheritdoc/>
    public override Matrix<T> FisherInformation()
    {
        double alpha = NumOps.ToDouble(_shape);
        double beta = NumOps.ToDouble(_rate);

        // Fisher Information for Gamma(α, β):
        // I = [[trigamma(α), -1/β], [-1/β, α/β²]]

        double iAlpha = Trigamma(alpha);
        double iAlphaBeta = -1.0 / beta;
        double iBeta = alpha / (beta * beta);

        return new Matrix<T>(new T[,]
        {
            { NumOps.FromDouble(iAlpha), NumOps.FromDouble(iAlphaBeta) },
            { NumOps.FromDouble(iAlphaBeta), NumOps.FromDouble(iBeta) }
        });
    }

    /// <inheritdoc/>
    public override T Sample(Random random)
    {
        double alpha = NumOps.ToDouble(_shape);
        double beta = NumOps.ToDouble(_rate);

        return NumOps.FromDouble(SampleGamma(random, alpha, beta));
    }

    private static double SampleGamma(Random random, double shape, double rate)
    {
        // Marsaglia and Tsang's method
        if (shape < 1)
        {
            return SampleGamma(random, shape + 1, rate) * Math.Pow(random.NextDouble(), 1 / shape);
        }

        double d = shape - 1.0 / 3.0;
        double c = 1.0 / Math.Sqrt(9.0 * d);

        while (true)
        {
            double x, v;
            do
            {
                x = BoxMullerNormal(random);
                v = 1 + c * x;
            } while (v <= 0);

            v = v * v * v;
            double u = random.NextDouble();

            if (u < 1 - 0.0331 * x * x * x * x)
                return d * v / rate;

            if (Math.Log(u) < 0.5 * x * x + d * (1 - v + Math.Log(v)))
                return d * v / rate;
        }
    }

    /// <summary>
    /// Computes the regularized lower incomplete gamma function.
    /// </summary>
    private static double GammaIncomplete(double a, double x)
    {
        if (x < 0 || a <= 0)
            throw new ArgumentException("Invalid arguments for incomplete gamma function.");

        return StatisticalSpecialFunctions.RegularizedGammaP(a, x);
    }



    /// <summary>
    /// Creates a Gamma distribution from mean and variance.
    /// </summary>
    public static GammaDistribution<T> FromMeanVariance(T mean, T variance)
    {
        // mean = α/β, variance = α/β²
        // => α = mean²/variance, β = mean/variance
        T meanSquared = NumOps.Multiply(mean, mean);
        T shape = NumOps.Divide(meanSquared, variance);
        T rate = NumOps.Divide(mean, variance);
        return new GammaDistribution<T>(shape, rate);
    }
}
