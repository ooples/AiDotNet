using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;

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
    private static readonly string[] _parameterNames = ["shape", "rate"];

    private T _shape;  // α (alpha)
    private T _rate;   // β (beta)
    private double _alpha;
    private double _beta;
    private double _invBeta;
    private double _alphaMinus1;
    private double _logConst;
    private double _gradShapeConst;
    private double _meanDouble;
    private double _sampleD;
    private double _sampleC;
    private double _invAlpha;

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
        UpdateCachedValues();
    }

    private void UpdateCachedValues()
    {
        _alpha = NumOps.ToDouble(_shape);
        _beta = NumOps.ToDouble(_rate);
        _invBeta = 1.0 / _beta;
        _alphaMinus1 = _alpha - 1.0;
        double logBeta = Math.Log(_beta);
        _logConst = _alpha * logBeta - LogGamma(_alpha);
        _gradShapeConst = logBeta - Digamma(_alpha);
        _meanDouble = _alpha * _invBeta;
        ComputeGammaSampleParams(_alpha, out _sampleD, out _sampleC, out _invAlpha);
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
            UpdateCachedValues();
        }
    }

    /// <inheritdoc/>
    public override string[] ParameterNames => _parameterNames;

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
        double xVal = NumOps.ToDouble(x);
        if (xVal <= 0.0)
            return Zero;

        double logPdf = _logConst + _alphaMinus1 * Math.Log(xVal) - _beta * xVal;
        return NumOps.FromDouble(Math.Exp(logPdf));
    }

    /// <inheritdoc/>
    public override T LogPdf(T x)
    {
        double xVal = NumOps.ToDouble(x);
        if (xVal <= 0.0)
            return NumOps.MinValue;

        return NumOps.FromDouble(_logConst + _alphaMinus1 * Math.Log(xVal) - _beta * xVal);
    }

    /// <inheritdoc/>
    public override T Cdf(T x)
    {
        double xVal = NumOps.ToDouble(x);
        if (xVal <= 0.0)
            return Zero;

        return NumOps.FromDouble(GammaIncomplete(_alpha, _beta * xVal));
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
        double xVal = NumOps.ToDouble(x);
        var grad = new Vector<T>(2);
        if (xVal <= 0.0)
        {
            T nan = NumOps.FromDouble(double.NaN);
            grad[0] = nan;
            grad[1] = nan;
            return grad;
        }

        // d/d(shape) log(pdf) = log(beta) - digamma(alpha) + log(x)
        grad[0] = NumOps.FromDouble(_gradShapeConst + Math.Log(xVal));

        // d/d(rate) log(pdf) = alpha/beta - x
        grad[1] = NumOps.FromDouble(_meanDouble - xVal);

        return grad;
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
        bool hasSpare = false;
        double spare = 0.0;
        return NumOps.FromDouble(SampleGammaFast(random, _alpha, _sampleD, _sampleC, _invBeta, _invAlpha, ref hasSpare, ref spare));
    }

    [AiDotNet.Attributes.ScalarKernel("Stochastic sampling draws sequential Marsaglia-Tsang variates from Random")]
    internal override void FillSamples(Random random, Span<T> destination)
    {
        bool hasSpare = false;
        double spare = 0.0;
        double alpha = _alpha;
        double d = _sampleD;
        double c = _sampleC;
        double invBeta = _invBeta;
        double invAlpha = _invAlpha;
        if (typeof(T) == typeof(double))
        {
            ref double destRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(destination));
            for (int i = 0; i < destination.Length; i++)
            {
                Unsafe.Add(ref destRef, i) = SampleGammaFast(random, alpha, d, c, invBeta, invAlpha, ref hasSpare, ref spare);
            }
            return;
        }

        for (int i = 0; i < destination.Length; i++)
        {
            destination[i] = NumOps.FromDouble(SampleGammaFast(random, alpha, d, c, invBeta, invAlpha, ref hasSpare, ref spare));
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
