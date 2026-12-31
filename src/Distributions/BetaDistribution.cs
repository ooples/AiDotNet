using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;

namespace AiDotNet.Distributions;

/// <summary>
/// Represents a Beta probability distribution.
/// </summary>
/// <remarks>
/// <para>
/// The Beta distribution is defined on the interval [0, 1] and is commonly used to model
/// random variables that represent proportions, probabilities, or bounded rates.
/// It's conjugate prior to the Binomial distribution in Bayesian statistics.
/// </para>
/// <para>
/// <b>For Beginners:</b> The Beta distribution is perfect for modeling probabilities or
/// percentages (values between 0 and 1). Its shape is very flexible:
/// - α = β = 1: Uniform distribution
/// - α = β &gt; 1: Bell-shaped, peaked at 0.5
/// - α &gt; β: Skewed toward 1 (high probabilities more likely)
/// - α &lt; β: Skewed toward 0 (low probabilities more likely)
/// It's used extensively in A/B testing and Bayesian inference.
/// </para>
/// <para>
/// PDF: f(x) = (x^(α-1) * (1-x)^(β-1)) / B(α,β) for x ∈ [0,1]
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
public class BetaDistribution<T> : DistributionBase<T>
{
    private static readonly string[] _parameterNames = ["alpha", "beta"];

    private T _alpha;
    private T _beta;
    private double _a;
    private double _b;
    private double _aMinus1;
    private double _bMinus1;
    private double _negLogBeta;
    private double _gradAlphaConst;
    private double _gradBetaConst;
    private double _sampleDA, _sampleCA, _invA;
    private double _sampleDB, _sampleCB, _invB;

    /// <summary>
    /// Initializes a new Beta distribution.
    /// </summary>
    /// <param name="alpha">The first shape parameter (α, must be positive).</param>
    /// <param name="beta">The second shape parameter (β, must be positive).</param>
    public BetaDistribution(T alpha, T beta)
    {
        if (NumOps.Compare(alpha, Zero) <= 0)
            throw new ArgumentOutOfRangeException(nameof(alpha), "Alpha must be positive.");
        if (NumOps.Compare(beta, Zero) <= 0)
            throw new ArgumentOutOfRangeException(nameof(beta), "Beta must be positive.");

        _alpha = alpha;
        _beta = beta;
        UpdateCachedValues();
    }

    private void UpdateCachedValues()
    {
        _a = NumOps.ToDouble(_alpha);
        _b = NumOps.ToDouble(_beta);
        _aMinus1 = _a - 1.0;
        _bMinus1 = _b - 1.0;
        _negLogBeta = -(LogGamma(_a) + LogGamma(_b) - LogGamma(_a + _b));
        double psiAB = Digamma(_a + _b);
        _gradAlphaConst = psiAB - Digamma(_a);
        _gradBetaConst = psiAB - Digamma(_b);
        ComputeGammaSampleParams(_a, out _sampleDA, out _sampleCA, out _invA);
        ComputeGammaSampleParams(_b, out _sampleDB, out _sampleCB, out _invB);
    }

    /// <summary>
    /// Initializes a uniform Beta distribution (α=1, β=1).
    /// </summary>
    public BetaDistribution() : this(NumOps.One, NumOps.One)
    {
    }

    /// <inheritdoc/>
    public override int NumParameters => 2;

    /// <inheritdoc/>
    public override Vector<T> Parameters
    {
        get => new Vector<T>(new[] { _alpha, _beta });
        set
        {
            if (value.Length != 2)
                throw new ArgumentException("Beta distribution requires exactly 2 parameters.");
            if (NumOps.Compare(value[0], Zero) <= 0)
                throw new ArgumentOutOfRangeException(nameof(value), "Alpha must be positive.");
            if (NumOps.Compare(value[1], Zero) <= 0)
                throw new ArgumentOutOfRangeException(nameof(value), "Beta must be positive.");

            _alpha = value[0];
            _beta = value[1];
            UpdateCachedValues();
        }
    }

    /// <inheritdoc/>
    public override string[] ParameterNames => _parameterNames;

    /// <summary>
    /// Gets the alpha shape parameter.
    /// </summary>
    public T Alpha => _alpha;

    /// <summary>
    /// Gets the beta shape parameter.
    /// </summary>
    public T Beta => _beta;

    /// <inheritdoc/>
    public override T Mean
    {
        get
        {
            // mean = α / (α + β)
            return NumOps.Divide(_alpha, NumOps.Add(_alpha, _beta));
        }
    }

    /// <inheritdoc/>
    public override T Variance
    {
        get
        {
            double a = NumOps.ToDouble(_alpha);
            double b = NumOps.ToDouble(_beta);
            double sum = a + b;
            return NumOps.FromDouble(a * b / (sum * sum * (sum + 1)));
        }
    }

    /// <inheritdoc/>
    public override T Pdf(T x)
    {
        double xVal = NumOps.ToDouble(x);
        if (xVal < 0.0 || xVal > 1.0)
            return Zero;

        // Handle edge cases at x=0 and x=1
        if (xVal == 0.0)
        {
            if (_a < 1.0) return NumOps.MaxValue;
            if (_a == 1.0) return _beta; // pdf(0) = b/Beta(1,b) = b
            return Zero; // a > 1
        }
        if (xVal == 1.0)
        {
            if (_b < 1.0) return NumOps.MaxValue;
            if (_b == 1.0) return _alpha; // pdf(1) = a/Beta(a,1) = a
            return Zero; // b > 1
        }

        double logPdf = _aMinus1 * Math.Log(xVal) + _bMinus1 * Math.Log(1.0 - xVal) + _negLogBeta;
        return NumOps.FromDouble(Math.Exp(logPdf));
    }

    /// <inheritdoc/>
    public override T LogPdf(T x)
    {
        double xVal = NumOps.ToDouble(x);
        if (xVal < 0.0 || xVal > 1.0)
            return NumOps.MinValue;

        // Handle boundary cases
        if (xVal == 0.0)
        {
            if (_a < 1.0) return NumOps.MaxValue;
            if (_a == 1.0) return NumOps.FromDouble(Math.Log(_b));
            return NumOps.MinValue; // a > 1
        }
        if (xVal == 1.0)
        {
            if (_b < 1.0) return NumOps.MaxValue;
            if (_b == 1.0) return NumOps.FromDouble(Math.Log(_a));
            return NumOps.MinValue; // b > 1
        }

        return NumOps.FromDouble(_aMinus1 * Math.Log(xVal) + _bMinus1 * Math.Log(1.0 - xVal) + _negLogBeta);
    }

    /// <inheritdoc/>
    public override T Cdf(T x)
    {
        double xVal = NumOps.ToDouble(x);
        if (xVal <= 0.0) return Zero;
        if (xVal >= 1.0) return One;

        return NumOps.FromDouble(BetaIncomplete(_a, _b, xVal));
    }

    /// <inheritdoc/>
    public override T InverseCdf(T p)
    {
        double pVal = NumOps.ToDouble(p);
        if (double.IsNaN(pVal) || pVal < 0 || pVal > 1)
            throw new ArgumentOutOfRangeException(nameof(p), "Probability must be in [0, 1].");

        if (pVal == 0) return Zero;
        if (pVal == 1) return One;

        double a = NumOps.ToDouble(_alpha);
        double b = NumOps.ToDouble(_beta);

        // Newton on the log of the nearer tail with a bisection bracket and power-law starts, so lower- and
        // upper-tail quantiles converge in relative terms (scipy.stats.beta.ppf).
        return NumOps.FromDouble(StatisticalSpecialFunctions.InverseRegularizedIncompleteBeta(a, b, pVal));
    }

    /// <inheritdoc/>
    public override Vector<T> GradLogPdf(T x)
    {
        double xVal = NumOps.ToDouble(x);

        // d/d(alpha) log(pdf) = log(x) - digamma(α) + digamma(α+β)
        // d/d(beta) log(pdf) = log(1-x) - digamma(β) + digamma(α+β)
        var grad = new Vector<T>(2);
        grad[0] = NumOps.FromDouble(Math.Log(xVal) + _gradAlphaConst);
        grad[1] = NumOps.FromDouble(Math.Log(1.0 - xVal) + _gradBetaConst);
        return grad;
    }

    /// <inheritdoc/>
    public override Matrix<T> FisherInformation()
    {
        double a = NumOps.ToDouble(_alpha);
        double b = NumOps.ToDouble(_beta);

        double psiA = Trigamma(a);
        double psiB = Trigamma(b);
        double psiAB = Trigamma(a + b);

        double iAlpha = psiA - psiAB;
        double iBeta = psiB - psiAB;
        double iAlphaBeta = -psiAB;

        return new Matrix<T>(new T[,]
        {
            { NumOps.FromDouble(iAlpha), NumOps.FromDouble(iAlphaBeta) },
            { NumOps.FromDouble(iAlphaBeta), NumOps.FromDouble(iBeta) }
        });
    }

    /// <inheritdoc/>
    public override IParametricDistribution<T> Clone()
    {
        return new BetaDistribution<T>(_alpha, _beta);
    }

    /// <inheritdoc/>
    public override T Sample(Random random)
    {
        bool hasSpare = false;
        double spare = 0.0;
        double x = SampleGammaFast(random, _a, _sampleDA, _sampleCA, 1.0, _invA, ref hasSpare, ref spare);
        double y = SampleGammaFast(random, _b, _sampleDB, _sampleCB, 1.0, _invB, ref hasSpare, ref spare);
        return NumOps.FromDouble(x / (x + y));
    }

    [AiDotNet.Attributes.ScalarKernel("Stochastic sampling draws sequential Gamma ratio variates from Random")]
    internal override void FillSamples(Random random, Span<T> destination)
    {
        bool hasSpare = false;
        double spare = 0.0;
        double a = _a, dA = _sampleDA, cA = _sampleCA, invA = _invA;
        double b = _b, dB = _sampleDB, cB = _sampleCB, invB = _invB;
        if (typeof(T) == typeof(double))
        {
            ref double destRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(destination));
            for (int i = 0; i < destination.Length; i++)
            {
                double x = SampleGammaFast(random, a, dA, cA, 1.0, invA, ref hasSpare, ref spare);
                double y = SampleGammaFast(random, b, dB, cB, 1.0, invB, ref hasSpare, ref spare);
                Unsafe.Add(ref destRef, i) = x / (x + y);
            }
            return;
        }

        for (int i = 0; i < destination.Length; i++)
        {
            double x = SampleGammaFast(random, a, dA, cA, 1.0, invA, ref hasSpare, ref spare);
            double y = SampleGammaFast(random, b, dB, cB, 1.0, invB, ref hasSpare, ref spare);
            destination[i] = NumOps.FromDouble(x / (x + y));
        }
    }

    /// <summary>
    /// Creates a Beta distribution from mean and variance.
    /// </summary>
    public static BetaDistribution<T> FromMeanVariance(T mean, T variance)
    {
        double m = NumOps.ToDouble(mean);
        double v = NumOps.ToDouble(variance);

        // α = m * ((m*(1-m)/v) - 1)
        // β = (1-m) * ((m*(1-m)/v) - 1)
        double common = m * (1 - m) / v - 1;
        double alpha = m * common;
        double beta = (1 - m) * common;

        return new BetaDistribution<T>(NumOps.FromDouble(alpha), NumOps.FromDouble(beta));
    }

    /// <summary>
    /// Creates a Beta distribution from a number of successes and failures (Bayesian posterior).
    /// </summary>
    public static BetaDistribution<T> FromSuccessFailure(int successes, int failures, T priorAlpha, T priorBeta)
    {
        T alpha = NumOps.Add(priorAlpha, NumOps.FromDouble(successes));
        T beta = NumOps.Add(priorBeta, NumOps.FromDouble(failures));
        return new BetaDistribution<T>(alpha, beta);
    }
}
