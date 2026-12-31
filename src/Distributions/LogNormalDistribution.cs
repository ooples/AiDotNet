using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;

namespace AiDotNet.Distributions;

/// <summary>
/// Represents a Log-Normal probability distribution.
/// </summary>
/// <remarks>
/// <para>
/// The Log-Normal distribution is used for modeling positive-valued data where the logarithm
/// of the variable follows a Normal distribution. Common applications include stock prices,
/// income distributions, and particle sizes.
/// </para>
/// <para>
/// <b>For Beginners:</b> If you take the natural log of values from a Log-Normal distribution,
/// you get a Normal distribution. This is useful for data that's always positive and tends to
/// be right-skewed (long tail on the right). Think of things that grow by percentages, like
/// investment returns or biological growth.
/// </para>
/// <para>
/// PDF: f(x) = (1 / (xσ√(2π))) * exp(-(ln(x) - μ)² / (2σ²)) for x > 0
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
public class LogNormalDistribution<T> : DistributionBase<T>
{
    private static readonly string[] _parameterNames = ["mu", "sigma"];
    private static readonly double SqrtTwoPiDouble = Math.Sqrt(2.0 * Math.PI);
    private static readonly double HalfLogTwoPiDouble = 0.5 * Math.Log(2.0 * Math.PI);

    private T _mu;      // μ - mean of log(X)
    private T _sigma;   // σ - std dev of log(X)
    private double _muDouble;
    private double _sigmaDouble;
    private double _invSigma;
    private double _invSigmaSqrtTwoPi;
    private double _negLogNorm;

    /// <summary>
    /// Initializes a new Log-Normal distribution.
    /// </summary>
    /// <param name="mu">The mean of the underlying Normal distribution (location of log(X)).</param>
    /// <param name="sigma">The standard deviation of the underlying Normal distribution (must be positive).</param>
    public LogNormalDistribution(T mu, T sigma)
    {
        if (NumOps.Compare(sigma, Zero) <= 0)
            throw new ArgumentOutOfRangeException(nameof(sigma), "Sigma must be positive.");

        _mu = mu;
        _sigma = sigma;
        UpdateCachedValues();
    }

    private void UpdateCachedValues()
    {
        _muDouble = NumOps.ToDouble(_mu);
        _sigmaDouble = NumOps.ToDouble(_sigma);
        _invSigma = 1.0 / _sigmaDouble;
        _invSigmaSqrtTwoPi = _invSigma / SqrtTwoPiDouble;
        _negLogNorm = -HalfLogTwoPiDouble - Math.Log(_sigmaDouble);
    }

    /// <summary>
    /// Initializes a standard Log-Normal distribution (μ=0, σ=1).
    /// </summary>
    public LogNormalDistribution() : this(NumOps.Zero, NumOps.One)
    {
    }

    /// <inheritdoc/>
    public override int NumParameters => 2;

    /// <inheritdoc/>
    public override Vector<T> Parameters
    {
        get => new Vector<T>(new[] { _mu, _sigma });
        set
        {
            if (value.Length != 2)
                throw new ArgumentException("Log-Normal distribution requires exactly 2 parameters.");
            if (NumOps.Compare(value[1], Zero) <= 0)
                throw new ArgumentOutOfRangeException(nameof(value), "Sigma must be positive.");

            _mu = value[0];
            _sigma = value[1];
            UpdateCachedValues();
        }
    }

    /// <inheritdoc/>
    public override string[] ParameterNames => _parameterNames;

    /// <summary>
    /// Gets the mu parameter (mean of log(X)).
    /// </summary>
    public T Mu => _mu;

    /// <summary>
    /// Gets the sigma parameter (std dev of log(X)).
    /// </summary>
    public T Sigma => _sigma;

    /// <inheritdoc/>
    public override T Mean
    {
        get
        {
            double mu = NumOps.ToDouble(_mu);
            double sigma = NumOps.ToDouble(_sigma);
            return NumOps.FromDouble(Math.Exp(mu + sigma * sigma / 2));
        }
    }

    /// <inheritdoc/>
    public override T Variance
    {
        get
        {
            double mu = NumOps.ToDouble(_mu);
            double sigma = NumOps.ToDouble(_sigma);
            double sigmaSquared = sigma * sigma;
            return NumOps.FromDouble((Math.Exp(sigmaSquared) - 1) * Math.Exp(2 * mu + sigmaSquared));
        }
    }

    /// <inheritdoc/>
    public override T Pdf(T x)
    {
        double xVal = NumOps.ToDouble(x);
        if (xVal <= 0.0)
            return Zero;

        double z = (Math.Log(xVal) - _muDouble) * _invSigma;
        double pdf = Math.Exp(-0.5 * z * z) * _invSigmaSqrtTwoPi / xVal;
        return NumOps.FromDouble(pdf);
    }

    /// <inheritdoc/>
    public override T LogPdf(T x)
    {
        double xVal = NumOps.ToDouble(x);
        if (xVal <= 0.0)
            return NumOps.MinValue;

        double logX = Math.Log(xVal);
        double z = (logX - _muDouble) * _invSigma;

        double logPdf = _negLogNorm - logX - 0.5 * z * z;
        return NumOps.FromDouble(logPdf);
    }

    /// <inheritdoc/>
    public override T Cdf(T x)
    {
        double xVal = NumOps.ToDouble(x);
        if (xVal <= 0.0)
            return Zero;

        double z = (Math.Log(xVal) - _muDouble) * _invSigma;
        return NumOps.FromDouble(StandardNormalCdf(z));
    }

    /// <inheritdoc/>
    public override T InverseCdf(T p)
    {
        double pVal = NumOps.ToDouble(p);
        if (pVal < 0.0 || pVal > 1.0)
            throw new ArgumentOutOfRangeException(nameof(p), "Probability must be in [0, 1].");

        if (pVal == 0.0) return Zero;
        if (pVal == 1.0) return NumOps.MaxValue;

        double z = StandardNormalInverseCdf(pVal);
        return NumOps.FromDouble(Math.Exp(_muDouble + _sigmaDouble * z));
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

        double z = (Math.Log(xVal) - _muDouble) * _invSigma;

        // d/d(mu) log(pdf) = (log(x) - μ) / σ²
        grad[0] = NumOps.FromDouble(z * _invSigma);

        // d/d(sigma) log(pdf) = -1/σ + (log(x) - μ)² / σ³
        grad[1] = NumOps.FromDouble((z * z - 1.0) * _invSigma);

        return grad;
    }

    /// <inheritdoc/>
    public override Matrix<T> FisherInformation()
    {
        double sigma = NumOps.ToDouble(_sigma);

        // Fisher Information for LogNormal(μ, σ):
        // I = [[1/σ², 0], [0, 2/σ²]]

        double iMu = 1.0 / (sigma * sigma);
        double iSigma = 2.0 / (sigma * sigma);

        return new Matrix<T>(new T[,]
        {
            { NumOps.FromDouble(iMu), Zero },
            { Zero, NumOps.FromDouble(iSigma) }
        });
    }

    /// <inheritdoc/>
    public override IParametricDistribution<T> Clone()
    {
        return new LogNormalDistribution<T>(_mu, _sigma);
    }

    /// <inheritdoc/>
    public override T Sample(Random random)
    {
        double z = BoxMullerNormal(random);
        return NumOps.FromDouble(Math.Exp(_muDouble + _sigmaDouble * z));
    }

    [AiDotNet.Attributes.ScalarKernel("Stochastic sampling draws sequential LogNormal variates from Random")]
    internal override void FillSamples(Random random, Span<T> destination)
    {
        double mu = _muDouble;
        double sigma = _sigmaDouble;
        int count = destination.Length;
        if (typeof(T) == typeof(double))
        {
            ref double destRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(destination));
            int i = 0;
            for (; i + 1 < count; i += 2)
            {
                BoxMullerNormalPair(random, out double z0, out double z1);
                Unsafe.Add(ref destRef, i) = Math.Exp(mu + sigma * z0);
                Unsafe.Add(ref destRef, i + 1) = Math.Exp(mu + sigma * z1);
            }
            if (i < count)
            {
                Unsafe.Add(ref destRef, i) = Math.Exp(mu + sigma * BoxMullerNormal(random));
            }
            return;
        }

        int j = 0;
        for (; j + 1 < count; j += 2)
        {
            BoxMullerNormalPair(random, out double z0, out double z1);
            destination[j] = NumOps.FromDouble(Math.Exp(mu + sigma * z0));
            destination[j + 1] = NumOps.FromDouble(Math.Exp(mu + sigma * z1));
        }
        if (j < count)
        {
            destination[j] = NumOps.FromDouble(Math.Exp(mu + sigma * BoxMullerNormal(random)));
        }
    }

    /// <summary>
    /// Creates a Log-Normal distribution from the desired mean and variance of X (not log(X)).
    /// </summary>
    public static LogNormalDistribution<T> FromMeanVariance(T mean, T variance)
    {
        double m = NumOps.ToDouble(mean);
        double v = NumOps.ToDouble(variance);

        double mu = Math.Log(m * m / Math.Sqrt(v + m * m));
        double sigma = Math.Sqrt(Math.Log(1 + v / (m * m)));

        return new LogNormalDistribution<T>(NumOps.FromDouble(mu), NumOps.FromDouble(sigma));
    }
}
