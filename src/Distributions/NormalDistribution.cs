using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;

namespace AiDotNet.Distributions;

/// <summary>
/// Represents a Normal (Gaussian) probability distribution.
/// </summary>
/// <remarks>
/// <para>
/// The Normal distribution is the most common probability distribution, characterized
/// by its bell-shaped curve. It is defined by two parameters: mean (μ) and variance (σ²).
/// </para>
/// <para>
/// <b>For Beginners:</b> The Normal distribution describes many natural phenomena
/// like heights, test scores, and measurement errors. Most values cluster around the
/// mean, with fewer values as you move away from the center. About 68% of values
/// fall within one standard deviation of the mean, 95% within two, and 99.7% within three.
/// </para>
/// <para>
/// PDF: f(x) = (1 / √(2πσ²)) * exp(-(x - μ)² / (2σ²))
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
public class NormalDistribution<T> : DistributionBase<T>
{
    private static readonly string[] _parameterNames = ["mean", "variance"];
    private static readonly double LogTwoPiDouble = Math.Log(2.0 * Math.PI);
    private static readonly double SqrtTwoPiDouble = Math.Sqrt(2.0 * Math.PI);

    private T _mean;
    private T _variance;
    private double _meanDouble;
    private double _varianceDouble;
    private double _stdDevDouble;
    private double _invStdDev;
    private double _invVariance;
    private double _invTwoVariance;
    private double _invNormalizer;
    private double _negLogNormalizer;
    private double _negHalfInvVariance;
    private double _halfInvVarianceSq;

    /// <summary>
    /// Initializes a new Normal distribution with specified mean and variance.
    /// </summary>
    /// <param name="mean">The mean (location parameter).</param>
    /// <param name="variance">The variance (must be positive).</param>
    public NormalDistribution(T mean, T variance)
    {
        if (NumOps.Compare(variance, Zero) <= 0)
            throw new ArgumentOutOfRangeException(nameof(variance), "Variance must be positive.");

        _mean = mean;
        _variance = variance;
        UpdateCachedValues();
    }

    private void UpdateCachedValues()
    {
        _meanDouble = NumOps.ToDouble(_mean);
        _varianceDouble = NumOps.ToDouble(_variance);
        _stdDevDouble = Math.Sqrt(_varianceDouble);
        _invStdDev = 1.0 / _stdDevDouble;
        _invVariance = 1.0 / _varianceDouble;
        _invTwoVariance = 0.5 * _invVariance;
        _invNormalizer = 1.0 / (SqrtTwoPiDouble * _stdDevDouble);
        _negLogNormalizer = -0.5 * (LogTwoPiDouble + Math.Log(_varianceDouble));
        _negHalfInvVariance = -0.5 * _invVariance;
        _halfInvVarianceSq = 0.5 * _invVariance * _invVariance;
    }

    /// <summary>
    /// Initializes a standard Normal distribution (mean=0, variance=1).
    /// </summary>
    public NormalDistribution() : this(NumOps.Zero, NumOps.One)
    {
    }

    /// <inheritdoc/>
    public override int NumParameters => 2;

    /// <inheritdoc/>
    public override Vector<T> Parameters
    {
        get => new Vector<T>(new[] { _mean, _variance });
        set
        {
            if (value.Length != 2)
                throw new ArgumentException("Normal distribution requires exactly 2 parameters.");
            if (NumOps.Compare(value[1], Zero) <= 0)
                throw new ArgumentOutOfRangeException(nameof(value), "Variance must be positive.");

            _mean = value[0];
            _variance = value[1];
            UpdateCachedValues();
        }
    }

    /// <inheritdoc/>
    public override string[] ParameterNames => _parameterNames;

    /// <inheritdoc/>
    public override T Mean => _mean;

    /// <inheritdoc/>
    public override T Variance => _variance;

    /// <inheritdoc/>
    public override T Pdf(T x)
    {
        double diff = NumOps.ToDouble(x) - _meanDouble;
        return NumOps.FromDouble(Math.Exp(-diff * diff * _invTwoVariance) * _invNormalizer);
    }

    /// <inheritdoc/>
    public override T LogPdf(T x)
    {
        double diff = NumOps.ToDouble(x) - _meanDouble;
        return NumOps.FromDouble(_negLogNormalizer - diff * diff * _invTwoVariance);
    }

    /// <inheritdoc/>
    public override T Cdf(T x)
    {
        double z = (NumOps.ToDouble(x) - _meanDouble) * _invStdDev;
        return NumOps.FromDouble(StandardNormalCdf(z));
    }

    /// <inheritdoc/>
    public override T InverseCdf(T p)
    {
        double pVal = NumOps.ToDouble(p);
        if (pVal < 0 || pVal > 1)
            throw new ArgumentOutOfRangeException(nameof(p), "Probability must be in [0, 1].");

        double z = StandardNormalInverseCdf(pVal);
        return NumOps.FromDouble(_meanDouble + _stdDevDouble * z);
    }

    /// <inheritdoc/>
    public override Vector<T> GradLogPdf(T x)
    {
        // d/d(mean) log(pdf) = (x - mean) / variance
        // d/d(variance) log(pdf) = -1/(2*variance) + (x-mean)²/(2*variance²)
        double diff = NumOps.ToDouble(x) - _meanDouble;
        double gradMean = diff * _invVariance;
        double gradVariance = diff * diff * _halfInvVarianceSq + _negHalfInvVariance;

        var grad = new Vector<T>(2);
        grad[0] = NumOps.FromDouble(gradMean);
        grad[1] = NumOps.FromDouble(gradVariance);
        return grad;
    }

    /// <inheritdoc/>
    public override Matrix<T> FisherInformation()
    {
        // Fisher Information Matrix for Normal(μ, σ²):
        // I = [[1/σ², 0], [0, 1/(2σ⁴)]]

        T oneOverVariance = NumOps.Divide(One, _variance);
        T varianceSquared = NumOps.Multiply(_variance, _variance);
        T oneOverTwoVarianceSquared = NumOps.Divide(One, NumOps.Multiply(Two, varianceSquared));

        return new Matrix<T>(new T[,]
        {
            { oneOverVariance, Zero },
            { Zero, oneOverTwoVarianceSquared }
        });
    }

    /// <inheritdoc/>
    public override IParametricDistribution<T> Clone()
    {
        return new NormalDistribution<T>(_mean, _variance);
    }

    /// <inheritdoc/>
    public override T Sample(Random random)
    {
        double z = BoxMullerNormal(random);
        return NumOps.FromDouble(_meanDouble + _stdDevDouble * z);
    }

    [AiDotNet.Attributes.ScalarKernel("Stochastic sampling draws sequential Box-Muller variates from Random")]
    internal override void FillSamples(Random random, Span<T> destination)
    {
        double mean = _meanDouble;
        double std = _stdDevDouble;
        int count = destination.Length;
        if (typeof(T) == typeof(double))
        {
            ref double destRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(destination));
            int i = 0;
            for (; i + 1 < count; i += 2)
            {
                BoxMullerNormalPair(random, out double z0, out double z1);
                Unsafe.Add(ref destRef, i) = mean + std * z0;
                Unsafe.Add(ref destRef, i + 1) = mean + std * z1;
            }
            if (i < count)
            {
                Unsafe.Add(ref destRef, i) = mean + std * BoxMullerNormal(random);
            }
            return;
        }

        int j = 0;
        for (; j + 1 < count; j += 2)
        {
            BoxMullerNormalPair(random, out double z0, out double z1);
            destination[j] = NumOps.FromDouble(mean + std * z0);
            destination[j + 1] = NumOps.FromDouble(mean + std * z1);
        }
        if (j < count)
        {
            destination[j] = NumOps.FromDouble(mean + std * BoxMullerNormal(random));
        }
    }

    /// <summary>
    /// Creates a Normal distribution from mean and standard deviation.
    /// </summary>
    public static NormalDistribution<T> FromMeanStdDev(T mean, T stdDev)
    {
        T variance = NumOps.Multiply(stdDev, stdDev);
        return new NormalDistribution<T>(mean, variance);
    }
}
