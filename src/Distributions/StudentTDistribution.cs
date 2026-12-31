using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;

namespace AiDotNet.Distributions;

/// <summary>
/// Represents a Student's t probability distribution.
/// </summary>
/// <remarks>
/// <para>
/// The Student's t distribution is used when estimating the mean of a normally distributed
/// population when the sample size is small and the population standard deviation is unknown.
/// It has heavier tails than the Normal distribution, approaching Normal as degrees of freedom increase.
/// </para>
/// <para>
/// <b>For Beginners:</b> The t-distribution is like a "wider" version of the Normal distribution.
/// It's more spread out, especially in the tails, which makes it useful when you're less certain
/// about your data (like with small samples). As you get more data, it becomes more like a Normal.
/// With 30+ degrees of freedom, it's practically identical to Normal.
/// </para>
/// <para>
/// PDF: f(x) = Γ((ν+1)/2) / (√(νπ) Γ(ν/2)) * (1 + (x-μ)²/(νσ²))^(-(ν+1)/2)
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
public class StudentTDistribution<T> : DistributionBase<T>
{
    private static readonly string[] _parameterNames = ["location", "scale", "degreesOfFreedom"];

    private T _location;      // μ
    private T _scale;         // σ
    private T _degreesOfFreedom;  // ν
    private double _locDouble;
    private double _scaleDouble;
    private double _invScale;
    private double _nuDouble;
    private double _invNu;
    private double _halfNu;
    private double _halfNuPlus1;
    private double _logNormStd;
    private double _logNorm;
    private double _normStd;
    private double _gradNuConst;
    private double _chi2D;
    private double _chi2C;
    private double _invHalfNu;

    /// <summary>
    /// Initializes a new Student's t distribution.
    /// </summary>
    /// <param name="location">The location parameter (μ).</param>
    /// <param name="scale">The scale parameter (σ, must be positive).</param>
    /// <param name="degreesOfFreedom">Degrees of freedom (ν, must be positive).</param>
    public StudentTDistribution(T location, T scale, T degreesOfFreedom)
    {
        if (NumOps.Compare(scale, Zero) <= 0)
            throw new ArgumentOutOfRangeException(nameof(scale), "Scale must be positive.");
        if (NumOps.Compare(degreesOfFreedom, Zero) <= 0)
            throw new ArgumentOutOfRangeException(nameof(degreesOfFreedom), "Degrees of freedom must be positive.");

        _location = location;
        _scale = scale;
        _degreesOfFreedom = degreesOfFreedom;
        UpdateCachedValues();
    }

    private void UpdateCachedValues()
    {
        _locDouble = NumOps.ToDouble(_location);
        _scaleDouble = NumOps.ToDouble(_scale);
        _invScale = 1.0 / _scaleDouble;
        _nuDouble = NumOps.ToDouble(_degreesOfFreedom);
        _invNu = 1.0 / _nuDouble;
        _halfNu = 0.5 * _nuDouble;
        _halfNuPlus1 = 0.5 * (_nuDouble + 1.0);
        _logNormStd = LogGamma(_halfNuPlus1) - 0.5 * Math.Log(_nuDouble * Math.PI) - LogGamma(_halfNu);
        _logNorm = _logNormStd - Math.Log(_scaleDouble);
        _normStd = Math.Exp(_logNormStd);
        _gradNuConst = Digamma(_halfNuPlus1) - Digamma(_halfNu) - _invNu;
        ComputeGammaSampleParams(_halfNu, out _chi2D, out _chi2C, out _invHalfNu);
    }

    /// <summary>
    /// Initializes a standard Student's t distribution with given degrees of freedom.
    /// </summary>
    public StudentTDistribution(T degreesOfFreedom)
        : this(NumOps.Zero, NumOps.One, degreesOfFreedom)
    {
    }

    /// <inheritdoc/>
    public override int NumParameters => 3;

    /// <inheritdoc/>
    public override Vector<T> Parameters
    {
        get => new Vector<T>(new[] { _location, _scale, _degreesOfFreedom });
        set
        {
            if (value.Length != 3)
                throw new ArgumentException("Student's t distribution requires exactly 3 parameters.");
            if (NumOps.Compare(value[1], Zero) <= 0)
                throw new ArgumentOutOfRangeException(nameof(value), "Scale must be positive.");
            if (NumOps.Compare(value[2], Zero) <= 0)
                throw new ArgumentOutOfRangeException(nameof(value), "Degrees of freedom must be positive.");

            _location = value[0];
            _scale = value[1];
            _degreesOfFreedom = value[2];
            UpdateCachedValues();
        }
    }

    /// <inheritdoc/>
    public override string[] ParameterNames => _parameterNames;

    /// <summary>
    /// Gets the location parameter.
    /// </summary>
    public T Location => _location;

    /// <summary>
    /// Gets the scale parameter.
    /// </summary>
    public T Scale => _scale;

    /// <summary>
    /// Gets the degrees of freedom.
    /// </summary>
    public T DegreesOfFreedom => _degreesOfFreedom;

    /// <inheritdoc/>
    public override T Mean
    {
        get
        {
            double nu = NumOps.ToDouble(_degreesOfFreedom);
            if (nu <= 1)
                throw new InvalidOperationException("Mean is undefined for ν ≤ 1.");
            return _location;
        }
    }

    /// <inheritdoc/>
    public override T Variance
    {
        get
        {
            double nu = NumOps.ToDouble(_degreesOfFreedom);
            if (nu <= 2)
                throw new InvalidOperationException("Variance is undefined for ν ≤ 2.");

            double scaleVal = NumOps.ToDouble(_scale);
            return NumOps.FromDouble(scaleVal * scaleVal * nu / (nu - 2));
        }
    }

    /// <inheritdoc/>
    public override T Pdf(T x)
    {
        double z = (NumOps.ToDouble(x) - _locDouble) * _invScale;
        double logPdf = _logNorm - _halfNuPlus1 * Math.Log(1.0 + z * z * _invNu);
        return NumOps.FromDouble(Math.Exp(logPdf));
    }

    /// <inheritdoc/>
    public override T LogPdf(T x)
    {
        double z = (NumOps.ToDouble(x) - _locDouble) * _invScale;
        return NumOps.FromDouble(_logNorm - _halfNuPlus1 * Math.Log(1.0 + z * z * _invNu));
    }

    /// <inheritdoc/>
    public override T Cdf(T x)
    {
        double z = (NumOps.ToDouble(x) - _locDouble) * _invScale;
        double t = _nuDouble / (_nuDouble + z * z);

        if (z < 0.0)
        {
            return NumOps.FromDouble(0.5 * BetaIncomplete(_halfNu, 0.5, t));
        }
        else
        {
            return NumOps.FromDouble(1.0 - 0.5 * BetaIncomplete(_halfNu, 0.5, t));
        }
    }

    /// <inheritdoc/>
    public override T InverseCdf(T p)
    {
        double pVal = NumOps.ToDouble(p);
        if (pVal < 0.0 || pVal > 1.0)
            throw new ArgumentOutOfRangeException(nameof(p), "Probability must be in [0, 1].");

        if (pVal == 0.0) return NumOps.MinValue;
        if (pVal == 1.0) return NumOps.MaxValue;

        // Newton-Raphson iteration
        double z = StandardNormalInverseCdf(pVal); // Initial guess
        double nu = _nuDouble;
        double invNu = _invNu;
        double halfNu = _halfNu;
        double negHalfNuPlus1 = -_halfNuPlus1;
        double normStd = _normStd;

        for (int i = 0; i < 50; i++)
        {
            double z2 = z * z;
            double t = nu / (nu + z2);
            double currentCdf = z < 0.0
                ? 0.5 * BetaIncomplete(halfNu, 0.5, t)
                : 1.0 - 0.5 * BetaIncomplete(halfNu, 0.5, t);

            double error = currentCdf - pVal;
            if (Math.Abs(error) < 1e-10)
                break;

            // PDF for derivative (uses cached normStd instead of recomputing LogGamma each iteration)
            double pdf = normStd * Math.Pow(1.0 + z2 * invNu, negHalfNuPlus1);

            z -= error / pdf;
        }

        return NumOps.FromDouble(_locDouble + _scaleDouble * z);
    }

    /// <inheritdoc/>
    public override Vector<T> GradLogPdf(T x)
    {
        double z = (NumOps.ToDouble(x) - _locDouble) * _invScale;
        double zSquared = z * z;
        double factor = 1.0 + zSquared * _invNu;
        double nuPlus1OverNuFactor = (_nuDouble + 1.0) / (_nuDouble * factor);

        // d/d(location) log(pdf)
        double gradLocation = nuPlus1OverNuFactor * z * _invScale;

        // d/d(scale) log(pdf)
        double gradScale = (-1.0 + nuPlus1OverNuFactor * zSquared) * _invScale;

        // d/d(nu) log(pdf)
        double gradNu = 0.5 * (_gradNuConst - Math.Log(factor) + nuPlus1OverNuFactor * zSquared * _invNu);

        var grad = new Vector<T>(3);
        grad[0] = NumOps.FromDouble(gradLocation);
        grad[1] = NumOps.FromDouble(gradScale);
        grad[2] = NumOps.FromDouble(gradNu);
        return grad;
    }

    /// <inheritdoc/>
    public override Matrix<T> FisherInformation()
    {
        double scaleVal = NumOps.ToDouble(_scale);
        double nu = NumOps.ToDouble(_degreesOfFreedom);

        // Approximate Fisher Information
        double iLoc = (nu + 1) / ((nu + 3) * scaleVal * scaleVal);
        double iScale = 2 * nu / ((nu + 3) * scaleVal * scaleVal);
        double iNu = 0.5 * (Trigamma((nu + 1) / 2) - Trigamma(nu / 2) - 2 * (nu + 5) / (nu * (nu + 1) * (nu + 3)));

        return new Matrix<T>(new T[,]
        {
            { NumOps.FromDouble(iLoc), Zero, Zero },
            { Zero, NumOps.FromDouble(iScale), Zero },
            { Zero, Zero, NumOps.FromDouble(Math.Max(iNu, 1e-10)) }
        });
    }

    /// <inheritdoc/>
    public override T Sample(Random random)
    {
        bool hasSpare = true;
        BoxMullerNormalPair(random, out double z, out double spare);
        double chi2 = SampleGammaFast(random, _halfNu, _chi2D, _chi2C, 2.0, _invHalfNu, ref hasSpare, ref spare);
        double t = z / Math.Sqrt(chi2 * _invNu);
        return NumOps.FromDouble(_locDouble + _scaleDouble * t);
    }

    [AiDotNet.Attributes.ScalarKernel("Stochastic sampling draws sequential Student-t variates from Random")]
    internal override void FillSamples(Random random, Span<T> destination)
    {
        bool hasSpare = false;
        double spare = 0.0;
        double loc = _locDouble;
        double scale = _scaleDouble;
        double invNu = _invNu;
        double halfNu = _halfNu;
        double chi2D = _chi2D;
        double chi2C = _chi2C;
        double invHalfNu = _invHalfNu;

        if (typeof(T) == typeof(double))
        {
            ref double destRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(destination));
            for (int i = 0; i < destination.Length; i++)
            {
                double z;
                if (hasSpare)
                {
                    z = spare;
                    hasSpare = false;
                }
                else
                {
                    BoxMullerNormalPair(random, out z, out spare);
                    hasSpare = true;
                }

                double chi2 = SampleGammaFast(random, halfNu, chi2D, chi2C, 2.0, invHalfNu, ref hasSpare, ref spare);
                Unsafe.Add(ref destRef, i) = loc + scale * (z / Math.Sqrt(chi2 * invNu));
            }
            return;
        }

        for (int i = 0; i < destination.Length; i++)
        {
            double z;
            if (hasSpare)
            {
                z = spare;
                hasSpare = false;
            }
            else
            {
                BoxMullerNormalPair(random, out z, out spare);
                hasSpare = true;
            }

            double chi2 = SampleGammaFast(random, halfNu, chi2D, chi2C, 2.0, invHalfNu, ref hasSpare, ref spare);
            destination[i] = NumOps.FromDouble(loc + scale * (z / Math.Sqrt(chi2 * invNu)));
        }
    }
}
