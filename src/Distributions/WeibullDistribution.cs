using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;

namespace AiDotNet.Distributions;

/// <summary>
/// Represents a Weibull probability distribution.
/// </summary>
/// <remarks>
/// <para>
/// The Weibull distribution is widely used in reliability engineering, survival analysis,
/// and extreme value theory. It can model increasing, decreasing, or constant failure rates
/// depending on the shape parameter.
/// </para>
/// <para>
/// <b>For Beginners:</b> The Weibull distribution is extremely flexible for modeling
/// "time until failure" data:
/// - Shape &lt; 1: Failure rate decreases over time (infant mortality)
/// - Shape = 1: Constant failure rate (random failures) - same as Exponential
/// - Shape &gt; 1: Failure rate increases over time (wear-out failures)
/// This makes it ideal for predicting when machines or products will fail.
/// </para>
/// <para>
/// PDF: f(x) = (k/λ) * (x/λ)^(k-1) * exp(-(x/λ)^k) for x ≥ 0
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
public class WeibullDistribution<T> : DistributionBase<T>
{
    private static readonly string[] _parameterNames = ["shape", "scale"];

    private T _shape;  // k
    private T _scale;  // λ
    private double _k;
    private double _lambda;
    private double _invLambda;
    private double _invK;
    private double _kMinus1;
    private double _kOverLambda;
    private double _logLambda;
    private double _logKOverLambda;

    /// <summary>
    /// Initializes a new Weibull distribution.
    /// </summary>
    /// <param name="shape">The shape parameter (k, must be positive).</param>
    /// <param name="scale">The scale parameter (λ, must be positive).</param>
    public WeibullDistribution(T shape, T scale)
    {
        if (NumOps.Compare(shape, Zero) <= 0)
            throw new ArgumentOutOfRangeException(nameof(shape), "Shape must be positive.");
        if (NumOps.Compare(scale, Zero) <= 0)
            throw new ArgumentOutOfRangeException(nameof(scale), "Scale must be positive.");

        _shape = shape;
        _scale = scale;
        UpdateCachedValues();
    }

    private void UpdateCachedValues()
    {
        _k = NumOps.ToDouble(_shape);
        _lambda = NumOps.ToDouble(_scale);
        _invLambda = 1.0 / _lambda;
        _invK = 1.0 / _k;
        _kMinus1 = _k - 1.0;
        _kOverLambda = _k * _invLambda;
        _logLambda = Math.Log(_lambda);
        _logKOverLambda = Math.Log(_k) - _logLambda;
    }

    /// <inheritdoc/>
    public override int NumParameters => 2;

    /// <inheritdoc/>
    public override Vector<T> Parameters
    {
        get => new Vector<T>(new[] { _shape, _scale });
        set
        {
            if (value.Length != 2)
                throw new ArgumentException("Weibull distribution requires exactly 2 parameters.");
            if (NumOps.Compare(value[0], Zero) <= 0)
                throw new ArgumentOutOfRangeException(nameof(value), "Shape must be positive.");
            if (NumOps.Compare(value[1], Zero) <= 0)
                throw new ArgumentOutOfRangeException(nameof(value), "Scale must be positive.");

            _shape = value[0];
            _scale = value[1];
            UpdateCachedValues();
        }
    }

    /// <inheritdoc/>
    public override string[] ParameterNames => _parameterNames;

    /// <summary>
    /// Gets the shape parameter (k).
    /// </summary>
    public T Shape => _shape;

    /// <summary>
    /// Gets the scale parameter (λ).
    /// </summary>
    public T Scale => _scale;

    /// <inheritdoc/>
    public override T Mean
    {
        get
        {
            double k = NumOps.ToDouble(_shape);
            double lambda = NumOps.ToDouble(_scale);
            return NumOps.FromDouble(lambda * Gamma(1 + 1 / k));
        }
    }

    /// <inheritdoc/>
    public override T Variance
    {
        get
        {
            double k = NumOps.ToDouble(_shape);
            double lambda = NumOps.ToDouble(_scale);
            double g1 = Gamma(1 + 1 / k);
            double g2 = Gamma(1 + 2 / k);
            return NumOps.FromDouble(lambda * lambda * (g2 - g1 * g1));
        }
    }

    /// <inheritdoc/>
    public override T Pdf(T x)
    {
        double xVal = NumOps.ToDouble(x);
        if (xVal < 0.0)
            return Zero;
        if (xVal == 0.0)
        {
            // For k < 1, the theoretical PDF at x = 0 is +∞.
            if (_k < 1.0) return NumOps.MaxValue;
            if (_k == 1.0) return NumOps.FromDouble(_kOverLambda);
            return Zero;
        }

        double xOverLambda = xVal * _invLambda;
        double uPowKm1 = Math.Pow(xOverLambda, _kMinus1);
        double uPowK = uPowKm1 * xOverLambda;
        double pdf = _kOverLambda * uPowKm1 * Math.Exp(-uPowK);

        return NumOps.FromDouble(pdf);
    }

    /// <inheritdoc/>
    public override T LogPdf(T x)
    {
        double xVal = NumOps.ToDouble(x);
        if (xVal < 0.0)
            return NumOps.MinValue;

        if (xVal == 0.0)
        {
            // For k < 1, log(PDF) at x = 0 is +∞ (since PDF is +∞).
            if (_k < 1.0) return NumOps.MaxValue;
            if (_k == 1.0) return NumOps.FromDouble(_logKOverLambda);
            return NumOps.MinValue;
        }

        double logPdf = _logKOverLambda +
                        _kMinus1 * (Math.Log(xVal) - _logLambda) -
                        Math.Pow(xVal * _invLambda, _k);

        return NumOps.FromDouble(logPdf);
    }

    /// <inheritdoc/>
    public override T Cdf(T x)
    {
        double xVal = NumOps.ToDouble(x);
        if (xVal <= 0.0)
            return Zero;

        return NumOps.FromDouble(1.0 - Math.Exp(-Math.Pow(xVal * _invLambda, _k)));
    }

    /// <inheritdoc/>
    public override T InverseCdf(T p)
    {
        double pVal = NumOps.ToDouble(p);
        if (pVal < 0.0 || pVal > 1.0)
            throw new ArgumentOutOfRangeException(nameof(p), "Probability must be in [0, 1].");

        if (pVal == 0.0) return Zero;
        if (pVal == 1.0) return NumOps.MaxValue;

        // x = λ * (-ln(1-p))^(1/k)
        return NumOps.FromDouble(_lambda * Math.Pow(-Math.Log(1.0 - pVal), _invK));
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

        double xOverLambda = xVal * _invLambda;
        double xOverLambdaK = Math.Pow(xOverLambda, _k);

        // d/d(shape) log(pdf)
        double gradShape = _invK + Math.Log(xOverLambda) * (1.0 - xOverLambdaK);

        // d/d(scale) log(pdf) = -k/λ + k * (x/λ)^k / λ = (k/λ) * ((x/λ)^k - 1)
        double gradScale = _kOverLambda * (xOverLambdaK - 1.0);

        grad[0] = NumOps.FromDouble(gradShape);
        grad[1] = NumOps.FromDouble(gradScale);
        return grad;
    }

    /// <inheritdoc/>
    public override Matrix<T> FisherInformation()
    {
        double k = NumOps.ToDouble(_shape);
        double lambda = NumOps.ToDouble(_scale);

        // Euler-Mascheroni constant
        const double gamma = 0.5772156649;

        double iShape = ((1 - gamma) * (1 - gamma) + Math.PI * Math.PI / 6) / (k * k);
        double iScale = k * k / (lambda * lambda);
        double iShapeScale = -(1 - gamma) / lambda;

        return new Matrix<T>(new T[,]
        {
            { NumOps.FromDouble(iShape), NumOps.FromDouble(iShapeScale) },
            { NumOps.FromDouble(iShapeScale), NumOps.FromDouble(iScale) }
        });
    }

    /// <inheritdoc/>
    public override T Sample(Random random)
    {
        // Inverse CDF sampling
        double u = random.NextDouble();
        return NumOps.FromDouble(_lambda * Math.Pow(-Math.Log(1.0 - u), _invK));
    }

    [AiDotNet.Attributes.ScalarKernel("Stochastic sampling draws sequential Weibull variates from Random")]
    internal override void FillSamples(Random random, Span<T> destination)
    {
        double lambda = _lambda;
        double invK = _invK;
        if (typeof(T) == typeof(double))
        {
            ref double destRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(destination));
            for (int i = 0; i < destination.Length; i++)
            {
                double u = random.NextDouble();
                Unsafe.Add(ref destRef, i) = lambda * Math.Pow(-Math.Log(1.0 - u), invK);
            }
            return;
        }

        for (int i = 0; i < destination.Length; i++)
        {
            double u = random.NextDouble();
            destination[i] = NumOps.FromDouble(lambda * Math.Pow(-Math.Log(1.0 - u), invK));
        }
    }
}
