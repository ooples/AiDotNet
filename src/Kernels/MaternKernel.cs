using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using AiDotNet.Helpers;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Compilation;

namespace AiDotNet.Kernels;

/// <summary>
/// Implements the Matérn family of kernels with configurable smoothness parameter.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> The Matérn kernel is one of the most important kernels in GP practice.
/// It provides a middle ground between the very smooth RBF kernel and rougher kernels.
///
/// The smoothness parameter ν controls how "wiggly" the functions can be:
/// - ν = 1/2: Exponential kernel (functions are continuous but not differentiable)
/// - ν = 3/2: Once differentiable (good for many real-world applications)
/// - ν = 5/2: Twice differentiable (often used as default)
/// - ν → ∞: RBF/Gaussian kernel (infinitely differentiable)
///
/// In mathematical terms:
/// k(r) = (2^(1-ν)/Γ(ν)) × (√(2ν)×r/l)^ν × K_ν(√(2ν)×r/l)
///
/// Where:
/// - r = |x - x'| is the distance
/// - l is the length scale
/// - ν is the smoothness parameter
/// - K_ν is the modified Bessel function
/// </para>
/// <para>
/// Why use Matérn over RBF?
///
/// 1. **More realistic**: Real-world functions are rarely infinitely smooth
/// 2. **Better extrapolation**: RBF can be overly smooth for extrapolation
/// 3. **Physical motivation**: Many physical processes have finite smoothness
/// 4. **Computational**: ν = 1/2, 3/2, 5/2 have simple closed forms
///
/// Rule of thumb:
/// - If you're unsure, start with ν = 5/2 (Matérn 5/2)
/// - For rough data, try ν = 3/2
/// - For very noisy data, ν = 1/2 might help
/// </para>
/// </remarks>
public class MaternKernel<T> : IKernelFunction<T>
{
    /// <summary>
    /// The smoothness parameter (ν).
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This controls how "smooth" or "wiggly" the GP functions are.
    ///
    /// Common values:
    /// - 0.5: Ornstein-Uhlenbeck process (rough, only continuous)
    /// - 1.5: Once differentiable (moderate smoothness)
    /// - 2.5: Twice differentiable (fairly smooth, popular default)
    /// - Higher values approach RBF behavior
    /// </para>
    /// </remarks>
    private readonly double _nu;

    /// <summary>
    /// The length scale parameter.
    /// </summary>
    private readonly double _lengthScale;

    /// <summary>
    /// The signal variance (kernel scale).
    /// </summary>
    private readonly double _variance;

    /// <summary>
    /// Operations for performing numeric calculations with type T.
    /// </summary>
    private readonly INumericOperations<T> _numOps;

    /// <summary>
    /// Initializes a new Matérn kernel.
    /// </summary>
    /// <param name="nu">The smoothness parameter. Common values: 0.5, 1.5, 2.5.</param>
    /// <param name="lengthScale">The length scale parameter. Default is 1.0.</param>
    /// <param name="variance">The signal variance. Default is 1.0.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Creates a Matérn kernel with specified smoothness.
    ///
    /// Recommended starting points:
    /// - nu=2.5 is a good default for most problems
    /// - lengthScale: Set based on the scale of your input data
    /// - variance: Set based on the variance of your output data
    ///
    /// Example:
    /// var kernel = new MaternKernel&lt;double&gt;(nu: 2.5, lengthScale: 1.0);
    /// </para>
    /// </remarks>
    public MaternKernel(double nu = 2.5, double lengthScale = 1.0, double variance = 1.0)
    {
        if (nu <= 0)
            throw new ArgumentException("Smoothness parameter nu must be positive.", nameof(nu));
        if (lengthScale <= 0)
            throw new ArgumentException("Length scale must be positive.", nameof(lengthScale));
        if (variance <= 0)
            throw new ArgumentException("Variance must be positive.", nameof(variance));

        _nu = nu;
        _lengthScale = lengthScale;
        _variance = variance;
        _numOps = MathHelper.GetNumericOperations<T>();
    }

    internal const double NuMatchTolerance = 0.01;
    internal const double NearZeroDistanceThreshold = 1e-10;
    private static readonly double Sqrt3 = Math.Sqrt(3.0);
    private static readonly double Sqrt5 = Math.Sqrt(5.0);

    internal enum MaternClosedFormKind
    {
        None = 0,
        OneHalf = 1,
        ThreeHalves = 2,
        FiveHalves = 3
    }

    internal static MaternClosedFormKind ClassifyClosedFormNu(double nu)
    {
        if (Math.Abs(nu - 0.5) < NuMatchTolerance) return MaternClosedFormKind.OneHalf;
        if (Math.Abs(nu - 1.5) < NuMatchTolerance) return MaternClosedFormKind.ThreeHalves;
        if (Math.Abs(nu - 2.5) < NuMatchTolerance) return MaternClosedFormKind.FiveHalves;
        return MaternClosedFormKind.None;
    }

    internal MaternClosedFormKind ClosedFormKind => ClassifyClosedFormNu(_nu);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static double EvaluateClosedFormDouble(
        double distance, MaternClosedFormKind kind, double invLengthScale, double variance)
    {
        if (distance < NearZeroDistanceThreshold)
        {
            return variance;
        }

        double scaled = distance * invLengthScale;
        if (kind == MaternClosedFormKind.OneHalf)
        {
            return variance * Math.Exp(-scaled);
        }

        if (kind == MaternClosedFormKind.ThreeHalves)
        {
            double s3 = Sqrt3 * scaled;
            return variance * (1.0 + s3) * Math.Exp(-s3);
        }

        double s5 = Sqrt5 * scaled;
        return variance * (1.0 + s5 + (s5 * s5) / 3.0) * Math.Exp(-s5);
    }

    /// <summary>
    /// Gets the smoothness parameter (ν).
    /// </summary>
    public double Nu => _nu;

    /// <summary>
    /// Gets the length scale.
    /// </summary>
    public double LengthScale => _lengthScale;

    /// <summary>
    /// Gets the signal variance.
    /// </summary>
    public double Variance => _variance;

    /// <summary>
    /// Calculates the Matérn kernel value between two vectors.
    /// </summary>
    /// <param name="x1">The first vector.</param>
    /// <param name="x2">The second vector.</param>
    /// <returns>The kernel value.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Computes the covariance between two points using the Matérn function.
    ///
    /// For common values of ν, we use closed-form expressions:
    /// - ν = 1/2: k(r) = σ² × exp(-r/l)
    /// - ν = 3/2: k(r) = σ² × (1 + √3×r/l) × exp(-√3×r/l)
    /// - ν = 5/2: k(r) = σ² × (1 + √5×r/l + 5r²/(3l²)) × exp(-√5×r/l)
    ///
    /// These closed forms are much faster than the general Bessel function formulation.
    /// </para>
    /// </remarks>
    public T Calculate(Vector<T> x1, Vector<T> x2)
    {
        if (x1.Length != x2.Length)
            throw new ArgumentException("Vectors must have the same length.");

        // Closed forms for nu = 1/2, 3/2, 5/2 run generically in T with engine ops.
        var closedFormKind = ClosedFormKind;
        if (closedFormKind != MaternClosedFormKind.None)
        {
            var engine = AiDotNetEngine.Current;
            if (engine.GetType() == typeof(CpuEngine) && !GraphMode.IsActive && typeof(T) == typeof(double))
            {
                int n = x1.Length;
                ref double a = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(x1.AsSpan()));
                ref double b = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(x2.AsSpan()));
                double sq = 0.0;
                for (int i = 0; i < n; i++)
                {
                    double d = Unsafe.Add(ref a, i) - Unsafe.Add(ref b, i);
                    sq += d * d;
                }
                double res = EvaluateClosedFormDouble(Math.Sqrt(sq), closedFormKind, 1.0 / _lengthScale, _variance);
                return Unsafe.As<double, T>(ref res);
            }

            var diffVector = engine.Subtract(x1, x2);
            return ComputeClosedFormMatern(_numOps.Sqrt(engine.DotProduct(diffVector, diffVector)), closedFormKind);
        }

        // General nu needs the modified Bessel function K_nu, which has no engine op yet.
        // Compute Euclidean distance using the vectorized engine (or a direct double span fast path on CPU).
        var generalEngine = AiDotNetEngine.Current;
        double r;
        if (generalEngine.GetType() == typeof(CpuEngine) && !GraphMode.IsActive && typeof(T) == typeof(double))
        {
            int n = x1.Length;
            ref double a = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(x1.AsSpan()));
            ref double b = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(x2.AsSpan()));
            double sq = 0.0;
            for (int i = 0; i < n; i++)
            {
                double d = Unsafe.Add(ref a, i) - Unsafe.Add(ref b, i);
                sq += d * d;
            }
            r = Math.Sqrt(sq);
        }
        else
        {
            using (new NoGradScope<double>())
            {
                var x1Double = new Vector<double>(ConversionsHelper.ToDoubles<T>(x1.AsSpan()));
                var x2Double = new Vector<double>(ConversionsHelper.ToDoubles<T>(x2.AsSpan()));
                var diff = generalEngine.Subtract(x1Double, x2Double);
                r = Math.Sqrt(generalEngine.DotProduct(diff, diff));
            }
        }

        double result = ComputeMatern(r);
        return _numOps.FromDouble(result);
    }

    /// <summary>
    /// Matérn closed forms for nu = 1/2, 3/2 and 5/2 (Rasmussen &amp; Williams 2006, eq. 4.16-4.17).
    /// </summary>
    private T ComputeClosedFormMatern(T r, MaternClosedFormKind kind)
    {
        T variance = _numOps.FromDouble(_variance);
        if (_numOps.LessThan(r, _numOps.FromDouble(NearZeroDistanceThreshold)))
        {
            return variance;
        }

        T scaledR = _numOps.Divide(r, _numOps.FromDouble(_lengthScale));
        if (kind == MaternClosedFormKind.OneHalf)
        {
            // Matérn 1/2 (exponential)
            return _numOps.Multiply(variance, _numOps.Exp(_numOps.Negate(scaledR)));
        }

        if (kind == MaternClosedFormKind.ThreeHalves)
        {
            // Matérn 3/2
            T sqrt3R = _numOps.Multiply(_numOps.FromDouble(Sqrt3), scaledR);
            return _numOps.Multiply(_numOps.Multiply(variance, _numOps.Add(_numOps.One, sqrt3R)), _numOps.Exp(_numOps.Negate(sqrt3R)));
        }

        // Matérn 5/2
        T sqrt5R = _numOps.Multiply(_numOps.FromDouble(Sqrt5), scaledR);
        T polynomial = _numOps.Add(_numOps.Add(_numOps.One, sqrt5R), _numOps.Divide(_numOps.Multiply(sqrt5R, sqrt5R), _numOps.FromDouble(3.0)));
        return _numOps.Multiply(_numOps.Multiply(variance, polynomial), _numOps.Exp(_numOps.Negate(sqrt5R)));
    }

    /// <summary>
    /// Computes the Matérn function value for a given distance when ν has no closed form
    /// (Calculate handles ν = 1/2, 3/2 and 5/2 through ComputeClosedFormMatern).
    /// </summary>
    /// <param name="r">The Euclidean distance.</param>
    /// <returns>The kernel value.</returns>
    private double ComputeMatern(double r)
    {
        // Only an exact zero distance takes the limit: for small ν the kernel is still far below the variance at
        // distances a fixed cutoff would treat as zero.
        if (r <= 0.0)
        {
            return _variance;
        }

        // General case through the log of the Bessel function
        return ComputeGeneralMatern(r / _lengthScale);
    }

    /// <summary>
    /// Computes the general Matérn function k(r) = σ² 2^(1-ν)/Γ(ν) (√(2ν) r/ℓ)^ν K_ν(√(2ν) r/ℓ)
    /// (scikit-learn's <c>Matern</c> for ν outside {1/2, 3/2, 5/2}).
    /// </summary>
    private double ComputeGeneralMatern(double scaledR)
    {
        double z = Math.Sqrt(2.0 * _nu) * scaledR;

        if (z <= 0.0)
        {
            return _variance;
        }

        // Combined in log space, signal variance included: z^ν and K_ν(z) can each overflow or underflow on
        // their own (small z with large ν, or large z) while the kernel value is representable.
        double logValue = (1.0 - _nu) * Math.Log(2.0) - StatisticalSpecialFunctions.LogGamma(_nu)
                          + _nu * Math.Log(z) + StatisticalSpecialFunctions.LogBesselK(_nu, z);
        return _variance > 0.0 ? Math.Exp(logValue + Math.Log(_variance)) : _variance * Math.Exp(logValue);
    }

    /// <summary>
    /// Creates a Matérn 1/2 (exponential) kernel.
    /// </summary>
    /// <param name="lengthScale">The length scale.</param>
    /// <param name="variance">The signal variance.</param>
    /// <returns>A Matérn kernel with ν = 1/2.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> The Matérn 1/2 is equivalent to the exponential kernel.
    /// It produces continuous but non-differentiable functions (rough/jagged).
    ///
    /// Use when: Your data has abrupt changes or you model an Ornstein-Uhlenbeck process.
    /// </para>
    /// </remarks>
    public static MaternKernel<T> Matern12(double lengthScale = 1.0, double variance = 1.0)
    {
        return new MaternKernel<T>(nu: 0.5, lengthScale: lengthScale, variance: variance);
    }

    /// <summary>
    /// Creates a Matérn 3/2 kernel.
    /// </summary>
    /// <param name="lengthScale">The length scale.</param>
    /// <param name="variance">The signal variance.</param>
    /// <returns>A Matérn kernel with ν = 3/2.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> The Matérn 3/2 produces once-differentiable functions.
    /// This is a good choice for moderately smooth data.
    ///
    /// Use when: Your data is fairly smooth but not extremely so.
    /// </para>
    /// </remarks>
    public static MaternKernel<T> Matern32(double lengthScale = 1.0, double variance = 1.0)
    {
        return new MaternKernel<T>(nu: 1.5, lengthScale: lengthScale, variance: variance);
    }

    /// <summary>
    /// Creates a Matérn 5/2 kernel.
    /// </summary>
    /// <param name="lengthScale">The length scale.</param>
    /// <param name="variance">The signal variance.</param>
    /// <returns>A Matérn kernel with ν = 5/2.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> The Matérn 5/2 produces twice-differentiable functions.
    /// This is often the recommended default for GP regression.
    ///
    /// Use when: You're not sure which kernel to use - this is a good starting point.
    /// </para>
    /// </remarks>
    public static MaternKernel<T> Matern52(double lengthScale = 1.0, double variance = 1.0)
    {
        return new MaternKernel<T>(nu: 2.5, lengthScale: lengthScale, variance: variance);
    }
}
