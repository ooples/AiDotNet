using AiDotNet.Helpers;

namespace AiDotNet.Distributions;

/// <summary>
/// Abstract base class for parametric probability distributions.
/// </summary>
/// <remarks>
/// <para>
/// This base class provides common functionality for all distributions including
/// numeric operations through INumericOperations, default implementations for
/// sampling, and helper methods for numerical computations.
/// </para>
/// <para>
/// <b>For Beginners:</b> This is the foundation that all specific distributions
/// (Normal, Laplace, Gamma, etc.) build upon. It handles the common math operations
/// so each distribution only needs to implement its specific formulas.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
public abstract class DistributionBase<T> : ISamplingDistribution<T>
{
    /// <summary>
    /// Numeric operations for type T.
    /// </summary>
    protected static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();

    /// <summary>
    /// Default random number generator for sampling.
    /// </summary>
    private static readonly ThreadLocal<Random> DefaultRandom = new(() => RandomHelper.CreateSecureRandom());

    /// <summary>
    /// Mathematical constants.
    /// </summary>
    protected static readonly T Pi = NumOps.FromDouble(Math.PI);
    protected static readonly T TwoPi = NumOps.FromDouble(2.0 * Math.PI);
    protected static readonly T SqrtTwoPi = NumOps.FromDouble(Math.Sqrt(2.0 * Math.PI));
    protected static readonly T LogTwoPi = NumOps.FromDouble(Math.Log(2.0 * Math.PI));
    protected static readonly T Half = NumOps.FromDouble(0.5);
    protected static readonly T One = NumOps.One;
    protected static readonly T Two = NumOps.FromDouble(2.0);
    protected static readonly T Zero = NumOps.Zero;

    /// <inheritdoc/>
    public abstract int NumParameters { get; }

    /// <inheritdoc/>
    public abstract Vector<T> Parameters { get; set; }

    /// <inheritdoc/>
    public abstract string[] ParameterNames { get; }

    /// <inheritdoc/>
    public abstract T Mean { get; }

    /// <inheritdoc/>
    public abstract T Variance { get; }

    /// <inheritdoc/>
    public virtual T StdDev => NumOps.Sqrt(Variance);

    /// <inheritdoc/>
    public abstract T Pdf(T x);

    /// <inheritdoc/>
    public abstract T LogPdf(T x);

    /// <inheritdoc/>
    public abstract T Cdf(T x);

    /// <inheritdoc/>
    public abstract T InverseCdf(T p);

    /// <inheritdoc/>
    public abstract Vector<T> GradLogPdf(T x);

    /// <inheritdoc/>
    public abstract Matrix<T> FisherInformation();

    /// <inheritdoc/>
    /// <remarks>
    /// A distribution carries no learned tensors -- its parameters ARE its configuration -- so
    /// rebuilding it from the recorded constructor is the whole copy, with no state to reload.
    /// </remarks>
    public virtual IParametricDistribution<T> Clone()
        => (IParametricDistribution<T>)AiDotNet.Models.CloneEngine.CopyConfiguration(this);

    /// <inheritdoc/>
    public abstract T Sample(Random random);

    /// <inheritdoc/>
    public virtual Vector<T> Sample(Random random, int count)
    {
        if (count <= 0)
            throw new ArgumentOutOfRangeException(nameof(count), "Count must be positive.");

        var samples = new T[count];
        for (int i = 0; i < count; i++)
        {
            samples[i] = Sample(random);
        }
        return new Vector<T>(samples);
    }

    /// <inheritdoc/>
    public T Sample() => Sample((DefaultRandom.Value ?? throw new InvalidOperationException("DefaultRandom.Value is null where it is required.")));

    /// <inheritdoc/>
    public Vector<T> Sample(int count) => Sample((DefaultRandom.Value ?? throw new InvalidOperationException("DefaultRandom.Value is null where it is required.")), count);

    /// <summary>
    /// Generates a standard normal random variate using the Box-Muller transform.
    /// </summary>
    /// <param name="random">The random number generator.</param>
    /// <returns>A standard normal random variate.</returns>
    protected static double BoxMullerNormal(Random random)
    {
        double u1 = 1.0 - random.NextDouble(); // Avoid log(0)
        double u2 = random.NextDouble();
        return Math.Sqrt(-2.0 * Math.Log(u1)) * Math.Cos(2.0 * Math.PI * u2);
    }

    /// <summary>
    /// Computes the standard normal CDF from the complementary error function.
    /// </summary>
    /// <param name="x">The value at which to compute the CDF.</param>
    /// <returns>The standard normal CDF at x.</returns>
    protected static double StandardNormalCdf(double x)
    {
        // erfc-based, so the lower tail keeps its relative accuracy far from the mean.
        return StatisticalSpecialFunctions.NormalCdf(x);
    }

    /// <summary>
    /// Computes the standard normal inverse CDF (probit function).
    /// </summary>
    /// <param name="p">The probability.</param>
    /// <returns>The inverse CDF value.</returns>
    protected static double StandardNormalInverseCdf(double p)
    {
        if (p <= 0) return double.NegativeInfinity;
        if (p >= 1) return double.PositiveInfinity;

        // Wichura's AS 241, accurate to about 1e-16.
        return StatisticalSpecialFunctions.InverseNormal(p);
    }

    /// <summary>
    /// Computes the error function to double precision.
    /// </summary>
    /// <param name="x">The input value.</param>
    /// <returns>The error function value.</returns>
    protected static double Erf(double x)
    {
        return StatisticalSpecialFunctions.Erf(x);
    }

    /// <summary>
    /// Computes the log of the gamma function (Lanczos, double precision).
    /// </summary>
    /// <param name="x">The input value.</param>
    /// <returns>The log gamma value.</returns>
    protected static double LogGamma(double x)
    {
        if (x <= 0)
            throw new ArgumentOutOfRangeException(nameof(x), "Argument must be positive.");

        return StatisticalSpecialFunctions.LogGamma(x);
    }

    /// <summary>
    /// Computes the gamma function.
    /// </summary>
    /// <param name="x">The input value.</param>
    /// <returns>The gamma function value.</returns>
    protected static double Gamma(double x)
    {
        return Math.Exp(LogGamma(x));
    }

    /// <summary>
    /// Computes the digamma (psi) function - the derivative of log gamma.
    /// </summary>
    /// <param name="x">The input value.</param>
    /// <returns>The digamma function value.</returns>
    protected static double Digamma(double x)
    {
        if (x <= 0)
            throw new ArgumentOutOfRangeException(nameof(x), "Argument must be positive.");

        double result = 0.0;

        // Use recurrence relation for small x
        while (x < 6)
        {
            result -= 1.0 / x;
            x += 1.0;
        }

        // Asymptotic expansion for large x
        double x2 = 1.0 / (x * x);
        result += Math.Log(x) - 0.5 / x
            - x2 * (1.0 / 12.0 - x2 * (1.0 / 120.0 - x2 * (1.0 / 252.0 - x2 * (1.0 / 240.0 - x2 / 132.0))));

        return result;
    }

    /// <summary>
    /// Computes the trigamma function - the second derivative of log gamma.
    /// </summary>
    /// <param name="x">The input value.</param>
    /// <returns>The trigamma function value.</returns>
    protected static double Trigamma(double x)
    {
        if (x <= 0)
            throw new ArgumentOutOfRangeException(nameof(x), "Argument must be positive.");

        double result = 0.0;

        // Use recurrence relation for small x
        while (x < 6)
        {
            result += 1.0 / (x * x);
            x += 1.0;
        }

        // Asymptotic expansion for large x
        double x2 = 1.0 / (x * x);
        result += 1.0 / x + x2 * (0.5 + (1.0 / 6.0 - x2 * (1.0 / 30.0 - x2 * (1.0 / 42.0 - x2 * (1.0 / 30.0 - x2 * 5.0 / 66.0)))) / x);

        return result;
    }

    /// <summary>
    /// Computes the regularized incomplete beta function.
    /// </summary>
    protected static double BetaIncomplete(double a, double b, double x)
    {
        if (x < 0 || x > 1)
            throw new ArgumentOutOfRangeException(nameof(x), "x must be in [0, 1].");

        return StatisticalSpecialFunctions.RegularizedIncompleteBeta(a, b, x);
    }

}
