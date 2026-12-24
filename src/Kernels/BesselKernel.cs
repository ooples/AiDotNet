namespace AiDotNet.Kernels;

/// <summary>
/// Implements the Bessel kernel function for measuring similarity between data points.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// The Bessel kernel is based on the Bessel functions of the first kind, which are solutions to 
/// Bessel's differential equation. This kernel is particularly useful for problems involving 
/// circular or cylindrical data patterns.
/// </para>
/// <para>
/// <b>For Beginners:</b> A kernel function is a mathematical tool that measures how similar two data points are.
/// The Bessel kernel is a specialized similarity measure that works well for certain types of data,
/// especially data with circular or radial patterns (like sound waves, vibrations, or heat distribution
/// in circular objects). It's named after Friedrich Bessel, a mathematician who studied these special
/// mathematical functions in the 19th century.
/// </para>
/// <para>
/// Think of the Bessel kernel as a way to compare data points while taking into account their
/// "wave-like" or "oscillating" properties, similar to how ripples spread in water.
/// </para>
/// </remarks>
public class BesselKernel<T> : IKernelFunction<T>
{
    /// <summary>
    /// The order of the Bessel function to use in the kernel calculation.
    /// </summary>
    /// <remarks>
    /// <b>For Beginners:</b> The order parameter determines which specific Bessel function to use.
    /// Different orders capture different types of oscillatory patterns in your data.
    /// Order 0 (the default) is the most commonly used and works well for many applications.
    /// </remarks>
    private readonly T _order;

    /// <summary>
    /// The scaling parameter that controls the width of the kernel.
    /// </summary>
    /// <remarks>
    /// <b>For Beginners:</b> Think of sigma as a "zoom level" for your similarity measurement.
    /// A smaller sigma makes the kernel more sensitive to small differences between data points,
    /// while a larger sigma makes the kernel more tolerant of differences.
    /// </remarks>
    private readonly T _sigma;

    /// <summary>
    /// Operations for performing numeric calculations with type T.
    /// </summary>
    private readonly INumericOperations<T> _numOps;

    /// <summary>
    /// Initializes a new instance of the Bessel kernel with optional parameters.
    /// </summary>
    /// <param name="order">The order of the Bessel function to use. Default is 0.</param>
    /// <param name="sigma">The scaling parameter that controls the width of the kernel. Default is 1.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This constructor sets up the Bessel kernel with your chosen settings.
    /// If you don't specify any settings, it will use default values that work well for many problems.
    /// </para>
    /// <para>
    /// The order parameter (default 0) determines which specific Bessel function to use in the calculations.
    /// The sigma parameter (default 1) controls how quickly the similarity decreases as points get farther apart.
    /// </para>
    /// </remarks>
    /// <exception cref="ArgumentOutOfRangeException">A parameter is out of range.</exception>
    public BesselKernel(double order = 0.0, double sigma = 1.0)
    {
        _numOps = MathHelper.GetNumericOperations<T>();
        _order = _numOps.FromDouble(KernelArguments.NotNegative(order, nameof(order)));
        _sigma = _numOps.FromDouble(KernelArguments.Positive(sigma, nameof(sigma)));
    }

    /// <summary>
    /// Calculates the Bessel kernel value between two vectors.
    /// </summary>
    /// <param name="x1">The first vector.</param>
    /// <param name="x2">The second vector.</param>
    /// <returns>The kernel value representing the similarity between the two vectors.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This method takes two data points (represented as vectors) and calculates
    /// how similar they are to each other using the Bessel kernel formula.
    /// </para>
    /// <para>
    /// The calculation works by:
    /// 1. Finding the distance between the two points
    /// 2. Scaling this distance using the sigma parameter
    /// 3. Applying the Bessel function of the first kind to this scaled distance
    /// 4. Dividing by the scaled distance raised to the power of the order
    /// </para>
    /// <para>
    /// Higher output values indicate greater similarity between the vectors.
    /// </para>
    /// </remarks>
    public T Calculate(Vector<T> x1, Vector<T> x2)
    {
        double distance = _numOps.ToDouble(_numOps.Divide(x1.EuclideanDistance(x2), _sigma));
        return _numOps.FromDouble(BesselOverPower(_numOps.ToDouble(_order), distance));
    }

    /// <summary>
    /// J_v(x) / x^v for v of at least 0. At x = 0 this is its limit, 1 / (2^v Gamma(v + 1)).
    /// </summary>
    internal static double BesselOverPower(double order, double x)
    {
        if (!(order >= 0.0)) throw new ArgumentException("The order of the Bessel kernel must be at least 0.");
        if (double.IsNaN(x)) return double.NaN;
        if (double.IsInfinity(x)) return 0.0;

        double quarter = x * x / 4.0;
        if (quarter <= order + 1.0)
        {
            // The power series. Up to here it has no zero and its terms fall, so no digits are lost.
            double term = 1.0, sum = 1.0;
            for (int k = 1; Math.Abs(term) > 1e-17; k++)
            {
                term *= -quarter / (k * (order + k));
                sum += term;
            }

            return sum * Math.Exp(-order * Math.Log(2.0) - StatisticalSpecialFunctions.LogGamma(order + 1.0));
        }

        return (x > Math.Max(50.0, order * order) ? LargeArgument(order, x) : DownwardRecurrence(order, x)) * Math.Exp(-order * Math.Log(x));
    }

    /// <summary>
    /// Miller's method: the recurrence J_(v-1) = (2 v / x) J_v - J_(v+1) from a start far above, where any two values will do,
    /// scaled by (x / 2)^a = sum over k of (a + 2 k) Gamma(a + k) / k! J_(a + 2 k) with the fractional part a of the order.
    /// </summary>
    private static double DownwardRecurrence(double order, double x)
    {
        int whole = (int)Math.Floor(order);
        double fraction = order - whole, largest = Math.Max(order, x);
        int start = 2 * (int)((largest + 12.0 * Math.Pow(largest, 1.0 / 3.0) + 30.0) / 2.0);

        // Gamma(a + k) / k! at k = start / 2; for a = 0 the term k = 0 is J_0 itself.
        int half = start / 2;
        double weight = Math.Exp(StatisticalSpecialFunctions.LogGamma(fraction + half) - StatisticalSpecialFunctions.LogGamma(half + 1.0));
        double above = 0.0, value = 1e-280, scale = 0.0, wanted = 0.0;
        for (int n = start; ; n--)
        {
            if (n == whole) wanted = value;
            if (n % 2 == 0)
            {
                int k = n / 2;
                scale += k == 0 ? Math.Exp(StatisticalSpecialFunctions.LogGamma(fraction + 1.0)) * value : (fraction + n) * weight * value;
                if (k > 1) weight *= k / (fraction + k - 1.0);
            }

            if (n == 0) break;
            (above, value) = (value, 2.0 * (fraction + n) / x * value - above);
            if (Math.Abs(value) > 1e200)
            {
                above *= 1e-200;
                value *= 1e-200;
                scale *= 1e-200;
                wanted *= 1e-200;
            }
        }

        return wanted / scale * Math.Pow(x / 2.0, fraction);
    }

    /// <summary>Hankel's expansion for arguments far above the order.</summary>
    private static double LargeArgument(double order, double x)
    {
        double even = 1.0, odd = 0.0, term = 1.0;
        for (int k = 1; k < 60 && Math.Abs(term) > 1e-17; k++)
        {
            double twice = 2.0 * k - 1.0;
            term *= (4.0 * order * order - twice * twice) / (8.0 * k * x);
            double signed = k % 4 < 2 ? term : -term;
            if (k % 2 == 0) even += signed;
            else odd += signed;
        }

        double angle = x - (order / 2.0 + 0.25) * Math.PI;
        return Math.Sqrt(2.0 / (Math.PI * x)) * (even * Math.Cos(angle) - odd * Math.Sin(angle));
    }
}
