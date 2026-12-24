namespace AiDotNet.Kernels;

/// <summary>
/// Implements the probability product kernel for comparing discrete distributions.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// The kernel is k(p, q) = sum over i of (p_i * q_i)^rho (Jebara, Kondor and Howard, 2004). With rho = 1/2 it is the
/// Bhattacharyya kernel, the same as <see cref="HellingerKernel{T}"/>, and 1 for equal distributions. With rho = 1 it is the
/// expected likelihood kernel, the plain dot product.
/// </para>
/// <para>
/// <b>For Beginners:</b> A distribution says how something is divided up, for example 70% cats and 30% dogs. This kernel is large
/// for two rows that divide up the same way. The entries of each row should be shares that add up to 1; divide counts by their
/// sum first.
/// </para>
/// </remarks>
public class ProbabilityProductKernel<T> : IKernelFunction<T>
{
    private readonly T _rho;
    private readonly INumericOperations<T> _numOps;

    /// <summary>
    /// Initializes a new instance of the probability product kernel.
    /// </summary>
    /// <param name="rho">The power of the products. Default is 0.5.</param>
    /// <exception cref="ArgumentOutOfRangeException"><paramref name="rho"/> isn't a finite number above 0.</exception>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> With a larger rho the big shares decide; with a smaller one the small shares count as well.
    /// </para>
    /// </remarks>
    public ProbabilityProductKernel(double rho = 0.5)
    {
        _numOps = MathHelper.GetNumericOperations<T>();
        _rho = _numOps.FromDouble(KernelArguments.Positive(rho, nameof(rho)));
    }

    /// <summary>
    /// Calculates the probability product kernel value between two vectors.
    /// </summary>
    /// <param name="x1">The first vector.</param>
    /// <param name="x2">The second vector.</param>
    /// <returns>A value of at least 0; higher means more similar.</returns>
    /// <exception cref="ArgumentException">The vectors differ in length, or a value is negative.</exception>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> A category that one of the two doesn't have adds nothing.
    /// </para>
    /// </remarks>
    public T Calculate(Vector<T> x1, Vector<T> x2)
    {
        if (x1.Length != x2.Length)
            throw new ArgumentException("Vectors must have the same length.");
        if (x1.Length == 0)
            return _numOps.Zero;

        var engine = AiDotNetEngine.Current;
        if (_numOps.LessThan(engine.TensorMinValue(engine.Min(x1, x2).AsTensor()), _numOps.Zero))
            throw new ArgumentException("The probability product kernel compares shares, so no value may be negative.");
        return engine.Sum(engine.Power(engine.Multiply(x1, x2), _rho));
    }
}
