namespace AiDotNet.Kernels;

/// <summary>
/// Implements the Piecewise Polynomial kernel for measuring similarity between data points.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// The Piecewise Polynomial kernel is a compact kernel function that produces a similarity measure
/// that becomes exactly zero when points are far enough apart.
/// </para>
/// <para>
/// <b>For Beginners:</b> A kernel function is a mathematical tool that measures how similar two data points are.
/// The Piecewise Polynomial kernel is special because it has a "cutoff distance" - if two points are
/// farther apart than this distance, the kernel says they have zero similarity.
/// </para>
/// <para>
/// This property makes the Piecewise Polynomial kernel useful for:
/// - Speeding up calculations in large datasets (since many calculations become zero)
/// - Problems where you only want nearby points to influence each other
/// - Creating sparse matrices in kernel methods
/// </para>
/// <para>
/// The kernels are those of Wendland, as in Rasmussen and Williams (2006), equation 4.21, and in GPyTorch. (For q = 2 version
/// 1.15.2 of GPyTorch has a wrong coefficient and gives other values.) With r = ||x - y|| /
/// length scale and j = floor(D / 2) + q + 1 for D features, the kernel is (1 - r)^(j + q) times a polynomial of degree q in r
/// for r below 1, and 0 from there on.
/// </para>
/// </remarks>
public class PiecewisePolynomialKernel<T> : IKernelFunction<T>
{
    private readonly int _q;
    private readonly T _lengthScale;
    private readonly INumericOperations<T> _numOps;

    /// <summary>
    /// Initializes a new instance of the Piecewise Polynomial kernel.
    /// </summary>
    /// <param name="q">The smoothness, 0 to 3. Default is 2. A Gaussian process with this kernel is q times differentiable.</param>
    /// <param name="lengthScale">The distance from which on two points have no similarity. Default is 1.0.</param>
    /// <exception cref="ArgumentOutOfRangeException">A parameter is out of range.</exception>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Choose the length scale by how far apart two points can be and still influence each other. With
    /// q = 0 the learned function has corners; larger values make it smoother.
    /// </para>
    /// </remarks>
    public PiecewisePolynomialKernel(int q = 2, double lengthScale = 1.0)
    {
        if (q < 0 || q > 3) throw new ArgumentOutOfRangeException(nameof(q), q, "The smoothness must be 0, 1, 2 or 3.");
        _numOps = MathHelper.GetNumericOperations<T>();
        _q = q;
        _lengthScale = _numOps.FromDouble(KernelArguments.Positive(lengthScale, nameof(lengthScale)));
    }

    /// <summary>
    /// Calculates the Piecewise Polynomial kernel value between two vectors.
    /// </summary>
    /// <param name="x1">The first vector.</param>
    /// <param name="x2">The second vector.</param>
    /// <returns>1 for equal vectors, falling to 0 at the length scale.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Pairs of points that are farther apart than the length scale give exactly 0, so a large kernel matrix
    /// has many zeros.
    /// </para>
    /// </remarks>
    public T Calculate(Vector<T> x1, Vector<T> x2)
    {
        double r = _numOps.ToDouble(_numOps.Divide(x1.EuclideanDistance(x2), _lengthScale));
        if (r >= 1.0) return _numOps.Zero;

        double j = x1.Length / 2 + _q + 1;
        double polynomial = _q switch
        {
            0 => 1.0,
            1 => (j + 1.0) * r + 1.0,
            2 => ((j * j + 4.0 * j + 3.0) / 3.0 * r + j + 2.0) * r + 1.0,
            _ => (((j * j * j + 9.0 * j * j + 23.0 * j + 15.0) / 15.0 * r + (6.0 * j * j + 36.0 * j + 45.0) / 15.0) * r + j + 3.0) * r + 1.0,
        };
        return _numOps.FromDouble(Math.Pow(1.0 - r, j + _q) * polynomial);
    }
}
