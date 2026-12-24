namespace AiDotNet.Kernels;

/// <summary>
/// Implements the Chi-Square kernel function for measuring similarity between data points.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// The Chi-Square kernel is based on the Chi-Square distance, which is particularly effective
/// for histogram data (such as image histograms, text frequency counts, etc.). It is commonly
/// used in computer vision and document classification tasks.
/// </para>
/// <para>
/// <b>For Beginners:</b> A kernel function is a mathematical tool that measures how similar two data points are.
/// The Chi-Square kernel is especially good at comparing data that represents counts or frequencies,
/// like how often words appear in documents or how many pixels of each color are in an image.
/// </para>
/// <para>
/// Think of the Chi-Square kernel as a specialized tool for comparing "how much" of something exists
/// in two different samples. It's particularly sensitive to differences in smaller values, which makes
/// it good at detecting subtle patterns in your data. For example, it might notice that two documents
/// use rare words in similar ways, even if their common words are different.
/// </para>
/// <para>
/// This kernel works best when your data contains only non-negative values, such as counts,
/// frequencies, or proportions.
/// </para>
/// </remarks>
public class ChiSquareKernel<T> : ITrainableKernel<T>
{
    /// <summary>
    /// Operations for performing numeric calculations with type T.
    /// </summary>
    private readonly INumericOperations<T> _numOps;

    /// <summary>
    /// The factor of the chi-squared distance.
    /// </summary>
    private readonly T _gamma;

    /// <summary>
    /// Initializes a new instance of the Chi-Square kernel.
    /// </summary>
    /// <param name="gamma">How quickly the similarity falls with the difference. Default is 1.0, as in scikit-learn.</param>
    /// <exception cref="ArgumentOutOfRangeException"><paramref name="gamma"/> isn't a finite number above 0.</exception>
    /// <remarks>
    /// <para>
    /// The kernel is k(x, y) = exp(-gamma * sum((x_i - y_i)^2 / (x_i + y_i))), as <c>chi2_kernel</c> in scikit-learn. It is only
    /// defined for vectors without negative values.
    /// </para>
    /// <para>
    /// <b>For Beginners:</b> With a larger gamma only very similar vectors count as similar.
    /// </para>
    /// </remarks>
    public ChiSquareKernel(double gamma = 1.0)
    {
        _numOps = MathHelper.GetNumericOperations<T>();
        _gamma = _numOps.FromDouble(KernelArguments.Positive(gamma, nameof(gamma)));
    }

    /// <summary>
    /// Calculates the Chi-Square kernel value between two vectors.
    /// </summary>
    /// <param name="x1">The first vector.</param>
    /// <param name="x2">The second vector.</param>
    /// <returns>The kernel value representing the similarity between the two vectors.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This method takes two data points (represented as vectors) and calculates
    /// how similar they are to each other using the Chi-Square kernel formula.
    /// </para>
    /// <para>
    /// The calculation works by:
    /// 1. For each pair of corresponding values in the vectors:
    ///    a. Finding the difference between the values
    ///    b. Squaring this difference
    ///    c. Dividing by the sum of the values
    /// 2. Adding up all these individual results
    /// 3. Multiplying the sum by -gamma and taking the exponential (so that higher values mean more similar)
    /// </para>
    /// <para>
    /// The result is a number between 0 and 1, where:
    /// - Values closer to 1 mean the vectors are very similar
    /// - Values closer to 0 mean the vectors are very different
    /// </para>
    /// <para>
    /// The method includes a safety check to avoid division by zero when the sum of corresponding
    /// values is zero.
    /// </para>
    /// </remarks>
    public T Calculate(Vector<T> x1, Vector<T> x2)
    {
        T sum = KernelVectorOps<T>.SafeChiSquaredSum(x1, x2);

        return _numOps.Exp(_numOps.Negate(_numOps.Multiply(_gamma, sum)));
    }

    /// <inheritdoc/>
    public IReadOnlyList<KernelParameter> Parameters => new[] { KernelArguments.Learned("Gamma", _numOps.ToDouble(_gamma)) };

    /// <inheritdoc/>
    public ITrainableKernel<T> WithParameters(IReadOnlyList<double> values)
    {
        KernelArguments.RequireValues(values, 1);
        return new ChiSquareKernel<T>(values[0]);
    }

    /// <inheritdoc/>
    public void AddGradients(Vector<T> x1, Vector<T> x2, T weight, double[] gradients)
    {
        KernelArguments.RequirePair(x1, x2, gradients, 1);
        double sum = _numOps.ToDouble(KernelVectorOps<T>.SafeChiSquaredSum(x1, x2));
        gradients[0] -= _numOps.ToDouble(weight) * sum * Math.Exp(-_numOps.ToDouble(_gamma) * sum);
    }
}
