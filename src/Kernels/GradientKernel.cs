using AiDotNet.Helpers;

namespace AiDotNet.Kernels;

/// <summary>
/// Kernel that incorporates gradient observations for GPs with derivative information.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> Sometimes you have access not just to function values f(x),
/// but also to gradient information ∇f(x) (the rate of change in each direction).
///
/// This is common in:
/// - Bayesian optimization: When evaluating an expensive function, you might also
///   get gradient information "for free" (e.g., via automatic differentiation)
/// - Physics-informed ML: Physical laws often constrain derivatives
/// - Adjoint methods: Gradients are computed alongside function values
///
/// The GradientKernel extends a base kernel to model both values and gradients.
/// If f(x) is a GP with kernel k(x, x'), then:
/// - Cov(f(x), f(x')) = k(x, x')
/// - Cov(∂f/∂xᵢ, f(x')) = ∂k(x, x')/∂xᵢ
/// - Cov(∂f/∂xᵢ, ∂f/∂x'ⱼ) = ∂²k(x, x')/∂xᵢ∂x'ⱼ
///
/// This lets you use gradient observations to improve predictions, especially
/// when gradient observations are cheaper than function observations.
/// </para>
/// <para>
/// Usage: Create with a base kernel (RBF, Matern, etc.) that supports gradients.
/// The resulting kernel operates on extended vectors: [x; d]. The last entry d is -1 for a value of the function, or the
/// number of the feature for a derivative with respect to it.
/// </para>
/// </remarks>
public class GradientKernel<T> : IKernelFunction<T>, IColumnKernel<T>
{
    /// <summary>
    /// The base kernel from which derivatives are computed.
    /// </summary>
    private readonly IKernelFunction<T> _baseKernel;

    /// <summary>
    /// The input dimensionality.
    /// </summary>
    private readonly int _inputDim;

    /// <summary>
    /// The length scale parameter (needed for gradient computation).
    /// </summary>
    private readonly double _lengthScale;

    /// <summary>
    /// The variance of the function values.
    /// </summary>
    private readonly double _outputScale;

    /// <summary>
    /// The kernel type for gradient computation.
    /// </summary>
    private readonly GradientKernelType _kernelType;

    /// <summary>
    /// Operations for performing numeric calculations with type T.
    /// </summary>
    private readonly INumericOperations<T> _numOps;

    /// <summary>
    /// Supported base kernel types for gradient computation.
    /// </summary>
    public enum GradientKernelType
    {
        /// <summary>RBF (Gaussian/Squared Exponential) kernel.</summary>
        RBF,
        /// <summary>Matern 5/2 kernel.</summary>
        Matern52,
        /// <summary>Matern 3/2 kernel.</summary>
        Matern32,
        /// <summary>Polynomial kernel.</summary>
        Polynomial
    }

    /// <summary>
    /// Initializes a new GradientKernel.
    /// </summary>
    /// <param name="inputDim">The input dimensionality.</param>
    /// <param name="kernelType">The type of base kernel.</param>
    /// <param name="lengthScale">The length scale parameter.</param>
    /// <param name="outputScale">The output scale (variance).</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Creates a kernel that handles both function values and gradients.
    ///
    /// For RBF kernel: k(x, x') = σ² × exp(-r²/(2l²))
    /// The gradient formulas are analytically derived:
    /// - ∂k/∂xᵢ = -(xᵢ - x'ᵢ)/l² × k(x, x')
    /// - ∂²k/∂xᵢ∂x'ⱼ = (δᵢⱼ/l² - (xᵢ - x'ᵢ)(xⱼ - x'ⱼ)/l⁴) × k(x, x')
    ///
    /// Matern kernels have more complex but still tractable gradient formulas.
    /// </para>
    /// </remarks>
    public GradientKernel(
        int inputDim,
        GradientKernelType kernelType = GradientKernelType.RBF,
        double lengthScale = 1.0,
        double outputScale = 1.0)
    {
        if (inputDim < 1)
            throw new ArgumentException("Input dimension must be at least 1.", nameof(inputDim));
        if (lengthScale <= 0)
            throw new ArgumentException("Length scale must be positive.", nameof(lengthScale));
        if (outputScale <= 0)
            throw new ArgumentException("Output scale must be positive.", nameof(outputScale));
        if (kernelType == GradientKernelType.Polynomial)
            throw new NotSupportedException(
                "Polynomial kernel does not support gradient observations because its derivatives " +
                "are not implemented. Use RBF, Matern52, or Matern32 instead.");

        _inputDim = inputDim;
        _kernelType = kernelType;
        _lengthScale = lengthScale;
        _outputScale = outputScale;
        _numOps = MathHelper.GetNumericOperations<T>();

        // Create the appropriate base kernel
        // Note: GaussianKernel uses sigma (length scale), MaternKernel uses (nu, lengthScale, variance)
        _baseKernel = kernelType switch
        {
            GradientKernelType.Matern52 => new MaternKernel<T>(2.5, lengthScale, outputScale),
            GradientKernelType.Matern32 => new MaternKernel<T>(1.5, lengthScale, outputScale),
            _ => outputScale == 1.0 ? new GaussianKernel<T>(lengthScale) : new ScaleKernel<T>(new GaussianKernel<T>(lengthScale), outputScale)
        };
    }

    /// <summary>
    /// Gets the input dimensionality.
    /// </summary>
    public int InputDim => _inputDim;

    /// <summary>
    /// Gets the kernel type.
    /// </summary>
    public GradientKernelType KernelType => _kernelType;

    /// <summary>
    /// Gets the length scale.
    /// </summary>
    public double LengthScale => _lengthScale;

    /// <summary>
    /// Gets the base kernel.
    /// </summary>
    public IKernelFunction<T> BaseKernel => _baseKernel;

    /// <inheritdoc/>
    IKernelFunction<T> IColumnKernel<T>.SelectColumns(int[] active, int inputFeatures)
        => throw new NotSupportedException(
            "GradientKernel reads which feature a gradient belongs to from the data, so it cannot be used with selected features.");

    /// <summary>
    /// Calculates the kernel value between two points (value-value, value-gradient, or gradient-gradient).
    /// </summary>
    /// <param name="x1">First extended vector: [input..., gradientDim (or -1 for value)]</param>
    /// <param name="x2">Second extended vector: [input..., gradientDim (or -1 for value)]</param>
    /// <returns>The appropriate kernel value or gradient covariance.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> The extended vector format encodes whether this is a value or gradient observation.
    /// - gradientDim = -1: This is a function value observation
    /// - gradientDim = 0, 1, 2, ...: This is a gradient observation for dimension gradientDim
    ///
    /// The kernel returns:
    /// - k(x, x') if both are values
    /// - ∂k/∂xᵢ if one is value, one is gradient in dim i
    /// - ∂²k/∂xᵢ∂x'ⱼ if both are gradients
    /// </para>
    /// </remarks>
    public T Calculate(Vector<T> x1, Vector<T> x2)
    {
        // Expected format: [input_0, input_1, ..., input_{d-1}, gradientDim]
        // gradientDim = -1 for value observation
        // gradientDim = 0, 1, ..., d-1 for gradient observation in that dimension

        int len1 = x1.Length;
        int len2 = x2.Length;
        int expectedLen = _inputDim + 1;

        if (len1 != expectedLen)
            throw new ArgumentException($"x1 must have length {expectedLen} (inputDim + 1), got {len1}.", nameof(x1));
        if (len2 != expectedLen)
            throw new ArgumentException($"x2 must have length {expectedLen} (inputDim + 1), got {len2}.", nameof(x2));

        int gradDim1 = (int)Math.Round(_numOps.ToDouble(x1[len1 - 1]));
        int gradDim2 = (int)Math.Round(_numOps.ToDouble(x2[len2 - 1]));

        // Validate gradient dimensions: -1 for value, or [0, inputDim-1] for gradient
        if (gradDim1 < -1 || gradDim1 >= _inputDim)
            throw new ArgumentOutOfRangeException(nameof(x1),
                $"Gradient dimension {gradDim1} in x1 must be -1 (value) or in [0, {_inputDim - 1}].");
        if (gradDim2 < -1 || gradDim2 >= _inputDim)
            throw new ArgumentOutOfRangeException(nameof(x2),
                $"Gradient dimension {gradDim2} in x2 must be -1 (value) or in [0, {_inputDim - 1}].");

        // Extract input parts
        var input1 = ExtractInput(x1);
        var input2 = ExtractInput(x2);

        // Determine which type of covariance to compute
        bool isValue1 = gradDim1 < 0;
        bool isValue2 = gradDim2 < 0;

        if (isValue1 && isValue2)
        {
            // Value-Value: k(x, x')
            return _baseKernel.Calculate(input1, input2);
        }
        else if (isValue1)
        {
            // Value-Gradient: Cov(f(x), ∂f/∂x'_j) = ∂k/∂x'_j
            return _numOps.FromDouble(ComputeFirstDerivative(input1, input2, gradDim2, false));
        }
        else if (isValue2)
        {
            // Gradient-Value: Cov(∂f/∂x_i, f(x')) = ∂k/∂x_i
            return _numOps.FromDouble(ComputeFirstDerivative(input1, input2, gradDim1, true));
        }
        else
        {
            // Gradient-Gradient: Cov(∂f/∂x_i, ∂f/∂x'_j) = ∂²k/∂x_i∂x'_j
            return _numOps.FromDouble(ComputeSecondDerivative(input1, input2, gradDim1, gradDim2));
        }
    }

    /// <summary>
    /// Extracts the input part from an extended vector (removes the gradient dimension flag).
    /// </summary>
    private Vector<T> ExtractInput(Vector<T> extended)
    {
        return extended.GetSubVector(0, extended.Length - 1);
    }

    /// <summary>
    /// Computes the first derivative of the kernel with respect to one input.
    /// </summary>
    /// <param name="x1">First input.</param>
    /// <param name="x2">Second input.</param>
    /// <param name="dim">Dimension to differentiate.</param>
    /// <param name="wrtFirst">True to differentiate w.r.t. x1, false for x2.</param>
    /// <returns>The first derivative ∂k/∂x_dim.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This computes how the kernel changes as you move one of the inputs
    /// in a particular direction. For RBF kernel:
    /// ∂k/∂x_i = -(x_i - x'_i)/l² × k(x, x')
    /// </para>
    /// </remarks>
    private double ComputeFirstDerivative(Vector<T> x1, Vector<T> x2, int dim, bool wrtFirst)
    {
        double xi = _numOps.ToDouble(x1[dim]);
        double xi_prime = _numOps.ToDouble(x2[dim]);
        double diff = xi - xi_prime;
        double derivative = RadialDerivatives(ComputeDistance(x1, x2)).First * diff;
        return wrtFirst ? derivative : -derivative;
    }

    /// <summary>
    /// Computes the second derivative of the kernel (mixed partial).
    /// </summary>
    /// <param name="x1">First input.</param>
    /// <param name="x2">Second input.</param>
    /// <param name="dim1">Dimension for x1.</param>
    /// <param name="dim2">Dimension for x2.</param>
    /// <returns>The second derivative ∂²k/∂x_dim1 ∂x'_dim2.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This computes the cross-covariance between gradient observations
    /// in different dimensions. For RBF kernel:
    /// ∂²k/∂x_i∂x'_j = (δ_ij/l² - (x_i - x'_i)(x_j - x'_j)/l⁴) × k(x, x')
    /// </para>
    /// </remarks>
    private double ComputeSecondDerivative(Vector<T> x1, Vector<T> x2, int dim1, int dim2)
    {
        double diff_i = _numOps.ToDouble(x1[dim1]) - _numOps.ToDouble(x2[dim1]);
        double diff_j = _numOps.ToDouble(x1[dim2]) - _numOps.ToDouble(x2[dim2]);

        (double first, double second) = RadialDerivatives(ComputeDistance(x1, x2));
        return -((dim1 == dim2 ? first : 0.0) + second * diff_i * diff_j);
    }

    /// <summary>
    /// For a kernel k(r): k'(r) / r and (k'(r) / r)' / r. With d = x - x', the derivative with respect to x_i is First * d_i, and
    /// the one with respect to x_i and x'_j is -(First * (i == j) + Second * d_i * d_j).
    /// </summary>
    private (double First, double Second) RadialDerivatives(double r)
    {
        double l2 = _lengthScale * _lengthScale;
        switch (_kernelType)
        {
            case GradientKernelType.Matern52:
            {
                double z = Math.Sqrt(5.0) * r / _lengthScale, scale = _outputScale * 5.0 / (3.0 * l2) * Math.Exp(-z);
                return (-scale * (1.0 + z), 5.0 * scale / l2);
            }

            case GradientKernelType.Matern32:
            {
                // Second grows without limit towards r = 0, but slower than the d_i d_j it is multiplied with.
                double z = Math.Sqrt(3.0) * r / _lengthScale, scale = _outputScale * 3.0 / l2 * Math.Exp(-z);
                return (-scale, r > 0.0 ? scale * Math.Sqrt(3.0) / (_lengthScale * r) : 0.0);
            }

            default:
            {
                double value = _outputScale * Math.Exp(-r * r / (2.0 * l2));
                return (-value / l2, value / (l2 * l2));
            }
        }
    }

    /// <summary>
    /// Computes Euclidean distance between two vectors.
    /// </summary>
    private double ComputeDistance(Vector<T> x1, Vector<T> x2)
    {
        return _numOps.ToDouble(VectorHelper.EuclideanDistance(x1, x2));
    }

    /// <summary>
    /// Creates an extended vector for a value observation.
    /// </summary>
    /// <param name="input">The input vector.</param>
    /// <returns>Extended vector with gradient dimension flag = -1.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Use this to create the extended format for function value observations.
    /// </para>
    /// </remarks>
    public Vector<T> CreateValueObservation(Vector<T> input)
    {
        return Vector<T>.Concatenate(input, Vector<T>.CreateDefault(1, _numOps.FromDouble(-1)));
    }

    /// <summary>
    /// Creates an extended vector for a gradient observation.
    /// </summary>
    /// <param name="input">The input vector.</param>
    /// <param name="gradientDim">The dimension of the gradient.</param>
    /// <returns>Extended vector with gradient dimension flag.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Use this to create the extended format for gradient observations.
    /// gradientDim specifies which partial derivative this observation represents.
    /// </para>
    /// </remarks>
    public Vector<T> CreateGradientObservation(Vector<T> input, int gradientDim)
    {
        if (gradientDim < 0 || gradientDim >= _inputDim)
            throw new ArgumentOutOfRangeException(nameof(gradientDim));

        return Vector<T>.Concatenate(input, Vector<T>.CreateDefault(1, _numOps.FromDouble(gradientDim)));
    }
}
