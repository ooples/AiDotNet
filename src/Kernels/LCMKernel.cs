using AiDotNet.Validation;

namespace AiDotNet.Kernels;

/// <summary>
/// Linear Coregionalization Model (LCM) kernel for multi-output Gaussian Processes.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> The Linear Coregionalization Model (LCM) is a powerful method
/// for multi-output Gaussian Processes. It models the correlations between multiple
/// outputs using a sum of products of input kernels and output covariance matrices.
///
/// The model assumes each output is a linear combination of latent functions:
/// y_d(x) = Σᵢ aᵢ_d × uᵢ(x)
///
/// Where:
/// - y_d(x) is output d at input x
/// - uᵢ(x) are independent latent functions, each with their own kernel kᵢ(x, x')
/// - aᵢ_d are mixing coefficients
///
/// The resulting multi-output kernel is:
/// k((x, d), (x', d')) = Σᵢ Bᵢ[d, d'] × kᵢ(x, x')
///
/// Where Bᵢ = aᵢ × aᵢᵀ is the coregionalization matrix for component i.
///
/// Why use LCM?
/// 1. **Flexible correlation structure**: Different components can capture different relationships
/// 2. **Interpretability**: Each component models a specific pattern shared across outputs
/// 3. **Efficiency**: Exploits Kronecker structure for faster computation
/// </para>
/// <para>
/// Applications:
/// - Multi-task learning (related prediction tasks)
/// - Sensor networks (multiple sensors measuring related quantities)
/// - Financial modeling (correlated asset returns)
/// - Geostatistics (co-kriging for multiple spatial variables)
/// </para>
/// </remarks>
public class LCMKernel<T> : IKernelFunction<T>, IColumnKernel<T>
{
    /// <summary>
    /// The input kernels for each component.
    /// </summary>
    private readonly IKernelFunction<T>[] _inputKernels;

    /// <summary>
    /// The coregionalization matrices for each component.
    /// </summary>
    private readonly Matrix<T>[] _coregMatrices;

    /// <summary>
    /// Number of components (latent functions).
    /// </summary>
    private readonly int _numComponents;

    /// <summary>
    /// Number of outputs.
    /// </summary>
    private readonly int _numOutputs;

    /// <summary>
    /// Operations for performing numeric calculations with type T.
    /// </summary>
    private readonly INumericOperations<T> _numOps;

    /// <summary>
    /// Initializes a new LCM kernel with specified kernels and coregionalization matrices.
    /// </summary>
    /// <param name="inputKernels">Input kernel for each component.</param>
    /// <param name="coregMatrices">Coregionalization matrix B_i for each component.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Creates an LCM kernel with explicit component specifications.
    ///
    /// Example for 2 outputs and 2 components:
    /// var rbf = new GaussianKernel&lt;double&gt;(lengthScale: 1.0);
    /// var matern = MaternKernel&lt;double&gt;.Matern52(lengthScale: 0.5);
    /// var kernels = new[] { rbf, matern };
    ///
    /// // Coregionalization matrices define output correlations
    /// var B1 = Matrix&lt;double&gt;.FromRows(new[] { 1.0, 0.8 }, new[] { 0.8, 1.0 });  // Strong correlation
    /// var B2 = Matrix&lt;double&gt;.FromRows(new[] { 0.5, 0.1 }, new[] { 0.1, 0.5 });  // Weak correlation
    /// var coregMatrices = new[] { B1, B2 };
    ///
    /// var lcm = new LCMKernel&lt;double&gt;(kernels, coregMatrices);
    /// </para>
    /// </remarks>
    public LCMKernel(IKernelFunction<T>[] inputKernels, Matrix<T>[] coregMatrices)
    {
        if (inputKernels is null) throw new ArgumentNullException(nameof(inputKernels));
        if (coregMatrices is null) throw new ArgumentNullException(nameof(coregMatrices));
        if (inputKernels.Length == 0)
            throw new ArgumentException("Must have at least one component.", nameof(inputKernels));
        if (inputKernels.Length != coregMatrices.Length)
            throw new ArgumentException("Number of kernels must match number of coregionalization matrices.");

        _numComponents = inputKernels.Length;

        // Verify all coregionalization matrices have the same dimensions
        int numOutputs = coregMatrices[0].Rows;
        if (coregMatrices[0].Rows != coregMatrices[0].Columns)
            throw new ArgumentException("Coregionalization matrices must be square.");

        foreach (var B in coregMatrices)
        {
            if (B.Rows != numOutputs || B.Columns != numOutputs)
                throw new ArgumentException("All coregionalization matrices must have the same dimensions.");
        }

        _numOutputs = numOutputs;
        _inputKernels = new IKernelFunction<T>[_numComponents];
        _coregMatrices = new Matrix<T>[_numComponents];

        for (int i = 0; i < _numComponents; i++)
        {
            Guard.NotNull(inputKernels[i], $"inputKernels[{i}]");
            _inputKernels[i] = inputKernels[i];
            _coregMatrices[i] = coregMatrices[i].Clone();
        }

        _numOps = MathHelper.GetNumericOperations<T>();
    }

    /// <summary>
    /// Initializes a new LCM kernel with random coregionalization matrices.
    /// </summary>
    /// <param name="inputKernels">Input kernel for each component.</param>
    /// <param name="numOutputs">Number of outputs.</param>
    /// <param name="rank">Rank of each coregionalization matrix. If null, uses full rank.</param>
    /// <param name="seed">Random seed for initialization.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Creates an LCM kernel with randomly initialized correlations.
    ///
    /// The rank parameter controls the complexity:
    /// - Full rank: Can model any correlation pattern between outputs
    /// - Low rank: Assumes outputs share some underlying factors
    ///
    /// This is useful when you want to learn the output correlations from data.
    /// </para>
    /// </remarks>
    public LCMKernel(IKernelFunction<T>[] inputKernels, int numOutputs, int? rank = null, int? seed = null)
    {
        if (inputKernels is null) throw new ArgumentNullException(nameof(inputKernels));
        if (inputKernels.Length == 0)
            throw new ArgumentException("Must have at least one component.", nameof(inputKernels));
        if (numOutputs < 1)
            throw new ArgumentException("Must have at least one output.", nameof(numOutputs));

        _numComponents = inputKernels.Length;
        _numOutputs = numOutputs;
        int effectiveRank = rank ?? numOutputs;
        if (effectiveRank < 1 || effectiveRank > numOutputs)
            throw new ArgumentException("Rank must be between 1 and numOutputs.", nameof(rank));

        var rand = seed.HasValue
            ? RandomHelper.CreateSeededRandom(seed.Value)
            : RandomHelper.CreateSecureRandom();

        _inputKernels = new IKernelFunction<T>[_numComponents];
        _numOps = MathHelper.GetNumericOperations<T>();
        var engine = AiDotNetEngine.Current;
        _coregMatrices = new Matrix<T>[_numComponents];
        T bound = _numOps.FromDouble(1.0 / Math.Sqrt(effectiveRank));
        T lowerBound = _numOps.Negate(bound);
        var stabilizer = engine.MatrixMultiplyScalar(Matrix<T>.CreateIdentity(numOutputs), _numOps.FromDouble(0.1));

        for (int i = 0; i < _numComponents; i++)
        {
            Guard.NotNull(inputKernels[i], $"inputKernels[{i}]");
            _inputKernels[i] = inputKernels[i];

            // Generate random factor matrix L_i with entries uniform in [-1/sqrt(rank), 1/sqrt(rank)),
            // then B_i = L_i × L_i^T plus a small diagonal for stability
            var factor = engine.TensorRandomUniformRange(new[] { numOutputs, effectiveRank },
                lowerBound, bound, rand.Next());
            var gram = engine.TensorMatMul(factor, engine.TensorTranspose(factor)).ToMatrix();
            _coregMatrices[i] = engine.MatrixAdd(gram, stabilizer);
        }
    }

    /// <summary>
    /// Gets the number of components (latent functions).
    /// </summary>
    public int NumComponents => _numComponents;

    /// <summary>
    /// Gets the number of outputs.
    /// </summary>
    public int NumOutputs => _numOutputs;

    /// <summary>
    /// Gets the input kernel for a specific component.
    /// </summary>
    /// <param name="componentIndex">Index of the component.</param>
    /// <returns>The input kernel for that component.</returns>
    public IKernelFunction<T> GetInputKernel(int componentIndex)
    {
        if (componentIndex < 0 || componentIndex >= _numComponents)
            throw new ArgumentOutOfRangeException(nameof(componentIndex));
        return _inputKernels[componentIndex];
    }

    /// <summary>
    /// Gets a copy of the coregionalization matrix for a specific component.
    /// </summary>
    /// <param name="componentIndex">Index of the component.</param>
    /// <returns>The coregionalization matrix B_i.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Returns the matrix that describes how outputs correlate
    /// under this component. B[d, d'] indicates how much outputs d and d' co-vary
    /// when driven by this latent function.
    /// </para>
    /// </remarks>
    public Matrix<T> GetCoregMatrix(int componentIndex)
    {
        if (componentIndex < 0 || componentIndex >= _numComponents)
            throw new ArgumentOutOfRangeException(nameof(componentIndex));
        return _coregMatrices[componentIndex].Clone();
    }

    /// <inheritdoc/>
    IKernelFunction<T> IColumnKernel<T>.SelectColumns(int[] active, int inputFeatures)
    {
        // The last column says which output a row belongs to; the input kernels never see it.
        int outputColumn = active[active.Length - 1];
        if (active.Length < 2 || outputColumn != active.Max() || (inputFeatures > 0 && outputColumn != inputFeatures - 1))
        {
            throw new ArgumentException(
                "LCMKernel reads the output number from the last column: select that column last, after at least one other.");
        }

        int[] inputs = active.Take(active.Length - 1).ToArray();
        return new LCMKernel<T>(
            Array.ConvertAll(_inputKernels, kernel => kernel.SelectColumns(inputs, outputColumn)), _coregMatrices);
    }

    /// <summary>
    /// Calculates the LCM kernel value between two output-input pairs.
    /// </summary>
    /// <param name="x1">First vector: [input..., outputIndex]</param>
    /// <param name="x2">Second vector: [input..., outputIndex]</param>
    /// <returns>The kernel value k((x1, d1), (x2, d2)).</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> The extended vector format includes the output index as the last element.
    ///
    /// The computation is:
    /// k((x, d), (x', d')) = Σᵢ B_i[d, d'] × k_i(x, x')
    ///
    /// This sums over all components, each contributing its coregionalization weight
    /// times its input kernel evaluation.
    /// </para>
    /// </remarks>
    public T Calculate(Vector<T> x1, Vector<T> x2)
    {
        // Expected format: [input_0, ..., input_{d-1}, outputIndex]
        int len1 = x1.Length;
        int len2 = x2.Length;

        if (len1 < 2 || len2 < 2)
            throw new ArgumentException("Extended vectors must have at least 2 elements.");

        int output1 = (int)Math.Round(_numOps.ToDouble(x1[len1 - 1]));
        int output2 = (int)Math.Round(_numOps.ToDouble(x2[len2 - 1]));

        if (output1 < 0 || output1 >= _numOutputs || output2 < 0 || output2 >= _numOutputs)
        {
            return _numOps.FromDouble(0);
        }

        // Extract input parts
        var input1 = ExtractInput(x1);
        var input2 = ExtractInput(x2);

        // Sum over components: k((x,d), (x',d')) = Σᵢ B_i[d,d'] × k_i(x, x')
        return WeightedComponentSum(input1, input2, output1, output2);
    }

    /// <summary>
    /// Calculates the kernel value for explicit output indices.
    /// </summary>
    /// <param name="input1">First input vector.</param>
    /// <param name="input2">Second input vector.</param>
    /// <param name="output1">Index of first output.</param>
    /// <param name="output2">Index of second output.</param>
    /// <returns>The kernel value.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Direct computation when you have separate input vectors and output indices.
    /// More efficient than creating extended vectors.
    /// </para>
    /// </remarks>
    public T CalculateForOutputs(Vector<T> input1, Vector<T> input2, int output1, int output2)
    {
        if (output1 < 0 || output1 >= _numOutputs)
            throw new ArgumentOutOfRangeException(nameof(output1));
        if (output2 < 0 || output2 >= _numOutputs)
            throw new ArgumentOutOfRangeException(nameof(output2));

        return WeightedComponentSum(input1, input2, output1, output2);
    }

    /// <summary>
    /// Computes Σᵢ B_i[output1, output2] × k_i(input1, input2).
    /// </summary>
    private T WeightedComponentSum(Vector<T> input1, Vector<T> input2, int output1, int output2)
    {
        var kernelValues = new Vector<T>(_inputKernels.Select(kernel => kernel.Calculate(input1, input2)));
        var coregEntries = new Vector<T>(_coregMatrices.Select(matrix => CoregEntry(matrix, output1, output2)));
        return AiDotNetEngine.Current.DotProduct(coregEntries, kernelValues);
    }

    /// <summary>
    /// Reads B[output1, output2].
    /// </summary>
    private static T CoregEntry(Matrix<T> matrix, int output1, int output2) => matrix[output1, output2];

    /// <summary>
    /// Extracts the input part from an extended vector.
    /// </summary>
    private Vector<T> ExtractInput(Vector<T> extended)
    {
        return extended.GetSubVector(0, extended.Length - 1);
    }

    /// <summary>
    /// Creates an extended vector for a specific output.
    /// </summary>
    /// <param name="input">The input vector.</param>
    /// <param name="outputIndex">The output index.</param>
    /// <returns>Extended vector with output index appended.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Use this to create the extended format for LCM kernel computation.
    /// </para>
    /// </remarks>
    public Vector<T> CreateExtendedVector(Vector<T> input, int outputIndex)
    {
        if (outputIndex < 0 || outputIndex >= _numOutputs)
            throw new ArgumentOutOfRangeException(nameof(outputIndex));

        return Vector<T>.Concatenate(input, Vector<T>.CreateDefault(1, _numOps.FromDouble(outputIndex)));
    }

    /// <summary>
    /// Gets the total correlation matrix across all components.
    /// </summary>
    /// <returns>Summed and normalized correlation matrix.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Returns an overall view of how outputs correlate,
    /// combining information from all components. Useful for understanding
    /// the aggregate output relationships.
    /// </para>
    /// </remarks>
    public Matrix<T> GetTotalCorrelation()
    {
        var engine = AiDotNetEngine.Current;

        // Sum coregionalization matrices
        var total = Tensor<T>.FromMatrix(_coregMatrices.Aggregate((sum, matrix) => engine.MatrixAdd(sum, matrix)));

        // Convert to correlation: total[d1, d2] / (sqrt(max(total[d1, d1], 1e-10)) * sqrt(max(total[d2, d2], 1e-10)))
        var diagonal = engine.ReduceSum(
            engine.TensorMultiply(total, Tensor<T>.FromMatrix(Matrix<T>.CreateIdentity(_numOutputs))), new[] { 1 });
        var std = engine.TensorSqrt(engine.TensorClampMin(diagonal, _numOps.FromDouble(1e-10)));
        var grid = new[] { _numOutputs, _numOutputs };
        var stdProduct = engine.TensorMultiply(
            engine.TensorBroadcastTo(std.Reshape(new[] { _numOutputs, 1 }), grid),
            engine.TensorBroadcastTo(std.Reshape(new[] { 1, _numOutputs }), grid));

        return engine.TensorDivide(total, stdProduct).ToMatrix();
    }

    /// <summary>
    /// Creates a simple LCM kernel with one component.
    /// </summary>
    /// <param name="inputKernel">The input kernel.</param>
    /// <param name="numOutputs">Number of outputs.</param>
    /// <param name="outputCorrelation">Correlation between all outputs.</param>
    /// <returns>An LCM kernel with uniform output correlation.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Creates the simplest multi-output kernel:
    /// one latent function with uniform correlation between all outputs.
    ///
    /// This is known as the Intrinsic Coregionalization Model (ICM).
    /// </para>
    /// </remarks>
    public static LCMKernel<T> SingleComponent(
        IKernelFunction<T> inputKernel,
        int numOutputs,
        double outputCorrelation = 0.5)
    {
        if (numOutputs < 1)
            throw new ArgumentOutOfRangeException(nameof(numOutputs), "Number of outputs must be at least 1.");

        // For single output, correlation is irrelevant (no cross-correlation to define)
        if (numOutputs == 1)
        {
            if (outputCorrelation != 0.5 && outputCorrelation != 0.0 && outputCorrelation != 1.0)
            {
                // Just ignore correlation for single output since it doesn't matter
            }
        }
        else
        {
            // For numOutputs >= 2, validate correlation bounds
            double minCorrelation = -1.0 / (numOutputs - 1);
            if (outputCorrelation < minCorrelation || outputCorrelation > 1.0)
                throw new ArgumentException(
                    $"Correlation must be between {minCorrelation:F3} and 1.0 for {numOutputs} outputs.",
                    nameof(outputCorrelation));
        }

        var numOps = MathHelper.GetNumericOperations<T>();
        var engine = AiDotNetEngine.Current;
        var B = engine.TensorWhere(
            Tensor<T>.FromMatrix(Matrix<T>.CreateIdentity(numOutputs)),
            Tensor<T>.CreateDefault(new[] { numOutputs, numOutputs }, numOps.One),
            Tensor<T>.CreateDefault(new[] { numOutputs, numOutputs }, numOps.FromDouble(outputCorrelation)))
            .ToMatrix();

        return new LCMKernel<T>(
            new[] { inputKernel },
            new[] { B });
    }
}
