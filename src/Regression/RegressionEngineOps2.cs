using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using AiDotNet.Models.Options;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Compilation;

namespace AiDotNet.Regression;

/// <summary>
/// Whole-array engine building blocks for the regression models (index tensors, scatter/gather,
/// row selection), so the models do not walk vectors and matrices one element at a time.
/// </summary>
internal static class RegressionEngineOps2
{
    /// <summary>A rows x columns matrix over <paramref name="flat"/> read in row-major order (bulk copy).</summary>
    public static Matrix<T> FromRowMajor<T>(Vector<T> flat, int rows, int columns)
    {
        var matrix = new Matrix<T>(rows, columns);
        flat.AsSpan().Slice(0, rows * columns).CopyTo(matrix.AsWritableSpan());
        return matrix;
    }

    /// <summary>
    /// One dense layer over a batch: every row of <paramref name="inputs"/> (batch x in) times the transpose of
    /// <paramref name="weights"/> (out x in), plus <paramref name="bias"/>: batch x out.
    /// </summary>
    public static Matrix<T> DenseForward<T>(Matrix<T> inputs, Matrix<T> weights, Vector<T> bias)
    {
        var engine = AiDotNet.Tensors.Engines.AiDotNetEngine.Current;
        var product = engine.TensorMatMul(Tensor<T>.FromMatrix(inputs), Tensor<T>.FromMatrix(weights.Transpose()));
        var rowBias = engine.TensorBroadcastTo(new Tensor<T>(new[] { 1, bias.Length }, bias), new[] { inputs.Rows, bias.Length });
        return engine.TensorAdd(product, rowBias).ToMatrix();
    }

    /// <summary>
    /// The sum over the batch of each sample's weight gradient delta_s a_s' (deltas: batch x out, inputs: batch x in),
    /// as one product: deltas' inputs (out x in).
    /// </summary>
    public static Matrix<T> BatchOuterProductSum<T>(Matrix<T> deltas, Matrix<T> inputs)
    {
        var engine = AiDotNet.Tensors.Engines.AiDotNetEngine.Current;
        return engine.TensorMatMul(Tensor<T>.FromMatrix(deltas.Transpose()), Tensor<T>.FromMatrix(inputs)).ToMatrix();
    }

    /// <summary>The sum of each column over the rows (the batch sum of per-sample bias gradients).</summary>
    public static Vector<T> ColumnSums<T>(Matrix<T> m)
    {
        var engine = AiDotNet.Tensors.Engines.AiDotNetEngine.Current;
        return engine.ReduceSum(Tensor<T>.FromMatrix(m), new[] { 0 }, keepDims: false).ToVector();
    }

    /// <summary>Each row of <paramref name="deltas"/> (batch x out) times <paramref name="weights"/> (out x in).</summary>
    public static Matrix<T> BackpropagateThroughDense<T>(Matrix<T> deltas, Matrix<T> weights)
    {
        var engine = AiDotNet.Tensors.Engines.AiDotNetEngine.Current;
        return engine.TensorMatMul(Tensor<T>.FromMatrix(deltas), Tensor<T>.FromMatrix(weights)).ToMatrix();
    }

    /// <summary>
    /// <paramref name="count"/> elements of <paramref name="source"/> from <paramref name="start"/>, or an empty vector
    /// when <paramref name="count"/> is 0.
    /// </summary>
    /// <remarks>
    /// Vector.GetSubVector rejects a start index equal to the length even for zero elements, so slicing "everything
    /// after the first" out of a one-element vector (an intercept-only fit, a single lag, a one-sample series) threw
    /// where the element loops it replaced simply ran zero times.
    /// </remarks>
    public static Vector<T> Slice<T>(Vector<T> source, int start, int count)
        => count == 0 ? new Vector<T>(0) : source.GetSubVector(start, count);

    /// <summary>
    /// The minimum-norm least-squares solution of <c>design * b = target</c>, computed from the design itself
    /// rather than from the normal equations.
    /// </summary>
    /// <remarks>
    /// Forming X'X squares the condition number, and the usual remedy -- adding a small ridge to the diagonal --
    /// changes the answer: on the Diabetes data a ridge of 1e-9 times the mean diagonal moved every prediction by
    /// up to 5e-5. Here the columns are scaled to unit norm (so a feature's units cannot make it look negligible)
    /// and the system is solved with the SVD pseudo-inverse, which is exact for a full-rank design and returns the
    /// minimum-norm solution, with finite predictions, when columns are collinear.
    /// </remarks>
    public static Vector<T> SolveLeastSquares<T>(Matrix<T> design, Vector<T> target)
    {
        var numOps = MathHelper.GetNumericOperations<T>();
        int columns = design.Columns;
        if (columns == 0)
        {
            return new Vector<T>(0);
        }

        var engine = AiDotNet.Tensors.Engines.AiDotNetEngine.Current;
        var designTensor = Tensor<T>.FromMatrix(design);
        var norms = engine.TensorSqrt(engine.ReduceSum(engine.TensorSquare(designTensor), new[] { 0 }, keepDims: false));
        var scales = engine.TensorWhere(
            engine.TensorGreaterThan(norms, numOps.Zero), norms, engine.TensorOnesLike(norms)).ToVector();
        var scaled = engine.TensorDivide(
            designTensor,
            engine.TensorBroadcastTo(Tensor<T>.FromVector(scales).Reshape(new[] { 1, columns }), new[] { design.Rows, columns }))
            .ToMatrix();

        var solution = engine.Divide(SolveScaledLeastSquares(scaled, target), scales);
        return solution;
    }

    /// <summary>
    /// The SVD pseudo-inverse solution of <c>scaled * b = target</c>, through a thin QR factorization when the
    /// design has more rows than columns.
    /// </summary>
    /// <remarks>
    /// <para>
    /// A full SVD of an m x d design builds an m x m left factor: O(m^2) memory and, with the dense Householder
    /// matrices the bidiagonalization used, O(d m^3) time -- 18.5 GB and 10 s for a 4,000 x 20 fit (#2952). Least
    /// squares never needs that factor. With <c>X = Q R</c> (Q m x d with orthonormal columns, R d x d upper
    /// triangular), <c>X+ = R+ Q'</c>, so the minimum-norm solution is the SVD pseudo-inverse of the small R applied
    /// to <c>Q' target</c>. R has exactly X's singular values (Q is an isometry), so the same rank cutoff decides
    /// which directions count, and the answer is the one the full SVD gave to rounding. This is LAPACK's
    /// <c>gelsd</c> route for tall problems (QR first, then the SVD of R): O(m d^2) time and O(m d) memory.
    /// </para>
    /// <para>
    /// The reflectors are applied in place as vectors (never as matrices) in double precision, and only R and
    /// <c>Q' target</c> are kept.
    /// </para>
    /// </remarks>
    private static Vector<T> SolveScaledLeastSquares<T>(Matrix<T> scaled, Vector<T> target)
    {
        int rows = scaled.Rows;
        int columns = scaled.Columns;
        if (target.Length != rows)
        {
            throw new ArgumentException(
                $"The target has {target.Length} values but the design has {rows} rows.", nameof(target));
        }

        if (rows <= columns)
        {
            return new AiDotNet.DecompositionMethods.MatrixDecomposition.SvdDecomposition<T>(scaled).Solve(target);
        }

        double[] rowMajor = Tensor<T>.FromMatrix(scaled).Cast<double>().ToArray();
        double[] rhs = target.AsTensor().Cast<double>().ToArray();
        var (r, projected) = ThinHouseholderQr(rowMajor, rows, columns, rhs);

        // The cutoff the full SVD of the m x d design used (max(m, d) * eps relative to the largest singular value).
        double relativeTolerance = Math.Max(rows, columns) * 2.220446049250313e-16;
        var rMatrix = new Tensor<double>(r, new[] { columns, columns }).Cast<T>().ToMatrix();
        var qtb = new Tensor<double>(projected, new[] { columns }).Cast<T>().ToVector();
        return new AiDotNet.DecompositionMethods.MatrixDecomposition.SvdDecomposition<T>(
            rMatrix, relativeTolerance: relativeTolerance).Solve(qtb);
    }

    /// <summary>
    /// Householder QR of a tall rows x columns matrix (row-major in <paramref name="rowMajor"/>): the columns x
    /// columns upper-triangular R (row-major) and the first <c>columns</c> entries of <c>Q' rhs</c>.
    /// </summary>
    internal static (double[] R, double[] Projected) ThinHouseholderQr(double[] rowMajor, int rows, int columns, double[] rhs)
    {
        // Column-major working copy, so every reflector sweeps contiguous memory.
        var a = new double[rows * columns];
        for (int i = 0; i < rows; i++)
        {
            int source = i * columns;
            for (int j = 0; j < columns; j++) a[j * rows + i] = rowMajor[source + j];
        }

        var b = (double[])rhs.Clone();
        var v = new double[rows];
        int steps = Math.Min(rows, columns);
        for (int k = 0; k < steps; k++)
        {
            int column = k * rows;
            double scale = 0.0;
            for (int i = k; i < rows; i++) scale = Math.Max(scale, Math.Abs(a[column + i]));
            if (scale == 0.0)
            {
                continue;
            }

            // The column's norm below the diagonal, scaled against overflow and underflow.
            double sum = 0.0;
            for (int i = k; i < rows; i++)
            {
                double value = a[column + i] / scale;
                sum += value * value;
            }

            double norm = scale * Math.Sqrt(sum);
            double head = a[column + k];
            double diagonal = head >= 0.0 ? -norm : norm;

            // v = (x - diagonal * e1) / scale; the reflector I - 2 v v' / (v' v) does not depend on v's length, and
            // the scaled entries keep v' v (and 2 / v' v) away from underflow and overflow.
            v[k] = head / scale - diagonal / scale;
            double vv = v[k] * v[k];
            for (int i = k + 1; i < rows; i++)
            {
                v[i] = a[column + i] / scale;
                vv += v[i] * v[i];
            }

            if (vv == 0.0)
            {
                continue;
            }

            double factor = 2.0 / vv;
            for (int j = k + 1; j < columns; j++)
            {
                int other = j * rows;
                double dot = 0.0;
                for (int i = k; i < rows; i++) dot += v[i] * a[other + i];
                double coefficient = factor * dot;
                for (int i = k; i < rows; i++) a[other + i] -= coefficient * v[i];
            }

            // The target is not column-scaled like the design, so it is reflected relative to its largest entry.
            double rhsScale = 0.0;
            for (int i = k; i < rows; i++) rhsScale = Math.Max(rhsScale, Math.Abs(b[i]));
            if (rhsScale > 0.0 && !double.IsInfinity(rhsScale))
            {
                double rhsDot = 0.0;
                for (int i = k; i < rows; i++) rhsDot += v[i] * (b[i] / rhsScale);
                double rhsCoefficient = factor * rhsDot;
                for (int i = k; i < rows; i++) b[i] = (b[i] / rhsScale - rhsCoefficient * v[i]) * rhsScale;
            }

            a[column + k] = diagonal;
        }

        var r = new double[columns * columns];
        for (int i = 0; i < columns; i++)
        {
            for (int j = i; j < columns; j++) r[i * columns + j] = a[j * rows + i];
        }

        var projected = new double[columns];
        Array.Copy(b, projected, columns);
        return (r, projected);
    }

    /// <summary>
    /// Wraps integer positions as a rank-1 <see cref="Tensor{T}"/> of <see cref="int"/> for the
    /// engine's index operations.
    /// </summary>
    public static Tensor<int> IndexTensor(IReadOnlyList<int> indices)
    {
        var data = new int[indices.Count];
        if (indices is int[] array)
        {
            Array.Copy(array, data, data.Length);
        }
        else if (indices is List<int> list)
        {
            list.CopyTo(data);
        }
        else
        {
            data = indices.ToArray();
        }

        return new Tensor<int>(data, new[] { data.Length });
    }

    /// <summary>
    /// A length-<paramref name="length"/> vector of zeros with <c>values[k]</c> written at
    /// position <c>indices[k]</c> (later duplicates win).
    /// </summary>
    public static Vector<T> ScatterToLength<T>(int length, IReadOnlyList<int> indices, Vector<T> values)
    {
        var engine = AiDotNetEngine.Current;
        var zeros = engine.FillZero<T>(length);
        if (indices.Count == 0)
        {
            return zeros;
        }

        return engine.TensorIndexCopy(zeros.AsTensor(), 0, IndexTensor(indices), values.AsTensor()).ToVector();
    }

    /// <summary>
    /// The elements of <paramref name="values"/> at <paramref name="indices"/>, in that order.
    /// </summary>
    public static Vector<T> Gather<T>(Vector<T> values, IReadOnlyList<int> indices)
    {
        if (indices.Count == 0)
        {
            return new Vector<T>(0);
        }

        return AiDotNetEngine.Current.TensorIndexSelect(values.AsTensor(), IndexTensor(indices), 0).ToVector();
    }

    /// <summary>
    /// The rows of <paramref name="matrix"/> at <paramref name="indices"/>, in that order.
    /// </summary>
    public static Matrix<T> GatherRows<T>(Matrix<T> matrix, IReadOnlyList<int> indices)
    {
        if (indices.Count == 0)
        {
            return new Matrix<T>(0, matrix.Columns);
        }

        return AiDotNetEngine.Current
            .TensorIndexSelect(Tensor<T>.FromMatrix(matrix), IndexTensor(indices), 0).ToMatrix();
    }

    /// <summary>
    /// <paramref name="matrix"/> + diag(<paramref name="diagonal"/>) for a square matrix.
    /// </summary>
    public static Matrix<T> AddDiagonal<T>(Matrix<T> matrix, Vector<T> diagonal)
    {
        return AiDotNetEngine.Current.MatrixAdd(matrix, Matrix<T>.CreateDiagonal(diagonal));
    }

    /// <summary>
    /// <paramref name="matrix"/> + <paramref name="value"/> * I for a square matrix.
    /// </summary>
    public static Matrix<T> AddDiagonal<T>(Matrix<T> matrix, T value)
    {
        return AddDiagonal(matrix, AiDotNetEngine.Current.Fill(matrix.Rows, value));
    }

    /// <summary>
    /// Scale-adaptive ridge jitter: adds max(|d_i| * <paramref name="relative"/>, <paramref name="floor"/>)
    /// to each diagonal entry d_i of a square matrix.
    /// </summary>
    public static Matrix<T> AddRelativeDiagonalJitter<T>(Matrix<T> matrix, T relative, T floor)
    {
        var engine = AiDotNetEngine.Current;
        var diagonal = matrix.Diagonal();
        var jitter = engine.Max(
            engine.Multiply(engine.Abs(diagonal), relative),
            engine.Fill(diagonal.Length, floor));
        return AddDiagonal(matrix, jitter);
    }

    /// <summary>
    /// intercept + X[:, :k] * coefficients[:k] with k = min(columns, coefficient count).
    /// </summary>
    public static Vector<T> LinearPredict<T>(Matrix<T> x, Vector<T> coefficients, T intercept)
    {
        var engine = AiDotNetEngine.Current;
        int k = Math.Min(x.Columns, coefficients.Length);
        var xUsed = k == x.Columns ? x : x.GetSubMatrix(0, 0, x.Rows, k);
        var cUsed = k == coefficients.Length ? coefficients : coefficients.GetSubVector(0, k);
        var linear = k == 0 ? engine.FillZero<T>(x.Rows) : engine.MatrixVectorMultiply(xUsed, cUsed);
        return engine.Add(engine.Fill(x.Rows, intercept), linear);
    }

    /// <summary>
    /// intercept + x[:k] . coefficients[:k] with k = min(lengths).
    /// </summary>
    public static T LinearPredictSingle<T>(Vector<T> x, Vector<T> coefficients, T intercept)
    {
        var numOps = MathHelper.GetNumericOperations<T>();
        int k = Math.Min(x.Length, coefficients.Length);
        if (k == 0)
        {
            return intercept;
        }

        var xUsed = k == x.Length ? x : x.GetSubVector(0, k);
        var cUsed = k == coefficients.Length ? coefficients : coefficients.GetSubVector(0, k);
        return numOps.Add(intercept, AiDotNetEngine.Current.DotProduct(xUsed, cUsed));
    }

    /// <summary>
    /// True when every element of <paramref name="values"/> is finite (no NaN, no infinity).
    /// </summary>
    public static bool AllFinite<T>(Vector<T> values)
    {
        if (values.Length == 0)
        {
            return true;
        }

        var engine = AiDotNetEngine.Current;
        var tensor = values.AsTensor();
        var notFinite = engine.TensorWhere(
            engine.TensorIsFinite(tensor), engine.TensorZerosLike(tensor), engine.TensorOnesLike(tensor));
        return engine.TensorCountNonzero(notFinite) == 0;
    }

    /// <summary>
    /// Element-wise max(<paramref name="values"/>, <paramref name="floor"/>).
    /// </summary>
    public static Vector<T> ClampMin<T>(Vector<T> values, T floor)
    {
        return AiDotNetEngine.Current.TensorMax(values.AsTensor(), floor).ToVector();
    }

    /// <summary>
    /// <paramref name="values"/> + <paramref name="scalar"/> element-wise.
    /// </summary>
    public static Vector<T> AddScalar<T>(Vector<T> values, T scalar)
    {
        return AiDotNetEngine.Current.TensorAddScalar(values.AsTensor(), scalar).ToVector();
    }

    /// <summary>
    /// <paramref name="values"/> with <paramref name="last"/> appended.
    /// </summary>
    public static Vector<T> Append<T>(Vector<T> values, T last)
    {
        return Vector<T>.Concatenate(values, new Vector<T>(new[] { last }));
    }

    /// <summary>
    /// Euclidean distances ||left[i] - right[j]|| as a [left.Rows, right.Rows] matrix: the square
    /// root of the per-feature squared differences summed, the same formula as
    /// <c>VectorHelper.EuclideanDistance</c> (no ||a||^2 + ||b||^2 - 2ab expansion, which loses
    /// precision). Left rows are processed in blocks so the difference tensor stays bounded.
    /// </summary>
    public static Matrix<T> PairwiseDistances<T>(Matrix<T> left, Matrix<T> right)
    {
        return AiDotNetEngine.Current.TensorSqrt(
            Tensor<T>.FromMatrix(RegressionEngineOps.PairwiseDistanceSums(left, right, absolute: false))).ToMatrix();
    }

    /// <summary>
    /// A one-row matrix holding <paramref name="row"/>.
    /// </summary>
    public static Matrix<T> AsRowMatrix<T>(Vector<T> row)
    {
        return new Tensor<T>(new[] { 1, row.Length }, row.Clone()).ToMatrix();
    }

    /// <summary>
    /// Sum over columns of the population variance of each column, computed two-pass
    /// (mean first, then squared deviations from it).
    /// </summary>
    public static T TotalColumnVariance<T>(Matrix<T> x)
    {
        var engine = AiDotNetEngine.Current;
        var numOps = MathHelper.GetNumericOperations<T>();
        if (x.Columns == 0)
        {
            return numOps.Zero;
        }

        var xt = Tensor<T>.FromMatrix(x);
        var means = engine.ReduceMean(xt, new[] { 0 }, keepDims: true);
        var centered = engine.TensorSubtract(xt, engine.TensorBroadcastTo(means, new[] { x.Rows, x.Columns }));
        var variances = engine.TensorDivideScalar(
            engine.ReduceSum(engine.TensorSquare(centered), new[] { 0 }, keepDims: false),
            numOps.FromDouble(x.Rows));
        return engine.TensorSum(variances);
    }

    /// <summary>
    /// Largest absolute value, or zero for an empty vector.
    /// </summary>
    public static T MaxAbs<T>(Vector<T> values)
    {
        var numOps = MathHelper.GetNumericOperations<T>();
        if (values.Length == 0)
        {
            return numOps.Zero;
        }

        return AiDotNetEngine.Current.TensorMaxValue(AiDotNetEngine.Current.TensorAbs(values.AsTensor()));
    }

    /// <summary>
    /// Sum of squares of <paramref name="values"/>, or zero for an empty vector.
    /// </summary>
    public static T SumOfSquares<T>(Vector<T> values)
    {
        var numOps = MathHelper.GetNumericOperations<T>();
        if (values.Length == 0)
        {
            return numOps.Zero;
        }

        return AiDotNetEngine.Current.DotProduct(values, values);
    }

    /// <summary>
    /// The kernel matrix K[i, j] = k(left[i], right[j]) for the non-linear regression kernels, with the
    /// same formulas as <c>NonLinearRegressionBase.KernelFunction</c>.
    /// </summary>
    public static Matrix<T> KernelMatrix<T>(Matrix<T> left, Matrix<T> right, NonLinearRegressionOptions options)
    {
        if (left.Rows > 0 && right.Rows > 0 && left.Columns != right.Columns)
        {
            throw new ArgumentException(
                $"Vectors must have the same length. Got {right.Columns} and {left.Columns}.", nameof(right));
        }

        return InRowBlocks(left, right, rows => KernelMatrixOf(rows, right, options));
    }

    /// <summary>Entries of a pairwise matrix that are worked out at once.</summary>
    private const long PairwiseEntriesPerBlock = 1L << 22;

    /// <summary>
    /// A matrix with a row per row of <paramref name="left"/> and a column per row of <paramref name="right"/>. A large
    /// one is worked out a block of rows at a time, so the intermediate results of <paramref name="compute"/>, each as
    /// large as what it returns, do not multiply the memory the matrix itself takes.
    /// </summary>
    internal static Matrix<T> InRowBlocks<T>(Matrix<T> left, Matrix<T> right, Func<Matrix<T>, Matrix<T>> compute)
    {
        if ((long)left.Rows * right.Rows <= PairwiseEntriesPerBlock) return compute(left);

        var result = new Matrix<T>(left.Rows, right.Rows);
        int blockRows = (int)Math.Max(1L, PairwiseEntriesPerBlock / right.Rows);
        for (int start = 0; start < left.Rows; start += blockRows)
        {
            BuildCancellation.ThrowIfRequested();
            int count = Math.Min(blockRows, left.Rows - start);
            compute(left.GetSubMatrix(start, 0, count, left.Columns)).AsSpan()
                .CopyTo(result.AsWritableSpan().Slice(start * right.Rows, count * right.Rows));
        }

        return result;
    }

    private static Matrix<T> KernelMatrixOf<T>(Matrix<T> left, Matrix<T> right, NonLinearRegressionOptions options)
    {
        if (left.Rows == 0 || right.Rows == 0)
        {
            return new Matrix<T>(left.Rows, right.Rows);
        }

        // Direct CPU fast path for RBF and Laplacian kernels: computes distances and exp(-gamma * d)
        // in a single pass into one output matrix instead of 5 intermediate Tensor/Matrix allocations.
        if (AiDotNetEngine.Current.GetType() == typeof(CpuEngine)
            && !GraphMode.IsActive
            && GradientTape<T>.Current is null
            && (options.KernelType == KernelType.RBF || options.KernelType == KernelType.Laplacian)
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            return ComputeDistanceKernelDirect(left, right, options.Gamma, absolute: options.KernelType == KernelType.Laplacian);
        }

        // Distance kernels go through the shared pairwise reduction, which blocks both row axes.
        var engine = AiDotNetEngine.Current;
        var numOps = MathHelper.GetNumericOperations<T>();
        T gamma = numOps.FromDouble(options.Gamma);
        T negativeGamma = numOps.FromDouble(-options.Gamma);
        T coef0 = numOps.FromDouble(options.Coef0);
        Tensor<T> gram;
        switch (options.KernelType)
        {
            case KernelType.Linear:
                gram = RegressionEngineOps.CrossDotProducts(left, right);
                break;

            case KernelType.RBF:
                gram = engine.TensorExp(engine.TensorMultiplyScalar(
                    Tensor<T>.FromMatrix(RegressionEngineOps.PairwiseDistanceSums(left, right, absolute: false)),
                    negativeGamma));
                break;

            case KernelType.Polynomial:
                gram = engine.TensorPower(
                    engine.TensorAddScalar(engine.TensorMultiplyScalar(RegressionEngineOps.CrossDotProducts(left, right), gamma), coef0),
                    numOps.FromDouble(options.PolynomialDegree));
                break;

            case KernelType.Sigmoid:
                gram = engine.TensorTanh(
                    engine.TensorAddScalar(engine.TensorMultiplyScalar(RegressionEngineOps.CrossDotProducts(left, right), gamma), coef0));
                break;

            case KernelType.Laplacian:
                gram = engine.TensorExp(engine.TensorMultiplyScalar(
                    Tensor<T>.FromMatrix(RegressionEngineOps.PairwiseDistanceSums(left, right, absolute: true)),
                    negativeGamma));
                break;

            default:
                throw new ArgumentOutOfRangeException(nameof(options.KernelType), options.KernelType, "Unsupported kernel type");
        }

        return gram.ToMatrix();
    }

    private static Matrix<T> ComputeDistanceKernelDirect<T>(Matrix<T> left, Matrix<T> right, double gamma, bool absolute)
    {
        int m = left.Rows;
        int n = right.Rows;
        int d = left.Columns;
        var outMat = new Matrix<T>(m, n);
        double negGamma = -gamma;

        if (typeof(T) == typeof(double))
        {
            ref double pl = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(left.AsSpan()));
            ref double pr = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(right.AsSpan()));
            ref double pd = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(outMat.AsWritableSpan()));
            int vecWidth = System.Numerics.Vector.IsHardwareAccelerated ? System.Numerics.Vector<double>.Count : 0;

            for (int i = 0; i < m; i++)
            {
                BuildCancellation.ThrowIfRequested();
                int lOff = i * d;
                int dOff = i * n;
                for (int j = 0; j < n; j++)
                {
                    int rOff = j * d;
                    double sum = 0.0;
                    int f = 0;
                    if (absolute)
                    {
                        for (; f < d; f++)
                            sum += Math.Abs(Unsafe.Add(ref pl, lOff + f) - Unsafe.Add(ref pr, rOff + f));
                    }
                    else
                    {
                        if (vecWidth > 0 && d >= vecWidth)
                        {
                            var acc = System.Numerics.Vector<double>.Zero;
                            for (; f <= d - vecWidth; f += vecWidth)
                            {
                                var vl = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(
                                    ref Unsafe.As<double, byte>(ref Unsafe.Add(ref pl, lOff + f)));
                                var vr = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(
                                    ref Unsafe.As<double, byte>(ref Unsafe.Add(ref pr, rOff + f)));
                                var diff = vl - vr;
                                acc += diff * diff;
                            }
                            sum = System.Numerics.Vector.Dot(acc, System.Numerics.Vector<double>.One);
                        }
                        for (; f < d; f++)
                        {
                            double diff = Unsafe.Add(ref pl, lOff + f) - Unsafe.Add(ref pr, rOff + f);
                            sum += diff * diff;
                        }
                    }
                    Unsafe.Add(ref pd, dOff + j) = Math.Exp(negGamma * sum);
                }
            }
        }
        else
        {
            float negGammaF = (float)negGamma;
            ref float pl = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(left.AsSpan()));
            ref float pr = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(right.AsSpan()));
            ref float pd = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(outMat.AsWritableSpan()));
            int vecWidth = System.Numerics.Vector.IsHardwareAccelerated ? System.Numerics.Vector<float>.Count : 0;

            for (int i = 0; i < m; i++)
            {
                BuildCancellation.ThrowIfRequested();
                int lOff = i * d;
                int dOff = i * n;
                for (int j = 0; j < n; j++)
                {
                    int rOff = j * d;
                    float sum = 0.0f;
                    int f = 0;
                    if (absolute)
                    {
                        for (; f < d; f++)
                            sum += Math.Abs(Unsafe.Add(ref pl, lOff + f) - Unsafe.Add(ref pr, rOff + f));
                    }
                    else
                    {
                        if (vecWidth > 0 && d >= vecWidth)
                        {
                            var acc = System.Numerics.Vector<float>.Zero;
                            for (; f <= d - vecWidth; f += vecWidth)
                            {
                                var vl = Unsafe.ReadUnaligned<System.Numerics.Vector<float>>(
                                    ref Unsafe.As<float, byte>(ref Unsafe.Add(ref pl, lOff + f)));
                                var vr = Unsafe.ReadUnaligned<System.Numerics.Vector<float>>(
                                    ref Unsafe.As<float, byte>(ref Unsafe.Add(ref pr, rOff + f)));
                                var diff = vl - vr;
                                acc += diff * diff;
                            }
                            sum = System.Numerics.Vector.Dot(acc, System.Numerics.Vector<float>.One);
                        }
                        for (; f < d; f++)
                        {
                            float diff = Unsafe.Add(ref pl, lOff + f) - Unsafe.Add(ref pr, rOff + f);
                            sum += diff * diff;
                        }
                    }
                    Unsafe.Add(ref pd, dOff + j) = (float)Math.Exp(negGammaF * sum);
                }
            }
        }

        return outMat;
    }

    /// <summary>
    /// A square kernel matrix that is exactly symmetric: the lower triangle (including the diagonal)
    /// mirrored onto the upper one, as a scan that fills K[i, j] for j &lt;= i and copies it to K[j, i].
    /// </summary>
    public static Matrix<T> SymmetricFromLower<T>(Matrix<T> square)
    {
        int n = square.Rows;
        if (n == square.Columns && AiDotNetEngine.Current.GetType() == typeof(CpuEngine)
            && !GraphMode.IsActive && GradientTape<T>.Current is null)
        {
            var result = new Matrix<T>(n, n);
            var src = square.AsSpan();
            var dst = result.AsWritableSpan();
            for (int i = 0; i < n; i++)
            {
                int rowI = i * n;
                dst[rowI + i] = src[rowI + i];
                for (int j = 0; j < i; j++)
                {
                    T val = src[rowI + j];
                    dst[rowI + j] = val;
                    dst[j * n + i] = val;
                }
            }
            return result;
        }

        var engine = AiDotNetEngine.Current;
        var t = Tensor<T>.FromMatrix(square);
        var lower = engine.TensorTril(t, 0);
        var strictlyLower = engine.TensorTril(t, -1);
        return engine.TensorAdd(lower, engine.TensorTranspose(strictlyLower)).ToMatrix();
    }

    /// <summary>
    /// The smallest and largest elements (the vector must not be empty).
    /// </summary>
    public static (T Min, T Max) MinMax<T>(Vector<T> values)
    {
        var engine = AiDotNetEngine.Current;
        var tensor = values.AsTensor();
        return (engine.TensorMinValue(tensor), engine.TensorMaxValue(tensor));
    }

    /// <summary>
    /// Population standard deviation sqrt(mean((v - mean(v))^2)), two-pass.
    /// </summary>
    public static T PopulationStdDev<T>(Vector<T> values)
    {
        var numOps = MathHelper.GetNumericOperations<T>();
        var engine = AiDotNetEngine.Current;
        T mean = engine.Mean(values);
        T sumSq = SumOfSquares(AddScalar(values, numOps.Negate(mean)));
        return numOps.Sqrt(numOps.Divide(sumSq, numOps.FromDouble(values.Length)));
    }

    /// <summary>
    /// Per-feature powers: column j * degree + d holds x[:, j]^(d + 1) for d = 0 .. degree - 1.
    /// </summary>
    public static Matrix<T> PolynomialExpand<T>(Matrix<T> x, int degree)
    {
        int rows = x.Rows;
        int cols = x.Columns * degree;
        if (degree <= 0 || rows == 0 || x.Columns == 0)
        {
            return new Matrix<T>(rows, cols);
        }

        // Powers on a trailing axis: bases x broadcast to [rows, columns, degree] against the
        // exponents 1 .. degree, then the trailing axis is flattened into the column axis.
        var engine = AiDotNetEngine.Current;
        var shape = new[] { rows, x.Columns, degree };
        var bases = engine.TensorBroadcastTo(
            engine.Reshape(Tensor<T>.FromMatrix(x), new[] { rows, x.Columns, 1 }), shape);
        var exponents = engine.TensorBroadcastTo(
            engine.Reshape(engine.TensorArange<T>(1, degree + 1, 1), new[] { 1, 1, degree }), shape);
        return engine.Reshape(engine.TensorPower(bases, exponents), new[] { rows, cols }).ToMatrix();
    }

    /// <summary>
    /// Inverse of a square matrix by Gauss-Jordan elimination with partial pivoting: each column
    /// takes the first row with the largest |value| at or below the diagonal as pivot, a pivot
    /// smaller than <paramref name="pivotFloor"/> in magnitude is replaced by
    /// <paramref name="pivotFloor"/>, and each step eliminates the column from every other row
    /// with one rank-1 update.
    /// </summary>
    public static Matrix<T> GaussJordanInverse<T>(Matrix<T> a, T pivotFloor)
    {
        var engine = AiDotNetEngine.Current;
        int n = a.Rows;
        if (n == 0)
        {
            return new Matrix<T>(0, 0);
        }

        var augmented = engine.TensorConcatenate(
            new[] { Tensor<T>.FromMatrix(a), engine.TensorEye<T>(n) }, 1).ToMatrix();
        return GaussJordanEliminate(augmented, n, pivotFloor).GetSubMatrix(0, n, n, n);
    }

    /// <summary>
    /// Solves a x = b for the leading n x n block of <paramref name="a"/> by Gauss-Jordan
    /// elimination on [a | b], with the same pivoting and pivot floor as
    /// <see cref="GaussJordanInverse{T}(Matrix{T}, T)"/>.
    /// </summary>
    public static Vector<T> GaussJordanSolve<T>(Matrix<T> a, Vector<T> b, int n, T pivotFloor)
    {
        var engine = AiDotNetEngine.Current;
        if (n == 0)
        {
            return new Vector<T>(0);
        }

        var block = a.Rows == n && a.Columns == n ? a : a.GetSubMatrix(0, 0, n, n);
        var rhs = b.Length == n ? b : b.GetSubVector(0, n);
        var augmented = engine.TensorConcatenate(
            new[] { Tensor<T>.FromMatrix(block), new Tensor<T>(new[] { n, 1 }, rhs.Clone()) }, 1).ToMatrix();
        return GaussJordanEliminate(augmented, n, pivotFloor).GetColumn(n);
    }

    /// <summary>
    /// Gauss-Jordan elimination of the leading n columns of an augmented matrix: each column takes
    /// the first row with the largest |value| at or below the diagonal as pivot (a strict-greater
    /// scan), a pivot below <paramref name="pivotFloor"/> in magnitude is replaced by
    /// <paramref name="pivotFloor"/>, the pivot row is scaled and the column is eliminated from
    /// every other row with one rank-1 update.
    /// </summary>
    private static Matrix<T> GaussJordanEliminate<T>(Matrix<T> augmented, int n, T pivotFloor)
    {
        for (int col = 0; col < n; col++)
        {
            augmented = RegressionEngineOps.GaussJordanStep(augmented, col, n, pivotFloor);
        }

        return augmented;
    }

    /// <summary>
    /// The m x m masks whose row j is all ones except a zero at position j.
    /// </summary>
    public static Matrix<T> LeaveOneOutMasks<T>(int m)
    {
        var engine = AiDotNetEngine.Current;
        var numOps = MathHelper.GetNumericOperations<T>();
        if (m == 0)
        {
            return new Matrix<T>(0, 0);
        }

        return engine.ScalarMinusTensor(numOps.One, engine.TensorEye<T>(m)).ToMatrix();
    }

    /// <summary>
    /// Column-wise standardization statistics: population mean and standard deviation per column
    /// (two-pass), with standard deviations below <paramref name="floor"/> replaced by one.
    /// </summary>
    public static (Vector<T> Means, Vector<T> Stds) ColumnStandardization<T>(Matrix<T> x, T floor)
    {
        var engine = AiDotNetEngine.Current;
        var numOps = MathHelper.GetNumericOperations<T>();
        var xt = Tensor<T>.FromMatrix(x);
        var means = engine.ReduceMean(xt, new[] { 0 }, keepDims: true);
        var centered = engine.TensorSubtract(xt, engine.TensorBroadcastTo(means, new[] { x.Rows, x.Columns }));
        var stds = engine.TensorSqrt(engine.TensorDivideScalar(
            engine.ReduceSum(engine.TensorSquare(centered), new[] { 0 }, keepDims: false),
            numOps.FromDouble(x.Rows)));
        var tiny = engine.TensorLessThan(stds, floor);
        stds = engine.TensorWhere(tiny, engine.TensorOnesLike(stds), stds);
        return (engine.Reshape(means, new[] { x.Columns }).ToVector(), stds.ToVector());
    }

    /// <summary>
    /// (x - means) / stds per column.
    /// </summary>
    public static Matrix<T> Standardize<T>(Matrix<T> x, Vector<T> means, Vector<T> stds)
    {
        var engine = AiDotNetEngine.Current;
        var shape = new[] { x.Rows, x.Columns };
        var m = engine.TensorBroadcastTo(new Tensor<T>(new[] { 1, means.Length }, means), shape);
        var s = engine.TensorBroadcastTo(new Tensor<T>(new[] { 1, stds.Length }, stds), shape);
        return engine.TensorDivide(engine.TensorSubtract(Tensor<T>.FromMatrix(x), m), s).ToMatrix();
    }

    /// <summary>
    /// Index of the first non-zero element of <paramref name="mask"/>, or -1 when there is none.
    /// </summary>
    public static int FirstNonzero<T>(Tensor<T> mask)
    {
        if (mask.Length == 0)
        {
            return -1;
        }

        var numOps = MathHelper.GetNumericOperations<T>();
        var flat = mask.Rank == 1 ? mask : mask.Reshape(new[] { mask.Length });
        var notZero = AiDotNetEngine.Current.TensorNotEqualMask(flat, numOps);
        int first = AiDotNetEngine.Current.TensorArgMax(notZero, 0)[0];
        return numOps.Equals(notZero[first], numOps.Zero) ? -1 : first;
    }

    private static Tensor<T> TensorNotEqualMask<T>(this IEngine engine, Tensor<T> tensor, INumericOperations<T> numOps)
    {
        // 1 where tensor != 0 (NaN counts as non-zero, like !Equals(x, 0)), else 0.
        return engine.ScalarMinusTensor(numOps.One, engine.TensorEquals(tensor, numOps.Zero));
    }
}
