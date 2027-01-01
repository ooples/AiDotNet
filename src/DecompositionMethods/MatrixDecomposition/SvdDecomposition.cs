using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using AiDotNet.Attributes;
using AiDotNet.Enums;

namespace AiDotNet.DecompositionMethods.MatrixDecomposition;

/// <summary>
/// Implements Singular Value Decomposition (SVD) for matrices.
/// </summary>
/// <typeparam name="T">The numeric type used in the matrix.</typeparam>
/// <remarks>
/// <para>
/// Singular Value Decomposition (SVD) factors a matrix A into the product A = U * S * V^T, where U and V
/// are orthogonal matrices and S is a diagonal matrix containing singular values. SVD is one of the most
/// important matrix decompositions with applications across many fields of science and engineering.
/// </para>
/// <para>
/// <b>For Beginners:</b> SVD is a way to break down a matrix into three simpler matrices (U, S, and V^T).
/// Think of it like factoring a number, but for matrices. This decomposition is useful for data
/// compression, noise reduction, and solving systems of equations.
/// </para>
/// <para>
/// Real-world applications:
/// - Data compression and dimensionality reduction (PCA)
/// - Image compression and denoising
/// - Recommender systems (collaborative filtering)
/// </para>
/// </remarks>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.Statistical)]
[ModelTask(ModelTask.DimensionalityReduction)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Matrix<>), typeof(Matrix<>))]
[ResearchPaper("Matrix Computations", "https://doi.org/10.56021/9781421407944")]
public class SvdDecomposition<T> : MatrixDecompositionBase<T>
{
    /// <summary>
    /// Gets the left singular vectors matrix.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> The U matrix represents the output space of the transformation.
    /// It contains information about patterns in the rows of your original data.
    /// </para>
    /// </remarks>
    public Matrix<T> U { get; private set; } = new Matrix<T>(0, 0);

    /// <summary>
    /// Gets the singular values vector.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> The S vector contains the "strength" of each pattern found in the data.
    /// Larger values indicate more important patterns. These values are always positive
    /// and are typically arranged in descending order.
    /// </para>
    /// </remarks>
    public Vector<T> S { get; private set; } = new Vector<T>(0);

    /// <summary>
    /// Gets the transposed right singular vectors matrix.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> The V^T matrix represents the input space of the transformation.
    /// It contains information about patterns in the columns of your original data.
    /// </para>
    /// </remarks>
    public Matrix<T> Vt { get; private set; } = new Matrix<T>(0, 0);

    // scikit-learn's randomized_svd draws ten columns more than the number of values it returns.
    private const int RandomizedOversamples = 10;

    // The gap between 1 and the next value of T. Other types are computed in double.
    private static readonly double MachineEpsilon =
        typeof(T) == typeof(float) ? 1.1920928955078125e-07
        : typeof(T) == typeof(Half) ? 9.765625e-04
        : 2.220446049250313e-16;

    private readonly SvdAlgorithmType _algorithm = SvdAlgorithmType.GolubReinsch;
    private readonly double? _relativeTolerance;

    /// <summary>
    /// Gets the relative cutoff below which a singular value is treated as zero.
    /// </summary>
    /// <remarks>
    /// <para>
    /// A singular value counts as zero when it is at or below <c>RelativeTolerance * S[0]</c>,
    /// the largest singular value. The default is <c>max(rows, columns)</c> times the machine epsilon
    /// of <typeparamref name="T"/>, the convention LAPACK's <c>gelsd</c> and SciPy's <c>lstsq</c> use for <c>rcond</c>.
    /// </para>
    /// <para>
    /// <b>For Beginners:</b> A rank-deficient matrix - one whose columns repeat information - has
    /// singular values that are mathematically zero. Computed in floating point they come out as
    /// something like 1e-32 instead, and dividing by that produces an answer around 1e+32. This
    /// cutoff is what stops that: anything small enough to be rounding noise is treated as the
    /// zero it was meant to be, which yields the minimum-norm solution instead of a meaningless
    /// enormous one.
    /// </para>
    /// </remarks>
    public double RelativeTolerance { get; private set; }

    /// <summary>
    /// Gets the number of singular values above <see cref="RelativeTolerance"/>: the numerical
    /// rank of the decomposed matrix.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> How many genuinely independent directions the matrix contains. A rank
    /// below the column count means some columns are combinations of others, so a least-squares
    /// fit has infinitely many equally good answers rather than one.
    /// </para>
    /// </remarks>
    public int Rank { get; private set; }

    /// <summary>
    /// Initializes a new instance of the SVD decomposition for the specified matrix.
    /// </summary>
    /// <param name="matrix">The matrix to decompose.</param>
    /// <param name="svdAlgorithm">The algorithm to use for SVD computation.</param>
    /// <param name="relativeTolerance">
    /// The cutoff below which a singular value counts as zero, as a multiple of the largest
    /// singular value. When null, <c>max(rows, columns)</c> times the machine epsilon of
    /// <typeparamref name="T"/> is used (2.2e-16 for double, 1.2e-7 for float), which is the NumPy
    /// and SciPy default. Pass 0 to invert every non-zero singular value; that reproduces
    /// an exact-arithmetic pseudoinverse and is almost never what a floating-point computation
    /// wants.
    /// </param>
    /// <exception cref="ArgumentOutOfRangeException">
    /// Thrown when <paramref name="relativeTolerance"/> is negative.
    /// </exception>
    public SvdDecomposition(
        Matrix<T> matrix,
        SvdAlgorithmType svdAlgorithm = SvdAlgorithmType.GolubReinsch,
        double? relativeTolerance = null)
        : base(matrix)
    {
        if (relativeTolerance.HasValue && relativeTolerance.Value < 0.0)
        {
            throw new ArgumentOutOfRangeException(
                nameof(relativeTolerance),
                relativeTolerance,
                "The relative tolerance must be zero or positive.");
        }

        _algorithm = svdAlgorithm;
        _relativeTolerance = relativeTolerance;

        Decompose();
    }

    /// <summary>
    /// Performs the SVD decomposition.
    /// </summary>
    protected override void Decompose()
    {
        (U, S, Vt) = ComputeDecomposition(A, _algorithm);

        // The LAPACK and SciPy default: relative to the largest singular value, and scaled by the
        // size of the matrix because each dimension contributes rounding to the smallest one.
        RelativeTolerance = _relativeTolerance
            ?? Math.Max(A.Rows, A.Columns) * MachineEpsilon;

        if (typeof(T) == typeof(double))
        {
            var sRef = S;
            var sSpan = Unsafe.As<Vector<T>, Vector<double>>(ref sRef).AsSpan();
            if (sSpan.Length == 0)
            {
                Rank = 0;
            }
            else
            {
                double largest = sSpan[0];
                for (int i = 1; i < sSpan.Length; i++)
                {
                    if (sSpan[i] > largest) largest = sSpan[i];
                }
                double cutoffD = RelativeTolerance * largest;
                int rank = 0;
                for (int i = 0; i < sSpan.Length; i++)
                {
                    if (sSpan[i] > cutoffD) rank++;
                }
                Rank = rank;
            }
            return;
        }

        var cutoff = SingularValueCutoff();

        Rank = S.Length == 0
            ? 0
            : Engine.TensorCountNonzero(Engine.TensorGreaterThan(Tensor<T>.FromVector(S), cutoff));
    }

    /// <summary>
    /// The absolute value at or below which a singular value counts as zero.
    /// </summary>
    private T SingularValueCutoff()
    {
        if (S.Length == 0) return NumOps.Zero;

        T largest = Engine.TensorMaxValue(Tensor<T>.FromVector(S));
        return NumOps.Multiply(NumOps.FromDouble(RelativeTolerance), largest);
    }

    /// <summary>
    /// Selects and applies the appropriate SVD algorithm based on the specified type.
    /// </summary>
    /// <param name="matrix">The matrix to decompose.</param>
    /// <param name="algorithm">The SVD algorithm to use.</param>
    /// <returns>A tuple containing the U, S, and V^T components of the decomposition.</returns>
    private (Matrix<T> U, Vector<T> S, Matrix<T> VT) ComputeDecomposition(Matrix<T> matrix, SvdAlgorithmType algorithm)
    {
        return algorithm switch
        {
            SvdAlgorithmType.GolubReinsch
                or SvdAlgorithmType.PowerIteration
                or SvdAlgorithmType.TruncatedSVD
                or SvdAlgorithmType.DividedAndConquer => ComputeSvdGolubReinsch(matrix),
            // One-sided Jacobi rotations (LAPACK's gesvj).
            SvdAlgorithmType.Jacobi => ComputeEngineSvd(matrix, fullMatrices: true),
            SvdAlgorithmType.Randomized => ComputeSvdRandomized(matrix),
            _ => throw new ArgumentException("Unsupported SVD algorithm", nameof(algorithm)),
        };
    }

    /// <summary>
    /// Solves a linear system Ax = b using the SVD decomposition.
    /// </summary>
    /// <param name="b">The right-hand side vector of the equation.</param>
    /// <returns>The solution vector x.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This method finds the values of x that best satisfy the equation Ax = b.
    /// SVD is particularly useful for solving systems that might not have an exact solution
    /// or when A is not a square matrix. It provides the best approximate solution in these cases.
    /// </para>
    /// </remarks>
    public override Vector<T> Solve(Vector<T> b)
    {
        Guard.NotNull(b);
        if (b.Length != A.Rows)
        {
            throw new ArgumentException(
                $"The right-hand side has {b.Length} values, but the matrix has {A.Rows} rows.", nameof(b));
        }

        int l = S.Length;
        int n = Vt.Columns;
        if (l == 0)
        {
            return new Vector<T>(n);
        }

        if (typeof(T) == typeof(double))
        {
            return SolveDouble(b, l, n);
        }

        // Pseudoinverse solve x = V_l diag(1/s) U_l^T b over the singular values above the cutoff
        // (the rest contribute nothing): the minimum-norm least-squares solution.
        T cutoff = SingularValueCutoff();
        var s = Tensor<T>.FromVector(S);
        var kept = Engine.TensorGreaterThan(s, cutoff);
        var safeS = Engine.TensorWhere(kept, s, Engine.TensorOnesLike(s));
        var weights = Engine.TensorMultiply(kept, Engine.TensorReciprocal(safeS));

        int m = U.Rows;
        var uL = Engine.TensorSlice(Tensor<T>.FromMatrix(U), new[] { 0, 0 }, new[] { m, l });
        var vtL = Engine.TensorSlice(Tensor<T>.FromMatrix(Vt), new[] { 0, 0 }, new[] { l, n });
        var projected = Engine.TensorMatMul(Engine.TensorTranspose(uL), Tensor<T>.FromVector(b, new[] { b.Length, 1 }));
        var scaled = Engine.TensorMultiply(projected, weights.Reshape(new[] { l, 1 }));
        var x = Engine.TensorMatMul(Engine.TensorTranspose(vtL), scaled);
        return x.Reshape(new[] { n }).ToVector();
    }

    private Vector<T> SolveDouble(Vector<T> b, int l, int n)
    {
        var sRef = S;
        var sSpan = Unsafe.As<Vector<T>, Vector<double>>(ref sRef).AsSpan();
        double largest = sSpan[0];
        for (int i = 1; i < l; i++)
        {
            if (sSpan[i] > largest) largest = sSpan[i];
        }
        double cutoff = RelativeTolerance * largest;

        int m = U.Rows;
        int uCols = U.Columns;
        var uRef = U;
        var vtRef = Vt;
        var uSpan = Unsafe.As<Matrix<T>, Matrix<double>>(ref uRef).AsSpan();
        var bSpan = Unsafe.As<Vector<T>, Vector<double>>(ref b).AsSpan();
        var vtSpan = Unsafe.As<Matrix<T>, Matrix<double>>(ref vtRef).AsSpan();

        var projected = new double[l];
        int simdWidth = System.Numerics.Vector<double>.Count;

        // projected = U_l^T * b
        for (int i = 0; i < m; i++)
        {
            double bi = bSpan[i];
            if (bi == 0.0) continue;
            int rowOff = i * uCols;
            int j = 0;
            if (l >= simdWidth)
            {
                var vBi = new System.Numerics.Vector<double>(bi);
                var vpSpan = MemoryMarshal.Cast<double, System.Numerics.Vector<double>>(projected.AsSpan(0, l));
                var vuSpan = MemoryMarshal.Cast<double, System.Numerics.Vector<double>>(uSpan.Slice(rowOff, l));
                for (int v = 0; v < vpSpan.Length; v++)
                {
                    vpSpan[v] += vBi * vuSpan[v];
                }
                j = vpSpan.Length * simdWidth;
            }
            for (; j < l; j++)
            {
                projected[j] += bi * uSpan[rowOff + j];
            }
        }

        // Scale by 1 / s_i for s_i > cutoff
        for (int i = 0; i < l; i++)
        {
            projected[i] = sSpan[i] > cutoff ? projected[i] / sSpan[i] : 0.0;
        }

        // x = Vt_l^T * projected
        var result = new Vector<T>(n);
        var xSpan = Unsafe.As<Vector<T>, Vector<double>>(ref result).AsWritableSpan();
        for (int i = 0; i < l; i++)
        {
            double pi = projected[i];
            if (pi == 0.0) continue;
            int rowOff = i * n;
            int j = 0;
            if (n >= simdWidth)
            {
                var vPi = new System.Numerics.Vector<double>(pi);
                var vxSpan = MemoryMarshal.Cast<double, System.Numerics.Vector<double>>(xSpan.Slice(0, n));
                var vvSpan = MemoryMarshal.Cast<double, System.Numerics.Vector<double>>(vtSpan.Slice(rowOff, n));
                for (int v = 0; v < vxSpan.Length; v++)
                {
                    vxSpan[v] += vPi * vvSpan[v];
                }
                j = vxSpan.Length * simdWidth;
            }
            for (; j < n; j++)
            {
                xSpan[j] += pi * vtSpan[rowOff + j];
            }
        }

        return result;
    }

    /// <summary>
    /// Computes the SVD with Householder bidiagonalization and implicitly shifted QR sweeps.
    /// </summary>
    /// <param name="matrix">The matrix to decompose.</param>
    /// <returns>A tuple containing the U, S, and V^T components of the decomposition.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> The Golub-Reinsch algorithm is the standard approach for computing SVD.
    /// It works by first converting the matrix to a simpler form (bidiagonal) and then
    /// iteratively refining it until we get the diagonal form we need.
    /// </para>
    /// <para>
    /// The arithmetic is done in double precision for every element type and rounded once at the end.
    /// </para>
    /// </remarks>
    private (Matrix<T> U, Vector<T> S, Matrix<T> VT) ComputeSvdGolubReinsch(Matrix<T> matrix, bool full = true)
    {
        RefuseIntegralElements();

        int m = matrix.Rows;
        int n = matrix.Columns;
        if (m == 0 || n == 0)
        {
            return (Matrix<T>.CreateIdentity(m), new Vector<T>(0), Matrix<T>.CreateIdentity(n));
        }

        if (typeof(T) == typeof(double))
        {
            var aSpan = Unsafe.As<Matrix<T>, Matrix<double>>(ref matrix).AsSpan();
            var colMajor = new double[m * n];
            for (int i = 0; i < m; i++)
            {
                int rowOff = i * n;
                for (int j = 0; j < n; j++)
                {
                    colMajor[j * m + i] = aSpan[rowOff + j];
                }
            }

            var (uArr, sArr, vArr) = DenseSvd.Compute(colMajor, m, n, full);
            int uCols = full ? m : sArr.Length;
            int vtRows = full ? n : sArr.Length;

            var uMat = new Matrix<T>(m, uCols);
            var uOut = Unsafe.As<Matrix<T>, Matrix<double>>(ref uMat).AsWritableSpan();
            for (int j = 0; j < uCols; j++)
            {
                int srcOff = j * m;
                for (int i = 0; i < m; i++)
                {
                    uOut[i * uCols + j] = uArr[srcOff + i];
                }
            }

            var sVec = new Vector<T>(sArr.Length);
            sArr.AsSpan().CopyTo(Unsafe.As<Vector<T>, Vector<double>>(ref sVec).AsWritableSpan());

            // V stored by column is V^T stored by row.
            var vtMat = new Matrix<T>(vtRows, n);
            vArr.AsSpan(0, vtRows * n).CopyTo(Unsafe.As<Matrix<T>, Matrix<double>>(ref vtMat).AsWritableSpan());

            return (uMat, sVec, vtMat);
        }

        var (u, s, v) = DenseSvd.Compute(ToColumnMajor(Tensor<T>.FromMatrix(matrix)), m, n, full);

        // V stored by column is V^T stored by row.
        return (
            FromColumnMajor(u, m, full ? m : s.Length).Cast<T>().ToMatrix(),
            new Tensor<double>(s, new[] { s.Length }).Cast<T>().ToVector(),
            new Tensor<double>(v, new[] { full ? n : s.Length, n }).Cast<T>().ToMatrix());
    }

    /// <summary>Copies a matrix into a double array that holds it column by column.</summary>
    private double[] ToColumnMajor<TValue>(Tensor<TValue> matrix)
    {
        // A tensor is stored by row, so the rows of the transpose are the columns of the matrix.
        var transposed = Engine.TensorTranspose(matrix).Cast<double>();
        var columns = new double[transposed.Length];
        transposed.AsSpan().CopyTo(columns);
        return columns;
    }

    /// <summary>The rows x columns matrix that <paramref name="values"/> holds column by column.</summary>
    private Tensor<double> FromColumnMajor(double[] values, int rows, int columns)
        => Engine.TensorTranspose(new Tensor<double>(values, new[] { columns, rows }));

    /// <summary>
    /// Refuses element types without fractions: the factors of an integer matrix are fractional.
    /// </summary>
    private void RefuseIntegralElements()
    {
        if (NumOps.Equals(NumOps.FromDouble(0.5), NumOps.Zero))
        {
            throw new NotSupportedException(
                $"The singular value decomposition of a {typeof(T).Name} matrix has fractional factors, which "
                + $"{typeof(T).Name} cannot hold; use a floating-point or decimal element type.");
        }
    }

    /// <summary>
    /// Computes the SVD with one engine call (<c>Linalg.Svd</c>).
    /// </summary>
    /// <param name="matrix">The m x n matrix to decompose.</param>
    /// <param name="fullMatrices">
    /// True for U m x m and V^T n x n; false for the thin U m x k and V^T k x n (k = min(m, n)).
    /// </param>
    /// <returns>U, the non-negative singular values in descending order, and V^T.</returns>
    /// <remarks>
    /// Left singular vectors that the engine leaves as zero columns (for zero singular values, or
    /// the extra m - n columns of a full U) are completed to an orthonormal basis of the
    /// orthogonal complement with a complete engine QR, so U is always orthogonal.
    /// </remarks>
    private (Matrix<T> U, Vector<T> S, Matrix<T> VT) ComputeEngineSvd(Matrix<T> matrix, bool fullMatrices)
    {
        int m = matrix.Rows;
        int n = matrix.Columns;
        int l = Math.Min(m, n);
        if (l == 0)
        {
            return fullMatrices
                ? (Matrix<T>.CreateIdentity(m), new Vector<T>(0), Matrix<T>.CreateIdentity(n))
                : (new Matrix<T>(m, 0), new Vector<T>(0), new Matrix<T>(0, n));
        }

        var (u, s, vh) = LinalgDispatch<T>.Svd(Tensor<T>.FromMatrix(matrix), fullMatrices);

        int uColumns = u.Shape[1];
        int filled = Engine.TensorCountNonzero(Engine.TensorNorm(u, 0));
        if (filled < uColumns)
        {
            Tensor<T> complement;
            if (filled == 0)
            {
                complement = Engine.TensorSlice(Engine.TensorEye<T>(m), new[] { 0, 0 }, new[] { m, uColumns });
            }
            else
            {
                var basis = Engine.TensorSlice(u, new[] { 0, 0 }, new[] { m, filled });
                var (q, _) = LinalgDispatch<T>.QR(basis, "complete");
                complement = Engine.TensorSlice(q, new[] { 0, filled }, new[] { m, uColumns - filled });
            }

            u = filled == 0 ? complement : Engine.TensorSetSlice(u, complement, new[] { 0, filled });
        }

        return (u.ToMatrix(), s.ToVector(), vh.ToMatrix());
    }

    /// <summary>
    /// Computes the SVD from a random projection of the matrix.
    /// </summary>
    /// <param name="matrix">The matrix to decompose.</param>
    /// <returns>The thin U, the singular values, and the thin V^T.</returns>
    /// <remarks>
    /// <para>
    /// Halko, Martinsson and Tropp (2011), as in scikit-learn's randomized_svd: a Gaussian test
    /// matrix with extra columns, power iterations that are orthonormalized at each step, and an
    /// exact SVD of the small projected matrix.
    /// </para>
    /// <para>
    /// <b>For Beginners:</b> Randomized SVD multiplies the matrix by a small random matrix. The result
    /// spans nearly the same directions as the original data, so the decomposition can be done on a much
    /// smaller matrix.
    /// </para>
    /// </remarks>
    private (Matrix<T> U, Vector<T> S, Matrix<T> VT) ComputeSvdRandomized(Matrix<T> matrix)
    {
        RefuseIntegralElements();
        if (matrix.Rows == 0 || matrix.Columns == 0)
        {
            return (new Matrix<T>(matrix.Rows, 0), new Vector<T>(0), new Matrix<T>(0, matrix.Columns));
        }

        int k = Math.Min(matrix.Rows, matrix.Columns);
        double scale = NumOps.ToDouble(Engine.TensorMaxValue(Engine.TensorAbs(Tensor<T>.FromMatrix(matrix))));
        if (double.IsNaN(scale) || double.IsInfinity(scale))
        {
            throw new ArgumentException(
                "The singular value decomposition needs finite values; the matrix holds NaN or infinity.", nameof(matrix));
        }

        if (scale == 0.0)
        {
            return ComputeSvdGolubReinsch(matrix, full: false);
        }

        // The projection works on the tall orientation, so the test matrix has the smaller dimension.
        // Normalize before the matrix products. Each QR also scales individual residuals.
        bool transposed = matrix.Rows < matrix.Columns;
        // Even a subnormal input has a representable reciprocal square root.
        // Split the normalization so neither the multiplier nor the intermediate overflows.
        double inverseRoot = 1.0 / Math.Sqrt(scale);
        var scaled = Engine.TensorMultiplyScalar(Tensor<T>.FromMatrix(matrix).Cast<double>(), inverseRoot);
        var a = Engine.TensorMultiplyScalar(scaled, inverseRoot);
        if (transposed)
        {
            a = Engine.TensorTranspose(a);
        }

        int columns = a.Shape[1];
        int samples = Math.Min(k + RandomizedOversamples, columns);
        var aTransposed = Engine.TensorTranspose(a);

        var random = RandomHelper.CreateSecureRandom();
        var gaussian = new double[columns * samples];
        for (int i = 0; i < gaussian.Length; i++)
        {
            double radius = Math.Sqrt(-2.0 * Math.Log(1.0 - random.NextDouble()));
            gaussian[i] = radius * Math.Cos(2.0 * Math.PI * random.NextDouble());
        }

        var range = new Tensor<double>(gaussian, new[] { columns, samples });

        Tensor<double> RangeBasis(Tensor<double> sketch)
        {
            var values = ToColumnMajor(sketch);
            DenseSvd.Orthonormalize(values, sketch.Shape[0], sketch.Shape[1]);
            return FromColumnMajor(values, sketch.Shape[0], sketch.Shape[1]);
        }

        // scikit-learn's "auto": seven iterations when few values are wanted, otherwise four.
        int iterations = k < 0.1 * columns ? 7 : 4;
        for (int i = 0; i < iterations; i++)
        {
            range = RangeBasis(Engine.TensorMatMul(a, range));
            range = RangeBasis(Engine.TensorMatMul(aTransposed, range));
        }

        var q = RangeBasis(Engine.TensorMatMul(a, range));
        var projected = Engine.TensorMatMul(Engine.TensorTranspose(q), a);
        var (uSmall, s, v) = DenseSvd.Compute(ToColumnMajor(projected), samples, columns, full: false);
        int computed = s.Length;

        // Both factors as rows x k and columns x k, for the k values that are kept.
        var tallLeft = Engine.TensorMatMul(q, Engine.TensorSlice(
            FromColumnMajor(uSmall, samples, computed), new[] { 0, 0 }, new[] { samples, k }));
        var tallRight = Engine.TensorSlice(
            FromColumnMajor(v, columns, computed), new[] { 0, 0 }, new[] { columns, k });
        var values = Engine.TensorMultiplyScalar(
            Engine.TensorSlice(new Tensor<double>(s, new[] { computed }), new[] { 0 }, new[] { k }), scale);

        // The left vectors of the tall orientation are the right vectors of a wide matrix.
        var (left, right) = transposed ? (tallRight, tallLeft) : (tallLeft, tallRight);
        return (
            left.Cast<T>().ToMatrix(),
            values.Cast<T>().ToVector(),
            Engine.TensorTranspose(right).Cast<T>().ToMatrix());
    }
}
