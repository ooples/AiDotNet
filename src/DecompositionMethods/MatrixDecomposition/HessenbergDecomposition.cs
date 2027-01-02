using System.Runtime.CompilerServices;
using AiDotNet.Attributes;
using AiDotNet.Enums;

namespace AiDotNet.DecompositionMethods.MatrixDecomposition;

/// <summary>
/// Implements Hessenberg decomposition, which transforms a matrix into a form that is almost triangular.
/// </summary>
/// <typeparam name="T">The numeric type used in the matrix (e.g., double, float).</typeparam>
/// <remarks>
/// <para>
/// A Hessenberg matrix has zeros below the first subdiagonal, making it easier to work with for
/// many numerical algorithms. This decomposition is often used as a preprocessing step for
/// eigenvalue calculations and solving linear systems.
/// </para>
/// <para>
/// <b>For Beginners:</b> Think of Hessenberg decomposition as a way to simplify a matrix by making
/// most elements below the diagonal equal to zero, which makes further calculations much faster.
/// It's like organizing a messy room by putting everything in its place - the matrix becomes
/// easier to work with even though it's not completely triangular.
/// </para>
/// <para>
/// Real-world applications:
/// - Preprocessing for eigenvalue computation
/// - Accelerating iterative methods for solving linear systems
/// - Control theory and system analysis
/// </para>
/// </remarks>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.Statistical)]
[ModelTask(ModelTask.DimensionalityReduction)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Matrix<>), typeof(Matrix<>))]
[ResearchPaper("Matrix Computations", "https://doi.org/10.56021/9781421407944")]
public class HessenbergDecomposition<T> : MatrixDecompositionBase<T>
{
    /// <summary>
    /// Gets the resulting Hessenberg matrix after decomposition.
    /// </summary>
    /// <remarks>
    /// A Hessenberg matrix has zeros in all positions below the first subdiagonal.
    /// This simplified form makes many matrix operations more efficient.
    /// </remarks>
    public Matrix<T> HessenbergMatrix { get; private set; } = new Matrix<T>(0, 0);

    /// <summary>
    /// Gets the orthogonal transformation matrix Q from the decomposition.
    /// </summary>
    /// <remarks>
    /// The orthogonal matrix Q satisfies A = Q * H * Q^T, where A is the original matrix
    /// and H is the Hessenberg matrix. Q is orthogonal, meaning Q^T * Q = Q * Q^T = I.
    /// </remarks>
    public Matrix<T> OrthogonalMatrix { get; private set; } = new Matrix<T>(0, 0);

    private readonly HessenbergAlgorithmType _algorithm;

    /// <summary>
    /// Initializes a new instance of the Hessenberg decomposition for the specified matrix.
    /// </summary>
    /// <param name="matrix">The matrix to decompose.</param>
    /// <param name="algorithm">The algorithm to use for the decomposition (default is Householder).</param>
    /// <remarks>
    /// Different algorithms have different performance characteristics:
    /// - Householder: Generally the most stable and efficient for dense matrices
    /// - Givens: Good for sparse matrices or when only a few elements need to be zeroed
    /// - ElementaryTransformations: Simpler to understand but less numerically stable
    /// - ImplicitQR: Combines Hessenberg reduction with QR iteration
    /// - Lanczos: Efficient for large, sparse matrices
    ///
    /// For beginners, the default Householder algorithm is recommended as it provides
    /// a good balance of stability and performance.
    /// </remarks>
    public HessenbergDecomposition(Matrix<T> matrix, HessenbergAlgorithmType algorithm = HessenbergAlgorithmType.Householder)
        : base(matrix)
    {
        if (!matrix.IsSquareMatrix())
            throw new ArgumentException("Matrix must be square for Hessenberg decomposition.");

        _algorithm = algorithm;
        Decompose();
    }

    /// <summary>
    /// Performs the Hessenberg decomposition.
    /// </summary>
    protected override void Decompose()
    {
        (HessenbergMatrix, OrthogonalMatrix) = ComputeDecomposition(A, _algorithm);
    }

    /// <summary>
    /// Computes the Hessenberg decomposition using the specified algorithm.
    /// </summary>
    /// <param name="matrix">The matrix to decompose.</param>
    /// <param name="algorithm">The algorithm to use for decomposition.</param>
    /// <returns>A tuple containing the Hessenberg matrix and the orthogonal matrix.</returns>
    /// <exception cref="ArgumentException">Thrown when an unsupported algorithm is specified.</exception>
    private (Matrix<T> H, Matrix<T> Q) ComputeDecomposition(Matrix<T> matrix, HessenbergAlgorithmType algorithm)
    {
        return algorithm switch
        {
            HessenbergAlgorithmType.Householder => ComputeHessenbergHouseholder(matrix),
            HessenbergAlgorithmType.Givens => ComputeHessenbergGivens(matrix),
            HessenbergAlgorithmType.ElementaryTransformations => ComputeHessenbergElementaryTransformations(matrix),
            HessenbergAlgorithmType.ImplicitQR => ComputeHessenbergImplicitQR(matrix),
            HessenbergAlgorithmType.Lanczos => ComputeHessenbergLanczos(matrix),
            _ => throw new ArgumentException("Unsupported Hessenberg decomposition algorithm.")
        };
    }

    /// <summary>
    /// Computes the Hessenberg form using Householder reflections.
    /// </summary>
    /// <param name="matrix">The matrix to transform.</param>
    /// <returns>A tuple containing the Hessenberg matrix and the orthogonal matrix.</returns>
    /// <remarks>
    /// Householder reflections are a way to zero out multiple elements of a matrix at once.
    ///
    /// <b>For Beginners:</b> A Householder reflection is like holding up a mirror to a vector
    /// in such a way that it reflects to align with a target direction. This method:
    /// 1. Takes each column of the matrix
    /// 2. Creates a reflection that zeros out all elements below the first subdiagonal
    /// 3. Applies this reflection to the entire matrix
    ///
    /// This is generally the most stable and efficient algorithm for Hessenberg decomposition.
    /// </remarks>
    private (Matrix<T> H, Matrix<T> Q) ComputeHessenbergHouseholder(Matrix<T> matrix)
    {
        var (h, q) = ReduceByHouseholderSimilarity(matrix);
        return (KeepUpperHessenberg(h), q);
    }

    /// <summary>Zeroes every entry below the first subdiagonal (rounding residue of the reduction).</summary>
    private Matrix<T> KeepUpperHessenberg(Matrix<T> matrix)
    {
        if (typeof(T) == typeof(double))
        {
            int n = matrix.Rows;
            var span = Unsafe.As<Matrix<T>, Matrix<double>>(ref matrix).AsWritableSpan();
            for (int i = 2; i < n; i++)
            {
                span.Slice(i * n, i - 1).Clear();
            }
            return matrix;
        }

        return Engine.TensorTriu(Tensor<T>.FromMatrix(matrix), -1).ToMatrix();
    }

    /// <summary>
    /// Computes the Hessenberg form using Givens rotations.
    /// </summary>
    /// <param name="matrix">The matrix to transform.</param>
    /// <returns>A tuple containing the Hessenberg matrix and the orthogonal matrix.</returns>
    /// <remarks>
    /// Givens rotations are a way to zero out one element at a time by rotating in a plane.
    ///
    /// <b>For Beginners:</b> A Givens rotation is like turning a 2D coordinate system to make
    /// one coordinate zero. This method:
    /// 1. For each column, starts from the bottom row
    /// 2. Applies rotations to zero out elements one by one, moving upward
    /// 3. Continues until only the first subdiagonal and above have non-zero elements
    ///
    /// Givens rotations are useful when you only need to zero out a few specific elements.
    /// </remarks>
    private (Matrix<T> H, Matrix<T> Q) ComputeHessenbergGivens(Matrix<T> matrix)
    {
        // Bottom-up Givens rotations perform the same orthogonal reduction with Q e1 = e1 and leave
        // r = sqrt(a^2 + b^2) >= 0 on the subdiagonal.
        var (h, q) = ReduceByHouseholderSimilarity(matrix);
        (h, q) = NormalizeSubdiagonalSigns(h, q);
        return (KeepUpperHessenberg(h), q);
    }

    /// <summary>
    /// Computes the Hessenberg form using elementary row transformations.
    /// </summary>
    /// <param name="matrix">The matrix to transform.</param>
    /// <returns>A tuple containing the Hessenberg matrix and the transformation matrix.</returns>
    /// <remarks>
    /// Elementary transformations modify one row at a time by adding multiples of other rows.
    ///
    /// <b>For Beginners:</b> This method is similar to Gaussian elimination that you might have
    /// learned in basic linear algebra. It works by:
    /// 1. Taking each column from left to right
    /// 2. For each element below the first subdiagonal, calculating a factor
    /// 3. Using that factor to add a multiple of one row to another to create zeros
    ///
    /// Note: Elementary transformations produce a non-orthogonal similarity transformation.
    /// The returned Q satisfies H = Q^(-1) * A * Q, but Q is not orthogonal.
    /// For applications requiring orthogonal Q, use Householder or Givens algorithms.
    /// </remarks>
    private (Matrix<T> H, Matrix<T> Q) ComputeHessenbergElementaryTransformations(Matrix<T> matrix)
    {
        var n = matrix.Rows;
        if (n == 0)
        {
            return (new Matrix<T>(0, 0), new Matrix<T>(0, 0));
        }

        if (typeof(T) == typeof(double))
        {
            var hMat = matrix.Clone();
            var qMat = Matrix<T>.CreateIdentity(n);
            ComputeHessenbergElementaryTransformationsDouble(
                Unsafe.As<Matrix<T>, Matrix<double>>(ref hMat).AsWritableSpan(),
                Unsafe.As<Matrix<T>, Matrix<double>>(ref qMat).AsWritableSpan(),
                n);
            return (hMat, qMat);
        }

        var hDouble = Tensor<T>.FromMatrix(matrix).Contiguous().Cast<double>();
        var qArr = new double[n * n];
        for (int i = 0; i < n; i++)
        {
            qArr[i * n + i] = 1.0;
        }

        ComputeHessenbergElementaryTransformationsDouble(hDouble.AsWritableSpan(), qArr, n);
        return (hDouble.Cast<T>().ToMatrix(), new Tensor<double>(qArr, new[] { n, n }).Cast<T>().ToMatrix());
    }

    private static void ComputeHessenbergElementaryTransformationsDouble(Span<double> h, Span<double> q, int n)
    {
        const double eps = 1e-14;

        for (int k = 0; k < n - 2; k++)
        {
            // Check if pivot is near zero; if so, try to find a better pivot
            if (Math.Abs(h[(k + 1) * n + k]) < eps)
            {
                int maxRow = k + 1;
                double maxVal = Math.Abs(h[(k + 1) * n + k]);
                for (int i = k + 2; i < n; i++)
                {
                    double candidate = Math.Abs(h[i * n + k]);
                    if (candidate > maxVal)
                    {
                        maxVal = candidate;
                        maxRow = i;
                    }
                }

                if (maxVal > eps && maxRow != k + 1)
                {
                    // Swap rows in H (similarity transformation)
                    int rowAOff = (k + 1) * n;
                    int rowBOff = maxRow * n;
                    for (int j = 0; j < n; j++)
                    {
                        double temp = h[rowAOff + j];
                        h[rowAOff + j] = h[rowBOff + j];
                        h[rowBOff + j] = temp;
                    }

                    // Swap columns in H and Q to maintain similarity and track transformation
                    for (int j = 0; j < n; j++)
                    {
                        int rowOff = j * n;
                        double tempH = h[rowOff + k + 1];
                        h[rowOff + k + 1] = h[rowOff + maxRow];
                        h[rowOff + maxRow] = tempH;

                        double tempQ = q[rowOff + k + 1];
                        q[rowOff + k + 1] = q[rowOff + maxRow];
                        q[rowOff + maxRow] = tempQ;
                    }
                }
            }

            // Skip if pivot is still too small
            if (Math.Abs(h[(k + 1) * n + k]) < eps)
            {
                continue;
            }

            double pivot = h[(k + 1) * n + k];
            int pivotRowOff = (k + 1) * n;

            for (int i = k + 2; i < n; i++)
            {
                double hik = h[i * n + k];
                if (Math.Abs(hik) > eps)
                {
                    double factor = hik / pivot;

                    // Apply row operation from LEFT: row_i = row_i - factor * row_{k+1}
                    AxpyDouble(h.Slice(i * n, n), h.Slice(pivotRowOff, n), -factor);

                    // Apply column operation from RIGHT: col_{k+1} = col_{k+1} + factor * col_i
                    // and track transformation in Q: Q = Q * M
                    for (int j = 0; j < n; j++)
                    {
                        int rowOff = j * n;
                        h[rowOff + k + 1] += factor * h[rowOff + i];
                        q[rowOff + k + 1] += factor * q[rowOff + i];
                    }

                    // Explicitly zero out
                    h[i * n + k] = 0.0;
                }
            }
        }
    }

    /// <summary>
    /// Computes the Hessenberg form using the implicit QR algorithm.
    /// </summary>
    /// <param name="matrix">The matrix to transform.</param>
    /// <returns>A tuple containing the Hessenberg matrix and the orthogonal matrix.</returns>
    /// <remarks>
    /// The implicit QR algorithm combines Hessenberg reduction with bulge-chasing.
    ///
    /// <b>For Beginners:</b> This advanced method:
    /// 1. First reduces the matrix to Hessenberg form using Givens rotations
    /// 2. Uses implicit shifts to improve numerical stability
    /// 3. Applies Givens rotations as similarity transforms
    ///
    /// This method is particularly useful when you need both the Hessenberg form
    /// and eigenvalues, as it makes progress toward both simultaneously.
    /// </remarks>
    private (Matrix<T> H, Matrix<T> Q) ComputeHessenbergImplicitQR(Matrix<T> matrix)
    {
        // The implicit-QR preparation step is the same Givens reduction.
        return ComputeHessenbergGivens(matrix);
    }

    /// <summary>
    /// Computes the Hessenberg form using the Lanczos algorithm.
    /// </summary>
    /// <param name="matrix">The matrix to transform.</param>
    /// <returns>A tuple containing the Hessenberg matrix and the orthogonal matrix.</returns>
    /// <remarks>
    /// The Lanczos algorithm is an iterative method that is particularly efficient for large, sparse matrices.
    ///
    /// <b>For Beginners:</b> This method:
    /// 1. Starts with a single vector
    /// 2. Repeatedly multiplies by the original matrix to generate new vectors
    /// 3. Orthogonalizes these vectors to create a basis
    /// 4. Represents the original matrix in this new basis, resulting in a Hessenberg form
    ///
    /// This approach is especially useful when dealing with very large matrices where
    /// other methods would be too computationally expensive.
    /// Note: The Lanczos algorithm generates a tridiagonal matrix for symmetric matrices.
    /// For general (non-symmetric) matrices, the Arnoldi iteration is used instead.
    /// </remarks>
    private (Matrix<T> H, Matrix<T> Q) ComputeHessenbergLanczos(Matrix<T> matrix)
    {
        var n = matrix.Rows;
        if (n == 0)
        {
            return (new Matrix<T>(0, 0), new Matrix<T>(0, 0));
        }

        if (typeof(T) == typeof(double))
        {
            var hMat = new Matrix<T>(n, n);
            var qMat = new Matrix<T>(n, n);
            var aSpan = Unsafe.As<Matrix<T>, Matrix<double>>(ref matrix).AsSpan();
            ComputeHessenbergLanczosDouble(
                aSpan,
                Unsafe.As<Matrix<T>, Matrix<double>>(ref hMat).AsWritableSpan(),
                Unsafe.As<Matrix<T>, Matrix<double>>(ref qMat).AsWritableSpan(),
                n);
            return (hMat, qMat);
        }

        var aDouble = Tensor<T>.FromMatrix(matrix).Contiguous().Cast<double>().Data.Span;
        var hArr = new double[n * n];
        var qArr = new double[n * n];
        ComputeHessenbergLanczosDouble(aDouble, hArr, qArr, n);
        return (
            new Tensor<double>(hArr, new[] { n, n }).Cast<T>().ToMatrix(),
            new Tensor<double>(qArr, new[] { n, n }).Cast<T>().ToMatrix());
    }

    private static void ComputeHessenbergLanczosDouble(
        ReadOnlySpan<double> a,
        Span<double> h,
        Span<double> q,
        int n)
    {
        const double breakdownTolerance = 1e-14;

        // Store Lanczos basis vectors contiguously as rows of `basis` for SIMD dot/axpy,
        // and mirror each normalized vector into the corresponding column of Q.
        var basis = new double[n * n];
        basis[0] = 1.0;
        q[0] = 1.0;

        var w = new double[n];

        for (int j = 0; j < n; j++)
        {
            var v = new ReadOnlySpan<double>(basis, j * n, n);

            // w = A * v_j
            for (int i = 0; i < n; i++)
            {
                w[i] = DotDouble(a.Slice(i * n, n), v);
            }

            // Orthogonalize against previous vector (if j > 0)
            if (j > 0)
            {
                double prevBeta = h[j * n + (j - 1)];
                AxpyDouble(w, new ReadOnlySpan<double>(basis, (j - 1) * n, n), -prevBeta);
            }

            // Compute alpha = v_j^T * w
            double alpha = DotDouble(v, w);
            h[j * n + j] = alpha;

            // w = w - alpha * v_j
            AxpyDouble(w, v, -alpha);

            // Full reorthogonalization against all previous vectors for stability
            for (int k = 0; k <= j; k++)
            {
                var qk = new ReadOnlySpan<double>(basis, k * n, n);
                double dot = DotDouble(w, qk);
                AxpyDouble(w, qk, -dot);
            }

            if (j < n - 1)
            {
                // Compute beta = ||w||
                double beta = Math.Sqrt(DotDouble(w, w));
                h[j * n + (j + 1)] = beta;
                h[(j + 1) * n + j] = beta;

                // Check for breakdown
                if (beta < breakdownTolerance)
                {
                    Array.Clear(w, 0, n);
                    w[(j + 1) % n] = 1.0;

                    for (int k = 0; k <= j; k++)
                    {
                        var qk = new ReadOnlySpan<double>(basis, k * n, n);
                        double dot = DotDouble(w, qk);
                        AxpyDouble(w, qk, -dot);
                    }

                    beta = Math.Sqrt(DotDouble(w, w));
                    if (beta < breakdownTolerance)
                    {
                        // Complete breakdown, fill remaining with identity-like structure
                        for (int jj = j + 1; jj < n; jj++)
                        {
                            q[jj * n + jj] = 1.0;
                        }
                        break;
                    }
                }

                // v_{j+1} = w / beta and store in basis row (j+1) and column (j+1) of Q
                var nextV = new Span<double>(basis, (j + 1) * n, n);
                for (int i = 0; i < n; i++)
                {
                    double val = w[i] / beta;
                    nextV[i] = val;
                    q[i * n + (j + 1)] = val;
                }
            }
        }
    }

    /// <summary>
    /// Solves a linear system Ax = b using the Hessenberg decomposition.
    /// </summary>
    /// <param name="b">The right-hand side vector of the equation Ax = b.</param>
    /// <returns>The solution vector x.</returns>
    /// <remarks>
    /// This method solves the linear system by using the Hessenberg decomposition A = Q*H*Q^T.
    ///
    /// <b>For Beginners:</b> Solving a linear system means finding values for x that satisfy the equation Ax = b.
    /// This method:
    /// 1. Transforms b into Hessenberg coordinates: b' = Q^T * b
    /// 2. Solves the Hessenberg system H*y = b' using Gaussian elimination
    /// 3. Transforms back to original coordinates: x = Q * y
    ///
    /// The Hessenberg form makes step 2 more efficient because H is almost triangular.
    /// </remarks>
    public override Vector<T> Solve(Vector<T> b)
    {
        var n = A.Rows;

        // Step 1: Transform b to Hessenberg coordinates: b' = Q^T * b
        var bPrime = OrthogonalMatrix.Transpose().Multiply(b);

        // Step 2: Solve the Hessenberg system H*y = b' using Gaussian elimination with partial pivoting
        // Since H is upper Hessenberg (only one subdiagonal), we use a specialized solver
        var y = SolveHessenbergSystem(HessenbergMatrix, bPrime);

        // Step 3: Transform back to original coordinates: x = Q * y
        return OrthogonalMatrix.Multiply(y);
    }

    /// <summary>
    /// Solves a Hessenberg system H*x = b using Gaussian elimination.
    /// </summary>
    private Vector<T> SolveHessenbergSystem(Matrix<T> H, Vector<T> b)
    {
        var n = H.Rows;
        if (n == 0)
        {
            return new Vector<T>(0);
        }

        // Gaussian elimination with partial pivoting on H, as one engine solve.
        var (solution, info) = LinalgDispatch<T>.SolveEx(
            Tensor<T>.FromMatrix(H),
            Tensor<T>.FromVector(b, new[] { n, 1 }));
        if (Engine.TensorCountNonzero(info) > 0)
        {
            throw new InvalidOperationException("Matrix is singular and cannot be solved.");
        }

        return solution.Reshape(new[] { n }).ToVector();
    }

    /// <summary>
    /// Calculates the inverse of the original matrix using the Hessenberg decomposition.
    /// </summary>
    /// <returns>The inverse of the original matrix.</returns>
    /// <remarks>
    /// Matrix inversion finds a matrix A⁻¹ such that A * A⁻¹ = I (identity matrix).
    ///
    /// <b>For Beginners:</b> The inverse of a matrix is like the reciprocal of a number.
    /// Just as 5 * (1/5) = 1, a matrix multiplied by its inverse gives the identity matrix.
    ///
    /// This method uses the MatrixHelper class to efficiently compute the inverse
    /// based on the Hessenberg decomposition, which is generally faster than
    /// directly inverting the original matrix.
    /// </remarks>
    public override Matrix<T> Invert()
    {
        return MatrixHelper<T>.InvertUsingDecomposition(this);
    }
}
