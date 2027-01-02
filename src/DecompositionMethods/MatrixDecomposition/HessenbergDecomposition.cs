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
        int n = matrix.Rows;
        if (n <= 2)
        {
            return (matrix.Clone(), Matrix<T>.CreateIdentity(n));
        }

        var h = Tensor<T>.FromMatrix(matrix.Clone());
        var q = Engine.TensorEye<T>(n);
        T tiny = NumOps.FromDouble(1e-14);

        for (int k = 0; k < n - 2; k++)
        {
            int colLen = n - k - 1;
            var col = Engine.TensorSlice(h, new[] { k + 1, k }, new[] { colLen, 1 }).Reshape(new[] { colLen });
            var absCol = Engine.TensorAbs(col);
            var pivotAbs = Engine.TensorSlice(absCol, new[] { 0 }, new[] { 1 });

            // Check if pivot is near zero; if so, try to find a better pivot
            if (AnyBelow(pivotAbs, tiny))
            {
                int relMax = Engine.TensorArgMax(absCol, 0).GetFlat(0);
                var maxAbs = Engine.TensorSlice(absCol, new[] { relMax }, new[] { 1 });

                if (relMax != 0 && AnyAbove(maxAbs, tiny))
                {
                    int maxRow = k + 1 + relMax;

                    // Swap rows in H (similarity transformation)
                    var rowA = Engine.TensorSlice(h, new[] { k + 1, 0 }, new[] { 1, n });
                    var rowB = Engine.TensorSlice(h, new[] { maxRow, 0 }, new[] { 1, n });
                    h = Engine.TensorSetSlice(h, rowB, new[] { k + 1, 0 });
                    h = Engine.TensorSetSlice(h, rowA, new[] { maxRow, 0 });

                    // Swap columns in H (similarity transformation)
                    var colA = Engine.TensorSlice(h, new[] { 0, k + 1 }, new[] { n, 1 });
                    var colB = Engine.TensorSlice(h, new[] { 0, maxRow }, new[] { n, 1 });
                    h = Engine.TensorSetSlice(h, colB, new[] { 0, k + 1 });
                    h = Engine.TensorSetSlice(h, colA, new[] { 0, maxRow });

                    // Swap columns in Q to track transformation
                    var qColA = Engine.TensorSlice(q, new[] { 0, k + 1 }, new[] { n, 1 });
                    var qColB = Engine.TensorSlice(q, new[] { 0, maxRow }, new[] { n, 1 });
                    q = Engine.TensorSetSlice(q, qColB, new[] { 0, k + 1 });
                    q = Engine.TensorSetSlice(q, qColA, new[] { 0, maxRow });
                }
            }

            // Skip if pivot is still too small
            var pivot = Engine.TensorSlice(h, new[] { k + 1, k }, new[] { 1, 1 });
            if (AnyBelow(Engine.TensorAbs(pivot), tiny))
            {
                continue;
            }

            int subLen = n - k - 2;
            var subCol = Engine.TensorSlice(h, new[] { k + 2, k }, new[] { subLen, 1 });
            var activeMask = Engine.TensorGreaterThan(Engine.TensorAbs(subCol), tiny);
            if (Engine.TensorCountNonzero(activeMask) == 0)
            {
                continue;
            }

            // All elementary transforms M_i = I + f_i e_{k+1} e_i^T commute for i >= k+2,
            // so applying L = I - f e_{k+1}^T on the left and R = I + e_{k+1} f^T on the right
            // as block matrix products matches the sequential elimination exactly.
            var factors = Engine.TensorWhere(
                activeMask,
                Engine.TensorDivide(subCol, Engine.TensorBroadcastTo(pivot, new[] { subLen, 1 })),
                Engine.TensorZerosLike(subCol));

            // Apply row operations from LEFT: H[k+2:, :] -= factors * H[k+1, :]
            var pivotRow = Engine.TensorSlice(h, new[] { k + 1, 0 }, new[] { 1, n });
            var subRows = Engine.TensorSlice(h, new[] { k + 2, 0 }, new[] { subLen, n });
            subRows = Engine.TensorSubtract(subRows, Engine.TensorMatMul(factors, pivotRow));
            h = Engine.TensorSetSlice(h, subRows, new[] { k + 2, 0 });

            // Apply column operations from RIGHT: H[:, k+1] += H[:, k+2:] * factors
            var pivotCol = Engine.TensorSlice(h, new[] { 0, k + 1 }, new[] { n, 1 });
            var subCols = Engine.TensorSlice(h, new[] { 0, k + 2 }, new[] { n, subLen });
            pivotCol = Engine.TensorAdd(pivotCol, Engine.TensorMatMul(subCols, factors));
            h = Engine.TensorSetSlice(h, pivotCol, new[] { 0, k + 1 });

            // Track transformation in Q: Q[:, k+1] += Q[:, k+2:] * factors
            var qPivotCol = Engine.TensorSlice(q, new[] { 0, k + 1 }, new[] { n, 1 });
            var qSubCols = Engine.TensorSlice(q, new[] { 0, k + 2 }, new[] { n, subLen });
            qPivotCol = Engine.TensorAdd(qPivotCol, Engine.TensorMatMul(qSubCols, factors));
            q = Engine.TensorSetSlice(q, qPivotCol, new[] { 0, k + 1 });

            // Explicitly zero out eliminated subdiagonal entries
            var updatedSubCol = Engine.TensorSlice(h, new[] { k + 2, k }, new[] { subLen, 1 });
            h = Engine.TensorSetSlice(
                h,
                Engine.TensorWhere(activeMask, Engine.TensorZerosLike(updatedSubCol), updatedSubCol),
                new[] { k + 2, k });
        }

        return (h.ToMatrix(), q.ToMatrix());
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
        int n = matrix.Rows;
        if (n == 0)
        {
            return (new Matrix<T>(0, 0), new Matrix<T>(0, 0));
        }

        var a = Tensor<T>.FromMatrix(matrix);
        var h = new Tensor<T>(new[] { n, n });
        var q = new Tensor<T>(new[] { n, n });
        T tiny = NumOps.FromDouble(1e-14);

        // Initialize first Lanczos vector (normalized) and store as first column of Q
        var v = Tensor<T>.FromVector(Vector<T>.CreateStandardBasis(n, 0), new[] { n, 1 });
        q = Engine.TensorSetSlice(q, v, new[] { 0, 0 });

        var vPrev = new Tensor<T>(new[] { n, 1 });
        Tensor<T>? prevBeta = null;

        for (int j = 0; j < n; j++)
        {
            // w = A * v_j
            var w = Engine.TensorMatMul(a, v);

            // Orthogonalize against previous vector (if j > 0)
            if (j > 0 && prevBeta is not null)
            {
                w = Engine.TensorSubtract(w, Engine.TensorMatMul(vPrev, prevBeta));
            }

            // Compute alpha = v_j^T * w and orthogonalize w = w - alpha * v_j
            var alpha = Engine.TensorMatMul(Engine.TensorTranspose(v), w);
            h = Engine.TensorSetSlice(h, alpha, new[] { j, j });
            w = Engine.TensorSubtract(w, Engine.TensorMatMul(v, alpha));

            // Full reorthogonalization against all previous vectors (two-pass CGS for stability)
            var qBasis = Engine.TensorSlice(q, new[] { 0, 0 }, new[] { n, j + 1 });
            var qBasisT = Engine.TensorTranspose(qBasis);
            w = Engine.TensorSubtract(w, Engine.TensorMatMul(qBasis, Engine.TensorMatMul(qBasisT, w)));
            w = Engine.TensorSubtract(w, Engine.TensorMatMul(qBasis, Engine.TensorMatMul(qBasisT, w)));

            if (j < n - 1)
            {
                // Compute beta = ||w||
                var beta = Engine.TensorNorm(w).Reshape(new[] { 1, 1 });
                h = Engine.TensorSetSlice(h, beta, new[] { j, j + 1 });
                h = Engine.TensorSetSlice(h, beta, new[] { j + 1, j });
                prevBeta = beta;

                var normForDiv = beta;

                // Check for breakdown
                if (AnyBelow(beta, tiny))
                {
                    // Breakdown: restart with a basis vector orthogonal to current subspace
                    w = Tensor<T>.FromVector(Vector<T>.CreateStandardBasis(n, (j + 1) % n), new[] { n, 1 });

                    // Orthogonalize against all previous vectors
                    w = Engine.TensorSubtract(w, Engine.TensorMatMul(qBasis, Engine.TensorMatMul(qBasisT, w)));
                    w = Engine.TensorSubtract(w, Engine.TensorMatMul(qBasis, Engine.TensorMatMul(qBasisT, w)));

                    // Recompute norm
                    normForDiv = Engine.TensorNorm(w).Reshape(new[] { 1, 1 });

                    if (AnyBelow(normForDiv, tiny))
                    {
                        // Complete breakdown, fill remaining with identity-like structure
                        int rem = n - j - 1;
                        q = Engine.TensorSetSlice(q, Engine.TensorEye<T>(rem), new[] { j + 1, j + 1 });
                        break;
                    }
                }

                // v_{j+1} = w / normForDiv and store in Q
                vPrev = v;
                v = Engine.TensorDivide(w, Engine.TensorBroadcastTo(normForDiv, new[] { n, 1 }));
                q = Engine.TensorSetSlice(q, v, new[] { 0, j + 1 });
            }
        }

        return (h.ToMatrix(), q.ToMatrix());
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
