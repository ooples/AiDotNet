using System.Runtime.CompilerServices;
using AiDotNet.Attributes;
using AiDotNet.Enums;

namespace AiDotNet.DecompositionMethods.MatrixDecomposition;

/// <summary>
/// Performs LDL decomposition on a symmetric matrix, factoring it into a lower triangular matrix L
/// and a diagonal matrix D such that A = LDL^T.
/// </summary>
/// <typeparam name="T">The numeric type used in the matrix (e.g., double, float).</typeparam>
/// <remarks>
/// <para>
/// LDL decomposition factors a symmetric matrix A into the product A = LDL^T, where L is a lower
/// triangular matrix with ones on the diagonal, and D is a diagonal matrix. This decomposition is
/// particularly useful for symmetric matrices and avoids computing square roots, making it more
/// numerically stable than Cholesky decomposition in some cases.
/// </para>
/// <para>
/// <b>For Beginners:</b> LDL decomposition breaks down a symmetric matrix into simpler parts:
/// L (a lower triangular matrix with values only on and below the diagonal) and D (a diagonal matrix
/// with values only on the diagonal). This decomposition is useful for solving linear systems,
/// calculating determinants, and inverting matrices more efficiently than working with the original matrix.
/// </para>
/// <para>
/// Real-world applications:
/// - Solving systems of linear equations in optimization
/// - Covariance matrix analysis in statistics
/// - Kalman filtering in signal processing
/// </para>
/// </remarks>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.Statistical)]
[ModelTask(ModelTask.DimensionalityReduction)]
[ModelComplexity(ModelComplexity.Low)]
[ModelInput(typeof(Matrix<>), typeof(Matrix<>))]
[ResearchPaper("Matrix Computations", "https://doi.org/10.56021/9781421407944")]
public class LdlDecomposition<T> : MatrixDecompositionBase<T>
{
    /// <summary>
    /// The lower triangular matrix L from the decomposition.
    /// </summary>
    /// <remarks>
    /// <b>For Beginners:</b> This is a matrix where all elements above the diagonal are zero.
    /// The diagonal elements are all set to 1.
    /// </remarks>
    public Matrix<T> L { get; private set; }

    /// <summary>
    /// The diagonal matrix D from the decomposition, stored as a vector of the diagonal elements.
    /// </summary>
    /// <remarks>
    /// <b>For Beginners:</b> Instead of storing a full matrix with zeros everywhere except the diagonal,
    /// we just store the diagonal values in a vector for efficiency.
    /// </remarks>
    public Vector<T> D { get; private set; }

    private readonly LdlAlgorithmType _algorithm;

    /// <summary>
    /// Initializes a new instance of the LDL decomposition for the specified matrix.
    /// </summary>
    /// <param name="matrix">The matrix to decompose.</param>
    /// <param name="algorithm">The algorithm to use for decomposition (default is Cholesky).</param>
    /// <exception cref="ArgumentException">Thrown when the matrix is not square.</exception>
    /// <remarks>
    /// <b>For Beginners:</b> This constructor takes your original matrix and immediately performs
    /// the decomposition using the specified algorithm.
    /// </remarks>
    public LdlDecomposition(Matrix<T> matrix, LdlAlgorithmType algorithm = LdlAlgorithmType.Cholesky)
        : base(matrix)
    {
        if (!matrix.IsSquareMatrix())
            throw new ArgumentException("Matrix must be square for LDL decomposition.");

        _algorithm = algorithm;
        L = new Matrix<T>(0, 0);
        D = new Vector<T>(0);
        Decompose();
    }

    /// <summary>
    /// Performs the LDL decomposition.
    /// </summary>
    protected override void Decompose()
    {
        ComputeDecomposition(_algorithm);
    }


    /// <summary>
    /// Performs the actual decomposition computation using the specified algorithm.
    /// </summary>
    /// <param name="algorithm">The algorithm to use for decomposition.</param>
    /// <exception cref="ArgumentException">Thrown when an unsupported algorithm is specified.</exception>
    private void ComputeDecomposition(LdlAlgorithmType algorithm)
    {
        switch (algorithm)
        {
            case LdlAlgorithmType.Cholesky:
                DecomposeCholesky();
                break;
            case LdlAlgorithmType.Crout:
                DecomposeCrout();
                break;
            default:
                throw new ArgumentException("Unsupported LDL decomposition algorithm.");
        }
    }

    /// <summary>
    /// Performs LDL decomposition using the Cholesky-based algorithm.
    /// </summary>
    /// <remarks>
    /// <b>For Beginners:</b> This method implements a variant of the Cholesky decomposition algorithm
    /// that produces the LDL factorization. It works by:
    /// 1. Computing each diagonal element of D
    /// 2. Setting the diagonal of L to 1
    /// 3. Computing each below-diagonal element of L
    /// 
    /// The algorithm is particularly efficient for symmetric, positive-definite matrices.
    /// </remarks>
    private void DecomposeCholesky()
    {
        (L, D) = ComputeUnpivotedLdl(A);
    }

    /// <summary>
    /// Performs LDL decomposition using the Crout algorithm.
    /// </summary>
    /// <remarks>
    /// <b>For Beginners:</b> The Crout algorithm is another method for computing the LDL decomposition.
    /// It follows a similar approach to the Cholesky-based algorithm but may be more numerically
    /// stable for certain types of matrices.
    /// 
    /// This implementation computes the L and D matrices column by column, working from left to right.
    /// </remarks>
    private void DecomposeCrout()
    {
        // Crout ordering computes the same unpivoted L and D as the Cholesky-style ordering.
        (L, D) = ComputeUnpivotedLdl(A);
    }

    /// <summary>
    /// Solves the linear system Ax = b using the LDL decomposition.
    /// </summary>
    /// <param name="b">The right-hand side vector of the equation Ax = b.</param>
    /// <returns>The solution vector x.</returns>
    /// <exception cref="ArgumentException">Thrown when the vector length doesn't match the matrix dimensions.</exception>
    /// <remarks>
    /// <b>For Beginners:</b> This method finds the values of x that satisfy the equation Ax = b.
    /// It uses the LDL decomposition to solve this in three steps:
    ///
    /// 1. Forward substitution: Solve Ly = b for y
    /// 2. Diagonal scaling: Solve Dz = y for z
    /// 3. Backward substitution: Solve L^T x = z for x
    ///
    /// This approach is much more efficient than directly inverting the matrix A.
    /// </remarks>
    public override Vector<T> Solve(Vector<T> b)
    {
        if (b.Length != A.Rows)
            throw new ArgumentException("Vector b must have the same length as the number of rows in matrix A.");

        if (b.Length == 0)
        {
            return new Vector<T>(0);
        }

        if (typeof(T) == typeof(double))
        {
            return SolveDouble(b);
        }

        // Forward substitution (L y = b), diagonal scaling (y / D), backward substitution (L^T x = y).
        return SolveLdlSystem(L, D, Tensor<T>.FromVector(b, new[] { b.Length, 1 }).ToMatrix()).GetColumn(0);
    }

    private Vector<T> SolveDouble(Vector<T> b)
    {
        int n = L.Rows;
        var result = new Vector<T>(n);
        var lMat = L;
        var dVec = D;
        var lSpan = Unsafe.As<Matrix<T>, Matrix<double>>(ref lMat).AsSpan();
        var dSpan = Unsafe.As<Vector<T>, Vector<double>>(ref dVec).AsSpan();
        var bSpan = Unsafe.As<Vector<T>, Vector<double>>(ref b).AsSpan();
        var xSpan = Unsafe.As<Vector<T>, Vector<double>>(ref result).AsWritableSpan();

        // Forward substitution: L y = b (unit lower triangular)
        for (int i = 0; i < n; i++)
        {
            double sum = i > 0 ? DotDouble(lSpan.Slice(i * n, i), xSpan.Slice(0, i)) : 0.0;
            xSpan[i] = bSpan[i] - sum;
        }

        // Diagonal scaling: z = D^-1 y
        for (int i = 0; i < n; i++)
        {
            xSpan[i] /= dSpan[i];
        }

        // Backward substitution: L^T x = z (unit upper triangular, row-scatter form)
        for (int i = n - 1; i > 0; i--)
        {
            double xi = xSpan[i];
            if (xi != 0.0)
            {
                AxpyDouble(xSpan.Slice(0, i), lSpan.Slice(i * n, i), -xi);
            }
        }

        return result;
    }

    /// <summary>
    /// Calculates the inverse of the original matrix using the LDL decomposition.
    /// </summary>
    /// <returns>The inverse of the original matrix A.</returns>
    /// <remarks>
    /// <b>For Beginners:</b> The inverse of a matrix A is another matrix A⁻¹ such that when multiplied
    /// together, they give the identity matrix (A * A⁻¹ = I).
    ///
    /// This method computes the inverse by:
    /// 1. Creating a set of unit vectors (vectors with a single 1 and the rest 0s)
    /// 2. Solving the system Ax = e_i for each unit vector e_i
    /// 3. Combining these solutions as columns to form the inverse matrix
    ///
    /// Using LDL decomposition for this process is more efficient and numerically stable
    /// than directly computing the inverse through other methods.
    /// </remarks>
    public override Matrix<T> Invert()
    {
        int n = A.Rows;
        if (n == 0)
        {
            return new Matrix<T>(0, 0);
        }

        // Solve for every column of the identity at once.
        return SolveLdlSystem(L, D, Matrix<T>.CreateIdentity(n));
    }

    /// <summary>
    /// Returns the L and D factors from the decomposition.
    /// </summary>
    /// <returns>A tuple containing the lower triangular matrix L and the diagonal vector D.</returns>
    /// <remarks>
    /// <b>For Beginners:</b> This method provides direct access to the two components of the LDL decomposition:
    /// - L: The lower triangular matrix with 1s on the diagonal
    /// - D: The diagonal elements stored as a vector
    /// 
    /// These components can be used for various mathematical operations or to reconstruct
    /// the original matrix using the formula A = LDL^T.
    /// </remarks>
    public (Matrix<T> L, Vector<T> D) GetFactors()
    {
        return (L, D);
    }
}
