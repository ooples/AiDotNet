using AiDotNet.Attributes;
using AiDotNet.Enums;

namespace AiDotNet.DecompositionMethods.MatrixDecomposition;

/// <summary>
/// Performs LQ decomposition on a matrix, factoring it into a lower triangular matrix L and an orthogonal matrix Q.
/// </summary>
/// <typeparam name="T">The numeric type used in the matrix (e.g., double, float).</typeparam>
/// <remarks>
/// <para>
/// LQ decomposition factors a matrix A into the product A = LQ, where L is a lower triangular matrix
/// and Q is an orthogonal matrix. This decomposition is the transpose version of QR decomposition and
/// is particularly useful when working with matrices that have more columns than rows.
/// </para>
/// <para>
/// <b>For Beginners:</b> LQ decomposition breaks down a matrix A into two components:
/// L (a lower triangular matrix with values only on and below the diagonal) and
/// Q (an orthogonal matrix with columns that are perpendicular to each other).
/// This decomposition is useful for solving linear systems, least squares problems,
/// and other numerical linear algebra tasks.
/// </para>
/// <para>
/// Real-world applications:
/// - Solving underdetermined systems of equations
/// - Least squares problems with wide matrices
/// - Numerical stability in various computations
/// </para>
/// </remarks>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.Statistical)]
[ModelTask(ModelTask.DimensionalityReduction)]
[ModelComplexity(ModelComplexity.Low)]
[ModelInput(typeof(Matrix<>), typeof(Matrix<>))]
[ResearchPaper("Matrix Computations", "https://doi.org/10.56021/9781421407944")]
public class LqDecomposition<T> : MatrixDecompositionBase<T>
{
    /// <summary>
    /// Gets the lower triangular matrix L from the decomposition.
    /// </summary>
    /// <remarks>
    /// <b>For Beginners:</b> The L matrix contains values only on and below the diagonal.
    /// It represents one part of the factorization of the original matrix.
    /// </remarks>
    public Matrix<T> L { get; private set; } = new Matrix<T>(0, 0);

    /// <summary>
    /// Gets the orthogonal matrix Q from the decomposition.
    /// </summary>
    /// <remarks>
    /// <b>For Beginners:</b> An orthogonal matrix has columns that are perpendicular to each other
    /// and have unit length. This means Q^T * Q = I (the identity matrix).
    /// </remarks>
    public Matrix<T> Q { get; private set; } = new Matrix<T>(0, 0);

    /// <summary>
    /// Initializes a new instance of the LqDecomposition class and performs the decomposition.
    /// </summary>
    /// <param name="matrix">The matrix to decompose.</param>
    /// <remarks>
    /// <b>For Beginners:</b> This constructor takes your input matrix and immediately performs
    /// the LQ decomposition with Householder reflections. After creating this object,
    /// you can access the L and Q matrices or use methods like Solve() to work with the decomposition.
    /// </remarks>
    public LqDecomposition(Matrix<T> matrix)
        : base(matrix)
    {
        Decompose();
    }

    /// <summary>
    /// Performs the LQ decomposition.
    /// </summary>
    protected override void Decompose()
    {
        RefuseIntegralElements("LQ decomposition");

        // A^T = Q^T L^T is a QR decomposition; the rows of A are the columns of A^T.
        int m = A.Rows;
        int n = A.Columns;
        double[] rows = m == 0 || n == 0
            ? Array.Empty<double>()
            : ToColumnMajor(Engine.TensorTranspose(Tensor<T>.FromMatrix(A)));
        var factors = new DenseQr(rows, n, m, pivoting: false);
        L = MatrixFromColumnMajor(factors.UpperFactor(n), n, m).Transpose();
        Q = MatrixFromColumnMajor(factors.OrthogonalFactor(n), n, n).Transpose();
    }

    /// <summary>
    /// Solves the linear system Ax = b using the LQ decomposition.
    /// </summary>
    /// <param name="b">The right-hand side vector of the equation Ax = b.</param>
    /// <returns>The solution vector x.</returns>
    /// <remarks>
    /// <b>For Beginners:</b> This method finds the values of x that satisfy the equation Ax = b.
    /// It uses the LQ decomposition to solve this in two steps:
    ///
    /// 1. Forward substitution: Solve Ly = b for y
    /// 2. Multiply by Q^T: x = Q^T * y
    ///
    /// This approach is more efficient than directly inverting the matrix A.
    /// </remarks>
    public override Vector<T> Solve(Vector<T> b)
    {
        Guard.NotNull(b);
        if (b.Length != A.Rows)
        {
            throw new ArgumentException(
                $"The right-hand side has {b.Length} entries; the matrix has {A.Rows} rows.", nameof(b));
        }

        // Q is square and orthogonal, so x = Q^T z is as long as z: the z of smallest norm that minimizes
        // ||L z - b|| gives the least-squares solution of smallest norm.
        var z = new QrDecomposition<T>(L, pivoting: true).Solve(b);
        return z.Length == 0 ? z : Q.Transpose().Multiply(z);
    }
}
