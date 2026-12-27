global using AiDotNet.DecompositionMethods.MatrixDecomposition;

namespace AiDotNet.Helpers;

/// <summary>
/// Provides methods for solving linear systems of equations using various matrix decomposition techniques.
/// </summary>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> A linear system is a collection of linear equations with the same variables.
/// For example: 2x + 3y = 5 and 4x - y = 1 form a linear system. In matrix form, this is written as Ax = b,
/// where A is the coefficient matrix, x is the vector of variables we're solving for, and b is the vector of constants.
/// This helper class provides different ways to solve for x given A and b.
/// </para>
/// </remarks>
public static class MatrixSolutionHelper
{
    /// <summary>
    /// Solves a linear system of equations Ax = b using the specified decomposition method.
    /// </summary>
    /// <typeparam name="T">The numeric type used in the matrices and vectors.</typeparam>
    /// <param name="A">The coefficient matrix of the linear system.</param>
    /// <param name="b">The constant vector of the linear system.</param>
    /// <param name="decompositionType">The matrix decomposition method to use for solving the system.</param>
    /// <returns>The solution vector x that satisfies Ax = b.</returns>
    /// <exception cref="NotSupportedException">Thrown when an unsupported decomposition type is used.</exception>
    /// <exception cref="ArgumentException">Thrown when the decomposition type is not recognized.</exception>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This method solves equations of the form Ax = b, where A is a matrix, and b is a vector.
    /// Think of it like solving multiple equations at once. The "decomposition type" is just the mathematical
    /// approach used to solve the system. Different approaches work better for different types of problems.
    /// For example:
    /// - LU works well for general square matrices
    /// - Cholesky is faster but only works for symmetric, positive-definite matrices
    /// - SVD is more robust but slower, and works even for non-square matrices
    /// </para>
    /// </remarks>
    public static Vector<T> SolveLinearSystem<T>(Matrix<T> A, Vector<T> b, MatrixDecompositionType decompositionType)
    {
        return Factor(A, decompositionType)(b);
    }

    /// <summary>
    /// Factors <paramref name="A"/> once and returns the solver for any number of right-hand sides. Each of them gets the
    /// same answer as from <see cref="SolveLinearSystem{T}(Matrix{T}, Vector{T}, MatrixDecompositionType)"/>.
    /// </summary>
    /// <remarks>Cramer's rule has no factor to reuse and solves the whole system for every right-hand side.</remarks>
    internal static Func<Vector<T>, Vector<T>> Factor<T>(Matrix<T> A, MatrixDecompositionType decompositionType)
    {
        return decompositionType switch
        {
            MatrixDecompositionType.Lu => new LuDecomposition<T>(A).Solve,
            MatrixDecompositionType.Cholesky => new CholeskyDecomposition<T>(A).Solve,
            MatrixDecompositionType.Qr => new QrDecomposition<T>(A).Solve,
            MatrixDecompositionType.Svd => new SvdDecomposition<T>(A).Solve,
            MatrixDecompositionType.Cramer => b => SolveCramer(A, b),
            MatrixDecompositionType.GramSchmidt => new GramSchmidtDecomposition<T>(A).Solve,
            MatrixDecompositionType.Normal => FactorNormal(A),
            MatrixDecompositionType.Lq => new LqDecomposition<T>(A).Solve,
            MatrixDecompositionType.Takagi => throw new NotSupportedException("Takagi decomposition is not suitable for solving linear systems."),
            MatrixDecompositionType.Hessenberg => new HessenbergDecomposition<T>(A).Solve,
            MatrixDecompositionType.Schur => new SchurDecomposition<T>(A).Solve,
            MatrixDecompositionType.Eigen => new EigenDecomposition<T>(A).Solve,
            _ => throw new ArgumentException("Unsupported decomposition type", nameof(decompositionType))
        };
    }

    /// <summary>
    /// Solves a linear system using a pre-computed matrix decomposition.
    /// </summary>
    /// <typeparam name="T">The numeric type used in the matrices and vectors.</typeparam>
    /// <param name="b">The constant vector of the linear system.</param>
    /// <param name="decompositionMethod">The pre-computed matrix decomposition to use.</param>
    /// <returns>The solution vector x that satisfies Ax = b.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This method is useful when you've already decomposed your matrix A
    /// and want to solve for multiple different b vectors without repeating the decomposition.
    /// This is more efficient because matrix decomposition is usually the most time-consuming part
    /// of solving a linear system.
    /// </para>
    /// </remarks>
    public static Vector<T> SolveLinearSystem<T>(Vector<T> b, IMatrixDecomposition<T> decompositionMethod)
    {
        return decompositionMethod.Solve(b);
    }

    /// <summary>
    /// Solves a linear system using Cramer's rule.
    /// </summary>
    /// <typeparam name="T">The numeric type used in the matrices and vectors.</typeparam>
    /// <param name="A">The coefficient matrix of the linear system.</param>
    /// <param name="b">The constant vector of the linear system.</param>
    /// <returns>The solution vector x that satisfies Ax = b.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Cramer's rule is a method that uses determinants to solve linear systems.
    /// For each variable xi, it replaces the i-th column of matrix A with vector b,
    /// then divides the determinant of this new matrix by the determinant of A.
    /// While elegant mathematically, it's generally not efficient for large systems
    /// because calculating determinants is computationally expensive.
    /// </para>
    /// </remarks>
    private static Vector<T> SolveCramer<T>(Matrix<T> A, Vector<T> b)
    {
        var det = A.Determinant();
        int n = b.Length;
        if (n == 0)
        {
            return new Vector<T>(0);
        }

        // Batch i is A with column i replaced by b: select b[j] where column k == i, else A[j, k].
        using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        var engine = AiDotNetEngine.Current;
        var shape = new[] { n, n, n };
        var aBatch = engine.TensorBroadcastTo(Tensor<T>.FromMatrix(A).Reshape(new[] { 1, n, n }), shape);
        var bBatch = engine.TensorBroadcastTo(Tensor<T>.FromVector(b, new[] { 1, n, 1 }), shape);
        var columnMask = engine.TensorBroadcastTo(engine.TensorEye<T>(n).Reshape(new[] { n, 1, n }), shape);
        var replaced = engine.TensorWhere(columnMask, bBatch, aBatch);

        var determinants = LinalgDispatch<T>.Det(replaced);
        return engine.TensorDivideScalar(determinants, det).ToVector();
    }

    /// <summary>
    /// Factors a linear system using the normal equations approach.
    /// </summary>
    /// <typeparam name="T">The numeric type used in the matrices and vectors.</typeparam>
    /// <param name="A">The coefficient matrix of the linear system.</param>
    /// <returns>The solver, which gives the vector x that satisfies Ax = b for each b.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> The normal equations approach transforms the original system Ax = b
    /// into A^T·A·x = A^T·b (where A^T is the transpose of A). This creates a symmetric,
    /// positive-definite matrix that can be solved efficiently using Cholesky decomposition.
    /// This method is commonly used in linear regression and least squares problems where
    /// you're trying to find the best-fit line or curve for a set of data points.
    /// </para>
    /// <para>
    /// Note: While efficient, this method can sometimes be numerically unstable if A is
    /// ill-conditioned (has a high condition number).
    /// </para>
    /// </remarks>
    private static Func<Vector<T>, Vector<T>> FactorNormal<T>(Matrix<T> A)
    {
        var transposed = A.Transpose();
        var normal = new CholeskyDecomposition<T>(transposed.Multiply(A));

        return b => normal.Solve(transposed.Multiply(b));
    }
}
