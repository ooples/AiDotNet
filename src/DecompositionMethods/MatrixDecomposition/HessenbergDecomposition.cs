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

    /// <summary>
    /// Initializes a new instance of the Hessenberg decomposition for the specified matrix.
    /// </summary>
    /// <param name="matrix">The matrix to decompose.</param>
    /// <remarks>
    /// The reduction uses Householder reflections, as LAPACK and SciPy do.
    /// </remarks>
    public HessenbergDecomposition(Matrix<T> matrix)
        : base(matrix)
    {
        if (!matrix.IsSquareMatrix())
            throw new ArgumentException("Matrix must be square for Hessenberg decomposition.");

        Decompose();
    }

    /// <summary>
    /// Performs the Hessenberg decomposition.
    /// </summary>
    protected override void Decompose()
    {
        RefuseIntegralElements("Hessenberg decomposition");
        int n = A.Rows;
        double[] h = n == 0 ? Array.Empty<double>() : ToColumnMajor(Tensor<T>.FromMatrix(A));
        double[] q = DenseSchur.Hessenberg(h, n);
        HessenbergMatrix = MatrixFromColumnMajor(h, n, n);
        OrthogonalMatrix = MatrixFromColumnMajor(q, n, n);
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
