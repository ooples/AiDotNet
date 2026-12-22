using AiDotNet.Attributes;
using AiDotNet.Enums;

namespace AiDotNet.DecompositionMethods.MatrixDecomposition;

/// <summary>
/// Performs LDL decomposition on a symmetric matrix, factoring it into a lower triangular matrix L
/// and a diagonal matrix D such that A = LDL^T, with the row exchanges of Bunch and Kaufman.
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
/// The factors are those of SciPy's <c>ldl</c>: A = L * BlockDiagonal * L^T, where the rows of L taken in the order of
/// <see cref="Permutation"/> form a unit lower triangular matrix. An indefinite matrix such as [[0, 1], [1, 0]] needs
/// 2x2 blocks on the diagonal; a positive definite matrix never does.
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
    /// Gets the factor L of A = L * BlockDiagonal * L^T.
    /// </summary>
    /// <remarks>
    /// Its rows in the order of <see cref="Permutation"/> form a lower triangular matrix with ones on the diagonal. When
    /// no rows were exchanged, L itself is that triangular matrix.
    /// </remarks>
    public Matrix<T> L { get; private set; }

    /// <summary>
    /// Gets the diagonal of <see cref="BlockDiagonal"/>. It is all of D unless D has 2x2 blocks.
    /// </summary>
    public Vector<T> D { get; private set; }

    /// <summary>
    /// Gets the matrix D of A = L * D * L^T: diagonal, except for 2x2 blocks where an indefinite matrix needs them.
    /// </summary>
    public Matrix<T> BlockDiagonal { get; private set; } = new Matrix<T>(0, 0);

    /// <summary>
    /// Gets the row order that makes L triangular: row i of the triangular matrix is row <c>Permutation[i]</c> of L.
    /// </summary>
    public Vector<int> Permutation { get; private set; } = new Vector<int>(0);

    private double[] _lower = Array.Empty<double>();
    private double[] _diagonal = Array.Empty<double>();
    private double[] _below = Array.Empty<double>();

    /// <summary>
    /// Initializes a new instance of the LDL decomposition for the specified matrix.
    /// </summary>
    /// <param name="matrix">The matrix to decompose.</param>
    /// <exception cref="ArgumentException">Thrown when the matrix is not square.</exception>
    /// <remarks>
    /// <b>For Beginners:</b> This constructor takes your original matrix and immediately performs
    /// the decomposition using the specified algorithm.
    /// </remarks>
    public LdlDecomposition(Matrix<T> matrix)
        : base(matrix)
    {
        if (!matrix.IsSquareMatrix())
            throw new ArgumentException("Matrix must be square for LDL decomposition.");

        int n = A.Rows;
        L = new Matrix<T>(n, n);
        D = new Vector<T>(n);
        Decompose();
    }

    /// <summary>
    /// Performs the LDL decomposition.
    /// </summary>
    protected override void Decompose()
    {
        RefuseIntegralElements("LDL decomposition");
        var a = Tensor<T>.FromMatrix(A);
        ValidateSymmetric(a, "LDL decomposition", "matrix");
        int n = A.Rows;
        _lower = n == 0 ? Array.Empty<double>() : ToColumnMajor(a);
        int[] order;
        (_diagonal, _below, order) = DenseLdl.FactorPivoted(_lower, n);

        var permuted = new double[_lower.Length];
        var blocks = new double[_lower.Length];
        for (int j = 0; j < n; j++)
        {
            for (int i = j; i < n; i++)
            {
                permuted[j * n + order[i]] = _lower[j * n + i];
            }

            blocks[j * n + j] = _diagonal[j];
            if (j < n - 1)
            {
                blocks[j * n + j + 1] = blocks[(j + 1) * n + j] = _below[j];
            }
        }

        L = MatrixFromColumnMajor(permuted, n, n);
        BlockDiagonal = MatrixFromColumnMajor(blocks, n, n);
        D = VectorFromDoubles(_diagonal);
        Permutation = new Vector<int>(order);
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
        Guard.NotNull(b);
        if (b.Length != A.Rows)
        {
            throw new ArgumentException(
                $"The right-hand side has {b.Length} entries; the matrix has {A.Rows} rows.", nameof(b));
        }

        double[] right = ToDoubles(b);
        var x = new double[right.Length];
        for (int i = 0; i < x.Length; i++)
        {
            x[i] = right[Permutation[i]];
        }

        DenseLdl.SolveLower(_lower, x.Length, x);
        DenseLdl.SolveDiagonal(_diagonal, _below, x);
        DenseLdl.SolveLowerTransposed(_lower, x.Length, x);
        for (int i = 0; i < x.Length; i++)
        {
            right[Permutation[i]] = x[i];
        }

        return VectorFromDoubles(right);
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
