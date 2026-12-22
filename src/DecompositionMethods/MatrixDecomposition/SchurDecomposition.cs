using AiDotNet.Attributes;
using AiDotNet.Enums;

namespace AiDotNet.DecompositionMethods.MatrixDecomposition;

/// <summary>
/// Performs Schur decomposition on a matrix, factoring it into the product of a unitary matrix and an upper triangular matrix.
/// </summary>
/// <typeparam name="T">The numeric type used in the matrix.</typeparam>
/// <remarks>
/// <para>
/// Schur decomposition factors a matrix A into the product A = USU*, where U is a unitary matrix
/// and S is an upper triangular matrix. This decomposition is particularly useful for computing
/// eigenvalues and for analyzing the properties of linear transformations.
/// </para>
/// <para>
/// <b>For Beginners:</b> Schur decomposition breaks down a complex matrix into simpler parts that are easier to work with.
/// It's like factoring a number (e.g., 12 = 3 * 4), but for matrices. The decomposition produces two matrices:
/// a unitary matrix (which preserves lengths and angles) and an upper triangular matrix (which has zeros below the diagonal).
/// This makes many calculations much simpler.
/// </para>
/// <para>
/// Real-world applications:
/// - Computing eigenvalues and eigenvectors efficiently
/// - Solving differential equations in engineering
/// - Control theory and system stability analysis
/// </para>
/// </remarks>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.Statistical)]
[ModelTask(ModelTask.DimensionalityReduction)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Matrix<>), typeof(Matrix<>))]
[ResearchPaper("Matrix Computations", "https://doi.org/10.56021/9781421407944")]
public class SchurDecomposition<T> : MatrixDecompositionBase<T>
{
    /// <summary>
    /// Gets the upper triangular Schur matrix (S) from the decomposition.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This is the triangular matrix that has all its non-zero elements on or above the diagonal.
    /// It's easier to work with than the original matrix for many calculations.
    /// </para>
    /// <para>
    /// This is the real Schur form, as SciPy's <c>schur</c> returns it: each pair of complex eigenvalues takes a 2x2 block
    /// on the diagonal, so one entry below the diagonal is not zero there.
    /// </para>
    /// </remarks>
    public Matrix<T> SchurMatrix { get; private set; } = new Matrix<T>(0, 0);

    /// <summary>
    /// Gets the unitary matrix (U) from the decomposition.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> A unitary matrix preserves the length of vectors and the angles between them.
    /// When you multiply a vector by a unitary matrix, the result has the same length as the original vector.
    /// </para>
    /// </remarks>
    public Matrix<T> UnitaryMatrix { get; private set; } = new Matrix<T>(0, 0);

    /// <summary>
    /// Gets the real parts of the eigenvalues, in the order of the diagonal of <see cref="SchurMatrix"/>.
    /// </summary>
    public Vector<T> EigenValuesReal { get; private set; } = new Vector<T>(0);

    /// <summary>
    /// Gets the imaginary parts of the eigenvalues. A complex pair takes two neighbouring places, the positive one first.
    /// </summary>
    public Vector<T> EigenValuesImaginary { get; private set; } = new Vector<T>(0);

    private double[] _schur = Array.Empty<double>();

    /// <summary>
    /// Initializes a new instance of the SchurDecomposition class.
    /// </summary>
    /// <param name="matrix">The matrix to decompose.</param>
    public SchurDecomposition(Matrix<T> matrix)
        : base(matrix)
    {

        Decompose();
    }

    /// <summary>
    /// Performs the Schur decomposition.
    /// </summary>
    protected override void Decompose()
    {
        RefuseIntegralElements("Schur decomposition");
        ValidateMatrix(A, requireSquare: true);
        int n = A.Rows;
        _schur = n == 0 ? Array.Empty<double>() : ToColumnMajor(Tensor<T>.FromMatrix(A));
        double[] q = DenseSchur.Hessenberg(_schur, n);
        var (real, imaginary) = DenseSchur.RealSchur(_schur, q, n);
        SchurMatrix = MatrixFromColumnMajor(_schur, n, n);
        UnitaryMatrix = MatrixFromColumnMajor(q, n, n);
        EigenValuesReal = VectorFromDoubles(real);
        EigenValuesImaginary = VectorFromDoubles(imaginary);
    }

    /// <summary>
    /// Solves a system of linear equations Ax = b using the Schur decomposition.
    /// </summary>
    /// <param name="b">The right-hand side vector of the equation.</param>
    /// <returns>The solution vector x.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This method finds the solution to a system of equations represented by Ax = b,
    /// where A is the original matrix, x is the unknown vector we're solving for, and b is a known vector.
    /// It uses the Schur decomposition A = Q*T*Q^H to break this problem into simpler steps.
    /// </para>
    /// <para>
    /// The method works by:
    /// 1. Transforming b to Schur coordinates: b' = Q^H * b
    /// 2. Solving the system T*y = b' using LU decomposition (robust for general Schur forms)
    /// 3. Transforming back to original coordinates: x = Q * y
    /// </para>
    /// </remarks>
    public override Vector<T> Solve(Vector<T> b)
    {
        Guard.NotNull(b);
        if (b.Length != A.Rows)
        {
            throw new ArgumentException(
                $"The right-hand side has {b.Length} entries; the matrix has {A.Rows} rows.", nameof(b));
        }

        if (b.Length == 0)
        {
            return new Vector<T>(0);
        }

        // A = U S U^T, so x = U S^-1 U^T b.
        double[] y = ToDoubles(UnitaryMatrix.Transpose().Multiply(b));
        DenseSchur.SolveQuasiTriangular(_schur, y.Length, y);
        return UnitaryMatrix.Multiply(VectorFromDoubles(y));
    }
}
