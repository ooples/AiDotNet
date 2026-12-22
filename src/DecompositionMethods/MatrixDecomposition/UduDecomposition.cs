using AiDotNet.Attributes;
using AiDotNet.Enums;

namespace AiDotNet.DecompositionMethods.MatrixDecomposition;

/// <summary>
/// Represents a UDU' decomposition of a matrix, which factorizes a symmetric matrix A into U*D*U',
/// where U is an upper triangular matrix with ones on the diagonal, D is a diagonal matrix,
/// and U' is the transpose of U.
/// </summary>
/// <typeparam name="T">The numeric type used in the matrix (e.g., double, float)</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> UDU' decomposition is a way to break down a complex matrix into simpler parts.
/// Think of it like factoring a number (e.g., 12 = 3 * 4). This decomposition is particularly
/// useful for solving systems of linear equations and for numerical stability in calculations.
/// </para>
/// </remarks>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.Statistical)]
[ModelTask(ModelTask.DimensionalityReduction)]
[ModelComplexity(ModelComplexity.Low)]
[ModelInput(typeof(Matrix<>), typeof(Matrix<>))]
[ResearchPaper("Matrix Computations", "https://doi.org/10.56021/9781421407944")]
public class UduDecomposition<T> : MatrixDecompositionBase<T>
{
    /// <summary>
    /// Gets the upper triangular matrix U from the decomposition.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> An upper triangular matrix has non-zero values only on and above the main diagonal
    /// (the diagonal from top-left to bottom-right). All values below this diagonal are zero.
    /// </para>
    /// </remarks>
    public Matrix<T> U { get; private set; } = new Matrix<T>(0, 0);

    /// <summary>
    /// Gets the diagonal matrix D represented as a vector of its diagonal elements.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> A diagonal matrix has non-zero values only along its main diagonal.
    /// We store it as a vector to save memory since all other values are zero.
    /// </para>
    /// </remarks>
    public Vector<T> D { get; private set; } = new Vector<T>(0);

    private double[] _reversed = Array.Empty<double>();
    private double[] _diagonal = Array.Empty<double>();

    /// <summary>
    /// Initializes a new instance of the UduDecomposition class and performs the decomposition.
    /// </summary>
    /// <param name="matrix">The matrix to decompose</param>
    /// <exception cref="ArgumentException">Thrown when the matrix is not square</exception>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This constructor takes your original matrix and immediately breaks it down
    /// into the U and D components.
    /// </para>
    /// </remarks>
    public UduDecomposition(Matrix<T> matrix)
        : base(matrix)
    {
        if (!matrix.IsSquareMatrix())
            throw new ArgumentException("Matrix must be square for UDU decomposition.");

        Decompose();
    }

    /// <summary>
    /// Performs the UDU' decomposition.
    /// </summary>
    protected override void Decompose()
    {
        RefuseIntegralElements("UDU decomposition");
        var a = Tensor<T>.FromMatrix(A);
        ValidateSymmetric(a, "UDU decomposition", "matrix");

        // Reversing the order of rows and columns turns A = U D U^T into an LDL^T factorization.
        int n = A.Rows;
        _reversed = n == 0 ? Array.Empty<double>() : ToColumnMajor(a);
        Array.Reverse(_reversed);
        _diagonal = DenseLdl.Factor(_reversed, n);

        U = MatrixFromColumnMajor(Reversed(_reversed), n, n);
        D = VectorFromDoubles(Reversed(_diagonal));
    }

    private static double[] Reversed(double[] values)
    {
        var copy = (double[])values.Clone();
        Array.Reverse(copy);
        return copy;
    }

    /// <summary>
    /// Solves the linear system Ax = b using the UDU' decomposition.
    /// </summary>
    /// <param name="b">The right-hand side vector</param>
    /// <returns>The solution vector x</returns>
    /// <exception cref="ArgumentException">Thrown when the length of vector b doesn't match the matrix dimensions</exception>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This method finds the values of x in the equation Ax = b.
    /// Think of it like solving for x in the equation 3x = 6 (where x = 2),
    /// but with matrices instead of simple numbers. The decomposition makes
    /// this process more efficient by breaking it into three simpler steps:
    /// forward substitution, diagonal scaling, and backward substitution.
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

        double[] x = Reversed(ToDoubles(b));
        DenseLdl.SolveLower(_reversed, x.Length, x);
        DenseLdl.SolveDiagonal(_diagonal, Array.Empty<double>(), x);
        DenseLdl.SolveLowerTransposed(_reversed, x.Length, x);
        return VectorFromDoubles(Reversed(x));
    }

    /// <summary>
    /// Returns the U and D factors from the UDU' decomposition.
    /// </summary>
    /// <returns>A tuple containing the U matrix and D vector that represent the decomposition factors</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This method gives you direct access to the two main components of the decomposition:
    /// the U matrix and the D vector. These are the "building blocks" that, when combined properly,
    /// can reconstruct your original matrix. Think of it like getting the individual ingredients
    /// that went into making a cake. You might need these separate components for further
    /// mathematical operations or to better understand the structure of your original matrix.
    /// </para>
    /// </remarks>
    public (Matrix<T> U, Vector<T> D) GetFactors()
    {
        return (U, D);
    }
}
