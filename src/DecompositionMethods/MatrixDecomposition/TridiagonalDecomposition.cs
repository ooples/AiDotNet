using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Exceptions;

namespace AiDotNet.DecompositionMethods.MatrixDecomposition;

/// <summary>
/// Represents a tridiagonal decomposition of a matrix, which decomposes a matrix A into Q*T*Q^T,
/// where Q is orthogonal and T is tridiagonal.
/// </summary>
/// <typeparam name="T">The numeric type used in the matrix</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> A tridiagonal matrix is a special type of matrix where non-zero elements
/// can only appear on the main diagonal and the diagonals directly above and below it.
/// This decomposition transforms a complex matrix into this simpler form, making many
/// calculations much faster and more efficient.
/// </para>
/// </remarks>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.Statistical)]
[ModelTask(ModelTask.DimensionalityReduction)]
[ModelComplexity(ModelComplexity.Low)]
[ModelInput(typeof(Matrix<>), typeof(Matrix<>))]
[ResearchPaper("Matrix Computations", "https://doi.org/10.56021/9781421407944")]
public class TridiagonalDecomposition<T> : MatrixDecompositionBase<T>
{
    /// <summary>
    /// Gets the orthogonal matrix Q in the decomposition A = Q*T*Q^T.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> An orthogonal matrix has the special property that when multiplied by its
    /// transpose, it gives the identity matrix (like multiplying a number by its reciprocal gives 1).
    /// This property makes orthogonal matrices very useful in many calculations.
    /// </para>
    /// </remarks>
    public Matrix<T> QMatrix { get; private set; } = new Matrix<T>(0, 0);

    /// <summary>
    /// Gets the tridiagonal matrix T in the decomposition A = Q*T*Q^T.
    /// </summary>
    public Matrix<T> TMatrix { get; private set; } = new Matrix<T>(0, 0);

    private readonly TridiagonalAlgorithmType _algorithm;

    /// <summary>
    /// Initializes a new instance of the TridiagonalDecomposition class.
    /// </summary>
    /// <param name="matrix">The matrix to decompose</param>
    /// <param name="algorithm">The algorithm to use for decomposition (default is Householder)</param>
    public TridiagonalDecomposition(Matrix<T> matrix, TridiagonalAlgorithmType algorithm = TridiagonalAlgorithmType.Householder)
        : base(matrix)
    {
        if (matrix.Rows != matrix.Columns)
        {
            throw new ArgumentException("Tridiagonal decomposition requires a square matrix.", nameof(matrix));
        }

        _algorithm = algorithm;

        Decompose();
    }

    /// <summary>
    /// Performs the tridiagonal decomposition.
    /// </summary>
    /// <exception cref="ArgumentException">Thrown when the matrix is not symmetric.</exception>
    /// <remarks>
    /// An orthogonal similarity reduces a matrix to tridiagonal form only when it is symmetric; for
    /// general input the reduction is upper Hessenberg, and dropping its upper band would lose data.
    /// </remarks>
    protected override void Decompose()
    {
        ValidateSymmetric(Tensor<T>.FromMatrix(A), "Tridiagonal decomposition", "matrix");
        ComputeDecomposition(_algorithm);
    }

    /// <summary>
    /// Computes the tridiagonal decomposition using the specified algorithm.
    /// </summary>
    /// <param name="algorithm">The algorithm to use for decomposition</param>
    /// <exception cref="ArgumentException">Thrown when an unsupported algorithm is specified</exception>
    private void ComputeDecomposition(TridiagonalAlgorithmType algorithm)
    {
        switch (algorithm)
        {
            case TridiagonalAlgorithmType.Householder:
                DecomposeHouseholder();
                break;
            case TridiagonalAlgorithmType.Givens:
                DecomposeGivens();
                break;
            case TridiagonalAlgorithmType.Lanczos:
                DecomposeLanczos();
                break;
            default:
                throw new ArgumentException("Unsupported Tridiagonal decomposition algorithm.");
        }
    }

    /// <summary>
    /// Performs tridiagonal decomposition using the Householder algorithm.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> The Householder algorithm uses special reflections (like mirrors) to
    /// transform the matrix step by step into a tridiagonal form. It's one of the most stable
    /// and widely used methods for this type of decomposition.
    /// </para>
    /// </remarks>
    private void DecomposeHouseholder()
    {
        var (t, q) = ReduceByHouseholderSimilarity(A);
        QMatrix = q;
        TMatrix = KeepTridiagonalBand(t);
    }

    /// <summary>Zeroes every entry with |i - j| &gt; 1 (rounding residue of the reduction).</summary>
    private Matrix<T> KeepTridiagonalBand(Matrix<T> matrix)
    {
        return Engine.TensorTriu(Engine.TensorTril(Tensor<T>.FromMatrix(matrix), 1), -1).ToMatrix();
    }

    /// <summary>
    /// Performs tridiagonal decomposition with a non-negative subdiagonal (the Givens option).
    /// </summary>
    /// <remarks>
    /// <para>
    /// Rotation-based reduction with Q e1 = e1 leaves r = sqrt(a^2 + b^2) &gt;= 0 on the subdiagonal. By the
    /// implicit-Q theorem that result equals the Householder reduction rescaled to non-negative
    /// subdiagonal signs, which is how it is computed: a dense O(n^3) Householder reduction, not one
    /// rotation per element. <see cref="TridiagonalAlgorithmType.Givens"/> and
    /// <see cref="TridiagonalAlgorithmType.Lanczos"/> are aliases and return the same factors.
    /// </para>
    /// <para>
    /// <b>For Beginners:</b> Givens rotations turn the matrix into tridiagonal form; this option gives
    /// the same Q and T those rotations would produce.
    /// </para>
    /// </remarks>
    private void DecomposeGivens()
    {
        // Givens rotations in the (i+1, j) planes perform the same orthogonal reduction with
        // Q e1 = e1 and leave r = sqrt(a^2 + b^2) >= 0 on the subdiagonal.
        var (t, q) = ReduceByHouseholderSimilarity(A);
        (t, q) = NormalizeSubdiagonalSigns(t, q);
        QMatrix = q;
        TMatrix = KeepTridiagonalBand(t);
    }

    /// <summary>
    /// Performs tridiagonal decomposition with a non-negative subdiagonal (the Lanczos option).
    /// </summary>
    /// <remarks>
    /// <para>
    /// Lanczos from q1 = e1 with full re-orthogonalization yields the same Q and T as the Givens
    /// option (beta = ||w|| &gt;= 0 on the off-diagonals), so this option is an alias of
    /// <see cref="TridiagonalAlgorithmType.Givens"/>. It runs the same dense O(n^3) Householder
    /// reduction and gives no speed advantage for sparse matrices.
    /// </para>
    /// <para>
    /// <b>For Beginners:</b> Lanczos builds the tridiagonal matrix step by step; this option returns
    /// the result that process produces, computed with a dense reduction.
    /// </para>
    /// </remarks>
    private void DecomposeLanczos()
    {
        // Lanczos from q1 = e1 with full re-orthogonalization builds the same Q (Q e1 = e1) and a
        // tridiagonal T with beta = ‖w‖ >= 0 on the off-diagonals.
        var (t, q) = ReduceByHouseholderSimilarity(A);
        (t, q) = NormalizeSubdiagonalSigns(t, q);
        QMatrix = q;
        TMatrix = KeepTridiagonalBand(t);
    }

    /// <summary>
    /// Solves the linear system Ax = b using the tridiagonal decomposition.
    /// </summary>
    /// <param name="b">The right-hand side vector</param>
    /// <returns>The solution vector x</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This method finds the values of x in the equation Ax = b.
    /// Think of it like solving for x in the equation 3x = 6 (where x = 2),
    /// but with matrices instead of simple numbers. Using the decomposition makes
    /// this process much more efficient than directly solving the original system.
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

        if (b.Length == 0)
        {
            return new Vector<T>(0);
        }

        // A = Q T Q^T, so x = Q T^-1 Q^T b.
        return QMatrix.Multiply(SolveTridiagonal(QMatrix.Transpose().Multiply(b)));
    }

    /// <summary>
    /// Solves T y = b by elimination with row exchanges (LAPACK's gtsv), in double precision.
    /// </summary>
    /// <param name="b">The right-hand side.</param>
    /// <returns>The solution y.</returns>
    /// <exception cref="MatrixFactorizationException">Thrown when the matrix is singular.</exception>
    private Vector<T> SolveTridiagonal(Vector<T> b)
    {
        int n = TMatrix.Rows;
        double[] y = ToDoubles(Tensor<T>.FromVector(b));
        double[] diagonal = Band(0);
        double[] lower = n > 1 ? Band(-1) : Array.Empty<double>();
        double[] upper = n > 1 ? Band(1) : Array.Empty<double>();
        var second = new double[n];

        for (int i = 0; i < n - 1; i++)
        {
            if (Math.Abs(diagonal[i]) >= Math.Abs(lower[i]))
            {
                if (diagonal[i] == 0.0)
                {
                    break;
                }

                double factor = lower[i] / diagonal[i];
                diagonal[i + 1] -= factor * upper[i];
                y[i + 1] -= factor * y[i];
            }
            else
            {
                // Row i + 1 has the larger pivot: exchange the rows, which adds a second superdiagonal.
                double factor = diagonal[i] / lower[i];
                diagonal[i] = lower[i];
                double next = diagonal[i + 1];
                diagonal[i + 1] = upper[i] - factor * next;
                if (i < n - 2)
                {
                    second[i] = upper[i + 1];
                    upper[i + 1] = -factor * second[i];
                }

                upper[i] = next;
                (y[i], y[i + 1]) = (y[i + 1], y[i] - factor * y[i + 1]);
            }
        }

        for (int i = n - 1; i >= 0; i--)
        {
            if (diagonal[i] == 0.0)
            {
                throw new MatrixFactorizationException("The matrix is singular, so the system has no unique solution.");
            }

            double rest = y[i];
            if (i < n - 1)
            {
                rest -= upper[i] * y[i + 1];
            }

            if (i < n - 2)
            {
                rest -= second[i] * y[i + 2];
            }

            y[i] = rest / diagonal[i];
        }

        return new Tensor<double>(y, new[] { n }).Cast<T>().ToVector();
    }

    private double[] Band(int offset)
        => ToDoubles(LinalgDispatch<T>.Diagonal(Tensor<T>.FromMatrix(TMatrix), offset));

    private static double[] ToDoubles(Tensor<T> values)
    {
        var doubles = values.Cast<double>();
        var copy = new double[doubles.Length];
        doubles.AsSpan().CopyTo(copy);
        return copy;
    }

    /// <summary>
    /// Calculates the inverse of the original matrix A using the tridiagonal decomposition.
    /// </summary>
    /// <returns>The inverse of matrix A</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> The inverse of a matrix is like the reciprocal of a number. Just as 1/3 is the
    /// reciprocal of 3 (because 3 * 1/3 = 1), the inverse of a matrix A is another matrix that,
    /// when multiplied by A, gives the identity matrix (the matrix equivalent of the number 1).
    /// Finding the inverse is useful for solving multiple systems of equations with the same coefficient matrix.
    /// </para>
    /// </remarks>
    public override Matrix<T> Invert()
    {
        return base.Invert();
    }

    /// <summary>
    /// Returns the matrices Q and T from the decomposition A = Q*T*Q^T.
    /// </summary>
    /// <returns>A tuple containing the orthogonal matrix Q and the tridiagonal matrix T</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This method gives you access to the two key components of the tridiagonal
    /// decomposition: the orthogonal matrix Q and the tridiagonal matrix T. These matrices can be
    /// used for various calculations like solving equations, finding eigenvalues, or further
    /// analysis of the original matrix A.
    /// </para>
    /// </remarks>
    public (Matrix<T> QMatrix, Matrix<T> TMatrix) GetFactors()
    {
        return (QMatrix, TMatrix);
    }
}
