using System.Runtime.CompilerServices;
using AiDotNet.Attributes;
using AiDotNet.Enums;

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
        ValidateSymmetricMatrix(A, "Tridiagonal decomposition", "matrix");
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
        if (typeof(T) == typeof(double))
        {
            int n = matrix.Rows;
            var span = Unsafe.As<Matrix<T>, Matrix<double>>(ref matrix).AsWritableSpan();
            for (int i = 0; i < n; i++)
            {
                int rowOff = i * n;
                int leftEnd = i - 1;
                if (leftEnd > 0)
                {
                    span.Slice(rowOff, leftEnd).Clear();
                }
                int rightStart = i + 2;
                if (rightStart < n)
                {
                    span.Slice(rowOff + rightStart, n - rightStart).Clear();
                }
            }
            return matrix;
        }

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
        if (typeof(T) == typeof(double))
        {
            return SolveDouble(b);
        }

        // Solve Tx = Q^T b
        Vector<T> y = QMatrix.Transpose().Multiply(b);
        Vector<T> x = SolveTridiagonal(y);

        return x;
    }

    private Vector<T> SolveDouble(Vector<T> b)
    {
        int n = TMatrix.Rows;
        var result = new Vector<T>(n);
        if (n == 0)
        {
            return result;
        }

        var qMat = QMatrix;
        var tMat = TMatrix;
        var qSpan = Unsafe.As<Matrix<T>, Matrix<double>>(ref qMat).AsSpan();
        var tSpan = Unsafe.As<Matrix<T>, Matrix<double>>(ref tMat).AsSpan();
        var bSpan = Unsafe.As<Vector<T>, Vector<double>>(ref b).AsSpan();
        var xSpan = Unsafe.As<Vector<T>, Vector<double>>(ref result).AsWritableSpan();

        // Compute y = Q^T * b directly into xSpan without transposing Q
        for (int i = 0; i < n; i++)
        {
            double bi = bSpan[i];
            if (bi != 0.0)
            {
                AxpyDouble(xSpan, qSpan.Slice(i * n, n), bi);
            }
        }

        // Solve tridiagonal system T * x = y in-place using Thomas algorithm
        const int maxStackAllocSize = 256;
        double[]? dArr = n > maxStackAllocSize ? new double[n] : null;
        Span<double> d = dArr is not null ? dArr : stackalloc double[n];

        d[0] = tSpan[0];
        for (int i = 1; i < n; i++)
        {
            double m = tSpan[i * n + (i - 1)] / d[i - 1];
            d[i] = tSpan[i * n + i] - m * tSpan[(i - 1) * n + i];
            xSpan[i] -= m * xSpan[i - 1];
        }

        xSpan[n - 1] /= d[n - 1];
        for (int i = n - 2; i >= 0; i--)
        {
            xSpan[i] = (xSpan[i] - tSpan[i * n + (i + 1)] * xSpan[i + 1]) / d[i];
        }

        return result;
    }

    /// <summary>
    /// Solves a tridiagonal linear system of equations Tx = b.
    /// </summary>
    /// <param name="b">The right-hand side vector</param>
    /// <returns>The solution vector x</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This method efficiently solves equations where T is a tridiagonal matrix
    /// (a matrix with non-zero values only on the main diagonal and the diagonals directly above and below it).
    /// It uses a technique called the Thomas algorithm, which is much faster than general equation-solving
    /// methods. Think of it like taking a shortcut when solving a maze because you know a special property
    /// about the maze's structure.
    /// </para>
    /// </remarks>
    private Vector<T> SolveTridiagonal(Vector<T> b)
    {
        int n = TMatrix.Rows;
        if (n == 0)
        {
            return new Vector<T>(0);
        }

        if (b.Length != n)
        {
            throw new ArgumentException($"Vector length ({b.Length}) must match matrix dimension ({n}).", nameof(b));
        }

        if (typeof(T) == typeof(double))
        {
            return SolveTridiagonalDouble(b, n);
        }

        if (typeof(T) == typeof(float))
        {
            return SolveTridiagonalFloat(b, n);
        }

        return LinalgDispatch<T>.Solve(
            Tensor<T>.FromMatrix(TMatrix),
            Tensor<T>.FromVector(b, new[] { n, 1 })).Reshape(new[] { n }).ToVector();
    }

    private Vector<T> SolveTridiagonalDouble(Vector<T> b, int n)
    {
        var result = new Vector<T>(n);
        var tMat = TMatrix;
        var tSpan = Unsafe.As<Matrix<T>, Matrix<double>>(ref tMat).AsSpan();
        var bSpan = Unsafe.As<Vector<T>, Vector<double>>(ref b).AsSpan();
        var xSpan = Unsafe.As<Vector<T>, Vector<double>>(ref result).AsWritableSpan();
        bSpan.CopyTo(xSpan);

        const int maxStackAllocSize = 256;
        double[]? dArr = n > maxStackAllocSize ? new double[n] : null;
        Span<double> d = dArr is not null ? dArr : stackalloc double[n];

        // Forward elimination
        d[0] = tSpan[0];
        for (int i = 1; i < n; i++)
        {
            double m = tSpan[i * n + (i - 1)] / d[i - 1];
            d[i] = tSpan[i * n + i] - m * tSpan[(i - 1) * n + i];
            xSpan[i] -= m * xSpan[i - 1];
        }

        // Back substitution
        xSpan[n - 1] /= d[n - 1];
        for (int i = n - 2; i >= 0; i--)
        {
            xSpan[i] = (xSpan[i] - tSpan[i * n + (i + 1)] * xSpan[i + 1]) / d[i];
        }

        return result;
    }

    private Vector<T> SolveTridiagonalFloat(Vector<T> b, int n)
    {
        var result = new Vector<T>(n);
        var tMat = TMatrix;
        var tSpan = Unsafe.As<Matrix<T>, Matrix<float>>(ref tMat).AsSpan();
        var bSpan = Unsafe.As<Vector<T>, Vector<float>>(ref b).AsSpan();
        var xSpan = Unsafe.As<Vector<T>, Vector<float>>(ref result).AsWritableSpan();
        bSpan.CopyTo(xSpan);

        const int maxStackAllocSize = 256;
        float[]? dArr = n > maxStackAllocSize ? new float[n] : null;
        Span<float> d = dArr is not null ? dArr : stackalloc float[n];

        // Forward elimination
        d[0] = tSpan[0];
        for (int i = 1; i < n; i++)
        {
            float m = tSpan[i * n + (i - 1)] / d[i - 1];
            d[i] = tSpan[i * n + i] - m * tSpan[(i - 1) * n + i];
            xSpan[i] -= m * xSpan[i - 1];
        }

        // Back substitution
        xSpan[n - 1] /= d[n - 1];
        for (int i = n - 2; i >= 0; i--)
        {
            xSpan[i] = (xSpan[i] - tSpan[i * n + (i + 1)] * xSpan[i + 1]) / d[i];
        }

        return result;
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
        // Invert T
        Matrix<T> invT = InvertTridiagonal();

        // Compute Q * invT * Q^T
        return QMatrix.Multiply(invT).Multiply(QMatrix.Transpose());
    }

    /// <summary>
    /// Calculates the inverse of the tridiagonal matrix T.
    /// </summary>
    /// <returns>The inverse of the tridiagonal matrix T</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This method finds the inverse of the tridiagonal matrix by solving
    /// multiple equation systems. Each column of the inverse is found by solving the system
    /// Tx = e_j, where e_j is a vector with 1 in position j and 0 elsewhere. This approach
    /// is more efficient than general matrix inversion methods because it takes advantage of
    /// the tridiagonal structure.
    /// </para>
    /// </remarks>
    private Matrix<T> InvertTridiagonal()
    {
        int n = TMatrix.Rows;
        Matrix<T> inv = new(n, n);

        for (int j = 0; j < n; j++)
        {
            Vector<T> e = Vector<T>.CreateStandardBasis(n, j);
            inv.SetColumn(j, SolveTridiagonal(e));
        }

        return inv;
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
