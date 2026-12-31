using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Tensors.Helpers;

namespace AiDotNet.DecompositionMethods.MatrixDecomposition;

/// <summary>
/// Implements the Bidiagonal Decomposition of a matrix, which factors a matrix into U*B*V^T,
/// where U and V are orthogonal matrices and B is a bidiagonal matrix.
/// </summary>
/// <typeparam name="T">The numeric type used in the matrix (e.g., double, float).</typeparam>
/// <remarks>
/// <para>
/// Bidiagonal decomposition transforms a matrix A into the form A = U*B*V^T, where:
/// - U is an orthogonal matrix (left singular vectors)
/// - B is a bidiagonal matrix (non-zero elements only on main diagonal and superdiagonal)
/// - V^T is the transpose of an orthogonal matrix (right singular vectors)
/// </para>
/// <para>
/// <b>For Beginners:</b> Bidiagonal decomposition is like organizing a complex matrix into a simpler form
/// that's easier to work with. Think of it like arranging books on a shelf: instead of having them scattered,
/// you organize them so most spaces are empty (zeros) and important information (non-zero values) is concentrated
/// in just two lines. This makes many calculations much faster and more efficient, especially when computing
/// singular values or solving systems of equations.
/// </para>
/// <para>
/// Common applications include:
/// <list type="bullet">
/// <item>Computing Singular Value Decomposition (SVD)</item>
/// <item>Solving least squares problems</item>
/// <item>Computing eigenvalues of symmetric matrices</item>
/// <item>Data compression and dimensionality reduction</item>
/// </list>
/// </para>
/// </remarks>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.Statistical)]
[ModelTask(ModelTask.DimensionalityReduction)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Matrix<>), typeof(Matrix<>))]
[ResearchPaper("Matrix Computations", "https://doi.org/10.56021/9781421407944")]
public class BidiagonalDecomposition<T> : MatrixDecompositionBase<T>
{
    /// <summary>
    /// Gets the left orthogonal matrix in the decomposition.
    /// </summary>
    /// <remarks>
    /// <b>For Beginners:</b> This matrix helps transform the original matrix's columns.
    /// It represents how the original data is rotated or reflected in the column space.
    /// </remarks>
    public Matrix<T> U { get; private set; }

    /// <summary>
    /// Gets the bidiagonal matrix in the decomposition.
    /// </summary>
    /// <remarks>
    /// <b>For Beginners:</b> A bidiagonal matrix is a special matrix where non-zero values appear only
    /// on the main diagonal and the diagonal immediately above it (called the superdiagonal).
    /// All other elements are zero, making computations much more efficient.
    /// </remarks>
    public Matrix<T> B { get; private set; }

    /// <summary>
    /// Gets the right orthogonal matrix in the decomposition.
    /// </summary>
    /// <remarks>
    /// <b>For Beginners:</b> This matrix helps transform the original matrix's rows.
    /// It represents how the original data is rotated or reflected in the row space.
    /// </remarks>
    public Matrix<T> V { get; private set; }

    private BidiagonalAlgorithmType _algorithm;

    /// <summary>
    /// Creates a new bidiagonal decomposition of the specified matrix.
    /// </summary>
    /// <param name="matrix">The matrix to decompose.</param>
    /// <param name="algorithm">The algorithm to use for decomposition (default is Householder).</param>
    /// <remarks>
    /// <para>
    /// Bidiagonal decomposition breaks down a matrix A into three simpler matrices: U, B, and V,
    /// where A = U*B*V^T. This makes many matrix operations easier to perform.
    /// </para>
    /// <para>
    /// <b>For Beginners:</b> This constructor takes your original matrix and breaks it down into simpler
    /// components using the specified algorithm. The Householder algorithm (default) is generally the most
    /// stable and efficient method for most matrices.
    /// </para>
    /// </remarks>
    public BidiagonalDecomposition(Matrix<T> matrix, BidiagonalAlgorithmType algorithm = BidiagonalAlgorithmType.Householder)
        : base(matrix)
    {
        _algorithm = algorithm;
        U = new Matrix<T>(0, 0);
        B = new Matrix<T>(0, 0);
        V = new Matrix<T>(0, 0);
        Decompose();
    }

    /// <summary>
    /// Performs the bidiagonal decomposition.
    /// </summary>
    protected override void Decompose()
    {
        ComputeDecomposition(_algorithm);
    }

    /// <summary>
    /// Performs the bidiagonal decomposition using the specified algorithm.
    /// </summary>
    /// <param name="algorithm">The algorithm to use for decomposition.</param>
    /// <exception cref="ArgumentException">Thrown when an unsupported algorithm is specified.</exception>
    /// <remarks>
    /// Different algorithms have different performance characteristics and numerical stability.
    /// Householder is generally the most stable and commonly used method.
    /// </remarks>
    public void Decompose(BidiagonalAlgorithmType algorithm = BidiagonalAlgorithmType.Householder)
    {
        _algorithm = algorithm;
        ComputeDecomposition(algorithm);
    }

    /// <summary>
    /// Performs the actual decomposition computation using the specified algorithm.
    /// </summary>
    /// <param name="algorithm">The algorithm to use for decomposition.</param>
    /// <exception cref="ArgumentException">Thrown when an unsupported algorithm is specified.</exception>
    private void ComputeDecomposition(BidiagonalAlgorithmType algorithm)
    {
        switch (algorithm)
        {
            case BidiagonalAlgorithmType.Householder:
                DecomposeHouseholder();
                break;
            case BidiagonalAlgorithmType.Givens:
                DecomposeGivens();
                break;
            case BidiagonalAlgorithmType.Lanczos:
                DecomposeLanczos();
                break;
            default:
                throw new ArgumentException("Unsupported Bidiagonal decomposition algorithm.");
        }
    }

    /// <summary>
    /// Performs bidiagonal decomposition using Householder reflections.
    /// </summary>
    /// <remarks>
    /// <para>
    /// Householder reflections are a way to transform vectors by reflecting them across a plane.
    /// This method is numerically stable and commonly used for matrix decompositions.
    /// </para>
    /// <para>
    /// The work is done in double on flat arrays, and each reflector <c>I - 2 h h'</c> is applied in place as a
    /// rank-1 update (<c>X - 2 h (h' X)</c> or <c>X - 2 (X h) h'</c>): O(m^2 d) time for an m x d matrix and no memory
    /// beyond the factors. Forming each reflector as a dense (m - k) x (m - k) matrix and multiplying by it cost
    /// O(m^3) time and several m x m temporaries per column: 18.5 GB and 10 s for a 4,000 x 20 least-squares fit
    /// (#2952). The factors are converted to T once at the end.
    /// </para>
    /// </remarks>
    private void DecomposeHouseholder()
    {
        int m = A.Rows;
        int n = A.Columns;
        double[] b;
        if (m * n == 0)
        {
            b = new double[0];
        }
        else if (typeof(T) == typeof(double))
        {
            b = new double[m * n];
            var aRef = A;
            Unsafe.As<Matrix<T>, Matrix<double>>(ref aRef).AsSpan().CopyTo(b);
        }
        else
        {
            b = Tensor<T>.FromMatrix(A).Cast<double>().ToArray();
        }

        double[] u = IdentityArray(m);
        double[] v = IdentityArray(n);
        var h = new double[Math.Max(m, n)];
        var colDots = new double[n];
        int simdWidth = System.Numerics.Vector<double>.Count;

        int minDim = Math.Min(m, n);
        for (int k = 0; k < minDim; k++)
        {
            // Left reflection: zero B[k+1:, k].
            if (k < m - 1 && Reflector(b, k * n + k, m - k, n, h))
            {
                int count = m - k;
                int remCols = n - k;

                // Cache-friendly row-major SIMD left update: colDots[j] = sum_i h[i] * B[k+i, j]
                Array.Clear(colDots, k, remCols);
                for (int i = 0; i < count; i++)
                {
                    double hi = h[i];
                    if (hi == 0.0) continue;
                    int bRow = (k + i) * n + k;
                    int j = 0;
                    if (remCols >= simdWidth)
                    {
                        var vHi = new System.Numerics.Vector<double>(hi);
                        var vDots = MemoryMarshal.Cast<double, System.Numerics.Vector<double>>(colDots.AsSpan(k, remCols));
                        var vB = MemoryMarshal.Cast<double, System.Numerics.Vector<double>>(b.AsSpan(bRow, remCols));
                        for (int vi = 0; vi < vDots.Length; vi++)
                        {
                            vDots[vi] += vHi * vB[vi];
                        }
                        j = vDots.Length * simdWidth;
                    }
                    for (; j < remCols; j++)
                    {
                        colDots[k + j] += hi * b[bRow + j];
                    }
                }

                for (int i = 0; i < count; i++)
                {
                    double hi2 = 2.0 * h[i];
                    if (hi2 == 0.0) continue;
                    int bRow = (k + i) * n + k;
                    int j = 0;
                    if (remCols >= simdWidth)
                    {
                        var vHi2 = new System.Numerics.Vector<double>(hi2);
                        var vDots = MemoryMarshal.Cast<double, System.Numerics.Vector<double>>(colDots.AsSpan(k, remCols));
                        var vB = MemoryMarshal.Cast<double, System.Numerics.Vector<double>>(b.AsSpan(bRow, remCols));
                        for (int vi = 0; vi < vB.Length; vi++)
                        {
                            vB[vi] -= vHi2 * vDots[vi];
                        }
                        j = vB.Length * simdWidth;
                    }
                    for (; j < remCols; j++)
                    {
                        b[bRow + j] -= hi2 * colDots[k + j];
                    }
                }

                // Right update on U: U[:, k:m] -= 2 * (U[:, k:m] * h) * h^T
                ApplyRightHouseholderRows(u, 0, m, m, k, count, h, simdWidth);
            }

            // Right reflection: zero B[k, k+2:].
            if (k < n - 2 && Reflector(b, k * n + k + 1, n - k - 1, 1, h))
            {
                int count = n - k - 1;
                ApplyRightHouseholderRows(b, k, m, n, k + 1, count, h, simdWidth);
                ApplyRightHouseholderRows(v, 0, n, n, k + 1, count, h, simdWidth);
            }
        }

        B = FromDoubles(b, m, n);
        U = FromDoubles(u, m, m);
        V = FromDoubles(v, n, n);
    }

    private static void ApplyRightHouseholderRows(
        double[] mat, int rowStart, int rowEnd, int stride, int colStart, int count, double[] h, int simdWidth)
    {
        var hSpan = h.AsSpan(0, count);
        for (int r = rowStart; r < rowEnd; r++)
        {
            int rowOff = r * stride + colStart;
            var rowSpan = mat.AsSpan(rowOff, count);
            double dot = 0.0;
            int i = 0;
            if (count >= simdWidth)
            {
                var vSum = System.Numerics.Vector<double>.Zero;
                var vRow = MemoryMarshal.Cast<double, System.Numerics.Vector<double>>(rowSpan);
                var vH = MemoryMarshal.Cast<double, System.Numerics.Vector<double>>(hSpan);
                for (int vi = 0; vi < vRow.Length; vi++)
                {
                    vSum += vRow[vi] * vH[vi];
                }
                dot = System.Numerics.Vector.Dot(vSum, System.Numerics.Vector<double>.One);
                i = vRow.Length * simdWidth;
            }
            for (; i < count; i++)
            {
                dot += rowSpan[i] * hSpan[i];
            }

            dot *= 2.0;
            if (dot == 0.0) continue;

            i = 0;
            if (count >= simdWidth)
            {
                var vDot = new System.Numerics.Vector<double>(dot);
                var vRow = MemoryMarshal.Cast<double, System.Numerics.Vector<double>>(rowSpan);
                var vH = MemoryMarshal.Cast<double, System.Numerics.Vector<double>>(hSpan);
                for (int vi = 0; vi < vRow.Length; vi++)
                {
                    vRow[vi] -= vDot * vH[vi];
                }
                i = vRow.Length * simdWidth;
            }
            for (; i < count; i++)
            {
                rowSpan[i] -= dot * hSpan[i];
            }
        }
    }

    /// <summary>
    /// The unit Householder vector that maps the <paramref name="count"/> entries of <paramref name="source"/> from
    /// <paramref name="start"/> (every <paramref name="stride"/>-th) onto the first axis (computed in double, so small
    /// and large entries of narrow types still give an exact unit vector), written into <paramref name="h"/>; false when the entries (or the vector) are numerically zero.
    /// </summary>
    private static bool Reflector(double[] source, int start, int count, int stride, double[] h)
    {
        double sum = 0.0;
        for (int i = 0; i < count; i++)
        {
            double value = source[start + i * stride];
            h[i] = value;
            sum += value * value;
        }

        double norm = Math.Sqrt(sum);
        if (norm < 1e-14 || double.IsNaN(norm)) return false;

        double x0 = h[0];
        h[0] = x0 < 0.0 ? x0 - norm : x0 + norm;
        double vSum = 0.0;
        for (int i = 0; i < count; i++) vSum += h[i] * h[i];
        double vNorm = Math.Sqrt(vSum);
        if (vNorm < 1e-14 || double.IsNaN(vNorm)) return false;

        for (int i = 0; i < count; i++) h[i] /= vNorm;
        return true;
    }

    private static double[] IdentityArray(int size)
    {
        var identity = new double[size * size];
        for (int i = 0; i < size; i++) identity[i * size + i] = 1.0;
        return identity;
    }

    private static Matrix<T> FromDoubles(double[] values, int rows, int columns)
    {
        if (rows * columns == 0)
        {
            return new Matrix<T>(rows, columns);
        }

        if (typeof(T) == typeof(double))
        {
            var mat = new Matrix<T>(rows, columns);
            values.AsSpan(0, rows * columns).CopyTo(Unsafe.As<Matrix<T>, Matrix<double>>(ref mat).AsWritableSpan());
            return mat;
        }

        return new Tensor<double>(values, new[] { rows, columns }).Cast<T>().ToMatrix();
    }

    /// <summary>
    /// Performs bidiagonal decomposition using Givens rotations.
    /// </summary>
    /// <remarks>
    /// Givens rotations are a way to zero out specific elements in a matrix by rotating
    /// two rows or columns. This method is useful for creating bidiagonal matrices.
    /// </remarks>
    private void DecomposeGivens()
    {
        int m = A.Rows;
        int n = A.Columns;
        B = A.Clone();
        U = Matrix<T>.CreateIdentity(m);
        V = Matrix<T>.CreateIdentity(n);

        for (int k = 0; k < Math.Min(m - 1, n); k++)
        {
            for (int i = m - 1; i > k; i--)
            {
                GivensRotation(B, U, i - 1, i, k, k, true);
            }

            if (k < n - 2)
            {
                for (int j = n - 1; j > k + 1; j--)
                {
                    GivensRotation(B, V, k, k, j - 1, j, false);
                }
            }
        }
    }

    /// <summary>
    /// Performs bidiagonal decomposition using the Lanczos algorithm.
    /// </summary>
    /// <remarks>
    /// The Lanczos algorithm is an iterative method that can efficiently compute
    /// partial decompositions of large matrices. It's particularly useful for
    /// sparse matrices (matrices with mostly zero values).
    /// </remarks>
    private void DecomposeLanczos()
    {
        int m = A.Rows;
        int n = A.Columns;
        B = new Matrix<T>(m, n);
        U = new Matrix<T>(m, m);
        V = new Matrix<T>(n, n);

        // Random unit starting vector from a secure source.
        var rand = RandomHelper.CreateSecureRandom();
        Vector<T> v = Matrix<T>.CreateRandom(rand, n, 1).GetColumn(0);
        v = (Vector<T>)Engine.Divide(v, v.Norm());

        Matrix<T> At = A.Transpose();
        Vector<T> previousU = new Vector<T>(m);
        T previousBeta = NumOps.Zero;
        int steps = Math.Min(m, n);
        if (steps > 0)
        {
            V.SetColumn(0, v);
        }

        for (int j = 0; j < steps; j++)
        {
            // Golub-Kahan-Lanczos step (Golub & Van Loan, Alg. 10.4.1):
            //   u_j = A v_j - beta_(j-1) u_(j-1),  alpha_j = ||u_j||
            //   v_(j+1) = A^T u_j - alpha_j v_j,   beta_j = ||v_(j+1)||
            // with full reorthogonalisation against the vectors already accepted.
            Vector<T> u = A.Multiply(v).Subtract(previousU.Multiply(previousBeta));
            if (j > 0)
            {
                Matrix<T> acceptedU = U.GetSubMatrix(0, 0, m, j);
                u = u.Subtract(acceptedU.Multiply(acceptedU.Transpose().Multiply(u)));
            }

            T alpha = u.Norm();
            u = (Vector<T>)Engine.Divide(u, alpha);
            B.SetSubMatrix(j, j, ScalarBlock(alpha));
            U.SetColumn(j, u);

            if (j < n - 1)
            {
                Vector<T> next = At.Multiply(u).Subtract(v.Multiply(alpha));
                Matrix<T> acceptedV = V.GetSubMatrix(0, 0, n, j + 1);
                next = next.Subtract(acceptedV.Multiply(acceptedV.Transpose().Multiply(next)));
                T beta = next.Norm();
                v = (Vector<T>)Engine.Divide(next, beta);
                B.SetSubMatrix(j, j + 1, ScalarBlock(beta));
                V.SetColumn(j + 1, v);
                previousBeta = beta;
            }

            previousU = u;
        }
    }

    /// <summary>A 1 x 1 matrix holding <paramref name="value"/>, for writing one entry of B with SetSubMatrix.</summary>
    private static Matrix<T> ScalarBlock(T value)
    {
        return Tensor<T>.FromScalar(value).Reshape(new[] { 1, 1 }).ToMatrix();
    }

    /// <summary>
    /// Solves the linear system Ax = b using the bidiagonal decomposition.
    /// </summary>
    /// <param name="b">The right-hand side vector of the equation Ax = b.</param>
    /// <returns>The solution vector x.</returns>
    /// <exception cref="ArgumentException">Thrown when the length of vector b doesn't match the number of rows in matrix A.</exception>
    /// <remarks>
    /// <para>
    /// This method uses the decomposition to efficiently solve the system without
    /// directly inverting the matrix, which is more numerically stable.
    /// </para>
    /// <para>
    /// <b>For Beginners:</b> This finds the values of x that satisfy Ax = b. Using the bidiagonal
    /// decomposition makes this much faster than directly solving the original equation, especially
    /// for large matrices. It's like solving a puzzle by first organizing the pieces into groups.
    /// </para>
    /// </remarks>
    public override Vector<T> Solve(Vector<T> b)
    {
        if (b.Length != A.Rows)
            throw new ArgumentException("Vector b must have the same length as the number of rows in matrix A.");

        // Solve Ax = b using U*B*V^T * x = b
        Vector<T> y = U.Transpose().Multiply(b);
        Vector<T> z = SolveBidiagonal(y);
        return V.Multiply(z);
    }

    /// <summary>
    /// Computes the inverse of the original matrix A using the bidiagonal decomposition.
    /// </summary>
    /// <returns>The inverse matrix of A.</returns>
    /// <remarks>
    /// <para>
    /// Matrix inversion is computationally expensive and can be numerically unstable.
    /// When possible, use the Solve method instead of explicitly computing the inverse.
    /// </para>
    /// <para>
    /// <b>For Beginners:</b> The inverse of a matrix is like the reciprocal of a number.
    /// Just as 5 * (1/5) = 1, a matrix multiplied by its inverse gives the identity matrix.
    /// However, computing the inverse is expensive, so it's usually better to use Solve() instead.
    /// </para>
    /// </remarks>
    public override Matrix<T> Invert()
    {
        int n = A.Columns;
        if (A.Rows != n)
            throw new ArgumentException($"Matrix must be square to be inverted. Got {A.Rows}x{A.Columns} matrix.");

        if (n == 0)
        {
            return new Matrix<T>(0, 0);
        }

        // A^{-1} = V B^{-1} U^T: one upper-bidiagonal solve for every column of U^T.
        return V.Multiply(SolveTriangularSystem(UpperBidiagonalBand(), U.Transpose(), upper: true));
    }

    /// <summary>
    /// Applies a Givens rotation to the specified matrices.
    /// </summary>
    /// <param name="M">The matrix to which the rotation is applied.</param>
    /// <param name="Q">The orthogonal matrix that accumulates the rotations.</param>
    /// <param name="i">The first row/column index for the rotation.</param>
    /// <param name="k">The second row/column index for the rotation.</param>
    /// <param name="j">The first column/row index for the rotation.</param>
    /// <param name="l">The second column/row index for the rotation.</param>
    /// <param name="isLeft">If true, applies a left rotation (row operation); otherwise, applies a right rotation (column operation).</param>
    /// <remarks>
    /// <para>
    /// A Givens rotation is a simple rotation in a plane spanned by two coordinate axes.
    /// It's used to selectively zero out specific elements in a matrix during decomposition.
    /// </para>
    /// <para>
    /// <b>For Beginners:</b> A Givens rotation is like turning a dial to make specific values become zero.
    /// It's precise and only affects two rows or columns at a time, making it useful for sparse matrices
    /// or when you need to zero out specific elements without disturbing others.
    /// </para>
    /// </remarks>
    private void GivensRotation(Matrix<T> M, Matrix<T> Q, int i, int k, int j, int l, bool isLeft)
    {
        T a = M[i, j];
        T b = M[k, l];
        T r = NumOps.Sqrt(NumOps.Add(NumOps.Multiply(a, a), NumOps.Multiply(b, b)));
        T c = NumOps.Divide(a, r);
        T s = NumOps.Divide(b, r);

        if (isLeft)
        {
            // VECTORIZED: Apply rotation to rows using vector operations
            Vector<T> rowI = M.GetRow(i);
            Vector<T> rowK = M.GetRow(k);
            Vector<T> newRowI = rowI.Multiply(c).Add(rowK.Multiply(s));
            Vector<T> newRowK = rowI.Multiply(NumOps.Negate(s)).Add(rowK.Multiply(c));
            M.SetRow(i, newRowI);
            M.SetRow(k, newRowK);

            // VECTORIZED: Update Q columns using vector operations
            Vector<T> colI = Q.GetColumn(i);
            Vector<T> colK = Q.GetColumn(k);
            Vector<T> newColI = colI.Multiply(c).Add(colK.Multiply(s));
            Vector<T> newColK = colI.Multiply(NumOps.Negate(s)).Add(colK.Multiply(c));
            Q.SetColumn(i, newColI);
            Q.SetColumn(k, newColK);
        }
        else
        {
            // VECTORIZED: Apply rotation to columns using vector operations
            // M := M * G (right multiply)
            Vector<T> colJ = M.GetColumn(j);
            Vector<T> colL = M.GetColumn(l);
            Vector<T> newColJ = colJ.Multiply(c).Add(colL.Multiply(s));
            Vector<T> newColL = colJ.Multiply(NumOps.Negate(s)).Add(colL.Multiply(c));
            M.SetColumn(j, newColJ);
            M.SetColumn(l, newColL);

            // VECTORIZED: Update Q (which is V) columns using vector operations
            // V := V * G (right multiply), so update columns j and l
            Vector<T> qColJ = Q.GetColumn(j);
            Vector<T> qColL = Q.GetColumn(l);
            Vector<T> newQColJ = qColJ.Multiply(c).Add(qColL.Multiply(s));
            Vector<T> newQColL = qColJ.Multiply(NumOps.Negate(s)).Add(qColL.Multiply(c));
            Q.SetColumn(j, newQColJ);
            Q.SetColumn(l, newQColL);
        }
    }

    /// <summary>
    /// Solves a bidiagonal system of linear equations.
    /// </summary>
    /// <param name="y">The right-hand side vector of the equation Bx = y.</param>
    /// <returns>The solution vector x.</returns>
    /// <remarks>
    /// This method efficiently solves a system where the coefficient matrix is bidiagonal
    /// (has non-zero elements only on the main diagonal and the superdiagonal).
    /// It uses back-substitution, which is much faster than general matrix inversion.
    /// </remarks>
    private Vector<T> SolveBidiagonal(Vector<T> y)
    {
        int n = B.Columns;
        if (n == 0)
        {
            return new Vector<T>(0);
        }

        // Back substitution on the diagonal and superdiagonal of B, as one engine solve.
        var rhs = y.Length == n ? y : y.GetSubVector(0, n);
        return SolveTriangularSystem(UpperBidiagonalBand(), rhs, upper: true);
    }

    /// <summary>The leading n x n diagonal and superdiagonal of B (everything else zeroed).</summary>
    private Matrix<T> UpperBidiagonalBand()
    {
        int n = B.Columns;
        var square = Engine.TensorSlice(Tensor<T>.FromMatrix(B), new[] { 0, 0 }, new[] { n, n });
        return Engine.TensorTriu(Engine.TensorTril(square, 1), 0).ToMatrix();
    }

    /// <summary>
    /// Returns the three factor matrices of the bidiagonal decomposition.
    /// </summary>
    /// <returns>
    /// A tuple containing:
    /// - U: The left orthogonal matrix
    /// - B: The bidiagonal matrix
    /// - V: The right orthogonal matrix
    /// </returns>
    /// <remarks>
    /// The original matrix A can be reconstructed as A = U * B * V^T.
    /// This decomposition is useful for solving linear systems and computing singular values.
    /// </remarks>
    public (Matrix<T> U, Matrix<T> B, Matrix<T> V) GetFactors()
    {
        return (U, B, V);
    }
}
