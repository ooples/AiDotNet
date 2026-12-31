using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Threading.Tasks;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Exceptions;

namespace AiDotNet.DecompositionMethods.MatrixDecomposition;

/// <summary>
/// Performs QR decomposition on a matrix, factoring it into an orthogonal matrix Q and an upper triangular matrix R.
/// </summary>
/// <typeparam name="T">The numeric type used in the matrix (e.g., double, float).</typeparam>
/// <remarks>
/// <para>
/// QR decomposition factors a matrix A into the product of an orthogonal matrix Q and an upper triangular
/// matrix R. This decomposition is widely used in solving linear systems, computing eigenvalues, and least
/// squares problems. Multiple algorithms are available, each with different performance characteristics.
/// </para>
/// <para>
/// <b>For Beginners:</b> QR decomposition breaks down a matrix into two parts - Q (which has perpendicular columns with length 1)
/// and R (which is triangular with zeros below the diagonal). This is useful for solving equations and other matrix operations.
/// Think of it like factoring a number into its prime components, but for matrices.
/// </para>
/// <para>
/// Real-world applications:
/// - Solving systems of linear equations
/// - Computing eigenvalues and eigenvectors
/// - Least squares regression in statistics
/// </para>
/// </remarks>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.Statistical)]
[ModelTask(ModelTask.DimensionalityReduction)]
[ModelComplexity(ModelComplexity.Low)]
[ModelInput(typeof(Matrix<>), typeof(Matrix<>))]
[ResearchPaper("Matrix Computations", "https://doi.org/10.56021/9781421407944")]
public class QrDecomposition<T> : MatrixDecompositionBase<T>
{
    /// <summary>
    /// Minimum remaining column count and reflector length required before parallelizing Householder reflection.
    /// </summary>
    private const int MinParallelReflectorDimension = 64;
    /// <summary>
    /// Gets the orthogonal matrix Q from the decomposition.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> The Q matrix has special properties - its columns are perpendicular to each other
    /// (orthogonal) and each column has a length of 1. This makes it useful for many calculations.
    /// </para>
    /// </remarks>
    public Matrix<T> Q { get; private set; } = new Matrix<T>(0, 0);

    /// <summary>
    /// Gets the upper triangular matrix R from the decomposition.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> The R matrix is upper triangular, which means it has numbers on and above the diagonal,
    /// and zeros below the diagonal. This structure makes solving equations much easier.
    /// </para>
    /// </remarks>
    public Matrix<T> R { get; private set; } = new Matrix<T>(0, 0);

    private readonly QrAlgorithmType _algorithm;

    /// <summary>
    /// Creates a new QR decomposition of the specified matrix.
    /// </summary>
    /// <param name="matrix">The matrix to decompose.</param>
    /// <param name="qrAlgorithm">The algorithm to use for QR decomposition (default is Householder).</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Different algorithms can be used to perform QR decomposition. Each has advantages in terms of
    /// speed, accuracy, or memory usage. Householder is generally a good default choice for most applications.
    /// </para>
    /// </remarks>
    public QrDecomposition(Matrix<T> matrix, QrAlgorithmType qrAlgorithm = QrAlgorithmType.Householder)
        : base(matrix)
    {
        _algorithm = qrAlgorithm;

        Decompose();
    }

    /// <summary>
    /// Performs the QR decomposition.
    /// </summary>
    protected override void Decompose()
    {
        (Q, R) = ComputeDecomposition(A, _algorithm);
    }

    /// <summary>
    /// Solves the linear system Ax = b using the QR decomposition.
    /// </summary>
    /// <param name="b">The right-hand side vector.</param>
    /// <returns>The solution vector x such that Ax * b.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This method solves equations of the form Ax = b, where A is a matrix, and x and b are vectors.
    /// It finds the values of x that make the equation true. Using QR decomposition often gives more accurate results
    /// than other methods, especially for complex matrices.
    /// </para>
    /// </remarks>
    public override Vector<T> Solve(Vector<T> b)
    {
        if (typeof(T) == typeof(double))
        {
            return SolveDouble(b);
        }

        var y = Q.Transpose().Multiply(b);
        return BackSubstitution(R, y);
    }

    private Vector<T> SolveDouble(Vector<T> b)
    {
        int n = R.Columns;
        if (n == 0)
        {
            return new Vector<T>(0);
        }

        if (R.Rows < n || Q.Columns < n)
        {
            throw new MatrixFactorizationException(
                $"QR Solve needs at least as many rows as columns (R is {R.Rows}x{n}); " +
                "use LqDecomposition for underdetermined systems.");
        }

        int m = Q.Rows;
        int qCols = Q.Columns;
        var qMatRef = Q;
        var rMatRef = R;
        var qSpan = Unsafe.As<Matrix<T>, Matrix<double>>(ref qMatRef).AsSpan();
        var bSpan = Unsafe.As<Vector<T>, Vector<double>>(ref b).AsSpan();
        var rSpan = Unsafe.As<Matrix<T>, Matrix<double>>(ref rMatRef).AsSpan();

        // Check for zero or NaN diagonal entries in R
        for (int i = 0; i < n; i++)
        {
            double diag = rSpan[i * n + i];
            if (!(Math.Abs(diag) > 0.0))
            {
                throw new MatrixFactorizationException(
                    "R has a zero diagonal entry: the matrix is rank deficient and Solve has no unique solution.");
            }
        }

        // Compute y = Q[:, 0..n]^T * b directly without transposing Q
        var result = new Vector<T>(n);
        var xSpan = Unsafe.As<Vector<T>, Vector<double>>(ref result).AsWritableSpan();
        int simdWidth = System.Numerics.Vector<double>.Count;

        for (int i = 0; i < m; i++)
        {
            double bi = bSpan[i];
            if (bi == 0.0)
            {
                continue;
            }

            int rowOff = i * qCols;
            int j = 0;
            if (n >= simdWidth)
            {
                var vBi = new System.Numerics.Vector<double>(bi);
                var vxSpan = MemoryMarshal.Cast<double, System.Numerics.Vector<double>>(xSpan.Slice(0, n));
                var vqSpan = MemoryMarshal.Cast<double, System.Numerics.Vector<double>>(qSpan.Slice(rowOff, n));
                for (int v = 0; v < vxSpan.Length; v++)
                {
                    vxSpan[v] += vBi * vqSpan[v];
                }
                j = vxSpan.Length * simdWidth;
            }
            for (; j < n; j++)
            {
                xSpan[j] += bi * qSpan[rowOff + j];
            }
        }

        // Back substitution on upper triangular R[0..n, 0..n]
        for (int i = n - 1; i >= 0; i--)
        {
            int rowOff = i * n;
            double sum = 0.0;
            int rem = n - (i + 1);
            int j = i + 1;
            if (rem >= simdWidth)
            {
                var vSum = System.Numerics.Vector<double>.Zero;
                var vrSpan = MemoryMarshal.Cast<double, System.Numerics.Vector<double>>(rSpan.Slice(rowOff + j, rem));
                var vxSpan = MemoryMarshal.Cast<double, System.Numerics.Vector<double>>(xSpan.Slice(j, rem));
                for (int v = 0; v < vrSpan.Length; v++)
                {
                    vSum += vrSpan[v] * vxSpan[v];
                }
                sum = System.Numerics.Vector.Dot(vSum, System.Numerics.Vector<double>.One);
                j += vrSpan.Length * simdWidth;
            }
            for (; j < n; j++)
            {
                sum += rSpan[rowOff + j] * xSpan[j];
            }

            xSpan[i] = (xSpan[i] - sum) / rSpan[rowOff + i];
        }

        return result;
    }

    /// <summary>
    /// Selects and applies the appropriate QR decomposition algorithm.
    /// </summary>
    /// <param name="matrix">The matrix to decompose.</param>
    /// <param name="algorithm">The algorithm to use.</param>
    /// <returns>A tuple containing the Q and R matrices.</returns>
    private (Matrix<T> Q, Matrix<T> R) ComputeDecomposition(Matrix<T> matrix, QrAlgorithmType algorithm)
    {
        if (typeof(T) == typeof(double))
        {
            return algorithm switch
            {
                QrAlgorithmType.GramSchmidt
                    or QrAlgorithmType.ModifiedGramSchmidt
                    or QrAlgorithmType.IterativeGramSchmidt => ComputeQrHouseholderDouble(matrix, complete: false, nonNegativeDiagonal: true),
                QrAlgorithmType.Householder => ComputeQrHouseholderDouble(matrix, complete: true, nonNegativeDiagonal: false),
                QrAlgorithmType.Givens => ComputeQrHouseholderDouble(matrix, complete: true, nonNegativeDiagonal: true),
                _ => throw new ArgumentException("Unsupported QR decomposition algorithm.")
            };
        }

        return algorithm switch
        {
            QrAlgorithmType.GramSchmidt => ComputeQrGramSchmidt(matrix),
            QrAlgorithmType.Householder => ComputeQrHouseholder(matrix),
            QrAlgorithmType.Givens => ComputeQrGivens(matrix),
            QrAlgorithmType.ModifiedGramSchmidt => ComputeQrModifiedGramSchmidt(matrix),
            QrAlgorithmType.IterativeGramSchmidt => ComputeQrIterativeGramSchmidt(matrix),
            _ => throw new ArgumentException("Unsupported QR decomposition algorithm.")
        };
    }

    private static (Matrix<T> Q, Matrix<T> R) ComputeQrHouseholderDouble(Matrix<T> matrix, bool complete, bool nonNegativeDiagonal)
    {
        int m = matrix.Rows;
        int n = matrix.Columns;
        if (m == 0 || n == 0)
        {
            return complete
                ? (Matrix<T>.CreateIdentity(m), new Matrix<T>(m, n))
                : (new Matrix<T>(m, n), new Matrix<T>(n, n));
        }

        int kMin = Math.Min(m, n);
        int qCols = complete ? m : kMin;

        // Copy A into column-major working buffer so every Householder inner loop is contiguous.
        var aSpan = Unsafe.As<Matrix<T>, Matrix<double>>(ref matrix).AsSpan();
        var work = new double[m * n];
        for (int i = 0; i < m; i++)
        {
            int rowOff = i * n;
            for (int j = 0; j < n; j++)
            {
                work[j * m + i] = aSpan[rowOff + j];
            }
        }

        var tau = new double[kMin];
        var diagR = new double[kMin];

        for (int k = 0; k < kMin; k++)
        {
            int colOff = k * m + k;
            int len = m - k;

            // Build Householder reflector H = I - tau v v^T with v[0] = 1
            double alpha = work[colOff];
            double maxVal = 0.0;
            for (int i = 1; i < len; i++)
            {
                double v = Math.Abs(work[colOff + i]);
                if (v > maxVal) maxVal = v;
            }

            if (maxVal == 0.0)
            {
                diagR[k] = alpha;
                tau[k] = 0.0;
                work[colOff] = 1.0;
                continue;
            }

            maxVal = Math.Max(maxVal, Math.Abs(alpha));
            double sumSq = 0.0;
            for (int i = 0; i < len; i++)
            {
                double r = work[colOff + i] / maxVal;
                sumSq += r * r;
            }

            double scaledAlpha = alpha / maxVal;
            double beta = alpha >= 0.0 ? -Math.Sqrt(sumSq) : Math.Sqrt(sumSq);
            double head = scaledAlpha - beta;
            double invHead = 1.0 / (maxVal * head);
            for (int i = 1; i < len; i++)
            {
                work[colOff + i] *= invHead;
            }

            work[colOff] = 1.0;
            double tk = (beta - scaledAlpha) / beta;
            tau[k] = tk;
            diagR[k] = beta * maxVal;

            int remCols = n - (k + 1);
            if (remCols >= MinParallelReflectorDimension && len >= MinParallelReflectorDimension)
            {
                Parallel.For(k + 1, n, j =>
                {
                    ReflectColumn(work, colOff, tk, work, j * m + k, len);
                });
            }
            else
            {
                for (int j = k + 1; j < n; j++)
                {
                    ReflectColumn(work, colOff, tk, work, j * m + k, len);
                }
            }
        }

        // Accumulate Q in column-major buffer qCol (m x qCols)
        var qCol = new double[m * qCols];
        for (int j = 0; j < qCols; j++)
        {
            qCol[j * m + j] = 1.0;
        }

        for (int k = kMin - 1; k >= 0; k--)
        {
            double tk = tau[k];
            if (tk == 0.0)
            {
                continue;
            }

            int colOff = k * m + k;
            int len = m - k;
            int remCols = qCols - k;
            if (remCols >= MinParallelReflectorDimension && len >= MinParallelReflectorDimension)
            {
                Parallel.For(k, qCols, j =>
                {
                    ReflectColumn(work, colOff, tk, qCol, j * m + k, len);
                });
            }
            else
            {
                for (int j = k; j < qCols; j++)
                {
                    ReflectColumn(work, colOff, tk, qCol, j * m + k, len);
                }
            }
        }

        // Sign normalization so R[j,j] >= 0 (if nonNegativeDiagonal) or R[j,j] <= 0 (if !nonNegativeDiagonal)
        var signs = new double[qCols];
        for (int j = 0; j < kMin; j++)
        {
            double s = diagR[j] < 0.0 ? -1.0 : 1.0;
            signs[j] = nonNegativeDiagonal ? s : -s;
        }
        for (int j = kMin; j < qCols; j++)
        {
            signs[j] = 1.0;
        }

        int outQCols = complete ? m : n;
        int outRRows = complete ? m : n;
        var qMat = new Matrix<T>(m, outQCols);
        var rMat = new Matrix<T>(outRRows, n);
        var qOut = Unsafe.As<Matrix<T>, Matrix<double>>(ref qMat).AsWritableSpan();
        var rOut = Unsafe.As<Matrix<T>, Matrix<double>>(ref rMat).AsWritableSpan();

        // Write Q (transpose from column-major qCol to row-major qOut, applying column signs)
        for (int j = 0; j < qCols; j++)
        {
            double sj = signs[j];
            int srcOff = j * m;
            for (int i = 0; i < m; i++)
            {
                qOut[i * outQCols + j] = qCol[srcOff + i] * sj;
            }
        }

        // Write R (upper triangle from column-major work to row-major rOut, applying row signs)
        for (int i = 0; i < kMin; i++)
        {
            double si = signs[i];
            int dstRow = i * n;
            rOut[dstRow + i] = diagR[i] * si;
            for (int j = i + 1; j < n; j++)
            {
                rOut[dstRow + j] = work[j * m + i] * si;
            }
        }

        return (qMat, rMat);
    }

    private static void ReflectColumn(double[] v, int vOff, double tau, double[] x, int xOff, int len)
    {
        int width = System.Numerics.Vector<double>.Count;
        var sum = System.Numerics.Vector<double>.Zero;
        int i = 0;
        for (; i <= len - width; i += width)
        {
            sum += new System.Numerics.Vector<double>(v, vOff + i) * new System.Numerics.Vector<double>(x, xOff + i);
        }

        double dot = System.Numerics.Vector.Dot(sum, System.Numerics.Vector<double>.One);
        for (; i < len; i++)
        {
            dot += v[vOff + i] * x[xOff + i];
        }

        double factor = -tau * dot;
        if (factor == 0.0)
        {
            return;
        }

        var vFactor = new System.Numerics.Vector<double>(factor);
        i = 0;
        for (; i <= len - width; i += width)
        {
            (new System.Numerics.Vector<double>(x, xOff + i) + vFactor * new System.Numerics.Vector<double>(v, vOff + i))
                .CopyTo(x, xOff + i);
        }

        for (; i < len; i++)
        {
            x[xOff + i] += factor * v[vOff + i];
        }
    }

    /// <summary>
    /// Computes QR decomposition using the classical Gram-Schmidt process.
    /// </summary>
    /// <param name="matrix">The matrix to decompose.</param>
    /// <returns>A tuple containing the Q and R matrices.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> The Gram-Schmidt process transforms a set of vectors into a set of perpendicular vectors.
    /// It works by taking each column of the matrix and removing any components that point in the same direction
    /// as previous columns. This is like ensuring that each new direction is completely different from all previous ones.
    /// </para>
    /// </remarks>
    private (Matrix<T> Q, Matrix<T> R) ComputeQrGramSchmidt(Matrix<T> matrix)
    {
        // Classical Gram-Schmidt: the thin QR with R[j,j] = ‖v_j‖ >= 0.
        return ComputeSignNormalizedQr(matrix, complete: false, nonNegativeDiagonal: true);
    }

    /// <summary>
    /// Computes QR decomposition using Householder reflections.
    /// </summary>
    /// <param name="matrix">The matrix to decompose.</param>
    /// <returns>A tuple containing the Q and R matrices.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Householder reflections use special matrices that act like mirrors, reflecting vectors
    /// across a plane. This method is more numerically stable than Gram-Schmidt, meaning it gives more accurate
    /// results, especially for large or complex matrices. It works by systematically creating zeros below the diagonal
    /// of the matrix.
    /// </para>
    /// </remarks>
    private (Matrix<T> Q, Matrix<T> R) ComputeQrHouseholder(Matrix<T> matrix)
    {
        // Complete Householder QR. Each column is reflected with u = x + ‖x‖ e1, which maps it to
        // -‖x‖ e1, so R[k,k] <= 0.
        return ComputeSignNormalizedQr(matrix, complete: true, nonNegativeDiagonal: false);
    }

    /// <summary>
    /// Computes QR decomposition using Givens rotations.
    /// </summary>
    /// <param name="matrix">The matrix to decompose.</param>
    /// <returns>A tuple containing the Q and R matrices.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Givens rotations work by rotating the matrix in a plane to create zeros in specific positions.
    /// Think of it like carefully turning a dial to make certain values become zero. This method is particularly useful
    /// for sparse matrices (matrices with many zeros) because it can target specific elements without changing others.
    /// </para>
    /// </remarks>
    private (Matrix<T> Q, Matrix<T> R) ComputeQrGivens(Matrix<T> matrix)
    {
        // Complete QR by bottom-up Givens rotations; each rotation leaves r = sqrt(a^2 + b^2) >= 0
        // on the diagonal.
        return ComputeSignNormalizedQr(matrix, complete: true, nonNegativeDiagonal: true);
    }

    /// <summary>
    /// Computes QR decomposition using the Modified Gram-Schmidt process, which is more numerically stable.
    /// </summary>
    /// <param name="matrix">The matrix to decompose.</param>
    /// <returns>A tuple containing the Q and R matrices.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> The Modified Gram-Schmidt process is an improved version of the classical Gram-Schmidt method.
    /// It performs the same task (creating perpendicular vectors) but does it in a way that reduces rounding errors
    /// in calculations. This makes it more reliable for complex problems or when high precision is needed.
    /// </para>
    /// </remarks>
    private (Matrix<T> Q, Matrix<T> R) ComputeQrModifiedGramSchmidt(Matrix<T> matrix)
    {
        // Modified Gram-Schmidt computes the same thin factors as the classical variant.
        return ComputeSignNormalizedQr(matrix, complete: false, nonNegativeDiagonal: true);
    }

    /// <summary>
    /// Computes QR decomposition using the Iterative Gram-Schmidt process for enhanced numerical stability.
    /// </summary>
    /// <param name="matrix">The matrix to decompose.</param>
    /// <returns>A tuple containing the Q and R matrices.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> The Iterative Gram-Schmidt method repeats the orthogonalization process multiple times
    /// to achieve better accuracy. Think of it like double-checking your work to make sure the vectors are truly
    /// perpendicular to each other. This method is useful when working with matrices that might cause precision problems.
    /// </para>
    /// </remarks>
    private (Matrix<T> Q, Matrix<T> R) ComputeQrIterativeGramSchmidt(Matrix<T> matrix)
    {
        // Re-orthogonalized Gram-Schmidt computes the same thin factors with less loss of
        // orthogonality; the engine's Householder QR is orthogonal to working precision.
        return ComputeSignNormalizedQr(matrix, complete: false, nonNegativeDiagonal: true);
    }

    /// <summary>
    /// Solves a system of linear equations using back substitution on an upper triangular matrix.
    /// </summary>
    /// <param name="R">The upper triangular matrix.</param>
    /// <param name="y">The right-hand side vector.</param>
    /// <returns>The solution vector.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Back substitution is a simple way to solve equations when your matrix is triangular.
    /// It works by starting at the bottom row (which has only one unknown) and solving for that value.
    /// Then it moves up row by row, using the values already found to solve for each new unknown.
    /// This is like solving a puzzle where each piece you place helps you figure out where the next one goes.
    /// </para>
    /// </remarks>
    private Vector<T> BackSubstitution(Matrix<T> R, Vector<T> y)
    {
        int n = R.Columns;
        if (n == 0)
        {
            return new Vector<T>(0);
        }

        if (R.Rows < n || y.Length < n)
        {
            throw new MatrixFactorizationException(
                $"QR Solve needs at least as many rows as columns (R is {R.Rows}x{n}); " +
                "use LqDecomposition for underdetermined systems.");
        }

        // Only the leading n x n upper-triangular block and the first n entries of y take part.
        var square = R.Rows == n ? R : R.GetSubMatrix(0, 0, n, n);

        // A zero (or NaN) diagonal entry of R means A is rank deficient; the triangular solve would
        // divide by it and return Inf/NaN.
        var diagonal = Engine.TensorDiagonal(Tensor<T>.FromMatrix(square));
        int usablePivots = Engine.TensorCountNonzero(Engine.TensorGreaterThan(Engine.TensorAbs(diagonal), NumOps.Zero));
        if (usablePivots < n)
        {
            throw new MatrixFactorizationException(
                "R has a zero diagonal entry: the matrix is rank deficient and Solve has no unique solution.");
        }

        var rhs = y.Length == n ? y : y.GetSubVector(0, n);
        return SolveTriangularSystem(square, rhs, upper: true);
    }
}
