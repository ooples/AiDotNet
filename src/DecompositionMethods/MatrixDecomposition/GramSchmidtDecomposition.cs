using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Threading.Tasks;
using AiDotNet.Attributes;
using AiDotNet.Enums;

namespace AiDotNet.DecompositionMethods.MatrixDecomposition;

/// <summary>
/// Implements the Gram-Schmidt orthogonalization process to decompose a matrix into an orthogonal matrix Q and an upper triangular matrix R.
/// </summary>
/// <typeparam name="T">The numeric data type used in calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// The Gram-Schmidt process transforms a set of vectors into a set of orthogonal vectors (vectors that are perpendicular to each other).
/// This decomposition is useful for solving linear systems, computing least squares solutions, and other numerical applications.
/// The result is a QR factorization where A = Q * R.
/// </para>
/// <para>
/// <b>For Beginners:</b> This class takes a matrix and breaks it down into two special matrices:
/// Q (a matrix with perpendicular columns) and R (an upper triangular matrix with values only on and above the diagonal).
/// Think of it like organizing a messy set of vectors into a neat, perpendicular coordinate system.
/// Together, these matrices can be multiplied to get back the original matrix: A = Q * R.
/// </para>
/// <para>
/// Real-world applications:
/// - Solving systems of linear equations
/// - Computing least squares solutions in regression analysis
/// - Numerical stability improvements in various algorithms
/// </para>
/// </remarks>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.Statistical)]
[ModelTask(ModelTask.DimensionalityReduction)]
[ModelComplexity(ModelComplexity.Low)]
[ModelInput(typeof(Matrix<>), typeof(Matrix<>))]
[ResearchPaper("Matrix Computations", "https://doi.org/10.56021/9781421407944")]
public class GramSchmidtDecomposition<T> : MatrixDecompositionBase<T>
{
    /// <summary>
    /// Gets the orthogonal matrix Q from the decomposition.
    /// </summary>
    /// <remarks>
    /// The Q matrix has columns that are orthogonal to each other (perpendicular).
    /// Each column has a length (norm) of 1, making it an "orthonormal" matrix.
    /// This property makes Q useful for transforming vectors while preserving their length.
    /// </remarks>
    public Matrix<T> Q { get; private set; } = new Matrix<T>(0, 0);

    /// <summary>
    /// Gets the upper triangular matrix R from the decomposition.
    /// </summary>
    /// <remarks>
    /// The R matrix is upper triangular, meaning it only has non-zero values on and above the diagonal.
    /// This structure makes it easy to solve systems of equations through back-substitution.
    /// </remarks>
    public Matrix<T> R { get; private set; } = new Matrix<T>(0, 0);

    private readonly GramSchmidtAlgorithmType _algorithm;

    /// <summary>
    /// Creates a new Gram-Schmidt decomposition for the specified matrix.
    /// </summary>
    /// <param name="matrix">The matrix to decompose.</param>
    /// <param name="algorithm">The type of Gram-Schmidt algorithm to use (Classical or Modified).</param>
    /// <remarks>
    /// The constructor initializes the decomposition by computing the Q and R matrices.
    /// Two algorithm variants are available:
    /// - Classical: The original algorithm, which can suffer from numerical instability
    /// - Modified: An improved version with better numerical stability for most applications
    /// </remarks>
    public GramSchmidtDecomposition(Matrix<T> matrix, GramSchmidtAlgorithmType algorithm = GramSchmidtAlgorithmType.Classical)
        : base(matrix)
    {
        _algorithm = algorithm;
        Decompose();
    }

    /// <summary>
    /// Performs the Gram-Schmidt decomposition.
    /// </summary>
    protected override void Decompose()
    {
        (Q, R) = ComputeDecomposition(A, _algorithm);
    }

    /// <summary>
    /// Selects and applies the appropriate Gram-Schmidt algorithm based on the specified type.
    /// </summary>
    /// <param name="matrix">The matrix to decompose.</param>
    /// <param name="algorithm">The type of Gram-Schmidt algorithm to use.</param>
    /// <returns>A tuple containing the Q and R matrices.</returns>
    /// <exception cref="ArgumentException">Thrown when an unsupported algorithm type is specified.</exception>
    private (Matrix<T> Q, Matrix<T> R) ComputeDecomposition(Matrix<T> matrix, GramSchmidtAlgorithmType algorithm)
    {
        if (typeof(T) == typeof(double))
        {
            return algorithm switch
            {
                GramSchmidtAlgorithmType.Classical
                    or GramSchmidtAlgorithmType.Modified => ComputePositiveDiagonalQrDouble(matrix),
                _ => throw new ArgumentException("Unsupported Gram-Schmidt algorithm.")
            };
        }

        return algorithm switch
        {
            GramSchmidtAlgorithmType.Classical => ComputeClassicalGramSchmidt(matrix),
            GramSchmidtAlgorithmType.Modified => ComputeModifiedGramSchmidt(matrix),
            _ => throw new ArgumentException("Unsupported Gram-Schmidt algorithm.")
        };
    }

    private static (Matrix<T> Q, Matrix<T> R) ComputePositiveDiagonalQrDouble(Matrix<T> matrix)
    {
        int m = matrix.Rows;
        int n = matrix.Columns;
        if (m == 0 || n == 0)
        {
            return (new Matrix<T>(m, n), new Matrix<T>(n, n));
        }

        int kMin = Math.Min(m, n);
        const int MinParallelReflectorDimension = 64;

        // Copy A into column-major working buffer for contiguous Householder inner loops.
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
            for (int i = 1; i < len; i++)
            {
                work[colOff + i] = (work[colOff + i] / maxVal) / head;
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
                    ReflectColumnDouble(work, colOff, tk, work, j * m + k, len);
                });
            }
            else
            {
                for (int j = k + 1; j < n; j++)
                {
                    ReflectColumnDouble(work, colOff, tk, work, j * m + k, len);
                }
            }
        }

        // Accumulate thin Q (m x kMin) in column-major buffer
        var qCol = new double[m * kMin];
        for (int j = 0; j < kMin; j++)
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
            int remCols = kMin - k;
            if (remCols >= MinParallelReflectorDimension && len >= MinParallelReflectorDimension)
            {
                Parallel.For(k, kMin, j =>
                {
                    ReflectColumnDouble(work, colOff, tk, qCol, j * m + k, len);
                });
            }
            else
            {
                for (int j = k; j < kMin; j++)
                {
                    ReflectColumnDouble(work, colOff, tk, qCol, j * m + k, len);
                }
            }
        }

        // Sign normalization so R[j,j] >= 0
        var signs = new double[kMin];
        for (int j = 0; j < kMin; j++)
        {
            signs[j] = diagR[j] < 0.0 ? -1.0 : 1.0;
        }

        var qMat = new Matrix<T>(m, n);
        var rMat = new Matrix<T>(n, n);
        var qOut = Unsafe.As<Matrix<T>, Matrix<double>>(ref qMat).AsWritableSpan();
        var rOut = Unsafe.As<Matrix<T>, Matrix<double>>(ref rMat).AsWritableSpan();

        for (int j = 0; j < kMin; j++)
        {
            double sj = signs[j];
            int srcOff = j * m;
            for (int i = 0; i < m; i++)
            {
                qOut[i * n + j] = qCol[srcOff + i] * sj;
            }
        }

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

    private static void ReflectColumnDouble(double[] v, int vOff, double tau, double[] x, int xOff, int len)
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
    /// Computes the QR decomposition using the Classical Gram-Schmidt algorithm.
    /// </summary>
    /// <param name="matrix">The matrix to decompose.</param>
    /// <returns>A tuple containing the Q and R matrices.</returns>
    /// <remarks>
    /// The Classical Gram-Schmidt algorithm works as follows:
    /// 1. For each column in the input matrix:
    ///    a. Take the current column vector
    ///    b. Subtract its projections onto all previous orthogonal vectors
    ///    c. Normalize the resulting vector to have length 1
    /// 
    /// While simpler to understand, this method can suffer from numerical instability
    /// when dealing with nearly linearly dependent columns.
    /// </remarks>
    private (Matrix<T> Q, Matrix<T> R) ComputeClassicalGramSchmidt(Matrix<T> matrix)
    {
        // Classical Gram-Schmidt yields the unique thin QR factorization with R[j,j] = ‖v_j‖ > 0;
        // the engine QR computes the same factors in one whole-matrix call.
        return ComputePositiveDiagonalQr(matrix);
    }

    /// <summary>
    /// Computes the QR decomposition using the Modified Gram-Schmidt algorithm.
    /// </summary>
    /// <param name="matrix">The matrix to decompose.</param>
    /// <returns>A tuple containing the Q and R matrices.</returns>
    /// <remarks>
    /// The Modified Gram-Schmidt algorithm is a more numerically stable version that:
    /// 1. Takes each column vector one by one
    /// 2. Immediately updates the vector after each projection subtraction
    /// 3. This reduces accumulated rounding errors compared to the classical method
    /// 
    /// This method is generally preferred for practical applications as it produces
    /// more accurate results, especially with nearly linearly dependent columns.
    /// </remarks>
    private (Matrix<T> Q, Matrix<T> R) ComputeModifiedGramSchmidt(Matrix<T> matrix)
    {
        // Modified Gram-Schmidt computes the same factors as the classical variant (with better
        // rounding); the engine's Householder QR is at least as stable.
        return ComputePositiveDiagonalQr(matrix);
    }

    /// <summary>
    /// Solves a system of linear equations Ax = b using the QR decomposition.
    /// </summary>
    /// <param name="b">The right-hand side vector of the equation Ax = b.</param>
    /// <returns>The solution vector x.</returns>
    /// <remarks>
    /// This method solves the system in two steps:
    /// 1. First, it solves Qy = b for y by computing y = Q^T * b
    ///    (This works because Q is orthogonal, so Q^T * Q = I)
    /// 2. Then, it solves Rx = y using back-substitution
    ///    (This is efficient because R is upper triangular)
    ///
    /// The result is the solution vector x that satisfies Ax = b.
    /// </remarks>
    public override Vector<T> Solve(Vector<T> b)
    {
        if (typeof(T) == typeof(double))
        {
            return SolveDouble(b);
        }

        // Solve Qy = b by computing y = Q^T * b
        var y = Q.Transpose().Multiply(b);

        // Solve Rx = y with one engine triangular solve
        return SolveTriangularSystem(R, y, upper: true);
    }

    private Vector<T> SolveDouble(Vector<T> b)
    {
        int m = Q.Rows;
        int n = Q.Columns;
        if (b.Length != m)
        {
            throw new ArgumentException($"Vector length ({b.Length}) must match matrix row count ({m}).", nameof(b));
        }

        var result = new Vector<T>(n);
        if (n == 0 || m == 0)
        {
            return result;
        }

        var qRef = Q;
        var rRef = R;
        var qSpan = Unsafe.As<Matrix<T>, Matrix<double>>(ref qRef).AsSpan();
        var rSpan = Unsafe.As<Matrix<T>, Matrix<double>>(ref rRef).AsSpan();
        var bSpan = Unsafe.As<Vector<T>, Vector<double>>(ref b).AsSpan();
        var xSpan = Unsafe.As<Vector<T>, Vector<double>>(ref result).AsWritableSpan();

        int simdWidth = System.Numerics.Vector<double>.Count;

        // Compute y = Q^T * b directly into xSpan without transposing Q
        for (int i = 0; i < m; i++)
        {
            double bi = bSpan[i];
            if (bi == 0.0) continue;
            int rowOff = i * n;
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

        // Back substitution: R * x = y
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
    /// Calculates the inverse of the original matrix A using the QR decomposition.
    /// </summary>
    /// <returns>The inverse matrix of A.</returns>
    /// <remarks>
    /// This method finds the inverse by solving the equation AX = I, where:
    /// - A is the original matrix
    /// - I is the identity matrix
    /// - X is the inverse of A
    ///
    /// The process works by:
    /// 1. Creating an identity matrix of the same size as A
    /// 2. Solving the system AX = I for each column of X separately
    /// 3. Combining the solution vectors to form the complete inverse matrix
    ///
    /// The inverse exists only if A is square and has full rank (all columns are linearly independent).
    /// Using QR decomposition for matrix inversion is numerically stable compared to some other methods.
    /// </remarks>
    public override Matrix<T> Invert()
    {
        if (typeof(T) == typeof(double))
        {
            return InvertDouble();
        }

        int n = A.Rows;
        var identity = Matrix<T>.CreateIdentity(n);
        var inverse = new Matrix<T>(n, n);

        for (int i = 0; i < n; i++)
        {
            inverse.SetColumn(i, Solve(identity.GetColumn(i)));
        }

        return inverse;
    }

    private Matrix<T> InvertDouble()
    {
        int n = A.Rows;
        if (n != A.Columns)
        {
            throw new InvalidOperationException("Matrix must be square to compute its inverse.");
        }

        var inverse = new Matrix<T>(n, n);
        if (n == 0)
        {
            return inverse;
        }

        var qRef = Q;
        var rRef = R;
        var qSpan = Unsafe.As<Matrix<T>, Matrix<double>>(ref qRef).AsSpan();
        var rSpan = Unsafe.As<Matrix<T>, Matrix<double>>(ref rRef).AsSpan();
        var invSpan = Unsafe.As<Matrix<T>, Matrix<double>>(ref inverse).AsWritableSpan();

        // Initialize inverse with Q^T (since R * A^-1 = Q^T)
        for (int i = 0; i < n; i++)
        {
            int srcRow = i * n;
            for (int j = 0; j < n; j++)
            {
                invSpan[j * n + i] = qSpan[srcRow + j];
            }
        }

        // Back-substitute all n columns simultaneously in row-major SIMD order:
        // For i = n-1 down to 0:
        //   row[i] = (row[i] - sum_{k=i+1}^{n-1} R[i, k] * row[k]) / R[i, i]
        int simdWidth = System.Numerics.Vector<double>.Count;
        for (int i = n - 1; i >= 0; i--)
        {
            int rowI = i * n;
            var dstRow = invSpan.Slice(rowI, n);
            for (int k = i + 1; k < n; k++)
            {
                double rik = rSpan[rowI + k];
                if (rik == 0.0) continue;
                var srcRow = invSpan.Slice(k * n, n);
                int j = 0;
                if (n >= simdWidth)
                {
                    var vRik = new System.Numerics.Vector<double>(rik);
                    var vDst = MemoryMarshal.Cast<double, System.Numerics.Vector<double>>(dstRow);
                    var vSrc = MemoryMarshal.Cast<double, System.Numerics.Vector<double>>(srcRow);
                    for (int v = 0; v < vDst.Length; v++)
                    {
                        vDst[v] -= vRik * vSrc[v];
                    }
                    j = vDst.Length * simdWidth;
                }
                for (; j < n; j++)
                {
                    dstRow[j] -= rik * srcRow[j];
                }
            }

            double diag = rSpan[rowI + i];
            int c = 0;
            if (n >= simdWidth)
            {
                var vDiag = new System.Numerics.Vector<double>(diag);
                var vDst = MemoryMarshal.Cast<double, System.Numerics.Vector<double>>(dstRow);
                for (int v = 0; v < vDst.Length; v++)
                {
                    vDst[v] /= vDiag;
                }
                c = vDst.Length * simdWidth;
            }
            for (; c < n; c++)
            {
                dstRow[c] /= diag;
            }
        }

        return inverse;
    }
}
