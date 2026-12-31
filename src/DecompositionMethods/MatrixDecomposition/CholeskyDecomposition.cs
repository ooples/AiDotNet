using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using AiDotNet.Attributes;
using AiDotNet.Enums;

namespace AiDotNet.DecompositionMethods.MatrixDecomposition;

/// <summary>
/// Implements the Cholesky decomposition for symmetric positive definite matrices.
/// </summary>
/// <typeparam name="T">The numeric type used in the matrix (e.g., double, float).</typeparam>
/// <remarks>
/// <para>
/// The Cholesky decomposition breaks down a symmetric positive definite matrix into
/// the product of a lower triangular matrix and its transpose (A = L * L^T).
/// This is useful for solving linear systems and matrix inversion more efficiently.
/// </para>
/// <para>
/// <b>For Beginners:</b> Cholesky decomposition is like taking the square root of a matrix.
/// Just as 25 = 5 × 5, this method breaks down special matrices into L × L^T, where L is
/// a simpler triangular matrix. This makes complex calculations much faster and more accurate.
/// </para>
/// <para>
/// Real-world applications:
/// - Solving systems of linear equations in scientific computing
/// - Covariance matrix decomposition in statistics and machine learning
/// - Efficient simulation of correlated random variables
/// </para>
/// </remarks>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.Statistical)]
[ModelTask(ModelTask.DimensionalityReduction)]
[ModelComplexity(ModelComplexity.Low)]
[ModelInput(typeof(Matrix<>), typeof(Matrix<>))]
[ResearchPaper("Matrix Computations", "https://doi.org/10.56021/9781421407944")]
public class CholeskyDecomposition<T> : MatrixDecompositionBase<T>
{
    /// <summary>
    /// Gets the lower triangular matrix L from the decomposition A = L * L^T.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> The L matrix has zeros above the main diagonal and contains
    /// all the information needed to reconstruct your original matrix. Think of it as
    /// one of the "building blocks" that combine to recreate the original matrix.
    /// </para>
    /// </remarks>
    public Matrix<T> L { get; private set; } = new Matrix<T>(0, 0);

    private readonly CholeskyAlgorithmType _algorithm;

    /// <summary>
    /// Initializes a new instance of the Cholesky decomposition for the specified matrix.
    /// </summary>
    /// <param name="matrix">The symmetric positive definite matrix to decompose.</param>
    /// <param name="algorithm">The specific Cholesky algorithm to use (default is Crout).</param>
    /// <exception cref="ArgumentException">
    /// Thrown when the matrix is not square, not symmetric, or not positive definite.
    /// </exception>
    /// <remarks>
    /// <para>
    /// A positive definite matrix has all positive eigenvalues, which means it has a unique
    /// Cholesky decomposition. In practical terms, for most matrices you encounter in data
    /// science, this means the matrix must be symmetric with positive values on the diagonal.
    /// </para>
    /// <para>
    /// <b>For Beginners:</b> This constructor checks that your matrix meets the requirements
    /// (symmetric and positive definite) and then breaks it down using the selected algorithm.
    /// Different algorithms may have different performance characteristics depending on your matrix.
    /// </para>
    /// </remarks>
    public CholeskyDecomposition(Matrix<T> matrix, CholeskyAlgorithmType algorithm = CholeskyAlgorithmType.Crout)
        : base(matrix)
    {
        _algorithm = algorithm;

        Decompose();
    }

    /// <summary>
    /// Performs the Cholesky decomposition.
    /// </summary>
    protected override void Decompose()
    {
        L = ComputeDecomposition(A, _algorithm);
    }

    /// <summary>
    /// Solves the linear system Ax = b using the Cholesky decomposition.
    /// </summary>
    /// <param name="b">The right-hand side vector of the equation Ax = b.</param>
    /// <returns>The solution vector x.</returns>
    /// <remarks>
    /// <para>
    /// This method solves the system in two steps:
    /// 1. Forward substitution to solve Ly = b
    /// 2. Back substitution to solve L^Tx = y
    /// </para>
    /// <para>
    /// <b>For Beginners:</b> This solves equations of the form Ax = b, where A is your matrix,
    /// b is known, and x is what you're finding. It uses the decomposition to solve this
    /// efficiently in two simple steps, much faster than directly solving the original equation.
    /// </para>
    /// </remarks>
    public override Vector<T> Solve(Vector<T> b)
    {
        if (typeof(T) == typeof(double))
        {
            return SolveDouble(b);
        }

        var y = SolveTriangularSystem(L, b, upper: false);
        return SolveTriangularSystem(L.Transpose(), y, upper: true);
    }

    private Vector<T> SolveDouble(Vector<T> b)
    {
        int n = L.Rows;
        var result = new Vector<T>(n);
        if (n == 0)
        {
            return result;
        }

        var lMat = L;
        var lSpan = Unsafe.As<Matrix<T>, Matrix<double>>(ref lMat).AsSpan();
        var bSpan = Unsafe.As<Vector<T>, Vector<double>>(ref b).AsSpan();
        var xSpan = Unsafe.As<Vector<T>, Vector<double>>(ref result).AsWritableSpan();

        // Forward substitution: L * y = b (in-place into xSpan)
        int simdWidth = System.Numerics.Vector<double>.Count;
        for (int i = 0; i < n; i++)
        {
            int rowOff = i * n;
            double sum = 0.0;
            int j = 0;
            if (i >= simdWidth)
            {
                var vSum = System.Numerics.Vector<double>.Zero;
                var vlSpan = MemoryMarshal.Cast<double, System.Numerics.Vector<double>>(lSpan.Slice(rowOff, i));
                var vxSpan = MemoryMarshal.Cast<double, System.Numerics.Vector<double>>(xSpan.Slice(0, i));
                for (int v = 0; v < vlSpan.Length; v++)
                {
                    vSum += vlSpan[v] * vxSpan[v];
                }
                sum = System.Numerics.Vector.Dot(vSum, System.Numerics.Vector<double>.One);
                j = vlSpan.Length * simdWidth;
            }
            for (; j < i; j++)
            {
                sum += lSpan[rowOff + j] * xSpan[j];
            }
            xSpan[i] = (bSpan[i] - sum) / lSpan[rowOff + i];
        }

        // Back substitution: L^T * x = y (row-scatter form, no transpose needed)
        for (int i = n - 1; i >= 0; i--)
        {
            int rowOff = i * n;
            double xi = xSpan[i] / lSpan[rowOff + i];
            xSpan[i] = xi;
            if (xi == 0.0 || i == 0)
            {
                continue;
            }

            int j = 0;
            if (i >= simdWidth)
            {
                var vXi = new System.Numerics.Vector<double>(xi);
                var vxSpan = MemoryMarshal.Cast<double, System.Numerics.Vector<double>>(xSpan.Slice(0, i));
                var vlSpan = MemoryMarshal.Cast<double, System.Numerics.Vector<double>>(lSpan.Slice(rowOff, i));
                for (int v = 0; v < vxSpan.Length; v++)
                {
                    vxSpan[v] -= vXi * vlSpan[v];
                }
                j = vxSpan.Length * simdWidth;
            }
            for (; j < i; j++)
            {
                xSpan[j] -= xi * lSpan[rowOff + j];
            }
        }

        return result;
    }

    /// <summary>
    /// Selects and applies the appropriate Cholesky decomposition algorithm.
    /// </summary>
    /// <param name="matrix">The matrix to decompose.</param>
    /// <param name="algorithm">The algorithm type to use.</param>
    /// <returns>The lower triangular matrix L from the decomposition.</returns>
    /// <exception cref="ArgumentException">Thrown when an unsupported algorithm is specified.</exception>
    private Matrix<T> ComputeDecomposition(Matrix<T> matrix, CholeskyAlgorithmType algorithm)
    {
        // Validate matrix is symmetric (required for all Cholesky algorithms)
        ValidateSymmetric(matrix);

        // Crout (column order), Banachiewicz (row order), LDL' (square roots last) and the blocked
        // variant all produce the same unique lower factor of an SPD matrix; the engine's Cholesky
        // kernel computes it in one whole-matrix call on every backend.
        return algorithm switch
        {
            CholeskyAlgorithmType.Crout
                or CholeskyAlgorithmType.Banachiewicz
                or CholeskyAlgorithmType.LDL
                or CholeskyAlgorithmType.BlockCholesky => ComputeCholeskyFactor(matrix),
            _ => throw new ArgumentException("Unsupported Cholesky decomposition algorithm.")
        };
    }

    /// <summary>
    /// Validates that the matrix is symmetric.
    /// </summary>
    /// <param name="matrix">The matrix to validate.</param>
    /// <exception cref="ArgumentException">Thrown when the matrix is not symmetric.</exception>
    private void ValidateSymmetric(Matrix<T> matrix)
    {
        int n = matrix.Rows;
        if (n == 0 || matrix.Columns != n)
        {
            // Non-square input is rejected by the factorization with its own message.
            return;
        }

        if (typeof(T) == typeof(double))
        {
            ValidateSymmetricDouble(matrix, n);
            return;
        }

        // Use relative tolerance: scale by the largest diagonal magnitude so that
        // matrices with large entries (e.g., kernel matrices) aren't falsely rejected.
        var values = Tensor<T>.FromMatrix(matrix);
        var transposed = Engine.TensorTranspose(values);
        T diagScale = Engine.TensorMaxValue(Engine.TensorAbs(Engine.TensorDiagonal(values)));
        T relativeTolerance = MathHelper.Max(
            NumOps.Multiply(diagScale, NumOps.FromDouble(1e-6)),
            NumOps.FromDouble(1e-10));
        T threshold = NumOps.Multiply(relativeTolerance, NumOps.FromDouble(1000));

        var asymmetry = Engine.TensorAbs(Engine.TensorSubtract(values, transposed));
        if (NumOps.GreaterThan(Engine.TensorMaxValue(asymmetry), threshold))
        {
            // Report the first offending (i, j), j > i, in row-major order, as the scan did.
            var violations = Engine.TensorTriu(Engine.TensorGreaterThan(asymmetry, threshold), 1);
            int flat = Engine.TensorArgMax(violations.Reshape(new[] { violations.Length }), 0)[0];
            int i = flat / n;
            int j = flat % n;
            T diff = asymmetry[i, j];
            throw new ArgumentException(
                $"Matrix must be symmetric for Cholesky decomposition. " +
                $"Asymmetry at [{i},{j}]: {diff:E3} exceeds tolerance {threshold:E3}.");
        }

        // Symmetrize in place: (A + A^T) / 2 leaves the diagonal unchanged and averages each pair.
        var symmetric = Engine.TensorMultiplyScalar(Engine.TensorAdd(values, transposed), NumOps.FromDouble(0.5));
        matrix.SetSubMatrix(0, 0, symmetric.ToMatrix());
    }

    private static void ValidateSymmetricDouble(Matrix<T> matrix, int n)
    {
        var span = Unsafe.As<Matrix<T>, Matrix<double>>(ref matrix).AsWritableSpan();
        double diagScale = 0.0;
        for (int i = 0; i < n; i++)
        {
            double absDiag = Math.Abs(span[i * n + i]);
            if (absDiag > diagScale)
            {
                diagScale = absDiag;
            }
        }

        double relativeTolerance = Math.Max(diagScale * 1e-6, 1e-10);
        double threshold = relativeTolerance * 1000.0;

        for (int i = 0; i < n; i++)
        {
            int rowOff = i * n;
            for (int j = i + 1; j < n; j++)
            {
                double aij = span[rowOff + j];
                double aji = span[j * n + i];
                double diff = Math.Abs(aij - aji);
                if (diff > threshold)
                {
                    throw new ArgumentException(
                        $"Matrix must be symmetric for Cholesky decomposition. " +
                        $"Asymmetry at [{i},{j}]: {diff:E3} exceeds tolerance {threshold:E3}.");
                }
            }
        }

        for (int i = 0; i < n; i++)
        {
            int rowOff = i * n;
            for (int j = i + 1; j < n; j++)
            {
                double avg = 0.5 * (span[rowOff + j] + span[j * n + i]);
                span[rowOff + j] = avg;
                span[j * n + i] = avg;
            }
        }
    }

    /// <summary>
    /// Computes the lower Cholesky factor with one engine factorization.
    /// </summary>
    /// <param name="matrix">The matrix to decompose.</param>
    /// <returns>The lower triangular matrix L.</returns>
    /// <exception cref="ArgumentException">
    /// Thrown when the matrix is not square or not positive definite.
    /// </exception>
    private Matrix<T> ComputeCholeskyFactor(Matrix<T> matrix)
    {
        if (matrix.Rows != matrix.Columns)
        {
            throw new ArgumentException("Matrix must be square for Cholesky decomposition.");
        }

        if (matrix.Rows == 0)
        {
            return new Matrix<T>(0, 0);
        }

        if (typeof(T) == typeof(double))
        {
            return ComputeCholeskyFactorDouble(matrix);
        }

        var (factor, info) = LinalgDispatch<T>.CholeskyEx(Tensor<T>.FromMatrix(matrix), upper: false);
        if (Engine.TensorCountNonzero(info) > 0)
        {
            throw new ArgumentException("Matrix is not positive definite.");
        }

        return factor.ToMatrix();
    }

    private static Matrix<T> ComputeCholeskyFactorDouble(Matrix<T> matrix)
    {
        int n = matrix.Rows;
        var lMatrix = new Matrix<T>(n, n);
        var aSpan = Unsafe.As<Matrix<T>, Matrix<double>>(ref matrix).AsSpan();
        var lSpan = Unsafe.As<Matrix<T>, Matrix<double>>(ref lMatrix).AsWritableSpan();
        int simdWidth = System.Numerics.Vector<double>.Count;

        for (int i = 0; i < n; i++)
        {
            int rowI = i * n;
            for (int j = 0; j < i; j++)
            {
                int rowJ = j * n;
                double sum = 0.0;
                int k = 0;
                if (j >= simdWidth)
                {
                    var vSum = System.Numerics.Vector<double>.Zero;
                    var viSpan = MemoryMarshal.Cast<double, System.Numerics.Vector<double>>(lSpan.Slice(rowI, j));
                    var vjSpan = MemoryMarshal.Cast<double, System.Numerics.Vector<double>>(lSpan.Slice(rowJ, j));
                    for (int v = 0; v < viSpan.Length; v++)
                    {
                        vSum += viSpan[v] * vjSpan[v];
                    }
                    sum = System.Numerics.Vector.Dot(vSum, System.Numerics.Vector<double>.One);
                    k = viSpan.Length * simdWidth;
                }
                for (; k < j; k++)
                {
                    sum += lSpan[rowI + k] * lSpan[rowJ + k];
                }

                lSpan[rowI + j] = (aSpan[rowI + j] - sum) / lSpan[rowJ + j];
            }

            double diagSum = 0.0;
            int dk = 0;
            if (i >= simdWidth)
            {
                var vSum = System.Numerics.Vector<double>.Zero;
                var viSpan = MemoryMarshal.Cast<double, System.Numerics.Vector<double>>(lSpan.Slice(rowI, i));
                for (int v = 0; v < viSpan.Length; v++)
                {
                    var vi = viSpan[v];
                    vSum += vi * vi;
                }
                diagSum = System.Numerics.Vector.Dot(vSum, System.Numerics.Vector<double>.One);
                dk = viSpan.Length * simdWidth;
            }
            for (; dk < i; dk++)
            {
                double v = lSpan[rowI + dk];
                diagSum += v * v;
            }

            double diag = aSpan[rowI + i] - diagSum;
            if (diag <= 0.0 || double.IsNaN(diag))
            {
                throw new ArgumentException("Matrix is not positive definite.");
            }

            lSpan[rowI + i] = Math.Sqrt(diag);
        }

        return lMatrix;
    }
}
