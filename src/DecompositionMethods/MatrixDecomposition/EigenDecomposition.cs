using System.Buffers;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using AiDotNet.Attributes;
using AiDotNet.Enums;

namespace AiDotNet.DecompositionMethods.MatrixDecomposition;

/// <summary>
/// Performs eigenvalue decomposition of a matrix, breaking it down into its eigenvalues and eigenvectors.
/// </summary>
/// <typeparam name="T">The numeric data type used in calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// Eigenvalue decomposition is a way to factorize a square matrix into a set of eigenvectors and eigenvalues.
/// This is useful in many applications including principal component analysis, vibration analysis,
/// and solving systems of differential equations.
/// </para>
/// <para>
/// <b>For Beginners:</b> Eigenvalue decomposition finds special directions (eigenvectors) in which a matrix
/// acts like simple scaling. When you multiply the matrix by an eigenvector, you get the same vector back
/// but scaled by a number (the eigenvalue). Think of it like finding the "natural directions" of a transformation.
/// </para>
/// <para>
/// Real-world applications:
/// - Principal Component Analysis (PCA) for data dimensionality reduction
/// - Vibration analysis in mechanical engineering
/// - Google's PageRank algorithm
/// </para>
/// </remarks>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.Statistical)]
[ModelTask(ModelTask.DimensionalityReduction)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Matrix<>), typeof(Matrix<>))]
[ResearchPaper("Matrix Computations", "https://doi.org/10.56021/9781421407944")]
public class EigenDecomposition<T> : MatrixDecompositionBase<T>
{
    /// <summary>
    /// Gets the eigenvectors of the decomposed matrix.
    /// </summary>
    /// <remarks>
    /// Eigenvectors are special vectors that, when multiplied by the original matrix,
    /// result in a vector that points in the same direction but may be scaled.
    /// Each eigenvector corresponds to an eigenvalue in the EigenValues property.
    /// </remarks>
    public Matrix<T> EigenVectors { get; private set; } = new Matrix<T>(0, 0);

    /// <summary>
    /// Gets the eigenvalues of the decomposed matrix.
    /// </summary>
    /// <remarks>
    /// Eigenvalues are special scalars that, when the original matrix multiplies its corresponding eigenvector,
    /// the result is the same as scaling the eigenvector by this value.
    /// Each eigenvalue corresponds to an eigenvector in the EigenVectors property.
    /// </remarks>
    public Vector<T> EigenValues { get; private set; } = new Vector<T>(0);

    private readonly EigenAlgorithmType _algorithm;

    /// <summary>
    /// Creates a new eigenvalue decomposition for the specified matrix.
    /// </summary>
    /// <param name="matrix">The matrix to decompose.</param>
    /// <param name="algorithm">The algorithm to use for eigenvalue decomposition. Defaults to QR algorithm.</param>
    /// <remarks>
    /// Different algorithms have different trade-offs in terms of speed, accuracy, and applicability:
    /// - QR: Generally robust and accurate for most matrices.
    /// - PowerIteration: Simpler but may be slower for finding all eigenvalues.
    /// - Jacobi: Works well for symmetric matrices.
    /// </remarks>
    public EigenDecomposition(Matrix<T> matrix, EigenAlgorithmType algorithm = EigenAlgorithmType.QR)
        : base(matrix)
    {
        ValidateMatrix(matrix, requireSquare: true);
        _algorithm = algorithm;

        Decompose();
    }

    /// <summary>
    /// Performs the eigenvalue decomposition.
    /// </summary>
    protected override void Decompose()
    {
        (EigenValues, EigenVectors) = ComputeDecomposition(A, _algorithm);
    }

    /// <summary>
    /// Selects and applies the appropriate eigenvalue decomposition algorithm.
    /// </summary>
    /// <param name="matrix">The matrix to decompose.</param>
    /// <param name="algorithm">The algorithm to use for eigenvalue decomposition.</param>
    /// <returns>A tuple containing the eigenvalues and eigenvectors of the matrix.</returns>
    /// <exception cref="ArgumentException">Thrown when an unsupported algorithm is specified.</exception>
    private (Vector<T> eigenValues, Matrix<T> eigenVectors) ComputeDecomposition(Matrix<T> matrix, EigenAlgorithmType algorithm)
    {
        return algorithm switch
        {
            EigenAlgorithmType.QR => ComputeEigenQR(matrix),
            EigenAlgorithmType.PowerIteration => ComputeEigenPowerIteration(matrix),
            EigenAlgorithmType.Jacobi => ComputeEigenJacobi(matrix),
            _ => throw new ArgumentException("Unsupported eigenvalue decomposition algorithm.")
        };
    }

    /// <summary>
    /// Computes eigenvalues and eigenvectors in order of decreasing magnitude (the
    /// <see cref="EigenAlgorithmType.PowerIteration"/> option).
    /// </summary>
    /// <remarks>
    /// This option is an alias of <see cref="EigenAlgorithmType.QR"/>: both make one engine eigensolver
    /// call (<c>Linalg.Eigh</c> for symmetric input, otherwise <c>Linalg.Eig</c> keeping real parts) and
    /// sort the pairs dominant-first, the order power iteration with deflation delivers them. No power
    /// iteration or deflation runs, so choosing this option does not change accuracy or convergence.
    /// </remarks>
    /// <param name="matrix">The matrix to decompose.</param>
    /// <returns>A tuple containing the eigenvalues and eigenvectors.</returns>
    private (Vector<T> eigenValues, Matrix<T> eigenVectors) ComputeEigenPowerIteration(Matrix<T> matrix)
    {
        // Power iteration with deflation finds the eigenpairs in order of decreasing magnitude.
        // The engine eigensolver returns all pairs at once; reorder them dominant-first.
        return ComputeEngineEigen(matrix, dominantFirst: true);
    }

    /// <summary>
    /// Computes eigenvalues and eigenvectors in order of decreasing magnitude (the
    /// <see cref="EigenAlgorithmType.QR"/> option).
    /// </summary>
    /// <remarks>
    /// One engine eigensolver call (<c>Linalg.Eigh</c> for symmetric input, otherwise <c>Linalg.Eig</c>
    /// keeping real parts), with the pairs sorted dominant-first as a deflating QR iteration leaves
    /// them. No explicit shifted QR iteration runs; <see cref="EigenAlgorithmType.PowerIteration"/> is an
    /// alias of this option.
    /// </remarks>
    /// <param name="matrix">The matrix to decompose.</param>
    /// <returns>A tuple containing the eigenvalues and eigenvectors.</returns>
    private (Vector<T> eigenValues, Matrix<T> eigenVectors) ComputeEigenQR(Matrix<T> matrix)
    {
        // The shifted QR iteration deflates the dominant eigenvalues into the leading diagonal
        // positions, and callers (whitening, SSA, Takagi) take the leading pairs as the largest.
        return ComputeEngineEigen(matrix, dominantFirst: true);
    }

    /// <summary>
    /// Computes all eigenpairs with one engine eigensolver call: the symmetric solver
    /// (<c>Linalg.Eigh</c>, orthonormal eigenvectors) for symmetric input, otherwise the general
    /// solver (<c>Linalg.Eig</c>) keeping the real parts, as the real-arithmetic QR iteration did.
    /// </summary>
    private (Vector<T> eigenValues, Matrix<T> eigenVectors) ComputeEngineEigen(Matrix<T> matrix, bool dominantFirst)
    {
        int n = matrix.Rows;
        if (n == 0)
        {
            return (new Vector<T>(0), new Matrix<T>(0, 0));
        }

        var a = Tensor<T>.FromMatrix(matrix);
        Tensor<T> values;
        Tensor<T> vectors;
        if (NumOps.LessThanOrEquals(MaxAsymmetry(a), SymmetryTolerance(a)))
        {
            (values, vectors) = LinalgDispatch<T>.Eigh(a);
        }
        else
        {
            var (complexValues, complexVectors) = LinalgDispatch<T>.Eig(a);
            values = Engine.TensorSelect(complexValues, 1, 0);
            vectors = Engine.TensorSelect(complexVectors, 2, 0);
        }

        if (dominantFirst)
        {
            var (_, order) = Engine.TensorSort(Engine.TensorAbs(values), 0, descending: true);
            values = Engine.TensorIndexSelect(values, order, 0);
            vectors = Engine.TensorIndexSelect(vectors, order, 1);
        }

        return (values.ToVector(), vectors.ToMatrix());
    }

    /// <summary>
    /// Computes eigenvalues and eigenvectors of a symmetric matrix (the <see cref="EigenAlgorithmType.Jacobi"/> option).
    /// </summary>
    /// <remarks>
    /// The matrix must be symmetric; other input throws <see cref="ArgumentException"/>. The result is
    /// the symmetric eigendecomposition A = V diag(λ) V^T with orthonormal V, which is what converged
    /// Jacobi rotations produce. It is computed with one call to the engine symmetric eigensolver
    /// (<c>Linalg.Eigh</c>), not with explicit Jacobi rotations, and the eigenvalues keep the solver's
    /// order. All three <see cref="EigenAlgorithmType"/> options use the engine eigensolver.
    /// </remarks>
    /// <param name="matrix">The matrix to decompose.</param>
    /// <returns>A tuple containing the eigenvalues and eigenvectors of the matrix.</returns>
    private (Vector<T> eigenValues, Matrix<T> eigenVectors) ComputeEigenJacobi(Matrix<T> matrix)
    {
        // Jacobi rotations solve the symmetric eigenproblem; a non-symmetric matrix would silently
        // solve a different problem, so it is rejected at the API boundary. Tolerance is scaled by
        // the max-abs entry (floored at 1) and is type-aware (float 1e-4, double 1e-10).
        int n = matrix.Rows;
        if (n == 0)
        {
            return (new Vector<T>(0), new Matrix<T>(0, 0));
        }

        var a = Tensor<T>.FromMatrix(matrix);
        ValidateSymmetric(a, "Jacobi eigen decomposition", nameof(matrix));

        if (n == 1)
        {
            return (MatrixHelper<T>.ExtractDiagonal(matrix), Matrix<T>.CreateIdentity(1));
        }

        // The converged Jacobi iteration is the symmetric eigendecomposition A = V diag(λ) V^T
        // with orthonormal V; the engine symmetric eigensolver computes it in one call.
        var (values, vectors) = LinalgDispatch<T>.Eigh(a);
        return (values.ToVector(), vectors.ToMatrix());
    }

    /// <summary>
    /// Solves a system of linear equations Ax = b using the eigenvalue decomposition.
    /// </summary>
    /// <remarks>
    /// This method uses the eigenvalue decomposition to solve the system of equations.
    /// It works by transforming the problem into the eigenvector basis, where the system
    /// becomes diagonal and easy to solve, then transforming back to the original basis.
    ///
    /// The solution is computed as: x = V * D⁻¹ * V^T * b
    /// where V is the matrix of eigenvectors, D is a diagonal matrix of eigenvalues,
    /// and V^T is the transpose of V.
    /// </remarks>
    /// <param name="b">The right-hand side vector of the equation Ax = b.</param>
    /// <returns>The solution vector x.</returns>
    public override Vector<T> Solve(Vector<T> b)
    {
        int n = EigenValues.Length;
        if (n > 0 && b.Length == n && EigenVectors.Rows == n && EigenVectors.Columns == n && UseDirectCpuLoops())
        {
            if (typeof(T) == typeof(double))
            {
                return SolveDirectDouble(b, n);
            }

            if (typeof(T) == typeof(float))
            {
                return SolveDirectFloat(b, n);
            }
        }

        Matrix<T> D = Matrix<T>.CreateDiagonal(EigenValues);
        return EigenVectors.Multiply(D.InvertDiagonalMatrix()).Multiply(EigenVectors.Transpose()).Multiply(b);
    }

    /// <summary>
    /// Computes the inverse of the original matrix using the eigenvalue decomposition.
    /// </summary>
    /// <remarks>
    /// This method uses the eigenvalue decomposition to compute the inverse of the matrix.
    /// The inverse is calculated as: A⁻¹ = V * D⁻¹ * V^T
    /// where V is the matrix of eigenvectors, D is a diagonal matrix of eigenvalues,
    /// and V^T is the transpose of V.
    ///
    /// This approach can be more numerically stable than directly inverting the matrix,
    /// especially for matrices that are nearly singular (close to having no inverse).
    /// </remarks>
    /// <returns>The inverse of the original matrix.</returns>
    public override Matrix<T> Invert()
    {
        int n = EigenValues.Length;
        if (n > 0 && EigenVectors.Rows == n && EigenVectors.Columns == n && UseDirectCpuLoops())
        {
            if (typeof(T) == typeof(double))
            {
                return InvertDirectDouble(n);
            }

            if (typeof(T) == typeof(float))
            {
                return InvertDirectFloat(n);
            }
        }

        Matrix<T> D = Matrix<T>.CreateDiagonal(EigenValues);
        return EigenVectors.Multiply(D.InvertDiagonalMatrix()).Multiply(EigenVectors.Transpose());
    }

    private static bool UseDirectCpuLoops()
        => AiDotNetEngine.Current.GetType() == typeof(CpuEngine)
            && !AiDotNet.Tensors.Engines.Compilation.GraphMode.IsActive
            && AiDotNet.Tensors.Engines.Autodiff.GradientTape<T>.Current is null;

    private Vector<T> SolveDirectDouble(Vector<T> b, int n)
    {
        var result = new Vector<T>(n);
        double[] yArr = ArrayPool<double>.Shared.Rent(n);
        try
        {
            yArr.AsSpan(0, n).Clear();
            ref double v = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(EigenVectors.AsSpan()));
            ref double eig = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(EigenValues.AsSpan()));
            ref double bRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(b.AsSpan()));
            ref double y = ref MemoryMarshal.GetReference(yArr.AsSpan());
            ref double x = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));

            double maxAbsB = 0.0;
            for (int i = 0; i < n; i++)
            {
                double ab = Math.Abs(Unsafe.Add(ref bRef, i));
                if (ab > maxAbsB) maxAbsB = ab;
            }

            bool scaleB = !double.IsInfinity(maxAbsB) && maxAbsB > 1e100;
            double invScale = scaleB ? 1.0 / maxAbsB : 1.0;

            // y = V^T * (b * invScale) (row-major axpy: y += (b[i] * invScale) * V[i, :])
            for (int i = 0; i < n; i++)
            {
                SimdAxpyD(ref y, Unsafe.Add(ref bRef, i) * invScale, ref Unsafe.Add(ref v, i * n), n);
            }

            // y = D^-1 * y
            for (int j = 0; j < n; j++)
            {
                Unsafe.Add(ref y, j) /= Unsafe.Add(ref eig, j);
            }

            // x = (V * y) * scale
            if (scaleB)
            {
                for (int i = 0; i < n; i++)
                {
                    Unsafe.Add(ref x, i) = SimdDotD(ref Unsafe.Add(ref v, i * n), ref y, n) * maxAbsB;
                }
            }
            else
            {
                for (int i = 0; i < n; i++)
                {
                    Unsafe.Add(ref x, i) = SimdDotD(ref Unsafe.Add(ref v, i * n), ref y, n);
                }
            }

            return result;
        }
        finally
        {
            ArrayPool<double>.Shared.Return(yArr);
        }
    }

    private Vector<T> SolveDirectFloat(Vector<T> b, int n)
    {
        var result = new Vector<T>(n);
        float[] yArr = ArrayPool<float>.Shared.Rent(n);
        try
        {
            yArr.AsSpan(0, n).Clear();
            ref float v = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(EigenVectors.AsSpan()));
            ref float eig = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(EigenValues.AsSpan()));
            ref float bRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(b.AsSpan()));
            ref float y = ref MemoryMarshal.GetReference(yArr.AsSpan());
            ref float x = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));

            float maxAbsB = 0.0f;
            for (int i = 0; i < n; i++)
            {
                float ab = Math.Abs(Unsafe.Add(ref bRef, i));
                if (ab > maxAbsB) maxAbsB = ab;
            }

            bool scaleB = !float.IsInfinity(maxAbsB) && maxAbsB > 1e15f;
            float invScale = scaleB ? 1.0f / maxAbsB : 1.0f;

            for (int i = 0; i < n; i++)
            {
                SimdAxpyF(ref y, Unsafe.Add(ref bRef, i) * invScale, ref Unsafe.Add(ref v, i * n), n);
            }

            for (int j = 0; j < n; j++)
            {
                Unsafe.Add(ref y, j) /= Unsafe.Add(ref eig, j);
            }

            if (scaleB)
            {
                for (int i = 0; i < n; i++)
                {
                    Unsafe.Add(ref x, i) = SimdDotF(ref Unsafe.Add(ref v, i * n), ref y, n) * maxAbsB;
                }
            }
            else
            {
                for (int i = 0; i < n; i++)
                {
                    Unsafe.Add(ref x, i) = SimdDotF(ref Unsafe.Add(ref v, i * n), ref y, n);
                }
            }

            return result;
        }
        finally
        {
            ArrayPool<float>.Shared.Return(yArr);
        }
    }

    private Matrix<T> InvertDirectDouble(int n)
    {
        var result = new Matrix<T>(n, n);
        double[] invEigArr = ArrayPool<double>.Shared.Rent(n);
        double[] scaledArr = ArrayPool<double>.Shared.Rent(n);
        try
        {
            ref double v = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(EigenVectors.AsSpan()));
            ref double eig = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(EigenValues.AsSpan()));
            ref double invEig = ref MemoryMarshal.GetReference(invEigArr.AsSpan());
            ref double scaled = ref MemoryMarshal.GetReference(scaledArr.AsSpan());
            ref double r = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));

            for (int k = 0; k < n; k++)
            {
                Unsafe.Add(ref invEig, k) = 1.0 / Unsafe.Add(ref eig, k);
            }

            int vecLen = System.Numerics.Vector<double>.Count;
            bool useSimd = System.Numerics.Vector.IsHardwareAccelerated && n >= vecLen;
            for (int i = 0; i < n; i++)
            {
                ref double vi = ref Unsafe.Add(ref v, i * n);
                int k = 0;
                if (useSimd)
                {
                    int limit = n - vecLen + 1;
                    for (; k < limit; k += vecLen)
                    {
                        var vv = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref vi, k)));
                        var ve = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref invEig, k)));
                        Unsafe.WriteUnaligned(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref scaled, k)), vv * ve);
                    }
                }

                for (; k < n; k++)
                {
                    Unsafe.Add(ref scaled, k) = Unsafe.Add(ref vi, k) * Unsafe.Add(ref invEig, k);
                }

                // V * D^-1 * V^T is symmetric
                int iOff = i * n;
                for (int j = i; j < n; j++)
                {
                    double val = SimdDotD(ref scaled, ref Unsafe.Add(ref v, j * n), n);
                    Unsafe.Add(ref r, iOff + j) = val;
                    Unsafe.Add(ref r, j * n + i) = val;
                }
            }

            return result;
        }
        finally
        {
            ArrayPool<double>.Shared.Return(invEigArr);
            ArrayPool<double>.Shared.Return(scaledArr);
        }
    }

    private Matrix<T> InvertDirectFloat(int n)
    {
        var result = new Matrix<T>(n, n);
        float[] invEigArr = ArrayPool<float>.Shared.Rent(n);
        float[] scaledArr = ArrayPool<float>.Shared.Rent(n);
        try
        {
            ref float v = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(EigenVectors.AsSpan()));
            ref float eig = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(EigenValues.AsSpan()));
            ref float invEig = ref MemoryMarshal.GetReference(invEigArr.AsSpan());
            ref float scaled = ref MemoryMarshal.GetReference(scaledArr.AsSpan());
            ref float r = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));

            for (int k = 0; k < n; k++)
            {
                Unsafe.Add(ref invEig, k) = 1.0f / Unsafe.Add(ref eig, k);
            }

            int vecLen = System.Numerics.Vector<float>.Count;
            bool useSimd = System.Numerics.Vector.IsHardwareAccelerated && n >= vecLen;
            for (int i = 0; i < n; i++)
            {
                ref float vi = ref Unsafe.Add(ref v, i * n);
                int k = 0;
                if (useSimd)
                {
                    int limit = n - vecLen + 1;
                    for (; k < limit; k += vecLen)
                    {
                        var vv = Unsafe.ReadUnaligned<System.Numerics.Vector<float>>(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref vi, k)));
                        var ve = Unsafe.ReadUnaligned<System.Numerics.Vector<float>>(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref invEig, k)));
                        Unsafe.WriteUnaligned(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref scaled, k)), vv * ve);
                    }
                }

                for (; k < n; k++)
                {
                    Unsafe.Add(ref scaled, k) = Unsafe.Add(ref vi, k) * Unsafe.Add(ref invEig, k);
                }

                int iOff = i * n;
                for (int j = i; j < n; j++)
                {
                    float val = SimdDotF(ref scaled, ref Unsafe.Add(ref v, j * n), n);
                    Unsafe.Add(ref r, iOff + j) = val;
                    Unsafe.Add(ref r, j * n + i) = val;
                }
            }

            return result;
        }
        finally
        {
            ArrayPool<float>.Shared.Return(invEigArr);
            ArrayPool<float>.Shared.Return(scaledArr);
        }
    }

    private static double SimdDotD(ref double a, ref double b, int n)
    {
        int i = 0;
        double sum = 0.0;
        int vecLen = System.Numerics.Vector<double>.Count;
        if (System.Numerics.Vector.IsHardwareAccelerated && n >= vecLen)
        {
            var acc = System.Numerics.Vector<double>.Zero;
            int limit = n - vecLen + 1;
            for (; i < limit; i += vecLen)
            {
                var va = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref a, i)));
                var vb = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref b, i)));
                acc += va * vb;
            }

            sum = System.Numerics.Vector.Dot(acc, System.Numerics.Vector<double>.One);
        }

        for (; i < n; i++) sum += Unsafe.Add(ref a, i) * Unsafe.Add(ref b, i);
        return sum;
    }

    private static float SimdDotF(ref float a, ref float b, int n)
    {
        int i = 0;
        float sum = 0.0f;
        int vecLen = System.Numerics.Vector<float>.Count;
        if (System.Numerics.Vector.IsHardwareAccelerated && n >= vecLen)
        {
            var acc = System.Numerics.Vector<float>.Zero;
            int limit = n - vecLen + 1;
            for (; i < limit; i += vecLen)
            {
                var va = Unsafe.ReadUnaligned<System.Numerics.Vector<float>>(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref a, i)));
                var vb = Unsafe.ReadUnaligned<System.Numerics.Vector<float>>(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref b, i)));
                acc += va * vb;
            }

            sum = System.Numerics.Vector.Dot(acc, System.Numerics.Vector<float>.One);
        }

        for (; i < n; i++) sum += Unsafe.Add(ref a, i) * Unsafe.Add(ref b, i);
        return sum;
    }

    private static void SimdAxpyD(ref double y, double alpha, ref double x, int n)
    {
        int i = 0;
        int vecLen = System.Numerics.Vector<double>.Count;
        if (System.Numerics.Vector.IsHardwareAccelerated && n >= vecLen)
        {
            var va = new System.Numerics.Vector<double>(alpha);
            int limit = n - vecLen + 1;
            for (; i < limit; i += vecLen)
            {
                ref byte py = ref Unsafe.As<double, byte>(ref Unsafe.Add(ref y, i));
                var vy = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref py);
                var vx = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref x, i)));
                Unsafe.WriteUnaligned(ref py, vy + va * vx);
            }
        }

        for (; i < n; i++) Unsafe.Add(ref y, i) += alpha * Unsafe.Add(ref x, i);
    }

    private static void SimdAxpyF(ref float y, float alpha, ref float x, int n)
    {
        int i = 0;
        int vecLen = System.Numerics.Vector<float>.Count;
        if (System.Numerics.Vector.IsHardwareAccelerated && n >= vecLen)
        {
            var va = new System.Numerics.Vector<float>(alpha);
            int limit = n - vecLen + 1;
            for (; i < limit; i += vecLen)
            {
                ref byte py = ref Unsafe.As<float, byte>(ref Unsafe.Add(ref y, i));
                var vy = Unsafe.ReadUnaligned<System.Numerics.Vector<float>>(ref py);
                var vx = Unsafe.ReadUnaligned<System.Numerics.Vector<float>>(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref x, i)));
                Unsafe.WriteUnaligned(ref py, vy + va * vx);
            }
        }

        for (; i < n; i++) Unsafe.Add(ref y, i) += alpha * Unsafe.Add(ref x, i);
    }
}
