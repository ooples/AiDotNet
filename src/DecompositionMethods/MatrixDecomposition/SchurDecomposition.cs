using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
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

    private readonly SchurAlgorithmType _algorithm;

    /// <summary>
    /// Initializes a new instance of the SchurDecomposition class.
    /// </summary>
    /// <param name="matrix">The matrix to decompose.</param>
    /// <param name="algorithm">The algorithm to use for the decomposition.</param>
    public SchurDecomposition(Matrix<T> matrix, SchurAlgorithmType algorithm = SchurAlgorithmType.Francis)
        : base(matrix)
    {
        _algorithm = algorithm;

        Decompose();
    }

    /// <summary>
    /// Performs the Schur decomposition.
    /// </summary>
    protected override void Decompose()
    {
        (SchurMatrix, UnitaryMatrix) = ComputeDecomposition(A, _algorithm);
    }

    /// <summary>
    /// Computes the Schur decomposition using the specified algorithm.
    /// </summary>
    /// <param name="matrix">The matrix to decompose.</param>
    /// <param name="algorithm">The algorithm to use.</param>
    /// <returns>A tuple containing the Schur matrix and the unitary matrix.</returns>
    private (Matrix<T> S, Matrix<T> U) ComputeDecomposition(Matrix<T> matrix, SchurAlgorithmType algorithm)
    {
        return algorithm switch
        {
            SchurAlgorithmType.Francis => ComputeSchurFrancis(matrix),
            SchurAlgorithmType.QR => ComputeSchurQR(matrix),
            SchurAlgorithmType.Implicit => ComputeSchurImplicit(matrix),
            _ => throw new ArgumentException("Unsupported Schur decomposition algorithm.")
        };
    }

    /// <summary>
    /// Computes the Schur decomposition using the QR algorithm.
    /// </summary>
    /// <param name="matrix">The matrix to decompose.</param>
    /// <returns>A tuple containing the Schur matrix and the unitary matrix.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This method uses repeated QR decompositions to gradually transform the matrix
    /// into an upper triangular form. It's like repeatedly refining a rough sketch until you get a clear picture.
    /// The QR algorithm is one of the most common ways to find eigenvalues of a matrix.
    /// </para>
    /// </remarks>
    private (Matrix<T> S, Matrix<T> U) ComputeSchurQR(Matrix<T> matrix)
    {
        int n = matrix.Rows;

        // Use HessenbergDecomposition to get both H and the orthogonal Q_hess
        // A = Q_hess * H * Q_hess^T
        var hessDecomp = new HessenbergDecomposition<T>(matrix);
        Matrix<T> H = hessDecomp.HessenbergMatrix;
        Matrix<T> Q_hess = hessDecomp.OrthogonalMatrix;

        // Start U with Q_hess (the orthogonal matrix from Hessenberg reduction)
        Matrix<T> U = Q_hess.Clone();
        Matrix<T> S = H.Clone();

        const int maxIterations = 100;
        T tolerance = NumOps.FromDouble(1e-10);

        for (int iter = 0; iter < maxIterations; iter++)
        {
            var qrDecomp = new QrDecomposition<T>(S);
            (var Q, var R) = (qrDecomp.Q, qrDecomp.R);
            S = R.Multiply(Q);
            U = U.Multiply(Q);

            if (S.IsUpperTriangularMatrix(tolerance))
                break;
        }

        return (S, U);
    }

    /// <summary>
    /// Computes the Schur decomposition using the Francis QR algorithm.
    /// </summary>
    /// <param name="matrix">The matrix to decompose.</param>
    /// <returns>A tuple containing the Schur matrix and the unitary matrix.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> The Francis QR algorithm is an improved version of the basic QR algorithm.
    /// It uses special techniques to make the computation faster and more accurate.
    /// This method is particularly good for finding eigenvalues of large matrices.
    /// </para>
    /// </remarks>
    private (Matrix<T> S, Matrix<T> U) ComputeSchurFrancis(Matrix<T> matrix)
    {
        int n = matrix.Rows;

        // Use HessenbergDecomposition to get both H and the orthogonal Q_hess
        // A = Q_hess * H * Q_hess^T
        var hessDecomp = new HessenbergDecomposition<T>(matrix);
        Matrix<T> H = hessDecomp.HessenbergMatrix;
        Matrix<T> Q_hess = hessDecomp.OrthogonalMatrix;

        if (typeof(T) == typeof(double))
        {
            var hSpan = Unsafe.As<Matrix<T>, Matrix<double>>(ref H).AsWritableSpan();
            var uSpan = Unsafe.As<Matrix<T>, Matrix<double>>(ref Q_hess).AsWritableSpan();

            const int maxIter = 100;
            const double tol = 1e-10;
            for (int iter = 0; iter < maxIter; iter++)
            {
                ApplyFrancisDoubleShiftDouble(hSpan, uSpan, n);
                if (IsUpperTriangularDouble(hSpan, n, tol))
                {
                    break;
                }
            }

            return (H, Q_hess);
        }

        // Start U with Q_hess (the orthogonal matrix from Hessenberg reduction)
        Matrix<T> U = Q_hess.Clone();

        const int maxIterations = 100;
        T tolerance = NumOps.FromDouble(1e-10);

        for (int iter = 0; iter < maxIterations; iter++)
        {
            // Perform Francis double-shift QR step
            ApplyFrancisDoubleShift(H, U, n);

            if (H.IsUpperTriangularMatrix(tolerance))
                break;
        }

        return (H, U);
    }

    private static bool IsUpperTriangularDouble(ReadOnlySpan<double> h, int n, double tolerance)
    {
        for (int i = 1; i < n; i++)
        {
            int rowOff = i * n;
            for (int j = 0; j < i; j++)
            {
                if (Math.Abs(h[rowOff + j]) > tolerance)
                {
                    return false;
                }
            }
        }
        return true;
    }

    private const double FrancisTolerance = 1e-14;
    private const double QuasiTriangularTolerance = 1e-12;
    private LuDecomposition<T>? _cachedLu;

    private static void ApplyFrancisDoubleShiftDouble(Span<double> h, Span<double> u, int n)
    {
        bool allSubdiagonalZero = true;
        for (int i = 1; i < n; i++)
        {
            if (Math.Abs(h[i * n + (i - 1)]) > FrancisTolerance)
            {
                allSubdiagonalZero = false;
                break;
            }
        }
        if (allSubdiagonalZero)
        {
            return;
        }

        int p = n - 1;
        while (p > 0 && Math.Abs(h[p * n + (p - 1)]) <= FrancisTolerance)
        {
            h[p * n + (p - 1)] = 0.0;
            p--;
        }

        if (p == 0)
        {
            return;
        }

        int q = p - 1;
        while (q > 0 && Math.Abs(h[q * n + (q - 1)]) > FrancisTolerance)
        {
            q--;
        }

        double d = (h[(p - 1) * n + (p - 1)] - h[p * n + p]) * 0.5;
        double offDiag = h[p * n + (p - 1)];
        double sign = d < 0.0 ? -1.0 : 1.0;
        double offSq = offDiag * offDiag;
        double shift = h[p * n + p] - offSq / (d + sign * Math.Sqrt(d * d + offSq));

        double x = h[q * n + q] - shift;
        double y = h[(q + 1) * n + q];
        int simdWidth = System.Numerics.Vector<double>.Count;

        for (int k = q; k < p; k++)
        {
            double r = Math.Sqrt(x * x + y * y);
            if (r < FrancisTolerance)
            {
                if (k < p - 1)
                {
                    x = h[(k + 1) * n + k];
                    y = k + 2 <= p ? h[(k + 2) * n + k] : 0.0;
                }
                continue;
            }

            double c = x / r;
            double s2 = y / r;

            // Apply Givens rotation from LEFT: G^T * H (rows k and k+1, contiguous in j)
            var rowK = h.Slice(k * n, n);
            var rowK1 = h.Slice((k + 1) * n, n);
            int j = 0;
            if (n >= simdWidth)
            {
                var vc = new System.Numerics.Vector<double>(c);
                var vs = new System.Numerics.Vector<double>(s2);
                var vK = MemoryMarshal.Cast<double, System.Numerics.Vector<double>>(rowK);
                var vK1 = MemoryMarshal.Cast<double, System.Numerics.Vector<double>>(rowK1);
                for (int vi = 0; vi < vK.Length; vi++)
                {
                    var t1 = vK[vi];
                    var t2 = vK1[vi];
                    vK[vi] = vc * t1 + vs * t2;
                    vK1[vi] = vc * t2 - vs * t1;
                }
                j = vK.Length * simdWidth;
            }
            for (; j < n; j++)
            {
                double t1 = rowK[j];
                double t2 = rowK1[j];
                rowK[j] = c * t1 + s2 * t2;
                rowK1[j] = c * t2 - s2 * t1;
            }

            // Apply Givens rotation from RIGHT: H * G and accumulate in U (columns k and k+1)
            for (int i = 0; i < n; i++)
            {
                int idx = i * n + k;
                double h1 = h[idx];
                double h2 = h[idx + 1];
                h[idx] = c * h1 + s2 * h2;
                h[idx + 1] = c * h2 - s2 * h1;

                double u1 = u[idx];
                double u2 = u[idx + 1];
                u[idx] = c * u1 + s2 * u2;
                u[idx + 1] = c * u2 - s2 * u1;
            }

            if (k < p - 1)
            {
                x = h[(k + 1) * n + k];
                y = k + 2 <= p ? h[(k + 2) * n + k] : 0.0;
            }
        }
    }

    /// <summary>
    /// Applies a Francis double-shift QR step using Givens rotations.
    /// </summary>
    private void ApplyFrancisDoubleShift(Matrix<T> H, Matrix<T> U, int n)
    {
        if (n <= 1)
        {
            return;
        }

        var h = Tensor<T>.FromMatrix(H);
        var u = Tensor<T>.FromMatrix(U);
        T tiny = NumOps.FromDouble(FrancisTolerance);

        // Find active subdiagonal positions where |H[i, i-1]| > 1e-14
        var subDiag = Engine.TensorDiagonal(Engine.TensorSlice(h, new[] { 1, 0 }, new[] { n - 1, n - 1 }));
        var nzIndices = Engine.TensorNonzero(Engine.TensorGreaterThan(Engine.TensorAbs(subDiag), tiny));
        var nzSpan = nzIndices.AsSpan();
        if (nzSpan.Length == 0)
        {
            return; // Already triangular
        }

        int p = nzSpan[nzSpan.Length - 1] + 1;
        var zeroScalar = new Tensor<T>(new[] { 1, 1 });
        for (int i = n - 1; i > p; i--)
        {
            h = Engine.TensorSetSlice(h, zeroScalar, new[] { i, i - 1 });
        }

        int q = p - 1;
        int nzIdx = nzSpan.Length - 2;
        while (q > 0 && nzIdx >= 0 && nzSpan[nzIdx] == q - 1)
        {
            q--;
            nzIdx--;
        }

        // Use Wilkinson single shift for better convergence
        // Compute shift as the eigenvalue of the trailing 2x2 block closest to H[p,p]
        T d = NumOps.Divide(NumOps.Subtract(h[p - 1, p - 1], h[p, p]), NumOps.FromDouble(2.0));
        T offDiag = h[p, p - 1];
        T sign = NumOps.LessThan(d, NumOps.Zero) ? NumOps.FromDouble(-1.0) : NumOps.One;
        T dSq = NumOps.Multiply(d, d);
        T offSq = NumOps.Multiply(offDiag, offDiag);
        T shift = NumOps.Subtract(h[p, p],
            NumOps.Divide(offSq,
                NumOps.Add(d, NumOps.Multiply(sign, NumOps.Sqrt(NumOps.Add(dSq, offSq))))));

        // Apply shifted QR step implicitly with Givens rotations (bulge chasing)
        var xTensor = Tensor<T>.FromScalar(NumOps.Subtract(h[q, q], shift)).Reshape(new[] { 1, 1 });
        var yTensor = Tensor<T>.FromScalar(h[q + 1, q]).Reshape(new[] { 1, 1 });

        for (int k = q; k < p; k++)
        {
            // Compute Givens rotation to zero out y
            var rTensor = Engine.TensorSqrt(Engine.TensorAdd(
                Engine.TensorMultiply(xTensor, xTensor),
                Engine.TensorMultiply(yTensor, yTensor)));
            if (AnyBelow(rTensor, tiny))
            {
                if (k < p - 1)
                {
                    xTensor = Engine.TensorSlice(h, new[] { k + 1, k }, new[] { 1, 1 });
                    yTensor = k + 2 <= p ? Engine.TensorSlice(h, new[] { k + 2, k }, new[] { 1, 1 }) : zeroScalar;
                }
                continue;
            }

            var cTensor = Engine.TensorDivide(xTensor, rTensor);
            var sTensor = Engine.TensorDivide(yTensor, rTensor);
            var negSTensor = Engine.TensorNegate(sTensor);
            var topRow = Engine.TensorConcatenate(new[] { cTensor, sTensor }, 1);
            var botRow = Engine.TensorConcatenate(new[] { negSTensor, cTensor }, 1);
            var gT = Engine.TensorConcatenate(new[] { topRow, botRow }, 0);
            var g = Engine.TensorTranspose(gT);

            // Apply Givens rotation from LEFT: G^T * H (affects rows k and k+1)
            var rows = Engine.TensorSlice(h, new[] { k, 0 }, new[] { 2, n });
            h = Engine.TensorSetSlice(h, Engine.TensorMatMul(gT, rows), new[] { k, 0 });

            // Apply Givens rotation from RIGHT: H * G (affects columns k and k+1)
            var colsH = Engine.TensorSlice(h, new[] { 0, k }, new[] { n, 2 });
            h = Engine.TensorSetSlice(h, Engine.TensorMatMul(colsH, g), new[] { 0, k });

            // Accumulate transformation in U
            var colsU = Engine.TensorSlice(u, new[] { 0, k }, new[] { n, 2 });
            u = Engine.TensorSetSlice(u, Engine.TensorMatMul(colsU, g), new[] { 0, k });

            // Prepare for next iteration (the bulge to chase)
            if (k < p - 1)
            {
                xTensor = Engine.TensorSlice(h, new[] { k + 1, k }, new[] { 1, 1 });
                yTensor = k + 2 <= p ? Engine.TensorSlice(h, new[] { k + 2, k }, new[] { 1, 1 }) : zeroScalar;
            }
        }

        var hSrc = h.AsSpan();
        var hDst = H.AsWritableSpan();
        if (hSrc.Length != hDst.Length)
        {
            throw new InvalidOperationException("Matrix size mismatch after Francis shift.");
        }
        hSrc.CopyTo(hDst);

        var uSrc = u.AsSpan();
        var uDst = U.AsWritableSpan();
        if (uSrc.Length != uDst.Length)
        {
            throw new InvalidOperationException("Unitary matrix size mismatch after Francis shift.");
        }
        uSrc.CopyTo(uDst);
    }

    /// <summary>
    /// Computes the Schur decomposition using the implicit QR algorithm.
    /// </summary>
    /// <param name="matrix">The matrix to decompose.</param>
    /// <returns>A tuple containing the Schur matrix and the unitary matrix.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> The implicit QR algorithm is another variation of the QR algorithm that avoids
    /// explicitly forming certain matrices, making it more efficient. It's like taking a shortcut
    /// in a calculation by skipping steps that aren't necessary.
    /// </para>
    /// </remarks>
    private (Matrix<T> S, Matrix<T> U) ComputeSchurImplicit(Matrix<T> matrix)
    {
        // Use the same Francis algorithm as it's more robust
        return ComputeSchurFrancis(matrix);
    }

    /// <summary>
    /// Computes a Householder reflection matrix based on the input vector components.
    /// </summary>
    /// <param name="x">First component of the vector.</param>
    /// <param name="y">Second component of the vector.</param>
    /// <param name="z">Optional third component of the vector.</param>
    /// <returns>A Householder reflection matrix.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> A Householder reflection is a mathematical operation that "reflects" vectors across a plane.
    /// It's used in many matrix decomposition algorithms to transform matrices into simpler forms.
    /// Think of it like a mirror that reflects a vector to point in a specific direction.
    /// This helps simplify complex matrix operations by zeroing out specific elements.
    /// </para>
    /// </remarks>
    private Matrix<T> ComputeHouseholderReflection(T x, T y, T? z = default)
    {
        int n = NumOps.Equals(z ?? NumOps.Zero, NumOps.Zero) ? 2 : 3;
        Vector<T> v = new(n)
        {
            [0] = x,
            [1] = y
        };
        if (n == 3) v[2] = z ?? NumOps.Zero;

        // VECTORIZED: Use dot product to compute norm
        T alpha = NumOps.Sqrt(v.DotProduct(v));
        if (NumOps.Equals(alpha, NumOps.Zero)) return Matrix<T>.CreateIdentity(n);

        v[0] = NumOps.Add(v[0], NumOps.Multiply(NumOps.SignOrZero(x), alpha));

        // VECTORIZED: Use dot product for norm calculation (||v||)
        T beta = NumOps.Sqrt(v.DotProduct(v));

        if (NumOps.Equals(beta, NumOps.Zero)) return Matrix<T>.CreateIdentity(n);

        // VECTORIZED: Use Engine division for normalization
        v = (Vector<T>)Engine.Divide(v, beta);
        return Matrix<T>.CreateIdentity(n).Subtract(v.OuterProduct(v).Multiply(NumOps.FromDouble(2)));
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
        if (typeof(T) == typeof(double))
        {
            return SolveDouble(b);
        }

        // Step 1: Transform b to Schur coordinates: b' = Q^H * b = Q^T * b (for real matrices)
        var bPrime = UnitaryMatrix.Transpose().Multiply(b);

        // Step 2: Solve T*y = b' using LU decomposition
        // This is more robust than assuming T is strictly quasi-upper triangular
        var luDecomp = new LuDecomposition<T>(SchurMatrix);
        var y = luDecomp.Solve(bPrime);

        // Step 3: Transform back to original coordinates: x = Q * y
        return UnitaryMatrix.Multiply(y);
    }

    private Vector<T> SolveDouble(Vector<T> b)
    {
        int n = UnitaryMatrix.Rows;
        if (b.Length != n)
        {
            throw new ArgumentException($"Vector length ({b.Length}) must match matrix dimension ({n}).", nameof(b));
        }

        var bPrime = new Vector<T>(n);
        if (n == 0)
        {
            return bPrime;
        }

        var uRef = UnitaryMatrix;
        var uSpan = Unsafe.As<Matrix<T>, Matrix<double>>(ref uRef).AsSpan();
        var bSpan = Unsafe.As<Vector<T>, Vector<double>>(ref b).AsSpan();
        var bpSpan = Unsafe.As<Vector<T>, Vector<double>>(ref bPrime).AsWritableSpan();

        int simdWidth = System.Numerics.Vector<double>.Count;

        // Step 1: b' = U^T * b directly without transposing U
        for (int i = 0; i < n; i++)
        {
            double bi = bSpan[i];
            if (bi == 0.0) continue;
            var uRow = uSpan.Slice(i * n, n);
            int j = 0;
            if (n >= simdWidth)
            {
                var vBi = new System.Numerics.Vector<double>(bi);
                var vBp = MemoryMarshal.Cast<double, System.Numerics.Vector<double>>(bpSpan);
                var vU = MemoryMarshal.Cast<double, System.Numerics.Vector<double>>(uRow);
                for (int vi = 0; vi < vBp.Length; vi++)
                {
                    vBp[vi] += vBi * vU[vi];
                }
                j = vBp.Length * simdWidth;
            }
            for (; j < n; j++)
            {
                bpSpan[j] += bi * uRow[j];
            }
        }

        // Step 2: Solve T * y = b' using O(n^2) quasi-upper-triangular back-substitution when possible,
        // falling back to a cached LU decomposition for non-quasi-triangular forms.
        Vector<T> y;
        var tRef = SchurMatrix;
        var tSpan = Unsafe.As<Matrix<T>, Matrix<double>>(ref tRef).AsSpan();
        if (TrySolveQuasiUpperTriangularDouble(tSpan, bpSpan, n))
        {
            y = bPrime;
        }
        else
        {
            _cachedLu ??= new LuDecomposition<T>(SchurMatrix);
            y = _cachedLu.Solve(bPrime);
        }

        var ySpan = Unsafe.As<Vector<T>, Vector<double>>(ref y).AsSpan();

        // Step 3: x = U * y
        var result = new Vector<T>(n);
        var xSpan = Unsafe.As<Vector<T>, Vector<double>>(ref result).AsWritableSpan();
        for (int i = 0; i < n; i++)
        {
            var uRow = uSpan.Slice(i * n, n);
            double sum = 0.0;
            int j = 0;
            if (n >= simdWidth)
            {
                var vSum = System.Numerics.Vector<double>.Zero;
                var vU = MemoryMarshal.Cast<double, System.Numerics.Vector<double>>(uRow);
                var vY = MemoryMarshal.Cast<double, System.Numerics.Vector<double>>(ySpan);
                for (int vi = 0; vi < vU.Length; vi++)
                {
                    vSum += vU[vi] * vY[vi];
                }
                sum = System.Numerics.Vector.Dot(vSum, System.Numerics.Vector<double>.One);
                j = vU.Length * simdWidth;
            }
            for (; j < n; j++)
            {
                sum += uRow[j] * ySpan[j];
            }
            xSpan[i] = sum;
        }

        return result;
    }

    private static bool TrySolveQuasiUpperTriangularDouble(ReadOnlySpan<double> t, Span<double> rhs, int n)
    {
        // Verify T is quasi-upper-triangular (all entries strictly below the first subdiagonal are ~0)
        for (int i = 2; i < n; i++)
        {
            int rowOff = i * n;
            for (int j = 0; j < i - 1; j++)
            {
                if (Math.Abs(t[rowOff + j]) > QuasiTriangularTolerance)
                {
                    return false;
                }
            }
        }

        // Solve T * y = rhs in-place by quasi-upper-triangular back-substitution
        double[] scratch = new double[n];
        rhs.CopyTo(scratch);

        int iRow = n - 1;
        while (iRow >= 0)
        {
            if (iRow > 0 && Math.Abs(t[iRow * n + (iRow - 1)]) > QuasiTriangularTolerance)
            {
                // 2x2 diagonal block at (iRow - 1, iRow)
                int r0 = iRow - 1;
                int r1 = iRow;
                double b0 = scratch[r0];
                double b1 = scratch[r1];
                int off0 = r0 * n;
                int off1 = r1 * n;
                for (int j = iRow + 1; j < n; j++)
                {
                    double yj = scratch[j];
                    b0 -= t[off0 + j] * yj;
                    b1 -= t[off1 + j] * yj;
                }

                double a00 = t[off0 + r0];
                double a01 = t[off0 + r1];
                double a10 = t[off1 + r0];
                double a11 = t[off1 + r1];
                double det = a00 * a11 - a01 * a10;
                if (Math.Abs(det) <= FrancisTolerance)
                {
                    return false;
                }

                scratch[r0] = (a11 * b0 - a01 * b1) / det;
                scratch[r1] = (a00 * b1 - a10 * b0) / det;
                iRow -= 2;
            }
            else
            {
                int off = iRow * n;
                double sum = scratch[iRow];
                for (int j = iRow + 1; j < n; j++)
                {
                    sum -= t[off + j] * scratch[j];
                }

                double diag = t[off + iRow];
                if (Math.Abs(diag) <= FrancisTolerance)
                {
                    return false;
                }

                scratch[iRow] = sum / diag;
                iRow--;
            }
        }

        scratch.AsSpan().CopyTo(rhs);
        return true;
    }

    /// <summary>
    /// Computes the inverse of the original matrix using the Schur decomposition.
    /// </summary>
    /// <returns>The inverse of the original matrix.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> The inverse of a matrix is like the reciprocal of a number. Just as 1/x is the reciprocal of x,
    /// the inverse of a matrix A (written as A⁻¹) is a matrix that, when multiplied by A, gives the identity matrix.
    /// </para>
    /// <para>
    /// This method uses the Schur decomposition to find the inverse more efficiently than direct methods.
    /// It first inverts the simpler components (the unitary and upper triangular matrices) and then
    /// combines them to get the inverse of the original matrix.
    /// </para>
    /// </remarks>
    public override Matrix<T> Invert()
    {
        var invU = UnitaryMatrix.Transpose();
        var invS = SchurMatrix.InvertUpperTriangularMatrix();

        return invS.Multiply(invU);
    }
}
