using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.GaussianProcesses;

/// <summary>
/// Whole-array engine helpers shared by the Gaussian process models (diagonal updates, finiteness checks).
/// </summary>
internal static class GaussianProcessEngineOps
{
    private static bool IsDirectCpu<T>()
        => AiDotNetEngine.Current.GetType() == typeof(CpuEngine)
            && !GraphMode.IsActive
            && GradientTape<T>.Current is null;

    private static bool IsDirectTensor<T>(Tensor<T> tensor)
        => tensor is not SparseTensor<T> && tensor.IsContiguous && !tensor.HasPendingGpuData;

    /// <summary>
    /// Returns <paramref name="matrix"/> + <paramref name="value"/> * I as a new matrix.
    /// </summary>
    internal static Matrix<T> AddToDiagonal<T>(Matrix<T> matrix, T value)
    {
        if (IsDirectCpu<T>() && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            int rows = matrix.Rows;
            int cols = matrix.Columns;
            var result = new Matrix<T>(rows, cols);
            if (rows == 0 || cols == 0)
                return result;

            var dstSpan = result.AsWritableSpan();
            matrix.AsSpan().CopyTo(dstSpan);
            int diag = Math.Min(rows, cols);
            int stride = cols + 1;
            if (typeof(T) == typeof(double))
            {
                double v = Unsafe.As<T, double>(ref value);
                ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dstSpan));
                for (int i = 0; i < diag; i++)
                    Unsafe.Add(ref dst, i * stride) += v;
            }
            else
            {
                float v = Unsafe.As<T, float>(ref value);
                ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dstSpan));
                for (int i = 0; i < diag; i++)
                    Unsafe.Add(ref dst, i * stride) += v;
            }

            return result;
        }

        var engine = AiDotNetEngine.Current;
        var identity = engine.TensorEye<T>(matrix.Rows);
        if (matrix.Columns != matrix.Rows)
            identity = engine.TensorSlice(
                engine.TensorEye<T>(Math.Max(matrix.Rows, matrix.Columns)),
                new[] { 0, 0 },
                new[] { matrix.Rows, matrix.Columns });

        return engine.TensorAdd(Tensor<T>.FromMatrix(matrix), engine.TensorMultiplyScalar(identity, value)).ToMatrix();
    }

    /// <summary>
    /// Returns <paramref name="matrix"/> + diag(<paramref name="diagonal"/>) as a new square matrix.
    /// </summary>
    internal static Matrix<T> AddToDiagonal<T>(Matrix<T> matrix, Vector<T> diagonal)
    {
        int rows = matrix.Rows;
        int cols = matrix.Columns;
        if (IsDirectCpu<T>() && rows == cols && diagonal.Length == rows
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            var result = new Matrix<T>(rows, cols);
            if (rows == 0)
                return result;

            var dstSpan = result.AsWritableSpan();
            matrix.AsSpan().CopyTo(dstSpan);
            int stride = cols + 1;
            if (typeof(T) == typeof(double))
            {
                ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dstSpan));
                ref double d = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(diagonal.AsSpan()));
                for (int i = 0; i < rows; i++)
                    Unsafe.Add(ref dst, i * stride) += Unsafe.Add(ref d, i);
            }
            else
            {
                ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dstSpan));
                ref float d = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(diagonal.AsSpan()));
                for (int i = 0; i < rows; i++)
                    Unsafe.Add(ref dst, i * stride) += Unsafe.Add(ref d, i);
            }

            return result;
        }

        var engine = AiDotNetEngine.Current;
        return engine.TensorAdd(Tensor<T>.FromMatrix(matrix), engine.TensorDiag(Tensor<T>.FromVector(diagonal))).ToMatrix();
    }

    /// <summary>
    /// Adds <paramref name="value"/> to every diagonal entry of <paramref name="matrix"/> in place.
    /// </summary>
    internal static void AddToDiagonalInPlace<T>(Matrix<T> matrix, T value)
    {
        if (IsDirectCpu<T>() && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            int rows = matrix.Rows;
            int cols = matrix.Columns;
            int diag = Math.Min(rows, cols);
            if (diag == 0)
                return;

            int stride = cols + 1;
            if (typeof(T) == typeof(double))
            {
                double v = Unsafe.As<T, double>(ref value);
                ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(matrix.AsWritableSpan()));
                for (int i = 0; i < diag; i++)
                    Unsafe.Add(ref dst, i * stride) += v;
            }
            else
            {
                float v = Unsafe.As<T, float>(ref value);
                ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(matrix.AsWritableSpan()));
                for (int i = 0; i < diag; i++)
                    Unsafe.Add(ref dst, i * stride) += v;
            }

            return;
        }

        var updated = AddToDiagonal(matrix, value);
        updated.AsSpan().CopyTo(matrix.AsWritableSpan());
    }

    /// <summary>
    /// Adds diag(<paramref name="diagonal"/>) to <paramref name="matrix"/> in place.
    /// </summary>
    internal static void AddToDiagonalInPlace<T>(Matrix<T> matrix, Vector<T> diagonal)
    {
        int rows = matrix.Rows;
        int cols = matrix.Columns;
        if (IsDirectCpu<T>() && rows == cols && diagonal.Length == rows
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            if (rows == 0)
                return;

            int stride = cols + 1;
            if (typeof(T) == typeof(double))
            {
                ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(matrix.AsWritableSpan()));
                ref double d = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(diagonal.AsSpan()));
                for (int i = 0; i < rows; i++)
                    Unsafe.Add(ref dst, i * stride) += Unsafe.Add(ref d, i);
            }
            else
            {
                ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(matrix.AsWritableSpan()));
                ref float d = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(diagonal.AsSpan()));
                for (int i = 0; i < rows; i++)
                    Unsafe.Add(ref dst, i * stride) += Unsafe.Add(ref d, i);
            }

            return;
        }

        var updated = AddToDiagonal(matrix, diagonal);
        updated.AsSpan().CopyTo(matrix.AsWritableSpan());
    }

    /// <summary>
    /// Main diagonal of a matrix as a vector.
    /// </summary>
    internal static Vector<T> Diagonal<T>(Matrix<T> matrix)
    {
        if (IsDirectCpu<T>())
        {
            int diag = Math.Min(matrix.Rows, matrix.Columns);
            var result = new Vector<T>(diag);
            if (diag == 0)
                return result;

            int stride = matrix.Columns + 1;
            ref T src = ref MemoryMarshal.GetReference(matrix.AsSpan());
            ref T dst = ref MemoryMarshal.GetReference(result.AsWritableSpan());
            for (int i = 0; i < diag; i++)
                Unsafe.Add(ref dst, i) = Unsafe.Add(ref src, i * stride);
            return result;
        }

        return AiDotNetEngine.Current.TensorDiagonal(Tensor<T>.FromMatrix(matrix)).ToVector();
    }

    private static bool AllFiniteSpan<T>(ReadOnlySpan<T> span)
    {
        int n = span.Length;
        if (n == 0)
            return true;

        if (typeof(T) == typeof(double))
        {
            ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(span));
            for (int i = 0; i < n; i++)
            {
                double v = Unsafe.Add(ref src, i);
                if (double.IsNaN(v) || double.IsInfinity(v))
                    return false;
            }

            return true;
        }

        ref float fsrc = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(span));
        for (int i = 0; i < n; i++)
        {
            float v = Unsafe.Add(ref fsrc, i);
            if (float.IsNaN(v) || float.IsInfinity(v))
                return false;
        }

        return true;
    }

    /// <summary>
    /// True when every element is finite (no NaN and no infinity). An empty tensor is finite.
    /// </summary>
    internal static bool AllFinite<T>(Tensor<T> values)
    {
        if (values.Length == 0)
            return true;

        if (IsDirectCpu<T>() && IsDirectTensor(values)
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            return AllFiniteSpan(values.AsSpan());
        }

        var engine = AiDotNetEngine.Current;
        return engine.TensorMinValue(engine.TensorIsFinite(values)) != AiDotNet.Tensors.Bit.False;
    }

    /// <summary>
    /// True when every element is finite (no NaN and no infinity). An empty vector is finite.
    /// </summary>
    internal static bool AllFinite<T>(Vector<T> values)
    {
        if (values.Length == 0)
            return true;

        if (IsDirectCpu<T>() && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
            return AllFiniteSpan(values.AsSpan());

        return AllFinite(Tensor<T>.FromVector(values));
    }

    /// <summary>
    /// True when every element is finite (no NaN and no infinity). An empty matrix is finite.
    /// </summary>
    internal static bool AllFinite<T>(Matrix<T> values)
    {
        if (values.Rows == 0 || values.Columns == 0)
            return true;

        if (IsDirectCpu<T>() && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
            return AllFiniteSpan(values.AsSpan());

        return AllFinite(Tensor<T>.FromMatrix(values));
    }

    /// <summary>
    /// Adds the smallest jitter from 1e-6, 1e-5, ..., 1e-1 to the diagonal of <paramref name="K"/> (in place) for
    /// which the Cholesky factor exists and is well conditioned (max/min diagonal of L below 1e8). Kernels such as
    /// Exponential or Laplacian give matrices where Cholesky succeeds but substitution amplifies errors to NaN; the
    /// diagonal ratio catches them. When no jitter qualifies, 1e-1 is added.
    /// </summary>
    /// <summary>
    /// Adds adaptive jitter to the diagonal of <paramref name="K"/> and returns the resulting lower Cholesky factor
    /// when a well-conditioned factor is found, avoiding a redundant second Cholesky factorization by the caller.
    /// </summary>
    internal static Matrix<T>? AddAdaptiveJitterAndGetCholesky<T>(Matrix<T> K)
    {
        var numOps = MathHelper.GetNumericOperations<T>();
        double jitterValue = 1e-6;
        const double maxJitter = 1e-1;

        while (jitterValue <= maxJitter)
        {
            if (TryAddJitter(K, jitterValue, out var lower))
                return lower;

            jitterValue *= 10;
        }

        AddToDiagonalInPlace(K, numOps.FromDouble(maxJitter));
        return null;
    }

    internal static void AddAdaptiveJitter<T>(Matrix<T> K)
    {
        _ = AddAdaptiveJitterAndGetCholesky(K);
    }

    /// <summary>
    /// Writes K + <paramref name="jitterValue"/> I into <paramref name="K"/> when its Cholesky factor exists and is
    /// well conditioned (max/min diagonal ratio below 1e8); otherwise leaves <paramref name="K"/> unchanged and
    /// returns false.
    /// </summary>
    /// <remarks>
    /// The jitter is tried on a copy. Adding it in place and subtracting it again after a failed attempt does not
    /// restore the diagonal in floating point ((1 + 1e-6) - 1e-6 is 0.99999994 in single precision), so the
    /// diagonal would drift with every rejected jitter.
    /// </remarks>
    private static bool TryAddJitter<T>(Matrix<T> K, double jitterValue, out Matrix<T>? lower)
    {
        lower = null;
        var numOps = MathHelper.GetNumericOperations<T>();
        var engine = AiDotNetEngine.Current;
        var candidate = AddToDiagonal(K, numOps.FromDouble(jitterValue));

        try
        {
            var chol = new CholeskyDecomposition<T>(candidate);
            var L = chol.L;
            var diagonal = Tensor<T>.FromVector(Diagonal(L));
            bool wellConditioned = diagonal.Length == 0;
            if (!wellConditioned && AllFinite(diagonal))
            {
                T minDiag = engine.TensorMinValue(diagonal);
                T maxDiag = engine.TensorMaxValue(diagonal);
                wellConditioned = numOps.GreaterThan(minDiag, numOps.Zero)
                    && numOps.LessThan(numOps.Divide(maxDiag, minDiag), numOps.FromDouble(1e8));
            }

            if (wellConditioned)
            {
                K.SetSubMatrix(0, 0, candidate);
                lower = L;
                return true;
            }
        }
        catch (ArgumentException)
        {
            // Cholesky failed - K is untouched, so a larger value can be tried.
        }

        return false;
    }

    /// <summary>
    /// Rows of <paramref name="matrix"/> at <paramref name="rows"/>, in the given order.
    /// </summary>
    internal static Matrix<T> SelectRows<T>(Matrix<T> matrix, int[] rows)
    {
        if (IsDirectCpu<T>())
        {
            int cols = matrix.Columns;
            int outRows = rows.Length;
            int srcRows = matrix.Rows;
            bool valid = true;
            for (int i = 0; i < outRows; i++)
            {
                if ((uint)rows[i] >= (uint)srcRows)
                {
                    valid = false;
                    break;
                }
            }

            if (valid)
            {
                var result = new Matrix<T>(outRows, cols);
                if (outRows > 0 && cols > 0)
                {
                    var srcSpan = matrix.AsSpan();
                    var dstSpan = result.AsWritableSpan();
                    for (int i = 0; i < outRows; i++)
                        srcSpan.Slice(rows[i] * cols, cols).CopyTo(dstSpan.Slice(i * cols, cols));
                }

                return result;
            }
        }

        var index = new Tensor<int>(rows, new[] { rows.Length });
        return AiDotNetEngine.Current.TensorIndexSelect(Tensor<T>.FromMatrix(matrix), index, 0).ToMatrix();
    }

    /// <summary>
    /// Elements of <paramref name="vector"/> at <paramref name="indices"/>, in the given order.
    /// </summary>
    internal static Vector<T> Select<T>(Vector<T> vector, int[] indices)
    {
        if (IsDirectCpu<T>())
        {
            int outLen = indices.Length;
            int srcLen = vector.Length;
            bool valid = true;
            for (int i = 0; i < outLen; i++)
            {
                if ((uint)indices[i] >= (uint)srcLen)
                {
                    valid = false;
                    break;
                }
            }

            if (valid)
            {
                var result = new Vector<T>(outLen);
                if (outLen > 0)
                {
                    ref T src = ref MemoryMarshal.GetReference(vector.AsSpan());
                    ref T dst = ref MemoryMarshal.GetReference(result.AsWritableSpan());
                    for (int i = 0; i < outLen; i++)
                        Unsafe.Add(ref dst, i) = Unsafe.Add(ref src, indices[i]);
                }

                return result;
            }
        }

        var index = new Tensor<int>(indices, new[] { indices.Length });
        return AiDotNetEngine.Current.TensorIndexSelect(Tensor<T>.FromVector(vector), index, 0).ToVector();
    }

    /// <summary>
    /// Engine Cholesky factor of <paramref name="A"/> when it equals the pivot-floored factor
    /// L_jj = sqrt(max(A_jj - Σ_k L_jk², <paramref name="floor"/>)); null when a pivot needs the floor.
    /// </summary>
    /// <remarks>
    /// When the standard factorization succeeds and no pivot falls below the floor the clamped and standard
    /// factors are identical. On null the caller runs the sequential clamped factorization, because clamping
    /// one pivot changes every later column.
    /// </remarks>
    internal static Tensor<T>? UnclampedCholesky<T>(Matrix<T> A, T floor)
    {
        var numOps = MathHelper.GetNumericOperations<T>();
        var engine = AiDotNetEngine.Current;
        if (A.Rows == 0)
            return new Tensor<T>(new[] { 0, 0 });

        var (factor, info) = LinalgDispatch<T>.CholeskyEx(Tensor<T>.FromMatrix(A), upper: false);
        if (engine.TensorCountNonzero(info) == 0 && AllFinite(factor)
            && !numOps.LessThan(engine.TensorMinValue(engine.TensorSquare(engine.TensorDiagonal(factor))), floor))
        {
            return factor;
        }

        return null;
    }

    /// <summary>
    /// Computes the lower Cholesky factor L of symmetric positive-definite <paramref name="A"/> = L Lᵀ
    /// via whole-tensor <see cref="LinalgDispatch{T}.CholeskyEx"/> without throwing on non-SPD inputs.
    /// </summary>
    internal static bool TryCholeskyLower<T>(Matrix<T> A, out Matrix<T> lower)
    {
        if (A.Rows == 0)
        {
            lower = new Matrix<T>(0, 0);
            return true;
        }

        var numOps = MathHelper.GetNumericOperations<T>();
        var engine = AiDotNetEngine.Current;
        var (factor, info) = LinalgDispatch<T>.CholeskyEx(Tensor<T>.FromMatrix(A), upper: false);
        if (engine.TensorCountNonzero(info) == 0 && AllFinite(factor)
            && numOps.GreaterThan(engine.TensorMinValue(engine.TensorDiagonal(factor)), numOps.Zero))
        {
            lower = factor.ToMatrix();
            return true;
        }

        lower = Matrix<T>.Empty();
        return false;
    }

    /// <summary>
    /// Symmetrizes a square matrix in place: A[i,j] = A[j,i] = 0.5 * (A[i,j] + A[j,i]).
    /// </summary>
    internal static void SymmetrizeInPlace<T>(Matrix<T> matrix)
    {
        int n = matrix.Rows;
        if (n <= 1 || matrix.Columns != n)
            return;

        if (IsDirectCpu<T>() && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            if (typeof(T) == typeof(double))
            {
                ref double data = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(matrix.AsWritableSpan()));
                for (int i = 0; i < n; i++)
                {
                    int rowI = i * n;
                    for (int j = i + 1; j < n; j++)
                    {
                        double avg = 0.5 * (Unsafe.Add(ref data, rowI + j) + Unsafe.Add(ref data, j * n + i));
                        Unsafe.Add(ref data, rowI + j) = avg;
                        Unsafe.Add(ref data, j * n + i) = avg;
                    }
                }
                return;
            }
            else
            {
                ref float data = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(matrix.AsWritableSpan()));
                for (int i = 0; i < n; i++)
                {
                    int rowI = i * n;
                    for (int j = i + 1; j < n; j++)
                    {
                        float avg = 0.5f * (Unsafe.Add(ref data, rowI + j) + Unsafe.Add(ref data, j * n + i));
                        Unsafe.Add(ref data, rowI + j) = avg;
                        Unsafe.Add(ref data, j * n + i) = avg;
                    }
                }
                return;
            }
        }

        var engine = AiDotNetEngine.Current;
        var numOps = MathHelper.GetNumericOperations<T>();
        var t = Tensor<T>.FromMatrix(matrix);
        var sym = engine.TensorDivideScalar(engine.TensorAdd(t, engine.TensorTranspose(t)), numOps.FromDouble(2.0)).ToMatrix();
        sym.AsSpan().CopyTo(matrix.AsWritableSpan());
    }

    /// <summary>
    /// Computes the quadratic form b^T (L L^T)^{-1} b = ||L^{-1} b||_2^2 using only forward substitution,
    /// avoiding backward substitution and heap allocations on CPU for double/float.
    /// Returns false if any intermediate value is non-finite.
    /// </summary>
    internal static bool TrySolveCholeskyQuadForm<T>(Matrix<T> lowerCholesky, Vector<T> rhs, out T quadForm)
    {
        var numOps = MathHelper.GetNumericOperations<T>();
        int n = rhs.Length;
        if (n == 0)
        {
            quadForm = numOps.Zero;
            return true;
        }

        if (IsDirectCpu<T>() && lowerCholesky.Rows == n && lowerCholesky.Columns == n
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            if (typeof(T) == typeof(double))
            {
                double[]? rented = n > 256 ? System.Buffers.ArrayPool<double>.Shared.Rent(n) : null;
                Span<double> w = rented is not null ? rented.AsSpan(0, n) : stackalloc double[n];
                try
                {
                    ref double lRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(lowerCholesky.AsSpan()));
                    ref double bRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(rhs.AsSpan()));
                    ref double wRef = ref MemoryMarshal.GetReference(w);

                    double normSq = 0.0;
                    for (int i = 0; i < n; i++)
                    {
                        int rowOffset = i * n;
                        double sum = Unsafe.Add(ref bRef, i);
                        for (int j = 0; j < i; j++)
                            sum -= Unsafe.Add(ref lRef, rowOffset + j) * Unsafe.Add(ref wRef, j);
                        double wi = sum / Unsafe.Add(ref lRef, rowOffset + i);
                        if (double.IsNaN(wi) || double.IsInfinity(wi))
                        {
                            quadForm = numOps.Zero;
                            return false;
                        }
                        Unsafe.Add(ref wRef, i) = wi;
                        normSq += wi * wi;
                    }

                    if (double.IsNaN(normSq) || double.IsInfinity(normSq))
                    {
                        quadForm = numOps.Zero;
                        return false;
                    }

                    quadForm = Unsafe.As<double, T>(ref normSq);
                    return true;
                }
                finally
                {
                    if (rented is not null)
                        System.Buffers.ArrayPool<double>.Shared.Return(rented);
                }
            }
            else
            {
                float[]? rented = n > 256 ? System.Buffers.ArrayPool<float>.Shared.Rent(n) : null;
                Span<float> w = rented is not null ? rented.AsSpan(0, n) : stackalloc float[n];
                try
                {
                    ref float lRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(lowerCholesky.AsSpan()));
                    ref float bRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(rhs.AsSpan()));
                    ref float wRef = ref MemoryMarshal.GetReference(w);

                    float normSq = 0.0f;
                    for (int i = 0; i < n; i++)
                    {
                        int rowOffset = i * n;
                        float sum = Unsafe.Add(ref bRef, i);
                        for (int j = 0; j < i; j++)
                            sum -= Unsafe.Add(ref lRef, rowOffset + j) * Unsafe.Add(ref wRef, j);
                        float wi = sum / Unsafe.Add(ref lRef, rowOffset + i);
                        if (float.IsNaN(wi) || float.IsInfinity(wi))
                        {
                            quadForm = numOps.Zero;
                            return false;
                        }
                        Unsafe.Add(ref wRef, i) = wi;
                        normSq += wi * wi;
                    }

                    if (float.IsNaN(normSq) || float.IsInfinity(normSq))
                    {
                        quadForm = numOps.Zero;
                        return false;
                    }

                    quadForm = Unsafe.As<float, T>(ref normSq);
                    return true;
                }
                finally
                {
                    if (rented is not null)
                        System.Buffers.ArrayPool<float>.Shared.Return(rented);
                }
            }
        }

        var v = SolveCholesky(lowerCholesky, rhs);
        if (!AllFinite(v))
        {
            quadForm = numOps.Zero;
            return false;
        }
        quadForm = rhs.DotProduct(v);
        return true;
    }

    /// <summary>
    /// Solves (L Lᵀ) X = <paramref name="rhs"/> for matrix right-hand sides via two triangular solves in O(m² k).
    /// </summary>
    internal static Matrix<T> SolveCholesky<T>(Matrix<T> lowerCholesky, Matrix<T> rhs)
    {
        var engine = AiDotNetEngine.Current;
        var L = Tensor<T>.FromMatrix(lowerCholesky);
        var y = LinalgDispatch<T>.SolveTriangular(L, Tensor<T>.FromMatrix(rhs), upper: false);
        return LinalgDispatch<T>.SolveTriangular(engine.TensorTranspose(L), y, upper: true).ToMatrix();
    }

    /// <summary>
    /// Solves (L Lᵀ) x = <paramref name="rhs"/> for a vector right-hand side via two triangular solves in O(m²).
    /// </summary>
    internal static Vector<T> SolveCholesky<T>(Matrix<T> lowerCholesky, Vector<T> rhs)
    {
        int n = rhs.Length;
        if (n == 0)
            return new Vector<T>(0);

        if (IsDirectCpu<T>() && lowerCholesky.Rows == n && lowerCholesky.Columns == n
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            var result = new Vector<T>(n);
            if (typeof(T) == typeof(double))
            {
                ref double lRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(lowerCholesky.AsSpan()));
                ref double bRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(rhs.AsSpan()));
                ref double xRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));

                // Forward substitution: L * y = b (stored in xRef)
                for (int i = 0; i < n; i++)
                {
                    int rowOffset = i * n;
                    double sum = Unsafe.Add(ref bRef, i);
                    for (int j = 0; j < i; j++)
                        sum -= Unsafe.Add(ref lRef, rowOffset + j) * Unsafe.Add(ref xRef, j);
                    Unsafe.Add(ref xRef, i) = sum / Unsafe.Add(ref lRef, rowOffset + i);
                }

                // Back substitution: L^T * x = y (in-place in xRef, reading row i of L contiguously)
                for (int i = n - 1; i >= 0; i--)
                {
                    int rowOffset = i * n;
                    double xi = Unsafe.Add(ref xRef, i) / Unsafe.Add(ref lRef, rowOffset + i);
                    Unsafe.Add(ref xRef, i) = xi;
                    for (int j = 0; j < i; j++)
                        Unsafe.Add(ref xRef, j) -= Unsafe.Add(ref lRef, rowOffset + j) * xi;
                }

                return result;
            }
            else
            {
                ref float lRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(lowerCholesky.AsSpan()));
                ref float bRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(rhs.AsSpan()));
                ref float xRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));

                for (int i = 0; i < n; i++)
                {
                    int rowOffset = i * n;
                    float sum = Unsafe.Add(ref bRef, i);
                    for (int j = 0; j < i; j++)
                        sum -= Unsafe.Add(ref lRef, rowOffset + j) * Unsafe.Add(ref xRef, j);
                    Unsafe.Add(ref xRef, i) = sum / Unsafe.Add(ref lRef, rowOffset + i);
                }

                for (int i = n - 1; i >= 0; i--)
                {
                    int rowOffset = i * n;
                    float xi = Unsafe.Add(ref xRef, i) / Unsafe.Add(ref lRef, rowOffset + i);
                    Unsafe.Add(ref xRef, i) = xi;
                    for (int j = 0; j < i; j++)
                        Unsafe.Add(ref xRef, j) -= Unsafe.Add(ref lRef, rowOffset + j) * xi;
                }

                return result;
            }
        }

        var engine = AiDotNetEngine.Current;
        var L = Tensor<T>.FromMatrix(lowerCholesky);
        var b = Tensor<T>.FromVector(rhs).Reshape(n, 1);
        var y = LinalgDispatch<T>.SolveTriangular(L, b, upper: false);
        var x = LinalgDispatch<T>.SolveTriangular(engine.TensorTranspose(L), y, upper: true);
        return x.Reshape(n).ToVector();
    }

    /// <summary>
    /// Computes the pairwise kernel matrix K[i, j] = kernel(X1[i], X2[j]) without O(N^2) row allocations.
    /// Uses direct span fast paths for GaussianKernel and closed-form MaternKernel on CPU.
    /// </summary>
    internal static Matrix<T> CalculateKernelMatrix<T>(
        IKernelFunction<T> kernel,
        Matrix<T> X1,
        Matrix<T> X2,
        bool symmetric = false)
    {
        int n1 = X1.Rows;
        int n2 = X2.Rows;
        int d = X1.Columns;
        var K = new Matrix<T>(n1, n2);
        if (n1 == 0 || n2 == 0)
            return K;

        if (IsDirectCpu<T>() && (typeof(T) == typeof(double) || typeof(T) == typeof(float)) && X1.Columns == X2.Columns)
        {
            if (kernel.GetType() == typeof(AiDotNet.Kernels.GaussianKernel<T>) && kernel is AiDotNet.Kernels.GaussianKernel<T> gk)
            {
                double twoSigmaSq = 2.0 * gk.Sigma * gk.Sigma;
                if (typeof(T) == typeof(double))
                {
                    ComputeGaussianMatrixDouble(X1.AsSpan(), X2.AsSpan(), K.AsWritableSpan(), n1, n2, d, twoSigmaSq, symmetric);
                    return K;
                }
                else
                {
                    ComputeGaussianMatrixFloat(X1.AsSpan(), X2.AsSpan(), K.AsWritableSpan(), n1, n2, d, twoSigmaSq, symmetric);
                    return K;
                }
            }

            if (kernel.GetType() == typeof(AiDotNet.Kernels.MaternKernel<T>) && kernel is AiDotNet.Kernels.MaternKernel<T> mk
                && mk.ClosedFormKind != AiDotNet.Kernels.MaternKernel<T>.MaternClosedFormKind.None)
            {
                if (typeof(T) == typeof(double))
                {
                    ComputeMaternMatrixDouble(X1.AsSpan(), X2.AsSpan(), K.AsWritableSpan(), n1, n2, d, mk.ClosedFormKind, mk.LengthScale, mk.Variance, symmetric);
                    return K;
                }
            }
        }

        // General fallback: extract rows once O(N1 + N2) instead of O(N1 * N2).
        var rows1 = new Vector<T>[n1];
        for (int i = 0; i < n1; i++) rows1[i] = X1.GetRow(i);

        if (symmetric && n1 == n2)
        {
            ref T dst = ref MemoryMarshal.GetReference(K.AsWritableSpan());
            for (int i = 0; i < n1; i++)
            {
                BuildCancellation.ThrowIfRequested();
                Vector<T> ri = rows1[i];
                int rowOffset = i * n2;
                Unsafe.Add(ref dst, rowOffset + i) = kernel.Calculate(ri, ri);
                for (int j = i + 1; j < n2; j++)
                {
                    T val = kernel.Calculate(ri, rows1[j]);
                    Unsafe.Add(ref dst, rowOffset + j) = val;
                    Unsafe.Add(ref dst, j * n2 + i) = val;
                }
            }

            return K;
        }

        var rows2 = ReferenceEquals(X1, X2) ? rows1 : new Vector<T>[n2];
        if (!ReferenceEquals(X1, X2))
        {
            for (int j = 0; j < n2; j++) rows2[j] = X2.GetRow(j);
        }

        ref T dstAll = ref MemoryMarshal.GetReference(K.AsWritableSpan());
        for (int i = 0; i < n1; i++)
        {
            BuildCancellation.ThrowIfRequested();
            Vector<T> ri = rows1[i];
            int rowOffset = i * n2;
            for (int j = 0; j < n2; j++)
            {
                Unsafe.Add(ref dstAll, rowOffset + j) = kernel.Calculate(ri, rows2[j]);
            }
        }

        return K;
    }

    /// <summary>
    /// Computes the kernel vector k[i] = kernel(X[i], x) without per-row allocations for common kernels.
    /// </summary>
    internal static Vector<T> CalculateKernelVector<T>(IKernelFunction<T> kernel, Matrix<T> X, Vector<T> x)
    {
        int n = X.Rows;
        int d = X.Columns;
        var k = new Vector<T>(n);
        if (n == 0)
            return k;

        if (IsDirectCpu<T>() && (typeof(T) == typeof(double) || typeof(T) == typeof(float)) && d == x.Length)
        {
            if (kernel.GetType() == typeof(AiDotNet.Kernels.GaussianKernel<T>) && kernel is AiDotNet.Kernels.GaussianKernel<T> gk)
            {
                double twoSigmaSq = 2.0 * gk.Sigma * gk.Sigma;
                if (typeof(T) == typeof(double))
                {
                    ref double xSrc = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(X.AsSpan()));
                    ref double qSrc = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(x.AsSpan()));
                    ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(k.AsWritableSpan()));
                    for (int i = 0; i < n; i++)
                    {
                        ref double row = ref Unsafe.Add(ref xSrc, i * d);
                        double sq = 0.0;
                        for (int c = 0; c < d; c++)
                        {
                            double diff = Unsafe.Add(ref row, c) - Unsafe.Add(ref qSrc, c);
                            sq += diff * diff;
                        }
                        Unsafe.Add(ref dst, i) = Math.Exp(-sq / twoSigmaSq);
                    }
                    return k;
                }
                else
                {
                    ref float xSrc = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(X.AsSpan()));
                    ref float qSrc = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(x.AsSpan()));
                    ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(k.AsWritableSpan()));
                    for (int i = 0; i < n; i++)
                    {
                        ref float row = ref Unsafe.Add(ref xSrc, i * d);
                        float sq = 0.0f;
                        for (int c = 0; c < d; c++)
                        {
                            float diff = Unsafe.Add(ref row, c) - Unsafe.Add(ref qSrc, c);
                            sq += diff * diff;
                        }
                        Unsafe.Add(ref dst, i) = (float)Math.Exp(-sq / twoSigmaSq);
                    }
                    return k;
                }
            }
        }

        Span<T> kSpan = k.AsWritableSpan();
        for (int i = 0; i < n; i++)
        {
            BuildCancellation.ThrowIfRequested();
            kSpan[i] = kernel.Calculate(X.GetRow(i), x);
        }

        return k;
    }

    /// <summary>
    /// Computes the self-similarity diagonal diag[i] = kernel(X[i], X[i]).
    /// </summary>
    internal static Vector<T> CalculateKernelDiagonal<T>(IKernelFunction<T> kernel, Matrix<T> X)
    {
        int n = X.Rows;
        var diag = new Vector<T>(n);
        if (n == 0)
            return diag;

        if (kernel.GetType() == typeof(AiDotNet.Kernels.GaussianKernel<T>))
        {
            T one = MathHelper.GetNumericOperations<T>().One;
            diag.AsWritableSpan().Fill(one);
            return diag;
        }

        if (kernel.GetType() == typeof(AiDotNet.Kernels.MaternKernel<T>) && kernel is AiDotNet.Kernels.MaternKernel<T> mk)
        {
            T variance = MathHelper.GetNumericOperations<T>().FromDouble(mk.Variance);
            diag.AsWritableSpan().Fill(variance);
            return diag;
        }

        Span<T> diagSpan = diag.AsWritableSpan();
        for (int i = 0; i < n; i++)
        {
            BuildCancellation.ThrowIfRequested();
            var row = X.GetRow(i);
            diagSpan[i] = kernel.Calculate(row, row);
        }

        return diag;
    }

    /// <summary>
    /// Returns a new matrix where column j is scaled by <paramref name="columnScales"/>[j]
    /// (equivalent to <paramref name="matrix"/> * diag(<paramref name="columnScales"/>) in O(rows * cols) without allocating a dense diagonal matrix).
    /// </summary>
    internal static Matrix<T> ScaleColumns<T>(Matrix<T> matrix, Vector<T> columnScales)
    {
        int rows = matrix.Rows;
        int cols = matrix.Columns;
        if (columnScales.Length != cols)
        {
            throw new ArgumentException(
                $"Column scales length ({columnScales.Length}) must match matrix column count ({cols}).",
                nameof(columnScales));
        }

        var result = new Matrix<T>(rows, cols);
        if (rows == 0 || cols == 0)
            return result;

        if (IsDirectCpu<T>() && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            if (typeof(T) == typeof(double))
            {
                ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(matrix.AsSpan()));
                ref double scale = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(columnScales.AsSpan()));
                ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                for (int i = 0; i < rows; i++)
                {
                    int rowOffset = i * cols;
                    for (int j = 0; j < cols; j++)
                        Unsafe.Add(ref dst, rowOffset + j) = Unsafe.Add(ref src, rowOffset + j) * Unsafe.Add(ref scale, j);
                }
                return result;
            }
            else
            {
                ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(matrix.AsSpan()));
                ref float scale = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(columnScales.AsSpan()));
                ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                for (int i = 0; i < rows; i++)
                {
                    int rowOffset = i * cols;
                    for (int j = 0; j < cols; j++)
                        Unsafe.Add(ref dst, rowOffset + j) = Unsafe.Add(ref src, rowOffset + j) * Unsafe.Add(ref scale, j);
                }
                return result;
            }
        }

        return matrix.Multiply(columnScales.CreateDiagonal());
    }

    private static void ComputeGaussianMatrixDouble<T>(
        ReadOnlySpan<T> x1Span, ReadOnlySpan<T> x2Span, Span<T> dstSpan,
        int n1, int n2, int d, double twoSigmaSq, bool symmetric)
    {
        ref double s1 = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(x1Span));
        ref double s2 = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(x2Span));
        ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dstSpan));

        if (symmetric && n1 == n2)
        {
            for (int i = 0; i < n1; i++)
            {
                BuildCancellation.ThrowIfRequested();
                ref double r1 = ref Unsafe.Add(ref s1, i * d);
                int rowOffset = i * n2;
                Unsafe.Add(ref dst, rowOffset + i) = 1.0;
                for (int j = i + 1; j < n2; j++)
                {
                    ref double r2 = ref Unsafe.Add(ref s2, j * d);
                    double sq = 0.0;
                    for (int c = 0; c < d; c++)
                    {
                        double diff = Unsafe.Add(ref r1, c) - Unsafe.Add(ref r2, c);
                        sq += diff * diff;
                    }
                    double val = Math.Exp(-sq / twoSigmaSq);
                    Unsafe.Add(ref dst, rowOffset + j) = val;
                    Unsafe.Add(ref dst, j * n2 + i) = val;
                }
            }
        }
        else
        {
            for (int i = 0; i < n1; i++)
            {
                BuildCancellation.ThrowIfRequested();
                ref double r1 = ref Unsafe.Add(ref s1, i * d);
                int rowOffset = i * n2;
                for (int j = 0; j < n2; j++)
                {
                    ref double r2 = ref Unsafe.Add(ref s2, j * d);
                    double sq = 0.0;
                    for (int c = 0; c < d; c++)
                    {
                        double diff = Unsafe.Add(ref r1, c) - Unsafe.Add(ref r2, c);
                        sq += diff * diff;
                    }
                    Unsafe.Add(ref dst, rowOffset + j) = Math.Exp(-sq / twoSigmaSq);
                }
            }
        }
    }

    private static void ComputeGaussianMatrixFloat<T>(
        ReadOnlySpan<T> x1Span, ReadOnlySpan<T> x2Span, Span<T> dstSpan,
        int n1, int n2, int d, double twoSigmaSq, bool symmetric)
    {
        ref float s1 = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(x1Span));
        ref float s2 = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(x2Span));
        ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dstSpan));

        if (symmetric && n1 == n2)
        {
            for (int i = 0; i < n1; i++)
            {
                BuildCancellation.ThrowIfRequested();
                ref float r1 = ref Unsafe.Add(ref s1, i * d);
                int rowOffset = i * n2;
                Unsafe.Add(ref dst, rowOffset + i) = 1.0f;
                for (int j = i + 1; j < n2; j++)
                {
                    ref float r2 = ref Unsafe.Add(ref s2, j * d);
                    float sq = 0.0f;
                    for (int c = 0; c < d; c++)
                    {
                        float diff = Unsafe.Add(ref r1, c) - Unsafe.Add(ref r2, c);
                        sq += diff * diff;
                    }
                    float val = (float)Math.Exp(-sq / twoSigmaSq);
                    Unsafe.Add(ref dst, rowOffset + j) = val;
                    Unsafe.Add(ref dst, j * n2 + i) = val;
                }
            }
        }
        else
        {
            for (int i = 0; i < n1; i++)
            {
                BuildCancellation.ThrowIfRequested();
                ref float r1 = ref Unsafe.Add(ref s1, i * d);
                int rowOffset = i * n2;
                for (int j = 0; j < n2; j++)
                {
                    ref float r2 = ref Unsafe.Add(ref s2, j * d);
                    float sq = 0.0f;
                    for (int c = 0; c < d; c++)
                    {
                        float diff = Unsafe.Add(ref r1, c) - Unsafe.Add(ref r2, c);
                        sq += diff * diff;
                    }
                    Unsafe.Add(ref dst, rowOffset + j) = (float)Math.Exp(-sq / twoSigmaSq);
                }
            }
        }
    }

    private static void ComputeMaternMatrixDouble<T>(
        ReadOnlySpan<T> x1Span, ReadOnlySpan<T> x2Span, Span<T> dstSpan,
        int n1, int n2, int d,
        AiDotNet.Kernels.MaternKernel<T>.MaternClosedFormKind kind,
        double lengthScale, double variance, bool symmetric)
    {
        ref double s1 = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(x1Span));
        ref double s2 = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(x2Span));
        ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dstSpan));

        double invL = 1.0 / lengthScale;

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        double Eval(double sq)
            => AiDotNet.Kernels.MaternKernel<T>.EvaluateClosedFormDouble(Math.Sqrt(sq), kind, invL, variance);

        if (symmetric && n1 == n2)
        {
            for (int i = 0; i < n1; i++)
            {
                BuildCancellation.ThrowIfRequested();
                ref double r1 = ref Unsafe.Add(ref s1, i * d);
                int rowOffset = i * n2;
                Unsafe.Add(ref dst, rowOffset + i) = variance;
                for (int j = i + 1; j < n2; j++)
                {
                    ref double r2 = ref Unsafe.Add(ref s2, j * d);
                    double sq = 0.0;
                    for (int c = 0; c < d; c++)
                    {
                        double diff = Unsafe.Add(ref r1, c) - Unsafe.Add(ref r2, c);
                        sq += diff * diff;
                    }
                    double val = Eval(sq);
                    Unsafe.Add(ref dst, rowOffset + j) = val;
                    Unsafe.Add(ref dst, j * n2 + i) = val;
                }
            }
        }
        else
        {
            for (int i = 0; i < n1; i++)
            {
                BuildCancellation.ThrowIfRequested();
                ref double r1 = ref Unsafe.Add(ref s1, i * d);
                int rowOffset = i * n2;
                for (int j = 0; j < n2; j++)
                {
                    ref double r2 = ref Unsafe.Add(ref s2, j * d);
                    double sq = 0.0;
                    for (int c = 0; c < d; c++)
                    {
                        double diff = Unsafe.Add(ref r1, c) - Unsafe.Add(ref r2, c);
                        sq += diff * diff;
                    }
                    Unsafe.Add(ref dst, rowOffset + j) = Eval(sq);
                }
            }
        }
    }
}
