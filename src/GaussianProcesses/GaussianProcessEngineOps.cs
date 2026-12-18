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
    internal static void AddAdaptiveJitter<T>(Matrix<T> K)
    {
        var numOps = MathHelper.GetNumericOperations<T>();
        double jitterValue = 1e-6;
        const double maxJitter = 1e-1;

        while (jitterValue <= maxJitter)
        {
            if (TryAddJitter(K, jitterValue))
                return;

            jitterValue *= 10;
        }

        AddToDiagonalInPlace(K, numOps.FromDouble(maxJitter));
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
    private static bool TryAddJitter<T>(Matrix<T> K, double jitterValue)
    {
        var numOps = MathHelper.GetNumericOperations<T>();
        var engine = AiDotNetEngine.Current;
        var candidate = AddToDiagonal(K, numOps.FromDouble(jitterValue));

        try
        {
            var chol = new CholeskyDecomposition<T>(candidate);
            var diagonal = Tensor<T>.FromVector(Diagonal(chol.L));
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
        if (rhs.Length == 0)
            return new Vector<T>(0);

        var engine = AiDotNetEngine.Current;
        var L = Tensor<T>.FromMatrix(lowerCholesky);
        var b = Tensor<T>.FromVector(rhs).Reshape(rhs.Length, 1);
        var y = LinalgDispatch<T>.SolveTriangular(L, b, upper: false);
        var x = LinalgDispatch<T>.SolveTriangular(engine.TensorTranspose(L), y, upper: true);
        return x.Reshape(rhs.Length).ToVector();
    }
}
