using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using AiDotNet.Helpers;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.Interfaces;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Solvers;

/// <summary>
/// Whole-tensor building blocks shared by the solvers' input validation: element-wise flags as 0/1 masks of
/// <typeparamref name="T"/> and the first flagged position in row-major order, which is the element a scalar
/// scan would have stopped at.
/// </summary>
/// <typeparam name="T">The numeric element type.</typeparam>
internal static class SolverTensorOps<T>
{
    private static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();

    internal static IEngine Engine => AiDotNetEngine.Current;

    private static bool CanUseCpuFastPath()
        => Engine.GetType() == typeof(CpuEngine) && !GraphMode.IsActive && GradientTape<T>.Current is null;

    private static bool IsDenseHost(Tensor<T> tensor)
        => tensor is not SparseTensor<T> && tensor.IsContiguous && !tensor.HasPendingGpuData;

    /// <summary>A rank-1 tensor holding a copy of <paramref name="vector"/>.</summary>
    internal static Tensor<T> AsTensor(Vector<T> vector) => Tensor<T>.FromVector(vector);

    /// <summary>A rank-2 tensor holding a copy of <paramref name="matrix"/>.</summary>
    internal static Tensor<T> AsTensor(Matrix<T> matrix) => Tensor<T>.FromMatrix(matrix);

    /// <summary>1 where <paramref name="x"/> is NaN or infinite, 0 elsewhere.</summary>
    internal static Tensor<T> NonFinite(Tensor<T> x)
    {
        if (CanUseCpuFastPath() && IsDenseHost(x) && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            var result = new Tensor<T>((int[])x._shape.Clone());
            int n = x.Length;
            if (n > 0)
            {
                if (typeof(T) == typeof(double))
                {
                    ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(x.AsSpan()));
                    ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                    for (int i = 0; i < n; i++)
                    {
                        double v = Unsafe.Add(ref src, i);
                        Unsafe.Add(ref dst, i) = double.IsNaN(v) || double.IsInfinity(v) ? 1.0 : 0.0;
                    }
                }
                else
                {
                    ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(x.AsSpan()));
                    ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                    for (int i = 0; i < n; i++)
                    {
                        float v = Unsafe.Add(ref src, i);
                        Unsafe.Add(ref dst, i) = float.IsNaN(v) || float.IsInfinity(v) ? 1.0f : 0.0f;
                    }
                }
            }
            return result;
        }

        return Select(Engine.TensorIsFinite(x), 0.0, 1.0, x);
    }

    /// <summary>1 where <paramref name="x"/> is NaN, 0 elsewhere.</summary>
    internal static Tensor<T> NaN(Tensor<T> x)
    {
        if (CanUseCpuFastPath() && IsDenseHost(x) && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            var result = new Tensor<T>((int[])x._shape.Clone());
            int n = x.Length;
            if (n > 0)
            {
                if (typeof(T) == typeof(double))
                {
                    ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(x.AsSpan()));
                    ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                    for (int i = 0; i < n; i++)
                    {
                        Unsafe.Add(ref dst, i) = double.IsNaN(Unsafe.Add(ref src, i)) ? 1.0 : 0.0;
                    }
                }
                else
                {
                    ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(x.AsSpan()));
                    ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                    for (int i = 0; i < n; i++)
                    {
                        Unsafe.Add(ref dst, i) = float.IsNaN(Unsafe.Add(ref src, i)) ? 1.0f : 0.0f;
                    }
                }
            }
            return result;
        }

        return Select(Engine.TensorIsNan(x), 1.0, 0.0, x);
    }

    /// <summary><c>v &gt; 0 ? v : 0</c> per element: NaN fails the test and becomes zero.</summary>
    internal static Tensor<T> PositivePart(Tensor<T> x)
    {
        if (CanUseCpuFastPath() && IsDenseHost(x) && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            var result = new Tensor<T>((int[])x._shape.Clone());
            int n = x.Length;
            if (n > 0)
            {
                if (typeof(T) == typeof(double))
                {
                    ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(x.AsSpan()));
                    ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                    for (int i = 0; i < n; i++)
                    {
                        double v = Unsafe.Add(ref src, i);
                        Unsafe.Add(ref dst, i) = v > 0.0 ? v : 0.0;
                    }
                }
                else
                {
                    ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(x.AsSpan()));
                    ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                    for (int i = 0; i < n; i++)
                    {
                        float v = Unsafe.Add(ref src, i);
                        Unsafe.Add(ref dst, i) = v > 0.0f ? v : 0.0f;
                    }
                }
            }
            return result;
        }

        return Engine.TensorWhere(
            Engine.TensorGreaterThan(x, NumOps.Zero),
            x,
            Tensor<T>.CreateDefault(x.Shape.ToArray(), NumOps.Zero));
    }

    /// <summary>
    /// The index the scan <c>if (v &gt; best) { best = v; index = i; }</c> from <c>best = floor</c> ends on over a
    /// rank-1 <paramref name="values"/>: NaN never wins and ties keep the lowest index. -1 when nothing beats
    /// <paramref name="floor"/>.
    /// </summary>
    internal static int FirstStrictMaxIndex(Tensor<T> values, T floor)
    {
        if (CanUseCpuFastPath() && IsDenseHost(values) && values._shape.Length == 1
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            int n = values.Length;
            int bestIdx = -1;
            if (typeof(T) == typeof(double))
            {
                double bestVal = Unsafe.As<T, double>(ref floor);
                ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(values.AsSpan()));
                for (int i = 0; i < n; i++)
                {
                    double v = Unsafe.Add(ref src, i);
                    if (v > bestVal)
                    {
                        bestVal = v;
                        bestIdx = i;
                    }
                }
            }
            else
            {
                float bestVal = Unsafe.As<T, float>(ref floor);
                ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(values.AsSpan()));
                for (int i = 0; i < n; i++)
                {
                    float v = Unsafe.Add(ref src, i);
                    if (v > bestVal)
                    {
                        bestVal = v;
                        bestIdx = i;
                    }
                }
            }
            return bestIdx;
        }

        var eligible = Engine.TensorGreaterThan(values, floor);
        if (First(eligible) is null) return -1;
        var candidates = Engine.TensorWhere(eligible, values, Tensor<T>.CreateDefault(values.Shape.ToArray(), floor));
        T best = Engine.TensorMaxValue(candidates);
        var winners = Engine.TensorMultiply(eligible, Engine.TensorEquals(candidates, best));
        return First(winners)?[0] ?? -1;
    }

    /// <summary>
    /// The index the scan "take the first eligible entry, then move on a strictly smaller one" ends on: the
    /// first index of the smallest non-NaN entry where <paramref name="eligible"/> is non-zero, or -1.
    /// </summary>
    internal static int FirstMinIndex(Tensor<T> values, Tensor<T> eligible)
    {
        if (CanUseCpuFastPath() && IsDenseHost(values) && IsDenseHost(eligible)
            && values._shape.Length == 1 && eligible._shape.Length == 1 && values.Length == eligible.Length
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            int n = values.Length;
            int bestIdx = -1;
            if (typeof(T) == typeof(double))
            {
                double best = 0.0;
                ref double rv = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(values.AsSpan()));
                ref double re = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(eligible.AsSpan()));
                for (int i = 0; i < n; i++)
                {
                    if (Unsafe.Add(ref re, i) == 0.0) continue;
                    double v = Unsafe.Add(ref rv, i);
                    if (double.IsNaN(v)) continue;
                    if (bestIdx < 0 || v < best)
                    {
                        best = v;
                        bestIdx = i;
                    }
                }
            }
            else
            {
                float best = 0.0f;
                ref float rv = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(values.AsSpan()));
                ref float re = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(eligible.AsSpan()));
                for (int i = 0; i < n; i++)
                {
                    if (Unsafe.Add(ref re, i) == 0.0f) continue;
                    float v = Unsafe.Add(ref rv, i);
                    if (float.IsNaN(v)) continue;
                    if (bestIdx < 0 || v < best)
                    {
                        best = v;
                        bestIdx = i;
                    }
                }
            }
            return bestIdx;
        }

        var valid = Engine.TensorMultiply(eligible, Engine.ScalarMinusTensor(NumOps.One, NaN(values)));
        var firstValid = First(valid);
        if (firstValid is null) return -1;
        var candidates = Engine.TensorWhere(
            valid, values, Tensor<T>.CreateDefault(values.Shape.ToArray(), values.GetFlat(firstValid[0])));
        T smallest = Engine.TensorMinValue(candidates);
        return First(Engine.TensorMultiply(valid, Engine.TensorEquals(candidates, smallest)))?[0] ?? -1;
    }

    /// <summary>
    /// The index the scan <c>if (best &lt; 0 || v &lt; values[best]) best = i</c> over the eligible entries ends
    /// on: the first eligible entry is taken even when it is NaN (nothing compares below NaN), otherwise the
    /// first index of the smallest non-NaN eligible entry. -1 when nothing is eligible.
    /// </summary>
    internal static int ScanArgMin(Tensor<T> values, Tensor<T> eligible)
    {
        if (CanUseCpuFastPath() && IsDenseHost(values) && IsDenseHost(eligible)
            && values._shape.Length == 1 && eligible._shape.Length == 1 && values.Length == eligible.Length
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            int n = values.Length;
            int bestIdx = -1;
            if (typeof(T) == typeof(double))
            {
                double best = 0.0;
                ref double rv = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(values.AsSpan()));
                ref double re = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(eligible.AsSpan()));
                for (int i = 0; i < n; i++)
                {
                    if (Unsafe.Add(ref re, i) == 0.0) continue;
                    double v = Unsafe.Add(ref rv, i);
                    if (bestIdx < 0 || v < best)
                    {
                        best = v;
                        bestIdx = i;
                        if (double.IsNaN(v)) return i;
                    }
                }
            }
            else
            {
                float best = 0.0f;
                ref float rv = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(values.AsSpan()));
                ref float re = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(eligible.AsSpan()));
                for (int i = 0; i < n; i++)
                {
                    if (Unsafe.Add(ref re, i) == 0.0f) continue;
                    float v = Unsafe.Add(ref rv, i);
                    if (bestIdx < 0 || v < best)
                    {
                        best = v;
                        bestIdx = i;
                        if (float.IsNaN(v)) return i;
                    }
                }
            }
            return bestIdx;
        }

        var first = First(eligible);
        if (first is null) return -1;
        if (NumOps.IsNaN(values.GetFlat(first[0]))) return first[0];
        return FirstMinIndex(values, eligible);
    }

    /// <summary>1 where <c>x &lt;= limit</c>, 0 elsewhere (NaN gives 0).</summary>
    internal static Tensor<T> AtMost(Tensor<T> x, T limit)
    {
        if (CanUseCpuFastPath() && IsDenseHost(x) && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            var result = new Tensor<T>((int[])x._shape.Clone());
            int n = x.Length;
            if (n > 0)
            {
                if (typeof(T) == typeof(double))
                {
                    double lim = Unsafe.As<T, double>(ref limit);
                    ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(x.AsSpan()));
                    ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                    for (int i = 0; i < n; i++)
                    {
                        Unsafe.Add(ref dst, i) = Unsafe.Add(ref src, i) <= lim ? 1.0 : 0.0;
                    }
                }
                else
                {
                    float lim = Unsafe.As<T, float>(ref limit);
                    ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(x.AsSpan()));
                    ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                    for (int i = 0; i < n; i++)
                    {
                        Unsafe.Add(ref dst, i) = Unsafe.Add(ref src, i) <= lim ? 1.0f : 0.0f;
                    }
                }
            }
            return result;
        }

        return Engine.TensorMax(Engine.TensorLessThan(x, limit), Engine.TensorEquals(x, limit));
    }

    /// <summary>0/1 values of <typeparamref name="T"/> for <paramref name="flags"/>.</summary>
    internal static Tensor<T> Mask(IReadOnlyList<bool> flags)
    {
        if (CanUseCpuFastPath() && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            int n = flags.Count;
            var result = new Tensor<T>(new[] { n });
            if (n > 0)
            {
                if (typeof(T) == typeof(double))
                {
                    ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                    for (int i = 0; i < n; i++)
                    {
                        Unsafe.Add(ref dst, i) = flags[i] ? 1.0 : 0.0;
                    }
                }
                else
                {
                    ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                    for (int i = 0; i < n; i++)
                    {
                        Unsafe.Add(ref dst, i) = flags[i] ? 1.0f : 0.0f;
                    }
                }
            }
            return result;
        }

        var ids = new int[flags.Count];
        for (int i = 0; i < ids.Length; i++) ids[i] = flags[i] ? 1 : 0;
        return Engine.TensorTake(Engine.TensorArange<T>(0, 2, 1), new Tensor<int>(new[] { ids.Length }, new Vector<int>(ids)));
    }

    /// <summary>The element-wise maximum of two 0/1 masks (logical or).</summary>
    internal static Tensor<T> Or(Tensor<T> a, Tensor<T> b) => Engine.TensorMax(a, b);

    /// <summary>
    /// The coordinates of the first non-zero entry of <paramref name="mask"/> in row-major order, or <c>null</c>
    /// when every entry is zero.
    /// </summary>
    internal static int[]? First(Tensor<T> mask)
    {
        if (CanUseCpuFastPath() && IsDenseHost(mask) && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            int n = mask.Length;
            int found = -1;
            if (typeof(T) == typeof(double))
            {
                ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(mask.AsSpan()));
                for (int i = 0; i < n; i++)
                {
                    if (Unsafe.Add(ref src, i) != 0.0)
                    {
                        found = i;
                        break;
                    }
                }
            }
            else
            {
                ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(mask.AsSpan()));
                for (int i = 0; i < n; i++)
                {
                    if (Unsafe.Add(ref src, i) != 0.0f)
                    {
                        found = i;
                        break;
                    }
                }
            }

            if (found < 0) return null;
            var shape = mask._shape;
            int ndim = shape.Length;
            var coords = new int[ndim];
            int rem = found;
            for (int d = ndim - 1; d >= 0; d--)
            {
                int dim = shape[d];
                coords[d] = rem % dim;
                rem /= dim;
            }
            return coords;
        }

        var hits = Engine.TensorNonzero(mask);
        if (hits.Shape[0] == 0) return null;
        int rank = hits.Shape[1];
        var first = new int[rank];
        Array.Copy(hits.ToArray(), first, rank);
        return first;
    }

    /// <summary>
    /// The result of folding <c>acc = acc &gt; v ? acc : v</c> over <paramref name="values"/> from
    /// <paramref name="start"/>. A NaN element replaces the accumulator and the next element replaces the NaN, so
    /// the result is the largest element after the last NaN (NaN when the last element is NaN), or the largest of
    /// <paramref name="start"/> and every element when there is no NaN.
    /// </summary>
    internal static T FoldMax(T start, Tensor<T> values)
    {
        int n = values.Length;
        if (n == 0) return start;
        if (CanUseCpuFastPath() && IsDenseHost(values) && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            if (typeof(T) == typeof(double))
            {
                double acc = Unsafe.As<T, double>(ref start);
                ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(values.AsSpan()));
                for (int i = 0; i < n; i++)
                {
                    double v = Unsafe.Add(ref src, i);
                    acc = acc > v ? acc : v;
                }
                return Unsafe.As<double, T>(ref acc);
            }
            else
            {
                float acc = Unsafe.As<T, float>(ref start);
                ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(values.AsSpan()));
                for (int i = 0; i < n; i++)
                {
                    float v = Unsafe.Add(ref src, i);
                    acc = acc > v ? acc : v;
                }
                return Unsafe.As<float, T>(ref acc);
            }
        }

        var flat = Engine.Reshape(values.Contiguous(), new[] { n });
        var nan = First(Engine.TensorFlip(NaN(flat), new[] { 0 }));
        if (nan is null)
        {
            T largest = Engine.TensorMaxValue(flat);
            return NumOps.GreaterThan(start, largest) ? start : largest;
        }

        int lastNaN = n - 1 - nan[0];
        if (lastNaN == n - 1) return flat.GetFlat(lastNaN);
        return Engine.TensorMaxValue(Engine.TensorNarrow(flat, 0, lastNaN + 1, n - lastNaN - 1));
    }

    /// <summary>
    /// The result of <c>if (v &gt; acc) acc = v</c> over <paramref name="values"/> from <paramref name="start"/>:
    /// NaN elements never win.
    /// </summary>
    internal static T FoldMaxSkippingNaN(T start, Tensor<T> values)
    {
        int n = values.Length;
        if (n == 0) return start;
        if (CanUseCpuFastPath() && IsDenseHost(values) && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            if (typeof(T) == typeof(double))
            {
                double acc = Unsafe.As<T, double>(ref start);
                ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(values.AsSpan()));
                for (int i = 0; i < n; i++)
                {
                    double v = Unsafe.Add(ref src, i);
                    if (v > acc) acc = v;
                }
                return Unsafe.As<double, T>(ref acc);
            }
            else
            {
                float acc = Unsafe.As<T, float>(ref start);
                ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(values.AsSpan()));
                for (int i = 0; i < n; i++)
                {
                    float v = Unsafe.Add(ref src, i);
                    if (v > acc) acc = v;
                }
                return Unsafe.As<float, T>(ref acc);
            }
        }

        var flat = Engine.Reshape(values.Contiguous(), new[] { values.Length });
        var clean = Engine.TensorWhere(Engine.TensorIsNan(flat), Tensor<T>.CreateDefault(new[] { flat.Length }, start), flat);
        T largest = Engine.TensorMaxValue(clean);
        return NumOps.GreaterThan(largest, start) ? largest : start;
    }

    /// <summary><c>matrix · vector</c> as a rank-1 tensor of <c>matrix.Rows</c> entries.</summary>
    internal static Tensor<T> MatVec(Tensor<T> matrix, Tensor<T> vector)
        => Engine.Reshape(Engine.TensorMatMul(matrix, Engine.Reshape(vector, new[] { vector.Length, 1 })), new[] { matrix.Shape[0] });

    /// <summary><c>matrixᵀ · vector</c> as a rank-1 tensor of <c>matrix.Columns</c> entries.</summary>
    internal static Tensor<T> TransposedMatVec(Tensor<T> matrix, Tensor<T> vector)
        => Engine.Reshape(Engine.TensorMatMul(Engine.Reshape(vector, new[] { 1, vector.Length }), matrix), new[] { matrix.Shape[1] });

    private static Tensor<T> Select(Tensor<AiDotNet.Tensors.Bit> condition, double whenTrue, double whenFalse, Tensor<T> like)
    {
        var shape = like.Shape.ToArray();
        return Engine.TensorWhere(
            condition,
            Tensor<T>.CreateDefault(shape, NumOps.FromDouble(whenTrue)),
            Tensor<T>.CreateDefault(shape, NumOps.FromDouble(whenFalse)));
    }
}
