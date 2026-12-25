using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.TimeSeries;

/// <summary>
/// Whole-series engine operations shared by the time-series models: lag matrices, differencing and
/// their inverses, expressed as <see cref="IEngine"/> ops in T.
/// </summary>
/// <typeparam name="T">The numeric type of the series.</typeparam>
internal static class TimeSeriesEngineOps<T>
{
    private static IEngine Engine => AiDotNetEngine.Current;

    private static INumericOperations<T> NumOps => MathHelper.GetNumericOperations<T>();

    private static bool IsDirectCpu()
        => AiDotNetEngine.Current.GetType() == typeof(CpuEngine)
            && !GraphMode.IsActive
            && GradientTape<T>.Current is null;

    /// <summary>The elements of <paramref name="v"/> in reverse order.</summary>
    public static Vector<T> Reverse(Vector<T> v)
    {
        if (v.Length <= 1)
        {
            return v.Clone();
        }

        if (IsDirectCpu())
        {
            var result = new Vector<T>(v.Length);
            var dst = result.AsWritableSpan();
            v.AsSpan().CopyTo(dst);
            dst.Reverse();
            return result;
        }

        var order = new Tensor<int>(new[] { v.Length }, new Vector<int>(Enumerable.Range(0, v.Length).Reverse()));
        return Engine.TensorIndexSelect(Tensor<T>.FromVector(v), order, 0).ToVector();
    }

    /// <summary>
    /// Lag matrix of <paramref name="y"/> for the time steps <c>start .. start + count - 1</c>: row r holds
    /// <c>[y[t-s], y[t-2s], ..., y[t-p·s]]</c> for <c>t = start + r</c> and stride s. Requires
    /// <c>start &gt;= p·s</c>.
    /// </summary>
    public static Matrix<T> LagMatrix(Vector<T> y, int p, int start, int count, int stride = 1)
    {
        if (count <= 0 || p <= 0)
        {
            return new Matrix<T>(Math.Max(count, 0), Math.Max(p, 0));
        }

        // Reject a [count, p] shape whose element count does not fit an int before either path sizes a buffer,
        // and evaluate the window bounds in long so a wrapped lag offset cannot enter the unchecked span loop.
        _ = checked(count * p);
        if (IsDirectCpu() && stride >= 0 && (long)start - (long)p * stride >= 0
            && (long)start - stride + count - 1 < y.Length)
        {
            var result = new Matrix<T>(count, p);
            ref T src = ref MemoryMarshal.GetReference(y.AsSpan());
            ref T dst = ref MemoryMarshal.GetReference(result.AsWritableSpan());
            for (int r = 0; r < count; r++)
            {
                int t = start + r;
                int dOff = r * p;
                for (int c = 0; c < p; c++)
                    Unsafe.Add(ref dst, dOff + c) = Unsafe.Add(ref src, t - (c + 1) * stride);
            }
            return result;
        }

        // Windows y[t-p·s .. t-s] in forward order; column i (lag (i + 1)·s) sits at offset (p - 1 - i)·s.
        int span = (p - 1) * stride + 1;
        var segment = Tensor<T>.FromVector(y.GetSubVector(start - p * stride, count + span - 1));
        var windows = Engine.TensorUnfold(segment, 0, span, 1);
        var columns = new Tensor<int>(new[] { p },
            new Vector<int>(Enumerable.Range(0, p).Select(i => (p - 1 - i) * stride)));
        return Engine.TensorIndexSelect(windows, columns, 1).ToMatrix();
    }

    /// <summary>The elements of <paramref name="v"/> at <paramref name="indices"/>, in that order.</summary>
    public static Vector<T> Gather(Vector<T> v, IEnumerable<int> indices)
    {
        var index = indices.ToArray();
        if (index.Length == 0)
        {
            return new Vector<T>(0);
        }

        return Engine.TensorIndexSelect(Tensor<T>.FromVector(v), new Tensor<int>(new[] { index.Length }, new Vector<int>(index)), 0)
            .ToVector();
    }

    /// <summary>Dot product of the first <paramref name="count"/> elements of two vectors (zero when count is 0).</summary>
    public static T DotPrefix(Vector<T> a, Vector<T> b, int count)
    {
        if (count <= 0)
            return NumOps.Zero;

        if (IsDirectCpu() && count <= a.Length && count <= b.Length
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            if (typeof(T) == typeof(double))
            {
                ref double pa = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(a.AsSpan()));
                ref double pb = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(b.AsSpan()));
                double sum = 0.0;
                for (int i = 0; i < count; i++)
                    sum += Unsafe.Add(ref pa, i) * Unsafe.Add(ref pb, i);
                return Unsafe.As<double, T>(ref sum);
            }
            else
            {
                ref float pa = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(a.AsSpan()));
                ref float pb = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(b.AsSpan()));
                float sum = 0.0f;
                for (int i = 0; i < count; i++)
                    sum += Unsafe.Add(ref pa, i) * Unsafe.Add(ref pb, i);
                return Unsafe.As<float, T>(ref sum);
            }
        }

        return Engine.DotProduct(a.GetSubVector(0, count), b.GetSubVector(0, count));
    }

    /// <summary>
    /// The most recent <paramref name="count"/> values of <paramref name="history"/>, newest first
    /// (<c>[y[n-1], ..., y[n-count]]</c>), zero-filled where the history is shorter.
    /// </summary>
    public static Vector<T> NewestFirst(Vector<T> history, int count)
    {
        int take = Math.Min(count, history.Length);
        if (IsDirectCpu() && count >= 0)
        {
            var result = new Vector<T>(count);
            if (take > 0)
            {
                var dst = result.AsWritableSpan().Slice(0, take);
                history.AsSpan().Slice(history.Length - take, take).CopyTo(dst);
                dst.Reverse();
            }
            return result;
        }

        var recent = take > 0 ? Reverse(history.GetSubVector(history.Length - take, take)) : new Vector<T>(0);
        return take < count ? Vector<T>.Concatenate(recent, new Vector<T>(count - take)) : recent;
    }

    /// <summary>
    /// Applies <paramref name="predict"/> to every row of <paramref name="rows"/> in order and gathers the
    /// results. Keeps per-sample (possibly overridden) prediction calls while the inputs move in bulk.
    /// </summary>
    public static Vector<T> PredictRows(Matrix<T> rows, Func<Vector<T>, T> predict)
    {
        var predictions = new List<T>(rows.Rows);
        for (int r = 0; r < rows.Rows; r++)
        {
            predictions.Add(predict(rows.GetRow(r)));
        }

        return new Vector<T>(predictions);
    }

    /// <summary>Element-wise <c>v[i] &gt; threshold</c> as a bool mask (NaN compares false).</summary>
    public static bool[] GreaterThan(Vector<T> v, T threshold)
    {
        int n = v.Length;
        if (n == 0)
        {
            return Array.Empty<bool>();
        }

        if (IsDirectCpu() && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            var result = new bool[n];
            if (typeof(T) == typeof(double))
            {
                double t = Unsafe.As<T, double>(ref threshold);
                ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(v.AsSpan()));
                for (int i = 0; i < n; i++)
                    result[i] = Unsafe.Add(ref src, i) > t;
            }
            else
            {
                float t = Unsafe.As<T, float>(ref threshold);
                ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(v.AsSpan()));
                for (int i = 0; i < n; i++)
                    result[i] = Unsafe.Add(ref src, i) > t;
            }
            return result;
        }

        var above = Engine.TensorGreaterThan(Tensor<T>.FromVector(v), threshold);
        var bits = Engine.TensorEqScalar(above, NumOps.One);
        return Array.ConvertAll(bits.ToArray(), bit => (bool)bit);
    }

    /// <summary>Lag-<paramref name="lag"/> difference <c>y[t] - y[t-lag]</c> for t = lag .. n-1.</summary>
    public static Vector<T> Difference(Vector<T> y, int lag)
    {
        int n = y.Length - lag;
        if (n <= 0)
        {
            return new Vector<T>(0);
        }

        if (IsDirectCpu() && lag >= 0 && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            var result = new Vector<T>(n);
            if (typeof(T) == typeof(double))
            {
                ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(y.AsSpan()));
                ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                for (int i = 0; i < n; i++)
                    Unsafe.Add(ref dst, i) = Unsafe.Add(ref src, i + lag) - Unsafe.Add(ref src, i);
            }
            else
            {
                ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(y.AsSpan()));
                ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                for (int i = 0; i < n; i++)
                    Unsafe.Add(ref dst, i) = Unsafe.Add(ref src, i + lag) - Unsafe.Add(ref src, i);
            }
            return result;
        }

        return Engine.Subtract(y.GetSubVector(lag, n), y.GetSubVector(0, n));
    }

    /// <summary>Applies the lag-1 difference <paramref name="order"/> times.</summary>
    public static Vector<T> Difference(Vector<T> y, int lag, int order)
    {
        var result = y;
        for (int d = 0; d < order; d++)
        {
            result = Difference(result, lag);
        }

        return result;
    }

    /// <summary>
    /// Applies the lag-1 row difference <c>x[t, :] - x[t-1, :]</c> <paramref name="order"/> times; each pass drops the
    /// first row, so the result has <c>x.Rows - order</c> rows (none when that is not positive).
    /// </summary>
    public static Matrix<T> DifferenceRows(Matrix<T> x, int order)
    {
        if (order == 0)
        {
            return x;
        }

        int columns = x.Columns;
        if (x.Rows <= order)
        {
            return new Matrix<T>(0, columns);
        }

        var current = Tensor<T>.FromMatrix(x);
        for (int d = 0; d < order; d++)
        {
            int rows = current.Shape[0] - 1;
            var later = Engine.TensorSlice(current, new[] { 1, 0 }, new[] { rows, columns });
            var earlier = Engine.TensorSlice(current, new[] { 0, 0 }, new[] { rows, columns });
            current = Engine.TensorSubtract(later, earlier);
        }

        return current.ToMatrix();
    }

    /// <summary>Running sum of <paramref name="v"/> (<c>out[i] = v[0] + ... + v[i]</c>).</summary>
    public static Vector<T> CumulativeSum(Vector<T> v)
    {
        int n = v.Length;
        if (n == 0)
        {
            return new Vector<T>(0);
        }

        if (IsDirectCpu() && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            var result = new Vector<T>(n);
            if (typeof(T) == typeof(double))
            {
                ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(v.AsSpan()));
                ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                double acc = 0.0;
                for (int i = 0; i < n; i++)
                {
                    acc += Unsafe.Add(ref src, i);
                    Unsafe.Add(ref dst, i) = acc;
                }
            }
            else
            {
                ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(v.AsSpan()));
                ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                float acc = 0.0f;
                for (int i = 0; i < n; i++)
                {
                    acc += Unsafe.Add(ref src, i);
                    Unsafe.Add(ref dst, i) = acc;
                }
            }
            return result;
        }

        return Engine.TensorCumSum(Tensor<T>.FromVector(v), 0).ToVector();
    }

    /// <summary>
    /// Inverse of one lag-1 difference: <c>out[i] = ((start + d[0]) + d[1]) + ... + d[i]</c>, summed in that
    /// order (a running sum seeded with <paramref name="start"/>).
    /// </summary>
    public static Vector<T> Integrate(Vector<T> differences, T start)
    {
        int n = differences.Length;
        if (n == 0)
            return new Vector<T>(0);

        if (IsDirectCpu() && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            var result = new Vector<T>(n);
            if (typeof(T) == typeof(double))
            {
                double acc = Unsafe.As<T, double>(ref start);
                ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(differences.AsSpan()));
                ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                for (int i = 0; i < n; i++)
                {
                    acc += Unsafe.Add(ref src, i);
                    Unsafe.Add(ref dst, i) = acc;
                }
            }
            else
            {
                float acc = Unsafe.As<T, float>(ref start);
                ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(differences.AsSpan()));
                ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                for (int i = 0; i < n; i++)
                {
                    acc += Unsafe.Add(ref src, i);
                    Unsafe.Add(ref dst, i) = acc;
                }
            }
            return result;
        }

        return Integrate(differences, new Vector<T>(new[] { start }));
    }

    /// <summary>
    /// Inverse of one lag-1 difference seeded with the single value in <paramref name="start"/>.
    /// </summary>
    public static Vector<T> Integrate(Vector<T> differences, Vector<T> start)
    {
        if (differences.Length == 0)
        {
            return new Vector<T>(0);
        }

        if (IsDirectCpu() && start.Length >= 1 && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            return Integrate(differences, MemoryMarshal.GetReference(start.AsSpan()));
        }

        var seeded = Tensor<T>.FromVector(Vector<T>.Concatenate(start.GetSubVector(0, 1), differences));
        var sums = Engine.TensorCumSum(seeded, 0);
        return Engine.TensorSlice(sums, new[] { 1 }, new[] { differences.Length }).ToVector();
    }

    /// <summary>
    /// The (index, actual, predicted, score) entries whose <paramref name="flagged"/> bit is set, in order,
    /// with indices offset by <paramref name="firstIndex"/>.
    /// </summary>
    public static List<(int Index, T Actual, T Predicted, T Score)> SelectFlagged(
        Vector<T> actuals, Vector<T> predictions, Vector<T> scores, bool[] flagged, int firstIndex)
    {
        return actuals
            .Zip(predictions, (actual, predicted) => (actual, predicted))
            .Zip(scores, (pair, score) => (pair.actual, pair.predicted, score))
            .Select((entry, offset) => (Index: firstIndex + offset, Actual: entry.actual, Predicted: entry.predicted, Score: entry.score))
            .Where(entry => flagged[entry.Index - firstIndex])
            .ToList();
    }

    /// <summary>
    /// Inverse of one lag-<paramref name="lag"/> difference continuing after <paramref name="tail"/> (the
    /// last <paramref name="lag"/> undifferenced values): <c>out[i] = out[i - lag] + d[i]</c>, with
    /// <c>out[i - lag]</c> taken from the tail for i &lt; lag.
    /// </summary>
    public static Vector<T> IntegrateSeasonal(Vector<T> differences, Vector<T> tail, int lag)
    {
        int h = differences.Length;
        if (h == 0)
        {
            return new Vector<T>(0);
        }

        if (IsDirectCpu() && lag > 0 && tail.Length >= lag
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            var result = new Vector<T>(h);
            int head = Math.Min(h, lag);
            if (typeof(T) == typeof(double))
            {
                ref double pd = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(differences.AsSpan()));
                ref double pt = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(tail.AsSpan()));
                ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                for (int i = 0; i < head; i++)
                    Unsafe.Add(ref dst, i) = Unsafe.Add(ref pt, i) + Unsafe.Add(ref pd, i);
                for (int i = head; i < h; i++)
                    Unsafe.Add(ref dst, i) = Unsafe.Add(ref dst, i - lag) + Unsafe.Add(ref pd, i);
            }
            else
            {
                ref float pd = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(differences.AsSpan()));
                ref float pt = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(tail.AsSpan()));
                ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                for (int i = 0; i < head; i++)
                    Unsafe.Add(ref dst, i) = Unsafe.Add(ref pt, i) + Unsafe.Add(ref pd, i);
                for (int i = head; i < h; i++)
                    Unsafe.Add(ref dst, i) = Unsafe.Add(ref dst, i - lag) + Unsafe.Add(ref pd, i);
            }
            return result;
        }

        int rows = (h + lag - 1) / lag;
        var padded = Vector<T>.Concatenate(tail.GetSubVector(0, lag), differences, new Vector<T>(rows * lag - h));
        var grid = Tensor<T>.FromVector(padded, new[] { rows + 1, lag });
        var values = Engine.TensorCumSum(grid, 0).Reshape(new[] { (rows + 1) * lag });
        return Engine.TensorSlice(values, new[] { lag }, new[] { h }).ToVector();
    }

    /// <summary>
    /// Lagged product sums Σ_t x[t] x[t-lag] of a (centered) series for lags 0..maxLag; lags at or beyond
    /// the series length give zero.
    /// </summary>
    public static Vector<T> LagProductSums(Vector<T> x, int maxLag)
    {
        int n = x.Length;
        int computed = Math.Min(maxLag + 1, n);
        if (IsDirectCpu() && maxLag >= 0 && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            var result = new Vector<T>(maxLag + 1);
            if (computed <= 0) return result;
            if (typeof(T) == typeof(double))
            {
                ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(x.AsSpan()));
                ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                for (int lag = 0; lag < computed; lag++)
                {
                    int len = n - lag;
                    double sum = 0.0;
                    for (int i = 0; i < len; i++)
                        sum += Unsafe.Add(ref src, i + lag) * Unsafe.Add(ref src, i);
                    Unsafe.Add(ref dst, lag) = sum;
                }
            }
            else
            {
                ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(x.AsSpan()));
                ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                for (int lag = 0; lag < computed; lag++)
                {
                    int len = n - lag;
                    float sum = 0.0f;
                    for (int i = 0; i < len; i++)
                        sum += Unsafe.Add(ref src, i + lag) * Unsafe.Add(ref src, i);
                    Unsafe.Add(ref dst, lag) = sum;
                }
            }
            return result;
        }

        var sums = new List<T>(maxLag + 1);
        for (int lag = 0; lag < computed; lag++)
        {
            sums.Add(Engine.DotProduct(x.GetSubVector(lag, n - lag), x.GetSubVector(0, n - lag)));
        }

        var head = new Vector<T>(sums);
        return computed < maxLag + 1 ? Vector<T>.Concatenate(head, new Vector<T>(maxLag + 1 - computed)) : head;
    }

    /// <summary>
    /// Autocorrelations ρ(lag) = Σ_t (y[t] - mean)(y[t + lag] - mean) / ((n - lag) · variance) for lags
    /// 0..maxLag, with the sample mean and variance of <see cref="StatisticsHelper{T}"/>.
    /// </summary>
    public static Vector<T> Autocorrelations(Vector<T> y, int maxLag)
    {
        T mean = StatisticsHelper<T>.CalculateMean(y);
        T variance = StatisticsHelper<T>.CalculateVariance(y);

        var centered = Engine.Subtract(y, Engine.Fill(y.Length, mean));
        var sums = LagProductSums(centered, maxLag);
        var lags = Engine.TensorArange<T>(0, maxLag + 1, 1);
        var counts = Engine.ScalarMinusTensor(NumOps.FromDouble(y.Length), lags);
        var denominators = Engine.TensorMultiplyScalar(counts, variance).ToVector();
        return Engine.Divide(sums, denominators);
    }

    /// <summary>
    /// The index a running "keep the first strictly smaller value" scan starting from
    /// <paramref name="start"/> would end on: the first index of the smallest value below
    /// <paramref name="start"/> (NaN never qualifies), or -1 when no value is below it.
    /// </summary>
    public static int FirstStrictMinimumBelow(Vector<T> values, T start)
    {
        int n = values.Length;
        if (n == 0)
        {
            return -1;
        }

        if (IsDirectCpu() && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            if (typeof(T) == typeof(double))
            {
                double best = Unsafe.As<T, double>(ref start);
                int bestIdx = -1;
                ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(values.AsSpan()));
                for (int i = 0; i < n; i++)
                {
                    double v = Unsafe.Add(ref src, i);
                    if (v < best)
                    {
                        best = v;
                        bestIdx = i;
                    }
                }
                return bestIdx;
            }
            else
            {
                float best = Unsafe.As<T, float>(ref start);
                int bestIdx = -1;
                ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(values.AsSpan()));
                for (int i = 0; i < n; i++)
                {
                    float v = Unsafe.Add(ref src, i);
                    if (v < best)
                    {
                        best = v;
                        bestIdx = i;
                    }
                }
                return bestIdx;
            }
        }

        var tensor = Tensor<T>.FromVector(values);
        var below = Engine.TensorLessThan(tensor, start);
        var candidates = Engine.TensorWhere(below, tensor, Engine.TensorFullLike(tensor, start));
        T minimum = Engine.TensorMinValue(candidates);
        if (!NumOps.LessThan(minimum, start))
        {
            return -1;
        }

        var hits = Engine.TensorEqScalar(candidates, minimum);
        return Array.FindIndex(hits.ToArray(), bit => (bool)bit);
    }

    /// <summary>
    /// Index of the first element that is the largest of those strictly above <paramref name="start"/>
    /// (a running strict-greater scan seeded with <paramref name="start"/>; NaN never wins), or -1.
    /// </summary>
    public static int FirstStrictMaximumAbove(Vector<T> values, T start)
    {
        int n = values.Length;
        if (n == 0)
        {
            return -1;
        }

        if (IsDirectCpu() && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            if (typeof(T) == typeof(double))
            {
                double best = Unsafe.As<T, double>(ref start);
                int bestIdx = -1;
                ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(values.AsSpan()));
                for (int i = 0; i < n; i++)
                {
                    double v = Unsafe.Add(ref src, i);
                    if (v > best)
                    {
                        best = v;
                        bestIdx = i;
                    }
                }
                return bestIdx;
            }
            else
            {
                float best = Unsafe.As<T, float>(ref start);
                int bestIdx = -1;
                ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(values.AsSpan()));
                for (int i = 0; i < n; i++)
                {
                    float v = Unsafe.Add(ref src, i);
                    if (v > best)
                    {
                        best = v;
                        bestIdx = i;
                    }
                }
                return bestIdx;
            }
        }

        var tensor = Tensor<T>.FromVector(values);
        var above = Engine.TensorGreaterThan(tensor, start);
        var candidates = Engine.TensorWhere(above, tensor, Engine.TensorFullLike(tensor, start));
        T maximum = Engine.TensorMaxValue(candidates);
        if (!NumOps.GreaterThan(maximum, start))
        {
            return -1;
        }

        var hits = Engine.TensorEqScalar(candidates, maximum);
        return Array.FindIndex(hits.ToArray(), bit => (bool)bit);
    }

    /// <summary>The first <paramref name="length"/> elements of <paramref name="pattern"/> repeated periodically.</summary>
    public static Vector<T> RepeatPeriodic(Vector<T> pattern, int length)
    {
        if (length <= 0 || pattern.Length == 0)
        {
            return new Vector<T>(Math.Max(length, 0));
        }

        if (IsDirectCpu())
        {
            var result = new Vector<T>(length);
            var src = pattern.AsSpan();
            var dst = result.AsWritableSpan();
            int plen = src.Length;
            int offset = 0;
            while (offset < length)
            {
                int copy = Math.Min(plen, length - offset);
                src.Slice(0, copy).CopyTo(dst.Slice(offset, copy));
                offset += copy;
            }
            return result;
        }

        int copies = (length + pattern.Length - 1) / pattern.Length;
        var tiled = Engine.TensorTile(Tensor<T>.FromVector(pattern), new[] { copies });
        return Engine.TensorSlice(tiled, new[] { 0 }, new[] { length }).ToVector();
    }

    /// <summary>Symmetric Toeplitz matrix <c>R[i, j] = values[|i - j|]</c> of size p × p.</summary>
    public static Matrix<T> Toeplitz(Vector<T> values, int p)
    {
        if (p <= 0)
        {
            return new Matrix<T>(0, 0);
        }

        // A p x p matrix past int.MaxValue elements cannot be allocated: fail before either path sizes a buffer.
        _ = checked(p * p);
        if (IsDirectCpu() && p <= values.Length)
        {
            var result = new Matrix<T>(p, p);
            ref T src = ref MemoryMarshal.GetReference(values.AsSpan());
            ref T dst = ref MemoryMarshal.GetReference(result.AsWritableSpan());
            for (int i = 0; i < p; i++)
            {
                int row = i * p;
                for (int j = 0; j < i; j++)
                    Unsafe.Add(ref dst, row + j) = Unsafe.Add(ref src, i - j);
                for (int j = i; j < p; j++)
                    Unsafe.Add(ref dst, row + j) = Unsafe.Add(ref src, j - i);
            }
            return result;
        }

        var index = Enumerable.Range(0, p * p).Select(cell => Math.Abs(cell / p - cell % p));
        return Tensor<T>.FromVector(Gather(values, index), new[] { p, p }).ToMatrix();
    }

    /// <summary>
    /// Scales <paramref name="coefficients"/> in place by <c>target / Σ|c|</c> when <c>Σ|c|</c> exceeds
    /// <paramref name="limit"/>.
    /// </summary>
    public static void ShrinkAbsSum(Vector<T> coefficients, T limit, T target)
    {
        int n = coefficients.Length;
        if (n == 0)
        {
            return;
        }

        if (IsDirectCpu() && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            if (typeof(T) == typeof(double))
            {
                ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(coefficients.AsWritableSpan()));
                double abs = 0.0;
                for (int i = 0; i < n; i++)
                    abs += Math.Abs(Unsafe.Add(ref dst, i));
                double lim = Unsafe.As<T, double>(ref limit);
                if (abs > lim)
                {
                    double scale = Unsafe.As<T, double>(ref target) / abs;
                    for (int i = 0; i < n; i++)
                        Unsafe.Add(ref dst, i) *= scale;
                }
            }
            else
            {
                ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(coefficients.AsWritableSpan()));
                float abs = 0.0f;
                for (int i = 0; i < n; i++)
                    abs += Math.Abs(Unsafe.Add(ref dst, i));
                float lim = Unsafe.As<T, float>(ref limit);
                if (abs > lim)
                {
                    float scale = Unsafe.As<T, float>(ref target) / abs;
                    for (int i = 0; i < n; i++)
                        Unsafe.Add(ref dst, i) *= scale;
                }
            }
            return;
        }

        T absSum = Engine.Sum(Engine.Abs(coefficients));
        if (NumOps.GreaterThan(absSum, limit))
        {
            Engine.Multiply(coefficients, NumOps.Divide(target, absSum)).CopyTo(coefficients.AsWritableSpan());
        }
    }

    /// <summary>Formats the elements as "  {label}[{i + 1}] = {value:F4}" lines.</summary>
    public static IEnumerable<string> FormatCoefficients(Vector<T> coefficients, string label)
        => coefficients.Select((c, i) => $"  {label}[{i + 1}] = {FormatValue(c)}");

    /// <summary>
    /// Sums of every contiguous window of <paramref name="size"/> elements: element k is
    /// <c>Σ v[k .. k + size - 1]</c> (length <c>v.Length - size + 1</c>, empty when no window fits).
    /// </summary>
    public static Vector<T> WindowSums(Vector<T> v, int size)
    {
        if (size <= 0 || size > v.Length)
        {
            return new Vector<T>(0);
        }

        if (IsDirectCpu() && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            int count = v.Length - size + 1;
            var result = new Vector<T>(count);
            if (typeof(T) == typeof(double))
            {
                ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(v.AsSpan()));
                ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                // Every window is summed on its own, like the engine's unfold + reduce: a rolling
                // "sum += entering - leaving" update cancels catastrophically once a large value leaves the window.
                for (int k = 0; k < count; k++)
                {
                    double sum = 0.0;
                    for (int i = 0; i < size; i++)
                        sum += Unsafe.Add(ref src, k + i);
                    Unsafe.Add(ref dst, k) = sum;
                }
            }
            else
            {
                ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(v.AsSpan()));
                ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                for (int k = 0; k < count; k++)
                {
                    double sum = 0.0;
                    for (int i = 0; i < size; i++)
                        sum += Unsafe.Add(ref src, k + i);
                    Unsafe.Add(ref dst, k) = (float)sum;
                }
            }
            return result;
        }

        var windows = Engine.TensorUnfold(Tensor<T>.FromVector(v), 0, size, 1);
        return Engine.ReduceSum(windows, new[] { 1 }, keepDims: false).ToVector();
    }

    /// <summary>
    /// Per-phase sums <c>Σ_{i ≡ phase (mod period)} v[i]</c> (ascending i) and element counts for
    /// phases 0..period-1. Phases with no element have sum and count zero. Empty when period ≤ 0.
    /// </summary>
    public static (Vector<T> Sums, Vector<T> Counts) PhaseSums(Vector<T> v, int period)
    {
        if (period <= 0)
        {
            return (new Vector<T>(0), new Vector<T>(0));
        }

        int n = v.Length;
        if (n == 0)
        {
            return (new Vector<T>(period), new Vector<T>(period));
        }

        if (IsDirectCpu() && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            var sums = new Vector<T>(period);
            var counts = new Vector<T>(period);
            int fullP = n / period;
            int extraP = n % period;
            if (typeof(T) == typeof(double))
            {
                ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(v.AsSpan()));
                ref double ps = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(sums.AsWritableSpan()));
                ref double pc = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(counts.AsWritableSpan()));
                int phase = 0;
                for (int i = 0; i < n; i++)
                {
                    Unsafe.Add(ref ps, phase) += Unsafe.Add(ref src, i);
                    phase++;
                    if (phase == period) phase = 0;
                }
                for (int p = 0; p < period; p++)
                    Unsafe.Add(ref pc, p) = fullP + (p < extraP ? 1 : 0);
            }
            else
            {
                ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(v.AsSpan()));
                ref float ps = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(sums.AsWritableSpan()));
                ref float pc = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(counts.AsWritableSpan()));
                int phase = 0;
                for (int i = 0; i < n; i++)
                {
                    Unsafe.Add(ref ps, phase) += Unsafe.Add(ref src, i);
                    phase++;
                    if (phase == period) phase = 0;
                }
                for (int p = 0; p < period; p++)
                    Unsafe.Add(ref pc, p) = fullP + (p < extraP ? 1 : 0);
            }
            return (sums, counts);
        }

        int rows = (v.Length + period - 1) / period;
        int padding = rows * period - v.Length;
        var values = Tensor<T>.FromVector(Vector<T>.Concatenate(v, new Vector<T>(padding)), new[] { rows, period });

        int full = v.Length / period;
        int extra = v.Length % period;
        var countsT = new Tensor<int>(new[] { period },
            new Vector<int>(Enumerable.Range(0, period).Select(phase => full + (phase < extra ? 1 : 0))));
        return (Engine.ReduceSum(values, new[] { 0 }, keepDims: false).ToVector(), countsT.Cast<T>().ToVector());
    }

    /// <summary>
    /// For each position i of a length-<paramref name="n"/> series, the number of positions of
    /// <c>[i - half, i + half]</c> that lie inside the series, counted in int (a sum of ones in T saturates).
    /// </summary>
    public static Vector<T> InRangeCounts(int n, int half)
    {
        if (n <= 0)
        {
            return new Vector<T>(0);
        }

        var counts = new Tensor<int>(new[] { n }, new Vector<int>(
            Enumerable.Range(0, n).Select(i => Math.Min(n, i + half + 1) - Math.Max(0, i - half))));
        return counts.Cast<T>().ToVector();
    }

    /// <summary>
    /// Population mean and standard deviation of <paramref name="v"/>, accumulated in double.
    /// </summary>
    public static (double Mean, double Std) PopulationMeanStd(Vector<T> v)
    {
        int n = v.Length;
        if (n == 0)
        {
            return (double.NaN, double.NaN);
        }

        if (IsDirectCpu() && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            double inv = 1.0 / n;
            if (typeof(T) == typeof(double))
            {
                ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(v.AsSpan()));
                double sum = 0.0;
                for (int i = 0; i < n; i++)
                    sum += Unsafe.Add(ref src, i);
                double m = sum * inv;
                double vs = 0.0;
                for (int i = 0; i < n; i++)
                {
                    double d = Unsafe.Add(ref src, i) - m;
                    vs += d * d;
                }
                return (m, Math.Sqrt(vs * inv));
            }
            else
            {
                ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(v.AsSpan()));
                double sum = 0.0;
                for (int i = 0; i < n; i++)
                    sum += Unsafe.Add(ref src, i);
                double m = sum * inv;
                double vs = 0.0;
                for (int i = 0; i < n; i++)
                {
                    double d = Unsafe.Add(ref src, i) - m;
                    vs += d * d;
                }
                return (m, Math.Sqrt(vs * inv));
            }
        }

        var values = Tensor<T>.FromVector(v).Cast<double>();
        double mean = Engine.TensorMean(values);
        double variance = Engine.TensorMean(Engine.TensorSquare(Engine.TensorSubtractScalar(values, mean)));
        return (mean, Math.Sqrt(variance));
    }

    /// <summary>
    /// <c>(v[i] - mean) / scale</c> in double, rounded to T once: at a level far above the changes, T (Half most of all)
    /// has no digits left for the changes, so rounding before the level is taken out would lose them.
    /// </summary>
    public static Vector<T> StandardizeInDouble(double[] v, double mean, double scale)
        => ArimaEstimation.ToVector<T>(Array.ConvertAll(v, value => (value - mean) / scale));

    /// <summary><c>v[i] · scale + mean</c> in double, the inverse of <see cref="StandardizeInDouble"/>.</summary>
    public static double[] DestandardizeInDouble(Vector<T> v, double scale, double mean)
        => Array.ConvertAll(ArimaEstimation.ToDoubles(v), value => value * scale + mean);

    /// <summary>Element-wise <c>(v[i] - mean) / scale</c>.</summary>
    public static Vector<T> Standardize(Vector<T> v, T mean, T scale)
    {
        if (IsDirectCpu() && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            int n = v.Length;
            var result = new Vector<T>(n);
            if (n == 0) return result;
            if (typeof(T) == typeof(double))
            {
                double m = Unsafe.As<T, double>(ref mean);
                double s = Unsafe.As<T, double>(ref scale);
                ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(v.AsSpan()));
                ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                for (int i = 0; i < n; i++)
                    Unsafe.Add(ref dst, i) = (Unsafe.Add(ref src, i) - m) / s;
            }
            else
            {
                float m = Unsafe.As<T, float>(ref mean);
                float s = Unsafe.As<T, float>(ref scale);
                ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(v.AsSpan()));
                ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                for (int i = 0; i < n; i++)
                    Unsafe.Add(ref dst, i) = (Unsafe.Add(ref src, i) - m) / s;
            }
            return result;
        }

        return Engine.TensorDivideScalar(Engine.TensorSubtractScalar(Tensor<T>.FromVector(v), mean), scale).ToVector();
    }

    /// <summary>Element-wise <c>v[i] · scale + mean</c>.</summary>
    public static Vector<T> Destandardize(Vector<T> v, T scale, T mean)
    {
        if (IsDirectCpu() && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            int n = v.Length;
            var result = new Vector<T>(n);
            if (n == 0) return result;
            if (typeof(T) == typeof(double))
            {
                double s = Unsafe.As<T, double>(ref scale);
                double m = Unsafe.As<T, double>(ref mean);
                ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(v.AsSpan()));
                ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                for (int i = 0; i < n; i++)
                    Unsafe.Add(ref dst, i) = Unsafe.Add(ref src, i) * s + m;
            }
            else
            {
                float s = Unsafe.As<T, float>(ref scale);
                float m = Unsafe.As<T, float>(ref mean);
                ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(v.AsSpan()));
                ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                for (int i = 0; i < n; i++)
                    Unsafe.Add(ref dst, i) = Unsafe.Add(ref src, i) * s + m;
            }
            return result;
        }

        return Engine.TensorAddScalar(Engine.TensorMultiplyScalar(Tensor<T>.FromVector(v), scale), mean).ToVector();
    }

    /// <summary>Scalar <c>value · scale + mean</c> (one draw of a sequential sampler).</summary>
    public static T Destandardize(T value, T scale, T mean)
        => NumOps.Add(NumOps.Multiply(value, scale), mean);

    /// <summary>
    /// The <paramref name="length"/> values of <paramref name="y"/> ending just before index <paramref name="end"/>:
    /// element j is <c>y[end - length + j]</c>, or zero where that index is negative.
    /// </summary>
    public static Vector<T> PrecedingWindow(Vector<T> y, int end, int length)
    {
        int available = Math.Max(0, Math.Min(length, end));
        if (available == 0)
        {
            return new Vector<T>(Math.Max(length, 0));
        }

        if (IsDirectCpu() && length >= 0 && end <= y.Length)
        {
            var result = new Vector<T>(length);
            y.AsSpan().Slice(end - available, available).CopyTo(result.AsWritableSpan().Slice(length - available, available));
            return result;
        }

        return Vector<T>.Concatenate(new Vector<T>(length - available), y.GetSubVector(end - available, available));
    }

    /// <summary>
    /// A copy of <paramref name="target"/> with <c>result[positions[k]] = values[k]</c> for every k
    /// (positions must be distinct and in range).
    /// </summary>
    public static Vector<T> Scatter(Vector<T> target, int[] positions, Vector<T> values)
    {
        if (IsDirectCpu() && positions.Length <= values.Length)
        {
            int tLen = target.Length;
            bool valid = true;
            for (int k = 0; k < positions.Length; k++)
            {
                if ((uint)positions[k] >= (uint)tLen)
                {
                    valid = false;
                    break;
                }
            }

            if (valid)
            {
                var copy = target.Clone();
                if (positions.Length > 0)
                {
                    ref T dst = ref MemoryMarshal.GetReference(copy.AsWritableSpan());
                    ref T src = ref MemoryMarshal.GetReference(values.AsSpan());
                    for (int k = 0; k < positions.Length; k++)
                        Unsafe.Add(ref dst, positions[k]) = Unsafe.Add(ref src, k);
                }
                return copy;
            }
        }

        var result = Tensor<T>.FromVector(target.Clone());
        if (positions.Length > 0)
        {
            var index = new Tensor<int>(new[] { positions.Length }, new Vector<int>(positions));
            Engine.TensorIndexPutInPlace(result, new[] { index }, Tensor<T>.FromVector(values.GetSubVector(0, positions.Length)));
        }

        return result.ToVector();
    }

    /// <summary>
    /// Per-step empirical quantiles of sampled forecast paths: for each q, step h is the
    /// <c>clamp(floor(q · count), 0, count - 1)</c>-th smallest of the samples' values at h, with NaN
    /// samples ranked before every number (the order of a double sort).
    /// </summary>
    /// <exception cref="ArgumentOutOfRangeException">No samples while a quantile and a step are requested.</exception>
    public static Dictionary<double, Vector<T>> SampleQuantiles(IReadOnlyList<Vector<T>> samples, double[] quantiles, int horizon)
    {
        var result = new Dictionary<double, Vector<T>>();
        if (horizon <= 0)
        {
            foreach (var q in quantiles)
                result[q] = new Vector<T>(horizon);
            return result;
        }

        int count = samples.Count;
        if (count == 0)
        {
            if (quantiles.Length > 0)
                throw new ArgumentOutOfRangeException(nameof(samples), "At least one sample is required to compute quantiles.");
            return result;
        }

        var stacked = Engine.TensorSlice(
            Engine.TensorStack(samples.Select(sample => Tensor<T>.FromVector(sample)).ToArray(), 0),
            new[] { 0, 0 }, new[] { count, horizon });

        var nanMask = Engine.TensorIsNan(stacked);
        var shape = new[] { count, horizon };
        var nanFlags = Engine.TensorWhere(nanMask, Engine.TensorFullLike(new Tensor<int>(shape), 1), new Tensor<int>(shape));
        int[] nanCounts = Engine.ReduceSum(nanFlags, new[] { 0 }, keepDims: false).ToArray();
        bool anyNaN = nanCounts.Any(nanCount => nanCount > 0);

        var ranked = anyNaN
            ? Engine.TensorWhere(nanMask, Engine.TensorFullLike(stacked, NumOps.FromDouble(double.PositiveInfinity)), stacked)
            : stacked;
        var (sorted, _) = Engine.TensorSort(ranked, 0);
        var flatSorted = sorted.Reshape(new[] { count * horizon });
        T nan = anyNaN ? NumOps.FromDouble(double.NaN) : NumOps.Zero;
        foreach (var q in quantiles)
        {
            int idx = Math.Max(0, Math.Min((int)(q * count), count - 1));
            if (!anyNaN)
            {
                result[q] = Engine.TensorSlice(sorted, new[] { idx, 0 }, new[] { 1, horizon }).ToVector();
                continue;
            }

            int[] flatIndices = Enumerable.Range(0, horizon)
                .Select(h => Math.Max(idx - nanCounts[h], 0) * horizon + h)
                .ToArray();
            var picked = Engine.TensorIndexSelect(
                flatSorted, new Tensor<int>(new[] { horizon }, new Vector<int>(flatIndices)), 0);
            int[] pickNaN = Enumerable.Range(0, horizon).Select(h => idx < nanCounts[h] ? 1 : 0).ToArray();
            var pickNaNMask = Engine.TensorEqScalar(new Tensor<int>(new[] { horizon }, new Vector<int>(pickNaN)), 1);
            result[q] = Engine.TensorWhere(
                pickNaNMask, Engine.TensorFullLike(picked, nan), picked).ToVector();
        }

        return result;
    }

    private static string FormatValue(T value)
        => value is IFormattable formattable
            ? formattable.ToString("F4", System.Globalization.CultureInfo.CurrentCulture)
            : value?.ToString() ?? string.Empty;
}
