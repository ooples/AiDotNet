using System.Buffers;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;

namespace AiDotNet.Preprocessing.FeatureSelection.Filter;

/// <summary>
/// Shared pieces of the direct-CPU fast paths of the filter feature selectors, kept equivalent to the generic
/// tensor (reference) path: ranking of the published scores and validation of fitted column indices.
/// </summary>
internal static class FilterFastPathOps
{
    /// <summary>
    /// Throws when a fitted column index is outside <c>[0, srcCols)</c>, before an unchecked direct gather reads
    /// another row (or past the buffer) for it. Same exception as <see cref="PreprocessingTensorOps.SelectColumns{T}"/>.
    /// </summary>
    internal static void ValidateSelectedColumns(int[] columns, int srcCols)
    {
        for (int j = 0; j < columns.Length; j++)
        {
            if ((uint)columns[j] >= (uint)srcCols)
                throw new ArgumentOutOfRangeException(nameof(columns), $"Column index {columns[j]} is out of range [0, {srcCols}).");
        }
    }

    /// <summary>
    /// The positions of the <paramref name="k"/> largest of <c>scores[0..p)</c>, ascending, ranked exactly as
    /// <see cref="PreprocessingTensorOps.TopKIndicesSorted{T}"/> ranks the published T scores: values are first
    /// rounded to T (float), NaN ranks last, and ties keep the lower index.
    /// </summary>
    internal static int[] TopKIndicesSorted<T>(double[] scores, int p, int k) => SelectK<T>(scores, p, k, descending: true);

    /// <summary>
    /// The positions of the <paramref name="k"/> smallest of <c>scores[0..p)</c>, ascending, ranked exactly as
    /// <see cref="PreprocessingTensorOps.BottomKIndicesSorted{T}"/> ranks the published T values (NaN last).
    /// </summary>
    internal static int[] BottomKIndicesSorted<T>(double[] scores, int p, int k) => SelectK<T>(scores, p, k, descending: false);

    /// <summary>
    /// Range-scales one strided column (element i at <c>i * stride + col</c>) of a float or double buffer into
    /// <paramref name="dst"/> at the same positions, exactly as the reference
    /// <see cref="FeatureScoringTensorOps.RangeScaled{T}"/> does: <c>(x - min) / (max - min)</c> evaluated in T,
    /// dividing by the range (not multiplying by its reciprocal), halving a column whose range overflows T first,
    /// and 0 for a column whose range is not above 1e-10.
    /// </summary>
    internal static void RangeScaleColumn<T>(ReadOnlySpan<T> src, int n, int stride, int col, double[] dst)
    {
        const double minimumRange = 1e-10;
        if (typeof(T) == typeof(double))
        {
            ref double s = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(src));
            double mn = Unsafe.Add(ref s, col);
            double mx = mn;
            for (int i = 1; i < n; i++)
            {
                double v = Unsafe.Add(ref s, i * stride + col);
                if (v < mn) mn = v;
                if (v > mx) mx = v;
            }

            double range = mx - mn;
            double scale = 1.0;
            if (double.IsInfinity(range))
            {
                scale = 0.5;
                mn *= 0.5;
                mx *= 0.5;
                range = mx - mn;
            }

            if (range > minimumRange)
            {
                for (int i = 0; i < n; i++)
                {
                    int at = i * stride + col;
                    dst[at] = (Unsafe.Add(ref s, at) * scale - mn) / range;
                }
            }
            else
            {
                for (int i = 0; i < n; i++)
                    dst[i * stride + col] = 0.0;
            }
        }
        else if (typeof(T) == typeof(float))
        {
            ref float s = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(src));
            float mn = Unsafe.Add(ref s, col);
            float mx = mn;
            for (int i = 1; i < n; i++)
            {
                float v = Unsafe.Add(ref s, i * stride + col);
                if (v < mn) mn = v;
                if (v > mx) mx = v;
            }

            float range = mx - mn;
            float scale = 1.0f;
            if (float.IsInfinity(range))
            {
                scale = 0.5f;
                mn *= 0.5f;
                mx *= 0.5f;
                range = mx - mn;
            }

            if (range > (float)minimumRange)
            {
                for (int i = 0; i < n; i++)
                {
                    int at = i * stride + col;
                    float v = (float)(Unsafe.Add(ref s, at) * scale);
                    dst[at] = (float)((float)(v - mn) / range);
                }
            }
            else
            {
                for (int i = 0; i < n; i++)
                    dst[i * stride + col] = 0.0;
            }
        }
        else
        {
            throw new NotSupportedException($"RangeScaleColumn supports float and double, not {typeof(T).Name}.");
        }
    }

    private static int[] SelectK<T>(double[] scores, int p, int k, bool descending)
    {
        int count = Math.Min(Math.Max(k, 0), p);
        if (count == 0)
            return Array.Empty<int>();

        int[] order = ArrayPool<int>.Shared.Rent(p);
        double[] keys = ArrayPool<double>.Shared.Rent(p);
        try
        {
            bool roundToFloat = typeof(T) == typeof(float);
            for (int j = 0; j < p; j++)
            {
                order[j] = j;
                keys[j] = roundToFloat ? (float)scores[j] : scores[j];
            }

            Array.Sort(order, 0, p, new NaNLastStableComparer(keys, descending));
            var selected = new int[count];
            Array.Copy(order, 0, selected, 0, count);
            Array.Sort(selected);
            return selected;
        }
        finally
        {
            ArrayPool<int>.Shared.Return(order);
            ArrayPool<double>.Shared.Return(keys);
        }
    }

    private sealed class NaNLastStableComparer : IComparer<int>
    {
        private readonly double[] _values;
        private readonly bool _descending;

        public NaNLastStableComparer(double[] values, bool descending)
        {
            _values = values;
            _descending = descending;
        }

        public int Compare(int x, int y)
        {
            double vx = _values[x];
            double vy = _values[y];
            bool nx = double.IsNaN(vx);
            bool ny = double.IsNaN(vy);
            if (nx != ny) return nx ? 1 : -1;
            if (!nx && vx != vy)
            {
                int cmp = vx < vy ? -1 : 1;
                return _descending ? -cmp : cmp;
            }
            return x.CompareTo(y);
        }
    }
}
