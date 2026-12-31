using System.Buffers;
using System.Runtime.CompilerServices;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Preprocessing;

/// <summary>
/// Guards shared by the direct CPU fast paths of the preprocessing transformers.
/// </summary>
internal static class PreprocessingFastPath
{
    /// <summary>
    /// True when <paramref name="selected"/> covers every one of the <paramref name="columns"/> columns, so a fast
    /// path may skip its membership mask. Decided by membership, not by length: explicit selections may repeat an
    /// index (for example <c>[0, 0]</c> on two columns selects only column 0), which a length test would treat as
    /// selecting every column.
    /// </summary>
    internal static bool CoversAllColumns(int[] selected, int columns)
    {
        if (selected.Length != columns)
        {
            return false;
        }

        // The default selection is 0..columns-1, which needs no scratch.
        bool identity = true;
        for (int i = 0; i < columns; i++)
        {
            if (selected[i] != i)
            {
                identity = false;
                break;
            }
        }

        if (identity)
        {
            return true;
        }

        bool[] seen = ArrayPool<bool>.Shared.Rent(columns);
        try
        {
            Array.Clear(seen, 0, columns);
            for (int i = 0; i < columns; i++)
            {
                int c = selected[i];
                if ((uint)c >= (uint)columns || seen[c])
                {
                    return false;
                }

                seen[c] = true;
            }

            return true;
        }
        finally
        {
            ArrayPool<bool>.Shared.Return(seen);
        }
    }

    /// <summary>
    /// Rejects a fitted per-column parameter whose width differs from the data's column count before a fast path
    /// reads it unchecked (same exception as the reference path's ScalerTensorOps parameter check), so corrupt or
    /// edited persisted state raises a managed error instead of reading out of bounds.
    /// </summary>
    internal static void EnsureParameterWidth<T>(Vector<T> parameter, int columns, string name)
    {
        if (parameter.Length != columns)
        {
            throw new ArgumentException(
                $"Parameter has {parameter.Length} entries, but the data has {columns} columns.", name);
        }
    }

    /// <summary>
    /// Partitions <paramref name="arr"/>[<paramref name="left"/>..<paramref name="right"/>] in-place so that
    /// <c>arr[k]</c> holds the k-th smallest element, all elements before <paramref name="k"/> are &lt;= <c>arr[k]</c>,
    /// and all elements after <paramref name="k"/> are &gt;= <c>arr[k]</c>. Assumes no NaN values in the slice.
    /// </summary>
    internal static void QuickSelectDouble(double[] arr, int left, int right, int k)
    {
        while (left < right)
        {
            int mid = left + ((right - left) >> 1);
            // Median-of-three pivot
            if (arr[mid] < arr[left]) (arr[left], arr[mid]) = (arr[mid], arr[left]);
            if (arr[right] < arr[left]) (arr[left], arr[right]) = (arr[right], arr[left]);
            if (arr[right] < arr[mid]) (arr[mid], arr[right]) = (arr[right], arr[mid]);
            double pivot = arr[mid];

            int i = left;
            int j = right;
            while (i <= j)
            {
                while (arr[i] < pivot) i++;
                while (arr[j] > pivot) j--;
                if (i <= j)
                {
                    (arr[i], arr[j]) = (arr[j], arr[i]);
                    i++;
                    j--;
                }
            }

            if (k <= j)
            {
                right = j;
            }
            else if (k >= i)
            {
                left = i;
            }
            else
            {
                return;
            }
        }
    }

    /// <summary>
    /// Single-precision counterpart of <see cref="QuickSelectDouble"/>.
    /// </summary>
    internal static void QuickSelectFloat(float[] arr, int left, int right, int k)
    {
        while (left < right)
        {
            int mid = left + ((right - left) >> 1);
            if (arr[mid] < arr[left]) (arr[left], arr[mid]) = (arr[mid], arr[left]);
            if (arr[right] < arr[left]) (arr[left], arr[right]) = (arr[right], arr[left]);
            if (arr[right] < arr[mid]) (arr[mid], arr[right]) = (arr[right], arr[mid]);
            float pivot = arr[mid];

            int i = left;
            int j = right;
            while (i <= j)
            {
                while (arr[i] < pivot) i++;
                while (arr[j] > pivot) j--;
                if (i <= j)
                {
                    (arr[i], arr[j]) = (arr[j], arr[i]);
                    i++;
                    j--;
                }
            }

            if (k <= j)
            {
                right = j;
            }
            else if (k >= i)
            {
                left = i;
            }
            else
            {
                return;
            }
        }
    }

    /// <summary>
    /// Computes the linear-interpolated quantile <paramref name="q"/> in [0, 1] over <paramref name="buf"/>[0..<paramref name="count"/>-1]
    /// using O(n) QuickSelect instead of O(n log n) full sort.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static double LinearQuantileSelectDouble(double[] buf, int count, double q, int searchLeft, int searchRight, out int selectedLo)
    {
        double pos = q * (count - 1);
        int lo = (int)Math.Floor(pos);
        int hi = (int)Math.Ceiling(pos);
        selectedLo = lo;

        QuickSelectDouble(buf, searchLeft, searchRight, lo);
        double vLo = buf[lo];
        if (hi == lo)
        {
            return vLo;
        }

        // Since buf[lo+1..searchRight] are all >= buf[lo], the (lo+1)-th order statistic is their minimum.
        double vHi = buf[lo + 1];
        for (int i = lo + 2; i <= searchRight; i++)
        {
            if (buf[i] < vHi) vHi = buf[i];
        }
        double w = pos - lo;
        return (1.0 - w) * vLo + w * vHi;
    }

    /// <summary>
    /// Single-precision counterpart of <see cref="LinearQuantileSelectDouble"/> (interpolated in double, narrowed once).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static float LinearQuantileSelectFloat(float[] buf, int count, double q, int searchLeft, int searchRight, out int selectedLo)
    {
        double pos = q * (count - 1);
        int lo = (int)Math.Floor(pos);
        int hi = (int)Math.Ceiling(pos);
        selectedLo = lo;

        QuickSelectFloat(buf, searchLeft, searchRight, lo);
        float vLo = buf[lo];
        if (hi == lo)
        {
            return vLo;
        }

        float vHi = buf[lo + 1];
        for (int i = lo + 2; i <= searchRight; i++)
        {
            if (buf[i] < vHi) vHi = buf[i];
        }
        double w = pos - lo;
        return (float)((1.0 - w) * (double)vLo + w * (double)vHi);
    }
}
