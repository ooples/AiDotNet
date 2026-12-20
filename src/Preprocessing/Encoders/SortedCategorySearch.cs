using System.Runtime.CompilerServices;

namespace AiDotNet.Preprocessing.Encoders;

/// <summary>
/// NaN-aware lookups into a fitted, ascending category table, shared by the encoders' direct CPU paths.
/// </summary>
/// <remarks>
/// Fitted tables keep a missing (NaN) category apart from the ordered numbers: the tensor fits put it first,
/// and <see cref="OrdinalEncoder{T}"/> sorts it last. Relational comparisons are false for NaN, so a plain
/// binary search can land on a NaN midpoint and discard the numeric range, or never find the NaN category.
/// These searches match the reference <c>PreprocessingTensorOps.LookupSorted</c>: a NaN value matches the first
/// NaN category (wherever the NaN run sits), and a number is searched among the numeric categories only,
/// returning the first equal entry. The result is the matching position or -1.
/// </remarks>
internal static class SortedCategorySearch
{
    public static int IndexOf(ref double sorted, int length, double value)
    {
        if (length <= 0) return -1;
        int lo = 0;
        int hi = length - 1;
        while (lo <= hi && double.IsNaN(Unsafe.Add(ref sorted, lo))) lo++;
        while (hi >= lo && double.IsNaN(Unsafe.Add(ref sorted, hi))) hi--;

        if (double.IsNaN(value))
        {
            if (lo > 0) return 0;
            return hi < length - 1 ? hi + 1 : -1;
        }

        // Lower bound over the numeric range [lo, hi]: first entry that is not less than value.
        int first = lo;
        int count = hi - lo + 1;
        while (count > 0)
        {
            int step = count >> 1;
            int mid = first + step;
            if (Unsafe.Add(ref sorted, mid) < value)
            {
                first = mid + 1;
                count -= step + 1;
            }
            else
            {
                count = step;
            }
        }

        return first <= hi && Unsafe.Add(ref sorted, first) == value ? first : -1;
    }

    public static int IndexOf(ref float sorted, int length, float value)
    {
        if (length <= 0) return -1;
        int lo = 0;
        int hi = length - 1;
        while (lo <= hi && float.IsNaN(Unsafe.Add(ref sorted, lo))) lo++;
        while (hi >= lo && float.IsNaN(Unsafe.Add(ref sorted, hi))) hi--;

        if (float.IsNaN(value))
        {
            if (lo > 0) return 0;
            return hi < length - 1 ? hi + 1 : -1;
        }

        int first = lo;
        int count = hi - lo + 1;
        while (count > 0)
        {
            int step = count >> 1;
            int mid = first + step;
            if (Unsafe.Add(ref sorted, mid) < value)
            {
                first = mid + 1;
                count -= step + 1;
            }
            else
            {
                count = step;
            }
        }

        return first <= hi && Unsafe.Add(ref sorted, first) == value ? first : -1;
    }

    /// <summary>NaN-aware equality: two NaNs are the same (missing) category.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static bool SameCategory(double a, double b) => a == b || (double.IsNaN(a) && double.IsNaN(b));

    /// <summary>NaN-aware equality: two NaNs are the same (missing) category.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static bool SameCategory(float a, float b) => a == b || (float.IsNaN(a) && float.IsNaN(b));
}
