using System;

namespace AiDotNet.Helpers;

/// <summary>
/// Order-preserving scans over values of a numeric type, compared in that type.
/// </summary>
/// <remarks>
/// A double image cannot stand in for these comparisons: decimals that differ below double precision convert to
/// the same double, so an arg-max, a range check or an equality test on the image can change the result. Each scan
/// is one comparison per element, so it is a scalar kernel by nature.
/// </remarks>
[AiDotNet.Attributes.ScalarKernel("Order-preserving scans: one comparison per element in the numeric type itself, since a "
    + "double image merges decimals that differ below double precision.")]
internal static class NumericOrdering
{
    /// <summary>
    /// The first index whose value is strictly greater (<paramref name="sign"/> = +1) or strictly smaller
    /// (<paramref name="sign"/> = −1) than every earlier value; −1 for an empty span.
    /// </summary>
    public static int IndexOfExtreme<T>(ReadOnlySpan<T> values, int sign)
    {
        if (values.Length == 0) return -1;
        var ops = MathHelper.GetNumericOperations<T>();
        int best = 0;
        for (int i = 1; i < values.Length; i++)
        {
            if (sign * ops.Compare(values[i], values[best]) > 0) best = i;
        }

        return best;
    }

    /// <summary>The first index of the largest value; −1 for an empty span.</summary>
    public static int IndexOfMax<T>(ReadOnlySpan<T> values) => IndexOfExtreme(values, +1);

    /// <summary>The first index of the smallest value; −1 for an empty span.</summary>
    public static int IndexOfMin<T>(ReadOnlySpan<T> values) => IndexOfExtreme(values, -1);

    /// <summary>
    /// The index a left fold <c>(a, b) =&gt; Compare(a, b) &lt; 0 ? a : b</c> ends on: the running value is kept only
    /// while it is strictly smaller, so ties (and incomparable values) move to the later element. −1 when empty.
    /// </summary>
    public static int IndexOfFoldMin<T>(ReadOnlySpan<T> values)
    {
        if (values.Length == 0) return -1;
        var ops = MathHelper.GetNumericOperations<T>();
        int best = 0;
        for (int i = 1; i < values.Length; i++)
        {
            if (!(ops.Compare(values[best], values[i]) < 0)) best = i;
        }

        return best;
    }

    /// <summary>Whether the spans have the same length and every pair compares equal.</summary>
    public static bool ElementsEqual<T>(ReadOnlySpan<T> left, ReadOnlySpan<T> right)
    {
        if (left.Length != right.Length) return false;
        var ops = MathHelper.GetNumericOperations<T>();
        for (int i = 0; i < left.Length; i++)
        {
            if (ops.Compare(left[i], right[i]) != 0) return false;
        }

        return true;
    }

    /// <summary>
    /// Throws unless every value lies in [<paramref name="lower"/>, <paramref name="upper"/>] and the values never
    /// decrease, starting from <paramref name="lower"/>.
    /// </summary>
    public static void RequireNonDecreasingWithin<T>(ReadOnlySpan<T> values, T lower, T upper, string rangeMessage, string orderMessage)
    {
        var ops = MathHelper.GetNumericOperations<T>();
        T previous = lower;
        for (int i = 0; i < values.Length; i++)
        {
            if (ops.Compare(values[i], lower) < 0 || ops.Compare(values[i], upper) > 0)
                throw new ArgumentException(rangeMessage);
            if (ops.Compare(values[i], previous) < 0)
                throw new ArgumentException(orderMessage);
            previous = values[i];
        }
    }

    /// <summary>The first index of the largest value under GreaterThan; −1 for an empty span.</summary>
    public static int IndexOfGreatest<T>(ReadOnlySpan<T> values)
    {
        if (values.Length == 0) return -1;
        var ops = MathHelper.GetNumericOperations<T>();
        int best = 0;
        for (int i = 1; i < values.Length; i++)
        {
            if (ops.GreaterThan(values[i], values[best])) best = i;
        }

        return best;
    }

    /// <summary>
    /// The first index of the largest value that is GreaterThan <paramref name="floor"/>; −1 when none is.
    /// </summary>
    public static int IndexOfGreatestAbove<T>(ReadOnlySpan<T> values, T floor)
    {
        var ops = MathHelper.GetNumericOperations<T>();
        int best = -1;
        T bestValue = floor;
        for (int i = 0; i < values.Length; i++)
        {
            if (ops.GreaterThan(values[i], bestValue))
            {
                bestValue = values[i];
                best = i;
            }
        }

        return best;
    }
}
