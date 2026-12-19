namespace AiDotNet.Pruning;

/// <summary>
/// Shared sparsity-to-count conversion for every pruning strategy and compressor.
/// </summary>
internal static class PruningCounts
{
    /// <summary>
    /// Number of the <paramref name="total"/> elements to prune for <paramref name="sparsity"/>:
    /// <c>round(sparsity * total)</c> with ties to even, the same rule as
    /// <c>torch.nn.utils.prune._compute_nparams_toprune</c>. A truncating cast would turn
    /// <c>0.29 * 100 = 28.999999999999996</c> into 28 and miss the requested sparsity.
    /// </summary>
    internal static int ToPrune(int total, double sparsity)
    {
        if (total <= 0 || sparsity <= 0)
            return 0;
        int count = (int)Math.Round(total * sparsity, MidpointRounding.ToEven);
        return Math.Min(Math.Max(count, 0), total);
    }
}

/// <summary>
/// Shared element tests for the pruning strategies' sparse-format conversions.
/// </summary>
internal static class PruningValues
{
    /// <summary>
    /// Whether each value is non-zero (a kept weight is any value that is not 0).
    /// </summary>
    /// <remarks>
    /// float and double are compared directly. Every other type uses its own typed zero test, because a double image
    /// is not faithful for all of them: a complex value with a nonzero imaginary part has no double value, and its
    /// conversion throws.
    /// </remarks>
    [AiDotNet.Attributes.ScalarKernel("float and double take a direct span loop; other types keep their own typed zero test, since a complex value has no double image.")]
    internal static bool[] NonZero<T>(ReadOnlySpan<T> values)
    {
        var result = new bool[values.Length];
        if (typeof(T) == typeof(double) || typeof(T) == typeof(float))
        {
            var doubles = ConversionsHelper.ToDoubles<T>(values);
            for (int i = 0; i < doubles.Length; i++) result[i] = doubles[i] != 0.0;
            return result;
        }

        var numOps = MathHelper.GetNumericOperations<T>();
        var zero = numOps.Zero;
        for (int i = 0; i < values.Length; i++) result[i] = !numOps.Equals(values[i], zero);
        return result;
    }
}
