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
