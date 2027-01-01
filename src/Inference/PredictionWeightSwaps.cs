namespace AiDotNet.Inference;

/// <summary>
/// Weight exchanges a forward performs around its computation, such as evaluating with a moving average of the weights
/// swapped into the parameter tensors, that a compiled plan must repeat around each replay.
/// </summary>
/// <remarks>
/// A compiled plan reads the parameter tensors it was traced over at the time it runs. A forward that swaps other values
/// into those tensors and back (in place, so the tensors stay the same objects) traced with the swapped values, but the
/// plan replays after the swap was undone and would read the trained weights instead. While a trace runs, such a forward
/// registers its swap here; the predictor applies each registered swap before a replay and undoes it after.
/// </remarks>
internal static class PredictionWeightSwaps
{
    [ThreadStatic] private static List<Action>? t_collector;

    /// <summary>Records <paramref name="swap"/> (its own inverse) for the trace running on this thread, if any.</summary>
    internal static void Register(Action swap) => t_collector?.Add(swap);

    /// <summary>Runs <paramref name="trace"/>, collecting the swaps its forward registers on this thread.</summary>
    internal static TResult Collect<TResult>(List<Action> swaps, Func<TResult> trace)
    {
        var previous = t_collector;
        t_collector = swaps;
        try
        {
            return trace();
        }
        finally
        {
            t_collector = previous;
        }
    }

    /// <summary>Runs <paramref name="replay"/> with <paramref name="swaps"/> applied, undoing them in reverse order after.</summary>
    internal static TResult Apply<TResult>(Action[]? swaps, Func<TResult> replay)
    {
        if (swaps is null || swaps.Length == 0) return replay();
        foreach (var swap in swaps) swap();
        try
        {
            return replay();
        }
        finally
        {
            for (int i = swaps.Length - 1; i >= 0; i--) swaps[i]();
        }
    }
}
