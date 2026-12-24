using AiDotNet.Models;

namespace AiDotNet.Helpers;

/// <summary>Something that draws a random seed for each run, unless its options or the run it is part of give one.</summary>
internal interface ITakesRunSeed
{
    /// <summary>The seed to use when the options give none, or null to draw one.</summary>
    int? RunSeed { get; set; }
}

/// <summary>
/// The seed of one fit: the configured one, or a random one the model records so that the fit can be repeated.
/// </summary>
internal static class FitSeed
{
    /// <summary>The configured seed, or a new random one when none is configured.</summary>
    public static int Choose(int? configured) => configured ?? RandomHelper.CreateSecureRandom().Next();

    /// <summary>
    /// Starts the random stream of a fit. Called at the start of every fit, it makes a seeded refit on the same data give
    /// the same result.
    /// </summary>
    /// <param name="configured">The seed in the options, or null.</param>
    /// <param name="used">The seed the stream was started from, for the model to record.</param>
    public static Random Start(int? configured, out int used)
    {
        used = Choose(configured);
        return RandomHelper.CreateSeededRandom(used);
    }

    /// <summary>
    /// The seed of one named part of a run, such as "split" or "search/trial/5". It depends only on the run's seed and
    /// the name, so adding, removing or reordering other parts does not change it.
    /// </summary>
    /// <remarks>
    /// The values are part of what makes a saved seed repeatable: changing this function changes every seeded run.
    /// The result is never negative, because <see cref="Random"/> gives a seed and its negative the same stream.
    /// </remarks>
    /// <param name="seed">The seed of the whole run.</param>
    /// <param name="path">The part's stable name.</param>
    public static int Derive(int seed, string path)
    {
        uint mixed = unchecked(((uint)seed * 0x9E3779B1u) ^ StableHash.Fnv1a(path));
        mixed = unchecked((mixed ^ (mixed >> 16)) * 0x85EBCA6Bu);
        mixed = unchecked((mixed ^ (mixed >> 13)) * 0xC2B2AE35u);
        mixed ^= mixed >> 16;
        return (int)(mixed & int.MaxValue);
    }

    /// <summary>
    /// Saves and loads a recorded seed, which is null before the first fit. Loading a file written before seeds were
    /// recorded sets it to null, so a model never reports its own fresh seed for weights it loaded.
    /// </summary>
    public static void Declare<T>(ModelStateRegistry<T> state, string name, Func<int?> get, Action<int?> set)
    {
        state.DeclareSeed(name, get, set);
        state.ResetWhenAbsent(name, () => set(null));
    }
}
