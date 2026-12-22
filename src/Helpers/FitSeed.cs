using System.Globalization;
using AiDotNet.Models;

namespace AiDotNet.Helpers;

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

    /// <summary>Saves and loads a recorded seed, which is null before the first fit.</summary>
    public static void Declare<T>(ModelStateRegistry<T> state, string name, Func<int?> get, Action<int?> set)
        => state.DeclareString(
            name,
            () => get()?.ToString(CultureInfo.InvariantCulture),
            seed => set(seed is null ? null : int.Parse(seed, CultureInfo.InvariantCulture)));
}
