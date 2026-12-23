namespace AiDotNet.Models.Options;

/// <summary>Options of <c>MonteCarloExploringStartsAgent</c>.</summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
public class MonteCarloExploringStartsOptions<T> : TabularOptions<T>
{
    /// <summary>
    /// What happens to an episode that a time limit cut off. Default: the value of its last state stands in for the
    /// rewards that were not seen.
    /// </summary>
    public TruncatedEpisodeHandling TruncatedEpisodes { get; init; } = TruncatedEpisodeHandling.Bootstrap;
}
