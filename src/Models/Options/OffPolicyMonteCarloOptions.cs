namespace AiDotNet.Models.Options;

/// <summary>Options of <c>OffPolicyMonteCarloAgent</c>.</summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
public class OffPolicyMonteCarloOptions<T> : TabularOptions<T>
{
    /// <summary>
    /// The probability of a random action in the policy that collects the episodes, above 0 and at most 1. Default 0.3.
    /// </summary>
    public double BehaviorEpsilon { get; init; } = 0.3;

    /// <summary>
    /// What happens to an episode that a time limit cut off. Default: the value of its last state stands in for the
    /// rewards that were not seen.
    /// </summary>
    public TruncatedEpisodeHandling TruncatedEpisodes { get; init; } = TruncatedEpisodeHandling.Bootstrap;
}
