namespace AiDotNet.Models.Options;

/// <summary>Options of <c>ThompsonSamplingAgent</c>.</summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
public class ThompsonSamplingOptions<T> : BanditOptions<T>
{
    /// <summary>The reward that counts as a failure. Default 0.</summary>
    public double MinReward { get; init; }

    /// <summary>
    /// The reward that counts as a success. Default 1. A reward in between counts as a success with the probability that
    /// matches its place; one outside the two is an error.
    /// </summary>
    public double MaxReward { get; init; } = 1.0;

    /// <summary>The number of successes every arm starts with. Default 1; 1 and 1 make every success rate equally likely.</summary>
    public double PriorSuccesses { get; init; } = 1.0;

    /// <summary>The number of failures every arm starts with. Default 1.</summary>
    public double PriorFailures { get; init; } = 1.0;
}
