using AiDotNet.ReinforcementLearning.Policies;

namespace AiDotNet.Models.Options;

/// <summary>Options of <c>LSTDAgent</c>.</summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
public class LSTDOptions<T> : LinearOptions<T>
{
    /// <summary>
    /// The policy whose values are learned, or null for one that takes every action with equal probability. Default null.
    /// The policy is not part of a saved agent: give it again to the agent that loads the file.
    /// </summary>
    public IPolicy<T>? Policy { get; init; }

    /// <summary>The ridge term lambda added to the diagonal of the system, zero or more. Default 0.01.</summary>
    public double RegularizationParam { get; init; } = 0.01;
}
