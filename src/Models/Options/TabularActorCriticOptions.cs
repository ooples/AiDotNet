namespace AiDotNet.Models.Options;

/// <summary>Options of <c>TabularActorCriticAgent</c>.</summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
public class TabularActorCriticOptions<T> : TabularOptions<T>
{
    /// <summary>The step size of the policy. Default 0.01.</summary>
    public double ActorLearningRate { get; init; } = 0.01;

    /// <summary>The step size of the state values. Default 0.1.</summary>
    public double CriticLearningRate { get; init; } = 0.1;

    /// <summary>
    /// Whether the policy's updates shrink by the discount factor with every step of the episode, as in Sutton &amp; Barto
    /// (2018), Section 13.5. Default true. Many implementations leave this out, which lets late steps teach as much as
    /// early ones.
    /// </summary>
    public bool DiscountActorUpdates { get; init; } = true;
}
