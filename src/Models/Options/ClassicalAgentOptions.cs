using AiDotNet.ReinforcementLearning.Agents;

namespace AiDotNet.Models.Options;

/// <summary>
/// The setting every reinforcement learning agent has: the random seed, inherited from <see cref="ModelOptions"/>.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// An agent's own options class adds what that agent uses, so an option that exists has an effect. Agents built on
/// neural networks take <see cref="ReinforcementLearningOptions{T}"/>.
/// </remarks>
public class RLAgentOptions<T> : ModelOptions
{
}

/// <summary>Options of the multi-armed bandits, which have one state.</summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
public class BanditOptions<T> : RLAgentOptions<T>
{
    /// <summary>The number of arms to choose from. Default 10, the testbed of Sutton &amp; Barto (2018), Section 2.3.</summary>
    public int NumArms { get; init; } = 10;
}

/// <summary>Options of the agents that keep one table row per state.</summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
public class TabularOptions<T> : RLAgentOptions<T>
{
    /// <summary>The number of values in one observation. A state of another length is rejected. Default 4.</summary>
    public int StateSize { get; init; } = 4;

    /// <summary>The number of discrete actions. Default 2.</summary>
    public int ActionSize { get; init; } = 2;

    /// <summary>The discount factor gamma, from 0 (only the next reward counts) to 1. Default 0.99.</summary>
    public double DiscountFactor { get; init; } = 0.99;

    /// <summary>
    /// The number of decimals (0 to 15) a state is rounded to before it is looked up, or null to use the exact values.
    /// Default 4.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> a table needs states that repeat. With continuous observations almost no state repeats
    /// exactly, so fewer decimals put more observations into the same row.</para>
    /// </remarks>
    public int? StateDecimals { get; init; } = 4;
}

/// <summary>Options of the tabular agents that explore with an epsilon-greedy policy.</summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// The default is the fixed epsilon of 0.1 that Sutton &amp; Barto (2018) use for most of their examples. For a decaying
/// epsilon set all three values, or give the training run an exploration schedule
/// (<c>RLTrainingOptions.ExplorationSchedule</c>).
/// </remarks>
public class EpsilonGreedyTabularOptions<T> : TabularOptions<T>
{
    /// <summary>The probability of a random action in the first episode. Default 0.1.</summary>
    public double EpsilonStart { get; init; } = 0.1;

    /// <summary>The lowest probability of a random action. Default 0.1.</summary>
    public double EpsilonEnd { get; init; } = 0.1;

    /// <summary>The factor epsilon is multiplied by after every episode, down to <see cref="EpsilonEnd"/>. Default 1 (no decay).</summary>
    public double EpsilonDecay { get; init; } = 1.0;
}

/// <summary>Options of the tabular temporal-difference agents.</summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
public class TabularControlOptions<T> : EpsilonGreedyTabularOptions<T>
{
    /// <summary>The step size alpha, above 0 and at most 1. Default 0.1.</summary>
    public double LearningRate { get; init; } = 0.1;
}

/// <summary>Options of the agents whose values are linear in the state's features.</summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
public class LinearOptions<T> : RLAgentOptions<T>
{
    /// <summary>The number of features, which is the length of the state vectors the agent is given. Default 4.</summary>
    public int FeatureSize { get; init; } = 4;

    /// <summary>The number of discrete actions. Default 2.</summary>
    public int ActionSize { get; init; } = 2;

    /// <summary>The discount factor gamma, from 0 to 1. Default 0.99.</summary>
    public double DiscountFactor { get; init; } = 0.99;

    /// <summary>
    /// Whether to add a feature that is always 1, so that the value of a state whose features are all zero need not be
    /// zero. Default false: the features are used as they are given.
    /// </summary>
    public bool UseBias { get; init; }
}

/// <summary>Options of the linear agents that explore with an epsilon-greedy policy.</summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
public class EpsilonGreedyLinearOptions<T> : LinearOptions<T>
{
    /// <summary>The probability of a random action in the first episode. Default 0.1.</summary>
    public double EpsilonStart { get; init; } = 0.1;

    /// <summary>The lowest probability of a random action. Default 0.1.</summary>
    public double EpsilonEnd { get; init; } = 0.1;

    /// <summary>The factor epsilon is multiplied by after every episode, down to <see cref="EpsilonEnd"/>. Default 1 (no decay).</summary>
    public double EpsilonDecay { get; init; } = 1.0;
}

/// <summary>What a Monte Carlo agent does with an episode that a time limit cut off.</summary>
public enum TruncatedEpisodeHandling
{
    /// <summary>The value the agent expects from the last state stands in for the rewards that were not seen.</summary>
    Bootstrap,

    /// <summary>The episode is not learned from. If a time limit ends every episode, nothing is learned.</summary>
    Discard,
}

/// <summary>How an eligibility trace grows when its state-action pair is visited again.</summary>
public enum EligibilityTraceType
{
    /// <summary>e = e + 1.</summary>
    Accumulating,

    /// <summary>e = 1.</summary>
    Replacing,

    /// <summary>e = (1 - learning rate) * e + 1.</summary>
    Dutch,
}
