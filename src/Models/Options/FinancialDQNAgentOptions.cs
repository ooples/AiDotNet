namespace AiDotNet.Models.Options;

/// <summary>
/// Configuration options for the Financial DQN (Deep Q-Network) trading agent.
/// </summary>
/// <typeparam name="T">The numeric type for calculations.</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> DQN is a value-based RL algorithm suited for discrete
/// action spaces (e.g., buy/hold/sell). These options extend the base trading
/// agent options with DQN-specific parameters.
/// </para>
/// </remarks>
public class FinancialDQNAgentOptions<T> : TradingAgentOptions<T>
{
    /// <summary>Creates options with the default values.</summary>
    [System.Diagnostics.CodeAnalysis.SetsRequiredMembers]
    public FinancialDQNAgentOptions()
    {
        // Mnih et al. 2015, Extended Data Table 1: RMSProp at 0.00025, minibatches of 32, a replay memory of a million
        // transitions, 50,000 random steps before learning starts and a target network refreshed every 10,000 updates.
        LearningRate = MathHelper.GetNumericOperations<T>().FromDouble(0.00025);
        BatchSize = 32;
        ReplayBufferSize = 1_000_000;
        WarmupSteps = 50_000;
        TargetUpdateFrequency = 10_000;
        // Exploration falls from 1 to 0.1 over a million steps. The paper's fall is linear; EpsilonDecay is a factor per
        // update, so this one reaches 0.1 at the same step along a geometric curve.
        EpsilonEnd = 0.1;
        EpsilonDecay = Math.Pow(0.1, 1e-6);
    }

    /// <summary>Creates a copy of another options instance.</summary>
    /// <param name="other">The options to copy.</param>
    [System.Diagnostics.CodeAnalysis.SetsRequiredMembers]
    public FinancialDQNAgentOptions(FinancialDQNAgentOptions<T> other) : base(other)
    {
        // This used to chain to this() and copy only the two properties below, so a copy silently lost
        // every base property — StateSize, ActionSize, Seed and the rest — and produced an agent of a
        // different shape than the one copied.
        UseDoubleDQN = other.UseDoubleDQN;
        UseDuelingNetwork = other.UseDuelingNetwork;
    }

    /// <summary>
    /// Whether to use double DQN for more stable Q-value estimates.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Double DQN reduces overestimation of Q-values,
    /// leading to more stable and reliable trading decisions.
    /// </para>
    /// <para>Off by default: it is the later method of van Hasselt et al. 2016, not part of the DQN paper.</para>
    /// </remarks>
    public bool UseDoubleDQN { get; set; }

    /// <summary>
    /// Whether to use dueling network architecture.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Dueling DQN separates state value and action advantage,
    /// which can improve learning in states where actions don't matter much.
    /// </para>
    /// </remarks>
    public bool UseDuelingNetwork { get; set; } = false;
}
