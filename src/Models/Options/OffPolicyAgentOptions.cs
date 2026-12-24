namespace AiDotNet.Models.Options;

/// <summary>Controls how an off-policy agent stores experience, samples training batches and updates target
/// networks.</summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para><b>For Beginners:</b> A replay buffer stores past observations, actions and rewards so the agent can learn
/// from a transition more than once. Set the state and action sizes to match the environment before constructing the
/// agent.</para>
/// <para><b>Architecture:</b> The base settings use four observation values, two actions, a batch of 32 and capacity
/// for 1,000,000 transitions. Derived agents choose their own network widths and can override these defaults.</para>
/// <para><b>Reference:</b> Mnih et al. (2015), Human-level control through deep reinforcement learning, Extended Data
/// Table 1. Schaul et al. (2016), Prioritized Experience Replay.</para>
/// </remarks>
public abstract class OffPolicyAgentOptions<T> : ModelOptions
{
    /// <summary>Initializes the options with a discount factor of 0.99.</summary>
    protected OffPolicyAgentOptions()
    {
        var numOps = MathHelper.GetNumericOperations<T>();
        DiscountFactor = numOps.FromDouble(0.99);
        TargetUpdateTau = numOps.One;
    }

    /// <summary>Copies every option from <paramref name="other"/>.</summary>
    protected OffPolicyAgentOptions(OffPolicyAgentOptions<T> other)
    {
        if (other is null) throw new ArgumentNullException(nameof(other));
        Seed = other.Seed;
        StateSize = other.StateSize;
        ActionSize = other.ActionSize;
        DiscountFactor = other.DiscountFactor;
        BatchSize = other.BatchSize;
        ReplayBufferSize = other.ReplayBufferSize;
        WarmupSteps = other.WarmupSteps;
        RandomWarmupActions = other.RandomWarmupActions;
        TrainFrequency = other.TrainFrequency;
        GradientSteps = other.GradientSteps;
        TargetUpdateTau = other.TargetUpdateTau;
        SampleWithReplacement = other.SampleWithReplacement;
        SaveReplayBuffer = other.SaveReplayBuffer;
        UsePrioritizedReplay = other.UsePrioritizedReplay;
        PriorityAlpha = other.PriorityAlpha;
        PriorityBeta = other.PriorityBeta;
        PriorityBetaFinal = other.PriorityBetaFinal;
        PriorityBetaSteps = other.PriorityBetaSteps;
        PriorityEpsilon = other.PriorityEpsilon;
    }

    /// <summary>The number of values in an observation.</summary>
    /// <value>Defaults to 4.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Count the numeric values returned by a single observation, including all
    /// features.</para>
    /// </remarks>
    public int StateSize { get; set; } = 4;

    /// <summary>The number of discrete actions, or the number of values in a continuous action.</summary>
    /// <value>Defaults to 2.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> For discrete control, count the choices. For continuous control, count the
    /// coordinates in one action.</para>
    /// </remarks>
    public int ActionSize { get; set; } = 2;

    /// <summary>The discount factor applied to rewards one step in the future.</summary>
    /// <value>Defaults to 0.99.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> With this setting, a reward of 100 one step from now contributes 99 to the current
    /// estimate.</para>
    /// </remarks>
    public T DiscountFactor { get; set; }

    /// <summary>The number of experiences in a training batch.</summary>
    /// <value>Defaults to 32 transitions.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> This is how many stored examples the agent uses for one update. Larger batches
    /// average over more examples.</para>
    /// </remarks>
    public int BatchSize { get; set; } = 32;

    /// <summary>The maximum number of transitions in the replay buffer.</summary>
    /// <value>Defaults to 1,000,000 transitions.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> When the buffer fills, new experience replaces the oldest entries. A larger
    /// capacity keeps a longer history in memory.</para>
    /// </remarks>
    public int ReplayBufferSize { get; set; } = 1_000_000;

    /// <summary>The number of environment steps collected before the first update.</summary>
    /// <value>Defaults to 1,000 environment steps.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Waiting gives the agent a range of examples to learn from before it starts updating
    /// its weights.</para>
    /// </remarks>
    public int WarmupSteps { get; set; } = 1000;

    /// <summary>Whether actions during the warm-up are drawn uniformly at random instead of from the policy.</summary>
    /// <value>Defaults to <see langword="false"/>.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Enable this to collect a wider range of initial experiences by choosing actions
    /// uniformly during warm-up.</para>
    /// </remarks>
    public bool RandomWarmupActions { get; set; }

    /// <summary>The number of environment steps between training calls that update the weights.</summary>
    /// <value>Defaults to 1 environment step.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> A value of four schedules one training call for every four interactions after
    /// warm-up.</para>
    /// </remarks>
    public int TrainFrequency { get; set; } = 1;

    /// <summary>The number of updates, each on a fresh batch, made every time the agent trains.</summary>
    /// <value>Defaults to 1 update.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Set this to two to draw two separate batches and update the agent twice on each
    /// training call.</para>
    /// </remarks>
    public int GradientSteps { get; set; } = 1;

    /// <summary>
    /// How far a target network moves to the online network at each target update: target = tau * online + (1 - tau) *
    /// target. 1 copies the online network.
    /// </summary>
    /// <value>Defaults to 1.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> The default replaces the target weights in full. A value of 0.01 moves them 1% of
    /// the way toward the current weights per update.</para>
    /// </remarks>
    public T TargetUpdateTau { get; set; }

    /// <summary>Whether one batch may hold the same experience twice, as in the authors' code of DQN, DDPG, TD3 and SAC.</summary>
    /// <value>Defaults to <see langword="true"/>.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Uniform sampling can draw the same example several times in one batch. Turn this
    /// off to draw distinct entries.</para>
    /// </remarks>
    public bool SampleWithReplacement { get; set; } = true;

    /// <summary>
    /// Whether saving or cloning the agent includes the stored experience, so that training continues exactly where it
    /// stopped. Turn it off for a smaller file when the agent will only be used, not trained further.
    /// </summary>
    /// <value>Defaults to <see langword="true"/>.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Keep the buffer to resume learning from the same examples. Excluding it can make a
    /// saved agent much smaller.</para>
    /// <para>Without it, further training of a loaded agent starts with an empty buffer, waits until a batch is stored and
    /// says so in the result's TrainingNotices. A replay buffer class of your own is never saved with the agent.</para>
    /// </remarks>
    public bool SaveReplayBuffer { get; set; } = true;

    /// <summary>Whether experiences are drawn by their last error (Schaul et al., 2016) instead of uniformly.</summary>
    /// <value>Defaults to <see langword="false"/>.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Enable this to revisit transitions with large prediction errors more
    /// frequently.</para>
    /// </remarks>
    public bool UsePrioritizedReplay { get; set; }

    /// <summary>The exponent applied to priorities when drawing a batch.</summary>
    /// <value>Defaults to 0.6.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Higher values favor examples with large errors. Zero gives every example the same
    /// sampling probability.</para>
    /// </remarks>
    public double PriorityAlpha { get; set; } = 0.6;

    /// <summary>The initial importance sampling exponent for prioritized replay.</summary>
    /// <value>Defaults to 0.4.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> This sets how strongly the first updates compensate for some examples being sampled
    /// more often than others.</para>
    /// </remarks>
    public double PriorityBeta { get; set; } = 0.4;

    /// <summary>The importance sampling exponent reached after <see cref="PriorityBetaSteps"/> steps.</summary>
    /// <value>Defaults to 1.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> At one, importance weights fully correct for the different sampling probabilities
    /// at the end of the schedule.</para>
    /// </remarks>
    public double PriorityBetaFinal { get; set; } = 1.0;

    /// <summary>The length of the linear importance sampling schedule.</summary>
    /// <value>Defaults to 1,000,000 environment steps.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> A longer schedule spreads the change from the starting correction to the final
    /// correction over more interactions.</para>
    /// </remarks>
    public int PriorityBetaSteps { get; set; } = 1_000_000;

    /// <summary>The positive offset added to each absolute error for prioritized replay.</summary>
    /// <value>Defaults to 0.000001.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> This small addition gives even an example with zero prediction error a chance to be
    /// sampled again.</para>
    /// </remarks>
    public double PriorityEpsilon { get; set; } = 1e-6;
}
