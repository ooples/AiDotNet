namespace AiDotNet.Models.Options;

/// <summary>
/// The options every agent shares that learns from a replay buffer: how experience is stored and drawn, when the agent
/// learns, and how its target networks follow.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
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
    public int StateSize { get; set; } = 4;

    /// <summary>The number of discrete actions, or the number of values in a continuous action.</summary>
    public int ActionSize { get; set; } = 2;

    /// <summary>The discount factor gamma: how much a reward one step later counts.</summary>
    public T DiscountFactor { get; set; }

    /// <summary>The number of experiences in a training batch.</summary>
    public int BatchSize { get; set; } = 32;

    /// <summary>The number of experiences kept; the oldest is overwritten.</summary>
    public int ReplayBufferSize { get; set; } = 1_000_000;

    /// <summary>The number of environment steps collected before the first update.</summary>
    public int WarmupSteps { get; set; } = 1000;

    /// <summary>Whether actions during the warm-up are drawn uniformly at random instead of from the policy.</summary>
    public bool RandomWarmupActions { get; set; }

    /// <summary>The number of environment steps between training calls that update the weights.</summary>
    public int TrainFrequency { get; set; } = 1;

    /// <summary>The number of updates, each on a fresh batch, made every time the agent trains.</summary>
    public int GradientSteps { get; set; } = 1;

    /// <summary>
    /// How far a target network moves to the online network at each target update: target = tau * online + (1 - tau) *
    /// target. 1 copies the online network.
    /// </summary>
    public T TargetUpdateTau { get; set; }

    /// <summary>Whether one batch may hold the same experience twice, as in the authors' code of DQN, DDPG, TD3 and SAC.</summary>
    public bool SampleWithReplacement { get; set; } = true;

    /// <summary>
    /// Whether saving or cloning the agent includes the stored experience, so that training continues exactly where it
    /// stopped. Turn it off for a smaller file when the agent will only be used, not trained further.
    /// </summary>
    /// <remarks>
    /// Without it, further training of a loaded agent starts with an empty buffer, waits until a batch is stored and
    /// says so in the result's TrainingNotices. A replay buffer class of your own is never saved with the agent.
    /// </remarks>
    public bool SaveReplayBuffer { get; set; } = true;

    /// <summary>Whether experiences are drawn by their last error (Schaul et al., 2016) instead of uniformly.</summary>
    public bool UsePrioritizedReplay { get; set; }

    /// <summary>With prioritized replay: how strongly priorities count (alpha); 0 is uniform.</summary>
    public double PriorityAlpha { get; set; } = 0.6;

    /// <summary>With prioritized replay: how far importance weights correct at the start of training (beta).</summary>
    public double PriorityBeta { get; set; } = 0.4;

    /// <summary>With prioritized replay: the value beta reaches after <see cref="PriorityBetaSteps"/> steps.</summary>
    public double PriorityBetaFinal { get; set; } = 1.0;

    /// <summary>With prioritized replay: the number of environment steps over which beta rises linearly.</summary>
    public int PriorityBetaSteps { get; set; } = 1_000_000;

    /// <summary>With prioritized replay: added to every absolute error, so that no experience is never drawn.</summary>
    public double PriorityEpsilon { get; set; } = 1e-6;
}
