using AiDotNet.Attributes;

namespace AiDotNet.Models.Options;

/// <summary>Options of <see cref="ReinforcementLearning.Agents.PPO.PPOAgent{T}"/>.</summary>
/// <remarks>
/// <para><b>For Beginners:</b> PPO collects a batch of experience, learns from it several times, and limits how far the
/// policy may move away from the one that collected it. That makes it hard to break by an unlucky batch.</para>
/// </remarks>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
[PaperDefault(nameof(StepsPerUpdate), 2048, Source = "Schulman et al. 2017, Table 3: horizon T")]
[PaperDefault(nameof(PolicyLearningRate), 0.0003, Source = "Schulman et al. 2017, Table 3: Adam stepsize")]
[PaperDefault(nameof(TrainingEpochs), 10, Source = "Schulman et al. 2017, Table 3")]
[PaperDefault(nameof(MiniBatchSize), 64, Source = "Schulman et al. 2017, Table 3")]
[PaperDefault(nameof(DiscountFactor), 0.99, Source = "Schulman et al. 2017, Table 3")]
[PaperDefault(nameof(GaeLambda), 0.95, Source = "Schulman et al. 2017, Table 3")]
[PaperDefault(nameof(ClipEpsilon), 0.2, Source = "Schulman et al. 2017, Table 1: the best clipping parameter")]
public class PPOOptions<T> : OnPolicyAgentOptions<T>
{
    /// <summary>Initializes the options with the paper's values for continuous control.</summary>
    public PPOOptions()
    {
        var numOps = MathHelper.GetNumericOperations<T>();
        StepsPerUpdate = 2048;
        GaeLambda = numOps.FromDouble(0.95);
        ClipEpsilon = numOps.FromDouble(0.2);
        NormalizeAdvantages = true;
    }

    /// <summary>Copies every option from <paramref name="other"/>.</summary>
    public PPOOptions(PPOOptions<T> other) : base(other)
    {
        ClipEpsilon = other.ClipEpsilon;
        MiniBatchSize = other.MiniBatchSize;
        TrainingEpochs = other.TrainingEpochs;
        ValueClipRange = other.ValueClipRange;
        TargetKl = other.TargetKl;
    }

    /// <summary>How far the probability of an action may move from the collecting policy's before the gain stops counting.</summary>
    public T ClipEpsilon { get; set; }

    /// <summary>The number of steps in each minibatch.</summary>
    public int MiniBatchSize { get; set; } = 64;

    /// <summary>The number of passes over the collected steps.</summary>
    public int TrainingEpochs { get; set; } = 10;

    /// <summary>
    /// Limits how far a predicted value may move from the one at collection, taking the larger of the clipped and the
    /// unclipped squared error (OpenAI Baselines). Null, the default, leaves the value loss unclipped.
    /// </summary>
    public double? ValueClipRange { get; set; }

    /// <summary>
    /// Ends the passes over a rollout early once the policy has moved further than 1.5 times this KL divergence
    /// (Stable-Baselines3). Null, the default, always makes every pass.
    /// </summary>
    public double? TargetKl { get; set; }
}
