using AiDotNet.Attributes;
using AiDotNet.LossFunctions;

namespace AiDotNet.Models.Options;

/// <summary>Configures Twin Delayed Deep Deterministic Policy Gradient (TD3) for continuous actions.</summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para><b>For Beginners:</b> An actor chooses the action. Two critics estimate its return. TD3 uses the smaller
/// target estimate and updates the actor less often than the critics.</para>
/// <para><b>Architecture:</b> The actor and both critics each use two 256-unit hidden layers. For the paper setup, set
/// both width lists to [400, 300] and use 10,000 random steps for HalfCheetah and Ant or 1,000 for the other
/// tasks.</para>
/// <para><b>Reference:</b> Fujimoto et al. (2018), <see
/// href="https://proceedings.mlr.press/v80/fujimoto18a.html">Addressing Function Approximation Error in Actor-Critic
/// Methods</see>, section 6.1.</para>
/// </remarks>
[PaperDefault(nameof(ActorLearningRate), 0.001, Source = "Fujimoto et al. 2018, Sec. 6.1")]
[PaperDefault(nameof(CriticLearningRate), 0.001, Source = "Fujimoto et al. 2018, Sec. 6.1")]
[PaperDefault(nameof(BatchSize), 100, Source = "Fujimoto et al. 2018, Sec. 6.1")]
[PaperDefault(nameof(PolicyUpdateFrequency), 2, Source = "Fujimoto et al. 2018, Sec. 6.1")]
[PaperDefault(nameof(ExplorationNoise), 0.1, Source = "Fujimoto et al. 2018, Sec. 6.1")]
[PaperDefault(nameof(TargetPolicyNoise), 0.2, Source = "Fujimoto et al. 2018, Sec. 6.1")]
[PaperDefault(nameof(TargetNoiseClip), 0.5, Source = "Fujimoto et al. 2018, Sec. 6.1")]
[PaperDefault(nameof(TargetUpdateTau), 0.005, Source = "Fujimoto et al. 2018, Sec. 6.1")]
public class TD3Options<T> : OffPolicyAgentOptions<T>
{
    /// <summary>Initializes TD3 with actor and critic learning rates of 0.001, batches of 100 transitions
    /// and 25,000 random warm-up steps.</summary>
    /// <remarks>To use the authors' later settings, set both learning rates to 0.0003 and the batch size to 256.</remarks>
    public TD3Options()
    {
        var numOps = MathHelper.GetNumericOperations<T>();
        ActorLearningRate = numOps.FromDouble(0.001);
        CriticLearningRate = numOps.FromDouble(0.001);
        TargetUpdateTau = numOps.FromDouble(0.005);
        BatchSize = 100;
        WarmupSteps = 25_000;
        RandomWarmupActions = true;
    }

    /// <summary>Copies every option from <paramref name="other"/>.</summary>
    public TD3Options(TD3Options<T> other) : base(other)
    {
        ActorLearningRate = other.ActorLearningRate;
        CriticLearningRate = other.CriticLearningRate;
        CriticLossFunction = other.CriticLossFunction;
        PolicyUpdateFrequency = other.PolicyUpdateFrequency;
        ExplorationNoise = other.ExplorationNoise;
        TargetPolicyNoise = other.TargetPolicyNoise;
        TargetNoiseClip = other.TargetNoiseClip;
        ActorHiddenLayers = new List<int>(other.ActorHiddenLayers);
        CriticHiddenLayers = new List<int>(other.CriticHiddenLayers);
    }

    /// <summary>The learning rate of the actor.</summary>
    /// <value>Defaults to 0.001.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> This controls how far each policy update can move the actions the actor
    /// chooses.</para>
    /// </remarks>
    public T ActorLearningRate { get; set; }

    /// <summary>The learning rate of both critics.</summary>
    /// <value>Defaults to 0.001.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Both critics use this step size to correct their estimates of future reward.</para>
    /// </remarks>
    public T CriticLearningRate { get; set; }

    /// <summary>The loss between a critic's value and its target.</summary>
    /// <value>Defaults to mean squared error.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> This measures each critic's prediction error. Squaring the error gives larger
    /// misses more weight.</para>
    /// </remarks>
    public ILossFunction<T> CriticLossFunction { get; set; } = new MeanSquaredErrorLoss<T>();

    /// <summary>Critic updates per update of the actor and the target networks.</summary>
    /// <value>Defaults to 2 critic updates.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> With the default delay, the critics learn twice before the actor and target
    /// networks change once.</para>
    /// </remarks>
    public int PolicyUpdateFrequency { get; set; } = 2;

    /// <summary>The standard deviation of the noise added to actions during training.</summary>
    /// <value>Defaults to 0.1.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> This changes the actions sent to the environment during training. A larger value
    /// explores a wider range of actions.</para>
    /// </remarks>
    public double ExplorationNoise { get; set; } = 0.1;

    /// <summary>The standard deviation of the noise added to the target actor's actions.</summary>
    /// <value>Defaults to 0.2.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> The critics learn from a slightly perturbed next action. This noise affects only
    /// the training target.</para>
    /// </remarks>
    public double TargetPolicyNoise { get; set; } = 0.2;

    /// <summary>The largest size of the noise on the target actor's actions.</summary>
    /// <value>Defaults to 0.5.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Each component of the target noise stays between minus and plus this limit. This
    /// bounds how far target smoothing can move the next action.</para>
    /// </remarks>
    public double TargetNoiseClip { get; set; } = 0.5;

    /// <summary>The widths of the actor's ReLU hidden layers.</summary>
    /// <value>Defaults to <c>[256, 256]</c>.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Each entry gives the width of one layer that maps the observation to a continuous
    /// action.</para>
    /// </remarks>
    public List<int> ActorHiddenLayers { get; set; } = new List<int> { 256, 256 };

    /// <summary>The widths of each critic's ReLU hidden layers.</summary>
    /// <value>Defaults to <c>[256, 256]</c>.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Both critics use these widths to score state and action pairs. Each learns its own
    /// weights.</para>
    /// </remarks>
    public List<int> CriticHiddenLayers { get; set; } = new List<int> { 256, 256 };
}
