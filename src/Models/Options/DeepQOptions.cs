using AiDotNet.Configuration;
using AiDotNet.LossFunctions;

namespace AiDotNet.Models.Options;

/// <summary>Configures exploration, optimization and target updates for deep Q-learning agents.</summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para><b>For Beginners:</b> The Q-network predicts the return for each available action. The default schedule fits
/// long Atari runs. For shorter tasks, reduce the warm-up, exploration decay and target update intervals
/// together.</para>
/// <para><b>Architecture:</b> DQN and Double DQN each use two 128-unit hidden layers by default. Dueling DQN and
/// Rainbow share one 128-unit layer, then use a 128-unit layer in each stream. These widths are configurable on the
/// derived options.</para>
/// <para><b>Reference:</b> Mnih et al. (2015), Human-level control through deep reinforcement learning, Extended Data
/// Table 1. The schedule counts environment steps.</para>
/// </remarks>
public abstract class DeepQOptions<T> : OffPolicyAgentOptions<T>
{
    /// <summary>Initializes the options with the paper's values.</summary>
    protected DeepQOptions()
    {
        LearningRate = MathHelper.GetNumericOperations<T>().FromDouble(0.00025);
        WarmupSteps = 50_000;
        TrainFrequency = 4;
    }

    /// <summary>Copies every option from <paramref name="other"/>.</summary>
    protected DeepQOptions(DeepQOptions<T> other) : base(other)
    {
        LearningRate = other.LearningRate;
        LossFunction = other.LossFunction;
        SumLossOverBatch = other.SumLossOverBatch;
        OptimizerFactory = other.OptimizerFactory;
        MaxGradientNorm = other.MaxGradientNorm;
        TargetUpdateFrequency = other.TargetUpdateFrequency;
        EpsilonStart = other.EpsilonStart;
        EpsilonEnd = other.EpsilonEnd;
        EpsilonDecayType = other.EpsilonDecayType;
        EpsilonDecaySteps = other.EpsilonDecaySteps;
        EpsilonDecay = other.EpsilonDecay;
    }

    /// <summary>The learning rate of the default optimizer.</summary>
    /// <value>Defaults to 0.00025.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> A smaller step size makes each update to the predicted action values more
    /// gradual.</para>
    /// </remarks>
    public T LearningRate { get; set; }

    /// <summary>
    /// The loss between the predicted and the target value of the taken action. The default is the Huber loss with
    /// delta 1: the paper clips the error to [-1, 1], which gives the same gradient.
    /// </summary>
    /// <value>Defaults to Huber loss with a threshold of 1.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Small errors receive a squared penalty. The penalty grows linearly for large errors
    /// so that a single surprise has less influence.</para>
    /// </remarks>
    public ILossFunction<T> LossFunction { get; set; } = new HuberLoss<T>();

    /// <summary>
    /// Whether the loss is summed over the batch, as in the authors' code, instead of averaged. The scale matters to
    /// the default RMSProp, whose stabilizing constant 0.01 is not small against an averaged gradient.
    /// </summary>
    /// <value>Defaults to <see langword="true"/>.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Summing makes a larger batch produce a larger combined gradient. Disable this to
    /// average the errors instead.</para>
    /// </remarks>
    public bool SumLossOverBatch { get; set; } = true;

    /// <summary>
    /// Creates the optimizer of a Q-network, or null for the agent's paper default. It is called once per network,
    /// because an optimizer keeps running averages of the weights it trains.
    /// </summary>
    /// <value>Defaults to <see langword="null"/>.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Leave this unset to use the agent's optimizer. A custom factory should create a
    /// fresh optimizer for each network so their training histories stay separate.</para>
    /// </remarks>
    public Func<IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>>? OptimizerFactory { get; set; }

    /// <summary>The gradient norm limit for the default optimizer.</summary>
    /// <value>Defaults to 0, which disables clipping.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> A positive limit scales down unusually large gradients before the optimizer changes
    /// the weights.</para>
    /// </remarks>
    public double MaxGradientNorm { get; set; }

    /// <summary>The number of environment steps between updates of the target network.</summary>
    /// <value>Defaults to 10,000 environment steps.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> The target network supplies a stable estimate of future reward. A shorter interval
    /// refreshes that estimate more often.</para>
    /// </remarks>
    public int TargetUpdateFrequency { get; set; } = 10_000;

    /// <summary>The probability of a random action until the warm-up ends.</summary>
    /// <value>Defaults to 1.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> With epsilon-greedy exploration, a value of one makes every initial action
    /// random.</para>
    /// </remarks>
    public double EpsilonStart { get; set; } = 1.0;

    /// <summary>The lowest probability of a random action during training.</summary>
    /// <value>Defaults to 0.1.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> At this probability the agent still chooses a random action about once every ten
    /// steps after the schedule ends.</para>
    /// </remarks>
    public double EpsilonEnd { get; set; } = 0.1;

    /// <summary>The curve along which epsilon falls over <see cref="EpsilonDecaySteps"/>.</summary>
    /// <value>Defaults to <c>ExplorationDecayType.Linear</c>.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Linear decay lowers the random-action probability by the same amount at each step
    /// after warm-up.</para>
    /// </remarks>
    public ExplorationDecayType EpsilonDecayType { get; set; } = ExplorationDecayType.Linear;

    /// <summary>
    /// The number of environment steps after the warm-up in which epsilon falls to <see cref="EpsilonEnd"/>. Unused when
    /// <see cref="EpsilonDecay"/> is set.
    /// </summary>
    /// <value>Defaults to 1,000,000 environment steps.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> A shorter schedule makes the agent rely on learned action values sooner. A fixed
    /// decay factor overrides this setting.</para>
    /// </remarks>
    public int EpsilonDecaySteps { get; set; } = 1_000_000;

    /// <summary>
    /// A factor epsilon is multiplied by after every step past the warm-up, down to <see cref="EpsilonEnd"/>. Null, the
    /// default, uses the schedule of <see cref="EpsilonDecayType"/> and <see cref="EpsilonDecaySteps"/>.
    /// </summary>
    /// <value>Defaults to <see langword="null"/>.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Leave this unset to use the scheduled curve. Setting it to 0.99 retains 99% of the
    /// current exploration probability per step until it reaches the minimum.</para>
    /// </remarks>
    public double? EpsilonDecay { get; set; }
}
