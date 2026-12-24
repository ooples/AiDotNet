using AiDotNet.Configuration;
using AiDotNet.LossFunctions;

namespace AiDotNet.Models.Options;

/// <summary>
/// The options the deep Q-learning agents share. The defaults are those of the DQN paper (Mnih et al. 2015, Extended
/// Data Table 1) and its authors' code, counted in agent steps.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para><b>For Beginners:</b> These values were chosen for Atari games with tens of millions of steps. For a small task
/// such as CartPole, lower <see cref="OffPolicyAgentOptions{T}.WarmupSteps"/>, <see cref="EpsilonDecaySteps"/> and
/// <see cref="TargetUpdateFrequency"/> to a few hundred or thousand.</para>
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
    public T LearningRate { get; set; }

    /// <summary>
    /// The loss between the predicted and the target value of the taken action. The default is the Huber loss with
    /// delta 1: the paper clips the error to [-1, 1], which gives the same gradient.
    /// </summary>
    public ILossFunction<T> LossFunction { get; set; } = new HuberLoss<T>();

    /// <summary>
    /// Whether the loss is summed over the batch, as in the authors' code, instead of averaged. The scale matters to
    /// the default RMSProp, whose stabilizing constant 0.01 is not small against an averaged gradient.
    /// </summary>
    public bool SumLossOverBatch { get; set; } = true;

    /// <summary>
    /// Creates the optimizer of a Q-network, or null for the agent's paper default. It is called once per network,
    /// because an optimizer keeps running averages of the weights it trains.
    /// </summary>
    public Func<IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>>? OptimizerFactory { get; set; }

    /// <summary>The largest gradient norm of the default optimizer; a longer gradient is scaled down to it. 0 is no limit.</summary>
    public double MaxGradientNorm { get; set; }

    /// <summary>The number of environment steps between updates of the target network.</summary>
    public int TargetUpdateFrequency { get; set; } = 10_000;

    /// <summary>The probability of a random action until the warm-up ends.</summary>
    public double EpsilonStart { get; set; } = 1.0;

    /// <summary>The lowest probability of a random action during training.</summary>
    public double EpsilonEnd { get; set; } = 0.1;

    /// <summary>The curve along which epsilon falls over <see cref="EpsilonDecaySteps"/>.</summary>
    public ExplorationDecayType EpsilonDecayType { get; set; } = ExplorationDecayType.Linear;

    /// <summary>
    /// The number of environment steps after the warm-up in which epsilon falls to <see cref="EpsilonEnd"/>. Unused when
    /// <see cref="EpsilonDecay"/> is set.
    /// </summary>
    public int EpsilonDecaySteps { get; set; } = 1_000_000;

    /// <summary>
    /// A factor epsilon is multiplied by after every step past the warm-up, down to <see cref="EpsilonEnd"/>. Null, the
    /// default, uses the schedule of <see cref="EpsilonDecayType"/> and <see cref="EpsilonDecaySteps"/>.
    /// </summary>
    public double? EpsilonDecay { get; set; }
}
