using AiDotNet.LossFunctions;

namespace AiDotNet.Models.Options;

/// <summary>
/// Configuration options for Proximal Policy Optimization (PPO) agents.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// PPO is a state-of-the-art policy gradient algorithm that achieves a balance between
/// sample efficiency, simplicity, and reliability. It uses a clipped surrogate objective
/// to prevent destructively large policy updates.
/// </para>
/// <para><b>For Beginners:</b>
/// PPO learns a policy (strategy for choosing actions) by making careful, controlled updates.
/// It's like learning to drive - you make small adjustments to your steering rather than
/// jerking the wheel wildly. This makes learning stable and efficient.
///
/// Key features:
/// - **Actor-Critic**: Learns both a policy (actor) and value function (critic)
/// - **Clipped Updates**: Prevents too-large changes that could break learning
/// - **GAE**: Generalized Advantage Estimation for better gradient estimates
/// - **Multi-Epoch**: Reuses collected experience multiple times
///
/// Famous for: OpenAI's ChatGPT uses PPO for RLHF (Reinforcement Learning from Human Feedback)
/// </para>
/// </remarks>
public class PPOOptions<T> : ModelOptions
{
    /// <summary>
    /// Size of the state observation space.
    /// </summary>
    public int StateSize { get; set; }

    /// <summary>
    /// Number of possible actions (discrete) or action dimensions (continuous).
    /// </summary>
    public int ActionSize { get; set; }

    /// <summary>
    /// Whether the action space is continuous (true) or discrete (false).
    /// </summary>
    [AiDotNet.Attributes.PaperDefault(false, Source = "Schulman et al. 2017 (arXiv:1707.06347), Table 3: discrete action space by default")]
    public bool IsContinuous { get; set; } = false;

    /// <summary>
    /// Learning rate for the policy network.
    /// </summary>
    [AiDotNet.Attributes.PaperDefault(0.0003, Source = "Schulman et al. 2017 (arXiv:1707.06347), Table 3: Adam step size 3e-4")]
    public T PolicyLearningRate { get; set; }

    /// <summary>
    /// Learning rate for the value network.
    /// </summary>
    [AiDotNet.Attributes.PaperDefault(0.001, Source = "Schulman et al. 2017 (arXiv:1707.06347), Sec. 6: critic Adam learning rate 1e-3")]
    public T ValueLearningRate { get; set; }

    /// <summary>
    /// Discount factor (gamma) for future rewards.
    /// </summary>
    /// <remarks>
    /// Typical values: 0.95-0.99.
    /// </remarks>
    [AiDotNet.Attributes.PaperDefault(0.99, Source = "Schulman et al. 2017 (arXiv:1707.06347), Table 3: discount gamma = 0.99")]
    public T DiscountFactor { get; set; }

    /// <summary>
    /// GAE (Generalized Advantage Estimation) lambda parameter.
    /// </summary>
    /// <remarks>
    /// Typical values: 0.95-0.99.
    /// Controls bias-variance tradeoff in advantage estimation.
    /// Higher values = lower bias, higher variance.
    /// </remarks>
    [AiDotNet.Attributes.PaperDefault(0.95, Source = "Schulman et al. 2017 (arXiv:1707.06347), Table 3: GAE lambda = 0.95")]
    public T GaeLambda { get; set; }

    /// <summary>
    /// PPO clipping parameter (epsilon).
    /// </summary>
    /// <remarks>
    /// Typical values: 0.1-0.3.
    /// Limits how much the policy can change in one update.
    /// Smaller = more conservative updates, more stable.
    /// </remarks>
    [AiDotNet.Attributes.PaperDefault(0.2, Source = "Schulman et al. 2017 (arXiv:1707.06347), Table 3: clipping epsilon = 0.2")]
    public T ClipEpsilon { get; set; }

    /// <summary>
    /// Entropy coefficient for exploration.
    /// </summary>
    /// <remarks>
    /// Typical values: 0.01-0.1.
    /// Encourages exploration by penalizing deterministic policies.
    /// Higher = more exploration.
    /// </remarks>
    [AiDotNet.Attributes.PaperDefault(0.01, Source = "Schulman et al. 2017 (arXiv:1707.06347), Table 5: entropy coefficient c2 = 0.01")]
    public T EntropyCoefficient { get; set; }

    /// <summary>
    /// Maximum gradient norm for gradient clipping.
    /// </summary>
    /// <remarks>
    /// Typical values: 0.5-5.0.
    /// Prevents exploding gradients.
    /// </remarks>
    [AiDotNet.Attributes.PaperDefault(0.5, Source = "Stable-Baselines3 PPO default (max_grad_norm=0.5, Raffin et al. 2021)")]
    public double MaxGradNorm { get; set; } = 0.5;

    /// <summary>
    /// Number of steps to collect before each training update.
    /// </summary>
    /// <remarks>
    /// Typical values: 128-2048.
    /// PPO collects trajectories, then trains on them.
    /// </remarks>
    [AiDotNet.Attributes.PaperDefault(2048, Source = "Schulman et al. 2017 (arXiv:1707.06347), Table 3: horizon T = 2048")]
    public int StepsPerUpdate { get; set; } = 2048;

    /// <summary>
    /// Mini-batch size for training.
    /// </summary>
    /// <remarks>
    /// Typical values: 32-256.
    /// Should divide StepsPerUpdate evenly.
    /// </remarks>
    [AiDotNet.Attributes.PaperDefault(64, Source = "Schulman et al. 2017 (arXiv:1707.06347), Table 3: minibatch size = 64")]
    public int MiniBatchSize { get; set; } = 64;

    /// <summary>
    /// Number of epochs to train on collected data.
    /// </summary>
    /// <remarks>
    /// Typical values: 3-10.
    /// PPO reuses collected experiences multiple times.
    /// </remarks>
    [AiDotNet.Attributes.PaperDefault(10, Source = "Schulman et al. 2017 (arXiv:1707.06347), Table 3: Num. epochs = 10")]
    public int TrainingEpochs { get; set; } = 10;

    /// <summary>
    /// Loss function for value network (typically MSE).
    /// </summary>
    public ILossFunction<T> ValueLossFunction { get; set; } = new MeanSquaredErrorLoss<T>();

    /// <summary>
    /// Hidden layer sizes for policy network.
    /// </summary>
    public List<int> PolicyHiddenLayers { get; set; } = new List<int> { 64, 64 };

    /// <summary>
    /// Hidden layer sizes for value network.
    /// </summary>
    public List<int> ValueHiddenLayers { get; set; } = new List<int> { 64, 64 };

    /// <summary>Creates options with the default values.</summary>
    public PPOOptions()
    {
        var numOps = MathHelper.GetNumericOperations<T>();
        PolicyLearningRate = numOps.FromDouble(0.0003);
        ValueLearningRate = numOps.FromDouble(0.001);
        DiscountFactor = numOps.FromDouble(0.99);
        GaeLambda = numOps.FromDouble(0.95);
        ClipEpsilon = numOps.FromDouble(0.2);
        EntropyCoefficient = numOps.FromDouble(0.01);
    }
}
