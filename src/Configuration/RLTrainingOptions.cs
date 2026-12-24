using AiDotNet.Interfaces;
using AiDotNet.LinearAlgebra;
using AiDotNet.ReinforcementLearning.Policies.Exploration;
using AiDotNet.ReinforcementLearning.ReplayBuffers;

namespace AiDotNet.Configuration;

/// <summary>
/// Configuration options for reinforcement learning training loops via AiModelBuilder.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// This class provides comprehensive configuration for RL training loops, following industry-standard
/// patterns from libraries like Stable-Baselines3, RLlib, and CleanRL.
/// </para>
/// <para>
/// <b>Note:</b> This class is for configuring the training loop (episodes, steps, callbacks).
/// For agent-specific options (learning rate, discount factor), see each agent's options class.
/// </para>
/// <para><b>For Beginners:</b> Reinforcement learning trains an agent through trial and error
/// in an environment. This options class lets you customize every aspect of that training process:
/// - How many episodes to run
/// - How to explore vs exploit
/// - How to store and sample experiences
/// - When to receive progress updates
///
/// **Quick Start Example:**
/// <code>
/// var options = new RLTrainingOptions&lt;double&gt;
/// {
///     Environment = new CartPoleEnvironment&lt;double&gt;(),
///     Episodes = 1000,
///     MaxStepsPerEpisode = 500
/// };
///
/// var result = await new AiModelBuilder&lt;double, Vector&lt;double&gt;, Vector&lt;double&gt;&gt;()
///     .ConfigureReinforcementLearning(options)
///     .ConfigureModel(new DQNAgent&lt;double&gt;(agentOptions))
///     .BuildAsync();
/// </code>
/// </para>
/// </remarks>
public class RLTrainingOptions<T>
{
    /// <summary>
    /// Gets or sets the environment for the agent to interact with.
    /// </summary>
    /// <remarks>
    /// <b>For Beginners:</b> The environment is the "world" where your agent learns.
    /// It could be a game, simulation, or any system with states, actions, and rewards.
    /// </remarks>
    public IEnvironment<T>? Environment { get; set; }

    /// <summary>
    /// Creates an environment for each worker of an agent that trains with several at once (A3C). It gets the worker's
    /// number and must return a new environment every time. <see cref="Environment"/> is then used for evaluation only,
    /// and with a <see cref="Seed"/> worker i's environment is seeded with it plus i + 1.
    /// </summary>
    public Func<int, IEnvironment<T>>? EnvironmentFactory { get; set; }

    /// <summary>
    /// Gets or sets the number of episodes to train for.
    /// </summary>
    /// <remarks>
    /// <b>For Beginners:</b> An episode is one complete run through the environment
    /// from start to finish (or until max steps). More episodes generally means better learning.
    /// Default: 1000 episodes.
    /// </remarks>
    public int Episodes { get; set; } = 1000;

    /// <summary>
    /// Gets or sets the maximum steps per episode to prevent infinite loops.
    /// </summary>
    /// <remarks>
    /// <b>For Beginners:</b> Some environments might never end naturally.
    /// This limit ensures episodes don't run forever.
    /// Default: 500 steps per episode.
    /// </remarks>
    public int MaxStepsPerEpisode { get; set; } = 500;

    /// <summary>
    /// Environment steps before the first weight update. Null, the default, keeps the value in the agent's own options; an agent that
    /// has no such setting rejects any other value.
    /// </summary>
    public int? WarmupSteps { get; set; }

    /// <summary>
    /// Environment steps between updates. Null, the default, keeps the value in the agent's own options; an agent that
    /// has no such setting rejects any other value.
    /// </summary>
    public int? TrainFrequency { get; set; }

    /// <summary>
    /// Weight updates made each time an update is due. Null, the default, keeps the value in the agent's own options; an agent that
    /// has no such setting rejects any other value.
    /// </summary>
    public int? GradientSteps { get; set; }

    /// <summary>
    /// Transitions per update. Null, the default, keeps the value in the agent's own options; an agent that
    /// has no such setting rejects any other value.
    /// </summary>
    public int? BatchSize { get; set; }

    /// <summary>
    /// Gets or sets the optional exploration strategy to use during training.
    /// </summary>
    /// <remarks>
    /// <b>For Beginners:</b> Exploration strategies help the agent try new things instead
    /// of always doing what it thinks is best. Common strategies:
    /// - EpsilonGreedy: Random action with probability epsilon
    /// - Boltzmann: Softmax over Q-values
    /// - GaussianNoise: Add noise to continuous actions
    /// If null, the agent's default exploration is used.
    /// </remarks>
    public IExplorationStrategy<T>? ExplorationStrategy { get; set; }

    /// <summary>
    /// Gets or sets an optional intrinsic-reward (curiosity) module. When set, its novelty bonus is added
    /// to the environment reward each step, driving exploration toward unfamiliar states on sparse-reward
    /// tasks. Null (default) means no intrinsic reward.
    /// </summary>
    public ReinforcementLearning.IntrinsicMotivation.IIntrinsicRewardModule<T>? IntrinsicRewardModule { get; set; }

    /// <summary>
    /// Gets or sets the weight applied to the intrinsic reward before it is added to the extrinsic reward.
    /// Defaults to 0.5. Ignored when <see cref="IntrinsicRewardModule"/> is null.
    /// </summary>
    public double IntrinsicRewardWeight { get; set; } = 0.5;

    /// <summary>
    /// Gets or sets a state potential <c>Phi</c> for potential-based reward shaping. When set, the agent learns from
    /// <c>r + gamma * Phi(s') - Phi(s)</c>, with <c>Phi = 0</c> at a terminal state (Ng, Harada and Russell 1999), which
    /// leaves the optimal policy unchanged while giving a dense learning signal. Null (default) means no shaping.
    /// </summary>
    /// <remarks>
    /// <para>Set this or <see cref="RewardShapingTeacher"/>, not both. The reported episode rewards stay the
    /// environment's own; only the agent's stored experience is shaped.</para>
    /// <para><b>For Beginners:</b> A potential is a "how promising is this state" score. Rewarding the agent for
    /// moving to higher-scoring states speeds learning without changing what the best behavior is.</para>
    /// </remarks>
    public IStatePotential<T>? RewardShapingPotential { get; set; }

    /// <summary>
    /// Gets or sets a one-output teacher whose value estimate is the shaping potential <c>Phi(s)</c>, for example a
    /// privileged value teacher trained on information the agent cannot see. Null (default) means no teacher shaping.
    /// </summary>
    /// <remarks>Set this or <see cref="RewardShapingPotential"/>, not both.</remarks>
    public ITeacherModel<Tensor<T>, Tensor<T>>? RewardShapingTeacher { get; set; }

    /// <summary>
    /// Gets or sets the discount <c>gamma</c> of the shaping term; it should equal the agent's own discount factor for
    /// the shaping to leave the optimal policy unchanged. Defaults to 0.99. Ignored without a potential or teacher.
    /// </summary>
    public double RewardShapingDiscount { get; set; } = 0.99;

    /// <summary>
    /// Gets or sets the optional replay buffer for experience storage.
    /// </summary>
    /// <remarks>
    /// <b>For Beginners:</b> A replay buffer stores past experiences for learning.
    /// If null, the agent's internal buffer is used. You can provide:
    /// - UniformReplayBuffer: All experiences equally likely
    /// - PrioritizedReplayBuffer: Important experiences sampled more often
    /// </remarks>
    public IReplayBuffer<T, Vector<T>, Vector<T>>? ReplayBuffer { get; set; }

    /// <summary>
    /// Gets or sets the random seed for reproducibility.
    /// </summary>
    /// <remarks>
    /// <b>For Beginners:</b> Setting a seed makes training reproducible -
    /// you'll get the same results if you run training again with the same seed.
    /// If null, results will vary between runs.
    /// </remarks>
    public int? Seed { get; set; }

    /// <summary>
    /// Gets or sets whether to normalize observations.
    /// </summary>
    /// <remarks>
    /// <b>For Beginners:</b> Normalizing observations (scaling them to similar ranges)
    /// often helps neural networks learn faster and more stably.
    /// Default: false. An agent that was trained with scaled observations or rewards goes on with that scaling and its
    /// statistics when it is trained again with these options unset, also after saving and loading.
    /// </remarks>
    public bool NormalizeObservations { get; set; }

    /// <summary>
    /// Gets or sets whether to normalize rewards.
    /// </summary>
    /// <remarks>
    /// <b>For Beginners:</b> Normalizing rewards can help when reward scales vary
    /// widely during training. Default: false.
    /// </remarks>
    public bool NormalizeRewards { get; set; }

    /// <summary>
    /// Gets or sets the size each observed value is divided by before the agent sees it. Null, the default, leaves the
    /// observations as they are.
    /// </summary>
    /// <remarks>
    /// <para>Give one positive number per observed value, usually the largest size it takes in normal play. Results beyond
    /// ten times a limit are cut off there. The scaling belongs to the trained model, so <c>Predict</c> takes raw
    /// observations. It can't be combined with <see cref="NormalizeObservations"/>, which measures the scale instead.</para>
    /// <para><b>For Beginners:</b> A network learns slowly when one input is measured in hundredths and another in units.
    /// For CartPole, <c>[2.4, 3.0, 0.2094, 3.0]</c> (metres, metres per second, radians, radians per second) brings all
    /// four to about the same size.</para>
    /// </remarks>
    public double[]? ObservationLimits { get; set; }

    /// <summary>
    /// Gets or sets the factor the agent's rewards are multiplied by. Default: 1.
    /// </summary>
    /// <remarks>
    /// <para>It is applied before <see cref="RewardClipping"/>. Reported rewards stay the environment's own. It can't be combined
    /// with <see cref="NormalizeRewards"/>, which would undo it.</para>
    /// <para><b>For Beginners:</b> Rewards that add up to hundreds make a value network slow to train. A factor such as 0.1
    /// keeps the numbers small without changing which behavior is best.</para>
    /// </remarks>
    public double RewardScale { get; set; } = 1.0;

    /// <summary>
    /// Gets or sets whether training returns the agent as it was at its best evaluation instead of as it was at the end.
    /// Default: false.
    /// </summary>
    /// <remarks>
    /// <para>Needs <see cref="EvaluationConfig"/>; the last episode is then always evaluated. The best agent is kept in memory
    /// with everything it saves, including its replay buffer unless the agent's options leave that out.</para>
    /// <para><b>For Beginners:</b> Deep Q-learning can get worse again late in training. This keeps the best version.</para>
    /// </remarks>
    public bool KeepBestPolicy { get; set; }

    /// <summary>Throws when a scaling is unusable or two options contradict each other.</summary>
    internal void Validate()
    {
        if (ObservationLimits is { } limits && limits.Any(limit => !(limit > 0.0) || double.IsInfinity(limit)))
            throw new ArgumentException("Every value of ObservationLimits must be positive and finite.", nameof(ObservationLimits));
        if (ObservationLimits is not null && NormalizeObservations)
            throw new ArgumentException("ObservationLimits fixes the scale that NormalizeObservations measures. Set one of them.", nameof(ObservationLimits));
        if (!(RewardScale > 0.0) || double.IsInfinity(RewardScale))
            throw new ArgumentOutOfRangeException(nameof(RewardScale), RewardScale, "RewardScale must be positive and finite.");
        if (NormalizeRewards && RewardScale != 1.0)
            throw new ArgumentException("NormalizeRewards undoes RewardScale. Set one of them.", nameof(RewardScale));
        if (KeepBestPolicy && EvaluationConfig is null)
            throw new ArgumentException("KeepBestPolicy needs an EvaluationConfig to judge the policy with.", nameof(KeepBestPolicy));
    }

    /// <summary>
    /// Gets or sets the callback invoked after each episode completes.
    /// </summary>
    /// <remarks>
    /// <b>For Beginners:</b> This callback lets you monitor training progress.
    /// It receives detailed metrics about the completed episode.
    ///
    /// Example:
    /// <code>
    /// options.OnEpisodeComplete = (metrics) =>
    /// {
    ///     Console.WriteLine($"Episode {metrics.Episode}: Reward = {metrics.TotalReward}");
    /// };
    /// </code>
    /// </remarks>
    public Action<RLEpisodeMetrics<T>>? OnEpisodeComplete { get; set; }

    /// <summary>
    /// Gets or sets the callback invoked after each training step.
    /// </summary>
    /// <remarks>
    /// <b>For Beginners:</b> This callback fires more frequently (every step or training update).
    /// Useful for detailed logging or progress bars.
    /// </remarks>
    public Action<RLStepMetrics<T>>? OnStepComplete { get; set; }

    /// <summary>
    /// Gets or sets the callback invoked when training starts.
    /// </summary>
    public Action? OnTrainingStart { get; set; }

    /// <summary>
    /// Gets or sets the callback invoked when training ends.
    /// </summary>
    /// <remarks>
    /// Receives the final training summary with aggregated metrics.
    /// </remarks>
    public Action<RLTrainingSummary<T>>? OnTrainingComplete { get; set; }

    /// <summary>
    /// Gets or sets how often to log progress (every N episodes).
    /// </summary>
    /// <remarks>
    /// <b>For Beginners:</b> Set to 0 to disable automatic console logging.
    /// Set to 10 to log every 10 episodes, etc.
    /// Default: 10 (log every 10 episodes).
    /// </remarks>
    public int LogFrequency { get; set; } = 10;

    /// <summary>
    /// Gets or sets the checkpoint configuration for saving models during training.
    /// </summary>
    /// <remarks>
    /// <b>For Beginners:</b> Checkpointing saves your model periodically during training.
    /// This protects against crashes and lets you resume training later.
    /// </remarks>
    public RLCheckpointConfig? CheckpointConfig { get; set; }

    /// <summary>
    /// Gets or sets the early stopping configuration.
    /// </summary>
    /// <remarks>
    /// <b>For Beginners:</b> Early stopping automatically stops training when
    /// the agent stops improving, preventing overfitting and saving time.
    /// </remarks>
    public RLEarlyStoppingConfig<T>? EarlyStoppingConfig { get; set; }

    /// <summary>
    /// Gets or sets the target network configuration for DQN-family algorithms.
    /// </summary>
    /// <remarks>
    /// <b>For Beginners:</b> Target networks help stabilize learning in DQN-based algorithms
    /// by providing stable Q-value targets. This prevents the "moving target" problem.
    /// </remarks>
    public TargetNetworkConfig<T>? TargetNetworkConfig { get; set; }

    /// <summary>
    /// Gets or sets the exploration schedule configuration.
    /// </summary>
    /// <remarks>
    /// <b>For Beginners:</b> This controls how exploration (trying random actions) decreases
    /// over time as the agent learns. Common schedule: start at 1.0 (fully random),
    /// decay to 0.01 (mostly learned policy).
    /// </remarks>
    public ExplorationScheduleConfig<T>? ExplorationSchedule { get; set; }

    /// <summary>
    /// Gets or sets the reward clipping bounds.
    /// </summary>
    /// <remarks>
    /// <b>For Beginners:</b> Clipping rewards to a range (e.g., -1 to 1) can stabilize training
    /// when raw rewards have very different scales. Used famously in Atari DQN paper.
    /// If null, rewards are not clipped.
    /// </remarks>
    public RewardClippingConfig<T>? RewardClipping { get; set; }

    /// <summary>
    /// Gets or sets the evaluation configuration for assessing agent performance during training.
    /// </summary>
    /// <remarks>
    /// <b>For Beginners:</b> Evaluation runs the agent without exploration to measure
    /// true performance. This gives you an unbiased estimate of how well the agent learned.
    /// </remarks>
    public RLEvaluationConfig? EvaluationConfig { get; set; }

    /// <summary>
    /// Gets or sets whether to use prioritized experience replay.
    /// </summary>
    /// <remarks>
    /// <b>For Beginners:</b> Prioritized replay samples important experiences more often.
    /// "Important" usually means experiences with high TD-error (surprising outcomes).
    /// Enabling this on an existing agent preserves transitions in built-in replay buffers.
    /// A nonempty custom buffer cannot be converted because its entries are private.
    /// This can speed up learning but adds computational overhead.
    /// Default: false (uniform sampling).
    /// </remarks>
    public bool UsePrioritizedReplay { get; set; }

    /// <summary>
    /// Gets or sets the prioritized replay configuration.
    /// </summary>
    /// <remarks>
    /// Only used if UsePrioritizedReplay is true.
    /// </remarks>
    public PrioritizedReplayConfig<T>? PrioritizedReplayConfig { get; set; }

    /// <summary>
    /// Creates default options with sensible values for most use cases.
    /// </summary>
    /// <param name="environment">The environment to train in.</param>
    /// <returns>Options with recommended defaults.</returns>
    public static RLTrainingOptions<T> Default(IEnvironment<T> environment)
    {
        return new RLTrainingOptions<T>
        {
            Environment = environment,
            Episodes = 1000,
            MaxStepsPerEpisode = 500,
            LogFrequency = 10
        };
    }
}
