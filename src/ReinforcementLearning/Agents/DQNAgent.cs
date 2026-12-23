using AiDotNet.ActivationFunctions;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Models.Options;

namespace AiDotNet.ReinforcementLearning.Agents.DQN;

/// <summary>
/// Deep Q-Network (DQN) agent for reinforcement learning.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// DQN is a landmark algorithm that combined Q-learning with deep neural networks, enabling RL
/// to scale to high-dimensional state spaces. It introduced two key innovations:
/// 1. Experience Replay: Breaks temporal correlations by training on random past experiences
/// 2. Target Network: Provides stable Q-value targets by using a slowly-updating copy
/// </para>
/// <para><b>For Beginners:</b>
/// DQN learns to play games (or solve problems) by learning how valuable each action is in each situation.
/// It uses a neural network to estimate these "Q-values" - essentially, expected future rewards.
///
/// The agent:
/// - Sees the current state (like game screen)
/// - Evaluates each possible action using its Q-network
/// - Picks the action with highest Q-value (with some random exploration)
/// - Learns from past experiences stored in memory
///
/// Famous for: Learning to play Atari games from pixels (DeepMind, 2015)
/// </para>
/// <para><b>Reference:</b>
/// Mnih, V., et al. (2015). "Human-level control through deep reinforcement learning." Nature.
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Create a Deep Q-Network agent for discrete action spaces
/// var options = new DQNOptions&lt;double&gt; { StateSize = 4, ActionSize = 2, LearningRate = 0.001 };
/// var agent = new DQNAgent&lt;double&gt;(options);
///
/// // Select an action for the current game state
/// var state = new Vector&lt;double&gt;(new double[] { 0.5, -0.3, 1.0, 0.2 });
/// var action = agent.SelectAction(state);
/// </code>
/// </example>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.ReinforcementLearningAgent)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelTask(ModelTask.Classification)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("Human-level Control through Deep Reinforcement Learning",
    "https://arxiv.org/abs/1312.5602",
    Year = 2015,
    Authors = "Mnih, V., Kavukcuoglu, K., Silver, D., Rusu, A. A., Veness, J., Bellemare, M. G., et al.")]
public partial class DQNAgent<T> : DeepQAgentBase<T>
{
    /// <summary>Initializes an agent for four state values and two actions.</summary>
    public DQNAgent() : this(new DQNOptions<T>())
    {
    }

    /// <summary>Initializes an agent.</summary>
    /// <param name="options">The network sizes and training settings; the defaults are the paper's.</param>
    public DQNAgent(DQNOptions<T> options)
        : base(options, agent => ((DQNAgent<T>)agent).CreateActionValueNetwork(options))
    {
    }

    private NeuralNetwork<T> CreateActionValueNetwork(DQNOptions<T> options)
        => CreateMlp(
            options.StateSize, options.HiddenLayers, options.ActionSize, new IdentityActivation<T>(), CreateOptimizer(options));
}
