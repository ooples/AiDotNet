using AiDotNet.ActivationFunctions;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Models.Options;
using AiDotNet.Initialization;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;

namespace AiDotNet.ReinforcementLearning.Agents.DuelingDQN;

/// <summary>
/// Dueling Deep Q-Network agent for reinforcement learning.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// Dueling DQN separates the estimation of state value V(s) and action advantages A(s,a),
/// allowing the network to learn which states are valuable without having to learn the
/// effect of each action for each state. This architecture is particularly effective when
/// many actions do not affect the state in a relevant way.
/// </para>
/// <para><b>For Beginners:</b>
/// Dueling DQN splits Q-values into two parts:
/// - **Value V(s)**: How good is this state overall?
/// - **Advantage A(s,a)**: How much better is action 'a' compared to average?
/// - **Q(s,a) = V(s) + (A(s,a) - mean(A(s,:)))**
///
/// This is powerful because:
/// - The agent learns state values even when actions don't matter much
/// - Faster learning in scenarios where action choice rarely matters
/// - Better generalization across similar states
///
/// Example: In a car driving game, being on the road is valuable regardless of whether
/// you accelerate slightly or not. Dueling DQN learns "being on road = good" separately
/// from "how much to accelerate".
/// </para>
/// <para><b>Reference:</b>
/// Wang et al., "Dueling Network Architectures for Deep RL", 2016.
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Create a Dueling DQN agent that separates state value from action advantages
/// var options = new DuelingDQNOptions&lt;double&gt; { StateSize = 4, ActionSize = 2, LearningRate = 0.001 };
/// var agent = new DuelingDQNAgent&lt;double&gt;(options);
///
/// // Select an action for the current state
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
[ResearchPaper("Dueling Network Architectures for Deep Reinforcement Learning",
    "https://arxiv.org/abs/1511.06581",
    Year = 2016,
    Authors = "Wang, Z., Schaul, T., Hessel, M., van Hasselt, H., Lanctot, M., & de Freitas, N.")]
public partial class DuelingDQNAgent<T> : DeepQAgentBase<T>
{
    /// <summary>Initializes an agent for four state values and two actions.</summary>
    public DuelingDQNAgent() : this(new DuelingDQNOptions<T>())
    {
    }

    /// <summary>Initializes an agent.</summary>
    /// <param name="options">The network sizes and training settings; the defaults are the paper's.</param>
    public DuelingDQNAgent(DuelingDQNOptions<T> options)
        : base(options, agent => ((DuelingDQNAgent<T>)agent).CreateDuelingNetwork(options))
    {
    }

    /// <inheritdoc/>
    private protected override bool UsesDoubleQ => true;

    private NeuralNetwork<T> CreateDuelingNetwork(DuelingDQNOptions<T> options)
    {
        var layers = options.SharedLayers
            .Select(width => (ILayer<T>)new DenseLayer<T>(
                width, (IActivationFunction<T>)new ReLUActivation<T>(), new TorchDefaultInitializationStrategy<T>(Random)))
            .ToList();
        int features = options.SharedLayers.Count > 0 ? options.SharedLayers[options.SharedLayers.Count - 1] : options.StateSize;
        layers.Add(new DuelingCombinationLayer<T>(
            features, options.ActionSize, 1, options.ValueStreamLayers.ToArray(), options.AdvantageStreamLayers.ToArray(),
            NextNetworkInitializationSeed(), sharedGradientScale: options.SharedGradientScale));
        return CreateNetwork(options.StateSize, options.ActionSize, layers, CreateOptimizer(options));
    }
}
