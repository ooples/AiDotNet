using AiDotNet.ActivationFunctions;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Models.Options;

namespace AiDotNet.ReinforcementLearning.Agents.DoubleDQN;

/// <summary>
/// Double Deep Q-Network (Double DQN) agent for reinforcement learning.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// Double DQN addresses the overestimation bias in standard DQN by decoupling action
/// selection from action evaluation. It uses the online network to select actions and
/// the target network to evaluate them, leading to more accurate Q-value estimates.
/// </para>
/// <para><b>For Beginners:</b>
/// Standard DQN tends to overestimate Q-values because it uses the same network to both
/// select and evaluate actions (max operator causes positive bias).
///
/// Double DQN fixes this by:
/// - Using online network to SELECT the best action
/// - Using target network to EVALUATE that action's value
///
/// Think of it like getting a second opinion: one expert picks what looks best,
/// another expert judges its actual value. This reduces overoptimistic estimates.
///
/// **Key Improvement**: More stable learning, better performance, especially when
/// there's noise or stochasticity in the environment.
/// </para>
/// <para><b>Reference:</b>
/// van Hasselt et al., "Deep Reinforcement Learning with Double Q-learning", 2015.
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Create a Double DQN agent that reduces Q-value overestimation
/// var options = new DoubleDQNOptions&lt;double&gt; { StateSize = 4, ActionSize = 2, LearningRate = 0.001 };
/// var agent = new DoubleDQNAgent&lt;double&gt;(options);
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
[ResearchPaper("Deep Reinforcement Learning with Double Q-learning",
    "https://arxiv.org/abs/1509.06461",
    Year = 2016,
    Authors = "van Hasselt, H., Guez, A., & Silver, D.")]
public partial class DoubleDQNAgent<T> : DeepQAgentBase<T>
{
    /// <summary>Initializes an agent for four state values and two actions.</summary>
    public DoubleDQNAgent() : this(new DoubleDQNOptions<T>())
    {
    }

    /// <summary>Initializes an agent.</summary>
    /// <param name="options">The network sizes and training settings; the defaults are the paper's.</param>
    public DoubleDQNAgent(DoubleDQNOptions<T> options)
        : base(options, agent => ((DoubleDQNAgent<T>)agent).CreateActionValueNetwork(options))
    {
    }

    private NeuralNetwork<T> CreateActionValueNetwork(DoubleDQNOptions<T> options)
        => CreateMlp(
            options.StateSize, options.HiddenLayers, options.ActionSize, new IdentityActivation<T>(), CreateOptimizer(options));

    /// <inheritdoc/>
    private protected override bool UsesDoubleQ => true;
}
