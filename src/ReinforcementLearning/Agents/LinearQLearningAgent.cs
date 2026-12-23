using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Models.Options;

namespace AiDotNet.ReinforcementLearning.Agents.AdvancedRL;

/// <summary>
/// Linear Q-Learning agent using linear function approximation.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para><b>For Beginners:</b> Linear Q-Learning replaces the Q-table with a linear function
/// Q(s,a) = w dot phi(s,a), where phi extracts features from state-action pairs. This allows
/// handling continuous or large state spaces that would be impossible with tables. Think of it
/// like using a formula instead of a lookup table. The trade-off is that it can only represent
/// linear relationships, but it scales to much larger problems than tabular Q-learning.</para>
/// </remarks>
/// <example>
/// <code>
/// // Create a linear Q-Learning agent for continuous state spaces
/// var options = new LinearQLearningOptions&lt;double&gt; { FeatureSize = 4, ActionSize = 2, LearningRate = 0.01 };
/// var agent = new LinearQLearningAgent&lt;double&gt;(options);
///
/// // Select an action using linear function approximation
/// var state = new Vector&lt;double&gt;(new double[] { 0.5, -0.3, 1.0, 0.2 });
/// var action = agent.SelectAction(state);
/// </code>
/// </example>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.ReinforcementLearningAgent)]
[ModelTask(ModelTask.Classification)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("Reinforcement Learning: An Introduction",
    "https://incompleteideas.net/book/the-book-2nd.html",
    Year = 2018,
    Authors = "Sutton, R. S. & Barto, A. G.")]
public partial class LinearQLearningAgent<T> : LinearAgentBase<T>
{
    private readonly double _step;

    /// <summary>Creates an agent with default options.</summary>
    public LinearQLearningAgent() : this(new LinearQLearningOptions<T>())
    {
    }

    /// <summary>Creates an agent with the given options.</summary>
    /// <param name="options">The settings.</param>
    public LinearQLearningAgent(LinearQLearningOptions<T> options) : base(options)
    {
        _step = Rate(options.LearningRate, nameof(options.LearningRate));
        LearningRate = NumOps.FromDouble(_step);
    }

    // Semi-gradient Q-learning: the target is r + gamma max Q(s', .).
    private protected override void Learn(
        Vector<T> state, int action, double reward, Vector<T> nextState, bool terminated, bool truncated)
        => MoveTowards(Features(state), action, reward + (terminated ? 0.0 : Gamma * MaxValue(Features(nextState))), _step);
}
