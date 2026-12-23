using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Models.Options;

namespace AiDotNet.ReinforcementLearning.Agents.TabularQLearning;

/// <summary>
/// Tabular Q-Learning agent using lookup table for Q-values.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// Tabular Q-Learning is the foundational RL algorithm that maintains a table
/// of Q-values for each state-action pair. No neural networks required.
/// </para>
/// <para><b>For Beginners:</b>
/// Q-Learning is like creating a cheat sheet: for every situation (state) and
/// action you could take, you write down how good that choice is (Q-value).
/// Over time, you update this sheet based on actual rewards you receive.
///
/// Key features:
/// - **Off-Policy**: Learns optimal policy while following exploratory policy
/// - **Tabular**: Uses lookup table, no function approximation
/// - **Model-Free**: Doesn't need to know environment dynamics
/// - **Value-Based**: Learns action values, derives policy from them
///
/// Perfect for: Small discrete state/action spaces (grid worlds, simple games)
/// Famous for: Watkins 1989, the foundation of modern RL
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Create a tabular Q-Learning agent for discrete state-action spaces
/// var options = new TabularQLearningOptions&lt;double&gt; { LearningRate = 0.1, StateSize = 4, ActionSize = 2 };
/// var agent = new TabularQLearningAgent&lt;double&gt;(options);
///
/// // Select an action using epsilon-greedy exploration
/// var state = new Vector&lt;double&gt;(new double[] { 0.5, -0.3, 1.0, 0.2 });
/// var action = agent.SelectAction(state);
/// </code>
/// </example>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.ReinforcementLearningAgent)]
[ModelTask(ModelTask.Classification)]
[ModelComplexity(ModelComplexity.Low)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("Learning from Delayed Rewards",
    "https://www.cs.rhul.ac.uk/~chrisw/new_thesis.pdf",
    Year = 1989,
    Authors = "Watkins, C. J. C. H.")]
public partial class TabularQLearningAgent<T> : QTableAgentBase<T>
{
    /// <summary>Creates an agent with default options.</summary>
    public TabularQLearningAgent() : this(new TabularQLearningOptions<T>())
    {
    }

    /// <summary>Creates an agent with the given options.</summary>
    /// <param name="options">The settings.</param>
    public TabularQLearningAgent(TabularQLearningOptions<T> options) : base(options, Exploration(options), options.LearningRate)
    {
    }

    // Q(s, a) += alpha (r + gamma max Q(s', .) - Q(s, a)) (Watkins 1989; Sutton & Barto 2018, eq. 6.8).
    private protected override void Learn(
        Vector<T> state, int action, double reward, Vector<T> nextState, bool terminated, bool truncated)
    {
        int row = Table.GetOrAdd(state);
        MoveTowards(row, action, reward + Gamma * MaxValue(NextRow(nextState, terminated)));
    }
}
