using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Models.Options;

namespace AiDotNet.ReinforcementLearning.Agents.DoubleQLearning;

/// <summary>
/// Double Q-Learning agent using two Q-tables to reduce overestimation bias.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// Double Q-Learning maintains two Q-tables and uses one to select actions
/// and the other to evaluate them, reducing maximization bias.
/// </para>
/// <para><b>For Beginners:</b>
/// Q-Learning tends to overestimate Q-values because it uses max(Q) for both
/// selecting and evaluating actions. Double Q-Learning fixes this by using
/// two separate Q-tables and randomly switching which one is updated.
///
/// Key innovation:
/// - **Two Q-tables**: Q1 and Q2
/// - **Decorrelation**: Use Q1 to select action, Q2 to evaluate (or vice versa)
/// - **Reduced Bias**: Prevents overestimation from max operator
///
/// Famous for: Hado van Hasselt 2010, foundation for Double DQN
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Create a tabular Double Q-Learning agent to reduce overestimation bias
/// var options = new DoubleQLearningOptions&lt;double&gt; { LearningRate = 0.1, StateSize = 4, ActionSize = 2 };
/// var agent = new DoubleQLearningAgent&lt;double&gt;(options);
///
/// // Select an action for the current state
/// var state = new Vector&lt;double&gt;(new double[] { 0.5, -0.3, 1.0, 0.2 });
/// var action = agent.SelectAction(state);
/// </code>
/// </example>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.ReinforcementLearningAgent)]
[ModelTask(ModelTask.Classification)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("Double Q-learning",
    "https://papers.nips.cc/paper/2010/hash/091d584fced301b442654dd8c23b3fc9-Abstract.html",
    Year = 2010,
    Authors = "van Hasselt, H.")]
public partial class DoubleQLearningAgent<T> : QTableAgentBase<T>
{
    /// <summary>Creates an agent with default options.</summary>
    public DoubleQLearningAgent() : this(new DoubleQLearningOptions<T>())
    {
    }

    /// <summary>Creates an agent with the given options.</summary>
    /// <param name="options">The settings.</param>
    public DoubleQLearningAgent(DoubleQLearningOptions<T> options)
        : base(options, Exploration(options), options.LearningRate, valuesPerAction: 2)
    {
    }

    // The agent acts on the mean of its two estimates.
    private protected override void ReadValues(int row, Span<double> values)
    {
        if (row < 0)
        {
            values.Clear();
            return;
        }

        var both = Table.Values(row);
        for (int a = 0; a < values.Length; a++) values[a] = 0.5 * (both[a] + both[values.Length + a]);
    }

    // One of the two tables, drawn at random, chooses the next action and learns the value the other gives it
    // (van Hasselt 2010, Algorithm 1).
    private protected override void Learn(
        Vector<T> state, int action, double reward, Vector<T> nextState, bool terminated, bool truncated)
    {
        int row = Table.GetOrAdd(state), next = NextRow(nextState, terminated);
        int learner = Random.NextDouble() < 0.5 ? 0 : Actions, other = Actions - learner;
        double value = 0.0;
        if (next >= 0)
        {
            var values = Table.Values(next);
            value = values[other + Best(values.Slice(learner, Actions), training: true)];
        }

        MoveTowards(row, learner + action, reward + Gamma * value);
    }
}
