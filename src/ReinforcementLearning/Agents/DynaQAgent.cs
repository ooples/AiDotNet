using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Models.Options;

namespace AiDotNet.ReinforcementLearning.Agents.Planning;

/// <summary>
/// Dyna-Q agent combining learning and planning using a learned model.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para><b>For Beginners:</b> Dyna-Q learns from real experiences AND simulated ones.
/// After each real interaction, it also "replays" past experiences in a mental model,
/// like practicing chess moves in your head. This lets it learn much faster than
/// pure Q-learning because each real experience generates many simulated learning updates.
/// The planning steps parameter controls how many simulated updates happen per real step.</para>
/// </remarks>
/// <example>
/// <code>
/// // Create a Dyna-Q agent that combines real and simulated learning
/// var options = new DynaQOptions&lt;double&gt; { PlanningSteps = 10, StateSize = 4, ActionSize = 2 };
/// var agent = new DynaQAgent&lt;double&gt;(options);
///
/// // Select an action and learn from both real and simulated experiences
/// var state = new Vector&lt;double&gt;(new double[] { 0.5, -0.3, 1.0, 0.2 });
/// var action = agent.SelectAction(state);
/// </code>
/// </example>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.ReinforcementLearningAgent)]
[ModelTask(ModelTask.Classification)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("Integrated Architectures for Learning, Planning, and Reacting Based on Approximating Dynamic Programming",
    "https://doi.org/10.1016/B978-1-55860-213-7.50013-X",
    Year = 1991,
    Authors = "Sutton, R. S.")]
public partial class DynaQAgent<T> : PlanningAgentBase<T>
{
    /// <summary>Creates an agent with default options.</summary>
    public DynaQAgent() : this(new DynaQOptions<T>())
    {
    }

    /// <summary>Creates an agent with the given options.</summary>
    /// <param name="options">The settings.</param>
    public DynaQAgent(DynaQOptions<T> options)
        : base(options, (options ?? throw new ArgumentNullException(nameof(options))).PlanningSteps)
    {
    }

    // Tabular Dyna-Q (Sutton & Barto 2018, Section 8.2): learn from the step, remember it, then repeat updates from the
    // model for random states seen before and random actions taken in them.
    private protected override void Learn(
        Vector<T> state, int action, double reward, Vector<T> nextState, bool terminated, bool truncated)
    {
        int row = Table.GetOrAdd(state), next = NextRow(nextState, terminated);
        MoveTowards(row, action, reward + Gamma * MaxValue(next));
        SetOutcome(row, action, reward, next);

        for (int step = 0; step < PlanningSteps; step++)
        {
            int planned = RandomSeenRow(), choice = RandomTriedAction(planned);
            MoveTowards(planned, choice, ModelValue(planned, choice));
        }
    }
}
