using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Models.Options;

namespace AiDotNet.ReinforcementLearning.Agents.Planning;

/// <summary>
/// Dyna-Q+ agent with exploration bonus for handling changing environments.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para><b>For Beginners:</b> Dyna-Q+ extends Dyna-Q with an exploration bonus that
/// encourages revisiting states not seen recently. This is crucial in changing environments
/// where the optimal strategy may shift over time. The bonus grows with time since last
/// visit, ensuring the agent periodically re-explores to detect environmental changes.
/// Think of it as a curious learner who checks old paths to see if anything changed.</para>
/// </remarks>
/// <example>
/// <code>
/// // Create a Dyna-Q+ agent with exploration bonus for changing environments
/// var options = new DynaQPlusOptions&lt;double&gt; { PlanningSteps = 10, Kappa = 0.001, StateSize = 4, ActionSize = 2 };
/// var agent = new DynaQPlusAgent&lt;double&gt;(options);
///
/// // Select an action with bonus for revisiting under-explored states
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
public partial class DynaQPlusAgent<T> : PlanningAgentBase<T>
{
    private const int LastTriedColumn = ModelColumns;

    private readonly double _kappa;
    private readonly bool _plansUntriedActions;
    private double _time;

    /// <summary>Creates an agent with default options.</summary>
    public DynaQPlusAgent() : this(new DynaQPlusOptions<T>())
    {
    }

    /// <summary>Creates an agent with the given options.</summary>
    /// <param name="options">The settings.</param>
    public DynaQPlusAgent(DynaQPlusOptions<T> options)
        : base(options, (options ?? throw new ArgumentNullException(nameof(options))).PlanningSteps, extrasPerAction: 1)
    {
        _kappa = options.Kappa >= 0.0
            ? options.Kappa
            : throw new ArgumentOutOfRangeException(nameof(options), options.Kappa, "Kappa cannot be negative.");
        _plansUntriedActions = options.PlanUntriedActions;
    }

    // Dyna-Q+ (Sutton & Barto 2018, Section 8.3): Dyna-Q, but in planning a reward counts kappa sqrt(tau) more when the
    // action was last tried tau real steps ago, and an action never tried counts as leading back to its state with reward 0.
    private protected override void Learn(
        Vector<T> state, int action, double reward, Vector<T> nextState, bool terminated, bool truncated)
    {
        int row = Table.GetOrAdd(state), next = NextRow(nextState, terminated);
        MoveTowards(row, action, reward + Gamma * MaxValue(next));
        SetOutcome(row, action, reward, next);
        Column(row, LastTriedColumn)[action] = ++_time;

        for (int step = 0; step < PlanningSteps; step++)
        {
            int planned = RandomSeenRow();
            int choice = _plansUntriedActions ? Random.Next(Actions) : RandomTriedAction(planned);
            double bonus = _kappa * Math.Sqrt(_time - Column(planned, LastTriedColumn)[choice]);
            double value = IsTried(planned, choice) ? ModelValue(planned, choice) : Gamma * MaxValue(planned);
            MoveTowards(planned, choice, value + bonus);
        }
    }
}
