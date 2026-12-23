using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Models.Options;

namespace AiDotNet.ReinforcementLearning.Agents.EligibilityTraces;

/// <summary>
/// Watkins's Q(lambda) agent that combines Q-learning with eligibility traces but
/// cuts traces when an exploratory (non-greedy) action is taken, ensuring convergence
/// to the optimal policy.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// Watkins's Q(lambda) is a variant of Q(lambda) that resets eligibility traces to zero
/// whenever the agent takes a non-greedy action. This ensures that only greedy actions
/// contribute to the trace-based updates, maintaining the off-policy guarantee of Q-learning
/// while still benefiting from multi-step credit assignment during greedy sequences.
/// </para>
/// <para><b>For Beginners:</b>
/// Regular Q(lambda) has a problem: it uses eligibility traces to propagate rewards
/// backwards, but since Q-learning is off-policy (learns the optimal policy while
/// exploring), the traces can cause incorrect updates when exploratory actions are taken.
///
/// Watkins's Q(lambda) solves this by "cutting" the traces whenever the agent explores:
/// - Greedy action taken: traces decay normally (lambda * gamma)
/// - Exploratory action taken: ALL traces reset to zero
///
/// This means:
/// - During greedy sequences, you get fast multi-step learning (like Q(lambda))
/// - When exploring, you revert to safe 1-step Q-learning
///
/// Trade-off: More conservative than naive Q(lambda), but theoretically sound. For naive Q(lambda), which never cuts
/// (Sutton &amp; Barto 1998, Section 7.6), set <see cref="WatkinsQLambdaOptions{T}.CutTracesOnExploration"/> to false.
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Create a Watkins Q(lambda) agent that cuts traces on exploration
/// var options = new WatkinsQLambdaOptions&lt;double&gt; { Lambda = 0.9, LearningRate = 0.1, StateSize = 4, ActionSize = 2 };
/// var agent = new WatkinsQLambdaAgent&lt;double&gt;(options);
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
[ResearchPaper("Learning from Delayed Rewards",
    "https://www.cs.rhul.ac.uk/~chrisw/new_thesis.pdf",
    Year = 1989,
    Authors = "Watkins, C. J. C. H.")]
public partial class WatkinsQLambdaAgent<T> : EligibilityTraceAgentBase<T>
{
    private readonly bool _cutsTraces;

    // The state the last step led to, and its action values from before that step was learned.
    private int _nextRow = -1;
    private double[] _nextValues = [];

    /// <summary>Creates an agent with default options.</summary>
    public WatkinsQLambdaAgent() : this(new WatkinsQLambdaOptions<T>())
    {
    }

    /// <summary>Creates an agent with the given options.</summary>
    /// <param name="options">The settings.</param>
    public WatkinsQLambdaAgent(WatkinsQLambdaOptions<T> options)
        : base(options, (options ?? throw new ArgumentNullException(nameof(options))).Lambda, options.TraceType)
        => _cutsTraces = options.CutTracesOnExploration;

    // Sutton & Barto (1998), Figure 7.14. Whether an action is greedy is judged by the values its state had when the step
    // before it was learned, and equal values count as greedy.
    private protected override void Learn(
        Vector<T> state, int action, double reward, Vector<T> nextState, bool terminated, bool truncated)
    {
        int row = Table.GetOrAdd(state);
        if (_nextRow >= 0 && row != _nextRow) EndTrace(); // another episode
        if (_cutsTraces)
        {
            ReadOnlySpan<double> values = _nextRow >= 0 ? _nextValues : Table.Values(row);
            foreach (double value in values)
            {
                if (value <= values[action]) continue;
                ClearTraces();
                break;
            }
        }

        int next = NextRow(nextState, terminated);
        double error = reward + Gamma * MaxValue(next) - Table.Values(row)[action];
        if (next >= 0) _nextValues = Table.Values(next).ToArray();
        _nextRow = next;
        BackUp(row, action, error);
        if (terminated || truncated) EndTrace();
    }

    private void EndTrace()
    {
        ClearTraces();
        _nextRow = -1;
    }

    /// <inheritdoc/>
    public override void ResetEpisode()
    {
        base.ResetEpisode();
        EndTrace();
    }
}
