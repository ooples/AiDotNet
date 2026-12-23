using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Models.Options;

namespace AiDotNet.ReinforcementLearning.Agents.EligibilityTraces;

/// <summary>
/// SARSA(lambda) agent that combines on-policy SARSA control with eligibility traces
/// for faster credit assignment while respecting the current exploration policy.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// SARSA(lambda) extends SARSA by maintaining eligibility traces that propagate
/// temporal-difference errors backward through recently visited state-action pairs.
/// Unlike Q(lambda), SARSA(lambda) is on-policy: it updates based on the action
/// actually taken, making it safer in environments with dangerous states.
/// </para>
/// <para><b>For Beginners:</b>
/// SARSA(lambda) combines two ideas:
/// - **SARSA**: Learn from the actions you actually take (on-policy, safer)
/// - **Eligibility traces**: Remember and update recent states when rewards arrive
///
/// This means the agent learns faster than plain SARSA (credit propagates back
/// through the trajectory) while still being cautious about risky actions.
///
/// The lambda parameter controls the trace decay:
/// - lambda = 0: Same as regular SARSA (1-step updates)
/// - lambda = 1: Full Monte Carlo returns (high variance)
/// - lambda = 0.9: Good default balance
///
/// Best for: Environments where safety matters AND episodes are long.
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Create an on-policy SARSA(lambda) agent with eligibility traces
/// var options = new SARSALambdaOptions&lt;double&gt; { Lambda = 0.9, LearningRate = 0.1, StateSize = 4, ActionSize = 2 };
/// var agent = new SARSALambdaAgent&lt;double&gt;(options);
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
[ResearchPaper("Reinforcement Learning: An Introduction",
    "https://incompleteideas.net/book/the-book-2nd.html",
    Year = 2018,
    Authors = "Sutton, R. S. & Barto, A. G.")]
public partial class SARSALambdaAgent<T> : EligibilityTraceAgentBase<T>
{
    private int _waitingRow = -1, _waitingAction, _nextRow;
    private double _waitingReward;

    /// <summary>Creates an agent with default options.</summary>
    public SARSALambdaAgent() : this(new SARSALambdaOptions<T>())
    {
    }

    /// <summary>Creates an agent with the given options.</summary>
    /// <param name="options">The settings.</param>
    public SARSALambdaAgent(SARSALambdaOptions<T> options)
        : base(options, (options ?? throw new ArgumentNullException(nameof(options))).Lambda, options.TraceType)
    {
    }

    // delta = r + gamma Q(s', a') - Q(s, a), passed back along the traces (Sutton & Barto 1998, Figure 7.11). a' arrives
    // with the next transition, so a step waits for it.
    private protected override void Learn(
        Vector<T> state, int action, double reward, Vector<T> nextState, bool terminated, bool truncated)
    {
        int row = Table.GetOrAdd(state);
        if (_waitingRow >= 0 && row == _nextRow) BackUpWaiting(Table.Values(row)[action]);
        else EndTrace();

        (_waitingRow, _waitingAction, _waitingReward) = (row, action, reward);
        _nextRow = NextRow(nextState, terminated);
        if (terminated || truncated) EndTrace();
    }

    private void BackUpWaiting(double nextValue)
    {
        double error = _waitingReward + Gamma * nextValue - Table.Values(_waitingRow)[_waitingAction];
        BackUp(_waitingRow, _waitingAction, error);
        _waitingRow = -1;
    }

    // Without a next action, the value the policy expects takes its place.
    private void EndTrace()
    {
        if (_waitingRow >= 0) BackUpWaiting(ExpectedValue(_nextRow));
        ClearTraces();
    }

    /// <inheritdoc/>
    public override void ResetEpisode()
    {
        base.ResetEpisode();
        EndTrace();
    }
}
