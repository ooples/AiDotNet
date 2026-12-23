using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Models.Options;

namespace AiDotNet.ReinforcementLearning.Agents.AdvancedRL;

/// <summary>
/// Linear SARSA agent using linear function approximation with on-policy learning.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para><b>For Beginners:</b> Linear SARSA is like Linear Q-Learning but learns on-policy,
/// meaning it evaluates and improves the policy it is actually following. The name SARSA comes
/// from the update sequence: State, Action, Reward, next State, next Action. This makes it
/// safer for real-world applications because it accounts for the exploration the agent is doing,
/// unlike Q-Learning which assumes optimal future behavior.</para>
/// </remarks>
/// <example>
/// <code>
/// // Create a linear SARSA agent for on-policy learning with function approximation
/// var options = new LinearSARSAOptions&lt;double&gt; { FeatureSize = 4, ActionSize = 2, LearningRate = 0.01 };
/// var agent = new LinearSARSAAgent&lt;double&gt;(options);
///
/// // Select an action using linear value function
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
public partial class LinearSARSAAgent<T> : LinearAgentBase<T>
{
    private readonly double _step;

    // The last step, which waits for the action taken in the state it led to. Empty if there is none.
    private Vector<T> _waiting = new(0);
    private Vector<T> _next = new(0);
    private int _waitingAction;
    private double _waitingReward;

    /// <summary>Creates an agent with default options.</summary>
    public LinearSARSAAgent() : this(new LinearSARSAOptions<T>())
    {
    }

    /// <summary>Creates an agent with the given options.</summary>
    /// <param name="options">The settings.</param>
    public LinearSARSAAgent(LinearSARSAOptions<T> options) : base(options)
    {
        _step = Rate(options.LearningRate, nameof(options.LearningRate));
        LearningRate = NumOps.FromDouble(_step);
    }

    // Semi-gradient SARSA (Sutton & Barto 2018, Section 10.1): w_a += alpha (r + gamma Q(s', a') - Q(s, a)) phi(s), once a'
    // is known.
    private protected override void Learn(
        Vector<T> state, int action, double reward, Vector<T> nextState, bool terminated, bool truncated)
    {
        var features = Features(state);
        if (_waiting.Length > 0 && RLTensorOps.SameValues(features, _next))
            LearnWaiting(NumOps.ToDouble(RLTensorOps.LinearQValue(Weights, action, features)));
        else
            EndWaiting();

        if (terminated)
        {
            MoveTowards(features, action, reward, _step);
            return;
        }

        (_waiting, _waitingAction, _waitingReward, _next) = (features, action, reward, Features(nextState));
        if (truncated) EndWaiting();
    }

    private void LearnWaiting(double nextValue)
    {
        MoveTowards(_waiting, _waitingAction, _waitingReward + Gamma * nextValue, _step);
        _waiting = new Vector<T>(0);
    }

    // The action in the next state will not be known: the value the policy expects takes its place.
    private void EndWaiting()
    {
        if (_waiting.Length > 0) LearnWaiting(ExpectedValue(_next));
    }

    /// <inheritdoc/>
    public override void ResetEpisode()
    {
        base.ResetEpisode();
        EndWaiting();
    }
}
