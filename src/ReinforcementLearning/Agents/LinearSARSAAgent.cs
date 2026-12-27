using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.LinearAlgebra;
using AiDotNet.Models;
using AiDotNet.Models.Options;
using AiDotNet.Validation;

using AiDotNet.ReinforcementLearning.Parameters;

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
public partial class LinearSARSAAgent<T> : ReinforcementLearningAgentBase<T>
{

    /// <inheritdoc />
    /// <remarks>The linear weight matrix, row-major, which is what the hand-written loop over
    /// [action, feature] produced. Registered through an accessor because this agent can
    /// REPLACE the matrix rather than mutate it.</remarks>
    protected override void RegisterComponents()
    {
        RegisterParameterComponent(new MatrixParameterSource<T>(() => _weights));
    }
    private LinearSARSAOptions<T> _options;

    private Matrix<T> _weights;  // Weight matrix: [ActionSize x FeatureSize]

    /// <summary>The [ActionSize x FeatureSize] weight matrix (row a holds w_a).</summary>
    internal Matrix<T> Weights => _weights;

    private double _epsilon;

    /// <summary>
    /// The last stored non-terminal transition (s, a, r, s'), waiting for A', the action actually taken in s', which
    /// arrives with the next <see cref="StoreExperience"/> call; null when nothing is pending.
    /// </summary>
    [Scratch]
    private (Vector<T> state, int action, T reward, Vector<T> nextState)? _pending;

    /// <summary>
    /// Initializes a new instance with default settings.
    /// </summary>
    public LinearSARSAAgent()
        : this(new LinearSARSAOptions<T> { ActionSize = 2, FeatureSize = 4 })
    {
    }

    public LinearSARSAAgent(LinearSARSAOptions<T> options) : base(options)
    {
        Guard.NotNull(options);
        _options = options;
        Options = _options;
        // Initialize weights to zero
        _weights = Matrix<T>.CreateDefault(_options.ActionSize, _options.FeatureSize, NumOps.Zero);

        _epsilon = options.EpsilonStart;
    }

    /// <inheritdoc />
    public override Vector<T> SelectAction(Vector<T> state, bool training = true)
    {
        int selectedAction;
        if (training && Random.NextDouble() < _epsilon)
        {
            selectedAction = Random.Next(_options.ActionSize);
        }
        else
        {
            selectedAction = GetGreedyAction(state);
        }

        var result = new Vector<T>(_options.ActionSize);
        result[selectedAction] = NumOps.One;
        return result;
    }

    /// <inheritdoc />
    /// <remarks>
    /// A truncated (time-limit) episode ends as well, but its successor keeps its value: the discounted value is added to the last reward.
    /// The action after the cut is never taken; the greedy one stands in for it, as in <see cref="ResetEpisode"/>.
    /// </remarks>
    public override void StoreExperience(Vector<T> state, Vector<T> action, T reward, Vector<T> nextState,
        bool terminated, bool truncated)
    {
        if (truncated && !terminated)
        {
            reward = RLTensorOps.BootstrapTarget(NumOps, reward, DiscountFactor, ComputeQValue(nextState, GetGreedyAction(nextState)));
        }

        StoreExperience(state, action, reward, nextState, terminated || truncated);
    }

    /// <inheritdoc />
    /// <remarks>
    /// Semi-gradient SARSA (Sutton &amp; Barto 2018, Sec. 10.1) on the transition passed in:
    /// w_a += alpha * (r + gamma * Q(s', a') - Q(s, a)) * phi(s), where a' is the action the agent actually takes in
    /// s'. That action is the one stored with the next transition, so a non-terminal update is applied when the next
    /// transition arrives. A terminal transition is applied at once with target r.
    /// </remarks>
    public override void StoreExperience(Vector<T> state, Vector<T> action, T reward, Vector<T> nextState, bool done)
    {
        Guard.NotNull(state);
        Guard.NotNull(action);
        Guard.NotNull(nextState);
        // Validated before any pending work changes, so a bad action cannot leave an update that breaks a later call.
        if (action.Length != _options.ActionSize)
            throw new ArgumentException(
                $"Action length {action.Length} does not match ActionSize {_options.ActionSize}.", nameof(action));
        int actionIndex = RLTensorOps.ArgMax(action);

        if (_pending is { } pending)
        {
            // A' is this transition's action when it continues from the pending s'. Otherwise the stream broke
            // without a terminal flag and the action taken in s' is unknown; the greedy action is the estimate left.
            int nextAction = RLTensorOps.SameValues(state, pending.nextState)
                ? actionIndex
                : GetGreedyAction(pending.nextState);
            ApplyUpdate(pending.state, pending.action, pending.reward, ComputeQValue(pending.nextState, nextAction));
            _pending = null;
        }

        if (done)
        {
            ApplyUpdate(state, actionIndex, reward, NumOps.Zero);
            _epsilon = Math.Max(_options.EpsilonEnd, _epsilon * _options.EpsilonDecay);
        }
        else
        {
            // Copies: the update is deferred to the next call, and the caller may reuse its vectors before then.
            _pending = (state.Clone(), actionIndex, reward, nextState.Clone());
        }
    }

    /// <summary>w_a += alpha * (r + gamma * nextQ - w_a . phi(s)) * phi(s).</summary>
    private void ApplyUpdate(Vector<T> state, int actionIndex, T reward, T nextQ)
    {
        T currentQ = ComputeQValue(state, actionIndex);
        T target = NumOps.Add(reward, NumOps.Multiply(DiscountFactor, nextQ));
        T tdError = NumOps.Subtract(target, currentQ);
        RLTensorOps.AddScaledToRow(_weights, actionIndex, state, NumOps.Multiply(LearningRate, tdError));
    }

    /// <inheritdoc />
    public override T Train() => NumOps.Zero;

    private T ComputeQValue(Vector<T> features, int actionIndex)
    {
        // Q(s,a) = w_a . phi(s)
        return RLTensorOps.LinearQValue(_weights, actionIndex, features);
    }

    private int GetGreedyAction(Vector<T> state)
    {
        // First arg-max of W * phi(s), and whether every action value is tied.
        var qValues = RLTensorOps.LinearQValues(_weights, state);
        int bestAction = RLTensorOps.ArgMax(qValues);
        bool allEqual = RLTensorOps.AllEqual(qValues, NumOps);

        // Sutton & Barto §2.3 tie-break — break ties using a state-dependent
        // hash so untrained agents don't return action 0 for every input.
        if (allEqual)
        {
            // Build a key from the actual numeric state so close-but-distinct
            // states still produce distinct keys.
            var sb = new System.Text.StringBuilder(state.Length * 8);
            for (int i = 0; i < state.Length; i++)
            {
                sb.Append(NumOps.ToDouble(state[i]).ToString("F4", System.Globalization.CultureInfo.InvariantCulture));
                sb.Append(',');
            }
            bestAction = HashStateToAction(sb.ToString(), _options.ActionSize);
        }

        return bestAction;
    }

    /// <inheritdoc />
    public override Dictionary<string, T> GetMetrics() => new Dictionary<string, T>
    {
        ["epsilon"] = NumOps.FromDouble(_epsilon),
        ["weight_norm"] = ComputeWeightNorm()
    };

    private T ComputeWeightNorm()
    {
        return RLTensorOps.FrobeniusNorm(_weights);
    }

    /// <inheritdoc />
    public override void ResetEpisode()
    {
        if (_pending is { } pending)
        {
            // The episode was cut before the action in s' was stored; bootstrap from the greedy estimate.
            ApplyUpdate(pending.state, pending.action, pending.reward,
                ComputeQValue(pending.nextState, GetGreedyAction(pending.nextState)));
            _pending = null;
        }
    }

    /// <inheritdoc />
    public override Vector<T> Predict(Vector<T> input) => SelectAction(input, false);
    public Task<Vector<T>> PredictAsync(Vector<T> input) => Task.FromResult(Predict(input));
    public Task TrainAsync() { Train(); return Task.CompletedTask; }
    /// <inheritdoc />
    public override ModelMetadata<T> GetModelMetadata() => new ModelMetadata<T> { FeatureCount = this.FeatureCount, Complexity = ParameterCount };
    /// <inheritdoc />
    public override int FeatureCount => _options.FeatureSize;
    /// <inheritdoc />
    public override void SaveModel(string filepath) { var data = Serialize(); System.IO.File.WriteAllBytes(filepath, data); }
    /// <inheritdoc />
    public override void LoadModel(string filepath) { var data = System.IO.File.ReadAllBytes(filepath); Deserialize(data); }
}
