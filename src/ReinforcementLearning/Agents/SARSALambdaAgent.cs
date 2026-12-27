using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.LinearAlgebra;
using AiDotNet.Models;
using AiDotNet.Models.Options;
using Newtonsoft.Json;
using AiDotNet.Validation;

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
public partial class SARSALambdaAgent<T> : ReinforcementLearningAgentBase<T>
{
    private SARSALambdaOptions<T> _options;

    private Dictionary<string, Dictionary<int, T>> _qTable;
    private Dictionary<string, Dictionary<int, T>> _eligibilityTraces;
    private double _epsilon;
    // The pending transition (s, a, r) of the current episode: its SARSA backup needs the next action a',
    // which is only known at the next StoreExperience call. Null at the start of every episode.
    [Scratch]
    private Vector<T>? _lastState;
    private int _lastAction;
    private T _lastReward;

    /// <summary>
    /// Initializes a new instance with default settings.
    /// </summary>
    public SARSALambdaAgent()
        : this(new SARSALambdaOptions<T> { StateSize = 4, ActionSize = 2 })
    {
    }

    public SARSALambdaAgent(SARSALambdaOptions<T> options) : base(options)
    {
        Guard.NotNull(options);
        _options = options;
        Options = _options;
        _qTable = new Dictionary<string, Dictionary<int, T>>();
        _eligibilityTraces = new Dictionary<string, Dictionary<int, T>>();
        _epsilon = options.EpsilonStart;
        _lastState = null;
        _lastReward = NumOps.Zero;
    }

    /// <inheritdoc />
    public override Vector<T> SelectAction(Vector<T> state, bool training = true)
    {
        EnsureStateExists(state);
        string stateKey = GetStateKey(state);

        int selectedAction;
        if (training && Random.NextDouble() < _epsilon)
        {
            selectedAction = Random.Next(_options.ActionSize);
        }
        else
        {
            // Use ArgMax helper to get best action
            selectedAction = ArgMax(RLTensorOps.Row(_qTable[stateKey], _options.ActionSize));
        }

        var result = new Vector<T>(_options.ActionSize);
        result[selectedAction] = NumOps.One;
        return result;
    }

    /// <inheritdoc />
    /// <remarks>
    /// A truncated (time-limit) episode ends as well, but its successor keeps its value: the discounted value is added to the last reward.
    /// The action after the cut is never taken; the greedy one stands in for it.
    /// </remarks>
    public override void StoreExperience(Vector<T> state, Vector<T> action, T reward, Vector<T> nextState,
        bool terminated, bool truncated)
    {
        if (truncated && !terminated)
        {
            EnsureStateExists(nextState);
            reward = RLTensorOps.BootstrapTarget(NumOps, reward, DiscountFactor, RLTensorOps.Max(RLTensorOps.Row(_qTable[GetStateKey(nextState)], _options.ActionSize)));
        }

        StoreExperience(state, action, reward, nextState, terminated || truncated);
    }

    /// <inheritdoc />
    /// <remarks>
    /// SARSA(lambda) with accumulating traces (Sutton &amp; Barto 2018, Section 12.7): the call for step t
    /// backs up the PREVIOUS pair (s_{t-1}, a_{t-1}) with its own reward r_{t-1}, using
    /// delta = r_{t-1} + gamma * Q(s_t, a_t) - Q(s_{t-1}, a_{t-1}), because a_t is only known now. When
    /// <paramref name="done"/> is true the current pair is backed up as well, toward its reward alone
    /// (Q of a terminal state is zero), and the episode ends.
    /// </remarks>
    public override void StoreExperience(Vector<T> state, Vector<T> action, T reward, Vector<T> nextState, bool done)
    {
        int currentAction = ArgMax(action);
        EnsureStateExists(state);
        string currentKey = GetStateKey(state);

        if (_lastState is not null)
        {
            // Back up the pending pair: its successor pair (state, action) is now known.
            string lastKey = GetStateKey(_lastState);
            EnsureStateExists(_lastState);
            T target = NumOps.Add(_lastReward, NumOps.Multiply(DiscountFactor, _qTable[currentKey][currentAction]));
            ApplyTdUpdate(lastKey, _lastAction, NumOps.Subtract(target, _qTable[lastKey][_lastAction]));
        }

        if (done)
        {
            // Terminal backup: Q(s', .) = 0, so the target is the reward alone.
            ApplyTdUpdate(currentKey, currentAction, NumOps.Subtract(reward, _qTable[currentKey][currentAction]));
            ResetEpisode();
            _epsilon = Math.Max(_options.EpsilonEnd, _epsilon * _options.EpsilonDecay);
            return;
        }

        _lastState = state;
        _lastAction = currentAction;
        _lastReward = reward;
    }

    /// <summary>
    /// Accumulates the trace of (stateKey, actionIndex), then applies Q += lr * delta * e and
    /// e *= gamma * lambda to every visited state.
    /// </summary>
    private void ApplyTdUpdate(string stateKey, int actionIndex, T delta)
    {
        _eligibilityTraces[stateKey][actionIndex] = NumOps.Add(_eligibilityTraces[stateKey][actionIndex], NumOps.One);

        var engine = AiDotNetEngine.Current;
        T decayFactor = NumOps.Multiply(DiscountFactor, NumOps.FromDouble(_options.Lambda));
        foreach (var s in _qTable.Keys.ToList())
        {
            // Whole-row update of this state: Q += lr * (delta * e), then e *= gamma * lambda.
            var traces = RLTensorOps.Row(_eligibilityTraces[s], _options.ActionSize);
            var qRow = RLTensorOps.Row(_qTable[s], _options.ActionSize);
            RLTensorOps.Fill(_qTable[s], engine.Add(qRow, engine.Multiply(engine.Multiply(traces, delta), LearningRate)));
            RLTensorOps.Fill(_eligibilityTraces[s], engine.Multiply(traces, decayFactor));
        }
    }

    /// <inheritdoc />
    public override T Train() => NumOps.Zero;

    private void EnsureStateExists(Vector<T> state)
    {
        string stateKey = GetStateKey(state);
        if (!_qTable.ContainsKey(stateKey))
        {
            _qTable[stateKey] = new Dictionary<int, T>();
            _eligibilityTraces[stateKey] = new Dictionary<int, T>();
            for (int a = 0; a < _options.ActionSize; a++)
            {
                _qTable[stateKey][a] = NumOps.Zero;
                _eligibilityTraces[stateKey][a] = NumOps.Zero;
            }
        }
    }

    // The Q-table is keyed by the state's values, so a state of another width would silently open a separate table
    // entry instead of being rejected; StateSize declares the width, as QLambdaAgent enforces.
    private string GetStateKey(Vector<T> state)
    {
        if (state is null) throw new ArgumentNullException(nameof(state));
        if (state.Length != _options.StateSize)
            throw new ArgumentException($"State dimension mismatch. Expected {_options.StateSize} but got {state.Length}.", nameof(state));
        return string.Join(",", Enumerable.Range(0, state.Length).Select(i => NumOps.ToDouble(state[i]).ToString("F4", System.Globalization.CultureInfo.InvariantCulture)));
    }

    private int ArgMax(Vector<T> values)
    {
        return RLTensorOps.ArgMax(values);
    }

    /// <inheritdoc />
    public override Dictionary<string, T> GetMetrics() => new Dictionary<string, T> { ["states_visited"] = NumOps.FromDouble(_qTable.Count), ["epsilon"] = NumOps.FromDouble(_epsilon) };
    /// <inheritdoc />
    public override void ResetEpisode() { _lastState = null; _lastReward = NumOps.Zero; foreach (var s in _eligibilityTraces.Keys.ToList()) { for (int a = 0; a < _options.ActionSize; a++) _eligibilityTraces[s][a] = NumOps.Zero; } }
    /// <inheritdoc />
    public override Vector<T> Predict(Vector<T> input) => SelectAction(input, false);
    public Task<Vector<T>> PredictAsync(Vector<T> input) => Task.FromResult(Predict(input));
    public Task TrainAsync() { Train(); return Task.CompletedTask; }
    /// <inheritdoc />
    public override ModelMetadata<T> GetModelMetadata() => new ModelMetadata<T> {FeatureCount = this.FeatureCount, Complexity = ParameterCount };
    /// <summary>
    /// The number of Q-values actually stored: the sum of each state's action entries.
    /// </summary>
    /// <remarks>
    /// NOT <c>_qTable.Count * ActionSize</c>, which is what ParameterCount, GetParameters and
    /// SetParameters all used to compute. That product is only correct when every visited state has
    /// explored every action, which is exactly what a tabular agent does not do — states are added
    /// as they are seen and actions as they are tried. Meanwhile GetParameters' write loop always
    /// wrote the REAL entry count, so the allocated length and the written length disagreed
    /// whenever the table was ragged: trailing slots left as default, or an index overflow.
    /// </remarks>
    private long QTableEntryCount
    {
        get
        {
            long total = 0;
            foreach (var state in _qTable) total += state.Value.Count;
            return total;
        }
    }

    /// <inheritdoc />
    protected override void RegisterComponents()
    {
        base.RegisterComponents();
        RegisterParameterComponent(
            "q-table",
            new AiDotNet.Models.Parameters.NestedKeyedScalarCollectionParameterSource<T, string, int>(
                () => _qTable));
    }
    /// <inheritdoc />
    public override int FeatureCount => _options.StateSize;
    /// <inheritdoc />
    public override void SaveModel(string filepath)
    {
        if (string.IsNullOrWhiteSpace(filepath))
        {
            throw new ArgumentException("File path cannot be null or whitespace", nameof(filepath));
        }

        var data = Serialize();
        System.IO.File.WriteAllBytes(filepath, data);
    }

    /// <inheritdoc />
    public override void LoadModel(string filepath)
    {
        if (string.IsNullOrWhiteSpace(filepath))
        {
            throw new ArgumentException("File path cannot be null or whitespace", nameof(filepath));
        }

        if (!System.IO.File.Exists(filepath))
        {
            throw new System.IO.FileNotFoundException($"Model file not found: {filepath}", filepath);
        }

        var data = System.IO.File.ReadAllBytes(filepath);
        Deserialize(data);
    }
}
