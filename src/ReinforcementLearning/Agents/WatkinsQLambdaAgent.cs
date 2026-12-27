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
/// Trade-off: More conservative than naive Q(lambda), but theoretically sound.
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
public partial class WatkinsQLambdaAgent<T> : ReinforcementLearningAgentBase<T>
{
    private WatkinsQLambdaOptions<T> _options;

    private Dictionary<string, Dictionary<int, T>> _qTable;

    /// <summary>Q(s, a) from the table, or zero for a pair the agent has not seen.</summary>
    internal T QValue(Vector<T> state, int action) =>
        _qTable.TryGetValue(GetStateKey(state), out var row) && row.TryGetValue(action, out var value) ? value : NumOps.Zero;

    private Dictionary<string, Dictionary<int, T>> _eligibilityTraces;
    private double _epsilon;

    // The previous transition's next state and its Q row as it stood BEFORE that transition's update. Watkins's
    // Q(lambda) judges whether the following action a' is greedy against these values (S&B 1998, Fig. 7.14:
    // a* = argmax_b Q(s', b) is taken before Q is updated), not against the Q values after the update.
    private string? _pendingNextStateKey;
    private Vector<T>? _pendingNextStateRow;

    /// <summary>
    /// Initializes a new instance with default settings.
    /// </summary>
    public WatkinsQLambdaAgent()
        : this(new WatkinsQLambdaOptions<T> { StateSize = 4, ActionSize = 2 })
    {
    }

    public WatkinsQLambdaAgent(WatkinsQLambdaOptions<T> options) : base(options)
    {
        Guard.NotNull(options);
        _options = options;
        Options = _options;
        _qTable = new Dictionary<string, Dictionary<int, T>>();
        _eligibilityTraces = new Dictionary<string, Dictionary<int, T>>();
        _epsilon = options.EpsilonStart;
    }

    /// <inheritdoc />
    public override Vector<T> SelectAction(Vector<T> state, bool training = true)
    {
        EnsureStateExists(state);
        string stateKey = GetStateKey(state);
        int selectedAction = (training && Random.NextDouble() < _epsilon) ? Random.Next(_options.ActionSize) : GetGreedyAction(stateKey);
        var result = new Vector<T>(_options.ActionSize);
        result[selectedAction] = NumOps.One;
        return result;
    }

    /// <inheritdoc />
    /// <remarks>
    /// A truncated (time-limit) episode ends as well, but its successor keeps its value: the discounted value is added to the last reward.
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
    public override void StoreExperience(Vector<T> state, Vector<T> action, T reward, Vector<T> nextState, bool done)
    {
        // Ensure states exist BEFORE accessing Q-table
        EnsureStateExists(state);
        EnsureStateExists(nextState);

        string stateKey = GetStateKey(state);
        string nextStateKey = GetStateKey(nextState);
        int actionIndex = ArgMax(action);
        var engine = AiDotNetEngine.Current;

        // Watkins's Q(lambda) (Watkins 1989; Sutton & Barto 1998, Fig. 7.14): the traces are cut when the action
        // that FOLLOWS them is exploratory. Online, that is the incoming action a_t: if it is not greedy in s_t
        // (ties with the maximum count as greedy), every earlier trace is zeroed BEFORE this step's TD error is
        // backed up, so the exploratory action's error reaches only (s_t, a_t). Greedy is judged against Q(s_t, .)
        // as it stood when the previous step chose a* = argmax Q(s_t, .), i.e. before that step's update.
        var greedyRow = _pendingNextStateRow is not null && _pendingNextStateKey == stateKey
            ? _pendingNextStateRow
            : RLTensorOps.Row(_qTable[stateKey], _options.ActionSize);
        bool actionIsGreedy = NumOps.GreaterThanOrEquals(greedyRow[actionIndex], RLTensorOps.Max(greedyRow));
        if (!actionIsGreedy)
        {
            ResetEpisode();
        }

        // Snapshot Q(s', .) before this step's update, for the greedy check of the next action.
        var nextRowBeforeUpdate = done ? null : RLTensorOps.Row(_qTable[nextStateKey], _options.ActionSize);

        T currentQ = _qTable[stateKey][actionIndex];
        // A terminal transition does not bootstrap: its target is r alone.
        T maxNextQ = done ? NumOps.Zero : _qTable[nextStateKey][GetGreedyAction(nextStateKey)];
        T delta = NumOps.Subtract(NumOps.Add(reward, NumOps.Multiply(DiscountFactor, maxNextQ)), currentQ);

        _eligibilityTraces[stateKey][actionIndex] = NumOps.Add(_eligibilityTraces[stateKey][actionIndex], NumOps.One);

        T decayFactor = NumOps.Multiply(DiscountFactor, NumOps.FromDouble(_options.Lambda));
        foreach (var s in _qTable.Keys.ToList())
        {
            // Whole-row update of this state: Q += lr * (delta * e), then e *= gamma * lambda.
            var traces = RLTensorOps.Row(_eligibilityTraces[s], _options.ActionSize);
            var qRow = RLTensorOps.Row(_qTable[s], _options.ActionSize);
            RLTensorOps.Fill(_qTable[s], engine.Add(qRow, engine.Multiply(engine.Multiply(traces, delta), LearningRate)));
            RLTensorOps.Fill(_eligibilityTraces[s], engine.Multiply(traces, decayFactor));
        }

        if (done)
        {
            ResetEpisode();
            _epsilon = Math.Max(_options.EpsilonEnd, _epsilon * _options.EpsilonDecay);
        }
        else
        {
            _pendingNextStateKey = nextStateKey;
            _pendingNextStateRow = nextRowBeforeUpdate;
        }
    }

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
    private int GetGreedyAction(string stateKey) { int best = RLTensorOps.ArgMax(RLTensorOps.Row(_qTable[stateKey], _options.ActionSize)); return best; }
    private int ArgMax(Vector<T> values) { int maxIndex = RLTensorOps.ArgMax(values); return maxIndex; }

    /// <inheritdoc />
    public override T Train() => NumOps.Zero;
    /// <inheritdoc />
    public override Dictionary<string, T> GetMetrics() => new Dictionary<string, T> { ["states_visited"] = NumOps.FromDouble(_qTable.Count), ["epsilon"] = NumOps.FromDouble(_epsilon) };
    /// <inheritdoc />
    public override void ResetEpisode() { _pendingNextStateKey = null; _pendingNextStateRow = null; foreach (var s in _eligibilityTraces.Keys.ToList()) for (int a = 0; a < _options.ActionSize; a++) _eligibilityTraces[s][a] = NumOps.Zero; }
    /// <inheritdoc />
    public override Vector<T> Predict(Vector<T> input) => SelectAction(input, false);
    public Task<Vector<T>> PredictAsync(Vector<T> input) => Task.FromResult(Predict(input));
    public Task TrainAsync() { Train(); return Task.CompletedTask; }
    /// <inheritdoc />
    public override ModelMetadata<T> GetModelMetadata() => new ModelMetadata<T> { FeatureCount = this.FeatureCount, Complexity = ParameterCount };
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
    public override void SaveModel(string filepath) { var data = Serialize(); System.IO.File.WriteAllBytes(filepath, data); }
    /// <inheritdoc />
    public override void LoadModel(string filepath) { var data = System.IO.File.ReadAllBytes(filepath); Deserialize(data); }
}
