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
/// Q(lambda) agent that combines Q-learning with eligibility traces for faster credit assignment
/// in tabular reinforcement learning environments.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// Q(lambda) extends Q-learning by maintaining eligibility traces that assign credit
/// to recently visited state-action pairs. When a reward is received, all eligible
/// state-action pairs are updated proportionally to their trace value, enabling
/// faster learning in long-horizon tasks.
/// </para>
/// <para>
/// This is the plain form, which never cuts the traces: an exploratory action's error also reaches the pairs before it.
/// It is neither Watkins's version, which cuts them there (use <see cref="WatkinsQLambdaAgent{T}"/>), nor that of Peng and
/// Williams (1996), which backs up a mixture of the followed and the greedy action.
/// </para>
/// <para><b>For Beginners:</b>
/// In basic Q-learning, only the most recent state-action pair gets updated when
/// a reward arrives. Q(lambda) remembers which states you recently visited and
/// updates all of them, like leaving breadcrumbs that fade over time.
///
/// The lambda parameter controls how far back credit is assigned:
/// - lambda = 0: Same as regular Q-learning (only update last step)
/// - lambda = 1: Update all visited states equally (Monte Carlo-like)
/// - lambda = 0.9: Good default, updates recent states more than older ones
///
/// This helps the agent learn much faster because rewards propagate backwards
/// through the trajectory in a single episode instead of requiring many episodes.
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Create a Q(lambda) agent with eligibility traces for faster learning
/// var options = new QLambdaOptions&lt;double&gt; { Lambda = 0.9, LearningRate = 0.1, StateSize = 4, ActionSize = 2 };
/// var agent = new QLambdaAgent&lt;double&gt;(options);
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
public partial class QLambdaAgent<T> : ReinforcementLearningAgentBase<T>
{
    private QLambdaOptions<T> _options;

    private Dictionary<string, Dictionary<int, T>> _qTable;

    /// <summary>Q(s, a) from the table, or zero for a pair the agent has not seen.</summary>
    internal T QValue(Vector<T> state, int action) =>
        _qTable.TryGetValue(GetStateKey(state), out var row) && row.TryGetValue(action, out var value) ? value : NumOps.Zero;

    private Dictionary<string, Dictionary<int, T>> _eligibilityTraces;
    private HashSet<string> _activeTraceStates;
    private double _epsilon;
    private Random _random;
    private const double TraceThreshold = 1e-10;

    /// <summary>
    /// Initializes a new instance with default settings.
    /// </summary>
    public QLambdaAgent()
        : this(new QLambdaOptions<T> { StateSize = 4, ActionSize = 2 })
    {
    }

    public QLambdaAgent(QLambdaOptions<T> options) : base(options)
    {
        Guard.NotNull(options);
        _options = options;
        Options = _options;
        _qTable = new Dictionary<string, Dictionary<int, T>>();
        _eligibilityTraces = new Dictionary<string, Dictionary<int, T>>();
        _activeTraceStates = new HashSet<string>();
        _epsilon = options.EpsilonStart;
        _random = Random;
    }

    /// <inheritdoc />
    public override Vector<T> SelectAction(Vector<T> state, bool training = true)
    {
        EnsureStateExists(state);
        string stateKey = GetStateKey(state);
        int selectedAction = (training && _random.NextDouble() < _epsilon) ? _random.Next(_options.ActionSize) : GetGreedyAction(stateKey);
        var result = new Vector<T>(_options.ActionSize);
        result[selectedAction] = NumOps.One;
        return result;
    }

    /// <inheritdoc />
    /// <remarks>
    /// A truncated (time-limit) transition still bootstraps from its successor: only <paramref name="terminated"/>
    /// removes the successor value. Either flag ends the episode.
    /// </remarks>
    public override void StoreExperience(Vector<T> state, Vector<T> action, T reward, Vector<T> nextState,
        bool terminated, bool truncated)
    {
        StoreExperience(state, action, reward, nextState, terminated);
        if (truncated && !terminated)
        {
            ResetEpisode();
            _epsilon = Math.Max(_options.EpsilonEnd, _epsilon * _options.EpsilonDecay);
        }
    }

    /// <inheritdoc />
    public override void StoreExperience(Vector<T> state, Vector<T> action, T reward, Vector<T> nextState, bool done)
    {
        if (state is null)
        {
            throw new ArgumentNullException(nameof(state), "State vector cannot be null.");
        }

        if (action is null)
        {
            throw new ArgumentNullException(nameof(action), "Action vector cannot be null.");
        }

        if (action.Length == 0)
        {
            throw new ArgumentException("Action vector cannot be empty.", nameof(action));
        }

        if (nextState is null)
        {
            throw new ArgumentNullException(nameof(nextState), "Next state vector cannot be null.");
        }

        string stateKey = GetStateKey(state);
        string nextStateKey = GetStateKey(nextState);
        int actionIndex = ArgMax(action);

        EnsureStateExists(state);
        EnsureStateExists(nextState);

        T currentQ = _qTable[stateKey][actionIndex];
        // A terminal transition has no successor value: its target is r alone (Sutton & Barto 2018, Sec. 6.5/12.10).
        T maxNextQ = done ? NumOps.Zero : GetMaxQValue(nextStateKey);
        T delta = NumOps.Subtract(NumOps.Add(reward, NumOps.Multiply(DiscountFactor, maxNextQ)), currentQ);

        // Update eligibility trace for current state-action and mark as active
        _eligibilityTraces[stateKey][actionIndex] = NumOps.Add(_eligibilityTraces[stateKey][actionIndex], NumOps.One);
        _activeTraceStates.Add(stateKey);

        // Only iterate over states with active traces (performance optimization)
        var engine = AiDotNetEngine.Current;
        T decayFactor = NumOps.Multiply(DiscountFactor, NumOps.FromDouble(_options.Lambda));
        T traceThreshold = NumOps.FromDouble(TraceThreshold);
        var statesToRemove = new List<string>();
        foreach (var s in _activeTraceStates.ToList())
        {
            // Whole-row update of this state: Q += lr * (delta * e), then e *= gamma * lambda.
            var traces = RLTensorOps.Row(_eligibilityTraces[s], _options.ActionSize);
            var qRow = RLTensorOps.Row(_qTable[s], _options.ActionSize);
            var update = engine.Multiply(engine.Multiply(traces, delta), LearningRate);
            RLTensorOps.Fill(_qTable[s], engine.Add(qRow, update));

            var decayed = engine.Multiply(traces, decayFactor);
            RLTensorOps.Fill(_eligibilityTraces[s], decayed);

            // The state stays active while any decayed trace is above the threshold in magnitude.
            bool hasActiveTrace = RLTensorOps.AnyGreaterThan(engine.Abs(decayed), traceThreshold);

            // Remove state from active set if all traces decayed to near-zero
            if (!hasActiveTrace)
            {
                statesToRemove.Add(s);
            }
        }

        // Clean up inactive trace states
        foreach (var s in statesToRemove)
        {
            _activeTraceStates.Remove(s);
        }

        if (done)
        {
            ResetEpisode();
            _epsilon = Math.Max(_options.EpsilonEnd, _epsilon * _options.EpsilonDecay);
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

    private string GetStateKey(Vector<T> state)
    {
        if (state is null)
        {
            throw new ArgumentNullException(nameof(state), "State vector cannot be null.");
        }

        if (state.Length != _options.StateSize)
        {
            throw new ArgumentException($"State dimension mismatch. Expected {_options.StateSize} but got {state.Length}.", nameof(state));
        }

        return string.Join(",", Enumerable.Range(0, state.Length).Select(i => NumOps.ToDouble(state[i]).ToString("F4", System.Globalization.CultureInfo.InvariantCulture)));
    }
    private int GetGreedyAction(string stateKey) { int best = RLTensorOps.ArgMax(RLTensorOps.Row(_qTable[stateKey], _options.ActionSize)); return best; }
    private T GetMaxQValue(string stateKey) { T max = RLTensorOps.Max(RLTensorOps.Row(_qTable[stateKey], _options.ActionSize)); return max; }
    private int ArgMax(Vector<T> values) { int maxIndex = RLTensorOps.ArgMax(values); return maxIndex; }

    /// <inheritdoc />
    public override T Train() => NumOps.Zero;
    /// <inheritdoc />
    public override Dictionary<string, T> GetMetrics() => new Dictionary<string, T> { ["states_visited"] = NumOps.FromDouble(_qTable.Count), ["epsilon"] = NumOps.FromDouble(_epsilon) };
    /// <inheritdoc />
    public override void ResetEpisode()
    {
        foreach (var s in _eligibilityTraces.Keys.ToList())
            for (int a = 0; a < _options.ActionSize; a++)
                _eligibilityTraces[s][a] = NumOps.Zero;
        _activeTraceStates.Clear();
    }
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
