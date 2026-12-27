using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.LinearAlgebra;
using AiDotNet.Models;
using AiDotNet.Models.Options;
using Newtonsoft.Json;
using AiDotNet.Validation;

namespace AiDotNet.ReinforcementLearning.Agents.Planning;

/// <summary>
/// Prioritized Sweeping agent that focuses planning on high-priority state-actions.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para><b>For Beginners:</b> Prioritized Sweeping is like Dyna-Q but smarter about which
/// simulated updates to do. Instead of replaying random past experiences, it prioritizes
/// updates where the biggest changes happened. Think of it like studying: focus on the
/// topics where you got the most wrong. A priority queue tracks which state-actions need
/// the most urgent updates, making planning much more efficient.</para>
/// </remarks>
/// <example>
/// <code>
/// // Create a Prioritized Sweeping agent for efficient planning
/// var options = new PrioritizedSweepingOptions&lt;double&gt; { PlanningSteps = 10, StateSize = 4, ActionSize = 2 };
/// var agent = new PrioritizedSweepingAgent&lt;double&gt;(options);
///
/// // Select an action and update priorities based on TD error
/// var state = new Vector&lt;double&gt;(new double[] { 0.5, -0.3, 1.0, 0.2 });
/// var action = agent.SelectAction(state);
/// </code>
/// </example>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.ReinforcementLearningAgent)]
[ModelTask(ModelTask.Classification)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("Prioritized Sweeping: Reinforcement Learning with Less Data and Less Time",
    "https://doi.org/10.1023/A:1022635613229",
    Year = 1993,
    Authors = "Moore, A. W. & Atkeson, C. G.")]
public partial class PrioritizedSweepingAgent<T> : ReinforcementLearningAgentBase<T>
{
    private PrioritizedSweepingOptions<T> _options;

    private Dictionary<string, Dictionary<int, T>> _qTable;

    /// <summary>Q(s, a) from the table, or zero for a pair the agent has not seen.</summary>
    internal T QValue(Vector<T> state, int action) =>
        _qTable.TryGetValue(GetStateKey(state), out var row) && row.TryGetValue(action, out var value) ? value : NumOps.Zero;

    private Dictionary<string, Dictionary<int, (string nextState, T reward, bool done)>> _model;
    // How often each outcome of a state and action was seen, with its mean reward. _model keeps the last outcome alone, which
    // is all that files saved before the counts existed hold.
    private Dictionary<string, Dictionary<int, List<(string nextState, bool done, int count, T reward)>>> _outcomes;
    private Dictionary<string, List<(string predecessor, int action)>> _predecessors;
    private SortedSet<(double priority, string state, int action)> _priorityQueue;
    private double _epsilon;

    /// <summary>
    /// Initializes a new instance with default settings.
    /// </summary>
    public PrioritizedSweepingAgent()
        : this(new PrioritizedSweepingOptions<T> { StateSize = 4, ActionSize = 2 })
    {
    }

    public PrioritizedSweepingAgent(PrioritizedSweepingOptions<T> options) : base(options)
    {
        Guard.NotNull(options);
        _options = options;
        Options = _options;
        _qTable = new Dictionary<string, Dictionary<int, T>>();
        _model = new Dictionary<string, Dictionary<int, (string, T, bool)>>();
        _outcomes = new Dictionary<string, Dictionary<int, List<(string, bool, int, T)>>>();
        _predecessors = new Dictionary<string, List<(string, int)>>();
        _priorityQueue = new SortedSet<(double, string, int)>(Comparer<(double, string, int)>.Create((a, b) =>
        {
            int cmp = b.Item1.CompareTo(a.Item1);  // Descending priority
            if (cmp != 0) return cmp;
            cmp = string.CompareOrdinal(a.Item2, b.Item2);
            if (cmp != 0) return cmp;
            return a.Item3.CompareTo(b.Item3);
        }));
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
    /// A truncated (time-limit) transition still bootstraps from its successor: only <paramref name="terminated"/>
    /// removes the successor value and marks the outcome terminal in the model. Either flag ends the episode.
    /// </remarks>
    public override void StoreExperience(Vector<T> state, Vector<T> action, T reward, Vector<T> nextState,
        bool terminated, bool truncated)
    {
        StoreExperience(state, action, reward, nextState, terminated);
        if (truncated && !terminated)
        {
            _epsilon = Math.Max(_options.EpsilonEnd, _epsilon * _options.EpsilonDecay);
        }
    }

    /// <inheritdoc />
    public override void StoreExperience(Vector<T> state, Vector<T> action, T reward, Vector<T> nextState, bool done)
    {
        string stateKey = GetStateKey(state);
        string nextStateKey = GetStateKey(nextState);
        int actionIndex = ArgMax(action);

        EnsureStateExists(state);
        EnsureStateExists(nextState);

        // Model learning
        CountOutcome(stateKey, actionIndex, nextStateKey, reward, done);
        if (!_model.ContainsKey(stateKey))
        {
            _model[stateKey] = new Dictionary<int, (string, T, bool)>();
        }
        _model[stateKey][actionIndex] = (nextStateKey, reward, done);

        // Track predecessors
        if (!_predecessors.ContainsKey(nextStateKey))
        {
            _predecessors[nextStateKey] = new List<(string, int)>();
        }
        var pred = (stateKey, actionIndex);
        if (!_predecessors[nextStateKey].Contains(pred))
        {
            _predecessors[nextStateKey].Add(pred);
        }

        // Compute priority (TD error)
        T currentQ = _qTable[stateKey][actionIndex];
        T delta = NumOps.Subtract(ModelTarget(stateKey, actionIndex), currentQ);
        double priority = Math.Abs(NumOps.ToDouble(delta));

        // Add to priority queue if above threshold
        if (priority > _options.PriorityThreshold)
        {
            _priorityQueue.Add((priority, stateKey, actionIndex));
        }

        // Planning: process high-priority updates
        int plannedUpdates = 0;
        while (_priorityQueue.Count > 0 && plannedUpdates < _options.PlanningSteps)
        {
            // Store Min value once to avoid double access
            var highestPriority = _priorityQueue.Min;
            _priorityQueue.Remove(highestPriority);
            var (p, s, a) = highestPriority;

            if (_model.ContainsKey(s) && _model[s].ContainsKey(a))
            {
                // Update Q-value (one entry per sweep step; later steps read what it wrote)
                _qTable[s][a] = RLTensorOps.TdStep(NumOps, _qTable[s][a], ModelTarget(s, a), LearningRate);

                // Update predecessors
                if (_predecessors.ContainsKey(s))
                {
                    foreach (var (predState, predAction) in _predecessors[s])
                    {
                        if (_model.ContainsKey(predState) && _model[predState].ContainsKey(predAction))
                        {
                            double predPriority = PredecessorPriority(predState, predAction);

                            if (predPriority > _options.PriorityThreshold)
                            {
                                _priorityQueue.Add((predPriority, predState, predAction));
                            }
                        }
                    }
                }
            }

            plannedUpdates++;
        }

        if (done)
        {
            _epsilon = Math.Max(_options.EpsilonEnd, _epsilon * _options.EpsilonDecay);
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
            for (int a = 0; a < _options.ActionSize; a++)
            {
                _qTable[stateKey][a] = NumOps.Zero;
            }
        }
    }

    private string GetStateKey(Vector<T> state) => string.Join(",", Enumerable.Range(0, state.Length).Select(i => NumOps.ToDouble(state[i]).ToString("F4", System.Globalization.CultureInfo.InvariantCulture)));
    /// <summary>Priority |E[r + gamma * max Q(s')] - Q(s,a)| of one predecessor entry.</summary>
    private double PredecessorPriority(string predState, int predAction)
    {
        T predDelta = NumOps.Subtract(ModelTarget(predState, predAction), _qTable[predState][predAction]);
        return Math.Abs(NumOps.ToDouble(predDelta));
    }

    /// <summary>
    /// Adds one transition to the maximum-likelihood model of Moore &amp; Atkeson (1993): how often each outcome followed the
    /// state and action, and the mean reward it brought. Call it before <c>_model</c> takes the transition over.
    /// </summary>
    private void CountOutcome(string state, int action, string nextState, T reward, bool done)
    {
        if (!_outcomes.TryGetValue(state, out var actions))
        {
            _outcomes[state] = actions = new Dictionary<int, List<(string nextState, bool done, int count, T reward)>>();
        }

        if (!actions.TryGetValue(action, out var seen))
        {
            actions[action] = seen = new List<(string nextState, bool done, int count, T reward)>();
            // An agent saved before the counts existed knows one outcome
            if (_model.TryGetValue(state, out var saved) && saved.TryGetValue(action, out var last))
            {
                seen.Add((last.nextState, last.done, 1, last.reward));
            }
        }

        int at = seen.FindIndex(outcome => outcome.done == done && outcome.nextState == nextState);
        if (at < 0)
        {
            seen.Add((nextState, done, 1, reward));
            return;
        }

        int count = seen[at].count + 1;
        T change = NumOps.Divide(NumOps.Subtract(reward, seen[at].reward), NumOps.FromDouble(count));
        seen[at] = (nextState, done, count, NumOps.Add(seen[at].reward, change));
    }

    /// <summary>
    /// The value the model expects of a state and action: r + gamma * max Q(s') averaged over the outcomes seen, each weighted
    /// by its share. With one outcome, as in a deterministic world, it is that outcome's value.
    /// </summary>
    [AiDotNet.Attributes.ScalarKernel("Averages the few outcomes of one state and action.")]
    private T ModelTarget(string state, int action)
    {
        if (!(_outcomes.TryGetValue(state, out var actions) && actions.TryGetValue(action, out var seen)))
        {
            var (nextState, reward, done) = _model[state][action];
            return OutcomeTarget(nextState, reward, done);
        }

        if (seen.Count == 1) return OutcomeTarget(seen[0].nextState, seen[0].reward, seen[0].done);

        double total = seen.Sum(outcome => (double)outcome.count);
        T expected = NumOps.Zero;
        foreach (var outcome in seen)
        {
            T target = OutcomeTarget(outcome.nextState, outcome.reward, outcome.done);
            expected = NumOps.Add(expected, NumOps.Multiply(NumOps.FromDouble(outcome.count / total), target));
        }

        return expected;
    }

    // A terminal outcome does not bootstrap.
    private T OutcomeTarget(string nextState, T reward, bool done)
        => done ? reward : RLTensorOps.BootstrapTarget(NumOps, reward, DiscountFactor, GetMaxQValue(nextState));

    /// <inheritdoc />
    protected override void RegisterState(AiDotNet.Models.ModelStateRegistry<T> state)
    {
        base.RegisterState(state);
        // Without this a file from before the counts existed would leave the counts of what the agent learned earlier
        state.ResetWhenAbsent("PrioritizedSweepingAgent._outcomes", () => _outcomes.Clear());
    }

    private int GetGreedyAction(string stateKey)
    {
        // Sutton & Barto §2.3: when all action-values are tied (the case for
        // every unvisited state with a zero-init Q-table), default argmax
        // collapses to action 0 — a degenerate policy that emits the same
        // action for every unseen state. Track whether any inequality was
        // observed; if not, fall through to HashStateToAction so the policy
        // is at least state-distinguishable without injecting non-determinism.
        var qRow = RLTensorOps.Row(_qTable[stateKey], _options.ActionSize);
        int best = RLTensorOps.ArgMax(qRow);
        bool allEqual = RLTensorOps.AllEqual(qRow, NumOps);
        if (allEqual)
            best = HashStateToAction(stateKey, _options.ActionSize);
        return best;
    }
    private T GetMaxQValue(string stateKey) { if (!_qTable.ContainsKey(stateKey)) return NumOps.Zero; T max = RLTensorOps.Max(RLTensorOps.Row(_qTable[stateKey], _options.ActionSize)); return max; }
    private int ArgMax(Vector<T> values) { int maxIndex = RLTensorOps.ArgMax(values); return maxIndex; }

    /// <inheritdoc />
    public override Dictionary<string, T> GetMetrics() => new Dictionary<string, T> { ["states_visited"] = NumOps.FromDouble(_qTable.Count), ["model_size"] = NumOps.FromDouble(_model.Count), ["queue_size"] = NumOps.FromDouble(_priorityQueue.Count), ["epsilon"] = NumOps.FromDouble(_epsilon) };
    /// <inheritdoc />
    public override void ResetEpisode() { }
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
