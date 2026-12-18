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
        T maxNextQ = GetMaxQValue(nextStateKey);
        T target = done ? reward : NumOps.Add(reward, NumOps.Multiply(DiscountFactor, maxNextQ));
        T delta = NumOps.Subtract(target, currentQ);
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
                var (nextS, r, d) = _model[s][a];

                // Update Q-value (one entry per sweep step; later steps read what it wrote)
                // A terminal modeled transition does not bootstrap (the same backup as the direct update).
                T t = d ? r : RLTensorOps.BootstrapTarget(NumOps, r, DiscountFactor, GetMaxQValue(nextS));
                _qTable[s][a] = RLTensorOps.TdStep(NumOps, _qTable[s][a], t, LearningRate);

                // Update predecessors
                if (_predecessors.ContainsKey(s))
                {
                    foreach (var (predState, predAction) in _predecessors[s])
                    {
                        if (_model.ContainsKey(predState) && _model[predState].ContainsKey(predAction))
                        {
                            var (predNextState, predReward, predDone) = _model[predState][predAction];
                            double predPriority = PredecessorPriority(predState, predAction, predNextState, predReward, predDone);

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

    private string GetStateKey(Vector<T> state) => string.Join(",", Enumerable.Range(0, state.Length).Select(i => NumOps.ToDouble(state[i]).ToString("F4")));
    /// <summary>Priority |r + gamma * max Q(s') - Q(s,a)| of one predecessor entry.</summary>
    private double PredecessorPriority(string predState, int predAction, string predNextState, T predReward, bool predDone)
    {
        T predTarget = predDone
            ? predReward
            : RLTensorOps.BootstrapTarget(NumOps, predReward, DiscountFactor, GetMaxQValue(predNextState));
        T predDelta = NumOps.Subtract(predTarget, _qTable[predState][predAction]);
        return Math.Abs(NumOps.ToDouble(predDelta));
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
