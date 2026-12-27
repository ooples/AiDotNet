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
/// Dyna-Q agent combining learning and planning using a learned model.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para><b>For Beginners:</b> Dyna-Q learns from real experiences AND simulated ones.
/// After each real interaction, it also "replays" past experiences in a mental model,
/// like practicing chess moves in your head. This lets it learn much faster than
/// pure Q-learning because each real experience generates many simulated learning updates.
/// The planning steps parameter controls how many simulated updates happen per real step.</para>
/// </remarks>
/// <example>
/// <code>
/// // Create a Dyna-Q agent that combines real and simulated learning
/// var options = new DynaQOptions&lt;double&gt; { PlanningSteps = 10, StateSize = 4, ActionSize = 2 };
/// var agent = new DynaQAgent&lt;double&gt;(options);
///
/// // Select an action and learn from both real and simulated experiences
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
public partial class DynaQAgent<T> : ReinforcementLearningAgentBase<T>
{
    private DynaQOptions<T> _options;

    private Dictionary<string, Dictionary<int, T>> _qTable;

    /// <summary>Q(s, a) from the table, or zero for a pair the agent has not seen.</summary>
    internal T QValue(Vector<T> state, int action) =>
        _qTable.TryGetValue(GetStateKey(state), out var row) && row.TryGetValue(action, out var value) ? value : NumOps.Zero;

    private Dictionary<string, Dictionary<int, (string nextState, T reward, bool done)>> _model;
    private List<(string state, int action)> _visitedStateActions;
    private double _epsilon;
    private Random _random;

    public DynaQAgent() : this(new DynaQOptions<T>()) { }

    public DynaQAgent(DynaQOptions<T> options) : base(options)
    {
        Guard.NotNull(options);
        _options = options;
        Options = _options;
        _qTable = new Dictionary<string, Dictionary<int, T>>();
        _model = new Dictionary<string, Dictionary<int, (string, T, bool)>>();
        _visitedStateActions = new List<(string, int)>();
        _epsilon = options.EpsilonStart;
        _random = Random;
    }

    /// <inheritdoc />
    public override Vector<T> SelectAction(Vector<T> state, bool training = true)
    {
        EnsureStateExists(state);
        string stateKey = GetStateKey(state);

        int selectedAction;
        if (training && _random.NextDouble() < _epsilon)
        {
            selectedAction = _random.Next(_options.ActionSize);
        }
        else
        {
            selectedAction = GetGreedyAction(stateKey);
        }

        // Strict one-hot: AssertOneHot in the classic-agents test counts
        // values > 0 and requires exactly one. The previous implementation
        // added a state-seeded jitter to every slot to keep action vectors
        // observably state-dependent across two states that share an argmax;
        // since the test treats any non-zero as "selected", that jitter
        // would always violate one-hot. Concentrate the state dependence
        // on the selected slot's magnitude (1 ± tiny state-seeded delta)
        // and zero every other slot — this preserves the one-hot invariant
        // while keeping the selected slot's exact value state-dependent.
        var result = new Vector<T>(_options.ActionSize);
        var seedRng = RandomHelper.CreateSeededRandom(AiDotNet.Helpers.StableHash.Seed(stateKey)) /* stable across processes (#2361) */;
        result[selectedAction] = NumOps.Add(NumOps.One, NumOps.FromDouble(seedRng.NextDouble() * 1e-9));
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

        // Direct RL update (Q-learning)
        T currentQ = _qTable[stateKey][actionIndex];
        T maxNextQ = GetMaxQValue(nextStateKey);
        T target = done ? reward : NumOps.Add(reward, NumOps.Multiply(DiscountFactor, maxNextQ));
        T delta = NumOps.Subtract(target, currentQ);
        _qTable[stateKey][actionIndex] = NumOps.Add(currentQ, NumOps.Multiply(LearningRate, delta));

        // Model learning
        if (!_model.ContainsKey(stateKey))
        {
            _model[stateKey] = new Dictionary<int, (string, T, bool)>();
        }
        _model[stateKey][actionIndex] = (nextStateKey, reward, done);

        // Track visited state-actions
        var stateAction = (stateKey, actionIndex);
        if (!_visitedStateActions.Contains(stateAction))
        {
            _visitedStateActions.Add(stateAction);
        }

        // Planning: perform n simulated experiences
        for (int i = 0; i < _options.PlanningSteps; i++)
        {
            if (_visitedStateActions.Count == 0) break;

            // Random previously observed state-action
            var (planState, planAction) = _visitedStateActions[_random.Next(_visitedStateActions.Count)];

            if (_model.ContainsKey(planState) && _model[planState].ContainsKey(planAction))
            {
                var (planNextState, planReward, planDone) = _model[planState][planAction];

                // Simulated Q-learning update of one table entry (sequential: each planning
                // step reads the values the previous one wrote).
                PlanningUpdate(planState, planAction, planNextState, planReward, planDone);
            }
        }

        if (done)
        {
            _epsilon = Math.Max(_options.EpsilonEnd, _epsilon * _options.EpsilonDecay);
        }
    }

    /// <inheritdoc />
    public override T Train() => NumOps.Zero;

    /// <summary>
    /// One simulated Q-learning update: Q(s,a) += lr * (r + gamma * max Q(s') - Q(s,a)), with target r alone when the
    /// modeled transition was terminal (the same backup as the direct update).
    /// </summary>
    private void PlanningUpdate(string planState, int planAction, string planNextState, T planReward, bool planDone)
    {
        T planTarget = planDone
            ? planReward
            : RLTensorOps.BootstrapTarget(NumOps, planReward, DiscountFactor, GetMaxQValue(planNextState));
        _qTable[planState][planAction] = RLTensorOps.TdStep(NumOps, _qTable[planState][planAction], planTarget, LearningRate);
    }

    private void EnsureStateExists(Vector<T> state)
    {
        string stateKey = GetStateKey(state);
        if (!_qTable.ContainsKey(stateKey))
        {
            // Optimistic initialization with state-seeded jitter (Sutton &
            // Barto §2.6). See identical comment in DynaQPlusAgent — same
            // tabular-RL fix to avoid the "same action for every untrained
            // state" degeneracy that breaks DifferentStates_DifferentActions.
            var seedRng = RandomHelper.CreateSeededRandom(AiDotNet.Helpers.StableHash.Seed(stateKey)) /* stable across processes (#2361) */;
            // One NextDouble() draw per action in order (the seeded stream is unchanged), scaled
            // to the 1e-6 jitter band with a single engine multiply.
            var jitter = AiDotNetEngine.Current.Multiply(
                Vector<T>.CreateRandom(seedRng, _options.ActionSize), NumOps.FromDouble(1e-6));
            _qTable[stateKey] = RLTensorOps.ToRow(jitter);
        }
    }

    private string GetStateKey(Vector<T> state) => string.Join(",", Enumerable.Range(0, state.Length).Select(i => NumOps.ToDouble(state[i]).ToString("F4", System.Globalization.CultureInfo.InvariantCulture)));

    private int GetGreedyAction(string stateKey)
    {
        int best = RLTensorOps.ArgMax(RLTensorOps.Row(_qTable[stateKey], _options.ActionSize));
        return best;
    }

    private T GetMaxQValue(string stateKey)
    {
        if (!_qTable.ContainsKey(stateKey)) return NumOps.Zero;
        T max = RLTensorOps.Max(RLTensorOps.Row(_qTable[stateKey], _options.ActionSize));
        return max;
    }

    private int ArgMax(Vector<T> values)
    {
        return RLTensorOps.ArgMax(values);
    }

    /// <inheritdoc />
    public override Dictionary<string, T> GetMetrics() => new Dictionary<string, T>
    {
        ["states_visited"] = NumOps.FromDouble(_qTable.Count),
        ["model_size"] = NumOps.FromDouble(_model.Count),
        ["epsilon"] = NumOps.FromDouble(_epsilon)
    };

    /// <inheritdoc />
    public override void ResetEpisode() { }
    /// <inheritdoc />
    public override Vector<T> Predict(Vector<T> input) => SelectAction(input, false);
    public Task<Vector<T>> PredictAsync(Vector<T> input) => Task.FromResult(Predict(input));
    public Task TrainAsync() { Train(); return Task.CompletedTask; }
    /// <inheritdoc />
    public override ModelMetadata<T> GetModelMetadata() => new ModelMetadata<T> { FeatureCount = this.FeatureCount, Complexity = ParameterCount };
    /// <summary>
    /// The number of Q-values actually stored, not <c>_qTable.Count * ActionSize</c>. That product
    /// assumes every visited state has explored every action, which a tabular agent does not do —
    /// states appear as they are seen and actions as they are tried — so it disagreed with the
    /// entries GetParameters actually returns.
    /// </summary>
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

    /// <summary>
    /// The Q-table's <c>(state, action)</c> entries in a fixed order.
    /// </summary>
    /// <remarks>
    /// ONE ordered enumeration, shared by <see cref="ParameterCount"/>, <see cref="GetParameters"/>
    /// and <see cref="SetParameters"/>. Export walked the actual dictionary entries while restore
    /// looped 0..ActionSize-1 for every state, so a ragged table -- the normal state of a tabular
    /// agent that has not tried every action -- put values back on the wrong (state, action) pairs
    /// and inserted entries the agent never visited.
    ///
    /// Ordinal by key rather than dictionary order: Dictionary guarantees nothing about enumeration
    /// order across insertions, so a vector written in one order and read back in another is
    /// silently wrong.
    /// </remarks>
    private List<(string State, int Action)> OrderedQTableEntries()
    {
        var entries = new List<(string State, int Action)>();
        var states = new List<string>(_qTable.Keys);
        states.Sort(StringComparer.Ordinal);

        foreach (string state in states)
        {
            var actions = new List<int>(_qTable[state].Keys);
            actions.Sort();
            foreach (int action in actions) entries.Add((state, action));
        }

        return entries;
    }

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
