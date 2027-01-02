using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.LinearAlgebra;
using AiDotNet.Models;
using AiDotNet.Models.Options;
using Newtonsoft.Json;

namespace AiDotNet.ReinforcementLearning.Agents.MonteCarlo;

/// <summary>
/// Off-Policy Monte Carlo Control agent with weighted importance sampling.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>Off-Policy MC uses importance sampling to learn an optimal policy (target)
/// while following a different exploratory policy (behavior).</para>
/// <para><b>For Beginners:</b> Off-policy MC learns the best strategy by watching someone
/// else play (the behavior policy), then correcting for the difference using importance
/// sampling weights. This is like learning optimal chess strategy by studying games played
/// by beginners, adjusting for their suboptimal moves. The advantage is you can reuse old
/// data collected under any policy, but importance sampling can introduce high variance.</para>
/// </remarks>
/// <example>
/// <code>
/// // Create an off-policy Monte Carlo agent with importance sampling
/// var options = new OffPolicyMonteCarloOptions&lt;double&gt; { StateSize = 4, ActionSize = 2 };
/// var agent = new OffPolicyMonteCarloAgent&lt;double&gt;(options);
///
/// // Select an action using the behavior policy
/// var state = new Vector&lt;double&gt;(new double[] { 0.5, -0.3, 1.0, 0.2 });
/// var action = agent.SelectAction(state);
/// </code>
/// </example>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.ReinforcementLearningAgent)]
[ModelTask(ModelTask.Classification)]
[ModelComplexity(ModelComplexity.Low)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("Reinforcement Learning: An Introduction",
    "https://incompleteideas.net/book/the-book-2nd.html",
    Year = 2018,
    Authors = "Sutton, R. S. & Barto, A. G.")]
public partial class OffPolicyMonteCarloAgent<T> : ReinforcementLearningAgentBase<T>
{
    private OffPolicyMonteCarloOptions<T> _options;

    private Dictionary<string, Dictionary<int, T>> _qTable;
    private Dictionary<string, Dictionary<int, T>> _cTable;  // Cumulative weights
    private List<(Vector<T> state, int action, T reward)> _episode;
    private Random _random;

    /// <summary>
    /// Initializes a new instance with default settings.
    /// </summary>
    public OffPolicyMonteCarloAgent()
        : this(new OffPolicyMonteCarloOptions<T> { StateSize = 4, ActionSize = 2 })
    {
    }

    public OffPolicyMonteCarloAgent(OffPolicyMonteCarloOptions<T> options)
        : base(options)
    {
        if (options == null)
        {
            throw new ArgumentNullException(nameof(options));
        }

        _options = options;
        Options = _options;
        _qTable = new Dictionary<string, Dictionary<int, T>>();
        _cTable = new Dictionary<string, Dictionary<int, T>>();
        _episode = new List<(Vector<T>, int, T)>();
        _random = Random;
    }

    /// <inheritdoc />
    public override Vector<T> SelectAction(Vector<T> state, bool training = true)
    {
        EnsureStateExists(state);
        string stateKey = GetStateKey(state);

        int selectedAction;

        if (training && _random.NextDouble() < _options.BehaviorEpsilon)
        {
            // Behavior policy: epsilon-greedy exploration
            selectedAction = _random.Next(_options.ActionSize);
        }
        else
        {
            // Target policy: greedy with Sutton & Barto §2.3 tie-break.
            // Routed through SelectGreedyActionForStateKey so SelectAction
            // and GetGreedyAction stay perfectly consistent — a mismatch
            // there silently truncated importance-sampling episodes in
            // UpdateFromEpisode (the greedy gate would break out even when
            // behaviour matched the target policy under the equal-Q case).
            selectedAction = SelectGreedyActionForStateKey(stateKey);
        }

        var result = new Vector<T>(_options.ActionSize);
        result[selectedAction] = NumOps.One;
        return result;
    }

    /// <inheritdoc />
    public override void StoreExperience(Vector<T> state, Vector<T> action, T reward, Vector<T> nextState, bool done)
    {
        int actionIndex = ArgMax(action);
        _episode.Add((state, actionIndex, reward));

        if (done)
        {
            UpdateFromEpisode();
            _episode.Clear();
        }
    }

    /// <inheritdoc />
    public override T Train()
    {
        // Training happens during episode completion in StoreExperience
        return NumOps.Zero;
    }

    private void UpdateFromEpisode()
    {
        int episodeCount = _episode.Count;
        int actionSize = _options.ActionSize;
        if (episodeCount == 0 || actionSize <= 0)
        {
            return;
        }

        // Collect state keys and episode rewards, then bulk-cast rewards and visited Q/C rows via Engine.
        var episodeKeys = new string[episodeCount];
        var rewardValues = new T[episodeCount];
        var uniqueKeys = new List<string>();
        var keyToRow = new Dictionary<string, int>();

        for (int t = 0; t < episodeCount; t++)
        {
            var (state, _, reward) = _episode[t];
            EnsureStateExists(state);
            string stateKey = GetStateKey(state);
            episodeKeys[t] = stateKey;
            rewardValues[t] = reward;
            if (!keyToRow.ContainsKey(stateKey))
            {
                keyToRow[stateKey] = uniqueKeys.Count;
                uniqueKeys.Add(stateKey);
            }
        }

        int uniqueCount = uniqueKeys.Count;
        int tableElements = uniqueCount * actionSize;
        var qRaw = new T[tableElements];
        var cRaw = new T[tableElements];
        for (int u = 0; u < uniqueCount; u++)
        {
            var qRow = _qTable[uniqueKeys[u]];
            var cRow = _cTable[uniqueKeys[u]];
            int rowBase = u * actionSize;
            for (int a = 0; a < actionSize; a++)
            {
                qRaw[rowBase + a] = qRow[a];
                cRaw[rowBase + a] = cRow[a];
            }
        }

        var engine = AiDotNetEngine.Current;
        using var rewardsTensor = engine.TensorCast<T, double>(new Tensor<T>(rewardValues, new[] { episodeCount }));
        using var qDoubleTensor = engine.TensorCast<T, double>(new Tensor<T>(qRaw, new[] { tableElements }));
        using var cDoubleTensor = engine.TensorCast<T, double>(new Tensor<T>(cRaw, new[] { tableElements }));

        var rewardsDouble = rewardsTensor.ToArray();
        var qDouble = qDoubleTensor.ToArray();
        var cDouble = cDoubleTensor.ToArray();

        double gamma = NumOps.ToDouble(DiscountFactor);
        double behaviorProb = (1.0 - _options.BehaviorEpsilon) + (_options.BehaviorEpsilon / actionSize);
        double gReturn = 0.0;
        double weight = 1.0;

        // Process episode backward for weighted importance sampling
        for (int t = episodeCount - 1; t >= 0; t--)
        {
            gReturn = rewardsDouble[t] + gamma * gReturn;

            string stateKey = episodeKeys[t];
            int row = keyToRow[stateKey];
            int action = _episode[t].action;
            int rowBase = row * actionSize;
            int cell = rowBase + action;

            // Update cumulative weight
            cDouble[cell] += weight;

            // Weighted importance sampling update: Q(S,A) ← Q(S,A) + (W/C(S,A)) * (G - Q(S,A))
            double currentQ = qDouble[cell];
            qDouble[cell] = currentQ + (weight / cDouble[cell]) * (gReturn - currentQ);

            // Greedy action according to target policy (exact Sutton & Barto §2.3 tie-break)
            int greedyAction = 0;
            double bestVal = qDouble[rowBase];
            bool allEqual = true;
            for (int a = 1; a < actionSize; a++)
            {
                double val = qDouble[rowBase + a];
                if (val != bestVal)
                {
                    allEqual = false;
                }

                if (val > bestVal)
                {
                    bestVal = val;
                    greedyAction = a;
                }
            }

            if (allEqual)
            {
                greedyAction = (StableFnv1aHash(stateKey) & int.MaxValue) % actionSize;
            }

            // If behavior action != target action, break (importance sampling ratio becomes 0)
            if (action != greedyAction)
            {
                break;
            }

            // Update importance sampling ratio: π(a|s) / b(a|s)
            weight /= behaviorProb;
        }

        // Bulk-cast updated Q and C rows back to T once.
        using var qUpdatedTensor = engine.TensorCast<double, T>(new Tensor<double>(qDouble, new[] { tableElements }));
        using var cUpdatedTensor = engine.TensorCast<double, T>(new Tensor<double>(cDouble, new[] { tableElements }));
        var qUpdated = qUpdatedTensor.ToArray();
        var cUpdated = cUpdatedTensor.ToArray();

        for (int u = 0; u < uniqueCount; u++)
        {
            var qRow = _qTable[uniqueKeys[u]];
            var cRow = _cTable[uniqueKeys[u]];
            int rowBase = u * actionSize;
            for (int a = 0; a < actionSize; a++)
            {
                qRow[a] = qUpdated[rowBase + a];
                cRow[a] = cUpdated[rowBase + a];
            }
        }
    }

    private int GetGreedyAction(Vector<T> state)
    {
        EnsureStateExists(state);
        return SelectGreedyActionForStateKey(GetStateKey(state));
    }

    /// <summary>
    /// Shared greedy-with-tie-break selector used by both <see cref="SelectAction"/>
    /// and <see cref="GetGreedyAction"/>. Tie-broken by a deterministic FNV-1a
    /// hash of <paramref name="stateKey"/> so the choice is stable across
    /// process runs, .NET versions, and 32-bit/64-bit hosts — string.GetHashCode()
    /// is randomized in .NET Core+ and would make UpdateFromEpisode's
    /// behaviour-equals-target check non-reproducible.
    /// </summary>
    private int SelectGreedyActionForStateKey(string stateKey)
    {
        var qRow = RLTensorOps.Row(_qTable[stateKey], _options.ActionSize);
        int greedyAction = RLTensorOps.ArgMax(qRow);
        bool allEqual = RLTensorOps.AllEqual(qRow, NumOps);

        if (allEqual)
        {
            greedyAction = (StableFnv1aHash(stateKey) & int.MaxValue) % _options.ActionSize;
        }

        return greedyAction;
    }

    /// <summary>
    /// Deterministic 32-bit FNV-1a hash. Stable across process runs and
    /// .NET versions, unlike <see cref="string.GetHashCode()"/> which is
    /// randomized per-process in .NET Core+ (documented at
    /// https://learn.microsoft.com/dotnet/api/system.string.gethashcode).
    /// Used here for tie-breaking on all-equal Q-values so the policy
    /// stays reproducible across processes.
    /// </summary>
    private static int StableFnv1aHash(string s)
    {
        const uint FnvOffsetBasis = 2166136261;
        const uint FnvPrime = 16777619;
        uint hash = FnvOffsetBasis;
        for (int i = 0; i < s.Length; i++)
        {
            hash ^= s[i];
            hash *= FnvPrime;
        }
        return unchecked((int)hash);
    }

    private void EnsureStateExists(Vector<T> state)
    {
        string stateKey = GetStateKey(state);

        if (!_qTable.ContainsKey(stateKey))
        {
            _qTable[stateKey] = new Dictionary<int, T>();
            _cTable[stateKey] = new Dictionary<int, T>();

            for (int a = 0; a < _options.ActionSize; a++)
            {
                _qTable[stateKey][a] = NumOps.Zero;
                _cTable[stateKey][a] = NumOps.Zero;
            }
        }
    }

    private string GetStateKey(Vector<T> state)
    {
        return string.Join(",", Enumerable.Range(0, state.Length).Select(i => NumOps.ToDouble(state[i]).ToString("F4")));
    }

    private int ArgMax(Vector<T> values)
    {
        return RLTensorOps.ArgMax(values);
    }

    /// <inheritdoc />
    public override Dictionary<string, T> GetMetrics()
    {
        return new Dictionary<string, T>
        {
            ["states_visited"] = NumOps.FromDouble(_qTable.Count),
            ["episode_length"] = NumOps.FromDouble(_episode.Count)
        };
    }

    /// <inheritdoc />
    public override void ResetEpisode()
    {
        _episode.Clear();
    }

    /// <inheritdoc />
    public override Vector<T> Predict(Vector<T> input)
    {
        return SelectAction(input, training: false);
    }

    public Task<Vector<T>> PredictAsync(Vector<T> input)
    {
        return Task.FromResult(Predict(input));
    }

    public Task TrainAsync()
    {
        Train();
        return Task.CompletedTask;
    }

    /// <inheritdoc />
    public override ModelMetadata<T> GetModelMetadata()
    {
        return new ModelMetadata<T>
        {
        };
    }

    /// <summary>
    /// The number of Q-values actually stored, not <c>_qTable.Count * ActionSize</c>. That product
    /// assumes every visited state has explored every action, which a tabular agent does not do --
    /// states appear as they are seen and actions as they are tried.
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
    public override int FeatureCount => _options.ActionSize;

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
