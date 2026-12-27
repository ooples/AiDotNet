using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.LinearAlgebra;
using AiDotNet.Models;
using AiDotNet.Models.Options;
using Newtonsoft.Json;

namespace AiDotNet.ReinforcementLearning.Agents.MonteCarlo;

/// <summary>
/// Monte Carlo Exploring Starts agent for reinforcement learning.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>Monte Carlo ES ensures exploration by starting each episode from a randomly
/// chosen state-action pair, then following the greedy policy thereafter.</para>
/// <para><b>For Beginners:</b> Exploring Starts solves the exploration problem by guaranteeing
/// every state-action pair has a chance of being the starting point. After the random start,
/// the agent acts greedily (always picks the best known action). This ensures all state-action
/// pairs are eventually tried, which is required for convergence. The downside is that random
/// starts may not be possible in all real-world environments.</para>
/// </remarks>
/// <example>
/// <code>
/// // Create a Monte Carlo Exploring Starts agent
/// var options = new MonteCarloExploringStartsOptions&lt;double&gt; { StateSize = 4, ActionSize = 2 };
/// var agent = new MonteCarloExploringStartsAgent&lt;double&gt;(options);
///
/// // Select an action (random on first step, greedy thereafter)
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
public partial class MonteCarloExploringStartsAgent<T> : ReinforcementLearningAgentBase<T>
{
    private MonteCarloExploringStartsOptions<T> _options;

    private Dictionary<string, Dictionary<int, T>> _qTable;
    private Dictionary<string, Dictionary<int, List<T>>> _returns;
    [AiDotNet.Attributes.Scratch]
    private readonly ReturnAverages<T> _averages = new();
    private List<(Vector<T> state, int action, T reward)> _episode;
    private bool _isFirstAction;
    private Random _random;

    /// <summary>
    /// Initializes a new instance with default settings.
    /// </summary>
    public MonteCarloExploringStartsAgent()
        : this(new MonteCarloExploringStartsOptions<T> { StateSize = 4, ActionSize = 2 })
    {
    }

    public MonteCarloExploringStartsAgent(MonteCarloExploringStartsOptions<T> options)
        : base(options)
    {
        if (options == null)
        {
            throw new ArgumentNullException(nameof(options));
        }

        _options = options;
        Options = _options;
        _qTable = new Dictionary<string, Dictionary<int, T>>();
        _returns = new Dictionary<string, Dictionary<int, List<T>>>();
        _episode = new List<(Vector<T>, int, T)>();
        _isFirstAction = true;
        _random = Random;
    }

    /// <inheritdoc />
    public override Vector<T> SelectAction(Vector<T> state, bool training = true)
    {
        if (_isFirstAction && training)
        {
            // Exploring start: random action for first step
            _isFirstAction = false;
            int randomAction = _random.Next(_options.ActionSize);
            var action = new Vector<T>(_options.ActionSize);
            action[randomAction] = NumOps.One;
            return action;
        }

        // Greedy action selection with Sutton & Barto §2.3 tie-break. On
        // a fresh state where all Q(s, ·) are still at zero init, every
        // action ties and a naive "pick index 0" rule produces a
        // degenerate constant policy that maps every state to action 0.
        // Hash the state key when all Q-values are equal so distinct
        // unvisited states get distinct initial choices.
        EnsureStateExists(state);
        string stateKey = GetStateKey(state);

        var qValues = RLTensorOps.Row(_qTable[stateKey], _options.ActionSize);
        int bestAction = RLTensorOps.ArgMax(qValues);
        bool allEqual = RLTensorOps.AllEqual(qValues, NumOps);

        if (allEqual)
        {
            // string.GetHashCode is randomized per-process in .NET Core+
            // and would silently change the tie-broken action across runs
            // / platforms / 32-bit-vs-64-bit hosts. Use the inherited
            // stable SHA1-based HashStateToAction helper so the policy
            // stays reproducible.
            bestAction = HashStateToAction(stateKey, _options.ActionSize);
        }

        var result = new Vector<T>(_options.ActionSize);
        result[bestAction] = NumOps.One;
        return result;
    }

    /// <inheritdoc />
    /// <remarks>
    /// A truncated (time-limit) episode ends as well, but its successor keeps its value: the discounted value is added to the last reward,
    /// so every pending return carries it.
    /// Monte Carlo learns from complete returns; the current estimate of the greedy policy stands in for the part that was cut off.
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
        int actionIndex = ArgMax(action);
        _episode.Add((state, actionIndex, reward));

        if (done)
        {
            UpdateFromEpisode();
            _episode.Clear();
            _isFirstAction = true;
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
        T G = NumOps.Zero;
        // First-visit MC (Sutton & Barto 2018, Figures 5.1 / 5.4 / 5.6): a pair's return is the
        // one that follows its EARLIEST occurrence in the episode. A backward scan with a "seen"
        // set would keep the LATEST occurrence instead, so record each pair's first index up front.
        var firstVisit = new Dictionary<string, int>();
        for (int step = 0; step < _episode.Count; step++)
        {
            string pairKey = $"{GetStateKey(_episode[step].state)}_{_episode[step].action}";
            if (!firstVisit.ContainsKey(pairKey))
            {
                firstVisit[pairKey] = step;
            }
        }

        // Process episode backward
        for (int t = _episode.Count - 1; t >= 0; t--)
        {
            var (state, action, reward) = _episode[t];
            G = NumOps.Add(reward, NumOps.Multiply(DiscountFactor, G));

            string stateKey = GetStateKey(state);
            string stateActionKey = $"{stateKey}_{action}";

            // First-visit MC: only update first occurrence
            if (firstVisit[stateActionKey] == t)
            {

                EnsureStateExists(state);
                if (!_returns.ContainsKey(stateKey))
                {
                    _returns[stateKey] = new Dictionary<int, List<T>>();
                }
                if (!_returns[stateKey].ContainsKey(action))
                {
                    _returns[stateKey][action] = new List<T>();
                }

                _returns[stateKey][action].Add(G);
                _qTable[stateKey][action] = ComputeAverage(_returns[stateKey][action]);
            }
        }
    }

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

    private string GetStateKey(Vector<T> state)
    {
        return string.Join(",", Enumerable.Range(0, state.Length).Select(i => NumOps.ToDouble(state[i]).ToString("F4", System.Globalization.CultureInfo.InvariantCulture)));
    }

    private T ComputeAverage(List<T> values)
    {
        if (values.Count == 0)
        {
            return NumOps.Zero;
        }

        return _averages.Of(values);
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
        _isFirstAction = true;
    }

    /// <inheritdoc />
    public override Vector<T> Predict(Vector<T> input)
    {
        // Serving must not consume the episode's exploring start. SelectAction already skips the
        // exploring-start branch whenever training is false, so clearing the flag here changed
        // nothing about THIS call -- all it did was silently cancel the random start of the episode
        // already in progress. Evaluating a partly trained agent mid-episode therefore degraded the
        // very exploration Monte Carlo ES relies on for convergence (Sutton and Barto, Monte Carlo
        // ES), which is an observation quietly mutating the model.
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
