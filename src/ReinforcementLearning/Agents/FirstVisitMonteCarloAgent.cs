using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.LinearAlgebra;
using AiDotNet.Models;
using AiDotNet.Models.Options;
using AiDotNet.Tensors.LinearAlgebra;
using Newtonsoft.Json;

using AiDotNet.ReinforcementLearning.Parameters;

namespace AiDotNet.ReinforcementLearning.Agents.MonteCarlo;

/// <summary>
/// First-Visit Monte Carlo agent for episodic tasks.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// First-Visit MC estimates value functions by averaging returns following
/// the first visit to each state in an episode.
/// </para>
/// <para><b>For Beginners:</b>
/// Monte Carlo methods learn from complete episodes. They wait until the
/// episode ends, then update Q-values based on the actual returns received.
///
/// Unlike TD methods (Q-Learning, SARSA), MC methods:
/// - **Wait for episode completion**: No bootstrapping
/// - **Use actual returns**: Not estimates
/// - **Model-free**: Don't need environment dynamics
/// - **First-visit**: Only count first occurrence of state-action
///
/// Perfect for: Episodic tasks (games with clear endings)
/// Not good for: Continuing tasks (no episode end)
///
/// Famous for: Foundation of RL, unbiased estimates
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Create a First-Visit Monte Carlo agent for episodic tasks
/// var options = new MonteCarloOptions&lt;double&gt; { StateSize = 4, ActionSize = 2 };
/// var agent = new FirstVisitMonteCarloAgent&lt;double&gt;(options);
///
/// // Select an action using epsilon-greedy over learned Q-values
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
public partial class FirstVisitMonteCarloAgent<T> : ReinforcementLearningAgentBase<T>, IGradientComputable<T, Vector<T>, Vector<T>>
{

    /// <inheritdoc />
    /// <remarks>The Q-table, padded to ActionSize per state and clamped to one row -- the same
    /// flattening this agent used to write by hand.</remarks>
    protected override void RegisterComponents()
    {
        RegisterParameterComponent(new QTableParameterSource<T>(_qTable, _options.ActionSize));
    }
    private MonteCarloOptions<T> _options;

    private Dictionary<string, Dictionary<int, T>> _qTable;
    private Dictionary<string, Dictionary<int, List<T>>> _returns;
    [AiDotNet.Attributes.Scratch]
    private readonly ReturnAverages<T> _averages = new();
    private List<(string state, int action, T reward)> _episode;
    private double _epsilon;
    private Random _random;

    /// <summary>
    /// Initializes a new instance with default settings.
    /// </summary>
    public FirstVisitMonteCarloAgent()
        : this(new MonteCarloOptions<T> { StateSize = 4, ActionSize = 2 })
    {
    }

    public FirstVisitMonteCarloAgent(MonteCarloOptions<T> options)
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
        _episode = new List<(string, int, T)>();
        _epsilon = _options.EpsilonStart;
        _random = Random;
    }

    /// <inheritdoc />
    public override Vector<T> SelectAction(Vector<T> state, bool training = true)
    {
        string stateKey = VectorToStateKey(state);

        int actionIndex;
        if (training && _random.NextDouble() < _epsilon)
        {
            actionIndex = _random.Next(_options.ActionSize);
        }
        else
        {
            actionIndex = GetBestAction(stateKey);
        }

        var action = new Vector<T>(_options.ActionSize);
        action[actionIndex] = NumOps.One;
        return action;
    }

    /// <inheritdoc />
    /// <remarks>
    /// A truncated (time-limit) episode ends as well, but its successor keeps its value: the discounted value is added to the last reward,
    /// so every pending return carries it.
    /// Monte Carlo learns from complete returns; the current estimate of the epsilon-greedy policy stands in for the part that was cut off.
    /// </remarks>
    public override void StoreExperience(Vector<T> state, Vector<T> action, T reward, Vector<T> nextState,
        bool terminated, bool truncated)
    {
        if (truncated && !terminated)
        {
            string nextStateKey = VectorToStateKey(nextState);
            EnsureStateExists(nextStateKey);
            reward = RLTensorOps.BootstrapTarget(NumOps, reward, DiscountFactor, RLTensorOps.EpsilonGreedyValue(RLTensorOps.Row(_qTable[nextStateKey], _options.ActionSize), _epsilon));
        }

        StoreExperience(state, action, reward, nextState, terminated || truncated);
    }

    /// <inheritdoc />
    public override void StoreExperience(Vector<T> state, Vector<T> action, T reward, Vector<T> nextState, bool done)
    {
        string stateKey = VectorToStateKey(state);
        int actionIndex = GetActionIndex(action);

        _episode.Add((stateKey, actionIndex, reward));

        if (done)
        {
            UpdateFromEpisode();
            _episode.Clear();
            _epsilon = Math.Max(_options.EpsilonEnd, _epsilon * _options.EpsilonDecay);
        }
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
            string pairKey = $"{_episode[step].state}:{_episode[step].action}";
            if (!firstVisit.ContainsKey(pairKey))
            {
                firstVisit[pairKey] = step;
            }
        }

        // Work backwards through episode
        for (int t = _episode.Count - 1; t >= 0; t--)
        {
            var (state, action, reward) = _episode[t];

            G = NumOps.Add(reward, NumOps.Multiply(DiscountFactor, G));

            string stateActionKey = $"{state}:{action}";

            // First-visit: only the earliest occurrence of the pair contributes its return
            if (firstVisit[stateActionKey] == t)
            {

                EnsureStateExists(state);
                if (!_returns.ContainsKey(state))
                {
                    _returns[state] = new Dictionary<int, List<T>>();
                }
                if (!_returns[state].ContainsKey(action))
                {
                    _returns[state][action] = new List<T>();
                }

                _returns[state][action].Add(G);

                // Update Q-value as average of returns
                _qTable[state][action] = ComputeAverage(_returns[state][action]);
            }
        }
    }

    private T ComputeAverage(List<T> values)
    {
        if (values.Count == 0)
        {
            return NumOps.Zero;
        }

        return _averages.Of(values);
    }

    /// <inheritdoc />
    public override T Train()
    {
        return NumOps.Zero;
    }

    private string VectorToStateKey(Vector<T> state)
    {
        var parts = new string[state.Length];
        for (int i = 0; i < state.Length; i++)
        {
            parts[i] = NumOps.ToDouble(state[i]).ToString("F8", System.Globalization.CultureInfo.InvariantCulture);
        }
        return string.Join(",", parts);
    }

    private int GetActionIndex(Vector<T> action)
    {
        return RLTensorOps.FirstPositiveIndex(action, NumOps.Zero);
    }

    private void EnsureStateExists(string stateKey)
    {
        if (!_qTable.ContainsKey(stateKey))
        {
            _qTable[stateKey] = new Dictionary<int, T>();
            for (int a = 0; a < _options.ActionSize; a++)
            {
                _qTable[stateKey][a] = NumOps.Zero;
            }
        }
    }

    private int GetBestAction(string stateKey)
    {
        EnsureStateExists(stateKey);
        var qValues = RLTensorOps.Row(_qTable[stateKey], _options.ActionSize);
        int bestAction = RLTensorOps.ArgMax(qValues);
        bool allEqual = RLTensorOps.AllEqual(qValues, NumOps);
        if (allEqual)
            bestAction = HashStateToAction(stateKey, _options.ActionSize);
        return bestAction;
    }

    /// <inheritdoc />
    public override void ResetEpisode()
    {
        _episode.Clear();
        base.ResetEpisode();
    }

    /// <inheritdoc />
    public override ModelMetadata<T> GetModelMetadata()
    {
        return new ModelMetadata<T>
        {
        };
    }

    /// <inheritdoc />
    public override int FeatureCount => _options.StateSize;

    /// <inheritdoc />
    public Vector<T> ComputeGradients(Vector<T> input, Vector<T> target, ILossFunction<T>? lossFunction = null)
    {
        // Returned GetParameters() -- the WEIGHTS -- where this interface promises
        // "gradients with respect to all model parameters". The vector length matches, so
        // nothing downstream could detect the substitution: ApplyGradients would subtract the
        // weights from themselves, and Elastic Weight Consolidation / Gradient Episodic Memory /
        // Memory Aware Synapses would build Fisher-information estimates out of parameter
        // magnitudes. A distributed trainer averaging these across workers was averaging
        // parameters and calling the result a gradient.
        //
        // This agent is tabular: it owns no network and its update is a value backup, not a
        // differentiable loss, so no parameter gradient exists here to return.
        throw new NotSupportedException(
            "FirstVisitMonteCarloAgent is a tabular agent whose update is a value backup rather than a "
            + "differentiable loss, so it has no parameter gradients for this interface to "
            + "return. Call Train() instead.");
    }

    /// <inheritdoc />
    public void ApplyGradients(Vector<T> gradients, T learningRate)
    {
        // An empty body silently accepted a gradient vector and did nothing with it, so a
        // caller applying gradients believed the update landed. Refusing is the honest
        // contract, and matches ComputeGradients above.
        throw new NotSupportedException(
            "FirstVisitMonteCarloAgent is a tabular agent and does not apply gradient updates. "
            + "Call Train() instead.");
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
