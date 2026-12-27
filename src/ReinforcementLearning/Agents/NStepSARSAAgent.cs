using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.LinearAlgebra;
using AiDotNet.Models;
using AiDotNet.Models.Options;
using AiDotNet.Tensors.LinearAlgebra;
using Newtonsoft.Json;

using AiDotNet.ReinforcementLearning.Parameters;

namespace AiDotNet.ReinforcementLearning.Agents.NStepSARSA;

/// <summary>
/// N-step SARSA agent using multi-step bootstrapping.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// N-step SARSA uses n-step returns that look ahead multiple steps before bootstrapping.
/// This provides a middle ground between TD (1-step) and Monte Carlo (full episode).
/// </para>
/// <para><b>For Beginners:</b>
/// Instead of updating based on just the next reward (1-step SARSA), n-step methods
/// look ahead n steps to get better return estimates before bootstrapping.
///
/// Update: G_t = r_t+1 + γr_t+2 + ... + γ^(n-1)r_t+n + γ^n Q(s_t+n, a_t+n)
///
/// Benefits:
/// - **Better credit assignment**: Propagates rewards faster than 1-step
/// - **Lower variance**: Than full Monte Carlo
/// - **Flexible**: Choose n to balance bias and variance
///
/// Common values: n=3 to n=10
/// Famous for: Sutton &amp; Barto's RL textbook, Chapter 7
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Create an n-step SARSA agent that looks 5 steps ahead
/// var options = new NStepSARSAOptions&lt;double&gt; { NSteps = 5, StateSize = 4, ActionSize = 2 };
/// var agent = new NStepSARSAAgent&lt;double&gt;(options);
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
public partial class NStepSARSAAgent<T> : ReinforcementLearningAgentBase<T>, IGradientComputable<T, Vector<T>, Vector<T>>
{

    /// <inheritdoc />
    /// <remarks>The Q-table, padded to ActionSize per state and clamped to one row -- the same
    /// flattening this agent used to write by hand.</remarks>
    protected override void RegisterComponents()
    {
        RegisterParameterComponent(new QTableParameterSource<T>(_qTable, _options.ActionSize));
    }
    private NStepSARSAOptions<T> _options;

    private Dictionary<string, Dictionary<int, T>> _qTable;

    /// <summary>Q(s, a) from the table, or zero for a pair the agent has not seen.</summary>
    internal T QValue(Vector<T> state, int action) =>
        _qTable.TryGetValue(VectorToStateKey(state), out var row) && row.TryGetValue(action, out var value) ? value : NumOps.Zero;

    private List<(string state, int action, T reward)> _nStepBuffer;

    /// <summary>
    /// Key of S_{t+n} while the oldest buffered step waits for A_{t+n}, the action the agent actually takes there,
    /// which arrives with the next <see cref="StoreExperience"/> call; null when no update is pending.
    /// </summary>
    private string? _pendingBootstrapState;
    private double _epsilon;
    private Random _random;

    public NStepSARSAAgent() : this(new NStepSARSAOptions<T>()) { }

    public NStepSARSAAgent(NStepSARSAOptions<T> options)
        : base(options)
    {
        if (options == null)
        {
            throw new ArgumentNullException(nameof(options));
        }

        _options = options;
        Options = _options;
        _qTable = new Dictionary<string, Dictionary<int, T>>();
        _nStepBuffer = new List<(string, int, T)>();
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
    /// so every pending return carries it. The action after the cut is never taken; the greedy one stands in for it, as in
    /// <see cref="ResetEpisode"/>.
    /// </remarks>
    public override void StoreExperience(Vector<T> state, Vector<T> action, T reward, Vector<T> nextState,
        bool terminated, bool truncated)
    {
        if (truncated && !terminated)
        {
            string nextStateKey = VectorToStateKey(nextState);
            EnsureStateExists(nextStateKey);
            reward = RLTensorOps.BootstrapTarget(NumOps, reward, DiscountFactor, RLTensorOps.Max(RLTensorOps.Row(_qTable[nextStateKey], _options.ActionSize)));
        }

        StoreExperience(state, action, reward, nextState, terminated || truncated);
    }

    /// <inheritdoc />
    /// <remarks>
    /// n-step SARSA (Sutton &amp; Barto 2018, Sec. 7.2) bootstraps the update of step tau = t - n + 1 from
    /// Q(S_{t+1}, A_{t+1}), the action the behavior policy actually takes in S_{t+1}. That action is only known when
    /// the next transition is stored, so the update of the oldest buffered step is deferred until then. At the end
    /// of an episode every pending step gets its truncated return G_{t:T}, which does not bootstrap.
    /// </remarks>
    public override void StoreExperience(Vector<T> state, Vector<T> action, T reward, Vector<T> nextState, bool done)
    {
        Guard.NotNull(state);
        Guard.NotNull(action);
        Guard.NotNull(nextState);
        // Validated before any pending work changes: an out-of-range action buffered here would fail the next call
        // and every ResetEpisode after it.
        if (action.Length != _options.ActionSize)
            throw new ArgumentException(
                $"Action length {action.Length} does not match ActionSize {_options.ActionSize}.", nameof(action));
        int actionIndex = GetActionIndex(action);
        if (actionIndex < 0 || actionIndex >= _options.ActionSize)
            throw new ArgumentException("The action selects no index in the configured action space.", nameof(action));
        string stateKey = VectorToStateKey(state);

        if (_pendingBootstrapState is not null)
        {
            // The pending step's bootstrap is Q(S_{t+n}, A_{t+n}) with the action taken now. If the incoming state is
            // not S_{t+n}, the stream broke without a terminal flag (e.g. a time-limit reset); the action taken in
            // S_{t+n} is then unknown, and the greedy action is the only estimate left.
            int bootstrapAction = stateKey == _pendingBootstrapState
                ? actionIndex
                : GetBestAction(_pendingBootstrapState);
            EnsureStateExists(_pendingBootstrapState);
            UpdateOldest(true, _qTable[_pendingBootstrapState][bootstrapAction]);
            _nStepBuffer.RemoveAt(0);
            _pendingBootstrapState = null;
        }

        _nStepBuffer.Add((stateKey, actionIndex, reward));

        if (done)
        {
            // Episode end: every pending step gets its truncated return G_{t:T} (Sutton & Barto 2018, Figure 7.2,
            // tau running on to T - 1), oldest first.
            while (_nStepBuffer.Count > 0)
            {
                UpdateOldest(false, NumOps.Zero);
                _nStepBuffer.RemoveAt(0);
            }
        }
        else if (_nStepBuffer.Count >= _options.NSteps)
        {
            _pendingBootstrapState = VectorToStateKey(nextState);
        }

        _epsilon = Math.Max(_options.EpsilonEnd, _epsilon * _options.EpsilonDecay);
    }

    /// <summary>
    /// Updates the oldest buffered step towards its n-step return: the discounted buffered rewards, plus
    /// gamma^k * <paramref name="bootstrapValue"/> when <paramref name="bootstrap"/> is set.
    /// </summary>
    private void UpdateOldest(bool bootstrap, T bootstrapValue)
    {
        if (_nStepBuffer.Count == 0) return;

        var (firstState, firstAction, _) = _nStepBuffer[0];
        EnsureStateExists(firstState);

        var rewards = Vector<T>.FromEnumerable(_nStepBuffer.Select(step => step.reward));
        T G = RLTensorOps.DiscountedSum(rewards, DiscountFactor, out T discount);
        if (bootstrap)
        {
            G = NumOps.Add(G, NumOps.Multiply(discount, bootstrapValue));
        }

        T currentQ = _qTable[firstState][firstAction];
        T tdError = NumOps.Subtract(G, currentQ);
        _qTable[firstState][firstAction] = NumOps.Add(currentQ, NumOps.Multiply(LearningRate, tdError));
    }

    /// <inheritdoc />
    public override T Train()
    {
        return NumOps.Zero;
    }

    /// <inheritdoc />
    public override void ResetEpisode()
    {
        if (_pendingBootstrapState is not null)
        {
            // The episode was cut before the action in S_{t+n} was stored; bootstrap from the greedy estimate.
            string pending = _pendingBootstrapState;
            UpdateOldest(true, _qTable.ContainsKey(pending) ? _qTable[pending][GetBestAction(pending)] : NumOps.Zero);
        }

        _nStepBuffer.Clear();
        _pendingBootstrapState = null;
        base.ResetEpisode();
    }

    private string VectorToStateKey(Vector<T> state)
    {
        var parts = new string[state.Length];
        for (int i = 0; i < state.Length; i++)
        {
            parts[i] = NumOps.ToDouble(state[i]).ToString("F4", System.Globalization.CultureInfo.InvariantCulture);
        }
        return string.Join(",", parts);
    }

    /// <summary>The one-hot action's index, or -1 when no entry is positive (the action selects nothing).</summary>
    private int GetActionIndex(Vector<T> action)
    {
        int index = RLTensorOps.FirstPositiveIndex(action, NumOps.Zero, out bool found);
        return found ? index : -1;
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
            "NStepSARSAAgent is a tabular agent whose update is a value backup rather than a "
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
            "NStepSARSAAgent is a tabular agent and does not apply gradient updates. "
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
