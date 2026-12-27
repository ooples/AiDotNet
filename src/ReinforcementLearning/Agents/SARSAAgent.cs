using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.LinearAlgebra;
using AiDotNet.Models;
using AiDotNet.Models.Options;
using AiDotNet.Tensors.LinearAlgebra;
using Newtonsoft.Json;

using AiDotNet.ReinforcementLearning.Parameters;

namespace AiDotNet.ReinforcementLearning.Agents.SARSA;

/// <summary>
/// SARSA (State-Action-Reward-State-Action) agent using tabular methods.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// SARSA is an on-policy TD control algorithm that learns Q-values based on
/// the action actually taken by the current policy, not the optimal action.
/// </para>
/// <para><b>For Beginners:</b>
/// SARSA is like Q-Learning's more cautious cousin. While Q-Learning learns
/// the optimal policy assuming perfect future actions, SARSA learns based on
/// what you actually do (including exploratory mistakes).
///
/// Key differences from Q-Learning:
/// - **On-Policy**: Learns from actions it actually takes
/// - **More Conservative**: Safer in risky environments (cliff walking)
/// - **Exploration Aware**: Updates reflect exploration strategy
/// - **Convergence**: Converges to optimal policy only if exploration decreases
///
/// Update rule: Q(s,a) ← Q(s,a) + α[r + γQ(s',a') - Q(s,a)]
/// (Uses actual next action a', not max)
///
/// Perfect for: Environments where safety matters, risky state transitions
/// Famous for: Rummery &amp; Niranjan 1994, on-policy TD control
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Create an on-policy SARSA agent for safe exploration
/// var options = new SARSAOptions&lt;double&gt; { LearningRate = 0.1, StateSize = 4, ActionSize = 2 };
/// var agent = new SARSAAgent&lt;double&gt;(options);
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
[ResearchPaper("On-line Q-learning Using Connectionist Systems",
    "https://citeseerx.ist.psu.edu/doc/10.1.1.17.2539",
    Year = 1994,
    Authors = "Rummery, G. A. & Niranjan, M.")]
public partial class SARSAAgent<T> : ReinforcementLearningAgentBase<T>, IGradientComputable<T, Vector<T>, Vector<T>>
{

    /// <inheritdoc />
    /// <remarks>The Q-table, padded to ActionSize per state and clamped to one row -- the same
    /// flattening this agent used to write by hand.</remarks>
    protected override void RegisterComponents()
    {
        RegisterParameterComponent(new QTableParameterSource<T>(_qTable, _options.ActionSize));
    }
    private SARSAOptions<T> _options;

    private Dictionary<string, Dictionary<int, T>> _qTable;
    private double _epsilon;
    private Random _random;

    // Track last state-action for SARSA update
    [Scratch]
    private Vector<T>? _lastState;
    [Scratch]
    private Vector<T>? _lastAction;

    /// <summary>
    /// Initializes a new instance with default settings.
    /// </summary>
    private const int DefaultStateSize = 4;
    private const int DefaultActionSize = 2;

    public SARSAAgent()
        : this(new SARSAOptions<T> { StateSize = DefaultStateSize, ActionSize = DefaultActionSize })
    {
    }

    public SARSAAgent(SARSAOptions<T> options)
        : base(options)
    {
        if (options == null)
        {
            throw new ArgumentNullException(nameof(options));
        }

        _options = options;
        Options = _options;
        _qTable = new Dictionary<string, Dictionary<int, T>>();
        _epsilon = _options.EpsilonStart;
        _random = Random;
        _lastState = null;
        _lastAction = null;
    }

    /// <inheritdoc />
    public override Vector<T> SelectAction(Vector<T> state, bool training = true)
    {
        string stateKey = VectorToStateKey(state);

        // Epsilon-greedy exploration
        int actionIndex;
        if (training && _random.NextDouble() < _epsilon)
        {
            // Random action
            actionIndex = _random.Next(_options.ActionSize);
        }
        else
        {
            // Greedy action
            actionIndex = GetBestAction(stateKey);
        }

        var action = new Vector<T>(_options.ActionSize);
        action[actionIndex] = NumOps.One;
        return action;
    }

    /// <inheritdoc />
    /// <remarks>
    /// A truncated (time-limit) transition still bootstraps from its successor: only <paramref name="terminated"/>
    /// removes the successor value.
    /// </remarks>
    public override void StoreExperience(Vector<T> state, Vector<T> action, T reward, Vector<T> nextState,
        bool terminated, bool truncated)
        => StoreExperience(state, action, reward, nextState, terminated);

    /// <inheritdoc />
    public override void StoreExperience(Vector<T> state, Vector<T> action, T reward, Vector<T> nextState, bool done)
    {
        // SARSA: (s, a, r, s', a') - need to select next action first
        string stateKey = VectorToStateKey(state);
        string nextStateKey = VectorToStateKey(nextState);
        int actionIndex = GetActionIndex(action);

        EnsureStateExists(stateKey);
        EnsureStateExists(nextStateKey);

        // Get next action using current policy (on-policy)
        Vector<T> nextAction = SelectAction(nextState, training: true);
        int nextActionIndex = GetActionIndex(nextAction);

        // SARSA update: Q(s,a) ← Q(s,a) + α[r + γQ(s',a') - Q(s,a)]
        T currentQ = _qTable[stateKey][actionIndex];
        T nextQ = done ? NumOps.Zero : _qTable[nextStateKey][nextActionIndex];

        T target = NumOps.Add(reward, NumOps.Multiply(DiscountFactor, nextQ));
        T tdError = NumOps.Subtract(target, currentQ);
        T update = NumOps.Multiply(LearningRate, tdError);

        _qTable[stateKey][actionIndex] = NumOps.Add(currentQ, update);

        // Decay epsilon
        _epsilon = Math.Max(_options.EpsilonEnd, _epsilon * _options.EpsilonDecay);

        // Store for next update
        _lastState = state;
        _lastAction = action;
    }

    /// <inheritdoc />
    public override T Train()
    {
        // SARSA updates immediately in StoreExperience
        // No separate training step needed
        return NumOps.Zero;
    }

    /// <inheritdoc />
    public override void ResetEpisode()
    {
        _lastState = null;
        _lastAction = null;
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

        // Sutton & Barto §2.3: tie-break with a deterministic state hash so unseen
        // states (all-zero Q-values) don't collapse to action 0 for every state.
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
    public Vector<T> ComputeGradients(
        Vector<T> input,
        Vector<T> target,
        ILossFunction<T>? lossFunction = null)
    {
        // Returned GetParameters() -- the WEIGHTS -- where this interface promises "gradients
        // with respect to all model parameters". The length matches, so nothing downstream could
        // detect the substitution: ApplyGradients subtracts it element-wise, and Elastic Weight
        // Consolidation / Gradient Episodic Memory / Memory Aware Synapses build Fisher-information
        // estimates from it. A distributed trainer averaging these across workers was averaging
        // parameters and calling the result a gradient.
        //
        // This agent is tabular: it owns no network and its update is a value backup rather
        // than a differentiable loss, so no parameter gradient exists here to return.
        throw new NotSupportedException(
            "SARSAAgent is a tabular agent whose update is a value backup rather than a "
            + "differentiable loss, so it has no parameter gradients for this interface "
            + "to return. Call Train() instead.");
    }

    /// <inheritdoc />
    public void ApplyGradients(Vector<T> gradients, T learningRate)
    {
        // Tabular methods don't use gradients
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
