using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.LinearAlgebra;
using AiDotNet.Models;
using AiDotNet.Models.Options;
using AiDotNet.Tensors.LinearAlgebra;
using Newtonsoft.Json;

namespace AiDotNet.ReinforcementLearning.Agents.DynamicProgramming;

/// <summary>
/// Value Iteration agent for reinforcement learning using dynamic programming.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>Value Iteration combines policy evaluation and improvement in a single update step,
/// converging to the optimal value function.</para>
/// <para><b>For Beginners:</b> Value Iteration repeatedly updates state values using the
/// Bellman optimality equation until they converge. Unlike Policy Iteration which does
/// full evaluation then improvement, Value Iteration does both in a single sweep - making
/// it simpler but potentially slower per iteration. Think of it like iteratively improving
/// a GPS estimate: each pass gets closer to the true shortest path. Requires a complete
/// model of the environment.</para>
/// </remarks>
/// <example>
/// <code>
/// // Create a Value Iteration agent for dynamic programming
/// var options = new ValueIterationOptions&lt;double&gt; { StateSize = 4, ActionSize = 2 };
/// var agent = new ValueIterationAgent&lt;double&gt;(options);
///
/// // Select an action using the converged value function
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
public partial class ValueIterationAgent<T> : ReinforcementLearningAgentBase<T>
{
    private ValueIterationOptions<T> _options;

    private Dictionary<string, T> _valueTable;
    private EmpiricalTransitionModel<T> _model;

    /// <summary>The value table's estimate for a state, or zero for a state the agent has not seen.</summary>
    internal T StateValue(Vector<T> state) => _valueTable.TryGetValue(GetStateKey(state), out var value) ? value : NumOps.Zero;

    private Random _random;

    /// <summary>
    /// Initializes a new instance with default settings.
    /// </summary>
    public ValueIterationAgent()
        : this(new ValueIterationOptions<T> { StateSize = 4, ActionSize = 2 })
    {
    }

    public ValueIterationAgent(ValueIterationOptions<T> options)
        : base(options)
    {
        if (options == null)
        {
            throw new ArgumentNullException(nameof(options));
        }

        _options = options;
        Options = _options;
        _valueTable = new Dictionary<string, T>();
        _model = new EmpiricalTransitionModel<T>();
        _random = Random;
    }

    /// <inheritdoc />
    public override Vector<T> SelectAction(Vector<T> state, bool training = true)
    {
        string stateKey = GetStateKey(state);

        // Initialize value for new states
        if (!_valueTable.ContainsKey(stateKey))
        {
            _valueTable[stateKey] = NumOps.Zero;
        }

        // Select action greedily with respect to value function
        int bestAction = RLTensorOps.ArgMaxAbove(ActionValues(stateKey), NumOps.MinValue, out _);

        var result = new Vector<T>(_options.ActionSize);
        result[bestAction] = NumOps.One;
        return result;
    }

    /// <inheritdoc />
    /// <remarks>
    /// A truncated (time-limit) transition still bootstraps from its successor: only <paramref name="terminated"/>
    /// removes the successor value and marks the outcome terminal in the model.
    /// </remarks>
    public override void StoreExperience(Vector<T> state, Vector<T> action, T reward, Vector<T> nextState,
        bool terminated, bool truncated)
    {
        StoreExperience(state, action, reward, nextState, terminated);
    }

    /// <inheritdoc />
    public override void StoreExperience(Vector<T> state, Vector<T> action, T reward, Vector<T> nextState, bool done)
    {
        // Tally the transition in the count-based empirical model: p(s', done | s, a) = n(s, a, s', done) / n(s, a).
        string stateKey = GetStateKey(state);
        _model.Add(stateKey, ArgMax(action), reward, GetStateKey(nextState), done);

        // Train sweeps the value table's states, so a state seen only through stored experience (never passed to
        // SelectAction) must join it; otherwise its value, and every bootstrap through it, stayed 0.
        if (!_valueTable.ContainsKey(stateKey))
        {
            _valueTable[stateKey] = NumOps.Zero;
        }
    }

    /// <inheritdoc />
    public override T Train()
    {
        if (_model.StateCount == 0)
        {
            return NumOps.Zero;
        }

        T delta;
        int iterations = 0;

        do
        {
            var oldValues = new List<T>();
            var newValues = new List<T>();

            foreach (var stateKey in _valueTable.Keys.ToList())
            {
                T oldValue = _valueTable[stateKey];

                // Find max action value (Bellman optimality equation)
                T maxActionValue = RLTensorOps.MaxAbove(ActionValues(stateKey), NumOps.MinValue);

                _valueTable[stateKey] = maxActionValue;
                oldValues.Add(oldValue);
                newValues.Add(maxActionValue);
            }

            // Track maximum change: max(0, max |new - old|), a NaN change never counts.
            delta = SweepChange(oldValues, newValues);

            iterations++;
        }
        while (NumOps.GreaterThanOrEquals(delta, NumOps.FromDouble(_options.Theta)) && iterations < _options.MaxIterations);

        return NumOps.FromDouble(iterations);
    }

    /// <summary>The one-step look-ahead value of every action in a state, as a vector.</summary>
    private Vector<T> ActionValues(string stateKey)
    {
        return Vector<T>.FromEnumerable(Enumerable.Range(0, _options.ActionSize).Select(a => ComputeActionValue(stateKey, a)));
    }

    /// <summary>max(0, max |new - old|) over a sweep, ignoring NaN changes.</summary>
    private T SweepChange(List<T> oldValues, List<T> newValues)
    {
        if (oldValues.Count == 0)
        {
            return NumOps.Zero;
        }

        var engine = AiDotNetEngine.Current;
        var change = engine.Abs(engine.Subtract(Vector<T>.FromEnumerable(newValues), Vector<T>.FromEnumerable(oldValues)));
        return RLTensorOps.MaxAbove(change, NumOps.Zero);
    }

    private T ComputeActionValue(string stateKey, int action)
    {
        return _model.ActionValue(stateKey, action, _valueTable, DiscountFactor);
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
            ["states_visited"] = NumOps.FromDouble(_valueTable.Count),
            ["model_transitions"] = NumOps.FromDouble(_model.StateCount)
        };
    }

    /// <inheritdoc />
    public override void ResetEpisode()
    {
        // No episode-specific state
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

    /// <inheritdoc />
    protected override void RegisterComponents()
    {
        base.RegisterComponents();
        RegisterParameterComponent(
            "value-table",
            new AiDotNet.Models.Parameters.KeyedScalarCollectionParameterSource<T, string>(
                () => _valueTable));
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
