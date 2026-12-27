using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.LinearAlgebra;
using AiDotNet.Models;
using AiDotNet.Models.Options;
using Newtonsoft.Json;
using AiDotNet.Validation;

using AiDotNet.ReinforcementLearning.Parameters;

namespace AiDotNet.ReinforcementLearning.Agents.AdvancedRL;

/// <summary>
/// LSTD (Least-Squares Temporal Difference) agent using direct solution for value function weights.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para><b>For Beginners:</b> LSTD computes the value function weights directly using
/// matrix operations instead of iterative updates. While standard TD learning takes many
/// small steps toward the answer, LSTD solves for the answer in one computation (like
/// solving a system of equations). This is much more sample-efficient but uses more memory
/// and compute per update. Best for problems with linear function approximation and
/// moderate state spaces.</para>
/// </remarks>
/// <example>
/// <code>
/// // Create an LSTD agent that solves value function weights directly
/// var options = new LSTDOptions&lt;double&gt; { FeatureSize = 4, ActionSize = 2 };
/// var agent = new LSTDAgent&lt;double&gt;(options);
///
/// // Select an action using the computed value function
/// var state = new Vector&lt;double&gt;(new double[] { 0.5, -0.3, 1.0, 0.2 });
/// var action = agent.SelectAction(state);
/// </code>
/// </example>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.ReinforcementLearningAgent)]
[ModelTask(ModelTask.Regression)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("Least-Squares Temporal Difference Learning",
    "https://doi.org/10.1023/A:1007382027895",
    Year = 1996,
    Authors = "Bradtke, S. J. & Barto, A. G.")]
public partial class LSTDAgent<T> : ReinforcementLearningAgentBase<T>
{

    /// <inheritdoc />
    /// <remarks>The linear weight matrix, row-major, which is what the hand-written loop over
    /// [action, feature] produced. Registered through an accessor because this agent can
    /// REPLACE the matrix rather than mutate it.</remarks>
    protected override void RegisterComponents()
    {
        RegisterParameterComponent(new MatrixParameterSource<T>(() => _weights));
    }
    private LSTDOptions<T> _options;

    private Matrix<T> _weights;  // Weight matrix: [ActionSize x FeatureSize]

    /// <summary>The [ActionSize x FeatureSize] weight matrix (row a holds w_a).</summary>
    internal Matrix<T> Weights => _weights;

    private List<(Vector<T> state, int action, T reward, Vector<T> nextState, bool done)> _samples;
    private int _currentAction;
    private double _epsilon;

    /// <summary>
    /// Initializes a new instance with default settings.
    /// </summary>
    public LSTDAgent()
        // FeatureSize must match the length of the state vectors fed in (LSTD uses raw-state
        // features, phi(s) = s). The previous parameterless default left FeatureSize at 0, so the
        // weight matrix was [ActionSize x 0] — empty parameters, all-zero Q-values, and no learning.
        // Default to 4 features, matching the documented StateSize = 4 example; callers with a
        // different state dimension set FeatureSize explicitly.
        : this(new LSTDOptions<T> { ActionSize = 2, FeatureSize = 4 })
    {
    }

    public LSTDAgent(LSTDOptions<T> options) : base(options)
    {
        Guard.NotNull(options);
        _options = options;
        Options = _options;
        _samples = new List<(Vector<T>, int, T, Vector<T>, bool)>();
        _currentAction = 0;
        _epsilon = options.EpsilonStart;

        // Initialize weights to zero
        _weights = Matrix<T>.CreateDefault(_options.ActionSize, _options.FeatureSize, NumOps.Zero);
    }

    /// <inheritdoc />
    /// <remarks>
    /// In training a share of the moves is random, from <c>EpsilonStart</c> down to <c>EpsilonEnd</c> by <c>EpsilonDecay</c> per
    /// episode. Both papers leave the samples to the caller; without random moves the zero weights would play action 0 only,
    /// and no sample would ever show what the others do.
    /// </remarks>
    public override Vector<T> SelectAction(Vector<T> state, bool training = true)
    {
        int selectedAction = training && Random.NextDouble() < _epsilon
            ? Random.Next(_options.ActionSize)
            : GetGreedyAction(state);

        _currentAction = selectedAction;
        var result = new Vector<T>(_options.ActionSize);
        result[selectedAction] = NumOps.One;
        return result;
    }

    /// <inheritdoc />
    /// <remarks>
    /// A truncated (time-limit) transition still bootstraps from its successor: only <paramref name="terminated"/>
    /// removes the successor value.
    /// </remarks>
    public override void StoreExperience(Vector<T> state, Vector<T> action, T reward, Vector<T> nextState,
        bool terminated, bool truncated)
    {
        StoreExperience(state, action, reward, nextState, terminated);
        // A time limit ends the episode too.
        if (truncated && !terminated) DecayExploration();
    }

    /// <inheritdoc />
    public override void StoreExperience(Vector<T> state, Vector<T> action, T reward, Vector<T> nextState, bool done)
    {
        Guard.NotNull(state);
        Guard.NotNull(action);
        Guard.NotNull(nextState);
        // Validated before the sample is kept: an out-of-range action stays in the batch and fails every later Train.
        if (action.Length != _options.ActionSize)
            throw new ArgumentException(
                $"Action length {action.Length} does not match ActionSize {_options.ActionSize}.", nameof(action));
        int actionIndex = ArgMax(action);
        if (actionIndex < 0 || actionIndex >= _options.ActionSize)
            throw new ArgumentOutOfRangeException(nameof(action), "Action index is outside the configured action space.");
        // Copies: the samples are kept for every later Train, and the caller may reuse its vectors.
        _samples.Add((state.Clone(), actionIndex, reward, nextState.Clone(), done));
        if (done) DecayExploration();
    }

    private void DecayExploration() => _epsilon = Math.Max(_options.EpsilonEnd, _epsilon * _options.EpsilonDecay);

    /// <inheritdoc />
    /// <remarks>Every solve goes over all stored samples, because the improved policy changes the next action of old samples too.
    /// Solving after every step made a run's cost grow with the square of its steps.</remarks>
    internal override AiDotNet.ReinforcementLearning.Training.LearningSchedule Learning
        => AiDotNet.ReinforcementLearning.Training.LearningSchedule.EveryEpisode;

    /// <inheritdoc />
    /// <remarks>
    /// One LSTD-Q policy-evaluation step (Lagoudakis &amp; Parr 2003, Figure 5) over every stored sample: the policy
    /// evaluated is the one greedy in the current weights, and the next-state value is
    /// Q(s', pi(s')) = w_{pi(s')} . phi(s'), so all action blocks are solved jointly. Calling Train again evaluates
    /// the improved greedy policy, i.e. repeated calls are the iterations of LSPI.
    /// </remarks>
    public override T Train()
    {
        if (_samples.Count == 0) return NumOps.Zero;

        int actionSize = _options.ActionSize;
        int featureSize = _options.FeatureSize;
        var policyWeights = _weights;
        _weights = RLTensorOps.LstdqBlockBasis(
            _samples,
            nextState => RLTensorOps.ArgMax(RLTensorOps.LinearQValues(policyWeights, nextState)),
            DiscountFactor,
            _options.RegularizationParam,
            actionSize,
            featureSize);

        return NumOps.Zero;
    }

    private T ComputeQValue(Vector<T> features, int actionIndex)
    {
        // Q(s,a) = w_a . phi(s)
        return RLTensorOps.LinearQValue(_weights, actionIndex, features);
    }

    private int GetGreedyAction(Vector<T> state)
    {
        // First arg-max of W * phi(s) over the actions.
        int bestAction = RLTensorOps.ArgMax(RLTensorOps.LinearQValues(_weights, state));

        return bestAction;
    }

    private int ArgMax(Vector<T> values)
    {
        return RLTensorOps.ArgMax(values);
    }

    /// <inheritdoc />
    public override Dictionary<string, T> GetMetrics() => new Dictionary<string, T>
    {
        ["samples_collected"] = NumOps.FromDouble(_samples.Count),
        ["weight_norm"] = ComputeWeightNorm()
    };

    private T ComputeWeightNorm()
    {
        return RLTensorOps.FrobeniusNorm(_weights);
    }

    /// <inheritdoc />
    public override void ResetEpisode() { }
    /// <inheritdoc />
    public override Vector<T> Predict(Vector<T> input) => SelectAction(input, false);
    public Task<Vector<T>> PredictAsync(Vector<T> input) => Task.FromResult(Predict(input));
    public Task TrainAsync() { Train(); return Task.CompletedTask; }
    /// <inheritdoc />
    public override ModelMetadata<T> GetModelMetadata() => new ModelMetadata<T> { FeatureCount = this.FeatureCount, Complexity = ParameterCount };
    /// <inheritdoc />
    public override int FeatureCount => _options.FeatureSize;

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
