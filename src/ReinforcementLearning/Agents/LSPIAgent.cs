using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Models.Options;
using AiDotNet.ReinforcementLearning.Training;

namespace AiDotNet.ReinforcementLearning.Agents.AdvancedRL;

/// <summary>
/// LSPI (Least-Squares Policy Iteration) agent using iterative policy improvement with LSTDQ.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para><b>For Beginners:</b> LSPI is a batch RL algorithm that makes the most efficient use
/// of collected data. Instead of learning from one experience at a time, it collects a batch
/// of experiences and uses linear algebra to find the best policy in one shot. Think of it
/// like studying all past exam questions at once rather than one at a time. This makes it
/// very sample-efficient but requires storing all experiences in memory.</para>
/// </remarks>
/// <example>
/// <code>
/// // Create an LSPI agent for batch policy iteration
/// var options = new LSPIOptions&lt;double&gt; { FeatureSize = 4, ActionSize = 2 };
/// var agent = new LSPIAgent&lt;double&gt;(options);
///
/// // Select an action using the current policy weights
/// var state = new Vector&lt;double&gt;(new double[] { 0.5, -0.3, 1.0, 0.2 });
/// var action = agent.SelectAction(state);
/// </code>
/// </example>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.ReinforcementLearningAgent)]
[ModelTask(ModelTask.Classification)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("Least-Squares Policy Iteration",
    "https://www.jmlr.org/papers/v4/lagoudakis03a.html",
    Year = 2003,
    Authors = "Lagoudakis, M. G. & Parr, R.")]
public partial class LSPIAgent<T> : LinearAgentBase<T>
{
    private readonly LSPIOptions<T> _options;
    private List<(Vector<T> state, int action, T reward, Vector<T> nextState, bool done)> _samples = new();
    private bool _isSolved;
    private int _iterations, _trainFrequency;
    private bool _converged;

    /// <summary>Creates an agent with default options.</summary>
    public LSPIAgent() : this(new LSPIOptions<T>())
    {
    }

    /// <summary>Creates an agent with the given options.</summary>
    /// <param name="options">The settings.</param>
    public LSPIAgent(LSPIOptions<T> options) : base(options)
    {
        _options = options;
        Positive(options.MaxIterations, nameof(options.MaxIterations));
        if (options.MaxSamples is int samples) Positive(samples, nameof(options.MaxSamples));
        if (!(options.RegularizationParam >= 0.0))
            throw new ArgumentOutOfRangeException(nameof(options), options.RegularizationParam, "RegularizationParam cannot be negative.");
        if (!(options.ConvergenceThreshold > 0.0))
            throw new ArgumentOutOfRangeException(nameof(options), options.ConvergenceThreshold, "ConvergenceThreshold must be positive.");
    }

    // A training run solves after every episode, or after TrainFrequency steps.
    internal override LearningSchedule Learning
        => _trainFrequency > 0 ? new LearningSchedule(LearningUnit.Rollout, _trainFrequency) : LearningSchedule.EveryEpisode;

    private protected override bool AcceptsTrainFrequency => true;

    private protected override void ApplyTrainFrequency(int steps) => _trainFrequency = steps;

    private protected override void Learn(
        Vector<T> state, int action, double reward, Vector<T> nextState, bool terminated, bool truncated)
    {
        if (_options.MaxSamples is int limit && _samples.Count == limit) _samples.RemoveAt(0);
        _samples.Add((Features(state), action, NumOps.FromDouble(reward), Features(nextState), terminated));
        _isSolved = false;
    }

    // Least-squares policy iteration (Lagoudakis & Parr 2003, Figure 8): evaluate the greedy policy with LSTDQ over all
    // samples until the weights settle.
    private protected override void Plan()
    {
        if (_samples.Count == 0 || _isSolved) return;
        _converged = false;
        for (_iterations = 0; _iterations < _options.MaxIterations && !_converged;)
        {
            _iterations++;
            var policy = Weights;
            Weights = Solve();
            double change = NumOps.ToDouble(RLTensorOps.FrobeniusNorm(AiDotNetEngine.Current.MatrixSubtract(Weights, policy)));
            RecordUpdate(change);
            _converged = change < _options.ConvergenceThreshold;
        }

        _isSolved = _converged;
    }

    private Matrix<T> Solve()
    {
        Func<Vector<T>, int> policy = next => Best(ActionValues(next).AsTensor().Cast<double>().AsSpan(), training: false);
        return HasOwnFeatures
            ? RLTensorOps.Lstdq(
                _samples, CheckedFeatures, policy, DiscountFactor, _options.RegularizationParam, Actions, FeatureWidth)
            : RLTensorOps.LstdqBlockBasis(
                _samples, policy, DiscountFactor, _options.RegularizationParam, Actions, FeatureWidth);
    }

    /// <summary>The length of the state-action features, ActionSize times the number of features.</summary>
    protected int JointFeatureSize => Actions * FeatureWidth;

    /// <summary>The features phi(s, a) of a state and an action.</summary>
    /// <param name="state">The features of the state.</param>
    /// <param name="action">The action.</param>
    /// <returns>A vector of <see cref="JointFeatureSize"/> values; by default the state's features at the action's place.</returns>
    protected virtual Vector<T> StateActionFeatures(Vector<T> state, int action)
        => RLTensorOps.BlockStateActionFeatures(state, action, Actions, FeatureWidth);

    // Whether a derived class defines its own features; the default ones need no system over actions never taken.
    private bool HasOwnFeatures => ((Func<Vector<T>, int, Vector<T>>)StateActionFeatures).Method.DeclaringType != typeof(LSPIAgent<T>);

    private Vector<T> CheckedFeatures(Vector<T> state, int action)
        => StateActionFeatures(state, action) is { } features && features.Length == JointFeatureSize
            ? features
            : throw new InvalidOperationException($"StateActionFeatures must return {JointFeatureSize} values (ActionSize times the number of features).");

    private protected override Vector<T> ActionValues(Vector<T> features)
    {
        if (!HasOwnFeatures) return base.ActionValues(features);
        var weights = Vector<T>.FromSpan(Weights.AsSpan());
        return Vector<T>.FromEnumerable(Enumerable.Range(0, Actions)
            .Select(action => AiDotNetEngine.Current.DotProduct(weights, CheckedFeatures(features, action))).ToList());
    }

    /// <inheritdoc/>
    public override Dictionary<string, T> GetMetrics()
    {
        var metrics = base.GetMetrics();
        metrics["samples_collected"] = NumOps.FromDouble(_samples.Count);
        metrics["iterations"] = NumOps.FromDouble(_iterations);
        metrics["converged"] = _converged ? NumOps.One : NumOps.Zero;
        return metrics;
    }
}
