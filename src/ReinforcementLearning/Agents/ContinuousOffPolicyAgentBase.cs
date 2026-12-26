using AiDotNet.Attributes;
using AiDotNet.Initialization;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.NeuralNetworks;

namespace AiDotNet.ReinforcementLearning.Agents;

/// <summary>
/// The base of the replay agents whose actions are vectors in [-1, 1]: it trains critics on state-action pairs, takes
/// the smaller of two target critics, and trains an actor through a critic's gradient.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
public abstract partial class ContinuousOffPolicyAgentBase<T> : OffPolicyAgentBase<T>
{
    private readonly OffPolicyAgentOptions<T> _continuousOptions;
    private int _targetUpdateFrequency = 1;

    private protected ContinuousOffPolicyAgentBase(OffPolicyAgentOptions<T> options, T learningRate, ILossFunction<T> loss)
        : base(options, learningRate, loss)
    {
        _continuousOptions = options;
    }

    /// <summary>Whether the target networks follow after update number <paramref name="update"/>.</summary>
    private protected bool TargetsFollow(long update) => update % _targetUpdateFrequency == 0;

    private protected override void ApplyTargetUpdateFrequency(int frequency) => _targetUpdateFrequency = frequency;

    /// <summary>An action drawn uniformly from [-1, 1] in every dimension.</summary>
    private protected Vector<T> UniformAction()
        => new Vector<double>(Enumerable.Range(0, _continuousOptions.ActionSize).Select(_ => Random.NextDouble() * 2.0 - 1.0))
            .AsTensor().Cast<T>().ToVector();

    private protected Vector<T> ClipAction(Vector<T> action) => Engine.Clamp(action, NumOps.FromDouble(-1.0), NumOps.One);

    /// <summary>The output of <paramref name="network"/> for one state.</summary>
    private protected static Vector<T> OutputFor(NeuralNetwork<T> network, Vector<T> state)
        => network.Predict(Tensor<T>.FromVector(state, [1, state.Length])).ToVector();

    /// <summary>Standard normal draws, one row per transition.</summary>
    private protected Tensor<T> StandardNormal(int rows, int columns)
        => new([rows, columns], RLTensorOps.NormalRandom<T>(Random, rows * columns));

    /// <summary>Every state next to its action, as a critic's input.</summary>
    private protected Tensor<T> StateActions(Tensor<T> states, Tensor<T> actions)
        => Engine.TensorConcatenate([states, actions], axis: 1);

    /// <summary>The smaller of two critics' values for every row.</summary>
    private protected Vector<T> SmallerValue(NeuralNetwork<T> first, NeuralNetwork<T> second, Tensor<T> stateActions)
    {
        int count = stateActions.Shape[0];
        return Engine.TensorMin(
            RLTensorOps.FirstColumn(first.Predict(stateActions), count).AsTensor(),
            RLTensorOps.FirstColumn(second.Predict(stateActions), count).AsTensor()).ToVector();
    }

    /// <summary>
    /// The actions, and their log-probabilities, that <paramref name="noise"/> gives for <paramref name="count"/> rows of
    /// means and log standard deviations, squashed by tanh.
    /// </summary>
    private protected (Tensor<T> Actions, Tensor<T> LogProbabilities) SampleSquashedGaussian(
        Tensor<T> output, Tensor<T> noise, int count, double logStdMin, double logStdMax)
    {
        var (means, logStds) = GaussianParameters(output, count, logStdMin, logStdMax);
        var raw = Engine.TensorAdd(means, Engine.TensorMultiply(Engine.TensorExp(logStds), noise));
        return (Engine.TensorTanh(raw), SquashedLogProbability(logStds, raw, noise));
    }

    /// <summary>
    /// Log density after the tanh transform, summed over the action dimensions. A sample already supplies its
    /// standardized residual, which is still accurate when a small standard deviation rounds the sample to its mean.
    /// </summary>
    private protected Tensor<T> SquashedLogProbability(Tensor<T> logStds, Tensor<T> raw, Tensor<T> standardized)
    {
        var gaussian = Engine.TensorSubtract(
            Engine.TensorMultiplyScalar(Engine.TensorSquare(standardized), NumOps.FromDouble(-0.5)), logStds);
        // log(1 - tanh(u)^2) = 2(log 2 - |u| - log(1 + exp(-2|u|))). The exponential stays in [0, 1]
        // even for saturated actions. Adding epsilon to a rounded Jacobian biases the temperature and policy losses.
        var magnitude = Engine.TensorAbs(raw);
        var tail = Engine.TensorExp(Engine.TensorMultiplyScalar(magnitude, NumOps.FromDouble(-2.0)));
        var logJacobian = Engine.TensorMultiplyScalar(Engine.TensorSubtract(
            Engine.TensorAddScalar(Engine.TensorNegate(magnitude), NumOps.FromDouble(Math.Log(2.0))),
            Engine.TensorLog(Engine.TensorAddScalar(tail, NumOps.One))), NumOps.FromDouble(2.0));
        return Engine.TensorAddScalar(Engine.ReduceSum(Engine.TensorSubtract(gaussian, logJacobian), [1], keepDims: false),
            NumOps.FromDouble(-0.5 * _continuousOptions.ActionSize * Math.Log(2.0 * Math.PI)));
    }

    /// <summary>Splits a policy output into means and clamped log standard deviations.</summary>
    private protected (Tensor<T> Means, Tensor<T> LogStds) GaussianParameters(
        Tensor<T> output, int count, double logStdMin, double logStdMax)
    {
        int size = _continuousOptions.ActionSize;
        return (Engine.TensorSlice(output, [0, 0], [count, size]),
            Engine.TensorClamp(
                Engine.TensorSlice(output, [0, size], [count, size]), NumOps.FromDouble(logStdMin), NumOps.FromDouble(logStdMax)));
    }

    /// <summary>One step of a critic towards <paramref name="targets"/>.</summary>
    private protected T TrainCritic(
        NeuralNetwork<T> critic, Tensor<T> stateActions, Vector<T> targets, Vector<T>? weights, ILossFunction<T> loss)
    {
        int count = targets.Length;
        var columns = new List<Tensor<T>> { Engine.Reshape(targets.AsTensor(), [count, 1]) };
        if (weights is not null) columns.Add(Engine.Reshape(weights.AsTensor(), [count, 1]));
        bool weighted = weights is not null;
        return critic.TrainCustomTapeStep(stateActions, Engine.Concat(columns, 1), critic.ForwardForTraining, (values, data) =>
            WeightedLoss(
                loss, Engine.Reshape(values, [count]),
                Engine.Reshape(Engine.TensorSlice(data, [0, 0], [count, 1]), [count]),
                weighted ? Engine.Reshape(Engine.TensorSlice(data, [0, 1], [count, 1]), [count]) : null,
                sum: false));
    }

    /// <summary>
    /// One step of a deterministic actor along the policy gradient of Silver et al. (2014): it lowers
    /// -mean Q(s, actor(s)), and only the actor's weights change.
    /// </summary>
    private protected T TrainActorThroughCritic(NeuralNetwork<T> actor, NeuralNetwork<T> critic, Tensor<T> states)
        => actor.TrainCustomTapeStep(states, states, actor.ForwardForTraining, (actions, stateData) =>
            Engine.TensorNegate(Engine.ReduceMean(
                critic.ForwardForTraining(StateActions(stateData, actions)), [0, 1], keepDims: false)));

    /// <summary>
    /// Runs one update from a single example: the current action is stored as a one-step episode whose reward is the mean
    /// of <paramref name="target"/>.
    /// </summary>
    public override void Train(Vector<T> state, Vector<T> target)
    {
        if (state is null) throw new ArgumentNullException(nameof(state));
        if (target is null) throw new ArgumentNullException(nameof(target));
        if (target.Length == 0) throw new ArgumentException("The target must hold at least one value.", nameof(target));

        var action = SelectAction(state, training: true);
        T reward = NumOps.Divide(Engine.Sum(target), NumOps.FromDouble(target.Length));
        StoreExperience(state, action, reward, state, done: true);
        SupervisedUpdateRequested = true;
        try
        {
            Train();
        }
        finally
        {
            SupervisedUpdateRequested = false;
        }
    }

    /// <summary>These agents train several networks with their own losses, so one gradient does not describe an update.</summary>
    public override void ApplyGradients(Vector<T> gradients, T learningRate)
        => throw new NotSupportedException(
            $"{GetType().Name} trains its actor and critics with separate losses and optimizers. Use Train().");
}

/// <summary>Draws weights and biases uniformly from a fixed symmetric range, using the agent's random source.</summary>
internal sealed class SeededUniformInitializationStrategy<T> : InitializationStrategyBase<T>
{
    /// <summary>Gets the half-width of the symmetric initialization interval.</summary>
    public double Range { get; }

    /// <summary>Reconstructs the strategy from a saved layer's component settings.</summary>
    /// <param name="range">Half-width of the interval about zero.</param>
    public SeededUniformInitializationStrategy(double range) : this(range, RandomHelper.ThreadSafeRandom)
    {
    }

    internal SeededUniformInitializationStrategy(double range, Random random) : base(random)
    {
        Range = range;
    }

    /// <inheritdoc/>
    public override bool IsLazy => false;

    /// <inheritdoc/>
    public override bool LoadFromExternal => false;

    /// <inheritdoc/>
    public override void InitializeWeights(Tensor<T> weights, int inputSize, int outputSize) => Fill(weights.AsWritableSpan());

    /// <inheritdoc/>
    public override void InitializeBiases(Tensor<T> biases) => Fill(biases.AsWritableSpan());

    private void Fill(Span<T> span)
    {
        var rng = Random;
        ConversionsHelper.FillFromSamples(span, () => (rng.NextDouble() * 2.0 - 1.0) * Range);
    }
}

/// <summary>
/// Puts a learned log standard deviation that does not depend on the state beside the means of a Gaussian policy.
/// </summary>
[LayerCategory(LayerCategory.Dense)]
[LayerTask(LayerTask.FeatureExtraction)]
[LayerProperty(IsTrainable = true, ChangesShape = true, TestInputShape = "1, 3", TestConstructorArgs = "3")]
[TensorLayout(TensorAxis.Batch, TensorAxis.Features, Direction = TensorLayoutDirection.Input)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Features, Direction = TensorLayoutDirection.Output)]
[AutoParameters]
internal sealed partial class LogStdHeadLayer<T> : LayerBase<T>, IShapeContract
{
    private readonly int _actionSize;

    [TrainableParameter]
    private Tensor<T> _logStd;

    /// <inheritdoc/>
    public override bool SupportsTraining => true;

    /// <summary>Initializes the layer with every log standard deviation at zero.</summary>
    public LogStdHeadLayer(int actionSize) : base(new[] { actionSize }, new[] { 2 * actionSize })
    {
        if (actionSize <= 0) throw new ArgumentOutOfRangeException(nameof(actionSize));
        _actionSize = actionSize;
        _logStd = new Tensor<T>([1, actionSize]);
    }

    /// <summary>The number of action dimensions.</summary>
    public int ActionSize => _actionSize;

    /// <inheritdoc/>
    public IReadOnlyList<OutputAxisContract>? OutputAxesFor(int inputRank)
        => inputRank == 2
            ? new[]
            {
                new OutputAxisContract(TensorAxis.Batch, AxisRelation.Same(TensorAxis.Batch)),
                new OutputAxisContract(TensorAxis.Features, AxisRelation.Fixed(2 * _actionSize)),
            }
            : null;

    /// <inheritdoc/>
    protected override Tensor<T> ForwardTraced(Tensor<T> input)
    {
        if (input.Rank != 2 || input.Shape[1] != _actionSize)
            throw new ArgumentException(
                $"Expected action means of shape [batch, {_actionSize}]; got [{string.Join(", ", input.Shape.ToArray())}].",
                nameof(input));
        return Engine.TensorConcatenate(new[] { input, Engine.TensorTile(_logStd, new[] { input.Shape[0], 1 }) }, 1);
    }

    /// <inheritdoc/>
    public override void ResetState()
    {
    }
}
