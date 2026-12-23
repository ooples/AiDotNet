using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.LearningRateSchedulers;
using AiDotNet.LinearAlgebra;
using AiDotNet.LossFunctions;
using AiDotNet.Models;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.Optimizers;

namespace AiDotNet.ReinforcementLearning.Agents.DecisionTransformer;

/// <summary>
/// Decision Transformer agent for offline reinforcement learning.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// Decision Transformer treats RL as sequence modeling, using transformer architecture
/// to predict actions conditioned on desired returns-to-go.
/// </para>
/// <para>
/// The network (section 3) embeds the last K timesteps as 3K tokens, (return-to-go, state, action) per timestep, with a
/// linear layer per modality plus a learned per-timestep embedding, normalizes them, and runs a causally masked GPT
/// (3 layers, 1 head, 128 dimensions, dropout 0.1 by default, the Gym model of appendix A.2); the hidden state of each
/// state token predicts that timestep's action. Training regresses the dataset's actions (mean-squared error, or
/// cross-entropy for discrete actions) on K-step segments; acting conditions on a target return that each reward
/// decrements. Discrete actions are drawn from the model's distribution while training, as the authors do on Atari, and
/// are the most likely ones otherwise.
/// </para>
/// <para><b>For Beginners:</b>
/// Instead of learning "what's the best action", Decision Transformer learns
/// "what action was taken when the outcome was X". At test time, you specify
/// the desired outcome, and it generates the action sequence.
///
/// Key innovation:
/// - **Return Conditioning**: Specify target return, get actions that achieve it
/// - **Sequence Modeling**: Uses transformers like GPT for temporal dependencies
/// - **No RL Updates**: Just supervised learning on (return, state, action) sequences
/// - **Offline-First**: Designed for learning from fixed datasets
///
/// Think of it as: "Show me examples of successful games, and I'll learn to
/// generate moves that lead to that level of success."
///
/// Famous for: Berkeley/Meta research simplifying RL to sequence modeling
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Create a Decision Transformer for offline RL via sequence modeling
/// var options = new DecisionTransformerOptions&lt;double&gt; { StateSize = 4, ActionSize = 2, ContextLength = 20 };
/// var agent = new DecisionTransformerAgent&lt;double&gt;(options);
///
/// // Select an action conditioned on the desired return
/// var state = new Vector&lt;double&gt;(new double[] { 0.5, -0.3, 1.0, 0.2 });
/// var action = agent.SelectAction(state);
/// </code>
/// </example>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.ReinforcementLearningAgent)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelCategory(ModelCategory.Transformer)]
[ModelTask(ModelTask.Classification)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("Decision Transformer: Reinforcement Learning via Sequence Modeling",
    "https://arxiv.org/abs/2106.01345",
    Year = 2021,
    Authors = "Chen, L., Lu, K., Rajeswaran, A., Lee, K., Grover, A., Laskin, M., Abbeel, P., Srinivas, A., & Mordatch, I.")]
[PaperOptimizer(OptimizerKind.AdamW, LearningRate = 1e-4, WeightDecay = 1e-4,
                ReferenceBatchSize = 64, WarmupSteps = 100000,
                Schedule = LearningRateSchedulerType.LinearWarmup,
                Source = "Chen et al. 2021, Appendix A: AdamW following PyTorch defaults, trained for "
                        + "10^5 gradient steps with a learning rate of 1e-4, a weight decay of 1e-4, a "
                        + "batch size of 64 and linear warmup over the first 10^5 training steps. The "
                        + "exponents render as a bare 105 in extraction. Table 9: grad norm clip 0.25.",
                MaxGradientNorm = 0.25)]
public partial class DecisionTransformerAgent<T> : DeepReinforcementLearningAgentBase<T>, IGradientComputable<T, Vector<T>, Vector<T>>
{
    // Added to a state's standard deviation, as in the authors' code.
    private const double MinimumDeviation = 1e-6;

    private readonly DecisionTransformerOptions<T> _options;
    private readonly DecisionTransformerNetwork<T> _transformerNetwork;
    private readonly IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> _networkOptimizer;

    // The data, oldest episode first; RegisterState saves it.
    [ExternalState]
    private readonly List<Trajectory> _trajectories = [];

    // How many transitions the episodes up to and including each one hold.
    [ExternalState]
    private int[] _trajectoryEnds = [];

    // The episode StoreExperience is collecting, a row [state, action, reward] for each step.
    [ExternalState]
    private readonly List<Vector<T>> _collecting = [];

    // Acting (Algorithm 1): the last K steps, the number of the next one, and the return still to collect.
    [ExternalState]
    private SequenceContext<T> _currentContext = new();
    private int _contextTimestep;
    private T _runningReturn;

    [Buffer]
    private Vector<T> _stateMean;
    [Buffer]
    private Vector<T> _stateStd;
    private T _bestEpisodeReturn;
    private bool _hasEpisodeReturn;
    private int _updateCount;

    /// <summary>
    /// One episode: rows [return-to-go, state, action, timestep] as they were observed, and its states' mean and summed
    /// squared distances from it.
    /// </summary>
    private sealed record Trajectory(Tensor<T> Steps, Tensor<T> StateMean, Tensor<T> StateSpread)
    {
        internal int Length => Steps.Shape[0];
    }

    /// <summary>Creates an agent with the paper's settings.</summary>
    public DecisionTransformerAgent() : this(new DecisionTransformerOptions<T>())
    {
    }

    /// <summary>Creates an agent.</summary>
    /// <param name="options">The agent's settings.</param>
    /// <param name="optimizer">Updates the transformer instead of <see cref="DecisionTransformerOptions{T}.Optimizer"/>.</param>
    public DecisionTransformerAgent(
        DecisionTransformerOptions<T> options, IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null)
        : base(new ReinforcementLearningOptions<T>
        {
            LearningRate = Checked(options).LearningRate,
            LossFunction = options.IsContinuous ? new MeanSquaredErrorLoss<T>() : new CrossEntropyWithLogitsLoss<T>(),
            Seed = options.Seed,
        })
    {
        _options = options;
        _stateMean = new Vector<T>(options.StateSize);
        _stateStd = Vector<T>.CreateDefault(options.StateSize, NumOps.One);
        _bestEpisodeReturn = NumOps.Zero;
        _runningReturn = InitialReturnToGo();
        _networkOptimizer = optimizer ?? options.Optimizer ?? options.OptimizerFactory?.Invoke() ?? CreatePaperOptimizer();
        _transformerNetwork = new DecisionTransformerNetwork<T>(
            options.StateSize, options.ActionSize, options.EmbeddingDim, options.NumLayers, options.NumHeads, options.ContextLength,
            options.MaxEpisodeLength, options.DropoutRate, options.IsContinuous, NextNetworkInitializationSeed(), _networkOptimizer);
        Networks.Add(_transformerNetwork);
    }

    private static DecisionTransformerOptions<T> Checked(DecisionTransformerOptions<T> options)
    {
        if (options is null) throw new ArgumentNullException(nameof(options));
        foreach (var (name, value) in new[]
        {
            (nameof(options.StateSize), options.StateSize), (nameof(options.ActionSize), options.ActionSize),
            (nameof(options.EmbeddingDim), options.EmbeddingDim), (nameof(options.NumLayers), options.NumLayers),
            (nameof(options.NumHeads), options.NumHeads), (nameof(options.ContextLength), options.ContextLength),
            (nameof(options.MaxEpisodeLength), options.MaxEpisodeLength), (nameof(options.BatchSize), options.BatchSize),
            (nameof(options.BufferSize), options.BufferSize),
        })
            if (value <= 0) throw new ArgumentOutOfRangeException(nameof(options), value, $"{name} must be positive.");
        if (options.EmbeddingDim % options.NumHeads != 0)
            throw new ArgumentOutOfRangeException(nameof(options), options.NumHeads, "NumHeads must divide EmbeddingDim.");
        if (!(options.DropoutRate >= 0 && options.DropoutRate < 1))
            throw new ArgumentOutOfRangeException(nameof(options), options.DropoutRate, "DropoutRate must be at least 0 and below 1.");
        if (options.WarmupSteps < 0)
            throw new ArgumentOutOfRangeException(nameof(options), options.WarmupSteps, "WarmupSteps cannot be negative.");
        if (!(options.MaxGradientNorm >= 0))
            throw new ArgumentOutOfRangeException(nameof(options), options.MaxGradientNorm, "MaxGradientNorm cannot be negative (0 = no limit).");
        double rate = MathHelper.GetNumericOperations<T>().ToDouble(options.LearningRate);
        foreach (var (name, value, valid) in new[]
        {
            (nameof(options.LearningRate), rate, rate > 0), (nameof(options.ReturnScale), options.ReturnScale, options.ReturnScale > 0),
            (nameof(options.WeightDecay), options.WeightDecay, options.WeightDecay >= 0),
            (nameof(options.TargetReturn), options.TargetReturn ?? 0, true),
        })
            if (!valid || double.IsNaN(value) || double.IsInfinity(value))
                throw new ArgumentOutOfRangeException(nameof(options), value, $"{name} is out of range.");
        return options;
    }

    /// <summary>
    /// AdamW as in appendix A. The authors' rate for update s (from 0) is lr * min((s + 1) / warmup, 1).
    /// </summary>
    private IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> CreatePaperOptimizer()
    {
        double rate = NumOps.ToDouble(_options.LearningRate), limit = _options.MaxGradientNorm;
        bool clips = limit > 0 && !double.IsPositiveInfinity(limit);
        var settings = new AdamWOptimizerOptions<T, Tensor<T>, Tensor<T>>
        {
            InitialLearningRate = rate,
            Beta1 = 0.9,
            Beta2 = 0.999,
            Epsilon = 1e-8,
            WeightDecay = _options.WeightDecay,
            UseAMSGrad = false,
            UseAdaptiveLearningRate = false,
            EnableGradientClipping = clips,
            GradientClippingMethod = GradientClippingMethod.ByNorm,
        };
        if (clips) settings.MaxGradientNorm = limit;
        if (_options.WarmupSteps > 1)
        {
            settings.LearningRateScheduler =
                new LinearWarmupScheduler(rate, _options.WarmupSteps - 1, warmupInitLr: rate / _options.WarmupSteps);
            settings.SchedulerStepMode = SchedulerStepMode.StepPerBatch;
        }

        return new AdamWOptimizer<T, Tensor<T>, Tensor<T>>(null, settings);
    }

    internal DecisionTransformerNetwork<T> Network => _transformerNetwork;
    [ParameterAlias(nameof(_transformerNetwork))]
    internal INeuralNetwork<T> TransformerNetwork => _transformerNetwork;
    internal IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> TransformerOptimizer => _networkOptimizer;
    internal int StoredTransitionCount => _trajectoryEnds.LastOrDefault();
    internal int StoredTrajectoryCount => _trajectories.Count;
    internal IReadOnlyList<T> CurrentContextReturnsToGo => _currentContext.ReturnsToGo;
    internal T[] GetStateMean() => _stateMean.ToArray();
    internal T[] GetStateStd() => _stateStd.ToArray();
    internal IReadOnlyList<T> GetStoredReturnsToGo(int trajectoryIndex)
    {
        var steps = _trajectories[trajectoryIndex].Steps;
        return Engine.TensorSlice(steps, [0, 0], [steps.Shape[0], 1]).ToVector().ToArray();
    }

    /// <inheritdoc/>
    public override ModelOptions GetOptions() => _options;

    /// <inheritdoc/>
    public override int FeatureCount => _options.StateSize;

    /// <inheritdoc/>
    internal override long? WeightUpdates => _updateCount;

    /// <inheritdoc/>
    private protected override int SavedLayoutVersion => 2;

    /// <inheritdoc/>
    protected override void RegisterComponents() => RegisterParameterComponent(_transformerNetwork);

    private T InitialReturnToGo() => _options.TargetReturn is double target ? NumOps.FromDouble(target) : _bestEpisodeReturn;

    #region Data

    /// <summary>Adds recorded episodes to the data the agent trains on.</summary>
    /// <param name="trajectories">
    /// The episodes, each its steps in order. Discrete actions are one-hot. When there are more transitions than
    /// <see cref="DecisionTransformerOptions{T}.BufferSize"/>, the oldest episodes are dropped.
    /// </param>
    public void LoadOfflineData(List<List<(Vector<T> state, Vector<T> action, T reward)>> trajectories)
    {
        if (trajectories is null) throw new ArgumentNullException(nameof(trajectories));
        var episodes = trajectories
            .Select(episode => episode.Select(step => Transition(step.state, step.action, step.reward)).ToList())
            .Where(episode => episode.Count > 0).ToList();
        foreach (var episode in episodes) AddEpisode(episode);
        DataChanged();
        if (_currentContext.Length == 0) ResetEpisode();
    }

    /// <inheritdoc/>
    public override void StoreExperience(Vector<T> state, Vector<T> action, T reward, Vector<T> nextState, bool done)
        => StoreExperience(state, action, reward, nextState, terminated: done, truncated: false);

    /// <inheritdoc/>
    /// <remarks>
    /// An episode joins the data when it ends. The returns-to-go of an episode that a time limit cut count its rewards up to
    /// the cut, as in the authors' code.
    /// </remarks>
    public override void StoreExperience(
        Vector<T> state, Vector<T> action, T reward, Vector<T> nextState, bool terminated, bool truncated)
    {
        _collecting.Add(Transition(state, action, reward));
        _runningReturn = NumOps.Subtract(_runningReturn, reward);
        // The next prediction reads the action that was taken, which an exploration strategy may have changed.
        if (_currentContext.Actions.Count > 0) _currentContext.Actions[_currentContext.Actions.Count - 1] = action;
        if (!terminated && !truncated) return;
        AddEpisode(_collecting);
        DataChanged();
        _collecting.Clear();
        ResetEpisode();
    }

    private Vector<T> Transition(Vector<T> state, Vector<T> action, T reward)
    {
        Expect(state, _options.StateSize, nameof(state));
        Expect(action, _options.ActionSize, nameof(action));
        return RLTensorOps.Concat(state, action, Vector<T>.CreateDefault(1, reward));
    }

    private static void Expect(Vector<T> vector, int length, string name)
    {
        if (vector is null) throw new ArgumentNullException(name);
        if (vector.Length != length) throw new ArgumentException($"{length} values are needed, not {vector.Length}.", name);
    }

    private void AddEpisode(IReadOnlyList<Vector<T>> steps)
    {
        int width = _options.StateSize + _options.ActionSize;
        var rows = RLTensorOps.StackRows(steps);
        var returnsToGo = RLTensorOps.ReverseLinearRecurrence(
            Engine.TensorSlice(rows, [0, width], [steps.Count, 1]).ToVector(), Vector<T>.CreateDefault(steps.Count, NumOps.One));
        var timesteps = RLTensorOps.CountsAs<T>(Vector<int>.FromEnumerable(
            Enumerable.Range(0, steps.Count).Select(t => Math.Min(t, _options.MaxEpisodeLength - 1))));
        _trajectories.Add(WithStatistics(Engine.TensorConcatenate(
        [
            Engine.Reshape(returnsToGo.AsTensor(), [steps.Count, 1]), Engine.TensorSlice(rows, [0, 0], [steps.Count, width]),
            Engine.Reshape(timesteps.AsTensor(), [steps.Count, 1]),
        ], 1)));
        T total = returnsToGo[0];
        if (_hasEpisodeReturn && !NumOps.GreaterThan(total, _bestEpisodeReturn)) return;
        _bestEpisodeReturn = total;
        _hasEpisodeReturn = true;
    }

    private Trajectory WithStatistics(Tensor<T> steps)
    {
        var states = Engine.TensorSlice(steps, [0, 1], [steps.Shape[0], _options.StateSize]);
        var mean = Engine.ReduceMean(states, [0], keepDims: true);
        var gaps = Engine.TensorBroadcastSubtract(states, mean);
        return new Trajectory(steps, mean, Engine.ReduceSum(Engine.TensorMultiply(gaps, gaps), [0], keepDims: true));
    }

    /// <summary>Drops the oldest episodes beyond the capacity, then counts the steps and combines the state statistics.</summary>
    private void DataChanged()
    {
        int stored = _trajectories.Sum(episode => episode.Length), drop = 0;
        while (drop < _trajectories.Count - 1 && stored > _options.BufferSize) stored -= _trajectories[drop++].Length;
        _trajectories.RemoveRange(0, drop);
        if (stored > _options.BufferSize)
        {
            var steps = _trajectories[0].Steps;
            _trajectories[0] = WithStatistics(Engine.TensorSlice(
                steps, [stored - _options.BufferSize, 0], [_options.BufferSize, steps.Shape[1]]));
        }

        CountSteps();
        int count = StoredTransitionCount, size = _options.StateSize;
        if (count == 0 || !_options.NormalizeStates) return;
        T share = NumOps.FromDouble(1.0 / count);
        var lengths = RLTensorOps.CountsAs<T>(Vector<int>.FromEnumerable(_trajectories.Select(episode => episode.Length)));
        var shares = Engine.TensorMultiplyScalar(Engine.Reshape(lengths.AsTensor(), [_trajectories.Count, 1]), share);
        var means = Engine.TensorConcatenate(_trajectories.Select(episode => episode.StateMean).ToArray(), 0);
        var mean = Engine.ReduceSum(Engine.TensorBroadcastMultiply(means, shares), [0], keepDims: true);
        var gaps = Engine.TensorBroadcastSubtract(means, mean);
        var between = Engine.ReduceSum(Engine.TensorBroadcastMultiply(Engine.TensorMultiply(gaps, gaps), shares), [0], keepDims: true);
        var within = Engine.ReduceSum(
            Engine.TensorConcatenate(_trajectories.Select(episode => episode.StateSpread).ToArray(), 0), [0], keepDims: true);
        var variance = Engine.TensorAdd(between, Engine.TensorMultiplyScalar(within, share));
        _stateMean = Engine.Reshape(mean, [size]).ToVector();
        _stateStd = Engine.Reshape(
            Engine.TensorAddScalar(Engine.TensorSqrt(variance), NumOps.FromDouble(MinimumDeviation)), [size]).ToVector();
    }

    private void CountSteps()
    {
        int total = 0;
        _trajectoryEnds = _trajectories.Select(episode => total += episode.Length).ToArray();
    }

    #endregion

    #region Acting

    /// <inheritdoc/>
    public override Vector<T> SelectAction(Vector<T> state, bool training = true)
        => SelectActionWithReturn(state, _runningReturn, training);

    /// <summary>Chooses the next action of the episode, asking for a given return from here to its end.</summary>
    /// <param name="state">The observation.</param>
    /// <param name="targetReturn">The return still to collect. Later steps ask for what is left of it after each reward.</param>
    /// <param name="training">
    /// Whether discrete actions are drawn from the model's distribution. Otherwise, and for continuous actions, it is the
    /// model's prediction.
    /// </param>
    /// <returns>The action, one-hot when actions are discrete.</returns>
    public Vector<T> SelectActionWithReturn(Vector<T> state, T targetReturn, bool training = true)
    {
        Expect(state, _options.StateSize, nameof(state));
        _runningReturn = targetReturn;
        _contextTimestep++;
        _currentContext.States.Add(state);
        _currentContext.ReturnsToGo.Add(targetReturn);
        if (_currentContext.Length > _options.ContextLength)
        {
            _currentContext.States.RemoveAt(0);
            _currentContext.ReturnsToGo.RemoveAt(0);
            _currentContext.Actions.RemoveAt(0);
        }

        int length = _currentContext.Length;
        var outputs = PredictContext(
            _currentContext.ReturnsToGo, _currentContext.States,
            Enumerable.Range(0, length).Select(i => i < length - 1 ? _currentContext.Actions[i] : null).ToList(),
            _contextTimestep - length);
        var chosen = Action(outputs[length - 1], sample: training);
        _currentContext.Actions.Add(chosen);
        return chosen;
    }

    private Vector<T> Action(Vector<T> output, bool sample)
    {
        if (_options.IsContinuous) return output;
        int best = RLTensorOps.ArgMax(output);
        return RLTensorOps.OneHot<T>(
            _options.ActionSize, sample ? RLTensorOps.SampleFromCdf(RLTensorOps.StableSoftmax(output), Random.NextDouble(), best) : best);
    }

    /// <summary>The model's outputs for a sequence of steps; an action that is not known yet is null.</summary>
    internal Vector<T>[] PredictContext(
        IReadOnlyList<T> returnsToGo, IReadOnlyList<Vector<T>> states, IReadOnlyList<Vector<T>?> actions, int firstTimestep)
    {
        int length = states.Count;
        if (length == 0 || length > _options.ContextLength || returnsToGo.Count != length || actions.Count != length)
            throw new ArgumentException("The context must hold 1..ContextLength timesteps with matching lists.");
        var rows = RLTensorOps.StackRows(Enumerable.Range(0, length)
            .Select(i => Row(returnsToGo[i], states[i], actions[i], firstTimestep + i)).ToList());
        _transformerNetwork.SetTrainingMode(false);
        return RLTensorOps.Rows(_transformerNetwork.Predict(ForNetwork(Engine.Reshape(rows, [1, length, rows.Shape[1]]))), length).ToArray();
    }

    // The action's slot is zero while it is unknown; the state token cannot see it.
    private Vector<T> Row(T returnToGo, Vector<T> state, Vector<T>? action, int timestep) => RLTensorOps.Concat(
        Vector<T>.CreateDefault(1, returnToGo), state, action ?? new Vector<T>(_options.ActionSize),
        Vector<T>.CreateDefault(1, NumOps.FromDouble(Math.Min(timestep, _options.MaxEpisodeLength - 1))));

    /// <summary>Scales the returns-to-go and standardizes the states of [batch, steps, row].</summary>
    private Tensor<T> ForNetwork(Tensor<T> rows)
    {
        var zero = new Vector<T>(1);
        var unscaled = Vector<T>.CreateDefault(_options.ActionSize + 1, NumOps.One);
        var shift = RLTensorOps.Concat(zero, _stateMean, new Vector<T>(_options.ActionSize + 1));
        var divisor = RLTensorOps.Concat(
            Vector<T>.CreateDefault(1, NumOps.FromDouble(_options.ReturnScale)), _stateStd, unscaled);
        return Engine.TensorBroadcastDivide(
            Engine.TensorBroadcastSubtract(rows, Engine.Reshape(shift.AsTensor(), [1, 1, shift.Length])),
            Engine.Reshape(divisor.AsTensor(), [1, 1, divisor.Length]));
    }

    /// <summary>The action for a state on its own, as the first step of an episode; the running episode does not change.</summary>
    /// <param name="input">The observation.</param>
    /// <returns>The action, one-hot when actions are discrete.</returns>
    public override Vector<T> Predict(Vector<T> input)
    {
        Expect(input, _options.StateSize, nameof(input));
        return Action(PredictContext([InitialReturnToGo()], [input], [null], 0)[0], sample: false);
    }

    /// <inheritdoc/>
    public override void ResetEpisode()
    {
        _currentContext = new SequenceContext<T>();
        _contextTimestep = 0;
        _runningReturn = InitialReturnToGo();
    }

    #endregion

    #region Training

    /// <summary>
    /// One update on a batch of sequences. As in the authors' code, a sequence starts at any stored step with equal probability
    /// and runs for K steps or to its episode's end.
    /// </summary>
    /// <returns>The loss, or 0 while no episode is stored.</returns>
    public override T Train()
    {
        int stored = StoredTransitionCount, k = _options.ContextLength;
        if (stored == 0) return NumOps.Zero;
        var sequences = Enumerable.Range(0, _options.BatchSize).Select(_ =>
        {
            int step = Random.Next(stored);
            int found = Array.BinarySearch(_trajectoryEnds, step);
            int index = found < 0 ? ~found : found + 1;
            var trajectory = _trajectories[index];
            int start = step - (_trajectoryEnds[index] - trajectory.Length);
            return Engine.TensorSlice(trajectory.Steps, [start, 0], [Math.Min(k, trajectory.Length - start), trajectory.Steps.Shape[1]]);
        }).ToList();
        return Update(sequences, k);
    }

    /// <summary>
    /// One supervised update: the action the agent should <see cref="Predict"/> for a state, which is the first step of an
    /// episode with the return it asks for.
    /// </summary>
    /// <param name="state">The observation.</param>
    /// <param name="target">The action, one-hot when actions are discrete.</param>
    public override void Train(Vector<T> state, Vector<T> target)
    {
        Expect(state, _options.StateSize, nameof(state));
        Expect(target, _options.ActionSize, nameof(target));
        Update([RLTensorOps.StackRows([Row(InitialReturnToGo(), state, target, 0)])], 1);
    }

    /// <summary>
    /// Trains on sequences of up to <paramref name="k"/> steps. Shorter ones are filled up at the end, where no real token can
    /// see the filling, so attention needs no mask; the filling has weight 0 in the loss.
    /// </summary>
    private T Update(IReadOnlyList<Tensor<T>> sequences, int k)
    {
        int width = _transformerNetwork.StepWidth, actions = _options.ActionSize;
        int steps = sequences.Sum(sequence => sequence.Shape[0]);
        T weight = NumOps.FromDouble(1.0 / ((double)steps * (_options.IsContinuous ? actions : 1)));
        var rows = Engine.TensorStack(sequences.Select(sequence => sequence.Shape[0] == k ? sequence
            : Engine.TensorConcatenate([sequence, new Tensor<T>([k - sequence.Shape[0], width])], 0)).ToArray(), 0);
        var weights = RLTensorOps.StackRows(sequences.Select(sequence => RLTensorOps.Concat(
            Vector<T>.CreateDefault(sequence.Shape[0], weight), new Vector<T>(k - sequence.Shape[0]))).ToList());
        var targets = Engine.TensorConcatenate(
        [
            Engine.TensorSlice(rows, [0, 0, 1 + _options.StateSize], [sequences.Count, k, actions]),
            Engine.Reshape(weights, [sequences.Count, k, 1]),
        ], 2);

        _transformerNetwork.SetTrainingMode(true);
        T loss = _transformerNetwork.TrainCustomTapeStep(
            ForNetwork(rows), targets, _transformerNetwork.ForwardForTraining, ActionLoss, _networkOptimizer);
        _transformerNetwork.SetTrainingMode(false);
        _updateCount++;
        return loss;
    }

    /// <summary>
    /// The weighted sum over all steps of the squared error of continuous actions or the cross-entropy of discrete ones.
    /// <paramref name="data"/> holds the actions and, in its last column, the weights.
    /// </summary>
    private Tensor<T> ActionLoss(Tensor<T> output, Tensor<T> data)
    {
        int batch = data.Shape[0], k = data.Shape[1], size = _options.ActionSize;
        var actions = Engine.TensorSlice(data, [0, 0, 0], [batch, k, size]);
        var weights = Engine.TensorSlice(data, [0, 0, size], [batch, k, 1]);
        Tensor<T> losses;
        if (_options.IsContinuous)
        {
            var errors = Engine.TensorSubtract(output, actions);
            losses = Engine.ReduceSum(Engine.TensorMultiply(errors, errors), [2], keepDims: true);
        }
        else
        {
            losses = Engine.TensorNegate(Engine.ReduceSum(
                Engine.TensorMultiply(Engine.TensorLogSoftmax(output, 2), actions), [2], keepDims: true));
        }

        return Engine.ReduceSum(Engine.TensorMultiply(losses, weights), [0, 1, 2], keepDims: false);
    }

    /// <summary>The gradient of the loss of <see cref="Train(Vector{T}, Vector{T})"/>, without an update.</summary>
    /// <param name="input">The observation.</param>
    /// <param name="target">The action, one-hot when actions are discrete.</param>
    /// <param name="lossFunction">
    /// Compares the network's output with the target; null means the mean squared error for continuous actions and the
    /// cross-entropy for discrete ones.
    /// </param>
    /// <returns>The gradient of every parameter.</returns>
    public Vector<T> ComputeGradients(Vector<T> input, Vector<T> target, ILossFunction<T>? lossFunction = null)
    {
        Expect(input, _options.StateSize, nameof(input));
        Expect(target, _options.ActionSize, nameof(target));
        var row = RLTensorOps.StackRows([Row(InitialReturnToGo(), input, target, 0)]);
        return _transformerNetwork.ComputeGradients(
            ForNetwork(Engine.Reshape(row, [1, 1, row.Shape[1]])), Engine.Reshape(target.AsTensor(), [1, 1, target.Length]),
            lossFunction ?? LossFunction);
    }

    #endregion

    #region Saved state

    /// <inheritdoc/>
    protected override void RegisterState(AiDotNet.Models.ModelStateRegistry<T> state)
    {
        base.RegisterState(state);
        int width = 2 + _options.StateSize + _options.ActionSize;
        int[] lengths = [];
        state.Declare("DecisionTransformerAgent.trajectoryLengths",
            () => _options.SaveReplayBuffer ? _trajectories.Select(episode => episode.Length).ToArray() : [], value => lengths = value ?? []);
        state.Declare("DecisionTransformerAgent.trajectories",
            () => _options.SaveReplayBuffer && _trajectories.Count > 0
                ? Engine.TensorConcatenate(_trajectories.Select(episode => episode.Steps).ToArray(), 0) : null,
            value => RestoreTrajectories(lengths, value, width));
        state.Declare("DecisionTransformerAgent.collecting", () => Stacked(_collecting), value =>
        {
            _collecting.Clear();
            _collecting.AddRange(SavedRows(value, width - 1));
        });
        state.Declare("DecisionTransformerAgent.context", () => Stacked(Enumerable.Range(0, _currentContext.Length)
            .Select(i => Row(_currentContext.ReturnsToGo[i], _currentContext.States[i], _currentContext.Actions[i], 0)).ToList()), value =>
        {
            var rows = SavedRows(value, width);
            _currentContext = new SequenceContext<T>
            {
                ReturnsToGo = rows.Select(row => row[0]).ToList(),
                States = rows.Select(row => row.GetSubVector(1, _options.StateSize)).ToList(),
                Actions = rows.Select(row => row.GetSubVector(1 + _options.StateSize, _options.ActionSize)).ToList(),
            };
        });
    }

    private static Tensor<T>? Stacked(IReadOnlyList<Vector<T>> rows) => rows.Count == 0 ? null : RLTensorOps.StackRows(rows);

    private static List<Vector<T>> SavedRows(Tensor<T>? rows, int width)
    {
        if (rows is null) return [];
        if (rows.Rank != 2 || rows.Shape[1] != width)
            throw new InvalidDataException("The saved steps do not fit the agent's options.");
        return RLTensorOps.Rows(rows, rows.Shape[0]);
    }

    private void RestoreTrajectories(int[] lengths, Tensor<T>? steps, int width)
    {
        if (lengths.Any(length => length <= 0) || lengths.Sum(length => (long)length) != (steps?.Shape[0] ?? 0)
            || (steps is not null && (steps.Rank != 2 || steps.Shape[1] != width)))
            throw new InvalidDataException("The saved episodes do not fit the agent's options.");
        _trajectories.Clear();
        int read = 0;
        foreach (int length in lengths)
        {
            if (steps is not null) _trajectories.Add(WithStatistics(Engine.TensorSlice(steps, [read, 0], [length, width])));
            read += length;
        }

        CountSteps();
    }

    #endregion

    /// <inheritdoc/>
    public override Dictionary<string, T> GetMetrics()
    {
        return new Dictionary<string, T>
        {
            ["updates"] = NumOps.FromDouble(_updateCount),
            ["buffer_size"] = NumOps.FromDouble(StoredTransitionCount),
        };
    }

    /// <inheritdoc/>
    public override ModelMetadata<T> GetModelMetadata()
    {
        return new ModelMetadata<T>
        {
            AdditionalInfo = new Dictionary<string, object>
            {
                ["ModelName"] = "DecisionTransformer",
                ["StateSize"] = _options.StateSize,
                ["ActionSize"] = _options.ActionSize,
                ["IsContinuous"] = _options.IsContinuous,
                ["EmbeddingDim"] = _options.EmbeddingDim,
                ["NumLayers"] = _options.NumLayers,
                ["NumHeads"] = _options.NumHeads,
                ["ContextLength"] = _options.ContextLength,
            },
        };
    }
}
