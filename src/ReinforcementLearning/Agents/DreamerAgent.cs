using AiDotNet.ActivationFunctions;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Initialization;
using AiDotNet.Interfaces;
using AiDotNet.LossFunctions;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Optimizers;
using AiDotNet.ReinforcementLearning.ReplayBuffers;
using AiDotNet.Tensors.Engines.Autodiff;

namespace AiDotNet.ReinforcementLearning.Agents.Dreamer;

/// <summary>
/// Dreamer agent (Hafner et al. 2020, "Dream to Control: Learning Behaviors by Latent Imagination").
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// <b>World model (Section 4, Equations 9-10; Appendix A).</b> A recurrent state-space model (RSSM, Hafner et
/// al. 2018) whose model state s_t = (h_t, z_t) pairs a deterministic GRU state h_t
/// (<see cref="DreamerOptions{T}.DeterministicSize"/>) with a diagonal-Gaussian stochastic state z_t
/// (<see cref="DreamerOptions{T}.StochasticSize"/>):
/// h_t = GRU(h_{t-1}, [z_{t-1}, a_{t-1}]); transition (prior) p(z_t | h_t); representation (posterior)
/// q(z_t | h_t, e_t) with e_t = enc(o_t); observation model q(o_t | s_t); reward model q(r_t | s_t); and, for
/// tasks with early termination, a discount model trained toward the soft labels 0 and gamma (Section 3,
/// Appendix A). The model maximises Equation 10 on <see cref="DreamerOptions{T}.BatchLength"/>-step sequences
/// drawn from the replay data: reconstruction + <see cref="DreamerOptions{T}.RewardScale"/> * reward
/// + <see cref="DreamerOptions{T}.ContinueScale"/> * discount log-likelihoods, minus
/// <see cref="DreamerOptions{T}.KLScale"/> * KL(posterior || prior) clipped below
/// <see cref="DreamerOptions{T}.FreeNats"/>. (The paper writes the representation model as p and the transition
/// model as q; this class uses the RSSM's posterior / prior names.)
/// </para>
/// <para>
/// <b>Behaviour learning (Section 3, Equations 2-8).</b> From every posterior state of the sampled sequences
/// the agent imagines <see cref="DreamerOptions{T}.ImaginationHorizon"/> steps with the transition model and
/// a tanh-transformed Gaussian action model (Equation 3), computes the V-lambda targets of Equation 6, and
/// trains the action model by backpropagating V-lambda through the imagined dynamics (Equation 7) and the
/// value model by regressing V-lambda (Equation 8). The world model is fixed while behaviours are learned.
/// </para>
/// <para><b>For Beginners:</b>
/// Dreamer learns a "mental model" of how the environment works, then uses that
/// model to imagine future scenarios and plan actions - like chess players
/// thinking multiple moves ahead.
///
/// Key components:
/// - **Representation Model**: Combines the agent's memory with the current observation
/// - **Transition Model**: Predicts the next latent state without seeing the observation
/// - **Reward / Discount Models**: Predict rewards and whether the episode continues
/// - **Value Model**: Estimates how good an imagined state is
/// - **Action Model**: Learns the policy entirely in imagination
///
/// Advantages: Sample efficient, works with images, enables planning
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Create a Dreamer agent for an 8-dimensional observation and 2 continuous actions
/// var options = new DreamerOptions&lt;double&gt; { StateSize = 8, ActionSize = 2 };
/// var agent = new DreamerAgent&lt;double&gt;(options);
///
/// // Act: the agent filters its latent belief over the episode and returns an action in [-1, 1]
/// var observation = new Vector&lt;double&gt;(new double[8]);
/// var action = agent.SelectAction(observation);
/// </code>
/// </example>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.ReinforcementLearningAgent)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelTask(ModelTask.Classification)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("Dream to Control: Learning Behaviors by Latent Imagination",
    "https://arxiv.org/abs/1912.01603",
    Year = 2020,
    Authors = "Hafner, D., Lillicrap, T., Ba, J., & Norouzi, M.")]
[PaperOptimizer(OptimizerKind.Adam,
                Source = "Hafner et al. 2020, Learning updates: batches of 50 sequences of length 50 "
                        + "train the world, value and action models using Adam. No single learning rate "
                        + "is declared because the paper sets 6e-4, 8e-5 and 8e-5 for those three models "
                        + "respectively, and one optimizer over all of them could not honour any single "
                        + "value. No reference batch size is declared either, since the batch is given "
                        + "as sequences rather than examples.")]
public partial class DreamerAgent<T> : OffPolicyAgentBase<T>
{
    /// <summary>Lower bound added to the RSSM's softplus standard deviations (PlaNet / Dreamer RSSM, min_stddev 0.1).</summary>
    private const double MinimumStateStd = 0.1;

    /// <summary>"The action model outputs a tanh mean scaled by a factor of 5" (Appendix A).</summary>
    private const double ActionMeanScale = 5.0;

    /// <summary>Initial standard deviation of the action distribution before the tanh (authors' implementation, init_std 5).</summary>
    private const double ActionInitialStd = 5.0;

    /// <summary>Lower bound of the action model's standard deviation (authors' implementation, min_std 1e-4).</summary>
    private const double MinimumActionStd = 1e-4;

    private readonly DreamerOptions<T> _options;

    // The world model: the RSSM and the models that read its state s_t = [h_t, z_t].
    private readonly NeuralNetwork<T> _encoderNetwork;           // o_t -> e_t (three dense ELU layers)
    private readonly NeuralNetwork<T> _transitionInputNetwork;   // [z_{t-1}, a_{t-1}] -> x_t (dense ELU)
    private readonly NeuralNetwork<T> _gruInputNetwork;          // x_t -> its part of the GRU's update gate, reset gate and candidate
    private readonly NeuralNetwork<T> _gruRecurrentNetwork;      // h_{t-1} -> its part of the same three
    private readonly NeuralNetwork<T> _priorNetwork;             // h_t -> (mean, std) of p(z_t | h_t)
    private readonly NeuralNetwork<T> _posteriorNetwork;         // [h_t, e_t] -> (mean, std) of q(z_t | h_t, e_t)
    private readonly NeuralNetwork<T> _observationNetwork;       // s_t -> mean of q(o_t | s_t)
    private readonly NeuralNetwork<T> _rewardNetwork;            // s_t -> mean of q(r_t | s_t)
    private readonly NeuralNetwork<T> _continueNetwork;          // s_t -> logit of the discount predictor

    private readonly NeuralNetwork<T> _actorNetwork;             // s_t -> (mean, std) before the tanh of q(a_t | s_t)
    private readonly NeuralNetwork<T> _valueNetwork;             // s_t -> v(s_t)

    // Figure 3c: "encodes the history of the episode to compute the current model state".
    [Buffer]
    private Vector<T> _beliefDeterministic;
    [Buffer]
    private Vector<T> _beliefStochastic;
    [Buffer]
    private Vector<T> _previousAction;
    private bool _beliefActive;

    [Scratch]
    private readonly EpisodeRuns _runs = new();
    [Scratch]
    private WorldModelTerms _lastWorldModelTerms;
    [Scratch]
    private int _lastSequenceLength;

    /// <summary>Creates an agent for four observed values and one action, with the paper's settings.</summary>
    public DreamerAgent() : this(new DreamerOptions<T>())
    {
    }

    /// <summary>Creates an agent.</summary>
    /// <param name="options">The agent's settings.</param>
    public DreamerAgent(DreamerOptions<T> options) : base(options, Checked(options).LearningRate, new MeanSquaredErrorLoss<T>())
    {
        _options = options;
        int observation = options.StateSize, action = options.ActionSize, hidden = options.HiddenSize;
        int deterministic = options.DeterministicSize, stochastic = options.StochasticSize, state = deterministic + stochastic;

        // Appendix A: "implement all other functions as three dense layers of size 300 with ELU activations"; the RSSM's own
        // layers have the width of the deterministic state, as in PlaNet.
        IActivationFunction<T> elu = new ELUActivation<T>(), linear = new IdentityActivation<T>();
        // Keras starts dense layers and a GRU's input weights from Glorot's uniform distribution, a GRU's recurrent weights from
        // orthogonal ones, and biases at 0.
        IInitializationStrategy<T> glorot = new GlorotUniformInitializationStrategy<T>(Random);
        IInitializationStrategy<T> orthogonal = new OrthogonalInitializationStrategy<T>(1.0, Random);
        ILayer<T> Dense(int width, IActivationFunction<T> activation, bool recurrent = false)
            => new DenseLayer<T>(width, activation, recurrent ? orthogonal : glorot);
        NeuralNetwork<T> Network(T rate, int inputs, params ILayer<T>[] layers)
            => CreateNetwork(inputs, ((LayerBase<T>)layers[layers.Length - 1]).GetOutputShape()[0], [.. layers], Optimizer(rate));
        NeuralNetwork<T> Head(T rate, int outputs)
            => Network(rate, state, Dense(hidden, elu), Dense(hidden, elu), Dense(hidden, elu), Dense(outputs, linear));

        T model = options.LearningRate;
        _encoderNetwork = Network(model, observation, Dense(hidden, elu), Dense(hidden, elu), Dense(hidden, elu));
        _transitionInputNetwork = Network(model, stochastic + action, Dense(deterministic, elu));
        _gruInputNetwork = Network(model, deterministic, Dense(3 * deterministic, linear));
        _gruRecurrentNetwork = Network(model, deterministic, Dense(3 * deterministic, linear, recurrent: true));
        _priorNetwork = Network(model, deterministic, Dense(deterministic, elu), Dense(2 * stochastic, linear));
        _posteriorNetwork = Network(model, deterministic + hidden, Dense(deterministic, elu), Dense(2 * stochastic, linear));
        _observationNetwork = Head(model, observation);
        _rewardNetwork = Head(model, 1);
        _continueNetwork = Head(model, 1);
        _actorNetwork = Head(options.ActorLearningRate, 2 * action);
        _valueNetwork = Head(options.ValueLearningRate, 1);
        Networks.AddRange(
        [
            _encoderNetwork, _transitionInputNetwork, _gruInputNetwork, _gruRecurrentNetwork, _priorNetwork, _posteriorNetwork,
            _observationNetwork, _rewardNetwork, _continueNetwork, _actorNetwork, _valueNetwork,
        ]);
        foreach (var network in Networks) SaveOptimizerOf(network);

        _beliefDeterministic = new Vector<T>(deterministic);
        _beliefStochastic = new Vector<T>(stochastic);
        _previousAction = new Vector<T>(action);
        _lastWorldModelTerms = new WorldModelTerms(NumOps.Zero, NumOps.Zero, NumOps.Zero, NumOps.Zero, NumOps.Zero);
    }

    private static DreamerOptions<T> Checked(DreamerOptions<T> options)
    {
        if (options is null) throw new ArgumentNullException(nameof(options));
        Positive(options.DeterministicSize, nameof(options.DeterministicSize));
        Positive(options.StochasticSize, nameof(options.StochasticSize));
        Positive(options.HiddenSize, nameof(options.HiddenSize));
        Positive(options.BatchLength, nameof(options.BatchLength));
        Positive(options.ImaginationHorizon, nameof(options.ImaginationHorizon));
        var ops = MathHelper.GetNumericOperations<T>();
        foreach (var (name, value) in new[]
        {
            (nameof(options.LearningRate), ops.ToDouble(options.LearningRate)),
            (nameof(options.ActorLearningRate), ops.ToDouble(options.ActorLearningRate)),
            (nameof(options.ValueLearningRate), ops.ToDouble(options.ValueLearningRate)),
        })
            if (!(value > 0.0) || double.IsInfinity(value)) throw new ArgumentOutOfRangeException(nameof(options), value, $"{name} must be positive and finite.");
        foreach (var (name, value) in new[]
        {
            (nameof(options.KLScale), options.KLScale), (nameof(options.FreeNats), options.FreeNats),
            (nameof(options.RewardScale), options.RewardScale), (nameof(options.ContinueScale), options.ContinueScale),
            (nameof(options.ExplorationNoise), options.ExplorationNoise), (nameof(options.MaxGradientNorm), options.MaxGradientNorm),
        })
            if (!(value >= 0.0) || double.IsInfinity(value)) throw new ArgumentOutOfRangeException(nameof(options), value, $"{name} must be finite and at least 0.");
        if (!(options.Lambda >= 0.0 && options.Lambda <= 1.0))
            throw new ArgumentOutOfRangeException(nameof(options), options.Lambda, "Lambda must be from 0 to 1.");
        double tau = ops.ToDouble(options.TargetUpdateTau);
        if (tau != 1.0) throw new ArgumentOutOfRangeException(nameof(options), tau, "Dreamer has no target network, so TargetUpdateTau must stay 1.");
        if (options.UsePrioritizedReplay) throw new ArgumentException("Dreamer draws whole sequences, so UsePrioritizedReplay must stay false.", nameof(options));
        return options;
    }

    // The authors train with TensorFlow's Adam, whose epsilon is 1e-7.
    private IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> Optimizer(T rate) => _options.OptimizerFactory?.Invoke()
        ?? new AdamOptimizer<T, Tensor<T>, Tensor<T>>(null, new AdamOptimizerOptions<T, Tensor<T>, Tensor<T>>
        {
            InitialLearningRate = NumOps.ToDouble(rate),
            Beta1 = 0.9,
            Beta2 = 0.999,
            Epsilon = 1e-7,
            UseAdaptiveLearningRate = false,
            UseAMSGrad = false,
            EnableGradientClipping = false,
        });

    /// <inheritdoc/>
    /// <remarks>In the order of <see cref="DeepReinforcementLearningAgentBase{T}.Networks"/>.</remarks>
    protected override void RegisterComponents()
    {
        foreach (var network in Networks) RegisterParameterComponent(network);
    }

    /// <inheritdoc/>
    protected override void OnParametersRestored()
    {
        base.OnParametersRestored();
        if (RestoringSavedState) _runs.Forget();
    }

    /// <inheritdoc/>
    internal override void ApplyTrainingOptions(Configuration.RLTrainingOptions<T> options)
    {
        RejectTrainingOption(options.UsePrioritizedReplay, nameof(options.UsePrioritizedReplay));
        base.ApplyTrainingOptions(options);
    }

    /// <inheritdoc/>
    private protected override void ApplyTargetUpdateFrequency(int frequency)
        => RejectTrainingOption(true, nameof(Configuration.RLTrainingOptions<T>.TargetNetworkConfig));

    #region Acting

    /// <summary>Updates the model state with an observation and chooses the next action of the episode.</summary>
    /// <param name="state">The observation.</param>
    /// <param name="training">
    /// Whether to explore: actions are random for the first <see cref="OffPolicyAgentOptions{T}.WarmupSteps"/> steps and have
    /// <see cref="DreamerOptions{T}.ExplorationNoise"/> added after them.
    /// </param>
    /// <returns>The action, each value from -1 to 1.</returns>
    public override Vector<T> SelectAction(Vector<T> state, bool training = true)
    {
        if (!_beliefActive)
        {
            _beliefDeterministic = new Vector<T>(_options.DeterministicSize);
            _beliefStochastic = new Vector<T>(_options.StochasticSize);
            _previousAction = new Vector<T>(_options.ActionSize);
        }

        bool random = DrawsWarmupAction(training);
        var (action, deterministic, stochastic) = Act(_beliefDeterministic, _beliefStochastic, _previousAction, state, training);
        if (random)
            action = new Vector<double>(Enumerable.Range(0, _options.ActionSize).Select(_ => 2.0 * Random.NextDouble() - 1.0))
                .AsTensor().Cast<T>().ToVector();
        _beliefDeterministic = deterministic;
        _beliefStochastic = stochastic;
        _previousAction = action;
        _beliefActive = true;
        return action;
    }

    /// <summary>The action for an observation on its own, as the first step of an episode; the running episode does not change.</summary>
    /// <param name="input">The observation.</param>
    /// <returns>The most likely action.</returns>
    public override Vector<T> Predict(Vector<T> input) => Act(
        new Vector<T>(_options.DeterministicSize), new Vector<T>(_options.StochasticSize), new Vector<T>(_options.ActionSize), input,
        explore: false).Action;

    /// <summary>
    /// One step of the filter and the policy. While exploring, z_t is a draw from the posterior and the action has noise added;
    /// otherwise both are their distribution's centre.
    /// </summary>
    private (Vector<T> Action, Vector<T> Deterministic, Vector<T> Stochastic) Act(
        Vector<T> deterministic, Vector<T> stochastic, Vector<T> previousAction, Vector<T> observation, bool explore)
    {
        if (observation is null) throw new ArgumentNullException(nameof(observation));
        if (observation.Length != _options.StateSize)
            throw new ArgumentException($"An observation has {_options.StateSize} values, not {observation.Length}.", nameof(observation));

        static Tensor<T> Infer(NeuralNetwork<T> network, Tensor<T> x) => network.Predict(x);
        var (h, _, _) = ImagineStep(Row(stochastic), Row(previousAction), Row(deterministic), Infer);
        var (posteriorMean, posteriorStd) = Posterior(h, Infer(_encoderNetwork, Row(observation)), Infer);
        var z = explore
            ? Engine.TensorAdd(posteriorMean, Engine.TensorMultiply(posteriorStd, StandardNormalTensor(1, _options.StochasticSize)))
            : posteriorMean;

        // Equation 3 with epsilon = 0.
        var action = Engine.TensorTanh(ActionDistribution(Infer(_actorNetwork, Engine.TensorConcatenate([h, z], axis: 1))).Mean).ToVector();
        if (explore)
        {
            // Appendix A: "executing the predicted mode action with Normal(0, 0.3) exploration noise".
            var noise = Engine.Multiply(StandardNormalTensor(1, _options.ActionSize).ToVector(), NumOps.FromDouble(_options.ExplorationNoise));
            action = Engine.Clamp(Engine.Add(action, noise), NumOps.FromDouble(-1.0), NumOps.One);
        }

        return (action, h.ToVector(), z.ToVector());
    }

    /// <inheritdoc/>
    /// <remarks>Only a real ending teaches the discount model that the episode stops; an episode that a time limit cut just ends its sequence.</remarks>
    public override void StoreExperience(
        Vector<T> state, Vector<T> action, T reward, Vector<T> nextState, bool terminated, bool truncated)
    {
        static void Expect(Vector<T> vector, int length, string name)
        {
            if (vector is null) throw new ArgumentNullException(name);
            if (vector.Length != length) throw new ArgumentException($"{length} values are needed, not {vector.Length}.", name);
        }

        Expect(state, _options.StateSize, nameof(state));
        Expect(nextState, _options.StateSize, nameof(nextState));
        Expect(action, _options.ActionSize, nameof(action));
        base.StoreExperience(state, action, reward, nextState, terminated, truncated);
        // The filter reads the action that was taken, which an exploration strategy may have changed.
        _previousAction = action;
        if (terminated || truncated) _beliefActive = false;
    }

    /// <inheritdoc/>
    public override void ResetEpisode()
    {
        base.ResetEpisode();
        _beliefActive = false;
    }

    #endregion

    #region Training

    /// <inheritdoc/>
    private protected override void AddToReplay(Experience<T, Vector<T>, Vector<T>> experience)
    {
        base.AddToReplay(experience);
        _runs.Add(experience.Done || experience.Truncated, Replay.Count);
    }

    /// <summary>
    /// One update of all models on a batch of sequences. They have <see cref="DreamerOptions{T}.BatchLength"/> transitions, or as
    /// many as the longest stored episode while none is that long, and every start that leaves enough of them is equally likely.
    /// </summary>
    private protected override T Update(ReplaySample<T> sample)
    {
        var buffer = SequentialReplay;
        _runs.Follow(buffer);
        int length = Math.Min(_options.BatchLength, _runs.Longest);
        var starts = _runs.Draw(length, sample.Count, Random);
        return UpdateOn(starts.Select(start => ReplayBufferSequences.From(buffer, (buffer.Cursor + start) % buffer.Entries.Count, length)).ToList());
    }

    /// <summary>
    /// One update on sequences of equal length. As in the authors' code, all three losses are those of the weights before the
    /// update.
    /// </summary>
    internal T UpdateOn(IReadOnlyList<List<Experience<T, Vector<T>, Vector<T>>>> sequences)
    {
        T gamma = DiscountFactor;
        var data = Lay(sequences, gamma);
        _lastSequenceLength = data.Length;

        using var tape = new GradientTape<T>();
        var (loss, start) = WorldModelLoss(data);
        // The behaviour's tapes are nested and step only the actor and the value model, so the world model's gradient is still
        // that of the weights it ran with.
        var (actorLoss, valueLoss) = TrainBehaviour(start, gamma);

        var members = new List<NeuralNetworkBase<T>>
        {
            _encoderNetwork, _transitionInputNetwork, _gruInputNetwork, _gruRecurrentNetwork, _priorNetwork, _posteriorNetwork,
            _observationNetwork, _rewardNetwork,
        };
        if (PredictsDiscount) members.Add(_continueNetwork);
        T modelLoss = Step(tape, loss, members);
        return NumOps.Add(modelLoss, NumOps.Add(actorLoss, valueLoss));
    }

    private bool PredictsDiscount => _options.ContinueScale > 0.0;

    // "scale down gradient norms that exceed 100" (Appendix A): the authors clip each optimizer's variables as one group.
    private T Step(GradientTape<T> tape, Tensor<T> loss, IEnumerable<NeuralNetworkBase<T>> members) => NeuralNetworkBase<T>.StepOnTape(
        tape, loss, members.Select(network => (network, (IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>?)null)).ToList(), _options.MaxGradientNorm);

    /// <summary>
    /// Row t * batch + b of every tensor belongs to sequence b at step t. The observations have one step more: the first is
    /// the state before the sequence's first transition.
    /// </summary>
    private SequenceBatch Lay(IReadOnlyList<List<Experience<T, Vector<T>, Vector<T>>>> sequences, T gamma)
    {
        int batch = sequences.Count, length = sequences[0].Count;
        var transitions = Enumerable.Range(0, length).SelectMany(t => sequences.Select(sequence => sequence[t])).ToList();
        var observations = RLTensorOps.Batch(
            sequences.Select(sequence => sequence[0].State).Concat(transitions.Select(transition => transition.NextState)), _options.StateSize);
        var actions = SplitRows(RLTensorOps.Batch(transitions.Select(transition => transition.Action), _options.ActionSize), length, batch);
        var rewards = new Tensor<T>([length * batch, 1], Vector<T>.FromEnumerable(transitions.Select(transition => transition.Reward)));
        // "a binary classifier that is trained towards the soft labels of 0 and gamma" (Appendix A).
        var discounts = new Tensor<T>([length * batch, 1], Vector<T>.FromEnumerable(
            transitions.Select(transition => transition.Done ? NumOps.Zero : gamma)));
        return new SequenceBatch(observations, actions, rewards, discounts, batch, length);
    }

    /// <summary>
    /// The negative of Equation 10 on the open tape, and the posterior states imagination starts from.
    /// </summary>
    private (Tensor<T> Loss, ImaginationStart Start) WorldModelLoss(SequenceBatch data)
    {
        int batch = data.Batch, length = data.Length, stochasticSize = _options.StochasticSize;
        var embeddings = SplitRows(_encoderNetwork.ForwardForTraining(data.Observations), length + 1, batch);
        var h = new Tensor<T>([batch, _options.DeterministicSize]);
        var z = new Tensor<T>([batch, stochasticSize]);
        // Every sequence starts from the zero state and a zero previous action.
        var previousAction = new Tensor<T>([batch, _options.ActionSize]);
        var deterministicStates = new Tensor<T>[length + 1];
        var stochasticStates = new Tensor<T>[length + 1];
        var divergences = new Tensor<T>[length + 1];
        for (int t = 0; t <= length; t++)
        {
            var (next, priorMean, priorStd) = ImagineStep(z, t == 0 ? previousAction : data.Actions[t - 1], h, Forward);
            var (posteriorMean, posteriorStd) = Posterior(next, embeddings[t], Forward);
            // Reparameterised, so the reconstruction's gradient reaches the representation model.
            z = Engine.TensorAdd(posteriorMean, Engine.TensorMultiply(posteriorStd, StandardNormalTensor(batch, stochasticSize)));
            h = next;
            deterministicStates[t] = h;
            stochasticStates[t] = z;
            divergences[t] = GaussianKl(posteriorMean, posteriorStd, priorMean, priorStd);
        }

        var allDeterministic = Engine.TensorConcatenate(deterministicStates, axis: 0);
        var allStochastic = Engine.TensorConcatenate(stochasticStates, axis: 0);
        var features = Engine.TensorConcatenate([allDeterministic, allStochastic], axis: 1);
        var nextFeatures = Engine.TensorNarrow(features, 0, batch, length * batch);
        T half = NumOps.FromDouble(0.5);

        // J_O and J_R: Gaussian log-likelihoods with unit variance, the observation's summed over its values.
        var reconstructionError = Engine.TensorSubtract(Forward(_observationNetwork, features), data.Observations);
        var reconstruction = Engine.TensorMultiplyScalar(
            MeanAll(Engine.ReduceSum(Engine.TensorSquare(reconstructionError), [1], keepDims: false)), half);
        var rewardError = Engine.TensorSubtract(Forward(_rewardNetwork, nextFeatures), data.Rewards);
        var reward = Engine.TensorMultiplyScalar(MeanAll(Engine.TensorSquare(rewardError)), half);

        // J_D: the mean KL divergence, which has no gradient below the free nats.
        var divergence = MeanAll(Engine.TensorConcatenate(divergences, axis: 0));
        var clippedDivergence = Engine.TensorMax(divergence, NumOps.FromDouble(_options.FreeNats));
        var total = Engine.TensorAdd(reconstruction, Engine.TensorAdd(
            Engine.TensorMultiplyScalar(reward, NumOps.FromDouble(_options.RewardScale)),
            Engine.TensorMultiplyScalar(clippedDivergence, NumOps.FromDouble(_options.KLScale))));

        T discountTerm = NumOps.Zero;
        if (PredictsDiscount)
        {
            // The Bernoulli log-likelihood of a soft label y under logit l is y l - softplus(l).
            var logits = Forward(_continueNetwork, nextFeatures);
            var discount = MeanAll(Engine.TensorSubtract(Engine.Softplus(logits), Engine.TensorMultiply(data.Discounts, logits)));
            total = Engine.TensorAdd(total, Engine.TensorMultiplyScalar(discount, NumOps.FromDouble(_options.ContinueScale)));
            discountTerm = RLTensorOps.FirstValue(discount);
        }

        _lastWorldModelTerms = new WorldModelTerms(
            RLTensorOps.FirstValue(reconstruction), RLTensorOps.FirstValue(reward), RLTensorOps.FirstValue(divergence), discountTerm,
            RLTensorOps.FirstValue(total));

        // Section 3: imagined trajectories start at the model states of the sequences, without a gradient. The last states may
        // be where an episode ended; as in the authors' code none of them is a start when endings are predicted.
        int starts = (PredictsDiscount ? length : length + 1) * batch;
        return (total, new ImaginationStart(
            Detach(Engine.TensorNarrow(allDeterministic, 0, 0, starts)), Detach(Engine.TensorNarrow(allStochastic, 0, 0, starts))));
    }

    /// <summary>
    /// Equations 7 and 8 on one imagined rollout: the actor climbs its lambda-returns through the model, and the value model
    /// follows the same returns without their gradient. Neither step changes the world model.
    /// </summary>
    private (T ActorLoss, T ValueLoss) TrainBehaviour(ImaginationStart start, T gamma)
    {
        int rows = start.Deterministic.Shape[0], horizon = _options.ImaginationHorizon;
        T actorLoss;
        Tensor<T> valueStates, targets, targetWeights;
        using (var tape = new GradientTape<T>())
        {
            Tensor<T> h = start.Deterministic, z = start.Stochastic;
            var trajectory = new Tensor<T>[horizon + 1];
            trajectory[0] = Engine.TensorConcatenate([h, z], axis: 1);
            for (int k = 0; k < horizon; k++)
            {
                // As in the authors' code the actor reads the state without its gradient; the action's own gradient still flows
                // into the transition model and on to every later state.
                var (mean, std) = ActionDistribution(Forward(_actorNetwork, Engine.StopGradient(trajectory[k])));
                // Equation 3: a = tanh(mean + std * noise).
                var action = Engine.TensorTanh(Engine.TensorAdd(mean, Engine.TensorMultiply(std, StandardNormalTensor(rows, _options.ActionSize))));
                var (next, priorMean, priorStd) = ImagineStep(z, action, h, Forward);
                z = Engine.TensorAdd(priorMean, Engine.TensorMultiply(priorStd, StandardNormalTensor(rows, _options.StochasticSize)));
                h = next;
                trajectory[k + 1] = Engine.TensorConcatenate([h, z], axis: 1);
            }

            var states = Engine.TensorConcatenate(trajectory, axis: 0);
            var rewards = SplitRows(Forward(_rewardNetwork, states), horizon + 1, rows);
            var values = SplitRows(Forward(_valueNetwork, states), horizon + 1, rows);
            // The discount model predicts gamma * P(the episode goes on): its labels are 0 and gamma.
            var discounts = SplitRows(PredictsDiscount
                ? Engine.TensorSigmoid(Forward(_continueNetwork, states))
                : new Tensor<T>([(horizon + 1) * rows, 1], Vector<T>.CreateDefault((horizon + 1) * rows, gamma)), horizon + 1, rows);
            var returns = Engine.TensorConcatenate(ComputeLambdaReturns(rewards, values, discounts, NumOps.FromDouble(_options.Lambda)), axis: 0);
            var weights = Engine.TensorConcatenate(CumulativeDiscountWeights(discounts), axis: 0);

            int targeted = horizon * rows;
            valueStates = Detach(Engine.TensorNarrow(states, 0, 0, targeted));
            targets = Detach(Engine.TensorNarrow(returns, 0, 0, targeted));
            targetWeights = Detach(Engine.TensorNarrow(weights, 0, 0, targeted));
            // Only the actor's weights are differentiated: the models pass the gradient on and stay as they are.
            actorLoss = Step(tape, Engine.TensorNegate(MeanAll(Engine.TensorMultiply(weights, returns))), [_actorNetwork]);
        }

        using (var tape = new GradientTape<T>())
        {
            var error = Engine.TensorSubtract(Forward(_valueNetwork, valueStates), targets);
            var loss = Engine.TensorMultiplyScalar(
                MeanAll(Engine.TensorMultiply(targetWeights, Engine.TensorSquare(error))), NumOps.FromDouble(0.5));
            return (actorLoss, Step(tape, loss, [_valueNetwork]));
        }
    }

    #endregion

    #region RSSM and distributions

    private static Tensor<T> Forward(NeuralNetwork<T> network, Tensor<T> input) => network.ForwardForTraining(input);

    /// <summary>
    /// The transition model: h_t = GRU(h_{t-1}, x_t) and the prior of z_t. The GRU is TensorFlow's: the reset gate acts after
    /// the recurrent weights.
    /// </summary>
    private (Tensor<T> Deterministic, Tensor<T> PriorMean, Tensor<T> PriorStd) ImagineStep(
        Tensor<T> stochastic, Tensor<T> action, Tensor<T> deterministic, Func<NeuralNetwork<T>, Tensor<T>, Tensor<T>> run)
    {
        int size = _options.DeterministicSize;
        var fromInput = run(_gruInputNetwork, run(_transitionInputNetwork, Engine.TensorConcatenate([stochastic, action], axis: 1)));
        var fromState = run(_gruRecurrentNetwork, deterministic);
        Tensor<T> Part(Tensor<T> of, int part) => Engine.TensorNarrow(of, 1, part * size, size);
        var update = Engine.TensorSigmoid(Engine.TensorAdd(Part(fromInput, 0), Part(fromState, 0)));
        var reset = Engine.TensorSigmoid(Engine.TensorAdd(Part(fromInput, 1), Part(fromState, 1)));
        var candidate = Engine.TensorTanh(Engine.TensorAdd(Part(fromInput, 2), Engine.TensorMultiply(reset, Part(fromState, 2))));
        // update * h + (1 - update) * candidate
        var next = Engine.TensorAdd(candidate, Engine.TensorMultiply(update, Engine.TensorSubtract(deterministic, candidate)));
        var (mean, std) = StateDistribution(run(_priorNetwork, next));
        return (next, mean, std);
    }

    /// <summary>The representation model: the posterior of z_t given h_t and the encoded observation.</summary>
    private (Tensor<T> Mean, Tensor<T> Std) Posterior(
        Tensor<T> deterministic, Tensor<T> embedding, Func<NeuralNetwork<T>, Tensor<T>, Tensor<T>> run)
        => StateDistribution(run(_posteriorNetwork, Engine.TensorConcatenate([deterministic, embedding], axis: 1)));

    /// <summary>Splits a [N, 2S] head into the mean and the standard deviation softplus(raw) + 0.1.</summary>
    private (Tensor<T> Mean, Tensor<T> Std) StateDistribution(Tensor<T> raw)
    {
        int size = _options.StochasticSize;
        var mean = Engine.TensorNarrow(raw, 1, 0, size);
        var std = Engine.TensorAddScalar(Engine.Softplus(Engine.TensorNarrow(raw, 1, size, size)), NumOps.FromDouble(MinimumStateStd));
        return (mean, std);
    }

    /// <summary>
    /// The action model's Gaussian before the tanh (Appendix A): mean 5 * tanh(mu / 5) and standard deviation
    /// softplus(raw + c) + 1e-4, with c chosen so the initial standard deviation is 5.
    /// </summary>
    private (Tensor<T> Mean, Tensor<T> Std) ActionDistribution(Tensor<T> raw)
    {
        int size = _options.ActionSize;
        T scale = NumOps.FromDouble(ActionMeanScale);
        var mean = Engine.TensorMultiplyScalar(
            Engine.TensorTanh(Engine.TensorMultiplyScalar(Engine.TensorNarrow(raw, 1, 0, size), NumOps.FromDouble(1.0 / ActionMeanScale))),
            scale);
        // softplus^{-1}(5) = ln(e^5 - 1).
        T stdOffset = NumOps.FromDouble(Math.Log(Math.Exp(ActionInitialStd) - 1.0));
        var std = Engine.TensorAddScalar(
            Engine.Softplus(Engine.TensorAddScalar(Engine.TensorNarrow(raw, 1, size, size), stdOffset)),
            NumOps.FromDouble(MinimumActionStd));
        return (mean, std);
    }

    /// <summary>
    /// KL(q || p) between diagonal Gaussians, summed over dimensions: one value per row.
    /// </summary>
    /// <remarks>
    /// sum_i [ ln(sigma_p / sigma_q) + (sigma_q^2 + (mu_q - mu_p)^2) / (2 sigma_p^2) - 1/2 ].
    /// </remarks>
    internal Tensor<T> GaussianKl(Tensor<T> posteriorMean, Tensor<T> posteriorStd, Tensor<T> priorMean, Tensor<T> priorStd)
    {
        var meanGap = Engine.TensorSubtract(posteriorMean, priorMean);
        var numerator = Engine.TensorAdd(Engine.TensorSquare(posteriorStd), Engine.TensorSquare(meanGap));
        var ratio = Engine.TensorDivide(numerator, Engine.TensorMultiplyScalar(Engine.TensorSquare(priorStd), NumOps.FromDouble(2.0)));
        var logRatio = Engine.TensorSubtract(Engine.TensorLog(priorStd), Engine.TensorLog(posteriorStd));
        var perDimension = Engine.TensorAddScalar(Engine.TensorAdd(logRatio, ratio), NumOps.FromDouble(-0.5));
        return Engine.ReduceSum(perDimension, [1], keepDims: false);
    }

    /// <summary>
    /// V-lambda along an imagined trajectory s_t..s_{t+H} (Equation 6), by its recursive form:
    /// V_lambda(s_{t+H}) = v(s_{t+H}) and
    /// V_lambda(s_tau) = r_tau + d_tau * ((1 - lambda) v(s_{tau+1}) + lambda V_lambda(s_{tau+1})),
    /// where d_tau is the (predicted) discount gamma.
    /// </summary>
    /// <param name="rewards">r_tau for tau = t..t+H, each [N, 1].</param>
    /// <param name="values">v(s_tau) for tau = t..t+H, each [N, 1].</param>
    /// <param name="discounts">d_tau for tau = t..t+H, each [N, 1].</param>
    /// <param name="lambda">The lambda of Equation 6.</param>
    /// <returns>V_lambda(s_tau) for tau = t..t+H.</returns>
    internal Tensor<T>[] ComputeLambdaReturns(Tensor<T>[] rewards, Tensor<T>[] values, Tensor<T>[] discounts, T lambda)
    {
        int last = values.Length - 1;
        var returns = new Tensor<T>[values.Length];
        returns[last] = values[last];
        T oneMinusLambda = NumOps.Subtract(NumOps.One, lambda);
        for (int k = last - 1; k >= 0; k--)
        {
            var blend = Engine.TensorAdd(
                Engine.TensorMultiplyScalar(values[k + 1], oneMinusLambda),
                Engine.TensorMultiplyScalar(returns[k + 1], lambda));
            returns[k] = Engine.TensorAdd(rewards[k], Engine.TensorMultiply(discounts[k], blend));
        }
        return returns;
    }

    /// <summary>
    /// The weight of each imagined step: the cumulative product of the predicted discounts before it, with the
    /// gradient stopped (Section 3; w_t = 1).
    /// </summary>
    internal Tensor<T>[] CumulativeDiscountWeights(Tensor<T>[] discounts)
    {
        // w_0 = 1, w_k = prod_{j<k} discount_j per row. The weights are constants of the actor objective (Hafner et
        // al. 2020, Section 3 and the authors' stop_gradient(weights)): the discounts' gradient is stopped so the
        // actor does not learn to raise its objective by moving the continue model's predictions.
        int rows = discounts[0].Shape[0];
        var weights = new Tensor<T>[discounts.Length];
        var running = new Tensor<T>([rows, 1], Vector<T>.CreateDefault(rows, NumOps.One));
        for (int k = 0; k < discounts.Length; k++)
        {
            weights[k] = running;
            running = Engine.TensorMultiply(running, Engine.Reshape(Engine.StopGradient(discounts[k]), [rows, 1]));
        }
        return weights;
    }

    private Tensor<T>[] SplitRows(Tensor<T> stacked, int parts, int rows)
    {
        var result = new Tensor<T>[parts];
        for (int k = 0; k < parts; k++) result[k] = Engine.TensorNarrow(stacked, 0, k * rows, rows);
        return result;
    }

    private Tensor<T> MeanAll(Tensor<T> tensor)
    {
        var axes = new int[tensor.Shape.Length];
        for (int i = 0; i < axes.Length; i++) axes[i] = i;
        return Engine.ReduceMean(tensor, axes, keepDims: false);
    }

    private static Tensor<T> Detach(Tensor<T> tensor) => new(tensor.ToVector().ToArray(), tensor.Shape.ToArray());

    private static Tensor<T> Row(Vector<T> vector) => new(vector.ToArray(), [1, vector.Length]);

    private Tensor<T> StandardNormalTensor(int rows, int columns) => new([rows, columns], RLTensorOps.StandardNormal<T>(Random, rows * columns));

    #endregion

    internal WorldModelTerms LastWorldModelTerms => _lastWorldModelTerms;

    /// <summary>The number of transitions in each sequence of the last update.</summary>
    internal int LastSequenceLength => _lastSequenceLength;

    /// <inheritdoc/>
    public override Dictionary<string, T> GetMetrics()
    {
        var metrics = base.GetMetrics();
        metrics["ReconstructionLoss"] = _lastWorldModelTerms.Reconstruction;
        metrics["RewardLoss"] = _lastWorldModelTerms.Reward;
        metrics["KLDivergence"] = _lastWorldModelTerms.Divergence;
        metrics["ContinueLoss"] = _lastWorldModelTerms.Continue;
        return metrics;
    }

    /// <inheritdoc/>
    public override ModelMetadata<T> GetModelMetadata()
    {
        return new ModelMetadata<T>
        {
            Name = "Dreamer",
            FeatureCount = _options.StateSize,
            Complexity = ParameterCount,
            AdditionalInfo = new Dictionary<string, object>
            {
                ["StateSize"] = _options.StateSize,
                ["ActionSize"] = _options.ActionSize,
                ["DeterministicSize"] = _options.DeterministicSize,
                ["StochasticSize"] = _options.StochasticSize,
                ["HiddenSize"] = _options.HiddenSize,
                ["BatchLength"] = _options.BatchLength,
                ["ImaginationHorizon"] = _options.ImaginationHorizon,
            },
        };
    }

    /// <summary>The unweighted terms of the world model's loss, and their weighted sum with the KL divergence clipped.</summary>
    internal readonly record struct WorldModelTerms(T Reconstruction, T Reward, T Divergence, T Continue, T Total);

    private readonly record struct ImaginationStart(Tensor<T> Deterministic, Tensor<T> Stochastic);

    private sealed record SequenceBatch(
        Tensor<T> Observations, Tensor<T>[] Actions, Tensor<T> Rewards, Tensor<T> Discounts, int Batch, int Length);

    /// <summary>
    /// How many stored transitions each episode has, oldest first, kept up to date as they come and go so that drawing sequences
    /// does not read the whole buffer.
    /// </summary>
    internal sealed class EpisodeRuns
    {
        private readonly Queue<int> _finished = new();
        // What the buffer has already overwritten of the oldest run.
        private int _overwritten;
        private int _running;
        private int _count;

        /// <summary>The transitions of the episode with the most.</summary>
        internal int Longest => Runs().DefaultIfEmpty(0).Max();

        private IEnumerable<int> Runs() => _finished.Select((length, i) => i == 0 ? length - _overwritten : length).Append(_running);

        /// <summary>Counts a new transition; <paramref name="stored"/> is how many the buffer holds with it.</summary>
        internal void Add(bool ends, int stored)
        {
            _running++;
            _count++;
            if (ends) Finish();
            for (; _count > stored; _count--)
            {
                if (_finished.Count == 0) _running--;
                else if (++_overwritten == _finished.Peek())
                {
                    _finished.Dequeue();
                    _overwritten = 0;
                }
            }
        }

        private void Finish()
        {
            _finished.Enqueue(_running);
            _running = 0;
        }

        internal void Forget()
        {
            _finished.Clear();
            _overwritten = _running = _count = 0;
        }

        /// <summary>Counts anew when the buffer is not the one counted so far, as after loading or replacing it.</summary>
        internal void Follow(IReplayBufferState<T, Vector<T>, Vector<T>> buffer)
        {
            int stored = buffer.Entries.Count;
            if (_count == stored) return;
            Forget();
            _count = stored;
            for (int i = 0; i < stored; i++)
            {
                var entry = buffer.Entries[(buffer.Cursor + i) % stored];
                _running++;
                if (entry.Done || entry.Truncated) Finish();
            }
        }

        /// <summary>
        /// Draws <paramref name="count"/> starts of <paramref name="length"/> transitions within one episode, as positions
        /// counted from the oldest transition.
        /// </summary>
        internal int[] Draw(int length, int count, Random random)
        {
            var ends = new List<int>();
            var offsets = new List<int>();
            int position = 0, total = 0;
            foreach (int run in Runs())
            {
                if (run >= length)
                {
                    // Choice c of this run is transition c + offset.
                    offsets.Add(position - total);
                    total += run - length + 1;
                    ends.Add(total);
                }

                position += run;
            }

            if (total == 0 || length < 1) throw new InvalidOperationException($"No stored episode has {length} transitions.");
            return Enumerable.Range(0, count).Select(_ =>
            {
                int choice = random.Next(total), found = ends.BinarySearch(choice);
                return choice + offsets[found < 0 ? ~found : found + 1];
            }).ToArray();
        }
    }
}
