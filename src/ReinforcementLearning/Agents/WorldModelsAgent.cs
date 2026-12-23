using AiDotNet.ActivationFunctions;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Initialization;
using AiDotNet.Interfaces;
using AiDotNet.LearningRateSchedulers;
using AiDotNet.LinearAlgebra;
using AiDotNet.LossFunctions;
using AiDotNet.Models;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Optimizers;
using AiDotNet.ReinforcementLearning.ReplayBuffers;

namespace AiDotNet.ReinforcementLearning.Agents.WorldModels;

/// <summary>
/// The stage of the World Models training cycle that the next <see cref="WorldModelsAgent{T}.Train"/> call runs.
/// </summary>
public enum WorldModelsTrainingStage
{
    /// <summary>V: the variational autoencoder is trained on stored observations.</summary>
    Vision,

    /// <summary>M: the MDN-RNN is trained on V's encodings of stored sequences.</summary>
    Memory,

    /// <summary>C: the controller is evolved with CMA-ES inside rollouts dreamed by M.</summary>
    Controller
}

/// <summary>
/// Where a <see cref="WorldModelsAgent{T}"/> stands in its V -> M -> C training cycle.
/// </summary>
/// <remarks>
/// Plain data so it travels with the agent through Clone and serialization: a copy taken mid-stage resumes the same
/// epoch order and, in the Controller stage, the same CMA-ES search.
/// </remarks>
public sealed class WorldModelsTrainingCycle
{
    /// <summary>Gets or sets the stage the next Train() call runs.</summary>
    public WorldModelsTrainingStage Stage { get; set; } = WorldModelsTrainingStage.Vision;

    /// <summary>Gets or sets whether the current stage's epoch order has been drawn.</summary>
    public bool StagePrepared { get; set; }

    /// <summary>Gets or sets the replay slots of the current epoch, shuffled (Vision), or of its window starts (Memory), or of the
    /// states dreams start from (Controller).</summary>
    public List<int> EpochOrder { get; set; } = new List<int>();

    /// <summary>Gets or sets the position in <see cref="EpochOrder"/> of the next batch.</summary>
    public int EpochCursor { get; set; }

    /// <summary>Gets or sets the number of epochs the current stage has completed.</summary>
    public int EpochsCompleted { get; set; }

    /// <summary>Gets or sets the Controller stage's CMA-ES search, or null outside that stage.</summary>
    public CMAESSearchState? ControllerSearch { get; set; }
}

/// <summary>
/// World Models agent (Ha &amp; Schmidhuber 2018): a VAE (V), an MDN-RNN (M) and a CMA-ES-evolved controller (C)
/// trained inside M's dream.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// V encodes an observation x into q(z|x) = N(mu, diag(exp(logvar))) and decodes z back, trained on
/// ||x - D(z)||^2 + VAEBeta * max(KL(q(z|x) || N(0, I)), VAEFreeNats * LatentSize) (appendix, "Variational
/// Autoencoder"). For images V is the paper's convolutional network; for other observations it has dense layers
/// (<see cref="WorldModelsOptions{T}.VisionNetwork"/>). M is an LSTM stack
/// whose output parameterises, for every latent dimension, a mixture of NumMixtures Gaussians over z_{t+1}, plus
/// the reward and the episode-end flag: P(z_{t+1}, r_{t+1}, d_{t+1} | a_t, z_t, h_t) (sections "MDN-RNN (M) Model"
/// and "Iterative Training Procedure"). C is a_t = tanh(W_c [z_t h_t] + b_c), optionally with hidden tanh layers
/// (section "Controller (C) Model"), and is trained by CMA-ES on the average cumulative reward of dream rollouts
/// (appendix, "Evolution Strategies"; section "Training Inside of the Dream").
/// </para>
/// <para>
/// <b>What one <see cref="Train"/> call does.</b> The paper trains V, then M on V's encodings, then C, and repeats
/// the cycle as new experience arrives ("Iterative Training Procedure"). Each call advances that cycle by one unit
/// of work, so a call's cost stays bounded:
/// <list type="bullet">
/// <item><description><b>Vision</b>: one optimizer step of V on the next BatchSize stored transitions of the current
/// epoch. After VAEEpochs full passes over the observations stored when the stage began, the stage moves to
/// Memory.</description></item>
/// <item><description><b>Memory</b>: one optimizer step of M (BPTT through the LSTM) on the next BatchSize sequence
/// windows of the current epoch, each at most RNNSequenceLength long and never crossing an episode end; inputs
/// are z sampled afresh from V's posterior on every step, as the paper does to avoid overfitting a single sample, and
/// each step's target is the very z that is the next step's input.
/// After RNNEpochs passes, the stage moves to Controller.</description></item>
/// <item><description><b>Controller</b>: one CMA-ES generation of ControllerPopulationSize candidates, each scored
/// by the mean cumulative predicted reward of ControllerEvaluationRollouts dream rollouts of up to RolloutLength
/// steps, started from V's encodings of the first states of stored episodes; the controller becomes the search distribution's
/// mean. No external environment is needed. The search state persists across calls (and through Clone and
/// serialization); after ControllerGenerations generations the cycle restarts at Vision.</description></item>
/// </list>
/// Until the controller has evolved once, training actions are random, the paper's way of collecting the first data,
/// unless <see cref="OffPolicyAgentOptions{T}.RandomWarmupActions"/> is off.
/// The returned value is the loss of the unit just run: the VAE loss, the MDN-RNN loss, or the negated mean dream
/// return of the generation's candidates.
/// </para>
/// <para><b>For Beginners:</b>
/// World Models is inspired by how humans learn: we build mental models
/// of the world, then make decisions based on those models rather than
/// raw sensory input.
///
/// Three components (V-M-C):
/// - **V (VAE)**: Compresses observations into compact codes
/// - **M (MDN-RNN)**: Learns what code, reward and episode end come next
/// - **C (Controller)**: A tiny policy acting on the code and M's memory
/// - **Learning in Dreams**: C is improved entirely inside M's imagined rollouts
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Create a World Models agent that learns in its own dreams
/// var options = new WorldModelsOptions&lt;double&gt;
/// {
///     VisionNetwork = WorldModelsVisionNetwork.Dense, StateSize = 8,
///     ActionSize = 2, LatentSize = 4, RNNHiddenSize = 16
/// };
/// var agent = new WorldModelsAgent&lt;double&gt;(options);
///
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
[ResearchPaper("World Models",
    "https://arxiv.org/abs/1803.10122",
    Year = 2018,
    Authors = "Ha, D. & Schmidhuber, J.")]
public partial class WorldModelsAgent<T> : OffPolicyAgentBase<T>
{
    // How many observations V encodes at a time when it encodes a whole data set.
    private const int EncodingBatch = 256;

    private readonly WorldModelsOptions<T> _options;

    // V: observation -> (mean, log variance) of z, and z -> observation.
    private readonly NeuralNetwork<T> _vaeEncoder;
    private readonly NeuralNetwork<T> _vaeDecoder;

    // M: the LSTM stack and its mixture head, also kept one by one because a dream steps them through time.
    private readonly NeuralNetwork<T> _mdnRnn;
    private readonly List<LSTMLayer<T>> _lstmLayers;
    private readonly DenseLayer<T> _mdnHead;

    // C: the weights and biases, layer after layer (W row-major [in, out], then b).
    [FittedParameter]
    private Vector<T> _controllerParameters;
    private readonly int[] _controllerLayerSizes;
    private bool _controllerReady;

    // The running episode: M's state before the last step (h and c of every layer), and that step's z and action.
    [Buffer]
    private Vector<T> _memory;
    [Buffer]
    private Vector<T> _latent;
    [Buffer]
    private Vector<T> _previousAction;
    private bool _episodeActive;

    // Where the V -> M -> C cycle stands, including the running CMA-ES search.
    private WorldModelsTrainingCycle _cycle;
    private T _lastDreamReturn;

    // V's output [mean, log variance] for stored observations, which stays the same until V trains again.
    [Scratch]
    private readonly Dictionary<Vector<T>, Vector<T>> _encoded = new(TensorReferenceComparer<Vector<T>>.Instance);

    // M's head for each latent value: NumMixtures logits, means and log standard deviations; then the reward and the done logit.
    private int MixtureBlock => _options.LatentSize * _options.NumMixtures;
    private int MdnOutputSize => 3 * MixtureBlock + 2;

    /// <summary>Creates an agent for the paper's 64x64 colour images and two actions.</summary>
    public WorldModelsAgent()
        : this(new WorldModelsOptions<T>())
    {
    }

    /// <summary>Creates an agent.</summary>
    /// <param name="options">The agent's settings.</param>
    /// <exception cref="ArgumentOutOfRangeException">A setting is outside its valid range.</exception>
    public WorldModelsAgent(WorldModelsOptions<T> options)
        : base(options, Checked(options).VAELearningRate, new MeanSquaredErrorLoss<T>())
    {
        _options = options;
        int latent = options.LatentSize, memoryInput = latent + options.ActionSize;
        IInitializationStrategy<T> glorot = new GlorotUniformInitializationStrategy<T>(Random);

        (_vaeEncoder, _vaeDecoder) = options.VisionNetwork == WorldModelsVisionNetwork.Convolutional
            ? CreateConvolutionalVision(glorot)
            : CreateDenseVision(glorot);

        _lstmLayers = Enumerable.Range(0, options.RNNLayers)
            .Select(_ => new LSTMLayer<T>(options.RNNHiddenSize) { RandomSeed = Random.Next() }).ToList();
        _mdnHead = new DenseLayer<T>(MdnOutputSize, (IActivationFunction<T>)new IdentityActivation<T>(), glorot);
        _mdnRnn = CreateNetwork(
            new NeuralNetworkArchitecture<T>(
                inputType: InputType.TwoDimensional,
                taskType: NeuralNetworkTaskType.Regression,
                complexity: NetworkComplexity.Medium,
                inputHeight: options.RNNSequenceLength,
                inputWidth: memoryInput,
                outputSize: MdnOutputSize,
                layers: [.. _lstmLayers, _mdnHead])
            {
                RandomSeed = NextNetworkInitializationSeed(),
            },
            MemoryOptimizer());
        Networks.AddRange([_vaeEncoder, _vaeDecoder, _mdnRnn]);
        foreach (var network in Networks) SaveOptimizerOf(network);

        // Every weight exists from the start, so the number of parameters does not change when a stage first runs.
        _vaeEncoder.Predict(new Tensor<T>([1, options.StateSize]));
        _vaeDecoder.Predict(new Tensor<T>([1, latent]));
        _mdnRnn.Predict(new Tensor<T>([1, options.RNNSequenceLength, memoryInput]));

        // A draw from the distribution the controller's search starts with.
        _controllerLayerSizes = [latent + options.RNNHiddenSize, .. options.ControllerLayers, options.ActionSize];
        int count = Enumerable.Range(1, _controllerLayerSizes.Length - 1)
            .Sum(i => (_controllerLayerSizes[i - 1] + 1) * _controllerLayerSizes[i]);
        _controllerParameters = Engine.Multiply(
            RLTensorOps.StandardNormal<T>(Random, count), NumOps.FromDouble(options.ControllerInitialStepSize));

        _memory = new Vector<T>(2 * options.RNNLayers * options.RNNHiddenSize);
        _latent = new Vector<T>(latent);
        _previousAction = new Vector<T>(options.ActionSize);
        _cycle = new WorldModelsTrainingCycle();
        _lastDreamReturn = NumOps.Zero;
    }

    private static WorldModelsOptions<T> Checked(WorldModelsOptions<T> options)
    {
        if (options is null) throw new ArgumentNullException(nameof(options));
        foreach (var (name, value) in new[]
        {
            (nameof(options.StateSize), options.StateSize), (nameof(options.ObservationChannels), options.ObservationChannels),
            (nameof(options.LatentSize), options.LatentSize), (nameof(options.RNNHiddenSize), options.RNNHiddenSize),
            (nameof(options.RNNLayers), options.RNNLayers), (nameof(options.NumMixtures), options.NumMixtures),
            (nameof(options.VAEEpochs), options.VAEEpochs), (nameof(options.RNNEpochs), options.RNNEpochs),
            (nameof(options.RNNSequenceLength), options.RNNSequenceLength),
            (nameof(options.ControllerGenerations), options.ControllerGenerations),
            (nameof(options.ControllerEvaluationRollouts), options.ControllerEvaluationRollouts),
            (nameof(options.RolloutLength), options.RolloutLength),
        })
            Positive(value, name);
        foreach (int width in options.VAEEncoderChannels ?? throw new ArgumentNullException(nameof(options.VAEEncoderChannels)))
            Positive(width, nameof(options.VAEEncoderChannels));
        foreach (int width in options.ControllerLayers ?? throw new ArgumentNullException(nameof(options.ControllerLayers)))
            Positive(width, nameof(options.ControllerLayers));
        if (options.ControllerPopulationSize < 4)
            throw new ArgumentOutOfRangeException(nameof(options), options.ControllerPopulationSize, "ControllerPopulationSize must be at least 4.");

        var ops = MathHelper.GetNumericOperations<T>();
        foreach (var (name, value) in new[]
        {
            (nameof(options.VAELearningRate), ops.ToDouble(options.VAELearningRate)),
            (nameof(options.RNNLearningRate), ops.ToDouble(options.RNNLearningRate)),
            (nameof(options.ObservationScale), options.ObservationScale), (nameof(options.Temperature), options.Temperature),
            (nameof(options.ControllerInitialStepSize), options.ControllerInitialStepSize),
        })
            if (!(value > 0.0) || double.IsInfinity(value)) throw new ArgumentOutOfRangeException(nameof(options), value, $"{name} must be positive and finite.");
        foreach (var (name, value) in new[]
        {
            (nameof(options.VAEBeta), options.VAEBeta), (nameof(options.VAEFreeNats), options.VAEFreeNats),
            (nameof(options.RNNMinimumLearningRate), options.RNNMinimumLearningRate),
            (nameof(options.RNNMaxGradientValue), options.RNNMaxGradientValue),
            (nameof(options.ControllerWeightPenalty), options.ControllerWeightPenalty),
        })
            if (!(value >= 0.0) || double.IsInfinity(value)) throw new ArgumentOutOfRangeException(nameof(options), value, $"{name} must be finite and at least 0.");
        if (!(options.RNNLearningRateDecay > 0.0 && options.RNNLearningRateDecay <= 1.0))
            throw new ArgumentOutOfRangeException(nameof(options), options.RNNLearningRateDecay, "RNNLearningRateDecay must be above 0 and at most 1.");
        double discount = ops.ToDouble(options.DiscountFactor);
        if (!(discount >= 0.0 && discount <= 1.0))
            throw new ArgumentOutOfRangeException(nameof(options), discount, "DiscountFactor must be from 0 to 1.");
        double tau = ops.ToDouble(options.TargetUpdateTau);
        if (tau != 1.0) throw new ArgumentOutOfRangeException(nameof(options), tau, "World Models has no target network, so TargetUpdateTau must stay 1.");
        if (options.UsePrioritizedReplay || !options.SampleWithReplacement)
            throw new ArgumentException(
                "World Models trains on every stored transition in each epoch, so UsePrioritizedReplay must stay false and SampleWithReplacement true.",
                nameof(options));
        return options;
    }

    private IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> VisionOptimizer()
        => _options.OptimizerFactory?.Invoke() ?? CreateNetworkOptimizer(_options.VAELearningRate);

    private IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> MemoryOptimizer()
    {
        if (_options.OptimizerFactory is { } factory) return factory();
        double rate = NumOps.ToDouble(_options.RNNLearningRate);
        return new AdamOptimizer<T, Tensor<T>, Tensor<T>>(null, new AdamOptimizerOptions<T, Tensor<T>, Tensor<T>>
        {
            InitialLearningRate = rate,
            Beta1 = 0.9,
            Beta2 = 0.999,
            Epsilon = 1e-8,
            UseAdaptiveLearningRate = false,
            UseAMSGrad = false,
            LearningRateScheduler = _options.RNNLearningRateDecay == 1.0
                ? null
                : new ExponentialLRScheduler(rate, _options.RNNLearningRateDecay, Math.Min(rate, _options.RNNMinimumLearningRate)),
            SchedulerStepMode = SchedulerStepMode.StepPerBatch,
            EnableGradientClipping = _options.RNNMaxGradientValue > 0.0,
            GradientClippingMethod = GradientClippingMethod.ByValue,
            MaxGradientValue = _options.RNNMaxGradientValue,
        });
    }

    /// <summary>
    /// The paper's V: convolutions with kernel 4 and stride 2, then a dense layer; and a dense layer, then transposed convolutions with
    /// stride 2 back to the image. Their kernels are 6 where the image side is even and 5 where it is odd, which gives the paper's 5, 5,
    /// 6, 6 for 64x64.
    /// </summary>
    private (NeuralNetwork<T> Encoder, NeuralNetwork<T> Decoder) CreateConvolutionalVision(IInitializationStrategy<T> initialization)
    {
        int colours = _options.ObservationChannels, latent = _options.LatentSize, observation = _options.StateSize;
        int image = (int)Math.Round(Math.Sqrt(observation / (double)colours));
        if (image * image * colours != observation)
            throw new ArgumentOutOfRangeException(nameof(WorldModelsOptions<T>.StateSize), observation,
                $"{observation} values are not a square image with {colours} channels. Set VisionNetwork to Dense for other observations.");
        var channels = _options.VAEEncoderChannels;
        var kernels = new int[channels.Count];
        int encoded = image, decoded = image;
        for (int i = kernels.Length - 1; i >= 0; i--)
        {
            kernels[i] = decoded % 2 == 0 ? 6 : 5;
            encoded = encoded < 4 ? 0 : (encoded - 4) / 2 + 1;
            decoded = decoded < kernels[i] ? 0 : (decoded - kernels[i]) / 2 + 1;
        }

        if (kernels.Length == 0 || encoded == 0 || decoded == 0)
            throw new ArgumentOutOfRangeException(nameof(WorldModelsOptions<T>.VAEEncoderChannels), channels.Count,
                $"An image of {image}x{image} cannot pass {channels.Count} convolutions. Change VAEEncoderChannels, or set VisionNetwork to Dense.");

        IActivationFunction<T> relu = new ReLUActivation<T>(), linear = new IdentityActivation<T>(), sigmoid = new SigmoidActivation<T>();
        List<ILayer<T>> encoder = [new ReshapeLayer<T>([colours, image, image])];
        encoder.AddRange(channels.Select(count => new ConvolutionalLayer<T>(count, 4, 2, 0, relu, initialization)));
        encoder.Add(new FlattenLayer<T>());
        encoder.Add(new DenseLayer<T>(2 * latent, linear, initialization));

        int wide = 4 * channels[channels.Count - 1];
        List<ILayer<T>> decoder =
        [
            new DenseLayer<T>(wide * decoded * decoded, linear, initialization),
            new ReshapeLayer<T>([wide, decoded, decoded]),
        ];
        for (int i = 0; i < kernels.Length; i++)
        {
            bool last = i == kernels.Length - 1;
            decoder.Add(new DeconvolutionalLayer<T>(last ? colours : channels[channels.Count - 2 - i], kernels[i], 2, 0, last ? sigmoid : relu)
            {
                InitializationStrategy = initialization,
            });
        }

        return (CreateNetwork(observation, 2 * latent, encoder, VisionOptimizer()), CreateNetwork(latent, observation, decoder, VisionOptimizer()));
    }

    /// <summary>V for observations that are not images: dense ReLU layers, mirrored in the decoder, whose output has no bounds.</summary>
    private (NeuralNetwork<T> Encoder, NeuralNetwork<T> Decoder) CreateDenseVision(IInitializationStrategy<T> initialization)
    {
        IActivationFunction<T> relu = new ReLUActivation<T>(), linear = new IdentityActivation<T>();
        NeuralNetwork<T> Network(int inputs, IEnumerable<int> widths, int outputs)
        {
            var layers = widths.Select(width => (ILayer<T>)new DenseLayer<T>(width, relu, initialization)).ToList();
            layers.Add(new DenseLayer<T>(outputs, linear, initialization));
            return CreateNetwork(inputs, outputs, layers, VisionOptimizer());
        }

        var channels = _options.VAEEncoderChannels;
        return (Network(_options.StateSize, channels, 2 * _options.LatentSize),
            Network(_options.LatentSize, channels.AsEnumerable().Reverse(), _options.StateSize));
    }

    /// <inheritdoc/>
    protected override void RegisterComponents()
    {
        foreach (var network in Networks) RegisterParameterComponent(network);
    }

    /// <inheritdoc/>
    protected override void OnParametersRestored()
    {
        base.OnParametersRestored();
        _encoded.Clear();
        if (RestoringSavedState) return;
        // Weights given from outside replace the controller, so a search for another one ends.
        _controllerReady = true;
        if (_cycle is null) return;
        _cycle.ControllerSearch = null;
        if (_cycle.Stage == WorldModelsTrainingStage.Controller) _cycle.StagePrepared = false;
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

    internal int ControllerParameterLength => _controllerParameters.Length;

    internal WorldModelsTrainingStage CurrentStage => _cycle.Stage;

    internal Vector<T> GetControllerParameters() => _controllerParameters.Clone();

    #region Acting

    /// <summary>Chooses the next action of the running episode and remembers the step.</summary>
    /// <param name="state">The observation.</param>
    /// <param name="training">
    /// Whether to explore: z is a draw from V's posterior instead of its mean, and actions are random while the first data are
    /// collected.
    /// </param>
    /// <returns>The action, each value from -1 to 1.</returns>
    public override Vector<T> SelectAction(Vector<T> state, bool training = true)
    {
        // What this step remembers outlives the arena of any running training step.
        using var noArena = TensorArena.Suspend();
        var memory = new MemoryState(_options.RNNLayers, 1, _options.RNNHiddenSize);
        if (_episodeActive)
        {
            Unpack(_memory, memory);
            StepMemory(Row(_latent), Row(_previousAction), memory);
        }

        var (z, action) = Act(state, memory, training);
        if (training && _options.RandomWarmupActions && (EnvironmentSteps < WarmupSteps || !_controllerReady))
            action = Engine.TensorAddScalar(Engine.TensorMultiplyScalar(UniformTensor(1, _options.ActionSize), NumOps.FromDouble(2.0)), NumOps.FromDouble(-1.0));
        _memory = Pack(memory);
        _latent = z.ToVector();
        _previousAction = action.ToVector();
        _episodeActive = true;
        return _previousAction.Clone();
    }

    /// <summary>The action for an observation on its own, as the first step of an episode; the running episode does not change.</summary>
    /// <param name="input">The observation.</param>
    /// <returns>The action.</returns>
    public override Vector<T> Predict(Vector<T> input)
    {
        using var noArena = TensorArena.Suspend();
        return Act(input, new MemoryState(_options.RNNLayers, 1, _options.RNNHiddenSize), sample: false).Action.ToVector();
    }

    private (Tensor<T> Latent, Tensor<T> Action) Act(Vector<T> observation, MemoryState memory, bool sample)
    {
        ExpectObservation(observation, nameof(observation));
        var (mean, logVar) = Encode(Observations([observation]));
        var z = sample ? Reparameterize(mean, logVar) : mean;
        return (z, ControllerForward(BuildControllers([_controllerParameters]), z, memory.Top));
    }

    /// <inheritdoc/>
    public override void StoreExperience(
        Vector<T> state, Vector<T> action, T reward, Vector<T> nextState, bool terminated, bool truncated)
    {
        ExpectObservation(state, nameof(state));
        ExpectObservation(nextState, nameof(nextState));
        Expect(action, _options.ActionSize, nameof(action));
        base.StoreExperience(state, action, reward, nextState, terminated, truncated);
        // M reads the action that was taken, which an exploration strategy may have changed.
        _previousAction = action.Clone();
        if (terminated || truncated) _episodeActive = false;
    }

    private void ExpectObservation(Vector<T> observation, string name)
    {
        Expect(observation, _options.StateSize, name);
        if (_options.VisionNetwork != WorldModelsVisionNetwork.Convolutional) return;
        double scale = _options.ObservationScale;
        double low = -NumOps.ToDouble(RLTensorOps.Max(Engine.Negate(observation))) * scale, high = NumOps.ToDouble(RLTensorOps.Max(observation)) * scale;
        if (!(low >= 0.0 && high <= 1.0 + 1e-6))
            throw new ArgumentOutOfRangeException(name,
                $"Pixels must be from 0 to 1 after ObservationScale, but are from {low} to {high}. For bytes set ObservationScale to 1/255.");
    }

    /// <inheritdoc/>
    public override void ResetEpisode()
    {
        base.ResetEpisode();
        _episodeActive = false;
    }

    #endregion

    #region Training

    /// <summary>Runs one unit of the V -> M -> C cycle and returns its loss (see the class remarks).</summary>
    private protected override T Update(ReplaySample<T> sample)
    {
        // Several tapes run below, and each rewinds the active arena when it closes; the batches outlive them.
        using var noArena = TensorArena.Suspend();
        if (!_cycle.StagePrepared || !NextSlots(sample.Count).TrueForAll(slot => slot < Replay.Count)) PrepareStage();

        T loss;
        switch (_cycle.Stage)
        {
            case WorldModelsTrainingStage.Vision:
                var entries = SequentialReplay.Entries;
                loss = TrainVision(TakeBatch(sample.Count).Select(slot => entries[slot].State).ToList());
                if (_cycle.EpochsCompleted >= _options.VAEEpochs) EnterStage(WorldModelsTrainingStage.Memory);
                break;
            case WorldModelsTrainingStage.Memory:
                loss = TrainMemory(TakeBatch(sample.Count).Select(slot => StoredSequence(slot, _options.RNNSequenceLength)).ToList());
                if (_cycle.EpochsCompleted >= _options.RNNEpochs) EnterStage(WorldModelsTrainingStage.Controller);
                break;
            default:
                if (EvolveControllerGeneration(out loss)) EnterStage(WorldModelsTrainingStage.Vision);
                break;
        }

        return loss;
    }

    private void EnterStage(WorldModelsTrainingStage stage)
    {
        _cycle.Stage = stage;
        _cycle.StagePrepared = false;
    }

    private void PrepareStage()
    {
        _cycle.EpochOrder = _cycle.Stage switch
        {
            WorldModelsTrainingStage.Vision => Enumerable.Range(0, Replay.Count).ToList(),
            WorldModelsTrainingStage.Memory => WindowStarts(_options.RNNSequenceLength),
            _ => WindowStarts(int.MaxValue),
        };
        if (_cycle.Stage != WorldModelsTrainingStage.Controller) Shuffle(_cycle.EpochOrder);
        _cycle.EpochCursor = 0;
        _cycle.EpochsCompleted = 0;
        _cycle.StagePrepared = true;
    }

    /// <summary>
    /// The slots, oldest first, at which the stored episodes start when they are cut into windows of at most
    /// <paramref name="length"/> transitions.
    /// </summary>
    private List<int> WindowStarts(int length)
    {
        var starts = new List<int>();
        var buffer = SequentialReplay;
        int count = buffer.Entries.Count;
        for (int position = 0; position < count; position += StoredSequence(starts[starts.Count - 1], length).Count)
            starts.Add((buffer.Cursor + position) % count);
        return starts;
    }

    private List<int> NextSlots(int batchSize)
        => _cycle.EpochOrder.GetRange(_cycle.EpochCursor, Math.Min(batchSize, _cycle.EpochOrder.Count - _cycle.EpochCursor));

    /// <summary>The epoch's next slots; the last batch of an epoch may be smaller, and the next epoch has a new order.</summary>
    private List<int> TakeBatch(int batchSize)
    {
        var batch = NextSlots(batchSize);
        _cycle.EpochCursor += batch.Count;
        if (_cycle.EpochCursor >= _cycle.EpochOrder.Count)
        {
            _cycle.EpochsCompleted++;
            Shuffle(_cycle.EpochOrder);
            _cycle.EpochCursor = 0;
        }

        return batch;
    }

    private void Shuffle(List<int> items)
    {
        for (int i = items.Count - 1; i > 0; i--)
        {
            int j = Random.Next(i + 1);
            (items[i], items[j]) = (items[j], items[i]);
        }
    }

    /// <summary>One step of V on <paramref name="frames"/>.</summary>
    internal T TrainVision(IReadOnlyList<Vector<T>> frames)
    {
        _encoded.Clear();
        var observations = Observations(frames);
        using var tape = new GradientTape<T>();
        var (mean, logVar) = Split(_vaeEncoder.ForwardForTraining(observations));
        var loss = VaeObjective(_vaeDecoder.ForwardForTraining(Reparameterize(mean, logVar)), observations, mean, logVar);
        return NeuralNetworkBase<T>.StepOnTape(tape, loss, [(_vaeEncoder, null), (_vaeDecoder, null)]);
    }

    /// <summary>
    /// The mean over the observations of ||x - reconstruction||^2 + VAEBeta * max(KL(N(mu, sigma^2) || N(0, 1)), VAEFreeNats * LatentSize).
    /// </summary>
    internal Tensor<T> VaeObjective(Tensor<T> reconstruction, Tensor<T> observations, Tensor<T> mean, Tensor<T> logVar)
    {
        var error = Engine.TensorSubtract(Engine.Reshape(reconstruction, observations.Shape.ToArray()), observations);
        var reconstructionTerm = Engine.ReduceSum(Engine.TensorSquare(error), [1], keepDims: false);
        // KL = -1/2 * sum(1 + logvar - mu^2 - exp(logvar)).
        var inner = Engine.TensorSubtract(
            Engine.TensorSubtract(Engine.TensorAddScalar(logVar, NumOps.One), Engine.TensorSquare(mean)), Engine.TensorExp(logVar));
        var divergence = Engine.TensorMultiplyScalar(Engine.ReduceSum(inner, [1], keepDims: false), NumOps.FromDouble(-0.5));
        if (_options.VAEFreeNats > 0.0)
            divergence = Engine.TensorMax(divergence, NumOps.FromDouble(_options.VAEFreeNats * _options.LatentSize));
        return Engine.ReduceMean(
            Engine.TensorAdd(reconstructionTerm, Engine.TensorMultiplyScalar(divergence, NumOps.FromDouble(_options.VAEBeta))), [0], keepDims: false);
    }

    /// <summary>One step of M, by backpropagation through time, on <paramref name="windows"/> of consecutive transitions.</summary>
    /// <remarks>
    /// Windows are padded to RNNSequenceLength; the padding has no weight in the loss, and because the LSTM is causal it does not reach the
    /// steps before it.
    /// </remarks>
    internal T TrainMemory(IReadOnlyList<List<Experience<T, Vector<T>, Vector<T>>>> windows)
    {
        int steps = _options.RNNSequenceLength, latent = _options.LatentSize, actionSize = _options.ActionSize;

        // A window of n transitions has n + 1 frames. Each frame gets one draw of z, the target of one step and the input of the next.
        var frames = windows.SelectMany(window => window.Select(step => step.State).Append(window[window.Count - 1].NextState)).ToList();
        var (mean, logVar) = EncodeStored(frames);
        var z = Reparameterize(mean, logVar);

        // Padding reads the row of zeros after the last frame.
        var inputRows = Enumerable.Repeat(frames.Count, windows.Count * steps).ToArray();
        var targetRows = (int[])inputRows.Clone();
        var transitions = new Experience<T, Vector<T>, Vector<T>>?[inputRows.Length];
        int frame = 0;
        for (int w = 0; w < windows.Count; w++, frame++)
            for (int t = 0; t < windows[w].Count; t++)
            {
                transitions[w * steps + t] = windows[w][t];
                inputRows[w * steps + t] = frame++;
                targetRows[w * steps + t] = frame;
            }

        var padded = Engine.TensorConcatenate([z, new Tensor<T>([1, latent])], 0);
        Tensor<T> Pick(int[] rows) => Engine.TensorGather(padded, new Tensor<int>(rows, [rows.Length]), 0);
        var none = new Vector<T>(actionSize);
        var actions = RLTensorOps.Batch(transitions.Select(step => step?.Action ?? none), actionSize);
        var outcomes = RLTensorOps.StackRows(transitions.Select(step => step is null
            ? new Vector<T>(3)
            : new Vector<T>([step.Reward, step.Done ? NumOps.One : NumOps.Zero, NumOps.One])).ToList());

        var inputs = Engine.Reshape(Engine.TensorConcatenate([Pick(inputRows), actions], 1), [windows.Count, steps, latent + actionSize]);
        var targets = Engine.Reshape(Engine.TensorConcatenate([Pick(targetRows), outcomes], 1), [windows.Count, steps, latent + 3]);
        return _mdnRnn.TrainCustomTapeStep(inputs, targets, _mdnRnn.ForwardForTraining, MdnObjective);
    }

    /// <summary>
    /// M's loss, averaged over the steps that count: the negative log-likelihood of the next z under the mixtures, averaged over its values,
    /// plus the squared reward error, plus the logistic loss of the done flag.
    /// </summary>
    /// <param name="output">[batch, steps, 3 * LatentSize * NumMixtures + 2]: logits, means and log standard deviations; reward; done logit.</param>
    /// <param name="target">[batch, steps, LatentSize + 3]: the next z, the reward, 1 where the episode ended, 1 where the step counts.</param>
    internal Tensor<T> MdnObjective(Tensor<T> output, Tensor<T> target)
    {
        int batch = output.Shape[0], steps = output.Shape[1], latent = _options.LatentSize, block = MixtureBlock;
        int[] shape = [batch, steps, latent, _options.NumMixtures];
        Tensor<T> Part(int i) => Engine.Reshape(Engine.TensorNarrow(output, 2, i * block, block), shape);
        Tensor<T> Column(Tensor<T> of, int i) => Engine.TensorNarrow(of, 2, i, 1);
        var logits = Part(0);
        var logSigma = Part(2);

        // log N(z; mu, sigma) = -1/2 ((z - mu) / sigma)^2 - log sigma - 1/2 log(2 pi).
        var z = Engine.TensorBroadcastTo(Engine.Reshape(Engine.TensorNarrow(target, 2, 0, latent), [batch, steps, latent, 1]), shape);
        var standardized = Engine.TensorMultiply(Engine.TensorSubtract(z, Part(1)), Engine.TensorExp(Engine.TensorNegate(logSigma)));
        var logDensity = Engine.TensorAddScalar(
            Engine.TensorSubtract(Engine.TensorMultiplyScalar(Engine.TensorSquare(standardized), NumOps.FromDouble(-0.5)), logSigma),
            NumOps.FromDouble(-0.5 * Math.Log(2.0 * Math.PI)));
        // -log sum_k softmax(logits)_k N_k = LSE(logits) - LSE(logits + log N).
        var negativeLogLikelihood = Engine.TensorSubtract(LogSumExpLastAxis(logits), LogSumExpLastAxis(Engine.TensorAdd(logits, logDensity)));
        var latentTerm = Engine.ReduceMean(negativeLogLikelihood, [2], keepDims: true);

        var rewardTerm = Engine.TensorSquare(Engine.TensorSubtract(Column(output, 3 * block), Column(target, latent)));

        // log(1 + e^l) - y l, with the stable softplus.
        var doneLogit = Column(output, 3 * block + 1);
        var doneTerm = Engine.TensorSubtract(Engine.Softplus(doneLogit), Engine.TensorMultiply(Column(target, latent + 1), doneLogit));

        var counts = Column(target, latent + 2);
        var perStep = Engine.TensorMultiply(Engine.TensorAdd(Engine.TensorAdd(latentTerm, rewardTerm), doneTerm), counts);
        return Engine.TensorDivide(Engine.ReduceSum(perStep, [0, 1, 2], keepDims: false), Engine.ReduceSum(counts, [0, 1, 2], keepDims: false));
    }

    private Tensor<T> LogSumExpLastAxis(Tensor<T> x)
    {
        int axis = x.Shape.Length - 1;
        var max = Engine.ReduceMax(x, [axis], keepDims: true, out _);
        var sum = Engine.ReduceSum(
            Engine.TensorExp(Engine.TensorSubtract(x, Engine.TensorBroadcastTo(max, x.Shape.ToArray()))), [axis], keepDims: true);
        return Engine.Reshape(Engine.TensorAdd(Engine.TensorLog(sum), max), x.Shape.ToArray().Take(axis).ToArray());
    }

    #endregion

    #region The dream

    /// <summary>
    /// One CMA-ES generation, every candidate scored in the dream; returns whether the search ended. The controller becomes the search
    /// distribution's mean.
    /// </summary>
    private bool EvolveControllerGeneration(out T loss)
    {
        var cma = CMAESOptimizer<T, Vector<T>, Vector<T>>.CreateForFunction(new CMAESOptimizerOptions<T, Vector<T>, Vector<T>>
        {
            PopulationSize = _options.ControllerPopulationSize,
            InitialStepSize = _options.ControllerInitialStepSize,
        });

        // The first search starts from zero, a later one from the controller there is.
        var search = _cycle.ControllerSearch ??= cma.CreateSearchState(
            _controllerReady ? _controllerParameters : new Vector<T>(_controllerParameters.Length));
        var generation = cma.Ask(search, Random);
        var returns = DreamReturns(generation.Points);

        // CMA-ES minimises: the negated return, plus a penalty on large weights.
        var weights = RLTensorOps.StackRows(generation.Points);
        var penalty = Engine.TensorMultiplyScalar(
            Engine.ReduceMean(Engine.TensorSquare(weights), [1], keepDims: false), NumOps.FromDouble(_options.ControllerWeightPenalty)).ToVector();
        cma.Tell(search, generation, Engine.Subtract(penalty, returns).ToArray());
        _controllerParameters = Vector<double>.FromArray(search.Mean).AsTensor().Cast<T>().ToVector();
        _controllerReady = true;

        _lastDreamReturn = NumOps.Divide(Engine.Sum(returns), NumOps.FromDouble(returns.Length));
        loss = NumOps.Negate(_lastDreamReturn);
        bool finished = search.Generation >= _options.ControllerGenerations || search.IsDegenerate;
        if (finished) _cycle.ControllerSearch = null;
        return finished;
    }

    internal T DreamReturn(Vector<T> controllerParameters) => DreamReturns([controllerParameters])[0];

    /// <summary>
    /// Each controller's mean return over ControllerEvaluationRollouts dreams. All dreams of all controllers run as one batch. A dream starts
    /// at the first state of a stored episode, collects the predicted rewards, and ends after RolloutLength steps or when M predicts an ending
    /// as the likelier outcome.
    /// </summary>
    internal Vector<T> DreamReturns(IReadOnlyList<Vector<T>> controllers)
    {
        int rollouts = _options.ControllerEvaluationRollouts, rows = controllers.Count * rollouts;
        var starts = _cycle.Stage == WorldModelsTrainingStage.Controller && _cycle.StagePrepared ? _cycle.EpochOrder : WindowStarts(int.MaxValue);
        if (starts.Count == 0) throw new InvalidOperationException("A dream starts at a stored state, and none is stored.");
        var entries = SequentialReplay.Entries;
        var (mean, logVar) = EncodeStored(Enumerable.Range(0, rows).Select(_ => entries[starts[Random.Next(starts.Count)]].State).ToList());
        var z = Reparameterize(mean, logVar);

        var layers = BuildControllers(controllers);
        var memory = new MemoryState(_options.RNNLayers, rows, _options.RNNHiddenSize);
        var total = new Tensor<T>([rows, 1]);
        // 0 once a dream has ended, otherwise the discount of the step.
        var weight = new Tensor<T>([rows, 1], Vector<T>.CreateDefault(rows, NumOps.One));
        for (int step = 0; step < _options.RolloutLength; step++)
        {
            var action = ControllerForward(layers, z, memory.Top);
            var output = Engine.Reshape(_mdnHead.Forward(StepMemory(z, action, memory)), [rows, MdnOutputSize]);
            total = Engine.TensorAdd(total, Engine.TensorMultiply(weight, Engine.TensorNarrow(output, 1, 3 * MixtureBlock, 1)));
            var ended = Engine.TensorGreaterThan(Engine.TensorNarrow(output, 1, 3 * MixtureBlock + 1, 1), NumOps.Zero);
            weight = Engine.TensorMultiplyScalar(Engine.TensorSubtract(weight, Engine.TensorMultiply(weight, ended)), DiscountFactor);
            DreamStepsSimulated += rows;
            if (!NumOps.GreaterThan(Engine.TensorSum(weight), NumOps.Zero)) break;
            z = SampleNextLatents(output);
        }

        DreamEvaluations += controllers.Count;
        return Engine.ReduceMean(Engine.Reshape(total, [controllers.Count, rollouts]), [1], keepDims: false).ToVector();
    }

    /// <summary>Dreamed controller evaluations so far.</summary>
    internal int DreamEvaluations { get; private set; }

    /// <summary>Dream time steps simulated so far, summed over rollouts.</summary>
    internal long DreamStepsSimulated { get; private set; }

    /// <summary>
    /// Draws z_{t+1} from the mixtures of every row of M's output: the mixture logits are divided by the temperature and the variances
    /// multiplied by it.
    /// </summary>
    internal Tensor<T> SampleNextLatents(Tensor<T> output)
    {
        int rows = output.Shape[0], latent = _options.LatentSize, mixtures = _options.NumMixtures;
        Tensor<T> Part(int i) => Engine.Reshape(Engine.TensorNarrow(output, 1, i * MixtureBlock, MixtureBlock), [rows, latent, mixtures]);
        double temperature = _options.Temperature;
        var probabilities = Engine.Softmax(Engine.TensorMultiplyScalar(Part(0), NumOps.FromDouble(1.0 / temperature)), 2);
        var means = Part(1);
        var deviations = Engine.TensorMultiplyScalar(Engine.TensorExp(Part(2)), NumOps.FromDouble(Math.Sqrt(temperature)));
        var uniform = Engine.Reshape(UniformTensor(rows, latent), [rows, latent, 1]);
        var normal = Engine.Reshape(StandardNormalTensor(rows, latent), [rows, latent, 1]);

        // Component k is drawn where the uniform number is below the running sum up to k, and not below the one before it.
        var z = new Tensor<T>([rows, latent, 1]);
        var running = new Tensor<T>([rows, latent, 1]);
        var below = new Tensor<T>([rows, latent, 1]);
        for (int k = 0; k < mixtures; k++)
        {
            Tensor<T> Component(Tensor<T> of) => Engine.TensorNarrow(of, 2, k, 1);
            running = Engine.TensorAdd(running, Component(probabilities));
            var within = k == mixtures - 1
                ? new Tensor<T>([rows, latent, 1], Vector<T>.CreateDefault(rows * latent, NumOps.One))
                : Engine.TensorGreaterThan(running, uniform);
            var draw = Engine.TensorAdd(Component(means), Engine.TensorMultiply(Component(deviations), normal));
            z = Engine.TensorAdd(z, Engine.TensorMultiply(Engine.TensorSubtract(within, below), draw));
            below = within;
        }

        return Engine.Reshape(z, [rows, latent]);
    }

    #endregion

    #region V, M and C

    private Tensor<T> Observations(IReadOnlyList<Vector<T>> frames)
    {
        var batch = RLTensorOps.Batch(frames, _options.StateSize);
        return _options.ObservationScale == 1.0 ? batch : Engine.TensorMultiplyScalar(batch, NumOps.FromDouble(_options.ObservationScale));
    }

    /// <summary>V's posterior for scaled observations: the mean and the log variance of z.</summary>
    internal (Tensor<T> Mean, Tensor<T> LogVar) Encode(Tensor<T> observations)
        => Split(Engine.Reshape(_vaeEncoder.Predict(observations), [observations.Shape[0], 2 * _options.LatentSize]));

    /// <summary>V's posterior for stored observations, each encoded once until V changes.</summary>
    private (Tensor<T> Mean, Tensor<T> LogVar) EncodeStored(IReadOnlyList<Vector<T>> frames)
    {
        var missing = frames.Where(frame => !_encoded.ContainsKey(frame)).Distinct(TensorReferenceComparer<Vector<T>>.Instance).ToList();
        for (int start = 0; start < missing.Count; start += EncodingBatch)
        {
            var part = missing.GetRange(start, Math.Min(EncodingBatch, missing.Count - start));
            var rows = RLTensorOps.Rows(Engine.Reshape(_vaeEncoder.Predict(Observations(part)), [part.Count, 2 * _options.LatentSize]), part.Count);
            for (int i = 0; i < part.Count; i++) _encoded[part[i]] = rows[i];
        }

        return Split(RLTensorOps.StackRows(frames.Select(frame => _encoded[frame]).ToList()));
    }

    private (Tensor<T> Mean, Tensor<T> LogVar) Split(Tensor<T> encoded)
        => (Engine.TensorNarrow(encoded, 1, 0, _options.LatentSize), Engine.TensorNarrow(encoded, 1, _options.LatentSize, _options.LatentSize));

    /// <summary>A draw z = mean + exp(logVar / 2) * noise.</summary>
    private Tensor<T> Reparameterize(Tensor<T> mean, Tensor<T> logVar) => Engine.TensorAdd(mean, Engine.TensorMultiply(
        Engine.TensorExp(Engine.TensorMultiplyScalar(logVar, NumOps.FromDouble(0.5))), StandardNormalTensor(mean.Shape[0], mean.Shape[1])));

    /// <summary>
    /// Lays the parameters of P controllers out as layers, each with weights [P, inputs, outputs] and biases [P, 1, outputs].
    /// </summary>
    private List<(Tensor<T> Weights, Tensor<T> Bias)> BuildControllers(IReadOnlyList<Vector<T>> controllers)
    {
        foreach (var parameters in controllers) Expect(parameters, _controllerParameters.Length, nameof(controllers));
        var all = RLTensorOps.StackRows(controllers);
        var layers = new List<(Tensor<T>, Tensor<T>)>();
        int offset = 0;
        Tensor<T> Take(int rows, int columns)
        {
            var part = Engine.Reshape(Engine.TensorNarrow(all, 1, offset, rows * columns), [controllers.Count, rows, columns]);
            offset += rows * columns;
            return part;
        }

        for (int l = 1; l < _controllerLayerSizes.Length; l++)
            layers.Add((Take(_controllerLayerSizes[l - 1], _controllerLayerSizes[l]), Take(1, _controllerLayerSizes[l])));
        return layers;
    }

    /// <summary>a = tanh(W [z h] + b) for every row, the rows divided evenly among the controllers in order.</summary>
    private Tensor<T> ControllerForward(List<(Tensor<T> Weights, Tensor<T> Bias)> layers, Tensor<T> z, Tensor<T> memory)
    {
        int rows = z.Shape[0], controllers = layers[0].Weights.Shape[0];
        var x = Engine.Reshape(Engine.TensorConcatenate([z, memory], axis: 1), [controllers, rows / controllers, _controllerLayerSizes[0]]);
        foreach (var (weights, bias) in layers)
        {
            var linear = Engine.TensorMatMul(x, weights);
            x = Engine.TensorTanh(Engine.TensorAdd(linear, Engine.TensorBroadcastTo(bias, linear.Shape.ToArray())));
        }

        return Engine.Reshape(x, [rows, _options.ActionSize]);
    }

    /// <summary>Steps the LSTM stack on [z, a], moving <paramref name="memory"/> on; returns the top layer's output [rows, 1, hidden].</summary>
    private Tensor<T> StepMemory(Tensor<T> z, Tensor<T> action, MemoryState memory)
    {
        var x = Engine.Reshape(Engine.TensorConcatenate([z, action], axis: 1), [z.Shape[0], 1, _options.LatentSize + _options.ActionSize]);
        for (int i = 0; i < _lstmLayers.Count; i++)
            x = _lstmLayers[i].ForwardFromState(x, memory.Hidden[i], memory.Cell[i], out memory.Hidden[i], out memory.Cell[i]);
        return Engine.Reshape(x, [z.Shape[0], 1, _options.RNNHiddenSize]);
    }

    /// <summary>The LSTM stack's states, each [rows, hidden], zero at the start of an episode.</summary>
    private sealed class MemoryState
    {
        internal readonly Tensor<T>[] Hidden;
        internal readonly Tensor<T>[] Cell;

        internal MemoryState(int layers, int rows, int size)
        {
            Tensor<T>[] Zeros() => Enumerable.Range(0, layers).Select(_ => new Tensor<T>([rows, size])).ToArray();
            Hidden = Zeros();
            Cell = Zeros();
        }

        /// <summary>The h that the controller reads.</summary>
        internal Tensor<T> Top => Hidden[Hidden.Length - 1];
    }

    private Vector<T> Pack(MemoryState memory)
        => Engine.TensorConcatenate([.. memory.Hidden, .. memory.Cell], axis: 1).ToVector();

    private void Unpack(Vector<T> packed, MemoryState memory)
    {
        int layers = _options.RNNLayers, size = _options.RNNHiddenSize;
        for (int i = 0; i < layers; i++)
        {
            memory.Hidden[i] = Row(packed.GetSubVector(i * size, size));
            memory.Cell[i] = Row(packed.GetSubVector((layers + i) * size, size));
        }
    }

    private static Tensor<T> Row(Vector<T> vector) => new([1, vector.Length], vector.Clone());

    private Tensor<T> StandardNormalTensor(int rows, int columns) => new([rows, columns], RLTensorOps.StandardNormal<T>(Random, rows * columns));

    private Tensor<T> UniformTensor(int rows, int columns)
        => new([rows, columns], new Vector<double>(Enumerable.Range(0, rows * columns).Select(_ => Random.NextDouble())).AsTensor().Cast<T>().ToVector());

    #endregion

    /// <summary>M's mixture-density head, whose weights and biases determine every dreamed z, reward and ending.</summary>
    internal DenseLayer<T> MixtureHead => _mdnHead;

    /// <summary>M's LSTM layers, bottom first.</summary>
    internal IReadOnlyList<LSTMLayer<T>> MemoryLayers => _lstmLayers;

    /// <summary>The running CMA-ES search, or null outside the Controller stage.</summary>
    internal CMAESSearchState? ControllerSearch => _cycle.ControllerSearch;

    /// <summary>How many windows of RNNSequenceLength the stored episodes make.</summary>
    internal int SequenceWindowCount => WindowStarts(_options.RNNSequenceLength).Count;

    /// <inheritdoc/>
    public override Dictionary<string, T> GetMetrics()
    {
        var metrics = base.GetMetrics();
        metrics["Stage"] = NumOps.FromDouble((int)_cycle.Stage);
        metrics["DreamReturn"] = _lastDreamReturn;
        return metrics;
    }

    /// <inheritdoc/>
    public override ModelMetadata<T> GetModelMetadata()
    {
        return new ModelMetadata<T>
        {
            Name = "World Models",
            FeatureCount = _options.StateSize,
            Complexity = ParameterCount,
            AdditionalInfo = new Dictionary<string, object>
            {
                ["StateSize"] = _options.StateSize,
                ["ActionSize"] = _options.ActionSize,
                ["VisionNetwork"] = _options.VisionNetwork.ToString(),
                ["LatentSize"] = _options.LatentSize,
                ["RNNHiddenSize"] = _options.RNNHiddenSize,
                ["RNNLayers"] = _options.RNNLayers,
                ["NumMixtures"] = _options.NumMixtures,
                ["Stage"] = _cycle.Stage.ToString(),
            },
        };
    }
}
