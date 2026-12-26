using AiDotNet.ActivationFunctions;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.NeuralNetworks.SyntheticData;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Training;

namespace AiDotNet.NeuralNetworks.SyntheticData;

/// <summary>
/// TimeGAN generator for synthesizing realistic time-series tabular data while preserving
/// temporal dynamics using an embedding-supervisor-adversarial training framework.
/// </summary>
/// <remarks>
/// <para>
/// TimeGAN uses five jointly trained components in a shared latent space:
///
/// <code>
///  Real Data ──► Embedder ──► H_real ──► Recovery ──► Reconstructed Data
///                                │
///                                ▼
///                          Supervisor ──► H_supervised
///                                │
///  Noise ──────► Generator ──► H_fake ──► Discriminator ──► Real/Fake?
///                                │
///                          Supervisor ──► H_fake_supervised
/// </code>
///
/// Training has three phases:
/// 1. <b>Embedding phase</b>: Train embedder + recovery to reconstruct data
/// 2. <b>Supervised phase</b>: Train supervisor to predict next-step embeddings
/// 3. <b>Joint phase</b>: Train all 5 components together with combined losses
///
/// This implementation follows the standard neural network architecture pattern with:
/// - Proper inheritance from NeuralNetworkBase
/// - Layers = generator network (user-overridable via Architecture)
/// - Auxiliary networks (embedder, recovery, supervisor, discriminator) are internal
/// </para>
/// <para>
/// <b>For Beginners:</b> TimeGAN works by:
///
/// 1. Learning to compress time-series into a simpler space (embedding)
/// 2. Learning how data moves through time in that space (supervisor)
/// 3. Learning to generate realistic fake data using both spatial and temporal info
///
/// Example usage:
/// <code>
/// var architecture = new NeuralNetworkArchitecture&lt;double&gt;(
///     inputFeatures: 64,
///     outputSize: 64
/// );
/// var options = new TimeGANOptions&lt;double&gt;
/// {
///     SequenceLength = 24,
///     HiddenDimension = 64,
///     Epochs = 2000
/// };
/// var timegan = new TimeGANGenerator&lt;double&gt;(architecture, options);
/// timegan.Fit(data, columns, epochs: 2000);
/// var synthetic = timegan.Generate(1000);
/// </code>
/// </para>
/// <para>
/// Reference: "Time-series Generative Adversarial Networks" (Yoon et al., NeurIPS 2019)
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelCategory(ModelCategory.SyntheticDataGenerator)]
[ModelTask(ModelTask.Generation)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("Time-series Generative Adversarial Networks",
    "https://papers.nips.cc/paper/2019/hash/c9efe5f26cd17ba6216bbe2a7d26d490-Abstract.html",
    Year = 2019,
    Authors = "Jinsung Yoon, Daniel Jarrett, Mihaela van der Schaar")]
public partial class TimeGANGenerator<T> : NeuralSyntheticTabularGeneratorBase<T>, ISyntheticTabularGenerator<T>
{
    private readonly TimeGANOptions<T> _options;
    // One dedicated optimizer per training phase (Yoon et al. 2019 uses separate
    // solvers: embedder, supervisor, generator, discriminator). See CTGANGenerator
    // for why a single shared AdamOptimizer corrupts its flat moment buffer across
    // networks of different parameter counts and diverges.
    private IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> _embedderOptimizer;
    private IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> _supervisorOptimizer;
    private IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> _generatorOptimizer;
    private IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> _discriminatorOptimizer;
    private ILossFunction<T> _lossFunction;

    // Synthetic tabular data infrastructure
    private List<ColumnMetadata> _columns = new();
    private int _dataWidth;

    // Per-column min-max scaling, as the TimeGAN reference (Yoon et al. 2019, utils.MinMaxScaler) applies before
    // training and undoes on the generated output: x_unit = (x - min) / (range + 1e-7), x = x_unit * range + min.
    private Vector<T> _columnMin = new Vector<T>(0);
    private Vector<T> _columnRange = new Vector<T>(0);

    // Sorted distinct training values of each categorical column (empty for numerical columns): a generated
    // categorical value is decoded to the nearest of them. Fitted from the data, persisted, never trained.
    [FittedParameter]
    private List<Vector<T>> _categoryLevels = new();
    private Random _random;

    // HiddenDimension and NumLayers determine every component's shape. Options remain mutable so a
    // caller can configure a later Fit, but changing them must not reinterpret materialized weights.
    private int _materializedHiddenDimension;
    private int _materializedNumLayers;

    // Embedder (auxiliary): data → latent
    private readonly List<GRULayer<T>> _embedderLayers = new();
    private FullyConnectedLayer<T>? _embedderOutput;

    // Recovery (auxiliary): latent → data
    private readonly List<FullyConnectedLayer<T>> _recoveryLayers = new();
    private FullyConnectedLayer<T>? _recoveryOutput;

    // Generator output head (Layers = generator recurrent stack)
    private FullyConnectedLayer<T>? _generatorOutput;

    // Supervisor (auxiliary): latent_t → latent_{t+1}
    private readonly List<GRULayer<T>> _supervisorLayers = new();
    private FullyConnectedLayer<T>? _supervisorOutput;

    // Discriminator (auxiliary): bidirectional latent sequence → per-step real/fake
    private readonly List<GRULayer<T>> _discriminatorForwardLayers = new();
    private readonly List<GRULayer<T>> _discriminatorBackwardLayers = new();
    private readonly List<DropoutLayer<T>> _discDropoutLayers = new();
    private FullyConnectedLayer<T>? _discriminatorOutput;

    // Whether custom layers are being used
    private bool _usingCustomLayers;

    /// <summary>
    /// Gets the TimeGAN-specific options.
    /// </summary>
    /// <remarks>
    /// Changes to <see cref="TimeGANOptions{T}.HiddenDimension"/> or
    /// <see cref="TimeGANOptions{T}.NumLayers"/> take effect on the next <see cref="Fit"/> call.
    /// Existing trained layers, inference, cloning, serialization, and metadata retain the topology
    /// that was materialized by the most recent construction or fit.
    /// </remarks>
    public TimeGANOptions<T> TimeGanOptions => _options;

    /// <inheritdoc />
    public IReadOnlyList<ColumnMetadata> Columns => _columns.AsReadOnly();

    /// <inheritdoc />
    public bool IsFitted { get => CanMakeRows; private set => CanMakeRows = value; }

    /// <summary>
    /// Initializes a new TimeGAN generator with the specified architecture.
    /// </summary>
    /// <param name="architecture">The neural network architecture defining input/output dimensions and optional custom layers.</param>
    /// <param name="options">TimeGAN-specific options for temporal generation configuration.</param>
    /// <param name="optimizer">Gradient-based optimizer (defaults to Adam).</param>
    /// <param name="lossFunction">Loss function (defaults based on task type).</param>
    /// <summary>
    /// Initializes a new instance with default architecture settings.
    /// </summary>
    public TimeGANGenerator()
        : this(new NeuralNetworkArchitecture<T>(
            inputType: Enums.InputType.OneDimensional,
            taskType: Enums.NeuralNetworkTaskType.Regression,
            inputSize: 10,
            outputSize: 10))
    {
    }

    public TimeGANGenerator(NeuralNetworkArchitecture<T> architecture,
        TimeGANOptions<T>? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null)
        : base(architecture, lossFunction ?? NeuralNetworkHelper<T>.GetDefaultLossFunction(architecture.TaskType), (options ??= new TimeGANOptions<T>()).MaxGradNorm)
    {
        _options = options;
        // Through the base's Options: that is what seeds the layer-initialization scope from Options.Seed, so the
        // recurrent stacks InitializeLayers builds get reproducible weights. Without it two fits with one seed started
        // from different weights.
        Options = _options;
        ValidateOptions();
        _lossFunction = lossFunction ?? NeuralNetworkHelper<T>.GetDefaultLossFunction(architecture.TaskType);
        AdamOptimizer<T, Tensor<T>, Tensor<T>> MakeAdam() =>
            new(this, new Models.Options.AdamOptimizerOptions<T, Tensor<T>, Tensor<T>>
            {
                InitialLearningRate = _options.LearningRate,
                Beta1 = 0.5,
                Beta2 = 0.9,
                UseAdaptiveLearningRate = false,
                UseAMSGrad = false,
            });
        _generatorOptimizer = optimizer ?? MakeAdam();
        _discriminatorOptimizer = MakeAdam();
        _embedderOptimizer = MakeAdam();
        _supervisorOptimizer = MakeAdam();
        _random = _options.Seed.HasValue
            ? RandomHelper.CreateSeededRandom(_options.Seed.Value)
            : RandomHelper.CreateSecureRandom();

        InitializeLayers();
    }

    private void ValidateOptions()
    {
        if (_options.NumLayers < 1)
        {
            throw new ArgumentOutOfRangeException(
                nameof(TimeGANOptions<T>.NumLayers),
                _options.NumLayers,
                "TimeGAN requires at least one layer.");
        }
    }

    #region Layer Initialization (GANDALF Pattern)

    /// <summary>
    /// Initializes the generator layers (Layers = generator network, user-overridable).
    /// </summary>
    protected override void InitializeLayers()
    {
        int hiddenDim = _options.HiddenDimension;
        int numLayers = _options.NumLayers;

        if (Architecture.Layers is not null && Architecture.Layers.Count > 0)
        {
            Layers.AddRange(Architecture.Layers);
            _generatorOutput = null;
            _usingCustomLayers = true;
        }
        else
        {
            var identity = new IdentityActivation<T>() as IActivationFunction<T>;

            for (int i = 0; i < numLayers; i++)
            {
                Layers.Add(new GRULayer<T>(hiddenDim, returnSequences: true, resetAfter: false));
            }
            _generatorOutput = new FullyConnectedLayer<T>(hiddenDim, hiddenDim, identity);
            _usingCustomLayers = false;

            // Before fitting, public activation inspection accepts the architecture width. Materialize
            // the lazy recurrent stack with that contract now so ParameterLayout is stable and cannot
            // later bind the generator to whichever probe happens to reach it first.
            int initialNoiseWidth = Architecture.InputSize > 0 ? Architecture.InputSize : hiddenDim;
            _ = GeneratorForwardBatched(new Tensor<T>([1, 1, initialNoiseWidth]), isTraining: false);
        }

        _materializedHiddenDimension = hiddenDim;
        _materializedNumLayers = numLayers;
    }

    private void RebuildAllNetworks()
    {
        int hiddenDim = _options.HiddenDimension;
        int numLayers = _options.NumLayers;
        var identity = new IdentityActivation<T>() as IActivationFunction<T>;

        // Rebuild generator (Layers) if not using custom. TimeGAN's generator is recurrent:
        // every output at t depends on the current noise and the preceding generated state.
        if (!_usingCustomLayers)
        {
            Layers.Clear();
            for (int i = 0; i < numLayers; i++)
            {
                Layers.Add(new GRULayer<T>(hiddenDim, returnSequences: true, resetAfter: false));
            }
            _generatorOutput = new FullyConnectedLayer<T>(hiddenDim, hiddenDim, identity);
        }
        else
        {
            // A custom architecture remains a complete, caller-owned generator definition.
            _generatorOutput = null;
        }

        // Embedder: paper §4.1 recurrent temporal mapping, followed by a pointwise head.
        _embedderLayers.Clear();
        for (int i = 0; i < numLayers; i++)
        {
            _embedderLayers.Add(new GRULayer<T>(hiddenDim, returnSequences: true, resetAfter: false));
        }
        _embedderOutput = new FullyConnectedLayer<T>(hiddenDim, hiddenDim, identity);

        // Recovery: latent -> latent hidden stack, then a projection back out to the data width.
        _recoveryLayers.Clear();
        for (int i = 0; i < numLayers; i++)
        {
            _recoveryLayers.Add(new FullyConnectedLayer<T>(hiddenDim, hiddenDim, identity));
        }
        _recoveryOutput = new FullyConnectedLayer<T>(hiddenDim, _dataWidth, identity);

        // Supervisor: the authors use one fewer recurrent layer than the generator. At NumLayers == 1
        // the pointwise output head remains the complete supervisor stage.
        _supervisorLayers.Clear();
        for (int i = 0; i < numLayers - 1; i++)
        {
            _supervisorLayers.Add(new GRULayer<T>(hiddenDim, returnSequences: true, resetAfter: false));
        }
        _supervisorOutput = new FullyConnectedLayer<T>(hiddenDim, hiddenDim, identity);

        // Discriminator: paper §4.2 uses aligned forward/backward recurrent states and a
        // feedforward per-step classification head. Keep the two directions explicit here so the
        // backward result can be reversed back into the original time order before concatenation.
        _discriminatorForwardLayers.Clear();
        _discriminatorBackwardLayers.Clear();
        _discDropoutLayers.Clear();
        for (int i = 0; i < numLayers; i++)
        {
            _discriminatorForwardLayers.Add(new GRULayer<T>(hiddenDim, returnSequences: true, resetAfter: false));
            _discriminatorBackwardLayers.Add(new GRULayer<T>(hiddenDim, returnSequences: true, resetAfter: false));
            _discDropoutLayers.Add(new DropoutLayer<T>(_options.DiscriminatorDropout));
        }
        _discriminatorOutput = new FullyConnectedLayer<T>(2 * hiddenDim, 1, identity);

        // Materialize every lazy recurrent component before any phase collects its parameter list.
        // Otherwise the first tape step would see zero GRU parameters and silently train only heads.
        int probeLength = Math.Max(2, _options.SequenceLength);
        var hiddenProbe = new Tensor<T>([1, probeLength, hiddenDim]);
        _ = EmbedderForwardBatched(new Tensor<T>([1, probeLength, _dataWidth]), isTraining: false);
        if (!_usingCustomLayers)
        {
            _ = GeneratorForwardBatched(hiddenProbe, isTraining: false);
        }
        _ = SupervisorForwardBatched(hiddenProbe, isTraining: false);
        _ = RecoveryForwardBatched(hiddenProbe, isTraining: false);
        _ = DiscriminatorForwardBatched(hiddenProbe, isTraining: false);

        // Commit the snapshot only after every component was rebuilt successfully.
        _materializedHiddenDimension = hiddenDim;
        _materializedNumLayers = numLayers;
    }

    #endregion

    #region ISyntheticTabularGenerator Implementation

    /// <inheritdoc />
    public void Fit(Matrix<T> data, IReadOnlyList<ColumnMetadata> columns, int? epochs = null)
    {
        int epochCount = epochs ?? _options.Epochs;
        // Options remain publicly accessible after construction, so validate again before using
        // them to rebuild the component networks.
        ValidateOptions();

        // Reject configurations that would silently no-op training. With
        // epochCount <= 0 every phase loop runs zero iterations and IsFitted
        // would still flip true at the bottom (untrained model marked
        // ready for Generate). With SequenceLength < 2 there are no
        // (xt, xt+1) pairs so Phase 2 (supervisor) and the supervised
        // term of Phase 3 (joint) become no-ops — the TimeGAN variant
        // described in the class docs is no longer what's being trained.
        if (epochCount <= 0)
            throw new ArgumentOutOfRangeException(nameof(epochCount), epochCount, "epochCount must be greater than 0.");
        RequireRowMakerEpochs(epochCount / 3, $"{epochCount} epochs were asked for, and TimeGAN divides them over three phases, of which "
            + "the last trains the generator. Use at least 3 epochs.");
        if (_options.SequenceLength < 2)
            throw new InvalidOperationException(
                "TimeGAN requires SequenceLength >= 2 for the supervisor + temporal-supervision objectives. "
                + $"Got SequenceLength = {_options.SequenceLength}.");

        // Cloned with the fitted statistics, so Discrete columns decode inside their training range.
        _columns = SyntheticTabularGeneratorBase<T>.PrepareColumns(data, columns);
        _dataWidth = data.Columns;
        int seqLen = _options.SequenceLength;

        BuildFromConstructionSequence(() => RebuildAllNetworks());

        // The networks end in sigmoids, so they are trained on min-max scaled features (TimeGAN reference).
        FitScaling(data);
        var sequences = PrepareSequences(ScaleToUnit(data), seqLen);
        if (sequences.Count == 0)
        {
            throw new InvalidOperationException(
                "TimeGAN.Fit: no usable sequences produced from the input data "
                + $"(data rows = {data.Rows}, SequenceLength = {seqLen}). "
                + "Need at least one window of length >= SequenceLength.");
        }
        if (!sequences.Exists(seq => seq.Rows >= 2))
        {
            throw new InvalidOperationException(
                "TimeGAN.Fit: every prepared sequence has fewer than two timesteps, "
                + "so the supervisor's next-step objective can never produce a pair. "
                + "Increase the input row count or lower SequenceLength.");
        }

        int batchSize = Math.Min(_options.BatchSize, sequences.Count);
        // Honor the caller's total epochCount budget across the three phases —
        // the prior `phaseDuration = max(1, epochCount/3)` formulation ran each
        // phase that many times, so the model actually trained for
        // 3·phaseDuration passes (over-training when epochCount < 3 since
        // Math.Max(1, …) floors to 1 per phase, and dropping the remainder
        // for non-multiples of 3). Split as base + remainder distribution.
        int baseEpochs = epochCount / 3;
        int remainder = epochCount % 3;
        int phase1Epochs = baseEpochs + (remainder > 0 ? 1 : 0);
        int phase2Epochs = baseEpochs + (remainder > 1 ? 1 : 0);
        int phase3Epochs = baseEpochs;
        T lr = NumOps.FromDouble(_options.LearningRate / Math.Max(batchSize, 1));

        // Paper-faithful TimeGAN (Yoon et al. 2019) 3-phase training:
        // Phase 1: embedder + recovery learn the latent space via reconstruction.
        for (int epoch = 0; epoch < phase1Epochs; epoch++)
        {
            if (!BeginFitEpoch(epoch, epochCount)) break;
            for (int b = 0; b < sequences.Count; b += batchSize)
            {
                int end = Math.Min(b + batchSize, sequences.Count);
                TrainEmbeddingStepBatched(sequences, b, end);
            }
            EndFitEpoch(trainsRowMaker: false);
        }

        // Phase 2: supervisor learns next-step prediction in latent space.
        for (int epoch = 0; epoch < phase2Epochs; epoch++)
        {
            if (!BeginFitEpoch(phase1Epochs + epoch, epochCount)) break;
            for (int b = 0; b < sequences.Count; b += batchSize)
            {
                int end = Math.Min(b + batchSize, sequences.Count);
                TrainSupervisedStepBatched(sequences, b, end);
            }
            EndFitEpoch(trainsRowMaker: false);
        }

        // Phase 3: joint adversarial training. Per Yoon 2019 §3.3 schedule:
        // generator/supervisor step + critic step + embedder fine-tune per batch.
        for (int epoch = 0; epoch < phase3Epochs; epoch++)
        {
            if (!BeginFitEpoch(phase1Epochs + phase2Epochs + epoch, epochCount)) break;
            for (int b = 0; b < sequences.Count; b += batchSize)
            {
                int end = Math.Min(b + batchSize, sequences.Count);
                TrainDiscriminatorStepBatched(sequences, b, end);
                TrainGeneratorStepBatched(sequences, b, end);
                TrainEmbeddingStepBatched(sequences, b, end);
            }
            EndFitEpoch();
        }

        IsFitted = true;
    }

    /// <inheritdoc />
    public Task FitAsync(Matrix<T> data, IReadOnlyList<ColumnMetadata> columns, int? epochs = null, CancellationToken ct = default)
    {
        int epochCount = epochs ?? _options.Epochs;
        return Task.Run(() =>
        {
            ct.ThrowIfCancellationRequested();
            using var cancellation = AiDotNet.Helpers.BuildCancellation.Enter(ct);
            Fit(data, columns, epochCount);
        }, ct);
    }

    /// <inheritdoc />
    public Matrix<T> Generate(int numSamples, Vector<T>? conditionColumn = null, Vector<T>? conditionValue = null)
    {
        if (!IsFitted || _recoveryOutput is null)
        {
            throw new InvalidOperationException("Generator must be fitted before generating data.");
        }

        int seqLen = _options.SequenceLength;
        int hiddenDim = _materializedHiddenDimension;

        int numSequences = (int)Math.Ceiling((double)numSamples / seqLen);
        if (numSequences == 0)
        {
            return new Matrix<T>(numSamples, _dataWidth);
        }

        // Generate complete sequences in one recurrent pass. Processing one vector at a time resets
        // a stateless GRU at every t and degenerates back into independent row generation.
        var noise = GenerateNoiseBatchTensor(numSequences, seqLen, hiddenDim);
        var generated = GeneratorForwardBatched(noise, isTraining: false);
        var supervised = SupervisorForwardBatched(generated, isTraining: false);
        var recovered = RecoveryForwardBatched(supervised, isTraining: false);

        // Row r is time step r % seqLen of sequence r / seqLen.
        var rows = recovered.Reshape([numSequences * seqLen, recovered.Shape[2]]);
        return DecodeFromUnit(Engine.TensorSlice(rows, [0, 0], [numSamples, _dataWidth])).ToMatrix();
    }

    #endregion

    #region Training Phases

    /// <summary>
    /// Paper-faithful TimeGAN Phase 1 (Yoon et al. 2019 §3.1):
    /// joint embedder + recovery training on the reconstruction objective
    /// <c>L_R = E[||x - r(e(x))||_2^2]</c>. Tape-tracked so backprop flows
    /// through both networks in a single optimizer step.
    /// </summary>
    private void TrainEmbeddingStepBatched(List<Matrix<T>> sequences, int startIdx, int endIdx)
    {
        var xBatch = BuildSequenceBatch(sequences, startIdx, endIdx);
        if (xBatch.Shape[0] == 0) return;

        var embedderRecoveryLayers = new List<ILayer<T>>();
        embedderRecoveryLayers.AddRange(_embedderLayers);
        if (_embedderOutput is not null) embedderRecoveryLayers.Add(_embedderOutput);
        embedderRecoveryLayers.AddRange(_recoveryLayers);
        if (_recoveryOutput is not null) embedderRecoveryLayers.Add(_recoveryOutput);
        var paramsList = TapeTrainingStep<T>.CollectParameters(embedderRecoveryLayers);

        // GPU-RESIDENT fast path — Phase 1 embedder + recovery reconstruction.
        var trainableEmbRec = embedderRecoveryLayers.OfType<ITrainableLayer<T>>().ToList();
        if (trainableEmbRec.Count > 0)
        {
            Tensor<T> Fwd(Tensor<T> x) => RecoveryForwardBatched(EmbedderForwardBatched(x, true), true);
            Tensor<T> Loss(Tensor<T> r, Tensor<T> x)
            {
                var d = Engine.TensorSubtract(r, x);
                var s = Engine.TensorMultiply(d, d);
                var axes = Enumerable.Range(0, s.Shape.Length).ToArray();
                var m = Engine.ReduceMean(s, axes, keepDims: false);
                return Engine.TensorMultiplyScalar(m, NumOps.FromDouble(_options.ReconstructionWeight));
            }
            // One step through the shared training step: the fused plan when it applies, otherwise the shared eager
            // tape step on the same objective.
            FusedTrainingStep<T>.Step(
                this, trainableEmbRec, xBatch, xBatch,
                forward: Fwd,
                computeLoss: Loss,
                optimizer: _embedderOptimizer,
                extraTensors: paramsList);
        }
    }

    /// <summary>
    /// Paper-faithful TimeGAN Phase 2 (Yoon et al. 2019 §3.2):
    /// supervisor next-step prediction in the embedded space.
    /// <c>L_S = E[||h_{t+1} - s(h_t)||_2^2]</c>. Embedder is frozen
    /// (Phase 1 produced it).
    /// </summary>
    private void TrainSupervisedStepBatched(List<Matrix<T>> sequences, int startIdx, int endIdx)
    {
        var xBatch = BuildSequenceBatch(sequences, startIdx, endIdx);
        if (xBatch.Shape[0] == 0 || xBatch.Shape[1] < 2) return;

        var supervisorLayers = new List<ILayer<T>>();
        supervisorLayers.AddRange(_supervisorLayers);
        if (_supervisorOutput is not null) supervisorLayers.Add(_supervisorOutput);
        var paramsList = TapeTrainingStep<T>.CollectParameters(supervisorLayers);

        // Embedder runs OUTSIDE the tape (frozen for this step).
        var embeddings = EmbedderForwardBatched(xBatch, isTraining: false);
        var (ht, htNext) = BuildAdjacentLatentBatch(embeddings);

        // GPU-RESIDENT fast path — supervisor's next-step prediction. Embedder
        // is frozen; supervisor's layers are the only trainable set here.
        var trainableSup = supervisorLayers.OfType<ITrainableLayer<T>>().ToList();
        if (trainableSup.Count > 0)
        {
            Tensor<T> Fwd(Tensor<T> h) => SupervisorForwardBatched(h, isTraining: true);
            Tensor<T> Loss(Tensor<T> pred, Tensor<T> tgt)
            {
                var d = Engine.TensorSubtract(pred, tgt);
                var s = Engine.TensorMultiply(d, d);
                var axes = Enumerable.Range(0, s.Shape.Length).ToArray();
                return Engine.ReduceMean(s, axes, keepDims: false);
            }
            // One step through the shared training step: the fused plan when it applies, otherwise the shared eager
            // tape step on the same objective.
            FusedTrainingStep<T>.Step(
                this, trainableSup, ht, htNext,
                forward: Fwd,
                computeLoss: Loss,
                optimizer: _supervisorOptimizer,
                extraTensors: paramsList);
        }
    }

    /// <summary>
    /// Paper-faithful TimeGAN Phase 3 critic step (Yoon et al. 2019 §3.3):
    /// the discriminator learns to distinguish real embedded sequences from
    /// supervisor-rolled-out fake embedded sequences. BCE-with-logits via
    /// tape-tracked Engine.Sigmoid + Engine.TensorLog.
    /// </summary>
    private void TrainDiscriminatorStepBatched(List<Matrix<T>> sequences, int startIdx, int endIdx)
    {
        var xBatch = BuildSequenceBatch(sequences, startIdx, endIdx);
        if (xBatch.Shape[0] == 0) return;
        int batchSize = xBatch.Shape[0];
        int sequenceLength = xBatch.Shape[1];
        int hiddenDim = _materializedHiddenDimension;

        // Real embedded sequence: x -> embedder. Fake: noise -> generator -> supervisor.
        // Both produced OUTSIDE the critic's tape so the critic only updates its own params.
        var realEmb = EmbedderForwardBatched(xBatch, isTraining: false);
        var noise = GenerateNoiseBatchTensor(batchSize, sequenceLength, hiddenDim);
        var fakeEmb = GeneratorForwardBatched(noise, isTraining: false);
        var fakeSup = SupervisorForwardBatched(fakeEmb, isTraining: false);

        var discLayers = new List<ILayer<T>>();
        discLayers.AddRange(_discriminatorForwardLayers);
        discLayers.AddRange(_discriminatorBackwardLayers);
        if (_discriminatorOutput is not null) discLayers.Add(_discriminatorOutput);
        var paramsList = TapeTrainingStep<T>.CollectParameters(discLayers);

        // Non-saturating discriminator loss -log sigma(D(real)) - log(1 - sigma(D(fake))) on the shared eager tape
        // step; the real and fake latents were produced outside the step, so only the discriminator moves.
        Tensor<T> DiscriminatorObjective()
        {
            var realScores = DiscriminatorForwardBatched(realEmb, isTraining: true);
            var fakeScores = DiscriminatorForwardBatched(fakeSup, isTraining: true);
            var allAxes = Enumerable.Range(0, realScores.Shape.Length).ToArray();
            var lossReal = Engine.TensorNegate(Engine.ReduceMean(LogSigmoid(realScores), allAxes, keepDims: false));
            var lossFake = Engine.TensorNegate(Engine.ReduceMean(LogSigmoid(Engine.TensorNegate(fakeScores)), allAxes, keepDims: false));
            return Engine.TensorAdd(lossReal, lossFake);
        }

        Training.TapeTrainingStepper<T>.EagerObjectiveStep(paramsList, DiscriminatorObjective, _discriminatorOptimizer);
    }

    /// <summary>
    /// Paper-faithful TimeGAN Phase 3 generator + supervisor joint step:
    /// non-saturating adversarial loss + supervised next-step loss in the
    /// embedded space (Yoon et al. 2019 §3.3 joint training).
    /// </summary>
    private void TrainGeneratorStepBatched(List<Matrix<T>> sequences, int startIdx, int endIdx)
    {
        int hiddenDim = _materializedHiddenDimension;

        // Phase 3 joint loss (Yoon et al. 2019 §3.3) =
        //   L_U (unsupervised adversarial, non-saturating)
        //   + γ · L_S (supervised next-step MSE on real sequence pairs).
        // Without the L_S term the supervisor is updated only through the
        // adversarial gradient — the next-step temporal structure that
        // L_S explicitly preserves is lost once joint training begins.
        var xBatch = BuildSequenceBatch(sequences, startIdx, endIdx);
        if (xBatch.Shape[0] == 0 || xBatch.Shape[1] < 2) return;
        int supervisedBatch = xBatch.Shape[0];
        int sequenceLength = xBatch.Shape[1];

        // The embedder is frozen in this step. Run the full real sequence first, then shift the
        // recurrent embeddings; embedding x_t and x_(t+1) as unrelated rows loses their histories.
        var realEmbeddings = EmbedderForwardBatched(xBatch, isTraining: false);
        var (ht, htNext) = BuildAdjacentLatentBatch(realEmbeddings);

        var genSupLayers = new List<ILayer<T>>();
        genSupLayers.AddRange(Layers);
        if (_generatorOutput is not null) genSupLayers.Add(_generatorOutput);
        genSupLayers.AddRange(_supervisorLayers);
        if (_supervisorOutput is not null) genSupLayers.Add(_supervisorOutput);
        var paramsList = TapeTrainingStep<T>.CollectParameters(genSupLayers);

        // The step's noise and real latent pairs travel in its packed input, which a compiled plan rebinds on every
        // replay; the forward returns the joint objective itself. Adversarial term: minimize -log σ(D(s(g(z)))), with
        // the discriminator read in inference mode and not trained.
        int advBatch = Math.Max(1, supervisedBatch);
        var noise = GenerateNoiseBatchTensor(advBatch, sequenceLength, hiddenDim);
        bool supervised = supervisedBatch > 0;
        int[] noiseShape = noise._shape;
        int[] latentShape = ht._shape;
        int noiseLength = noise.Length;
        int latentLength = ht.Length;
        double supervisedWeight = _options.SupervisedWeight;

        Tensor<T> JointObjective(Tensor<T> packed)
        {
            var stepNoise = StepInputPacking<T>.Slice(packed, 0, noiseShape);
            var fakeScores = DiscriminatorForwardBatched(
                SupervisorForwardBatched(GeneratorForwardBatched(stepNoise, isTraining: true), isTraining: true), isTraining: false);
            var advAxes = Enumerable.Range(0, fakeScores.Shape.Length).ToArray();
            var advLoss = Engine.TensorNegate(Engine.ReduceMean(LogSigmoid(fakeScores), advAxes, keepDims: false));
            if (!supervised)
            {
                // No paired data (sequence too short for next-step pairing): adversarial-only for this batch.
                return advLoss;
            }

            // Supervised term: L_S = E[||h_{t+1} - s(h_t)||_2^2] on real sequence pairs; the embedder is frozen by
            // Phase 1, so the pairs are data. Yoon 2019 weights L_U and L_S equally in the joint phase.
            var htPred = SupervisorForwardBatched(StepInputPacking<T>.Slice(packed, noiseLength, latentShape), isTraining: true);
            var diff = Engine.TensorSubtract(htPred, StepInputPacking<T>.Slice(packed, noiseLength + latentLength, latentShape));
            var sq = Engine.TensorMultiply(diff, diff);
            var supLoss = Engine.ReduceMean(sq, Enumerable.Range(0, sq.Shape.Length).ToArray(), keepDims: false);
            return Engine.TensorAdd(advLoss, Engine.TensorMultiplyScalar(supLoss, NumOps.FromDouble(supervisedWeight)));
        }

        var packedInput = supervised ? StepInputPacking<T>.Pack(noise, ht, htNext) : StepInputPacking<T>.Pack(noise);
        FusedTrainingStep<T>.Step(
            this, genSupLayers.OfType<ITrainableLayer<T>>().ToList(), packedInput, packedInput,
            forward: JointObjective,
            computeLoss: (loss, _) => loss,
            optimizer: _generatorOptimizer,
            extraTensors: paramsList);
    }
    /// <summary>
    /// Builds a batch of complete sequences as <c>[batch, time, features]</c>.
    /// Keeping the time axis is required for every recurrent TimeGAN component.
    /// </summary>
    private Tensor<T> BuildSequenceBatch(List<Matrix<T>> sequences, int startIdx, int endIdx)
    {
        int boundedEnd = Math.Min(endIdx, sequences.Count);
        int batchSize = Math.Max(0, boundedEnd - startIdx);
        if (batchSize == 0)
        {
            return new Tensor<T>([0, 0, _dataWidth]);
        }

        int sequenceLength = sequences[startIdx].Rows;
        var members = new Tensor<T>[batchSize];
        for (int s = startIdx; s < boundedEnd; s++)
        {
            var sequence = sequences[s];
            if (sequence.Rows != sequenceLength)
            {
                throw new InvalidOperationException(
                    "TimeGAN recurrent batches require equal sequence lengths within a batch.");
            }

            // The first _dataWidth columns, zero-padded when the sequence is narrower.
            var steps = Tensor<T>.FromMatrix(sequence);
            if (sequence.Columns > _dataWidth)
            {
                steps = Engine.TensorSlice(steps, [0, 0], [sequenceLength, _dataWidth]);
            }
            else if (sequence.Columns < _dataWidth)
            {
                steps = Engine.TensorConcatenate([steps, new Tensor<T>([sequenceLength, _dataWidth - sequence.Columns])], 1);
            }
            members[s - startIdx] = steps;
        }

        return Engine.TensorStack(members, 0);
    }

    /// <summary>
    /// Splits a recurrent embedding sequence into aligned current/next latent sequences.
    /// Engine narrowing preserves the gradient connection to the supervisor input.
    /// </summary>
    private (Tensor<T> Current, Tensor<T> Next) BuildAdjacentLatentBatch(Tensor<T> embeddings)
    {
        if (embeddings.Shape.Length != 3)
        {
            throw new ArgumentException(
                $"Expected recurrent embeddings shaped [batch, time, hidden], got rank {embeddings.Shape.Length}.",
                nameof(embeddings));
        }

        int sequenceLength = embeddings.Shape[1];
        if (sequenceLength < 2)
        {
            int batchSize = embeddings.Shape[0];
            int hiddenDimension = embeddings.Shape[2];
            return (
                new Tensor<T>([batchSize, 0, hiddenDimension]),
                new Tensor<T>([batchSize, 0, hiddenDimension]));
        }

        return (
            Engine.TensorNarrow(embeddings, 1, 0, sequenceLength - 1),
            Engine.TensorNarrow(embeddings, 1, 1, sequenceLength - 1));
    }

    private Tensor<T> GenerateNoiseBatchTensor(int batchSize, int sequenceLength, int dim)
    {
        // Box-Muller from the seeded _random, both outputs of each pair, so the options seed makes the
        // draw reproducible (an engine random fill would bypass _random).
        return SeededNoiseTensors.StandardNormalPairs<T>([batchSize, sequenceLength, dim], _random);
    }

    // ----- Batched, tape-tracked recurrent forward methods -----

    private Tensor<T> EmbedderForwardBatched(Tensor<T> x, bool isTraining)
    {
        var current = x;
        foreach (var layer in _embedderLayers) current = layer.Forward(current);
        if (_embedderOutput is not null)
        {
            current = Engine.Sigmoid(ApplyPointwise(_embedderOutput, current));
        }
        return current;
    }

    private Tensor<T> RecoveryForwardBatched(Tensor<T> h, bool isTraining)
    {
        var current = h;
        foreach (var layer in _recoveryLayers)
        {
            current = ApplyPointwise(layer, current);
            current = Engine.Sigmoid(current);
        }
        // The recovered data lives in the min-max unit scale, so the reference recovery head is a sigmoid
        // (Yoon et al. 2019, timegan.py: fully_connected(r_outputs, dim, activation_fn=tf.nn.sigmoid)). An identity
        // head decoded unbounded values outside the column's [min, max].
        if (_recoveryOutput is not null) current = Engine.Sigmoid(ApplyPointwise(_recoveryOutput, current));
        return current;
    }

    private Tensor<T> GeneratorForwardBatched(Tensor<T> noise, bool isTraining)
    {
        var current = noise;
        foreach (var layer in Layers)
        {
            current = layer.Forward(current);
            if (_usingCustomLayers)
            {
                // Preserve the established custom-layer contract: Architecture.Layers describes the
                // complete generator stack and each layer receives the historical sigmoid transform.
                current = Engine.Sigmoid(current);
            }
        }
        if (_generatorOutput is not null)
        {
            current = Engine.Sigmoid(ApplyPointwise(_generatorOutput, current));
        }
        return current;
    }

    private Tensor<T> SupervisorForwardBatched(Tensor<T> h, bool isTraining)
    {
        var current = h;
        foreach (var layer in _supervisorLayers) current = layer.Forward(current);
        if (_supervisorOutput is not null)
        {
            current = Engine.Sigmoid(ApplyPointwise(_supervisorOutput, current));
        }
        return current;
    }

    private Tensor<T> DiscriminatorForwardBatched(Tensor<T> h, bool isTraining)
    {
        var current = h;
        for (int i = 0; i < _discriminatorForwardLayers.Count; i++)
        {
            var forward = _discriminatorForwardLayers[i].Forward(current);
            var reversedInput = ReverseTimeSequence(current);
            var backwardReversed = _discriminatorBackwardLayers[i].Forward(reversedInput);
            var backward = ReverseTimeSequence(backwardReversed);
            current = Engine.Concat([forward, backward], forward.Shape.Length - 1);

            if (i < _discDropoutLayers.Count)
            {
                _discDropoutLayers[i].SetTrainingMode(isTraining);
                current = _discDropoutLayers[i].Forward(current);
            }
        }
        if (_discriminatorOutput is not null) current = ApplyPointwise(_discriminatorOutput, current);
        return current;
    }

    private Tensor<T> ApplyPointwise(FullyConnectedLayer<T> layer, Tensor<T> input)
    {
        if (input.Shape.Length <= 2)
        {
            return layer.Forward(input);
        }

        // A dense head in a temporal model is applied independently at each [batch,time] position.
        // Flattening the leading axes makes that contract explicit and ensures weight gradients are
        // reduced into a matrix rather than retaining a spurious batch dimension.
        int inputWidth = input.Shape[^1];
        var flattened = Engine.Reshape(input, [input.Length / inputWidth, inputWidth]);
        var projected = layer.Forward(flattened);
        int[] outputShape = input.Shape.ToArray();
        outputShape[^1] = projected.Shape[^1];
        return Engine.Reshape(projected, outputShape);
    }

    private Tensor<T> ReverseTimeSequence(Tensor<T> sequence)
    {
        int timeAxis = sequence.Shape.Length switch
        {
            1 => -1,
            2 => 0,
            3 => 1,
            _ => throw new ArgumentException(
                $"TimeGAN recurrent components expect rank-1, rank-2, or rank-3 tensors; got rank {sequence.Shape.Length}.",
                nameof(sequence))
        };

        if (timeAxis < 0 || sequence.Shape[timeAxis] <= 1)
        {
            return sequence;
        }

        int sequenceLength = sequence.Shape[timeAxis];
        var timesteps = new Tensor<T>[sequenceLength];
        for (int t = 0; t < sequenceLength; t++)
        {
            timesteps[t] = Engine.TensorNarrow(sequence, timeAxis, sequenceLength - 1 - t, 1);
        }

        return Engine.Concat(timesteps, timeAxis);
    }

    // Numerically stable log σ(x) = -softplus(-x). The naive
    // log(σ(x)) = log(1 / (1 + exp(-x))) underflows to -∞ for confident
    // negative scores (sigmoid saturates at 0). The softplus form keeps
    // the dynamic range intact because softplus(z) = log(1+exp(z)) is
    // implemented via the stable max(z,0) + log(1+exp(-|z|)) identity
    // inside Engine.Softplus.
    private Tensor<T> LogSigmoid(Tensor<T> x) =>
        Engine.TensorNegate(Engine.Softplus(Engine.TensorNegate(x)));

    #endregion

    #region NeuralNetworkBase Overrides

    private Tensor<T> GetGeneratorNoise(Tensor<T> input)
    {
        if (input is null)
            throw new ArgumentNullException(nameof(input));

        int inputWidth = input.Shape.Length == 0 ? 0 : input.Shape[^1];
        if (IsFitted && inputWidth != _materializedHiddenDimension)
        {
            throw new ArgumentException(
                $"A fitted TimeGAN generator requires latent input with exactly "
                + $"{_materializedHiddenDimension} values (the HiddenDimension used by the fitted topology), "
                + $"but received a final dimension of {inputWidth}.",
                nameof(input));
        }

        return input;
    }

    private Tensor<T> RestoreInputRank(Tensor<T> output, Tensor<T> input)
    {
        return input.Shape.Length switch
        {
            1 => Engine.Reshape(output, [output.Shape[^1]]),
            2 when output.Shape.Length == 3 && output.Shape[0] == 1 =>
                Engine.Reshape(output, [output.Shape[1], output.Shape[2]]),
            _ => output
        };
    }

    /// <inheritdoc />
    protected override Tensor<T> PredictCore(Tensor<T> input)
    {
        if (!IsFitted) return input;

        var noise = GetGeneratorNoise(input);
        var genOut = GeneratorForwardBatched(noise, isTraining: false);
        var supOut = SupervisorForwardBatched(genOut, isTraining: false);
        var recOut = RecoveryForwardBatched(supOut, isTraining: false);
        return RestoreInputRank(recOut, input);
    }

    /// <summary>
    /// Reports the three stages of the synthesis path: generator, supervisor and recovery.
    /// </summary>
    /// <remarks>
    /// <para>
    /// THE BASE STRATEGIES BOTH COME BACK EMPTY HERE, and not because the stacks are unobservable.
    /// <see cref="PredictCore"/> opens with <c>if (!IsFitted) return input;</c>, so on a freshly
    /// constructed generator no layer is invoked at all: the observer fallback records nothing, and
    /// the sequential fold has nothing to fold because the embedder, recovery and supervisor stacks
    /// live in their own lists rather than in <see cref="Layers"/>. The base then returned an empty
    /// dictionary, which it documents as a failure to answer rather than an answer of "no
    /// activations".
    /// </para>
    /// <para>
    /// InitializeLayers constructs and initialises every stack, so the pipeline is well defined
    /// before fitting -- structural introspection should not depend on fit state. This runs the same
    /// generator -> supervisor -> recovery chain PredictCore runs after fitting, so the reported
    /// activations are the model's real computation rather than a reconstruction of it.
    /// </para>
    /// </remarks>
    public override Dictionary<string, Tensor<T>> GetNamedLayerActivations(Tensor<T> input)
    {
        var activations = new Dictionary<string, Tensor<T>>();

        var noise = GetGeneratorNoise(input);
        var current = GeneratorForwardBatched(noise, isTraining: false);
        activations["Generator"] = RestoreInputRank(current, input);

        // ONLY STAGES THAT ACTUALLY EXIST. RebuildAllNetworks -- which Fit calls -- is what creates
        // the supervisor and recovery stacks; InitializeLayers alone populates just the generator's
        // Layers. SupervisorForward and RecoveryForward iterate their stack, so on an unfitted model
        // those loops have nothing to run and return their input UNCHANGED. Reporting them anyway
        // published the generator's output three times under three names: an identity value dressed
        // as a distinct stage, which passes a non-empty check while describing nothing.
        //
        // Reporting only the initialised stacks keeps every entry a real computation. The generator
        // always exists after InitializeLayers, so the result is never empty.
        // GATE ON THE OUTPUT HEAD, NOT THE HIDDEN LAYER LIST. SupervisorForward and RecoveryForward
        // apply _supervisorOutput / _recoveryOutput independently of their loops, so a stack with an
        // empty layer list but a constructed head still performs a real projection -- which is
        // exactly the shape NumLayers == 1 produces for the supervisor. Gating on Count > 0 would
        // have dropped a stage that does genuine work; the head is what RebuildAllNetworks creates
        // last, so its presence is the honest signal that the stage exists.
        if (_supervisorOutput is not null)
        {
            current = SupervisorForwardBatched(current, isTraining: false);
            activations["Supervisor"] = RestoreInputRank(current, input);
        }

        if (_recoveryOutput is not null)
        {
            current = RecoveryForwardBatched(current, isTraining: false);
            activations["Recovery"] = RestoreInputRank(current, input);
        }

        return activations;
    }

    /// <inheritdoc />
    public override Dictionary<string, T> GetFeatureImportance()
    {
        var importance = new Dictionary<string, T>();
        var share = NumOps.FromDouble(1.0 / Math.Max(_columns.Count, 1));
        for (int i = 0; i < _columns.Count; i++)
        {
            importance[_columns[i].Name] = share;
        }
        return importance;
    }

    /// <inheritdoc />
    public override ModelMetadata<T> GetModelMetadata()
    {
        return new ModelMetadata<T>
        {
            AdditionalInfo = new Dictionary<string, object>
            {
                ["GeneratorType"] = "TimeGAN",
                ["SequenceLength"] = _options.SequenceLength,
                ["HiddenDimension"] = _materializedHiddenDimension,
                ["NumLayers"] = _materializedNumLayers,
                ["DataWidth"] = _dataWidth,
                ["IsFitted"] = IsFitted
            }
        };
    }

    #endregion

    #region Data Preparation

    /// <summary>
    /// Records each column's minimum and range (max - min) and each categorical column's sorted distinct values.
    /// </summary>
    private void FitScaling(Matrix<T> data)
    {
        var x = Tensor<T>.FromMatrix(data);
        var min = Engine.TensorNegate(Engine.ReduceMax(Engine.TensorNegate(x), new[] { 0 }, keepDims: false));
        var max = Engine.ReduceMax(x, new[] { 0 }, keepDims: false);
        _columnMin = min.ToVector();
        _columnRange = Engine.TensorSubtract(max, min).ToVector();

        _categoryLevels = new List<Vector<T>>(data.Columns);
        for (int c = 0; c < data.Columns; c++)
        {
            bool categorical = c < _columns.Count && _columns[c].IsCategorical;
            double[] levels = categorical
                ? Tensor<T>.FromVector(data.GetColumn(c)).Cast<double>().ToArray()
                    .Where(v => !double.IsNaN(v)).Distinct().OrderBy(v => v).ToArray()
                : Array.Empty<double>();
            _categoryLevels.Add(levels.Length == 0
                ? new Vector<T>(0)
                : new Tensor<double>(levels, new[] { levels.Length }).Cast<T>().ToVector());
        }
    }

    /// <summary>The per-column [1, d] row of <paramref name="values"/> broadcast to <paramref name="shape"/>.</summary>
    private Tensor<T> BroadcastRow(Vector<T> values, int[] shape)
        => Engine.TensorBroadcastTo(Tensor<T>.FromVector(values).Reshape(new[] { 1, values.Length }), shape);

    /// <summary>(x - min) / (range + 1e-7), the TimeGAN reference MinMaxScaler.</summary>
    private Matrix<T> ScaleToUnit(Matrix<T> data)
    {
        var x = Tensor<T>.FromMatrix(data);
        int[] shape = { data.Rows, data.Columns };
        var range = BroadcastRow(_columnRange, shape);
        var denominator = Engine.TensorAdd(range, Engine.TensorFullLike(range, NumOps.FromDouble(1e-7)));
        return Engine.TensorDivide(Engine.TensorSubtract(x, BroadcastRow(_columnMin, shape)), denominator).ToMatrix();
    }

    /// <summary>
    /// Undoes <see cref="ScaleToUnit"/> (x = x_unit * range + min, as the reference renormalizes) and decodes each
    /// column to its schema: a categorical column to the nearest training category value, a Discrete column to an
    /// integer inside the training range (clipped, then rounded half to even, as SDV does for integer columns).
    /// </summary>
    private Tensor<T> DecodeFromUnit(Tensor<T> unit)
    {
        int rows = unit.Shape[0];
        int width = unit.Shape[1];
        if (rows == 0 || width == 0 || _columnMin.Length != width) return unit;

        int[] shape = { rows, width };
        var values = Engine.TensorAdd(
            Engine.TensorMultiply(unit, BroadcastRow(_columnRange, shape)), BroadcastRow(_columnMin, shape));

        var columns = new Tensor<T>[width];
        for (int c = 0; c < width; c++)
        {
            var column = Engine.TensorSlice(values, new[] { 0, c }, new[] { rows, 1 });
            var meta = c < _columns.Count ? _columns[c] : null;
            var levels = c < _categoryLevels.Count ? _categoryLevels[c] : new Vector<T>(0);
            if (meta is not null && meta.IsCategorical && levels.Length > 0)
            {
                columns[c] = NearestLevel(column, levels);
            }
            else if (meta is not null && meta.DataType == ColumnDataType.Discrete)
            {
                columns[c] = SyntheticTensorOps<T>.RoundAndClipDiscrete(
                    column, NumOps.FromDouble(meta.Min), NumOps.FromDouble(meta.Max));
            }
            else
            {
                columns[c] = column;
            }
        }

        return width == 1 ? columns[0] : Engine.TensorConcatenate(columns, 1);
    }

    /// <summary>Each value of a [rows, 1] column replaced by the nearest of <paramref name="levels"/> (first on ties).</summary>
    private Tensor<T> NearestLevel(Tensor<T> column, Vector<T> levels)
    {
        int rows = column.Shape[0];
        int k = levels.Length;
        int[] grid = { rows, k };
        var levelRow = Tensor<T>.FromVector(levels);
        var distance = Engine.TensorAbs(Engine.TensorSubtract(
            Engine.TensorBroadcastTo(column, grid), Engine.TensorBroadcastTo(levelRow.Reshape(new[] { 1, k }), grid)));
        var nearest = Engine.TensorArgMax(Engine.TensorNegate(distance), 1).Reshape(new[] { rows });
        return Engine.TensorIndexSelect(levelRow, nearest, 0).Reshape(new[] { rows, 1 });
    }

    private List<Matrix<T>> PrepareSequences(Matrix<T> data, int seqLen)
    {
        var sequences = new List<Matrix<T>>();

        if (data.Rows < seqLen)
        {
            sequences.Add(Tensor<T>.FromMatrix(data).ToMatrix());
            return sequences;
        }

        // Every window of seqLen consecutive rows.
        var rows = Tensor<T>.FromMatrix(data);
        int numSequences = data.Rows - seqLen + 1;
        for (int start = 0; start < numSequences; start++)
        {
            sequences.Add(Engine.TensorSlice(rows, [start, 0], [seqLen, data.Columns]).ToMatrix());
        }

        return sequences;
    }

    #endregion

}
