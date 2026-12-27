using AiDotNet.LearningRateSchedulers;
using AiDotNet.ActivationFunctions;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks.SyntheticData;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.NeuralNetworks.SyntheticData;

/// <summary>
/// TabSyn generator combining VAE pretraining with latent diffusion for state-of-the-art
/// synthetic tabular data generation.
/// </summary>
/// <remarks>
/// <para>
/// TabSyn trains in two phases:
/// 1. <b>VAE Phase</b>: Encoder-decoder learns latent representation of tabular data
/// 2. <b>Diffusion Phase</b>: Gaussian diffusion model learns the distribution of latent codes
///
/// Generation: z ~ DiffusionModel -> decoded = VAEDecoder(z) -> inverse transform
///
/// This implementation follows the standard neural network architecture pattern with:
/// - Proper inheritance from NeuralNetworkBase
/// - Layer-based architecture using ILayer components
/// - Engine-based tensor operations for CPU/GPU acceleration
/// - Full autodiff and JIT compilation support
/// </para>
/// <para>
/// <b>For Beginners:</b> TabSyn is a two-step generator:
///
/// <b>Step 1 - VAE Training (learning to compress):</b>
/// <code>
/// Data row -> [Encoder] -> latent code z -> [Decoder] -> reconstructed row
/// </code>
///
/// <b>Step 2 - Diffusion Training (learning the latent distribution):</b>
/// <code>
/// Real latent code z -> add noise -> [Denoiser MLP] -> predict noise -> learn to denoise
/// </code>
///
/// <b>Generation:</b>
/// <code>
/// Pure noise -> [Denoise 1000 times] -> clean latent z -> [VAE Decoder] -> synthetic row
/// </code>
///
/// If you provide custom layers in the architecture, those will be used directly
/// for the VAE encoder. If not, the network creates industry-standard
/// TabSyn encoder layers based on the original research paper specifications.
///
/// Example usage:
/// <code>
/// var architecture = new NeuralNetworkArchitecture&lt;double&gt;(
///     inputFeatures: 10,
///     outputSize: 10
/// );
/// var options = new TabSynOptions&lt;double&gt;
/// {
///     EncoderDimensions = new[] { 256, 256 },
///     DecoderDimensions = new[] { 256, 256 },
///     LatentDimension = 64,
///     DiffusionSteps = 1000,
///     VAEEpochs = 100,
///     DiffusionEpochs = 100
/// };
/// var generator = new TabSynGenerator&lt;double&gt;(architecture, options);
/// generator.Fit(data, columns, epochs: 100);
/// var synthetic = generator.Generate(1000);
/// </code>
/// </para>
/// <para>
/// Reference: "TabSyn: Bridging the Gap" (Zhang et al., NeurIPS 2023)
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelCategory(ModelCategory.SyntheticDataGenerator)]
[ModelTask(ModelTask.Generation)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("Mixed-Type Tabular Data Synthesis with Score-based Diffusion in Latent Space",
    "https://arxiv.org/abs/2310.09656",
    Year = 2023,
    Authors = "Hengrui Zhang, Jiani Zhang, Balasubramaniam Srinivasan, Zhengyuan Shen, Xiao Qin, Christos Faloutsos, Huzefa Rangwala, George Karypis")]
[PaperOptimizer(OptimizerKind.Adam,
                Source = "Zhang et al. 2024, Sec. 5: all methods are optimized with the Adam optimizer. "
                        + "The batch size of 32 the paper mentions is described as a limit imposed on "
                        + "the Adult dataset rather than a stated training batch, and no learning rate "
                        + "is given, so neither is declared.")]
public partial class TabSynGenerator<T> : NeuralSyntheticTabularGeneratorBase<T>, ISyntheticTabularGenerator<T>
{
    // Held across Train calls. The fused plan owns the optimizer state, so a step object built per call
    // re-traced and recompiled every call and restarted the optimizer at t = 1 (Adam ~ lr*sign(g)).
    private AiDotNet.Training.MultiSlotFusedStep<T>? _fusedMultiSlotStep;

    /// <inheritdoc/>
    protected override void Dispose(bool disposing)
    {
        if (disposing)
        {
            _fusedMultiSlotStep?.Dispose();
            _fusedMultiSlotStep = null;
        }
        base.Dispose(disposing);
    }

    private readonly TabSynOptions<T> _options;
    private IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> _optimizer;
    private ILossFunction<T> _lossFunction;

    // Synthetic tabular data infrastructure
    private TabularDataTransformer<T>? _transformer;
    private List<ColumnMetadata> _columns = new();
    private int _dataWidth;
    private Random _random;

    // VAE mean/logvar projection heads (auxiliary, not user-overridable)
    private FullyConnectedLayer<T>? _meanLayer;
    private FullyConnectedLayer<T>? _logVarLayer;

    // VAE decoder layers (auxiliary, not user-overridable)
    private readonly List<ILayer<T>> _decoderLayers = new();

    // Latent diffusion components (auxiliary, not user-overridable)
    private GaussianDiffusion<T>? _latentDiffusion;
    private readonly List<ILayer<T>> _diffMLPLayers = new();
    private FullyConnectedLayer<T>? _timestepProjection;

    /// <summary>
    /// The standard deviation of the codes the diffusion network learns: sigma_data = 0.5 in the reference code
    /// (amazon-science/tabsyn, tabsyn/model.py), from Karras et al. 2022, Table 1.
    /// </summary>
    private const double SigmaData = 0.5;

    // What the autoencoder's codes were shifted by and divided by before the diffusion network learned them. Null in a
    // file saved before that: its network answers with the noise itself, on codes as they are.
    private double[]? _latentMeans;
    private double _latentScale = 1.0;

    [Scratch]
    private Tensor<T>? _lastEncoderOutput;

    // Whether custom layers are being used (disables default encoder logic)
    private bool _usingCustomLayers;

    /// <summary>
    /// Gets the TabSyn-specific options.
    /// </summary>
    public new TabSynOptions<T> Options => _options;

    /// <inheritdoc />
    public IReadOnlyList<ColumnMetadata> Columns => _columns.AsReadOnly();

    /// <inheritdoc />
    public bool IsFitted { get => CanMakeRows; private set => CanMakeRows = value; }

    /// <summary>
    /// Initializes a new TabSyn generator with the specified architecture.
    /// </summary>
    /// <param name="architecture">The neural network architecture defining input/output dimensions and optional custom layers.</param>
    /// <param name="options">TabSyn-specific options for VAE and diffusion configuration.</param>
    /// <param name="optimizer">Gradient-based optimizer (defaults to Adam).</param>
    /// <param name="lossFunction">Loss function (defaults based on task type).</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This constructor creates a TabSyn network based on the architecture you provide.
    ///
    /// If you provide custom layers in the architecture, those will be used directly
    /// for the VAE encoder network. If not, the network will create industry-standard
    /// TabSyn encoder layers based on the original research paper specifications.
    ///
    /// Example usage:
    /// <code>
    /// var architecture = new NeuralNetworkArchitecture&lt;double&gt;(
    ///     inputFeatures: 10,
    ///     outputSize: 10
    /// );
    /// var options = new TabSynOptions&lt;double&gt; { LatentDimension = 64 };
    /// var generator = new TabSynGenerator&lt;double&gt;(architecture, options);
    /// </code>
    /// </para>
    /// </remarks>
    /// <summary>
    /// Initializes a new instance with default architecture settings.
    /// </summary>
    public TabSynGenerator()
        : this(new NeuralNetworkArchitecture<T>(
            inputType: Enums.InputType.OneDimensional,
            taskType: Enums.NeuralNetworkTaskType.Regression,
            inputSize: 10,
            outputSize: 10))
    {
    }

    public TabSynGenerator(NeuralNetworkArchitecture<T> architecture,
        TabSynOptions<T>? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null)
        : base(architecture, lossFunction ?? NeuralNetworkHelper<T>.GetDefaultLossFunction(architecture.TaskType), (options ??= new TabSynOptions<T>()).MaxGradNorm)
    {
        _options = options;
        base.Options = _options;
        _lossFunction = lossFunction ?? NeuralNetworkHelper<T>.GetDefaultLossFunction(architecture.TaskType);
        _optimizer = optimizer
    ?? PaperOptimizerFactory.CreateFor<T, Tensor<T>, Tensor<T>>(this)
    ?? new AdamOptimizer<T, Tensor<T>, Tensor<T>>(this);
        _random = _options.Seed.HasValue
            ? RandomHelper.CreateSeededRandom(_options.Seed.Value)
            : RandomHelper.CreateSecureRandom();

        InitializeLayers();
    }

    /// <inheritdoc />
    protected override void RegisterState(AiDotNet.Models.ModelStateRegistry<T> state)
    {
        base.RegisterState(state);
        // A file without them must not inherit those of an earlier fit of this instance.
        state.ResetWhenAbsent("TabSynGenerator._latentMeans", () => _latentMeans = null);
        state.ResetWhenAbsent("TabSynGenerator._latentScale", () => _latentScale = 1.0);
    }

    #region Layer Initialization (GANDALF Pattern)

    /// <summary>
    /// Initializes the layers of the TabSyn network based on the provided architecture.
    /// </summary>
    /// <remarks>
    /// <para>
    /// This method either uses custom layers provided in the architecture or creates
    /// default TabSyn encoder layers following the original paper specifications.
    /// </para>
    /// <para>
    /// <b>For Beginners:</b> This method sets up the VAE encoder network structure:
    /// - If you provided custom layers, those are used for the encoder
    /// - Otherwise, it creates the standard TabSyn encoder architecture
    ///
    /// The decoder and diffusion MLP are always created internally and are not user-overridable.
    /// </para>
    /// </remarks>
    protected override void InitializeLayers()
    {
        if (Architecture.Layers != null && Architecture.Layers.Count > 0)
        {
            // Use the layers provided by the user for the encoder
            Layers.AddRange(Architecture.Layers);
            ValidateCustomLayers(Layers);
            _usingCustomLayers = true;
        }
        else
        {
            // Create default encoder layers
            int inputDim = Architecture.CalculatedInputSize;
            int latentDim = _options.LatentDimension;
            Layers.AddRange(LayerHelper<T>.CreateDefaultTabSynEncoderLayers(
                inputDim, latentDim, _options.EncoderDimensions));
            _usingCustomLayers = false;
        }
    }

    /// <summary>
    /// Rebuilds encoder, decoder, and diffusion layers with actual data dimensions
    /// discovered during Fit(). Only rebuilds encoder when not using custom layers.
    /// </summary>
    /// <param name="dataWidth">Actual transformed data width (encoder input and decoder output).</param>
    private void RebuildLayersWithActualDimensions(int dataWidth)
    {
        int latentDim = _options.LatentDimension;

        if (!_usingCustomLayers)
        {
            // Rebuild encoder with actual data dimensions
            Layers.Clear();
            Layers.AddRange(LayerHelper<T>.CreateDefaultTabSynEncoderLayers(
                dataWidth, latentDim, _options.EncoderDimensions));
        }

        BuildAuxiliaryNetworks(dataWidth);
    }

    /// <summary>
    /// Builds the auxiliary sub-networks (mean/logvar heads, decoder, diffusion MLP, timestep
    /// projection) that live outside the base <c>Layers</c> collection. Kept separate from the
    /// encoder rebuild so deserialization can recreate these structures without clobbering the
    /// encoder layers already restored by the base class.
    /// </summary>
    private void BuildAuxiliaryNetworks(int dataWidth)
    {
        int latentDim = _options.LatentDimension;

        // Build mean and logvar projection heads from the last encoder hidden dim
        int lastEncHidden = _options.EncoderDimensions.Length > 0
            ? _options.EncoderDimensions[^1]
            : dataWidth;
        var identity = new IdentityActivation<T>() as IActivationFunction<T>;

        // If using custom layers, the last layer output is 2*latentDim (from LayerHelper),
        // but for custom layers we create separate mean/logvar heads from the last hidden dim.
        if (_usingCustomLayers)
        {
            // For custom layers, mean/logvar heads take from last custom layer output
            // We assume the user has set up their layers to output the desired hidden size
            // From the last encoder hidden width to the latent width. lastEncHidden was
            // already computed above and was previously discarded, which left both heads lazy.
            _meanLayer = new FullyConnectedLayer<T>(lastEncHidden, latentDim, identity);
            _logVarLayer = new FullyConnectedLayer<T>(lastEncHidden, latentDim, identity);
        }
        else
        {
            // Default encoder outputs 2*latentDim, so we split in the forward pass.
            // Mean/logvar are simply the first/second half of the encoder output.
            // No separate projection layers needed - they're built into the default encoder.
            _meanLayer = null;
            _logVarLayer = null;
        }

        // Always rebuild decoder with actual dimensions
        _decoderLayers.Clear();
        _decoderLayers.AddRange(LayerHelper<T>.CreateDefaultTabSynDecoderLayers(
            latentDim, dataWidth, _options.DecoderDimensions));

        // Always rebuild diffusion MLP with actual dimensions
        _diffMLPLayers.Clear();
        int teDim = _options.TimestepEmbeddingDimension;
        int diffInputDim = latentDim + teDim;
        _diffMLPLayers.AddRange(LayerHelper<T>.CreateDefaultTabSynDiffusionLayers(
            diffInputDim, latentDim, _options.DiffusionMLPDimensions));

        // Timestep projection: teDim -> teDim, and BOTH widths are declared.
        // CreateTimestepEmbedding builds a sinusoidal vector of exactly TimestepEmbeddingDimension
        // and projects it back to the same width, so the input width is known here. Constructing
        // through the (outputSize, activation) overload left it at -1 for lazy inference, and a
        // lazily-bound layer keeps the width of whichever tensor reaches it FIRST -- here a
        // latentDim-wide (16) shape-inference probe, after which the real teDim-wide (64) embedding
        // no longer fits: "Matrix dimensions incompatible: [1,64] x [16,64]".
        var silu = new SiLUActivation<T>() as IActivationFunction<T>;
        _timestepProjection = new FullyConnectedLayer<T>(teDim, teDim, silu);
    }

    #endregion

    #region Neural Network Methods (GANDALF Pattern)

    /// <summary>
    /// Runs the VAE encoder forward pass on input data.
    /// </summary>
    /// <param name="input">The input tensor (transformed data row).</param>
    /// <returns>The encoder output (containing mean and log-variance information).</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This encodes a data row into a latent representation.
    /// The encoder compresses the input into a small summary vector.
    /// </para>
    /// </remarks>
    protected override Tensor<T> PredictCore(Tensor<T> input)
    {

        // If using custom layers, do simple sequential forward
        if (_usingCustomLayers)
        {
            Tensor<T> current = input;
            foreach (var layer in Layers)
            {
                current = layer.Forward(current);
            }
            return current;
        }

        // Default encoder forward (all layers are sequential from LayerHelper)
        return EncoderForwardDefault(input);
    }

    /// <summary>
    /// Runs one optimizer step over the parameters of the given <paramref name="layers"/>
    /// using gradients from <paramref name="tape"/> for the precomputed scalar
    /// <paramref name="loss"/>. Lets the two training phases (VAE, latent diffusion)
    /// each update only their own sub-network from a tape-tracked loss.
    /// </summary>
    private void EagerStepOver(Func<Tensor<T>> objective, IEnumerable<ILayer<T>> layers)
    {
        var layerList = layers.Where(l => l is not null).ToList();
        if (Training.TapeTrainingStep<T>.CollectParameters(layerList).Count == 0) return;
        LastLoss = Training.TapeTrainingStepper<T>.EagerObjectiveStep(
            () => Training.TapeTrainingStep<T>.CollectParameters(layerList), objective, _optimizer);
    }

    // UpdateParameters re-sliced the flat vector across Layers by hand -- the base walks
    // exactly the same enumeration, so this said nothing the base does not already say.
    #endregion

    #region ISyntheticTabularGenerator<T> Implementation

    /// <summary>
    /// Fits the TabSyn generator to the provided real tabular data.
    /// </summary>
    /// <param name="data">The real data matrix where each row is a sample and each column is a feature.</param>
    /// <param name="columns">Metadata describing each column (type, categories, etc.).</param>
    /// <param name="epochs">Number of training epochs (used for VAE epochs; diffusion uses DiffusionEpochs from options). When null, the model's published VAEEpochs from its options is used.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This is the "learning" step. The generator studies your real data:
    /// 1. Fits the VGM transformer for data normalization
    /// 2. Trains the VAE to learn a compressed latent representation
    /// 3. Encodes all data to latent space
    /// 4. Trains the latent diffusion model on the encoded data
    /// After fitting, call Generate() to create new synthetic rows.
    /// </para>
    /// </remarks>
    public void Fit(Matrix<T> data, IReadOnlyList<ColumnMetadata> columns, int? epochs = null)
    {
        int epochCount = epochs ?? _options.VAEEpochs;
        ValidateFitInputs(data, columns, epochCount);
        RequireRowMakerEpochs(_options.DiffusionEpochs, $"Set {nameof(_options.DiffusionEpochs)} to 1 or more.");

        _columns = PrepareColumns(data, columns);

        // Step 1: Fit transformer
        _transformer = new TabularDataTransformer<T>(_options.VGMModes, _random);
        _transformer.Fit(data, _columns);
        _dataWidth = _transformer.TransformedWidth;

        var transformedData = _transformer.Transform(data);

        // Step 2: Rebuild layers with actual data dimensions
        BuildFromConstructionSequence(() => RebuildLayersWithActualDimensions(_dataWidth));

        // Step 3: Train VAE
        int vaeBatchSize = Math.Min(_options.BatchSize, data.Rows);
        T vaeLr = NumOps.FromDouble(_options.VAELearningRate / vaeBatchSize);

        // epochCount already resolves to VAEEpochs when the caller passes nothing, so the old
        // sentinel (VAEEpochs > 0 ? VAEEpochs : epochs) is now redundant -- and it was the
        // defect: VAEEpochs defaults to 100, so the condition was always true and the
        // caller's epochs argument never reached the VAE phase at all.
        int vaeEpochs = epochCount;
        SetTrainingMode(true);
        try
        {
            for (int epoch = 0; epoch < vaeEpochs; epoch++)
            {
                if (!BeginFitEpoch(epoch, vaeEpochs + _options.DiffusionEpochs)) break;
                var mixed = MixRows(transformedData, _random);
                for (int startRow = 0; startRow < data.Rows; startRow += vaeBatchSize)
                {
                    int endRow = Math.Min(startRow + vaeBatchSize, data.Rows);
                    TrainVAEBatch(mixed, startRow, endRow, vaeLr);
                }
                EndFitEpoch(trainsRowMaker: false);
            }
        }
        finally { SetTrainingMode(false); }

        // Step 4: Encode all data to latent space
        var latentCodes = StandardizeLatents(EncodeAllData(transformedData));

        // Step 5: Build and train latent diffusion model
        _latentDiffusion = new GaussianDiffusion<T>(
            _options.DiffusionSteps, _options.BetaStart, _options.BetaEnd, "linear", _random);

        int diffBatchSize = Math.Min(_options.BatchSize, data.Rows);
        T diffLr = NumOps.FromDouble(_options.DiffusionLearningRate / diffBatchSize);

        SetTrainingMode(true);
        try
        {
            for (int epoch = 0; epoch < _options.DiffusionEpochs; epoch++)
            {
                if (!BeginFitEpoch(vaeEpochs + epoch, vaeEpochs + _options.DiffusionEpochs)) break;
                var mixed = MixRows(latentCodes, _random);
                for (int startRow = 0; startRow < data.Rows; startRow += diffBatchSize)
                {
                    int endRow = Math.Min(startRow + diffBatchSize, data.Rows);
                    TrainDiffusionBatch(mixed, startRow, endRow, diffLr);
                }
                EndFitEpoch();
            }
        }
        finally { SetTrainingMode(false); }

        IsFitted = true;
    }

    /// <inheritdoc />
    public async Task FitAsync(Matrix<T> data, IReadOnlyList<ColumnMetadata> columns, int? epochs = null, CancellationToken ct = default)
    {
        int epochCount = epochs ?? _options.VAEEpochs;
        ValidateFitInputs(data, columns, epochCount);
        RequireRowMakerEpochs(_options.DiffusionEpochs, $"Set {nameof(_options.DiffusionEpochs)} to 1 or more.");

        _columns = PrepareColumns(data, columns);

        await Task.Run(() =>
        {
            ct.ThrowIfCancellationRequested();

            _transformer = new TabularDataTransformer<T>(_options.VGMModes, _random);
            _transformer.Fit(data, _columns);
            _dataWidth = _transformer.TransformedWidth;

            var transformedData = _transformer.Transform(data);

            BuildFromConstructionSequence(() => RebuildLayersWithActualDimensions(_dataWidth));

            int vaeBatchSize = Math.Min(_options.BatchSize, data.Rows);
            T vaeLr = NumOps.FromDouble(_options.VAELearningRate / vaeBatchSize);

            // epochCount already resolves to VAEEpochs when the caller passes nothing, so the old
            // sentinel (VAEEpochs > 0 ? VAEEpochs : epochs) is now redundant -- and it was the
            // defect: VAEEpochs defaults to 100, so the condition was always true and the
            // caller's epochs argument never reached the VAE phase at all.
            int vaeEpochs = epochCount;
            SetTrainingMode(true);
            try
            {
                for (int epoch = 0; epoch < vaeEpochs; epoch++)
                {
                    if (!BeginFitEpoch(epoch, vaeEpochs + _options.DiffusionEpochs)) break;
                    ct.ThrowIfCancellationRequested();
                    var mixed = MixRows(transformedData, _random);
                    for (int startRow = 0; startRow < data.Rows; startRow += vaeBatchSize)
                    {
                        int endRow = Math.Min(startRow + vaeBatchSize, data.Rows);
                        TrainVAEBatch(mixed, startRow, endRow, vaeLr);
                    }
                    EndFitEpoch(trainsRowMaker: false);
                }
            }
            finally { SetTrainingMode(false); }

            var latentCodes = StandardizeLatents(EncodeAllData(transformedData));

            _latentDiffusion = new GaussianDiffusion<T>(
                _options.DiffusionSteps, _options.BetaStart, _options.BetaEnd, "linear", _random);

            int diffBatchSize = Math.Min(_options.BatchSize, data.Rows);
            T diffLr = NumOps.FromDouble(_options.DiffusionLearningRate / diffBatchSize);

            SetTrainingMode(true);
            try
            {
                for (int epoch = 0; epoch < _options.DiffusionEpochs; epoch++)
                {
                    if (!BeginFitEpoch(vaeEpochs + epoch, vaeEpochs + _options.DiffusionEpochs)) break;
                    ct.ThrowIfCancellationRequested();
                    var mixed = MixRows(latentCodes, _random);
                    for (int startRow = 0; startRow < data.Rows; startRow += diffBatchSize)
                    {
                        int endRow = Math.Min(startRow + diffBatchSize, data.Rows);
                        TrainDiffusionBatch(mixed, startRow, endRow, diffLr);
                    }
                    EndFitEpoch();
                }
            }
            finally { SetTrainingMode(false); }
        }, ct).ConfigureAwait(false);

        IsFitted = true;
    }

    /// <summary>
    /// Generates new synthetic tabular data rows.
    /// </summary>
    /// <param name="numSamples">The number of synthetic rows to generate.</param>
    /// <param name="conditionColumn">Optional conditioning column indices.</param>
    /// <param name="conditionValue">Optional conditioning values.</param>
    /// <returns>A matrix of synthetic data with the same column structure as the training data.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> After fitting, this creates new fake-but-realistic rows by:
    /// 1. Sampling noise in latent space
    /// 2. Running reverse diffusion to produce clean latent codes
    /// 3. Decoding latent codes to transformed data space via VAE decoder
    /// 4. Applying inverse VGM transform to restore original distributions
    /// </para>
    /// </remarks>
    public Matrix<T> Generate(int numSamples, Vector<T>? conditionColumn = null, Vector<T>? conditionValue = null)
    {
        if (!IsFitted || _transformer is null || _latentDiffusion is null)
        {
            throw new InvalidOperationException(
                "The generator must be fitted before generating data. Call Fit() first.");
        }

        if (numSamples <= 0)
        {
            throw new ArgumentOutOfRangeException(nameof(numSamples), "Number of samples must be positive.");
        }

        int latentDim = _options.LatentDimension;
        var transformedRows = new Matrix<T>(numSamples, _dataWidth);

        for (int i = 0; i < numSamples; i++)
        {
            // Start with noise in latent space
            var z = CreateStandardNormalVector(latentDim);

            // Reverse diffusion in latent space
            for (int t = _options.DiffusionSteps - 1; t >= 0; t--)
            {
                var timeEmbed = CreateTimestepEmbedding(t);
                var predictedNoise = _latentMeans is null
                    ? DiffusionMLPForward(z, timeEmbed)
                    : NoiseFromAnswer(z, DiffusionMLPForward(NetworkInput(z, t), timeEmbed), t);
                z = _latentDiffusion.DenoisingStep(z, predictedNoise, t);
            }

            if (_latentMeans is { } means) z = Combine(z, _latentScale, ToVector(means), 1);

            // Decode latent code to data space
            var decoded = DecoderForward(VectorToTensor(z));
            var activated = ApplyOutputActivations(decoded);

            for (int j = 0; j < _dataWidth && j < activated.Length; j++)
            {
                transformedRows[i, j] = activated[j];
            }
        }

        return _transformer.InverseTransform(transformedRows);
    }

    #endregion

    #region VAE Forward Passes

    /// <summary>
    /// Runs the default encoder forward pass (sequential through all LayerHelper-created layers).
    /// The last layer outputs 2*latentDim which is split into mean and log-variance.
    /// </summary>
    private Tensor<T> EncoderForwardDefault(Tensor<T> input)
    {
        var current = input;
        foreach (var layer in Layers)
        {
            current = layer.Forward(current);
        }
        _lastEncoderOutput = current;
        return current;
    }

    /// <summary>
    /// Extracts mean and log-variance from the encoder output.
    /// </summary>
    /// <param name="encoderOutput">The encoder output tensor.</param>
    /// <returns>A tuple of (mean, logVar) tensors, each of size latentDim.</returns>
    private (Tensor<T> Mean, Tensor<T> LogVar) SplitEncoderOutput(Tensor<T> encoderOutput)
    {
        int latentDim = _options.LatentDimension;

        if (_usingCustomLayers && _meanLayer is not null && _logVarLayer is not null)
        {
            // Custom layers: pass encoder output through separate mean/logvar heads
            var mean = _meanLayer.Forward(encoderOutput);
            var logVar = _logVarLayer.Forward(encoderOutput);
            return (mean, logVar);
        }

        // Default encoder: last layer outputs [mean | logVar] concatenated. Use
        // tape-connected Engine slices so the VAE backward flows into the encoder.
        var flat = encoderOutput.Rank == 1
            ? encoderOutput
            : Engine.Reshape(encoderOutput, new[] { encoderOutput.Length });
        var meanTensor = Engine.TensorSlice(flat, new[] { 0 }, new[] { latentDim });
        var logVarTensor = Engine.TensorSlice(flat, new[] { latentDim }, new[] { latentDim });
        return (meanTensor, logVarTensor);
    }

    /// <summary>
    /// VAE reparameterization trick: z = mean + std * epsilon, where epsilon ~ N(0,1).
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> The reparameterization trick lets us backpropagate through
    /// the random sampling step. Instead of sampling z directly from the distribution,
    /// we sample noise epsilon and compute z = mean + std * epsilon. This way the
    /// randomness is in epsilon (which has no learned parameters) and gradients can
    /// flow through mean and std.
    /// </para>
    /// </remarks>
    private Tensor<T> Reparameterize(Tensor<T> mean, Tensor<T> logVar)
    {
        // z = mean + exp(0.5*logVar) ⊙ eps, computed with tape-connected Engine ops
        // (eps is a sampled constant leaf) so gradients flow into mean and logVar.
        // A per-step draw: the fused compiled plan redraws epsilon on every replay instead of reusing the traced one.
        var eps = AiDotNet.Training.CompiledStepRandom<T>.Draw(mean._shape, FillStandardNormal);
        var std = Engine.TensorExp(Engine.TensorMultiplyScalar(logVar, NumOps.FromDouble(0.5)));
        return Engine.TensorAdd(mean, Engine.TensorMultiply(std, eps));
    }

    private void FillStandardNormal(Tensor<T> eps)
        => SeededNoiseTensors.FillStandardNormal(eps, _random);

    /// <summary>
    /// Runs the VAE decoder forward pass to reconstruct data from latent code.
    /// </summary>
    private Tensor<T> DecoderForward(Tensor<T> z)
    {
        var current = z;
        foreach (var layer in _decoderLayers)
        {
            current = layer.Forward(current);
        }
        return current;
    }

    #endregion

    #region Diffusion Forward

    /// <summary>
    /// Creates a sinusoidal timestep embedding for the diffusion model.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> The diffusion model needs to know "how much noise was added"
    /// at each step. This creates a vector that encodes the timestep as a combination
    /// of sine and cosine waves at different frequencies, similar to positional encoding
    /// in transformers.
    /// </para>
    /// </remarks>
    private Vector<T> CreateTimestepEmbedding(int timestep)
    {
        int dim = _options.TimestepEmbeddingDimension;
        var embedding = SyntheticTensorOps<T>.SinusoidalTimestepEmbedding(timestep, dim);

        if (_timestepProjection is not null)
        {
            var embedTensor = VectorToTensor(embedding);
            var projected = _timestepProjection.Forward(embedTensor);
            return TensorToVector(projected, dim);
        }
        return embedding;
    }

    /// <summary>
    /// Runs the diffusion denoiser MLP forward pass.
    /// Takes concatenated [noised_latent, timestep_embedding].
    /// </summary>
    private Vector<T> DiffusionMLPForward(Vector<T> latent, Vector<T> timeEmbed)
    {
        int totalLen = latent.Length + timeEmbed.Length;
        var input = new Vector<T>(totalLen);
        for (int i = 0; i < latent.Length; i++) input[i] = latent[i];
        for (int i = 0; i < timeEmbed.Length; i++) input[latent.Length + i] = timeEmbed[i];

        var current = VectorToTensor(input);
        foreach (var layer in _diffMLPLayers)
        {
            current = layer.Forward(current);
        }

        return TensorToVector(current, _options.LatentDimension);
    }

    #endregion

    #region VAE Training

    /// <summary>
    /// Trains the VAE on a batch of rows: forward encode, reparameterize, decode, backward.
    /// </summary>
    private void TrainVAEBatch(Matrix<T> transformedData, int startRow, int endRow, T scaledLr)
    {
        // Build the VAE sub-network's layer list once — same set used per row.
        var vaeLayers = new List<ILayer<T>>(Layers);
        if (_meanLayer is not null) vaeLayers.Add(_meanLayer);
        if (_logVarLayer is not null) vaeLayers.Add(_logVarLayer);
        vaeLayers.AddRange(_decoderLayers);

        // GPU-RESIDENT fast path — the ELBO closure is identical per row, so
        // the fused plan compiles on the first row and replays across the batch
        // with refreshed input per iteration.
        var trainableVaeLayers = vaeLayers.OfType<ITrainableLayer<T>>().ToList();
        if (trainableVaeLayers.Count > 0 && AiDotNet.Training.FusedTrainingStep<T>.IsAvailable)
        {
            // Closure-captured (mean, logVar) from Fwd's single encoder pass —
            // reused by Loss so the encoder doesn't run twice per row. Since input
            // and target are the same tensor for VAE ELBO training, the encoder
            // output is genuinely the same value in both closures. Fwd/Loss ordering
            // is guaranteed by the fused-step contract.
            Tensor<T>? capturedMean = null;
            Tensor<T>? capturedLogVar = null;
            Tensor<T> Fwd(Tensor<T> inp)
            {
                var enc = EncoderForwardOnTape(inp);
                var (m, lv) = SplitEncoderOutput(enc);
                capturedMean = m;
                capturedLogVar = lv;
                var zz = Reparameterize(m, lv);
                return DecoderForward(zz);
            }
            Tensor<T> Loss(Tensor<T> rawOutput, Tensor<T> target)
            {
                var m = capturedMean;
                var lv = capturedLogVar;
                if (m is null || lv is null)
                    throw new InvalidOperationException(
                        "TabSyn VAE fused step: encoder outputs were not captured by Fwd. " +
                        "This indicates the fused-step framework called the loss closure before " +
                        "the forward closure, violating its documented Fwd-then-Loss ordering.");
                return ComputeElboLossTape(rawOutput, target, m, lv);
            }
            // On a mid-batch fused failure after fusedEngaged, drop out of the
            // fused loop and let the eager path below reprocess the remaining
            // rows — no row is silently skipped.
            bool fusedEngaged = false;
            int nextEagerRow = startRow;
            for (int row = startRow; row < endRow; row++)
            {
                var inputTensor = VectorToTensor(GetRow(transformedData, row));
                bool ran = AiDotNet.Training.FusedTrainingStep<T>.TryStep(
                    trainableVaeLayers, inputTensor, inputTensor,
                    forward: Fwd, computeLoss: Loss,
                    optimizer: _optimizer,
                    out T _, owner: this);
                if (!ran)
                {
                    if (!fusedEngaged) break;
                    // Fused engaged then failed mid-batch. Resume this row and the
                    // remainder on the eager path so no gradient is lost.
                    nextEagerRow = row;
                    break;
                }
                fusedEngaged = true;
                nextEagerRow = row + 1;
            }
            if (fusedEngaged && nextEagerRow >= endRow) return;
            // Adjust the eager loop's start so it picks up where fused stopped.
            startRow = nextEagerRow;
        }

        for (int row = startRow; row < endRow; row++)
        {
            var inputTensor = VectorToTensor(GetRow(transformedData, row));
            EagerStepOver(() =>
            {
                var (mean, logVar) = SplitEncoderOutput(EncoderForwardOnTape(inputTensor));
                var rawOutput = DecoderForward(Reparameterize(mean, logVar));
                return ComputeElboLossTape(rawOutput, inputTensor, mean, logVar);
            }, vaeLayers);
        }
    }

    /// <summary>Tape-connected encoder forward (Layers chain) for the VAE training step.</summary>
    private Tensor<T> EncoderForwardOnTape(Tensor<T> input)
    {
        var current = input;
        foreach (var layer in Layers) current = layer.Forward(current);
        return current;
    }

    /// <summary>
    /// Tape-connected negative ELBO: per-column reconstruction (tanh+MSE for the
    /// continuous value, softmax+cross-entropy for mode indicators and categorical
    /// one-hots — the CTGAN/TVAE transform loss) plus the Gaussian KL to N(0,I).
    /// </summary>
    private Tensor<T> ComputeElboLossTape(Tensor<T> rawOutput, Tensor<T> target, Tensor<T> mean, Tensor<T> logVar)
    {
        var raw = rawOutput.Rank == 1 ? rawOutput : Engine.Reshape(rawOutput, new[] { rawOutput.Length });
        var tgt = target.Rank == 1 ? target : Engine.Reshape(target, new[] { target.Length });

        Tensor<T>? recon = null;
        int idx = 0;
        if (_transformer is not null)
        {
            for (int col = 0; col < _columns.Count && idx < raw.Length; col++)
            {
                var transform = _transformer.GetTransformInfo(col);
                if (transform.IsContinuous)
                {
                    var rawScalar = Engine.TensorSlice(raw, new[] { idx }, new[] { 1 });
                    var tgtScalar = Engine.TensorSlice(tgt, new[] { idx }, new[] { 1 });
                    var diff = Engine.TensorSubtract(Engine.TensorTanh(rawScalar), tgtScalar);
                    recon = AddLoss(recon, ReduceToScalar(Engine.TensorSquare(diff)));
                    idx++;
                    int numModes = transform.Width - 1;
                    if (numModes > 0) { recon = AddLoss(recon, SoftmaxCrossEntropy(raw, tgt, idx, numModes)); idx += numModes; }
                }
                else
                {
                    recon = AddLoss(recon, SoftmaxCrossEntropy(raw, tgt, idx, transform.Width));
                    idx += transform.Width;
                }
            }
        }
        recon ??= ReduceToScalar(Engine.TensorSquare(Engine.TensorSubtract(raw, tgt)));

        // KL(N(mean, exp(logVar)) || N(0, I)) = -0.5 * Σ(1 + logVar - mean² - exp(logVar)).
        var klTerm = Engine.TensorSubtract(
            Engine.TensorSubtract(Engine.TensorAddScalar(logVar, NumOps.One), Engine.TensorSquare(mean)),
            Engine.TensorExp(logVar));
        var kl = Engine.TensorMultiplyScalar(ReduceToScalar(klTerm), NumOps.FromDouble(-0.5));
        return Engine.TensorAdd(recon, kl);
    }

    private Tensor<T> SoftmaxCrossEntropy(Tensor<T> raw, Tensor<T> tgt, int start, int count)
    {
        if (count <= 0) return ReduceToScalar(Engine.TensorSlice(raw, new[] { start }, new[] { 0 }));
        var rawSlice = Engine.TensorSlice(raw, new[] { start }, new[] { count });
        var tgtSlice = Engine.TensorSlice(tgt, new[] { start }, new[] { count });
        var logProbs = Engine.TensorLogSoftmax(rawSlice, axis: 0);
        return Engine.TensorNegate(ReduceToScalar(Engine.TensorMultiply(tgtSlice, logProbs)));
    }

    private Tensor<T> ReduceToScalar(Tensor<T> t)
        => Engine.ReduceSum(t, Enumerable.Range(0, t.Shape.Length).ToArray(), keepDims: false);

    private Tensor<T> AddLoss(Tensor<T>? acc, Tensor<T> term)
        => acc is null ? term : Engine.TensorAdd(acc, term);

    /// <summary>
    /// Encodes all training data rows to their mean latent representations.
    /// </summary>
    private Matrix<T> EncodeAllData(Matrix<T> transformedData)
    {
        int latentDim = _options.LatentDimension;
        var latentCodes = new Matrix<T>(transformedData.Rows, latentDim);

        for (int i = 0; i < transformedData.Rows; i++)
        {
            var inputVec = GetRow(transformedData, i);
            var inputTensor = VectorToTensor(inputVec);

            var encoderOutput = Predict(inputTensor);
            var (mean, _) = SplitEncoderOutput(encoderOutput);

            for (int j = 0; j < latentDim && j < mean.Length; j++)
            {
                latentCodes[i, j] = mean[j];
            }
        }

        return latentCodes;
    }

    #endregion

    #region Diffusion Scaling

    /// <summary>
    /// Shifts the codes to mean zero and divides them by one number, so that their standard deviation is
    /// <see cref="SigmaData"/>.
    /// </summary>
    /// <remarks>
    /// The reference code trains on (z - mean) / 2 and undoes it after sampling (amazon-science/tabsyn, tabsyn/main.py and
    /// tabsyn/sample.py), which gives 0.5 for codes with a standard deviation of 1. Here that deviation is measured, because
    /// it is far below 1 after a short training.
    /// </remarks>
    private Matrix<T> StandardizeLatents(Matrix<T> codes)
    {
        var sum = new Vector<T>(codes.Columns);
        for (int i = 0; i < codes.Rows; i++) sum = Combine(sum, 1, GetRow(codes, i), 1);
        var means = Combine(sum, 1.0 / codes.Rows, sum, 0);

        double squares = 0;
        for (int i = 0; i < codes.Rows; i++) squares += SumOfSquares(Combine(GetRow(codes, i), 1, means, -1));
        double deviation = Math.Sqrt(squares / ((double)codes.Rows * codes.Columns));
        // Codes that are all alike have nothing to scale.
        _latentScale = deviation > 1e-12 ? deviation / SigmaData : 1.0;
        _latentMeans = means.ToArray().Select(value => NumOps.ToDouble(value)).ToArray();

        var scaled = new Matrix<T>(codes.Rows, codes.Columns);
        for (int i = 0; i < codes.Rows; i++) scaled.SetRow(i, Combine(GetRow(codes, i), 1 / _latentScale, means, -1 / _latentScale));
        return scaled;
    }

    // The preconditioning of Karras et al. 2022 (arXiv:2206.00364, Table 1 and Eq. 7), which the reference code uses
    // (tabsyn/model.py, Precond): D(x, s) = c_skip x + c_out F(c_in x). At step t the code y and the noise e give
    // z = a y + b e, so x = z / a and s = b / a. With v = a^2 sigma_data^2 + b^2 this becomes
    //   the input of F:       c_in x = z / sqrt(v)
    //   the target of F:      (y - c_skip x) / c_out = (b y - a sigma_data^2 e) / (sigma_data sqrt(v))
    //   the noise from F:     e = (z b - a sigma_data sqrt(v) F) / v
    // The loss weight of the paper, 1 / c_out^2, makes the loss on F a plain squared error. F has unit variance at every
    // step, and an F that has learned nothing still leads to codes near the data. Predicting the noise itself did not: over
    // 1000 steps the codes of a barely trained network grew about a thousandfold, and the decoder's tanh gave one value.
    private double Variance(int t)
    {
        var (data, noise) = Levels(t);
        return data * data * SigmaData * SigmaData + noise * noise;
    }

    private (double Data, double Noise) Levels(int t)
        => (_latentDiffusion ?? throw new InvalidOperationException("The latent diffusion has not been built. Call Fit() first.")).Levels(t);

    private Vector<T> NetworkInput(Vector<T> noisy, int t) => Combine(noisy, 1 / Math.Sqrt(Variance(t)), noisy, 0);

    private Vector<T> NetworkTarget(Vector<T> clean, Vector<T> noise, int t)
    {
        var (dataLevel, noiseLevel) = Levels(t);
        double spread = SigmaData * Math.Sqrt(Variance(t));
        return Combine(clean, noiseLevel / spread, noise, -dataLevel * SigmaData * SigmaData / spread);
    }

    private Vector<T> NoiseFromAnswer(Vector<T> noisy, Vector<T> answer, int t)
    {
        var (dataLevel, noiseLevel) = Levels(t);
        double variance = Variance(t);
        return Combine(noisy, noiseLevel / variance, answer, -dataLevel * SigmaData / Math.Sqrt(variance));
    }

    /// <summary><paramref name="x"/> * <paramref name="xFactor"/> + <paramref name="y"/> * <paramref name="yFactor"/>.</summary>
    private Vector<T> Combine(Vector<T> x, double xFactor, Vector<T> y, double yFactor)
        => Engine.TensorAdd(
            Engine.TensorMultiplyScalar(VectorToTensor(x), NumOps.FromDouble(xFactor)),
            Engine.TensorMultiplyScalar(VectorToTensor(y), NumOps.FromDouble(yFactor))).ToVector();

    private double SumOfSquares(Vector<T> x) => NumOps.ToDouble(TensorReductionHelper.SumOfSquares(Engine, VectorToTensor(x)));

    private Vector<T> ToVector(double[] values) => new(values.Select(value => NumOps.FromDouble(value)).ToArray());

    #endregion

    #region Diffusion Training

    /// <summary>
    /// Trains the latent diffusion model on a batch of latent codes.
    /// </summary>
    private void TrainDiffusionBatch(Matrix<T> latentCodes, int startRow, int endRow, T scaledLr)
    {
        if (_latentDiffusion is null) return;

        // MultiSlotFusedStep cache: reused across rows so the compiled plan is
        // built once (on the first row) and replayed per subsequent row by
        // refreshing slot data. See ooples/AiDotNet#1846.
        AiDotNet.Training.MultiSlotFusedStep<T>? multiSlotStep = null;
        // The fused step resolves lazily created weights itself, so it is tried from the first row: an eager first
        // row would leave its optimizer moments behind when the plan takes over.
        bool fusedEligible = NeuralNetworks.NeuralNetworkBase<T>.TryMapToFusedOptimizerConfig(_optimizer, out _);

        for (int row = startRow; row < endRow; row++)
        {
            int t = _latentDiffusion.SampleTimestep();
            var clean = GetRow(latentCodes, row);
            var (noisyCode, noise) = _latentDiffusion.AddNoise(clean, t);
            var networkInput = NetworkInput(noisyCode, t);
            var target = NetworkTarget(clean, noise, t);
            var timeEmbed = CreateTimestepEmbedding(t);

            if (fusedEligible)
            {
                // Slots: [networkInput, target, projectedTimeEmbed].
                // _timestepProjection is NOT in _diffMLPLayers (parity with the
                // eager path — it's detached there too), so we precompute the
                // projected embedding host-side and pass it as slot data.
                var slots = new[]
                {
                    VectorToTensor(networkInput),
                    VectorToTensor(target),
                    VectorToTensor(timeEmbed),
                };
                multiSlotStep = _fusedMultiSlotStep ??= new AiDotNet.Training.MultiSlotFusedStep<T>(this);
                Tensor<T> ForwardFromSlots(IReadOnlyList<Tensor<T>> s)
                {
                    // s[0] networkInput, s[1] target (unused here — read
                    // in Loss), s[2] projectedTimeEmbed. Concat + MLP forward.
                    var input = Engine.TensorConcatenate(new[] { s[0], s[2] }, axis: 0);
                    var current = input;
                    foreach (var layer in _diffMLPLayers) current = layer.Forward(current);
                    return current.Rank == 1 ? current : Engine.Reshape(current, new[] { current.Length });
                }
                Tensor<T> ComputeLossFromSlots(Tensor<T> pred, IReadOnlyList<Tensor<T>> s)
                {
                    var diff = Engine.TensorSubtract(pred, s[1]);
                    return ReduceToScalar(Engine.TensorSquare(diff));
                }
                if (multiSlotStep.TryStep(
                        parameterProvider: () => Training.TapeTrainingStep<T>.CollectParameters(_diffMLPLayers).ToArray(),
                        zeroGradAction: null,
                        freshSlotData: slots,
                        forward: ForwardFromSlots,
                        computeLoss: ComputeLossFromSlots,
                        optimizer: _optimizer,
                        out T _))
                {
                    continue;
                }
            }

            // Preconditioned denoising loss (Karras et al. 2022) on the VAE latent codes (Zhang et al. 2024, TabSyn).
            var targetTensor = VectorToTensor(target);
            EagerStepOver(
                () => ReduceToScalar(Engine.TensorSquare(Engine.TensorSubtract(DiffusionMLPForwardOnTape(networkInput, timeEmbed), targetTensor))),
                _diffMLPLayers);
        }
    }

    /// <summary>Tape-connected forward of the latent-diffusion network.</summary>
    private Tensor<T> DiffusionMLPForwardOnTape(Vector<T> latent, Vector<T> timeEmbed)
    {
        int totalLen = latent.Length + timeEmbed.Length;
        var input = new Vector<T>(totalLen);
        for (int i = 0; i < latent.Length; i++) input[i] = latent[i];
        for (int i = 0; i < timeEmbed.Length; i++) input[latent.Length + i] = timeEmbed[i];

        var current = VectorToTensor(input);
        foreach (var layer in _diffMLPLayers) current = layer.Forward(current);
        return current.Rank == 1 ? current : Engine.Reshape(current, new[] { current.Length });
    }

    #endregion

    #region Output Activations

    /// <summary>
    /// Applies per-column output activations: tanh for continuous values, softmax for modes/categories.
    /// </summary>
    private Tensor<T> ApplyOutputActivations(Tensor<T> output)
    {
        if (_transformer is null) return output;

        var result = new Tensor<T>(output._shape);
        int idx = 0;

        for (int col = 0; col < Columns.Count && idx < output.Length; col++)
        {
            var transform = _transformer.GetTransformInfo(col);
            if (transform.IsContinuous)
            {
                if (idx < output.Length)
                {
                    result[idx] = NumOps.FromDouble(Math.Tanh(NumOps.ToDouble(output[idx])));
                    idx++;
                }
                int numModes = transform.Width - 1;
                if (numModes > 0) ApplySoftmax(output, result, ref idx, numModes);
            }
            else
            {
                ApplySoftmax(output, result, ref idx, transform.Width);
            }
        }
        return result;
    }

    /// <summary>
    /// Applies stable softmax activation to a contiguous block of tensor elements.
    /// </summary>
    private void ApplySoftmax(Tensor<T> input, Tensor<T> output, ref int idx, int count)
    {
        if (count <= 0) return;
        int actualCount = Math.Min(count, input.Length - idx);
        if (actualCount <= 0) return;
        var slice = new Tensor<T>([actualCount]);
        input.Data.Span.Slice(idx, actualCount).CopyTo(slice.Data.Span);
        var result = Engine.Softmax(slice, -1);
        result.Data.Span.CopyTo(output.Data.Span.Slice(idx, actualCount));
        idx += actualCount;
    }

    #endregion

    #region Serialization and Model Metadata (GANDALF Pattern)

    /// <inheritdoc/>
    public override ModelMetadata<T> GetModelMetadata()
    {
        return new ModelMetadata<T>
        {
            AdditionalInfo = new Dictionary<string, object>
            {
                { "LatentDimension", _options.LatentDimension },
                { "EncoderDimensions", _options.EncoderDimensions },
                { "DecoderDimensions", _options.DecoderDimensions },
                { "DiffusionMLPDimensions", _options.DiffusionMLPDimensions },
                { "DiffusionSteps", _options.DiffusionSteps },
                { "VAEEpochs", _options.VAEEpochs },
                { "DiffusionEpochs", _options.DiffusionEpochs },
                { "EncoderLayerCount", Layers.Count },
                { "EncoderLayerTypes", Layers.Select(l => l.GetType().Name).ToArray() }
            },
            ModelDataProvider = () => SerializeForMetadata()
        };
    }

    /// <inheritdoc/>


    /// <inheritdoc/>


    /// <inheritdoc/>
    public override Dictionary<string, T> GetFeatureImportance()
    {
        var importance = new Dictionary<string, T>();
        int numFeatures = Architecture.CalculatedInputSize;
        var uniformValue = NumOps.FromDouble(1.0 / Math.Max(numFeatures, 1));
        for (int f = 0; f < numFeatures; f++)
        {
            importance[$"feature_{f}"] = uniformValue;
        }
        return importance;
    }

    #endregion

    #region Input Validation and Column Management

    /// <summary>
    /// Validates inputs to the Fit method.
    /// </summary>
    private static void ValidateFitInputs(Matrix<T> data, IReadOnlyList<ColumnMetadata> columns, int epochs)
    {
        if (data.Rows == 0 || data.Columns == 0)
        {
            throw new ArgumentException("Data matrix must not be empty.", nameof(data));
        }

        if (columns.Count == 0)
        {
            throw new ArgumentException("Column metadata list must not be empty.", nameof(columns));
        }

        if (columns.Count != data.Columns)
        {
            throw new ArgumentException(
                $"Column metadata count ({columns.Count}) must match data column count ({data.Columns}).",
                nameof(columns));
        }

        if (epochs <= 0)
        {
            throw new ArgumentOutOfRangeException(nameof(epochs), "Epochs must be positive.");
        }
    }

    private List<ColumnMetadata> PrepareColumns(Matrix<T> data, IReadOnlyList<ColumnMetadata> columns)
        => SyntheticTensorOps<T>.PrepareColumns(data, columns, ComputeColumnStatistics);

    private void ComputeColumnStatistics(Matrix<T> data, int colIndex, ColumnMetadata meta)
    {
        int n = data.Rows;
        if (n == 0)
        {
            // An empty column keeps the empty-scan values: no min/max, mean 0/0, unit std.
            meta.Min = double.MaxValue;
            meta.Max = double.MinValue;
            meta.Mean = 0.0 / n;
            meta.Std = 1.0;
            return;
        }

        var column = Tensor<T>.FromVector(data.GetColumn(colIndex));

        // A T other than double is reduced in float with the column first divided by its largest magnitude:
        // the squared deviations of a finite float column (|x| near 1e20) overflow float, and a Half sum
        // overflows past 65504. Double columns keep the plain double reduction.
        var (mean, sumSqDiff) = typeof(T) == typeof(double)
            ? ColumnMoments(column, prescale: false)
            : ColumnMoments(column.Cast<float>(), prescale: true);

        // Sample standard deviation (n - 1), floored at 1e-10.
        double std = n > 1 ? Math.Sqrt(sumSqDiff / (n - 1)) : 1.0;
        if (std < 1e-10) std = 1e-10;

        meta.Min = NumOps.ToDouble(Engine.TensorMinValue(column));
        meta.Max = NumOps.ToDouble(Engine.TensorMaxValue(column));
        meta.Mean = mean;
        meta.Std = std;
    }

    /// <summary>
    /// The mean of a column and the sum of its squared deviations from that mean. With
    /// <paramref name="prescale"/>, a column whose n * max|x|^2 could overflow float is divided by its largest
    /// finite magnitude first and the moments are scaled back in double, so neither sum can overflow
    /// <typeparamref name="TValue"/>.
    /// </summary>
    private (double Mean, double SumOfSquaredDeviations) ColumnMoments<TValue>(Tensor<TValue> column, bool prescale)
    {
        var ops = MathHelper.GetNumericOperations<TValue>();
        double scale = 1.0;
        if (prescale)
        {
            double largest = ops.ToDouble(Engine.TensorMaxValue(Engine.TensorAbs(column)));
            // Only when n * largest^2 could overflow float, so ordinary columns keep their unscaled values.
            if (largest > 0 && !double.IsInfinity(largest) && !double.IsNaN(largest)
                && largest * largest * column.Length >= 1e36)
            {
                scale = largest;
                column = Engine.TensorDivideScalar(column, ops.FromDouble(largest));
            }
        }

        TValue mean = Engine.TensorMean(column);
        double sumOfSquares = ops.ToDouble(TensorReductionHelper.SumOfSquares(Engine, Engine.TensorSubtractScalar(column, mean)));
        return (ops.ToDouble(mean) * scale, sumOfSquares * scale * scale);
    }

    #endregion

    #region Random Sampling Utilities

    private T SampleStandardNormal()
    {
        double u1 = 1.0 - _random.NextDouble();
        double u2 = _random.NextDouble();
        double z = Math.Sqrt(-2.0 * Math.Log(u1)) * Math.Cos(2.0 * Math.PI * u2);
        return NumOps.FromDouble(z);
    }

    private Vector<T> CreateStandardNormalVector(int length)
        => SeededNoiseTensors.StandardNormalVector<T>(length, _random);

    #endregion

    #region Helpers

    private static Vector<T> GetRow(Matrix<T> matrix, int row)
        => matrix.GetRow(row);

    private static Tensor<T> VectorToTensor(Vector<T> v) => Tensor<T>.FromVector(v);

    /// <summary>The first min(length, t.Length) values of <paramref name="t"/>, zero-padded to <paramref name="length"/>.</summary>
    private static Vector<T> TensorToVector(Tensor<T> t, int length)
    {
        int copyLen = Math.Min(length, t.Length);
        if (copyLen == 0)
            return new Vector<T>(length);
        var engine = AiDotNetEngine.Current;
        var flat = engine.Reshape(t, new[] { t.Length });
        var head = copyLen == t.Length ? flat : engine.TensorSlice(flat, new[] { 0 }, new[] { copyLen });
        if (copyLen < length)
            head = engine.TensorConcatenate(new[] { head, new Tensor<T>(new[] { length - copyLen }) }, 0);
        return head.ToVector();
    }

    #endregion


    #region Tensor Shape Helpers

    /// <summary>
    /// Derives a tensor shape that preserves the rank of the reference but replaces the last dimension.
    /// </summary>
    private static int[] DeriveShapeWithLastDim(int[] referenceShape, int lastDim)
    {
        if (referenceShape.Length == 0)
            return [lastDim];
        var shape = (int[])referenceShape.Clone();
        shape[^1] = lastDim;
        return shape;
    }

    #endregion
}
