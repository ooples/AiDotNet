using AiDotNet.ActivationFunctions;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.Models;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.NeuralNetworks.SyntheticData;

/// <summary>
/// MisGAN generator for learning from incomplete data using dual generator/discriminator
/// pairs for both data values and missingness patterns.
/// </summary>
/// <remarks>
/// <para>
/// MisGAN uses a dual-GAN architecture with four networks:
/// - <b>Data generator (G_x)</b>: Generates complete data rows from noise
/// - <b>Data discriminator (D_x)</b>: Judges masked data (only observed values) as real or fake
/// - <b>Mask generator (G_m)</b>: Generates realistic missingness patterns from noise
/// - <b>Mask discriminator (D_m)</b>: Judges missingness patterns as real or fake
///
/// Key innovations:
/// - <b>Masked discrimination</b>: D_x only sees data * mask (observed values), not complete rows
/// - <b>Missingness modeling</b>: G_m learns the missing data mechanism (MCAR/MAR/MNAR)
/// - <b>WGAN-GP training</b>: Both discriminators use Wasserstein distance with gradient penalty
/// - <b>Residual generators</b>: Skip connections for better gradient flow
///
/// This implementation follows the standard neural network architecture pattern with:
/// - Proper inheritance from NeuralNetworkBase
/// - Layer-based architecture using ILayer components
/// - Full autodiff and JIT compilation support
/// </para>
/// <para>
/// <b>For Beginners:</b> MisGAN handles datasets with missing values:
///
/// Real datasets often have missing values (e.g., patients who skip blood tests,
/// customers who don't fill in all survey questions). MisGAN learns two things:
///
/// 1. <b>What the complete data looks like</b> (the data generator)
/// 2. <b>Which values tend to be missing</b> (the mask generator)
///
/// The data discriminator only sees observed values (masking out missing ones), just like
/// in real life. This forces the data generator to produce realistic complete rows, even
/// though it only gets feedback on partial observations.
///
/// If you provide custom layers in the architecture, those will be used directly
/// for the data generator network. If not, the network creates industry-standard
/// MisGAN layers based on the original research paper specifications.
///
/// Architecture:
/// <code>
/// Data Generator:   z --> [FC+BN+ReLU] x L (with residual) --> complete row
/// Data Discriminator: (row * mask) --> [FC+LeakyReLU+Dropout] x L --> real/fake score
/// Mask Generator:   z --> [FC+BN+ReLU] x L (with residual) --> sigmoid --> mask
/// Mask Discriminator: mask --> [FC+LeakyReLU+Dropout] x L --> real/fake score
/// </code>
///
/// Training loop (per batch):
/// <code>
/// 1. Real masks are the data's own: m = 1 - isnan(x), the observed data x ⊙ m; fake masks come from G_m
/// 2. Train D_x: score real masked data high, fake masked data low (+ GP)
/// 3. Train D_m: score real masks high, fake masks low (+ GP)
/// 4. Train G_x: make D_x score generated masked data high
/// 5. Train G_m: make D_m score generated masks high
/// </code>
///
/// Example usage:
/// <code>
/// var architecture = new NeuralNetworkArchitecture&lt;double&gt;(
///     inputFeatures: 10,
///     outputSize: 10
/// );
/// var options = new MisGANOptions&lt;double&gt;
/// {
///     Epochs = 300
/// };
/// var generator = new MisGANGenerator&lt;double&gt;(architecture, options);
/// generator.Fit(data, columns, epochs: 300);
/// var synthetic = generator.Generate(1000);
/// </code>
/// </para>
/// <para>
/// Reference: "MisGAN: Learning from Incomplete Data with GANs" (Li et al., ICLR 2019)
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelCategory(ModelCategory.SyntheticDataGenerator)]
[ModelTask(ModelTask.Generation)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("MisGAN: Learning from Incomplete Data with Generative Adversarial Networks",
    "https://arxiv.org/abs/1902.09599",
    Year = 2019,
    Authors = "Steven Cheng-Xian Li, Bo Jiang, Benjamin Marlin")]
public partial class MisGANGenerator<T> : NeuralSyntheticTabularGeneratorBase<T>, ISyntheticTabularGenerator<T>
{
    private readonly MisGANOptions<T> _options;
    // One dedicated optimizer per sub-network (Li et al. 2019 MisGAN trains four:
    // data discriminator, mask discriminator, data generator, mask generator).
    // See CTGANGenerator for why one shared AdamOptimizer corrupts moments across
    // networks of different parameter counts. StepOver takes the optimizer so
    // each network keeps its own moment state.
    private IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> _dataGenOptimizer;
    private IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> _maskGenOptimizer;
    private IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> _dataDiscOptimizer;
    private IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> _maskDiscOptimizer;
    private ILossFunction<T> _lossFunction;

    // Synthetic tabular data infrastructure
    private TabularDataTransformer<T>? _transformer;
    private List<ColumnMetadata> _columns = new();
    private int _dataWidth;
    private Random _random;

    // Data generator batch normalization layers (auxiliary, always paired with Layers)
    private readonly List<BatchNormalizationLayer<T>> _dataGenBNLayers = new();

    // Data discriminator layers (auxiliary, not user-overridable)
    private readonly List<FullyConnectedLayer<T>> _dataDiscLayers = new();
    private readonly List<DropoutLayer<T>> _dataDiscDropoutLayers = new();

    // Mask generator: FC(identity) + BN pairs with residual + manual ReLU
    private readonly List<FullyConnectedLayer<T>> _maskGenLayers = new();
    private readonly List<BatchNormalizationLayer<T>> _maskGenBNLayers = new();

    // Mask discriminator: FC(identity) + Dropout with manual LeakyReLU
    private readonly List<FullyConnectedLayer<T>> _maskDiscLayers = new();
    private readonly List<DropoutLayer<T>> _maskDiscDropoutLayers = new();

    // Pre-activation caches for each network

    // Whether custom layers are being used for the data generator
    private bool _usingCustomLayers;

    /// <summary>
    /// Gets the MisGAN-specific options.
    /// </summary>
    public new MisGANOptions<T> Options => _options;

    /// <inheritdoc />
    public IReadOnlyList<ColumnMetadata> Columns => _columns.AsReadOnly();

    /// <inheritdoc />
    public bool IsFitted { get => CanMakeRows; private set => CanMakeRows = value; }

    /// <summary>
    /// Initializes a new MisGAN generator with the specified architecture.
    /// </summary>
    /// <param name="architecture">The neural network architecture defining input/output dimensions and optional custom layers.</param>
    /// <param name="options">MisGAN-specific options for generator and discriminator configuration.</param>
    /// <param name="optimizer">Gradient-based optimizer (defaults to Adam).</param>
    /// <param name="lossFunction">Loss function (defaults based on task type).</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This constructor creates a MisGAN network.
    ///
    /// If you provide custom layers in the architecture, those will be used directly
    /// for the data generator network. If not, the network will create industry-standard
    /// MisGAN data generator layers based on the original research paper specifications.
    ///
    /// The data discriminator, mask generator, and mask discriminator are always created
    /// internally and are not user-overridable.
    /// </para>
    /// </remarks>
    /// <summary>
    /// Initializes a new instance with default architecture settings.
    /// </summary>
    public MisGANGenerator()
        : this(new NeuralNetworkArchitecture<T>(
            inputType: Enums.InputType.OneDimensional,
            taskType: Enums.NeuralNetworkTaskType.Regression,
            inputSize: 10,
            outputSize: 10))
    {
    }

    public MisGANGenerator(NeuralNetworkArchitecture<T> architecture,
        MisGANOptions<T>? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null)
        : base(architecture, lossFunction ?? NeuralNetworkHelper<T>.GetDefaultLossFunction(architecture.TaskType), (options ??= new MisGANOptions<T>()).MaxGradNorm)
    {
        _options = options;
        // Through the base's Options: that is what seeds the layer-initialization scope from Options.Seed, so the four
        // sub-networks InitializeLayers builds get reproducible weights.
        base.Options = _options;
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
        _dataGenOptimizer = optimizer ?? MakeAdam();
        _maskGenOptimizer = MakeAdam();
        _dataDiscOptimizer = MakeAdam();
        _maskDiscOptimizer = MakeAdam();
        _random = _options.Seed.HasValue
            ? RandomHelper.CreateSeededRandom(_options.Seed.Value)
            : RandomHelper.CreateSecureRandom();

        InitializeLayers();
    }

    #region Layer Initialization (GANDALF Pattern)

    /// <summary>
    /// Initializes the layers of the MisGAN network based on the provided architecture.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This method sets up the data generator network structure:
    /// - If you provided custom layers in the architecture, those are used for the data generator
    /// - Otherwise, it creates the standard MisGAN data generator with residual connections
    ///
    /// The data discriminator, mask generator, and mask discriminator are always created
    /// internally and are not user-overridable.
    /// </para>
    /// </remarks>
    protected override void InitializeLayers()
    {
        if (Architecture.Layers != null && Architecture.Layers.Count > 0)
        {
            // Use the layers provided by the user for the data generator
            Layers.AddRange(Architecture.Layers);
            _usingCustomLayers = true;
        }
        else
        {
            // Create default data generator layers (residual FC + BN)
            var identity = new IdentityActivation<T>() as IActivationFunction<T>;
            int inputDim = _options.EmbeddingDimension;
            var dims = _options.HiddenDimensions;

            for (int i = 0; i < dims.Length; i++)
            {
                int layerInput = i == 0 ? inputDim : dims[i - 1] + inputDim;
                var fcLayer = new FullyConnectedLayer<T>(dims[i], identity);
                Layers.Add(fcLayer);
                _dataGenBNLayers.Add(new BatchNormalizationLayer<T>());
            }

            int lastHidden = dims.Length > 0 ? dims[^1] + inputDim : inputDim;
            Layers.Add(new FullyConnectedLayer<T>(Architecture.OutputSize, identity));
            _usingCustomLayers = false;
        }
    }

    /// <summary>
    /// MisGAN's <see cref="LayerBase{T}"/> collection is the data GENERATOR
    /// — it consumes a latent z of size <c>EmbeddingDimension</c>, not the
    /// data row of size <c>Architecture.InputWidth</c>. Suppress the base
    /// class's architecture-driven shape pre-walk so the first real
    /// <c>DataGeneratorForward</c> call (which feeds latent z) is the one
    /// that resolves Layer[0]'s input dim. Without this, the base walker
    /// allocates Layer[0]'s weights with input=InputWidth and the latent-z
    /// forward fails with "Matrix dimensions incompatible: [1,z] x [InputWidth, hidden]".
    /// </summary>
    protected override int[]? TryGetArchitectureInputShape()
    {
        // Custom-layers path mirrors the architecture's signal chain, so
        // the default walk is correct there.
        if (_usingCustomLayers) return base.TryGetArchitectureInputShape();
        // null tells ResolveLazyLayerShapes to leave Layers lazy and resolve
        // on first Forward — exactly what we want for the generator path.
        return null;
    }

    /// <summary>
    /// Builds the data discriminator network (auxiliary, not user-overridable).
    /// </summary>
    private void BuildDataDiscriminator()
    {
        _dataDiscLayers.Clear();
        _dataDiscDropoutLayers.Clear();

        var identity = new IdentityActivation<T>() as IActivationFunction<T>;
        var dims = _options.HiddenDimensions;

        for (int i = 0; i < dims.Length; i++)
        {
            int layerInput = i == 0 ? _dataWidth : dims[i - 1];
            _dataDiscLayers.Add(new FullyConnectedLayer<T>(dims[i], identity));
            _dataDiscDropoutLayers.Add(new DropoutLayer<T>(_options.DiscriminatorDropout));
        }

        int lastHidden = dims.Length > 0 ? dims[^1] : _dataWidth;
        _dataDiscLayers.Add(new FullyConnectedLayer<T>(1, identity));
    }

    /// <summary>
    /// Builds the mask generator network (auxiliary, not user-overridable).
    /// </summary>
    private void BuildMaskGenerator()
    {
        _maskGenLayers.Clear();
        _maskGenBNLayers.Clear();

        var identity = new IdentityActivation<T>() as IActivationFunction<T>;
        int inputDim = _options.EmbeddingDimension;
        var dims = _options.HiddenDimensions;

        for (int i = 0; i < dims.Length; i++)
        {
            int layerInput = i == 0 ? inputDim : dims[i - 1] + inputDim;
            _maskGenLayers.Add(new FullyConnectedLayer<T>(dims[i], identity));
            _maskGenBNLayers.Add(new BatchNormalizationLayer<T>());
        }

        int lastHidden = dims.Length > 0 ? dims[^1] + inputDim : inputDim;
        _maskGenLayers.Add(new FullyConnectedLayer<T>(_dataWidth, identity));
    }

    /// <summary>
    /// Builds the mask discriminator network (auxiliary, not user-overridable).
    /// </summary>
    private void BuildMaskDiscriminator()
    {
        _maskDiscLayers.Clear();
        _maskDiscDropoutLayers.Clear();

        var identity = new IdentityActivation<T>() as IActivationFunction<T>;
        var dims = _options.HiddenDimensions;

        for (int i = 0; i < dims.Length; i++)
        {
            int layerInput = i == 0 ? _dataWidth : dims[i - 1];
            _maskDiscLayers.Add(new FullyConnectedLayer<T>(dims[i], identity));
            _maskDiscDropoutLayers.Add(new DropoutLayer<T>(_options.DiscriminatorDropout));
        }

        int lastHidden = dims.Length > 0 ? dims[^1] : _dataWidth;
        _maskDiscLayers.Add(new FullyConnectedLayer<T>(1, identity));
    }

    #endregion

    #region ISyntheticTabularGenerator Implementation

    /// <inheritdoc />
    public void Fit(Matrix<T> data, IReadOnlyList<ColumnMetadata> columns, int? epochs = null)
    {
        int epochCount = epochs ?? _options.Epochs;
        _columns = columns.ToList();
        // Li et al. 2019: the missing entries of the data are the mask, m = 1 - isnan(x), and the data networks
        // see only the observed part x ⊙ m. The mask was a fresh Bernoulli(1 - MissingRate) draw per row, unrelated
        // to the data, and the data's NaNs flowed into the transformer and the networks.
        var (filled, observedColumns) = FillMissingForEncoding(data);
        _transformer = new TabularDataTransformer<T>(_options.VGMModes, _random);
        _transformer.Fit(filled, columns);
        _dataWidth = _transformer.TransformedWidth;
        var observedMask = ExpandMask(observedColumns, columns.Count);
        var transformedData = Engine.TensorMultiply(
            Tensor<T>.FromMatrix(_transformer.Transform(filled)), Tensor<T>.FromMatrix(observedMask)).ToMatrix();

        // Re-initialize data generator layers with actual data width if not using custom layers
        if (!_usingCustomLayers)
        {
            Layers.Clear();
            _dataGenBNLayers.Clear();

            var identity = new IdentityActivation<T>() as IActivationFunction<T>;
            int inputDim = _options.EmbeddingDimension;
            var dims = _options.HiddenDimensions;

            for (int i = 0; i < dims.Length; i++)
            {
                int layerInput = i == 0 ? inputDim : dims[i - 1] + inputDim;
                Layers.Add(new FullyConnectedLayer<T>(dims[i], identity));
                _dataGenBNLayers.Add(new BatchNormalizationLayer<T>());
            }

            int lastHidden = dims.Length > 0 ? dims[^1] + inputDim : inputDim;
            Layers.Add(new FullyConnectedLayer<T>(_dataWidth, identity));
        }

        // Build auxiliary networks
        BuildDataDiscriminator();
        BuildMaskGenerator();
        BuildMaskDiscriminator();
        MaterializeSubNetworks();

        // Training loop
        int batchSize = Math.Min(_options.BatchSize, data.Rows);
        int numBatches = Math.Max(1, data.Rows / batchSize);

        for (int epoch = 0; epoch < epochCount; epoch++)
        {
            if (!BeginFitEpoch(epoch, epochCount)) break;
            for (int batch = 0; batch < numBatches; batch++)
            {
                int batchStart = batch * batchSize;
                int batchEnd = Math.Min(batchStart + batchSize, data.Rows);
                int actualBatchSize = batchEnd - batchStart;

                T scaledLr = NumOps.FromDouble(_options.LearningRate / actualBatchSize);

                SetTrainingMode(true);
                try
                {
                    // WGAN: several critic (discriminator) updates per generator update.
                    for (int dStep = 0; dStep < Math.Max(1, _options.DiscriminatorSteps); dStep++)
                    {
                        TrainDataDiscriminatorStep(transformedData, observedMask, batchStart, batchEnd);
                        TrainMaskDiscriminatorStep(observedMask, batchStart, batchEnd);
                    }

                    // Generator updates (data + mask).
                    TrainDataGeneratorStep(batchStart, batchEnd);
                    TrainMaskGeneratorStep(batchStart, batchEnd);
                }
                finally
                {
                    SetTrainingMode(false);
                }
            }
            EndFitEpoch();
        }

        IsFitted = true;
    }

    /// <inheritdoc />
    public async Task FitAsync(Matrix<T> data, IReadOnlyList<ColumnMetadata> columns, int? epochs = null,
        CancellationToken cancellationToken = default)
    {
        int epochCount = epochs ?? _options.Epochs;
        await Task.Run(() =>
        {
            cancellationToken.ThrowIfCancellationRequested();
            using var cancellation = AiDotNet.Helpers.BuildCancellation.Enter(cancellationToken);
            Fit(data, columns, epochCount);
        }, cancellationToken).ConfigureAwait(false);
    }

    /// <inheritdoc />
    public Matrix<T> Generate(int numSamples, Vector<T>? conditionColumn = null, Vector<T>? conditionValue = null)
    {
        if (!IsFitted || _transformer is null)
        {
            throw new InvalidOperationException("Generator is not fitted. Call Fit() first.");
        }

        var transformedRows = new Matrix<T>(numSamples, _dataWidth);

        for (int i = 0; i < numSamples; i++)
        {
            var noise = CreateStandardNormalVector(_options.EmbeddingDimension);
            var fakeRow = DataGeneratorForward(VectorToTensor(noise));
            for (int j = 0; j < _dataWidth; j++)
            {
                transformedRows[i, j] = j < fakeRow.Length ? fakeRow[j] : NumOps.Zero;
            }
        }

        return _transformer.InverseTransform(transformedRows);
    }

    #endregion

    #region Forward Passes

    /// <summary>
    /// Forward pass through the data generator with residual connections.
    /// Uses Layers (the user-overridable generator layers from NeuralNetworkBase).
    /// </summary>
    private Tensor<T> DataGeneratorForward(Tensor<T> input)
    {

        if (_usingCustomLayers)
        {
            // Custom layers: simple sequential forward
            var current = input;
            for (int i = 0; i < Layers.Count; i++)
            {
                current = Layers[i].Forward(current);
            }
            return current;
        }

        // Default layers: residual connections with BN + ReLU
        var h = input;
        // The input itself, not an element-by-element host copy: engine ops never write their inputs, and the copy
        // was a constant to a compiled training plan, so every replay concatenated the first step's noise.
        var originalInput = input;

        for (int i = 0; i < Layers.Count - 1; i++)
        {
            if (i > 0) h = ConcatTensors(h, originalInput);
            h = Layers[i].Forward(h);
            h = _dataGenBNLayers[i].Forward(h);
            h = ApplyReLU(h);
        }

        h = ConcatTensors(h, originalInput);
        h = Layers[^1].Forward(h);
        return ApplyOutputActivations(h);
    }

    /// <summary>
    /// Forward pass through the mask generator with residual connections.
    /// Output is passed through sigmoid to produce mask probabilities.
    /// </summary>
    private Tensor<T> MaskGeneratorForward(Tensor<T> input)
    {
        var current = input;
        // The input itself, not an element-by-element host copy: engine ops never write their inputs, and the copy
        // was a constant to a compiled training plan, so every replay concatenated the first step's noise.
        var originalInput = input;

        for (int i = 0; i < _maskGenLayers.Count - 1; i++)
        {
            if (i > 0) current = ConcatTensors(current, originalInput);
            current = _maskGenLayers[i].Forward(current);
            current = _maskGenBNLayers[i].Forward(current);
            current = ApplyReLU(current);
        }

        current = ConcatTensors(current, originalInput);
        current = _maskGenLayers[^1].Forward(current);

        // Apply sigmoid for mask probabilities [0, 1]
        return ApplySigmoid(current);
    }

    /// <summary>
    /// Forward pass through the data discriminator. Input is masked data.
    /// </summary>
    private Tensor<T> DataDiscriminatorForward(Tensor<T> input, bool isTraining)
    {
        var current = input;

        for (int i = 0; i < _dataDiscLayers.Count - 1; i++)
        {
            current = _dataDiscLayers[i].Forward(current);
            current = ApplyLeakyReLU(current);
            if (isTraining) current = _dataDiscDropoutLayers[i].Forward(current);
        }

        current = _dataDiscLayers[^1].Forward(current);
        return current;
    }

    /// <summary>
    /// Forward pass through the mask discriminator.
    /// </summary>
    private Tensor<T> MaskDiscriminatorForward(Tensor<T> input, bool isTraining)
    {
        var current = input;

        for (int i = 0; i < _maskDiscLayers.Count - 1; i++)
        {
            current = _maskDiscLayers[i].Forward(current);
            current = ApplyLeakyReLU(current);
            if (isTraining) current = _maskDiscDropoutLayers[i].Forward(current);
        }

        current = _maskDiscLayers[^1].Forward(current);
        return current;
    }

    #endregion

    #region Training Steps (WGAN)

    // WGAN critic loss = E[D(fake)] - E[D(real)] (minimized w.r.t. the critic);
    // generator loss = -E[D(fake)]. Lipschitz continuity of each critic is enforced
    // by weight clipping (Arjovsky et al. 2017). All forwards are tape-connected so
    // autodiff backpropagates through the masked-data / mask GANs (Li et al. 2019).
    private const double WGanClip = 0.01;

    private void TrainDataDiscriminatorStep(Matrix<T> transformedData, Matrix<T> observedMask, int batchStart, int batchEnd)
    {
        // D_x discriminates real data under an OBSERVED mask versus generated data
        // under a mask sampled from the mask generator G_m (Li et al. 2019) — this
        // couples G_m to the data GAN instead of using a fixed Bernoulli mask for
        // both sides. Weight clipping runs after EVERY critic step (WGAN).
        var criticLayers = BuildDataDiscLayerList();
        int width = _dataWidth;
        int embed = _options.EmbeddingDimension;
        for (int i = batchStart; i < batchEnd; i++)
        {
            var realRow = GetRow(transformedData, i);
            var realMask = GetRow(observedMask, i);
            var dataNoise = VectorToTensor(CreateStandardNormalVector(embed));
            var maskNoise = VectorToTensor(CreateStandardNormalVector(embed));
            // The critic trains on the generated sample as data: the generators run unrecorded (training mode, so their
            // BatchNorm statistics advance as they did when this forward was taped), and only the critic is in the step.
            Tensor<T> fakeMasked;
            using (new NoGradScope<T>())
                fakeMasked = ElementwiseMultiplyTensor(DataGeneratorForward(dataNoise), MaskGeneratorForward(maskNoise));
            var packed = Training.StepInputPacking<T>.Pack(VectorToTensor(realRow), VectorToTensor(realMask), fakeMasked);
            StepOver(criticLayers, packed, step =>
            {
                var realScore = DataDiscriminatorForward(ElementwiseMultiplyTensor(
                    Engine.TensorNarrow(step, 1, 0, width), Engine.TensorNarrow(step, 1, width, width)), isTraining: true);
                var fakeScore = DataDiscriminatorForward(
                    Engine.Reshape(Engine.TensorNarrow(step, 1, 2 * width, fakeMasked.Length), new[] { fakeMasked.Length }), isTraining: true);
                return Engine.TensorSubtract(ReduceToScalar(fakeScore), ReduceToScalar(realScore));
            }, _dataDiscOptimizer);
            ClipWeights(criticLayers);
        }
    }

    private void TrainMaskDiscriminatorStep(Matrix<T> observedMask, int batchStart, int batchEnd)
    {
        var criticLayers = BuildMaskDiscLayerList();
        int width = _dataWidth;
        int embed = _options.EmbeddingDimension;
        for (int i = batchStart; i < batchEnd; i++)
        {
            var realMask = GetRow(observedMask, i);
            var noise = VectorToTensor(CreateStandardNormalVector(embed));
            // The generated mask is data to the critic, as in the masked-data critic's step.
            Tensor<T> fakeMask;
            using (new NoGradScope<T>())
                fakeMask = MaskGeneratorForward(noise);
            var packed = Training.StepInputPacking<T>.Pack(VectorToTensor(realMask), fakeMask);
            StepOver(criticLayers, packed, step =>
            {
                var realScore = MaskDiscriminatorForward(
                    Engine.Reshape(Engine.TensorNarrow(step, 1, 0, width), new[] { width }), isTraining: true);
                var fakeScore = MaskDiscriminatorForward(
                    Engine.Reshape(Engine.TensorNarrow(step, 1, width, fakeMask.Length), new[] { fakeMask.Length }), isTraining: true);
                return Engine.TensorSubtract(ReduceToScalar(fakeScore), ReduceToScalar(realScore));
            }, _maskDiscOptimizer);
            ClipWeights(criticLayers);
        }
    }

    private void TrainDataGeneratorStep(int batchStart, int batchEnd)
    {
        // G_x is optimized against D_x using a mask drawn from G_m, so the data and
        // mask generators are trained jointly against the masked-data critic. Both
        // noise draws travel in the step's data, so a compiled plan replays each
        // step's own.
        var dataGenLayers = BuildDataGenLayerList();
        int embed = _options.EmbeddingDimension;
        for (int i = batchStart; i < batchEnd; i++)
        {
            var packed = Pack(CreateStandardNormalVector(embed), CreateStandardNormalVector(embed));
            StepOver(dataGenLayers, packed, step =>
            {
                var fakeRow = DataGeneratorForward(Engine.TensorSlice(step, [0], [embed]));
                var fakeMask = MaskGeneratorForward(Engine.TensorSlice(step, [embed], [embed]));
                return Engine.TensorNegate(ReduceToScalar(
                    DataDiscriminatorForward(ElementwiseMultiplyTensor(fakeRow, fakeMask), isTraining: true)));
            }, _dataGenOptimizer);
        }
    }

    private void TrainMaskGeneratorStep(int batchStart, int batchEnd)
    {
        var maskGenLayers = BuildMaskGenLayerList();
        for (int i = batchStart; i < batchEnd; i++)
        {
            StepOver(maskGenLayers, VectorToTensor(CreateStandardNormalVector(_options.EmbeddingDimension)),
                noise => Engine.TensorNegate(ReduceToScalar(
                    MaskDiscriminatorForward(MaskGeneratorForward(noise), isTraining: true))),
                _maskGenOptimizer);
        }
    }

    #endregion

    #region Tape Step Helpers

    /// <summary>
    /// Runs each sub-network once, in inference mode and recording nothing, so lazily shaped layers create their weights
    /// before any step collects them.
    /// </summary>
    /// <remarks>
    /// A FullyConnectedLayer creates (or replaces) its weight tensors on its first forward. A step collects the tensors it
    /// trains before running its objective, so on freshly built layers the first step trained tensors the layers then
    /// discarded: the fused plan and the eager step then trained different sets from the first step on.
    /// </remarks>
    private void MaterializeSubNetworks()
    {
        bool wasTraining = IsTrainingMode;
        SetTrainingMode(false);
        try
        {
            using (new NoGradScope<T>())
            {
                var noise = new Tensor<T>(new[] { _options.EmbeddingDimension });
                var fake = DataGeneratorForward(noise);
                var mask = MaskGeneratorForward(noise);
                DataDiscriminatorForward(ElementwiseMultiplyTensor(fake, mask), isTraining: false);
                MaskDiscriminatorForward(mask, isTraining: false);
            }
        }
        finally
        {
            SetTrainingMode(wasTraining);
        }
    }

    /// <summary>
    /// One step over a sub-network's parameters on the shared training step: the fused plan when it applies, the
    /// shared eager tape step otherwise. Every per-step value the objective reads travels in <paramref name="data"/>,
    /// which a compiled plan rebinds on every replay; the other sub-networks the objective runs are read as they stand.
    /// </summary>
    private void StepOver(IReadOnlyList<ILayer<T>> layers, Tensor<T> data, Func<Tensor<T>, Tensor<T>> objective,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> optimizer)
    {
        var trainable = Training.TapeTrainingStep<T>.CollectParameters(layers);
        if (trainable.Count == 0) return;
        LastLoss = AiDotNet.Training.FusedTrainingStep<T>.Step(
            this, layers.OfType<ITrainableLayer<T>>().ToList(), data, data,
            forward: objective,
            computeLoss: (loss, _) => loss,
            optimizer: optimizer,
            extraTensors: trainable);
    }

    /// <summary>The vectors laid end to end as one step's data.</summary>
    private static Tensor<T> Pack(params Vector<T>[] parts)
    {
        int total = 0;
        foreach (var part in parts) total += part.Length;
        var packed = new Vector<T>(total);
        int offset = 0;
        foreach (var part in parts)
        {
            for (int k = 0; k < part.Length; k++) packed[offset + k] = part[k];
            offset += part.Length;
        }
        return new Tensor<T>(new[] { total }, packed);
    }

    private Tensor<T> ReduceToScalar(Tensor<T> t)
        => Engine.ReduceSum(t, Enumerable.Range(0, t.Shape.Length).ToArray(), keepDims: false);

    /// <summary>WGAN weight clipping: clamp each critic parameter to [-c, c] for Lipschitz continuity.</summary>
    /// <remarks>
    /// In place, in each live parameter tensor. Writing the clamped values back through UpdateParameters replaced the
    /// layers' weight tensors, which orphaned the optimizer's per-tensor state and left a compiled plan training the
    /// replaced tensors.
    /// </remarks>
    private void ClipWeights(IReadOnlyList<ILayer<T>> layers)
    {
        T lo = NumOps.FromDouble(-WGanClip);
        T hi = NumOps.FromDouble(WGanClip);
        foreach (var parameter in Training.TapeTrainingStep<T>.CollectParameters(layers))
        {
            for (int i = 0; i < parameter.Length; i++)
            {
                T value = parameter.GetFlat(i);
                if (NumOps.GreaterThan(value, hi)) parameter.SetFlat(i, hi);
                else if (NumOps.LessThan(value, lo)) parameter.SetFlat(i, lo);
            }
        }
        InvalidateWeightCachesAfterSuccessfulWeightUpdate();
    }

    private IReadOnlyList<ILayer<T>> BuildDataGenLayerList()
    {
        var all = new List<ILayer<T>>(Layers);
        all.AddRange(_dataGenBNLayers);
        return all;
    }

    private IReadOnlyList<ILayer<T>> BuildMaskGenLayerList()
    {
        var all = new List<ILayer<T>>(_maskGenLayers);
        all.AddRange(_maskGenBNLayers);
        return all;
    }

    private IReadOnlyList<ILayer<T>> BuildDataDiscLayerList()
    {
        var all = new List<ILayer<T>>(_dataDiscLayers);
        all.AddRange(_dataDiscDropoutLayers);
        return all;
    }

    private IReadOnlyList<ILayer<T>> BuildMaskDiscLayerList()
    {
        var all = new List<ILayer<T>>(_maskDiscLayers);
        all.AddRange(_maskDiscDropoutLayers);
        return all;
    }

    #endregion

    #region NeuralNetworkBase Required Overrides

    /// <inheritdoc />
    protected override Tensor<T> PredictCore(Tensor<T> input)
    {
        return DataGeneratorForward(input);
    }

    /// <inheritdoc />
    protected override bool TryApplyLearningRule(Tensor<T> input, Tensor<T> expectedOutput)
    {
        // The full adversarial training (data + mask GANs) runs in Fit. This
        // single-step entry point trains the data generator (the Layers chain,
        // i.e. what Predict runs) to reconstruct the target via a tape-connected
        // step, satisfying the NeuralNetworkBase training contract. The previous
        // body was a no-op, so the generated training invariants saw no change.
        SetTrainingMode(true);
        try
        {
            // Honor the ctor-supplied / task-default loss function (tape-connected) rather than hardcoding squared
            // error; fall back to the squared error only if the configured loss does not expose a tape implementation.
            var packed = Training.StepInputPacking<T>.Pack(input, expectedOutput);
            int[] inputShape = input._shape;
            int inputLength = input.Length;
            int targetLength = expectedOutput.Length;
            StepOver(BuildDataGenLayerList(), packed, step =>
            {
                var output = DataGeneratorForward(Training.StepInputPacking<T>.Slice(step, 0, inputShape));
                var flatOut = output.Rank == 1 ? output : Engine.Reshape(output, new[] { output.Length });
                var target = Training.StepInputPacking<T>.Slice(step, inputLength, new[] { targetLength });
                return LossFunction is LossFunctions.LossFunctionBase<T> tapeLoss
                    ? tapeLoss.ComputeTapeLoss(flatOut, target)
                    : ReduceToScalar(Engine.TensorSquare(Engine.TensorSubtract(flatOut, target)));
            }, ResolveCustomStepOptimizer(_dataGenOptimizer));        }
        finally
        {
            SetTrainingMode(false);
        }

        return true;
    }

    /// <inheritdoc />
    public override void SetTrainingMode(bool isTraining)
    {
        base.SetTrainingMode(isTraining);
        // The auxiliary BatchNorm/Dropout sub-networks live outside Layers, so the
        // base walk does not reach them; propagate the mode explicitly so BatchNorm
        // uses running stats and Dropout is disabled at inference (Predict/Generate).
        foreach (var bn in _dataGenBNLayers) bn.SetTrainingMode(isTraining);
        foreach (var bn in _maskGenBNLayers) bn.SetTrainingMode(isTraining);
        foreach (var drop in _dataDiscDropoutLayers) drop.SetTrainingMode(isTraining);
        foreach (var drop in _maskDiscDropoutLayers) drop.SetTrainingMode(isTraining);
    }

    // UpdateParameters redistributed the vector across Layers, which the base already folds -- and
    // did it less safely: the length guard silently left the remaining layers untouched on a short
    // vector instead of failing. Removed under AIDN082.
    /// <inheritdoc />


    /// <inheritdoc />


    /// <inheritdoc />
    public override Dictionary<string, T> GetFeatureImportance()
    {
        var importance = new Dictionary<string, T>();
        for (int i = 0; i < _columns.Count; i++)
        {
            importance[$"feature_{i}"] = NumOps.One;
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
                ["generator_type"] = "MisGAN",
                ["embedding_dimension"] = _options.EmbeddingDimension,
                ["hidden_dimensions"] = _options.HiddenDimensions,
                ["gradient_penalty_weight"] = _options.GradientPenaltyWeight,
                ["is_fitted"] = IsFitted,
                ["data_width"] = _dataWidth,
                ["using_custom_layers"] = _usingCustomLayers
            }
        };
    }

    #endregion

    #region Activation Functions

    private Tensor<T> ApplyReLU(Tensor<T> input) => Engine.TensorReLU(input);


    private Tensor<T> ApplyLeakyReLU(Tensor<T> input) => Engine.TensorLeakyReLU(input, NumOps.FromDouble(0.2));


    private Tensor<T> ApplySigmoid(Tensor<T> input) => Engine.TensorSigmoid(input);

    private Tensor<T> ApplyOutputActivations(Tensor<T> output)
    {
        if (_transformer is null) return output;

        // Every row of a [rows, width] output on its own; a vector is one row.
        int width = SyntheticTensorOps<T>.FeatureCount(output);
        int rowCount = width == 0 ? 0 : output.Length / width;
        var rows = Engine.Reshape(output, new[] { rowCount, width });
        var blocks = new List<Tensor<T>>();
        int idx = 0;
        for (int col = 0; col < _columns.Count && idx < width; col++)
        {
            var transform = _transformer.GetTransformInfo(col);
            if (transform.IsContinuous)
            {
                // tanh on the normalized value scalar.
                blocks.Add(Engine.TensorTanh(Engine.TensorSlice(rows, new[] { 0, idx }, new[] { rowCount, 1 })));
                idx++;
                int numModes = transform.Width - 1;
                if (numModes > 0)
                {
                    blocks.Add(Engine.TensorSoftmax(Engine.TensorSlice(rows, new[] { 0, idx }, new[] { rowCount, numModes }), axis: 1));
                    idx += numModes;
                }
            }
            else
            {
                blocks.Add(Engine.TensorSoftmax(Engine.TensorSlice(rows, new[] { 0, idx }, new[] { rowCount, transform.Width }), axis: 1));
                idx += transform.Width;
            }
        }

        if (blocks.Count == 0) return output;
        if (idx < width) blocks.Add(Engine.TensorSlice(rows, new[] { 0, idx }, new[] { rowCount, width - idx }));
        return SyntheticTensorOps<T>.RestoreRows(Engine.TensorConcatenate(blocks.ToArray(), axis: 1), output);
    }


    #endregion

    #region Helpers

    /// <summary>
    /// Sanitizes a gradient tensor by clamping NaN/Inf and clipping to max norm.
    /// </summary>
    private Tensor<T> SafeGradient(Tensor<T> grad, double maxNorm)
    {
        var result = new Tensor<T>(grad._shape);
        double normSq = 0;

        for (int i = 0; i < grad.Length; i++)
        {
            double val = NumOps.ToDouble(grad[i]);
            if (double.IsNaN(val) || double.IsInfinity(val)) val = 0;
            result[i] = NumOps.FromDouble(val);
            normSq += val * val;
        }

        double norm = Math.Sqrt(normSq + 1e-12);
        if (norm > maxNorm)
        {
            double scale = maxNorm / norm;
            for (int i = 0; i < result.Length; i++)
            {
                result[i] = NumOps.FromDouble(NumOps.ToDouble(result[i]) * scale);
            }
        }

        return result;
    }

    /// <summary>
    /// Creates a standard normal random vector of the given size.
    /// </summary>
    private Vector<T> CreateStandardNormalVector(int size)
        => SeededNoiseTensors.StandardNormalVector<T>(size, _random, guard: BoxMullerGuard.Floored);

    /// <summary>
    /// The data with each missing (NaN) entry replaced by a value drawn uniformly from the observed entries of its
    /// column, and the [rows, columns] observed mask m = 1 - isnan(x). The replacements only let the transformer fit
    /// and encode complete rows; the mask zeroes their encodings before any network sees them, and drawing them from
    /// the observed values keeps each column's fitted marginal that of its observed entries.
    /// </summary>
    /// <exception cref="ArgumentException">A column has no observed value.</exception>
    private (Matrix<T> Filled, Tensor<T> Observed) FillMissingForEncoding(Matrix<T> data)
    {
        var engine = Engine;
        int rows = data.Rows;
        var x = Tensor<T>.FromMatrix(data);
        var missing = engine.TensorWhere(engine.TensorIsNan(x),
            Tensor<T>.CreateDefault(x.Shape.ToArray(), NumOps.One), Tensor<T>.CreateDefault(x.Shape.ToArray(), NumOps.Zero));
        var filledColumns = new Tensor<T>[data.Columns];
        for (int col = 0; col < data.Columns; col++)
        {
            var column = engine.Reshape(engine.TensorNarrow(x, 1, col, 1).Contiguous(), new[] { rows });
            var columnMissing = engine.Reshape(engine.TensorNarrow(missing, 1, col, 1).Contiguous(), new[] { rows });
            int[] missingRows = engine.TensorNonzero(columnMissing).ToArray();
            int[] observedRows = engine.TensorNonzero(SafeNot(columnMissing)).ToArray();
            if (observedRows.Length == 0)
                throw new ArgumentException($"Column {col} has no observed value, so MisGAN cannot learn it.", nameof(data));

            var source = new int[rows];
            for (int r = 0; r < rows; r++) source[r] = r;
            foreach (int r in missingRows) source[r] = observedRows[_random.Next(observedRows.Length)];
            filledColumns[col] = engine.Reshape(
                engine.TensorIndexSelect(column, new Tensor<int>(new[] { rows }, new Vector<int>(source)), 0), new[] { rows, 1 });
        }

        var filled = data.Columns == 1 ? filledColumns[0] : engine.TensorConcatenate(filledColumns, 1);
        return (filled.ToMatrix(), SafeNot(missing));
    }

    private Tensor<T> SafeNot(Tensor<T> mask) => Engine.ScalarMinusTensor(NumOps.One, mask);

    /// <summary>
    /// Spreads the [rows, columns] observed mask over the transformed layout: every encoded slot of a column (its
    /// normalized value and mode indicators, or its one-hot) carries the column's mask.
    /// </summary>
    private Matrix<T> ExpandMask(Tensor<T> observedColumns, int columnCount)
    {
        if (_transformer is null) throw new InvalidOperationException("The transformer is not fitted.");
        var engine = Engine;
        int rows = observedColumns.Shape[0];
        var parts = new Tensor<T>[columnCount];
        for (int col = 0; col < columnCount; col++)
        {
            var info = _transformer.GetTransformInfo(col);
            parts[col] = engine.TensorBroadcastTo(
                engine.TensorNarrow(observedColumns, 1, col, 1).Contiguous(), new[] { rows, info.Width });
        }

        var expanded = columnCount == 1 ? parts[0] : engine.TensorConcatenate(parts, 1);
        return expanded.Contiguous().ToMatrix();
    }

    private Vector<T> ElementwiseMultiply(Vector<T> a, Vector<T> b)
    {
        int len = Math.Min(a.Length, b.Length);
        var result = new Vector<T>(len);
        for (int i = 0; i < len; i++)
            result[i] = NumOps.Multiply(a[i], b[i]);
        return result;
    }

    private Tensor<T> ElementwiseMultiplyTensor(Tensor<T> a, Tensor<T> b)
    {
        var a1 = a.Rank == 1 ? a : Engine.Reshape(a, new[] { a.Length });
        var b1 = b.Rank == 1 ? b : Engine.Reshape(b, new[] { b.Length });
        return Engine.TensorMultiply(a1, b1);
    }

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

    private Tensor<T> ConcatTensors(Tensor<T> a, Tensor<T> b)
    {
        if (a.Rank == 2 && b.Rank == 2 && a.Shape[0] == b.Shape[0]) return Engine.TensorConcatenate(new[] { a, b }, axis: 1);
        var a1 = a.Rank == 1 ? a : Engine.Reshape(a, new[] { a.Length });
        var b1 = b.Rank == 1 ? b : Engine.Reshape(b, new[] { b.Length });
        return Engine.TensorConcatenate(new[] { a1, b1 }, axis: 0);
    }

    private static Tensor<T> CloneTensor(Tensor<T> source)
    {
        var clone = new Tensor<T>(source._shape);
        for (int i = 0; i < source.Length; i++)
            clone[i] = source[i];
        return clone;
    }

    #endregion

}
