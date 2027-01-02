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
/// AutoDiff-Tab generator that automatically searches over diffusion configurations
/// (timesteps, noise schedules, network architecture) to find optimal settings for
/// tabular data generation.
/// </summary>
/// <remarks>
/// <para>
/// AutoDiff-Tab combines architecture search with diffusion models:
///
/// <code>
///  Phase 1: Search
///    Trial 1: [T=100, linear,  MLP=256x256] ──► Loss: 0.45
///    Trial 2: [T=500, cosine,  MLP=128x128] ──► Loss: 0.38
///    Trial 3: [T=1000, linear, MLP=512x512] ──► Loss: 0.42
///    → Best: Trial 2
///
///  Phase 2: Full Training with best config
///    [T=500, cosine, MLP=128x128] ──► Train for full epochs
///
///  Phase 3: Generation
///    Noise → Iterative denoising → Synthetic data
/// </code>
/// </para>
/// <para>
/// <b>For Beginners:</b> AutoDiff-Tab is a "smart" version of TabDDPM:
///
/// 1. It tries several different diffusion setups (like testing different recipes)
/// 2. Evaluates which one works best on your data
/// 3. Uses the winner for the final model
///
/// This saves you from having to manually tune hyperparameters.
///
/// This implementation follows the standard neural network architecture pattern with:
/// - Proper inheritance from NeuralNetworkBase
/// - Layer-based architecture using ILayer components
/// - Engine-based tensor operations for CPU/GPU acceleration
/// - Full autodiff and JIT compilation support
///
/// If you provide custom layers in the architecture, those will be used directly
/// for the denoiser network. Otherwise, the network creates the standard architecture
/// based on the best configuration found during search.
///
/// Example usage:
/// <code>
/// var architecture = new NeuralNetworkArchitecture&lt;double&gt;(
///     inputFeatures: 10,
///     outputSize: 10
/// );
/// var options = new AutoDiffTabOptions&lt;double&gt;
/// {
///     SearchTrials = 5,
///     MaxTimesteps = 1000,
///     Epochs = 200
/// };
/// var generator = new AutoDiffTabGenerator&lt;double&gt;(architecture, options);
/// generator.Fit(data, columns, epochs: 200);
/// var synthetic = generator.Generate(1000);
/// </code>
/// </para>
/// <para>
/// Reference: "Automated Diffusion Models for Tabular Data" (2024)
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelCategory(ModelCategory.SyntheticDataGenerator)]
[ModelTask(ModelTask.Generation)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("TabDDPM: Modelling Tabular Data with Diffusion Models",
    "https://arxiv.org/abs/2209.15421",
    Year = 2023,
    Authors = "Akim Kotelnikov, Dmitry Baranchuk, Ivan Rubachev, Artem Babenko")]
public partial class AutoDiffTabGenerator<T> : NeuralSyntheticTabularGeneratorBase<T>, ISyntheticTabularGenerator<T>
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

    private readonly AutoDiffTabOptions<T> _options;
    private IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> _optimizer;
    private ILossFunction<T> _lossFunction;

    // Synthetic tabular data infrastructure
    private TabularDataTransformer<T>? _transformer;
    private List<ColumnMetadata> _columns = new();
    private int _dataWidth;
    private Random _random;

    // Auxiliary layers (not user-overridable)
    private readonly List<ILayer<T>> _denoiserHidden = new();
    private readonly List<DropoutLayer<T>> _dropoutLayers = new();
    private FullyConnectedLayer<T>? _denoiserOutput;
    private FullyConnectedLayer<T>? _timestepProjection;

    // The summed loss of each batch of the last epoch of the last trial, as the search adds them up.
    [Scratch]
    private readonly List<double> _trialBatchLosses = new();

    // Diffusion parameters (set after search)
    private int _numTimesteps;
    [Buffer(Availability = AiDotNet.Models.Parameters.ParameterAvailability.Conditional)]
    private Vector<T>? _betas;
    [Buffer(Availability = AiDotNet.Models.Parameters.ParameterAvailability.Conditional)]
    private Vector<T>? _alphas;
    [Buffer(Availability = AiDotNet.Models.Parameters.ParameterAvailability.Conditional)]
    private Vector<T>? _alphasCumprod;

    // Whether custom layers are being used
    private bool _usingCustomLayers;

    /// <summary>
    /// Gets the AutoDiffTab-specific options.
    /// </summary>
    public new AutoDiffTabOptions<T> Options => _options;

    /// <inheritdoc />
    public IReadOnlyList<ColumnMetadata> Columns => _columns.AsReadOnly();

    /// <inheritdoc />
    public bool IsFitted { get => CanMakeRows; private set => CanMakeRows = value; }

    /// <summary>
    /// Initializes a new AutoDiff-Tab generator with the specified architecture.
    /// </summary>
    /// <summary>
    /// Initializes a new instance with default architecture settings.
    /// </summary>
    public AutoDiffTabGenerator()
        : this(new NeuralNetworkArchitecture<T>(
            inputType: Enums.InputType.OneDimensional,
            taskType: Enums.NeuralNetworkTaskType.Regression,
            inputSize: 10,
            outputSize: 10))
    {
    }

    /// <summary>
    /// Initializes a new instance of the AutoDiffTabGenerator.
    /// </summary>
    /// <param name="architecture">The neural network architecture defining input/output dimensions and optional custom layers.</param>
    /// <param name="options">AutoDiffTab-specific configuration options.</param>
    /// <param name="optimizer">Gradient-based optimizer (defaults to Adam).</param>
    /// <param name="lossFunction">Loss function (defaults based on task type).</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This constructor creates an AutoDiff-Tab network. If you provide custom
    /// layers in the architecture, those will be used for the denoiser. Otherwise, the architecture
    /// search discovers the best denoiser configuration automatically.
    /// </para>
    /// </remarks>
    public AutoDiffTabGenerator(NeuralNetworkArchitecture<T> architecture,
        AutoDiffTabOptions<T>? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null)
        : base(architecture, lossFunction ?? NeuralNetworkHelper<T>.GetDefaultLossFunction(architecture.TaskType), (options ??= new AutoDiffTabOptions<T>()).MaxGradNorm)
    {
        _options = options;
        base.Options = _options;
        _lossFunction = lossFunction ?? NeuralNetworkHelper<T>.GetDefaultLossFunction(architecture.TaskType);
        _optimizer = optimizer ?? new AdamOptimizer<T, Tensor<T>, Tensor<T>>(this,
            new AdamOptimizerOptions<T, Tensor<T>, Tensor<T>>
            {
                InitialLearningRate = _options.LearningRate
            });
        _random = LayerInitializationSeedScope.CreateComponentRandom(_options.Seed);

        InitializeLayers();
    }

    #region Layer Initialization (GANDALF Pattern)

    /// <summary>
    /// Initializes the layers of the AutoDiff-Tab denoiser based on the provided architecture.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> If custom layers are provided, they are used as the denoiser MLP.
    /// Otherwise, default layers are created based on the options' MLP dimensions.
    /// The timestep projection and output head are always auxiliary (not user-overridable).
    /// </para>
    /// </remarks>
    /// <summary>
    /// AutoDiff's <see cref="LayerBase{T}"/> chain mixes the main denoiser
    /// with auxiliary timestep / output projections that take inputs sized
    /// by the timestep embedding (not the data row from
    /// <c>Architecture.InputWidth</c>). Skip the base class's architecture-
    /// driven shape pre-walk so each layer resolves from its REAL first
    /// input on the first <c>Forward</c>.
    /// </summary>
    protected override int[]? TryGetArchitectureInputShape()
    {
        return _usingCustomLayers ? base.TryGetArchitectureInputShape() : null;
    }

    protected override void InitializeLayers()
    {
        Layers.Clear();
        _dropoutLayers.Clear();

        if (Architecture.Layers != null && Architecture.Layers.Count > 0)
        {
            Layers.AddRange(Architecture.Layers);
            _usingCustomLayers = true;
        }
        else
        {
            int teDim = _options.TimestepEmbeddingDimension;
            _dataWidth = Math.Max(1, Architecture.OutputSize);
            int inputDim = teDim + _dataWidth;
            int outputDim = _dataWidth;

            // Use LayerHelper to create ALL layers per TabDDPM architecture
            var allLayers = LayerHelper<T>.CreateDefaultAutoDiffTabDenoiserLayers(
                inputDim, outputDim, _options.MLPDimensions,
                teDim, _options.DropoutRate).ToList();

            Layers.AddRange(allLayers);
            _usingCustomLayers = false;
        }

        ExtractLayerReferences();
    }

    /// <inheritdoc />
    /// <remarks>The time step has its own projection; the denoiser reads a row joined with it.</remarks>
    protected override void ResolveLazyLayerShapes()
    {
        if (_usingCustomLayers)
        {
            base.ResolveLazyLayerShapes();
            return;
        }

        int time = _options.TimestepEmbeddingDimension;
        if (_timestepProjection is not null) ResolveChain(new ILayer<T>[] { _timestepProjection }, time);
        int hidden = ResolveChain(_denoiserHidden, _dataWidth + time);
        if (_denoiserOutput is not null) ResolveChain(new ILayer<T>[] { _denoiserOutput }, hidden);
    }

    private protected override void OnDeserialized()
    {
        base.OnDeserialized();
        ExtractLayerReferences();
        if (_denoiserOutput is not null)
        {
            var outShape = _denoiserOutput.GetOutputShape();
            if (outShape.Length > 0 && outShape[outShape.Length - 1] > 0)
            {
                _dataWidth = outShape[outShape.Length - 1];
            }
        }
    }

    /// <summary>
    /// Extracts private layer references from the unified Layers list.
    /// </summary>
    private void ExtractLayerReferences()
    {
        _dropoutLayers.Clear();
        _denoiserHidden.Clear();
        int idx = 0;

        // Layers = [ timestep projection (FC) , (DenseLayer + optional Dropout)* , denoiser output (FC) ].
        if (idx < Layers.Count && Layers[idx] is FullyConnectedLayer<T> tsProj)
        {
            _timestepProjection = tsProj;
            idx++;
        }

        while (idx < Layers.Count - 1)
        {
            _denoiserHidden.Add(Layers[idx]);
            idx++;
            if (idx < Layers.Count - 1 && Layers[idx] is DropoutLayer<T> drop)
            {
                _denoiserHidden.Add(drop);
                _dropoutLayers.Add(drop);
                idx++;
            }
        }

        if (idx < Layers.Count)
        {
            _denoiserOutput = Layers[idx] as FullyConnectedLayer<T>;
        }
    }

    /// <summary>
    /// When unfitted (the generated ModelFamily tests call Train/Predict without Fit),
    /// adapt the denoiser to the actual input width so its first layer accepts
    /// width + timestep-embedding inputs.
    /// </summary>
    private void EnsureSizedForInput(Tensor<T> input)
    {
        // Sized from the feature (last) axis: a [batch, width] input is batch rows of width features.
        int width = SyntheticTensorOps<T>.FeatureCount(input);
        if (!_usingCustomLayers && MustBuildForWidth(_dataWidth, width))
        {
            _dataWidth = width;
            int teDim = _options.TimestepEmbeddingDimension;
            BuildFromConstructionSequence(() => RebuildDenoiserLayers(_options.MLPDimensions, _dataWidth + teDim, _dataWidth));
        }
    }

    /// <summary>
    /// Shared denoiser forward over the hidden MLP (+ dropout) and output head,
    /// taking a [dataWidth + timestepEmbeddingDim] augmented input. Excludes the
    /// timestep projection (Layers[0]), which is applied to the embedding alone in
    /// CreateTimestepEmbedding before concatenation.
    /// </summary>
    private Tensor<T> DenoiserForward(Tensor<T> augmentedInput)
    {
        var current = augmentedInput;
        foreach (var layer in _denoiserHidden)
        {
            current = layer.Forward(current);
        }
        if (_denoiserOutput is not null) current = _denoiserOutput.Forward(current);
        return current;
    }

    /// <summary>Concatenates a data row with the (projected) timestep embedding into the denoiser input vector.</summary>
    private Tensor<T> BuildDenoiserInput(Vector<T> xt, int t)
    {
        var timeEmbed = CreateTimestepEmbedding(t);
        var input = new Vector<T>(xt.Length + timeEmbed.Length);
        for (int i = 0; i < xt.Length; i++) input[i] = xt[i];
        for (int i = 0; i < timeEmbed.Length; i++) input[xt.Length + i] = timeEmbed[i];
        return VectorToTensor(input);
    }

    private Tensor<T> ReduceToScalar(Tensor<T> t)
        => Engine.ReduceSum(t, Enumerable.Range(0, t.Shape.Length).ToArray(), keepDims: false);


    private IReadOnlyList<ILayer<T>> BuildDenoiserLayerList()
    {
        var all = new List<ILayer<T>>(_denoiserHidden);
        if (_denoiserOutput is not null) all.Add(_denoiserOutput);
        return all;
    }

    /// <summary>
    /// Rebuilds the denoiser layers with actual data dimensions discovered during Fit().
    /// Only called when not using custom layers.
    /// </summary>
    /// <param name="dims">Hidden layer dimensions from the best search config.</param>
    /// <param name="inputDim">Actual input dimension (data width + timestep embedding).</param>
    /// <param name="outputDim">Actual output dimension (data width).</param>
    private void RebuildDenoiserLayers(int[] dims, int inputDim, int outputDim)
    {
        // The plan and its optimizer state belong to the layers that are replaced here: every trial starts on its own.
        _fusedMultiSlotStep?.Dispose();
        _fusedMultiSlotStep = null;

        if (!_usingCustomLayers)
        {
            int teDim = _options.TimestepEmbeddingDimension;

            // Rebuild ALL layers via LayerHelper per TabDDPM architecture
            Layers.Clear();
            _dropoutLayers.Clear();

            var allLayers = LayerHelper<T>.CreateDefaultAutoDiffTabDenoiserLayers(
                inputDim, outputDim, dims, teDim, _options.DropoutRate).ToList();
            Layers.AddRange(allLayers);

            ExtractLayerReferences();
        }
        else
        {
            // Custom layers: only rebuild auxiliary layers as aliases
            var siluAux = new SiLUActivation<T>() as IActivationFunction<T>;
            var identity = new IdentityActivation<T>() as IActivationFunction<T>;

            int teDim = _options.TimestepEmbeddingDimension;
            _timestepProjection = new FullyConnectedLayer<T>(teDim, siluAux);

            int lastDim = Layers.Count > 0 ? GetLayerOutputSize(Layers[^1]) : inputDim;
            _denoiserOutput = new FullyConnectedLayer<T>(outputDim, identity);

            // Add auxiliary layers to Layers for proper registration
            Layers.Add(_timestepProjection);
            Layers.Add(_denoiserOutput);
        }
    }

    /// <summary>
    /// Estimates the output size of a layer by its parameter count.
    /// </summary>
    private static int GetLayerOutputSize(ILayer<T> layer)
    {
        if (layer is FullyConnectedLayer<T> fc)
        {
            // FullyConnectedLayer weights shape is [outputSize, inputSize]
            var weights = fc.GetWeights();
            if (weights is not null && weights.Rank >= 2)
            {
                return weights.Shape[0]; // outputSize is first dimension
            }
        }
        return 1;
    }

    #endregion

    #region Neural Network Methods (GANDALF Pattern)

    /// <summary>
    /// Runs the denoiser forward pass to predict noise from noisy data + timestep embedding.
    /// </summary>
    /// <param name="input">The input tensor (noisy data concatenated with timestep embedding).</param>
    /// <returns>The predicted noise tensor.</returns>
    protected override Tensor<T> PredictCore(Tensor<T> input)
    {
        EnsureSizedForInput(input);
        return PredictNoiseRows(input);
    }

    /// <inheritdoc />
    public override Tensor<T> ForwardForTraining(Tensor<T> input)
    {
        EnsureSizedForInput(input);
        return PredictNoiseRows(input);
    }

    /// <summary>
    /// Deterministic noise prediction treating each row of a [..., width] input as x_t at timestep 0:
    /// [batch, width] in, [batch, width] out, every row independent of the others.
    /// </summary>
    private Tensor<T> PredictNoiseRows(Tensor<T> input)
    {
        var rows = SyntheticTensorOps<T>.AsRows(input, _dataWidth);
        int count = rows.Shape[0];
        var embedding = Tensor<T>.FromVector(CreateTimestepEmbedding(0));
        var embeddingRows = Engine.TensorTile(
            Engine.Reshape(embedding, new[] { 1, embedding.Length }), new[] { count, 1 });
        var output = DenoiserForward(Engine.TensorConcatenate(new[] { rows, embeddingRows }, 1));
        return SyntheticTensorOps<T>.RestoreRows(output, input);
    }

    // UpdateParameters re-sliced the flat vector across Layers by hand -- the base walks
    // exactly the same enumeration, so this said nothing the base does not already say.
    #endregion

    #region ISyntheticTabularGenerator<T> Implementation

    /// <summary>
    /// Fits the AutoDiff-Tab generator to the provided real tabular data.
    /// </summary>
    /// <param name="data">The real data matrix.</param>
    /// <param name="columns">Metadata describing each column.</param>
    /// <param name="epochs">Number of training epochs. When null, the model's published Epochs from its options is used.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This method first searches for the best diffusion configuration
    /// (Phase 1), then trains the model fully with the best settings (Phase 2).
    /// After fitting, call Generate() to create new synthetic rows.
    /// </para>
    /// </remarks>
    public void Fit(Matrix<T> data, IReadOnlyList<ColumnMetadata> columns, int? epochs = null)
    {
        int epochCount = epochs ?? _options.Epochs;
        ValidateFitInputs(data, columns, epochCount);

        _columns = PrepareColumns(data, columns);

        _transformer = new TabularDataTransformer<T>(_options.VGMModes, _random);
        _transformer.Fit(data, _columns);
        _dataWidth = _transformer.TransformedWidth;
        var transformedData = _transformer.Transform(data);

        // Phase 1: Search over configurations
        var bestConfig = SearchConfigurations(transformedData, epochCount, CancellationToken.None);

        // Phase 2: Apply best configuration and train
        _numTimesteps = bestConfig.Timesteps;
        ComputeNoiseSchedule(bestConfig.Schedule, bestConfig.Timesteps);

        int teDim = _options.TimestepEmbeddingDimension;
        int inputDim = _dataWidth + teDim;
        BuildFromConstructionSequence(() => RebuildDenoiserLayers(bestConfig.MLPDims, inputDim, _dataWidth));

        int batchSize = Math.Min(_options.BatchSize, data.Rows);
        T lr = NumOps.FromDouble(_options.LearningRate / batchSize);

        SetTrainingMode(true);
        try
        {
            for (int epoch = 0; epoch < epochCount; epoch++)
            {
                if (!BeginFitEpoch(SearchEpochs() + epoch, SearchEpochs() + epochCount)) break;
                var mixed = MixRows(transformedData, _random);
                for (int b = 0; b < data.Rows; b += batchSize)
                {
                    int end = Math.Min(b + batchSize, data.Rows);
                    RecordBatchLoss(TrainBatch(mixed, b, end, lr), end - b);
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
        int epochCount = epochs ?? _options.Epochs;
        ValidateFitInputs(data, columns, epochCount);

        _columns = PrepareColumns(data, columns);

        await Task.Run(() =>
        {
            ct.ThrowIfCancellationRequested();
            using var cancellation = AiDotNet.Helpers.BuildCancellation.Enter(ct);

            _transformer = new TabularDataTransformer<T>(_options.VGMModes, _random);
            _transformer.Fit(data, _columns);
            _dataWidth = _transformer.TransformedWidth;
            var transformedData = _transformer.Transform(data);

            var bestConfig = SearchConfigurations(transformedData, epochCount, ct);

            _numTimesteps = bestConfig.Timesteps;
            ComputeNoiseSchedule(bestConfig.Schedule, bestConfig.Timesteps);

            int teDim = _options.TimestepEmbeddingDimension;
            int inputDim = _dataWidth + teDim;
            BuildFromConstructionSequence(() => RebuildDenoiserLayers(bestConfig.MLPDims, inputDim, _dataWidth));

            int batchSize = Math.Min(_options.BatchSize, data.Rows);
            T lr = NumOps.FromDouble(_options.LearningRate / batchSize);

            SetTrainingMode(true);
            try
            {
                for (int epoch = 0; epoch < epochCount; epoch++)
                {
                    if (!BeginFitEpoch(SearchEpochs() + epoch, SearchEpochs() + epochCount)) break;
                    ct.ThrowIfCancellationRequested();
                    var mixed = MixRows(transformedData, _random);
                    for (int b = 0; b < data.Rows; b += batchSize)
                    {
                        int end = Math.Min(b + batchSize, data.Rows);
                        RecordBatchLoss(TrainBatch(mixed, b, end, lr), end - b);
                    }
                    EndFitEpoch();
                }
            }
            finally { SetTrainingMode(false); }
        }, ct).ConfigureAwait(false);

        IsFitted = true;
    }

    /// <summary>
    /// Generates new synthetic tabular data rows using the trained diffusion model.
    /// </summary>
    /// <param name="numSamples">The number of synthetic rows to generate.</param>
    /// <param name="conditionColumn">Optional conditioning column indices.</param>
    /// <param name="conditionValue">Optional conditioning values.</param>
    /// <returns>A matrix of synthetic data.</returns>
    public Matrix<T> Generate(int numSamples, Vector<T>? conditionColumn = null, Vector<T>? conditionValue = null)
    {
        if (!IsFitted || _transformer is null || _denoiserOutput is null)
        {
            throw new InvalidOperationException(
                "The generator must be fitted before generating data. Call Fit() first.");
        }

        if (numSamples <= 0)
        {
            throw new ArgumentOutOfRangeException(nameof(numSamples), "Number of samples must be positive.");
        }

        var result = new Matrix<T>(numSamples, _dataWidth);

        for (int i = 0; i < numSamples; i++)
        {
            // Start from pure noise
            var xt = CreateStandardNormalVector(_dataWidth);

            // Reverse diffusion
            for (int t = _numTimesteps - 1; t >= 0; t--)
            {
                var predictedNoise = PredictNoise(xt, t);
                xt = DenoisingStep(xt, predictedNoise, t);
            }

            for (int j = 0; j < _dataWidth; j++)
            {
                result[i, j] = xt[j];
            }
        }

        return _transformer.InverseTransform(result);
    }

    #endregion

    #region Configuration Search

    private record struct DiffusionConfig(int Timesteps, BetaSchedule Schedule, int[] MLPDims, double Loss);

    /// <summary>The epochs of all trials of the search, which come before the epochs of the fit itself.</summary>
    private int SearchEpochs() => Math.Max(0, _options.SearchTrials) * Math.Max(0, _options.TrialEpochs);

    /// <summary>
    /// Tries the candidates and returns the one with the lowest loss. Its epochs count and report like those of the fit, so
    /// a stop or a time limit ends the search too.
    /// </summary>
    private DiffusionConfig SearchConfigurations(Matrix<T> data, int fitEpochs, CancellationToken ct)
    {
        var configs = GenerateCandidateConfigs();
        DiffusionConfig bestConfig = new(
            Math.Min(500, _options.MaxTimesteps), _options.BetaSchedule, _options.MLPDimensions, double.MaxValue);

        for (int trial = 0; trial < configs.Count; trial++)
        {
            var config = configs[trial];
            if (EvaluateConfig(data, config, trial * _options.TrialEpochs, SearchEpochs() + fitEpochs, ct) is not { } loss) break;
            if (loss < bestConfig.Loss)
            {
                bestConfig = config with { Loss = loss };
            }
        }

        return bestConfig;
    }

    private List<DiffusionConfig> GenerateCandidateConfigs()
    {
        var configs = new List<DiffusionConfig>();
        int[] timestepOptions = [100, 250, 500, 1000];
        BetaSchedule[] scheduleOptions =
            [BetaSchedule.Linear, BetaSchedule.ScaledLinear, BetaSchedule.SquaredCosine];

        for (int trial = 0; trial < _options.SearchTrials; trial++)
        {
            int ts = timestepOptions[_random.Next(timestepOptions.Length)];
            ts = Math.Min(ts, _options.MaxTimesteps);
            // Trial 0 is the configured schedule, so a caller who sets BetaSchedule is
            // guaranteed it is evaluated -- the same relationship MLPDimensions already has
            // with the width search below, and MaxTimesteps with the timestep draw above.
            BetaSchedule schedule = trial == 0
                ? _options.BetaSchedule
                : scheduleOptions[_random.Next(scheduleOptions.Length)];

            // Randomly vary MLP dimensions
            int baseWidth = _options.MLPDimensions.Length > 0 ? _options.MLPDimensions[0] : 256;
            int width = baseWidth + (_random.Next(3) - 1) * 64; // +-64
            width = Math.Max(64, width);
            int depth = _options.MLPDimensions.Length + _random.Next(2) - 1;
            depth = Math.Max(1, Math.Min(4, depth));

            var dims = new int[depth];
            for (int i = 0; i < depth; i++) dims[i] = width;

            configs.Add(new DiffusionConfig(ts, schedule, dims, double.MaxValue));
        }

        return configs;
    }

    /// <returns>The loss, or null when the fit was stopped.</returns>
    private double? EvaluateConfig(Matrix<T> data, DiffusionConfig config, int firstEpoch, int plannedEpochs, CancellationToken ct)
    {
        // Quick estimate of a config's quality: build the denoiser for this config,
        // train it for TrialEpochs epochs and return the mean loss over the rows of the
        // last one. Uses the same TrainBatch path as full training so the
        // denoiser input dims (data width + timestep embedding) always line up.
        ComputeNoiseSchedule(config.Schedule, config.Timesteps);
        _numTimesteps = config.Timesteps;
        int teDim = _options.TimestepEmbeddingDimension;
        BuildFromConstructionSequence(() => RebuildDenoiserLayers(config.MLPDims, _dataWidth + teDim, _dataWidth));

        int batchSize = Math.Min(_options.BatchSize, data.Rows);
        T lr = NumOps.FromDouble(_options.LearningRate / Math.Max(1, batchSize));
        // Without a trial epoch there is no loss to compare by.
        double summedLoss = double.PositiveInfinity;

        SetTrainingMode(true);
        try
        {
            for (int epoch = 0; epoch < _options.TrialEpochs; epoch++)
            {
                if (!BeginFitEpoch(firstEpoch + epoch, plannedEpochs)) return null;
                ct.ThrowIfCancellationRequested();
                var mixed = MixRows(data, _random);
                summedLoss = 0;
                _trialBatchLosses.Clear();
                for (int b = 0; b < data.Rows; b += batchSize)
                {
                    int end = Math.Min(b + batchSize, data.Rows);
                    double batchLoss = TrainBatch(mixed, b, end, lr);
                    _trialBatchLosses.Add(batchLoss);
                    summedLoss += batchLoss;
                }
                // The next trial starts over with other weights and noise, so its loss does not continue this one's.
                EndFitEpoch(trainsRowMaker: false);
            }
        }
        finally { SetTrainingMode(false); }

        double loss = summedLoss / data.Rows;
        return (double.IsNaN(loss) || double.IsInfinity(loss)) ? double.MaxValue : loss;
    }

    #endregion

    #region Noise Schedule

    private void ComputeNoiseSchedule(BetaSchedule schedule, int timesteps)
    {
        var betasD = new double[timesteps];
        var alphasD = new double[timesteps];
        var alphasCumprodD = new double[timesteps];

        switch (schedule)
        {
            case BetaSchedule.SquaredCosine:
                // Nichol & Dhariwal 2021, Eq. 17.
                double s = 0.008;
                for (int t = 0; t < timesteps; t++)
                {
                    double t1 = (double)t / timesteps;
                    double t2 = (double)(t + 1) / timesteps;
                    double alpha1 = Math.Cos((t1 + s) / (1 + s) * Math.PI / 2);
                    double alpha2 = Math.Cos((t2 + s) / (1 + s) * Math.PI / 2);
                    betasD[t] = Math.Min(Math.Max(1.0 - (alpha2 * alpha2) / (alpha1 * alpha1), 1e-4), 0.999);
                }

                break;

            case BetaSchedule.ScaledLinear:
                // Latent-diffusion's variant: linear in sqrt(beta), so beta is the square.
                for (int t = 0; t < timesteps; t++)
                {
                    double interpolated = Math.Sqrt(_options.BetaStart)
                        + (Math.Sqrt(_options.BetaEnd) - Math.Sqrt(_options.BetaStart))
                          * t / Math.Max(timesteps - 1, 1);
                    betasD[t] = interpolated * interpolated;
                }

                break;

            case BetaSchedule.Linear:
            default:
                for (int t = 0; t < timesteps; t++)
                {
                    betasD[t] = _options.BetaStart
                        + (_options.BetaEnd - _options.BetaStart) * t / Math.Max(timesteps - 1, 1);
                }

                break;
        }

        double cumprod = 1.0;
        for (int t = 0; t < timesteps; t++)
        {
            alphasD[t] = 1.0 - betasD[t];
            cumprod *= alphasD[t];
            alphasCumprodD[t] = cumprod;
        }

        _betas = new Vector<T>(betasD.Select(v => NumOps.FromDouble(v)));
        _alphas = new Vector<T>(alphasD.Select(v => NumOps.FromDouble(v)));
        _alphasCumprod = new Vector<T>(alphasCumprodD.Select(v => NumOps.FromDouble(v)));
    }

    #endregion

    #region Training

    private void RecordBatchLoss(double summedLoss, int rows) => RecordFitLoss(NumOps.FromDouble(summedLoss / rows), rows);

    /// <summary>x_t = sqrt(alpha_bar_t) x_0 + sqrt(1 - alpha_bar_t) noise, computed in double and then rounded once.</summary>
    private Vector<T> AddNoise(Vector<T> clean, Vector<T> noise, int t)
    {
        double kept = NumOps.ToDouble((_alphasCumprod ?? throw new InvalidOperationException("Noise schedule not computed."))[t]);
        return Engine.TensorAdd(
            Engine.TensorMultiplyScalar(VectorToTensor(clean).Cast<double>(), Math.Sqrt(kept)),
            Engine.TensorMultiplyScalar(VectorToTensor(noise).Cast<double>(), Math.Sqrt(1.0 - kept))).Cast<T>().ToVector();
    }

    /// <summary>
    /// One optimizer step on the mean loss of the given rows, each with its own timestep and noise. Returns the sum of the
    /// losses of the rows, on the fused plan as on the eager step.
    /// </summary>
    /// <remarks>
    /// The denoising objective (Ho et al. 2020) is an expectation over rows, steps and noise. A step per row follows its one
    /// draw, so the learned shares and means then depend on which rows came last.
    /// </remarks>
    private double TrainBatch(Matrix<T> data, int startRow, int endRow, T lr)
    {
        if (_alphasCumprod is null) throw new InvalidOperationException("Noise schedule not computed.");
        if (endRow <= startRow) return 0;

        int rows = endRow - startRow;
        var inputs = new List<Tensor<T>>(rows);
        var noises = new List<Vector<T>>(rows);
        for (int row = startRow; row < endRow; row++)
        {
            int t = _random.Next(_numTimesteps);
            var noise = CreateStandardNormalVector(_dataWidth);
            inputs.Add(BuildDenoiserInput(AddNoise(GetRow(data, row), noise, t), t));
            noises.Add(noise);
        }

        var slots = new[]
        {
            SyntheticTensorOps<T>.StackRows(inputs, SyntheticTensorOps<T>.FeatureCount(inputs[0])),
            SyntheticTensorOps<T>.StackRows(noises, _dataWidth),
        };
        var denoiserLayers = BuildDenoiserLayerList();
        Tensor<T> Denoise(IReadOnlyList<Tensor<T>> s) => DenoiserForward(s[0]);
        Tensor<T> MeanLoss(Tensor<T> estimate, IReadOnlyList<Tensor<T>> s) => Engine.TensorMultiplyScalar(
            ReduceToScalar(Engine.TensorSquare(Engine.TensorSubtract(estimate, s[1]))), NumOps.FromDouble(1.0 / rows));

        // The fused step resolves lazily created weights itself, so it is tried from the first batch: an eager first
        // step would leave its optimizer moments behind when the plan takes over.
        if (NeuralNetworkBase<T>.TryMapToFusedOptimizerConfig(_optimizer, out _))
        {
            var fusedStep = _fusedMultiSlotStep ??= new AiDotNet.Training.MultiSlotFusedStep<T>(this);
            if (fusedStep.TryStep(
                    parameterProvider: () => Training.TapeTrainingStep<T>.CollectParameters(denoiserLayers).ToArray(),
                    zeroGradAction: null,
                    freshSlotData: slots,
                    forward: Denoise,
                    computeLoss: MeanLoss,
                    optimizer: _optimizer,
                    out T fusedLoss))
            {
                return NumOps.ToDouble(fusedLoss) * rows;
            }
        }

        // The fused path declined: the same objective on the shared eager step.
        LastLoss = Training.TapeTrainingStepper<T>.EagerObjectiveStep(
            () => Training.TapeTrainingStep<T>.CollectParameters(denoiserLayers),
            () => MeanLoss(Denoise(slots), slots),
            _optimizer);
        return NumOps.ToDouble(GetLastLoss()) * rows;
    }

    #endregion

    #region Denoising

    private Vector<T> PredictNoise(Vector<T> xt, int t)
    {
        var pred = DenoiserForward(BuildDenoiserInput(xt, t));
        return TensorToVector(pred, _dataWidth);
    }

    private Vector<T> CreateTimestepEmbedding(int t)
    {
        int dim = _options.TimestepEmbeddingDimension;
        var embedding = SyntheticTensorOps<T>.SinusoidalTimestepEmbedding(t, dim);

        if (_timestepProjection is not null)
        {
            var tensor = _timestepProjection.Forward(VectorToTensor(embedding));
            return TensorToVector(tensor, dim);
        }

        return embedding;
    }

    private Vector<T> DenoisingStep(Vector<T> xt, Vector<T> predictedNoise, int t)
    {
        double alphaT = NumOps.ToDouble((_alphas ?? throw new InvalidOperationException("Noise schedule not computed."))[t]);
        double alphaBarT = NumOps.ToDouble((_alphasCumprod ?? throw new InvalidOperationException("Noise schedule not computed."))[t]);
        double betaT = NumOps.ToDouble((_betas ?? throw new InvalidOperationException("Noise schedule not computed."))[t]);

        var result = new Vector<T>(_dataWidth);
        double coeff1 = 1.0 / Math.Sqrt(alphaT);
        double coeff2 = betaT / Math.Sqrt(1.0 - alphaBarT);

        for (int j = 0; j < _dataWidth; j++)
        {
            double mean = coeff1 * (NumOps.ToDouble(xt[j]) - coeff2 * NumOps.ToDouble(predictedNoise[j]));

            if (t > 0)
            {
                double sigma = Math.Sqrt(betaT);
                mean += sigma * NumOps.ToDouble(SampleStandardNormal());
            }

            result[j] = NumOps.FromDouble(mean);
        }

        return result;
    }

    #endregion

    #region Gradient Safety Utilities

    /// <summary>
    /// Applies NaN sanitization and gradient norm clipping in a single operation.
    /// </summary>

    #endregion

    #region Serialization and Model Metadata (GANDALF Pattern)

    /// <inheritdoc/>
    public override ModelMetadata<T> GetModelMetadata()
    {
        return new ModelMetadata<T>
        {
            AdditionalInfo = new Dictionary<string, object>
            {
                { "SearchTrials", _options.SearchTrials },
                { "MaxTimesteps", _options.MaxTimesteps },
                { "MLPDimensions", _options.MLPDimensions },
                { "BatchSize", _options.BatchSize },
                { "ActiveTimesteps", _numTimesteps },
                { "DenoiserLayerCount", Layers.Count },
                { "DenoiserLayerTypes", Layers.Select(l => l.GetType().Name).ToArray() }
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

}
