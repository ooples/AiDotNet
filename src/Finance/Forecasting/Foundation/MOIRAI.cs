using AiDotNet.LearningRateSchedulers;
using System.IO;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Finance.Interfaces;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.LossFunctions;
using AiDotNet.Models;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.Helpers;
using Microsoft.ML.OnnxRuntime;
using OnnxTensors = Microsoft.ML.OnnxRuntime.Tensors;

using AiDotNet.Finance.Base;
namespace AiDotNet.Finance.Forecasting.Foundation;

/// <summary>
/// MOIRAI (Masked EncOder-based UnIveRsAl TIme Series Foundation Model) implementation.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (typically double or float).</typeparam>
/// <remarks>
/// <para>
/// MOIRAI is Salesforce's universal time series foundation model that uses multi-scale
/// patching and masked encoder training for any-to-any forecasting. It can handle
/// different time series frequencies and domains without fine-tuning.
/// </para>
/// <para><b>For Beginners:</b> MOIRAI is designed to be truly universal:
///
/// <b>Multi-Scale Patching:</b>
/// Unlike single-patch models, MOIRAI uses multiple patch sizes simultaneously:
/// - Small patches (8 steps): Capture fine-grained, high-frequency patterns
/// - Medium patches (16, 32): Balance detail and context
/// - Large patches (64+): Capture long-term trends and seasonality
///
/// <b>Masked Encoder Architecture:</b>
/// During training, random patches are masked and the model learns to predict them.
/// This is similar to BERT's masked language modeling but for time series.
///
/// <b>Mixture of Distributions:</b>
/// For probabilistic forecasting, MOIRAI outputs a mixture of Gaussian distributions,
/// allowing it to model complex, multi-modal forecast uncertainties.
///
/// <b>Any-to-Any Forecasting:</b>
/// The same model can predict any horizon from any context length, making it
/// flexible for different forecasting scenarios.
/// </para>
/// <para>
/// <b>Reference:</b> Woo et al., "Unified Training of Universal Time Series Forecasting Transformers", 2024.
/// https://arxiv.org/abs/2402.02592
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Create a MOIRAI universal time series foundation model
/// // Multi-scale patching and masked encoder for any-to-any forecasting across domains
/// var architecture = new NeuralNetworkArchitecture&lt;double&gt;(
///     inputType: InputType.OneDimensional,
///     taskType: NeuralNetworkTaskType.Regression,
///     inputHeight: 512, inputWidth: 1, inputDepth: 1, outputSize: 24);
///
/// // Training mode with multi-scale masked encoder
/// var model = new MOIRAI&lt;double&gt;(architecture);
///
/// // ONNX inference mode with pre-trained model
/// var onnxModel = new MOIRAI&lt;double&gt;(architecture, "moirai_base.onnx");
/// </code>
/// </example>
[ModelDomain(ModelDomain.Finance)]
[ModelDomain(ModelDomain.TimeSeries)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelCategory(ModelCategory.Transformer)]
[ModelCategory(ModelCategory.FoundationModel)]
[ModelTask(ModelTask.Forecasting)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("Unified Training of Universal Time Series Forecasting Transformers", "https://arxiv.org/abs/2402.02592", Year = 2024, Authors = "Gerald Woo, Chenghao Liu, Akshat Kumar, Caiming Xiong, Silvio Savarese, Doyen Sahoo")]
[PaperOptimizer(OptimizerKind.AdamW, LearningRate = 1e-3, Beta1 = 0.9, Beta2 = 0.98,
                WeightDecay = 0.1, ReferenceBatchSize = 256, WarmupSteps = 10000,
                MinLearningRate = 0,
                Schedule = LearningRateSchedulerType.CosineAnnealing,
                Source = "Woo et al. 2024, Sec. 5: AdamW with a learning rate of 1e-3, weight decay "
                        + "1e-1, beta1 0.9 and beta2 0.98, warming up over the first 10,000 steps and "
                        + "cosine annealing thereafter, at a batch size of 256.")]
public partial class MOIRAI<T> : TimeSeriesFoundationModelBase<T>
{
    #region Execution Mode

    /// <summary>
    /// Indicates whether the model is running in native mode (true) or ONNX mode (false).
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> MOIRAI supports two execution modes:
    /// - Native mode: Full training and inference with gradients
    /// - ONNX mode: Inference-only using pretrained ONNX models
    /// </para>
    /// </remarks>
    private readonly bool _useNativeMode;

    #endregion

    
    #region Native Mode Fields

    /// <summary>
    /// Reference to the multi-scale embedding layer.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> The embedding layer converts multi-scale patches
    /// into a unified hidden representation that the transformer can process.
    /// </para>
    /// </remarks>
    private DenseLayer<T>? _embeddingLayer;

    /// <summary>
    /// References to the transformer attention layers.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> Each attention layer allows patches at different
    /// scales to exchange information, learning cross-scale dependencies.
    /// </para>
    /// </remarks>
    private List<MultiHeadAttentionLayer<T>>? _attentionLayers;

    /// <summary>
    /// Reference to the distribution output head.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> The output head produces mixture distribution
    /// parameters (weights, means, variances) for probabilistic forecasting.
    /// </para>
    /// </remarks>
    private DenseLayer<T>? _outputHead;

    #endregion

    #region Shared Fields

    /// <summary>
    /// The optimizer used for training the model.
    /// </summary>
    private readonly IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> _optimizer;

    private readonly ILossFunction<T> _lossFunction;

    /// <summary>Whether the caller passed a loss, which is then added to the published one.</summary>
    private readonly bool _hasCustomLoss;
    private readonly MOIRAIOptions<T> _options;

    /// <summary>
    /// Context length for the input sequence.
    /// </summary>
    private int _contextLength;

    /// <summary>
    /// Forecast horizon for predictions.
    /// </summary>
    private int _forecastHorizon;

    /// <summary>
    /// Patch sizes for multi-scale patching.
    /// </summary>
    private int[] _patchSizes;

    /// <summary>
    /// Hidden dimension of the transformer.
    /// </summary>
    private int _hiddenDimension;

    /// <summary>
    /// Number of transformer layers.
    /// </summary>
    private int _numLayers;

    /// <summary>
    /// Number of attention heads.
    /// </summary>
    private int _numHeads;

    /// <summary>
    /// Intermediate size for FFN.
    /// </summary>
    private int _intermediateSize;

    /// <summary>Student-t, a normal of fixed narrow scale, negative binomial and log-normal, as published.</summary>
    private const int MixtureComponents = 4;

    /// <summary>Weights (4), Student-t (3), fixed-scale normal (1), negative binomial (2) and log-normal (2).</summary>
    private const int MixtureParameters = 12;

    /// <summary>The published scale of the narrow normal component.</summary>
    private const double FixedNormalScale = 1e-3;

    /// <summary>Samples per forecast step behind the mixture's quantiles; its distribution has no closed-form inverse.</summary>
    private const int QuantileSamples = 1000;

    /// <summary>
    /// Dropout rate.
    /// </summary>
    private double _dropout;

    /// <summary>
    /// Mask ratio for training.
    /// </summary>
    private double _maskRatio;

    /// <summary>
    /// Number of input features.
    /// </summary>
    private int _numFeatures;

    /// <summary>
    /// Total number of patches across all scales.
    /// </summary>
    private int _totalPatches;

    /// <summary>
    /// Per-call counter that varies the masked-encoder pattern across training steps while keeping
    /// the sequence reproducible. See <see cref="ApplyRandomMasking"/>.
    /// </summary>
    private int _maskStepCounter;

    /// <summary>
    /// Model size variant.
    /// </summary>
    private FoundationModelSize _modelSize;

    // Moirai 2.0 fields
    private bool _useDecoderOnly;
    private int _numQuantiles;
    private int _multiTokenSteps;
    private int _v2PatchSize;

    #endregion

    #region IForecastingModel Properties

    /// <inheritdoc/>
    public override int SequenceLength => _contextLength;

    /// <inheritdoc/>
    public override int PredictionHorizon => _forecastHorizon;

    /// <inheritdoc/>
    public override int NumFeatures => _numFeatures;

    /// <inheritdoc/>
    public override int PatchSize => _patchSizes[0];

    /// <inheritdoc/>
    public override int Stride => _patchSizes[0];

    /// <inheritdoc/>
    public override bool IsChannelIndependent => true;

    /// <inheritdoc/>
    public override bool UseNativeMode => _useNativeMode;

    /// <summary>The published size this model is configured as.</summary>
    public FoundationModelSize ModelSize => _modelSize;

    /// <inheritdoc/>
    public override int MaxContextLength => _contextLength;

    /// <inheritdoc/>
    public override int MaxPredictionHorizon => _forecastHorizon;

    /// <summary>
    /// Gets the number of mixture components for distribution output.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> More mixture components can model more complex
    /// distributions but require more computation.
    /// </para>
    /// </remarks>
    public int NumMixtures => MixtureComponents;

    /// <summary>
    /// Gets the array of patch sizes used for multi-scale patching.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> MOIRAI uses multiple patch sizes to capture
    /// patterns at different time scales.
    /// </para>
    /// </remarks>
    public int[] PatchSizes => _patchSizes;

    #endregion

    #region Constructors

    /// <summary>
    /// Initializes a new instance using an ONNX pretrained model.
    /// </summary>
    /// <param name="architecture">The neural network architecture configuration.</param>
    /// <param name="onnxModelPath">Path to the ONNX model file.</param>
    /// <param name="options">Configuration options for MOIRAI.</param>
    /// <param name="optimizer">Optional optimizer for fine-tuning.</param>
    /// <param name="lossFunction">Optional custom loss function.</param>
    /// <exception cref="ArgumentException">Thrown when onnxModelPath is null or empty.</exception>
    /// <exception cref="FileNotFoundException">Thrown when ONNX model file doesn't exist.</exception>
    /// <remarks>
    /// <para><b>For Beginners:</b> Use this constructor to load a pretrained MOIRAI model
    /// for fast inference. The model uses multi-scale patching for universal forecasting.
    /// </para>
    /// </remarks>
    public MOIRAI(
        NeuralNetworkArchitecture<T> architecture,
        string onnxModelPath,
        MOIRAIOptions<T>? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null)
        : base(architecture, lossFunction ?? new MeanSquaredErrorLoss<T>(), 1.0)
    {
        if (string.IsNullOrWhiteSpace(onnxModelPath))
            throw new ArgumentException("ONNX model path cannot be null or empty.", nameof(onnxModelPath));
        if (!File.Exists(onnxModelPath))
            throw new FileNotFoundException($"ONNX model not found: {onnxModelPath}");

        options ??= new MOIRAIOptions<T>();
        _options = options;
        Options = _options;

        _useNativeMode = false;
        OnnxModelPath = onnxModelPath;
        OnnxSession = new InferenceSession(onnxModelPath);

        _optimizer = optimizer
    ?? CreateRecipeOptimizer();
        _lossFunction = lossFunction ?? new MeanSquaredErrorLoss<T>();
        _hasCustomLoss = lossFunction is not null;

        _contextLength = options.ContextLength;
        _forecastHorizon = options.ForecastHorizon;
        _patchSizes = options.PatchSizes;
        _hiddenDimension = options.HiddenDimension;
        _numLayers = options.NumLayers;
        _numHeads = options.NumHeads;
        _intermediateSize = options.IntermediateSize;
        _dropout = options.DropoutRate;
        _maskRatio = options.MaskRatio;
        _numFeatures = 1;
        _modelSize = options.ModelSize;
        _useDecoderOnly = options.UseDecoderOnly;
        _numQuantiles = options.NumQuantiles;
        _multiTokenSteps = options.MultiTokenSteps;
        _v2PatchSize = options.PatchSize;

        // Calculate total patches
        _totalPatches = 0;
        if (_useDecoderOnly)
        {
            // Moirai 2.0: single unified patch size
            _totalPatches = _contextLength / Math.Max(1, _v2PatchSize);
        }
        else
        {
            foreach (var patchSize in _patchSizes)
            {
                _totalPatches += _contextLength / Math.Max(1, patchSize);
            }
        }

        InitializeLayers();
    }

    /// <summary>
    /// Initializes a new instance in native mode for training.
    /// </summary>
    /// <param name="architecture">The neural network architecture configuration.</param>
    /// <param name="options">Configuration options for MOIRAI.</param>
    /// <param name="optimizer">Optional optimizer.</param>
    /// <param name="lossFunction">Optional custom loss function.</param>
    /// <exception cref="ArgumentNullException">Thrown when architecture is null.</exception>
    /// <remarks>
    /// <para><b>For Beginners:</b> Use this constructor to train MOIRAI from scratch
    /// or fine-tune on your specific time series data.
    /// </para>
    /// </remarks>
    public MOIRAI(NeuralNetworkArchitecture<T> architecture,
        MOIRAIOptions<T>? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null)
        : base(architecture, lossFunction ?? new MeanSquaredErrorLoss<T>(), 1.0)
    {
        options ??= new MOIRAIOptions<T>();
        _options = options;
        Options = _options;

        _useNativeMode = true;

        // The paper recipe (Woo et al. 2024, Sec. 5): AdamW at 1e-3, betas 0.9/0.98, weight decay 0.1,
        // warmup then cosine, built from the [PaperOptimizer] declaration as the ONNX constructor already
        // does. This replaces a hand-built Adam pinned at 1e-6 with no schedule attached: its comment said
        // the schedule would ramp to 1e-3, but nothing ramped it, so the model barely trained (parameters
        // moved ~1e-4 in 20 steps and memorization stayed flat). The explosion that workaround guarded
        // against no longer reproduces: at 1e-3 the training loss falls 0.93 -> 0.55 over 20 steps.
        _optimizer = optimizer
            ?? CreateRecipeOptimizer();
        // Wire into the base train-optimizer slot so TrainWithTape uses our
        // configured Adam (initial lr=1e-6, ramping toward the paper's
        // headline lr=1e-3), not the framework default.
        SetBaseTrainOptimizer(_optimizer);
        _lossFunction = lossFunction ?? new MeanSquaredErrorLoss<T>();
        _hasCustomLoss = lossFunction is not null;
        // Wire the loss into the base slot too. _lossFunction was assigned in both constructors
        // and never read, so a caller-supplied lossFunction was silently discarded and training
        // always used the framework default — the same dead-field shape as the optimizer above,
        // which IS wired. (This does not change the default objective: the fallback here and the
        // base default are both mean squared error.)
        SetLossFunction(_lossFunction);

        _contextLength = options.ContextLength;
        _forecastHorizon = options.ForecastHorizon;
        _patchSizes = options.PatchSizes;
        _hiddenDimension = options.HiddenDimension;
        _numLayers = options.NumLayers;
        _numHeads = options.NumHeads;
        _intermediateSize = options.IntermediateSize;
        _dropout = options.DropoutRate;
        _maskRatio = options.MaskRatio;
        _numFeatures = (options ??= new MOIRAIOptions<T>()).NumFeatures;
        _modelSize = options.ModelSize;
        _useDecoderOnly = options.UseDecoderOnly;
        _numQuantiles = options.NumQuantiles;
        _multiTokenSteps = options.MultiTokenSteps;
        _v2PatchSize = options.PatchSize;

        // Calculate total patches
        _totalPatches = 0;
        if (_useDecoderOnly)
        {
            _totalPatches = _contextLength / Math.Max(1, _v2PatchSize);
        }
        else
        {
            foreach (var patchSize in _patchSizes)
            {
                _totalPatches += _contextLength / Math.Max(1, patchSize);
            }
        }

        InitializeLayers();
    }

    #endregion

    #region Initialization

    /// <summary>
    /// Initializes the model layers based on configuration.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> This method sets up the multi-scale transformer
    /// architecture with all its components including embedding, attention,
    /// and distribution output layers.
    /// </para>
    /// </remarks>
    protected override void InitializeLayers()
    {
        if (_numQuantiles < 1)
            throw new ArgumentException("MOIRAI needs at least one quantile level.", nameof(MOIRAIOptions<T>.NumQuantiles));
        if (Architecture.Layers is not null && Architecture.Layers.Count > 0)
        {
            Layers.AddRange(Architecture.Layers);
            ValidateCustomLayersWithOwnershipRollback(Layers);
        }
        else if (_useNativeMode)
        {
            Layers.AddRange(LayerHelper<T>.CreateDefaultMOIRAILayers(
                _contextLength, _forecastHorizon, _numFeatures,
                _patchSizes, _hiddenDimension, _numLayers, _numHeads,
                _intermediateSize, MixtureComponents, _dropout));
            // The default head has the mixture's 12 outputs; Moirai 2.0 has one per quantile level.
            if (_useDecoderOnly)
                Layers[Layers.Count - 1] = new FeedForwardLayer<T>(_numQuantiles, (IActivationFunction<T>?)null);

            ExtractLayerReferences();
        }
    }

    /// <summary>
    /// Extracts references to key layers for efficient access during forward/backward pass.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> After creating all layers, we keep direct references
    /// to important ones so we can access them quickly during computation.
    /// </para>
    /// </remarks>
    private void ExtractLayerReferences()
    {
        _embeddingLayer = Layers.OfType<DenseLayer<T>>().FirstOrDefault();
        _attentionLayers = Layers.OfType<MultiHeadAttentionLayer<T>>().ToList();
        _outputHead = Layers.OfType<DenseLayer<T>>().LastOrDefault();
    }

    /// <summary>
    /// Validates that custom layers meet MOIRAI requirements.
    /// </summary>
    /// <param name="layers">The layers to validate.</param>
    /// <remarks>
    /// <para><b>For Beginners:</b> When using custom layers, we ensure they
    /// include the necessary components for multi-scale processing.
    /// </para>
    /// </remarks>
    protected override void ValidateCustomLayers(List<ILayer<T>> layers)
    {
        base.ValidateCustomLayers(layers);

        var attentionCount = layers.OfType<MultiHeadAttentionLayer<T>>().Count();
        if (attentionCount < 1)
        {
            throw new ArgumentException(
                "MOIRAI requires at least one MultiHeadAttentionLayer for cross-scale attention.");
        }
    }

    #endregion

    #region NeuralNetworkBase Overrides

    /// <inheritdoc/>
    public override bool SupportsTraining => _useNativeMode;

    /// <inheritdoc/>
    /// <remarks>
    /// The point forecast in training mode. Training itself uses the loss of the whole distribution
    /// (<see cref="DefineTrainingObjectives"/>).
    /// </remarks>
    protected override Tensor<T> ForwardNativeForTraining(Tensor<T> input) => PointForecast(input);

    /// <inheritdoc/>
    /// <remarks>
    /// The published losses on the target normalized with the context's mean and scale: the pinball loss over the quantile
    /// levels (Moirai 2.0, decoder only) or the negative log-likelihood of the mixture (Moirai 1). A loss passed to the
    /// constructor is added, on the point forecast.
    /// </remarks>
    protected override IReadOnlyList<Training.TrainingObjective<T>>? DefineTrainingObjectives(Tensor<T> input, Tensor<T> target)
    {
        // A target of another shape gets the standard step and its error.
        if (!_useNativeMode || target.Length != SeriesCount(input) * _forecastHorizon) return null;
        var context = _useDecoderOnly ? input : ApplyRandomMasking(input);
        return new[]
        {
            new Training.TrainingObjective<T>(new[] { context, target }, data => TrainingLoss(data[0], data[1])) { Optimizer = _optimizer }
        };
    }

    private Tensor<T> TrainingLoss(Tensor<T> input, Tensor<T> target)
    {
        var head = HeadOutput(input, out var mean, out var deviation);
        int batch = head.Shape[0];
        var actual = Engine.Reshape(target, new[] { batch, _forecastHorizon });
        var normalized = Normalize(actual, mean, deviation);
        var perEntry = _useDecoderOnly
            ? ForecastQuantiles<T>.PinballLoss(head, normalized, ForecastQuantiles<T>.EvenLevels(_numQuantiles))
            : Engine.TensorNegate(MixtureLogDensity(head, normalized));
        var axes = Enumerable.Range(0, perEntry.Rank).ToArray();
        var loss = Engine.ReduceMean(perEntry, axes, keepDims: false);
        if (!_hasCustomLoss) return loss;

        var point = Engine.Reshape(PointForecast(head, mean, deviation), new[] { batch, _forecastHorizon });
        var custom = LossFunction.ComputeTapeLoss(point, actual);
        return Engine.TensorAdd(custom, Engine.Reshape(loss, custom._shape));
    }

    /// <inheritdoc/>
    /// <remarks>The point forecast, [batch, horizon, 1].</remarks>
    protected override Tensor<T> PredictCore(Tensor<T> input) => Forecast(input, quantiles: null);

    /// <inheritdoc/>
    /// <remarks>The masked-encoder variant trains on a randomly masked context; the decoder-only one on the raw context.</remarks>
    protected override (Tensor<T> Input, Tensor<T>? Target) PrepareTrainingPair(Tensor<T> input, Tensor<T>? target, long draw)
        => (_useDecoderOnly ? input : ApplyRandomMasking(input), target);
    // UpdateParameters restated the base verbatim; ModelBase routes it to SetParameters.
    /// <inheritdoc/>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the MOIRAI model, GetModelMetadata performs a supporting step in the workflow. It keeps the MOIRAI architecture pipeline consistent.
    /// </para>
    /// </remarks>
    public override ModelMetadata<T> GetModelMetadata()
    {
        return new ModelMetadata<T>
        {
            AdditionalInfo = new Dictionary<string, object>
            {
                { "NetworkType", "MOIRAI" },
                { "ContextLength", _contextLength },
                { "ForecastHorizon", _forecastHorizon },
                { "PatchSizes", string.Join(",", _patchSizes) },
                { "TotalPatches", _totalPatches },
                { "HiddenDimension", _hiddenDimension },
                { "NumLayers", _numLayers },
                { "NumHeads", _numHeads },
                { "NumMixtures", MixtureComponents },
                { "ModelSize", _modelSize.ToString() },
                { "UseNativeMode", _useNativeMode },
                { "ParameterCount", GetParameterCount() }
            },
            ModelDataProvider = () => _useNativeMode ? this.Serialize() : Array.Empty<byte>()
        };
    }

    /// <summary>
    /// Writes MOIRAI-specific configuration during serialization.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> Saves all the configuration needed to reconstruct this model.
    /// </para>
    /// </remarks>


    /// <summary>
    /// Reads MOIRAI-specific configuration during deserialization.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> Loads the configuration that was saved during serialization.
    /// </para>
    /// </remarks>


    #endregion

    #region IForecastingModel Implementation

    /// <inheritdoc/>
    /// <remarks>
    /// The point forecast is [batch, horizon, 1]: the median (Moirai 2.0) or the mixture's mean (Moirai 1). Quantiles are
    /// [batch, horizon, levels]: interpolated between the trained levels, or read from samples of the mixture, which are the
    /// same on every call.
    /// </remarks>
    protected override Tensor<T> ForecastCore(Tensor<T> historicalData, double[]? quantiles)
    {
        if (quantiles is not { Length: > 0 }) return PointForecast(historicalData);

        ForecastQuantiles<T>.ValidateLevels(quantiles);
        var head = HeadOutput(historicalData, out var mean, out var deviation);
        var normalized = _useDecoderOnly
            ? ForecastQuantiles<T>.InterpolateTrained(head, quantiles)
            : ForecastQuantiles<T>.OfSamples(SampleMixture(head), quantiles);
        return Denormalize(normalized, mean, deviation);
    }

    /// <inheritdoc/>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the MOIRAI model, AutoregressiveForecast produces predictions from input data. This is the main inference step of the MOIRAI architecture.
    /// </para>
    /// </remarks>
    public override Tensor<T> AutoregressiveForecast(Tensor<T> input, int steps)
    {
        var predictions = new List<Tensor<T>>();
        var currentInput = input;

        int stepsRemaining = steps;
        while (stepsRemaining > 0)
        {
            var prediction = Forecast(currentInput, null);
            predictions.Add(prediction);

            int stepsUsed = Math.Min(_forecastHorizon, stepsRemaining);
            stepsRemaining -= stepsUsed;

            if (stepsRemaining > 0)
            {
                currentInput = ShiftInputWithPredictions(currentInput, prediction, stepsUsed);
            }
        }

        return ConcatenatePredictions(predictions, steps);
    }

    /// <inheritdoc/>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the MOIRAI model, Evaluate performs a supporting step in the workflow. It keeps the MOIRAI architecture pipeline consistent.
    /// </para>
    /// </remarks>
    public override Dictionary<string, T> Evaluate(Tensor<T> predictions, Tensor<T> actuals)
    {
        var metrics = new Dictionary<string, T>();

        var (mse, mae, count) = MeanSquaredAndAbsoluteError(predictions, actuals);

        metrics["MSE"] = mse;
        metrics["MAE"] = mae;
        metrics["RMSE"] = NumOps.Sqrt(mse);

        return metrics;
    }

    /// <inheritdoc/>
    public override Tensor<T> ApplyInstanceNormalization(Tensor<T> input) => NormalizeInstanceReversibly(input, out _, out _);

    /// <inheritdoc/>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the MOIRAI model, GetFinancialMetrics calculates evaluation metrics. This summarizes how the MOIRAI architecture is performing.
    /// </para>
    /// </remarks>
    public override Dictionary<string, T> GetFinancialMetrics()
    {
        T lastLoss = LastLoss is not null ? LastLoss : NumOps.Zero;

        return new Dictionary<string, T>
        {
            ["ContextLength"] = NumOps.FromDouble(_contextLength),
            ["ForecastHorizon"] = NumOps.FromDouble(_forecastHorizon),
            ["TotalPatches"] = NumOps.FromDouble(_totalPatches),
            ["HiddenDimension"] = NumOps.FromDouble(_hiddenDimension),
            ["NumLayers"] = NumOps.FromDouble(_numLayers),
            ["NumMixtures"] = NumOps.FromDouble(MixtureComponents),
            ["LastLoss"] = lastLoss
        };
    }

    #endregion

    #region Forward/Backward Pass

    /// <summary>The number of series: [L] and [L, features] hold one, otherwise the leading dimension counts them.</summary>
    private int SeriesCount(Tensor<T> input)
        => input.Rank == 1 || (input.Rank == 2 && input.Shape[1] == _numFeatures) ? 1 : input.Shape[0];

    /// <summary>
    /// The head's values for every forecast step, [batch, horizon, outputs], before any mapping, with the context's mean and
    /// scale (null for an ONNX graph, which gets the context as it is).
    /// </summary>
    private Tensor<T> HeadOutput(Tensor<T> input, out Vector<T>? mean, out Vector<T>? deviation)
    {
        mean = null;
        deviation = null;
        int outputs = _useDecoderOnly ? _numQuantiles : MixtureParameters;
        int batch = SeriesCount(input);
        Tensor<T> current;
        if (_useNativeMode)
        {
            int steps = input.Length / (batch * _numFeatures);
            current = NormalizeInstanceReversibly(
                Engine.Reshape(input, new[] { batch, steps * _numFeatures }), out mean, out deviation);
            current = Engine.Reshape(current, new[] { batch, steps, _numFeatures });
            foreach (var layer in Layers)
                current = layer.Forward(current);
        }
        else
        {
            current = ForecastOnnx(input);
        }

        if (current.Length == 0 || current.Length % (batch * outputs) != 0)
            throw new InvalidOperationException(
                $"MOIRAI's head produced {current.Length} values; expected {outputs} per position for {batch} series.");

        // Every position has its own distribution. The horizon reads the last ones; a context shorter than the horizon
        // repeats its positions.
        int positions = current.Length / (batch * outputs);
        current = Engine.Reshape(current, new[] { batch, positions, outputs });
        if (positions == _forecastHorizon) return current;
        if (positions > _forecastHorizon)
            return Engine.TensorNarrow(current, 1, positions - _forecastHorizon, _forecastHorizon);
        int repeats = (_forecastHorizon + positions - 1) / positions;
        return Engine.TensorNarrow(Engine.TensorTile(current, new[] { 1, repeats, 1 }), 1, 0, _forecastHorizon);
    }

    private Tensor<T> PointForecast(Tensor<T> input)
    {
        var head = HeadOutput(input, out var mean, out var deviation);
        return PointForecast(head, mean, deviation);
    }

    private Tensor<T> PointForecast(Tensor<T> head, Vector<T>? mean, Vector<T>? deviation)
    {
        // An even number of levels has no 0.5 level, so its median is halfway between the two middle ones.
        var point = _useDecoderOnly
            ? Engine.ReduceMean(
                Engine.TensorNarrow(head, 2, (_numQuantiles - 1) / 2, 2 - _numQuantiles % 2), new[] { 2 }, keepDims: true)
            : MixtureMean(head);
        return Denormalize(point, mean, deviation);
    }

    private Tensor<T> Denormalize(Tensor<T> values, Vector<T>? mean, Vector<T>? deviation)
        => mean is null || deviation is null ? values : DenormalizeInstance(values, mean, deviation);

    private Tensor<T> Normalize(Tensor<T> values, Vector<T>? mean, Vector<T>? deviation)
    {
        if (mean is null || deviation is null) return values;
        var perSeries = new[] { mean.Length, 1 };
        return Engine.TensorDivide(
            Engine.TensorSubtract(values, new Tensor<T>(perSeries, mean)), new Tensor<T>(perSeries, deviation));
    }

    /// <summary>Column <paramref name="index"/> of the mixture parameters, [batch, horizon, 1].</summary>
    private Tensor<T> Column(Tensor<T> head, int index)
        => Engine.TensorNarrow(head, 2, index, 1);

    /// <summary>
    /// The mixture's log-density at [batch, horizon] normalized values. A component whose support excludes a value (the
    /// negative binomial and the log-normal, for values that are not positive) does not contribute there.
    /// </summary>
    private Tensor<T> MixtureLogDensity(Tensor<T> head, Tensor<T> values)
    {
        var value = Engine.Reshape(values, new[] { values.Shape[0], _forecastHorizon, 1 });
        var one = Engine.TensorAddScalar(Engine.TensorMultiplyScalar(value, NumOps.Zero), NumOps.One);
        var excluded = Engine.TensorMultiplyScalar(one, NumOps.FromDouble(-1e9));
        var isPositive = Engine.TensorGreaterThan(value, NumOps.Zero);
        // The densities below are evaluated at 1 where the value is outside their support, so no gradient is undefined.
        var positive = Engine.TensorWhere(isPositive, value, one);

        var components = Engine.TensorConcatenate(new[]
        {
            ForecastQuantiles<T>.StudentTLogDensity(
                value, ForecastQuantiles<T>.DegreesOfFreedom(Column(head, 4)), Column(head, 5),
                ForecastQuantiles<T>.PositiveScale(Column(head, 6))),
            ForecastQuantiles<T>.NormalLogDensity(
                value, Column(head, 7), Engine.TensorMultiplyScalar(one, NumOps.FromDouble(FixedNormalScale))),
            Engine.TensorWhere(isPositive, ForecastQuantiles<T>.NegativeBinomialLogProbability(
                positive, ForecastQuantiles<T>.PositiveScale(Column(head, 8)), Column(head, 9)), excluded),
            Engine.TensorWhere(isPositive, ForecastQuantiles<T>.LogNormalLogDensity(
                positive, Column(head, 10), ForecastQuantiles<T>.PositiveScale(Column(head, 11))), excluded),
        }, 2);
        return ForecastQuantiles<T>.MixtureLogDensity(Engine.TensorNarrow(head, 2, 0, MixtureComponents), components);
    }

    /// <summary>The mixture's mean, [batch, horizon, 1], normalized.</summary>
    private Tensor<T> MixtureMean(Tensor<T> head)
    {
        var logScale = ForecastQuantiles<T>.PositiveScale(Column(head, 11));
        var halfVariance = Engine.TensorMultiplyScalar(Engine.TensorSquare(logScale), NumOps.FromDouble(0.5));
        var means = Engine.TensorConcatenate(new[]
        {
            Column(head, 5),
            Column(head, 7),
            Engine.TensorMultiply(ForecastQuantiles<T>.PositiveScale(Column(head, 8)), Engine.TensorExp(Column(head, 9))),
            Engine.TensorExp(Engine.TensorAdd(Column(head, 10), halfVariance)),
        }, 2);
        var weights = Engine.Softmax(Engine.TensorNarrow(head, 2, 0, MixtureComponents), axis: 2);
        return Engine.ReduceSum(Engine.TensorMultiply(weights, means), new[] { 2 }, keepDims: true);
    }

    /// <summary>[batch, horizon, samples] draws from the mixture, normalized; seeded, so calls agree.</summary>
    private Tensor<T> SampleMixture(Tensor<T> head)
    {
        // The published mappings to positive values, on the whole head at once.
        double[] raw = head.Cast<double>().ToArray();
        double[] positive = ForecastQuantiles<T>.PositiveScale(head).Cast<double>().ToArray();
        int entries = raw.Length / MixtureParameters;
        var samples = new double[entries * QuantileSamples];
        var random = RandomHelper.CreateSeededRandom(_options.Seed ?? Architecture.RandomSeed ?? 0);
        var weights = new double[MixtureComponents];
        for (int entry = 0; entry < entries; entry++)
        {
            int at = entry * MixtureParameters;
            Array.Copy(raw, at, weights, 0, MixtureComponents);
            var studentT = new AiDotNet.Distributions.StudentTDistribution<double>(raw[at + 5], positive[at + 6], 2.0 + positive[at + 4]);
            // This distribution counts failures before r successes, so its probability is PyTorch's 1 - p.
            var negativeBinomial = new AiDotNet.Distributions.NegativeBinomialDistribution<double>(
                positive[at + 8], Math.Max(1e-12, 1.0 / (1.0 + Math.Exp(raw[at + 9]))));
            for (int i = 0; i < QuantileSamples; i++)
                samples[entry * QuantileSamples + i] = ForecastQuantiles<T>.SampleMixture(weights, (component, source) => component switch
                {
                    0 => studentT.Sample(source),
                    1 => raw[at + 7] + FixedNormalScale * source.NextGaussian(),
                    2 => negativeBinomial.Sample(source),
                    _ => Math.Exp(raw[at + 10] + positive[at + 11] * source.NextGaussian()),
                }, random);
        }

        return new Tensor<double>(new[] { head.Shape[0], _forecastHorizon, QuantileSamples }, new Vector<double>(samples)).Cast<T>();
    }

    /// <summary>
    /// Performs ONNX-based inference for forecasting.
    /// </summary>
    /// <param name="input">Input tensor with historical data.</param>
    /// <returns>Forecast tensor with predictions.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> ONNX Runtime provides optimized inference
    /// for pretrained models. This method converts tensors to ONNX format,
    /// runs inference, and converts results back.
    /// </para>
    /// </remarks>
    protected override Tensor<T> ForecastOnnx(Tensor<T> input)
    {
        if (OnnxSession is null)
        {
            throw new InvalidOperationException("ONNX session not initialized.");
        }

        // Convert input to ONNX tensor format
        var inputData = ConvertToFloatArray(input);
        var onnxInput = new OnnxTensors.DenseTensor<float>(inputData, input._shape);

        // Get input name from model
        var inputMeta = OnnxSession.InputMetadata;
        var inputName = inputMeta.Keys.First();

        // Run inference
        var inputs = new List<NamedOnnxValue>
        {
            NamedOnnxValue.CreateFromTensor(inputName, onnxInput)
        };

        using var results = OnnxSession.Run(inputs);
        var outputTensor = results.First().AsTensor<float>();

        // Convert back to our tensor type
        return ConvertFromOnnxTensor(outputTensor);
    }

    #endregion

    #region Model-Specific Processing

    /// <summary>
    /// Applies random masking to input for masked encoder training.
    /// </summary>
    /// <param name="input">Input tensor.</param>
    /// <returns>Masked input tensor.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> During training, we randomly mask some patches
    /// and train the model to predict them. This self-supervised approach
    /// helps the model learn robust representations of time series patterns.
    /// </para>
    /// </remarks>
    private Tensor<T> ApplyRandomMasking(Tensor<T> input)
    {
        var masked = new Tensor<T>(input._shape);
        // Reproducible-but-varying mask per step: seed off the configured seed plus a per-call
        // counter, so the mask sequence is deterministic across runs yet still sweeps different
        // patches so the encoder learns the full masked objective. Mirrors MGTSD's train-step
        // seeding in this same folder.
        //
        // This previously called RandomHelper.CreateSecureRandom(), which is UNSEEDED — so MOIRAI
        // ignored its own Seed option entirely and no training run was reproducible. It also
        // constructed a fresh cryptographic RNG on every Train call. The non-determinism surfaced
        // on the J-M shard as LossStrictlyDecreasesOnMemorizationTask failing (step 1 = 0.088,
        // step 20 = 0.161): the memorization probe trains repeatedly on ONE fixed pair, but a
        // re-randomized mask each step means the model never sees the same input twice, so the
        // loss wanders instead of descending.
        int maskSeed = _options.Seed ?? Architecture?.RandomSeed ?? 12345;
        var rand = RandomHelper.CreateSeededRandom(maskSeed + _maskStepCounter);
        _maskStepCounter++;

        // Copy input data
        input.Data.Span.Slice(0, input.Length).CopyTo(masked.Data.Span);

        // Apply masking based on mask ratio
        int numPatches = _totalPatches;
        int numToMask = (int)(numPatches * _maskRatio);

        var patchIndices = Enumerable.Range(0, numPatches).ToList();
        for (int i = 0; i < numToMask && patchIndices.Count > 0; i++)
        {
            int idx = rand.Next(patchIndices.Count);
            int patchIdx = patchIndices[idx];
            patchIndices.RemoveAt(idx);

            // Mask this patch (set to zero or learned mask token)
            int patchStart = patchIdx * _hiddenDimension;
            for (int j = 0; j < _hiddenDimension && patchStart + j < masked.Length; j++)
            {
                masked.Data.Span[patchStart + j] = NumOps.Zero;
            }
        }

        return masked;
    }

    /// <summary>
    /// Shifts input tensor by appending predictions and removing oldest values.
    /// </summary>
    /// <param name="input">Original input tensor.</param>
    /// <param name="predictions">Predictions to append.</param>
    /// <param name="stepsUsed">Number of prediction steps to use.</param>
    /// <returns>Shifted input tensor.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> For autoregressive forecasting, we need to update
    /// the input with predictions so we can forecast further into the future.
    /// </para>
    /// </remarks>
    protected override Tensor<T> ShiftInputWithPredictions(Tensor<T> input, Tensor<T> predictions, int stepsUsed)
    {
        var result = new Tensor<T>(input._shape);
        int contextLen = _contextLength;

        // Shift old values left
        for (int i = 0; i < contextLen - stepsUsed; i++)
        {
            result.Data.Span[i] = input.Data.Span[i + stepsUsed];
        }

        // Append predictions
        for (int i = 0; i < stepsUsed && i < predictions.Length; i++)
        {
            result.Data.Span[contextLen - stepsUsed + i] = predictions.Data.Span[i];
        }

        return result;
    }

    /// <summary>
    /// Concatenates multiple prediction tensors into a single tensor.
    /// </summary>
    /// <param name="predictions">List of prediction tensors.</param>
    /// <param name="totalSteps">Total number of steps to include.</param>
    /// <returns>Concatenated predictions tensor.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> When doing autoregressive forecasting in chunks,
    /// we need to combine all the predictions into one final result.
    /// </para>
    /// </remarks>
    protected override Tensor<T> ConcatenatePredictions(List<Tensor<T>> predictions, int totalSteps)
    {
        var result = new Tensor<T>(new[] { 1, totalSteps, 1 });
        int position = 0;

        foreach (var pred in predictions)
        {
            int toCopy = Math.Min(pred.Length, totalSteps - position);
            if (toCopy > 0)
            {
                pred.Data.Span.Slice(0, toCopy).CopyTo(result.Data.Span.Slice(position, toCopy));
            }
            position += toCopy;
        }

        return result;
    }

    #endregion

    #region Helper Methods

    /// <summary>
    /// Converts tensor to float array for ONNX compatibility.
    /// </summary>
    /// <param name="tensor">Input tensor.</param>
    /// <returns>Float array.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> ONNX Runtime works with float arrays,
    /// so we need to convert our generic tensor data to floats.
    /// </para>
    /// </remarks>
    private float[] ConvertToFloatArray(Tensor<T> tensor)
    {
        var result = new float[tensor.Length];
        NumOps.ToFloatSpan(tensor.Data.Span.Slice(0, tensor.Length), result.AsSpan(0, tensor.Length));
        return result;
    }

    /// <summary>
    /// Converts ONNX tensor back to our tensor type.
    /// </summary>
    /// <param name="onnxTensor">ONNX tensor.</param>
    /// <returns>Converted tensor.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> After ONNX inference, we convert the results
    /// back to our tensor format for consistent API usage.
    /// </para>
    /// </remarks>
    private Tensor<T> ConvertFromOnnxTensor(OnnxTensors.Tensor<float> onnxTensor)
    {
        var shape = onnxTensor.Dimensions.ToArray();
        var result = new Tensor<T>(shape);

        int i = 0;
        foreach (var val in onnxTensor)
        {
            result.Data.Span[i++] = NumOps.FromDouble(val);
        }

        return result;
    }

    #endregion

    #region IDisposable

    /// <summary>
    /// Releases resources used by the model.
    /// </summary>
    /// <param name="disposing">True if called from Dispose method.</param>
    /// <remarks>
    /// <para><b>For Beginners:</b> This ensures proper cleanup of resources,
    /// especially the ONNX session which uses native memory.
    /// </para>
    /// </remarks>
    protected override void Dispose(bool disposing)
    {
        if (disposing)
        {
            OnnxSession?.Dispose();
        }
        base.Dispose(disposing);
    }

    #endregion
}

