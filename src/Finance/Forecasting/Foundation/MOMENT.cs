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
/// MOMENT (Multi-task Optimization through Masked Encoding for Time series) foundation model.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (typically float or double).</typeparam>
/// <remarks>
/// <para>
/// MOMENT is a family of open time series foundation models from Carnegie Mellon University.
/// It uses a T5-based encoder-only transformer with patch-based input and RevIN to handle
/// five downstream tasks: forecasting, anomaly detection, classification, imputation, and
/// embedding generation — all from a single pretrained backbone.
/// </para>
/// <para>
/// <b>For Beginners:</b> MOMENT is the first true multi-task time series foundation model:
///
/// <b>Architecture Overview:</b>
/// 1. <b>Patch Embedding:</b> Divides the input into fixed-length patches (e.g., 64 steps each)
/// 2. <b>RevIN:</b> Reversible Instance Normalization handles different scales automatically
/// 3. <b>T5 Encoder:</b> A stack of transformer encoder layers processes the patches
/// 4. <b>Task Heads:</b> Separate output heads for each supported task
///
/// <b>Multi-Task Capability:</b>
/// - <b>Forecasting:</b> Linear projection from encoder output to future values
/// - <b>Anomaly Detection:</b> Reconstruction-based — anomalies have high reconstruction error
/// - <b>Classification:</b> Pooled encoder output fed to a classification head
/// - <b>Imputation:</b> Masked patches reconstructed using unmasked context
/// - <b>Embedding:</b> Mean-pooled encoder output serves as the representation
///
/// <b>Key Insight:</b> MOMENT's pretraining uses masked reconstruction (like BERT),
/// which naturally supports all five tasks without task-specific pretraining.
///
/// <b>Model Sizes (MOMENT family):</b>
/// - MOMENT-Small: ~40M parameters
/// - MOMENT-Base: ~385M parameters (default)
/// - MOMENT-Large: ~1B+ parameters
/// </para>
/// <para>
/// <b>Reference:</b> Goswami et al., "MOMENT: A Family of Open Time-Series Foundation Models",
/// ICML 2024. https://arxiv.org/abs/2402.03885
/// </para>
/// <para>
/// <b>Thread Safety:</b> This class is NOT thread-safe. Create separate instances for concurrent usage.
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Create a MOMENT multi-task time series foundation model
/// // Supports forecasting, anomaly detection, classification, imputation, and embedding
/// var architecture = new NeuralNetworkArchitecture&lt;double&gt;(
///     inputType: InputType.OneDimensional,
///     taskType: NeuralNetworkTaskType.Regression,
///     inputHeight: 512, inputWidth: 1, inputDepth: 1, outputSize: 24);
///
/// // Training mode with T5-based encoder and task-specific heads
/// var model = new MOMENT&lt;double&gt;(architecture);
///
/// // ONNX inference mode with pre-trained model
/// var onnxModel = new MOMENT&lt;double&gt;(architecture, "moment_base.onnx");
/// </code>
/// </example>
[ModelDomain(ModelDomain.Finance)]
[ModelDomain(ModelDomain.TimeSeries)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelCategory(ModelCategory.Transformer)]
[ModelCategory(ModelCategory.FoundationModel)]
[ModelTask(ModelTask.Forecasting)]
[ModelTask(ModelTask.AnomalyDetection)]
[ModelTask(ModelTask.Classification)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("MOMENT: A Family of Open Time-Series Foundation Models", "https://arxiv.org/abs/2402.03885", Year = 2024, Authors = "Mononito Goswami, Konrad Szafer, Arjun Choudhry, Yifu Cai, Shuo Li, Artur Dubrawski")]
[PaperOptimizer(OptimizerKind.AdamW, LearningRate = 1e-4, Beta1 = 0.9, Beta2 = 0.999,
                WeightDecay = 0.05, ReferenceBatchSize = 2048, MinLearningRate = 1e-5,
                MaxGradientNorm = 5.0,
                Schedule = LearningRateSchedulerType.CosineAnnealing,
                Source = "Goswami et al. 2024, Sec. 4: Adam with decoupled weight decay of 0.05, beta1 "
                        + "0.9 and beta2 0.999, gradients clipped at 5.0, a batch size of 2048, and a "
                        + "cosine schedule running from an initial learning rate of 1e-4 to a final "
                        + "1e-5. Declared as AdamW because the paper's decay is the decoupled form it "
                        + "cites Loshchilov and Hutter for.")]
public partial class MOMENT<T> : TimeSeriesFoundationModelBase<T>
{
    #region Execution Mode

    /// <summary>
    /// Indicates whether this model uses native layers (true) or ONNX model (false).
    /// </summary>
    private readonly bool _useNativeMode;

    #endregion

    #region Native Mode Fields

    /// <summary>
    /// Reconstruction head for anomaly detection and imputation per Goswami et al. 2024:
    /// Dense(hiddenDim → patchLength) applied per-patch followed by Flatten to
    /// [B, contextLength]. Null when the model's own task is one of the two, because the head then ends
    /// <see cref="NeuralNetworkBase{T}.Layers"/>. Otherwise built eagerly in <see cref="InitializeLayers"/> so its
    /// parameters are part of the model's serialized state (Clone / DeepCopy /
    /// Serialize/Deserialize round-trip through the Layers list) rather than
    /// lazy state that would be silently lost on clone.
    /// </summary>
    private List<ILayer<T>>? _reconstructionHead;

    /// <summary>
    /// Classification heads per Goswami et al. 2024: mean-pool over the patch axis
    /// then Dense(hiddenDim → numClasses). Keyed by <c>numClasses</c> so a single
    /// MOMENT instance can serve multiple class-count requests without silently
    /// reusing the weights of the first-seen numClasses for a different shape. Only for models
    /// whose own task is not classification: that head ends <see cref="NeuralNetworkBase{T}.Layers"/>.
    /// </summary>
    private readonly Dictionary<int, List<ILayer<T>>> _classificationHeads = new();

    #endregion

    #region Shared Fields

    private readonly IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> _optimizer;
    private readonly ILossFunction<T> _lossFunction;
    private readonly MOMENTOptions<T> _options;

    private int _contextLength;
    private int _forecastHorizon;
    private int _patchLength;
    private int _hiddenDimension;
    private int _numLayers;
    private int _numHeads;
    private int _intermediateSize;
    private double _dropout;
    private FoundationModelSize _modelSize;
    private TimeSeriesFoundationModelTask _currentTask;
    private int? _numClasses;
    private int _numFeatures;
    private double _maskRatio;

    /// <summary>How many random masks were drawn.</summary>
    [Scratch]
    private int _maskDraws;

    #endregion

    #region Properties

    /// <inheritdoc/>
    public override int SequenceLength => _contextLength;

    /// <inheritdoc/>
    public override int PredictionHorizon => _forecastHorizon;

    /// <inheritdoc/>
    public override int NumFeatures => _numFeatures;

    /// <inheritdoc/>
    public override int PatchSize => _patchLength;

    /// <inheritdoc/>
    public override int Stride => _patchLength;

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

    /// <inheritdoc/>
    public override TimeSeriesFoundationModelTask CurrentTask => _currentTask;

    /// <inheritdoc/>
    public override IReadOnlyList<TimeSeriesFoundationModelTask> SupportedTasks { get; } = new[]
    {
        TimeSeriesFoundationModelTask.Forecasting,
        TimeSeriesFoundationModelTask.AnomalyDetection,
        TimeSeriesFoundationModelTask.Classification,
        TimeSeriesFoundationModelTask.Imputation,
        TimeSeriesFoundationModelTask.Embedding
    };

    #endregion

    #region Constructors

    /// <summary>
    /// Creates a MOMENT model using a pretrained ONNX model.
    /// </summary>
    /// <param name="architecture">The neural network architecture configuration.</param>
    /// <param name="onnxModelPath">Path to the ONNX model file.</param>
    /// <param name="options">Configuration options for the model.</param>
    /// <param name="optimizer">Optional optimizer for fine-tuning.</param>
    /// <param name="lossFunction">Optional loss function.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Load pretrained MOMENT weights for immediate use on any
    /// of the five supported tasks.
    /// </para>
    /// </remarks>
    public MOMENT(
        NeuralNetworkArchitecture<T> architecture,
        string onnxModelPath,
        MOMENTOptions<T>? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null)
        : base(architecture, lossFunction ?? DefaultTaskLoss(options?.Task ?? TimeSeriesFoundationModelTask.Forecasting), 5.0)
    {
        if (string.IsNullOrWhiteSpace(onnxModelPath))
            throw new ArgumentException("ONNX model path cannot be null or empty.", nameof(onnxModelPath));
        if (!File.Exists(onnxModelPath))
            throw new FileNotFoundException($"ONNX model not found: {onnxModelPath}");

        options ??= new MOMENTOptions<T>();
        _options = options;
        Options = _options;
        ValidateOptions(options);

        _useNativeMode = false;
        OnnxModelPath = onnxModelPath;
        OnnxSession = new InferenceSession(onnxModelPath);

        _optimizer = optimizer
    ?? CreateRecipeOptimizer();
        _lossFunction = lossFunction ?? DefaultTaskLoss(options.Task);

        CopyOptionsToFields(options);
    }

    /// <summary>
    /// Creates a MOMENT model in native mode for training or fine-tuning.
    /// </summary>
    /// <param name="architecture">The neural network architecture configuration.</param>
    /// <param name="options">Configuration options for the model.</param>
    /// <param name="optimizer">Optional optimizer.</param>
    /// <param name="lossFunction">Optional loss function.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Use this for fine-tuning on domain-specific data or training
    /// from scratch (requires significant compute for large variants).
    /// </para>
    /// </remarks>
    public MOMENT(
        NeuralNetworkArchitecture<T> architecture,
        MOMENTOptions<T>? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null)
        : base(architecture, lossFunction ?? DefaultTaskLoss(options?.Task ?? TimeSeriesFoundationModelTask.Forecasting), 5.0)
    {
        options ??= new MOMENTOptions<T>();
        _options = options;
        Options = _options;
        ValidateOptions(options);

        _useNativeMode = true;
        OnnxSession = null;
        OnnxModelPath = null;

        _optimizer = optimizer
    ?? CreateRecipeOptimizer();
        _lossFunction = lossFunction ?? DefaultTaskLoss(options.Task);

        CopyOptionsToFields(options);
        InitializeLayers();
    }

    private void CopyOptionsToFields(MOMENTOptions<T> options)
    {
        _contextLength = options.ContextLength;
        _forecastHorizon = options.ForecastHorizon;
        _patchLength = options.PatchLength;
        _hiddenDimension = options.HiddenDimension;
        _numLayers = options.NumLayers;
        _numHeads = options.NumHeads;
        _intermediateSize = options.IntermediateSize;
        _dropout = options.DropoutRate;
        _modelSize = options.ModelSize;
        _currentTask = options.Task;
        _numClasses = options.NumClasses;
        _numFeatures = options.NumFeatures;
        _maskRatio = options.MaskRatio;
    }

    #endregion

    #region Initialization

    /// <inheritdoc/>
    protected override void InitializeLayers()
    {
        if (Architecture.Layers is not null && Architecture.Layers.Count > 0)
        {
            Layers.AddRange(Architecture.Layers);
            ValidateCustomLayersWithOwnershipRollback(Layers);
        }
        else if (_useNativeMode)
        {
            var layers = LayerHelper<T>.CreateDefaultMOMENTLayers(
                Architecture, _contextLength, _forecastHorizon, _patchLength,
                _hiddenDimension, _numLayers, _numHeads, _intermediateSize,
                _dropout, _numClasses).ToList();
            ApplyTaskHead(layers);
            Layers.AddRange(layers);

            // Heads of other tasks are built now, not on first use, so their weights are part of the model's
            // serialized state and a clone gets the same ones.
            if (!IsReconstructionTask) EnsureReconstructionHead();
            if (_numClasses is { } classes && _currentTask != TimeSeriesFoundationModelTask.Classification)
                GetOrBuildClassificationHead(classes);
        }
    }

    /// <summary>The published code has one reconstruction task, which serves both of these.</summary>
    private bool IsReconstructionTask =>
        _currentTask is TimeSeriesFoundationModelTask.Imputation or TimeSeriesFoundationModelTask.AnomalyDetection;

    /// <summary>Every head is two layers; the embedding task has none (the published head is an identity).</summary>
    private int EncoderLayerCount =>
        _currentTask == TimeSeriesFoundationModelTask.Embedding ? Layers.Count : Math.Max(0, Layers.Count - 2);

    /// <summary>Replaces the forecasting head with the one of the configured task, so training, saving and cloning
    /// follow <see cref="MOMENTOptions{T}.Task"/>.</summary>
    private void ApplyTaskHead(List<ILayer<T>> layers)
    {
        const int headLayers = 2;
        if (_currentTask == TimeSeriesFoundationModelTask.Forecasting)
        {
            // Each feature is forecast on its own row, so the head is one horizon wide whatever the architecture states.
            if (_numFeatures > 1)
                layers[layers.Count - 1] = new DenseLayer<T>(outputSize: _forecastHorizon, activationFunction: null);
            return;
        }

        layers.RemoveRange(layers.Count - headLayers, headLayers);
        if (IsReconstructionTask)
            layers.AddRange(BuildReconstructionHead());
        else if (_currentTask == TimeSeriesFoundationModelTask.Classification)
            layers.AddRange(BuildClassificationHead(
                _numClasses ?? throw new InvalidOperationException("Classification needs NumClasses.")));
    }

    private List<ILayer<T>> BuildReconstructionHead()
        => SizeHead(LayerHelper<T>.CreateMOMENTReconstructionHead(NumPatches, _hiddenDimension, _patchLength),
            _hiddenDimension);

    private List<ILayer<T>> BuildClassificationHead(int numClasses)
        => SizeHead(LayerHelper<T>.CreateMOMENTClassificationHead(NumPatches, _hiddenDimension * _numFeatures, numClasses),
            _hiddenDimension * _numFeatures);

    private int NumPatches => _contextLength / _patchLength;

    /// <summary>
    /// Gives a head's projection its input width. The shape walk sees the encoder's width per feature, but the
    /// classification head reads all features joined, and heads outside Layers are not in that walk at all.
    /// </summary>
    private List<ILayer<T>> SizeHead(IEnumerable<ILayer<T>> layers, int width)
    {
        var head = layers.ToList();
        foreach (var dense in head.OfType<DenseLayer<T>>())
            dense.ResolveShapesOnly(new[] { 1, NumPatches, width });
        return head;
    }

    private void EnsureReconstructionHead()
    {
        if (_reconstructionHead is not null) return;
        _reconstructionHead = BuildReconstructionHead();
    }

    /// <summary>
    /// Returns the classification head for the given class count, building it on
    /// demand. Cache keyed on <c>numClasses</c> so each label-space gets its own
    /// head instead of silently reusing the first one.
    /// </summary>
    private List<ILayer<T>> GetOrBuildClassificationHead(int numClasses)
    {
        if (numClasses < 1) throw new ArgumentOutOfRangeException(nameof(numClasses));
        if (!_classificationHeads.TryGetValue(numClasses, out var head))
        {
            head = BuildClassificationHead(numClasses);
            _classificationHeads[numClasses] = head;
        }
        return head;
    }

    /// <inheritdoc/>
    protected override void ValidateCustomLayers(List<ILayer<T>> layers)
    {
        base.ValidateCustomLayers(layers);
        if (layers.Count < 4)
        {
            throw new ArgumentException(
                "MOMENT requires at least 4 layers (patch embed, transformer, norm, forecast head).",
                nameof(layers));
        }
    }

    private static void ValidateOptions(MOMENTOptions<T> options)
    {
        var errors = new List<string>();

        if (options.ContextLength < 1)
            errors.Add("ContextLength must be at least 1.");
        if (options.NumFeatures < 1)
            errors.Add("NumFeatures must be at least 1.");
        if (options.ForecastHorizon < 1)
            errors.Add("ForecastHorizon must be at least 1.");
        if (options.PatchLength < 1)
            errors.Add("PatchLength must be at least 1.");
        if (options.ContextLength % options.PatchLength != 0)
            errors.Add("ContextLength must be divisible by PatchLength.");
        if (options.HiddenDimension < 1)
            errors.Add("HiddenDimension must be at least 1.");
        if (options.NumLayers < 1)
            errors.Add("NumLayers must be at least 1.");
        if (options.NumHeads < 1)
            errors.Add("NumHeads must be at least 1.");
        if (options.HiddenDimension % options.NumHeads != 0)
            errors.Add("HiddenDimension must be divisible by NumHeads.");
        if (options.IntermediateSize < 1)
            errors.Add("IntermediateSize must be at least 1.");
        if (options.DropoutRate < 0 || options.DropoutRate >= 1)
            errors.Add("DropoutRate must be between 0 and 1 (exclusive).");
        if (options.MaskRatio < 0 || options.MaskRatio >= 1)
            errors.Add("MaskRatio must be between 0 and 1 (exclusive).");
        if (options.Task == TimeSeriesFoundationModelTask.Classification && (options.NumClasses == null || options.NumClasses < 2))
            errors.Add("NumClasses must be at least 2 when using classification task.");

        if (errors.Count > 0)
            throw new ArgumentException($"Invalid MOMENT options: {string.Join(", ", errors)}");
    }

    #endregion

    #region NeuralNetworkBase Overrides

    /// <inheritdoc/>
    public override bool SupportsTraining => _useNativeMode;

    /// <inheritdoc/>
    protected override Tensor<T> PredictCore(Tensor<T> input)
    {
        return _useNativeMode ? ForwardNative(input) : ForecastOnnx(input);
    }

    // UpdateParameters was an empty override, silently dropping every restore. The base
    // distributes the vector over the declared enumeration.
    /// <inheritdoc/>
    public override ModelMetadata<T> GetModelMetadata()
    {
        return new ModelMetadata<T>
        {
            AdditionalInfo = new Dictionary<string, object>
            {
                { "NetworkType", "MOMENT" },
                { "ContextLength", _contextLength },
                { "ForecastHorizon", _forecastHorizon },
                { "PatchLength", _patchLength },
                { "HiddenDimension", _hiddenDimension },
                { "NumLayers", _numLayers },
                { "NumHeads", _numHeads },
                { "IntermediateSize", _intermediateSize },
                { "ModelSize", _modelSize.ToString() },
                { "CurrentTask", _currentTask.ToString() },
                { "NumFeatures", _numFeatures },
                { "UseNativeMode", _useNativeMode },
                { "ParameterCount", GetParameterCount() }
            },
            ModelDataProvider = () => _useNativeMode ? this.Serialize() : Array.Empty<byte>()
        };
    }

    /// <inheritdoc/>


    /// <inheritdoc/>


    #endregion

    #region IForecastingModel Implementation

    /// <inheritdoc/>
    protected override Tensor<T> ForecastCore(Tensor<T> historicalData, double[]? quantiles)
    {
        if (_currentTask != TimeSeriesFoundationModelTask.Forecasting)
            throw new NotSupportedException(
                $"This MOMENT model has the {_currentTask} head. Set Task to Forecasting to forecast.");
        return _useNativeMode ? ForwardNative(historicalData) : ForecastOnnx(historicalData);
    }

    /// <inheritdoc/>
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
    public override Tensor<T> ApplyInstanceNormalization(Tensor<T> input)
        // RevIN forward (Kim et al. 2022), delegated to the shared tape-tracked helper. The previous
        // hand-rolled version accumulated mean/variance with scalar NumOps arithmetic and wrote the
        // output through result.Data.Span[...], which the autodiff tape cannot observe: the normalised
        // tensor came back as a LEAF, so no gradient could flow through the normalisation. RevIN is a
        // differentiable layer in the paper, not a preprocessing step.
        => NormalizeInstanceReversibly(input, out _, out _);

    /// <inheritdoc/>
    public override Dictionary<string, T> GetFinancialMetrics()
    {
        T lastLoss = LastLoss is not null ? LastLoss : NumOps.Zero;

        return new Dictionary<string, T>
        {
            ["ContextLength"] = NumOps.FromDouble(_contextLength),
            ["ForecastHorizon"] = NumOps.FromDouble(_forecastHorizon),
            ["PatchLength"] = NumOps.FromDouble(_patchLength),
            ["HiddenDimension"] = NumOps.FromDouble(_hiddenDimension),
            ["NumLayers"] = NumOps.FromDouble(_numLayers),
            ["LastLoss"] = lastLoss
        };
    }

    #endregion

    #region Multi-Task Overrides

    /// <inheritdoc/>
    public override Tensor<T> DetectAnomalies(Tensor<T> series, double? threshold = null)
    {
        ValidateTaskSupported(TimeSeriesFoundationModelTask.AnomalyDetection);

        if (!_useNativeMode)
            throw new NotSupportedException(
                "Anomaly detection requires native mode. ONNX inference only supports forecasting.");

        // The score of a step is the squared error of its reconstruction on the series' own scale, averaged over
        // the features.
        return InInferenceMode(() =>
        {
            using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
            var values = AsSeriesBatch(series, _contextLength, _numFeatures);
            return StepErrors(values, Reconstruct(values, observed: null));
        });
    }

    /// <inheritdoc/>
    public override Tensor<T> Classify(Tensor<T> series, int numClasses)
    {
        ValidateTaskSupported(TimeSeriesFoundationModelTask.Classification);

        if (numClasses <= 0)
            throw new ArgumentOutOfRangeException(nameof(numClasses), numClasses, "Number of classes must be positive.");

        if (!_useNativeMode)
            throw new NotSupportedException(
                "Classification requires native mode. ONNX inference only supports forecasting.");

        if (_numClasses is { } configured && numClasses != configured)
            throw new ArgumentException(
                $"This model was configured for {configured} classes, not {numClasses}.", nameof(numClasses));

        return InInferenceMode(() => ClassifyNative(series, numClasses));
    }

    /// <inheritdoc/>
    public override Tensor<T> Impute(Tensor<T> series, Tensor<T> mask)
    {
        ValidateTaskSupported(TimeSeriesFoundationModelTask.Imputation);

        if (!_useNativeMode)
            throw new NotSupportedException(
                "Imputation requires native mode. ONNX inference only supports forecasting.");

        // Observed values are kept; missing ones come from the reconstruction, on the series' own scale.
        return InInferenceMode(() => FillMissing(series, mask, _contextLength, _numFeatures, Reconstruct));
    }

    /// <inheritdoc/>
    public override Tensor<T> Embed(Tensor<T> series)
    {
        ValidateTaskSupported(TimeSeriesFoundationModelTask.Embedding);

        if (!_useNativeMode)
            throw new NotSupportedException(
                "Embedding extraction requires native mode. ONNX inference only supports forecasting.");

        return InInferenceMode(() =>
        {
            using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
            return EmbedNative(series);
        });
    }

    #endregion

    #region Forward/Backward Pass

    /// <summary>
    /// Runs the configured task: a forecast, class logits [batch, classes], a reconstruction in the input's shape, or an
    /// embedding [batch, hidden].
    /// </summary>
    private Tensor<T> ForwardNative(Tensor<T> input)
    {
        if (input is null) throw new ArgumentNullException(nameof(input));
        if (IsReconstructionTask)
        {
            var values = SeparateMissing(AsSeriesBatch(input, _contextLength, _numFeatures), out var observed);
            return Engine.Reshape(Reconstruct(values, observed), (int[])input._shape.Clone());
        }

        if (_currentTask == TimeSeriesFoundationModelTask.Classification)
            return ClassifyNative(input, _numClasses ?? throw new InvalidOperationException("Classification needs NumClasses."));
        if (_currentTask == TimeSeriesFoundationModelTask.Embedding)
            return EmbedNative(input);

        // RevIN (Kim et al. 2022) forward and reverse: the encoder sees unit-variance windows and the forecast comes
        // back on the window's own scale.
        var current = RunLayerSpan(NormalizeRows(input, out var mean, out var std), 0, Layers.Count);
        if (_numFeatures > 1)
            return RowsToSeries(DenormalizeInstance(current, mean, std), _numFeatures);
        if (input.Rank == 1 && current.Rank == 2 && current.Shape[0] == 1)
            current = Engine.Reshape(current, new[] { current.Shape[1] });
        return DenormalizeInstance(current, mean, std);
    }

    /// <summary>The normalized rows the first layer reads, one per series and feature.</summary>
    private Tensor<T> NormalizeRows(Tensor<T> input, out Vector<T> mean, out Vector<T> std)
    {
        if (_numFeatures > 1)
            return NormalizeInstanceReversibly(
                SeriesToRows(AsSeriesBatch(input, _contextLength, _numFeatures)), out mean, out std);
        var normalized = NormalizeInstanceReversibly(input, out mean, out std);
        return normalized.Rank == 1 ? Engine.Reshape(normalized, new[] { 1, normalized.Length }) : normalized;
    }

    /// <summary>Encodes rows [batch * features, steps] into [batch * features, patches, hidden].</summary>
    private Tensor<T> Encode(Tensor<T> rows) => RunLayerSpan(rows, 0, EncoderLayerCount);

    /// <summary>Joins the features of each patch: [batch * features, patches, hidden] to
    /// [batch, patches, hidden * features] (the published "concat" reduction).</summary>
    private Tensor<T> JoinFeatures(Tensor<T> encoded)
    {
        if (_numFeatures == 1) return encoded;
        int batch = encoded.Shape[0] / _numFeatures, patches = encoded.Shape[1], hidden = encoded.Shape[2];
        var grid = Engine.Reshape(encoded, new[] { batch, _numFeatures, patches, hidden });
        return Engine.Reshape(Engine.TensorPermute(grid, new[] { 0, 2, 3, 1 }).Contiguous(),
            new[] { batch, patches, hidden * _numFeatures });
    }

    private Tensor<T> ClassifyNative(Tensor<T> series, int numClasses)
    {
        var joined = JoinFeatures(Encode(NormalizeRows(series, out _, out _)));
        if (_currentTask == TimeSeriesFoundationModelTask.Classification)
            return RunLayerSpan(joined, EncoderLayerCount, Layers.Count);
        return RunHead(GetOrBuildClassificationHead(numClasses), joined);
    }

    /// <summary>The encoder's output averaged over features and patches: [batch, hidden].</summary>
    private Tensor<T> EmbedNative(Tensor<T> series)
    {
        var encoded = Encode(NormalizeRows(series, out _, out _));
        int patches = encoded.Shape[1], hidden = encoded.Shape[2];
        var tokens = Engine.Reshape(encoded, new[] { encoded.Shape[0] / _numFeatures, _numFeatures * patches, hidden });
        return Engine.ReduceMean(tokens, new[] { 1 }, keepDims: false);
    }

    /// <summary>
    /// Reconstructs a [batch, steps, features] window on its own scale, normalized over its observed values.
    /// </summary>
    private Tensor<T> Reconstruct(Tensor<T> values, Tensor<T>? observed)
    {
        var rows = NormalizeObservedRows(
            SeriesToRows(values), observed is null ? null : SeriesToRows(observed), out var mean, out var std);
        var encoded = Encode(rows);
        var output = IsReconstructionTask
            ? RunLayerSpan(encoded, EncoderLayerCount, Layers.Count)
            : RunHead(_reconstructionHead ?? throw new NotSupportedException(
                "Reconstruction needs the default layers, or Task set to Imputation or AnomalyDetection."), encoded);
        return RowsToSeries(DenormalizeInstance(output, mean, std), _numFeatures);
    }

    /// <inheritdoc/>
    /// <remarks>
    /// The imputation task learns by hiding (Goswami et al. 2024): each step hides a random MaskRatio of every series'
    /// patches, and the loss covers the hidden values only. The other tasks take the standard step.
    /// </remarks>
    protected override IReadOnlyList<AiDotNet.Training.TrainingObjective<T>>? DefineTrainingObjectives(
        Tensor<T> input, Tensor<T> expectedOutput)
    {
        // As in the published masking, the visible count is rounded down; one patch always stays visible.
        int hiddenPatches = NumPatches - Math.Max(1, (int)(NumPatches * (1 - _maskRatio)));
        if (!HidesPatches || hiddenPatches < 1 || expectedOutput.Length != input.Length)
            return base.DefineTrainingObjectives(input, expectedOutput);

        // Everything the step draws or measures travels in its data, so a compiled step replays its own mask.
        var values = SeparateMissing(AsSeriesBatch(input, _contextLength, _numFeatures), out var observed);
        var target = SeparateMissing(AsSeriesBatch(expectedOutput, _contextLength, _numFeatures), out var known);
        var rows = SeriesToRows(values);
        var hidden = DrawHiddenPatches(rows.Shape[0], hiddenPatches, out var visible);
        if (observed is not null) visible = Engine.TensorMultiply(visible, SeriesToRows(observed));
        var normalized = NormalizeObservedRows(rows, visible, out var mean, out var std);
        var scored = RowsToSeries(hidden, _numFeatures);
        if (known is not null) scored = Engine.TensorMultiply(scored, known);

        var statistics = new[] { rows.Shape[0], 1 };
        var loss = LossFunction;
        var perHiddenValue = NumOps.FromDouble((double)NumPatches / hiddenPatches);
        var shape = (int[])input._shape.Clone();
        return new[]
        {
            new AiDotNet.Training.TrainingObjective<T>(
                new[]
                {
                    normalized, new Tensor<T>(statistics, mean), new Tensor<T>(statistics, std), scored,
                    Engine.TensorMultiply(target, scored),
                },
                data =>
                {
                    var output = RunLayerSpan(Encode(data[0]), EncoderLayerCount, Layers.Count);
                    output = Engine.TensorAdd(Engine.TensorMultiply(output, data[2]), data[1]);
                    var series = RowsToSeries(output, _numFeatures);
                    RequireArchitectureAgreesWithOutput(Engine.Reshape(series, shape));
                    // The loss averages over the whole window, of which only the hidden share is not zero.
                    return Engine.TensorMultiplyScalar(
                        loss.ComputeTapeLoss(Engine.TensorMultiply(series, data[3]), data[4]), perHiddenValue);
                })
            {
                Parameters = () => AiDotNet.Training.TapeTrainingStep<T>.CollectParameters(Layers),
            },
        };
    }

    private bool HidesPatches => _useNativeMode && _currentTask == TimeSeriesFoundationModelTask.Imputation;

    /// <summary>The masked objective is a mean over the batch, so accumulated micro-batches train it too.</summary>
    private protected override bool AccumulatesDeclaredObjective
        => HidesPatches && NumPatches > Math.Max(1, (int)(NumPatches * (1 - _maskRatio)));

    /// <summary>Hides <paramref name="count"/> random patches of each row: 1 at the hidden steps, and the complement.</summary>
    private Tensor<T> DrawHiddenPatches(int rows, int count, out Tensor<T> visible)
    {
        // With a seed the masks are reproducible but still differ from step to step.
        var random = _options.Seed is int seed
            ? RandomHelper.CreateSeededRandom(unchecked(seed + _maskDraws++))
            : RandomHelper.CreateSecureRandom();
        var hidden = new Tensor<T>(new[] { rows, _contextLength });
        visible = new Tensor<T>(new[] { rows, _contextLength });
        var patches = new int[NumPatches];
        for (int row = 0; row < rows; row++)
        {
            for (int i = 0; i < patches.Length; i++) patches[i] = i;
            for (int i = 0; i < patches.Length; i++)
            {
                int pick = random.Next(i, patches.Length);
                (patches[i], patches[pick]) = (patches[pick], patches[i]);
                var mask = i < count ? hidden : visible;
                int start = row * _contextLength + patches[i] * _patchLength;
                for (int step = 0; step < _patchLength; step++) mask.SetFlat(start + step, NumOps.One);
            }
        }

        return hidden;
    }

    private static Tensor<T> RunHead(List<ILayer<T>> head, Tensor<T> encoded)
    {
        var current = encoded;
        foreach (var layer in head)
            current = layer.Forward(current);
        return current;
    }

    /// <inheritdoc/>
    protected override Tensor<T> ForwardNativeForTraining(Tensor<T> input)
    {
        if (_currentTask == TimeSeriesFoundationModelTask.Forecasting)
            return base.ForwardNativeForTraining(input);

        var output = ForwardNative(input);
        RequireArchitectureAgreesWithOutput(output);
        return output;
    }

    /// <summary>
    /// Captures per-layer activations of the native forward pass. Mirrors
    /// <see cref="ForwardNative"/>'s RevIN + rank-1 → [1, N] promotion so the first
    /// ReshapeLayer (which expects <c>contextLength</c> elements per sample) receives a
    /// batched tensor, rather than the base walk feeding the raw rank-1 input straight in.
    /// </summary>
    public override Dictionary<string, Tensor<T>> GetNamedLayerActivations(Tensor<T> input)
    {
        if (input is null) throw new ArgumentNullException(nameof(input));

        var activations = new Dictionary<string, Tensor<T>>();
        if (!_useNativeMode || Layers.Count == 0)
            return activations;

        var current = NormalizeRows(input, out _, out _);
        for (int i = 0; i < Layers.Count; i++)
        {
            if (i == EncoderLayerCount && _currentTask == TimeSeriesFoundationModelTask.Classification)
                current = JoinFeatures(current);
            current = Layers[i].Forward(current);
            activations[$"Layer_{i}_{Layers[i].GetType().Name}"] = current.Clone();
        }

        return activations;
    }

    /// <summary>
    /// Runs inference using the ONNX model.
    /// </summary>
    protected override Tensor<T> ForecastOnnx(Tensor<T> input)
    {
        if (OnnxSession == null)
            throw new InvalidOperationException("ONNX session is not initialized.");

        int batchSize = input.Rank > 1 ? input.Shape[0] : 1;
        int seqLen = input.Rank > 1 ? input.Shape[1] : input.Length;
        int features = input.Rank > 2 ? input.Shape[2] : 1;

        var inputData = new float[batchSize * seqLen * features];
        NumOps.ToFloatSpan(input.AsSpan().Slice(0, Math.Min(input.Length, inputData.Length)), inputData.AsSpan(0, Math.Min(input.Length, inputData.Length)));

        var inputTensor = new OnnxTensors.DenseTensor<float>(
            inputData, new[] { batchSize, seqLen, features });

        string inputName = OnnxSession.InputMetadata.Keys.FirstOrDefault() ?? "input";
        var inputs = new List<NamedOnnxValue>
        {
            NamedOnnxValue.CreateFromTensor(inputName, inputTensor)
        };

        using var results = OnnxSession.Run(inputs);
        var outputTensor = results.First().AsTensor<float>();

        var outputShape = outputTensor.Dimensions.ToArray();
        var output = new Tensor<T>(outputShape);

        int totalElements = 1;
        foreach (var dim in outputShape) totalElements *= dim;

        NumOps.FromFloatSpan(outputTensor.ToDenseTensor().Buffer.Span.Slice(0, Math.Min(totalElements, output.Length)), output.Data.Span.Slice(0, Math.Min(totalElements, output.Length)));

        return output;
    }

    #endregion

    #region Parameter Estimation

    private new int GetParameterCount()
    {
        int numPatches = _contextLength / _patchLength;
        int patchInputSize = _patchLength;

        // Patch embedding parameters
        long total = (long)patchInputSize * _hiddenDimension + _hiddenDimension;

        // Transformer layer parameters (per layer)
        long perLayer = 4L * _hiddenDimension * _hiddenDimension + 4 * _hiddenDimension; // attention
        perLayer += 2L * _hiddenDimension * _intermediateSize + _hiddenDimension + _intermediateSize; // FFN
        perLayer += 4L * _hiddenDimension; // layer norms
        total += perLayer * _numLayers;

        // Final layer norm
        total += 2L * _hiddenDimension;

        // Task heads
        if (_currentTask == TimeSeriesFoundationModelTask.Forecasting)
            total += (long)numPatches * _hiddenDimension * _forecastHorizon;
        total += (long)_hiddenDimension * _patchLength; // reconstruction, shared by all patches
        total += (long)_hiddenDimension * _numFeatures * (_numClasses ?? 0); // classification

        return (int)Math.Min(total, int.MaxValue);
    }

    #endregion
}
