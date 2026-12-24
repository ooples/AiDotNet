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
/// TimesFM (Time Series Foundation Model) for zero-shot time series forecasting.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (typically float or double).</typeparam>
/// <remarks>
/// <para>
/// TimesFM is Google's foundation model for time series forecasting. It uses a decoder-only
/// transformer architecture pre-trained on a massive dataset spanning diverse domains, enabling
/// zero-shot forecasting without task-specific training.
/// </para>
/// <para>
/// <b>For Beginners:</b> TimesFM is a revolutionary approach to time series forecasting:
///
/// <b>Foundation Model Concept:</b>
/// Just like GPT learns language patterns from vast text data, TimesFM learns time series
/// patterns from millions of diverse series:
/// - Weather data (temperature, precipitation, wind)
/// - Financial data (stock prices, exchange rates)
/// - Retail data (sales, inventory, demand)
/// - Energy data (consumption, production, prices)
///
/// <b>Zero-Shot Capability:</b>
/// The "zero-shot" term means no training required for new tasks:
/// - Traditional models: Train specifically for your data
/// - TimesFM: Works immediately on any time series
/// - Just provide history → get forecasts
///
/// <b>Patching Innovation:</b>
/// TimesFM groups consecutive time steps into "patches":
/// - Example: 512 time steps → 16 patches of 32 steps each
/// - Each patch becomes one token for the transformer
/// - Benefits: Longer context, faster processing, captures local patterns
///
/// <b>Decoder-Only Architecture:</b>
/// Like GPT, TimesFM uses causal (one-directional) attention:
/// - Each position only attends to earlier positions
/// - Naturally suited for autoregressive forecasting
/// - Generates predictions step by step
///
/// <b>When TimesFM Excels:</b>
/// - Quick prototyping without model training
/// - Cross-domain forecasting (same model for different data types)
/// - Limited historical data (leverages pre-training knowledge)
/// - Baseline comparisons for specialized models
/// </para>
/// <para>
/// <b>Reference:</b> Das et al., "A decoder-only foundation model for time-series forecasting", 2024.
/// https://arxiv.org/abs/2310.10688
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Create a TimesFM (Google) for zero-shot time series forecasting
/// // Decoder-only transformer pre-trained on diverse domains with patch-based tokenization
/// var architecture = new NeuralNetworkArchitecture&lt;double&gt;(
///     inputType: InputType.OneDimensional,
///     taskType: NeuralNetworkTaskType.Regression,
///     inputHeight: 512, inputWidth: 1, inputDepth: 1, outputSize: 24);
///
/// // Training mode with patch-based decoder-only architecture
/// var model = new TimesFM&lt;double&gt;(architecture);
///
/// // ONNX inference mode with pre-trained model
/// var onnxModel = new TimesFM&lt;double&gt;(architecture, "timesfm.onnx");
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
[ResearchPaper("A Decoder-Only Foundation Model for Time-Series Forecasting", "https://arxiv.org/abs/2310.10688", Year = 2024, Authors = "Abhimanyu Das, Weihao Kong, Rajat Sen, Yichen Zhou")]
[PaperOptimizer(OptimizerKind.Unspecified, LearningRate = 5e-4, MinLearningRate = 0,
                Schedule = LearningRateSchedulerType.CosineAnnealing,
                Source = "Das et al. 2024, Sec. 4: training uses layer norm and a cosine decay learning "
                        + "rate schedule with a peak learning rate of 5e-4. The optimizer is left "
                        + "unspecified because the paper never names one -- the only Adam in its text is "
                        + "an author surname.")]
public partial class TimesFM<T> : TimeSeriesFoundationModelBase<T>
{
    #region Execution Mode

    /// <summary>
    /// Indicates whether this network uses native layers (true) or ONNX model (false).
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> ONNX mode loads pretrained weights for immediate use.
    /// Native mode allows fine-tuning or training from scratch (though pre-training is recommended).
    /// </para>
    /// </remarks>
    private bool _useNativeMode;

    #endregion


    #region Native Mode Fields

    /// <summary>
    /// The continuous quantile head of TimesFM 2.5: a residual block (hidden, output and skip projection, without bias) that
    /// reads the last token. Null when <see cref="TimesFMOptions{T}.NumQuantiles"/> is 0 or the layers are the caller's own.
    /// </summary>
    private List<ILayer<T>>? _quantileHead;

    #endregion

    #region Shared Fields

    private readonly IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> _optimizer;
    private readonly ILossFunction<T> _lossFunction;
    private readonly TimesFMOptions<T> _options;

    private int _contextLength;
    private int _maxContextLength;
    private int _forecastHorizon;
    private int _patchLength;
    private int _hiddenDimension;
    private int _numLayers;
    private int _numHeads;
    private double _dropout;
    private bool _usePretrainedWeights;
    private int _outputPatchLength;
    // TimesFM 2.5 fields
    private int _numQuantiles;
    private int _quantileHeadDimension;

    #endregion

    #region IForecastingModel Properties

    /// <inheritdoc/>
    public override int SequenceLength => _contextLength;

    /// <inheritdoc/>
    public override int PredictionHorizon => _forecastHorizon;

    /// <inheritdoc/>
    public override int NumFeatures => 1;

    /// <inheritdoc/>
    public override int PatchSize => _patchLength;

    /// <inheritdoc/>
    public override int Stride => _patchLength;

    /// <inheritdoc/>
    public override bool IsChannelIndependent => true;

    /// <inheritdoc/>
    public override bool UseNativeMode => _useNativeMode;


    /// <inheritdoc/>
    public override int MaxContextLength => _maxContextLength;

    /// <inheritdoc/>
    public override int MaxPredictionHorizon => _forecastHorizon;

    /// <summary>
    /// Gets the number of patches derived from the context length and patch size.
    /// </summary>
    /// <value>The number of patches.</value>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This is ContextLength (at most MaxContextLength) / PatchLength.
    /// With defaults (512/32 = 16), the transformer processes 16 tokens.
    /// </para>
    /// </remarks>
    public int NumPatches => ReadLength / _patchLength;

    /// <summary>How many steps the model reads: the last MaxContextLength of a longer context, as published.</summary>
    private int ReadLength => Math.Min(_contextLength, _maxContextLength);

    /// <summary>The steps of a [steps] or [batch, steps] series that the model reads.</summary>
    private Tensor<T> LastSteps(Tensor<T> series)
    {
        int batch = series.Rank == 1 ? 1 : series.Shape[0], steps = series.Length / batch;
        if (steps <= ReadLength) return series;
        var last = Engine.TensorNarrow(Engine.Reshape(series, new[] { batch, steps }), 1, steps - ReadLength, ReadLength);
        return series.Rank == 1 ? Engine.Reshape(last, new[] { ReadLength }) : last;
    }

    /// <summary>The layers read <see cref="ReadLength"/> steps, whatever window the architecture states.</summary>
    /// <returns>The shape of the layers' first input.</returns>
    protected override int[]? TryGetArchitectureInputShape()
        => _useNativeMode && _contextLength > 0 && ReadLength < _contextLength
            ? new[] { 1, ReadLength }
            : base.TryGetArchitectureInputShape();

    /// <summary>
    /// Gets the number of attention heads in the transformer.
    /// </summary>
    /// <value>The number of attention heads.</value>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Multi-head attention allows the model to focus on
    /// different aspects of the time series simultaneously.
    /// </para>
    /// </remarks>
    public int NumHeads => _numHeads;

    #endregion

    #region Constructors

    /// <summary>
    /// Creates a TimesFM model using pretrained ONNX model.
    /// </summary>
    /// <param name="architecture">The neural network architecture configuration.</param>
    /// <param name="onnxModelPath">Path to the ONNX model file.</param>
    /// <param name="options">Configuration options for the model.</param>
    /// <param name="optimizer">Optional optimizer for fine-tuning.</param>
    /// <param name="lossFunction">Optional loss function.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This is the recommended way to use TimesFM:
    /// Load pretrained weights and use immediately for zero-shot forecasting.
    /// No training needed - just provide your time series and get predictions.
    /// </para>
    /// </remarks>
    public TimesFM(
        NeuralNetworkArchitecture<T> architecture,
        string onnxModelPath,
        TimesFMOptions<T>? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null)
        : base(architecture, lossFunction ?? new MeanSquaredErrorLoss<T>(), 1.0)
    {
        if (string.IsNullOrWhiteSpace(onnxModelPath))
            throw new ArgumentException("ONNX model path cannot be null or empty.", nameof(onnxModelPath));
        if (!File.Exists(onnxModelPath))
            throw new FileNotFoundException($"ONNX model not found: {onnxModelPath}");

        options = options is null ? new TimesFMOptions<T>() : new TimesFMOptions<T>(options);
        _options = options;
        Options = _options;
        _useNativeMode = false;
        ValidateOptions(options, requireSinglePass: !_useNativeMode);
        OnnxSession = new InferenceSession(onnxModelPath);
        OnnxModelPath = onnxModelPath;

        _optimizer = optimizer
    ?? CreateRecipeOptimizer();
        _lossFunction = lossFunction ?? new MeanSquaredErrorLoss<T>();

        _contextLength = options.ContextLength;
        _maxContextLength = options.MaxContextLength;
        _forecastHorizon = options.ForecastHorizon;
        _patchLength = options.PatchLength;
        _hiddenDimension = options.HiddenDimension;
        _numLayers = options.NumLayers;
        _numHeads = options.NumHeads;
        _dropout = options.DropoutRate;
        _usePretrainedWeights = options.UsePretrainedWeights;
        _outputPatchLength = options.OutputPatchLength;
        _numQuantiles = options.NumQuantiles;
        _quantileHeadDimension = options.QuantileHeadDimension;
    }

    /// <summary>
    /// Creates a TimesFM model in native mode for training or fine-tuning.
    /// </summary>
    /// <param name="architecture">The neural network architecture configuration.</param>
    /// <param name="options">Configuration options for the model.</param>
    /// <param name="optimizer">Optional optimizer.</param>
    /// <param name="lossFunction">Optional loss function.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Use this to train TimesFM from scratch or fine-tune.
    /// Note that foundation models like TimesFM are designed to be used pretrained;
    /// training from scratch requires massive compute and diverse data.
    ///
    /// For most use cases, prefer the ONNX constructor with pretrained weights.
    /// This native mode is useful for:
    /// - Fine-tuning on domain-specific data
    /// - Research and experimentation
    /// - Custom architecture variations
    /// </para>
    /// </remarks>
    public TimesFM(
        NeuralNetworkArchitecture<T> architecture,
        TimesFMOptions<T>? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null)
        : base(architecture, lossFunction ?? new MeanSquaredErrorLoss<T>(), 1.0)
    {
        options = options is null ? new TimesFMOptions<T>() : new TimesFMOptions<T>(options);
        _options = options;
        Options = _options;
        _useNativeMode = true;
        ValidateOptions(options, requireSinglePass: !_useNativeMode);
        OnnxSession = null;
        OnnxModelPath = null;

        _optimizer = optimizer
    ?? CreateRecipeOptimizer();
        _lossFunction = lossFunction ?? new MeanSquaredErrorLoss<T>();

        _contextLength = options.ContextLength;
        _maxContextLength = options.MaxContextLength;
        _forecastHorizon = options.ForecastHorizon;
        _patchLength = options.PatchLength;
        _hiddenDimension = options.HiddenDimension;
        _numLayers = options.NumLayers;
        _numHeads = options.NumHeads;
        _dropout = options.DropoutRate;
        _usePretrainedWeights = options.UsePretrainedWeights;
        _outputPatchLength = options.OutputPatchLength;
        _numQuantiles = options.NumQuantiles;
        _quantileHeadDimension = options.QuantileHeadDimension;

        InitializeLayers();
    }

    #endregion

    #region Initialization

    /// <summary>
    /// Initializes the neural network layers for TimesFM.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Sets up the complete TimesFM architecture:
    /// 1. Patch embedding (converts time step groups to vectors)
    /// 2. Position embedding (adds location information)
    /// 3. Stack of transformer decoder layers (the brain of the model)
    /// 4. Final layer norm and output projection (produces forecasts)
    /// </para>
    /// </remarks>
    protected override void InitializeLayers()
    {
        if (Architecture.Layers is not null && Architecture.Layers.Count > 0)
        {
            Layers.AddRange(Architecture.Layers);
            ValidateCustomLayersWithOwnershipRollback(Layers);
        }
        else if (_useNativeMode)
        {
            Layers.AddRange(LayerHelper<T>.CreateDefaultTimesFMLayers(
                ReadLength, _forecastHorizon, 1,
                _patchLength, _hiddenDimension, _numLayers, _numHeads, _dropout,
                _outputPatchLength * (1 + _numQuantiles)));
            if (_numQuantiles > 0) _quantileHead = BuildQuantileHead();
        }
    }

    /// <summary>
    /// The published head covers 1024 steps for output patches of 128, so eight patches at any patch length. Longer
    /// horizons use the quantiles each output patch carries.
    /// </summary>
    private int QuantileHeadSteps => 8 * _outputPatchLength;

    /// <summary>Values per forecast step of the output projection: the point forecast, then one per quantile level.</summary>
    private int HeadColumns => _quantileHead is null ? 1 : 1 + _numQuantiles;

    private List<ILayer<T>> BuildQuantileHead()
    {
        int outputs = QuantileHeadSteps * _numQuantiles;
        var hidden = new DenseLayer<T>(
            _quantileHeadDimension, (IActivationFunction<T>)new ActivationFunctions.SiLUActivation<T>(), biasMode: BiasMode.Never);
        var output = new DenseLayer<T>(outputs, activationFunction: null, biasMode: BiasMode.Never);
        var skip = new DenseLayer<T>(outputs, activationFunction: null, biasMode: BiasMode.Never);
        // The head is not part of the layer chain, so nothing else tells it its input width.
        hidden.ResolveShapesOnly(new[] { 1, _hiddenDimension });
        output.ResolveShapesOnly(new[] { 1, _quantileHeadDimension });
        skip.ResolveShapesOnly(new[] { 1, _hiddenDimension });
        return new List<ILayer<T>> { hidden, output, skip };
    }

    /// <summary>
    /// Validates that custom layers meet TimesFM architectural requirements.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Ensures you have all required components:
    /// patch embedding, position embedding, transformer layers, and output projection.
    /// </para>
    /// </remarks>
    protected override void ValidateCustomLayers(List<ILayer<T>> layers)
    {
        base.ValidateCustomLayers(layers);
        if (layers.Count < 6)
        {
            throw new ArgumentException(
                "TimesFM requires at least 6 layers (patch embed, pos embed, " +
                "attention, feed-forward, layer norm, output projection).",
                nameof(layers));
        }
    }

    /// <summary>
    /// Validates the TimesFM options.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Checks that all configuration values are sensible:
    /// - Context length must be divisible by patch length
    /// - Hidden dimension must be divisible by number of heads
    /// - All sizes must be positive
    /// </para>
    /// </remarks>
    private static void ValidateOptions(TimesFMOptions<T> options, bool requireSinglePass)
    {
        var errors = new List<string>();

        if (options.ContextLength < 1)
            errors.Add("ContextLength must be at least 1.");
        if (options.ForecastHorizon < 1)
            errors.Add("ForecastHorizon must be at least 1.");
        if (options.PatchLength < 1)
            errors.Add("PatchLength must be at least 1.");
        if (options.PatchLength >= 1 && options.ContextLength % options.PatchLength != 0)
            errors.Add("ContextLength must be divisible by PatchLength.");
        if (options.MaxContextLength < 1)
            errors.Add("MaxContextLength must be at least 1.");
        else if (options.PatchLength >= 1 && options.MaxContextLength < options.ContextLength
            && options.MaxContextLength % options.PatchLength != 0)
            errors.Add("A MaxContextLength below ContextLength must be divisible by PatchLength.");
        if (options.HiddenDimension < 1)
            errors.Add("HiddenDimension must be at least 1.");
        if (options.NumLayers < 1)
            errors.Add("NumLayers must be at least 1.");
        if (options.NumHeads < 1)
            errors.Add("NumHeads must be at least 1.");
        else if (options.HiddenDimension % options.NumHeads != 0)
            errors.Add("HiddenDimension must be divisible by NumHeads.");
        if (!(options.DropoutRate >= 0 && options.DropoutRate < 1))
            errors.Add("DropoutRate must be between 0 and 1 (exclusive).");
        if (options.OutputPatchLength < 1)
            errors.Add("OutputPatchLength must be at least 1.");
        if (options.NumQuantiles < 0)
            errors.Add("NumQuantiles must be at least 0; 0 builds the model without quantiles.");
        if (options.NumQuantiles > 0 && options.QuantileHeadDimension < 1)
            errors.Add("QuantileHeadDimension must be at least 1.");
        // Native prediction rolls the window forward for each output patch. ONNX does one pass.
        if (requireSinglePass && options.PatchLength >= 1 && options.ContextLength >= 1 && options.OutputPatchLength >= 1)
        {
            int numPatches = Math.Min(options.ContextLength, options.MaxContextLength) / options.PatchLength;
            if ((long)numPatches * options.OutputPatchLength < options.ForecastHorizon)
                errors.Add(
                    $"OutputPatchLength ({options.OutputPatchLength}) is too small to cover ForecastHorizon ("
                    + $"{options.ForecastHorizon}) with {numPatches} patches — numPatches * OutputPatchLength "
                    + $"= {(long)numPatches * options.OutputPatchLength} must be >= ForecastHorizon.");
        }

        if (errors.Count > 0)
            throw new ArgumentException($"Invalid options: {string.Join(", ", errors)}");
    }

    #endregion

    #region NeuralNetworkBase Overrides

    /// <inheritdoc/>
    public override bool SupportsTraining => _useNativeMode;

    /// <inheritdoc/>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the TimesFM model, Predict produces predictions from input data. This is the main inference step of the TimesFM architecture.
    /// </para>
    /// </remarks>
    protected override Tensor<T> PredictCore(Tensor<T> input)
    {
        return _useNativeMode ? InInferenceMode(() => ForecastNative(input)) : ForecastOnnx(input);
    }

    /// <summary>
    /// TimesFM training-mode forward. Bypasses <see cref="Forecast"/> /
    /// <c>ForecastNative</c> because <see cref="Forecast"/> runs in
    /// inference mode — which
    /// silences dropout and attention noise during training. Going
    /// directly through <c>Forward</c> preserves training-mode behavior.
    /// </summary>
    protected override Tensor<T> ForwardNativeForTraining(Tensor<T> input)
    {
        return Forward(input);
    }

    /// <inheritdoc/>
    /// <remarks>
    /// The published fine-tuning loss: the configured loss on the point forecast plus, for every quantile level, the mean of
    /// twice the pinball loss. The continuous quantile head is trained with the same pinball loss; its training code is not
    /// published.
    /// </remarks>
    protected override IReadOnlyList<Training.TrainingObjective<T>>? DefineTrainingObjectives(Tensor<T> input, Tensor<T> target)
    {
        if (!_useNativeMode || _quantileHead is null) return null;
        int batch = input.Rank == 1 ? 1 : input.Shape[0];
        // A target of another shape gets the standard step and its error.
        if (target.Length != batch * _forecastHorizon) return null;
        return new[]
        {
            new Training.TrainingObjective<T>(new[] { input, target }, data => TrainingLoss(data[0], data[1])) { Optimizer = _optimizer }
        };
    }

    private Tensor<T> TrainingLoss(Tensor<T> input, Tensor<T> target)
    {
        var columns = Decode(input, out var spread);
        int batch = columns.Shape[0];
        var actual = Engine.Reshape(target, new[] { batch, _forecastHorizon });
        var loss = LossFunction.ComputeTapeLoss(PointForecast(columns), actual);

        var levels = ForecastQuantiles<T>.EvenLevels(_numQuantiles);
        var patchQuantiles = Engine.TensorNarrow(columns, 2, 1, _numQuantiles);
        loss = AddPinball(loss, patchQuantiles, actual, levels);
        return spread is null ? loss : AddPinball(loss, AnchorSpread(patchQuantiles, spread), actual, levels);
    }

    /// <summary>Adds the sum over the levels of the mean of twice the pinball loss.</summary>
    private Tensor<T> AddPinball(Tensor<T> loss, Tensor<T> quantiles, Tensor<T> actual, double[] levels)
    {
        var mean = Engine.ReduceMean(ForecastQuantiles<T>.PinballLoss(quantiles, actual, levels), new[] { 0, 1, 2 }, keepDims: false);
        var scaled = Engine.TensorMultiplyScalar(mean, NumOps.FromDouble(2.0 * levels.Length));
        return Engine.TensorAdd(loss, Engine.Reshape(scaled, loss._shape));
    }

    // UpdateParameters was an empty override, silently dropping every restore. The base
    // distributes the vector over the declared enumeration.
    /// <inheritdoc/>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the TimesFM model, GetModelMetadata performs a supporting step in the workflow. It keeps the TimesFM architecture pipeline consistent.
    /// </para>
    /// </remarks>
    public override ModelMetadata<T> GetModelMetadata()
    {
        return new ModelMetadata<T>
        {
            AdditionalInfo = new Dictionary<string, object>
            {
                { "NetworkType", "TimesFM" },
                { "ContextLength", _contextLength },
                { "ForecastHorizon", _forecastHorizon },
                { "PatchLength", _patchLength },
                { "NumPatches", NumPatches },
                { "HiddenDimension", _hiddenDimension },
                { "NumLayers", _numLayers },
                { "NumHeads", _numHeads },
                { "UseNativeMode", _useNativeMode },
                { "UsePretrainedWeights", _usePretrainedWeights },
                { "ParameterCount", GetParameterCount() }
            },
            ModelDataProvider = () => _useNativeMode ? this.Serialize() : Array.Empty<byte>()
        };
    }

    /// <summary>
    /// Writes TimesFM-specific configuration during serialization.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Saves all the configuration needed to reconstruct this model.
    /// </para>
    /// </remarks>


    /// <summary>
    /// Reads TimesFM-specific configuration during deserialization.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Loads the configuration that was saved during serialization.
    /// </para>
    /// </remarks>


    #endregion

    #region IForecastingModel Implementation

    /// <inheritdoc/>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the TimesFM model, Forecast produces predictions from input data. This is the main inference step of the TimesFM architecture.
    /// </para>
    /// </remarks>
    protected override Tensor<T> ForecastCore(Tensor<T> historicalData, double[]? quantiles)
    {
        if (quantiles is { Length: > 0 })
            return ForecastTrainedQuantiles(historicalData, quantiles);

        return _useNativeMode ? ForecastNative(historicalData) : ForecastOnnx(historicalData);
    }

    /// <summary>
    /// [batch, horizon, levels] quantiles of the forecast. Only trained levels, k / (NumQuantiles + 1), can be requested, as
    /// in the published code.
    /// </summary>
    private Tensor<T> ForecastTrainedQuantiles(Tensor<T> input, double[] quantiles)
    {
        if (!_useNativeMode)
            throw new NotSupportedException(
                "An ONNX TimesFM does not support quantile forecasting: only its point forecast is read. Use the native model.");
        if (_quantileHead is null)
            throw new NotSupportedException(
                "This TimesFM does not support quantile forecasting: it was built without the quantile head. Set NumQuantiles "
                + "above 0 and leave the architecture's Layers empty.");

        ForecastQuantiles<T>.ValidateLevels(quantiles);
        var columns = Decode(input, out var spread);
        var trained = Engine.TensorNarrow(columns, 2, 1, _numQuantiles);
        if (spread is not null) trained = AnchorSpread(trained, spread);
        return ForecastQuantiles<T>.SelectTrained(
            OrderOutward(trained), ForecastQuantiles<T>.EvenLevels(_numQuantiles), quantiles);
    }

    /// <summary>The level the others are measured from: the median for an odd number of levels.</summary>
    private int AnchorLevel => _numQuantiles / 2;

    /// <summary>The published combination: spread[q] - spread[median] + the decoded median.</summary>
    private Tensor<T> AnchorSpread(Tensor<T> patchQuantiles, Tensor<T> spread)
    {
        var offset = Engine.TensorSubtract(
            Engine.TensorNarrow(patchQuantiles, 2, AnchorLevel, 1), Engine.TensorNarrow(spread, 2, AnchorLevel, 1));
        return Engine.TensorAdd(spread, offset);
    }

    /// <summary>The published fix for crossing quantiles: from the median outward, no level passes its inner neighbor.</summary>
    private Tensor<T> OrderOutward(Tensor<T> quantiles)
    {
        var levels = new Tensor<T>[_numQuantiles];
        for (int q = 0; q < levels.Length; q++) levels[q] = Engine.TensorNarrow(quantiles, 2, q, 1);
        for (int q = AnchorLevel - 1; q >= 0; q--) levels[q] = Engine.TensorMin(levels[q], levels[q + 1]);
        for (int q = AnchorLevel + 1; q < levels.Length; q++) levels[q] = Engine.TensorMax(levels[q], levels[q - 1]);
        return Engine.TensorConcatenate(levels, 2);
    }

    /// <inheritdoc/>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> TimesFM is naturally autoregressive (like GPT).
    /// For longer forecasts, it generates predictions, shifts the context,
    /// and continues forecasting - much like how you'd read a book one page
    /// at a time, always remembering the previous context.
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
    /// <b>For Beginners:</b> In the TimesFM model, Evaluate performs a supporting step in the workflow. It keeps the TimesFM architecture pipeline consistent.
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
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the TimesFM model, ApplyInstanceNormalization performs a supporting step in the workflow. It keeps the TimesFM architecture pipeline consistent.
    /// </para>
    /// </remarks>
    public override Tensor<T> ApplyInstanceNormalization(Tensor<T> input)
        // RevIN forward (Kim et al. 2022), delegated to the shared tape-tracked helper. The previous
        // hand-rolled version accumulated mean/variance with scalar NumOps arithmetic and wrote the
        // output through result.Data.Span[...], which the autodiff tape cannot observe: the normalised
        // tensor came back as a LEAF, so no gradient could flow through the normalisation. RevIN is a
        // differentiable layer in the paper, not a preprocessing step.
        => NormalizeInstanceReversibly(input, out _, out _);

    /// <inheritdoc/>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the TimesFM model, GetFinancialMetrics calculates evaluation metrics. This summarizes how the TimesFM architecture is performing.
    /// </para>
    /// </remarks>
    public override Dictionary<string, T> GetFinancialMetrics()
    {
        T lastLoss = LastLoss is not null ? LastLoss : NumOps.Zero;

        return new Dictionary<string, T>
        {
            ["ContextLength"] = NumOps.FromDouble(_contextLength),
            ["ForecastHorizon"] = NumOps.FromDouble(_forecastHorizon),
            ["PatchLength"] = NumOps.FromDouble(_patchLength),
            ["NumPatches"] = NumOps.FromDouble(NumPatches),
            ["HiddenDimension"] = NumOps.FromDouble(_hiddenDimension),
            ["NumLayers"] = NumOps.FromDouble(_numLayers),
            ["NumHeads"] = NumOps.FromDouble(_numHeads),
            ["LastLoss"] = lastLoss
        };
    }

    /// <inheritdoc/>
    /// <remarks>
    /// Mirrors <see cref="Forward"/>'s preprocessing so the captured activations match the
    /// real forward pass: a bare rank-1 context is RevIN-normalized and given a leading batch
    /// axis before it reaches the patch <c>ReshapeLayer</c> (which would otherwise misread the
    /// 512-element vector as a 512-row batch and fail to reshape into patches).
    /// </remarks>
    public override Dictionary<string, Tensor<T>> GetNamedLayerActivations(Tensor<T> input)
    {
        if (!_useNativeMode)
            return base.GetNamedLayerActivations(input);

        var activations = new Dictionary<string, Tensor<T>>();

        var current = ApplyInstanceNormalization(LastSteps(input));
        if (current.Rank == 1)
            current = current.Reshape(new[] { 1, current.Length });

        for (int i = 0; i < Layers.Count; i++)
        {
            current = Layers[i].Forward(current);
            activations[$"Layer_{i}_{Layers[i].GetType().Name}"] = current.Clone();
        }

        return activations;
    }

    #endregion

    #region Forward/Backward Pass

    /// <summary>
    /// Performs the forward pass through TimesFM.
    /// </summary>
    /// <param name="input">Input tensor of shape [batch, context_length].</param>
    /// <returns>Output tensor of shape [batch, forecast_horizon].</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> The TimesFM forward pass mimics GPT-style processing:
    ///
    /// <b>Step 1: Patching</b>
    /// - Input: 512 time steps
    /// - After patching: 16 patches of 32 steps each
    /// - Each patch becomes one "token" for the transformer
    ///
    /// <b>Step 2: Embedding</b>
    /// - Patch embedding: Each patch → hidden dimension vector
    /// - Position embedding: Add position information (which patch is which)
    ///
    /// <b>Step 3: Transformer Processing</b>
    /// - Multiple layers of self-attention
    /// - Each token attends only to earlier tokens (causal)
    /// - Captures long-range dependencies and patterns
    ///
    /// <b>Step 4: Output Projection</b>
    /// - Final layer norm for stability
    /// - Project to forecast horizon length
    /// </para>
    /// </remarks>
    private Tensor<T> Forward(Tensor<T> input)
    {
        if (!_useNativeMode)
            return ForecastOnnx(input);

        // TimesFM (Das et al., 2024): the last input patch's token is decoded into the next OutputPatchLength values,
        // so a horizon H <= OutputPatchLength is the FIRST H of that patch; a longer horizon is produced
        // autoregressively, each patch appended to the context for the next. Taking the last H values of the
        // flattened head output instead returned steps OutputPatchLength - H + 1 .. OutputPatchLength (33 to 128
        // with the defaults).
        var point = PointForecast(Decode(input, out _, withSpread: false));
        return input.Rank == 1 ? Engine.Reshape(point, new[] { _forecastHorizon }) : point;
    }

    /// <summary>The first column of the decoded values: the forecast the configured loss trains.</summary>
    private Tensor<T> PointForecast(Tensor<T> columns)
        => Engine.Reshape(Engine.TensorNarrow(columns, 2, 0, 1), new[] { columns.Shape[0], columns.Shape[1] });

    /// <summary>
    /// Decodes [batch, horizon, columns] values, and the quantile head's [batch, horizon, levels] spread when that head
    /// covers the horizon.
    /// </summary>
    private Tensor<T> Decode(Tensor<T> input, out Tensor<T>? spread, bool withSpread = true)
    {
        spread = null;
        bool wantSpread = withSpread && _quantileHead is not null && _forecastHorizon <= QuantileHeadSteps;
        int batch = input.Rank == 1 ? 1 : input.Shape[0];
        int context = Math.Min(input.Length / batch, ReadLength);
        var window = Engine.Reshape(LastSteps(input), new[] { batch, context });
        var pieces = new List<Tensor<T>>();
        int produced = 0;
        while (produced < _forecastHorizon)
        {
            int take = Math.Min(_outputPatchLength, _forecastHorizon - produced);
            var patch = ForecastNextPatch(window, batch, take, wantSpread && produced == 0, out var patchSpread);
            spread ??= patchSpread;
            // A custom head narrower than OutputPatchLength emits fewer values per step; count what it produced.
            take = patch.Shape[1];
            pieces.Add(patch);
            produced += take;
            if (produced < _forecastHorizon)
                window = Engine.TensorNarrow(
                    Engine.TensorConcatenate(new[] { window, PointForecast(patch) }, 1), 1, take, context);
        }

        return pieces.Count == 1 ? pieces[0] : Engine.TensorConcatenate(pieces.ToArray(), 1);
    }

    /// <summary>
    /// The first <paramref name="take"/> values of the output patch decoded from the last token of
    /// <paramref name="window"/> ([batch, context]), on the window's own scale (RevIN forward, decoder, RevIN reverse).
    /// A custom head that emits fewer than OutputPatchLength values yields at most what it emitted.
    /// </summary>
    private Tensor<T> ForecastNextPatch(Tensor<T> window, int batch, int take, bool withSpread, out Tensor<T>? spread)
    {
        spread = null;
        var current = NormalizeInstanceReversibly(window, out var revinMean, out var revinStd);
        // The default chain ends in the output projection and a flatten; both heads read the hidden states before them.
        int hiddenEnd = Layers.Count - 2;
        for (int i = 0; i < Layers.Count; i++)
        {
            if (withSpread && i == hiddenEnd)
                spread = DenormalizeInstance(QuantileSpread(current, batch), revinMean, revinStd);
            current = Layers[i].Forward(current);
        }

        // The head emits [batch, numPatches * OutputPatchLength * columns]; the last token's patch is the final block.
        int columns = HeadColumns;
        current = Engine.Reshape(current, new[] { batch, current.Length / batch });
        int total = current.Shape[1];
        if (total < columns)
            throw new InvalidOperationException("The TimesFM forecast head produced no values.");
        int start = Math.Max(0, total - _outputPatchLength * columns);
        int steps = Math.Min(take, (total - start) / columns);
        current = Engine.Reshape(Engine.TensorNarrow(current, 1, start, steps * columns), new[] { batch, steps, columns });
        return DenormalizeInstance(current, revinMean, revinStd);
    }

    /// <summary>The quantile head on the last token: [batch, horizon, levels], normalized.</summary>
    private Tensor<T> QuantileSpread(Tensor<T> hiddenStates, int batch)
    {
        if (_quantileHead is not { Count: 3 } head)
            throw new InvalidOperationException("The TimesFM quantile head was not built.");
        var tokens = Engine.Reshape(hiddenStates, new[] { batch, hiddenStates.Length / (batch * _hiddenDimension), _hiddenDimension });
        var last = Engine.Reshape(Engine.TensorNarrow(tokens, 1, tokens.Shape[1] - 1, 1), new[] { batch, _hiddenDimension });
        var output = Engine.TensorAdd(head[1].Forward(head[0].Forward(last)), head[2].Forward(last));
        return Engine.Reshape(
            Engine.TensorNarrow(output, 1, 0, _forecastHorizon * _numQuantiles), new[] { batch, _forecastHorizon, _numQuantiles });
    }

    /// <summary>
    /// Element-wise addition of two tensors.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Adds patch embeddings and position embeddings together.
    /// This is how transformers encode "what" (patch content) + "where" (position).
    /// </para>
    /// </remarks>
    private Tensor<T> AddTensors(Tensor<T> a, Tensor<T> b)
    {
        if (a.Length != b.Length)
        {
            // Add over the shared prefix, keep a's tail; a detached result shaped like a, as before.
            int minLen = Math.Min(a.Length, b.Length);
            using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
            if (minLen == 0)
                return a.Clone();
            var aFlat = Engine.Reshape(a.Contiguous(), new[] { a.Length });
            var bFlat = Engine.Reshape(b.Contiguous(), new[] { b.Length });
            var head = Engine.TensorAdd(Engine.TensorNarrow(aFlat, 0, 0, minLen), Engine.TensorNarrow(bFlat, 0, 0, minLen));
            var summed = minLen == a.Length
                ? head
                : Engine.TensorConcatenate(new[] { head, Engine.TensorNarrow(aFlat, 0, minLen, a.Length - minLen) }, 0);
            return Engine.Reshape(summed, a._shape);
        }

        return Engine.TensorAdd(a, b);
    }

    #endregion

    #region Inference Methods

    /// <summary>
    /// Performs native mode forecasting.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Uses the neural network layers to produce forecasts.
    /// In native mode, all computation is done in C# with our tensor operations.
    /// </para>
    /// </remarks>
    private Tensor<T> ForecastNative(Tensor<T> input)
    {
        // No training-mode switch here: Forecast, PredictCore and the sampling loops run this in inference mode,
        // and a training forward that reaches it must keep dropout and batch normalization in training mode.
        return Forward(input);
    }

    /// <summary>
    /// Performs ONNX mode forecasting.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Uses the pretrained ONNX model for inference.
    /// ONNX (Open Neural Network Exchange) is an industry standard format
    /// that allows models trained in Python/PyTorch to run in C#.
    /// </para>
    /// </remarks>
    protected override Tensor<T> ForecastOnnx(Tensor<T> input)
    {
        if (OnnxSession is null)
            throw new InvalidOperationException("ONNX session is not initialized.");

        var inputData = new float[input.Length];
        NumOps.ToFloatSpan(input.Data.Span.Slice(0, input.Length), inputData.AsSpan(0, input.Length));

        var onnxInput = new OnnxTensors.DenseTensor<float>(inputData, input._shape);
        var inputMeta = OnnxSession.InputMetadata;
        string inputName = inputMeta.Keys.First();

        var inputs = new List<NamedOnnxValue>
        {
            NamedOnnxValue.CreateFromTensor(inputName, onnxInput)
        };

        using var results = OnnxSession.Run(inputs);
        var outputTensor = results.First().AsTensor<float>();

        var outputShape = outputTensor.Dimensions.ToArray();
        var outputData = new T[outputTensor.Length];
        NumOps.FromFloatSpan(outputTensor.ToDenseTensor().Buffer.Span.Slice(0, (int)outputTensor.Length), outputData.AsSpan(0, (int)outputTensor.Length));

        return new Tensor<T>(outputShape, new Vector<T>(outputData));
    }

    #endregion

    #region Helper Methods

    /// <summary>
    /// Shifts input tensor by incorporating predictions for autoregressive forecasting.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> For multi-step forecasting beyond the horizon:
    /// 1. Take the model's predictions
    /// 2. Slide the context window forward
    /// 3. Add predictions as new "history"
    /// 4. Forecast again from the new position
    ///
    /// This is how GPT generates text - one token at a time, building on previous outputs.
    /// </para>
    /// </remarks>
    protected override Tensor<T> ShiftInputWithPredictions(Tensor<T> input, Tensor<T> predictions, int stepsUsed)
    {
        int batchSize = input.Shape.Length > 0 ? input.Shape[0] : 1;
        if (batchSize > 1)
            throw new InvalidOperationException("TimesFM autoregressive helpers currently support batchSize = 1.");

        var newInput = new Tensor<T>(input._shape);
        int steps = Math.Min(stepsUsed, _contextLength);

        // Shift existing data left by stepsUsed
        for (int i = 0; i < _contextLength - steps; i++)
        {
            if (i + steps < input.Length)
                newInput.Data.Span[i] = input.Data.Span[i + steps];
        }

        // Fill end with predictions
        for (int i = 0; i < steps && i < predictions.Length; i++)
        {
            int targetIdx = _contextLength - steps + i;
            if (targetIdx < _contextLength)
            {
                newInput.Data.Span[targetIdx] = predictions[i];
            }
        }

        return newInput;
    }

    /// <summary>
    /// Concatenates multiple prediction tensors for extended horizons.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> When forecasting beyond the model's native horizon,
    /// we combine multiple prediction batches into one continuous result.
    /// </para>
    /// </remarks>
    protected override Tensor<T> ConcatenatePredictions(List<Tensor<T>> predictions, int totalSteps)
    {
        if (predictions.Count > 0)
        {
            int batchSize = predictions[0].Shape.Length > 0 ? predictions[0].Shape[0] : 1;
            if (batchSize > 1)
                throw new InvalidOperationException("TimesFM autoregressive helpers currently support batchSize = 1.");
        }

        var result = new Tensor<T>(new[] { totalSteps });

        int resultIdx = 0;
        int stepsAdded = 0;

        foreach (var pred in predictions)
        {
            int stepsToAdd = Math.Min(_forecastHorizon, totalSteps - stepsAdded);

            for (int i = 0; i < stepsToAdd && resultIdx < totalSteps; i++)
            {
                if (i < pred.Length)
                    result.Data.Span[resultIdx++] = pred[i];
            }

            stepsAdded += stepsToAdd;
            if (stepsAdded >= totalSteps)
                break;
        }

        return result;
    }

    #endregion

    #region IDisposable

    /// <summary>
    /// Disposes resources used by the TimesFM model.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Releases the ONNX session and other resources when the model
    /// is no longer needed. Always dispose models when done to free memory.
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

