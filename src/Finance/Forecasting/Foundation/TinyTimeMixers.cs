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
/// Tiny Time Mixers (TTM) foundation model for compact, high-performance time series forecasting.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (typically float or double).</typeparam>
/// <remarks>
/// <para>
/// TTM is IBM Research's lightweight foundation model that uses an MLP-Mixer architecture
/// instead of attention-based transformers. With only 1-5 million parameters, it outperforms
/// or matches models 20-40x its size on standard forecasting benchmarks.
/// </para>
/// <para>
/// <b>For Beginners:</b> TTM proves that bigger isn't always better:
///
/// <b>MLP-Mixer Architecture:</b>
/// Instead of expensive attention mechanisms, TTM alternates between two types of mixing:
/// 1. <b>Temporal Mixing:</b> An MLP that mixes information across time steps within each feature.
///    Think of it as learning "how does the pattern at time t relate to time t-1, t-2, etc.?"
/// 2. <b>Channel Mixing:</b> An MLP that mixes information across features at each time step.
///    Think of it as learning "how does price relate to volume at this moment?"
///
/// <b>Why So Small Yet Effective:</b>
/// - Time series have simpler structure than language or images
/// - MLP-Mixers capture temporal patterns efficiently without attention overhead
/// - Patch-based input reduces the sequence length the model needs to process
/// - Careful architectural choices maximize information per parameter
///
/// <b>Practical Benefits:</b>
/// - Runs on CPU in real-time (no GPU required)
/// - Trains in minutes instead of hours
/// - Perfect for edge deployment (IoT, mobile)
/// - Low memory footprint (~20MB model size)
/// </para>
/// <para>
/// <b>Reference:</b> Ekambaram et al., "Tiny Time Mixers (TTMs): Fast Pre-trained Models
/// for Enhanced Zero/Few-Shot Forecasting of Multivariate Time Series", NeurIPS 2024.
/// https://arxiv.org/abs/2401.03955
/// </para>
/// <para>
/// <b>Thread Safety:</b> This class is NOT thread-safe. Create separate instances for concurrent usage.
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Create a Tiny Time Mixers (TTM) for compact, high-performance forecasting
/// // MLP-Mixer architecture with only 1-5M parameters that rivals 20-40x larger models
/// var architecture = new NeuralNetworkArchitecture&lt;double&gt;(
///     inputType: InputType.OneDimensional,
///     taskType: NeuralNetworkTaskType.Regression,
///     inputHeight: 512, inputWidth: 7, inputDepth: 1, outputSize: 24);
///
/// // Training mode with temporal and channel mixing MLPs
/// var model = new TinyTimeMixers&lt;double&gt;(architecture);
///
/// // ONNX inference mode with pre-trained model
/// var onnxModel = new TinyTimeMixers&lt;double&gt;(architecture, "ttm_base.onnx");
/// </code>
/// </example>
[ModelDomain(ModelDomain.Finance)]
[ModelDomain(ModelDomain.TimeSeries)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelCategory(ModelCategory.FoundationModel)]
[ModelTask(ModelTask.Forecasting)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("Tiny Time Mixers (TTMs): Fast Pre-trained Models for Enhanced Zero/Few-Shot Forecasting of Multivariate Time Series", "https://arxiv.org/abs/2401.03955", Year = 2024, Authors = "Vijay Ekambaram, Arindam Jati, Pankaj Dayama, Sumanta Mukherjee, Nam H. Nguyen, Wesley M. Gifford, Chandra Reddy, Jayant Kalagnanam")]
[PaperOptimizer(OptimizerKind.Unspecified, ReferenceBatchSize = 4500,
                Source = "Ekambaram et al. 2024, Sec. 4: the standard configuration uses a batch size "
                        + "of 4500 for pre-training; downstream datasets such as Traffic use 8. The "
                        + "optimizer is left unspecified and no rate declared because the paper states "
                        + "neither.")]
public partial class TinyTimeMixers<T> : TimeSeriesFoundationModelBase<T>
{
    #region Execution Mode

    /// <summary>
    /// Indicates whether this model uses native layers (true) or ONNX model (false).
    /// </summary>
    private readonly bool _useNativeMode;

    #endregion

    #region Shared Fields

    private readonly IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> _optimizer;
    private readonly ILossFunction<T> _lossFunction;
    private readonly TinyTimeMixersOptions<T> _options;

    private int _contextLength;
    private int _forecastHorizon;
    private int _patchLength;
    private int _hiddenDimension;
    private int _numMixerLayers;
    private int _expansionFactor;
    private double _dropout;
    private FoundationModelSize _modelSize;
    private bool? _useAdaptivePatching;
    private int _numFeatures;

    /// <summary>The trained quantile levels in ascending order; empty for a point forecaster.</summary>
    private double[] _quantileLevels = Array.Empty<double>();

    /// <summary>
    /// The published quantile head: a convolution over three neighboring forecast steps, a hidden layer and one output per
    /// level. Null for a point forecaster.
    /// </summary>
    private List<ILayer<T>>? _quantileHead;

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
    public override bool IsChannelIndependent => false; // TTM uses channel mixing

    /// <inheritdoc/>
    public override bool UseNativeMode => _useNativeMode;

    /// <summary>The published size this model is configured as.</summary>
    public FoundationModelSize ModelSize => _modelSize;

    /// <inheritdoc/>
    public override int MaxContextLength => _contextLength;

    /// <inheritdoc/>
    public override int MaxPredictionHorizon => _forecastHorizon;

    #endregion

    #region Constructors

    /// <summary>
    /// Creates a Tiny Time Mixers model using a pretrained ONNX model.
    /// </summary>
    /// <param name="architecture">The neural network architecture configuration.</param>
    /// <param name="onnxModelPath">Path to the ONNX model file.</param>
    /// <param name="options">Configuration options for the model.</param>
    /// <param name="optimizer">Optional optimizer for fine-tuning.</param>
    /// <param name="lossFunction">Optional loss function.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Load pretrained TTM weights for fast zero-shot forecasting.
    /// </para>
    /// </remarks>
    public TinyTimeMixers(
        NeuralNetworkArchitecture<T> architecture,
        string onnxModelPath,
        TinyTimeMixersOptions<T>? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null)
        : base(architecture, lossFunction ?? new PublishedForecastLoss<T>(), 1.0)
    {
        if (string.IsNullOrWhiteSpace(onnxModelPath))
            throw new ArgumentException("ONNX model path cannot be null or empty.", nameof(onnxModelPath));
        if (!File.Exists(onnxModelPath))
            throw new FileNotFoundException($"ONNX model not found: {onnxModelPath}");

        options ??= new TinyTimeMixersOptions<T>();
        _options = options;
        Options = _options;
        ValidateOptions(options);

        _useNativeMode = false;
        OnnxModelPath = onnxModelPath;
        OnnxSession = new InferenceSession(onnxModelPath);

        _optimizer = optimizer
    ?? CreateRecipeOptimizer();
        _lossFunction = lossFunction ?? new PublishedForecastLoss<T>();

        CopyOptionsToFields(options);
    }

    /// <summary>
    /// Creates a Tiny Time Mixers model in native mode for training or fine-tuning.
    /// </summary>
    /// <param name="architecture">The neural network architecture configuration.</param>
    /// <param name="options">Configuration options for the model.</param>
    /// <param name="optimizer">Optional optimizer.</param>
    /// <param name="lossFunction">Optional loss function.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Use this for fine-tuning or training from scratch.
    /// TTM trains very quickly — minutes instead of hours for larger models.
    /// </para>
    /// </remarks>
    public TinyTimeMixers(
        NeuralNetworkArchitecture<T> architecture,
        TinyTimeMixersOptions<T>? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null)
        : base(architecture, lossFunction ?? new PublishedForecastLoss<T>(), 1.0)
    {
        options ??= new TinyTimeMixersOptions<T>();
        _options = options;
        Options = _options;
        ValidateOptions(options);

        _useNativeMode = true;
        OnnxSession = null;
        OnnxModelPath = null;

        _optimizer = optimizer
    ?? CreateRecipeOptimizer();
        _lossFunction = lossFunction ?? new PublishedForecastLoss<T>();

        CopyOptionsToFields(options);
        InitializeLayers();
    }

    private void CopyOptionsToFields(TinyTimeMixersOptions<T> options)
    {
        _contextLength = options.ContextLength;
        _forecastHorizon = options.ForecastHorizon;
        _patchLength = options.PatchLength;
        _hiddenDimension = options.HiddenDimension;
        _numMixerLayers = options.NumMixerLayers;
        _expansionFactor = options.ExpansionFactor;
        _dropout = options.DropoutRate;
        _modelSize = options.ModelSize;
        _useAdaptivePatching = options.UseAdaptivePatching;
        _numFeatures = options.NumFeatures;
        _quantileLevels = options.QuantileLevels is { } levels ? levels.OrderBy(level => level).ToArray() : Array.Empty<double>();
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
            var layers = LayerHelper<T>.CreateDefaultTinyTimeMixersLayers(
                _contextLength, _forecastHorizon, _numFeatures,
                _patchLength, _hiddenDimension, _numMixerLayers, _expansionFactor,
                _dropout);
            Layers.AddRange(_useAdaptivePatching == true ? WithAdaptivePatching(layers.ToList()) : layers);
        }

        if (_useNativeMode && _quantileLevels.Length > 0) _quantileHead = BuildQuantileHead();
    }

    private List<ILayer<T>> BuildQuantileHead()
    {
        // The published widths. Its normalization also scales and shifts, which the hidden layer's weight and bias express.
        const int kernel = 3;
        const int hidden = 8;
        var convolution = new DenseLayer<T>(1, activationFunction: null);
        var expand = new DenseLayer<T>(hidden, (IActivationFunction<T>)new ActivationFunctions.GELUActivation<T>());
        var outputs = new DenseLayer<T>(_quantileLevels.Length, activationFunction: null);
        // The head is not part of the layer chain, so nothing else tells it its input widths.
        convolution.ResolveShapesOnly(new[] { 1, kernel });
        expand.ResolveShapesOnly(new[] { 1, 1 });
        outputs.ResolveShapesOnly(new[] { 1, hidden });
        return new List<ILayer<T>> { convolution, expand, outputs };
    }

    /// <summary>
    /// Replaces the mixer stack by the published adaptive patching levels (Ekambaram et al. 2024): level i reads
    /// 2^i times as many patches of 1/2^i of the width, coarsest split first, and each level has NumMixerLayers mixers.
    /// </summary>
    private IEnumerable<ILayer<T>> WithAdaptivePatching(List<ILayer<T>> layers)
    {
        const int EmbeddingLayers = 2, HeadLayers = 2;
        int patches = _contextLength / _patchLength;

        foreach (var layer in layers.Take(EmbeddingLayers)) yield return layer;
        for (int level = AdaptivePatchingLevels - 1; level >= 0; level--)
        {
            int factor = PatchFactor(level, _hiddenDimension);
            if (factor > 1) yield return new ReshapeLayer<T>(new[] { patches * factor, _hiddenDimension / factor });
            for (int block = 0; block < _numMixerLayers; block++)
            {
                yield return new MLPMixerBlockLayer<T>(patches * factor, _hiddenDimension / factor, _expansionFactor);
                if (_dropout > 0) yield return new DropoutLayer<T>(_dropout);
            }
            if (factor > 1) yield return new ReshapeLayer<T>(new[] { patches, _hiddenDimension });
        }
        foreach (var layer in layers.Skip(layers.Count - HeadLayers)) yield return layer;
    }

    /// <summary>The number of levels of the released TinyTimeMixers models.</summary>
    private const int AdaptivePatchingLevels = 3;

    /// <summary>How often a level splits each patch: 2^level, or not at all where that leaves a width of 4 or less.</summary>
    private static int PatchFactor(int level, int width)
    {
        int factor = 1 << level;
        return width / factor <= 4 ? 1 : factor;
    }

    /// <inheritdoc/>
    protected override void ValidateCustomLayers(List<ILayer<T>> layers)
    {
        base.ValidateCustomLayers(layers);
        if (layers.Count < 3)
        {
            throw new ArgumentException(
                "TinyTimeMixers requires at least 3 layers (patch embed, mixer, output head).",
                nameof(layers));
        }
    }

    private static void ValidateOptions(TinyTimeMixersOptions<T> options)
    {
        var errors = new List<string>();

        if (options.ContextLength < 1)
            errors.Add("ContextLength must be at least 1.");
        if (options.ForecastHorizon < 1)
            errors.Add("ForecastHorizon must be at least 1.");
        if (options.PatchLength < 1)
            errors.Add("PatchLength must be at least 1.");
        if (options.ContextLength % options.PatchLength != 0)
            errors.Add("ContextLength must be divisible by PatchLength.");
        if (options.HiddenDimension < 1)
            errors.Add("HiddenDimension must be at least 1.");
        if (options.NumMixerLayers < 1)
            errors.Add("NumMixerLayers must be at least 1.");
        if (options.ExpansionFactor < 1)
            errors.Add("ExpansionFactor must be at least 1.");
        if (options.DropoutRate < 0 || options.DropoutRate >= 1)
            errors.Add("DropoutRate must be between 0 and 1 (exclusive).");
        if (options.NumFeatures < 1)
            errors.Add("NumFeatures must be at least 1.");
        if (options.UseAdaptivePatching == true
            && Enumerable.Range(0, AdaptivePatchingLevels).Any(level => options.HiddenDimension % PatchFactor(level, options.HiddenDimension) != 0))
            errors.Add("HiddenDimension must be divisible by 4 when UseAdaptivePatching is true.");

        if (options.QuantileLevels is { Length: > 0 } levels)
        {
            var sorted = levels.OrderBy(level => level).ToArray();
            bool inRange = sorted.All(level => level > 0 && level < 1);
            if (!inRange || sorted.Distinct().Count() != sorted.Length || sorted.Length % 2 == 0
                || Math.Abs(sorted[sorted.Length / 2] - 0.5) > 1e-12)
                errors.Add("QuantileLevels must be different values between 0 and 1, as many below 0.5 as above it, and 0.5 itself.");
        }

        if (errors.Count > 0)
            throw new ArgumentException($"Invalid TinyTimeMixers options: {string.Join(", ", errors)}");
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
                { "NetworkType", "TinyTimeMixers" },
                { "ContextLength", _contextLength },
                { "ForecastHorizon", _forecastHorizon },
                { "PatchLength", _patchLength },
                { "HiddenDimension", _hiddenDimension },
                { "NumMixerLayers", _numMixerLayers },
                { "ExpansionFactor", _expansionFactor },
                { "ModelSize", _modelSize.ToString() },
                { "UseNativeMode", _useNativeMode },
                { "NumFeatures", _numFeatures },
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
        if (quantiles is { Length: > 0 })
        {
            if (!_useNativeMode)
                throw new NotSupportedException(
                    "An ONNX TinyTimeMixers does not support quantile forecasting: only its point forecast is read. Use the native model.");
            if (_quantileHead is null)
                throw new NotSupportedException(
                    "This TinyTimeMixers does not support quantile forecasting: it was built without quantile levels. Set "
                    + "QuantileLevels and train the model.");
            ForecastQuantiles<T>.ValidateLevels(quantiles);
            return ForecastQuantiles<T>.SelectTrained(TrainedQuantiles(historicalData), _quantileLevels, quantiles);
        }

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
            ["NumMixerLayers"] = NumOps.FromDouble(_numMixerLayers),
            ["LastLoss"] = lastLoss
        };
    }

    #endregion

    #region Forward/Backward Pass

    /// <summary>
    /// Performs the full native forward pass through the TTM MLP-Mixer architecture.
    /// </summary>
    private Tensor<T> ForwardNative(Tensor<T> input)
    {
        if (_quantileHead is null)
        {
            var forecast = NormalizedForecast(input, out var mean, out var deviation);
            var point = DenormalizeInstance(forecast, mean, deviation);
            return input.Rank == 1 ? Engine.Reshape(point, new[] { point.Shape[1] }) : point;
        }

        // With a quantile head the point forecast is its median, as published.
        var quantiles = TrainedQuantiles(input);
        var median = Engine.TensorNarrow(quantiles, 2, _quantileLevels.Length / 2, 1);
        return Engine.Reshape(
            median, input.Rank == 1 ? new[] { quantiles.Shape[1] } : new[] { quantiles.Shape[0], quantiles.Shape[1] });
    }

    /// <summary>The layer chain's forecast, [batch, horizon], before it is mapped back to the input's scale.</summary>
    private Tensor<T> NormalizedForecast(Tensor<T> input, out Vector<T> mean, out Vector<T> deviation)
    {
        // TTM (Ekambaram et al., 2024) is an MLP-Mixer over patches. The
        // helper emits a flat, sequentially-composable Layers list
        // (ReshapeLayer → DenseLayer (patch embed) → N × MLPMixerBlockLayer
        // (+ optional DropoutLayer) → FlattenLayer → DenseLayer (forecast
        // head)). MLP-Mixer is non-causal by design — each block applies a
        // temporal MLP across the patch axis followed by a channel MLP, so
        // there is no causal mask to apply. The per-mixer transpose handling
        // is now internal to MLPMixerBlockLayer.
        var current = NormalizeInstanceReversibly(input, out mean, out deviation);
        int batch = input.Rank == 1 ? 1 : input.Shape[0];
        if (current.Rank == 1) current = Engine.Reshape(current, new[] { 1, current.Length });
        foreach (var layer in Layers)
            current = layer.Forward(current);
        return Engine.Reshape(current, new[] { batch, current.Length / batch });
    }

    /// <summary>
    /// [batch, horizon, levels] quantiles in the input's scale. The head moves the point forecast to the median and adds
    /// positive steps away from it, so the quantiles are always in order.
    /// </summary>
    private Tensor<T> TrainedQuantiles(Tensor<T> input)
    {
        if (_quantileHead is not { Count: 3 } head)
            throw new InvalidOperationException("The TinyTimeMixers quantile head was not built.");
        var forecast = NormalizedForecast(input, out var mean, out var deviation);
        int batch = forecast.Shape[0];
        int horizon = forecast.Shape[1];
        var center = Engine.Reshape(forecast, new[] { batch, horizon, 1 });

        // Each step with its two neighbors, zero beyond the ends.
        var edge = new Tensor<T>(new[] { batch, 1, 1 });
        var padded = Engine.TensorConcatenate(new[] { edge, center, edge }, 1);
        var windows = Engine.TensorConcatenate(new[]
        {
            Engine.TensorNarrow(padded, 1, 0, horizon), Engine.TensorNarrow(padded, 1, 1, horizon), Engine.TensorNarrow(padded, 1, 2, horizon),
        }, 2);
        var features = head[0].Forward(windows);

        // Instance normalization over the horizon.
        var centered = Engine.TensorSubtract(features, Engine.ReduceMean(features, new[] { 1 }, keepDims: true));
        var variance = Engine.ReduceMean(Engine.TensorSquare(centered), new[] { 1 }, keepDims: true);
        var normalized = Engine.TensorDivide(centered, Engine.TensorSqrt(Engine.TensorAddScalar(variance, NumOps.FromDouble(1e-5))));
        var raw = head[2].Forward(head[1].Forward(normalized));

        // The outputs are the median's shift, the steps down from it, then the steps up, nearest level first.
        int side = _quantileLevels.Length / 2;
        var levels = new Tensor<T>[_quantileLevels.Length];
        levels[side] = Engine.TensorAdd(center, Engine.TensorNarrow(raw, 2, 0, 1));
        for (int k = 1; k <= side; k++)
        {
            levels[side - k] = Engine.TensorSubtract(levels[side - k + 1], Step(raw, k));
            levels[side + k] = Engine.TensorAdd(levels[side + k - 1], Step(raw, side + k));
        }

        return DenormalizeInstance(Engine.TensorConcatenate(levels, 2), mean, deviation);
    }

    private Tensor<T> Step(Tensor<T> raw, int index)
        => Engine.TensorAddScalar(Engine.Softplus(Engine.TensorNarrow(raw, 2, index, 1)), NumOps.FromDouble(1e-6));

    /// <inheritdoc/>
    /// <remarks>
    /// With quantile levels, the published loss: the mean pinball loss over levels and steps, in the input's scale. A loss
    /// passed to the constructor is added, on the median. Without levels, the standard loss on the point forecast.
    /// </remarks>
    protected override IReadOnlyList<Training.TrainingObjective<T>>? DefineTrainingObjectives(Tensor<T> input, Tensor<T> target)
    {
        int batch = input.Rank == 1 ? 1 : input.Shape[0];
        // A target of another shape gets the standard step and its error.
        if (!_useNativeMode || _quantileHead is null || target.Length != batch * _forecastHorizon) return null;
        return new[]
        {
            new Training.TrainingObjective<T>(new[] { input, target }, data => TrainingLoss(data[0], data[1])) { Optimizer = _optimizer }
        };
    }

    private Tensor<T> TrainingLoss(Tensor<T> input, Tensor<T> target)
    {
        var quantiles = TrainedQuantiles(input);
        var shape = new[] { quantiles.Shape[0], quantiles.Shape[1] };
        var actual = Engine.Reshape(target, shape);
        var loss = Engine.ReduceMean(
            ForecastQuantiles<T>.PinballLoss(quantiles, actual, _quantileLevels), new[] { 0, 1, 2 }, keepDims: false);
        if (LossFunction is PublishedForecastLoss<T>) return loss;

        var median = Engine.Reshape(Engine.TensorNarrow(quantiles, 2, _quantileLevels.Length / 2, 1), shape);
        var custom = LossFunction.ComputeTapeLoss(median, actual);
        return Engine.TensorAdd(custom, Engine.Reshape(loss, custom._shape));
    }

    /// <inheritdoc/>
    /// <remarks>
    /// The native forward path normalizes the series and adds a batch axis before
    /// the helper-created patch reshape. The base activation walker skips that
    /// preparation, so a raw rank-1 series is interpreted as 512 samples of one
    /// element instead of one 512-element sample. Mirror <see cref="ForwardNative"/>
    /// so introspection observes the actual TTM layer activations.
    /// </remarks>
    public override Dictionary<string, Tensor<T>> GetNamedLayerActivations(Tensor<T> input)
    {
        if (!_useNativeMode)
            return base.GetNamedLayerActivations(input);

        bool wasTraining = IsTrainingMode;
        SetTrainingMode(false);
        try
        {
            var activations = new Dictionary<string, Tensor<T>>();
            var current = ApplyInstanceNormalization(input);
            if (current.Rank == 1)
                current = current.Reshape(new[] { 1, current.Length });

            for (int i = 0; i < Layers.Count; i++)
            {
                current = Layers[i].Forward(current);
                activations[$"Layer_{i}_{Layers[i].GetType().Name}"] = current.Clone();
            }

            return activations;
        }
        finally
        {
            SetTrainingMode(wasTraining);
        }
    }

    /// <summary>
    /// Runs inference using the ONNX model.
    /// </summary>
    protected override Tensor<T> ForecastOnnx(Tensor<T> input)
    {
        if (OnnxSession == null)
            throw new InvalidOperationException("ONNX session is not initialized.");

        int batchSize = input.Shape[0];
        int seqLen = input.Shape.Length > 1 ? input.Shape[1] : input.Length;
        int features = input.Shape.Length > 2 ? input.Shape[2] : 1;

        var inputData = new float[batchSize * seqLen * features];
        NumOps.ToFloatSpan(input.AsSpan().Slice(0, Math.Min(input.Length, inputData.Length)), inputData.AsSpan(0, Math.Min(input.Length, inputData.Length)));

        var inputTensor = new OnnxTensors.DenseTensor<float>(
            inputData, new[] { batchSize, seqLen, features });

        var inputs = new List<NamedOnnxValue>
        {
            NamedOnnxValue.CreateFromTensor("input", inputTensor)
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
        // The native layout includes each adaptive mixing level at its actual width.
        if (_useNativeMode) return (int)Math.Min(ParameterCount, int.MaxValue);

        // ONNX models have no local layers. Keep the architecture estimate for them.
        int numPatches = _contextLength / _patchLength;
        int patchInputSize = _patchLength * _numFeatures;
        int expandedDim = _hiddenDimension * _expansionFactor;

        // Patch embedding
        long total = (long)patchInputSize * _hiddenDimension + _hiddenDimension;

        // Mixer layers (per block: temporal MLP + channel MLP)
        long perBlock = 2L * numPatches * expandedDim + expandedDim + numPatches; // temporal
        perBlock += 2L * _hiddenDimension * expandedDim + expandedDim + _hiddenDimension; // channel
        total += perBlock * _numMixerLayers;

        // Final norm + output head
        total += 2L * _hiddenDimension; // norm
        total += (long)numPatches * _hiddenDimension * _forecastHorizon; // output

        return (int)Math.Min(total, int.MaxValue);
    }

    #endregion
}
