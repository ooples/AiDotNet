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
namespace AiDotNet.Finance.Forecasting.Transformers;

/// <summary>
/// Temporal Fusion Transformer (TFT) neural network for multi-horizon time series forecasting.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (typically float or double).</typeparam>
/// <remarks>
/// <para>
/// TFT is a state-of-the-art architecture that combines high-performance multi-horizon forecasting
/// with interpretable insights. It uses variable selection networks, gating mechanisms, and
/// self-attention to handle multiple input types (static, known future, unknown observed).
/// </para>
/// <para>
/// <b>For Beginners:</b> TFT is like a smart assistant that considers different types of information:
/// - <b>Static features:</b> Things that don't change (e.g., store location)
/// - <b>Known future inputs:</b> Things we know ahead (e.g., holidays, promotions)
/// - <b>Unknown inputs:</b> Historical data we can only observe (e.g., past sales)
///
/// Key innovations:
/// - <b>Variable Selection:</b> Automatically finds which features matter most
/// - <b>Gated Skip Connections:</b> Helps information flow through the network
/// - <b>Interpretable Attention:</b> Shows which time periods influenced predictions
/// </para>
/// <para>
/// <b>Reference:</b> Lim et al., "Temporal Fusion Transformers for Interpretable Multi-horizon
/// Time Series Forecasting", International Journal of Forecasting 2021.
/// https://arxiv.org/abs/1912.09363
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Create a Temporal Fusion Transformer for multi-horizon forecasting
/// // Handles static, known-future, and observed inputs with variable selection
/// var architecture = new NeuralNetworkArchitecture&lt;double&gt;(
///     inputType: InputType.OneDimensional,
///     taskType: NeuralNetworkTaskType.Regression,
///     inputSize: 7, outputSize: 7); // 7 series in, the same 7 series forecast PredictionHorizon steps ahead
///
/// // Training mode with variable selection and interpretable attention
/// var model = new TFT&lt;double&gt;(architecture);
///
/// // ONNX inference mode with pre-trained model
/// var onnxModel = new TFT&lt;double&gt;(architecture, "tft_retail.onnx");
/// </code>
/// </example>
[ModelDomain(ModelDomain.Finance)]
[ModelDomain(ModelDomain.TimeSeries)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelCategory(ModelCategory.Transformer)]
[ModelTask(ModelTask.Forecasting)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("Temporal Fusion Transformers for Interpretable Multi-horizon Time Series Forecasting", "https://arxiv.org/abs/1912.09363", Year = 2021, Authors = "Bryan Lim, Sercan O. Arik, Nicolas Loeff, Tomas Pfister")]
public partial class TFT<T> : ForecastingModelBase<T>, ITrainingObjectiveProvider<T>
{
    #region Execution Mode

    /// <summary>
    /// Indicates whether this network uses native layers (true) or ONNX model (false).
    /// </summary>
    private readonly bool _useNativeMode;

    #endregion

    
    #region Native Mode Fields

    /// <summary>
    /// Variable selection network for static features.
    /// </summary>
    private ILayer<T>? _staticVariableSelection;

    /// <summary>
    /// Variable selection network for encoder (historical) features.
    /// </summary>
    private ILayer<T>? _encoderVariableSelection;

    /// <summary>
    /// Variable selection network for decoder (future) features.
    /// </summary>
    private ILayer<T>? _decoderVariableSelection;

    /// <summary>
    /// LSTM encoder for processing historical sequence.
    /// </summary>
    private ILayer<T>? _lstmEncoder;

    /// <summary>
    /// LSTM decoder for processing future sequence.
    /// </summary>
    private ILayer<T>? _lstmDecoder;

    /// <summary>
    /// Gated residual network layers.
    /// </summary>
    private readonly List<ILayer<T>> _grnLayers = [];

    /// <summary>
    /// Interpretable multi-head attention layer.
    /// </summary>
    private ILayer<T>? _attentionLayer;

    /// <summary>
    /// Final layer normalization.
    /// </summary>
    private ILayer<T>? _finalNorm;

    /// <summary>
    /// Output projection layer for quantile predictions.
    /// </summary>
    private ILayer<T>? _outputProjection;

    /// <summary>
    /// Instance normalization mean (for RevIN).
    /// </summary>
    [Scratch]
    private Tensor<T>? _instanceMean;

    /// <summary>
    /// Instance normalization standard deviation (for RevIN).
    /// </summary>
    [Scratch]
    private Tensor<T>? _instanceStd;

    #endregion

    #region Shared Fields

    /// <summary>
    /// The optimizer for training.
    /// </summary>
    private readonly IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> _optimizer;

    /// <summary>
    /// The loss function for training.
    /// </summary>
    private readonly ILossFunction<T> _lossFunction;
    private readonly TemporalFusionTransformerOptions<T> _options;

    /// <summary>
    /// The input sequence length (lookback window).
    /// </summary>
    private int _sequenceLength;

    /// <summary>
    /// The prediction horizon.
    /// </summary>
    private int _predictionHorizon;

    /// <summary>
    /// The number of input features.
    /// </summary>
    private int _numFeatures;

    /// <summary>
    /// Hidden state size for the model.
    /// </summary>
    private int _hiddenSize;

    /// <summary>
    /// Number of attention heads.
    /// </summary>
    private int _numHeads;

    /// <summary>
    /// Number of transformer/GRN layers.
    /// </summary>
    private int _numLayers;

    /// <summary>
    /// Dropout rate for regularization.
    /// </summary>
    private double _dropout;

    /// <summary>
    /// Quantile levels for probabilistic forecasting.
    /// </summary>
    private double[] _quantileLevels;

    /// <summary>
    /// Whether to use variable selection networks.
    /// </summary>
    private bool _useVariableSelection;

    /// <summary>
    /// Size of static covariate inputs.
    /// </summary>
    private int _staticCovariateSize;

    /// <summary>
    /// Whether to use instance normalization (RevIN).
    /// </summary>
    private bool _useInstanceNormalization;

    #endregion

    #region IForecastingModel Properties

    /// <inheritdoc/>
    public override int SequenceLength => _sequenceLength;

    /// <inheritdoc/>
    public override int PredictionHorizon => _predictionHorizon;

    /// <inheritdoc/>
    public override int NumFeatures => _numFeatures;

    /// <inheritdoc/>
    public override int PatchSize => 1; // TFT doesn't use patching

    /// <inheritdoc/>
    public override int Stride => 1;

    /// <inheritdoc/>
    public override bool IsChannelIndependent => false; // TFT processes all channels together

    /// <inheritdoc/>
    public override bool UseNativeMode => _useNativeMode;

    #endregion

    #region Constructors

    /// <summary>
    /// Creates a TFT model with default configuration for native training.
    /// </summary>
    public TFT()
        : this(new NeuralNetworkArchitecture<T>(
            inputType: InputType.OneDimensional,
            taskType: NeuralNetworkTaskType.Regression,
            inputSize: 1,
            outputSize: 1))
    {
    }

    /// <summary>
    /// Creates a TFT network using pretrained ONNX model.
    /// </summary>
    /// <param name="architecture">The neural network architecture configuration.</param>
    /// <param name="onnxModelPath">Path to the ONNX model file.</param>
    /// <param name="options">Configuration options for the model.</param>
    /// <param name="optimizer">Optional optimizer for fine-tuning.</param>
    /// <param name="lossFunction">Optional loss function.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Use this constructor when you have a pretrained ONNX model.
    /// ONNX models are pre-trained and ready to use for predictions immediately.
    /// </para>
    /// </remarks>
    public TFT(
        NeuralNetworkArchitecture<T> architecture,
        string onnxModelPath,
        TemporalFusionTransformerOptions<T>? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null)
        : base(architecture, lossFunction ?? new MeanSquaredErrorLoss<T>(), 1.0)
    {
        if (string.IsNullOrWhiteSpace(onnxModelPath))
            throw new ArgumentException("ONNX model path cannot be null or empty.", nameof(onnxModelPath));
        if (!File.Exists(onnxModelPath))
            throw new FileNotFoundException($"ONNX model not found: {onnxModelPath}");

        options ??= new TemporalFusionTransformerOptions<T>();
        _options = options;
        Options = _options;

        _useNativeMode = false;
        OnnxSession = new InferenceSession(onnxModelPath);
        OnnxModelPath = onnxModelPath;

        // The rate this model publishes on its own options. Built bare, the optimizer
        // would use its own default instead and LearningRate would be configuration that
        // nothing reads — the defect that diverged MusicFlamingo's training.
        _optimizer = optimizer ?? new AdamOptimizer<T, Tensor<T>, Tensor<T>>(this,
            new AiDotNet.Models.Options.AdamOptimizerOptions<T, Tensor<T>, Tensor<T>>
            { InitialLearningRate = _options.LearningRate });
        _lossFunction = lossFunction ?? new MeanSquaredErrorLoss<T>();

        _sequenceLength = options.LookbackWindow;
        _predictionHorizon = options.ForecastHorizon;
        _numFeatures = ArchitectureAgreement.SequenceFeatureCount(architecture);
        _hiddenSize = options.HiddenSize;
        _numHeads = options.NumAttentionHeads;
        _numLayers = options.NumLayers;
        _dropout = options.DropoutRate;
        _quantileLevels = ValidatedLevels(options.QuantileLevels);
        _useVariableSelection = options.UseVariableSelection;
        _staticCovariateSize = options.StaticCovariateSize;
        _useInstanceNormalization = true;
    }

    /// <summary>
    /// Creates a TFT network in native mode for training from scratch.
    /// </summary>
    /// <param name="architecture">The neural network architecture configuration.</param>
    /// <param name="options">Configuration options for the model.</param>
    /// <param name="optimizer">Optional optimizer.</param>
    /// <param name="lossFunction">
    /// Not used by <c>Train</c>, which minimizes the paper's quantile loss over <c>QuantileLevels</c>.
    /// </param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Use this constructor to train a new TFT model from scratch.
    /// TFT excels at:
    /// - Multi-horizon forecasting (predicting multiple future time steps)
    /// - Handling mixed input types (static, known future, historical)
    /// - Providing interpretable attention weights
    /// </para>
    /// </remarks>
    public TFT(
        NeuralNetworkArchitecture<T> architecture,
        TemporalFusionTransformerOptions<T>? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null)
        : base(architecture, lossFunction ?? new MeanSquaredErrorLoss<T>(), 1.0)
    {
        options ??= new TemporalFusionTransformerOptions<T>();
        _options = options;
        Options = _options;

        _useNativeMode = true;
        OnnxSession = null;
        OnnxModelPath = null;

        // The rate this model publishes on its own options. Built bare, the optimizer
        // would use its own default instead and LearningRate would be configuration that
        // nothing reads — the defect that diverged MusicFlamingo's training.
        _optimizer = optimizer ?? new AdamOptimizer<T, Tensor<T>, Tensor<T>>(this,
            new AiDotNet.Models.Options.AdamOptimizerOptions<T, Tensor<T>, Tensor<T>>
            { InitialLearningRate = _options.LearningRate });
        _lossFunction = lossFunction ?? new MeanSquaredErrorLoss<T>();

        _sequenceLength = options.LookbackWindow;
        _predictionHorizon = options.ForecastHorizon;
        _numFeatures = ArchitectureAgreement.SequenceFeatureCount(architecture);
        _hiddenSize = options.HiddenSize;
        _numHeads = options.NumAttentionHeads;
        _numLayers = options.NumLayers;
        _dropout = options.DropoutRate;
        _quantileLevels = ValidatedLevels(options.QuantileLevels);
        _useVariableSelection = options.UseVariableSelection;
        _staticCovariateSize = options.StaticCovariateSize;
        _useInstanceNormalization = true;

        InitializeLayers();
    }

    #endregion

    /// <summary>A copy of the levels, refused unless there is at least one and each lies strictly between 0 and 1.</summary>
    private static double[] ValidatedLevels(double[]? levels)
    {
        if (levels is not { Length: > 0 })
            throw new ArgumentException("TFT needs at least one level in QuantileLevels.", nameof(levels));
        ForecastQuantiles<T>.ValidateLevels(levels);
        return (double[])levels.Clone();
    }

    #region Initialization

    /// <summary>
    /// Initializes the neural network layers for TFT.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> TFT has several specialized components:
    /// </para>
    /// <para>
    /// <list type="number">
    /// <item><b>Variable Selection Networks:</b> Learn which input features matter most</item>
    /// <item><b>LSTM Encoder/Decoder:</b> Process sequential patterns in the data</item>
    /// <item><b>Gated Residual Networks:</b> Enable flexible information flow</item>
    /// <item><b>Interpretable Multi-head Attention:</b> Focus on important time periods</item>
    /// <item><b>Quantile Output:</b> Produce probabilistic forecasts</item>
    /// </list>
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
            // One linear output per feature and quantile level (Lim et al. 2021, Eq. 23).
            Layers.AddRange(LayerHelper<T>.CreateDefaultTFTLayers(
                _sequenceLength, _predictionHorizon, _numFeatures * _quantileLevels.Length,
                _hiddenSize, _numHeads, _numLayers, _dropout));

            ExtractLayerReferences();
        }
    }

    /// <summary>
    /// Extracts references to specific layers from the layer collection.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> TFT has many specialized components that need to be
    /// accessed during the forward pass. This organizes them for efficient access.
    /// </para>
    /// </remarks>
    private void ExtractLayerReferences()
    {
        // Idempotent: runs in the ctor AND after deserialize; clear the GRN list
        // first so the second call rebinds rather than appending a doubled stack
        // (which makes a clone diverge from the original).
        _grnLayers.Clear();

        int idx = 0;

        // Variable selection networks
        if (_useVariableSelection && Layers.Count > idx)
        {
            _staticVariableSelection = Layers[idx++];
            if (Layers.Count > idx)
                _encoderVariableSelection = Layers[idx++];
            if (Layers.Count > idx)
                _decoderVariableSelection = Layers[idx++];
        }

        // LSTM encoder/decoder
        if (Layers.Count > idx)
            _lstmEncoder = Layers[idx++];
        if (Layers.Count > idx)
            _lstmDecoder = Layers[idx++];

        // GRN layers
        for (int i = 0; i < _numLayers && idx < Layers.Count; i++)
        {
            _grnLayers.Add(Layers[idx++]);
        }

        // Attention and output
        if (Layers.Count > idx)
            _attentionLayer = Layers[idx++];
        if (Layers.Count > idx)
            _finalNorm = Layers[idx++];
        if (Layers.Count > idx)
            _outputProjection = Layers[idx];
    }

    /// <summary>
    /// Validates that custom layers meet TFT's architectural requirements.
    /// </summary>
    /// <param name="layers">The list of custom layers to validate.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> TFT requires minimum layers for LSTM processing and output.
    /// </para>
    /// </remarks>
    protected override void ValidateCustomLayers(List<ILayer<T>> layers)
    {
        base.ValidateCustomLayers(layers);
        if (layers.Count < 4)
        {
            throw new ArgumentException(
                "TFT requires at least 4 layers: LSTM encoder, LSTM decoder, attention, and output projection.",
                nameof(layers));
        }
    }

    #endregion

    #region NeuralNetworkBase Overrides

    /// <inheritdoc/>
    public override bool SupportsTraining => _useNativeMode;

    /// <inheritdoc/>
    /// <remarks>
    /// The quantile loss of Lim et al. 2021 (Eq. 24-25): the pinball losses of all levels summed, averaged over the
    /// forecast values.
    /// </remarks>
    protected override IReadOnlyList<Training.TrainingObjective<T>>? DefineTrainingObjectives(Tensor<T> input, Tensor<T> target)
        => _useNativeMode
            ? new[] { new Training.TrainingObjective<T>(new[] { input, target }, data => QuantileObjective(data[0], data[1])) }
            : null;

    private Tensor<T> QuantileObjective(Tensor<T> input, Tensor<T> target)
    {
        var loss = ForecastQuantiles<T>.PinballLoss(QuantileGrid(input), target, _quantileLevels);
        return Engine.TensorDivideScalar(Engine.ReduceSum(loss, null, keepDims: false), NumOps.FromDouble(target.Length));
    }

    TrainingObjectiveKind ITrainingObjectiveProvider<T>.TrainingObjectiveKind => TrainingObjectiveKind.Supervised;

    Tensor<T> ITrainingObjectiveProvider<T>.ResolveTrainingTarget(Tensor<T> input, Tensor<T> proposedTarget) => proposedTarget;

    /// <inheritdoc/>
    T ITrainingObjectiveProvider<T>.EvaluateTrainingObjective(Tensor<T> input, Tensor<T> target)
    {
        using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        return InInferenceMode(() => Engine.TensorSum(QuantileObjective(input, target)));
    }

    /// <inheritdoc/>
    /// <remarks>
    /// Declares the layout of the output head. A model saved before the head had one output per quantile level (version
    /// 0) holds a point forecast that was never trained for quantiles, so it is refused.
    /// </remarks>
    protected override void RegisterState(AiDotNet.Models.ModelStateRegistry<T> state)
    {
        base.RegisterState(state);
        state.DeclareLayoutVersion("TFT.$quantileHead", 1, saved =>
        {
            if (saved < 1)
                throw new InvalidDataException(
                    "This TFT model was saved by a version whose output held one point forecast instead of one value per "
                    + "quantile level, so it cannot be loaded. Train the model again and save it with this version.");
        });
    }

    // Predict and the training forward are deliberately NOT overridden. The base routes Predict through Forecast and the
    // training forward through ForecastChecked, so all three reach ForecastCore and share its RevIN normalization: the
    // network always sees normalized input and its output is always compared and returned in the de-normalized space.
    // The previous overrides skipped RevIN, so the network trained on raw-scale input and Forecast fed it normalized input.

    // UpdateParameters was an empty override, silently dropping every restore. The base
    // distributes the vector over the declared enumeration.
    /// <inheritdoc/>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the TFT model, GetModelMetadata performs a supporting step in the workflow. It keeps the TFT architecture pipeline consistent.
    /// </para>
    /// </remarks>
    public override ModelMetadata<T> GetModelMetadata()
    {
        return new ModelMetadata<T>
        {
            AdditionalInfo = new Dictionary<string, object>
            {
                { "NetworkType", "TFT" },
                { "SequenceLength", _sequenceLength },
                { "PredictionHorizon", _predictionHorizon },
                { "HiddenSize", _hiddenSize },
                { "NumHeads", _numHeads },
                { "NumLayers", _numLayers },
                { "QuantileLevels", _quantileLevels },
                { "UseVariableSelection", _useVariableSelection },
                { "UseNativeMode", _useNativeMode },
                { "ParameterCount", GetParameterCount() }
            },
            ModelDataProvider = () => _useNativeMode ? this.Serialize() : Array.Empty<byte>()
        };
    }

    /// <summary>
    /// Writes TFT-specific configuration during serialization.
    /// </summary>
    /// <param name="writer">Binary writer for output.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This saves TFT settings like hidden size and number of heads
    /// to a file so the model can be loaded later with the same configuration.
    /// </para>
    /// </remarks>


    /// <summary>
    /// Reads TFT-specific configuration during deserialization.
    /// </summary>
    /// <param name="reader">Binary reader for input.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This reads back TFT settings when loading a saved model
    /// and restores the model configuration.
    /// </para>
    /// </remarks>


    #endregion

    #region IForecastingModel Implementation

    /// <summary>
    /// Forecasts the horizon: the trained level nearest the median, or the requested quantiles.
    /// </summary>
    /// <param name="historicalData">The history [batch, time, features].</param>
    /// <param name="quantiles">
    /// The levels to return, each one of the options' <c>QuantileLevels</c>; null for a point forecast.
    /// </param>
    /// <returns>
    /// [batch, horizon, features], or [batch, horizon, features x levels] with the levels of one feature next to each
    /// other.
    /// </returns>
    /// <exception cref="ArgumentException">A requested level was not trained.</exception>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> TFT learns one output per quantile level, so it can only answer for the levels it was
    /// trained on. Each level is learned on its own, as in the paper, so neighboring levels can cross.
    /// </para>
    /// </remarks>
    protected override Tensor<T> ForecastCore(Tensor<T> historicalData, double[]? quantiles)
    {
        if (quantiles is { Length: > 0 })
            ForecastQuantiles<T>.ValidateLevels(quantiles);

        var grid = QuantileGrid(historicalData, out bool pointOnly);                                     // [B, H, F, Q]
        int batch = grid.Shape[0], horizon = grid.Shape[1], features = grid.Shape[2];
        if (quantiles is not { Length: > 0 })
        {
            var point = pointOnly ? grid : Engine.TensorNarrow(grid, 3, MedianLevelIndex(), 1).Contiguous();
            return Engine.Reshape(point, new[] { batch, horizon, features });
        }

        if (pointOnly)
            throw new NotSupportedException(
                "This TFT ONNX graph does not support quantile forecasting: it returns one value per step and feature, not "
                + "one per level in QuantileLevels. Pass null for a point forecast.");
        var selected = ForecastQuantiles<T>.SelectTrained(grid, _quantileLevels, quantiles).Contiguous();
        return Engine.Reshape(selected, new[] { batch, horizon, features * quantiles.Length });
    }

    /// <summary>The index of the trained level nearest 0.5, the point forecast.</summary>
    private int MedianLevelIndex()
    {
        int best = 0;
        for (int q = 1; q < _quantileLevels.Length; q++)
            if (Math.Abs(_quantileLevels[q] - 0.5) < Math.Abs(_quantileLevels[best] - 0.5)) best = q;
        return best;
    }

    private Tensor<T> QuantileGrid(Tensor<T> history) => QuantileGrid(history, out _);

    /// <summary>
    /// The forecast of every trained level, [batch, horizon, features, levels], in the units of the history. An ONNX
    /// graph that returns point forecasts gives a last axis of 1 and sets <paramref name="pointOnly"/>.
    /// </summary>
    private Tensor<T> QuantileGrid(Tensor<T> history, out bool pointOnly)
    {
        // The single normalization path: Predict (through Forecast), Forecast, the training forward and the training
        // objective all arrive here, so the network always sees RevIN-normalized input and returns, and is trained in,
        // the de-normalized output space. RevIN's statistics are per (instance, feature) over the time axis.
        history = AsBatch(history);
        if (_useInstanceNormalization)
        {
            history = ApplyInstanceNormalization(history);
        }
        else
        {
            _instanceMean = null;
            _instanceStd = null;
        }

        var output = _useNativeMode ? ForecastNative(history) : ForecastOnnx(history);
        int batch = history.Shape[0], point = batch * _predictionHorizon * _numFeatures;
        pointOnly = !_useNativeMode && output.Length == point;
        int levels = pointOnly ? 1 : _quantileLevels.Length;
        if (output.Length != point * levels)
            throw new InvalidOperationException(
                $"TFT's output holds {output.Length} values, but {batch} window(s) x {_predictionHorizon} steps x {_numFeatures} "
                + $"feature(s) x {levels} quantile level(s) need {point * levels}.");

        var grid = Engine.Reshape(output.Contiguous(), new[] { batch, _predictionHorizon, _numFeatures, levels });
        if (!_useInstanceNormalization)
            return grid;

        // RevIN's reverse broadcasts over axis 1 with the features last: [B, H, F, Q] -> [B, H x Q, F] and back.
        var featuresLast = Engine.TensorPermute(grid, new[] { 0, 1, 3, 2 }).Contiguous();
        var restored = ApplyRevIN(
            Engine.Reshape(featuresLast, new[] { batch, _predictionHorizon * levels, _numFeatures }), normalize: false);
        return Engine.TensorPermute(
            Engine.Reshape(restored, new[] { batch, _predictionHorizon, levels, _numFeatures }), new[] { 0, 1, 3, 2 }).Contiguous();
    }

    /// <summary>
    /// The history as [batch, time, features]. A rank-1 history is one window; a rank-2 history is one window
    /// [time, features], or [batch, time] windows of a one-feature model.
    /// </summary>
    private Tensor<T> AsBatch(Tensor<T> history)
    {
        if (history.Rank == 3) return history;
        if (history.Rank == 2 && _numFeatures == 1 && history.Shape[1] != 1)
            return Engine.Reshape(history.Contiguous(), new[] { history.Shape[0], history.Shape[1], 1 });
        if (history.Rank is 1 or 2 && history.Length % _numFeatures == 0)
            return Engine.Reshape(history.Contiguous(), new[] { 1, history.Length / _numFeatures, _numFeatures });
        throw new ArgumentException(
            $"TFT expects [batch, time, {_numFeatures}] input, got [{string.Join(", ", history.Shape.ToArray())}].", nameof(history));
    }

    /// <inheritdoc/>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the TFT model, AutoregressiveForecast produces predictions from input data. This is the main inference step of the TFT architecture.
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

            int stepsUsed = Math.Min(_predictionHorizon, stepsRemaining);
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
    /// <b>For Beginners:</b> In the TFT model, Evaluate performs a supporting step in the workflow. It keeps the TFT architecture pipeline consistent.
    /// </para>
    /// </remarks>
    public override Dictionary<string, T> Evaluate(Tensor<T> predictions, Tensor<T> actuals)
    {
        var metrics = new Dictionary<string, T>();

        // Calculate MSE
        var (mse, mae, count) = MeanSquaredAndAbsoluteError(predictions, actuals);

        metrics["MSE"] = mse;
        metrics["MAE"] = mae;
        metrics["RMSE"] = NumOps.Sqrt(mse);

        return metrics;
    }

    /// <inheritdoc/>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the TFT model, ApplyInstanceNormalization performs a supporting step in the workflow. It keeps the TFT architecture pipeline consistent.
    /// </para>
    /// </remarks>
    public override Tensor<T> ApplyInstanceNormalization(Tensor<T> input)
    {
        return ApplyRevIN(input, normalize: true);
    }

    /// <inheritdoc/>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the TFT model, GetFinancialMetrics calculates evaluation metrics. This summarizes how the TFT architecture is performing.
    /// </para>
    /// </remarks>
    public override Dictionary<string, T> GetFinancialMetrics()
    {
        return new Dictionary<string, T>
        {
            ["SequenceLength"] = NumOps.FromDouble(_sequenceLength),
            ["PredictionHorizon"] = NumOps.FromDouble(_predictionHorizon),
            ["HiddenSize"] = NumOps.FromDouble(_hiddenSize),
            ["NumHeads"] = NumOps.FromDouble(_numHeads),
            ["NumLayers"] = NumOps.FromDouble(_numLayers),
            ["NumQuantiles"] = NumOps.FromDouble(_quantileLevels.Length)
        };
    }

    #endregion

    #region Forward/Backward Pass

    /// <summary>
    /// Performs the forward pass through the TFT network.
    /// </summary>
    /// <param name="input">Input tensor of shape [batch, sequence_length, features].</param>
    /// <returns>Output tensor of shape [batch, prediction_horizon x features x quantile levels].</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> The TFT forward pass has several stages:
    /// 1. Variable Selection: Determine which features are important
    /// 2. LSTM Processing: Capture sequential dependencies
    /// 3. Gated Residual Networks: Process with skip connections
    /// 4. Attention: Focus on relevant time periods
    /// 5. Output: Generate predictions for each horizon step
    /// </para>
    /// </remarks>
    private Tensor<T> Forward(Tensor<T> input)
    {
        var current = input;

        // Variable selection (if enabled)
        if (_useVariableSelection && _encoderVariableSelection is not null)
        {
            current = _encoderVariableSelection.Forward(current);
        }

        // LSTM encoder
        if (_lstmEncoder is not null)
        {
            current = _lstmEncoder.Forward(current);
        }

        // Gated Residual Networks
        foreach (var grn in _grnLayers)
        {
            var grnOutput = grn.Forward(current);
            current = AddGatedConnection(current, grnOutput);
        }

        // Multi-head attention
        if (_attentionLayer is not null)
        {
            var attended = _attentionLayer.Forward(current);
            current = AddGatedConnection(current, attended);
        }

        // Final normalization
        if (_finalNorm is not null)
        {
            current = _finalNorm.Forward(current);
        }

        // Output projection
        if (_outputProjection is not null)
        {
            current = _outputProjection.Forward(current);
        }

        // The output head projects each token to a flat horizon x features x levels vector. Aggregate over the token
        // axis: [batch, horizon x features x levels]. Tape-connected.
        return current.Rank == 3 ? Engine.ReduceMean(current, new[] { 1 }, keepDims: false) : current;
    }

    /// <summary>
    /// Performs native mode forecasting.
    /// </summary>
    /// <param name="input">Input historical data.</param>
    /// <returns>Forecasted values.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Native mode uses the layers defined in this library
    /// for inference. This allows full control and training capability.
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
    /// <param name="input">Input historical data.</param>
    /// <returns>Forecasted values.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> ONNX mode uses a pre-trained model file for inference.
    /// This is typically faster but doesn't support training.
    /// </para>
    /// </remarks>
    protected override Tensor<T> ForecastOnnx(Tensor<T> input)
    {
        if (OnnxSession is null)
            throw new InvalidOperationException("ONNX session is not initialized.");

        // Convert to ONNX format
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

    #region Model-Specific Processing

    /// <summary>
    /// Adds a gated connection between input and processed output.
    /// </summary>
    /// <param name="input">Original input tensor.</param>
    /// <param name="processed">Processed tensor from layer.</param>
    /// <returns>Gated combination of input and processed tensors.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Gated connections allow the network to decide how much
    /// of the original input vs. processed output to use. This helps with gradient
    /// flow and allows the network to skip processing when it's not helpful.
    /// </para>
    /// </remarks>
    private Tensor<T> AddGatedConnection(Tensor<T> input, Tensor<T> processed)
    {
        if (input.Length != processed.Length)
        {
            // Add over the shared prefix, keep input's tail; a detached result shaped like input, as before.
            int minLen = Math.Min(input.Length, processed.Length);
            using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
            if (minLen == 0)
                return input.Clone();
            var aFlat = Engine.Reshape(input.Contiguous(), new[] { input.Length });
            var bFlat = Engine.Reshape(processed.Contiguous(), new[] { processed.Length });
            var head = Engine.TensorAdd(Engine.TensorNarrow(aFlat, 0, 0, minLen), Engine.TensorNarrow(bFlat, 0, 0, minLen));
            var combined = minLen == input.Length
                ? head
                : Engine.TensorConcatenate(new[] { head, Engine.TensorNarrow(aFlat, 0, minLen, input.Length - minLen) }, 0);
            return Engine.Reshape(combined, input._shape);
        }

        // Adaptive sigmoid gating: gate decides how much processed vs input to use
        var gate = Engine.Sigmoid(processed);
        var gatedProcessed = Engine.TensorMultiply(gate, processed);
        var ones = Engine.TensorFullLike(gate, NumOps.One);
        var inverseGate = Engine.TensorSubtract(ones, gate);
        var gatedInput = Engine.TensorMultiply(inverseGate, input);

        return Engine.TensorAdd(gatedInput, gatedProcessed);
    }

    /// <summary>
    /// Applies RevIN normalization/denormalization.
    /// </summary>
    /// <param name="input">Input tensor.</param>
    /// <param name="normalize">True to normalize, false to denormalize.</param>
    /// <returns>Normalized or denormalized tensor.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> RevIN (Reversible Instance Normalization) handles
    /// distribution shifts in time series data by normalizing at inference time
    /// and then reversing the normalization on the output.
    /// </para>
    /// </remarks>
    private Tensor<T> ApplyRevIN(Tensor<T> input, bool normalize)
    {
        if (normalize)
        {
            int batchSize = input.Shape[0];
            int seqLen = input.Shape[1];
            int features = input.Shape[2];

            T epsilon = NumOps.FromDouble(1e-5);
            using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();

            // Per (batch, feature) statistics over time: mean, then sqrt(population variance + eps).
            T count = NumOps.FromDouble(seqLen);
            var shape = new[] { batchSize, seqLen, features };
            var x = Engine.Reshape(input.Contiguous(), shape);
            var mean = Engine.TensorDivideScalar(Engine.ReduceSum(x, new[] { 1 }, true), count);
            var centered = Engine.TensorSubtract(x, Engine.TensorBroadcastTo(mean, shape));
            var variance = Engine.TensorDivideScalar(
                Engine.ReduceSum(Engine.TensorMultiply(centered, centered), new[] { 1 }, true), count);
            var std = Engine.TensorSqrt(Engine.TensorAddScalar(variance, epsilon));
            var normalized = Engine.TensorDivide(centered, Engine.TensorBroadcastTo(std, shape));
            if ((!TensorReductionHelper.AllFinite(Engine, mean) || !TensorReductionHelper.AllFinite(Engine, std))
                && TensorReductionHelper.AllFinite(Engine, x))
            {
                // In Half the sum of squared deviations over time passes 65504 long before the std does (40 steps near
                // 200 give 9e5), so the std was infinite and every normalized value 0: take the statistics in units of
                // each series' max |x| instead.
                (normalized, mean, std) = TensorReductionHelper.StandardizeRescaled(Engine, x, new[] { 1 }, 1e-5, seqLen);
            }

            _instanceMean = mean;
            _instanceStd = std;

            return Engine.Reshape(normalized, input._shape);
        }
        else
        {
            if (_instanceMean is null || _instanceStd is null)
                return input;

            // Check if input has at least 3 dimensions for denormalization
            if (input.Shape.Length < 3)
                return input;

            int batchSize = input.Shape[0];
            int horizonLen = input.Shape[1];
            int features = input.Shape[2];

            // Get the stored feature dimension from instance stats
            int storedFeatures = _instanceMean.Shape[2];

            // Common case (forecast feature count matches the normalized input):
            // tape-connected broadcast denorm so the loss has a gradient path back
            // to the layers. The manual per-element copy detached the graph and
            // zeroed all gradients. Stats are constants (paper-faithful reverse).
            if (features == storedFeatures && _instanceMean.Shape[0] == batchSize)
            {
                var scaledAll = Engine.TensorMultiply(input, _instanceStd);
                return Engine.TensorAdd(scaledAll, _instanceMean);
            }

            // Mismatch fallback: denormalize the leading storedFeatures, copy the rest. Batch rows
            // past the stored statistics reuse the last stored row. Detached, as before.
            using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
            var shape = new[] { batchSize, horizonLen, features };
            var x = Engine.Reshape(input.Contiguous(), shape);
            int scaledFeatures = Math.Min(features, storedFeatures);
            if (scaledFeatures == 0)
            {
                return Engine.Reshape(x.Clone(), input._shape);
            }

            var batchRows = new int[batchSize];
            for (int b = 0; b < batchSize; b++) batchRows[b] = Math.Min(b, _instanceMean.Shape[0] - 1);
            var rowIndex = new Tensor<int>(new[] { batchSize }, new Vector<int>(batchRows));
            var headShape = new[] { batchSize, horizonLen, scaledFeatures };
            var meanRows = Engine.TensorBroadcastTo(
                Engine.TensorNarrow(Engine.TensorIndexSelect(_instanceMean, rowIndex, 0), 2, 0, scaledFeatures), headShape);
            var stdRows = Engine.TensorBroadcastTo(
                Engine.TensorNarrow(Engine.TensorIndexSelect(_instanceStd, rowIndex, 0), 2, 0, scaledFeatures), headShape);
            var head = Engine.TensorAdd(
                Engine.TensorMultiply(Engine.TensorNarrow(x, 2, 0, scaledFeatures).Contiguous(), stdRows), meanRows);
            var denormalized = scaledFeatures == features
                ? head
                : Engine.TensorConcatenate(new[] { head, Engine.TensorNarrow(x, 2, scaledFeatures, features - scaledFeatures).Contiguous() }, 2);

            return Engine.Reshape(denormalized, input._shape);
        }
    }

    #endregion

    #region Helper Methods

    /// <summary>
    /// Shifts input and appends predictions for autoregressive forecasting.
    /// </summary>
    /// <param name="input">Current input tensor.</param>
    /// <param name="predictions">Predictions to append.</param>
    /// <param name="steps">Number of steps to shift.</param>
    /// <returns>Shifted input tensor.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> For forecasting beyond the prediction horizon,
    /// we need to "roll" the input window forward, using our predictions
    /// as the new historical data.
    /// </para>
    /// </remarks>
    protected override Tensor<T> ShiftInputWithPredictions(Tensor<T> input, Tensor<T> predictions, int steps)
        => ForecastWindowOps.ShiftWindow(input, predictions, _sequenceLength, steps);

    /// <summary>
    /// Concatenates multiple prediction tensors.
    /// </summary>
    /// <param name="predictions">List of prediction tensors.</param>
    /// <param name="totalSteps">Total number of steps to include.</param>
    /// <returns>Concatenated predictions tensor.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> When forecasting multiple horizons autoregressively,
    /// we accumulate predictions and combine them into a single output.
    /// </para>
    /// </remarks>
    protected override Tensor<T> ConcatenatePredictions(List<Tensor<T>> predictions, int totalSteps)
        => ForecastWindowOps.ConcatenateLeadingSteps(predictions, totalSteps, _numFeatures);

    #endregion

    #region IDisposable

    /// <summary>
    /// Disposes resources used by the TFT model.
    /// </summary>
    /// <param name="disposing">True if disposing managed resources.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Proper disposal ensures that ONNX sessions and other
    /// resources are released when the model is no longer needed.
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

