using AiDotNet.LearningRateSchedulers;
using System.IO;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Finance.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.LossFunctions;
using AiDotNet.Models;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.Helpers;
using Microsoft.ML.OnnxRuntime;
using OnnxTensors = Microsoft.ML.OnnxRuntime.Tensors;

using AiDotNet.Finance.Base;
namespace AiDotNet.Finance.Forecasting.Transformers;

/// <summary>
/// Crossformer (Cross-Dimension Transformer) neural network for multivariate time series forecasting.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (typically float or double).</typeparam>
/// <remarks>
/// <para>
/// Crossformer uses a two-stage attention mechanism that captures both temporal dependencies
/// and cross-variable relationships simultaneously. It's particularly effective for multivariate
/// time series where different variables interact in complex ways.
/// </para>
/// <para>
/// <b>For Beginners:</b> Crossformer is designed for data where:
/// - Multiple variables influence each other (like stocks in the same sector)
/// - Both time patterns AND variable relationships matter
/// - You need to capture how one variable's past affects another's future
///
/// Key innovations:
/// - <b>Two-Stage Attention (TSA):</b> Alternates between cross-time and cross-dimension attention
/// - <b>Dimension-Segment Embedding:</b> Embeds each variable-segment pair
/// - <b>Hierarchical Structure:</b> Processes at multiple time scales
/// </para>
/// <para>
/// <b>Reference:</b> Zhang et al., "Crossformer: Transformer Utilizing Cross-Dimension
/// Dependency for Multivariate Time Series Forecasting", ICLR 2023.
/// https://openreview.net/forum?id=vSVLM2j9eie
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Create a Crossformer for multivariate forecasting with cross-dimension attention
/// // Captures both temporal and cross-variable dependencies simultaneously
/// var architecture = new NeuralNetworkArchitecture&lt;double&gt;(
///     inputType: InputType.OneDimensional,
///     taskType: NeuralNetworkTaskType.Regression,
///     inputHeight: 96, inputWidth: 7, inputDepth: 1, outputSize: 24);
///
/// // Training mode with two-stage attention (cross-time + cross-dimension)
/// var model = new Crossformer&lt;double&gt;(architecture);
///
/// // ONNX inference mode with pre-trained model
/// var onnxModel = new Crossformer&lt;double&gt;(architecture, "crossformer_weather.onnx");
/// </code>
/// </example>
[ModelDomain(ModelDomain.Finance)]
[ModelDomain(ModelDomain.TimeSeries)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelCategory(ModelCategory.Transformer)]
[ModelTask(ModelTask.Forecasting)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("Crossformer: Transformer Utilizing Cross-Dimension Dependency for Multivariate Time Series Forecasting", "https://openreview.net/forum?id=vSVLM2j9eie", Year = 2023, Authors = "Yunhao Zhang, Junchi Yan")]
[PaperOptimizer(OptimizerKind.Adam, LearningRate = 1e-4, ReferenceBatchSize = 32,
                Schedule = LearningRateSchedulerType.MultiStep, Milestones = [2, 4, 6, 8, 10], DecayRate = 0.5,
                ScheduleStepMode = SchedulerStepMode.StepPerEpoch, MaxGradientNorm = 0,
                Source = "Thinklab-SJTU/Crossformer, main_crossformer.py and utils/tools.py: Adam at an initial learning "
                        + "rate of 1e-4 with batches of 32 for 20 epochs, the rate halved after epochs 2, 4, 6, 8 and "
                        + "10 (lradj 'type1'), without gradient clipping.")]
public partial class Crossformer<T> : ForecastingModelBase<T>
{
    #region Execution Mode

    /// <summary>
    /// Indicates whether this network uses native layers (true) or ONNX model (false).
    /// </summary>
    private readonly bool _useNativeMode;

    #endregion

    
    #region Native Mode Fields

    /// <summary>
    /// Dimension-Segment Embedding layer.
    /// </summary>
    private ILayer<T>? _dseLayer;

    /// <summary>
    /// Cross-Time attention layers.
    /// </summary>
    private readonly List<ILayer<T>> _crossTimeAttentionLayers = [];

    /// <summary>
    /// Cross-Dimension attention layers.
    /// </summary>
    private readonly List<ILayer<T>> _crossDimAttentionLayers = [];

    /// <summary>
    /// Dropout layers between attention stages.
    /// </summary>
    private readonly List<ILayer<T>> _dropoutLayers = [];

    /// <summary>
    /// Learned position embedding of every (dimension, segment) token, the reference <c>enc_pos_embedding</c>.
    /// </summary>
    private ILayer<T>? _positionEmbedding;

    /// <summary>
    /// Layer normalization applied to the embedded tokens, the reference <c>pre_norm</c>.
    /// </summary>
    private ILayer<T>? _preNorm;

    /// <summary>
    /// Final layer normalization of a custom layer list (the default topology ends in the decoder instead).
    /// </summary>
    private ILayer<T>? _finalNorm;

    /// <summary>
    /// Learned position embedding of every forecast (dimension, segment) token, the reference <c>dec_pos_embedding</c>.
    /// </summary>
    private ILayer<T>? _decoderPositionEmbedding;

    /// <summary>Per decoder layer: attention over the variables of each forecast segment.</summary>
    private readonly List<ILayer<T>> _decoderCrossDimLayers = [];

    /// <summary>Per decoder layer: attention over each variable's forecast segments and to its encoder tokens.</summary>
    private readonly List<TransformerDecoderLayer<T>> _decoderLayers = [];

    /// <summary>Per decoder layer: the reference <c>linear_pred</c>, d_model to SegmentLength values per token.</summary>
    private readonly List<ILayer<T>> _decoderPredictionLayers = [];

    /// <summary>
    /// Output projection layer.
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
    private readonly CrossformerOptions<T> _options;

    /// <summary>
    /// The input sequence length.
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
    /// The segment length for cross-time attention.
    /// </summary>
    private int _segmentLength;

    /// <summary>
    /// The model dimension (embedding size).
    /// </summary>
    private int _modelDimension;

    /// <summary>
    /// Number of attention heads.
    /// </summary>
    private int _numHeads;

    /// <summary>
    /// Number of transformer layers.
    /// </summary>
    private int _numLayers;

    /// <summary>
    /// Dropout rate for regularization.
    /// </summary>
    private double _dropout;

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
    public override int PatchSize => _segmentLength; // Crossformer uses segments instead of patches

    /// <inheritdoc/>
    public override int Stride => _segmentLength;

    /// <inheritdoc/>
    public override bool IsChannelIndependent => false; // Crossformer explicitly models cross-channel dependencies

    /// <inheritdoc/>
    public override bool UseNativeMode => _useNativeMode;

    #endregion

    #region Constructors

    /// <summary>
    /// Creates a Crossformer network using pretrained ONNX model.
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
    public Crossformer(
        NeuralNetworkArchitecture<T> architecture,
        string onnxModelPath,
        CrossformerOptions<T>? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null)
        : base(architecture, lossFunction ?? options?.LossFunction ?? new MeanSquaredErrorLoss<T>(), 1.0)
    {
        if (string.IsNullOrWhiteSpace(onnxModelPath))
            throw new ArgumentException("ONNX model path cannot be null or empty.", nameof(onnxModelPath));
        if (!File.Exists(onnxModelPath))
            throw new FileNotFoundException($"ONNX model not found: {onnxModelPath}");

        options ??= new CrossformerOptions<T>();
        _options = options;
        Options = _options;

        _useNativeMode = false;
        OnnxSession = new InferenceSession(onnxModelPath);
        OnnxModelPath = onnxModelPath;

        // The rate this model publishes on its own options. Built bare, the optimizer
        // would use its own default instead and LearningRate would be configuration that
        // nothing reads — the defect that diverged MusicFlamingo's training.
        _optimizer = optimizer
    ?? CreateRecipeOptimizer(_options.LearningRate);
        if (optimizer is null) AdoptConfiguredOptimizer(_optimizer);
        else SetBaseTrainOptimizer(optimizer);
        _lossFunction = lossFunction ?? options.LossFunction ?? new MeanSquaredErrorLoss<T>();

        _sequenceLength = options.SequenceLength;
        _predictionHorizon = options.PredictionHorizon;
        _numFeatures = options.NumFeatures;
        _segmentLength = options.SegmentLength;
        _modelDimension = options.ModelDimension;
        _numHeads = options.NumHeads;
        _numLayers = options.NumLayers;
        _dropout = options.Dropout;
        _useInstanceNormalization = options.UseInstanceNormalization;
    }

    /// <summary>
    /// Creates a Crossformer network in native mode for training from scratch.
    /// </summary>
    /// <param name="architecture">The neural network architecture configuration.</param>
    /// <param name="options">Configuration options for the model.</param>
    /// <param name="optimizer">Optional optimizer.</param>
    /// <param name="lossFunction">Optional loss function.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Use this constructor to train a new Crossformer model from scratch.
    /// Crossformer excels at:
    /// - Multivariate forecasting with variable interactions
    /// - Capturing both temporal and cross-variable patterns
    /// - Handling data where variables influence each other
    /// </para>
    /// </remarks>
    public Crossformer(
        NeuralNetworkArchitecture<T> architecture,
        CrossformerOptions<T>? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null)
        : base(architecture, lossFunction ?? options?.LossFunction ?? new MeanSquaredErrorLoss<T>(), 1.0)
    {
        options ??= new CrossformerOptions<T>();
        var errors = options.Validate();
        if (errors.Count > 0)
            throw new ArgumentException($"Invalid options: {string.Join(" ", errors)}", nameof(options));

        _options = options;
        Options = _options;

        _useNativeMode = true;
        OnnxSession = null;
        OnnxModelPath = null;

        // The rate this model publishes on its own options. Built bare, the optimizer
        // would use its own default instead and LearningRate would be configuration that
        // nothing reads — the defect that diverged MusicFlamingo's training.
        _optimizer = optimizer
    ?? CreateRecipeOptimizer(_options.LearningRate);
        if (optimizer is null) AdoptConfiguredOptimizer(_optimizer);
        else SetBaseTrainOptimizer(optimizer);
        _lossFunction = lossFunction ?? options.LossFunction ?? new MeanSquaredErrorLoss<T>();

        _sequenceLength = options.SequenceLength;
        _predictionHorizon = options.PredictionHorizon;
        _numFeatures = options.NumFeatures;
        _segmentLength = options.SegmentLength;
        _modelDimension = options.ModelDimension;
        _numHeads = options.NumHeads;
        _numLayers = options.NumLayers;
        _dropout = options.Dropout;
        _useInstanceNormalization = options.UseInstanceNormalization;

        InitializeLayers();
    }

    #endregion

    #region Initialization

    /// <summary>
    /// Initializes the neural network layers for Crossformer.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Crossformer has several specialized components:
    /// </para>
    /// <para>
    /// <list type="number">
    /// <item><b>Dimension-Segment Embedding (DSE):</b> Embeds each variable-segment pair</item>
    /// <item><b>Cross-Time Attention:</b> Captures temporal dependencies within each variable</item>
    /// <item><b>Cross-Dimension Attention:</b> Captures relationships across variables</item>
    /// <item><b>Output Projection:</b> Maps to prediction horizon</item>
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
            Layers.Add(new CrossDimensionNetwork<T>(_sequenceLength, _predictionHorizon, _numFeatures, _segmentLength,
                _options.RouterTopK, _modelDimension, _numHeads, _numLayers, _options.FeedForwardDimension, _dropout,
                _options.AttentionDropout, _options.UsePreNorm));
        }
    }

    /// <summary>
    /// Points the layer fields at the current list when it is a chain of layers: a custom one, or that of a model saved
    /// before the network followed the reference, which loading puts in place of the constructor's.
    /// </summary>
    private void ReferToLayers()
    {
        if (Layers.Count > 1 && !ReferenceEquals(_dseLayer, Layers[0])) ExtractLayerReferences();
    }

    /// <summary>
    /// Extracts references to specific layers from the layer collection.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Crossformer has multiple types of layers that need
    /// to be accessed during the forward pass. This organizes them for efficient access.
    /// </para>
    /// </remarks>
    private void ExtractLayerReferences()
    {
        // Idempotent: runs in the ctor AND after deserialize; clear the per-block
        // lists first so the second call rebinds rather than appending a doubled
        // attention stack (which makes a clone diverge from the original).
        _crossTimeAttentionLayers.Clear();
        _crossDimAttentionLayers.Clear();
        _dropoutLayers.Clear();
        _decoderCrossDimLayers.Clear();
        _decoderLayers.Clear();
        _decoderPredictionLayers.Clear();
        _decoderPositionEmbedding = null;
        _finalNorm = null;
        _outputProjection = null;

        int idx = 0;

        // DSE layer (first dense layer)
        if (Layers.Count > idx)
            _dseLayer = Layers[idx++];

        // Position embedding and pre-norm of the default topology (custom layer lists may omit them).
        _positionEmbedding = null;
        _preNorm = null;
        if (idx + 1 < Layers.Count && Layers[idx] is LearnedPositionalEmbeddingLayer<T>)
        {
            _positionEmbedding = Layers[idx++];
            _preNorm = Layers[idx++];
        }

        // Two-Stage Attention layers (TSA)
        for (int i = 0; i < _numLayers && idx + 2 < Layers.Count; i++)
        {
            _crossTimeAttentionLayers.Add(Layers[idx++]);
            _crossDimAttentionLayers.Add(Layers[idx++]);
            _dropoutLayers.Add(Layers[idx++]);
        }

        // The default topology's decoder: its position embedding, then (cross-dimension, decoder, linear_pred) triples.
        if (_positionEmbedding is not null && idx < Layers.Count && Layers[idx] is LearnedPositionalEmbeddingLayer<T>)
        {
            _decoderPositionEmbedding = Layers[idx++];
            while (idx + 2 < Layers.Count && Layers[idx + 1] is TransformerDecoderLayer<T> decoder)
            {
                _decoderCrossDimLayers.Add(Layers[idx]);
                _decoderLayers.Add(decoder);
                _decoderPredictionLayers.Add(Layers[idx + 2]);
                idx += 3;
            }

            return;
        }

        // A custom layer list: final norm and output projection.
        if (Layers.Count > idx)
            _finalNorm = Layers[idx++];
        if (Layers.Count > idx)
            _outputProjection = Layers[idx];
    }

    /// <inheritdoc/>
    /// <remarks>
    /// The default topology is not a sequential chain: the segment embedding reads segments of <c>SegmentLength</c>
    /// steps, the attention stages run over regrouped tokens and the decoder over the forecast's tokens. The inherited
    /// walk would size the embedding from the architecture's feature width and the head from the token width, so the
    /// parameters read before the first forecast would not match those the forecast then resizes the layers to. Each
    /// layer is resolved here from the shape <see cref="ForwardSegments"/> feeds it, without drawing weights.
    /// </remarks>
    protected override void ResolveLazyLayerShapes()
    {
        ReferToLayers();
        if (!_useNativeMode || _positionEmbedding is null || _dseLayer is null)
        {
            base.ResolveLazyLayerShapes();
            return;
        }

        int segment = Math.Max(1, _segmentLength);
        int segments = (_sequenceLength + segment - 1) / segment;
        int tokens = _numFeatures * segments;
        int width = _modelDimension;
        ResolveShape(_dseLayer, new[] { 1, tokens, segment });
        ResolveShape(_positionEmbedding, new[] { 1, tokens, width });
        if (_preNorm is not null) ResolveShape(_preNorm, new[] { 1, tokens, width });
        for (int i = 0; i < _crossTimeAttentionLayers.Count; i++)
        {
            ResolveShape(_crossTimeAttentionLayers[i], new[] { _numFeatures, segments, width });
            if (i < _crossDimAttentionLayers.Count)
                ResolveShape(_crossDimAttentionLayers[i], new[] { segments, _numFeatures, width });
            if (i < _dropoutLayers.Count)
                ResolveShape(_dropoutLayers[i], new[] { 1, tokens, width });
        }

        if (_decoderPositionEmbedding is not null)
        {
            int forecastSegments = (_predictionHorizon + segment - 1) / segment;
            int forecastTokens = _numFeatures * forecastSegments;
            ResolveShape(_decoderPositionEmbedding, new[] { 1, forecastTokens, width });
            for (int i = 0; i < _decoderLayers.Count; i++)
            {
                ResolveShape(_decoderCrossDimLayers[i], new[] { forecastSegments, _numFeatures, width });
                ResolveShape(_decoderLayers[i], new[] { _numFeatures, forecastSegments, width });
                ResolveShape(_decoderPredictionLayers[i], new[] { 1, forecastTokens, width });
            }
        }

        if (_finalNorm is not null) ResolveShape(_finalNorm, new[] { 1, tokens, width });
        if (_outputProjection is not null) ResolveShape(_outputProjection, new[] { 1, tokens * width });
    }

    private static void ResolveShape(ILayer<T> layer, int[] inputShape)
    {
        // LayerNorm defers a speculative walk; the width this topology feeds it is authoritative.
        if (layer is LayerNormalizationLayer<T> norm)
            norm.ResolveArchitectureFeatureSizeOnly(inputShape[inputShape.Length - 1]);
        else if (layer is LayerBase<T> resolvable)
            resolvable.ResolveShapesOnly(inputShape);
    }

    /// <summary>
    /// Validates that custom layers meet Crossformer's architectural requirements.
    /// </summary>
    /// <param name="layers">The list of custom layers to validate.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Crossformer requires minimum layers for embedding,
    /// attention processing, and output projection.
    /// </para>
    /// </remarks>
    protected override void ValidateCustomLayers(List<ILayer<T>> layers)
    {
        base.ValidateCustomLayers(layers);
        if (layers.Count < 4)
        {
            throw new ArgumentException(
                "Crossformer requires at least 4 layers: DSE, cross-time attention, cross-dimension attention, and output projection.",
                nameof(layers));
        }
    }

    #endregion

    #region NeuralNetworkBase Overrides

    /// <inheritdoc/>
    public override bool SupportsTraining => _useNativeMode;

    /// <inheritdoc/>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the Crossformer model, Predict produces predictions from input data. This is the main inference step of the Crossformer architecture.
    /// </para>
    /// </remarks>
    protected override Tensor<T> PredictCore(Tensor<T> input)
    {
        return Forecast(input, null);
    }

    // UpdateParameters was an empty override, silently dropping every restore. The base
    // distributes the vector over the declared enumeration.
    /// <inheritdoc/>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the Crossformer model, GetModelMetadata performs a supporting step in the workflow. It keeps the Crossformer architecture pipeline consistent.
    /// </para>
    /// </remarks>
    public override ModelMetadata<T> GetModelMetadata()
    {
        return new ModelMetadata<T>
        {
            AdditionalInfo = new Dictionary<string, object>
            {
                { "NetworkType", "Crossformer" },
                { "SequenceLength", _sequenceLength },
                { "PredictionHorizon", _predictionHorizon },
                { "SegmentLength", _segmentLength },
                { "ModelDimension", _modelDimension },
                { "NumHeads", _numHeads },
                { "NumLayers", _numLayers },
                { "UseNativeMode", _useNativeMode },
                { "ParameterCount", GetParameterCount() }
            },
            ModelDataProvider = () => _useNativeMode ? this.Serialize() : Array.Empty<byte>()
        };
    }

    /// <summary>
    /// Writes Crossformer-specific configuration during serialization.
    /// </summary>
    /// <param name="writer">Binary writer for output.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This saves Crossformer settings like segment length and model dimension
    /// to a file so the model can be loaded later with the same configuration.
    /// </para>
    /// </remarks>


    /// <summary>
    /// Reads Crossformer-specific configuration during deserialization.
    /// </summary>
    /// <param name="reader">Binary reader for input.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This reads back Crossformer settings when loading a saved model
    /// and restores the model configuration.
    /// </para>
    /// </remarks>


    #endregion

    #region IForecastingModel Implementation

    /// <inheritdoc/>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the Crossformer model, Forecast produces predictions from input data. This is the main inference step of the Crossformer architecture.
    /// </para>
    /// </remarks>
    protected override Tensor<T> ForecastCore(Tensor<T> historicalData, double[]? quantiles)
    {
        if (historicalData is null) throw new ArgumentNullException(nameof(historicalData));
        if (historicalData.Rank == 2)
        {
            // One window [steps, features] gives one forecast [horizon, features].
            var single = ForecastCore(
                Engine.Reshape(historicalData, new[] { 1, historicalData.Shape[0], historicalData.Shape[1] }), quantiles);
            return Engine.Reshape(single, new[] { single.Shape[1], single.Shape[2] });
        }

        if (_useInstanceNormalization)
            historicalData = ApplyInstanceNormalization(historicalData);

        var forecast = _useNativeMode ? ForecastNative(historicalData) : ForecastOnnx(historicalData);

        if (_useInstanceNormalization)
            forecast = ApplyRevIN(forecast, normalize: false);

        return forecast;
    }

    /// <inheritdoc/>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the Crossformer model, AutoregressiveForecast produces predictions from input data. This is the main inference step of the Crossformer architecture.
    /// </para>
    /// </remarks>
    public override Tensor<T> AutoregressiveForecast(Tensor<T> input, int steps)
    {
        if (input is null) throw new ArgumentNullException(nameof(input));
        if (input.Rank == 2)
        {
            // As in Forecast: one window [time, features] gives one forecast [steps, features].
            var single = AutoregressiveForecast(Engine.Reshape(input, new[] { 1, input.Shape[0], input.Shape[1] }), steps);
            return Engine.Reshape(single, new[] { single.Shape[1], single.Shape[2] });
        }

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
    /// <b>For Beginners:</b> Forecasts every input window and reports how far the forecasts are from the targets: the
    /// mean squared error (MSE), the mean absolute error (MAE) and the root of the MSE. Lower is better.
    /// </para>
    /// </remarks>
    public override Dictionary<string, T> Evaluate(Tensor<T> inputs, Tensor<T> targets)
    {
        if (inputs is null) throw new ArgumentNullException(nameof(inputs));
        if (targets is null) throw new ArgumentNullException(nameof(targets));
        var (mse, mae, _) = MeanSquaredAndAbsoluteError(Forecast(inputs, null), targets);
        return new Dictionary<string, T> { ["MSE"] = mse, ["MAE"] = mae, ["RMSE"] = NumOps.Sqrt(mse) };
    }

    /// <inheritdoc/>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the Crossformer model, ApplyInstanceNormalization performs a supporting step in the workflow. It keeps the Crossformer architecture pipeline consistent.
    /// </para>
    /// </remarks>
    public override Tensor<T> ApplyInstanceNormalization(Tensor<T> input)
    {
        return ApplyRevIN(input, normalize: true);
    }

    /// <inheritdoc/>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the Crossformer model, GetFinancialMetrics calculates evaluation metrics. This summarizes how the Crossformer architecture is performing.
    /// </para>
    /// </remarks>
    public override Dictionary<string, T> GetFinancialMetrics()
    {
        return new Dictionary<string, T>
        {
            ["SequenceLength"] = NumOps.FromDouble(_sequenceLength),
            ["PredictionHorizon"] = NumOps.FromDouble(_predictionHorizon),
            ["SegmentLength"] = NumOps.FromDouble(_segmentLength),
            ["ModelDimension"] = NumOps.FromDouble(_modelDimension),
            ["NumHeads"] = NumOps.FromDouble(_numHeads),
            ["NumLayers"] = NumOps.FromDouble(_numLayers)
        };
    }

    #endregion

    #region Forward/Backward Pass

    /// <summary>
    /// Performs the forward pass through the Crossformer network.
    /// </summary>
    /// <param name="input">Input tensor of shape [batch, sequence_length, features].</param>
    /// <returns>Output tensor of shape [batch, prediction_horizon, features].</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> The Crossformer forward pass has several stages:
    /// 1. Dimension-Segment Embedding: Embed each variable-segment pair
    /// 2. Two-Stage Attention (repeated): Alternate between cross-time and cross-dim attention
    /// 3. Layer Normalization: Stabilize outputs
    /// 4. Output Projection: Generate predictions
    /// </para>
    /// </remarks>
    private Tensor<T> Forward(Tensor<T> input)
    {
        if (_positionEmbedding is not null && _dseLayer is not null && input.Rank == 3)
            return ForwardSegments(input);

        var current = input;

        // Dimension-Segment Embedding
        if (_dseLayer is not null)
        {
            current = _dseLayer.Forward(current);
        }

        // Two-Stage Attention (TSA) layers
        for (int i = 0; i < _crossTimeAttentionLayers.Count; i++)
        {
            // Cross-Time Attention
            var timeAttended = _crossTimeAttentionLayers[i].Forward(current);
            current = AddResidualConnection(current, timeAttended);

            // Cross-Dimension Attention
            if (i < _crossDimAttentionLayers.Count)
            {
                var dimAttended = _crossDimAttentionLayers[i].Forward(current);
                current = AddResidualConnection(current, dimAttended);
            }

            // Dropout
            if (i < _dropoutLayers.Count)
            {
                current = _dropoutLayers[i].Forward(current);
            }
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

        // A custom head that emits one flat [batch, tokens, horizon*features] vector per token is averaged over
        // the tokens; a head that already emits the forecast grid [batch, predictionHorizon, numFeatures] is
        // left untouched.
        if (current.Rank == 3
            && current.Shape[1] != _predictionHorizon
            && current.Shape[2] == _predictionHorizon * _numFeatures)
        {
            int batch = current.Shape[0];
            current = Engine.ReduceMean(current, new[] { 1 }, keepDims: false);
            current = Engine.Reshape(current, new[] { batch, _predictionHorizon, _numFeatures });
        }

        return AdjustToPredictionHorizon(current);
    }

    /// <summary>
    /// The default topology's forward: Crossformer's dimension-segment-wise embedding and two-stage attention
    /// (Zhang and Yan, ICLR 2023, Sec. 3.1-3.2).
    /// </summary>
    /// <remarks>
    /// Each variable's series is cut into segments of <c>SegmentLength</c> steps (the front is padded by
    /// repeating the first value, as the reference does), each segment is embedded by one linear map, and a
    /// learned position vector per (variable, segment) is added before the pre-norm. Cross-time attention then
    /// runs over the segments of each variable and cross-dimension attention over the variables of each segment.
    /// The reference decoder (see <see cref="Decode"/>) then forecasts each segment from the encoder outputs.
    /// Without the segment positions the window's order was invisible: a reversed window gave the same forecast to
    /// 1e-16 (#3099).
    /// </remarks>
    private Tensor<T> ForwardSegments(Tensor<T> input)
    {
        int batch = input.Shape[0], length = input.Shape[1], dims = input.Shape[2];
        int segment = Math.Max(1, _segmentLength);
        int segments = (length + segment - 1) / segment;
        int padded = segments * segment;
        var current = input;
        if (padded > length)
        {
            var first = Engine.TensorBroadcastTo(Engine.TensorNarrow(input, 1, 0, 1), new[] { batch, padded - length, dims });
            current = Engine.TensorConcatenate(new[] { first, input }, 1);
        }

        // [B, L, D] -> [B, D, S, seg] -> one token per (variable, segment): [B, D*S, seg] -> [B, D*S, d].
        current = Engine.Reshape(Engine.TensorPermute(current, new[] { 0, 2, 1 }), new[] { batch, dims * segments, segment });
        current = (_dseLayer ?? throw new InvalidOperationException("Crossformer's segment embedding is missing.")).Forward(current);
        current = (_positionEmbedding ?? throw new InvalidOperationException("Crossformer's position embedding is missing.")).Forward(current);
        if (_preNorm is not null) current = _preNorm.Forward(current);
        int width = current.Shape[2];
        // The encoder output at every scale - the embedded tokens, then each block's - for the decoder's layers.
        var encoderOutputs = new List<Tensor<T>> { current };

        for (int i = 0; i < _crossTimeAttentionLayers.Count; i++)
        {
            // Cross-time stage: attention over the segments of each variable. Each stage is the reference's
            // post-norm block (x + attention, norm, + MLP, norm), which carries its own residual connections.
            var byVariable = Engine.Reshape(current, new[] { batch * dims, segments, width });
            byVariable = _crossTimeAttentionLayers[i].Forward(byVariable);
            current = Engine.Reshape(byVariable, new[] { batch, dims * segments, width });

            // Cross-dimension stage: attention over the variables of each segment.
            if (i < _crossDimAttentionLayers.Count)
            {
                var bySegment = Engine.Reshape(
                    Engine.TensorPermute(Engine.Reshape(current, new[] { batch, dims, segments, width }), new[] { 0, 2, 1, 3 }),
                    new[] { batch * segments, dims, width });
                bySegment = _crossDimAttentionLayers[i].Forward(bySegment);
                current = Engine.Reshape(
                    Engine.TensorPermute(Engine.Reshape(bySegment, new[] { batch, segments, dims, width }), new[] { 0, 2, 1, 3 }),
                    new[] { batch, dims * segments, width });
            }

            if (i < _dropoutLayers.Count)
                current = _dropoutLayers[i].Forward(current);
            encoderOutputs.Add(current);
        }

        if (_decoderPositionEmbedding is not null && _decoderLayers.Count > 0)
            return AdjustToPredictionHorizon(Decode(encoderOutputs, batch, dims, segments, segment, width));

        if (_finalNorm is not null)
            current = _finalNorm.Forward(current);

        // Head over the flattened tokens: [B, D*S*d] -> [B, horizon * D] -> [B, horizon, D].
        current = Engine.Reshape(current, new[] { batch, dims * segments * width });
        if (_outputProjection is not null)
            current = _outputProjection.Forward(current);
        if (current.Rank == 2 && current.Shape[1] == _predictionHorizon * dims)
            current = Engine.Reshape(current, new[] { batch, _predictionHorizon, dims });

        return AdjustToPredictionHorizon(current);
    }

    /// <summary>
    /// The reference decoder (Zhang and Yan 2023, Sec. 3.3): forecast tokens start from their learned positions; decoder
    /// layer i attends from them to the encoder output after i blocks and predicts SegmentLength values per token; the
    /// forecast is the sum of the layers' predictions, [B, forecast segments * SegmentLength, D].
    /// </summary>
    private Tensor<T> Decode(List<Tensor<T>> encoderOutputs, int batch, int dims, int segments, int segment, int width)
    {
        int forecastSegments = (_predictionHorizon + segment - 1) / segment;
        var decoderPositions = _decoderPositionEmbedding ?? throw new InvalidOperationException("Crossformer's decoder positions are missing.");
        var current = decoderPositions.Forward(new Tensor<T>(new[] { batch, dims * forecastSegments, width }));
        Tensor<T>? prediction = null;
        for (int i = 0; i < _decoderLayers.Count; i++)
        {
            // Cross-dimension stage over the variables of each forecast segment.
            var bySegment = Engine.Reshape(
                Engine.TensorPermute(Engine.Reshape(current, new[] { batch, dims, forecastSegments, width }), new[] { 0, 2, 1, 3 }),
                new[] { batch * forecastSegments, dims, width });
            bySegment = _decoderCrossDimLayers[i].Forward(bySegment);
            var byVariable = Engine.Reshape(
                Engine.TensorPermute(Engine.Reshape(bySegment, new[] { batch, forecastSegments, dims, width }), new[] { 0, 2, 1, 3 }),
                new[] { batch * dims, forecastSegments, width });

            // Attention over each variable's forecast segments, then from them to that variable's encoder tokens.
            var encoder = Engine.Reshape(encoderOutputs[Math.Min(i, encoderOutputs.Count - 1)], new[] { batch * dims, segments, width });
            byVariable = _decoderLayers[i].Forward(byVariable, encoder);
            current = Engine.Reshape(byVariable, new[] { batch, dims * forecastSegments, width });

            // linear_pred: each token's SegmentLength values.
            var layerPrediction = _decoderPredictionLayers[i].Forward(current);
            prediction = prediction is null ? layerPrediction : Engine.TensorAdd(prediction, layerPrediction);
        }

        // [B, D * forecast segments, seg] -> [B, D, forecast segments * seg] -> [B, forecast segments * seg, D].
        var summed = prediction ?? throw new InvalidOperationException("Crossformer has no decoder layers.");
        var values = Engine.Reshape(summed, new[] { batch, dims, forecastSegments * segment });
        return Engine.TensorPermute(values, new[] { 0, 2, 1 });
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
        if (Layers.Count == 1 && Layers[0] is CrossDimensionNetwork<T> network) return network.Forward(input);

        // Custom layers, and models saved before the network followed the reference, keep their own forward.
        ReferToLayers();
        // No training-mode switch here: Forecast and PredictCore run this in inference mode, and the training
        // forward reaches it too, where dropout and batch normalization keep their training behaviour.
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
    /// Adds a residual connection between input and processed output.
    /// </summary>
    /// <param name="input">Original input tensor.</param>
    /// <param name="processed">Processed tensor from layer.</param>
    /// <returns>Sum of input and processed tensors.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Residual connections add the original input to the
    /// processed output. This helps with gradient flow during training and allows
    /// the network to learn identity mappings if needed.
    /// </para>
    /// </remarks>
    private Tensor<T> AddResidualConnection(Tensor<T> input, Tensor<T> processed)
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

        return Engine.TensorAdd(input, processed);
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

            // Tape-connected denormalization (output * std + mean, stats [B,1,F]
            // broadcast over the time axis). The manual per-element copy detached
            // the graph before the loss — training routes through Forecast, which
            // calls this denorm, so the detach zeroed all gradients. Stats are
            // constants (paper-faithful reversible affine).
            var scaled = Engine.TensorMultiply(input, _instanceStd);
            return Engine.TensorAdd(scaled, _instanceMean);
        }
    }

    /// <summary>
    /// Adjusts output to match prediction horizon.
    /// </summary>
    /// <param name="output">Output from network.</param>
    /// <returns>Adjusted output with correct prediction horizon size.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> The network might output a different sequence length
    /// than the desired prediction horizon. This adjusts the output to match.
    /// </para>
    /// </remarks>
    private Tensor<T> AdjustToPredictionHorizon(Tensor<T> output)
    {
        int currentLen = output.Shape[1];
        if (currentLen == _predictionHorizon)
            return output;

        // Tape-connected length adjustment along the time axis (the manual copy
        // detached the graph before the loss + crashed on non-rank-3 input).
        if (currentLen > _predictionHorizon)
            return Engine.TensorNarrow(output, dim: 1, start: 0, length: _predictionHorizon);

        var pad = new Tensor<T>(new[] { output.Shape[0], _predictionHorizon - currentLen, output.Shape[2] });
        return Engine.Concat(new[] { output, pad }, 1);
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
        => ForecastWindowOps.MoveWindow(input, predictions, _sequenceLength, steps, _numFeatures);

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
    /// Disposes resources used by the Crossformer model.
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

