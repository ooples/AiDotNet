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
/// Non-stationary Transformer neural network for time series forecasting with changing statistics.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (typically float or double).</typeparam>
/// <remarks>
/// <para>
/// Non-stationary Transformer addresses the over-stationarization problem in time series forecasting
/// by proposing Series Stationarization and De-stationary Attention mechanisms that preserve
/// original data characteristics while benefiting from attention's pattern recognition.
/// </para>
/// <para>
/// <b>For Beginners:</b> Real-world time series data often has changing statistical properties:
/// - Stock prices trend up or down over time
/// - Sales data has seasonal patterns that change intensity
/// - Energy consumption varies with economic conditions
///
/// Traditional approaches normalize this data (make it "stationary"), but this can lose important
/// information. Non-stationary Transformer:
/// 1. <b>Series Stationarization:</b> Normalizes data for better attention computation
/// 2. <b>De-stationary Attention:</b> Learns to restore original statistical properties
///
/// This gives you the best of both worlds - good pattern recognition AND preserved data characteristics.
/// </para>
/// <para>
/// <b>Reference:</b> Liu et al., "Non-stationary Transformers: Exploring the Stationarity
/// in Time Series Forecasting", NeurIPS 2022. https://arxiv.org/abs/2205.14415
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Create a Non-stationary Transformer for data with changing statistical properties
/// // Preserves non-stationary characteristics while using attention for pattern recognition
/// var architecture = new NeuralNetworkArchitecture&lt;double&gt;(
///     inputType: InputType.OneDimensional,
///     taskType: NeuralNetworkTaskType.Regression,
///     inputHeight: 96, inputWidth: 7, inputDepth: 1, outputSize: 24);
///
/// // Training mode with de-stationary attention mechanism
/// var model = new NonStationaryTransformer&lt;double&gt;(architecture);
///
/// // ONNX inference mode with pre-trained model
/// var onnxModel = new NonStationaryTransformer&lt;double&gt;(architecture, "ns_transformer.onnx");
/// </code>
/// </example>
[ModelDomain(ModelDomain.Finance)]
[ModelDomain(ModelDomain.TimeSeries)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelCategory(ModelCategory.Transformer)]
[ModelTask(ModelTask.Forecasting)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("Non-stationary Transformers: Exploring the Stationarity in Time Series Forecasting", "https://arxiv.org/abs/2205.14415", Year = 2022, Authors = "Yong Liu, Haixu Wu, Jianmin Wang, Mingsheng Long")]
[PaperOptimizer(OptimizerKind.Adam, LearningRate = 1e-4, ReferenceBatchSize = 32,
                Source = "Liu et al. 2022, Sec. 4: each model is trained by ADAM using an L2 loss with "
                        + "an initial learning rate of 1e-4 and a batch size of 32.")]
public partial class NonStationaryTransformer<T> : ForecastingModelBase<T>
{
    #region Execution Mode

    /// <summary>
    /// Indicates whether this network uses native layers (true) or ONNX model (false).
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> The model can run in two modes:
    /// - Native mode: Uses built-in layers for full training support
    /// - ONNX mode: Uses a pre-trained model for inference only
    /// </para>
    /// </remarks>
    private bool _useNativeMode;

    #endregion

    
    #region Native Mode Fields

    // The default topology (LayerHelper.CreateDefaultNonStationaryTransformerLayers), resolved by
    // ExtractLayerReferences; null when the layers are a custom list, which then runs as a plain chain.
    private ILayer<T>? _encoderTokenEmbedding;
    private ILayer<T>? _positionalEncoding;
    private ILayer<T>? _embeddingDropout;
    private ILayer<T>? _decoderTokenEmbedding;
    private DeStationaryProjectorLayer<T>? _tauLearner;
    private DeStationaryProjectorLayer<T>? _deltaLearner;
    private List<(DeStationaryAttentionLayer<T> Attention, ILayer<T> Norm1, ILayer<T> FeedForward1, ILayer<T> FeedForward2, ILayer<T> Norm2)> _encoderBlocks = [];
    private ILayer<T>? _encoderNorm;
    private List<(DeStationaryAttentionLayer<T> SelfAttention, ILayer<T> Norm1, DeStationaryAttentionLayer<T> CrossAttention, ILayer<T> Norm2, ILayer<T> FeedForward1, ILayer<T> FeedForward2, ILayer<T> Norm3)> _decoderBlocks = [];
    private ILayer<T>? _decoderNorm;
    private ILayer<T>? _outputProjection;

    /// <summary>
    /// Instance mean for Series Stationarization.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> The mean of each input instance, used to normalize the data
    /// before processing and de-normalize after.
    /// </para>
    /// </remarks>
    [Scratch]
    private Tensor<T>? _instanceMean;

    /// <summary>
    /// Instance standard deviation for Series Stationarization.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> The standard deviation of each input instance, used to scale
    /// the data to unit variance before processing.
    /// </para>
    /// </remarks>
    [Scratch]
    private Tensor<T>? _instanceStd;

    #endregion

    #region Shared Fields

    /// <summary>
    /// The optimizer for training.
    /// </summary>
    private readonly IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> _optimizer;
    private protected override bool StreamWithDefaultSettings => true;

    /// <summary>
    /// The loss function for training.
    /// </summary>
    private readonly ILossFunction<T> _lossFunction;
    private readonly NonStationaryTransformerOptions<T> _options;

    /// <summary>
    /// The input sequence length (lookback window).
    /// </summary>
    private int _sequenceLength;

    /// <summary>
    /// The label length for decoder start position.
    /// </summary>
    private int _labelLength;

    /// <summary>
    /// The prediction horizon.
    /// </summary>
    private int _predictionHorizon;

    /// <summary>
    /// Number of input features.
    /// </summary>
    private int _numFeatures;

    /// <summary>
    /// Model dimension (embedding size).
    /// </summary>
    private int _modelDimension;

    /// <summary>
    /// Number of encoder layers.
    /// </summary>
    private int _numEncoderLayers;

    /// <summary>
    /// Number of decoder layers.
    /// </summary>
    private int _numDecoderLayers;

    /// <summary>
    /// Number of attention heads.
    /// </summary>
    private int _numHeads;

    /// <summary>
    /// Feedforward dimension.
    /// </summary>
    private int _feedForwardDim;

    /// <summary>
    /// Projection dimension for de-stationarization.
    /// </summary>
    private int _projectionDim;

    /// <summary>
    /// Whether to use Series Stationarization.
    /// </summary>
    private bool _useSeriesStationarization;

    /// <summary>
    /// Whether to use De-stationary Attention.
    /// </summary>
    private bool _useDeStationaryAttention;

    /// <summary>
    /// Dropout rate.
    /// </summary>
    private double _dropout;

    #endregion

    #region Interface Properties

    /// <summary>
    /// Gets the patch size. Non-stationary Transformer does not use patches (returns 1).
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Unlike PatchTST, Non-stationary Transformer processes
    /// the entire sequence without dividing it into patches.
    /// </para>
    /// </remarks>
    public override int PatchSize => 1;

    /// <summary>
    /// Gets the stride. Non-stationary Transformer does not use patches (returns 1).
    /// </summary>
    public override int Stride => 1;

    /// <summary>
    /// Gets whether the model processes channels independently.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Non-stationary Transformer processes all features together
    /// to capture cross-feature relationships through attention.
    /// </para>
    /// </remarks>
    public override bool IsChannelIndependent => false;

    /// <summary>
    /// Gets whether the model uses native mode (true) or ONNX mode (false).
    /// </summary>
    public override bool UseNativeMode => _useNativeMode;

    /// <summary>
    /// Gets the input sequence length.
    /// </summary>
    public override int SequenceLength => _sequenceLength;

    /// <summary>
    /// Gets the prediction horizon.
    /// </summary>
    public override int PredictionHorizon => _predictionHorizon;

    /// <summary>
    /// Gets the number of input features.
    /// </summary>
    public override int NumFeatures => _numFeatures;

    #endregion

    #region Constructors

    /// <summary>
    /// Creates a new Non-stationary Transformer instance for ONNX inference mode.
    /// </summary>
    /// <param name="architecture">Neural network architecture configuration.</param>
    /// <param name="onnxModelPath">Path to the ONNX model file.</param>
    /// <param name="options">Model options for configuration.</param>
    /// <param name="optimizer">Optional optimizer for fine-tuning.</param>
    /// <param name="lossFunction">Optional loss function.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Use this constructor when you have a pre-trained ONNX model.
    /// This mode is for inference only - you cannot train the model.
    /// </para>
    /// </remarks>
    public NonStationaryTransformer(
        NeuralNetworkArchitecture<T> architecture,
        string onnxModelPath,
        NonStationaryTransformerOptions<T>? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null)
        : base(architecture, lossFunction ?? new MeanSquaredErrorLoss<T>(), 1.0)
    {
        if (string.IsNullOrWhiteSpace(onnxModelPath))
            throw new ArgumentNullException(nameof(onnxModelPath));
        if (!File.Exists(onnxModelPath))
            throw new FileNotFoundException($"ONNX model not found: {onnxModelPath}");

        var opts = options ?? new NonStationaryTransformerOptions<T>();
        var errors = opts.Validate();
        if (errors.Count > 0)
            throw new ArgumentException($"Invalid options: {string.Join(", ", errors)}");

        _options = opts;
        Options = _options;

        _useNativeMode = false;
        OnnxSession = new InferenceSession(onnxModelPath);
        OnnxModelPath = onnxModelPath;

        _sequenceLength = opts.SequenceLength;
        _labelLength = opts.LabelLength;
        _predictionHorizon = opts.PredictionHorizon;
        _numFeatures = opts.NumFeatures;
        _modelDimension = opts.ModelDimension;
        _numEncoderLayers = opts.NumEncoderLayers;
        _numDecoderLayers = opts.NumDecoderLayers;
        _numHeads = opts.NumHeads;
        _feedForwardDim = opts.FeedForwardDimension;
        _projectionDim = opts.ProjectionDimension;
        _useSeriesStationarization = opts.UseSeriesStationarization;
        _useDeStationaryAttention = opts.UseDeStationaryAttention;
        _dropout = opts.Dropout;

        // The rate this model publishes on its own options. Built bare, the optimizer
        // would use its own default instead and LearningRate would be configuration that
        // nothing reads — the defect that diverged MusicFlamingo's training.
        _optimizer = optimizer
            ?? CreateRecipeOptimizer(_options.LearningRate);
        if (optimizer is null) AdoptConfiguredOptimizer(_optimizer);
        else SetBaseTrainOptimizer(optimizer);
        _lossFunction = lossFunction ?? new MeanSquaredErrorLoss<T>();
        LastLoss = NumOps.Zero;
    }

    /// <summary>
    /// Creates a new Non-stationary Transformer instance for native training mode.
    /// </summary>
    /// <param name="architecture">Neural network architecture configuration.</param>
    /// <param name="options">Model options for configuration.</param>
    /// <param name="optimizer">Optional optimizer for training.</param>
    /// <param name="lossFunction">Optional loss function.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Use this constructor when you want to train a model from scratch.
    /// This mode supports full training and inference.
    /// </para>
    /// </remarks>
    public NonStationaryTransformer(
        NeuralNetworkArchitecture<T> architecture,
        NonStationaryTransformerOptions<T>? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null)
        : base(architecture, lossFunction ?? new MeanSquaredErrorLoss<T>(), 1.0)
    {
        var opts = options ?? new NonStationaryTransformerOptions<T>();
        var errors = opts.Validate();
        if (errors.Count > 0)
            throw new ArgumentException($"Invalid options: {string.Join(", ", errors)}");

        _options = opts;
        Options = _options;

        _useNativeMode = true;

        _sequenceLength = opts.SequenceLength;
        _labelLength = opts.LabelLength;
        _predictionHorizon = opts.PredictionHorizon;
        _numFeatures = opts.NumFeatures;
        _modelDimension = opts.ModelDimension;
        _numEncoderLayers = opts.NumEncoderLayers;
        _numDecoderLayers = opts.NumDecoderLayers;
        _numHeads = opts.NumHeads;
        _feedForwardDim = opts.FeedForwardDimension;
        _projectionDim = opts.ProjectionDimension;
        _useSeriesStationarization = opts.UseSeriesStationarization;
        _useDeStationaryAttention = opts.UseDeStationaryAttention;
        _dropout = opts.Dropout;

        // The rate this model publishes on its own options. Built bare, the optimizer
        // would use its own default instead and LearningRate would be configuration that
        // nothing reads — the defect that diverged MusicFlamingo's training.
        _optimizer = optimizer
            ?? CreateRecipeOptimizer(_options.LearningRate);
        if (optimizer is null) AdoptConfiguredOptimizer(_optimizer);
        else SetBaseTrainOptimizer(optimizer);
        _lossFunction = lossFunction ?? new MeanSquaredErrorLoss<T>();
        LastLoss = NumOps.Zero;

        InitializeLayers();
    }

    #endregion

    #region Initialization

    /// <summary>
    /// Initializes the neural network layers.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This method sets up all the layers that make up the
    /// Non-stationary Transformer. It either uses custom layers provided in the architecture
    /// or creates default layers using LayerHelper.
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
            Layers.AddRange(LayerHelper<T>.CreateDefaultNonStationaryTransformerLayers(
                _sequenceLength,
                _predictionHorizon,
                _numFeatures,
                _modelDimension,
                _feedForwardDim,
                _numEncoderLayers,
                _numDecoderLayers,
                _numHeads,
                _projectionDim,
                _dropout));
            ExtractLayerReferences();
        }
    }

    /// <summary>
    /// Resolves the layers of the default topology. A custom layer list leaves every reference null and runs as a
    /// plain chain.
    /// </summary>
    private void ExtractLayerReferences()
    {
        // Fresh lists: a member-wise clone shares the list instances, and clearing a shared list rewired the source.
        _encoderBlocks = [];
        _decoderBlocks = [];
        _encoderTokenEmbedding = _positionalEncoding = _embeddingDropout = _decoderTokenEmbedding = null;
        _encoderNorm = _decoderNorm = _outputProjection = null;
        _tauLearner = _deltaLearner = null;

        const int Embeddings = 6, EncoderBlock = 5, DecoderBlock = 7;
        if (Layers.Count != Embeddings + _numEncoderLayers * EncoderBlock + 1 + _numDecoderLayers * DecoderBlock + 2
            || Layers[4] is not DeStationaryProjectorLayer<T> tau || Layers[5] is not DeStationaryProjectorLayer<T> delta)
            return;

        int i = Embeddings;
        var encoder = new List<(DeStationaryAttentionLayer<T>, ILayer<T>, ILayer<T>, ILayer<T>, ILayer<T>)>();
        for (int block = 0; block < _numEncoderLayers; block++, i += EncoderBlock)
        {
            if (Layers[i] is not DeStationaryAttentionLayer<T> attention) return;
            encoder.Add((attention, Layers[i + 1], Layers[i + 2], Layers[i + 3], Layers[i + 4]));
        }

        var encoderNorm = Layers[i++];
        var decoder = new List<(DeStationaryAttentionLayer<T>, ILayer<T>, DeStationaryAttentionLayer<T>, ILayer<T>, ILayer<T>, ILayer<T>, ILayer<T>)>();
        for (int block = 0; block < _numDecoderLayers; block++, i += DecoderBlock)
        {
            if (Layers[i] is not DeStationaryAttentionLayer<T> self || Layers[i + 2] is not DeStationaryAttentionLayer<T> cross) return;
            decoder.Add((self, Layers[i + 1], cross, Layers[i + 3], Layers[i + 4], Layers[i + 5], Layers[i + 6]));
        }

        _encoderTokenEmbedding = Layers[0];
        _positionalEncoding = Layers[1];
        _embeddingDropout = Layers[2];
        _decoderTokenEmbedding = Layers[3];
        _tauLearner = tau;
        _deltaLearner = delta;
        _encoderBlocks.AddRange(encoder);
        _encoderNorm = encoderNorm;
        _decoderBlocks.AddRange(decoder);
        _decoderNorm = Layers[i++];
        _outputProjection = Layers[i];
    }

    /// <summary>
    /// Re-resolves the encoder and decoder blocks when a clone or deserialization has replaced <see cref="Layers"/>.
    /// </summary>
    /// <remarks>
    /// The generated alias rebinding follows layer-typed fields to the replacement graph, but the encoder and decoder
    /// blocks are tuples in lists, which it does not walk. A clone therefore ran
    /// its attention through the constructor's layers, which the replacement had disposed ("A disposed layer cannot
    /// execute a forward pass"); a clone can replace some layers and keep others, so every reference is checked.
    /// When one is not the current layer at its index, every reference is rebuilt
    /// from <see cref="Layers"/>.
    /// </remarks>
    private void RebindStaleBlockReferences()
    {
        if (_tauLearner is not null && !ReferencesMatchLayers()) ExtractLayerReferences();
    }

    // Whether every reference ExtractLayerReferences resolved is still the layer at its index in Layers.
    private bool ReferencesMatchLayers()
    {
        int expected = 6 + _encoderBlocks.Count * 5 + 1 + _decoderBlocks.Count * 7 + 2;
        if (Layers.Count != expected) return false;
        bool At(int index, ILayer<T>? layer) => ReferenceEquals(Layers[index], layer);
        if (!At(0, _encoderTokenEmbedding) || !At(1, _positionalEncoding) || !At(2, _embeddingDropout)
            || !At(3, _decoderTokenEmbedding) || !At(4, _tauLearner) || !At(5, _deltaLearner))
            return false;

        int i = 6;
        foreach (var (attention, norm1, feedForward1, feedForward2, norm2) in _encoderBlocks)
        {
            if (!At(i, attention) || !At(i + 1, norm1) || !At(i + 2, feedForward1) || !At(i + 3, feedForward2) || !At(i + 4, norm2))
                return false;
            i += 5;
        }

        if (!At(i++, _encoderNorm)) return false;
        foreach (var (self, norm1, cross, norm2, feedForward1, feedForward2, norm3) in _decoderBlocks)
        {
            if (!At(i, self) || !At(i + 1, norm1) || !At(i + 2, cross) || !At(i + 3, norm2)
                || !At(i + 4, feedForward1) || !At(i + 5, feedForward2) || !At(i + 6, norm3))
                return false;
            i += 7;
        }

        return At(i, _decoderNorm) && At(i + 1, _outputProjection);
    }

    /// <summary>
    /// The activations of the layers the forward actually calls.
    /// </summary>
    /// <remarks>
    /// The default topology is not a chain: the de-stationary projectors read the raw window plus a statistics row
    /// ([batch, SequenceLength + 1, features]) and feed the attention, and the decoder reads the encoder's output.
    /// The forecasting base folds <see cref="Layers"/> in order, which handed the projector the token embedding's
    /// output ("The projector expects [batch, 97, 7]"). A custom layer list does run as a chain, so it keeps the fold.
    /// </remarks>
    public override Dictionary<string, Tensor<T>> GetNamedLayerActivations(Tensor<T> input)
    {
        RebindStaleBlockReferences();
        return UseNativeMode && _tauLearner is not null && _deltaLearner is not null
            ? ObservedLayerActivations(input)
            : base.GetNamedLayerActivations(input);
    }

    /// <summary>
    /// Validates custom layers provided through the architecture.
    /// </summary>
    /// <param name="layers">List of custom layers to validate.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> When you provide custom layers instead of using defaults,
    /// this method ensures they are compatible with Non-stationary Transformer requirements.
    /// </para>
    /// </remarks>
    protected override void ValidateCustomLayers(List<ILayer<T>> layers)
    {
        base.ValidateCustomLayers(layers);

        if (layers.Count < 3)
        {
            throw new ArgumentException(
                "Non-stationary Transformer requires at least 3 layers: input projection, processing layers, and output projection.");
        }
    }

    #endregion

    #region NeuralNetworkBase Overrides

    /// <summary>
    /// Gets whether this network supports training.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Training is only supported in native mode.
    /// ONNX mode is for inference (predictions) only.
    /// </para>
    /// </remarks>
    public override bool SupportsTraining => _useNativeMode;

    /// <summary>
    /// Performs prediction on the given input.
    /// </summary>
    /// <param name="input">Input tensor with shape [batch, sequence, features].</param>
    /// <returns>Prediction tensor with shape [batch, horizon, features].</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This method takes your historical data and produces predictions.
    /// It automatically chooses between native and ONNX execution based on how the model was created.
    /// </para>
    /// </remarks>
    protected override Tensor<T> PredictCore(Tensor<T> input)
    {
        return _useNativeMode ? Forward(input) : ForecastOnnx(input);
    }

    /// <summary>
    /// Tape-aware training forward. Calls <see cref="Forward"/> directly — the
    /// same native path <see cref="Predict"/> uses — so the training output
    /// shape matches the Predict target shape by construction.
    /// </summary>
    /// <remarks>
    /// The base <see cref="FinancialModelBase{T}.ForwardForTraining"/> default
    /// delegation runs through <see cref="Forecast"/> which for this model
    /// calls ForecastNative and reshapes to a different horizon-aligned
    /// contract than the raw <see cref="Forward"/> output. The resulting
    /// Predict/Train shape disagreement (e.g. [1, 4, 8] from Forecast vs
    /// [1, 8, 32] from Predict) blew up the MSE loss.
    /// </remarks>
    public override Tensor<T> ForwardForTraining(Tensor<T> input)
    {
        if (!_useNativeMode)
            throw new InvalidOperationException("Training is only supported in native mode.");
        return Forward(input);
    }

    // UpdateParameters was an empty override, silently dropping every restore. The base
    // distributes the vector over the declared enumeration.
    /// <summary>
    /// Gets metadata about the model.
    /// </summary>
    /// <returns>Model metadata including architecture details.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Metadata provides information about the model's configuration
    /// that can be useful for saving, loading, or inspecting the model.
    /// </para>
    /// </remarks>
    public override ModelMetadata<T> GetModelMetadata()
    {
        return new ModelMetadata<T>
        {
            AdditionalInfo = new Dictionary<string, object>
            {
                ["SequenceLength"] = _sequenceLength,
                ["PredictionHorizon"] = _predictionHorizon,
                ["NumFeatures"] = _numFeatures,
                ["ModelDimension"] = _modelDimension,
                ["NumEncoderLayers"] = _numEncoderLayers,
                ["NumDecoderLayers"] = _numDecoderLayers,
                ["NumHeads"] = _numHeads,
                ["UseSeriesStationarization"] = _useSeriesStationarization,
                ["UseDeStationaryAttention"] = _useDeStationaryAttention,
                ["UseNativeMode"] = _useNativeMode
            }
        };
    }

    /// <summary>
    /// Serializes network-specific data for persistence.
    /// </summary>
    /// <param name="writer">Binary writer for output.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This method packages the model's learned parameters
    /// into a format that can be saved to disk and loaded later.
    /// </para>
    /// </remarks>


    /// <summary>
    /// Deserializes network-specific data from persistence.
    /// </summary>
    /// <param name="reader">Binary reader for input.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This method restores the model's learned parameters
    /// from a saved format. Called when loading a model from disk.
    /// </para>
    /// </remarks>


    #endregion

    #region IForecastingModel Implementation

    /// <summary>
    /// Generates forecasts for the given historical data.
    /// </summary>
    /// <param name="historicalData">Historical time series data.</param>
    /// <param name="quantiles">Optional quantile levels for probabilistic forecasting.</param>
    /// <returns>Forecasted values.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This is the main method for making predictions.
    /// You provide historical data, and it returns predictions for the future.
    /// Quantiles can be specified for uncertainty estimation.
    /// </para>
    /// </remarks>
    protected override Tensor<T> ForecastCore(Tensor<T> historicalData, double[]? quantiles)
    {
        // The native forward applies the per-row, per-variable stationarization and its reverse itself.
        if (_useNativeMode)
            return ForecastNative(historicalData, _predictionHorizon);

        // The ONNX graph gets the Series Stationarization the native forward applies: every variable of every window
        // normalized over its own time axis, and the forecast restored with that variable's statistics.
        if (!_useSeriesStationarization)
            return ForecastOnnx(historicalData);

        var normalized = NormalizePerInstanceFeatureOnTape(historicalData, _numFeatures, DefaultRevInEpsilon, out var mean, out var std);
        return DenormalizePerInstanceFeature(ForecastOnnx(normalized), mean, std);
    }

    /// <summary>
    /// Generates multi-step forecasts using autoregressive prediction.
    /// </summary>
    /// <param name="input">Input tensor.</param>
    /// <param name="steps">Number of steps to predict.</param>
    /// <returns>Autoregressive forecast tensor.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Autoregressive forecasting makes predictions step by step,
    /// feeding each prediction back as input for the next. This can be more accurate
    /// for long horizons but is slower.
    /// </para>
    /// </remarks>
    public override Tensor<T> AutoregressiveForecast(Tensor<T> input, int steps)
    {
        if (steps <= 0)
            throw new ArgumentOutOfRangeException(nameof(steps), "Steps must be positive.");

        var result = new Tensor<T>(new[] { 1, steps, _numFeatures });
        var currentInput = input;

        for (int i = 0; i < steps; i += _predictionHorizon)
        {
            var prediction = Predict(currentInput);
            int stepsToCopy = Math.Min(_predictionHorizon, steps - i);

            // Copy predictions to result
            for (int j = 0; j < stepsToCopy; j++)
            {
                for (int f = 0; f < _numFeatures; f++)
                {
                    int srcIdx = j * _numFeatures + f;
                    int dstIdx = (i + j) * _numFeatures + f;
                    if (srcIdx < prediction.Length && dstIdx < result.Length)
                    {
                        result.Data.Span[dstIdx] = prediction.Data.Span[srcIdx];
                    }
                }
            }

            // Update input for next iteration
            if (i + _predictionHorizon < steps)
            {
                currentInput = ShiftAndAppend(currentInput, prediction);
            }
        }

        return result;
    }

    /// <summary>
    /// Evaluates the model on a test dataset.
    /// </summary>
    /// <param name="testData">Test input data.</param>
    /// <param name="testLabels">Test target labels.</param>
    /// <returns>Dictionary of evaluation metrics.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Evaluation tells you how well your model performs on data
    /// it hasn't seen before. Common metrics include MSE (mean squared error) and MAE (mean absolute error).
    /// </para>
    /// </remarks>
    public override Dictionary<string, T> Evaluate(Tensor<T> testData, Tensor<T> testLabels)
    {
        var predictions = Predict(testData);
        var mse = _lossFunction.CalculateLoss(predictions.ToVector(), testLabels.ToVector());

        // Calculate MAE
        var (_, sumAbsolute, _) = SumSquaredAndAbsoluteError(predictions, testLabels);
        var mae = NumOps.FromDouble(sumAbsolute / predictions.Length);

        return new Dictionary<string, T>
        {
            ["MSE"] = mse,
            ["MAE"] = mae,
            ["RMSE"] = NumOps.Sqrt(mse)
        };
    }

    /// <summary>
    /// Applies instance normalization (RevIN) to the input.
    /// </summary>
    /// <param name="input">Input tensor to normalize.</param>
    /// <returns>Normalized tensor.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Instance normalization adjusts each sample to have zero mean
    /// and unit variance. This helps the model handle different scales in the data.
    /// Non-stationary Transformer uses a variant called Series Stationarization.
    /// </para>
    /// </remarks>
    public override Tensor<T> ApplyInstanceNormalization(Tensor<T> input)
    {
        if (!_useSeriesStationarization)
            return input;

        // Series Stationarization as the forward applies it (Liu et al. 2022; ns_Transformer): each variable of each
        // window over its own time axis, (x - mean) / sqrt(var + 1e-5). Pooling every variable and row into one mean
        // and std, as this did, let one variable's scale move the other variables' normalized values. A custom layer
        // chain reads a flat window as one series (ForwardChain), so it is normalized here exactly as that forward does.
        if (UsesCustomChain && !IsChainSequence(input))
            return ApplySeriesStationarization(input, normalize: true);
        return NormalizePerInstanceFeatureOnTape(input, _numFeatures, DefaultRevInEpsilon, out _, out _);
    }

    /// <summary>
    /// Gets financial metrics specific to the model.
    /// </summary>
    /// <returns>Dictionary of financial metrics.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Financial metrics provide additional information about
    /// the model's performance that's relevant to trading and forecasting applications.
    /// </para>
    /// </remarks>
    public override Dictionary<string, T> GetFinancialMetrics()
    {
        return new Dictionary<string, T>
        {
            ["LastTrainingLoss"] = LastLoss ?? NumOps.Zero,
            ["SequenceLength"] = NumOps.FromDouble(_sequenceLength),
            ["PredictionHorizon"] = NumOps.FromDouble(_predictionHorizon),
            ["ModelDimension"] = NumOps.FromDouble(_modelDimension)
        };
    }

    #endregion

    #region Forward/Backward Pass

    /// <summary>
    /// The Non-stationary Transformer forward (Liu et al. 2022; the reference <c>ns_Transformer.Model</c>).
    /// </summary>
    /// <remarks>
    /// <para>
    /// Series Stationarization normalizes every variable of every window over its own time axis. The projectors learn
    /// the de-stationary factors from the raw window, tau = exp(MLP(raw, sigma)) and delta = MLP(raw, mu), and every
    /// attention computes <c>Softmax((tau Q K^T + 1 delta^T) / sqrt(d_k)) V</c> (Eq. 5; decoder self-attention takes
    /// tau only). The encoder and decoder layers are the reference post-norm residual blocks,
    /// <c>x = LN(x + Dropout(Attention(x)))</c> and <c>x = LN(x + FFN(x))</c>. The decoder reads the last
    /// <c>LabelLength</c> normalized steps followed by zeros for the horizon, and its projected output is
    /// de-normalized and cut to the horizon.
    /// </para>
    /// <para>
    /// The default topology used to run the layers one after another with no residual connections, so every time
    /// step collapsed to the same vector, and tau and delta were allocated but never read (#3099).
    /// </para>
    /// </remarks>
    private Tensor<T> Forward(Tensor<T> input)
    {
        RebindStaleBlockReferences();
        if (_tauLearner is null || _deltaLearner is null)
            return ForwardChain(input);

        Tensor<T> x;
        if (input.Rank == 3) x = input;
        else if (input.Rank == 2 && input.Shape[1] == _numFeatures) x = Engine.Reshape(input, new[] { 1, input.Shape[0], _numFeatures });
        else if (input.Length % _numFeatures == 0) x = Engine.Reshape(input, new[] { 1, input.Length / _numFeatures, _numFeatures });
        else
            throw new ArgumentException($"The input holds {input.Length} values, not whole steps of {_numFeatures} features.", nameof(input));

        int batch = x.Shape[0], steps = x.Shape[1];
        if (steps != _sequenceLength)
            throw new ArgumentException(
                $"The Non-stationary Transformer's projectors read windows of {_sequenceLength} steps; got {steps}.", nameof(input));

        var normalized = NormalizePerInstanceFeatureOnTape(x, _numFeatures, DefaultRevInEpsilon, out var mean, out var std);
        var series = _useSeriesStationarization ? normalized : x;

        Tensor<T>? tau = null;
        Tensor<T>? delta = null;
        if (_useDeStationaryAttention)
        {
            tau = Engine.Reshape(Engine.TensorExp(_tauLearner.Forward(Engine.TensorConcatenate(new[] { x, std }, 1))), new[] { batch });
            delta = _deltaLearner.Forward(Engine.TensorConcatenate(new[] { x, mean }, 1));       // [batch, steps]
        }

        // Encoder.
        var encoded = Embed(series, _encoderTokenEmbedding);
        foreach (var (attention, norm1, feedForward1, feedForward2, norm2) in _encoderBlocks)
        {
            encoded = norm1.Forward(Engine.TensorAdd(encoded, Dropout(attention.Attend(encoded, encoded, tau, delta))));
            encoded = norm2.Forward(Engine.TensorAdd(encoded, FeedForward(encoded, feedForward1, feedForward2)));
        }

        encoded = (_encoderNorm ?? throw new InvalidOperationException("The encoder norm is missing.")).Forward(encoded);

        // Decoder: the last LabelLength normalized steps, then zeros for the horizon.
        int label = Math.Max(0, Math.Min(_labelLength, steps));
        var horizonZeros = new Tensor<T>(new[] { batch, _predictionHorizon, _numFeatures });
        var decoderInput = label > 0
            ? Engine.TensorConcatenate(new[] { Engine.TensorNarrow(series, 1, steps - label, label), horizonZeros }, 1)
            : horizonZeros;
        var decoded = Embed(decoderInput, _decoderTokenEmbedding);
        foreach (var (selfAttention, norm1, crossAttention, norm2, feedForward1, feedForward2, norm3) in _decoderBlocks)
        {
            decoded = norm1.Forward(Engine.TensorAdd(decoded, Dropout(selfAttention.Attend(decoded, decoded, tau, null))));
            decoded = norm2.Forward(Engine.TensorAdd(decoded, Dropout(crossAttention.Attend(decoded, encoded, tau, delta))));
            decoded = norm3.Forward(Engine.TensorAdd(decoded, FeedForward(decoded, feedForward1, feedForward2)));
        }

        decoded = (_decoderNorm ?? throw new InvalidOperationException("The decoder norm is missing.")).Forward(decoded);
        var output = (_outputProjection ?? throw new InvalidOperationException("The output projection is missing.")).Forward(decoded);
        if (_useSeriesStationarization)
            output = Engine.TensorAdd(Engine.TensorMultiply(output, std), mean);

        return Engine.TensorNarrow(output, 1, output.Shape[1] - _predictionHorizon, _predictionHorizon);
    }

    // DataEmbedding without time features: a circular kernel-3 token convolution (a linear map of the steps t-1, t and
    // t+1, with wrap-around), plus the fixed sinusoidal position embedding, then dropout.
    private Tensor<T> Embed(Tensor<T> series, ILayer<T>? tokenEmbedding)
    {
        int steps = series.Shape[1];
        Tensor<T> Roll(int shift)
        {
            int start = ((shift % steps) + steps) % steps;
            if (start == 0) return series;
            return Engine.TensorConcatenate(new[]
            {
                Engine.TensorNarrow(series, 1, start, steps - start),
                Engine.TensorNarrow(series, 1, 0, start),
            }, 1);
        }

        var unfolded = Engine.TensorConcatenate(new[] { Roll(-1), series, Roll(1) }, 2);   // [B, L, 3E]: x[t-1], x[t], x[t+1]
        var tokens = (tokenEmbedding ?? throw new InvalidOperationException("The token embedding is missing.")).Forward(unfolded);
        tokens = (_positionalEncoding ?? throw new InvalidOperationException("The positional encoding is missing.")).Forward(tokens);
        return Dropout(tokens);
    }

    private Tensor<T> Dropout(Tensor<T> x) => _embeddingDropout?.Forward(x) ?? x;

    // The reference position-wise feed-forward: Dropout(Conv1x1(Dropout(GELU(Conv1x1(x))))), GELU exact (erf).
    private Tensor<T> FeedForward(Tensor<T> x, ILayer<T> first, ILayer<T> second)
    {
        var hidden = first.Forward(x);
        hidden = Engine.TensorMultiply(
            Engine.TensorMultiplyScalar(hidden, NumOps.FromDouble(0.5)),
            Engine.TensorAddScalar(Engine.TensorErf(Engine.TensorMultiplyScalar(hidden, NumOps.FromDouble(1.0 / Math.Sqrt(2.0)))), NumOps.One));
        return Dropout(second.Forward(Dropout(hidden)));
    }

    // True when the model runs a custom layer list instead of the reference topology.
    private bool UsesCustomChain => _tauLearner is null || _deltaLearner is null;

    // Whether ForwardChain reads the input as a [B, T, F] or [T, F] window (per-variable normalization) rather than a
    // flat window it normalizes as one series.
    private bool IsChainSequence(Tensor<T> input) => input.Rank == 3 || (input.Rank == 2 && input.Shape[1] == _numFeatures);

    // A custom layer list: the layers in order, between Series Stationarization and its inverse.
    private Tensor<T> ForwardChain(Tensor<T> input)
    {
        bool sequence = IsChainSequence(input);
        if (!sequence)
        {
            var flat = _useSeriesStationarization ? ApplySeriesStationarization(input, normalize: true) : input;
            foreach (var layer in Layers) flat = layer.Forward(flat);
            return _useSeriesStationarization ? ApplySeriesStationarization(flat, normalize: false) : flat;
        }

        var x = input.Rank == 2 ? Engine.Reshape(input, new[] { 1, input.Shape[0], input.Shape[1] }) : input;
        Tensor<T>? mean = null;
        Tensor<T>? std = null;
        var current = _useSeriesStationarization
            ? NormalizePerInstanceFeatureOnTape(x, _numFeatures, DefaultRevInEpsilon, out mean, out std)
            : x;
        foreach (var layer in Layers) current = layer.Forward(current);

        if (mean is not null && std is not null && current.Length % (x.Shape[0] * _numFeatures) == 0)
            current = DenormalizePerInstanceFeature(current, mean, std);
        return current;
    }

    private Tensor<T> ForecastNative(Tensor<T> historicalData, int horizon)
    {
        // No training-mode switch here: Forecast, PredictCore and the sampling loops run this in inference mode,
        // and a training forward that reaches it must keep dropout and batch normalization in training mode.
        var output = Forward(historicalData);
        int totalSteps = Math.Min(horizon, _predictionHorizon);
        if (output.Rank == 3 && output.Shape[1] > totalSteps)
        {
            output = Engine.TensorNarrow(output.Contiguous(), 1, 0, totalSteps);
        }

        return output;
    }

    /// <summary>
    /// Performs ONNX-based forecasting using the loaded model.
    /// </summary>
    /// <param name="input">Input tensor.</param>
    /// <returns>Forecast tensor.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> ONNX mode runs a pre-trained model for inference.
    /// This is typically faster than native mode but doesn't support training.
    /// </para>
    /// </remarks>
    protected override Tensor<T> ForecastOnnx(Tensor<T> input)
    {
        if (OnnxSession is null)
            throw new InvalidOperationException("ONNX session is not initialized.");

        var inputData = ConvertToFloatArray(input);
        var inputTensor = new OnnxTensors.DenseTensor<float>(
            inputData,
            new[] { 1, _sequenceLength, _numFeatures });

        var inputs = new List<NamedOnnxValue>
        {
            NamedOnnxValue.CreateFromTensor("input", inputTensor)
        };

        using var results = OnnxSession.Run(inputs);
        var outputTensor = results.First().AsTensor<float>();
        return ConvertFromOnnxTensor(outputTensor);
    }

    #endregion

    #region Model-Specific Processing

    /// <summary>
    /// Applies Series Stationarization or its inverse (de-stationarization).
    /// </summary>
    /// <param name="input">Input tensor.</param>
    /// <param name="normalize">True to normalize, false to de-normalize.</param>
    /// <returns>Transformed tensor.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Series Stationarization normalizes the input by subtracting
    /// its mean and dividing by its standard deviation. De-stationarization reverses this
    /// process to restore the original scale of the data.
    /// </para>
    /// </remarks>
    private Tensor<T> ApplySeriesStationarization(Tensor<T> input, bool normalize)
    {
        var result = new Tensor<T>(input._shape);
        var eps = NumOps.FromDouble(1e-5);

        if (normalize)
        {
            // Compute mean and std for this instance (population std plus eps), then normalize.
            using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
            if (input.Length == 0) return result;
            // The statistics stay one-element tensors: a compiled plan recomputes them from each input instead of
            // freezing the traced input's values, and an inference trace does not have to cross to the host.
            var flat = Engine.Reshape(input.Contiguous(), new[] { input.Length });
            Tensor<T> mean;
            Tensor<T> std;
            if (typeof(T) != typeof(float) && typeof(T) != typeof(double))
            {
                var wide = flat.Cast<double>();
                var wideMean = Engine.TensorDivideScalar(Engine.ReduceSum(wide, new[] { 0 }, keepDims: true), (double)input.Length);
                var variance = Engine.TensorDivideScalar(
                    Engine.ReduceSum(Engine.TensorSquare(Engine.TensorSubtract(wide, wideMean)), new[] { 0 }, keepDims: true), (double)input.Length);
                mean = wideMean.Cast<T>();
                std = Engine.TensorAddScalar(Engine.TensorSqrt(variance), NumOps.ToDouble(eps)).Cast<T>();
            }
            else
            {
                // Keep supported compiled types on the tensor trace; Cast reads host storage.
                var count = NumOps.FromDouble(input.Length);
                mean = Engine.TensorDivideScalar(Engine.ReduceSum(flat, new[] { 0 }, keepDims: true), count);
                var variance = Engine.TensorDivideScalar(
                    Engine.ReduceSum(Engine.TensorSquare(Engine.TensorSubtract(flat, mean)), new[] { 0 }, keepDims: true), count);
                std = Engine.TensorAddScalar(Engine.TensorSqrt(variance), eps);
            }
            var centered = Engine.TensorSubtract(flat, mean);

            // Store for de-normalization
            _instanceMean = mean;
            _instanceStd = std;

            result = Engine.Reshape(Engine.TensorDivide(centered, std), input._shape);
        }
        else
        {
            // De-normalize using stored statistics
            if (_instanceMean is null || _instanceStd is null)
            {
                return input; // No stored statistics, return as-is
            }

            // Tape-connected denormalization: output * std + mean (scalar stats
            // broadcast over the whole tensor). The manual per-element copy
            // detached the graph before the loss, zeroing all gradients. Stats are
            // constants (paper-faithful de-stationarization, Liu et al. 2022).
            var scaled = Engine.TensorMultiply(input, _instanceStd);
            return Engine.TensorAdd(scaled, _instanceMean);
        }

        return result;
    }

    /// <summary>
    /// Shifts the input window and appends new predictions for autoregressive forecasting.
    /// </summary>
    /// <param name="input">Current input tensor.</param>
    /// <param name="prediction">New prediction to append.</param>
    /// <returns>Updated input tensor for next iteration.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In autoregressive forecasting, we slide the input window
    /// forward in time, dropping old data and adding our predictions as new input.
    /// This allows the model to make predictions based on its own previous predictions.
    /// </para>
    /// </remarks>
    private Tensor<T> ShiftAndAppend(Tensor<T> input, Tensor<T> prediction)
    {
        var result = new Tensor<T>(input._shape);
        int seqLen = _sequenceLength;
        int predLen = Math.Min(_predictionHorizon, seqLen);

        // Shift existing data left
        for (int t = 0; t < seqLen - predLen; t++)
        {
            for (int f = 0; f < _numFeatures; f++)
            {
                int srcIdx = (t + predLen) * _numFeatures + f;
                int dstIdx = t * _numFeatures + f;
                if (srcIdx < input.Length && dstIdx < result.Length)
                {
                    result.Data.Span[dstIdx] = input.Data.Span[srcIdx];
                }
            }
        }

        // Append prediction
        for (int t = 0; t < predLen; t++)
        {
            for (int f = 0; f < _numFeatures; f++)
            {
                int srcIdx = t * _numFeatures + f;
                int dstIdx = (seqLen - predLen + t) * _numFeatures + f;
                if (srcIdx < prediction.Length && dstIdx < result.Length)
                {
                    result.Data.Span[dstIdx] = prediction.Data.Span[srcIdx];
                }
            }
        }

        return result;
    }

    #endregion

    #region Helper Methods

    /// <summary>
    /// Converts our tensor to a float array for ONNX.
    /// </summary>
    /// <param name="tensor">Input tensor.</param>
    /// <returns>Float array.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> ONNX models expect data in a specific format (float arrays).
    /// This method converts our generic tensor to that format.
    /// </para>
    /// </remarks>
    private float[] ConvertToFloatArray(Tensor<T> tensor)
    {
        var result = new float[tensor.Length];
        NumOps.ToFloatSpan(tensor.Data.Span.Slice(0, tensor.Length), result.AsSpan(0, tensor.Length));
        return result;
    }

    /// <summary>
    /// Converts an ONNX tensor back to our tensor type.
    /// </summary>
    /// <param name="onnxTensor">ONNX tensor.</param>
    /// <returns>Converted tensor.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> After ONNX inference, we need to convert the output
    /// back to our tensor format for further processing or returning to the user.
    /// </para>
    /// </remarks>
    private Tensor<T> ConvertFromOnnxTensor(OnnxTensors.Tensor<float> onnxTensor)
    {
        var shape = onnxTensor.Dimensions.ToArray();
        var result = new Tensor<T>(shape);
        var span = onnxTensor.ToArray();

        for (int i = 0; i < span.Length; i++)
        {
            result.Data.Span[i] = NumOps.FromDouble(span[i]);
        }

        return result;
    }

    #endregion

    #region IDisposable

    /// <summary>
    /// Disposes of managed resources.
    /// </summary>
    /// <param name="disposing">Whether this is a managed dispose.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Proper disposal frees up memory and resources.
    /// The ONNX session in particular holds unmanaged resources that need cleanup.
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
