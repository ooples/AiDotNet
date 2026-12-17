using AiDotNet.ActivationFunctions;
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

    /// <summary>
    /// Encoder layers for processing input sequence.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Encoder layers extract patterns from the historical data.
    /// Each layer contains attention and feedforward components.
    /// </para>
    /// </remarks>
    private readonly List<ILayer<T>> _encoderLayers = [];

    /// <summary>
    /// Decoder layers for generating predictions.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Decoder layers use the encoded representation to generate
    /// future predictions with cross-attention to the encoder output.
    /// </para>
    /// </remarks>
    private readonly List<ILayer<T>> _decoderLayers = [];

    /// <summary>
    /// Input projection layer.
    /// </summary>
    private ILayer<T>? _inputProjection;

    /// <summary>
    /// De-stationarization projection layer.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This layer learns to capture the statistical properties
    /// of the original data so they can be restored after attention processing.
    /// </para>
    /// </remarks>
    private ILayer<T>? _deStatProjection;

    /// <summary>
    /// Output projection layer.
    /// </summary>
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

    /// <summary>
    /// The projector that learns log tau of De-stationary Attention from the raw series and its standard deviation.
    /// </summary>
    /// <remarks>
    /// <para>
    /// Liu et al. (2022, Sec. 3.2): log tau = MLP(sigma_x, x) and Delta = MLP(mu_x, x), as the reference Projector
    /// builds them: a projection of each variable's raw series over time, concatenated with the statistic, then an
    /// MLP. The reference projects the series with a kernel-3 circular convolution across variables; here each
    /// variable is projected on its own (kernel 1). tau and Delta rescale every attention layer's logits
    /// (<see cref="MultiHeadAttentionLayer{T}.DeStationaryTau"/>), restoring the dependencies the normalized input
    /// lost. They replace two [heads, headDim] tensors that were initialised to 1 and 0 and never read (#2999).
    /// </para>
    /// </remarks>
    private readonly List<ILayer<T>> _tauProjector = new List<ILayer<T>>();

    /// <summary>The projector that learns Delta from the raw series and its mean; see <see cref="_tauProjector"/>.</summary>
    private readonly List<ILayer<T>> _deltaProjector = new List<ILayer<T>>();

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
    ?? PaperOptimizerFactory.CreateFor<T, Tensor<T>, Tensor<T>>(this)
    ?? new AdamOptimizer<T, Tensor<T>, Tensor<T>>(this,
        new AiDotNet.Models.Options.AdamOptimizerOptions<T, Tensor<T>, Tensor<T>>
        { InitialLearningRate = _options.LearningRate });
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
    ?? PaperOptimizerFactory.CreateFor<T, Tensor<T>, Tensor<T>>(this)
    ?? new AdamOptimizer<T, Tensor<T>, Tensor<T>>(this,
        new AiDotNet.Models.Options.AdamOptimizerOptions<T, Tensor<T>, Tensor<T>>
        { InitialLearningRate = _options.LearningRate });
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
            InitializeDeStationaryParameters();
        }
    }

    /// <summary>
    /// Extracts references to specific layers for the Non-stationary Transformer architecture.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> After creating all layers, we need to identify which layer
    /// serves which purpose (input, attention, output, etc.) so we can use them correctly
    /// during forward and backward passes.
    /// </para>
    /// </remarks>
    private void ExtractLayerReferences()
    {
        // Idempotent: runs in the ctor AND after deserialize; clear the encoder/
        // decoder lists first so the second call rebinds rather than appending a
        // doubled stack (which makes a clone diverge from the original).
        _encoderLayers.Clear();
        _decoderLayers.Clear();

        int layerIndex = 0;

        // Input projection (first dense layer)
        if (layerIndex < Layers.Count && Layers[layerIndex] is DenseLayer<T>)
        {
            _inputProjection = Layers[layerIndex++];
        }

        // De-stationarization projection (second dense layer)
        if (layerIndex < Layers.Count && Layers[layerIndex] is DenseLayer<T>)
        {
            _deStatProjection = Layers[layerIndex++];
        }

        // Extract encoder layers
        int encoderLayersPerBlock = 6; // Attention, LayerNorm, Dense, Dense, Dropout, LayerNorm
        for (int i = 0; i < _numEncoderLayers && layerIndex + encoderLayersPerBlock <= Layers.Count; i++)
        {
            for (int j = 0; j < encoderLayersPerBlock; j++)
            {
                _encoderLayers.Add(Layers[layerIndex++]);
            }
        }

        // Extract decoder layers
        int decoderLayersPerBlock = 9; // Self-Attn, LN, Cross-Attn, LN, Dense, Dense, Dropout, LN
        for (int i = 0; i < _numDecoderLayers && layerIndex + decoderLayersPerBlock <= Layers.Count; i++)
        {
            for (int j = 0; j < decoderLayersPerBlock; j++)
            {
                _decoderLayers.Add(Layers[layerIndex++]);
            }
        }

        // Output projection (last dense layer)
        if (layerIndex < Layers.Count)
        {
            _outputProjection = Layers[layerIndex];
        }
    }

    /// <summary>
    /// Initializes the learnable de-stationarization parameters (tau and delta).
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> The De-stationary Attention mechanism uses learnable parameters
    /// tau (scaling) and delta (bias) to adjust attention weights based on data statistics.
    /// These are initialized here and updated during training.
    /// </para>
    /// </remarks>
    private void InitializeDeStationaryParameters()
    {
        _tauProjector.Clear();
        _deltaProjector.Clear();
        if (!_useDeStationaryAttention)
            return;

        BuildDeStationaryProjector(_tauProjector, 1);
        BuildDeStationaryProjector(_deltaProjector, _sequenceLength);
    }

    // The reference Projector: series projection, then hidden layers of projection width with ReLU, then a linear
    // output (tau: one value per series, Delta: one per key position).
    private void BuildDeStationaryProjector(List<ILayer<T>> projector, int outputs)
    {
        projector.Add(new DenseLayer<T>(outputSize: 1, activationFunction: (IActivationFunction<T>?)null));
        projector.Add(new DenseLayer<T>(outputSize: _projectionDim, activationFunction: new ReLUActivation<T>()));
        projector.Add(new DenseLayer<T>(outputSize: _projectionDim, activationFunction: new ReLUActivation<T>()));
        projector.Add(new DenseLayer<T>(outputSize: outputs, activationFunction: (IActivationFunction<T>?)null));
    }

    // Runs a projector on the raw series [batch, steps, features] and a statistic [batch, 1, features]:
    // [batch, outputs].
    private Tensor<T> ProjectDeStationaryFactor(List<ILayer<T>> projector, Tensor<T> rawSeries, Tensor<T> statistic)
    {
        int batch = rawSeries.Shape[0];
        var series = projector[0].Forward(Engine.TensorPermute(rawSeries, new[] { 0, 2, 1 }));   // [batch, features, 1]
        var current = Engine.TensorConcatenate(new[]
        {
            Engine.Reshape(series, new[] { batch, _numFeatures }),
            Engine.Reshape(statistic, new[] { batch, _numFeatures }),
        }, 1);
        for (int i = 1; i < projector.Count; i++)
            current = projector[i].Forward(current);
        return current;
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

        // Apply Series Stationarization if enabled
        if (_useSeriesStationarization)
            historicalData = ApplySeriesStationarization(historicalData, normalize: true);

        var forecast = _useNativeMode ? ForecastNative(historicalData, _predictionHorizon) : ForecastOnnx(historicalData);

        // Apply de-stationarization if enabled
        if (_useSeriesStationarization)
            forecast = ApplySeriesStationarization(forecast, normalize: false);

        return forecast;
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

        return ApplySeriesStationarization(input, normalize: true);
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
    /// Performs the forward pass through the network.
    /// </summary>
    /// <param name="input">Input tensor with shape [batch, sequence, features].</param>
    /// <returns>Output tensor with predictions.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> The forward pass processes input data through all layers
    /// to produce predictions. For Non-stationary Transformer, this includes:
    /// 1. Series Stationarization (normalize input)
    /// 2. Encoder processing (extract patterns)
    /// 3. Decoder processing (generate predictions)
    /// 4. De-stationarization (restore original statistics)
    /// </para>
    /// </remarks>
    private Tensor<T> Forward(Tensor<T> input)
    {
        // A [steps, features] window or a [batch, steps, features] batch: Series Stationarization (Liu et al. 2022,
        // Sec. 3.1) normalizes each row and each variable over its own time axis, and the forecast is the output
        // head's prediction at the last input step, [batch, horizon, features]. The statistics used to be pooled over
        // the whole batch and every variable (scaling one variable moved the others' forecasts), and the forecast
        // copied the first values of the per-step output, i.e. the prediction made at the FIRST step, for row 0 only.
        bool sequence = input.Rank == 3 || (input.Rank == 2 && input.Shape[1] == _numFeatures);
        if (!sequence)
        {
            return ForwardFlat(input);
        }

        var x = input.Rank == 2 ? Engine.Reshape(input, new[] { 1, input.Shape[0], input.Shape[1] }) : input;
        Tensor<T>? mean = null;
        Tensor<T>? std = null;
        var current = _useSeriesStationarization
            ? NormalizePerInstanceFeatureOnTape(x, _numFeatures, DefaultRevInEpsilon, out mean, out std)
            : x;

        current = _inputProjection?.Forward(current) ?? current;

        // De-stationary Attention (Liu et al. 2022, eq. 6): every attention layer computes
        // softmax((tau Q K^T + 1 Delta^T) / sqrt(d_k)) V with log tau = MLP(sigma, x) and Delta = MLP(mu, x).
        var attentionLayers = new List<MultiHeadAttentionLayer<T>>();
        if (mean is not null && std is not null && _tauProjector.Count > 0 && _deltaProjector.Count > 0
            && x.Shape[1] == _sequenceLength)
        {
            var tau = Engine.Reshape(Engine.TensorExp(ProjectDeStationaryFactor(_tauProjector, x, std)), new[] { x.Shape[0] });
            var delta = ProjectDeStationaryFactor(_deltaProjector, x, mean);                       // [batch, steps]
            foreach (var layer in _encoderLayers.Concat(_decoderLayers))
            {
                if (layer is MultiHeadAttentionLayer<T> attention)
                {
                    attention.DeStationaryTau = tau;
                    attention.DeStationaryDelta = delta;
                    attentionLayers.Add(attention);
                }
            }
        }

        try
        {
            foreach (var layer in _encoderLayers)
            {
                current = layer.Forward(current);
            }

            foreach (var layer in _decoderLayers)
            {
                current = layer.Forward(current);
            }
        }
        finally
        {
            foreach (var attention in attentionLayers)
            {
                attention.DeStationaryTau = null;
                attention.DeStationaryDelta = null;
            }
        }

        var output = _outputProjection?.Forward(current) ?? current;
        int width = _predictionHorizon * _numFeatures;
        if (output.Rank == 3 && output.Shape[2] == width)
        {
            var last = Engine.TensorSliceAxis(output, 1, output.Shape[1] - 1);           // [batch, horizon * features]
            output = Engine.Reshape(last, new[] { x.Shape[0], _predictionHorizon, _numFeatures });
        }

        if (mean is not null && std is not null && output.Length % (x.Shape[0] * _numFeatures) == 0)
        {
            output = DenormalizePerInstanceFeature(output, mean, std);
        }

        return output;
    }

    // Inputs that are not laid out as [steps, features] (a flat vector): the stack runs on them as given, normalized
    // with whole-input statistics.
    private Tensor<T> ForwardFlat(Tensor<T> input)
    {
        var normalized = _useSeriesStationarization
            ? ApplySeriesStationarization(input, normalize: true)
            : input;

        var current = _inputProjection?.Forward(normalized) ?? normalized;
        foreach (var layer in _encoderLayers)
        {
            current = layer.Forward(current);
        }

        foreach (var layer in _decoderLayers)
        {
            current = layer.Forward(current);
        }

        var output = _outputProjection?.Forward(current) ?? current;
        return _useSeriesStationarization ? ApplySeriesStationarization(output, normalize: false) : output;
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
