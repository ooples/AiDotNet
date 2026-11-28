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
using Microsoft.ML.OnnxRuntime;
using OnnxTensors = Microsoft.ML.OnnxRuntime.Tensors;

using AiDotNet.Finance.Base;
namespace AiDotNet.Finance.Forecasting.Transformers;

/// <summary>
/// iTransformer (Inverted Transformer) neural network for time series forecasting.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (typically float or double).</typeparam>
/// <remarks>
/// <para>
/// iTransformer inverts the traditional transformer approach by treating each variable (channel)
/// as a token instead of each time step. This allows the model to learn cross-variable dependencies
/// more effectively through the attention mechanism.
/// </para>
/// <para>
/// <b>For Beginners:</b> Traditional transformers for time series treat each time step as a "word".
/// iTransformer flips this - it treats each variable (like price, volume) as a "word". This way,
/// the attention mechanism learns how different variables relate to each other, which is often
/// more useful for forecasting than just looking at temporal patterns.
/// </para>
/// <para>
/// <b>Reference:</b> Liu et al., "iTransformer: Inverted Transformers Are Effective for Time Series Forecasting",
/// ICLR 2024. https://arxiv.org/abs/2310.06625
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Create an iTransformer for multivariate forecasting with inverted attention
/// // Treats each variable as a token instead of each time step for better cross-variable learning
/// var architecture = new NeuralNetworkArchitecture&lt;double&gt;(
///     inputType: InputType.OneDimensional,
///     taskType: NeuralNetworkTaskType.Regression,
///     inputHeight: 96, inputWidth: 7, inputDepth: 1, outputSize: 24);
///
/// // Training mode with inverted variable-as-token attention
/// var model = new ITransformer&lt;double&gt;(architecture);
///
/// // ONNX inference mode with pre-trained model
/// var onnxModel = new ITransformer&lt;double&gt;(architecture, "itransformer_traffic.onnx");
/// </code>
/// </example>
[ModelDomain(ModelDomain.Finance)]
[ModelDomain(ModelDomain.TimeSeries)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelCategory(ModelCategory.Transformer)]
[ModelTask(ModelTask.Forecasting)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("iTransformer: Inverted Transformers Are Effective for Time Series Forecasting", "https://arxiv.org/abs/2310.06625", Year = 2024, Authors = "Yong Liu, Tengge Hu, Haoran Zhang, Haixu Wu, Shiyu Wang, Lintao Ma, Mingsheng Long")]
[PaperOptimizer(OptimizerKind.Adam, ReferenceBatchSize = 32, LearningRate = 5e-4,
                Provenance = RecipeProvenance.Searched,
                SearchedValues = [1e-3, 5e-4, 1e-4],
                Source = "Liu et al. 2024, Sec. 4: Adam with a batch size uniformly 32 over 10 epochs. The rate is recorded as searched rather than prescribed: the paper tries 1e-3, 5e-4 and 1e-4, and the middle value stands for the set, which is carried alongside it.")]
public partial class ITransformer<T> : ForecastingModelBase<T>
{
    #region Execution Mode

    /// <summary>
    /// Indicates whether this network uses native layers (true) or ONNX model (false).
    /// </summary>
    private readonly bool _useNativeMode;

    #endregion

    
    #region Native Mode Fields

    /// <summary>
    /// Variate embedding layer that embeds each variable's time series.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This layer takes the entire time series of each variable and
    /// compresses it into a dense vector (embedding). Think of it like summarizing each
    /// variable's history into a fixed-size representation.
    /// </para>
    /// </remarks>
    private ILayer<T>? _variateEmbedding;

    /// <summary>
    /// Transformer encoder layers for cross-variable attention.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> These layers use attention to learn how different variables
    /// relate to each other. Each variable "attends" to all other variables to understand
    /// their relationships (e.g., how volume affects price).
    /// </para>
    /// </remarks>
    private readonly List<ILayer<T>> _encoderLayers = [];

    /// <summary>
    /// Final layer normalization.
    /// </summary>
    private ILayer<T>? _finalNorm;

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
    private readonly ITransformerOptions<T> _options;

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
    /// The number of transformer layers.
    /// </summary>
    private int _numLayers;

    /// <summary>
    /// The number of attention heads.
    /// </summary>
    private int _numHeads;

    /// <summary>
    /// The model dimension.
    /// </summary>
    private int _modelDimension;

    /// <summary>
    /// The feedforward dimension.
    /// </summary>
    private int _feedForwardDimension;

    /// <summary>
    /// Whether to use instance normalization (RevIN).
    /// </summary>
    private bool _useInstanceNormalization;

    /// <summary>
    /// Dropout rate.
    /// </summary>
    private double _dropout;

    #endregion

    #region IForecastingModel Properties

    /// <inheritdoc/>
    public override int SequenceLength => _sequenceLength;

    /// <inheritdoc/>
    public override int PredictionHorizon => _predictionHorizon;

    /// <inheritdoc/>
    public override int NumFeatures => _numFeatures;

    /// <inheritdoc/>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> iTransformer doesn't use patches - it embeds entire variable
    /// time series as tokens. This property returns 0 to indicate patching is not used.
    /// </para>
    /// </remarks>
    public override int PatchSize => 0;

    /// <inheritdoc/>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> iTransformer doesn't use patches, so stride is not applicable.
    /// This property returns 0.
    /// </para>
    /// </remarks>
    public override int Stride => 0;

    /// <inheritdoc/>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In iTransformer, "channel independent" means something different.
    /// The model processes all channels together through cross-variable attention, but each
    /// variable produces its own independent forecast. This returns false because channels
    /// interact through attention.
    /// </para>
    /// </remarks>
    public override bool IsChannelIndependent => false;

    /// <inheritdoc/>
    public override bool UseNativeMode => _useNativeMode;

    #endregion

    #region Constructors

    /// <summary>
    /// Creates an iTransformer network using a pretrained ONNX model.
    /// </summary>
    /// <param name="architecture">The neural network architecture configuration.</param>
    /// <param name="onnxModelPath">Path to the ONNX model file.</param>
    /// <param name="sequenceLength">Input sequence length (default: 96).</param>
    /// <param name="predictionHorizon">Prediction horizon (default: 96).</param>
    /// <param name="numFeatures">Number of input features (default: 7).</param>
    /// <param name="optimizer">Optional optimizer for fine-tuning.</param>
    /// <param name="lossFunction">Optional loss function.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Use this constructor when you have a pretrained ONNX model.
    /// ONNX allows you to use models trained in other frameworks (like PyTorch) directly
    /// in C# without retraining.
    ///
    /// Example:
    /// <code>
    /// var arch = new NeuralNetworkArchitecture&lt;double&gt;(
    ///     inputType: InputType.ThreeDimensional,
    ///     inputHeight: 96,   // sequence_length
    ///     inputWidth: 7);    // num_features
    ///
    /// var model = new ITransformer&lt;double&gt;(arch, "itransformer_etth1.onnx");
    /// var forecast = model.Predict(historicalData);
    /// </code>
    /// </para>
    /// </remarks>
    public ITransformer(
        NeuralNetworkArchitecture<T> architecture,
        string onnxModelPath,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null,
        ITransformerOptions<T>? options = null)
        : base(architecture,
               lossFunction ?? new MeanSquaredErrorLoss<T>(),
               1.0)
    {
        // Validate ONNX model path
        if (string.IsNullOrWhiteSpace(onnxModelPath))
            throw new ArgumentException("ONNX model path cannot be null or empty.", nameof(onnxModelPath));
        if (!File.Exists(onnxModelPath))
            throw new FileNotFoundException($"ONNX model not found: {onnxModelPath}");

        options ??= new ITransformerOptions<T>();
        _options = options;
        Options = _options;

        _useNativeMode = false;
        OnnxModelPath = onnxModelPath;

        // Every field below was previously a LITERAL here while the native constructor read the
        // same value from a parameter, so the two constructors described different models even
        // when handed the same options object. Both now read the options.
        _sequenceLength = options.SequenceLength;
        _predictionHorizon = options.PredictionHorizon;
        _numFeatures = options.NumFeatures;
        _numLayers = options.NumLayers;
        _numHeads = options.NumHeads;
        _modelDimension = options.ModelDimension;
        _feedForwardDimension = options.FeedForwardDimension;
        _useInstanceNormalization = options.UseInstanceNormalization;
        _dropout = options.Dropout;

        InferenceSession? session = null;
        try
        {
            session = new InferenceSession(onnxModelPath);
            OnnxSession = session;
            // The rate this model publishes on its own options. Built bare, the optimizer
            // would use its own default instead and LearningRate would be configuration that
            // nothing reads — the defect that diverged MusicFlamingo's training.
            _optimizer = optimizer
    ?? PaperOptimizerFactory.CreateFor<T, Tensor<T>, Tensor<T>>(this)
    ?? new AdamOptimizer<T, Tensor<T>, Tensor<T>>(this,
        new AiDotNet.Models.Options.AdamOptimizerOptions<T, Tensor<T>, Tensor<T>>
        { InitialLearningRate = _options.LearningRate });
            _lossFunction = lossFunction ?? new MeanSquaredErrorLoss<T>();
            InitializeLayers();
        }
        catch
        {
            session?.Dispose();
            throw;
        }
    }

    /// <summary>
    /// Creates an iTransformer network using native library layers.
    /// </summary>
    /// <param name="architecture">The neural network architecture configuration.</param>
    /// <param name="sequenceLength">Input sequence length (default: 96).</param>
    /// <param name="predictionHorizon">Prediction horizon (default: 96).</param>
    /// <param name="numFeatures">Number of input features (default: 7).</param>
    /// <param name="numLayers">Number of transformer encoder layers (default: 2).</param>
    /// <param name="numHeads">Number of attention heads (default: 8).</param>
    /// <param name="modelDimension">Model dimension (default: 512).</param>
    /// <param name="feedForwardDimension">Feedforward dimension (default: 512).</param>
    /// <param name="useInstanceNormalization">Whether to use RevIN (default: true).</param>
    /// <param name="dropout">Dropout rate (default: 0.1).</param>
    /// <param name="optimizer">Optional optimizer for training.</param>
    /// <param name="lossFunction">Optional loss function.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Use this constructor to train an iTransformer model from scratch.
    /// iTransformer works by treating each variable as a token and learning cross-variable
    /// relationships through attention.
    ///
    /// Key parameters:
    /// - <b>sequenceLength</b>: How far back to look (e.g., 96 hours of history)
    /// - <b>predictionHorizon</b>: How far ahead to forecast (e.g., 96 hours ahead)
    /// - <b>numFeatures</b>: How many variables you have (e.g., 7 for OHLCV + indicators)
    /// - <b>numHeads</b>: Each head learns different cross-variable relationships
    ///
    /// Example:
    /// <code>
    /// var arch = new NeuralNetworkArchitecture&lt;double&gt;(
    ///     inputType: InputType.ThreeDimensional,
    ///     inputHeight: 96,
    ///     inputWidth: 7);
    ///
    /// var model = new ITransformer&lt;double&gt;(arch,
    ///     sequenceLength: 96,
    ///     predictionHorizon: 96,
    ///     numFeatures: 7);
    ///
    /// model.Train(inputs, targets);
    /// var forecast = model.Predict(newData);
    /// </code>
    /// </para>
    /// </remarks>
    public ITransformer(
        NeuralNetworkArchitecture<T> architecture,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null,
        ITransformerOptions<T>? options = null)
        : base(architecture,
               lossFunction ?? new MeanSquaredErrorLoss<T>(),
               1.0)
    {
        options ??= new ITransformerOptions<T>();

        // Same checks as before, reading the options rather than shadowing parameters. See the
        // note in FEDformer for why this stays a call instead of moving onto the options.
        ValidateParameters(options.SequenceLength, options.PredictionHorizon, options.NumFeatures,
            options.NumLayers, options.NumHeads, options.ModelDimension);

        _options = options;
        Options = _options;

        _useNativeMode = true;
        _sequenceLength = options.SequenceLength;
        _predictionHorizon = options.PredictionHorizon;
        _numFeatures = options.NumFeatures;
        _numLayers = options.NumLayers;
        _numHeads = options.NumHeads;
        _modelDimension = options.ModelDimension;
        _feedForwardDimension = options.FeedForwardDimension;
        _useInstanceNormalization = options.UseInstanceNormalization;
        _dropout = options.Dropout;

        // The rate this model publishes on its own options. Built bare, the optimizer
        // would use its own default instead and LearningRate would be configuration that
        // nothing reads — the defect that diverged MusicFlamingo's training.
        _optimizer = optimizer
    ?? PaperOptimizerFactory.CreateFor<T, Tensor<T>, Tensor<T>>(this)
    ?? new AdamOptimizer<T, Tensor<T>, Tensor<T>>(this,
        new AiDotNet.Models.Options.AdamOptimizerOptions<T, Tensor<T>, Tensor<T>>
        { InitialLearningRate = _options.LearningRate });
        _lossFunction = lossFunction ?? new MeanSquaredErrorLoss<T>();

        InitializeLayers();
    }

    /// <summary>
    /// Validates constructor parameters.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This method checks that all parameters are valid before
    /// creating the model. It catches common mistakes like setting dimensions to zero
    /// or using incompatible values (e.g., model dimension not divisible by number of heads).
    /// </para>
    /// </remarks>
    private static void ValidateParameters(int sequenceLength, int predictionHorizon, int numFeatures,
        int numLayers, int numHeads, int modelDimension)
    {
        if (sequenceLength < 1)
            throw new ArgumentOutOfRangeException(nameof(sequenceLength), "Sequence length must be at least 1.");
        if (predictionHorizon < 1)
            throw new ArgumentOutOfRangeException(nameof(predictionHorizon), "Prediction horizon must be at least 1.");
        if (numFeatures < 1)
            throw new ArgumentOutOfRangeException(nameof(numFeatures), "Number of features must be at least 1.");
        if (numLayers < 1)
            throw new ArgumentOutOfRangeException(nameof(numLayers), "Number of layers must be at least 1.");
        if (numHeads < 1)
            throw new ArgumentOutOfRangeException(nameof(numHeads), "Number of heads must be at least 1.");
        if (modelDimension % numHeads != 0)
            throw new ArgumentException("Model dimension must be divisible by number of heads.", nameof(modelDimension));
    }

    #endregion

    #region Initialization

    /// <summary>
    /// Initializes the neural network layers for iTransformer.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This method sets up the building blocks of the iTransformer model.
    /// The iTransformer architecture has three main components:
    /// </para>
    /// <para>
    /// <list type="number">
    /// <item><b>Variate Embedding:</b> Converts each variable's entire time series into a
    /// dense vector (token). Unlike PatchTST which creates multiple tokens per variable,
    /// iTransformer creates exactly one token per variable.</item>
    /// <item><b>Transformer Encoders:</b> Use attention to learn how variables relate to
    /// each other. For example, learning that high volume often precedes price movements.</item>
    /// <item><b>Output Projection:</b> Converts each variable's learned representation
    /// into a forecast for that variable.</item>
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
            Layers.AddRange(LayerHelper<T>.CreateDefaultITransformerLayers(
                Architecture, _sequenceLength, _predictionHorizon, _numFeatures,
                _numLayers, _numHeads, _modelDimension, _feedForwardDimension));

            ExtractLayerReferences();
        }
    }

    /// <summary>
    /// Extracts references to specific layers from the layer collection for direct access.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> iTransformer has several distinct components that need to be
    /// accessed individually during the forward pass:
    /// </para>
    /// <para>
    /// <list type="bullet">
    /// <item><b>Variate Embedding:</b> The first layer that converts each variable's
    /// time series into an embedding token.</item>
    /// <item><b>Encoder Layers:</b> Multiple transformer encoder layers that process
    /// the variable tokens using cross-variable attention.</item>
    /// <item><b>Final Normalization:</b> Layer normalization for stable outputs.</item>
    /// <item><b>Output Projection:</b> Maps learned representations to forecasts.</item>
    /// </list>
    /// </para>
    /// </remarks>
    private void ExtractLayerReferences()
    {
        // Idempotent: ExtractLayerReferences runs in the ctor AND again after
        // deserialize. Without clearing, the post-deserialize call appends onto
        // the construction-time references, so a clone runs a doubled encoder
        // stack and drifts from the original.
        _encoderLayers.Clear();

        int idx = 0;
        if (Layers.Count > idx)
            _variateEmbedding = Layers[idx++];

        for (int i = 0; i < _numLayers && idx < Layers.Count; i++)
        {
            _encoderLayers.Add(Layers[idx++]);
        }

        if (Layers.Count > idx)
            _finalNorm = Layers[idx++];

        if (Layers.Count > idx)
            _outputProjection = Layers[idx];
    }

    /// <summary>
    /// Validates that custom layers meet iTransformer's architectural requirements.
    /// </summary>
    /// <param name="layers">The list of custom layers to validate.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> iTransformer requires a minimum of 3 layers to function:
    /// </para>
    /// <para>
    /// <list type="number">
    /// <item><b>Variate Embedding:</b> Converts variable time series to embeddings</item>
    /// <item><b>At least one Encoder:</b> Processes embeddings with cross-variable attention</item>
    /// <item><b>Output Projection:</b> Produces the final forecast</item>
    /// </list>
    /// </para>
    /// </remarks>
    protected override void ValidateCustomLayers(List<ILayer<T>> layers)
    {
        base.ValidateCustomLayers(layers);

        if (layers.Count < 3)
            throw new ArgumentException("iTransformer requires at least 3 layers: variate embedding, encoder(s), and output projection.");
    }

    #endregion

    #region NeuralNetworkBase Overrides

    /// <inheritdoc/>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Training is only supported when using native mode (C# layers),
    /// not when using a pretrained ONNX model. Native mode allows you to adjust the model's
    /// parameters to fit your specific data.
    /// </para>
    /// </remarks>
    public override bool SupportsTraining => _useNativeMode;

    /// <summary>
    /// Makes a prediction using the input tensor.
    /// </summary>
    /// <param name="input">Input tensor of shape [batch_size, sequence_length, num_features].</param>
    /// <returns>Output tensor of shape [batch_size, prediction_horizon, num_features].</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This method takes historical time series data and returns
    /// predictions for future time steps. The input should contain your historical data
    /// organized as [samples, time_steps, features].
    /// </para>
    /// <para>
    /// Example:
    /// <code>
    /// // Input: 96 time steps, 7 features
    /// var historicalData = new Tensor&lt;double&gt;(new[] { 1, 96, 7 }, data);
    /// var forecast = model.Predict(historicalData);
    /// // Output: 96 predicted time steps, 7 features
    /// </code>
    /// </para>
    /// </remarks>
    protected override Tensor<T> PredictCore(Tensor<T> input)
    {
        return Forecast(input);
    }

    /// <summary>
    /// Training-mode forward: calls <see cref="Forward"/> directly so
    /// attention dropout and the inverted-variable projection stay in
    /// training mode under the gradient tape. The default path uses
    /// <c>ForecastNative</c>, which disables training-time behavior.
    /// </summary>
    protected override Tensor<T> ForwardNativeForTraining(Tensor<T> input)
    {
        return Forward(input);
    }

    // UpdateParameters re-sliced the flat vector across Layers by hand -- the base walks
    // exactly the same enumeration, so this said nothing the base does not already say.
    /// <summary>
    /// Gets metadata about the model for serialization and inspection.
    /// </summary>
    /// <returns>A ModelMetadata object containing model information.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Metadata describes the model's configuration and structure.
    /// This is useful for saving/loading models, logging experiments, and understanding
    /// what a saved model does without loading it fully.
    /// </para>
    /// </remarks>
    public override ModelMetadata<T> GetModelMetadata()
    {
        return new ModelMetadata<T>
        {
            AdditionalInfo = new Dictionary<string, object>
            {
                { "NetworkType", "iTransformer" },
                { "SequenceLength", _sequenceLength },
                { "PredictionHorizon", _predictionHorizon },
                { "NumFeatures", _numFeatures },
                { "NumLayers", _numLayers },
                { "NumHeads", _numHeads },
                { "ModelDimension", _modelDimension },
                { "UseNativeMode", _useNativeMode },
                { "ParameterCount", GetParameterCount() }
            },
            ModelDataProvider = () => _useNativeMode ? this.Serialize() : Array.Empty<byte>()
        };
    }

    /// <summary>
    /// Writes network-specific configuration data during serialization.
    /// </summary>
    /// <param name="writer">The binary writer to write data to.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Serialization converts the model to bytes for saving to disk.
    /// This method saves all iTransformer-specific settings like sequence length,
    /// number of layers, and attention heads.
    /// </para>
    /// </remarks>


    /// <summary>
    /// Reads network-specific configuration data during deserialization.
    /// </summary>
    /// <param name="reader">The binary reader to read data from.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Deserialization loads a model from bytes (e.g., from a saved file).
    /// This method reads back the iTransformer-specific settings that were saved.
    /// </para>
    /// </remarks>


    #endregion

    #region IForecastingModel Implementation

    /// <summary>
    /// Generates forecasts with optional uncertainty quantification.
    /// </summary>
    /// <param name="input">Input tensor of shape [batch_size, sequence_length, num_features].</param>
    /// <param name="quantiles">Optional quantiles for prediction intervals (e.g., [0.1, 0.5, 0.9]).</param>
    /// <returns>Forecast tensor of shape [batch_size, prediction_horizon, num_features].</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This method predicts future values for all your variables.
    /// The input is your historical data, and the output is predictions for each variable.
    /// </para>
    /// <para>
    /// Unlike PatchTST which processes patches, iTransformer processes each variable's
    /// entire time series as a single token, then uses attention to learn cross-variable
    /// relationships before generating forecasts.
    /// </para>
    /// </remarks>
    protected override Tensor<T> ForecastCore(Tensor<T> input, double[]? quantiles)
    {
        if (input is null)
            throw new ArgumentNullException(nameof(input));

        if (_useNativeMode)
        {
            return ForecastNative(input, quantiles);
        }
        else
        {
            return ForecastOnnx(input);
        }
    }

    /// <summary>
    /// Generates multi-step forecasts iteratively (autoregressive forecasting).
    /// </summary>
    /// <param name="input">Initial input tensor.</param>
    /// <param name="steps">Number of future steps to predict.</param>
    /// <returns>Tensor containing predictions for all requested steps.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> When you need to predict further than the model's native
    /// prediction horizon, autoregressive forecasting helps by:
    /// </para>
    /// <para>
    /// <list type="number">
    /// <item>Predict the next N steps (where N is the prediction horizon)</item>
    /// <item>Add those predictions to the input</item>
    /// <item>Predict the next N steps using the updated input</item>
    /// <item>Repeat until reaching the desired number of steps</item>
    /// </list>
    /// </para>
    /// <para>
    /// Note: Accuracy decreases for distant predictions because errors compound.
    /// </para>
    /// </remarks>
    public override Tensor<T> AutoregressiveForecast(Tensor<T> input, int steps)
    {
        if (input is null)
            throw new ArgumentNullException(nameof(input));
        if (steps < 1)
            throw new ArgumentOutOfRangeException(nameof(steps), "Steps must be at least 1.");

        var currentInput = input;
        var allPredictions = new List<Tensor<T>>();

        int stepsRemaining = steps;
        while (stepsRemaining > 0)
        {
            var forecast = Forecast(currentInput);
            int stepsToUse = Math.Min(stepsRemaining, _predictionHorizon);
            allPredictions.Add(forecast);
            stepsRemaining -= stepsToUse;

            if (stepsRemaining > 0)
            {
                currentInput = ShiftInputWithPredictions(currentInput, forecast, stepsToUse);
            }
        }

        return ConcatenatePredictions(allPredictions, steps);
    }

    /// <summary>
    /// Evaluates the model's forecasting performance on test data.
    /// </summary>
    /// <param name="inputs">Test input sequences.</param>
    /// <param name="targets">Actual target values.</param>
    /// <returns>Dictionary containing forecasting metrics (MAE, MSE, RMSE).</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Evaluation measures how well your trained model performs
    /// on data it hasn't seen before. The metrics returned are:
    /// </para>
    /// <para>
    /// <list type="bullet">
    /// <item><b>MAE:</b> Average absolute error - easy to interpret</item>
    /// <item><b>MSE:</b> Average squared error - penalizes large errors more</item>
    /// <item><b>RMSE:</b> Square root of MSE - same units as your data</item>
    /// </list>
    /// </para>
    /// <para>
    /// Lower values are better for all metrics.
    /// </para>
    /// </remarks>
    public override Dictionary<string, T> Evaluate(Tensor<T> inputs, Tensor<T> targets)
    {
        if (inputs is null)
            throw new ArgumentNullException(nameof(inputs));
        if (targets is null)
            throw new ArgumentNullException(nameof(targets));

        // Forecast can hand back a sliced VIEW, and the caller's targets may be one too; reading
        // .Data off a non-contiguous view throws. Materialise both once, up front.
        var forecast = Forecast(inputs);
        var predictions = forecast.IsContiguous ? forecast : forecast.Contiguous();
        var expected = targets.IsContiguous ? targets : targets.Contiguous();
        var metrics = new Dictionary<string, T>();

        var (mseSum, maeSum, count) = SumSquaredAndAbsoluteError(predictions, expected);
        metrics["MAE"] = NumOps.FromDouble(maeSum / count);
        metrics["MSE"] = NumOps.FromDouble(mseSum / count);
        metrics["RMSE"] = NumOps.Sqrt(metrics["MSE"]);

        return metrics;
    }

    /// <summary>
    /// Applies instance normalization (RevIN) during inference for distribution shift handling.
    /// </summary>
    /// <param name="input">Input tensor to normalize.</param>
    /// <returns>Normalized tensor with zero mean and unit variance per instance.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> RevIN helps the model handle data where statistics change over time.
    /// For example, if stock prices go from $100 to $1000, RevIN normalizes each sequence
    /// so the model sees consistent, standardized data regardless of the absolute scale.
    /// </para>
    /// </remarks>
    public override Tensor<T> ApplyInstanceNormalization(Tensor<T> input)
    {
        if (!_useInstanceNormalization)
            return input;

        return ApplyRevIN(input, normalize: true);
    }

    /// <summary>
    /// Gets financial-specific metrics from the model.
    /// </summary>
    /// <returns>Dictionary containing model configuration metrics.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Returns information about the model's configuration:
    /// </para>
    /// <para>
    /// <list type="bullet">
    /// <item><b>SequenceLength:</b> Input history length</item>
    /// <item><b>PredictionHorizon:</b> Forecast length</item>
    /// <item><b>NumFeatures:</b> Number of variables (tokens in iTransformer)</item>
    /// <item><b>ParameterCount:</b> Total trainable parameters</item>
    /// </list>
    /// </para>
    /// </remarks>
    public override Dictionary<string, T> GetFinancialMetrics()
    {
        return new Dictionary<string, T>
        {
            ["SequenceLength"] = NumOps.FromDouble(_sequenceLength),
            ["PredictionHorizon"] = NumOps.FromDouble(_predictionHorizon),
            ["NumFeatures"] = NumOps.FromDouble(_numFeatures),
            ["NumTokens"] = NumOps.FromDouble(_numFeatures), // In iTransformer, each feature is a token
            ["ParameterCount"] = NumOps.FromDouble(GetParameterCount())
        };
    }

    #endregion

    #region Forward/Backward Pass

    /// <summary>
    /// Performs the forward pass through the iTransformer network.
    /// </summary>
    /// <param name="input">Input tensor containing time series data.</param>
    /// <returns>Output tensor containing the forecast.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> The forward pass is how data flows through the network.
    /// In iTransformer, the key innovation is the "inverted" approach:
    /// </para>
    /// <para>
    /// <list type="number">
    /// <item><b>RevIN (optional):</b> Normalize input to handle distribution shift</item>
    /// <item><b>Inversion:</b> Transpose data so each variable becomes a token
    /// (shape changes from [batch, time, features] to [batch, features, time])</item>
    /// <item><b>Variate Embedding:</b> Embed each variable's time series into a dense vector</item>
    /// <item><b>Cross-Variable Attention:</b> Learn relationships between variables</item>
    /// <item><b>Output Projection:</b> Generate forecasts for each variable</item>
    /// <item><b>Un-inversion:</b> Transpose back to [batch, time, features]</item>
    /// <item><b>Reverse RevIN:</b> Scale back to original data range</item>
    /// </list>
    /// </para>
    /// </remarks>
    private Tensor<T> Forward(Tensor<T> input)
    {
        var processed = _useInstanceNormalization ? ApplyRevIN(input, normalize: true) : input;

        // Invert: transpose from [batch, seq, features] to [batch, features, seq]
        var inverted = InvertInput(processed);

        // Process through layers
        var output = inverted;
        foreach (var layer in Layers)
        {
            output = layer.Forward(output);
        }

        // Un-invert: transpose back from [batch, features, pred] to [batch, pred, features]
        output = UninvertOutput(output);

        if (_useInstanceNormalization)
        {
            output = ApplyRevIN(output, normalize: false);
        }

        return output;
    }

    /// <summary>
    /// Generates forecasts using native C# layers.
    /// </summary>
    /// <param name="input">Input tensor containing time series data.</param>
    /// <param name="quantiles">Optional quantiles for uncertainty estimation.</param>
    /// <returns>Forecast tensor.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This method runs the iTransformer using pure C# neural network
    /// layers. It ensures the model is in inference mode (no dropout) before generating
    /// predictions.
    /// </para>
    /// </remarks>
    protected override Tensor<T> ForecastNative(Tensor<T> input, double[]? quantiles)
    {
        // No training-mode switch here: Forecast, PredictCore and the sampling loops run this in inference mode,
        // and a training forward that reaches it must keep dropout and batch normalization in training mode.
        return Forward(input);
    }

    /// <summary>
    /// Generates forecasts using a pretrained ONNX model.
    /// </summary>
    /// <param name="input">Input tensor containing time series data.</param>
    /// <returns>Forecast tensor from the ONNX model.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> ONNX mode uses a pretrained model for inference.
    /// The process converts data to ONNX format, runs the model, and converts back.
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

    #region iTransformer-Specific Processing

    /// <summary>
    /// Inverts the input tensor by transposing time and feature dimensions.
    /// </summary>
    /// <param name="input">Input tensor of shape [batch, seq_len, features].</param>
    /// <returns>Inverted tensor of shape [batch, features, seq_len].</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This is the key operation that makes iTransformer different.
    /// Traditional transformers treat time steps as tokens. By inverting (transposing),
    /// we make each variable/feature into a token instead.
    /// </para>
    /// <para>
    /// After inversion, when attention is computed, each variable "looks at" all other
    /// variables to understand their relationships. This is particularly useful for
    /// multivariate forecasting where variables are correlated (like OHLCV data).
    /// </para>
    /// </remarks>
    private Tensor<T> InvertInput(Tensor<T> input)
    {
        // Invert the sequence/feature axes so attention runs over variates
        // (iTransformer, Liu et al. 2024). Tape-connected permute — the previous
        // manual index copy built a detached tensor and crashed on non-rank-3
        // input. [B, seq, feat] -> [B, feat, seq]; rank-2 [seq, feat] -> [feat, seq].
        return input.Rank == 3
            ? Engine.TensorPermute(input, new[] { 0, 2, 1 })
            : Engine.TensorPermute(input, new[] { 1, 0 });
    }

    /// <summary>
    /// Un-inverts the output tensor by transposing back to standard layout.
    /// </summary>
    /// <param name="output">Output tensor of shape [batch, features, pred_horizon].</param>
    /// <returns>Un-inverted tensor of shape [batch, pred_horizon, features].</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> After processing through the transformer, we need to convert
    /// the output back to the standard time series format [batch, time, features] so it
    /// can be used for evaluation and downstream tasks.
    /// </para>
    /// </remarks>
    private Tensor<T> UninvertOutput(Tensor<T> output)
    {
        // Transpose back from [B, feat, pred] to [B, pred, feat]. This sits
        // BETWEEN the layers and the loss, so it MUST be tape-connected or the
        // gradient never reaches the layer weights — the manual index copy
        // detached the graph (zero gradients). rank-2 [feat, pred] -> [pred, feat].
        return output.Rank == 3
            ? Engine.TensorPermute(output, new[] { 0, 2, 1 })
            : Engine.TensorPermute(output, new[] { 1, 0 });
    }

    #endregion

    #region Helper Methods

    /// <summary>
    /// Applies Reversible Instance Normalization (RevIN) to handle distribution shift.
    /// </summary>
    /// <param name="input">Input tensor to normalize or denormalize.</param>
    /// <param name="normalize">True to normalize (before model), false to denormalize (after model).</param>
    /// <returns>Normalized or denormalized tensor.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> RevIN handles the common problem in time series where data
    /// statistics change over time (non-stationarity). For example, stock prices might
    /// average $100 one year and $500 the next.
    /// </para>
    /// <para>
    /// RevIN normalizes each input sequence to zero mean and unit variance, processes it
    /// through the model, then reverses the normalization so predictions are in the
    /// original scale.
    /// </para>
    /// </remarks>
    private Tensor<T> ApplyRevIN(Tensor<T> input, bool normalize)
    {
        // Element-wise reads below require contiguous backing memory.
        input = input.IsContiguous ? input : input.Contiguous();

        var result = new Tensor<T>(input._shape);

        if (normalize)
        {
            _instanceMean = CalculateInstanceMean(input);
            _instanceStd = CalculateInstanceStd(input, _instanceMean);

            // (x - mean[i % F]) / stdev[i % F] over the full feature rows and the partial tail row, where
            // stdev = sqrt(var + eps) as in the RevIN reference, so denormalizing by stdev is its exact inverse.
            using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
            var (rows, tail) = FeatureRows(input);
            var denominator = _instanceStd;
            var rowShape = rows._shape;
            var normalizedRows = Engine.TensorDivide(
                Engine.TensorSubtract(rows, Engine.TensorBroadcastTo(Engine.Reshape(_instanceMean, new[] { 1, _numFeatures }), rowShape)),
                Engine.TensorBroadcastTo(Engine.Reshape(denominator, new[] { 1, _numFeatures }), rowShape));
            var flatResult = Engine.Reshape(normalizedRows, new[] { normalizedRows.Length });
            if (tail is not null)
            {
                int tailLength = tail.Length;
                var normalizedTail = Engine.TensorDivide(
                    Engine.TensorSubtract(tail, Engine.TensorNarrow(_instanceMean, 0, 0, tailLength).Contiguous()),
                    Engine.TensorNarrow(denominator, 0, 0, tailLength).Contiguous());
                flatResult = Engine.TensorConcatenate(new[] { flatResult, normalizedTail }, 0);
            }

            result = Engine.Reshape(flatResult, input._shape);
        }
        else
        {
            if (_instanceMean is null || _instanceStd is null)
                return input;

            // Tape-connected denormalization: output * std + mean, broadcasting the
            // per-feature stats [numFeatures] across the leading [batch, horizon]
            // dims (features is the trailing axis). Manual per-element indexing here
            // detached the graph right before the loss, zeroing all gradients. The
            // RevIN stats are treated as constants (paper-faithful affine reverse).
            var scaled = Engine.TensorMultiply(input, _instanceStd);
            return Engine.TensorAdd(scaled, _instanceMean);
        }

        return result;
    }

    /// <summary>
    /// Calculates the mean value for each feature across the time dimension.
    /// </summary>
    /// <param name="input">Input tensor to calculate mean from.</param>
    /// <returns>Tensor of shape [num_features] containing the mean of each feature.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Calculates the average value of each variable over time.
    /// This is used by RevIN to center the data (subtract mean so values are around 0).
    /// </para>
    /// </remarks>
    private Tensor<T> CalculateInstanceMean(Tensor<T> input)
    {
        input = input.IsContiguous ? input : input.Contiguous();

        // Element i belongs to feature i % F: sum the full rows and the partial tail row, then divide by
        // the number of values each feature actually has (one more for the features the tail reaches).
        using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        var counts = FeatureSampleCounts(input.Length);
        var (rows, tail) = FeatureRows(input);
        var sum = AddFeatureTail(Engine.ReduceSum(rows, new[] { 0 }, false), tail);
        var mean = Engine.TensorDivide(sum, counts);
        if (TensorReductionHelper.AllFinite(Engine, mean) || !TensorReductionHelper.AllFinite(Engine, input))
            return mean;

        // In Half a feature's sum passes 65504 long before its mean does: sum in units of c = max |x| + 1 instead,
        // where a sum of n values is at most n.
        T scale = InstanceScale(input);
        var (unitRows, unitTail) = FeatureRows(Engine.TensorDivideScalar(input, scale));
        var unitSum = AddFeatureTail(Engine.ReduceSum(unitRows, new[] { 0 }, false), unitTail);
        return Engine.TensorMultiplyScalar(Engine.TensorDivide(unitSum, counts), scale);
    }

    /// <summary>The unit, max |x| + 1, the instance statistics fall back to when their direct sums overflow.</summary>
    private T InstanceScale(Tensor<T> input)
        => NumOps.Add(Engine.TensorMaxValue(Engine.TensorAbs(input)), NumOps.One);

    /// <summary>
    /// Calculates the standard deviation for each feature across the time dimension.
    /// </summary>
    /// <param name="input">Input tensor to calculate standard deviation from.</param>
    /// <param name="mean">Pre-calculated mean values for each feature.</param>
    /// <returns>Tensor of shape [num_features] containing the standard deviation of each feature.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Standard deviation measures how spread out values are.
    /// RevIN divides by std to scale data to a consistent range (roughly -2 to +2).
    /// </para>
    /// </remarks>
    private Tensor<T> CalculateInstanceStd(Tensor<T> input, Tensor<T> mean)
    {
        input = input.IsContiguous ? input : input.Contiguous();

        // RevIN (Kim et al. 2022): stdev = sqrt(population variance + eps) per feature, where element i
        // belongs to feature i % F and each feature divides by its own count.
        using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        var counts = FeatureSampleCounts(input.Length);
        var (rows, tail) = FeatureRows(input);
        var centered = Engine.TensorSubtract(rows, Engine.TensorBroadcastTo(Engine.Reshape(mean, new[] { 1, _numFeatures }), rows._shape));
        Tensor<T>? centeredTail = tail is null
            ? null
            : Engine.TensorSubtract(tail, Engine.TensorNarrow(mean, 0, 0, tail.Length).Contiguous());
        var sumSq = AddFeatureTail(
            Engine.ReduceSum(Engine.TensorMultiply(centered, centered), new[] { 0 }, false),
            centeredTail is null ? null : Engine.TensorMultiply(centeredTail, centeredTail));
        var std = Engine.TensorSqrt(Engine.TensorAddScalar(Engine.TensorDivide(sumSq, counts), NumOps.FromDouble(RevINEpsilon)));
        if (TensorReductionHelper.AllFinite(Engine, std)
            || !TensorReductionHelper.AllFinite(Engine, input) || !TensorReductionHelper.AllFinite(Engine, mean))
            return std;

        // In Half the sum of squared deviations passes 65504 long before the std does (40 values near 200 give 9e5),
        // so the std was infinite and every normalized value 0. In units of c = max |x| + 1 every squared deviation
        // is at most 4, and std = c * sqrt(sum (u - mean(u))^2 / n + eps / c^2).
        T scale = InstanceScale(input);
        var unitMean = Engine.TensorDivideScalar(mean, scale);
        var (unitRows, unitTail) = FeatureRows(Engine.TensorDivideScalar(input, scale));
        var unitCentered = Engine.TensorSubtract(
            unitRows, Engine.TensorBroadcastTo(Engine.Reshape(unitMean, new[] { 1, _numFeatures }), unitRows._shape));
        Tensor<T>? unitCenteredTail = unitTail is null
            ? null
            : Engine.TensorSubtract(unitTail, Engine.TensorNarrow(unitMean, 0, 0, unitTail.Length).Contiguous());
        var unitSumSq = AddFeatureTail(
            Engine.ReduceSum(Engine.TensorMultiply(unitCentered, unitCentered), new[] { 0 }, false),
            unitCenteredTail is null ? null : Engine.TensorMultiply(unitCenteredTail, unitCenteredTail));
        T unitEpsilon = NumOps.Divide(NumOps.FromDouble(RevINEpsilon), NumOps.Multiply(scale, scale));
        return Engine.TensorMultiplyScalar(
            Engine.TensorSqrt(Engine.TensorAddScalar(Engine.TensorDivide(unitSumSq, counts), unitEpsilon)), scale);
    }

    /// <summary>Added to each feature's variance before the square root (the RevIN reference's eps).</summary>
    private const double RevINEpsilon = 1e-5;

    /// <summary>
    /// How many values each feature has in a flat input of the given length: the full rows, plus one for
    /// the features 0..tail-1 that the trailing partial row reaches.
    /// </summary>
    private Tensor<T> FeatureSampleCounts(int length)
    {
        int rowCount = length / _numFeatures;
        if (rowCount == 0)
            throw new ArgumentException(
                $"RevIN needs at least one time step for every feature: the input has {length} values for {_numFeatures} features.");
        var counts = Engine.TensorFullLike(new Tensor<T>(new[] { _numFeatures }), NumOps.FromDouble(rowCount));
        int tailLength = length - rowCount * _numFeatures;
        if (tailLength == 0)
            return counts;
        var ones = Engine.TensorFullLike(new Tensor<T>(new[] { tailLength }), NumOps.One);
        return AddFeatureTail(counts, ones);
    }

    /// <summary>The flat input as full [rows, F] feature rows plus the trailing partial row, if any.</summary>
    private (Tensor<T> Rows, Tensor<T>? Tail) FeatureRows(Tensor<T> input)
    {
        int rowCount = input.Length / _numFeatures;
        int tailLength = input.Length - rowCount * _numFeatures;
        var flat = Engine.Reshape(input.Contiguous(), new[] { input.Length });
        var rows = rowCount > 0
            ? Engine.Reshape(Engine.TensorNarrow(flat, 0, 0, rowCount * _numFeatures), new[] { rowCount, _numFeatures })
            : new Tensor<T>(new[] { 0, _numFeatures });
        return (rows, tailLength > 0 ? Engine.TensorNarrow(flat, 0, rowCount * _numFeatures, tailLength).Contiguous() : null);
    }

    /// <summary>Adds a partial tail row (features 0..tail-1) to per-feature totals.</summary>
    private Tensor<T> AddFeatureTail(Tensor<T> totals, Tensor<T>? tail)
    {
        if (tail is null) return totals;
        var padded = tail.Length == _numFeatures
            ? tail
            : Engine.TensorConcatenate(new[] { tail, new Tensor<T>(new[] { _numFeatures - tail.Length }) }, 0);
        return Engine.TensorAdd(totals, padded);
    }

    /// <summary>
    /// Shifts the input window forward in time by incorporating new predictions.
    /// </summary>
    /// <param name="input">Original input tensor.</param>
    /// <param name="predictions">New predictions to append.</param>
    /// <param name="stepsToShift">Number of time steps to shift.</param>
    /// <returns>New input tensor with predictions incorporated.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Used for autoregressive forecasting. Shifts the input window
    /// forward by dropping old data and adding predictions as new data.
    /// </para>
    /// </remarks>
    protected override Tensor<T> ShiftInputWithPredictions(Tensor<T> input, Tensor<T> predictions, int stepsToShift)
    {
        var newData = new T[input.Length];
        int shiftAmount = stepsToShift * _numFeatures;

        // Both operands may be SLICED VIEWS, whose backing memory is not contiguous; reading .Data
        // off one throws "Cannot get contiguous Memory from a non-contiguous tensor view". Same
        // guard TimeMachine uses in this folder.
        var sourceInput = input.IsContiguous ? input : input.Contiguous();
        var sourcePredictions = predictions.IsContiguous ? predictions : predictions.Contiguous();

        Array.Copy(sourceInput.Data.ToArray(), shiftAmount, newData, 0, input.Length - shiftAmount);
        Array.Copy(sourcePredictions.Data.ToArray(), 0, newData, input.Length - shiftAmount, shiftAmount);

        return new Tensor<T>(input._shape, new Vector<T>(newData));
    }

    /// <summary>
    /// Concatenates multiple prediction tensors into a single long forecast.
    /// </summary>
    /// <param name="predictions">List of prediction tensors from autoregressive steps.</param>
    /// <param name="totalSteps">Total number of steps requested in the forecast.</param>
    /// <returns>Combined forecast tensor with all requested steps.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Combines multiple shorter predictions into one long forecast.
    /// Used when autoregressive forecasting produces multiple chunks of predictions.
    /// </para>
    /// </remarks>
    protected override Tensor<T> ConcatenatePredictions(List<Tensor<T>> predictions, int totalSteps)
    {
        var outputData = new T[totalSteps * _numFeatures];
        int currentIdx = 0;

        foreach (var prediction in predictions)
        {
            // A prediction produced by slicing the model output is a VIEW, and reading .Data off a
            // non-contiguous view throws. Materialise first, as TimeMachine does in this folder.
            var pred = prediction.IsContiguous ? prediction : prediction.Contiguous();

            int stepsToCopy = Math.Min(_predictionHorizon, totalSteps - currentIdx / _numFeatures);
            int elementsToCopy = stepsToCopy * _numFeatures;

            // The final chunk can be shorter than the horizon, and a prediction can be shorter
            // than the horizon when the model is configured with a small PredictionHorizon.
            elementsToCopy = Math.Min(elementsToCopy, pred.Length);
            if (elementsToCopy <= 0)
                break;

            Array.Copy(pred.Data.ToArray(), 0, outputData, currentIdx, elementsToCopy);
            currentIdx += elementsToCopy;

            if (currentIdx >= totalSteps * _numFeatures)
                break;
        }

        return new Tensor<T>(new[] { totalSteps, _numFeatures }, new Vector<T>(outputData));
    }

    #endregion

    #region IDisposable

    /// <summary>
    /// Releases resources used by the iTransformer model.
    /// </summary>
    /// <param name="disposing">True if disposing managed resources, false if called from finalizer.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Cleanup method that releases resources when the model is no longer needed.
    /// In ONNX mode, this releases the inference session. Use the model in a using statement
    /// for automatic cleanup:
    /// <code>
    /// using var model = new ITransformer&lt;double&gt;(architecture);
    /// // Use the model...
    /// // Automatically cleaned up here
    /// </code>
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


