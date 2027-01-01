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
/// ETSformer: Exponential Smoothing Transformer for time series forecasting.
/// </summary>
/// <typeparam name="T">The numeric type for calculations.</typeparam>
/// <remarks>
/// <para>
/// ETSformer combines classical exponential smoothing (ETS) methods with transformer
/// attention mechanisms to create an interpretable time series forecasting model.
/// It explicitly models level, trend, and seasonal components.
/// </para>
/// <para>
/// <b>For Beginners:</b> ETSformer is like having a smart forecaster that can:
///
/// 1. **See the Level**: The overall value of the time series (like average price level)
/// 2. **See the Trend**: Whether values are going up or down over time
/// 3. **See Seasonality**: Repeating patterns (like daily or weekly cycles)
///
/// Unlike black-box models, ETSformer lets you inspect each component to understand
/// WHY it makes certain predictions. This is valuable in finance where explainability matters.
/// </para>
/// <para>
/// <b>Key Innovation:</b> The exponential smoothing attention mechanism applies learnable
/// decay factors, giving more weight to recent observations while still considering
/// historical patterns through the transformer architecture.
/// </para>
/// <para>
/// <b>Reference:</b> Woo et al., "ETSformer: Exponential Smoothing Transformers for
/// Time-series Forecasting", 2022. https://arxiv.org/abs/2202.01381
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Create an ETSformer for interpretable time series forecasting
/// // Combines exponential smoothing with transformer attention for level/trend/seasonal decomposition
/// var architecture = new NeuralNetworkArchitecture&lt;double&gt;(
///     inputType: InputType.OneDimensional,
///     taskType: NeuralNetworkTaskType.Regression,
///     inputHeight: 96, inputWidth: 7, inputDepth: 1, outputSize: 24);
///
/// // Training mode with exponential smoothing attention
/// var model = new ETSformer&lt;double&gt;(architecture);
///
/// // ONNX inference mode with pre-trained model
/// var onnxModel = new ETSformer&lt;double&gt;(architecture, "etsformer_electricity.onnx");
/// </code>
/// </example>
[ModelDomain(ModelDomain.Finance)]
[ModelDomain(ModelDomain.TimeSeries)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelCategory(ModelCategory.Transformer)]
[ModelTask(ModelTask.Forecasting)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("ETSformer: Exponential Smoothing Transformers for Time-series Forecasting", "https://arxiv.org/abs/2202.01381", Year = 2022, Authors = "Gerald Woo, Chenghao Liu, Doyen Sahoo, Akshat Kumar, Steven Hoi")]
[PaperOptimizer(OptimizerKind.Unspecified, WarmupFraction = 0.2, MinLearningRate = 0,
                Schedule = LearningRateSchedulerType.CosineAnnealing,
                Source = "Woo et al. 2022, Sec. 5: the learning rate is scheduled with linear warmup "
                        + "over 3 epochs and cosine annealing thereafter, for a total of 15 training "
                        + "epochs on all datasets -- a warmup fraction of one fifth. The peak rate "
                        + "appears only as a row label in the hyperparameter table with no extractable "
                        + "value, and the paper names no optimizer, so neither is declared.")]
public partial class ETSformer<T> : ForecastingModelBase<T>
{
    #region Execution Mode

    /// <summary>
    /// Indicates whether the model operates in native C# mode (true) or ONNX inference mode (false).
    /// </summary>
    private readonly bool _useNativeMode;

    #endregion

    
    #region Native Mode Fields

    /// <summary>
    /// Reference to the input embedding layer.
    /// </summary>
    private DenseLayer<T>? _inputEmbedding;

    /// <summary>
    /// Reference to encoder attention layers.
    /// </summary>
    private List<MultiHeadAttentionLayer<T>>? _encoderAttentionLayers;

    /// <summary>
    /// Reference to decoder attention layers.
    /// </summary>
    private List<MultiHeadAttentionLayer<T>>? _decoderAttentionLayers;

    /// <summary>
    /// Reference to the output projection layer.
    /// </summary>
    private DenseLayer<T>? _outputProjection;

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
    /// The optimizer used for training (gradient-based parameter updates).
    /// </summary>
    private readonly IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> _optimizer;
    private protected override bool StreamWithDefaultSettings => true;

    /// <inheritdoc />
    // RevIN ApplyInstanceNormalization computes per-batch mean/std under NoGradScope and caches
    // them on _instanceMean/_instanceStd; opting out avoids a declined step-1 compiled trace that
    // would otherwise advance DropoutLayer RNG state before falling back to the eager tape.
    private protected override bool HostPreprocessesTrainingInput => _useInstanceNormalization;

    /// <summary>
    /// The loss function used for training.
    /// </summary>
    private readonly ILossFunction<T> _lossFunction;
    private readonly ETSformerOptions<T> _options;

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
    /// The model dimension (embedding size).
    /// </summary>
    private int _modelDimension;

    /// <summary>
    /// The number of encoder layers.
    /// </summary>
    private int _numEncoderLayers;

    /// <summary>
    /// The number of decoder layers.
    /// </summary>
    private int _numDecoderLayers;

    /// <summary>
    /// The number of attention heads.
    /// </summary>
    private int _numHeads;

    /// <summary>
    /// The dropout rate.
    /// </summary>
    private double _dropout;

    /// <summary>
    /// Top-K frequencies for seasonal decomposition.
    /// </summary>
    private int _topK;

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
    public override int PatchSize => 1; // ETSformer doesn't use patching

    /// <inheritdoc/>
    public override int Stride => 1;

    /// <inheritdoc/>
    public override bool IsChannelIndependent => false; // ETSformer processes all channels together

    /// <inheritdoc/>
    public override bool UseNativeMode => _useNativeMode;

    #endregion

    #region Constructors

    /// <summary>
    /// Creates an ETSformer model in ONNX inference mode using a pre-trained model.
    /// </summary>
    /// <param name="architecture">The neural network architecture configuration.</param>
    /// <param name="onnxModelPath">Path to the pre-trained ONNX model file.</param>
    /// <param name="options">Configuration options for the model.</param>
    /// <param name="optimizer">Optional optimizer (not used in ONNX mode but stored for interface compliance).</param>
    /// <param name="lossFunction">Optional loss function (not used in ONNX mode but stored for interface compliance).</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Use this constructor when you have a pre-trained ETSformer model
    /// saved as an ONNX file. This is the fastest way to run inference since ONNX Runtime
    /// is highly optimized.
    /// </para>
    /// </remarks>
    /// <exception cref="ArgumentNullException">Thrown when onnxModelPath is null or empty.</exception>
    /// <exception cref="FileNotFoundException">Thrown when the ONNX file doesn't exist.</exception>
    public ETSformer(
        NeuralNetworkArchitecture<T> architecture,
        string onnxModelPath,
        ETSformerOptions<T>? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null)
        : base(architecture, lossFunction ?? new MeanSquaredErrorLoss<T>(), 1.0)
    {
        if (string.IsNullOrWhiteSpace(onnxModelPath))
            throw new ArgumentException("ONNX model path cannot be null or empty.", nameof(onnxModelPath));
        if (!File.Exists(onnxModelPath))
            throw new FileNotFoundException($"ONNX model not found: {onnxModelPath}");

        options ??= new ETSformerOptions<T>();
        _options = options;
        Options = _options;

        _useNativeMode = false;
        OnnxSession = new InferenceSession(onnxModelPath);
        OnnxModelPath = onnxModelPath;

        // The rate this model publishes on its own options. Built bare, the optimizer
        // would use its own default instead and LearningRate would be configuration that
        // nothing reads — the defect that diverged MusicFlamingo's training.
        _optimizer = optimizer ?? PaperOptimizerFactory.VerifyHandBuilt(this,
            new AdamOptimizer<T, Tensor<T>, Tensor<T>>(this,
            new AiDotNet.Models.Options.AdamOptimizerOptions<T, Tensor<T>, Tensor<T>>
            { InitialLearningRate = _options.LearningRate }));
        if (optimizer is null) AdoptConfiguredOptimizer(_optimizer);
        else SetBaseTrainOptimizer(optimizer);
        _lossFunction = lossFunction ?? new MeanSquaredErrorLoss<T>();

        _sequenceLength = options.SequenceLength;
        _predictionHorizon = options.PredictionHorizon;
        _numFeatures = ArchitectureAgreement.SequenceFeatureCount(architecture);
        _modelDimension = options.ModelDimension;
        _numEncoderLayers = options.NumEncoderLayers;
        _numDecoderLayers = options.NumDecoderLayers;
        _numHeads = options.NumHeads;
        _dropout = options.Dropout;
        _topK = options.K;
        _useInstanceNormalization = options.UseInstanceNormalization;
    }

    /// <summary>
    /// Creates an ETSformer model in native C# mode for training and inference.
    /// </summary>
    /// <param name="architecture">The neural network architecture configuration.</param>
    /// <param name="options">Configuration options for the model.</param>
    /// <param name="optimizer">Optional optimizer for training. Defaults to Adam.</param>
    /// <param name="lossFunction">Optional loss function. Defaults to MSE.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Use this constructor when you want to train a new ETSformer model
    /// from scratch or fine-tune an existing one. Native mode supports full training
    /// with backpropagation.
    /// </para>
    /// </remarks>
    public ETSformer(
        NeuralNetworkArchitecture<T> architecture,
        ETSformerOptions<T>? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null)
        : base(architecture, lossFunction ?? new MeanSquaredErrorLoss<T>(), 1.0)
    {
        options ??= new ETSformerOptions<T>();
        _options = options;
        Options = _options;

        _useNativeMode = true;
        OnnxSession = null;
        OnnxModelPath = null;

        // The rate this model publishes on its own options. Built bare, the optimizer
        // would use its own default instead and LearningRate would be configuration that
        // nothing reads — the defect that diverged MusicFlamingo's training.
        _optimizer = optimizer ?? PaperOptimizerFactory.VerifyHandBuilt(this,
            new AdamOptimizer<T, Tensor<T>, Tensor<T>>(this,
            new AiDotNet.Models.Options.AdamOptimizerOptions<T, Tensor<T>, Tensor<T>>
            { InitialLearningRate = _options.LearningRate }));
        if (optimizer is null) AdoptConfiguredOptimizer(_optimizer);
        else SetBaseTrainOptimizer(optimizer);
        _lossFunction = lossFunction ?? new MeanSquaredErrorLoss<T>();

        _sequenceLength = options.SequenceLength;
        _predictionHorizon = options.PredictionHorizon;
        _numFeatures = ArchitectureAgreement.SequenceFeatureCount(architecture);
        _modelDimension = options.ModelDimension;
        _numEncoderLayers = options.NumEncoderLayers;
        _numDecoderLayers = options.NumDecoderLayers;
        _numHeads = options.NumHeads;
        _dropout = options.Dropout;
        _topK = options.K;
        _useInstanceNormalization = options.UseInstanceNormalization;

        InitializeLayers();
    }

    #endregion

    #region Initialization

    /// <summary>
    /// Initializes the neural network layers for the ETSformer architecture.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This method builds the actual network structure.
    /// It either uses custom layers provided in the architecture or creates
    /// default ETSformer layers using the LayerHelper.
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
            Layers.AddRange(LayerHelper<T>.CreateDefaultETSformerLayers(
                Architecture,
                sequenceLength: _sequenceLength,
                predictionHorizon: _predictionHorizon,
                numFeatures: _numFeatures,
                modelDimension: _modelDimension,
                feedForwardDim: _modelDimension * 2,
                numEncoderLayers: _numEncoderLayers,
                numDecoderLayers: _numDecoderLayers,
                numHeads: _numHeads,
                dropout: _dropout));

            ExtractLayerReferences();
        }
    }

    /// <summary>
    /// Extracts references to specific layers for direct access during forward/backward passes.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> While all layers are stored in a list, having direct
    /// references to key layers makes it easier to access them during the
    /// forward pass and for debugging purposes.
    /// </para>
    /// </remarks>
    private void ExtractLayerReferences()
    {
        _inputEmbedding = Layers.OfType<DenseLayer<T>>().FirstOrDefault();
        _encoderAttentionLayers = Layers.OfType<MultiHeadAttentionLayer<T>>()
            .Take(_numEncoderLayers).ToList();
        _decoderAttentionLayers = Layers.OfType<MultiHeadAttentionLayer<T>>()
            .Skip(_numEncoderLayers).Take(_numDecoderLayers).ToList();
        _outputProjection = Layers.OfType<DenseLayer<T>>().LastOrDefault();
    }

    /// <summary>
    /// Validates that custom layers meet ETSformer requirements.
    /// </summary>
    /// <param name="layers">The layers to validate.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> When users provide their own layer configuration,
    /// this ensures they've included the essential layers that ETSformer needs
    /// to function correctly.
    /// </para>
    /// </remarks>
    protected override void ValidateCustomLayers(List<ILayer<T>> layers)
    {
        base.ValidateCustomLayers(layers);

        if (!layers.Any(l => l is MultiHeadAttentionLayer<T>))
        {
            throw new ArgumentException("ETSformer requires at least one MultiHeadAttentionLayer.");
        }
    }

    #endregion

    #region NeuralNetworkBase Overrides

    /// <summary>
    /// Gets whether this model supports training (native mode only).
    /// </summary>
    public override bool SupportsTraining => _useNativeMode;

    /// <summary>
    /// Makes predictions for the given input tensor.
    /// </summary>
    /// <param name="input">Input tensor of shape [batch, sequence_length, features].</param>
    /// <returns>Predicted output tensor of shape [batch, prediction_horizon, features].</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the ETSformer model, Predict produces predictions from input data. This is the main inference step of the ETSformer architecture.
    /// </para>
    /// </remarks>
    protected override Tensor<T> PredictCore(Tensor<T> input)
    {
        return Forecast(input, null);
    }

    // UpdateParameters was an empty override, silently dropping every restore. The base
    // distributes the vector over the declared enumeration.
    /// <summary>
    /// Gets metadata describing the model.
    /// </summary>
    /// <returns>ModelMetadata object containing model information.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Metadata provides useful information about the model
    /// configuration, which is helpful for logging, debugging, or documentation.
    /// </para>
    /// </remarks>
    public override ModelMetadata<T> GetModelMetadata()
    {
        return new ModelMetadata<T>
        {
            AdditionalInfo = new Dictionary<string, object>
            {
                { "NetworkType", "ETSformer" },
                { "SequenceLength", _sequenceLength },
                { "PredictionHorizon", _predictionHorizon },
                { "NumFeatures", _numFeatures },
                { "ModelDimension", _modelDimension },
                { "NumEncoderLayers", _numEncoderLayers },
                { "NumDecoderLayers", _numDecoderLayers },
                { "NumHeads", _numHeads },
                { "TopK", _topK },
                { "UseNativeMode", _useNativeMode },
                { "LayerCount", Layers.Count }
            }
        };
    }

    /// <summary>
    /// Serializes model-specific data for saving.
    /// </summary>
    /// <param name="writer">Binary writer for output.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the ETSformer model, SerializeNetworkSpecificData saves or restores model-specific settings. This lets the ETSformer architecture be reused later.
    /// </para>
    /// </remarks>


    /// <summary>
    /// Deserializes model-specific data when loading.
    /// </summary>
    /// <param name="reader">Binary reader for input.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the ETSformer model, DeserializeNetworkSpecificData saves or restores model-specific settings. This lets the ETSformer architecture be reused later.
    /// </para>
    /// </remarks>


    #endregion

    #region IForecastingModel Implementation

    /// <inheritdoc/>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the ETSformer model, Forecast produces predictions from input data. This is the main inference step of the ETSformer architecture.
    /// </para>
    /// </remarks>
    protected override Tensor<T> ForecastCore(Tensor<T> historicalData, double[]? quantiles)
    {
        if (_useInstanceNormalization)
            historicalData = ApplyInstanceNormalization(historicalData);

        var forecast = _useNativeMode ? ForecastNative(historicalData) : ForecastOnnx(historicalData);

        if (_useInstanceNormalization)
            forecast = ReverseInstanceNormalization(forecast);

        return forecast;
    }

    /// <inheritdoc/>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the ETSformer model, AutoregressiveForecast produces predictions from input data. This is the main inference step of the ETSformer architecture.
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
    /// <b>For Beginners:</b> In the ETSformer model, Evaluate performs a supporting step in the workflow. It keeps the ETSformer architecture pipeline consistent.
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
    /// <b>For Beginners:</b> In the ETSformer model, ApplyInstanceNormalization performs a supporting step in the workflow. It keeps the ETSformer architecture pipeline consistent.
    /// </para>
    /// </remarks>
    public override Tensor<T> ApplyInstanceNormalization(Tensor<T> input)
    {
        int batchSize = input.Shape[0];
        int seqLen = input.Shape[1];
        int features = input.Shape[2];

        var epsilon = NumOps.FromDouble(1e-5);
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

    /// <inheritdoc/>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the ETSformer model, GetFinancialMetrics calculates evaluation metrics. This summarizes how the ETSformer architecture is performing.
    /// </para>
    /// </remarks>
    public override Dictionary<string, T> GetFinancialMetrics()
    {
        return new Dictionary<string, T>
        {
            ["SequenceLength"] = NumOps.FromDouble(_sequenceLength),
            ["PredictionHorizon"] = NumOps.FromDouble(_predictionHorizon),
            ["ModelDimension"] = NumOps.FromDouble(_modelDimension),
            ["NumHeads"] = NumOps.FromDouble(_numHeads),
            ["NumEncoderLayers"] = NumOps.FromDouble(_numEncoderLayers),
            ["NumDecoderLayers"] = NumOps.FromDouble(_numDecoderLayers),
            ["TopK"] = NumOps.FromDouble(_topK)
        };
    }

    #endregion

    #region Forward/Backward Pass

    /// <summary>
    /// Performs the forward pass through all layers.
    /// </summary>
    /// <param name="input">Input tensor.</param>
    /// <returns>Output tensor after passing through all layers.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the ETSformer model, Forward runs the forward pass through the layers. This moves data through the ETSformer architecture to compute outputs.
    /// </para>
    /// </remarks>
    private Tensor<T> Forward(Tensor<T> input)
    {
        if (input.Rank == 3 && IsDefaultBlockLayout())
            return ForwardBlocks(input);

        var current = input;
        foreach (var layer in Layers)
        {
            current = layer.Forward(current);
        }
        return ReshapeOutput(current);
    }

    // Layers per attention block of the default topology: attention, norm, dense, dense, dropout, norm.
    private const int LayersPerBlock = 6;

    /// <summary>
    /// Whether <see cref="NeuralNetworkBase{T}.Layers"/> is the default topology of
    /// <c>LayerHelper.CreateDefaultETSformerLayers</c>:
    /// an embedding, the attention blocks and the output projection.
    /// </summary>
    private bool IsDefaultBlockLayout()
    {
        int blocks = _numEncoderLayers + _numDecoderLayers;
        if (Layers.Count != 2 + blocks * LayersPerBlock) return false;
        for (int b = 0; b < blocks; b++)
        {
            int start = 1 + b * LayersPerBlock;
            if (Layers[start] is not MultiHeadAttentionLayer<T>
                || Layers[start + 1] is not LayerNormalizationLayer<T>
                || Layers[start + 5] is not LayerNormalizationLayer<T>)
                return false;
        }

        return true;
    }

    /// <summary>
    /// The default topology's forward: every attention and feed-forward sub-block is residual and post-normalized,
    /// <c>x = LN(x + Attention(x))</c>, <c>x = LN(x + Dropout(FFN(x)))</c>, as in the ETSformer encoder and decoder
    /// (Woo et al. 2022), and the forecast is read from the representation of the latest step, where ETSformer's
    /// level, growth and seasonal components are extrapolated from.
    /// </summary>
    /// <remarks>
    /// Run as one plain chain, the stack had no identity path: after the second attention layer every step held
    /// the same vector, and the head read step 0, so the forecast ignored the order of the window (#3099).
    /// </remarks>
    private Tensor<T> ForwardBlocks(Tensor<T> input)
    {
        var current = Layers[0].Forward(input);
        int blocks = _numEncoderLayers + _numDecoderLayers;
        for (int b = 0; b < blocks; b++)
        {
            int start = 1 + b * LayersPerBlock;
            current = Layers[start + 1].Forward(Engine.TensorAdd(current, Layers[start].Forward(current)));
            var feedForward = Layers[start + 4].Forward(Layers[start + 3].Forward(Layers[start + 2].Forward(current)));
            current = Layers[start + 5].Forward(Engine.TensorAdd(current, feedForward));
        }

        var latest = Engine.TensorSliceAxis(current, 1, current.Shape[1] - 1);   // [batch, modelDim]
        return ReshapeOutput(Layers[Layers.Count - 1].Forward(latest));
    }

    /// <summary>
    /// Runs inference using the native C# implementation.
    /// </summary>
    /// <param name="input">Input tensor.</param>
    /// <returns>Forecasted values.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the ETSformer model, ForecastNative produces predictions from input data. This is the main inference step of the ETSformer architecture.
    /// </para>
    /// </remarks>
    private Tensor<T> ForecastNative(Tensor<T> input)
    {
        return Forward(input);
    }

    /// <summary>
    /// Runs inference using the ONNX Runtime.
    /// </summary>
    /// <param name="input">Input tensor.</param>
    /// <returns>Forecasted values.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the ETSformer model, ForecastOnnx produces predictions from input data. This is the main inference step of the ETSformer architecture.
    /// </para>
    /// </remarks>
    protected override Tensor<T> ForecastOnnx(Tensor<T> input)
    {
        if (OnnxSession is null)
            throw new InvalidOperationException("ONNX session not initialized.");

        var inputData = ConvertToFloatArray(input);
        var inputTensor = new OnnxTensors.DenseTensor<float>(inputData, input._shape);

        var inputs = new List<NamedOnnxValue>
        {
            NamedOnnxValue.CreateFromTensor("input", inputTensor)
        };

        using var results = OnnxSession.Run(inputs);
        var outputTensor = results.First().AsTensor<float>();

        return ConvertFromOnnxTensor(outputTensor);
    }

    #endregion

    #region Helper Methods

    /// <summary>
    /// Reverses instance normalization on the output.
    /// </summary>
    /// <param name="output">Normalized output tensor.</param>
    /// <returns>Denormalized tensor.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the ETSformer model, ReverseInstanceNormalization performs a supporting step in the workflow. It keeps the ETSformer architecture pipeline consistent.
    /// </para>
    /// </remarks>
    private Tensor<T> ReverseInstanceNormalization(Tensor<T> output)
    {
        if (_instanceMean is null || _instanceStd is null)
            return output;

        // Tape-connected denormalization: output * std + mean, stats [B,1,F]
        // broadcast across the time axis. Training routes through Forecast, which
        // calls this; the manual per-element copy detached the graph before the
        // loss and zeroed all gradients. Stats are constants (paper-faithful).
        var scaled = Engine.TensorMultiply(output, _instanceStd);
        return Engine.TensorAdd(scaled, _instanceMean);
    }

    /// <summary>
    /// Reshapes the output to the expected dimensions.
    /// </summary>
    /// <param name="output">Output tensor to reshape.</param>
    /// <returns>Reshaped tensor.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the ETSformer model, ReshapeOutput performs a supporting step in the workflow. It keeps the ETSformer architecture pipeline consistent.
    /// </para>
    /// </remarks>
    private Tensor<T> ReshapeOutput(Tensor<T> output)
    {
        int batchSize = output.Shape[0];
        int horizon = _predictionHorizon;
        int features = _numFeatures;

        if (output.Shape.Length == 3 && output.Shape[1] == horizon && output.Shape[2] == features)
            return output;

        // Tape-connected reshape into the forecast grid [batch, horizon, features].
        // Flatten per batch, keep (or zero-pad to) the leading horizon*features,
        // then reshape. The previous manual per-element copy built a detached
        // tensor right before the loss, zeroing all gradients, and indexed
        // output[b, h, f] out of bounds when the layer output didn't already
        // match the forecast grid.
        int perBatch = output.Length / batchSize;
        int need = horizon * features;
        var flat = Engine.Reshape(output, new[] { batchSize, perBatch });
        if (perBatch > need)
        {
            flat = Engine.TensorNarrow(flat, 1, 0, need);
        }
        else if (perBatch < need)
        {
            var pad = new Tensor<T>(new[] { batchSize, need - perBatch });
            flat = Engine.Concat(new[] { flat, pad }, 1);
        }

        return Engine.Reshape(flat, new[] { batchSize, horizon, features });
    }

    /// <summary>
    /// Shifts input tensor and appends predictions for autoregressive forecasting.
    /// </summary>
    /// <param name="input">Current input tensor.</param>
    /// <param name="prediction">Prediction tensor to append.</param>
    /// <param name="stepsUsed">Number of prediction steps to use.</param>
    /// <returns>New input tensor with shifted data.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the ETSformer model, ShiftInputWithPredictions produces predictions from input data. This is the main inference step of the ETSformer architecture.
    /// </para>
    /// </remarks>
    protected override Tensor<T> ShiftInputWithPredictions(Tensor<T> input, Tensor<T> prediction, int stepsUsed)
    {
        int batchSize = input.Shape[0];
        int seqLen = input.Shape[1];
        int features = input.Shape[2];

        var newInput = new Tensor<T>(input._shape);

        int keepLen = seqLen - stepsUsed;
        if (input.Rank == 3 && stepsUsed >= 0 && keepLen >= 0 && batchSize > 0 && features > 0
            && prediction.Rank == 3 && prediction.Shape[0] >= batchSize && prediction.Shape[1] >= stepsUsed
            && prediction.Shape[2] >= features)
        {
            // Window = the last keepLen input steps followed by the first stepsUsed predictions (detached).
            using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
            var parts = new List<Tensor<T>>(2);
            if (keepLen > 0)
                parts.Add(Engine.TensorSlice(input, new[] { 0, stepsUsed, 0 }, new[] { batchSize, keepLen, features }));
            if (stepsUsed > 0)
                parts.Add(Engine.TensorSlice(prediction, new[] { 0, 0, 0 }, new[] { batchSize, stepsUsed, features }));
            if (parts.Count == 0)
                return newInput;
            return parts.Count == 1 ? parts[0].Contiguous() : Engine.TensorConcatenate(parts.ToArray(), 1);
        }

        for (int b = 0; b < batchSize; b++)
        {
            // Shift old data
            for (int t = 0; t < seqLen - stepsUsed; t++)
            {
                for (int f = 0; f < features; f++)
                {
                    newInput[b, t, f] = input[b, t + stepsUsed, f];
                }
            }

            // Append predictions
            for (int t = 0; t < stepsUsed; t++)
            {
                for (int f = 0; f < features; f++)
                {
                    newInput[b, seqLen - stepsUsed + t, f] = prediction[b, t, f];
                }
            }
        }

        return newInput;
    }

    /// <summary>
    /// Concatenates prediction tensors and trims to requested steps.
    /// </summary>
    /// <param name="predictions">List of prediction tensors.</param>
    /// <param name="steps">Total steps requested.</param>
    /// <returns>Concatenated prediction tensor.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the ETSformer model, ConcatenatePredictions produces predictions from input data. This is the main inference step of the ETSformer architecture.
    /// </para>
    /// </remarks>
    protected override Tensor<T> ConcatenatePredictions(List<Tensor<T>> predictions, int steps)
    {
        if (predictions.Count == 0)
            return new Tensor<T>(new[] { 1, steps, _numFeatures });

        int batchSize = predictions[0].Shape[0];
        if (batchSize > 0 && _numFeatures > 0 && steps > 0
            && predictions.TrueForAll(p => p.Rank == 3 && p.Shape[0] >= batchSize && p.Shape[2] >= _numFeatures))
        {
            // The leading steps of each prediction in order, zero-padded to the requested length (detached).
            using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
            var parts = new List<Tensor<T>>();
            int filled = 0;
            foreach (var pred in predictions)
            {
                int take = Math.Min(pred.Shape[1], steps - filled);
                if (take <= 0)
                    continue;
                parts.Add(Engine.TensorSlice(pred, new[] { 0, 0, 0 }, new[] { batchSize, take, _numFeatures }));
                filled += take;
            }
            if (filled < steps)
                parts.Add(new Tensor<T>(new[] { batchSize, steps - filled, _numFeatures }));
            return parts.Count == 1 ? parts[0].Contiguous() : Engine.TensorConcatenate(parts.ToArray(), 1);
        }

        var result = new Tensor<T>(new[] { batchSize, steps, _numFeatures });

        int currentStep = 0;
        foreach (var pred in predictions)
        {
            int predSteps = Math.Min(pred.Shape[1], steps - currentStep);
            for (int b = 0; b < batchSize; b++)
            {
                for (int t = 0; t < predSteps; t++)
                {
                    for (int f = 0; f < _numFeatures; f++)
                    {
                        result[b, currentStep + t, f] = pred[b, t, f];
                    }
                }
            }
            currentStep += predSteps;
            if (currentStep >= steps)
                break;
        }

        return result;
    }

    /// <summary>
    /// Converts our tensor to a float array for ONNX.
    /// </summary>
    /// <param name="tensor">Input tensor.</param>
    /// <returns>Float array.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the ETSformer model, ConvertToFloatArray performs a supporting step in the workflow. It keeps the ETSformer architecture pipeline consistent.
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
    /// <b>For Beginners:</b> In the ETSformer model, ConvertFromOnnxTensor performs a supporting step in the workflow. It keeps the ETSformer architecture pipeline consistent.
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
    /// <b>For Beginners:</b> In the ETSformer model, Dispose performs a supporting step in the workflow. It keeps the ETSformer architecture pipeline consistent.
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

