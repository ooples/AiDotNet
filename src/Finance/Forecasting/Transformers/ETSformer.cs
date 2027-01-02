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
    /// The default layers in the order the forward pass reads them; empty when the architecture brought its own.
    /// </summary>
    private readonly List<ILayer<T>> _smoothingLayers = [];

    // The authors train the smoothing and damping weights at 100 times the model's learning rate. Adam's step doesn't
    // depend on a weight's scale, so the same comes from storing them 100 times smaller.
    private const double SmoothingScale = 100;

    // Growth of every encoder layer, per head: the state before the window, the growth before it, and the smoothing.
    [AiDotNet.Attributes.TrainableParameter]
    private Tensor<T>? _growthStart;

    [AiDotNet.Attributes.TrainableParameter]
    private Tensor<T>? _growthPrior;

    [AiDotNet.Attributes.TrainableParameter]
    private Tensor<T>? _growthSmoothing;

    // Level of every encoder layer, per feature: the level before the window and the smoothing.
    [AiDotNet.Attributes.TrainableParameter]
    private Tensor<T>? _levelPrior;

    [AiDotNet.Attributes.TrainableParameter]
    private Tensor<T>? _levelSmoothing;

    // How fast the growth fades over the horizon, per decoder layer and head.
    [AiDotNet.Attributes.TrainableParameter]
    private Tensor<T>? _damping;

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
            if (_modelDimension % _numHeads != 0)
                throw new ArgumentException("ModelDimension must be divisible by NumHeads.");
            Layers.AddRange(LayerHelper<T>.CreateETSformerSmoothingLayers(_options, _numFeatures));
            ExtractLayerReferences();
            InitializeSmoothing();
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
        _smoothingLayers.Clear();
        _smoothingLayers.AddRange(Layers);
        _outputProjection = Layers.OfType<DenseLayer<T>>().LastOrDefault();
    }

    // The start values of Woo et al.'s code: standard normal states and damping, and the options' smoothing.
    private void InitializeSmoothing()
    {
        int? seed = _options.Seed.HasValue
            ? unchecked(_options.Seed.Value * 31 + 7919)
            : LayerInitializationSeedScope.NextSeedOrNull() ?? UsedSeed;
        var random = seed.HasValue ? RandomHelper.CreateSeededRandom(seed.Value) : RandomHelper.CreateSecureRandom();
        Tensor<T> Normal(double scale, params int[] shape)
        {
            var values = new Tensor<T>(shape);
            SeededNoiseTensors.WriteStandardNormal(values.AsWritableSpan(), random, scale);
            return values;
        }

        // A smoothing of a keeps 1 - a of the past.
        Tensor<T> Smoothing(double newest, params int[] shape)
        {
            double kept = 1 - Math.Min(Math.Max(newest, 1e-4), 1 - 1e-4);
            return Engine.TensorFullLike(new Tensor<T>(shape), NumOps.FromDouble(Math.Log(kept / (1 - kept)) / SmoothingScale));
        }

        int width = _modelDimension / _numHeads;
        _growthStart = Normal(1, _numEncoderLayers, _numHeads, width);
        _growthPrior = Normal(1, _numEncoderLayers, _numHeads, width);
        _growthSmoothing = Smoothing(_options.TrendSmoothing, _numEncoderLayers, _numHeads);
        _levelPrior = Normal(1, _numEncoderLayers, _numFeatures, 1);
        _levelSmoothing = Smoothing(_options.LevelSmoothing, _numEncoderLayers, _numFeatures);
        _damping = Normal(1 / SmoothingScale, _numDecoderLayers, _numHeads);
    }

    /// <inheritdoc/>
    private protected override void ValidateCheckpointBeforeRestore(Stream source)
    {
        base.ValidateCheckpointBeforeRestore(source);
        var (architectureLayers, layers) = ReadSavedLayers(source);
        if (architectureLayers <= 0 && layers.Count > 0 && layers[0].TypeName == typeof(DenseLayer<>).Name)
            throw new InvalidDataException(
                "This ETSformer was saved by an earlier version of AiDotNet, which ran a plain transformer without exponential "
                + "smoothing, level, growth or season. Its weights can't be used; train the model again.");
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
    /// The default layers have their sizes from the start and do not form a chain, so there is nothing to resolve from the
    /// architecture's input.
    /// </summary>
    protected override int[]? TryGetArchitectureInputShape()
        => _smoothingLayers.Count > 0 ? null : base.TryGetArchitectureInputShape();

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
        if (_smoothingLayers.Count > 0)
            return ForwardSmoothing(input);

        if (input.Rank == 3 && IsDefaultBlockLayout())
            return ForwardBlocks(input);

        var current = input;
        foreach (var layer in Layers)
        {
            current = layer.Forward(current);
        }
        return ReshapeOutput(current);
    }

    /// <summary>
    /// The forecast of Woo et al. 2022: the last level, plus the damped growth and the season of every layer.
    /// </summary>
    /// <remarks>
    /// Every encoder layer takes the strongest frequencies out of the residual as season and the exponentially smoothed
    /// differences as growth, and smooths the level. The random scaling, shifting and jitter the authors add to their
    /// training windows is left to the caller.
    /// </remarks>
    private Tensor<T> ForwardSmoothing(Tensor<T> input)
    {
        if (_growthStart is not { } growthStart || _growthPrior is not { } growthPrior || _growthSmoothing is not { } growthSmoothing
            || _levelPrior is not { } levelPrior || _levelSmoothing is not { } levelSmoothing || _damping is not { } damping)
            throw new InvalidOperationException("The smoothing weights are missing.");

        int next = 0;
        Tensor<T> Run(Tensor<T> x) => _smoothingLayers[next++].Forward(x);

        int features = _numFeatures, width = _modelDimension / _numHeads;
        int rows = input.Rank == 3 ? input.Shape[0] : 1, steps = input.Length / (rows * features);
        var level = Engine.Reshape(input, new[] { rows, steps, features });
        var perHead = new[] { rows, steps, _numHeads, width };
        var perFeature = new[] { rows, steps, features, 1 };

        // The convolution reads two steps back; what it writes after the last step is cut off.
        var embedded = Engine.TensorNarrow(Run(Engine.TensorPermute(level, new[] { 0, 2, 1 })), 2, 0, steps);
        var residual = Run(Engine.TensorPermute(embedded, new[] { 0, 2, 1 }));
        var growths = new List<Tensor<T>>();
        var seasons = new List<Tensor<T>>();
        for (int i = 0; i < _numEncoderLayers; i++)
        {
            var season = Run(Season(residual));
            var seasonSeen = Engine.TensorNarrow(season, 1, 0, steps);
            residual = Engine.TensorSubtract(residual, seasonSeen);

            // The growth is the smoothed difference between neighbouring steps; the first one is the growth before the window.
            var values = Engine.Reshape(Run(residual), perHead);
            var before = Engine.TensorBroadcastTo(
                Engine.Reshape(OfLayer(growthStart, i), new[] { 1, 1, _numHeads, width }), new[] { rows, 1, _numHeads, width });
            if (steps > 1) before = Engine.TensorConcatenate(new[] { before, Engine.TensorNarrow(values, 1, 0, steps - 1) }, 1);
            var prior = OfLayer(growthPrior, i);
            var smoothed = Smooth(Run(Engine.TensorSubtract(values, before)), OfLayer(growthSmoothing, i), prior, null);
            var first = Engine.TensorBroadcastTo(
                Engine.Reshape(prior, new[] { 1, 1, _numHeads, width }), new[] { rows, 1, _numHeads, width });
            smoothed = Engine.TensorConcatenate(new[] { first, smoothed }, 1);
            var growth = Run(Run(Engine.Reshape(smoothed, new[] { rows, steps + 1, _modelDimension })));

            // The level follows the series without its season and drifts by the growth up to the step before.
            var drift = Run(Engine.Reshape(Run(Engine.TensorNarrow(growth, 1, 0, steps)), perFeature));
            var seasonal = Run(seasonSeen);
            level = Engine.Reshape(
                Smooth(Run(Engine.Reshape(Engine.TensorSubtract(level, seasonal), perFeature)),
                    OfLayer(levelSmoothing, i), OfLayer(levelPrior, i), drift),
                new[] { rows, steps, features });

            growths.Add(Engine.TensorNarrow(growth, 1, steps, 1));
            seasons.Add(Engine.TensorNarrow(season, 1, steps, _predictionHorizon));

            // The last residual has no reader, so the last layer has no feed-forward part.
            if (i == _numEncoderLayers - 1) break;
            residual = Run(Engine.TensorSubtract(residual, Engine.TensorNarrow(growth, 1, 1, steps)));
            var fed = Run(Run(Run(Run(residual))));
            residual = Run(Engine.TensorAdd(residual, fed));
        }

        Tensor<T>? growthAhead = null, seasonAhead = null;
        var ahead = Constant(new[] { _predictionHorizon, 1 }, h => h + 1);
        for (int i = 0; i < _numDecoderLayers; i++)
        {
            // A decoder layer continues the encoder layer of the same number, or the last one.
            int source = Math.Min(i, _numEncoderLayers - 1);
            var weight = Engine.Reshape(OfLayer(damping, i), new[] { 1, _numHeads });
            var fading = Engine.TensorCumSum(Engine.TensorExp(Engine.TensorMultiply(ahead, LogKept(weight))), 0);
            var last = Engine.TensorBroadcastTo(
                Engine.Reshape(growths[source], new[] { rows, 1, _numHeads, width }), new[] { rows, _predictionHorizon, _numHeads, width });
            var damped = Engine.TensorMultiply(Run(last), Engine.Reshape(fading, new[] { 1, _predictionHorizon, _numHeads, 1 }));
            var growth = Run(Engine.Reshape(damped, new[] { rows, _predictionHorizon, _modelDimension }));
            growthAhead = growthAhead is null ? growth : Engine.TensorAdd(growthAhead, growth);
            seasonAhead = seasonAhead is null ? seasons[source] : Engine.TensorAdd(seasonAhead, seasons[source]);
        }

        if (growthAhead is null || seasonAhead is null)
            throw new InvalidOperationException("ETSformer needs at least one decoder layer.");
        var project = _smoothingLayers[next];
        var change = Engine.TensorAdd(project.Forward(growthAhead), project.Forward(seasonAhead));
        return Engine.TensorAdd(Engine.TensorNarrow(level, 1, steps - 1, 1), change);
    }

    // The part of a weight that belongs to one layer.
    private Tensor<T> OfLayer(Tensor<T> weights, int layer)
        => Engine.Reshape(Engine.TensorNarrow(weights, 0, layer, 1), weights.Shape.ToArray().Skip(1).ToArray());

    // The logarithm of the share of the past a stored weight keeps, log(sigmoid(weight)).
    private Tensor<T> LogKept(Tensor<T> weight)
        => Engine.TensorNegate(Engine.Softplus(Engine.TensorMultiplyScalar(weight, NumOps.FromDouble(-SmoothingScale))));

    private static Tensor<T> Constant(int[] shape, Func<int, double> value)
        => new Tensor<double>(shape, new Vector<double>(
            Enumerable.Range(0, shape.Aggregate(1, (a, b) => a * b)).Select(value).ToArray())).Cast<T>();

    /// <summary>
    /// Exponential smoothing attention over [rows, steps, heads, width]: s(t) = (1 - w) x(t) + w (s(t - 1) + drift(t)), with
    /// one w per head and s before the window learned.
    /// </summary>
    private Tensor<T> Smooth(Tensor<T> values, Tensor<T> weight, Tensor<T> prior, Tensor<T>? drift)
    {
        int rows = values.Shape[0], steps = values.Shape[1], heads = values.Shape[2], width = values.Shape[3];
        var toHeads = new[] { 2, 1, 0, 3 };
        var flat = new[] { heads, steps, rows * width };
        var perHead = Engine.Reshape(weight, new[] { heads, 1, 1 });
        var logKept = LogKept(perHead);

        // w to the power of the distance for every earlier step, 0 for later ones.
        var distance = Constant(new[] { 1, steps, steps }, i => Math.Max(0, i / steps - i % steps));
        var past = Constant(new[] { 1, steps, steps }, i => i % steps <= i / steps ? 1 : 0);
        var decay = Engine.TensorMultiply(Engine.TensorExp(Engine.TensorMultiply(distance, logKept)), past);
        Tensor<T> Sum(Tensor<T> x) => Engine.TensorBatchMatMul(decay, Engine.Reshape(Engine.TensorPermute(x, toHeads), flat));

        var output = Engine.TensorMultiply(Sum(values), Engine.TensorExp(LogKept(Engine.TensorNegate(perHead))));
        if (drift is not null)
            output = Engine.TensorAdd(output, Engine.TensorMultiply(Sum(drift), Engine.TensorExp(logKept)));

        var sinceStart = Constant(new[] { 1, steps, 1 }, t => t + 1);
        var start = Engine.TensorMultiply(
            Engine.TensorExp(Engine.TensorMultiply(sinceStart, logKept)), Engine.Reshape(prior, new[] { heads, 1, width }));
        output = Engine.TensorAdd(
            Engine.Reshape(output, new[] { heads, steps, rows, width }), Engine.Reshape(start, new[] { heads, steps, 1, width }));
        return Engine.TensorPermute(output, toHeads);
    }

    /// <summary>
    /// Frequency attention: the K strongest frequencies of every series of [rows, steps, width], continued over the horizon.
    /// </summary>
    private Tensor<T> Season(Tensor<T> x)
    {
        // Neither the mean nor, for an even length, the highest frequency takes part.
        int rows = x.Shape[0], steps = x.Shape[1], width = x.Shape[2], all = steps + _predictionHorizon;
        int frequencies = (steps - 1) / 2;
        if (frequencies == 0) return new Tensor<T>(new[] { rows, all, width });

        double Angle(int frequency, int step) => 2 * Math.PI * ((long)(frequency + 1) * step % steps) / steps;
        var series = Engine.Reshape(Engine.TensorPermute(x, new[] { 1, 0, 2 }), new[] { steps, rows * width });
        var cosine = Engine.TensorMatMul(Constant(new[] { frequencies, steps }, i => Math.Cos(Angle(i / steps, i % steps))), series);
        var sine = Engine.TensorMatMul(Constant(new[] { frequencies, steps }, i => Math.Sin(Angle(i / steps, i % steps))), series);

        // Takes the strongest one out K times and marks it with -1. Exactly one frequency per series each time: of
        // frequencies equally strong (an impulse has all of them), the lowest, the first along axis 0, is taken.
        var strength = Engine.StopGradient(Engine.TensorAdd(Engine.TensorMultiply(cosine, cosine), Engine.TensorMultiply(sine, sine)));
        for (int k = 0; k < Math.Min(_topK, frequencies); k++)
        {
            var strongest = Engine.TensorBroadcastTo(Engine.ReduceMax(strength, new[] { 0 }, keepDims: true, out _), strength._shape);
            var ties = Engine.TensorEquals(strength, strongest);
            var seen = Engine.TensorCumSum(ties, 0);
            var hit = Engine.TensorMultiply(ties, Engine.TensorEquals(seen, Engine.TensorOnesLike(seen)));
            strength = Engine.TensorSubtract(Engine.TensorSubtract(strength, Engine.TensorMultiply(strength, hit)), hit);
        }

        var chosen = Engine.StopGradient(Engine.TensorGreaterThan(Engine.TensorNegate(strength), NumOps.Zero));
        var season = Engine.TensorAdd(
            Engine.TensorMatMul(Constant(new[] { all, frequencies }, i => Math.Cos(Angle(i % frequencies, i / frequencies))),
                Engine.TensorMultiply(cosine, chosen)),
            Engine.TensorMatMul(Constant(new[] { all, frequencies }, i => Math.Sin(Angle(i % frequencies, i / frequencies))),
                Engine.TensorMultiply(sine, chosen)));
        season = Engine.TensorMultiplyScalar(season, NumOps.FromDouble(2.0 / steps));
        return Engine.TensorPermute(Engine.Reshape(season, new[] { all, rows, width }), new[] { 1, 0, 2 });
    }

    // The smoothing forward and the residual block forward are not a chain of Layers, so activations are recorded from a
    // real forecast; only an architecture's own other layers run one after another.
    private protected override bool ForwardIsLayerChain => _smoothingLayers.Count == 0 && !IsDefaultBlockLayout();

    // Layers per attention block of LayerHelper's public ETSformer layers, which an architecture can still bring: attention, norm, dense, dense, dropout, norm.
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
        if (batchSize <= 0 || seqLen <= 0 || features <= 0)
            return newInput;

        using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        if (input.Rank == 3 && stepsUsed >= 0 && keepLen >= 0
            && prediction.Rank == 3 && prediction.Shape[0] >= batchSize && prediction.Shape[1] >= stepsUsed
            && prediction.Shape[2] >= features)
        {
            // Window = the last keepLen input steps followed by the first stepsUsed predictions (detached).
            var parts = new List<Tensor<T>>(2);
            if (keepLen > 0)
                parts.Add(Engine.TensorSlice(input, new[] { 0, stepsUsed, 0 }, new[] { batchSize, keepLen, features }));
            if (stepsUsed > 0)
                parts.Add(Engine.TensorSlice(prediction, new[] { 0, 0, 0 }, new[] { batchSize, stepsUsed, features }));
            if (parts.Count == 0)
                return newInput;
            return parts.Count == 1 ? parts[0].Contiguous() : Engine.TensorConcatenate(parts.ToArray(), 1);
        }

        // General fallback using per-timestep span copies (never striding across timestep boundaries).
        var srcIn = input.Contiguous().Data.Span;
        var srcPred = prediction.Contiguous().Data.Span;
        var dst = newInput.AsWritableSpan();
        int inBatchStride = seqLen * features;
        int predBatchDim = prediction.Rank >= 1 ? prediction.Shape[0] : 0;
        int predStepsDim = prediction.Rank >= 2 ? prediction.Shape[1] : 0;
        int predFeatDim = prediction.Rank >= 3 ? prediction.Shape[2] : 0;
        int predBatchStride = predStepsDim * predFeatDim;
        int copyFeats = Math.Min(features, predFeatDim);
        int validBatches = Math.Min(batchSize, predBatchDim);

        for (int b = 0; b < batchSize; b++)
        {
            if (keepLen > 0 && stepsUsed >= 0)
            {
                for (int t = 0; t < keepLen; t++)
                {
                    srcIn.Slice(b * inBatchStride + (t + stepsUsed) * features, features)
                        .CopyTo(dst.Slice(b * inBatchStride + t * features, features));
                }
            }

            if (b < validBatches && copyFeats > 0 && stepsUsed > 0)
            {
                int copySteps = Math.Min(stepsUsed, predStepsDim);
                int startSrcStep = Math.Max(0, -keepLen);
                for (int t = startSrcStep; t < copySteps; t++)
                {
                    int dstStep = keepLen + t;
                    if (dstStep >= 0 && dstStep < seqLen)
                    {
                        srcPred.Slice(b * predBatchStride + t * predFeatDim, copyFeats)
                            .CopyTo(dst.Slice(b * inBatchStride + dstStep * features, copyFeats));
                    }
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
        using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        if (batchSize > 0 && _numFeatures > 0 && steps > 0
            && predictions.TrueForAll(p => p.Rank == 3 && p.Shape[0] >= batchSize && p.Shape[2] >= _numFeatures))
        {
            // The leading steps of each prediction in order, zero-padded to the requested length (detached).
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
        if (batchSize <= 0 || steps <= 0 || _numFeatures <= 0)
            return result;

        var dstSpan = result.AsWritableSpan();
        int dstBatchStride = steps * _numFeatures;
        int currentStep = 0;
        foreach (var pred in predictions)
        {
            int predStepsDim = pred.Rank >= 2 ? pred.Shape[1] : 0;
            int predSteps = Math.Min(predStepsDim, steps - currentStep);
            if (predSteps <= 0)
                continue;
            int predBatchDim = pred.Rank >= 1 ? pred.Shape[0] : 0;
            int predFeatDim = pred.Rank >= 3 ? pred.Shape[2] : 0;
            int copyBatches = Math.Min(batchSize, predBatchDim);
            int copyFeats = Math.Min(_numFeatures, predFeatDim);
            if (copyBatches > 0 && copyFeats > 0)
            {
                var srcSpan = pred.Contiguous().Data.Span;
                int predBatchStride = predStepsDim * predFeatDim;

                for (int b = 0; b < copyBatches; b++)
                {
                    for (int t = 0; t < predSteps; t++)
                    {
                        srcSpan.Slice(b * predBatchStride + t * predFeatDim, copyFeats)
                            .CopyTo(dstSpan.Slice(b * dstBatchStride + (currentStep + t) * _numFeatures, copyFeats));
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

