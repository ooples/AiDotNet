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
namespace AiDotNet.Finance.Forecasting.Neural;

/// <summary>
/// DeepFactor (Deep Factor Model) for multivariate time series forecasting.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (typically float or double).</typeparam>
/// <remarks>
/// <para>
/// DeepFactor combines classical factor models with deep learning. It decomposes time series
/// into global factors (shared patterns) and local components (series-specific behavior),
/// learning both through neural networks for improved forecasting accuracy.
/// </para>
/// <para>
/// <b>For Beginners:</b> DeepFactor is designed for forecasting many related time series:
///
/// <b>The Factor Model Idea:</b>
/// Many time series are driven by common underlying patterns:
/// - Stock prices: Market factors, sector factors, economic factors
/// - Retail sales: Holiday effects, weather, economic conditions
/// - Energy demand: Temperature, time of day, day of week
///
/// <b>The Decomposition:</b>
/// y_t = (factor_loadings * global_factors_t) + local_t + noise
///
/// - Global factors: Shared patterns learned from all series
/// - Factor loadings: How much each series is affected by each factor
/// - Local component: Series-specific patterns not captured by factors
///
/// <b>Why Deep Learning?</b>
/// Traditional factor models use linear relationships.
/// DeepFactor uses neural networks to:
/// - Learn non-linear factor dynamics (factors can evolve in complex ways)
/// - Automatically discover the right number and type of factors
/// - Capture complex interactions between factors
///
/// <b>Architecture:</b>
/// 1. <b>Factor Model</b>: RNN that generates global factor values over time
/// 2. <b>Loading Layer</b>: Maps factors to series-specific contributions
/// 3. <b>Local Model</b>: Smaller network for the series-specific noise scale (the zero-mean random effect)
/// 4. <b>Likelihood</b>: z ~ N(factor forecast, sigma^2); the point forecast is the factor forecast (Wang et al. 2019)
///
/// <b>Benefits:</b>
/// - Efficient: Shares computation across many series via factors
/// - Interpretable: Factors can be analyzed to understand shared patterns
/// - Robust: Less overfitting when series share common dynamics
/// </para>
/// <para>
/// <b>Reference:</b> Wang et al., "Deep Factors for Forecasting", 2019.
/// https://arxiv.org/abs/1905.12417
/// </para>
/// </remarks>
/// <example>
/// <code>
/// var architecture = new NeuralNetworkArchitecture&lt;double&gt;(
///     inputType: InputType.OneDimensional,
///     taskType: NeuralNetworkTaskType.Regression,
///     inputHeight: 60, inputWidth: 1, inputDepth: 1, outputSize: 24);
/// var model = new DeepFactor&lt;double&gt;(architecture);
/// var onnxModel = new DeepFactor&lt;double&gt;(architecture, "deepfactor.onnx");
/// </code>
/// </example>
[ModelDomain(ModelDomain.Finance)]
[ModelDomain(ModelDomain.TimeSeries)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelCategory(ModelCategory.RecurrentNetwork)]
[ModelTask(ModelTask.Forecasting)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("Deep Factors for Forecasting", "https://arxiv.org/abs/1905.12417", Year = 2019, Authors = "Yuyang Wang, Alex Smola, Danielle C. Maddix, Jan Gasthaus, Dean Foster, Tim Januschowski")]
[PaperOptimizer(OptimizerKind.Unspecified, LearningRate = 5e-3,
                EarlyStoppingPatience = 200,
                Source = "Wang et al. 2019, Sec. 5: a two-layer LSTM with 40 units each, a learning "
                        + "rate of 5e-3, 2000 epochs and an early stopping criterion of 200 epochs. The "
                        + "optimizer is left unspecified because the paper names none.")]
public partial class DeepFactor<T> : ForecastingModelBase<T>, ITrainingObjectiveProvider<T>
{
    #region Execution Mode

    /// <summary>
    /// Indicates whether this network uses native layers (true) or ONNX model (false).
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Native mode allows training from scratch, while ONNX mode
    /// runs a pretrained model for inference only.
    /// </para>
    /// </remarks>
    private readonly bool _useNativeMode;

    #endregion

    
    #region Native Mode Fields

    /// <summary>
    /// Input projection layer for the factor model.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Transforms raw input to the factor model's hidden dimension.
    /// </para>
    /// </remarks>
    private ILayer<T>? _factorInputProjection;

    /// <summary>
    /// RNN layers for the global factor model.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> These layers learn the dynamics of global factors
    /// that affect all time series in the dataset.
    /// </para>
    /// </remarks>
    private readonly List<ILayer<T>> _factorRnnLayers = [];

    /// <summary>
    /// Layer that generates factor values for the forecast horizon.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Outputs factor values for each time step in the forecast.
    /// Shape: [numFactors * forecastHorizon].
    /// </para>
    /// </remarks>
    private ILayer<T>? _factorGenerationLayer;

    /// <summary>
    /// Factor loading layer that maps factors to predictions.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Learns how strongly each factor affects this particular series.
    /// This is what makes the model "multivariate" - different series have different loadings.
    /// </para>
    /// </remarks>
    private ILayer<T>? _factorLoadingLayer;

    /// <summary>
    /// Input projection for the local model.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Transforms input for the series-specific local model.
    /// </para>
    /// </remarks>
    private ILayer<T>? _localInputProjection;

    /// <summary>
    /// Layers for the local (series-specific) model.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Captures patterns unique to this series that aren't
    /// explained by the global factors.
    /// </para>
    /// </remarks>
    private readonly List<ILayer<T>> _localLayers = [];

    /// <summary>
    /// Local prediction layer.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Outputs the raw noise scale of each forecast step. The local model is the
    /// zero-mean random effect of Deep Factors (Wang et al. 2019, DF-RNN): it sets how uncertain the forecast is,
    /// sigma = softplus(raw), and never moves the point forecast.
    /// </para>
    /// </remarks>
    private ILayer<T>? _localPredictionLayer;

    /// <summary>The smallest noise scale, added after the softplus so the likelihood stays finite.</summary>
    private const double MinimumNoiseScale = 1e-6;

    #endregion

    #region Shared Fields

    private readonly IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> _optimizer;
    private readonly ILossFunction<T> _lossFunction;
    private readonly DeepFactorOptions<T> _options;

    private int _lookbackWindow;
    private int _forecastHorizon;
    private int _numFeatures;
    private int _numFactors;
    private int _factorHiddenDim;
    private int _localHiddenDim;
    private int _numFactorLayers;
    private int _numLocalLayers;
    private double _dropout;

    #endregion

    #region IForecastingModel Properties

    /// <inheritdoc/>
    public override int SequenceLength => _lookbackWindow;

    /// <inheritdoc/>
    public override int PredictionHorizon => _forecastHorizon;

    /// <inheritdoc/>
    public override int NumFeatures => _numFeatures;

    /// <inheritdoc/>
    public override int PatchSize => 1;

    /// <inheritdoc/>
    public override int Stride => 1;

    /// <inheritdoc/>
    public override bool IsChannelIndependent => false;

    /// <inheritdoc/>
    public override bool UseNativeMode => _useNativeMode;

    /// <summary>
    /// Gets the number of latent factors in the model.
    /// </summary>
    /// <value>The number of factors.</value>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> How many global patterns the model learns.
    /// Each factor represents a shared dynamic that affects multiple series.
    /// </para>
    /// </remarks>
    public int NumFactors => _numFactors;

    #endregion

    #region Constructors

    /// <summary>
    /// Creates a DeepFactor model using pretrained ONNX model.
    /// </summary>
    /// <param name="architecture">The neural network architecture configuration.</param>
    /// <param name="onnxModelPath">Path to the ONNX model file.</param>
    /// <param name="options">Configuration options for the model.</param>
    /// <param name="optimizer">Optional optimizer for fine-tuning.</param>
    /// <param name="lossFunction">Optional loss function.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Use this constructor to load a pretrained DeepFactor model
    /// for inference.
    /// </para>
    /// </remarks>
    public DeepFactor(
        NeuralNetworkArchitecture<T> architecture,
        string onnxModelPath,
        DeepFactorOptions<T>? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null)
        : base(architecture, lossFunction ?? new MeanSquaredErrorLoss<T>(), 1.0)
    {
        if (string.IsNullOrWhiteSpace(onnxModelPath))
            throw new ArgumentException("ONNX model path cannot be null or empty.", nameof(onnxModelPath));
        if (!File.Exists(onnxModelPath))
            throw new FileNotFoundException($"ONNX model not found: {onnxModelPath}");

        options ??= new DeepFactorOptions<T>();
        _options = options;
        Options = _options;
        ValidateOptions(options);

        _useNativeMode = false;
        OnnxSession = new InferenceSession(onnxModelPath);
        OnnxModelPath = onnxModelPath;

        // The rate this model publishes on its own options. Built bare, the optimizer
        // would use its own default instead and LearningRate would be configuration that
        // nothing reads — the defect that diverged MusicFlamingo's training.
        _optimizer = optimizer
    ?? CreateRecipeOptimizer(_options.LearningRate);
        _lossFunction = lossFunction ?? new MeanSquaredErrorLoss<T>();

        _lookbackWindow = options.LookbackWindow;
        _forecastHorizon = options.ForecastHorizon;
        _numFeatures = ArchitectureAgreement.SequenceFeatureCount(architecture) is > 0 and var featureCount ? featureCount : 1;
        _numFactors = options.NumFactors;
        _factorHiddenDim = options.FactorHiddenDimension;
        _localHiddenDim = options.LocalHiddenDimension;
        _numFactorLayers = options.NumFactorLayers;
        _numLocalLayers = options.NumLocalLayers;
        _dropout = options.DropoutRate;
    }

    /// <summary>
    /// Creates a DeepFactor model in native mode for training from scratch.
    /// </summary>
    /// <param name="architecture">The neural network architecture configuration.</param>
    /// <param name="options">Configuration options for the model.</param>
    /// <param name="optimizer">Optional optimizer.</param>
    /// <param name="lossFunction">Optional loss function.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Use this constructor to train a new DeepFactor model.
    /// DeepFactor is ideal when you have:
    /// - Multiple related time series to forecast
    /// - Shared patterns across series (e.g., market factors, seasonal effects)
    /// - Hierarchical data (stores in regions, products in categories)
    /// </para>
    /// </remarks>
    public DeepFactor(
        NeuralNetworkArchitecture<T> architecture,
        DeepFactorOptions<T>? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null)
        : base(architecture, lossFunction ?? new MeanSquaredErrorLoss<T>(), 1.0)
    {
        options ??= new DeepFactorOptions<T>();
        _options = options;
        Options = _options;
        ValidateOptions(options);

        _useNativeMode = true;
        OnnxSession = null;
        OnnxModelPath = null;

        // The rate this model publishes on its own options. Built bare, the optimizer
        // would use its own default instead and LearningRate would be configuration that
        // nothing reads — the defect that diverged MusicFlamingo's training.
        _optimizer = optimizer
    ?? CreateRecipeOptimizer(_options.LearningRate);
        _lossFunction = lossFunction ?? new MeanSquaredErrorLoss<T>();

        _lookbackWindow = options.LookbackWindow;
        _forecastHorizon = options.ForecastHorizon;
        _numFeatures = ArchitectureAgreement.SequenceFeatureCount(architecture) is > 0 and var featureCount ? featureCount : 1;
        _numFactors = options.NumFactors;
        _factorHiddenDim = options.FactorHiddenDimension;
        _localHiddenDim = options.LocalHiddenDimension;
        _numFactorLayers = options.NumFactorLayers;
        _numLocalLayers = options.NumLocalLayers;
        _dropout = options.DropoutRate;

        InitializeLayers();
    }

    #endregion

    #region Initialization

    /// <summary>
    /// Initializes the neural network layers for DeepFactor.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This sets up two parallel paths:
    /// 1. Factor model path: Input -> RNN -> Factor generation -> Loading
    /// 2. Local model path: Input -> Dense layers -> Noise scale (sigma)
    /// 3. The forecast is the factor path; the local path sets its uncertainty
    /// </para>
    /// </remarks>
    protected override void InitializeLayers()
    {
        if (Architecture.Layers is not null && Architecture.Layers.Count > 0)
        {
            Layers.AddRange(Architecture.Layers);
            ValidateCustomLayersWithOwnershipRollback(Layers);
            ExtractLayerReferences();
        }
        else if (_useNativeMode)
        {
            Layers.AddRange(LayerHelper<T>.CreateDeepFactorLayers(
                _options.CellType, _lookbackWindow, _forecastHorizon, _numFeatures,
                _numFactors, _factorHiddenDim, _localHiddenDim,
                _numFactorLayers, _numLocalLayers, _dropout));

            ExtractLayerReferences();
        }
    }

    /// <summary>
    /// Extracts references to specific layers from the layer collection.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Organizes layers into factor path and local path:
    /// - Factor path: Input projection -> RNN layers -> Factor gen -> Loading
    /// - Local path: Local input -> Dense layers -> Noise scale (last layer)
    /// </para>
    /// </remarks>
    private void ExtractLayerReferences()
    {
        // Idempotent: clear the RNN/local lists first so a re-extract (after
        // deserialize) rebinds rather than appending a doubled stack.
        _factorRnnLayers.Clear();
        _localLayers.Clear();

        int idx = 0;

        // Factor model: Input projection
        if (idx < Layers.Count)
            _factorInputProjection = Layers[idx++];

        // Factor model: RNN layers (with optional dropout)
        _factorRnnLayers.Clear();
        int factorRnnWithDropout = _dropout > 0 ? _numFactorLayers * 2 : _numFactorLayers;
        for (int i = 0; i < factorRnnWithDropout && idx < Layers.Count; i++)
        {
            _factorRnnLayers.Add(Layers[idx++]);
        }

        // Factor generation layer
        if (idx < Layers.Count)
            _factorGenerationLayer = Layers[idx++];

        // Factor loading layer
        if (idx < Layers.Count)
            _factorLoadingLayer = Layers[idx++];

        // Local model: Input projection
        if (idx < Layers.Count)
            _localInputProjection = Layers[idx++];

        // Local model: Dense layers (with optional dropout)
        _localLayers.Clear();
        int localWithDropout = _dropout > 0 ? _numLocalLayers * 2 : _numLocalLayers;
        for (int i = 0; i < localWithDropout && idx < Layers.Count - 1; i++)
        {
            _localLayers.Add(Layers[idx++]);
        }

        // Local noise-scale layer: the last layer.
        if (idx < Layers.Count)
            _localPredictionLayer = Layers[idx];
    }

    /// <summary>
    /// Takes the recurrent cell from the loaded layers: a model saved before <c>CellType</c> existed has GRUs and no such
    /// setting, and a copy of it must build the same ones.
    /// </summary>
    private protected override void OnDeserialized()
    {
        base.OnDeserialized();
        if (_factorRnnLayers.Any(layer => layer is GRULayer<T>)) _options.CellType = RecurrentCellType.Gru;
        else if (_factorRnnLayers.Any(layer => layer is LSTMLayer<T>)) _options.CellType = RecurrentCellType.Lstm;
    }

    /// <summary>
    /// Validates that custom layers meet DeepFactor architectural requirements.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Ensures you have layers for both the factor path and the local noise-scale path.
    /// </para>
    /// </remarks>
    protected override void ValidateCustomLayers(List<ILayer<T>> layers)
    {
        base.ValidateCustomLayers(layers);
        // ExtractLayerReferences consumes, in order: the input projection, NumFactorLayers RNN layers (each followed
        // by a dropout layer when DropoutRate > 0), factor generation, factor loading, the local input projection,
        // NumLocalLayers dense layers (each with its dropout), and the local noise-scale layer last. Fewer layers
        // would bind a later role to an earlier one's layer; more would leave the extra layers bound to no role, so
        // they would silently never run.
        int perLayer = _dropout > 0 ? 2 : 1;
        int required = 5 + perLayer * (_numFactorLayers + _numLocalLayers);
        if (layers.Count != required)
        {
            throw new ArgumentException(
                $"DeepFactor with {_numFactorLayers} factor layer(s), {_numLocalLayers} local layer(s) and " +
                $"dropout {(_dropout > 0 ? "on" : "off")} requires exactly {required} layers: input projection, " +
                "factor RNN layers, factor generation, factor loading, local input projection, local dense layers " +
                $"and the local noise-scale layer; got {layers.Count}.",
                nameof(layers));
        }
    }

    /// <summary>
    /// Validates the DeepFactor options.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Checks that all configuration values are valid.
    /// </para>
    /// </remarks>
    private static void ValidateOptions(DeepFactorOptions<T> options)
    {
        var errors = new List<string>();

        if (options.LookbackWindow < 1)
            errors.Add("LookbackWindow must be at least 1.");
        if (options.ForecastHorizon < 1)
            errors.Add("ForecastHorizon must be at least 1.");
        if (options.NumFactors < 1)
            errors.Add("NumFactors must be at least 1.");
        if (options.FactorHiddenDimension < 1)
            errors.Add("FactorHiddenDimension must be at least 1.");
        if (options.LocalHiddenDimension < 1)
            errors.Add("LocalHiddenDimension must be at least 1.");
        if (options.NumFactorLayers < 1)
            errors.Add("NumFactorLayers must be at least 1.");
        if (options.CellType is not (RecurrentCellType.Lstm or RecurrentCellType.Gru))
            errors.Add($"CellType {options.CellType} is unknown.");
        if (options.NumLocalLayers < 1)
            errors.Add("NumLocalLayers must be at least 1.");
        if (options.DropoutRate < 0 || options.DropoutRate >= 1)
            errors.Add("DropoutRate must be between 0 and 1 (exclusive).");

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
    /// <b>For Beginners:</b> In the DeepFactor model, Predict produces predictions from input data. This is the main inference step of the DeepFactor architecture.
    /// </para>
    /// </remarks>
    protected override Tensor<T> PredictCore(Tensor<T> input)
    {
        // A prediction is inference: dropout off, batch normalization on its running statistics.
        return _useNativeMode ? InInferenceMode(() => ForecastNative(input)) : ForecastOnnx(input);
    }

    // UpdateParameters was an empty override, silently dropping every restore. The base
    // distributes the vector over the declared enumeration.
    /// <inheritdoc/>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the DeepFactor model, GetModelMetadata performs a supporting step in the workflow. It keeps the DeepFactor architecture pipeline consistent.
    /// </para>
    /// </remarks>
    public override ModelMetadata<T> GetModelMetadata()
    {
        return new ModelMetadata<T>
        {
            AdditionalInfo = new Dictionary<string, object>
            {
                { "NetworkType", "DeepFactor" },
                { "LookbackWindow", _lookbackWindow },
                { "ForecastHorizon", _forecastHorizon },
                { "NumFactors", _numFactors },
                { "FactorHiddenDimension", _factorHiddenDim },
                { "LocalHiddenDimension", _localHiddenDim },
                { "NumFactorLayers", _numFactorLayers },
                { "CellType", _options.CellType.ToString() },
                { "NumLocalLayers", _numLocalLayers },
                { "UseNativeMode", _useNativeMode },
                { "ParameterCount", GetParameterCount() }
            },
            ModelDataProvider = () => _useNativeMode ? this.Serialize() : Array.Empty<byte>()
        };
    }

    /// <summary>
    /// Writes DeepFactor-specific configuration during serialization.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Saves all the configuration needed to reconstruct this model.
    /// </para>
    /// </remarks>


    /// <summary>
    /// Reads DeepFactor-specific configuration during deserialization.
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
    /// <b>For Beginners:</b> In the DeepFactor model, Forecast produces predictions from input data. This is the main inference step of the DeepFactor architecture.
    /// </para>
    /// <para>
    /// Without quantiles this is the point forecast, the fixed effect. With quantiles each value is
    /// mean + sigma * Phi^-1(q) of the Gaussian predictive distribution N(mean, sigma^2), on a new last axis
    /// (<c>[..., horizon, quantiles]</c>); sigma comes from the local random-effect model.
    /// </para>
    /// </remarks>
    protected override Tensor<T> ForecastCore(Tensor<T> historicalData, double[]? quantiles)
    {
        if (!_useNativeMode)
        {
            if (quantiles is not null && quantiles.Length > 0)
                throw new NotSupportedException("DeepFactor ONNX models give point forecasts only. Pass null for quantiles.");
            return ForecastOnnx(historicalData);
        }

        if (quantiles is null || quantiles.Length == 0)
            return ForecastNative(historicalData);

        foreach (double q in quantiles)
        {
            if (!(q > 0.0 && q < 1.0))
                throw new ArgumentOutOfRangeException(nameof(quantiles), q, "Each quantile must lie strictly between 0 and 1.");
        }

        var (mean, scale) = Forward(historicalData);
        // The inverse CDF runs in double: a level such as 0.99999999 rounds to 1 in float, where the inverse CDF is
        // +infinity. Only the resulting z-score is converted to T.
        var standardNormal = new AiDotNet.Distributions.NormalDistribution<double>();
        var outputs = new Tensor<T>[quantiles.Length];
        var expandedShape = new int[mean.Rank + 1];
        for (int d = 0; d < mean.Rank; d++) expandedShape[d] = mean.Shape[d];
        expandedShape[mean.Rank] = 1;
        var zScores = new double[quantiles.Length];
        for (int k = 0; k < quantiles.Length; k++) zScores[k] = standardNormal.InverseCdf(quantiles[k]);
        // Convert the z-scores to T in one bulk cast rather than one numeric call per level.
        T[] levels = new Tensor<double>(new[] { zScores.Length }, new Vector<double>(zScores)).Cast<T>().ToArray();
        for (int k = 0; k < levels.Length; k++)
        {
            var z = levels[k];
            var quantile = Engine.TensorAdd(mean, Engine.TensorMultiplyScalar(scale, z));
            outputs[k] = Engine.Reshape(quantile, expandedShape);
        }

        return Engine.TensorConcatenate(outputs, axis: mean.Rank);
    }

    /// <inheritdoc/>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> For forecasting beyond the horizon, DeepFactor uses
    /// its predictions as new history and continues generating forecasts.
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
    /// <b>For Beginners:</b> In the DeepFactor model, Evaluate performs a supporting step in the workflow. It keeps the DeepFactor architecture pipeline consistent.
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
    /// <b>For Beginners:</b> In the DeepFactor model, ApplyInstanceNormalization performs a supporting step in the workflow. It keeps the DeepFactor architecture pipeline consistent.
    /// </para>
    /// </remarks>
    public override Tensor<T> ApplyInstanceNormalization(Tensor<T> input)
    {
        return input;
    }

    /// <inheritdoc/>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the DeepFactor model, GetFinancialMetrics calculates evaluation metrics. This summarizes how the DeepFactor architecture is performing.
    /// </para>
    /// </remarks>
    public override Dictionary<string, T> GetFinancialMetrics()
    {
        T lastLoss = LastLoss is not null ? LastLoss : NumOps.Zero;

        return new Dictionary<string, T>
        {
            ["LookbackWindow"] = NumOps.FromDouble(_lookbackWindow),
            ["ForecastHorizon"] = NumOps.FromDouble(_forecastHorizon),
            ["NumFactors"] = NumOps.FromDouble(_numFactors),
            ["FactorHiddenDim"] = NumOps.FromDouble(_factorHiddenDim),
            ["LocalHiddenDim"] = NumOps.FromDouble(_localHiddenDim),
            ["LastLoss"] = lastLoss
        };
    }

    #endregion

    #region Forward/Backward Pass

    /// <summary>
    /// Performs the forward pass through DeepFactor.
    /// </summary>
    /// <param name="input">Input window, <c>[lookback, features]</c> or <c>[batch, lookback, features]</c>.</param>
    /// <returns>The fixed effect (the point forecast) and the noise scale of every forecast step, both
    /// <c>[batch, forecast_horizon]</c> (or <c>[forecast_horizon]</c> for an unbatched window).</returns>
    /// <remarks>
    /// <para>
    /// Deep Factors (Wang et al. 2019) models a series as z_t ~ N(f_t, sigma_t^2): the fixed effect f_t comes from the
    /// global factor RNN and its loadings, and the local model is a zero-mean random effect (DF-RNN) whose only output
    /// is the noise scale sigma_t. So the point forecast depends on the factors and loadings alone, and the local model
    /// changes the predictive spread, never the mean.
    /// </para>
    /// <para>
    /// <b>For Beginners:</b> The DeepFactor forward pass has two parallel paths:
    ///
    /// <b>Factor Path (the forecast):</b>
    /// 1. Input projection to hidden dimension
    /// 2. RNN processes sequence, extracts temporal context
    /// 3. Factor generation: Output [numFactors * forecastHorizon] values
    /// 4. Factor loading: Map factors to the forecast
    ///
    /// <b>Local Path (the uncertainty):</b>
    /// 1. Separate input projection
    /// 2. Dense layers for series-specific patterns
    /// 3. Noise scale of each forecast step, kept positive by a softplus
    /// </para>
    /// </remarks>
    private (Tensor<T> Mean, Tensor<T> Scale) Forward(Tensor<T> input)
    {
        // === Factor Path: the fixed effect ===
        var factorCurrent = input;

        if (_factorInputProjection is not null)
            factorCurrent = _factorInputProjection.Forward(factorCurrent);

        foreach (var layer in _factorRnnLayers)
        {
            factorCurrent = layer.Forward(factorCurrent);
        }

        // An LSTM layer returns every step; the factors are read from the final state.
        if (factorCurrent.Rank == input.Rank && input.Rank >= 2 && _factorRnnLayers.Any(layer => layer is LSTMLayer<T>))
            factorCurrent = Engine.TensorSliceAxis(factorCurrent, factorCurrent.Rank - 2, factorCurrent.Shape[factorCurrent.Rank - 2] - 1);

        if (_factorGenerationLayer is not null)
            factorCurrent = _factorGenerationLayer.Forward(factorCurrent);

        if (_factorLoadingLayer is null || _localPredictionLayer is null)
            throw new InvalidOperationException("DeepFactor's layers are not built.");

        var mean = _factorLoadingLayer.Forward(factorCurrent);

        // === Local Path: the random effect's noise scale ===
        var localCurrent = input;

        if (_localInputProjection is not null)
            localCurrent = _localInputProjection.Forward(input);

        foreach (var layer in _localLayers)
        {
            localCurrent = layer.Forward(localCurrent);
        }

        // The local layers act per time step; the noise scale is read from the most recent step's representation
        // ([B, L, h] -> [B, h]), as the factor path reads the RNN's final state.
        if (localCurrent.Rank == 3)
            localCurrent = Engine.TensorSliceAxis(localCurrent, 1, localCurrent.Shape[1] - 1);

        var rawScale = _localPredictionLayer.Forward(localCurrent);
        var scale = Engine.TensorAddScalar(Engine.Softplus(rawScale), NumOps.FromDouble(MinimumNoiseScale));
        if (scale.Length != mean.Length)
        {
            throw new InvalidOperationException(
                $"DeepFactor's factor path gives {mean.Length} values but its local path gives {scale.Length}.");
        }

        if (!SameShape(scale, mean))
            scale = Engine.Reshape(scale, mean.Shape.ToArray());
        return (mean, scale);
    }

    private static bool SameShape(Tensor<T> a, Tensor<T> b)
    {
        if (a.Rank != b.Rank) return false;
        for (int i = 0; i < a.Rank; i++)
            if (a.Shape[i] != b.Shape[i]) return false;
        return true;
    }

    /// <summary>
    /// The Gaussian negative log-likelihood of <paramref name="target"/> under N(mean, scale^2), averaged over every
    /// forecast step: log(scale) + (target - mean)^2 / (2 scale^2) + log(2 pi) / 2, as
    /// <c>-torch.distributions.Normal(mean, scale).log_prob(target).mean()</c>.
    /// </summary>
    internal Tensor<T> GaussianNegativeLogLikelihood(Tensor<T> mean, Tensor<T> scale, Tensor<T> target)
    {
        if (target.Length != mean.Length)
            throw new ArgumentException(
                $"The target has {target.Length} values but the forecast has {mean.Length}.", nameof(target));
        var y = SameShape(target, mean) ? target : Engine.Reshape(target, mean.Shape.ToArray());
        var standardized = Engine.TensorDivide(Engine.TensorSubtract(y, mean), scale);
        var perStep = Engine.TensorAdd(
            Engine.TensorLog(scale),
            Engine.TensorMultiplyScalar(Engine.TensorSquare(standardized), NumOps.FromDouble(0.5)));
        var flat = Engine.Reshape(perStep, new[] { 1, perStep.Length });
        var average = Engine.ReduceMean(flat, new[] { 0, 1 }, keepDims: false);
        return Engine.TensorAddScalar(average, NumOps.FromDouble(0.5 * Math.Log(2.0 * Math.PI)));
    }

    /// <inheritdoc />
    /// <remarks>The differentiable point forecast (the fixed effect).</remarks>
    protected override Tensor<T> ForwardNativeForTraining(Tensor<T> input) => Forward(input).Mean;

    /// <inheritdoc />
    /// <remarks>
    /// One optimizer step on the Gaussian negative log-likelihood of the target (Wang et al. 2019, DF-RNN): the factor
    /// path learns the mean and the local path learns the noise scale. A squared-error loss would give the local path
    /// no gradient at all, since it no longer moves the mean.
    /// </remarks>
    protected override IReadOnlyList<AiDotNet.Training.TrainingObjective<T>>? DefineTrainingObjectives(Tensor<T> input, Tensor<T> target)
    {
        if (!_useNativeMode)
            return null;
        return new[]
        {
            new AiDotNet.Training.TrainingObjective<T>(new[] { input, target }, data =>
            {
                var (mean, scale) = Forward(data[0]);
                return GaussianNegativeLogLikelihood(mean, scale, data[1]);
            })
            { Optimizer = _optimizer }
        };
    }

    TrainingObjectiveKind ITrainingObjectiveProvider<T>.TrainingObjectiveKind => TrainingObjectiveKind.Supervised;

    Tensor<T> ITrainingObjectiveProvider<T>.ResolveTrainingTarget(Tensor<T> input, Tensor<T> proposedTarget) => proposedTarget;

    /// <inheritdoc />
    /// <remarks>The Gaussian negative log-likelihood that <see cref="DefineTrainingObjectives"/> minimizes.</remarks>
    T ITrainingObjectiveProvider<T>.EvaluateTrainingObjective(Tensor<T> input, Tensor<T> target)
    {
        using var _ = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        var (mean, scale) = Forward(input);
        return GaussianNegativeLogLikelihood(mean, scale, target).GetFlat(0);
    }

    #endregion

    #region Inference Methods

    /// <summary>
    /// Performs native mode forecasting.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Uses the trained neural network layers to produce the point forecast: the global
    /// factors weighted by their loadings. The local model only sets the uncertainty around it.
    /// </para>
    /// </remarks>
    private Tensor<T> ForecastNative(Tensor<T> input)
    {
        // No training-mode switch here: Forecast and PredictCore run this in inference mode, and the training
        // forward reaches it too, where dropout and batch normalization keep their training behaviour.
        return Forward(input).Mean;
    }

    /// <summary>
    /// Performs ONNX mode forecasting.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Uses a pretrained ONNX model for fast inference.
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
    /// <b>For Beginners:</b> For multi-step forecasting, we slide the input window forward
    /// and add our predictions as new "history".
    /// </para>
    /// </remarks>
    protected override Tensor<T> ShiftInputWithPredictions(Tensor<T> input, Tensor<T> predictions, int stepsUsed)
    {
        int totalElements = _lookbackWindow * _numFeatures;
        var newInput = new Tensor<T>(input._shape);

        int shift = stepsUsed * _numFeatures;
        for (int i = 0; i < totalElements - shift; i++)
        {
            newInput.Data.Span[i] = input.Data.Span[i + shift];
        }

        // Copy all features for each time step from predictions
        for (int step = 0; step < stepsUsed; step++)
        {
            for (int f = 0; f < _numFeatures; f++)
            {
                int predIdx = step * _numFeatures + f;
                int targetIdx = totalElements - shift + step * _numFeatures + f;
                if (predIdx < predictions.Length && targetIdx >= 0 && targetIdx < totalElements)
                {
                    newInput.Data.Span[targetIdx] = predictions.Data.Span[predIdx];
                }
            }
        }

        return newInput;
    }

    /// <summary>
    /// Concatenates multiple prediction tensors for extended horizons.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> When forecasting beyond the model's horizon,
    /// we combine multiple prediction batches into one result.
    /// </para>
    /// </remarks>
    protected override Tensor<T> ConcatenatePredictions(List<Tensor<T>> predictions, int totalSteps)
    {
        // Account for multivariate outputs
        int features = _numFeatures > 0 ? _numFeatures : 1;
        var result = new Tensor<T>(new[] { totalSteps, features });

        int stepsAdded = 0;

        foreach (var pred in predictions)
        {
            int stepsToAdd = Math.Min(_forecastHorizon, totalSteps - stepsAdded);
            // For 1D tensors, derive feature count from length/steps to preserve multivariate outputs
            int predFeatures = pred.Shape.Length > 1
                ? pred.Shape[^1]
                : (stepsToAdd > 0 ? Math.Max(1, pred.Length / stepsToAdd) : 1);
            int featuresToCopy = Math.Min(features, predFeatures);

            for (int i = 0; i < stepsToAdd; i++)
            {
                for (int f = 0; f < featuresToCopy; f++)
                {
                    int srcIdx = i * predFeatures + f;
                    int dstIdx = (stepsAdded + i) * features + f;
                    if (srcIdx < pred.Length && dstIdx < result.Length)
                        result.Data.Span[dstIdx] = pred.Data.Span[srcIdx];
                }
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
    /// Disposes resources used by the DeepFactor model.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Releases the ONNX session and other resources when the model
    /// is no longer needed.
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

