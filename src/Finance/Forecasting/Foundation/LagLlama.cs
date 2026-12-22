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
/// Lag-Llama foundation model for probabilistic time series forecasting.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (typically float or double).</typeparam>
/// <remarks>
/// <para>
/// Lag-Llama adapts the Llama large language model architecture for time series forecasting.
/// It uses lag-based features to capture temporal patterns at multiple scales and outputs
/// probabilistic forecasts via distribution parameter prediction.
/// </para>
/// <para>
/// <b>For Beginners:</b> Lag-Llama brings LLM innovations to time series forecasting:
///
/// <b>The Lag Feature Innovation:</b>
/// Instead of just looking at recent values, Lag-Llama creates features from specific past points:
/// - Lag-1: Yesterday's value (immediate trend)
/// - Lag-7: Same day last week (weekly pattern)
/// - Lag-365: Same day last year (annual pattern)
///
/// This lets the model explicitly see patterns at different time scales without needing
/// a very long context window.
///
/// <b>Llama Architecture Adaptations:</b>
/// Lag-Llama adopts key Llama innovations:
/// - <b>RMSNorm</b>: Simpler, faster layer normalization
/// - <b>SwiGLU</b>: Improved MLP activation function
/// - <b>RoPE</b>: Rotary Position Embeddings for better position encoding
/// - <b>Causal Attention</b>: Each position only sees earlier positions
///
/// <b>Probabilistic Forecasting:</b>
/// Unlike models that output single values, Lag-Llama outputs distribution parameters:
/// - For Student-t: degrees of freedom (nu), location (mu), scale (sigma)
/// - Allows uncertainty quantification: "The forecast is 100 ± 15"
/// - Enables risk-aware decisions: "There's a 5% chance it exceeds 130"
///
/// <b>Why Student-t Distribution?</b>
/// - Has heavier tails than Normal (better for extreme events)
/// - Degrades gracefully to Normal as nu → infinity
/// - More robust to outliers in training data
///
/// <b>Zero-Shot Capability:</b>
/// Pre-trained on diverse time series, Lag-Llama can forecast new series without training.
/// </para>
/// <para>
/// <b>Reference:</b> Rasul et al., "Lag-Llama: Towards Foundation Models for Probabilistic Time Series Forecasting", 2024.
/// https://arxiv.org/abs/2310.08278
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Create a Lag-Llama for probabilistic time series forecasting
/// // Adapts the Llama LLM architecture with lag-based features for multi-scale temporal patterns
/// var architecture = new NeuralNetworkArchitecture&lt;double&gt;(
///     inputType: InputType.OneDimensional,
///     taskType: NeuralNetworkTaskType.Regression,
///     inputHeight: 512, inputWidth: 1, inputDepth: 1, outputSize: 24);
///
/// // Training mode with RoPE, SwiGLU, and Student-t distribution output
/// var model = new LagLlama&lt;double&gt;(architecture);
///
/// // ONNX inference mode with pre-trained model
/// var onnxModel = new LagLlama&lt;double&gt;(architecture, "lag_llama.onnx");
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
[ResearchPaper("Lag-Llama: Towards Foundation Models for Probabilistic Time Series Forecasting", "https://arxiv.org/abs/2310.08278", Year = 2024, Authors = "Kashif Rasul, Arjun Ashok, Andrew Robert Williams, Hena Ghonia, Rishika Bhagwatkar, Arian Khorasani, Mohammad Javad Darvishi Bayazi, George Adamopoulos, Roland Riachi, Nadhir Hassen, Marin Biloš, Sahil Garg, Anderson Schneider, Nicolas Chapados, Alexandre Drouin, Valentina Zantedeschi, Yuriy Nevmyvaka, Irina Rish")]
[PaperOptimizer(OptimizerKind.Unspecified, LearningRate = 1e-4, ReferenceBatchSize = 256,
                Phase = TrainingPhase.PreTraining,
                Source = "Rasul et al. 2023, Sec. 5: pre-training uses a batch size of 256 and a "
                        + "learning rate of 1e-4. The optimizer is left unspecified because the paper "
                        + "does not name one in its training description.")]
public partial class LagLlama<T> : ForecastingModelBase<T>
{
    #region Execution Mode

    /// <summary>
    /// Indicates whether this network uses native layers (true) or ONNX model (false).
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> ONNX mode loads pretrained weights for immediate zero-shot forecasting.
    /// Native mode allows fine-tuning on your specific domain.
    /// </para>
    /// </remarks>
    private readonly bool _useNativeMode;

    #endregion

    
    #region Native Mode Fields

    /// <summary>
    /// Input embedding layer that projects lag features to hidden dimension.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Converts the raw lag features (current value + lagged values)
    /// into a rich hidden representation for the transformer.
    /// </para>
    /// </remarks>
    private ILayer<T>? _inputEmbedding;

    /// <summary>
    /// Transformer layers with Llama-style architecture.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Multiple layers of attention and feed-forward processing.
    /// Each layer includes: RMSNorm → Attention → RMSNorm → FFN.
    /// </para>
    /// </remarks>
    private readonly List<ILayer<T>> _transformerLayers = [];

    /// <summary>
    /// Final layer normalization before output projection.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Stabilizes values before predicting distribution parameters.
    /// </para>
    /// </remarks>
    private ILayer<T>? _finalNorm;

    /// <summary>
    /// Distribution output head that predicts distribution parameters.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Instead of predicting single values, outputs parameters
    /// of a probability distribution (e.g., mu, sigma, nu for Student-t).
    /// </para>
    /// </remarks>
    private ILayer<T>? _distributionHead;

    #endregion

    #region Shared Fields

    private readonly IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> _optimizer;
    /// <summary>Whether the caller passed a loss, which is then added to the likelihood.</summary>
    private readonly bool _hasCustomLoss;
    private readonly LagLlamaOptions<T> _options;

    private int _contextLength;
    private int _forecastHorizon;
    private int _hiddenDimension;
    private int _numLayers;
    private int _numHeads;
    private int _intermediateSize;

    private int[] _lagIndices;
    private double _dropout;
    private string _distributionOutput;

    #endregion

    #region IForecastingModel Properties

    /// <inheritdoc/>
    public override int SequenceLength => _contextLength;

    /// <inheritdoc/>
    public override int PredictionHorizon => _forecastHorizon;

    /// <inheritdoc/>
    public override int NumFeatures => 1;

    /// <inheritdoc/>
    public override int PatchSize => 1;

    /// <inheritdoc/>
    public override int Stride => 1;

    /// <inheritdoc/>
    public override bool IsChannelIndependent => true;

    /// <inheritdoc/>
    public override bool UseNativeMode => _useNativeMode;

    /// <summary>
    /// Gets the lag indices used for feature extraction.
    /// </summary>
    /// <value>Array of lag indices.</value>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> The specific time lags used as features.
    /// Default is [1, 2, 3, 7, 14, 28, 365] to capture daily, weekly, monthly, and yearly patterns.
    /// </para>
    /// </remarks>
    public int[] LagIndices => _lagIndices;

    /// <summary>
    /// Gets the distribution type used for probabilistic output.
    /// </summary>
    /// <value>The distribution type (e.g., "StudentT", "Normal").</value>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Determines what kind of probability distribution is predicted.
    /// Student-t is the default as it handles outliers better than Normal.
    /// </para>
    /// </remarks>
    public string DistributionOutput => _distributionOutput;

    #endregion

    #region Constructors

    /// <summary>
    /// Creates a Lag-Llama model using pretrained ONNX model.
    /// </summary>
    /// <param name="architecture">The neural network architecture configuration.</param>
    /// <param name="onnxModelPath">Path to the ONNX model file.</param>
    /// <param name="options">Configuration options for the model.</param>
    /// <param name="optimizer">Optional optimizer for fine-tuning.</param>
    /// <param name="lossFunction">Optional loss function.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This is the recommended way to use Lag-Llama:
    /// Load pretrained weights for immediate zero-shot probabilistic forecasting.
    /// </para>
    /// </remarks>
    public LagLlama(
        NeuralNetworkArchitecture<T> architecture,
        string onnxModelPath,
        LagLlamaOptions<T>? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null)
        : base(architecture, lossFunction ?? new MeanSquaredErrorLoss<T>(), 1.0)
    {
        if (string.IsNullOrWhiteSpace(onnxModelPath))
            throw new ArgumentException("ONNX model path cannot be null or empty.", nameof(onnxModelPath));
        if (!File.Exists(onnxModelPath))
            throw new FileNotFoundException($"ONNX model not found: {onnxModelPath}");

        options ??= new LagLlamaOptions<T>();
        _options = options;
        Options = _options;
        ValidateOptions(options);

        _useNativeMode = false;
        OnnxSession = new InferenceSession(onnxModelPath);
        OnnxModelPath = onnxModelPath;

        _optimizer = optimizer
    ?? CreateRecipeOptimizer();
        _hasCustomLoss = lossFunction is not null;

        _contextLength = options.ContextLength;
        _forecastHorizon = options.ForecastHorizon;
        _hiddenDimension = options.HiddenDimension;
        _numLayers = options.NumLayers;
        _numHeads = options.NumHeads;
        _intermediateSize = options.IntermediateSize;
        _lagIndices = (int[])options.LagIndices.Clone();
        _dropout = options.DropoutRate;
        _distributionOutput = options.DistributionOutput;
    }

    /// <summary>
    /// Creates a Lag-Llama model in native mode for training or fine-tuning.
    /// </summary>
    /// <param name="architecture">The neural network architecture configuration.</param>
    /// <param name="options">Configuration options for the model.</param>
    /// <param name="optimizer">Optional optimizer.</param>
    /// <param name="lossFunction">Optional loss function.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Use this for fine-tuning or training from scratch.
    /// Native mode supports:
    /// - Fine-tuning on domain-specific data
    /// - Custom lag configurations for your use case
    /// - Experimentation with different distributions
    /// </para>
    /// </remarks>
    public LagLlama(
        NeuralNetworkArchitecture<T> architecture,
        LagLlamaOptions<T>? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null)
        : base(architecture, lossFunction ?? new MeanSquaredErrorLoss<T>(), 1.0)
    {
        options ??= new LagLlamaOptions<T>();
        _options = options;
        Options = _options;
        ValidateOptions(options);

        _useNativeMode = true;
        OnnxSession = null;
        OnnxModelPath = null;

        _optimizer = optimizer
    ?? CreateRecipeOptimizer();
        _hasCustomLoss = lossFunction is not null;

        _contextLength = options.ContextLength;
        _forecastHorizon = options.ForecastHorizon;
        _hiddenDimension = options.HiddenDimension;
        _numLayers = options.NumLayers;
        _numHeads = options.NumHeads;
        _intermediateSize = options.IntermediateSize;
        _lagIndices = (int[])options.LagIndices.Clone();
        _dropout = options.DropoutRate;
        _distributionOutput = options.DistributionOutput;

        InitializeLayers();
    }

    #endregion

    #region Initialization

    /// <summary>
    /// Initializes the neural network layers for Lag-Llama.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Sets up the complete Lag-Llama architecture:
    /// 1. Input embedding for lag features
    /// 2. Stack of Llama-style transformer layers
    /// 3. Final normalization
    /// 4. Distribution output head
    /// </para>
    /// </remarks>
    protected override void InitializeLayers()
    {
        if (Architecture.Layers is not null && Architecture.Layers.Count > 0)
        {
            Layers.AddRange(Architecture.Layers);
            ValidateCustomLayersWithOwnershipRollback(Layers);
            // Extract layer references so Forward/Backward work with custom layers
            ExtractLayerReferences();
        }
        else if (_useNativeMode)
        {
            Layers.AddRange(LayerHelper<T>.CreateDefaultLagLlamaLayers(
                _contextLength, _forecastHorizon, 1,
                _lagIndices.Length, _hiddenDimension, _numLayers, _numHeads,
                _intermediateSize, _dropout));
            // The default head has three outputs per step; a normal distribution has no degrees of freedom.
            if (IsNormal)
                Layers[Layers.Count - 1] = new FeedForwardLayer<T>(_forecastHorizon * ParametersPerStep, (IActivationFunction<T>?)null);
            ExtractLayerReferences();
        }
    }

    /// <summary>
    /// Extracts references to specific layers from the layer collection.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Organizes layers by their role:
    /// - First: Input embedding
    /// - Middle: Transformer blocks (attention + FFN + norms)
    /// - Last two: Final norm and distribution head
    /// </para>
    /// </remarks>
    private void ExtractLayerReferences()
    {
        int idx = 0;

        // Input embedding
        if (idx < Layers.Count)
            _inputEmbedding = Layers[idx++];

        // Transformer layers
        // Each block has: norm, Q, K, V, O, (dropout), norm, gate, up, down, (dropout)
        _transformerLayers.Clear();
        int layersPerBlock = _dropout > 0 ? 10 : 8;
        int totalTransformerLayers = _numLayers * layersPerBlock;

        for (int i = 0; i < totalTransformerLayers && idx < Layers.Count - 2; i++)
        {
            _transformerLayers.Add(Layers[idx++]);
        }

        // Final normalization
        if (idx < Layers.Count)
            _finalNorm = Layers[idx++];

        // Distribution output head
        if (idx < Layers.Count)
            _distributionHead = Layers[idx];
    }

    /// <summary>
    /// Validates that custom layers meet Lag-Llama architectural requirements.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Ensures you have all required components for the model.
    /// </para>
    /// </remarks>
    protected override void ValidateCustomLayers(List<ILayer<T>> layers)
    {
        base.ValidateCustomLayers(layers);
        if (layers.Count < 5)
        {
            throw new ArgumentException(
                "Lag-Llama requires at least 5 layers (input embed, attention, FFN, norm, distribution head).",
                nameof(layers));
        }
    }

    /// <summary>
    /// Validates the Lag-Llama options.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Checks that all configuration values are sensible.
    /// </para>
    /// </remarks>
    private static void ValidateOptions(LagLlamaOptions<T> options)
    {
        var errors = new List<string>();

        if (options.ContextLength < 1)
            errors.Add("ContextLength must be at least 1.");
        if (options.ForecastHorizon < 1)
            errors.Add("ForecastHorizon must be at least 1.");
        if (options.HiddenDimension < 1)
            errors.Add("HiddenDimension must be at least 1.");
        if (options.NumLayers < 1)
            errors.Add("NumLayers must be at least 1.");
        if (options.NumHeads < 1)
            errors.Add("NumHeads must be at least 1.");
        if (options.HiddenDimension % options.NumHeads != 0)
            errors.Add("HiddenDimension must be divisible by NumHeads.");
        if (options.IntermediateSize < 1)
            errors.Add("IntermediateSize must be at least 1.");
        if (options.LagIndices == null || options.LagIndices.Length == 0)
            errors.Add("LagIndices must contain at least one lag.");
        if (options.DropoutRate < 0 || options.DropoutRate >= 1)
            errors.Add("DropoutRate must be between 0 and 1 (exclusive).");

        var validDistributions = new[] { "StudentT", "Normal" };
        if (!string.IsNullOrEmpty(options.DistributionOutput) &&
            !validDistributions.Contains(options.DistributionOutput, StringComparer.OrdinalIgnoreCase))
        {
            errors.Add($"DistributionOutput must be one of: {string.Join(", ", validDistributions)}. Got: {options.DistributionOutput}");
        }

        if (errors.Count > 0)
            throw new ArgumentException($"Invalid options: {string.Join(", ", errors)}");
    }

    #endregion

    #region NeuralNetworkBase Overrides

    /// <inheritdoc/>
    public override bool SupportsTraining => _useNativeMode;

    /// <inheritdoc/>
    /// <remarks>The mean of the predicted distribution, [batch, horizon].</remarks>
    protected override Tensor<T> PredictCore(Tensor<T> input)
        => _useNativeMode ? InInferenceMode(() => PointForecast(input)) : ForecastOnnx(input);

    /// <summary>The mean of the predicted distribution, its location, in the input's scale: [batch, horizon].</summary>
    private Tensor<T> PointForecast(Tensor<T> input)
    {
        PredictDistribution(input, out var location, out _, out _);
        return location;
    }

    /// <inheritdoc/>
    /// <remarks>
    /// The mean forecast in training mode. Training itself maximizes the likelihood (<see cref="DefineTrainingObjectives"/>).
    /// </remarks>
    protected override Tensor<T> ForwardNativeForTraining(Tensor<T> input) => PointForecast(input);

    /// <inheritdoc/>
    /// <remarks>
    /// The published loss: the negative log-likelihood of the target under the predicted distribution, averaged. A loss
    /// passed to the constructor is added, on the mean forecast.
    /// </remarks>
    protected override IReadOnlyList<Training.TrainingObjective<T>>? DefineTrainingObjectives(Tensor<T> input, Tensor<T> target)
    {
        // A target of another shape gets the standard step and its error.
        if (!_useNativeMode || target.Length != SeriesCount(input) * _forecastHorizon) return null;
        return new[]
        {
            new Training.TrainingObjective<T>(new[] { input, target }, data => TrainingLoss(data[0], data[1])) { Optimizer = _optimizer }
        };
    }

    private Tensor<T> TrainingLoss(Tensor<T> input, Tensor<T> target)
    {
        PredictDistribution(input, out var location, out var scale, out var degreesOfFreedom);
        var actual = Engine.Reshape(target, new[] { location.Shape[0], _forecastHorizon });
        var logDensity = degreesOfFreedom is null
            ? ForecastQuantiles<T>.NormalLogDensity(actual, location, scale)
            : ForecastQuantiles<T>.StudentTLogDensity(actual, degreesOfFreedom, location, scale);
        var loss = Engine.TensorNegate(Engine.ReduceMean(logDensity, new[] { 0, 1 }, keepDims: false));
        if (!_hasCustomLoss) return loss;

        var custom = LossFunction.ComputeTapeLoss(location, actual);
        return Engine.TensorAdd(custom, Engine.Reshape(loss, custom._shape));
    }

    // UpdateParameters was an empty override, silently dropping every restore. The base
    // distributes the vector over the declared enumeration.
    /// <inheritdoc/>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the LagLlama model, GetModelMetadata performs a supporting step in the workflow. It keeps the LagLlama architecture pipeline consistent.
    /// </para>
    /// </remarks>
    public override ModelMetadata<T> GetModelMetadata()
    {
        return new ModelMetadata<T>
        {
            AdditionalInfo = new Dictionary<string, object>
            {
                { "NetworkType", "LagLlama" },
                { "ContextLength", _contextLength },
                { "ForecastHorizon", _forecastHorizon },
                { "HiddenDimension", _hiddenDimension },
                { "NumLayers", _numLayers },
                { "NumHeads", _numHeads },
                { "IntermediateSize", _intermediateSize },
                { "LagIndices", string.Join(",", _lagIndices) },
                { "DistributionOutput", _distributionOutput },
                { "UseNativeMode", _useNativeMode },
                { "ParameterCount", GetParameterCount() }
            },
            ModelDataProvider = () => _useNativeMode ? this.Serialize() : Array.Empty<byte>()
        };
    }

    /// <summary>
    /// Writes Lag-Llama-specific configuration during serialization.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Saves all the configuration needed to reconstruct this model.
    /// </para>
    /// </remarks>


    /// <summary>
    /// Reads Lag-Llama-specific configuration during deserialization.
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
    /// The mean forecast is [batch, horizon]. Quantiles are [batch, horizon, levels], computed from the predicted
    /// distribution's inverse, for any level between 0 and 1.
    /// </remarks>
    protected override Tensor<T> ForecastCore(Tensor<T> historicalData, double[]? quantiles)
    {
        if (quantiles is not { Length: > 0 }) return PointForecast(historicalData);

        ForecastQuantiles<T>.ValidateLevels(quantiles);
        PredictDistribution(historicalData, out var location, out var scale, out var degreesOfFreedom);
        int batch = location.Shape[0];
        int entries = batch * _forecastHorizon;
        var df = degreesOfFreedom?.Cast<double>().ToArray();
        var standard = new double[entries * quantiles.Length];
        for (int i = 0; i < standard.Length; i++)
        {
            double level = quantiles[i % quantiles.Length];
            standard[i] = df is null
                ? StatisticalSpecialFunctions.InverseNormal(level)
                : StatisticalSpecialFunctions.InverseStudentT(level, df[i / quantiles.Length]);
        }

        var deviations = new Tensor<double>(new[] { batch, _forecastHorizon, quantiles.Length }, new Vector<double>(standard)).Cast<T>();
        var perStep = new[] { batch, _forecastHorizon, 1 };
        return Engine.TensorAdd(
            Engine.TensorMultiply(deviations, Engine.Reshape(scale, perStep)), Engine.Reshape(location, perStep));
    }

    /// <inheritdoc/>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> For forecasting beyond the horizon, Lag-Llama:
    /// 1. Generates probabilistic forecasts for the first horizon
    /// 2. Uses the predicted means as new "history"
    /// 3. Repeats until the desired forecast length is reached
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
    /// <b>For Beginners:</b> In the LagLlama model, Evaluate performs a supporting step in the workflow. It keeps the LagLlama architecture pipeline consistent.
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
    public override Tensor<T> ApplyInstanceNormalization(Tensor<T> input) => NormalizeInstanceReversibly(input, out _, out _);

    /// <summary>The number of series: one for [L] and [L, 1], otherwise the leading dimension.</summary>
    private static int SeriesCount(Tensor<T> input)
        => input.Rank == 1 || (input.Rank == 2 && input.Shape[1] == 1) ? 1 : input.Shape[0];

    /// <summary>
    /// Lag-feature tokens: [batch, L] to [batch, L, 1 + lags]. Each step holds its own value and the values
    /// <see cref="LagIndices"/> steps before it, zero before the start of the series.
    /// </summary>
    private Tensor<T> BuildLagFeatures(Tensor<T> series)
    {
        int batch = series.Shape[0];
        int length = series.Shape[1];
        var columns = new Tensor<T>[1 + _lagIndices.Length];
        var column = new[] { batch, length, 1 };
        columns[0] = Engine.Reshape(series, column);
        for (int l = 0; l < _lagIndices.Length; l++)
        {
            int lag = Math.Min(_lagIndices[l], length);
            var lagged = lag == 0
                ? series
                : lag == length
                    ? new Tensor<T>(new[] { batch, length })
                    : Engine.TensorConcatenate(
                        new[] { new Tensor<T>(new[] { batch, lag }), Engine.TensorNarrow(series, 1, 0, length - lag) }, 1);
            columns[l + 1] = Engine.Reshape(lagged, column);
        }

        return Engine.TensorConcatenate(columns, 2);
    }

    /// <inheritdoc/>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the LagLlama model, GetFinancialMetrics calculates evaluation metrics. This summarizes how the LagLlama architecture is performing.
    /// </para>
    /// </remarks>
    public override Dictionary<string, T> GetFinancialMetrics()
    {
        T lastLoss = LastLoss is not null ? LastLoss : NumOps.Zero;

        return new Dictionary<string, T>
        {
            ["ContextLength"] = NumOps.FromDouble(_contextLength),
            ["ForecastHorizon"] = NumOps.FromDouble(_forecastHorizon),
            ["HiddenDimension"] = NumOps.FromDouble(_hiddenDimension),
            ["NumLayers"] = NumOps.FromDouble(_numLayers),
            ["NumHeads"] = NumOps.FromDouble(_numHeads),
            ["NumLags"] = NumOps.FromDouble(_lagIndices.Length),
            ["LastLoss"] = lastLoss
        };
    }

    #endregion

    #region Forward/Backward Pass

    private bool IsNormal => string.Equals(_distributionOutput, "Normal", StringComparison.OrdinalIgnoreCase);

    /// <summary>Head outputs per step: location, scale and, for a Student-t distribution, degrees of freedom.</summary>
    private int ParametersPerStep => IsNormal ? 2 : 3;

    /// <summary>
    /// The predicted distribution of every step, [batch, horizon] each, in the input's scale. As published, the scale is a
    /// softplus and the degrees of freedom are 2 plus a softplus; they are null for a normal distribution.
    /// </summary>
    private void PredictDistribution(
        Tensor<T> input, out Tensor<T> location, out Tensor<T> scale, out Tensor<T>? degreesOfFreedom)
    {
        Vector<T>? mean = null, deviation = null;
        Tensor<T> output;
        if (_useNativeMode)
        {
            int series = SeriesCount(input);
            var flat = Engine.Reshape(input, new[] { series, input.Length / series });
            output = Forward(NormalizeInstanceReversibly(flat, out mean, out deviation));
        }
        else
        {
            output = ForecastOnnx(input);
        }

        int perSeries = _forecastHorizon * ParametersPerStep;
        if (output.Length == 0 || output.Length % perSeries != 0)
            throw new InvalidOperationException(
                $"LagLlama's distribution head produced {output.Length} values; expected {_forecastHorizon} x {ParametersPerStep} per series.");
        int batch = output.Length / perSeries;
        var parameters = Engine.Reshape(output, new[] { batch, _forecastHorizon, ParametersPerStep });
        Tensor<T> Parameter(int index)
            => Engine.Reshape(Engine.TensorNarrow(parameters, 2, index, 1), new[] { batch, _forecastHorizon });

        location = Parameter(0);
        scale = ForecastQuantiles<T>.PositiveScale(Parameter(1));
        degreesOfFreedom = IsNormal ? null : ForecastQuantiles<T>.DegreesOfFreedom(Parameter(2));
        if (mean is null || deviation is null) return;
        location = DenormalizeInstance(location, mean, deviation);
        scale = DenormalizeInstance(scale, new Vector<T>(batch), deviation);
    }

    /// <summary>The network on normalized [batch, L] series: the raw head output.</summary>
    private Tensor<T> Forward(Tensor<T> normalized)
    {
        var current = BuildLagFeatures(normalized);

        // Input embedding
        if (_inputEmbedding is not null)
            current = _inputEmbedding.Forward(current);

        // Process through transformer layers
        foreach (var layer in _transformerLayers)
        {
            current = layer.Forward(current);
        }

        // Final normalization
        if (_finalNorm is not null)
            current = _finalNorm.Forward(current);

        // Pool the token sequence to a single summary vector so the distribution
        // head emits one [horizon, 3] forecast for the series rather than one per
        // token (mean over the time axis).
        if (current.Rank == 3)
            current = Engine.ReduceMean(current, new[] { 1 }, keepDims: false);

        // Distribution output head → [batch, forecastHorizon * parameters]
        if (_distributionHead is not null)
            current = _distributionHead.Forward(current);

        return current;
    }

    /// <inheritdoc/>
    /// <remarks>
    /// Mirrors <see cref="Forward"/>'s preprocessing so the captured activations match the real
    /// forward pass: the context is RevIN-normalized and turned into the lag-feature
    /// [1, contextLength, 1+numLags] representation before it reaches the embedding (which would
    /// otherwise reject the bare rank-1 context).
    /// </remarks>
    public override Dictionary<string, Tensor<T>> GetNamedLayerActivations(Tensor<T> input)
    {
        if (!_useNativeMode)
            return base.GetNamedLayerActivations(input);

        var activations = new Dictionary<string, Tensor<T>>();
        int series = SeriesCount(input);
        var current = BuildLagFeatures(ApplyInstanceNormalization(Engine.Reshape(input, new[] { series, input.Length / series })));
        for (int i = 0; i < Layers.Count; i++)
        {
            current = Layers[i].Forward(current);
            activations[$"Layer_{i}_{Layers[i].GetType().Name}"] = current.Clone();
        }
        return activations;
    }

    #endregion

    #region Inference Methods

    /// <summary>
    /// Performs ONNX mode forecasting.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Uses the pretrained ONNX model for inference.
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
    /// <b>For Beginners:</b> For multi-step forecasting, we slide the window and
    /// add predicted values as new "history" for the next iteration.
    /// </para>
    /// </remarks>
    protected override Tensor<T> ShiftInputWithPredictions(Tensor<T> input, Tensor<T> predictions, int stepsUsed)
    {
        // For Lag-Llama, update lag features after shifting.
        var newInput = new Tensor<T>(input._shape);

        int featureSize = 1 + _lagIndices.Length; // value + lags
        int batchSize = input.Shape.Length > 1 ? input.Shape[0] : 1;
        int seqLen = input.Shape.Length > 1 ? input.Shape[1] : input.Length / featureSize;

        int steps = Math.Min(stepsUsed, seqLen);
        int shift = steps * featureSize;

        for (int b = 0; b < batchSize; b++)
        {
            int baseOffset = b * seqLen * featureSize;

            // Shift existing data
            for (int i = 0; i < (seqLen * featureSize) - shift; i++)
            {
                int srcIdx = baseOffset + i + shift;
                int dstIdx = baseOffset + i;
                if (srcIdx < input.Length && dstIdx < newInput.Length)
                {
                    newInput.Data.Span[dstIdx] = input.Data.Span[srcIdx];
                }
            }

            // Add predictions at the end (value feature only)
            for (int i = 0; i < steps; i++)
            {
                int predIdx = b * steps + i;
                int targetIdx = baseOffset + (seqLen - steps + i) * featureSize;
                if (predIdx < predictions.Length && targetIdx < newInput.Length)
                {
                    newInput.Data.Span[targetIdx] = predictions.Data.Span[predIdx];
                }
            }

            // Recompute lag features based on updated values
            for (int t = 0; t < seqLen; t++)
            {
                int valueIdx = baseOffset + t * featureSize;

                for (int l = 0; l < _lagIndices.Length; l++)
                {
                    int lag = _lagIndices[l];
                    int lagFeatureIdx = valueIdx + 1 + l;
                    int sourceStep = t - lag;

                    if (lagFeatureIdx >= newInput.Length)
                        continue;

                    if (sourceStep >= 0)
                    {
                        int sourceIdx = baseOffset + sourceStep * featureSize;
                        newInput.Data.Span[lagFeatureIdx] = newInput.Data.Span[sourceIdx];
                    }
                    else
                    {
                        newInput.Data.Span[lagFeatureIdx] = NumOps.Zero;
                    }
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
    /// <b>For Beginners:</b> Combines predictions from multiple iterations into one result.
    /// </para>
    /// </remarks>
    protected override Tensor<T> ConcatenatePredictions(List<Tensor<T>> predictions, int totalSteps)
    {
        var result = new Tensor<T>(new[] { totalSteps });

        int resultIdx = 0;
        int stepsAdded = 0;

        foreach (var pred in predictions)
        {
            int stepsToAdd = Math.Min(_forecastHorizon, totalSteps - stepsAdded);

            // Copies the leading min(stepsToAdd, pred.Length) values, bounded by the remaining room.
            int copyCount = Math.Min(Math.Min(stepsToAdd, pred.Length), totalSteps - resultIdx);
            if (copyCount > 0)
            {
                pred.Data.Span.Slice(0, copyCount).CopyTo(result.Data.Span.Slice(resultIdx, copyCount));
                resultIdx += copyCount;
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
    /// Disposes resources used by the Lag-Llama model.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Releases the ONNX session and other resources.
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

