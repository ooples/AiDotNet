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
[ResearchPaper("Lag-Llama: Towards Foundation Models for Probabilistic Time Series Forecasting", "https://arxiv.org/abs/2310.08278", Year = 2024, Authors = "Kashif Rasul, Arjun Ashok, Andrew Robert Williams, Arian Khorasani, George Adamopoulos, Rishika Bhatt, Sun Peng, Christof Henkel, Marine Chaput, Yuriy Ganin, Xuan Shi, Leo Siemens")]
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
    private readonly ILossFunction<T> _lossFunction;
    private readonly LagLlamaOptions<T> _options;

    private int _contextLength;
    private int _forecastHorizon;
    private int _hiddenDimension;
    private int _numLayers;
    private int _numHeads;
    private int _intermediateSize;

    // RevIN (reversible instance normalization, Kim et al. 2022) statistics.
    // Lag-Llama's RMSNorm blocks are scale-invariant, so without restoring the
    // input level the predicted location (mu) ignores the input's magnitude.
    [Scratch]
    private Vector<T> _revinMean = new Vector<T>(0);
    [Scratch]
    private Vector<T> _revinStd = new Vector<T>(0);
    private int[] _lagIndices;
    private double _dropout;
    private string _distributionOutput;
    private bool _useRoPE;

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
    ?? PaperOptimizerFactory.CreateFor<T, Tensor<T>, Tensor<T>>(this)
    ?? new AdamOptimizer<T, Tensor<T>, Tensor<T>>(this);
        _lossFunction = lossFunction ?? new MeanSquaredErrorLoss<T>();

        _contextLength = options.ContextLength;
        _forecastHorizon = options.ForecastHorizon;
        _hiddenDimension = options.HiddenDimension;
        _numLayers = options.NumLayers;
        _numHeads = options.NumHeads;
        _intermediateSize = options.IntermediateSize;
        _lagIndices = (int[])options.LagIndices.Clone();
        _dropout = options.DropoutRate;
        _distributionOutput = options.DistributionOutput;
        _useRoPE = options.UseRoPE;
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
    ?? PaperOptimizerFactory.CreateFor<T, Tensor<T>, Tensor<T>>(this)
    ?? new AdamOptimizer<T, Tensor<T>, Tensor<T>>(this);
        _lossFunction = lossFunction ?? new MeanSquaredErrorLoss<T>();

        _contextLength = options.ContextLength;
        _forecastHorizon = options.ForecastHorizon;
        _hiddenDimension = options.HiddenDimension;
        _numLayers = options.NumLayers;
        _numHeads = options.NumHeads;
        _intermediateSize = options.IntermediateSize;
        _lagIndices = (int[])options.LagIndices.Clone();
        _dropout = options.DropoutRate;
        _distributionOutput = options.DistributionOutput;
        _useRoPE = options.UseRoPE;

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

        // Validate distribution output - ExtractPointPredictions assumes 3 params per step (mu/sigma/nu)
        // for StudentT distribution. Other distributions require matching param count.
        var validDistributions = new[] { "StudentT", "Normal" };
        if (!string.IsNullOrEmpty(options.DistributionOutput) &&
            !validDistributions.Contains(options.DistributionOutput, StringComparer.OrdinalIgnoreCase))
        {
            errors.Add($"DistributionOutput must be one of: {string.Join(", ", validDistributions)}. Got: {options.DistributionOutput}");
        }

        // For StudentT (default), output should be 3 * ForecastHorizon (mu, sigma, nu per step)
        // For Normal, output should be 2 * ForecastHorizon (mu, sigma per step)
        // This validation ensures ExtractPointPredictions indexing is correct
        if (string.IsNullOrEmpty(options.DistributionOutput) ||
            string.Equals(options.DistributionOutput, "StudentT", StringComparison.OrdinalIgnoreCase))
        {
            // StudentT expected - requires 3 params per step (handled by default)
        }
        else if (string.Equals(options.DistributionOutput, "Normal", StringComparison.OrdinalIgnoreCase))
        {
            // Normal distribution - note: ExtractPointPredictions uses stride of 3,
            // so Normal would need separate handling or stride adjustment
            errors.Add("DistributionOutput 'Normal' requires 2 params per step but ExtractPointPredictions assumes 3 (StudentT). Use StudentT or adjust model output.");
        }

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
    /// <b>For Beginners:</b> In the LagLlama model, Predict produces predictions from input data. This is the main inference step of the LagLlama architecture.
    /// </para>
    /// </remarks>
    // The native core reads its input as ONE series, so a [B, L, F] batch is predicted row by row (#2915). An ONNX
    // graph gets the whole batch, as before: it declares its own batch axis, which may be a fixed size.
    protected override Tensor<T> PredictCore(Tensor<T> input)
        => _useNativeMode ? PredictEachRow(input, PredictSeries) : ForecastOnnx(input);

    private Tensor<T> PredictSeries(Tensor<T> input)
    {
        // Extract mu (point prediction) so Predict's output shape matches
        // ForwardNativeForTraining — that override slices mu tape-aware via
        // TensorSliceAxis, and the test harness pairs Train(input, Predict(input))
        // for loss, so both paths need the same [..., horizon] contract. Raw
        // distribution params [1, horizon, 3] would break the loss with
        // "Tensor shapes must match. Got [1, 8] and [1, 8, 12]".
        var distributionParams = InInferenceMode(() => ForecastNative(input));
        int paramsAxis = distributionParams.Rank - 1;
        var mu = Engine.TensorSliceAxis(distributionParams, axis: paramsAxis, index: 0);
        // RevIN reverse: restore mu to the input's per-instance level/scale.
        return DenormalizeForecast(mu);
    }

    /// <summary>
    /// Training-mode forward pass. Calls <c>Forward</c> directly (keeping
    /// training mode on for dropout / attention-mask randomness) and
    /// extracts the mu parameter using the tape-aware
    /// <c>Engine.TensorSliceAxis</c> instead of the
    /// <c>.Data.Span</c>-based <c>ExtractPointPredictions</c>.
    /// </summary>
    /// <remarks>
    /// <para>
    /// The default <see cref="FinancialModelBase{T}.ForwardNativeForTraining"/>
    /// would call <see cref="Forecast"/>, which on this model runs in
    /// inference mode through <c>ForecastNative</c> and then
    /// extracts mu via <c>distributionParams.Data.Span[…]</c> — a raw
    /// memory copy that's invisible to the gradient tape. With that path,
    /// gradients never reach <c>_distributionHead</c> or the transformer
    /// stack. Overriding here keeps training mode on and slices mu with
    /// a tape-tracked op so the head actually learns.
    /// </para>
    /// </remarks>
    protected override Tensor<T> ForwardNativeForTraining(Tensor<T> input)
    {
        var distributionParams = Forward(input);
        // mu is the first parameter per forecast step. The params axis is
        // always the last one — rank-2 for a single forecast window,
        // rank-3 once a batch dim is present. Slicing at that axis with
        // index 0 yields the [..., horizon] tensor the loss expects.
        int paramsAxis = distributionParams.Rank - 1;
        var mu = Engine.TensorSliceAxis(distributionParams, axis: paramsAxis, index: 0);
        // RevIN reverse on mu so training targets the input-scale location.
        return DenormalizeForecast(mu);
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
                { "UseRoPE", _useRoPE },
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
    /// <para>
    /// <b>For Beginners:</b> In the LagLlama model, Forecast produces predictions from input data. This is the main inference step of the LagLlama architecture.
    /// </para>
    /// </remarks>
    protected override Tensor<T> ForecastCore(Tensor<T> historicalData, double[]? quantiles)
    {
        // The native core treats its input as ONE series, so a [B, L, F] batch is forecast row by row: one forecast
        // per row, each equal to that row's forecast alone (#3004 item 5).
        if (_useNativeMode && historicalData is not null && historicalData.Rank == 3 && historicalData.Shape[0] > 1)
            return PredictEachRow(historicalData, row => ForecastCore(row, quantiles));

        var output = _useNativeMode ? ForecastNative(historicalData) : ForecastOnnx(historicalData);

        // The native parameters are in RevIN-normalized units; the reverse (location * std + mean, scale * std) maps
        // the point forecast and every quantile back to the input's units, as PredictSeries already did for the
        // point forecast (Forecast used to return normalized values, identical for x and 100 x + 50).
        if (quantiles is not null && quantiles.Length > 0)
        {
            var q = SampleQuantiles(output, quantiles);
            if (!_useNativeMode)
                return q;
            var withBatch = Engine.Reshape(q, new[] { 1, q.Length });
            return Engine.Reshape(DenormalizeForecast(withBatch), q._shape);
        }

        var point = ExtractPointPredictions(output);
        if (!_useNativeMode)
            return point;
        return Engine.Reshape(DenormalizeForecast(Engine.Reshape(point, new[] { 1, point.Length })), point._shape);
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
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the LagLlama model, ApplyInstanceNormalization performs a supporting step in the workflow. It keeps the LagLlama architecture pipeline consistent.
    /// </para>
    /// </remarks>
    public override Tensor<T> ApplyInstanceNormalization(Tensor<T> input)
        // RevIN forward (Kim et al. 2022), delegated to the shared tape-tracked helper. The previous
        // hand-rolled version accumulated mean/variance with scalar NumOps arithmetic and wrote the
        // output through result.Data.Span[...], which the autodiff tape cannot observe: the normalised
        // tensor came back as a LEAF, so no gradient could flow through the normalisation. RevIN is a
        // differentiable layer in the paper, not a preprocessing step.
        => NormalizeInstanceOnTape(input, DefaultRevInEpsilon, out _revinMean, out _revinStd);

    /// <summary>
    /// RevIN reverse step (Kim et al. 2022): restores each instance's mean/std to the
    /// predicted location (mu) so the point forecast is on the input's original scale.
    /// </summary>
    private Tensor<T> DenormalizeForecast(Tensor<T> forecast)
    {
        int batch = forecast.Shape.Length > 1 ? forecast.Shape[0] : 1;
        if (_revinMean.Length != batch || forecast.Length % batch != 0)
            return forecast;

        var meanT = new Tensor<T>(new[] { batch, 1 });
        var stdT = new Tensor<T>(new[] { batch, 1 });
        _revinMean.AsSpan().Slice(0, batch).CopyTo(meanT.Data.Span);
        _revinStd.AsSpan().Slice(0, batch).CopyTo(stdT.Data.Span);

        bool reshaped = forecast.Rank != 2;
        var work = reshaped ? Engine.Reshape(forecast, new[] { batch, forecast.Length / batch }) : forecast;
        var scaled = Engine.TensorMultiply(work, stdT);
        var shifted = Engine.TensorAdd(scaled, meanT);
        return reshaped ? Engine.Reshape(shifted, forecast._shape) : shifted;
    }

    /// <summary>
    /// Builds Lag-Llama's lag-feature representation (Rasul et al. 2024 §3.1): for
    /// each time step t the feature vector is [x_t, x_{t-lag_1}, …, x_{t-lag_L}],
    /// zero-padded where a lag reaches before the start of the series. Produces a
    /// rank-3 [1, contextLength, 1 + numLags] tensor for the per-token embedding.
    /// The input is a constant leaf (already RevIN-normalized), so the manual fill
    /// does not break the tape — the embedding records its own weight gradients.
    /// </summary>
    private Tensor<T> BuildLagFeatures(Tensor<T> series)
    {
        // One series per batch row: [batch, ctx, 1] or [batch, ctx] (a [ctx] or [ctx, 1] input is one series).
        // Treating the whole buffer as one series concatenated the rows of a batch into a single context.
        int batch = series.Rank == 3 ? series.Shape[0]
            : series.Rank == 2 && series.Shape[1] != 1 ? series.Shape[0]
            : 1;
        int ctx = series.Length / Math.Max(1, batch);
        int numLags = _lagIndices.Length;
        int featDim = 1 + numLags;
        var source = (series.IsContiguous ? series : series.Contiguous()).AsSpan();
        var result = new Tensor<T>(new[] { batch, ctx, featDim });
        var span = result.Data.Span;
        for (int b = 0; b < batch; b++)
        {
            int rowIn = b * ctx;
            int rowOut = b * ctx * featDim;
            for (int t = 0; t < ctx; t++)
            {
                int baseIdx = rowOut + t * featDim;
                span[baseIdx] = source[rowIn + t];
                for (int l = 0; l < numLags; l++)
                {
                    int src = t - _lagIndices[l];
                    span[baseIdx + 1 + l] = src >= 0 ? source[rowIn + src] : NumOps.Zero;
                }
            }
        }

        return result;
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

    /// <summary>
    /// Performs the forward pass through Lag-Llama.
    /// </summary>
    /// <param name="input">Input tensor with lag features.</param>
    /// <returns>Output tensor with distribution parameters.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> The Lag-Llama forward pass:
    ///
    /// <b>Step 1: Lag Feature Processing</b>
    /// - Input includes current values and lagged values
    /// - Embedded into hidden dimension
    ///
    /// <b>Step 2: Transformer Processing</b>
    /// - Multiple Llama-style blocks
    /// - Each block: RMSNorm → Attention → RMSNorm → FFN
    /// - Causal attention (only look at past)
    ///
    /// <b>Step 3: Distribution Output</b>
    /// - Final norm
    /// - Project to distribution parameters
    /// - For Student-t: outputs [mu, sigma, nu] for each forecast step
    /// </para>
    /// </remarks>
    private Tensor<T> Forward(Tensor<T> input)
    {
        if (!_useNativeMode)
            return ForecastOnnx(input);

        // RevIN forward: normalize so the RMSNorm-based blocks see a zero-mean
        // unit-std series; mu is restored to the input scale after slicing.
        var normalized = ApplyInstanceNormalization(input);

        // Lag-feature tokenization: [contextLength] → [1, contextLength, 1+numLags].
        // The embedding then projects each per-step lag vector to the model width.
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

        // Distribution output head → [1, forecastHorizon * 3]
        if (_distributionHead is not null)
            current = _distributionHead.Forward(current);

        // Reshape to [1, forecastHorizon, 3] (mu, sigma, nu per step) so Predict /
        // training can slice the location parameter on the last axis.
        if (current.Rank == 2 && current.Shape[1] == _forecastHorizon * 3)
            current = Engine.Reshape(current, new[] { current.Shape[0], _forecastHorizon, 3 });

        if (current.Rank == 3 && current.Shape[2] == 3)
            current = ConstrainDistributionParameters(current);

        return current;
    }

    /// <summary>
    /// Maps the head's raw outputs to valid distribution parameters, as GluonTS's <c>StudentTOutput</c> (used by
    /// Lag-Llama, Rasul et al. 2023): location as is, scale = softplus(raw) &gt; 0 and, for the Student-t,
    /// df = 2 + softplus(raw) &gt; 2. The raw head gave negative scales and df &lt;= 2, so a 2.5% quantile could
    /// lie above the 97.5% quantile (#3004).
    /// </summary>
    private Tensor<T> ConstrainDistributionParameters(Tensor<T> raw)
    {
        var mu = Engine.TensorSliceAxis(raw, 2, 0);
        var sigma = Engine.TensorAddScalar(Engine.Softplus(Engine.TensorSliceAxis(raw, 2, 1)), NumOps.FromDouble(1e-6));
        var third = Engine.TensorSliceAxis(raw, 2, 2);
        var nu = IsStudentT
            ? Engine.TensorAddScalar(Engine.Softplus(third), NumOps.FromDouble(2.0))
            : third;
        return Engine.TensorStack(new[] { mu, sigma, nu }, 2);
    }

    private bool IsStudentT => string.IsNullOrEmpty(_distributionOutput) ||
        string.Equals(_distributionOutput, "StudentT", StringComparison.OrdinalIgnoreCase);

    /// <inheritdoc/>
    /// <remarks>
    /// Lag-Llama trains on the negative log-likelihood of its distribution head (Rasul et al. 2023), so the scale
    /// and the degrees of freedom are learned too. The default regression loss read the location only and left
    /// them untrained.
    /// </remarks>
    protected override IReadOnlyList<Training.TrainingObjective<T>>? DefineTrainingObjectives(Tensor<T> input, Tensor<T> target)
    {
        if (!_useNativeMode)
            return base.DefineTrainingObjectives(input, target);

        return new[]
        {
            new Training.TrainingObjective<T>(
                new[] { input, target },
                data => NegativeLogLikelihood(Forward(data[0]), data[1]))
            {
                Parameters = () => Training.TapeTrainingStep<T>.CollectParameters(Layers),
            },
        };
    }

    /// <summary>
    /// Mean negative log-likelihood of the target under the head's distribution, in the RevIN-normalized domain the
    /// parameters live in (the normalization only adds a constant log std):
    /// Student-t: lgamma(nu/2) - lgamma((nu+1)/2) + 0.5 log(pi nu) + log sigma + (nu+1)/2 log(1 + z^2/nu);
    /// Normal: 0.5 log(2 pi) + log sigma + z^2 / 2, with z = (y - mu) / sigma.
    /// </summary>
    private Tensor<T> NegativeLogLikelihood(Tensor<T> parameters, Tensor<T> target)
    {
        int batch = parameters.Shape[0];
        if (target.Length != batch * _forecastHorizon)
            throw new ArgumentException(
                $"LagLlama expects {_forecastHorizon} target values per series; got {target.Length} for {batch} series.",
                nameof(target));

        var y = Engine.Reshape(target.IsContiguous ? target : target.Contiguous(), new[] { batch, _forecastHorizon });
        if (_revinMean.Length == batch && _revinStd.Length == batch)
        {
            var meanT = new Tensor<T>(new[] { batch, 1 });
            var stdT = new Tensor<T>(new[] { batch, 1 });
            _revinMean.AsSpan().Slice(0, batch).CopyTo(meanT.Data.Span);
            _revinStd.AsSpan().Slice(0, batch).CopyTo(stdT.Data.Span);
            y = Engine.TensorDivide(Engine.TensorSubtract(y, meanT), stdT);
        }

        var mu = Engine.TensorSliceAxis(parameters, 2, 0);
        var sigma = Engine.TensorSliceAxis(parameters, 2, 1);
        var z = Engine.TensorDivide(Engine.TensorSubtract(y, mu), sigma);
        var zSquared = Engine.TensorMultiply(z, z);
        Tensor<T> nll;
        if (IsStudentT)
        {
            var nu = Engine.TensorSliceAxis(parameters, 2, 2);
            var halfNu = Engine.TensorMultiplyScalar(nu, NumOps.FromDouble(0.5));
            var halfNuPlusHalf = Engine.TensorAddScalar(halfNu, NumOps.FromDouble(0.5));
            nll = Engine.TensorSubtract(Engine.TensorLgamma(halfNu), Engine.TensorLgamma(halfNuPlusHalf));
            nll = Engine.TensorAdd(nll, Engine.TensorMultiplyScalar(Engine.TensorLog(nu), NumOps.FromDouble(0.5)));
            nll = Engine.TensorAddScalar(nll, NumOps.FromDouble(0.5 * Math.Log(Math.PI)));
            nll = Engine.TensorAdd(nll, Engine.TensorLog(sigma));
            nll = Engine.TensorAdd(nll, Engine.TensorMultiply(halfNuPlusHalf, Engine.TensorLog1p(Engine.TensorDivide(zSquared, nu))));
        }
        else
        {
            nll = Engine.TensorAdd(Engine.TensorLog(sigma), Engine.TensorMultiplyScalar(zSquared, NumOps.FromDouble(0.5)));
            nll = Engine.TensorAddScalar(nll, NumOps.FromDouble(0.5 * Math.Log(2 * Math.PI)));
        }

        return Engine.ReduceMean(Engine.Reshape(nll, new[] { batch * _forecastHorizon }), new[] { 0 }, keepDims: false);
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
        var current = BuildLagFeatures(ApplyInstanceNormalization(input));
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
    /// Performs native mode forecasting.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Uses the neural network layers to produce probabilistic forecasts.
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

    #region Distribution Processing

    /// <summary>
    /// Extracts point predictions (means) from distribution parameters.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> The model outputs distribution parameters.
    /// For point predictions, we extract the mean (mu) parameter.
    /// For Student-t: output is [mu1, sigma1, nu1, mu2, sigma2, nu2, ...]
    /// </para>
    /// </remarks>
    private Tensor<T> ExtractPointPredictions(Tensor<T> distributionParams)
    {
        // Output format: [mu, sigma, nu] repeated for each forecast step (3 params per step)
        // Extract just the mu values (every 3rd value starting at index 0)
        // Preserve batch dimension if present to avoid downstream misindexing

        int paramsPerStep = 3; // mu, sigma, nu for StudentT
        int rank = distributionParams.Shape.Length;
        int batchSize;
        int totalParams;

        if (rank == 1)
        {
            // 1D: [totalParams] - single sample, no batch dimension
            batchSize = 1;
            totalParams = distributionParams.Shape[0];
        }
        else if (rank == 2)
        {
            // 2D: [batchSize, totalParams] - batched distribution params
            batchSize = distributionParams.Shape[0];
            totalParams = distributionParams.Shape[1];
        }
        else if (rank == 3)
        {
            // 3D: [batchSize, forecastHorizon, paramsPerStep]
            batchSize = distributionParams.Shape[0];
            // In this case, mu is at index 0 of the last dimension
            var result3D = new Tensor<T>(new[] { batchSize, _forecastHorizon });
            for (int b = 0; b < batchSize; b++)
            {
                for (int i = 0; i < _forecastHorizon && i < distributionParams.Shape[1]; i++)
                {
                    int srcIdx = b * distributionParams.Shape[1] * distributionParams.Shape[2] + i * distributionParams.Shape[2];
                    result3D.Data.Span[b * _forecastHorizon + i] = distributionParams.Data.Span[srcIdx];
                }
            }
            return result3D;
        }
        else
        {
            // Fallback for other ranks - treat as 1D
            batchSize = 1;
            totalParams = distributionParams.Length;
        }

        // For 1D/2D cases: extract mu values with batch preservation
        var result = new Tensor<T>(batchSize == 1 ? new[] { _forecastHorizon } : new[] { batchSize, _forecastHorizon });

        for (int b = 0; b < batchSize; b++)
        {
            int batchOffset = b * (paramsPerStep * _forecastHorizon);
            for (int i = 0; i < _forecastHorizon; i++)
            {
                int srcIdx = batchOffset + i * paramsPerStep; // mu is at positions 0, 3, 6, ...
                int dstIdx = b * _forecastHorizon + i;
                if (srcIdx < distributionParams.Length && dstIdx < result.Length)
                {
                    result.Data.Span[dstIdx] = distributionParams.Data.Span[srcIdx];
                }
            }
        }

        return result;
    }

    /// <summary>
    /// Samples quantiles from the predicted distribution.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Given distribution parameters and desired quantiles,
    /// compute the values at those quantiles. For example, quantile 0.5 gives the median,
    /// and [0.1, 0.9] gives a 80% prediction interval.
    /// </para>
    /// </remarks>
    private Tensor<T> SampleQuantiles(Tensor<T> distributionParams, double[] quantiles)
    {
        // Determine batch size from distribution parameters
        int paramsPerStep = 3; // mu, sigma, nu for Student-t (or mu, sigma for Normal)
        int totalParams = distributionParams.Length;
        int expectedParamsPerBatch = paramsPerStep * _forecastHorizon;
        int batchSize = Math.Max(1, totalParams / expectedParamsPerBatch);

        // Create batch-aware result tensor
        var result = new Tensor<T>(batchSize == 1
            ? new[] { _forecastHorizon, quantiles.Length }
            : new[] { batchSize, _forecastHorizon, quantiles.Length });

        var pointPreds = ExtractPointPredictions(distributionParams);

        bool isStudentT = string.IsNullOrEmpty(_distributionOutput) ||
                          string.Equals(_distributionOutput, "StudentT", StringComparison.OrdinalIgnoreCase);
        bool isNormal = string.Equals(_distributionOutput, "Normal", StringComparison.OrdinalIgnoreCase);

        for (int b = 0; b < batchSize; b++)
        {
            int batchOffset = b * expectedParamsPerBatch;
            int pointBatchOffset = b * _forecastHorizon;

            for (int q = 0; q < quantiles.Length; q++)
            {
                double quantile = quantiles[q];

                for (int i = 0; i < _forecastHorizon; i++)
                {
                    // Extract mu (mean) for this step
                    int muIdx = pointBatchOffset + i;
                    T mu = muIdx < pointPreds.Length ? pointPreds.Data.Span[muIdx] : NumOps.Zero;

                    // Extract sigma (scale) for this step (index 1 in each 3-param group)
                    int sigmaIdx = batchOffset + i * paramsPerStep + 1;
                    T sigma = sigmaIdx < distributionParams.Length
                        ? distributionParams.Data.Span[sigmaIdx]
                        : NumOps.FromDouble(1.0);

                double adjustmentFactor;

                if (isStudentT)
                {
                    // Extract nu (degrees of freedom) for this step (index 2 in each 3-param group)
                    int nuIdx = batchOffset + i * paramsPerStep + 2;
                    double nu = nuIdx < distributionParams.Length
                        ? NumOps.ToDouble(distributionParams.Data.Span[nuIdx])
                        : 3.0; // Default nu = 3 for heavy tails

                    // Exact Student-t quantile t.ppf(q, nu) (scipy.stats.t.ppf). The former z_q sqrt(nu / (nu - 2))
                    // rescaled by the t's standard deviation, which is not a quantile: at nu = 1 the 97.5% value
                    // was 1.96 instead of 12.706 (coverage 0.85).
                    adjustmentFactor = StudentTQuantile(quantile, nu);
                }
                else if (isNormal)
                {
                    // Normal distribution: use standard inverse normal (z-score)
                    adjustmentFactor = ApproximateInverseNormal(quantile);
                }
                else
                {
                    // Unsupported distribution - throw clear error
                    throw new NotSupportedException(
                        $"SampleQuantiles does not support distribution type '{_distributionOutput}'. " +
                        $"Supported types are: StudentT, Normal. For StudentT, nu (degrees of freedom) " +
                        $"is expected at index 2 of each 3-param group in distributionParams.");
                }

                    // quantile_value = mu + adjustment * sigma
                    T adjustment = NumOps.Multiply(sigma, NumOps.FromDouble(adjustmentFactor));

                    // Batch-aware output index
                    int outIdx = batchSize == 1
                        ? i * quantiles.Length + q
                        : b * _forecastHorizon * quantiles.Length + i * quantiles.Length + q;
                    if (outIdx < result.Length)
                        result.Data.Span[outIdx] = NumOps.Add(mu, adjustment);
                }
            }
        }

        return result;
    }

    /// <summary>
    /// Approximates the inverse standard normal CDF.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Converts a probability (like 0.95) to a z-score (like 1.645).
    /// This is a simplified approximation; full implementation would use proper quantile function.
    /// </para>
    /// </remarks>
    /// <summary>
    /// The quantile t with P(T &lt;= t) = p of Student's t with <paramref name="nu"/> degrees of freedom, by bisection
    /// on the exact CDF (regularized incomplete beta); symmetric about 0.
    /// </summary>
    internal static double StudentTQuantile(double p, double nu)
    {
        if (double.IsNaN(p) || p <= 0) return double.NegativeInfinity;
        if (p >= 1) return double.PositiveInfinity;
        if (p == 0.5) return 0.0;
        if (p < 0.5) return -StudentTQuantile(1 - p, nu);

        var distribution = new AiDotNet.Distributions.StudentTDistribution<double>(nu);
        double lo = 0;
        double hi = 1;
        while (distribution.Cdf(hi) < p && hi < 1e300)
        {
            lo = hi;
            hi *= 2;
        }

        for (int i = 0; i < 400 && hi - lo > 1e-14 * hi; i++)
        {
            double mid = 0.5 * (lo + hi);
            if (distribution.Cdf(mid) < p)
                lo = mid;
            else
                hi = mid;
        }

        return 0.5 * (lo + hi);
    }

    private static double ApproximateInverseNormal(double p)
    {
        // Rational approximation for inverse normal (Abramowitz and Stegun)
        if (p <= 0) return double.NegativeInfinity;
        if (p >= 1) return double.PositiveInfinity;
        if (p == 0.5) return 0;

        double t = p < 0.5 ? Math.Sqrt(-2 * Math.Log(p)) : Math.Sqrt(-2 * Math.Log(1 - p));
        double c0 = 2.515517, c1 = 0.802853, c2 = 0.010328;
        double d1 = 1.432788, d2 = 0.189269, d3 = 0.001308;

        double z = t - (c0 + c1 * t + c2 * t * t) / (1 + d1 * t + d2 * t * t + d3 * t * t * t);

        return p < 0.5 ? -z : z;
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

