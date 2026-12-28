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
/// TimesNet (Temporal 2D-Variation Modeling) neural network for time series analysis.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (typically float or double).</typeparam>
/// <remarks>
/// <para>
/// TimesNet transforms 1D time series into 2D tensors based on automatically discovered
/// periods, then applies 2D convolutions to capture both intra-period and inter-period
/// variations. This approach is particularly effective for time series with multiple
/// periodic patterns.
/// </para>
/// <para>
/// <b>For Beginners:</b> TimesNet thinks about time series data like a calendar:
/// - Instead of just seeing days in a row (1D), it arranges them into weeks and months (2D)
/// - This makes it easy to see patterns like "every Monday sales drop" or "end of month peaks"
/// - It automatically discovers what time scales matter most (daily, weekly, quarterly, etc.)
///
/// Key innovations:
/// - <b>Period Discovery:</b> Uses FFT to automatically find dominant periods
/// - <b>2D Transformation:</b> Reshapes 1D time series into 2D based on periods
/// - <b>Inception Module:</b> Multi-scale convolutions capture patterns at different granularities
/// </para>
/// <para>
/// <b>Reference:</b> Wu et al., "TimesNet: Temporal 2D-Variation Modeling for General
/// Time Series Analysis", ICLR 2023. https://arxiv.org/abs/2210.02186
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Create a TimesNet for time series analysis with 2D temporal variation modeling
/// // Transforms 1D series into 2D based on discovered periods, then applies 2D convolutions
/// var architecture = new NeuralNetworkArchitecture&lt;double&gt;(
///     inputType: InputType.OneDimensional,
///     taskType: NeuralNetworkTaskType.Regression,
///     inputSize: 7, outputSize: 7); // 7 series in, the same 7 series forecast 24 steps ahead
///
/// // Training mode with FFT-based period discovery and inception convolutions
/// var model = new TimesNet&lt;double&gt;(architecture);
///
/// // ONNX inference mode with pre-trained model
/// var onnxModel = new TimesNet&lt;double&gt;(architecture, "timesnet_electricity.onnx");
/// </code>
/// </example>
[ModelDomain(ModelDomain.Finance)]
[ModelDomain(ModelDomain.TimeSeries)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelCategory(ModelCategory.ConvolutionalNetwork)]
[ModelTask(ModelTask.Forecasting)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("TimesNet: Temporal 2D-Variation Modeling for General Time Series Analysis", "https://arxiv.org/abs/2210.02186", Year = 2023, Authors = "Haixu Wu, Tengge Hu, Yong Liu, Hang Zhou, Jianmin Wang, Mingsheng Long")]
[PaperOptimizer(OptimizerKind.Adam, Beta1 = 0.9, Beta2 = 0.999, LearningRate = 1e-4, ReferenceBatchSize = 32,
                Schedule = LearningRateSchedulerType.MultiStep, Milestones = [2, 3, 4, 5, 6, 7, 8, 9], DecayRate = 0.5,
                ScheduleStepMode = SchedulerStepMode.StepPerEpoch, MaxGradientNorm = 0,
                Provenance = RecipeProvenance.PerDataset,
                Source = "Wu et al. 2023, Table 7: Adam with (beta1, beta2) of (0.9, 0.999) and, for long-term forecasting, a rate of 1e-4 and batches of 32 over 10 epochs; other tasks have other rates. The official code (thuml/Time-Series-Library utils/tools.py, lradj 'type1') halves the rate from the third epoch on and does not clip gradients.")]
public partial class TimesNet<T> : ForecastingModelBase<T>
{
    #region Execution Mode

    /// <summary>
    /// Indicates whether this network uses native layers (true) or ONNX model (false).
    /// </summary>
    private readonly bool _useNativeMode;

    #endregion

    
    #region Native Mode Fields

    /// <summary>
    /// Embedding layer for projecting input features.
    /// </summary>
    private ILayer<T>? _embeddingLayer;

    /// <summary>
    /// Dropout applied to the embedding.
    /// </summary>
    private ILayer<T>? _embeddingDropout;

    /// <summary>
    /// The time-axis projection seq_len -> seq_len + pred_len (the reference's <c>predict_linear</c>).
    /// </summary>
    private ILayer<T>? _predictLinear;

    /// <summary>
    /// Per TimesBlock, the first Inception block's kernels (d_model -> d_ff), averaged.
    /// </summary>
    private readonly List<List<ILayer<T>>> _inceptionUp = [];

    /// <summary>
    /// Per TimesBlock, the second Inception block's kernels (d_ff -> d_model), averaged.
    /// </summary>
    private readonly List<List<ILayer<T>>> _inceptionDown = [];

    /// <summary>
    /// Layer normalization applied to each TimesBlock's output.
    /// </summary>
    private readonly List<ILayer<T>> _normLayers = [];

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
    private readonly TimesNetOptions<T> _options;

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
    /// The feedforward network dimension.
    /// </summary>
    private int _feedForwardDimension;

    /// <summary>
    /// Number of TimesBlock layers.
    /// </summary>
    private int _numLayers;

    /// <summary>
    /// Number of dominant periods to discover.
    /// </summary>
    private int _topK;

    /// <summary>
    /// Convolution kernel size.
    /// </summary>
    private int _convKernelSize;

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
    public override int PatchSize => 1; // TimesNet doesn't use patching in the traditional sense

    /// <inheritdoc/>
    public override int Stride => 1;

    /// <inheritdoc/>
    public override bool IsChannelIndependent => false; // TimesNet processes all channels together

    /// <inheritdoc/>
    public override bool UseNativeMode => _useNativeMode;

    #endregion

    #region Constructors

    /// <summary>
    /// Creates a TimesNet network using pretrained ONNX model.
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
    public TimesNet(
        NeuralNetworkArchitecture<T> architecture,
        string onnxModelPath,
        TimesNetOptions<T>? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null)
        : base(architecture, lossFunction ?? options?.LossFunction ?? new MeanSquaredErrorLoss<T>(), 1.0)
    {
        if (string.IsNullOrWhiteSpace(onnxModelPath))
            throw new ArgumentException("ONNX model path cannot be null or empty.", nameof(onnxModelPath));
        if (!File.Exists(onnxModelPath))
            throw new FileNotFoundException($"ONNX model not found: {onnxModelPath}");

        options ??= new TimesNetOptions<T>();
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
        _modelDimension = options.ModelDimension;
        _feedForwardDimension = options.FeedForwardDimension;
        _numLayers = options.NumLayers;
        _topK = options.TopK;
        _convKernelSize = options.ConvKernelSize;
        _dropout = options.Dropout;
        _useInstanceNormalization = options.UseInstanceNormalization;
    }

    /// <summary>
    /// Creates a TimesNet network in native mode for training from scratch.
    /// </summary>
    /// <param name="architecture">The neural network architecture configuration.</param>
    /// <param name="options">Configuration options for the model.</param>
    /// <param name="optimizer">Optional optimizer.</param>
    /// <param name="lossFunction">Optional loss function.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Use this constructor to train a new TimesNet model from scratch.
    /// TimesNet excels at:
    /// - Capturing periodic patterns (daily, weekly, monthly cycles)
    /// - General time series tasks (forecasting, classification, anomaly detection)
    /// - Learning multi-scale temporal variations
    /// </para>
    /// </remarks>
    public TimesNet(
        NeuralNetworkArchitecture<T> architecture,
        TimesNetOptions<T>? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null)
        : base(architecture, lossFunction ?? options?.LossFunction ?? new MeanSquaredErrorLoss<T>(), 1.0)
    {
        options ??= new TimesNetOptions<T>();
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
        _modelDimension = options.ModelDimension;
        _feedForwardDimension = options.FeedForwardDimension;
        _numLayers = options.NumLayers;
        _topK = options.TopK;
        _convKernelSize = options.ConvKernelSize;
        _dropout = options.Dropout;
        _useInstanceNormalization = options.UseInstanceNormalization;

        InitializeLayers();
    }

    #endregion

    #region Initialization

    /// <summary>
    /// Initializes the neural network layers for TimesNet.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> TimesNet has several specialized components:
    /// </para>
    /// <para>
    /// <list type="number">
    /// <item><b>Embedding:</b> Projects input features to model dimension</item>
    /// <item><b>TimesBlock:</b> Discovers periods and applies 2D convolutions</item>
    /// <item><b>Layer Normalization:</b> Stabilizes training</item>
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
            // Custom layers replace the defaults one for one, so the forward can find them.
            ExtractLayerReferences();
        }
        else if (_useNativeMode)
        {
            Layers.Add(new TimesNetwork<T>(_sequenceLength, _predictionHorizon, _numFeatures, _modelDimension,
                _feedForwardDimension, _numLayers, _topK, (_convKernelSize + 1) / 2, _dropout));
        }
    }

    /// <summary>
    /// Opts out of the base linear lazy-shape pre-resolution, as TSMixer does. The walk runs
    /// <see cref="NeuralNetworkBase{T}.Layers"/> in order without the transposes and folds of <see cref="Forward"/>:
    /// it would bind the predict-linear Dense (which reads the TIME axis of a transpose) to the model dimension and
    /// the Inception convolutions to a [B, S, C] tensor. Every layer resolves on the first real forward instead.
    /// </summary>
    protected override int[]? TryGetArchitectureInputShape() => null;

    /// <summary>
    /// Extracts references to specific layers from the layer collection.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> TimesNet has multiple types of layers that need
    /// to be accessed during the forward pass. This organizes them for efficient access.
    /// </para>
    /// </remarks>
    private void ExtractLayerReferences()
    {
        // Layout of LayerHelper.CreateDefaultTimesNetLayers: embedding, embedding dropout, predict-linear,
        // then per block numKernels up-convs, numKernels down-convs and a norm, then the output projection.
        int numKernels = (_convKernelSize + 1) / 2;
        int expected = 3 + _numLayers * (2 * numKernels + 1) + 1;
        if (Layers.Count != expected)
        {
            throw new InvalidOperationException(
                $"TimesNet expected {expected} default layers for {_numLayers} block(s) of {numKernels} Inception kernel(s), " +
                $"but has {Layers.Count}.");
        }

        _inceptionUp.Clear();
        _inceptionDown.Clear();
        _normLayers.Clear();
        int idx = 0;
        _embeddingLayer = Layers[idx++];
        _embeddingDropout = Layers[idx++];
        _predictLinear = Layers[idx++];

        for (int i = 0; i < _numLayers; i++)
        {
            _inceptionUp.Add(Layers.GetRange(idx, numKernels));
            idx += numKernels;
            _inceptionDown.Add(Layers.GetRange(idx, numKernels));
            idx += numKernels;
            _normLayers.Add(Layers[idx++]);
        }

        _outputProjection = Layers[idx];
    }

    /// <summary>
    /// Validates that custom layers meet TimesNet's architectural requirements.
    /// </summary>
    /// <param name="layers">The list of custom layers to validate.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> TimesNet requires minimum layers for embedding,
    /// convolution processing, and output projection.
    /// </para>
    /// </remarks>
    protected override void ValidateCustomLayers(List<ILayer<T>> layers)
    {
        base.ValidateCustomLayers(layers);
        if (layers.Count < 4)
        {
            throw new ArgumentException(
                "TimesNet requires at least 4 layers: embedding, embedding dropout, predict-linear and output projection, " +
                "with each TimesBlock's Inception kernels and norm between the last two.",
                nameof(layers));
        }
    }

    #endregion

    #region NeuralNetworkBase Overrides

    /// <inheritdoc/>
    public override bool SupportsTraining => _useNativeMode;

    /// <summary>The default network; null with custom layers and in a model saved before it followed the reference.</summary>
    private TimesNetwork<T>? ReferenceNetwork => Layers.Count == 1 ? Layers[0] as TimesNetwork<T> : null;

    /// <summary>Every step folds the series by the periods of its own batch, so no compiled plan fits the next step.</summary>
    protected override bool SupportsFusedCompiledTraining => false;

    // Predict and the training forward are deliberately NOT overridden. The base routes Predict through Forecast and the
    // training forward through ForecastChecked, so all three reach ForecastCore and share its RevIN normalization: the
    // network always sees normalized input and its output is always compared and returned in the de-normalized space.
    // The previous overrides skipped RevIN, so the network trained on raw-scale input and Forecast fed it normalized input.

    /// <summary>
    /// Propagates training mode to every layer. The base class only flips
    /// the network-level flag, so DropoutLayer stays at its default
    /// <c>IsTrainingMode = true</c> and continues firing during
    /// <see cref="Predict"/>. That breaks determinism invariants
    /// (<c>Predict_ShouldBeDeterministic</c>, <c>Clone_ShouldProduceIdenticalOutput</c>)
    /// because each call samples a fresh dropout mask.
    /// </summary>
    public override void SetTrainingMode(bool isTraining)
    {
        base.SetTrainingMode(isTraining);
        foreach (var layer in Layers)
            layer.SetTrainingMode(isTraining);
    }

    /// <summary>
    /// Captures named activations along TimesNet's actual forward path. The
    /// base implementation just iterates <c>Layers</c> linearly, which fails
    /// for TimesNet because the conv blocks expect NCHW (rank-4) but follow
    /// a Dense embedding that emits [B, S, C] (rank-3). Per Wu et al. 2023
    /// §3.2 the conv input is built by transpose+reshape inside the block,
    /// so we replay that here.
    /// </summary>
    public override Dictionary<string, Tensor<T>> GetNamedLayerActivations(Tensor<T> input)
    {
        if (ReferenceNetwork is not null) return ObservedLayerActivations(input);
        var activations = new Dictionary<string, Tensor<T>>();
        Forward(PromoteToSeriesBatch(input), activations);
        return activations;
    }

    // UpdateParameters was an empty override, silently dropping every restore. The base
    // distributes the vector over the declared enumeration.
    /// <inheritdoc/>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the TimesNet model, GetModelMetadata performs a supporting step in the workflow. It keeps the TimesNet architecture pipeline consistent.
    /// </para>
    /// </remarks>
    public override ModelMetadata<T> GetModelMetadata()
    {
        return new ModelMetadata<T>
        {
            AdditionalInfo = new Dictionary<string, object>
            {
                { "NetworkType", "TimesNet" },
                { "SequenceLength", _sequenceLength },
                { "PredictionHorizon", _predictionHorizon },
                { "ModelDimension", _modelDimension },
                { "NumLayers", _numLayers },
                { "TopK", _topK },
                { "ConvKernelSize", _convKernelSize },
                { "UseNativeMode", _useNativeMode },
                { "ParameterCount", GetParameterCount() }
            },
            ModelDataProvider = () => _useNativeMode ? this.Serialize() : Array.Empty<byte>()
        };
    }

    /// <summary>
    /// Writes TimesNet-specific configuration during serialization.
    /// </summary>
    /// <param name="writer">Binary writer for output.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This saves TimesNet settings like model dimension and TopK
    /// to a file so the model can be loaded later with the same configuration.
    /// </para>
    /// </remarks>


    /// <summary>
    /// Reads TimesNet-specific configuration during deserialization.
    /// </summary>
    /// <param name="reader">Binary reader for input.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This reads back TimesNet settings when loading a saved model
    /// and restores the model configuration.
    /// </para>
    /// </remarks>


    #endregion

    #region IForecastingModel Implementation

    /// <inheritdoc/>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the TimesNet model, Forecast produces predictions from input data. This is the main inference step of the TimesNet architecture.
    /// </para>
    /// </remarks>
    protected override Tensor<T> ForecastCore(Tensor<T> historicalData, double[]? quantiles)
    {
        // The single normalization path: Predict (through Forecast), Forecast and the training forward (through
        // ForecastChecked) all arrive here, so the network always sees RevIN-normalized input and returns, and is
        // trained in, the de-normalized output space (Kim et al. 2022; the reference TimesNet forecast path).
        historicalData = PromoteToSeriesBatch(historicalData);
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
    /// <b>For Beginners:</b> In the TimesNet model, AutoregressiveForecast produces predictions from input data. This is the main inference step of the TimesNet architecture.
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
    /// <b>For Beginners:</b> In the TimesNet model, ApplyInstanceNormalization performs a supporting step in the workflow. It keeps the TimesNet architecture pipeline consistent.
    /// </para>
    /// </remarks>
    public override Tensor<T> ApplyInstanceNormalization(Tensor<T> input)
    {
        return ApplyRevIN(input, normalize: true);
    }

    /// <inheritdoc/>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the TimesNet model, GetFinancialMetrics calculates evaluation metrics. This summarizes how the TimesNet architecture is performing.
    /// </para>
    /// </remarks>
    public override Dictionary<string, T> GetFinancialMetrics()
    {
        return new Dictionary<string, T>
        {
            ["SequenceLength"] = NumOps.FromDouble(_sequenceLength),
            ["PredictionHorizon"] = NumOps.FromDouble(_predictionHorizon),
            ["ModelDimension"] = NumOps.FromDouble(_modelDimension),
            ["NumLayers"] = NumOps.FromDouble(_numLayers),
            ["TopK"] = NumOps.FromDouble(_topK),
            ["ConvKernelSize"] = NumOps.FromDouble(_convKernelSize)
        };
    }

    #endregion

    #region Forward/Backward Pass

    /// <summary>
    /// Performs the forward pass through the TimesNet network.
    /// </summary>
    /// <param name="input">Input tensor of shape [batch, sequence_length, features].</param>
    /// <returns>Output tensor of shape [batch, prediction_horizon, features].</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> The TimesNet forward pass has several stages:
    /// 1. Embedding: Project input to model dimension
    /// 2. TimesBlocks (repeated): Apply 2D convolutions after period-based reshaping
    /// 3. Layer Normalization: Stabilize outputs
    /// 4. Output Projection: Generate predictions
    /// </para>
    /// </remarks>
    private Tensor<T> Forward(Tensor<T> input, Dictionary<string, Tensor<T>>? activations = null)
    {
        // A chain of layers: a custom one, or that of a model saved before the network followed the reference, which
        // loading puts in place of the constructor's.
        if (Layers.Count > 1 && !ReferenceEquals(_embeddingLayer, Layers[0])) ExtractLayerReferences();
        if (_embeddingLayer is null || _embeddingDropout is null || _predictLinear is null || _outputProjection is null)
        {
            throw new InvalidOperationException(
                "TimesNet's layers are not initialized. Custom layers must follow the CreateDefaultTimesNetLayers layout.");
        }

        int layerIdx = 0;
        void Record(ILayer<T> layer, Tensor<T> value)
        {
            if (activations is not null)
                activations[$"Layer_{layerIdx++}_{layer.GetType().Name}"] = value.Clone();
        }

        // Per Wu et al. 2023, TimesNet operates on [batch, sequence_length, features].
        var current = PromoteToSeriesBatch(input);

        // Token embedding and its dropout: [B, L, C] -> [B, L, d_model].
        current = _embeddingLayer.Forward(current);
        Record(_embeddingLayer, current);
        current = _embeddingDropout.Forward(current);
        Record(_embeddingDropout, current);

        // predict_linear over the TIME axis (the reference forecast path): [B, L, D] -> [B, D, L] -> [B, D, L + H]
        // -> [B, L + H, D], so the TimesBlocks model a series that already spans the forecast window.
        var extended = _predictLinear.Forward(Engine.TensorPermute(current, new[] { 0, 2, 1 }));
        Record(_predictLinear, extended);
        current = Engine.Reshape(
            Engine.TensorPermute(extended, new[] { 0, 2, 1 }),
            new[] { extended.Shape[0], extended.Shape[2], extended.Shape[1] });

        Action<ILayer<T>, Tensor<T>>? recorder = activations is null ? null : new Action<ILayer<T>, Tensor<T>>(Record);
        for (int i = 0; i < _normLayers.Count; i++)
        {
            current = TimesBlock(current, _inceptionUp[i], _inceptionDown[i], recorder);
            current = _normLayers[i].Forward(current);
            Record(_normLayers[i], current);
        }

        // Output projection d_model -> c_out at every step, then the last pred_len steps (AdjustToPredictionHorizon).
        current = _outputProjection.Forward(current);
        Record(_outputProjection, current);

        return AdjustToPredictionHorizon(current);
    }

    /// <summary>
    /// One TimesBlock (Wu et al. 2023, section 3.2; Time-Series-Library <c>TimesBlock</c>).
    /// </summary>
    /// <param name="x">The block input, [B, T, d_model].</param>
    /// <param name="up">The first Inception block's kernels (d_model -> d_ff).</param>
    /// <param name="down">The second Inception block's kernels (d_ff -> d_model).</param>
    /// <param name="record">Receives each kernel's output for the first period, when capturing activations.</param>
    /// <returns>The block output, [B, T, d_model].</returns>
    /// <remarks>
    /// The top-k frequencies of the batch- and channel-averaged amplitude spectrum give the periods T / f
    /// (<c>FFT_for_Period</c>). For each period the series is zero-padded to a whole number of periods, folded
    /// into a [B, d_model, T / p, p] image, passed through Inception -> GELU -> Inception and unfolded; the k
    /// results are summed with weights softmax(amplitude of each sample at those frequencies), and the input is
    /// added back. Choosing the frequencies is an index selection with no gradient, as in the reference; the
    /// convolutions, the folding and the amplitude weights stay on the tape.
    /// </remarks>
    private Tensor<T> TimesBlock(Tensor<T> x, List<ILayer<T>> up, List<ILayer<T>> down, Action<ILayer<T>, Tensor<T>>? record)
    {
        int batch = x.Shape[0];
        int length = x.Shape[1];
        int channels = x.Shape[2];

        var values = new float[x.Length];
        NumOps.ToFloatSpan(x.Contiguous().AsSpan().Slice(0, x.Length), values);
        int[] frequencies = TopFrequencies(values, batch, length, channels, _topK);

        // softmax over the k amplitudes of each sample: [B, k].
        var weights = Engine.Softmax(PeriodAmplitudes(x, frequencies), axis: 1);

        var seriesShape = new[] { batch, length, channels };
        Tensor<T>? aggregated = null;
        for (int i = 0; i < frequencies.Length; i++)
        {
            int period = length / frequencies[i];
            int rows = (length + period - 1) / period;
            int padded = rows * period;

            var series = padded == length
                ? x
                : Engine.TensorConcatenate(new[] { x, new Tensor<T>(new[] { batch, padded - length, channels }) }, 1);

            // 1-D -> 2-D: [B, rows * p, N] -> [B, rows, p, N] -> [B, N, rows, p].
            var grid = Engine.Reshape(
                Engine.TensorPermute(Engine.Reshape(series, new[] { batch, rows, period, channels }), new[] { 0, 3, 1, 2 }),
                new[] { batch, channels, rows, period });

            var hidden = Engine.GELU(Inception(grid, up, i == 0 ? record : null));
            var folded = Inception(hidden, down, i == 0 ? record : null);

            // 2-D -> 1-D: [B, N, rows, p] -> [B, rows, p, N] -> [B, rows * p, N], then the first T steps.
            var unfolded = Engine.Reshape(
                Engine.TensorPermute(folded, new[] { 0, 2, 3, 1 }),
                new[] { batch, padded, channels });
            if (padded != length)
                unfolded = Engine.TensorSlice(unfolded, new[] { 0, 0, 0 }, seriesShape);

            var weight = Engine.TensorBroadcastTo(
                Engine.Reshape(Engine.TensorSlice(weights, new[] { 0, i }, new[] { batch, 1 }), new[] { batch, 1, 1 }),
                seriesShape);
            var weighted = Engine.TensorMultiply(unfolded, weight);
            aggregated = aggregated is null ? weighted : Engine.TensorAdd(aggregated, weighted);
        }

        // Residual connection.
        return aggregated is null ? x : Engine.TensorAdd(aggregated, x);
    }

    /// <summary>
    /// An Inception block (Time-Series-Library <c>Inception_Block_V1</c>): the mean of the kernels' outputs.
    /// </summary>
    private Tensor<T> Inception(Tensor<T> grid, List<ILayer<T>> kernels, Action<ILayer<T>, Tensor<T>>? record)
    {
        Tensor<T>? sum = null;
        foreach (var kernel in kernels)
        {
            var output = kernel.Forward(grid);
            record?.Invoke(kernel, output);
            sum = sum is null ? output : Engine.TensorAdd(sum, output);
        }

        if (sum is null)
            throw new InvalidOperationException("An Inception block needs at least one kernel.");

        return kernels.Count == 1 ? sum : Engine.TensorMultiplyScalar(sum, NumOps.FromDouble(1.0 / kernels.Count));
    }

    /// <summary>
    /// The amplitude of each sample's spectrum at the chosen frequencies, averaged over channels: [B, k]
    /// (the reference's <c>abs(xf).mean(-1)[:, top_list]</c>), computed as a DFT projection so it stays on the tape.
    /// </summary>
    private Tensor<T> PeriodAmplitudes(Tensor<T> x, int[] frequencies)
    {
        int batch = x.Shape[0];
        int length = x.Shape[1];
        int channels = x.Shape[2];
        int k = frequencies.Length;

        // Column j holds cos / sin(2 pi f_j t / T) for t = 0..T-1.
        var cosine = new float[length * k];
        var sine = new float[length * k];
        for (int j = 0; j < k; j++)
        {
            for (int t = 0; t < length; t++)
            {
                double angle = 2.0 * Math.PI * ((long)frequencies[j] * t % length) / length;
                cosine[t * k + j] = (float)Math.Cos(angle);
                sine[t * k + j] = (float)Math.Sin(angle);
            }
        }

        var cosineValues = new T[cosine.Length];
        var sineValues = new T[sine.Length];
        NumOps.FromFloatSpan(cosine, cosineValues);
        NumOps.FromFloatSpan(sine, sineValues);
        var cosineBasis = new Tensor<T>(new[] { length, k }, new Vector<T>(cosineValues));
        var sineBasis = new Tensor<T>(new[] { length, k }, new Vector<T>(sineValues));

        var rows = Engine.Reshape(Engine.TensorPermute(x, new[] { 0, 2, 1 }), new[] { batch * channels, length });
        var real = Engine.TensorMatMul(rows, cosineBasis);
        var imaginary = Engine.TensorMatMul(rows, sineBasis);
        var magnitude = Engine.TensorSqrt(Engine.TensorAddScalar(
            Engine.TensorAdd(Engine.TensorMultiply(real, real), Engine.TensorMultiply(imaginary, imaginary)),
            NumOps.FromDouble(1e-6)));
        return Engine.ReduceMean(Engine.Reshape(magnitude, new[] { batch, channels, k }), new[] { 1 }, keepDims: false);
    }

    /// <summary>
    /// The top-k frequencies of the rFFT amplitude spectrum averaged over batch and channels, the zero frequency
    /// excluded (Time-Series-Library <c>FFT_for_Period</c>). The period of frequency f is <c>length / f</c>.
    /// </summary>
    /// <param name="values">The series, laid out [batch, length, channels].</param>
    /// <param name="batch">The batch size.</param>
    /// <param name="length">The series length T.</param>
    /// <param name="channels">The channel count.</param>
    /// <param name="k">How many frequencies to return; at most <c>length / 2</c>.</param>
    /// <returns>The frequencies, strongest first; ties go to the lower frequency.</returns>
    internal static int[] TopFrequencies(ReadOnlySpan<float> values, int batch, int length, int channels, int k)
    {
        int bins = length / 2;
        if (k < 1 || k > bins)
            throw new ArgumentOutOfRangeException(nameof(k), $"TopK must be between 1 and {bins} for a series of {length} steps.");

        // twiddle[m] = exp(-2 pi i m / T); bin f at step t uses m = f * t mod T.
        var cosine = new double[length];
        var sine = new double[length];
        for (int m = 0; m < length; m++)
        {
            double angle = 2.0 * Math.PI * m / length;
            cosine[m] = Math.Cos(angle);
            sine[m] = Math.Sin(angle);
        }

        var amplitude = new double[bins + 1];
        var column = new double[length];
        for (int b = 0; b < batch; b++)
        {
            for (int n = 0; n < channels; n++)
            {
                int offset = b * length * channels + n;
                for (int t = 0; t < length; t++)
                    column[t] = values[offset + t * channels];

                for (int f = 1; f <= bins; f++)
                {
                    double re = 0.0, im = 0.0;
                    int m = 0;
                    for (int t = 0; t < length; t++)
                    {
                        re += column[t] * cosine[m];
                        im -= column[t] * sine[m];
                        m += f;
                        if (m >= length) m -= length;
                    }

                    amplitude[f] += Math.Sqrt(re * re + im * im);
                }
            }
        }

        // The batch/channel mean does not change the order, so the sum is ranked directly; frequency 0 is skipped
        // (the reference zeroes it).
        return Enumerable.Range(1, bins)
            .OrderByDescending(f => amplitude[f])
            .ThenBy(f => f)
            .Take(k)
            .ToArray();
    }

    /// <summary>
    /// Promotes univariate input to [batch, sequence, features]: rank-1 [L] to [1, L, 1], rank-2 [B, L] to [B, L, 1].
    /// </summary>
    private Tensor<T> PromoteToSeriesBatch(Tensor<T> input)
    {
        if (input.Rank == 1)
            return Engine.Reshape(input, new[] { 1, input.Shape[0], 1 });
        if (input.Rank == 2)
            return Engine.Reshape(input, new[] { input.Shape[0], input.Shape[1], 1 });
        return input;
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
        if (ReferenceNetwork is { } network) return network.Forward(input);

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
    /// Adds a residual connection between input and processed output.
    /// </summary>
    /// <param name="input">Original input tensor.</param>
    /// <param name="processed">Processed tensor from layer.</param>
    /// <returns>Sum of input and processed tensors.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Residual connections add the original input to the
    /// processed output. This helps with gradient flow during training.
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
    /// distribution shifts in time series data.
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

            int batchSize = input.Shape[0];
            int horizonLen = input.Shape[1];
            int features = input.Shape[2];
            int storedFeatures = _instanceMean.Shape[2];
            if (_instanceMean.Shape[0] != batchSize || (storedFeatures != features && storedFeatures != 1))
            {
                throw new InvalidOperationException(
                    $"RevIN cannot de-normalize a [{batchSize}, {horizonLen}, {features}] forecast with statistics of " +
                    $"{_instanceMean.Shape[0]} instance(s) x {storedFeatures} feature(s): the forecast must have the " +
                    "input's feature count. Set NumFeatures to the input's feature count or disable UseInstanceNormalization.");
            }

            // x * std + mean with the (batch, feature) statistics broadcast over time. The statistics are constants
            // (detached when they were taken), but the affine map itself stays on the tape: the training forward runs
            // through here, and detaching it would cut every gradient off from the network.
            var shape = new[] { batchSize, horizonLen, features };
            var std = Engine.TensorBroadcastTo(_instanceStd, shape);
            var mean = Engine.TensorBroadcastTo(_instanceMean, shape);
            return Engine.TensorAdd(Engine.TensorMultiply(input, std), mean);
        }
    }

    /// <summary>
    /// Trims the sequence dimension to <see cref="_predictionHorizon"/>,
    /// taking the LAST <c>pred_len</c> timesteps per Wu et al. 2023's official
    /// implementation (<c>dec_out[:, -self.pred_len:, :]</c>). Uses
    /// <see cref="Engine"/> ops so the gradient tape sees the slice — manual
    /// per-element copy bypasses the tape and zeroes every gradient that
    /// would flow back through the trimmed timesteps.
    /// </summary>
    private Tensor<T> AdjustToPredictionHorizon(Tensor<T> output)
    {
        int currentLen = output.Shape[1];
        if (currentLen == _predictionHorizon)
            return output;

        if (currentLen > _predictionHorizon)
        {
            // Take the last predictionHorizon timesteps along axis=1.
            // Engine.TensorSlice records the slice on the tape so backward
            // can propagate gradients into the embedded/conv/FFN stack.
            int batchSize = output.Shape[0];
            int features = output.Shape[2];
            int seqOffset = currentLen - _predictionHorizon;
            return Engine.TensorSlice(output,
                new[] { 0, seqOffset, 0 },
                new[] { batchSize, _predictionHorizon, features });
        }

        // currentLen < predictionHorizon: zero-pad. Rare in practice and only
        // relevant when an external caller bypasses the helper layer sizing.
        var padded = new Tensor<T>(new[] { output.Shape[0], _predictionHorizon, output.Shape[2] });
        for (int b = 0; b < output.Shape[0]; b++)
            for (int t = 0; t < currentLen; t++)
                for (int f = 0; f < output.Shape[2]; f++)
                    padded[b, t, f] = output[b, t, f];
        return padded;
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
    /// we need to "roll" the input window forward.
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
    /// Disposes resources used by the TimesNet model.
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

