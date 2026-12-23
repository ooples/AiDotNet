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
namespace AiDotNet.Finance.Forecasting.Transformers;

/// <summary>
/// Temporal Fusion Transformer (TFT) neural network for multi-horizon time series forecasting.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (typically float or double).</typeparam>
/// <remarks>
/// <para>
/// TFT is a state-of-the-art architecture that combines high-performance multi-horizon forecasting
/// with interpretable insights. It uses variable selection networks, gating mechanisms, and
/// self-attention to handle multiple input types (static, known future, unknown observed).
/// </para>
/// <para>
/// <b>For Beginners:</b> TFT is like a smart assistant that considers different types of information:
/// - <b>Static features:</b> Things that don't change (e.g., store location)
/// - <b>Known future inputs:</b> Things we know ahead (e.g., holidays, promotions)
/// - <b>Unknown inputs:</b> Historical data we can only observe (e.g., past sales)
///
/// Key innovations:
/// - <b>Variable Selection:</b> Automatically finds which features matter most
/// - <b>Gated Skip Connections:</b> Helps information flow through the network
/// - <b>Interpretable Attention:</b> Shows which time periods influenced predictions
/// </para>
/// <para>
/// <b>Reference:</b> Lim et al., "Temporal Fusion Transformers for Interpretable Multi-horizon
/// Time Series Forecasting", International Journal of Forecasting 2021.
/// https://arxiv.org/abs/1912.09363
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Create a Temporal Fusion Transformer for multi-horizon forecasting. Static and known future inputs are further
/// // columns, announced by StaticCovariateSize and NumKnownFutureFeatures in the options
/// var architecture = new NeuralNetworkArchitecture&lt;double&gt;(
///     inputType: InputType.OneDimensional,
///     taskType: NeuralNetworkTaskType.Regression,
///     inputSize: 7, outputSize: 7); // 7 series in, the same 7 series forecast PredictionHorizon steps ahead
///
/// // Training mode with variable selection and interpretable attention
/// var model = new TFT&lt;double&gt;(architecture);
///
/// // ONNX inference mode with pre-trained model
/// var onnxModel = new TFT&lt;double&gt;(architecture, "tft_retail.onnx");
/// </code>
/// </example>
[ModelDomain(ModelDomain.Finance)]
[ModelDomain(ModelDomain.TimeSeries)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelCategory(ModelCategory.Transformer)]
[ModelTask(ModelTask.Forecasting)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("Temporal Fusion Transformers for Interpretable Multi-horizon Time Series Forecasting", "https://arxiv.org/abs/1912.09363", Year = 2021, Authors = "Bryan Lim, Sercan O. Arik, Nicolas Loeff, Tomas Pfister")]
public partial class TFT<T> : ForecastingModelBase<T>, ITrainingObjectiveProvider<T>
{
    #region Execution Mode

    /// <summary>
    /// Indicates whether this network uses native layers (true) or ONNX model (false).
    /// </summary>
    private readonly bool _useNativeMode;

    #endregion

    
    #region Native Mode Fields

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
    private readonly TemporalFusionTransformerOptions<T> _options;

    /// <summary>
    /// The input sequence length (lookback window).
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
    /// Hidden state size for the model.
    /// </summary>
    private int _hiddenSize;

    /// <summary>
    /// Number of attention heads.
    /// </summary>
    private int _numHeads;

    /// <summary>
    /// Number of transformer/GRN layers.
    /// </summary>
    private int _numLayers;

    /// <summary>
    /// Dropout rate for regularization.
    /// </summary>
    private double _dropout;

    /// <summary>
    /// Quantile levels for probabilistic forecasting.
    /// </summary>
    private double[] _quantileLevels;

    /// <summary>
    /// Whether to use variable selection networks.
    /// </summary>
    private bool _useVariableSelection;

    /// <summary>
    /// Size of static covariate inputs.
    /// </summary>
    private int _staticCovariateSize;

    /// <summary>
    /// The number of input columns, after the targets, whose values are also known over the horizon.
    /// </summary>
    private int _numKnown;

    #endregion

    #region IForecastingModel Properties

    /// <inheritdoc/>
    public override int SequenceLength => _sequenceLength;

    /// <inheritdoc/>
    public override int PredictionHorizon => _predictionHorizon;

    /// <inheritdoc/>
    public override int NumFeatures => _numFeatures;

    /// <inheritdoc/>
    public override int PatchSize => 1; // TFT doesn't use patching

    /// <inheritdoc/>
    public override int Stride => 1;

    /// <inheritdoc/>
    public override bool IsChannelIndependent => false; // TFT processes all channels together

    /// <inheritdoc/>
    public override bool UseNativeMode => _useNativeMode;

    #endregion

    #region Constructors

    /// <summary>
    /// Creates a TFT model with default configuration for native training.
    /// </summary>
    public TFT()
        : this(new NeuralNetworkArchitecture<T>(
            inputType: InputType.OneDimensional,
            taskType: NeuralNetworkTaskType.Regression,
            inputSize: 1,
            outputSize: 1))
    {
    }

    /// <summary>
    /// Creates a TFT network using pretrained ONNX model.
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
    public TFT(
        NeuralNetworkArchitecture<T> architecture,
        string onnxModelPath,
        TemporalFusionTransformerOptions<T>? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null)
        // No clipping by the network: the optimizer's options alone decide, so a caller's own optimizer keeps its setting.
        : base(architecture, lossFunction ?? new MeanSquaredErrorLoss<T>(), maxGradNorm: 0.0)
    {
        if (string.IsNullOrWhiteSpace(onnxModelPath))
            throw new ArgumentException("ONNX model path cannot be null or empty.", nameof(onnxModelPath));
        if (!File.Exists(onnxModelPath))
            throw new FileNotFoundException($"ONNX model not found: {onnxModelPath}");

        options ??= new TemporalFusionTransformerOptions<T>();
        ValidateOptions(options);
        _options = options;
        Options = _options;

        _useNativeMode = false;
        OnnxSession = new InferenceSession(onnxModelPath);
        OnnxModelPath = onnxModelPath;

        // The rate this model publishes on its own options. Built bare, the optimizer
        // would use its own default instead and LearningRate would be configuration that
        // nothing reads — the defect that diverged MusicFlamingo's training.
        // The official code clips at norm 0.01 with this learning rate and dropout (its electricity settings).
        _optimizer = optimizer ?? new AdamOptimizer<T, Tensor<T>, Tensor<T>>(this,
            new AiDotNet.Models.Options.AdamOptimizerOptions<T, Tensor<T>, Tensor<T>>
            { InitialLearningRate = _options.LearningRate, MaxGradientNorm = 0.01 });
        _lossFunction = lossFunction ?? new MeanSquaredErrorLoss<T>();

        _sequenceLength = options.LookbackWindow;
        _predictionHorizon = options.ForecastHorizon;
        _numFeatures = ArchitectureAgreement.TargetFeatureCount(architecture, options.NumKnownFutureFeatures, options.StaticCovariateSize);
        _hiddenSize = options.HiddenSize;
        _numHeads = options.NumAttentionHeads;
        _numLayers = options.NumLayers;
        _dropout = options.DropoutRate;
        _quantileLevels = ValidatedLevels(options.QuantileLevels);
        _useVariableSelection = options.UseVariableSelection;
        _staticCovariateSize = options.StaticCovariateSize;
        _numKnown = options.NumKnownFutureFeatures;
    }

    /// <summary>
    /// Creates a TFT network in native mode for training from scratch.
    /// </summary>
    /// <param name="architecture">The neural network architecture configuration.</param>
    /// <param name="options">Configuration options for the model.</param>
    /// <param name="optimizer">Optional optimizer.</param>
    /// <param name="lossFunction">
    /// Not used by <c>Train</c>, which minimizes the paper's quantile loss over <c>QuantileLevels</c>.
    /// </param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Use this constructor to train a new TFT model from scratch.
    /// TFT excels at:
    /// - Multi-horizon forecasting (predicting multiple future time steps)
    /// - Handling mixed input types (static, known future, historical)
    /// - Providing interpretable attention weights
    /// </para>
    /// </remarks>
    public TFT(
        NeuralNetworkArchitecture<T> architecture,
        TemporalFusionTransformerOptions<T>? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null)
        // No clipping by the network: the optimizer's options alone decide, so a caller's own optimizer keeps its setting.
        : base(architecture, lossFunction ?? new MeanSquaredErrorLoss<T>(), maxGradNorm: 0.0)
    {
        options ??= new TemporalFusionTransformerOptions<T>();
        ValidateOptions(options);
        _options = options;
        Options = _options;

        _useNativeMode = true;
        OnnxSession = null;
        OnnxModelPath = null;

        // The rate this model publishes on its own options. Built bare, the optimizer
        // would use its own default instead and LearningRate would be configuration that
        // nothing reads — the defect that diverged MusicFlamingo's training.
        // The official code clips at norm 0.01 with this learning rate and dropout (its electricity settings).
        _optimizer = optimizer ?? new AdamOptimizer<T, Tensor<T>, Tensor<T>>(this,
            new AiDotNet.Models.Options.AdamOptimizerOptions<T, Tensor<T>, Tensor<T>>
            { InitialLearningRate = _options.LearningRate, MaxGradientNorm = 0.01 });
        _lossFunction = lossFunction ?? new MeanSquaredErrorLoss<T>();

        _sequenceLength = options.LookbackWindow;
        _predictionHorizon = options.ForecastHorizon;
        _numFeatures = ArchitectureAgreement.TargetFeatureCount(architecture, options.NumKnownFutureFeatures, options.StaticCovariateSize);
        _hiddenSize = options.HiddenSize;
        _numHeads = options.NumAttentionHeads;
        _numLayers = options.NumLayers;
        _dropout = options.DropoutRate;
        _quantileLevels = ValidatedLevels(options.QuantileLevels);
        _useVariableSelection = options.UseVariableSelection;
        _staticCovariateSize = options.StaticCovariateSize;
        _numKnown = options.NumKnownFutureFeatures;

        InitializeLayers();
    }

    #endregion

    /// <summary>A copy of the levels, refused unless there is at least one and each lies strictly between 0 and 1.</summary>
    private static double[] ValidatedLevels(double[]? levels)
    {
        if (levels is not { Length: > 0 })
            throw new ArgumentException("TFT needs at least one level in QuantileLevels.", nameof(levels));
        ForecastQuantiles<T>.ValidateLevels(levels);
        return (double[])levels.Clone();
    }

    /// <summary>Refuses settings the network cannot be built with, naming the option.</summary>
    private static void ValidateOptions(TemporalFusionTransformerOptions<T> options)
    {
        var errors = new List<string>();
        foreach (var (name, value) in new[]
        {
            (nameof(options.LookbackWindow), options.LookbackWindow), (nameof(options.ForecastHorizon), options.ForecastHorizon),
            (nameof(options.HiddenSize), options.HiddenSize), (nameof(options.NumAttentionHeads), options.NumAttentionHeads),
            (nameof(options.NumLayers), options.NumLayers),
        })
            if (value < 1)
                errors.Add($"{name} must be at least 1.");
        if (options.HiddenSize < options.NumAttentionHeads)
            errors.Add("HiddenSize must be at least NumAttentionHeads.");
        if (!(options.DropoutRate >= 0 && options.DropoutRate < 1))
            errors.Add("DropoutRate must be in [0, 1).");
        if (options.StaticCovariateSize < 0)
            errors.Add("StaticCovariateSize must not be negative.");
        if (options.NumKnownFutureFeatures < 0)
            errors.Add("NumKnownFutureFeatures must not be negative.");
        if (errors.Count > 0)
            throw new ArgumentException($"Invalid TFT options: {string.Join(" ", errors)}", nameof(options));
    }

    #region Initialization

    /// <summary>
    /// Initializes the neural network layers for TFT.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> TFT has several specialized components:
    /// </para>
    /// <para>
    /// <list type="number">
    /// <item><b>Variable Selection Networks:</b> Learn which input features matter most</item>
    /// <item><b>LSTM Encoder/Decoder:</b> Process sequential patterns in the data</item>
    /// <item><b>Gated Residual Networks:</b> Enable flexible information flow</item>
    /// <item><b>Interpretable Multi-head Attention:</b> Focus on important time periods</item>
    /// <item><b>Quantile Output:</b> Produce probabilistic forecasts</item>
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
            CreateLayers();
        }
    }

    /// <summary>
    /// The columns whose values the decoder knows: the known future features, or the time step itself when there are none,
    /// since the decoder needs an input.
    /// </summary>
    private int KnownVariableCount => Math.Max(1, _numKnown);

    /// <summary>The width of one attention head, as in the official code: the remainder of the division is dropped.</summary>
    private int HeadWidth => _hiddenSize / _numHeads;

    /// <summary>
    /// Adds the layers of the official <c>TemporalFusionTransformer</c> (google-research/tft, tft_model.py) in the order in
    /// which <see cref="Forward"/> reads them.
    /// </summary>
    private void CreateLayers()
    {
        int h = _hiddenSize;
        bool hasStatic = _staticCovariateSize > 0;

        void Dense(int inputs, int outputs, IActivationFunction<T>? activation = null, bool bias = true)
        {
            var layer = new DenseLayer<T>(outputs, activation, biasMode: bias ? BiasMode.Always : BiasMode.Never);
            layer.ResolveFromShape(new[] { 1, inputs });
            Layers.Add(layer);
        }

        void Embeddings(int variables)
        {
            for (int i = 0; i < variables; i++)
                Dense(1, h);
        }

        // A gated linear unit with its skip connection's normalization (Keras's epsilon).
        void Gate(int inputs, int outputs, bool dropout = true)
        {
            if (dropout)
                Layers.Add(new DropoutLayer<T>(_dropout));
            Dense(inputs, outputs);
            Dense(inputs, outputs, new SigmoidActivation<T>());
            Layers.Add(new LayerNormalizationLayer<T>(outputs, 1e-3));
        }

        void ResidualNetwork(int inputs, bool context = false, int outputs = 0)
        {
            if (outputs > 0)
                Dense(inputs, outputs);
            Dense(inputs, h);
            if (context)
                Dense(h, h, bias: false);
            Dense(h, h);
            Gate(h, outputs > 0 ? outputs : h);
        }

        void Selection(int variables, bool context)
        {
            if (!_useVariableSelection)
                return;
            if (variables > 1)
                ResidualNetwork(variables * h, context, variables);
            for (int i = 0; i < variables; i++)
                ResidualNetwork(h);
        }

        if (hasStatic)
        {
            Embeddings(_staticCovariateSize);
            Selection(_staticCovariateSize, context: false);
            for (int context = 0; context < StaticContextCount; context++)
                ResidualNetwork(h);
        }

        Embeddings(KnownVariableCount + _numFeatures);
        Selection(KnownVariableCount + _numFeatures, hasStatic);
        Selection(KnownVariableCount, hasStatic);

        for (int lstm = 0; lstm < 2; lstm++)
        {
            Dense(h, 4 * h);
            Dense(h, 4 * h, bias: false);
        }

        Gate(h, h);
        ResidualNetwork(h, hasStatic);
        for (int layer = 0; layer < _numLayers; layer++)
        {
            Dense(h, _numHeads * HeadWidth, bias: false);
            Dense(h, _numHeads * HeadWidth, bias: false);
            Dense(h, HeadWidth, bias: false);
            Layers.Add(new DropoutLayer<T>(_dropout));
            Dense(HeadWidth, h, bias: false);
            Layers.Add(new DropoutLayer<T>(_dropout));
            Gate(h, h);
            ResidualNetwork(h);
        }

        Gate(h, h, dropout: false);
        Dense(h, _numFeatures * _quantileLevels.Length);
    }

    /// <summary>
    /// The networks that turn the static covariates into contexts: for the LSTM's two states, the enrichment and, when it
    /// is used, the variable selection.
    /// </summary>
    private int StaticContextCount => _useVariableSelection ? 4 : 3;

    /// <summary>The number of layers <see cref="CreateLayers"/> adds.</summary>
    private int ExpectedLayerCount
    {
        get
        {
            const int gate = 4, residual = 2 + gate, attention = 6;
            int known = KnownVariableCount, context = _staticCovariateSize > 0 ? 1 : 0;
            int Selection(int variables, int withContext)
                => !_useVariableSelection ? 0 : (variables > 1 ? residual + 1 + withContext : 0) + variables * residual;

            int total = context == 0 ? 0
                : _staticCovariateSize + Selection(_staticCovariateSize, 0) + StaticContextCount * residual;
            total += known + _numFeatures + Selection(known + _numFeatures, context) + Selection(known, context);
            total += 4 + gate + residual + context;
            total += _numLayers * (attention + gate + residual);
            return total + (gate - 1) + 1;
        }
    }

    /// <summary>
    /// Validates that custom layers meet TFT's architectural requirements.
    /// </summary>
    /// <param name="layers">The list of custom layers to validate.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> TFT reads its layers by position, so every one of them must be there.
    /// </para>
    /// </remarks>
    protected override void ValidateCustomLayers(List<ILayer<T>> layers)
    {
        base.ValidateCustomLayers(layers);
        if (layers.Count != ExpectedLayerCount)
            throw new ArgumentException(
                $"TFT with these options needs {ExpectedLayerCount} layers, got {layers.Count}. Supply them in the order in which a TFT "
                + "built without custom layers lists them.", nameof(layers));
    }

    #endregion

    #region NeuralNetworkBase Overrides

    /// <inheritdoc/>
    public override bool SupportsTraining => _useNativeMode;

    /// <inheritdoc/>
    /// <remarks>
    /// The quantile loss of Lim et al. 2021 (Eq. 24-25): the pinball losses of all levels summed, averaged over the
    /// forecast values.
    /// </remarks>
    protected override IReadOnlyList<Training.TrainingObjective<T>>? DefineTrainingObjectives(Tensor<T> input, Tensor<T> target)
        => _useNativeMode
            ? new[] { new Training.TrainingObjective<T>(new[] { input, target }, data => QuantileObjective(data[0], data[1])) }
            : null;

    private Tensor<T> QuantileObjective(Tensor<T> input, Tensor<T> target)
    {
        var loss = ForecastQuantiles<T>.PinballLoss(QuantileGrid(input), target, _quantileLevels);
        return Engine.TensorDivideScalar(Engine.ReduceSum(loss, null, keepDims: false), NumOps.FromDouble(target.Length));
    }

    TrainingObjectiveKind ITrainingObjectiveProvider<T>.TrainingObjectiveKind => TrainingObjectiveKind.Supervised;

    Tensor<T> ITrainingObjectiveProvider<T>.ResolveTrainingTarget(Tensor<T> input, Tensor<T> proposedTarget) => proposedTarget;

    /// <inheritdoc/>
    T ITrainingObjectiveProvider<T>.EvaluateTrainingObjective(Tensor<T> input, Tensor<T> target)
    {
        using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        return InInferenceMode(() => Engine.TensorSum(QuantileObjective(input, target)));
    }

    /// <inheritdoc/>
    /// <remarks>
    /// Declares the layout of the network. A model saved before it matched the official code (versions 0 and 1) has other
    /// layers, so it is refused.
    /// </remarks>
    protected override void RegisterState(AiDotNet.Models.ModelStateRegistry<T> state)
    {
        base.RegisterState(state);
        state.DeclareLayoutVersion("TFT.$quantileHead", 2,
            "This TFT model was saved by a version with a different network, so it cannot be loaded. Train the model again and "
            + "save it with this version.");
    }

    // Predict and the training forward are deliberately NOT overridden. The base routes Predict through Forecast and the
    // training forward through ForecastChecked, so all three reach ForecastCore and share its RevIN normalization: the
    // network always sees normalized input and its output is always compared and returned in the de-normalized space.
    // The previous overrides skipped RevIN, so the network trained on raw-scale input and Forecast fed it normalized input.

    // UpdateParameters was an empty override, silently dropping every restore. The base
    // distributes the vector over the declared enumeration.
    /// <inheritdoc/>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the TFT model, GetModelMetadata performs a supporting step in the workflow. It keeps the TFT architecture pipeline consistent.
    /// </para>
    /// </remarks>
    public override ModelMetadata<T> GetModelMetadata()
    {
        return new ModelMetadata<T>
        {
            AdditionalInfo = new Dictionary<string, object>
            {
                { "NetworkType", "TFT" },
                { "SequenceLength", _sequenceLength },
                { "PredictionHorizon", _predictionHorizon },
                { "HiddenSize", _hiddenSize },
                { "NumHeads", _numHeads },
                { "NumLayers", _numLayers },
                { "QuantileLevels", _quantileLevels },
                { "UseVariableSelection", _useVariableSelection },
                { "StaticCovariateSize", _staticCovariateSize },
                { "NumKnownFutureFeatures", _numKnown },
                { "UseNativeMode", _useNativeMode },
                { "ParameterCount", GetParameterCount() }
            },
            ModelDataProvider = () => _useNativeMode ? this.Serialize() : Array.Empty<byte>()
        };
    }

    /// <summary>
    /// Writes TFT-specific configuration during serialization.
    /// </summary>
    /// <param name="writer">Binary writer for output.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This saves TFT settings like hidden size and number of heads
    /// to a file so the model can be loaded later with the same configuration.
    /// </para>
    /// </remarks>

    /// <summary>
    /// Reads TFT-specific configuration during deserialization.
    /// </summary>
    /// <param name="reader">Binary reader for input.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This reads back TFT settings when loading a saved model
    /// and restores the model configuration.
    /// </para>
    /// </remarks>

    #endregion

    #region IForecastingModel Implementation

    /// <summary>
    /// Forecasts the horizon: the trained level nearest the median, or the requested quantiles.
    /// </summary>
    /// <param name="historicalData">The history [batch, time, features].</param>
    /// <param name="quantiles">
    /// The levels to return, each one of the options' <c>QuantileLevels</c>; null for a point forecast.
    /// </param>
    /// <returns>
    /// [batch, horizon, features], or [batch, horizon, features x levels] with the levels of one feature next to each
    /// other.
    /// </returns>
    /// <exception cref="ArgumentException">A requested level was not trained.</exception>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> TFT learns one output per quantile level, so it can only answer for the levels it was
    /// trained on. Each level is learned on its own, as in the paper, so neighboring levels can cross.
    /// </para>
    /// </remarks>
    protected override Tensor<T> ForecastCore(Tensor<T> historicalData, double[]? quantiles)
    {
        if (quantiles is { Length: > 0 })
            ForecastQuantiles<T>.ValidateLevels(quantiles);

        var grid = QuantileGrid(historicalData, out bool pointOnly);                                     // [B, H, F, Q]
        int batch = grid.Shape[0], horizon = grid.Shape[1], features = grid.Shape[2];
        if (quantiles is not { Length: > 0 })
        {
            var point = pointOnly ? grid : Engine.TensorNarrow(grid, 3, MedianLevelIndex(), 1).Contiguous();
            return Engine.Reshape(point, new[] { batch, horizon, features });
        }

        if (pointOnly)
            throw new NotSupportedException(
                "This TFT ONNX graph does not support quantile forecasting: it returns one value per step and feature, not "
                + "one per level in QuantileLevels. Pass null for a point forecast.");
        var selected = ForecastQuantiles<T>.SelectTrained(grid, _quantileLevels, quantiles).Contiguous();
        return Engine.Reshape(selected, new[] { batch, horizon, features * quantiles.Length });
    }

    /// <summary>The index of the trained level nearest 0.5, the point forecast.</summary>
    private int MedianLevelIndex()
    {
        int best = 0;
        for (int q = 1; q < _quantileLevels.Length; q++)
            if (Math.Abs(_quantileLevels[q] - 0.5) < Math.Abs(_quantileLevels[best] - 0.5)) best = q;
        return best;
    }

    private Tensor<T> QuantileGrid(Tensor<T> history) => QuantileGrid(history, out _);

    /// <summary>
    /// The forecast of every trained level, [batch, horizon, features, levels], in the units of the history. An ONNX
    /// graph that returns point forecasts gives a last axis of 1 and sets <paramref name="pointOnly"/>.
    /// </summary>
    private Tensor<T> QuantileGrid(Tensor<T> history, out bool pointOnly)
    {
        // The single normalization path: Predict (through Forecast), Forecast, the training forward and the training
        // objective all arrive here, so the network always sees RevIN-normalized input and returns, and is trained in,
        // the de-normalized output space. RevIN's statistics are per (instance, feature) over the time axis.
        history = NormalizedInput(AsBatch(history));

        var output = _useNativeMode ? ForecastNative(history) : ForecastOnnx(history);
        int batch = history.Shape[0], point = batch * _predictionHorizon * _numFeatures;
        pointOnly = !_useNativeMode && output.Length == point;
        int levels = pointOnly ? 1 : _quantileLevels.Length;
        if (output.Length != point * levels)
            throw new InvalidOperationException(
                $"TFT's output holds {output.Length} values, but {batch} window(s) x {_predictionHorizon} steps x {_numFeatures} "
                + $"feature(s) x {levels} quantile level(s) need {point * levels}.");

        var grid = Engine.Reshape(output.Contiguous(), new[] { batch, _predictionHorizon, _numFeatures, levels });

        // RevIN's reverse broadcasts over axis 1 with the features last: [B, H, F, Q] -> [B, H x Q, F] and back.
        var featuresLast = Engine.TensorPermute(grid, new[] { 0, 1, 3, 2 }).Contiguous();
        var restored = ApplyRevIN(
            Engine.Reshape(featuresLast, new[] { batch, _predictionHorizon * levels, _numFeatures }), normalize: false);
        return Engine.TensorPermute(
            Engine.Reshape(restored, new[] { batch, _predictionHorizon, levels, _numFeatures }), new[] { 0, 1, 3, 2 }).Contiguous();
    }

    /// <summary>The input's columns: the targets, the known future features and the static covariates.</summary>
    private int ColumnCount => _numFeatures + _numKnown + _staticCovariateSize;

    /// <summary>
    /// The input as [batch, time, columns]. A rank-1 input is one window; a rank-2 input is one window [time, columns], or
    /// [batch, time] windows of a one-column model.
    /// </summary>
    private Tensor<T> AsBatch(Tensor<T> history)
    {
        int columns = ColumnCount;
        if (history.Rank == 3 && history.Shape[2] == columns) return history;
        if (history.Rank == 2 && columns == 1 && history.Shape[1] != 1)
            return Engine.Reshape(history.Contiguous(), new[] { history.Shape[0], history.Shape[1], 1 });
        if (history.Rank is 1 or 2 && history.Length > 0 && history.Length % columns == 0)
            return Engine.Reshape(history.Contiguous(), new[] { 1, history.Length / columns, columns });
        throw new ArgumentException(
            $"TFT expects [batch, time, {columns}] input, got [{string.Join(", ", history.Shape.ToArray())}].", nameof(history));
    }

    /// <summary>
    /// The network's input: the targets of the history normalized by RevIN, zeros where the horizon's targets stand, and the
    /// covariates as given.
    /// </summary>
    private Tensor<T> NormalizedInput(Tensor<T> input)
    {
        int batch = input.Shape[0], rows = input.Shape[1], window = rows;
        if (_numKnown > 0)
        {
            window = _sequenceLength;
            if (rows < window + _predictionHorizon)
                throw new ArgumentException(
                    $"With NumKnownFutureFeatures = {_numKnown}, TFT needs the known values of the horizon too: {window} + "
                    + $"{_predictionHorizon} time steps, got {rows}.", nameof(input));
            rows = window + _predictionHorizon;
        }

        if (ColumnCount == _numFeatures)
            return ApplyInstanceNormalization(input);
        var targets = ApplyInstanceNormalization(Block(input, 0, window, 0, _numFeatures));
        if (rows > window)
            targets = Engine.TensorConcatenate(
                new[] { targets, new Tensor<T>(new[] { batch, rows - window, _numFeatures }) }, 1);
        return Engine.TensorConcatenate(new[] { targets, Block(input, 0, rows, _numFeatures, ColumnCount - _numFeatures) }, 2);
    }

    /// <summary>Some rows and columns of every window, [batch, rows, columns].</summary>
    private Tensor<T> Block(Tensor<T> input, int row, int rows, int column, int columns)
        => Engine.TensorSlice(input, new[] { 0, row, column }, new[] { input.Shape[0], rows, columns }).Contiguous();

    /// <inheritdoc/>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the TFT model, AutoregressiveForecast produces predictions from input data. This is the main inference step of the TFT architecture.
    /// </para>
    /// </remarks>
    public override Tensor<T> AutoregressiveForecast(Tensor<T> input, int steps)
    {
        if (ColumnCount > _numFeatures)
            return ForecastWithCovariates(AsBatch(input), steps);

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

    /// <summary>
    /// A forecast of any length with covariates: each run moves on by the horizon, with the forecasts as the new history and
    /// the covariates of the steps it covers.
    /// </summary>
    private Tensor<T> ForecastWithCovariates(Tensor<T> input, int steps)
    {
        if (steps < 1)
            throw new ArgumentOutOfRangeException(nameof(steps), steps, "At least one step must be forecast.");
        int runs = (steps + _predictionHorizon - 1) / _predictionHorizon, batch = input.Shape[0];
        int needed = _sequenceLength + (_numKnown > 0 ? runs * _predictionHorizon : 0);
        if (input.Shape[1] < needed)
            throw new ArgumentException(
                $"A forecast of {steps} steps needs {needed} time steps of input, got {input.Shape[1]}: the window and, with known "
                + "future features, their values for every run of the horizon.", nameof(input));

        int rows = _sequenceLength + (_numKnown > 0 ? _predictionHorizon : 0);
        var history = Block(input, 0, _sequenceLength, 0, _numFeatures);
        for (int run = 0; run < runs; run++)
        {
            int start = run * _predictionHorizon;
            var parts = new List<Tensor<T>> { Block(history, start, _sequenceLength, 0, _numFeatures) };
            if (rows > _sequenceLength)
                parts[0] = Engine.TensorConcatenate(
                    new[] { parts[0], new Tensor<T>(new[] { batch, _predictionHorizon, _numFeatures }) }, 1);
            if (_numKnown > 0)
                parts.Add(Block(input, start, rows, _numFeatures, _numKnown));
            if (_staticCovariateSize > 0)
                parts.Add(Block(input, 0, rows, _numFeatures + _numKnown, _staticCovariateSize));
            history = Engine.TensorConcatenate(new[] { history, Forecast(Engine.TensorConcatenate(parts.ToArray(), 2), null) }, 1);
        }

        return Block(history, _sequenceLength, steps, 0, _numFeatures);
    }

    /// <inheritdoc/>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the TFT model, Evaluate performs a supporting step in the workflow. It keeps the TFT architecture pipeline consistent.
    /// </para>
    /// </remarks>
    public override Dictionary<string, T> Evaluate(Tensor<T> predictions, Tensor<T> actuals)
    {
        var metrics = new Dictionary<string, T>();

        // Calculate MSE
        var (mse, mae, count) = MeanSquaredAndAbsoluteError(predictions, actuals);

        metrics["MSE"] = mse;
        metrics["MAE"] = mae;
        metrics["RMSE"] = NumOps.Sqrt(mse);

        return metrics;
    }

    /// <inheritdoc/>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the TFT model, ApplyInstanceNormalization performs a supporting step in the workflow. It keeps the TFT architecture pipeline consistent.
    /// </para>
    /// </remarks>
    public override Tensor<T> ApplyInstanceNormalization(Tensor<T> input)
    {
        return ApplyRevIN(input, normalize: true);
    }

    /// <inheritdoc/>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the TFT model, GetFinancialMetrics calculates evaluation metrics. This summarizes how the TFT architecture is performing.
    /// </para>
    /// </remarks>
    public override Dictionary<string, T> GetFinancialMetrics()
    {
        return new Dictionary<string, T>
        {
            ["SequenceLength"] = NumOps.FromDouble(_sequenceLength),
            ["PredictionHorizon"] = NumOps.FromDouble(_predictionHorizon),
            ["HiddenSize"] = NumOps.FromDouble(_hiddenSize),
            ["NumHeads"] = NumOps.FromDouble(_numHeads),
            ["NumLayers"] = NumOps.FromDouble(_numLayers),
            ["NumQuantiles"] = NumOps.FromDouble(_quantileLevels.Length)
        };
    }

    #endregion

    #region Forward/Backward Pass

    /// <summary>
    /// The network of Lim et al. 2021, as the official code builds it.
    /// </summary>
    /// <param name="input">The normalized input [batch, time, columns].</param>
    /// <returns>One value per future step, feature and quantile level, [batch, horizon, features x levels].</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> The TFT forward pass has several stages:
    /// 1. Variable selection: weigh the input columns at every time step
    /// 2. LSTM encoder and decoder: capture local patterns of the past and of what is known about the future
    /// 3. Static enrichment: bring in what never changes
    /// 4. Attention: look back at the relevant time steps, never ahead
    /// 5. Output: one forecast per quantile level for every step of the horizon
    /// </para>
    /// </remarks>
    private Tensor<T> Forward(Tensor<T> input)
    {
        int batch = input.Shape[0], h = _hiddenSize, at = 0;
        int window = _numKnown > 0 ? _sequenceLength : input.Shape[1], steps = window + _predictionHorizon;

        // Static covariates give the contexts [batch, 1, h] of the selection, the enrichment and the LSTM's two states.
        Tensor<T>? selection = null, enrichment = null;
        Tensor<T> hidden = new(new[] { batch, h }), cell = new(new[] { batch, h });
        if (_staticCovariateSize > 0)
        {
            var covariates = new Tensor<T>[_staticCovariateSize];
            for (int i = 0; i < covariates.Length; i++)
                covariates[i] = Layers[at++].Forward(Block(input, 0, 1, _numFeatures + _numKnown + i, 1));
            var encoded = SelectVariables(covariates, null, ref at);
            if (_useVariableSelection)
                selection = GatedResidual(encoded, null, false, ref at);
            enrichment = GatedResidual(encoded, null, false, ref at);
            hidden = Engine.Reshape(GatedResidual(encoded, null, false, ref at), new[] { batch, h });
            cell = Engine.Reshape(GatedResidual(encoded, null, false, ref at), new[] { batch, h });
        }

        // The known variables cover the window and the horizon, the targets the window.
        int known = KnownVariableCount;
        var past = new Tensor<T>[known + _numFeatures];
        var future = new Tensor<T>[known];
        for (int i = 0; i < known; i++)
        {
            var embedded = Layers[at++].Forward(_numKnown > 0 ? Block(input, 0, steps, _numFeatures + i, 1) : TimeSteps(batch, window));
            past[i] = Block(embedded, 0, window, 0, h);
            future[i] = Block(embedded, window, _predictionHorizon, 0, h);
        }

        for (int i = 0; i < _numFeatures; i++)
            past[known + i] = Layers[at++].Forward(Block(input, 0, window, i, 1));
        var pastFeatures = SelectVariables(past, selection, ref at);
        var futureFeatures = SelectVariables(future, selection, ref at);

        // Sequence-to-sequence layer: the decoder goes on from the encoder's state.
        var encoder = Lstm(pastFeatures, ref hidden, ref cell, ref at);
        var decoder = Lstm(futureFeatures, ref hidden, ref cell, ref at);
        var temporal = GateAndNormalize(
            Engine.TensorConcatenate(new[] { encoder, decoder }, 1),
            Engine.TensorConcatenate(new[] { pastFeatures, futureFeatures }, 1), true, ref at);

        var current = GatedResidual(temporal, enrichment, false, ref at);
        for (int layer = 0; layer < _numLayers; layer++)
        {
            var attended = Attend(current, ref at);
            current = GatedResidual(GateAndNormalize(attended, current, true, ref at), null, false, ref at);
        }

        var output = GateAndNormalize(current, temporal, false, ref at);
        return Layers[at].Forward(Block(output, window, _predictionHorizon, 0, h));
    }

    /// <summary>
    /// The decoder's input when no known future features are given: the step relative to the forecast's start in units of
    /// the window, [batch, window + horizon, 1].
    /// </summary>
    private Tensor<T> TimeSteps(int batch, int window)
    {
        var values = Enumerable.Range(-window, window + _predictionHorizon).Select(t => t / (double)_sequenceLength).ToArray();
        return Engine.TensorBroadcastTo(
            new Tensor<double>(values, new[] { 1, values.Length, 1 }).Cast<T>(), new[] { batch, values.Length, 1 }).Contiguous();
    }

    /// <summary>
    /// The variable selection network: every embedded variable [batch, time, h] goes through its own residual network and is
    /// weighed by a softmax over the variables. A single variable always has weight 1, so it needs no weight network; the
    /// official code builds one that can never learn. Without variable selection, the sum of the variables.
    /// </summary>
    private Tensor<T> SelectVariables(Tensor<T>[] variables, Tensor<T>? context, ref int at)
    {
        if (!_useVariableSelection)
        {
            var sum = variables[0];
            for (int i = 1; i < variables.Length; i++)
                sum = Engine.TensorAdd(sum, variables[i]);
            return sum;
        }

        if (variables.Length == 1)
            return GatedResidual(variables[0], null, false, ref at);
        var all = Engine.TensorConcatenate(variables, 2);
        var weights = Engine.Softmax(GatedResidual(all, context, true, ref at), 2);                      // [batch, time, variables]
        Tensor<T>? selected = null;
        for (int i = 0; i < variables.Length; i++)
        {
            var encoded = GatedResidual(variables[i], null, false, ref at);
            var weighted = Engine.TensorMultiply(
                encoded, Engine.TensorBroadcastTo(Engine.TensorNarrow(weights, 2, i, 1).Contiguous(), encoded.Shape.ToArray()));
            selected = selected is null ? weighted : Engine.TensorAdd(selected, weighted);
        }

        return selected ?? throw new InvalidOperationException("TFT has no variables to select from.");
    }

    /// <summary>
    /// The gated residual network of [batch, time, inputs]: norm(skip + GLU(W1 ELU(W2 a + W3 context))). The skip connection
    /// is a linear map when <paramref name="project"/> is set.
    /// </summary>
    private Tensor<T> GatedResidual(Tensor<T> input, Tensor<T>? context, bool project, ref int at)
    {
        var skip = project ? Layers[at++].Forward(input) : input;
        var inner = Layers[at++].Forward(input);
        if (context is not null)
            inner = Engine.TensorAdd(inner, Engine.TensorBroadcastTo(Layers[at++].Forward(context), inner.Shape.ToArray()));
        inner = Layers[at++].Forward(Engine.ELU(inner, 1.0));
        return GateAndNormalize(inner, skip, true, ref at);
    }

    /// <summary>A gated linear unit, the skip connection and layer normalization.</summary>
    private Tensor<T> GateAndNormalize(Tensor<T> input, Tensor<T> skip, bool dropout, ref int at)
    {
        if (dropout)
            input = Layers[at++].Forward(input);
        var value = Layers[at++].Forward(input);
        var gate = Layers[at++].Forward(input);
        return Layers[at++].Forward(Engine.TensorAdd(skip, Engine.TensorMultiply(value, gate)));
    }

    /// <summary>
    /// An LSTM over [batch, time, h] that starts from the given state and leaves its last one. The forget gate has 1 added,
    /// Keras's start value for its bias.
    /// </summary>
    private Tensor<T> Lstm(Tensor<T> input, ref Tensor<T> hidden, ref Tensor<T> cell, ref int at)
    {
        int batch = input.Shape[0], steps = input.Shape[1], h = _hiddenSize;
        var fromInput = Layers[at++].Forward(input);                                                      // [batch, time, 4 h]
        var recurrent = Layers[at++];
        var outputs = new Tensor<T>[steps];
        for (int t = 0; t < steps; t++)
        {
            var gates = Engine.TensorAdd(
                Engine.Reshape(Block(fromInput, t, 1, 0, 4 * h), new[] { batch, 4 * h }), recurrent.Forward(hidden));
            Tensor<T> Gate(int index) => Engine.TensorNarrow(gates, 1, index * h, h).Contiguous();
            cell = Engine.TensorAdd(
                Engine.TensorMultiply(Engine.Sigmoid(Engine.TensorAddScalar(Gate(1), NumOps.One)), cell),
                Engine.TensorMultiply(Engine.Sigmoid(Gate(0)), Engine.Tanh(Gate(2))));
            hidden = Engine.TensorMultiply(Engine.Sigmoid(Gate(3)), Engine.Tanh(cell));
            outputs[t] = Engine.Reshape(hidden, new[] { batch, 1, h });
        }

        return steps == 1 ? outputs[0] : Engine.TensorConcatenate(outputs, 1);
    }

    /// <summary>
    /// Interpretable multi-head attention of [batch, time, h] on itself: the heads share their values and are averaged, and a
    /// step only sees itself and earlier ones.
    /// </summary>
    private Tensor<T> Attend(Tensor<T> input, ref int at)
    {
        int batch = input.Shape[0], steps = input.Shape[1], heads = _numHeads, width = HeadWidth;
        Tensor<T> Split(Tensor<T> projected) => Engine.Reshape(
            Engine.TensorPermute(Engine.Reshape(projected, new[] { batch, steps, heads, width }), new[] { 0, 2, 1, 3 }).Contiguous(),
            new[] { batch * heads, steps, width });

        var query = Split(Layers[at++].Forward(input));
        var key = Split(Layers[at++].Forward(input));
        var value = Engine.Reshape(
            Engine.TensorBroadcastTo(
                Engine.Reshape(Layers[at++].Forward(input), new[] { batch, 1, steps, width }),
                new[] { batch, heads, steps, width }).Contiguous(),
            new[] { batch * heads, steps, width });
        var scores = Engine.TensorMultiplyScalar(
            Engine.TensorBatchMatMul(query, Engine.TensorPermute(key, new[] { 0, 2, 1 }).Contiguous()),
            NumOps.FromDouble(1.0 / Math.Sqrt(width)));
        var mask = Engine.TensorBroadcastTo(
            Engine.Reshape(AiDotNet.ComputerVision.CvTensorOps<T>.CausalMask(steps, steps), new[] { 1, steps, steps }),
            new[] { batch * heads, steps, steps });
        var attended = Engine.TensorBatchMatMul(Engine.Softmax(Engine.TensorAdd(scores, mask), 2), value);

        var averaged = Engine.ReduceMean(
            Engine.Reshape(Layers[at++].Forward(attended), new[] { batch, heads, steps, width }), new[] { 1 }, keepDims: false);
        var output = Layers[at++].Forward(averaged);
        return Layers[at++].Forward(output);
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

            // Check if input has at least 3 dimensions for denormalization
            if (input.Shape.Length < 3)
                return input;

            int batchSize = input.Shape[0];
            int horizonLen = input.Shape[1];
            int features = input.Shape[2];

            // Get the stored feature dimension from instance stats
            int storedFeatures = _instanceMean.Shape[2];

            // Common case (forecast feature count matches the normalized input):
            // tape-connected broadcast denorm so the loss has a gradient path back
            // to the layers. The manual per-element copy detached the graph and
            // zeroed all gradients. Stats are constants (paper-faithful reverse).
            if (features == storedFeatures && _instanceMean.Shape[0] == batchSize)
            {
                var scaledAll = Engine.TensorMultiply(input, _instanceStd);
                return Engine.TensorAdd(scaledAll, _instanceMean);
            }

            // Mismatch fallback: denormalize the leading storedFeatures, copy the rest. Batch rows
            // past the stored statistics reuse the last stored row. Detached, as before.
            using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
            var shape = new[] { batchSize, horizonLen, features };
            var x = Engine.Reshape(input.Contiguous(), shape);
            int scaledFeatures = Math.Min(features, storedFeatures);
            if (scaledFeatures == 0)
            {
                return Engine.Reshape(x.Clone(), input._shape);
            }

            var batchRows = new int[batchSize];
            for (int b = 0; b < batchSize; b++) batchRows[b] = Math.Min(b, _instanceMean.Shape[0] - 1);
            var rowIndex = new Tensor<int>(new[] { batchSize }, new Vector<int>(batchRows));
            var headShape = new[] { batchSize, horizonLen, scaledFeatures };
            var meanRows = Engine.TensorBroadcastTo(
                Engine.TensorNarrow(Engine.TensorIndexSelect(_instanceMean, rowIndex, 0), 2, 0, scaledFeatures), headShape);
            var stdRows = Engine.TensorBroadcastTo(
                Engine.TensorNarrow(Engine.TensorIndexSelect(_instanceStd, rowIndex, 0), 2, 0, scaledFeatures), headShape);
            var head = Engine.TensorAdd(
                Engine.TensorMultiply(Engine.TensorNarrow(x, 2, 0, scaledFeatures).Contiguous(), stdRows), meanRows);
            var denormalized = scaledFeatures == features
                ? head
                : Engine.TensorConcatenate(new[] { head, Engine.TensorNarrow(x, 2, scaledFeatures, features - scaledFeatures).Contiguous() }, 2);

            return Engine.Reshape(denormalized, input._shape);
        }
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
        => ForecastWindowOps.ShiftWindow(input, predictions, _sequenceLength, steps);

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
    /// Disposes resources used by the TFT model.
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

