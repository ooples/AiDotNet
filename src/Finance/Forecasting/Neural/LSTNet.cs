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
/// LSTNet (Long Short-Term Time-series Network) model for multivariate time series forecasting.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (typically float or double).</typeparam>
/// <remarks>
/// <para>
/// LSTNet combines multiple neural network components to capture patterns at different temporal scales:
/// - Convolutional layers for short-term local patterns
/// - Recurrent layers (GRU) for long-term dependencies
/// - Skip-RNN for periodic patterns
/// - Autoregressive component for simple linear relationships
/// </para>
/// <para>
/// <b>For Beginners:</b> LSTNet is like having a team of specialists analyze your time series:
///
/// 1. <b>The Pattern Scanner (CNN)</b>: Scans through your data looking for local patterns,
///    like finding "every Monday is busy" or "there's always a dip at noon".
///
/// 2. <b>The Trend Tracker (GRU)</b>: Remembers long-term trends, like "sales have been
///    growing steadily for the past 3 months".
///
/// 3. <b>The Season Watcher (Skip-RNN)</b>: Compares the same time across different periods,
///    like comparing this Tuesday's 3 PM with last Tuesday's 3 PM.
///
/// 4. <b>The Simple Forecaster (Autoregressive)</b>: Makes basic predictions based on recent
///    values, like "if it was 100 yesterday, it's probably around 100 today".
///
/// All these specialists combine their insights to produce the final forecast.
/// </para>
/// <para>
/// <b>Reference:</b> Lai et al., "Modeling Long- and Short-Term Temporal Patterns with Deep
/// Neural Networks", SIGIR 2018. https://arxiv.org/abs/1703.07015
/// </para>
/// </remarks>
/// <example>
/// <code>
/// var architecture = new NeuralNetworkArchitecture&lt;double&gt;(
///     inputType: InputType.OneDimensional,
///     taskType: NeuralNetworkTaskType.Regression,
///     inputHeight: 168, inputWidth: 7, inputDepth: 1, outputSize: 24);
/// var model = new LSTNet&lt;double&gt;(architecture);
/// var onnxModel = new LSTNet&lt;double&gt;(architecture, "lstnet.onnx");
/// </code>
/// </example>
[ModelDomain(ModelDomain.Finance)]
[ModelDomain(ModelDomain.TimeSeries)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelCategory(ModelCategory.RecurrentNetwork)]
[ModelCategory(ModelCategory.ConvolutionalNetwork)]
[ModelTask(ModelTask.Forecasting)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[PaperOptimizer(OptimizerKind.Adam, LearningRate = 1e-3, Provenance = RecipeProvenance.ReleasedCode,
    Source = "The authors' main.py: --optim adam, --lr 0.001, --clip 10 (Optim.py cuts the gradient norm of all weights), --batch_size 128, --epochs 100.")]
[ResearchPaper("Modeling Long- and Short-Term Temporal Patterns with Deep Neural Networks", "https://arxiv.org/abs/1703.07015", Year = 2018, Authors = "Guokun Lai, Wei-Cheng Chang, Yiming Yang, Hanxiao Liu")]
public partial class LSTNet<T> : ForecastingModelBase<T>
{
    #region Execution Mode

    /// <summary>
    /// Indicates whether this network uses native layers (true) or ONNX model (false).
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Native mode means the model is built with layers that can
    /// be trained. ONNX mode means we're using a pre-trained model file.
    /// </para>
    /// </remarks>
    private readonly bool _useNativeMode;

    #endregion

    
    #region Native Mode Fields

    /// <summary>
    /// The convolutional layer for extracting local features.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This layer slides a small window over your time series,
    /// looking for patterns. It's like scanning a document for keywords.
    /// </para>
    /// </remarks>
    private ILayer<T>? _convLayer;

    /// <summary>
    /// Dropout layer after convolution for regularization.
    /// </summary>
    private ILayer<T>? _convDropout;

    /// <summary>
    /// The main recurrent layer (GRU) for long-term dependencies.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> GRU (Gated Recurrent Unit) is a type of recurrent neural
    /// network that can remember patterns from far in the past.
    /// </para>
    /// </remarks>
    private ILayer<T>? _gruLayer;

    /// <summary>
    /// Dropout layer after GRU.
    /// </summary>
    private ILayer<T>? _gruDropout;

    /// <summary>
    /// The skip recurrent layer for periodic patterns.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> The skip-RNN jumps ahead by a fixed number of time steps
    /// (like 24 for hourly data), allowing it to directly compare today's 3 PM
    /// with yesterday's 3 PM.
    /// </para>
    /// </remarks>
    private ILayer<T>? _skipGruLayer;

    /// <summary>
    /// Dropout layer after skip GRU.
    /// </summary>
    private ILayer<T>? _skipDropout;

    /// <summary>
    /// Highway layer for linear pass-through.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> The highway layer provides a direct linear connection
    /// from input to output, helping capture simple trends that don't need
    /// complex processing.
    /// </para>
    /// </remarks>
    private ILayer<T>? _highwayLayer;

    /// <summary>
    /// Layer to combine outputs from different components.
    /// </summary>
    private ILayer<T>? _combinationLayer;

    #endregion

    #region Shared Fields

    /// <summary>
    /// The optimizer for training.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> The optimizer adjusts the model's parameters during training
    /// to minimize prediction errors. Adam is a popular choice that works well in most cases.
    /// </para>
    /// </remarks>
    private readonly IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> _optimizer;

    /// <summary>
    /// The loss function for training.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> The loss function measures how wrong our predictions are.
    /// Mean Squared Error penalizes large errors more heavily than small ones.
    /// </para>
    /// </remarks>
    private readonly ILossFunction<T>? _lossFunction;
    private readonly LSTNetOptions<T> _options;

    /// <summary>
    /// The lookback window size.
    /// </summary>
    private int _lookbackWindow;

    /// <summary>
    /// The forecast horizon.
    /// </summary>
    private int _forecastHorizon;

    /// <summary>
    /// Number of input features.
    /// </summary>
    private int _numFeatures;

    /// <summary>
    /// Hidden size for main recurrent layer.
    /// </summary>
    private int _hiddenRecurrentSize;

    /// <summary>
    /// Hidden size for skip recurrent layer.
    /// </summary>
    private int _hiddenSkipSize;

    /// <summary>
    /// Number of convolutional filters.
    /// </summary>
    private int _convolutionFilters;

    /// <summary>
    /// Kernel size for convolutional layer.
    /// </summary>
    private int _convolutionKernelSize;

    /// <summary>
    /// Skip period for skip-RNN.
    /// </summary>
    private int _skipPeriod;

    /// <summary>
    /// Window size for autoregressive component.
    /// </summary>
    private int _autoregressiveWindow;

    /// <summary>
    /// Whether to use highway connections.
    /// </summary>
    private bool _useHighway;

    /// <summary>
    /// Dropout rate for regularization.
    /// </summary>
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
    public override int PatchSize => _convolutionKernelSize;

    /// <inheritdoc/>
    public override int Stride => 1;

    /// <inheritdoc/>
    public override bool IsChannelIndependent => false; // LSTNet processes all features together

    /// <inheritdoc/>
    public override bool UseNativeMode => _useNativeMode;

    #endregion

    #region Constructors

    /// <summary>
    /// Creates an LSTNet using pretrained ONNX model.
    /// </summary>
    /// <param name="architecture">The neural network architecture configuration.</param>
    /// <param name="onnxModelPath">Path to the ONNX model file.</param>
    /// <param name="options">Configuration options for the model.</param>
    /// <param name="optimizer">Optional optimizer for fine-tuning.</param>
    /// <param name="lossFunction">Optional loss function.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Use this constructor when you have a pre-trained LSTNet model
    /// in ONNX format. ONNX is a standard format that allows models trained in one
    /// framework (like PyTorch) to be used in another (like this library).
    /// </para>
    /// </remarks>
    public LSTNet(
        NeuralNetworkArchitecture<T> architecture,
        string onnxModelPath,
        LSTNetOptions<T>? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null)
        : base(architecture, lossFunction ?? new MeanAbsoluteErrorLoss<T>(), maxGradNorm: 0.0)
    {
        if (string.IsNullOrWhiteSpace(onnxModelPath))
            throw new ArgumentException("ONNX model path cannot be null or empty.", nameof(onnxModelPath));
        if (!File.Exists(onnxModelPath))
            throw new FileNotFoundException($"ONNX model not found: {onnxModelPath}");

        options ??= new LSTNetOptions<T>();
        _options = options;
        Options = _options;
        ValidateOptions(options);

        _useNativeMode = false;
        OnnxSession = new InferenceSession(onnxModelPath);
        OnnxModelPath = onnxModelPath;

        _optimizer = optimizer ?? CreateOptimizer();
        _lossFunction = lossFunction;

        _lookbackWindow = options.LookbackWindow;
        _forecastHorizon = options.ForecastHorizon;
        _numFeatures = ArchitectureAgreement.SequenceFeatureCount(architecture);
        _hiddenRecurrentSize = options.HiddenRecurrentSize;
        _hiddenSkipSize = options.HiddenSkipSize;
        _convolutionFilters = options.ConvolutionFilters;
        _convolutionKernelSize = options.ConvolutionKernelSize;
        _skipPeriod = options.SkipPeriod;
        _autoregressiveWindow = options.AutoregressiveWindow;
        _useHighway = options.UseHighway;
        _dropout = options.DropoutRate;
    }

    /// <summary>
    /// Creates an LSTNet in native mode for training from scratch.
    /// </summary>
    /// <param name="architecture">The neural network architecture configuration.</param>
    /// <param name="options">Configuration options for the model.</param>
    /// <param name="optimizer">Optional optimizer.</param>
    /// <param name="lossFunction">Optional loss function.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Use this constructor to train a new LSTNet model from scratch.
    /// LSTNet is particularly good for:
    /// - Multivariate time series (multiple related variables)
    /// - Data with multiple seasonal patterns (hourly + daily + weekly)
    /// - Traffic, electricity, and sensor data forecasting
    /// </para>
    /// </remarks>
    public LSTNet(
        NeuralNetworkArchitecture<T> architecture,
        LSTNetOptions<T>? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null)
        : base(architecture, lossFunction ?? new MeanAbsoluteErrorLoss<T>(), maxGradNorm: 0.0)
    {
        options ??= new LSTNetOptions<T>();
        _options = options;
        Options = _options;
        ValidateOptions(options);

        _useNativeMode = true;
        OnnxSession = null;
        OnnxModelPath = null;

        _optimizer = optimizer ?? CreateOptimizer();
        _lossFunction = lossFunction;

        _lookbackWindow = options.LookbackWindow;
        _forecastHorizon = options.ForecastHorizon;
        _numFeatures = ArchitectureAgreement.SequenceFeatureCount(architecture) is > 0 and var featureCount ? featureCount : 7;
        _hiddenRecurrentSize = options.HiddenRecurrentSize;
        _hiddenSkipSize = options.HiddenSkipSize;
        _convolutionFilters = options.ConvolutionFilters;
        _convolutionKernelSize = options.ConvolutionKernelSize;
        _skipPeriod = options.SkipPeriod;
        _autoregressiveWindow = options.AutoregressiveWindow;
        _useHighway = options.UseHighway;
        _dropout = options.DropoutRate;

        InitializeLayers();
    }

    #endregion

    #region Initialization

    /// <summary>
    /// Initializes the neural network layers for LSTNet.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This method sets up the building blocks of LSTNet:
    /// 1. Convolutional layer to scan for local patterns
    /// 2. GRU layer to track long-term trends
    /// 3. Skip-GRU to catch periodic patterns
    /// 4. Highway layer for direct linear relationships
    /// 5. Combination and output layers to produce predictions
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
            var layers = LayerHelper<T>.CreateDefaultLSTNetLayers(
                _lookbackWindow, _forecastHorizon, _numFeatures,
                _convolutionFilters, _convolutionKernelSize, _hiddenRecurrentSize,
                _hiddenSkipSize, _skipPeriod, _dropout).ToList();
            // LSTNet.py builds the autoregressive part only when it is used.
            if (!UsesHighway) layers.RemoveAt(layers.Count - 2);
            // The published network has one recurrent-skip layer; more are stacked on it.
            int skip = layers.FindLastIndex(layer => layer is GRULayer<T>);
            if (_options.SkipRecurrentLayers > 1 && skip > layers.FindIndex(layer => layer is GRULayer<T>))
            {
                layers.RemoveAt(skip);
                layers.InsertRange(skip, Enumerable.Range(1, _options.SkipRecurrentLayers).Select(depth => (ILayer<T>)new GRULayer<T>(
                    hiddenSize: _hiddenSkipSize,
                    returnSequences: depth < _options.SkipRecurrentLayers,
                    activation: (IActivationFunction<T>?)null,
                    recurrentActivation: null)));
            }

            Layers.AddRange(layers);

            ExtractLayerReferences();
            PinInputWidths();
        }
    }

    /// <summary>
    /// Both GRUs read the convolution's output, one step of <c>ConvolutionFilters</c> channels at a time (Lai et al.
    /// 2018, Sec. 3.3-3.4). Left lazy, the layer-chain shape walk sized them from the series' feature count, and a GRU
    /// keeps only the first input-size features of each step, so the recurrent components saw one filter of 100.
    /// </summary>
    private void PinInputWidths()
    {
        int convSteps = _lookbackWindow - _convolutionKernelSize + 1;
        if (convSteps < 1) return;
        (_gruLayer as LayerBase<T>)?.ResolveShapesOnly(new[] { 1, convSteps, _convolutionFilters });
        int skipSteps = (_lookbackWindow - _convolutionKernelSize) / _skipPeriod;
        if (skipSteps > 0)
        {
            (_skipGruLayer as LayerBase<T>)?.ResolveShapesOnly(new[] { 1, skipSteps, _convolutionFilters });
            foreach (var layer in StackedSkipLayers()) layer.ResolveShapesOnly(new[] { 1, skipSteps, _hiddenSkipSize });
        }

        int joined = _hiddenRecurrentSize + (_skipGruLayer is null ? 0 : _skipPeriod * _hiddenSkipSize);
        (_highwayLayer as DenseLayer<T>)?.ResolveFromShape(new[] { 1, Math.Min(_autoregressiveWindow, _lookbackWindow) });
        (_combinationLayer as DenseLayer<T>)?.ResolveFromShape(new[] { 1, joined });
    }

    /// <summary>
    /// Extracts references to specific layers from the layer collection.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> After creating all the layers, we need to know which layer
    /// does what. This method organizes them so we can use them correctly during
    /// the forward pass.
    /// </para>
    /// </remarks>
    private void ExtractLayerReferences()
    {
        // The order CreateDefaultLSTNetLayers builds: Conv1D, [dropout], GRU, [dropout], [skip GRU, [dropout]],
        // highway dense, output dense.
        int idx = 0;
        bool hasSkip = (_lookbackWindow - _convolutionKernelSize) / _skipPeriod > 0;

        _convLayer = idx < Layers.Count ? Layers[idx++] : null;
        _convDropout = _dropout > 0 && idx < Layers.Count ? Layers[idx++] : null;
        _gruLayer = idx < Layers.Count ? Layers[idx++] : null;
        _gruDropout = _dropout > 0 && idx < Layers.Count ? Layers[idx++] : null;
        _skipGruLayer = hasSkip && idx < Layers.Count ? Layers[idx++] : null;
        while (hasSkip && idx < Layers.Count && Layers[idx] is GRULayer<T>) idx++; // SkipRecurrentLayers above 1
        _skipDropout = hasSkip && _dropout > 0 && idx < Layers.Count ? Layers[idx++] : null;
        // Files saved before keep a highway layer that UseHighway = false leaves unused.
        _highwayLayer = Layers.Count - idx > 1 ? Layers[idx++] : null;
        _combinationLayer = idx < Layers.Count ? Layers[idx++] : null;
    }

    /// <summary>
    /// Validates that custom layers meet LSTNet architectural requirements.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> If you provide your own layers instead of using defaults,
    /// this method checks that they can work together properly.
    /// </para>
    /// </remarks>
    protected override void ValidateCustomLayers(List<ILayer<T>> layers)
    {
        base.ValidateCustomLayers(layers);
        if (layers.Count < 4)
        {
            throw new ArgumentException(
                "LSTNet requires at least 4 layers: convolution, GRU, skip-GRU, and output.",
                nameof(layers));
        }
    }

    /// <summary>
    /// Validates the LSTNet options.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This ensures all configuration values make sense before
    /// we try to build the network. For example, the lookback window must be positive.
    /// </para>
    /// </remarks>
    private static void ValidateOptions(LSTNetOptions<T> options)
    {
        var errors = new List<string>();

        if (options.LookbackWindow < 1)
            errors.Add("LookbackWindow must be at least 1.");
        if (options.ForecastHorizon < 1)
            errors.Add("ForecastHorizon must be at least 1.");
        if (options.HiddenRecurrentSize < 1)
            errors.Add("HiddenRecurrentSize must be at least 1.");
        if (options.HiddenSkipSize < 1)
            errors.Add("HiddenSkipSize must be at least 1.");
        if (options.ConvolutionFilters < 1)
            errors.Add("ConvolutionFilters must be at least 1.");
        if (options.ConvolutionKernelSize < 1)
            errors.Add("ConvolutionKernelSize must be at least 1.");
        if (options.SkipPeriod < 1)
            errors.Add("SkipPeriod must be at least 1.");
        if (options.SkipRecurrentLayers < 1)
            errors.Add("SkipRecurrentLayers must be at least 1.");
        if (options.AutoregressiveWindow < 0)
            errors.Add("AutoregressiveWindow must be at least 0 (0 leaves the autoregressive part out).");
        if (!(options.LearningRate > 0) || double.IsInfinity(options.LearningRate))
            errors.Add("LearningRate must be a positive number.");
        if (options.Epochs < 1)
            errors.Add("Epochs must be at least 1.");
        if (options.BatchSize < 1)
            errors.Add("BatchSize must be at least 1.");
        if (double.IsNaN(options.DropoutRate) || options.DropoutRate < 0 || options.DropoutRate >= 1)
            errors.Add("DropoutRate must be between 0 and 1 (exclusive).");
        if (options.ConvolutionKernelSize >= options.LookbackWindow)
            errors.Add("ConvolutionKernelSize must be less than LookbackWindow.");

        if (errors.Count > 0)
            throw new ArgumentException($"Invalid options: {string.Join(", ", errors)}");
    }

    #endregion

    #region NeuralNetworkBase Overrides

    /// <inheritdoc/>
    public override bool SupportsTraining => _useNativeMode;

    // Optim.py and main.py of the authors: Adam, the gradient norm of all weights cut to 10, no weight decay.
    private IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> CreateOptimizer() =>
        new AdamOptimizer<T, Tensor<T>, Tensor<T>>(this, new AdamOptimizerOptions<T, Tensor<T>, Tensor<T>>
        {
            InitialLearningRate = _options.LearningRate,
            Seed = _options.Seed,
            UseAdaptiveBetas = false,
            MaxIterations = _options.Epochs,
            BatchSize = _options.BatchSize,
            EnableGradientClipping = true,
            GradientClippingMethod = GradientClippingMethod.ByNorm,
            MaxGradientNorm = 10.0,
        });

    // The recurrent-skip layers after the first.
    private IEnumerable<GRULayer<T>> StackedSkipLayers() =>
        _skipGruLayer is null
            ? Enumerable.Empty<GRULayer<T>>()
            : Layers.SkipWhile(layer => !ReferenceEquals(layer, _skipGruLayer)).Skip(1).TakeWhile(layer => layer is GRULayer<T>).Cast<GRULayer<T>>();

    private bool UsesHighway => _useHighway && _autoregressiveWindow > 0;

    /// <inheritdoc/>
    protected override IReadOnlyList<Training.TrainingObjective<T>>? DefineTrainingObjectives(Tensor<T> input, Tensor<T> target)
        => _useNativeMode
            ? new[]
            {
                new Training.TrainingObjective<T>(new[] { input, target }, data => TrainingLoss(data[0], data[1]))
                {
                    Parameters = () => Training.TapeTrainingStep<T>.CollectParameters(Layers),
                    Optimizer = _optimizer,
                },
            }
            : null;

    /// <summary>
    /// The loss of one training step: the given loss function or, without one, the authors' default, the sum of the absolute
    /// errors (main.py: --L1Loss True, nn.L1Loss(size_average=False)).
    /// </summary>
    internal Tensor<T> TrainingLoss(Tensor<T> input, Tensor<T> target)
    {
        var forecast = ForwardForTraining(input);
        target = MatchForecast(forecast, target);
        if (_lossFunction is not null) return _lossFunction.ComputeTapeLoss(forecast, target);
        var error = Engine.TensorAbs(Engine.TensorSubtract(forecast, target));
        return Engine.ReduceSum(Engine.Reshape(error, new[] { 1, error.Length }), new[] { 0, 1 }, keepDims: false);
    }

    /// <inheritdoc/>
    private protected override T HeldOutObjective(Tensor<T> input, Tensor<T> target, ILossFunction<T> loss)
        => EvaluateOnTrainingForward(input, forecast => loss.ComputeTapeLoss(forecast, MatchForecast(forecast, target)));

    // A univariate target may carry a trailing series axis of one that the forecast does not have.
    private Tensor<T> MatchForecast(Tensor<T> forecast, Tensor<T> target)
    {
        if (target.Length != forecast.Length)
            throw new ArgumentException(
                $"LSTNet target [{string.Join(",", target.Shape.ToArray())}] does not fit the forecast " +
                $"[{string.Join(",", forecast.Shape.ToArray())}] (windows, horizon, series).", nameof(target));
        return Engine.Reshape(target, forecast.Shape.ToArray());
    }

    /// <inheritdoc/>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the LSTNet model, Predict produces predictions from input data. This is the main inference step of the LSTNet architecture.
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
    /// <b>For Beginners:</b> In the LSTNet model, GetModelMetadata performs a supporting step in the workflow. It keeps the LSTNet architecture pipeline consistent.
    /// </para>
    /// </remarks>
    public override ModelMetadata<T> GetModelMetadata()
    {
        return new ModelMetadata<T>
        {
            AdditionalInfo = new Dictionary<string, object>
            {
                { "NetworkType", "LSTNet" },
                { "LookbackWindow", _lookbackWindow },
                { "ForecastHorizon", _forecastHorizon },
                { "NumFeatures", _numFeatures },
                { "HiddenRecurrentSize", _hiddenRecurrentSize },
                { "HiddenSkipSize", _hiddenSkipSize },
                { "ConvolutionFilters", _convolutionFilters },
                { "SkipPeriod", _skipPeriod },
                { "UseHighway", _useHighway },
                { "UseNativeMode", _useNativeMode },
                { "ParameterCount", GetParameterCount() }
            },
            ModelDataProvider = () => _useNativeMode ? this.Serialize() : Array.Empty<byte>()
        };
    }

    /// <summary>
    /// Writes LSTNet-specific configuration during serialization.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Serialization saves the model to a file so it can be
    /// loaded later. This method saves all the configuration values.
    /// </para>
    /// </remarks>


    /// <summary>
    /// Reads LSTNet-specific configuration during deserialization.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This reads back the configuration when loading a saved model.
    /// </para>
    /// </remarks>


    #endregion

    #region IForecastingModel Implementation

    /// <inheritdoc/>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the LSTNet model, Forecast produces predictions from input data. This is the main inference step of the LSTNet architecture.
    /// </para>
    /// </remarks>
    protected override Tensor<T> ForecastCore(Tensor<T> historicalData, double[]? quantiles)
    {
        return _useNativeMode ? ForecastNative(historicalData) : ForecastOnnx(historicalData);
    }

    /// <inheritdoc/>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the LSTNet model, AutoregressiveForecast produces predictions from input data. This is the main inference step of the LSTNet architecture.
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
    /// <b>For Beginners:</b> In the LSTNet model, Evaluate performs a supporting step in the workflow. It keeps the LSTNet architecture pipeline consistent.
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
    /// <b>For Beginners:</b> In the LSTNet model, ApplyInstanceNormalization performs a supporting step in the workflow. It keeps the LSTNet architecture pipeline consistent.
    /// </para>
    /// </remarks>
    public override Tensor<T> ApplyInstanceNormalization(Tensor<T> input)
    {
        // LSTNet doesn't typically use instance normalization
        return input;
    }

    /// <inheritdoc/>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the LSTNet model, GetFinancialMetrics calculates evaluation metrics. This summarizes how the LSTNet architecture is performing.
    /// </para>
    /// </remarks>
    public override Dictionary<string, T> GetFinancialMetrics()
    {
        T lastLoss = LastLoss is not null ? LastLoss : NumOps.Zero;
        return new Dictionary<string, T>
        {
            ["LookbackWindow"] = NumOps.FromDouble(_lookbackWindow),
            ["ForecastHorizon"] = NumOps.FromDouble(_forecastHorizon),
            ["NumFeatures"] = NumOps.FromDouble(_numFeatures),
            ["HiddenRecurrentSize"] = NumOps.FromDouble(_hiddenRecurrentSize),
            ["SkipPeriod"] = NumOps.FromDouble(_skipPeriod),
            ["LastLoss"] = lastLoss
        };
    }

    #endregion

    #region Forward/Backward Pass

    /// <summary>
    /// Performs the forward pass through the LSTNet.
    /// </summary>
    /// <param name="input">Input tensor of shape [batch, lookback_window, features].</param>
    /// <returns>Output tensor of shape [batch, forecast_horizon].</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> The forward pass is how data flows through the network:
    ///
    /// 1. <b>Convolution</b>: Scans for local patterns in the input
    /// 2. <b>GRU</b>: Processes the conv output to capture long-term trends
    /// 3. <b>Skip-GRU</b>: Looks at periodic patterns by sampling at skip intervals
    /// 4. <b>Highway</b>: Provides a direct linear path from input to output
    /// 5. <b>Combine</b>: Merges all these signals into the final forecast
    /// </para>
    /// </remarks>
    private Tensor<T> Forward(Tensor<T> input) => Forward(input, null);

    private Tensor<T> Forward(Tensor<T> input, Dictionary<string, Tensor<T>>? activations)
    {
        // [batch, P, m]; every component keeps the batch axis, so the forecast has one row per window.
        if (_convLayer is not null && !ReferenceEquals(_convLayer, Layers[0])) ExtractLayerReferences();
        var window = AsSequence(input);
        int batchSize = window.Shape[0];
        int steps = window.Shape[1];

        // === Component 1: Convolution (Sec. 3.2): ReLU(Conv(k, m)) over time, no padding -> [B, P - k + 1, filters] ===
        Tensor<T> convOutput = window;
        if (_convLayer is not null)
        {
            convOutput = _convLayer is Conv1DLayer<T>
                ? CausalConv1D(_convLayer, window, 0)
                : _convLayer.Forward(window);
        }

        if (_convDropout is not null)
        {
            convOutput = _convDropout.Forward(convOutput);
        }

        activations?.Add("Convolution", convOutput.Clone());

        // === Component 2: Recurrent component (Sec. 3.3): the GRU's last hidden state [B, hidR] ===
        Tensor<T> combined = convOutput;
        if (_gruLayer is not null)
        {
            combined = _gruLayer.Forward(convOutput);
            if (_gruDropout is not null)
                combined = _gruDropout.Forward(combined);
            activations?.Add("Recurrent", combined.Clone());
        }

        // === Component 3: Recurrent-skip component (Sec. 3.4) ===
        // The last pt * p convolved steps form p sub-sequences, phase j holding steps j, j + p, ..., j + (pt - 1)p
        // (the reference's view(B, C, pt, p).permute(2, 0, 3, 1)). One GRU runs over all B * p of them, and the p final
        // hidden states of a window are concatenated after h_R.
        if (_skipGruLayer is not null && convOutput.Rank == 3)
        {
            int convSteps = convOutput.Shape[1];
            int channels = convOutput.Shape[2];
            int periods = convSteps / _skipPeriod;
            int skipSteps = Math.Min(periods, (steps - _convolutionKernelSize) / _skipPeriod);
            if (skipSteps > 0)
            {
                int span = skipSteps * _skipPeriod;
                var recent = Engine.TensorNarrow(convOutput, 1, convSteps - span, span).Contiguous();       // [B, pt*p, C]
                var phases = Engine.Reshape(recent, new[] { batchSize, skipSteps, _skipPeriod, channels });
                var byPhase = Engine.TensorPermute(phases, new[] { 0, 2, 1, 3 }).Contiguous();               // [B, p, pt, C]
                var sequences = Engine.Reshape(byPhase, new[] { batchSize * _skipPeriod, skipSteps, channels });
                var skipHidden = _skipGruLayer.Forward(sequences);                                           // [B*p, hidS]
                foreach (var layer in StackedSkipLayers()) skipHidden = layer.Forward(skipHidden);
                var skipOutput = Engine.Reshape(skipHidden, new[] { batchSize, _skipPeriod * skipHidden.Shape[1] });
                if (_skipDropout is not null)
                    skipOutput = _skipDropout.Forward(skipOutput);
                activations?.Add("RecurrentSkip", skipOutput.Clone());
                combined = Engine.TensorConcatenate(new[] { combined, skipOutput }, 1);
            }
        }

        // === Component 5: Output (Sec. 3.5): a linear map to the horizon of every series, [B, H, m] ===
        Tensor<T> output = combined;
        if (_combinationLayer is not null)
        {
            output = _combinationLayer.Forward(combined);
        }

        output = Engine.Reshape(output, new[] { batchSize, _forecastHorizon, _numFeatures });

        // === Component 4: Autoregressive (highway) component (Sec. 3.6) ===
        // Each series' last q values map linearly to its horizon (weights shared across series), added to the output.
        if (UsesHighway && _highwayLayer is not null)
        {
            int q = Math.Min(_autoregressiveWindow, steps);
            var lastValues = Engine.TensorNarrow(window, 1, steps - q, q);                                  // [B, q, m]
            var perSeries = Engine.Reshape(
                Engine.TensorPermute(lastValues, new[] { 0, 2, 1 }).Contiguous(),
                new[] { batchSize * _numFeatures, q });                                                      // [B*m, q]
            var highway = Engine.Reshape(_highwayLayer.Forward(perSeries), new[] { batchSize, _numFeatures, _forecastHorizon });
            output = Engine.TensorAdd(output, Engine.TensorPermute(highway, new[] { 0, 2, 1 }).Contiguous());
        }

        // A univariate forecast is [B, H]; a multivariate one keeps the series axis. An unbatched window loses the batch axis.
        Tensor<T> forecast = _numFeatures == 1
            ? Engine.Reshape(output, new[] { batchSize, _forecastHorizon })
            : output;
        if (IsUnbatchedSeries(input))
            forecast = _numFeatures == 1
                ? Engine.Reshape(forecast, new[] { _forecastHorizon })
                : Engine.Reshape(forecast, new[] { _forecastHorizon, _numFeatures });
        activations?.Add("Forecast", forecast.Clone());
        return forecast;
    }

    /// <summary>A bare series <c>[steps]</c> or one <c>[steps, features]</c> window.</summary>
    private bool IsUnbatchedSeries(Tensor<T> input)
        => input.Rank == 1 || (input.Rank == 2 && (_numFeatures != 1 || input.Shape[1] == 1));

    /// <summary>
    /// The input as <c>[batch, steps, features]</c>: a bare series <c>[steps]</c>, a univariate batch
    /// <c>[batch, steps]</c> and one <c>[steps, features]</c> window gain the missing axes.
    /// </summary>
    private Tensor<T> AsSequence(Tensor<T> input)
    {
        if (input.Rank == 1)
            return Engine.Reshape(input, new[] { 1, input.Length / _numFeatures, _numFeatures });
        if (input.Rank == 2 && !IsUnbatchedSeries(input))
            return Engine.Reshape(input, new[] { input.Shape[0], input.Shape[1], 1 });
        if (input.Rank == 2)
            return Engine.Reshape(input, new[] { 1, input.Shape[0], input.Shape[1] });
        return input;
    }

    /// <inheritdoc/>
    /// <remarks>The layers are not a plain chain (the skip GRU reads phase-interleaved sub-sequences of the convolution
    /// and the highway reads the raw window), so the activations are those of <see cref="Forward(Tensor{T})"/>.</remarks>
    public override Dictionary<string, Tensor<T>> GetNamedLayerActivations(Tensor<T> input)
    {
        if (input is null) throw new ArgumentNullException(nameof(input));
        var activations = new Dictionary<string, Tensor<T>>();
        if (!_useNativeMode || Layers.Count == 0)
            return activations;
        InInferenceMode(() => Forward(input, activations));
        return activations;
    }

    /// <summary>
    /// Performs native mode forecasting.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This runs the forward pass without updating the network.
    /// Used when making actual predictions (not training).
    /// </para>
    /// </remarks>
    private Tensor<T> ForecastNative(Tensor<T> input)
    {
        // No training-mode switch here: Forecast and PredictCore run this in inference mode, and the training
        // forward reaches it too, where dropout and batch normalization keep their training behaviour.
        return Forward(input);
    }

    /// <summary>
    /// Performs ONNX mode forecasting.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This runs predictions using a pre-trained ONNX model
    /// loaded from a file.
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
    /// Shifts the input tensor by incorporating new predictions.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> For autoregressive forecasting, we take our prediction,
    /// add it to our input history, and shift everything over. This lets us make
    /// predictions further into the future.
    /// </para>
    /// </remarks>
    protected override Tensor<T> ShiftInputWithPredictions(Tensor<T> input, Tensor<T> predictions, int stepsUsed)
    {
        int batchSize = input.Shape[0];
        int seqLen = input.Shape.Length > 1 ? input.Shape[1] : input.Length / batchSize;
        int features = input.Shape.Length > 2 ? input.Shape[2] : 1;

        var shifted = new Tensor<T>(input._shape);
        var source = input.Data.Span;
        var target = shifted.Data.Span;
        var forecast = predictions.Data.Span;

        // A forecast row is H values (univariate) or H x m values (one per series per step).
        int rowLength = predictions.Length / batchSize;
        int perStep = Math.Max(1, rowLength / Math.Max(1, _forecastHorizon));
        int keep = Math.Max(0, seqLen - stepsUsed);

        for (int b = 0; b < batchSize; b++)
        {
            // Shift old values left
            int rowStart = b * seqLen * features;
            if (keep > 0)
                source.Slice(rowStart + stepsUsed * features, keep * features).CopyTo(target.Slice(rowStart, keep * features));

            // Append the forecast: each series takes its own value, or a univariate forecast fills every feature.
            for (int t = 0; t < Math.Min(stepsUsed, seqLen); t++)
            {
                int dst = rowStart + (seqLen - stepsUsed + t) * features;
                int src = b * rowLength + t * perStep;
                if (dst < 0 || src >= predictions.Length)
                    continue;
                if (perStep == features)
                    forecast.Slice(src, features).CopyTo(target.Slice(dst, features));
                else
                    target.Slice(dst, features).Fill(forecast[src]);
            }
        }

        return shifted;
    }

    /// <summary>
    /// Concatenates multiple prediction tensors into a single result.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> When we predict multiple horizons at once, we need to
    /// combine them into a single continuous forecast.
    /// </para>
    /// </remarks>
    protected override Tensor<T> ConcatenatePredictions(List<Tensor<T>> predictions, int totalSteps)
    {
        // A multivariate forecast is [B, H, m]: the steps concatenate on the horizon axis.
        if (predictions.Count > 0 && predictions.TrueForAll(p => p.Rank == 3))
        {
            using var noGradMulti = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
            var pieces = new List<Tensor<T>>();
            int done = 0;
            foreach (var p in predictions)
            {
                int take = Math.Min(p.Shape[1], totalSteps - done);
                if (take <= 0)
                    break;
                pieces.Add(Engine.TensorNarrow(p, 1, 0, take).Contiguous());
                done += take;
            }
            return pieces.Count == 1 ? pieces[0] : Engine.TensorConcatenate(pieces.ToArray(), 1);
        }

        if (predictions.Count == 0)
            return new Tensor<T>(new[] { 1, totalSteps });

        int batchSize = predictions[0].Shape[0];
        if (batchSize > 0 && totalSteps > 0 && predictions.TrueForAll(p => p.Length / batchSize * batchSize <= p.Length))
        {
            // Row b takes the leading steps of each prediction's row b (rows are p.Length / batchSize long), then zeros (detached).
            using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
            var parts = new List<Tensor<T>>();
            int filled = 0;
            foreach (var p in predictions)
            {
                int rowLength = p.Length / batchSize;
                int take = Math.Min(rowLength, totalSteps - filled);
                if (take <= 0)
                    continue;
                var rows = Engine.Reshape(
                    Engine.TensorNarrow(Engine.Reshape(p.Contiguous(), new[] { p.Length }), 0, 0, batchSize * rowLength).Contiguous(),
                    new[] { batchSize, rowLength });
                parts.Add(Engine.TensorSlice(rows, new[] { 0, 0 }, new[] { batchSize, take }));
                filled += take;
            }
            if (filled < totalSteps)
                parts.Add(new Tensor<T>(new[] { batchSize, totalSteps - filled }));
            return parts.Count == 1 ? parts[0].Contiguous() : Engine.TensorConcatenate(parts.ToArray(), 1);
        }

        var result = new Tensor<T>(new[] { batchSize, totalSteps });

        int currentStep = 0;
        foreach (var pred in predictions)
        {
            int predLen = pred.Length / batchSize;
            int stepsToCopy = Math.Min(predLen, totalSteps - currentStep);

            for (int b = 0; b < batchSize; b++)
            {
                for (int t = 0; t < stepsToCopy; t++)
                {
                    int srcIdx = b * predLen + t;
                    int dstIdx = b * totalSteps + currentStep + t;

                    if (srcIdx < pred.Length && dstIdx < result.Length)
                    {
                        result.Data.Span[dstIdx] = pred.Data.Span[srcIdx];
                    }
                }
            }

            currentStep += stepsToCopy;
            if (currentStep >= totalSteps) break;
        }

        return result;
    }

    #endregion

    #region IDisposable

    /// <summary>
    /// Releases managed resources used by this model.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This cleans up memory when the model is no longer needed.
    /// The ONNX session in particular needs to be properly disposed.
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

