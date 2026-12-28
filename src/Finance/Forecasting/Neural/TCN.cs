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
/// TCN (Temporal Convolutional Network) model for time series forecasting.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (typically float or double).</typeparam>
/// <remarks>
/// <para>
/// TCN uses dilated causal convolutions to model temporal sequences. It offers several advantages
/// over recurrent networks:
/// - Parallel computation (faster training)
/// - Flexible receptive field through dilation
/// - No vanishing gradient problem
/// - Better handling of long sequences
/// </para>
/// <para>
/// <b>For Beginners:</b> TCN is a modern alternative to LSTM/GRU for sequence modeling.
///
/// <b>Key Innovation - Dilated Convolutions:</b>
/// Imagine reading a book. Regular convolution reads 3 consecutive words at a time.
/// Dilated convolution can skip words to cover more context:
/// - Dilation 1: Reads words 1, 2, 3
/// - Dilation 2: Reads words 1, 3, 5 (skipping every other word)
/// - Dilation 4: Reads words 1, 5, 9 (skipping 3 words)
///
/// By stacking layers with increasing dilation, TCN can "see" very far into the past
/// efficiently. With 8 layers and kernel size 3, it can consider over 1000 past time steps!
///
/// <b>Causal Convolutions:</b>
/// TCN only looks at past and present values, never future ones. This makes it suitable
/// for real-time prediction where you can't peek ahead.
///
/// <b>Residual Connections:</b>
/// Each block adds its input to its output: output = block(input) + input
/// This helps gradients flow during training and allows the network to learn
/// when to ignore certain blocks.
/// </para>
/// <para>
/// <b>Reference:</b> Bai et al., "An Empirical Evaluation of Generic Convolutional and
/// Recurrent Networks for Sequence Modeling", 2018. https://arxiv.org/abs/1803.01271
/// </para>
/// </remarks>
/// <example>
/// <code>
/// var architecture = new NeuralNetworkArchitecture&lt;double&gt;(
///     inputType: InputType.OneDimensional,
///     taskType: NeuralNetworkTaskType.Regression,
///     inputHeight: 60, inputWidth: 1, inputDepth: 1, outputSize: 24);
/// var model = new TCN&lt;double&gt;(architecture);
/// var onnxModel = new TCN&lt;double&gt;(architecture, "tcn.onnx");
/// </code>
/// </example>
[ModelDomain(ModelDomain.Finance)]
[ModelDomain(ModelDomain.TimeSeries)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelCategory(ModelCategory.ConvolutionalNetwork)]
[ModelTask(ModelTask.Forecasting)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("An Empirical Evaluation of Generic Convolutional and Recurrent Networks for Sequence Modeling", "https://arxiv.org/abs/1803.01271", Year = 2018, Authors = "Shaojie Bai, J. Zico Kolter, Vladlen Koltun")]
[PaperOptimizer(OptimizerKind.Adam, LearningRate = 0.002,
                Source = "Bai et al. 2018, Sec. 5 (Experiments): 'the Adam optimizer with learning rate 0.002 for TCN'. Gradient clipping is used but the paper gives a range [0.3, 1] rather than a value, so it is not declared. Verified against the paper.")]
public partial class TCN<T> : ForecastingModelBase<T>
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
    private bool _useNativeMode;

    #endregion


    // Projections alias the first and last canonical layers. The residual blocks
    // between them are traversed directly so checkpoint loads can change their count.
    private ILayer<T>? _inputProjection;
    private ILayer<T>? _outputProjection;

    #region Shared Fields

    /// <summary>
    /// The optimizer for training.
    /// </summary>
    private readonly IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> _optimizer;

    /// <summary>
    /// The loss function for training.
    /// </summary>
    private readonly ILossFunction<T> _lossFunction;
    private readonly TCNOptions<T> _options;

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
    /// Number of channels in each layer.
    /// </summary>
    private int _numChannels;

    /// <summary>
    /// Kernel size for convolutions.
    /// </summary>
    private int _kernelSize;

    /// <summary>
    /// Number of TCN layers.
    /// </summary>
    private int _numLayers;

    /// <summary>
    /// Dropout rate for regularization.
    /// </summary>
    private double _dropout;

    /// <summary>
    /// Whether to use residual connections.
    /// </summary>
    private bool _useResidualConnections;

    #endregion

    #region IForecastingModel Properties

    /// <inheritdoc/>
    public override int SequenceLength => _lookbackWindow;

    /// <inheritdoc/>
    public override int PredictionHorizon => _forecastHorizon;

    /// <inheritdoc/>
    public override int NumFeatures => _numFeatures;

    /// <inheritdoc/>
    public override int PatchSize => _kernelSize;

    /// <inheritdoc/>
    public override int Stride => 1;

    /// <inheritdoc/>
    public override bool IsChannelIndependent => false;

    /// <inheritdoc/>
    public override bool UseNativeMode => _useNativeMode;

    #endregion

    #region Constructors

    /// <summary>
    /// Creates a TCN using pretrained ONNX model.
    /// </summary>
    /// <param name="architecture">The neural network architecture configuration.</param>
    /// <param name="onnxModelPath">Path to the ONNX model file.</param>
    /// <param name="options">Configuration options for the model.</param>
    /// <param name="optimizer">Optional optimizer for fine-tuning.</param>
    /// <param name="lossFunction">Optional loss function.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Use this constructor when you have a pre-trained TCN model
    /// in ONNX format from frameworks like PyTorch or TensorFlow.
    /// </para>
    /// </remarks>
    public TCN(
        NeuralNetworkArchitecture<T> architecture,
        string onnxModelPath,
        TCNOptions<T>? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null)
        : base(architecture, lossFunction ?? new MeanSquaredErrorLoss<T>(), 1.0)
    {
        if (string.IsNullOrWhiteSpace(onnxModelPath))
            throw new ArgumentException("ONNX model path cannot be null or empty.", nameof(onnxModelPath));
        if (!File.Exists(onnxModelPath))
            throw new FileNotFoundException($"ONNX model not found: {onnxModelPath}");

        options ??= new TCNOptions<T>();
        _options = options;
        Options = _options;
        ValidateOptions(options);

        _useNativeMode = false;
        OnnxSession = new InferenceSession(onnxModelPath);
        OnnxModelPath = onnxModelPath;

        _optimizer = optimizer ?? CreateTcnOptimizer();
        _lossFunction = lossFunction ?? new MeanSquaredErrorLoss<T>();

        _lookbackWindow = options.LookbackWindow;
        _forecastHorizon = options.ForecastHorizon;
        _numFeatures = ArchitectureAgreement.SequenceFeatureCount(architecture) is > 0 and var featureCount ? featureCount : 1;
        _numChannels = options.NumChannels;
        _kernelSize = options.KernelSize;
        _numLayers = options.NumLayers;
        _dropout = options.DropoutRate;
        _useResidualConnections = options.UseResidualConnections;
    }

    /// <summary>
    /// Creates a TCN in native mode for training from scratch.
    /// </summary>
    /// <summary>
    /// Initializes a new TCN with default architecture for univariate time series forecasting.
    /// </summary>
    public TCN()
        : this(new NeuralNetworkArchitecture<T>(
            inputType: InputType.OneDimensional,
            taskType: NeuralNetworkTaskType.Regression,
            inputSize: 1,
            // The forecast spans the default options' 24-step horizon (#2147).
            outputSize: 24))
    {
    }

    /// <summary>
    /// Creates a TCN model using the specified architecture.
    /// </summary>
    /// <param name="architecture">The neural network architecture configuration.</param>
    /// <param name="options">Configuration options for the model.</param>
    /// <param name="optimizer">Optional optimizer. When supplied, its learning rate, iteration count and batch
    /// size take precedence over the TCN options. Otherwise the model uses Adam with the options' learning rate
    /// and the time-series view uses their epoch count and batch size.</param>
    /// <param name="lossFunction">Optional loss function.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Use this constructor to train a new TCN model from scratch.
    /// TCN is particularly good for:
    /// - Long sequences where RNNs struggle
    /// - When you need fast training (parallelization)
    /// - Audio processing, financial time series, weather forecasting
    /// </para>
    /// </remarks>
    public TCN(
        NeuralNetworkArchitecture<T> architecture,
        TCNOptions<T>? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null)
        : base(architecture, lossFunction ?? new MeanSquaredErrorLoss<T>(), 1.0)
    {
        options ??= new TCNOptions<T>();
        _options = options;
        Options = _options;
        ValidateOptions(options);

        _useNativeMode = true;
        OnnxSession = null;
        OnnxModelPath = null;

        _optimizer = optimizer ?? CreateTcnOptimizer();
        _lossFunction = lossFunction ?? new MeanSquaredErrorLoss<T>();

        _lookbackWindow = options.LookbackWindow;
        _forecastHorizon = options.ForecastHorizon;
        _numFeatures = ArchitectureAgreement.SequenceFeatureCount(architecture) is > 0 and var featureCount ? featureCount : 1;
        _numChannels = options.NumChannels;
        _kernelSize = options.KernelSize;
        _numLayers = options.NumLayers;
        _dropout = options.DropoutRate;
        _useResidualConnections = options.UseResidualConnections;

        InitializeLayers();
    }

    #endregion

    #region Initialization

    /// <summary>
    /// Initializes the neural network layers for TCN.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This method sets up the building blocks of TCN:
    /// 1. Input projection to channel dimension
    /// 2. Multiple TCN blocks with increasing dilation
    /// 3. Output projection to forecast horizon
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
            Layers.AddRange(LayerHelper<T>.CreateDefaultTCNLayers(
                _lookbackWindow, _forecastHorizon, _numFeatures,
                _numChannels, _kernelSize, _numLayers, _dropout, _useResidualConnections));
            // The parameters exist before the first forward pass.
            ((DenseLayer<T>)Layers[Layers.Count - 1]).ResolveFromShape(new[] { 1, _numChannels });
        }
        if (Layers.Count >= 2)
        {
            _inputProjection = Layers[0];
            _outputProjection = Layers[Layers.Count - 1];
        }
    }

    /// <summary>
    /// Validates that custom layers meet TCN architectural requirements.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> If you provide your own layers, this checks they can work together.
    /// </para>
    /// </remarks>
    protected override void ValidateCustomLayers(List<ILayer<T>> layers)
    {
        base.ValidateCustomLayers(layers);
        if (layers.Count < 3)
        {
            throw new ArgumentException(
                "TCN requires at least 3 layers: input projection, TCN block, and output projection.",
                nameof(layers));
        }
    }

    /// <inheritdoc/>
    protected override bool AreLayersCompatible(ILayer<T> prevLayer, ILayer<T> currentLayer)
        => CausalChannelsAgree(prevLayer, currentLayer) ?? base.AreLayersCompatible(prevLayer, currentLayer);

    // The time-series view takes the training schedule from the active optimizer. Configure
    // only the model's own recipe here so constructor and builder overrides keep their settings.
    private IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> CreateTcnOptimizer()
    {
        var optimizer = CreateRecipeOptimizer(_options.LearningRate);
        var settings = optimizer.GetOptions();
        settings.MaxIterations = _options.Epochs;
        if (settings is AdamOptimizerOptions<T, Tensor<T>, Tensor<T>> adam)
        {
            adam.BatchSize = _options.BatchSize;
            adam.UseAdaptiveBetas = false;
        }
        return optimizer;
    }

    /// <summary>
    /// Validates the TCN options.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This ensures all configuration values make sense before building.
    /// </para>
    /// </remarks>
    private static void ValidateOptions(TCNOptions<T> options)
    {
        var errors = new List<string>();

        if (options.LookbackWindow < 1)
            errors.Add("LookbackWindow must be at least 1.");
        if (options.ForecastHorizon < 1)
            errors.Add("ForecastHorizon must be at least 1.");
        if (options.NumChannels < 1)
            errors.Add("NumChannels must be at least 1.");
        if (options.KernelSize < 2)
            errors.Add("KernelSize must be at least 2.");
        if (options.NumLayers < 1)
            errors.Add("NumLayers must be at least 1.");
        if (options.Epochs < 1)
            errors.Add("Epochs must be at least 1.");
        if (options.BatchSize < 1)
            errors.Add("BatchSize must be at least 1.");
        if (options.NumLayers > 30)
            errors.Add("NumLayers must be at most 30, because each block doubles the dilation.");
        if (double.IsNaN(options.DropoutRate) || options.DropoutRate < 0 || options.DropoutRate >= 1)
            errors.Add("DropoutRate must be between 0 and 1 (exclusive).");

        if (errors.Count > 0)
            throw new ArgumentException($"Invalid options: {string.Join(", ", errors)}");
    }

    #endregion

    #region NeuralNetworkBase Overrides

    // Files of earlier releases also list the layers of Layers under these names, without a copy of their weights. Forward runs
    // the layers of such a file from Layers.
    private protected override bool IsUnusedSavedLayerGroup(string stableId)
        => stableId is "AiDotNet.Finance.Forecasting.Neural.TCN<T>::_tcnBlocks"
            || base.IsUnusedSavedLayerGroup(stableId);

    /// <inheritdoc/>
    public override bool SupportsTraining => _useNativeMode;

    /// <inheritdoc/>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the TCN model, Predict produces predictions from input data. This is the main inference step of the TCN architecture.
    /// </para>
    /// </remarks>
    protected override Tensor<T> PredictCore(Tensor<T> input)
    {
        return _useNativeMode ? InInferenceMode(() => ForecastNative(input)) : ForecastOnnx(input);
    }

    /// <summary>
    /// Training-mode forward: routes through <see cref="Forward"/>
    /// directly so dropout between dilated conv blocks stays active
    /// during backprop. The default path uses <c>ForecastNative</c>,
    /// which flips the model to inference mode.
    /// </summary>
    protected override Tensor<T> ForwardNativeForTraining(Tensor<T> input)
    {
        return Forward(input);
    }

    /// <summary>Uses a builder override first, then the optimizer supplied or created at construction.</summary>
    protected override IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> GetOrCreateBaseOptimizer()
        => base.GetOrCreateBaseOptimizer();

    // UpdateParameters was an empty override, silently dropping every restore. The base
    // distributes the vector over the declared enumeration.
    /// <inheritdoc/>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the TCN model, GetModelMetadata performs a supporting step in the workflow. It keeps the TCN architecture pipeline consistent.
    /// </para>
    /// </remarks>
    public override ModelMetadata<T> GetModelMetadata()
    {
        // Calculate receptive field: 1 + 2*(k-1)*(2^n - 1)
        int receptiveField = 1 + 2 * (_kernelSize - 1) * ((1 << _numLayers) - 1);

        return new ModelMetadata<T>
        {
            AdditionalInfo = new Dictionary<string, object>
            {
                { "NetworkType", "TCN" },
                { "LookbackWindow", _lookbackWindow },
                { "ForecastHorizon", _forecastHorizon },
                { "NumChannels", _numChannels },
                { "KernelSize", _kernelSize },
                { "NumLayers", _numLayers },
                { "ReceptiveField", receptiveField },
                { "UseResidualConnections", _useResidualConnections },
                { "UseNativeMode", _useNativeMode },
                { "ParameterCount", GetParameterCount() }
            },
            ModelDataProvider = () => _useNativeMode ? this.Serialize() : Array.Empty<byte>()
        };
    }

    /// <summary>
    /// Writes TCN-specific configuration during serialization.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the TCN model, SerializeNetworkSpecificData saves or restores model-specific settings. This lets the TCN architecture be reused later.
    /// </para>
    /// </remarks>


    /// <summary>
    /// Reads TCN-specific configuration during deserialization.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the TCN model, DeserializeNetworkSpecificData saves or restores model-specific settings. This lets the TCN architecture be reused later.
    /// </para>
    /// </remarks>


    #endregion

    #region IForecastingModel Implementation

    /// <inheritdoc/>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the TCN model, Forecast produces predictions from input data. This is the main inference step of the TCN architecture.
    /// </para>
    /// </remarks>
    protected override Tensor<T> ForecastCore(Tensor<T> historicalData, double[]? quantiles)
    {
        return _useNativeMode ? ForecastNative(historicalData) : ForecastOnnx(historicalData);
    }

    /// <inheritdoc/>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the TCN model, AutoregressiveForecast produces predictions from input data. This is the main inference step of the TCN architecture.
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
    /// <b>For Beginners:</b> In the TCN model, Evaluate performs a supporting step in the workflow. It keeps the TCN architecture pipeline consistent.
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
    /// <b>For Beginners:</b> In the TCN model, ApplyInstanceNormalization performs a supporting step in the workflow. It keeps the TCN architecture pipeline consistent.
    /// </para>
    /// </remarks>
    public override Tensor<T> ApplyInstanceNormalization(Tensor<T> input)
    {
        return input;
    }

    /// <inheritdoc/>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the TCN model, GetFinancialMetrics calculates evaluation metrics. This summarizes how the TCN architecture is performing.
    /// </para>
    /// </remarks>
    public override Dictionary<string, T> GetFinancialMetrics()
    {
        T lastLoss = LastLoss is not null ? LastLoss : NumOps.Zero;
        int receptiveField = 1 + 2 * (_kernelSize - 1) * ((1 << _numLayers) - 1);

        return new Dictionary<string, T>
        {
            ["LookbackWindow"] = NumOps.FromDouble(_lookbackWindow),
            ["ForecastHorizon"] = NumOps.FromDouble(_forecastHorizon),
            ["NumChannels"] = NumOps.FromDouble(_numChannels),
            ["NumLayers"] = NumOps.FromDouble(_numLayers),
            ["ReceptiveField"] = NumOps.FromDouble(receptiveField),
            ["LastLoss"] = lastLoss
        };
    }

    #endregion

    #region Forward/Backward Pass

    /// <summary>
    /// Performs the forward pass through the TCN.
    /// </summary>
    /// <param name="input">Input tensor of shape [batch, lookback_window * features].</param>
    /// <returns>Output tensor of shape [batch, forecast_horizon].</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> The forward pass processes data through:
    ///
    /// 1. <b>Input Projection</b>: Transforms raw input to channel dimension
    /// 2. <b>TCN Blocks</b>: Each block applies dilated convolutions
    ///    - If using residual connections: output = block(input) + input
    ///    - Dilation doubles with each block: 1, 2, 4, 8, ...
    /// 3. <b>Output Projection</b>: Maps to forecast horizon
    /// </para>
    /// </remarks>
    private Tensor<T> Forward(Tensor<T> input) => Forward(input, null);

    // Networks of files saved before the blocks were weight-normalized, and layers given in the architecture, project the
    // input first.
    private bool IsReferenceNetwork => Layers.Count > 0 && Layers[0] is WeightNormConv1DLayer<T>;

    // TCN/tcn.py, TemporalBlock.forward, for every block, then the linear layer of adding_problem/model.py on the last step.
    private Tensor<T> ForwardReference(Tensor<T> current, Dictionary<string, Tensor<T>>? activations)
    {
        int next = 0, output = Layers.Count - 1;
        for (int block = 0; next < output; block++)
        {
            var residual = current;
            int leftPadding = (_kernelSize - 1) * (1 << block);
            for (int step = 0; step < 2; step++)
            {
                current = Engine.ReLU(CausalConv1D(Layers[next++], current, leftPadding));
                if (Layers[next] is DropoutLayer<T>) current = Layers[next++].Forward(current);
            }

            // Only the residual's 1x1 convolution is a plain Conv1DLayer.
            if (Layers[next] is Conv1DLayer<T> downsample)
            {
                residual = CausalConv1D(downsample, residual, 0);
                next++;
            }

            if (_useResidualConnections) current = Engine.ReLU(Engine.TensorAdd(current, residual));
            activations?.Add($"TemporalBlock_{block}", current.Clone());
        }

        return Layers[output].Forward(LastTimeStep(current));
    }

    private Tensor<T> Forward(Tensor<T> input, Dictionary<string, Tensor<T>>? activations)
    {
        // [batch, steps, features]: the convolutions run along the steps axis.
        Tensor<T> current = AsSequence(input);
        if (IsReferenceNetwork)
        {
            var values = ForwardReference(current, activations);
            if (IsUnbatchedSeries(input)) values = Engine.Reshape(values, new[] { values.Length });
            activations?.Add("Forecast", values.Clone());
            return values;
        }

        // Use the canonical layers directly. A saved model can have a different number of
        // blocks or dropout layers than the temporary architecture used to load it.
        current = Layers[0].Forward(current);
        activations?.Add("InputProjection", current.Clone());

        // Bai et al. (2018), Fig. 1b. Each block has two causal convolutions,
        // each optionally followed by dropout, and dilation doubles after each block.
        int next = 1;
        int output = Layers.Count - 1;
        for (int blockIndex = 0; next < output; blockIndex++)
        {
            var blockInput = current;
            int leftPadding = (_kernelSize - 1) * (1 << blockIndex);
            for (int step = 0; step < 2 && next < output; step++)
            {
                var layer = Layers[next++];
                current = layer is Conv1DLayer<T>
                    ? CausalConv1D(layer, current, leftPadding)
                    : layer.Forward(current);
                if (next < output && Layers[next] is DropoutLayer<T>)
                    current = Layers[next++].Forward(current);
            }

            if (_useResidualConnections)
            {
                current = Engine.ReLU(AddTensors(current, blockInput));
            }

            activations?.Add($"TemporalBlock_{blockIndex}", current.Clone());
        }

        current = Layers[output].Forward(current);

        // The head maps every step to the horizon; the forecast is the last step's, whose causal receptive field
        // 1 + 2(k - 1)(2^n - 1) covers the window.
        var forecast = LastTimeStep(current);
        if (IsUnbatchedSeries(input))
            forecast = Engine.Reshape(forecast, new[] { forecast.Length });
        activations?.Add("Forecast", forecast.Clone());
        return forecast;
    }

    /// <summary>A bare series <c>[steps]</c> or one <c>[steps, features]</c> window, forecast as <c>[horizon]</c>.</summary>
    private bool IsUnbatchedSeries(Tensor<T> input)
        => input.Rank == 1 || (input.Rank == 2 && (_numFeatures != 1 || input.Shape[1] == 1));

    /// <summary>
    /// The input as <c>[batch, steps, features]</c>: a bare series <c>[steps]</c> and a univariate batch
    /// <c>[batch, steps]</c> gain the missing axes.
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
    /// <remarks>The layers are not a plain chain: the convolutions run causally on the steps axis between
    /// permutes, and every block adds its residual. The activations are those of <see cref="Forward(Tensor{T})"/>.</remarks>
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
    /// <b>For Beginners:</b> In the TCN model, ForecastNative produces predictions from input data. This is the main inference step of the TCN architecture.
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
    /// <b>For Beginners:</b> In the TCN model, ForecastOnnx produces predictions from input data. This is the main inference step of the TCN architecture.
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
    /// Element-wise addition of two tensors.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Adds corresponding elements from two tensors.
    /// Used for residual connections: output = layer_output + input.
    /// </para>
    /// </remarks>
    private Tensor<T> AddTensors(Tensor<T> a, Tensor<T> b)
    {
        if (a.Length != b.Length)
        {
            // Add over the shared prefix, keep a's tail; a detached result shaped like a, as before.
            int minLen = Math.Min(a.Length, b.Length);
            using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
            if (minLen == 0)
                return a.Clone();
            var aFlat = Engine.Reshape(a.Contiguous(), new[] { a.Length });
            var bFlat = Engine.Reshape(b.Contiguous(), new[] { b.Length });
            var head = Engine.TensorAdd(Engine.TensorNarrow(aFlat, 0, 0, minLen), Engine.TensorNarrow(bFlat, 0, 0, minLen));
            var summed = minLen == a.Length
                ? head
                : Engine.TensorConcatenate(new[] { head, Engine.TensorNarrow(aFlat, 0, minLen, a.Length - minLen) }, 0);
            return Engine.Reshape(summed, a._shape);
        }

        return Engine.TensorAdd(a, b);
    }

    /// <summary>
    /// Shifts the input tensor by incorporating new predictions.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the TCN model, ShiftInputWithPredictions produces predictions from input data. This is the main inference step of the TCN architecture.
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
    /// <b>For Beginners:</b> In the TCN model, ConcatenatePredictions produces predictions from input data. This is the main inference step of the TCN architecture.
    /// </para>
    /// </remarks>
    protected override Tensor<T> ConcatenatePredictions(List<Tensor<T>> predictions, int totalSteps)
    {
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
    /// <b>For Beginners:</b> In the TCN model, Dispose performs a supporting step in the workflow. It keeps the TCN architecture pipeline consistent.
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

