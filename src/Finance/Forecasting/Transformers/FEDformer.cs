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
/// FEDformer (Frequency Enhanced Decomposed Transformer) for long-term time series forecasting.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (typically float or double).</typeparam>
/// <remarks>
/// <para>
/// FEDformer achieves linear complexity O(N) by performing attention in the frequency domain
/// using Fourier or Wavelet transforms. It also decomposes time series into trend and seasonal
/// components for better interpretability and forecasting accuracy.
/// </para>
/// <para>
/// <b>For Beginners:</b> FEDformer is like analyzing music by frequencies instead of individual
/// notes. Standard transformers look at every time step (expensive), but FEDformer converts to
/// frequency domain where patterns are simpler and operations are faster.
///
/// Key innovations:
/// - <b>Frequency Attention:</b> Uses Fourier/Wavelet transforms for O(N) complexity
/// - <b>Decomposition:</b> Separates trend (overall direction) from seasonal (repeating patterns)
/// - <b>Random Mode Selection:</b> Keeps only important frequencies for efficiency
/// </para>
/// <para>
/// <b>Reference:</b> Zhou et al., "FEDformer: Frequency Enhanced Decomposed Transformer for Long-term Series Forecasting",
/// ICML 2022. https://arxiv.org/abs/2201.12740
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Create a FEDformer for long-term forecasting with frequency-domain attention
/// // Achieves O(N) complexity via Fourier/Wavelet transforms instead of O(N^2) attention
/// var architecture = new NeuralNetworkArchitecture&lt;double&gt;(
///     inputType: InputType.OneDimensional,
///     taskType: NeuralNetworkTaskType.Regression,
///     inputHeight: 96, inputWidth: 7, inputDepth: 1, outputSize: 24);
///
/// // Training mode with frequency-enhanced decomposed attention
/// var model = new FEDformer&lt;double&gt;(architecture);
///
/// // ONNX inference mode with pre-trained model
/// var onnxModel = new FEDformer&lt;double&gt;(architecture, "fedformer_etth2.onnx");
/// </code>
/// </example>
[ModelDomain(ModelDomain.Finance)]
[ModelDomain(ModelDomain.TimeSeries)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelCategory(ModelCategory.Transformer)]
[ModelTask(ModelTask.Forecasting)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("FEDformer: Frequency Enhanced Decomposed Transformer for Long-term Series Forecasting", "https://arxiv.org/abs/2201.12740", Year = 2022, Authors = "Tian Zhou, Ziqing Ma, Qingsong Wen, Xue Wang, Liang Sun, Rong Jin")]
public partial class FEDformer<T> : ForecastingModelBase<T>
{
    #region Execution Mode

    /// <summary>
    /// Indicates whether this network uses native layers (true) or ONNX model (false).
    /// </summary>
    private readonly bool _useNativeMode;

    #endregion

    
    #region Native Mode Fields

    // The paper's network (null when the architecture supplies its own layers).
    private FedformerNetwork<T>? _network;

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
    private readonly FEDformerOptions<T> _options;

    /// <summary>
    /// The input sequence length.
    /// </summary>
    private int _sequenceLength;

    /// <summary>
    /// The prediction horizon.
    /// </summary>
    private int _predictionHorizon;

    /// <summary>
    /// The decoder's start token: how many of the last input steps it receives ahead of the horizon.
    /// </summary>
    private readonly int _labelLength;

    /// <summary>
    /// The number of input features.
    /// </summary>
    private int _numFeatures;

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

    /// <summary>
    /// Number of frequency modes to use in attention.
    /// </summary>
    private int _numModes;

    /// <summary>
    /// Moving average kernel size for decomposition.
    /// </summary>
    private int _movingAverageKernel;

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
    /// <b>For Beginners:</b> FEDformer doesn't use patches - it operates on the full sequence
    /// in the frequency domain. This property returns 0.
    /// </para>
    /// </remarks>
    public override int PatchSize => 0;

    /// <inheritdoc/>
    public override int Stride => 0;

    /// <inheritdoc/>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> FEDformer processes all channels together to capture cross-variable
    /// dependencies, so channels are not independent.
    /// </para>
    /// </remarks>
    public override bool IsChannelIndependent => false;

    /// <inheritdoc/>
    public override bool UseNativeMode => _useNativeMode;

    #endregion

    #region Constructors

    /// <summary>
    /// Creates a FEDformer network using a pretrained ONNX model.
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
    /// <b>For Beginners:</b> Use this constructor when you have a pretrained FEDformer model
    /// in ONNX format. ONNX models can be trained in Python/PyTorch and used directly in C#.
    /// </para>
    /// </remarks>
    public FEDformer(
        NeuralNetworkArchitecture<T> architecture,
        string onnxModelPath,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null,
        FEDformerOptions<T>? options = null)
        : base(architecture,
               lossFunction ?? new MeanSquaredErrorLoss<T>(),
               1.0)
    {
        if (string.IsNullOrWhiteSpace(onnxModelPath))
            throw new ArgumentException("ONNX model path cannot be null or empty.", nameof(onnxModelPath));
        if (!File.Exists(onnxModelPath))
            throw new FileNotFoundException($"ONNX model not found: {onnxModelPath}");

        options ??= new FEDformerOptions<T>();
        _options = options;
        Options = _options;

        _useNativeMode = false;
        OnnxModelPath = onnxModelPath;

        // Every field below was previously a LITERAL here while the native constructor read the
        // same value from a parameter, so the two constructors described different models even
        // when handed the same options object. Both now read the options.
        _sequenceLength = options.SequenceLength;
        _predictionHorizon = options.PredictionHorizon;
        _labelLength = options.LabelLength;
        _numFeatures = options.NumFeatures;
        _numEncoderLayers = options.NumEncoderLayers;
        _numDecoderLayers = options.NumDecoderLayers;
        _numHeads = options.NumHeads;
        _modelDimension = options.ModelDimension;
        _feedForwardDimension = options.FeedForwardDimension;
        _useInstanceNormalization = options.UseInstanceNormalization;
        _dropout = options.Dropout;
        _numModes = options.NumModes;
        _movingAverageKernel = options.MovingAverageKernel;

        InferenceSession? session = null;
        try
        {
            session = new InferenceSession(onnxModelPath);
            OnnxSession = session;
            _optimizer = optimizer ?? CreatePaperOptimizer();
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
    /// Creates a FEDformer network using native library layers.
    /// </summary>
    /// <param name="architecture">The neural network architecture configuration.</param>
    /// <param name="sequenceLength">Input sequence length (default: 96).</param>
    /// <param name="predictionHorizon">Prediction horizon (default: 96).</param>
    /// <param name="numFeatures">Number of input features (default: 7).</param>
    /// <param name="numEncoderLayers">Number of encoder layers (default: 2).</param>
    /// <param name="numDecoderLayers">Number of decoder layers (default: 1).</param>
    /// <param name="numHeads">Number of attention heads (default: 8).</param>
    /// <param name="modelDimension">Model dimension (default: 512).</param>
    /// <param name="feedForwardDimension">Feedforward dimension (default: 2048).</param>
    /// <param name="numModes">Number of frequency modes (default: 64).</param>
    /// <param name="movingAverageKernel">Moving average kernel for decomposition (default: 25).</param>
    /// <param name="useInstanceNormalization">Whether to use RevIN (default: true).</param>
    /// <param name="dropout">Dropout rate (default: 0.05).</param>
    /// <param name="optimizer">Optional optimizer for training.</param>
    /// <param name="lossFunction">Optional loss function.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Use this constructor to train FEDformer from scratch.
    ///
    /// Key parameters:
    /// - <b>numModes:</b> How many frequency components to keep. More = more accurate but slower.
    /// - <b>movingAverageKernel:</b> Window size for separating trend from seasonal. Larger = smoother trend.
    /// </para>
    /// </remarks>
    public FEDformer(
        NeuralNetworkArchitecture<T> architecture,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null,
        FEDformerOptions<T>? options = null)
        : base(architecture,
               lossFunction ?? new MeanSquaredErrorLoss<T>(),
               1.0)
    {
        options ??= new FEDformerOptions<T>();

        // Same checks as before, reading the options rather than shadowing parameters. Kept as a
        // call rather than moved onto the options because FEDformerOptions derives from
        // ModelOptions, which has no Require helper, and these throw ArgumentOutOfRangeException
        // for the positivity rules and ArgumentException for modelDimension % numHeads -- types
        // that xUnit's Assert.Throws matches exactly.
        ValidateParameters(options.SequenceLength, options.PredictionHorizon, options.NumFeatures,
            options.NumEncoderLayers, options.NumDecoderLayers, options.NumHeads, options.ModelDimension);
        if (options.LabelLength < 0 || options.LabelLength > options.SequenceLength)
            throw new ArgumentOutOfRangeException(nameof(options), options.LabelLength,
                "LabelLength must lie between 0 and SequenceLength: the decoder starts from the last LabelLength inputs.");
        if (options.NumModes < 1)
            throw new ArgumentOutOfRangeException(nameof(options), options.NumModes, "NumModes must be at least 1, as FEDformerOptions.Validate requires.");
        if (options.MovingAverageKernel < 1)
            throw new ArgumentOutOfRangeException(nameof(options), options.MovingAverageKernel, "MovingAverageKernel must be at least 1.");
        if ((Architecture.Layers is null || Architecture.Layers.Count == 0)
            && options.AttentionType != FrequencyAttentionType.Fourier)
            throw new NotSupportedException(
                "FEDformer's wavelet variant (FEDformer-w) is not implemented; use FrequencyAttentionType.Fourier (FEDformer-f).");

        _options = options;
        Options = _options;

        _useNativeMode = true;
        _sequenceLength = options.SequenceLength;
        _predictionHorizon = options.PredictionHorizon;
        _labelLength = options.LabelLength;
        _numFeatures = options.NumFeatures;
        _numEncoderLayers = options.NumEncoderLayers;
        _numDecoderLayers = options.NumDecoderLayers;
        _numHeads = options.NumHeads;
        _modelDimension = options.ModelDimension;
        _feedForwardDimension = options.FeedForwardDimension;
        _numModes = options.NumModes;
        _movingAverageKernel = options.MovingAverageKernel;
        _useInstanceNormalization = options.UseInstanceNormalization;
        _dropout = options.Dropout;

        _optimizer = optimizer ?? CreatePaperOptimizer();
        _lossFunction = lossFunction ?? new MeanSquaredErrorLoss<T>();

        InitializeLayers();
    }

    /// <summary>
    /// Validates constructor parameters.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This ensures all configuration values are valid before building
    /// the model, catching mistakes early.
    /// </para>
    /// </remarks>
    private static void ValidateParameters(int sequenceLength, int predictionHorizon, int numFeatures,
        int numEncoderLayers, int numDecoderLayers, int numHeads, int modelDimension)
    {
        if (sequenceLength < 1)
            throw new ArgumentOutOfRangeException(nameof(sequenceLength), "Sequence length must be at least 1.");
        if (predictionHorizon < 1)
            throw new ArgumentOutOfRangeException(nameof(predictionHorizon), "Prediction horizon must be at least 1.");
        if (numFeatures < 1)
            throw new ArgumentOutOfRangeException(nameof(numFeatures), "Number of features must be at least 1.");
        if (numEncoderLayers < 1)
            throw new ArgumentOutOfRangeException(nameof(numEncoderLayers), "Number of encoder layers must be at least 1.");
        if (numDecoderLayers < 1)
            throw new ArgumentOutOfRangeException(nameof(numDecoderLayers), "Number of decoder layers must be at least 1.");
        if (numHeads < 1)
            throw new ArgumentOutOfRangeException(nameof(numHeads), "Number of heads must be at least 1.");
        if (modelDimension % numHeads != 0)
            throw new ArgumentException("Model dimension must be divisible by number of heads.", nameof(modelDimension));
    }

    #endregion

    #region Initialization

    /// <summary>
    /// Initializes the neural network layers for FEDformer.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This sets up FEDformer's architecture:
    /// </para>
    /// <para>
    /// <list type="number">
    /// <item><b>Input Embedding:</b> Projects input features to model dimension</item>
    /// <item><b>Encoder Stack:</b> Processes input with frequency-enhanced attention and decomposition</item>
    /// <item><b>Decoder Stack:</b> Generates predictions using encoder output</item>
    /// <item><b>Output Projection:</b> Maps to final forecast values</item>
    /// </list>
    /// </para>
    /// <para>
    /// The decomposition block separates trend (moving average) from seasonal components
    /// at each layer, making the model more interpretable.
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
            BuildPaperNetwork();
        }
    }


    /// <summary>
    /// Builds FEDformer-f as the official code does (Zhou et al. 2022; MAZiqing/FEDformer); see
    /// <see cref="FedformerNetwork{T}"/>.
    /// </summary>
    private void BuildPaperNetwork()
    {
        _network = new FedformerNetwork<T>(_sequenceLength, _labelLength, _predictionHorizon, _numFeatures, _modelDimension,
            _numHeads, _feedForwardDimension, _numEncoderLayers, _numDecoderLayers, _numModes, _options.ModeSelection,
            _options.ModeSelectionSeed, _movingAverageKernel, _dropout);
        Layers.Add(_network);
    }

    /// <summary>
    /// Loads a state dict of the official FEDformer (MAZiqing/FEDformer, version 'Fourier') of this configuration.
    /// </summary>
    /// <param name="read">Returns the values of the named tensor, row-major, given its reference name and this model's
    /// shape for it. Complex weights are read as '&lt;name&gt;.real' and '&lt;name&gt;.imag'.</param>
    /// <returns>The names read. The reference's calendar ('timeF') embeddings and positional buffers have no
    /// counterpart: this FEDformer reads the values alone.</returns>
    public IReadOnlyCollection<string> LoadReferenceWeights(Func<string, int[], double[]> read)
    {
        if (read is null) throw new ArgumentNullException(nameof(read));
        return LoadReferenceWeights(AiDotNet.ModelLoading.TorchTensorSource.From(read));
    }

    /// <summary>Loads the official FEDformer's state dict straight from <paramref name="source"/> into the weights.</summary>
    internal IReadOnlyCollection<string> LoadReferenceWeights(AiDotNet.ModelLoading.TorchTensorSource source)
    {
        var network = _network ?? throw new InvalidOperationException(
            "Only FEDformer's own network loads reference weights; this one was built from custom layers.");
        var names = new List<string>();
        foreach (var (name, tensor) in network.NamedTensors)
        {
            source.CopyTo(name, tensor.Shape.ToArray(), tensor);
            Engine.InvalidatePersistentTensor(tensor);
            names.Add(name);
        }
        return names;
    }

    /// <summary>
    /// Validates that custom layers meet FEDformer's requirements.
    /// </summary>
    /// <param name="layers">The list of custom layers to validate.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> FEDformer needs at minimum an embedding layer, at least one
    /// encoder, at least one decoder, and an output layer.
    /// </para>
    /// </remarks>
    protected override void ValidateCustomLayers(List<ILayer<T>> layers)
    {
        base.ValidateCustomLayers(layers);

        if (layers.Count < 4)
            throw new ArgumentException("FEDformer requires at least 4 layers: embedding, encoder(s), decoder(s), and output projection.");
    }

    #endregion

    #region NeuralNetworkBase Overrides

    /// <inheritdoc/>
    public override bool SupportsTraining => _useNativeMode;

    /// <summary>
    /// Makes a prediction using the input tensor.
    /// </summary>
    /// <param name="input">Input tensor of shape [batch_size, sequence_length, num_features].</param>
    /// <returns>Output tensor of shape [batch_size, prediction_horizon, num_features].</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Give FEDformer your historical data and it returns predictions.
    /// The frequency-domain processing makes this fast even for long sequences.
    /// </para>
    /// </remarks>
    protected override Tensor<T> PredictCore(Tensor<T> input)
    {
        return Forecast(input);
    }

    private IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> CreatePaperOptimizer()
        => new AdamOptimizer<T, Tensor<T>, Tensor<T>>(
            this,
            new AdamOptimizerOptions<T, Tensor<T>, Tensor<T>>
            {
                InitialLearningRate = _options.LearningRate,
                UseAMSGrad = false,
            });

    /// <summary>
    /// Training-mode forward: calls <see cref="Forward"/> directly so
    /// the frequency-enhanced attention runs under its training-mode
    /// behavior (e.g. mode-selection dropout). Default path would hit
    /// <c>ForecastNative</c>, which switches to inference mode.
    /// </summary>
    protected override Tensor<T> ForwardNativeForTraining(Tensor<T> input)
    {
        return Forward(input);
    }

    // UpdateParameters re-sliced the flat vector across Layers by hand -- the base walks
    // exactly the same enumeration, so this said nothing the base does not already say.
    /// <inheritdoc/>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the FEDformer model, GetModelMetadata performs a supporting step in the workflow. It keeps the FEDformer architecture pipeline consistent.
    /// </para>
    /// </remarks>
    public override ModelMetadata<T> GetModelMetadata()
    {
        return new ModelMetadata<T>
        {
            AdditionalInfo = new Dictionary<string, object>
            {
                { "NetworkType", "FEDformer" },
                { "SequenceLength", _sequenceLength },
                { "PredictionHorizon", _predictionHorizon },
                { "NumFeatures", _numFeatures },
                { "NumEncoderLayers", _numEncoderLayers },
                { "NumDecoderLayers", _numDecoderLayers },
                { "NumModes", _numModes },
                { "UseNativeMode", _useNativeMode },
                { "ParameterCount", GetParameterCount() }
            },
            ModelDataProvider = () => _useNativeMode ? this.Serialize() : Array.Empty<byte>()
        };
    }

    /// <inheritdoc/>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the FEDformer model, SerializeNetworkSpecificData saves or restores model-specific settings. This lets the FEDformer architecture be reused later.
    /// </para>
    /// </remarks>


    /// <inheritdoc/>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the FEDformer model, DeserializeNetworkSpecificData saves or restores model-specific settings. This lets the FEDformer architecture be reused later.
    /// </para>
    /// </remarks>


    #endregion

    #region IForecastingModel Implementation

    /// <inheritdoc/>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the FEDformer model, Forecast produces predictions from input data. This is the main inference step of the FEDformer architecture.
    /// </para>
    /// </remarks>
    protected override Tensor<T> ForecastCore(Tensor<T> input, double[]? quantiles)
    {
        if (input is null)
            throw new ArgumentNullException(nameof(input));

        return _useNativeMode ? ForecastNative(input, quantiles) : ForecastOnnx(input);
    }

    /// <inheritdoc/>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the FEDformer model, AutoregressiveForecast produces predictions from input data. This is the main inference step of the FEDformer architecture.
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

    /// <inheritdoc/>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the FEDformer model, Evaluate performs a supporting step in the workflow. It keeps the FEDformer architecture pipeline consistent.
    /// </para>
    /// </remarks>
    public override Dictionary<string, T> Evaluate(Tensor<T> inputs, Tensor<T> targets)
    {
        if (inputs is null)
            throw new ArgumentNullException(nameof(inputs));
        if (targets is null)
            throw new ArgumentNullException(nameof(targets));

        var predictions = Forecast(inputs);
        var metrics = new Dictionary<string, T>();

        int count = predictions.Length;
        if (targets.Length < count)
        {
            // Every prediction is paired with a target; a short target buffer is an index error.
            throw new IndexOutOfRangeException();
        }

        var (mseSum, maeSum, _) = SumSquaredAndAbsoluteError(predictions, targets);
        metrics["MAE"] = NumOps.FromDouble(maeSum / count);
        metrics["MSE"] = NumOps.FromDouble(mseSum / count);
        metrics["RMSE"] = NumOps.Sqrt(metrics["MSE"]);

        return metrics;
    }

    /// <inheritdoc/>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the FEDformer model, ApplyInstanceNormalization performs a supporting step in the workflow. It keeps the FEDformer architecture pipeline consistent.
    /// </para>
    /// </remarks>
    public override Tensor<T> ApplyInstanceNormalization(Tensor<T> input)
    {
        if (!_useInstanceNormalization)
            return input;

        return ApplyRevIN(input, normalize: true);
    }

    /// <inheritdoc/>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the FEDformer model, GetFinancialMetrics calculates evaluation metrics. This summarizes how the FEDformer architecture is performing.
    /// </para>
    /// </remarks>
    public override Dictionary<string, T> GetFinancialMetrics()
    {
        return new Dictionary<string, T>
        {
            ["SequenceLength"] = NumOps.FromDouble(_sequenceLength),
            ["PredictionHorizon"] = NumOps.FromDouble(_predictionHorizon),
            ["NumFeatures"] = NumOps.FromDouble(_numFeatures),
            ["NumModes"] = NumOps.FromDouble(_numModes),
            ["ParameterCount"] = NumOps.FromDouble(GetParameterCount())
        };
    }

    #endregion

    #region Forward/Backward Pass

    /// <summary>
    /// Performs the forward pass through the FEDformer network.
    /// </summary>
    /// <param name="input">Input tensor.</param>
    /// <returns>Output tensor.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> The forward pass in FEDformer involves:
    /// </para>
    /// <para>
    /// <list type="number">
    /// <item><b>RevIN:</b> Normalize input to handle distribution shift</item>
    /// <item><b>Embedding:</b> Project to model dimension</item>
    /// <item><b>Encoder:</b> Process with frequency-enhanced attention + decomposition</item>
    /// <item><b>Decoder:</b> Generate predictions using encoder output</item>
    /// <item><b>Reverse RevIN:</b> Scale back to original range</item>
    /// </list>
    /// </para>
    /// <para>
    /// The decomposition blocks separate trend from seasonal components at each layer,
    /// making predictions more stable and interpretable.
    /// </para>
    /// </remarks>
    private Tensor<T> Forward(Tensor<T> input)
    {
        var processed = _useInstanceNormalization ? ApplyRevIN(input, normalize: true) : input;

        Tensor<T> output;
        if (_network is null)
        {
            // A network built from the architecture's own layers runs them in order.
            output = processed;
            foreach (var layer in Layers)
            {
                output = layer.Forward(output);
            }
        }
        else
        {
            output = PaperForward(processed);
        }

        if (_useInstanceNormalization)
        {
            output = ApplyRevIN(output, normalize: false);
        }

        return output;
    }

    /// <summary>
    /// FEDformer's forward (the reference's Model.forward): the input is decomposed; the decoder starts from the last
    /// LabelLength seasonal steps followed by zeros, and the trend from the last LabelLength trend steps followed by the
    /// input's mean; the decoder's seasonal output, projected, is added to the accumulated trend, and the last
    /// PredictionHorizon steps are the forecast.
    /// </summary>
    private Tensor<T> PaperForward(Tensor<T> input)
    {
        var network = _network ?? throw new InvalidOperationException("FEDformer's network is not built.");
        bool unbatched = input.Rank == 2;
        var x = unbatched ? Engine.Reshape(input, new[] { 1, input.Shape[0], input.Shape[1] }) : input;
        var forecast = network.Forward(x);
        return unbatched ? Engine.Reshape(forecast, new[] { _predictionHorizon, _numFeatures }) : forecast;
    }

    /// <summary>
    /// Forecasts using native layers.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the FEDformer model, ForecastNative produces predictions from input data. This is the main inference step of the FEDformer architecture.
    /// </para>
    /// </remarks>
    protected override Tensor<T> ForecastNative(Tensor<T> input, double[]? quantiles)
    {
        // No training-mode switch here: Forecast, PredictCore and the sampling loops run this in inference mode,
        // and a training forward that reaches it must keep dropout and batch normalization in training mode.
        return Forward(input);
    }

    /// <summary>
    /// Forecasts using ONNX model.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the FEDformer model, ForecastOnnx produces predictions from input data. This is the main inference step of the FEDformer architecture.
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
    /// Applies RevIN (Reversible Instance Normalization).
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the FEDformer model, ApplyRevIN performs a supporting step in the workflow. It keeps the FEDformer architecture pipeline consistent.
    /// </para>
    /// </remarks>
    private Tensor<T> ApplyRevIN(Tensor<T> input, bool normalize)
    {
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

            // Tape-connected denormalization (output * std + mean, per-feature
            // stats broadcast over the trailing feature axis). The manual copy
            // detached the graph before the loss, zeroing gradients. Stats are
            // constants (paper-faithful reversible affine).
            var scaled = Engine.TensorMultiply(input, _instanceStd);
            return Engine.TensorAdd(scaled, _instanceMean);
        }

        return result;
    }

    /// <summary>
    /// Calculates the mean for each feature.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the FEDformer model, CalculateInstanceMean performs a supporting step in the workflow. It keeps the FEDformer architecture pipeline consistent.
    /// </para>
    /// </remarks>
    private Tensor<T> CalculateInstanceMean(Tensor<T> input)
    {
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
    /// Calculates the standard deviation for each feature.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the FEDformer model, CalculateInstanceStd performs a supporting step in the workflow. It keeps the FEDformer architecture pipeline consistent.
    /// </para>
    /// </remarks>
    private Tensor<T> CalculateInstanceStd(Tensor<T> input, Tensor<T> mean)
    {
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
    /// Shifts input with predictions for autoregressive forecasting.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the FEDformer model, ShiftInputWithPredictions produces predictions from input data. This is the main inference step of the FEDformer architecture.
    /// </para>
    /// </remarks>
    protected override Tensor<T> ShiftInputWithPredictions(Tensor<T> input, Tensor<T> predictions, int stepsToShift)
    {
        // Each batch row moves on by its own predictions; [steps, features] is one row.
        if (input.Rank == 3) return ForecastWindowOps.ShiftWindow(input, Rows(predictions), _sequenceLength, stepsToShift);
        var shifted = ForecastWindowOps.ShiftWindow(Rows(input), Rows(predictions), _sequenceLength, stepsToShift);
        return Engine.Reshape(shifted, new[] { _sequenceLength, _numFeatures });

        Tensor<T> Rows(Tensor<T> steps) => steps.Rank == 3 ? steps : Engine.Reshape(steps, new[] { 1, steps.Shape[0], _numFeatures });
    }

    /// <summary>
    /// Concatenates multiple predictions.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the FEDformer model, ConcatenatePredictions produces predictions from input data. This is the main inference step of the FEDformer architecture.
    /// </para>
    /// </remarks>
    protected override Tensor<T> ConcatenatePredictions(List<Tensor<T>> predictions, int totalSteps)
    {
        if (predictions[0].Rank == 3 && predictions[0].Shape[0] > 1)
            return ForecastWindowOps.ConcatenateLeadingSteps(predictions, totalSteps, _numFeatures);

        var outputData = new T[totalSteps * _numFeatures];
        int currentIdx = 0;

        foreach (var pred in predictions)
        {
            int stepsToCopy = Math.Min(_predictionHorizon, totalSteps - currentIdx / _numFeatures);
            int elementsToCopy = stepsToCopy * _numFeatures;

            Array.Copy(pred.Contiguous().Data.ToArray(), 0, outputData, currentIdx, elementsToCopy);
            currentIdx += elementsToCopy;

            if (currentIdx >= totalSteps * _numFeatures)
                break;
        }

        return new Tensor<T>(new[] { totalSteps, _numFeatures }, new Vector<T>(outputData));
    }

    #endregion

    #region IDisposable

    /// <inheritdoc/>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the FEDformer model, Dispose performs a supporting step in the workflow. It keeps the FEDformer architecture pipeline consistent.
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


