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
/// TimeGPT-style time series foundation model implementation.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (typically double or float).</typeparam>
/// <remarks>
/// <para>
/// TimeGPT represents a GPT-style architecture adapted for time series forecasting,
/// featuring large-scale pre-training on diverse time series data with zero-shot
/// and few-shot forecasting capabilities.
/// </para>
/// <para><b>For Beginners:</b> TimeGPT brings GPT-like capabilities to time series:
///
/// <b>The Key Insight:</b>
/// Just as GPT was trained on internet-scale text data to become a general-purpose
/// language model, TimeGPT is trained on millions of diverse time series to become
/// a general-purpose forecasting model.
///
/// <b>Core Features:</b>
/// 1. <b>Large-scale Pre-training:</b> Trained on millions of time series
/// 2. <b>Zero-shot Forecasting:</b> No training needed for new data
/// 3. <b>Uncertainty Quantification:</b> Provides prediction intervals
/// 4. <b>Multi-horizon:</b> Forecasts at any horizon
///
/// <b>Advantages:</b>
/// - Works out-of-the-box on new time series
/// - No hyperparameter tuning required
/// - Handles various frequencies and domains
/// - Production-ready forecasting
/// </para>
/// <para>
/// <b>Reference:</b> Garza et al., "TimeGPT-1", 2023.
/// https://arxiv.org/abs/2310.03589
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Create a TimeGPT-style foundation model for zero-shot time series forecasting
/// // Pre-trained on millions of diverse time series for out-of-the-box predictions
/// var architecture = new NeuralNetworkArchitecture&lt;double&gt;(
///     inputType: InputType.OneDimensional,
///     taskType: NeuralNetworkTaskType.Regression,
///     inputHeight: 512, inputWidth: 1, inputDepth: 1, outputSize: 24);
///
/// // Training mode with GPT-style autoregressive generation
/// var model = new TimeGPT&lt;double&gt;(architecture);
///
/// // ONNX inference mode with pre-trained model
/// var onnxModel = new TimeGPT&lt;double&gt;(architecture, "timegpt.onnx");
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
[ResearchPaper("TimeGPT-1", "https://arxiv.org/abs/2310.03589", Year = 2023, Authors = "Azul Garza, Cristian Challu, Max Mergenthaler-Canseco")]
[PaperOptimizer(OptimizerKind.Adam,
                Source = "Garza and Mergenthaler-Canseco 2023, Sec. 3: TimeGPT was trained using Adam "
                        + "with a learning rate decay strategy that reduced the rate to 12 percent of "
                        + "its initial value. No schedule is declared: 12 percent is the total reduction "
                        + "over training, not a per-interval decay factor, and the paper states neither "
                        + "an initial rate nor a decay interval, so any step schedule built from it "
                        + "would be invented.")]
public partial class TimeGPT<T> : ForecastingModelBase<T>
{
    #region Execution Mode

    /// <summary>
    /// Indicates whether the model is running in native mode (true) or ONNX mode (false).
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> TimeGPT supports two execution modes:
    /// - Native mode: Fine-tune or train from scratch
    /// - ONNX mode: Use pretrained foundation model
    /// </para>
    /// </remarks>
    private bool _useNativeMode;

    #endregion


    #region Native Mode Fields

    /// <summary>
    /// Reference to the input embedding layer.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> Projects raw time series values to the hidden dimension.
    /// </para>
    /// </remarks>
    private DenseLayer<T>? _inputEmbedding;

    /// <summary>
    /// References to the transformer layers.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> The large transformer backbone that captures
    /// temporal patterns across the sequence.
    /// </para>
    /// </remarks>
    private List<MultiHeadAttentionLayer<T>>? _transformerLayers;

    /// <summary>
    /// Reference to the output projection layer.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> Projects the transformer output to forecast values.
    /// </para>
    /// </remarks>
    private DenseLayer<T>? _outputProjection;

    #endregion

    #region Shared Fields

    /// <summary>
    /// The optimizer used for training/fine-tuning.
    /// </summary>
    private readonly IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> _optimizer;

    /// <summary>
    /// The loss function used for training.
    /// </summary>
    private readonly ILossFunction<T> _lossFunction;
    private readonly TimeGPTOptions<T> _options;

    /// <summary>
    /// Context length for the input sequence.
    /// </summary>
    private int _contextLength;

    /// <summary>
    /// Forecast horizon for predictions.
    /// </summary>
    private int _forecastHorizon;

    /// <summary>
    /// Hidden dimension size.
    /// </summary>
    private int _hiddenDimension;

    /// <summary>
    /// Number of transformer layers.
    /// </summary>
    private int _numLayers;

    /// <summary>
    /// Number of attention heads.
    /// </summary>
    private int _numHeads;

    /// <summary>
    /// Dropout rate.
    /// </summary>
    private double _dropout;

    /// <summary>
    /// Whether to use conformal prediction for uncertainty.
    /// </summary>
    private bool _useConformalPrediction;

    /// <summary>
    /// Confidence level for prediction intervals.
    /// </summary>
    private double _confidenceLevel;

    /// <summary>
    /// Number of fine-tuning steps.
    /// </summary>
    private int _fineTuningSteps;

    /// <summary>
    /// Learning rate for fine-tuning.
    /// </summary>
    private double _fineTuningLearningRate;

    /// <summary>
    /// Number of input features.
    /// </summary>
    private int _numFeatures;

    /// <summary>
    /// RevIN (reversible instance normalization, Kim et al. 2022) statistics.
    /// TimeGPT normalizes each input series before the embedding and restores the
    /// level on the output so distinct input scales produce distinct forecasts.
    /// </summary>
    [Scratch]
    private Vector<T> _revinMean = new Vector<T>(0);
    [Scratch]
    private Vector<T> _revinStd = new Vector<T>(0);

    /// <summary>
    /// The absolute errors of the calibration windows, sorted within each forecast step: the first step's errors, then the
    /// second's. Empty before calibration; saved with the model.
    /// </summary>
    private double[] _calibrationErrors = Array.Empty<double>();

    #endregion

    #region IForecastingModel Properties

    /// <inheritdoc/>
    public override int SequenceLength => _contextLength;

    /// <inheritdoc/>
    public override int PredictionHorizon => _forecastHorizon;

    /// <inheritdoc/>
    public override int NumFeatures => _numFeatures;

    /// <inheritdoc/>
    public override int PatchSize => 1; // TimeGPT operates on raw values, not patches

    /// <inheritdoc/>
    public override int Stride => 1;

    /// <inheritdoc/>
    public override bool IsChannelIndependent => true;

    /// <inheritdoc/>
    public override bool UseNativeMode => _useNativeMode;

    /// <summary>
    /// Gets whether conformal prediction is used for uncertainty.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> Conformal prediction provides calibrated uncertainty intervals.
    /// </para>
    /// </remarks>
    public bool UseConformalPrediction => _useConformalPrediction;

    /// <summary>
    /// Gets the confidence level <see cref="ForecastWithIntervals"/> uses when none is given.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> The probability that the true value falls within the interval.
    /// </para>
    /// </remarks>
    public double ConfidenceLevel => _confidenceLevel;

    #endregion

    #region Constructors

    /// <summary>
    /// Initializes a new instance using an ONNX pretrained model.
    /// </summary>
    /// <param name="architecture">The neural network architecture configuration.</param>
    /// <param name="onnxModelPath">Path to the ONNX model file.</param>
    /// <param name="options">Configuration options for TimeGPT.</param>
    /// <param name="optimizer">Optional optimizer.</param>
    /// <param name="lossFunction">Optional custom loss function.</param>
    /// <exception cref="ArgumentException">Thrown when onnxModelPath is null or empty.</exception>
    /// <exception cref="FileNotFoundException">Thrown when ONNX model file doesn't exist.</exception>
    /// <remarks>
    /// <para><b>For Beginners:</b> Use this constructor to load a pretrained TimeGPT model.
    /// This is the recommended way to use TimeGPT for zero-shot forecasting.
    /// </para>
    /// </remarks>
    public TimeGPT(
        NeuralNetworkArchitecture<T> architecture,
        string onnxModelPath,
        TimeGPTOptions<T>? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null)
        : base(architecture, lossFunction ?? new MeanSquaredErrorLoss<T>(), 1.0)
    {
        if (string.IsNullOrWhiteSpace(onnxModelPath))
            throw new ArgumentException("ONNX model path cannot be null or empty.", nameof(onnxModelPath));
        if (!File.Exists(onnxModelPath))
            throw new FileNotFoundException($"ONNX model not found: {onnxModelPath}");

        options ??= new TimeGPTOptions<T>();
        _options = options;
        Options = _options;

        _useNativeMode = false;
        OnnxModelPath = onnxModelPath;
        OnnxSession = new InferenceSession(onnxModelPath);

        _optimizer = optimizer
            ?? CreateRecipeOptimizer();
        _lossFunction = lossFunction ?? new MeanSquaredErrorLoss<T>();

        _contextLength = options.ContextLength;
        _forecastHorizon = options.ForecastHorizon;
        _hiddenDimension = options.HiddenDimension;
        _numLayers = options.NumLayers;
        _numHeads = options.NumHeads;
        _dropout = options.DropoutRate;
        _useConformalPrediction = options.UseConformalPrediction;
        _confidenceLevel = RequireLevel(options.ConfidenceLevel);
        _fineTuningSteps = options.FineTuningSteps;
        _fineTuningLearningRate = options.FineTuningLearningRate;
        _numFeatures = 1;

        InitializeLayers();
    }

    /// <summary>
    /// Initializes a new instance in native mode for training or fine-tuning.
    /// </summary>
    /// <param name="architecture">The neural network architecture configuration.</param>
    /// <param name="options">Configuration options for TimeGPT.</param>
    /// <param name="optimizer">Optional optimizer.</param>
    /// <param name="lossFunction">Optional custom loss function.</param>
    /// <exception cref="ArgumentNullException">Thrown when architecture is null.</exception>
    /// <remarks>
    /// <para><b>For Beginners:</b> Use this constructor to train TimeGPT from scratch
    /// or fine-tune on your specific domain data.
    /// </para>
    /// </remarks>
    public TimeGPT(NeuralNetworkArchitecture<T> architecture,
        TimeGPTOptions<T>? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null)
        : base(architecture, lossFunction ?? new MeanSquaredErrorLoss<T>(), 1.0)
    {
        options ??= new TimeGPTOptions<T>();
        _options = options;
        Options = _options;

        _useNativeMode = true;

        _optimizer = optimizer
            ?? CreateRecipeOptimizer();
        _lossFunction = lossFunction ?? new MeanSquaredErrorLoss<T>();

        _contextLength = options.ContextLength;
        _forecastHorizon = options.ForecastHorizon;
        _hiddenDimension = options.HiddenDimension;
        _numLayers = options.NumLayers;
        _numHeads = options.NumHeads;
        _dropout = options.DropoutRate;
        _useConformalPrediction = options.UseConformalPrediction;
        _confidenceLevel = RequireLevel(options.ConfidenceLevel);
        _fineTuningSteps = options.FineTuningSteps;
        _fineTuningLearningRate = options.FineTuningLearningRate;
        _numFeatures = (options ??= new TimeGPTOptions<T>()).NumFeatures;

        InitializeLayers();
    }

    #endregion

    #region Initialization

    /// <summary>
    /// Initializes the model layers based on configuration.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> This sets up the TimeGPT architecture including
    /// input embedding, large transformer backbone, and output projection.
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
            Layers.AddRange(LayerHelper<T>.CreateDefaultTimeGPTLayers(
                Architecture, _contextLength, _forecastHorizon, _numFeatures,
                _hiddenDimension, _numLayers, _numHeads, _dropout));

            ExtractLayerReferences();
        }
    }

    /// <summary>
    /// Extracts references to key layers for efficient access.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> After creating all layers, we keep direct references
    /// to important ones for quick access during computation.
    /// </para>
    /// </remarks>
    private void ExtractLayerReferences()
    {
        _inputEmbedding = Layers.OfType<DenseLayer<T>>().FirstOrDefault();
        _transformerLayers = Layers.OfType<MultiHeadAttentionLayer<T>>().ToList();
        _outputProjection = Layers.OfType<DenseLayer<T>>().LastOrDefault();
    }

    /// <summary>
    /// Validates that custom layers meet TimeGPT requirements.
    /// </summary>
    /// <param name="layers">The layers to validate.</param>
    /// <remarks>
    /// <para><b>For Beginners:</b> When using custom layers, we ensure they include
    /// the necessary components for the TimeGPT architecture.
    /// </para>
    /// </remarks>
    protected override void ValidateCustomLayers(List<ILayer<T>> layers)
    {
        base.ValidateCustomLayers(layers);

        var attentionCount = layers.OfType<MultiHeadAttentionLayer<T>>().Count();
        if (attentionCount < 1)
        {
            throw new ArgumentException(
                "TimeGPT requires at least one MultiHeadAttentionLayer for the transformer backbone.");
        }
    }

    #endregion

    #region NeuralNetworkBase Overrides

    /// <inheritdoc/>
    public override bool SupportsTraining => _useNativeMode;

    /// <inheritdoc/>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the TimeGPT model, Predict produces predictions from input data. This is the main inference step of the TimeGPT architecture.
    /// </para>
    /// </remarks>
    protected override Tensor<T> PredictCore(Tensor<T> input)
    {
        return _useNativeMode ? Forward(input) : ForecastOnnx(input);
    }

    // UpdateParameters was an empty override, silently dropping every restore. The base
    // distributes the vector over the declared enumeration.
    /// <inheritdoc/>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the TimeGPT model, GetModelMetadata performs a supporting step in the workflow. It keeps the TimeGPT architecture pipeline consistent.
    /// </para>
    /// </remarks>
    public override ModelMetadata<T> GetModelMetadata()
    {
        return new ModelMetadata<T>
        {
            AdditionalInfo = new Dictionary<string, object>
            {
                { "NetworkType", "TimeGPT" },
                { "ContextLength", _contextLength },
                { "ForecastHorizon", _forecastHorizon },
                { "HiddenDimension", _hiddenDimension },
                { "NumLayers", _numLayers },
                { "NumHeads", _numHeads },
                { "UseConformalPrediction", _useConformalPrediction },
                { "ConfidenceLevel", _confidenceLevel },
                { "UseNativeMode", _useNativeMode },
                { "ParameterCount", GetParameterCount() }
            },
            ModelDataProvider = () => _useNativeMode ? this.Serialize() : Array.Empty<byte>()
        };
    }

    /// <summary>
    /// Writes TimeGPT-specific configuration during serialization.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> Saves all the configuration needed to reconstruct this model.
    /// </para>
    /// </remarks>


    /// <summary>
    /// Reads TimeGPT-specific configuration during deserialization.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> Loads the configuration that was saved during serialization.
    /// </para>
    /// </remarks>


    #endregion

    #region IForecastingModel Implementation

    /// <inheritdoc/>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the TimeGPT model, Forecast produces predictions from input data. This is the main inference step of the TimeGPT architecture.
    /// </para>
    /// </remarks>
    protected override Tensor<T> ForecastCore(Tensor<T> historicalData, double[]? quantiles)
    {
        if (quantiles is { Length: > 0 }) RequireCalibration(quantiles);
        var output = _useNativeMode ? Forward(historicalData) : ForecastOnnx(historicalData);
        return quantiles is { Length: > 0 } ? ConformalQuantiles(output, quantiles) : output;
    }

    /// <inheritdoc/>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the TimeGPT model, AutoregressiveForecast produces predictions from input data. This is the main inference step of the TimeGPT architecture.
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
    /// <b>For Beginners:</b> In the TimeGPT model, Evaluate performs a supporting step in the workflow. It keeps the TimeGPT architecture pipeline consistent.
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
    /// <b>For Beginners:</b> In the TimeGPT model, ApplyInstanceNormalization performs a supporting step in the workflow. It keeps the TimeGPT architecture pipeline consistent.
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
    /// forecast so it is expressed on the input's original scale. The multiply/add go
    /// through the Engine so the forecast stays on the autodiff tape.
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

    /// <inheritdoc/>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the TimeGPT model, GetFinancialMetrics calculates evaluation metrics. This summarizes how the TimeGPT architecture is performing.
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
            ["ConfidenceLevel"] = NumOps.FromDouble(_confidenceLevel),
            ["LastLoss"] = lastLoss
        };
    }

    #endregion

    #region Forward/Backward Pass

    /// <summary>
    /// Performs the forward pass through the network.
    /// </summary>
    /// <param name="input">Input tensor.</param>
    /// <returns>Output tensor with forecast values.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> The forward pass:
    /// 1. Embeds input time series
    /// 2. Processes through large transformer backbone
    /// 3. Projects to forecast values
    /// </para>
    /// </remarks>
    private Tensor<T> Forward(Tensor<T> input)
    {
        // RevIN forward: normalize so the embedding + transformer see a zero-mean
        // unit-std series; the reverse step after the head restores the level.
        var current = ApplyInstanceNormalization(input);

        // TimeGPT embeds per timestep ([numFeatures] → hiddenDim) and pools over
        // the sequence, so it needs a rank-3 [batch, seqLen, numFeatures] input. A
        // bare rank-1 [contextLength] context would hit the embedding
        // FeedForwardLayer as a rank-1 tensor (which its matmul rejects).
        bool reshapedToSeq = false;
        if (current.Rank < 3)
        {
            int features = _numFeatures > 0 ? _numFeatures : 1;
            int seqLen = current.Length / features;
            current = current.Reshape(new[] { 1, seqLen, features });
            reshapedToSeq = true;
        }

        foreach (var layer in Layers)
        {
            current = layer.Forward(current);
        }

        // RevIN reverse: restore the input's per-instance level/scale.
        current = DenormalizeForecast(current);

        if (reshapedToSeq && current.Rank == 2 && current.Shape[0] == 1)
            current = Engine.Reshape(current, new[] { current.Shape[1] });

        return current;
    }

    /// <summary>
    /// Training-mode forward. Routes through <see cref="Forward"/> so training uses the
    /// same RevIN normalize/denormalize and rank-3 reshape as inference, keeping training
    /// mode (dropout) active instead of the base default that flips to inference.
    /// </summary>
    protected override Tensor<T> ForwardNativeForTraining(Tensor<T> input)
    {
        return Forward(input);
    }

    /// <inheritdoc/>
    /// <remarks>
    /// Mirrors <see cref="Forward"/>'s preprocessing so the captured activations match the
    /// real forward pass: the context is RevIN-normalized and reshaped to rank-3
    /// [batch, seqLen, numFeatures] before it reaches the embedding layer.
    /// </remarks>
    public override Dictionary<string, Tensor<T>> GetNamedLayerActivations(Tensor<T> input)
    {
        if (!_useNativeMode)
            return base.GetNamedLayerActivations(input);

        var activations = new Dictionary<string, Tensor<T>>();
        var current = ApplyInstanceNormalization(input);
        if (current.Rank < 3)
        {
            int features = _numFeatures > 0 ? _numFeatures : 1;
            current = current.Reshape(new[] { 1, current.Length / features, features });
        }
        for (int i = 0; i < Layers.Count; i++)
        {
            current = Layers[i].Forward(current);
            activations[$"Layer_{i}_{Layers[i].GetType().Name}"] = current.Clone();
        }
        return activations;
    }

    /// <summary>
    /// Performs ONNX-based inference for forecasting.
    /// </summary>
    /// <param name="input">Input tensor with historical data.</param>
    /// <returns>Forecast tensor with predictions.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> ONNX mode uses the pretrained TimeGPT model for
    /// zero-shot forecasting without requiring any training.
    /// </para>
    /// </remarks>
    protected override Tensor<T> ForecastOnnx(Tensor<T> input)
    {
        if (OnnxSession is null)
        {
            throw new InvalidOperationException("ONNX session not initialized.");
        }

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
    /// Measures the model's forecast errors on windows it was not trained on, for conformal quantile forecasts.
    /// </summary>
    /// <param name="historicalData">The context of each calibration window.</param>
    /// <param name="actuals">The values that followed each context, one forecast horizon long.</param>
    /// <remarks>
    /// <para>
    /// The documented TimeGPT method: the absolute errors of forecasts on held-out windows, kept separately for every step
    /// of the horizon. A new call replaces the earlier calibration. The errors are saved with the model.
    /// </para>
    /// <para><b>For Beginners:</b> This tells the model how wrong its forecasts usually are, so that it can say how far
    /// the actual value may lie from its forecast. More windows give more reliable quantiles and allow more extreme ones:
    /// the 0.1 and 0.9 quantiles need at least 4 windows, the 0.05 and 0.95 quantiles at least 9.
    /// </para>
    /// </remarks>
    public void CalibrateConformalPrediction(List<Tensor<T>> historicalData, List<Tensor<T>> actuals)
    {
        if (historicalData is null) throw new ArgumentNullException(nameof(historicalData));
        if (actuals is null) throw new ArgumentNullException(nameof(actuals));
        if (!_useConformalPrediction)
            throw new InvalidOperationException("UseConformalPrediction is off in the TimeGPT options, so there is nothing to calibrate.");
        if (historicalData.Count == 0 || historicalData.Count != actuals.Count)
            throw new ArgumentException(
                $"Calibration needs one actual series per context, and at least one; got {historicalData.Count} contexts and {actuals.Count} series.",
                nameof(actuals));

        var byStep = new List<double>[_forecastHorizon];
        for (int step = 0; step < byStep.Length; step++) byStep[step] = new List<double>();
        for (int i = 0; i < historicalData.Count; i++)
        {
            double[] forecast = Predict(historicalData[i]).Cast<double>().ToArray();
            double[] actual = actuals[i].Cast<double>().ToArray();
            if (forecast.Length != actual.Length || forecast.Length % _forecastHorizon != 0)
                throw new ArgumentException(
                    $"Calibration window {i} has {actual.Length} actual values for a forecast of {forecast.Length}.", nameof(actuals));
            for (int j = 0; j < forecast.Length; j++)
                byStep[j % _forecastHorizon].Add(Math.Abs(forecast[j] - actual[j]));
        }

        foreach (var errors in byStep) errors.Sort();
        _calibrationErrors = byStep.SelectMany(errors => errors).ToArray();
    }

    private void RequireCalibration(double[] quantiles)
    {
        ForecastQuantiles<T>.ValidateLevels(quantiles);
        if (!_useConformalPrediction)
            throw new NotSupportedException(
                "TimeGPT does not support quantile forecasting with UseConformalPrediction off: conformal prediction is its only method.");
        if (_calibrationErrors.Length == 0)
            throw new NotSupportedException(
                "TimeGPT does not support quantile forecasting before it is calibrated: call CalibrateConformalPrediction with "
                + "windows it was not trained on.");
        int windows = _calibrationErrors.Length / _forecastHorizon;
        foreach (double level in quantiles)
            if (ErrorRank(level, windows) > windows)
                throw new ArgumentException(
                    $"The quantile {level:0.####} needs at least {WindowsNeeded(level)} calibration windows; {windows} were given.",
                    nameof(quantiles));
    }

    /// <inheritdoc/>
    private protected override void RegisterInternalState(AiDotNet.Models.ModelStateRegistry<T> state)
    {
        base.RegisterInternalState(state);
        // The default was 0.90 when files without this entry were written.
        state.ResetWhenAbsent("TimeGPT._confidenceLevel", () => _confidenceLevel = 0.90);
    }

    private static double RequireLevel(double confidenceLevel)
        => confidenceLevel > 0.0 && confidenceLevel < 1.0
            ? confidenceLevel
            : throw new ArgumentOutOfRangeException(
                nameof(confidenceLevel), confidenceLevel, "The confidence level must lie strictly between 0 and 1.");

    /// <summary>The fewest windows whose errors can cover the level's interval: coverage / (1 - coverage), rounded up.</summary>
    private static long WindowsNeeded(double level)
    {
        double coverage = Math.Abs(2.0 * level - 1.0);
        return (long)Math.Ceiling(coverage / (1.0 - coverage) - 1e-6);
    }

    /// <summary>
    /// Which of the sorted errors bounds the interval between the quantiles q and 1 - q, whose coverage is |2q - 1|: the
    /// conformal rank ceil((n + 1) x coverage), 0 for the median.
    /// </summary>
    private static int ErrorRank(double level, int windows)
        // The subtraction keeps a rank that is whole on paper from being rounded up by floating-point error.
        => (int)Math.Ceiling((windows + 1) * Math.Abs(2.0 * level - 1.0) - 1e-9);

    /// <summary>
    /// [batch, horizon, levels]: the point forecast plus or minus the calibration error that covers the level's interval at
    /// that forecast step.
    /// </summary>
    private Tensor<T> ConformalQuantiles(Tensor<T> forecast, double[] quantiles)
    {
        int windows = _calibrationErrors.Length / _forecastHorizon;
        var offsets = new double[_forecastHorizon * quantiles.Length];
        for (int i = 0; i < offsets.Length; i++)
        {
            double level = quantiles[i % quantiles.Length];
            int rank = ErrorRank(level, windows);
            if (rank > 0)
                offsets[i] = Math.Sign(level - 0.5) * _calibrationErrors[i / quantiles.Length * windows + rank - 1];
        }

        var center = Engine.Reshape(forecast, new[] { forecast.Length / _forecastHorizon, _forecastHorizon, 1 });
        return Engine.TensorAdd(
            center, new Tensor<double>(new[] { 1, _forecastHorizon, quantiles.Length }, new Vector<double>(offsets)).Cast<T>());
    }

    /// <summary>
    /// The forecast with a prediction interval around it, measured from the calibration errors of each forecast step.
    /// </summary>
    /// <param name="input">The series to forecast.</param>
    /// <param name="confidenceLevel">
    /// The share of actual values the interval should hold, between 0 and 1. Null uses the options' ConfidenceLevel.
    /// </param>
    /// <returns>The forecast and the interval's bounds, each [batch, horizon].</returns>
    /// <exception cref="NotSupportedException">Thrown before <see cref="CalibrateConformalPrediction"/> was called, or with
    /// UseConformalPrediction off.</exception>
    /// <exception cref="ArgumentException">Thrown when the level needs more calibration windows than were given.</exception>
    /// <remarks>
    /// <para>
    /// The split-conformal interval: with n calibration windows, each bound is the ceil((n + 1) x level)-th smallest
    /// absolute error away from the forecast. A 95% interval needs at least 19 windows.
    /// </para>
    /// <para><b>For Beginners:</b> At a level of 0.95, about 95 of 100 actual values should lie between the two bounds. A
    /// higher level gives a wider interval.
    /// </para>
    /// </remarks>
    public (Tensor<T> Forecast, Tensor<T> Lower, Tensor<T> Upper) ForecastWithIntervals(
        Tensor<T> input, double? confidenceLevel = null)
    {
        double level = RequireLevel(confidenceLevel ?? _confidenceLevel);
        var bands = Forecast(input, new[] { (1.0 - level) / 2.0, 0.5, (1.0 + level) / 2.0 });
        return (Band(1), Band(0), Band(2));

        Tensor<T> Band(int index) => Engine.Reshape(
            Engine.TensorNarrow(bands, 2, index, 1).Contiguous(), new[] { bands.Shape[0], bands.Shape[1] });
    }

    /// <summary>
    /// Fine-tunes the model on domain-specific data.
    /// </summary>
    /// <param name="trainingData">Training input data.</param>
    /// <param name="targets">Target values.</param>
    /// <remarks>
    /// <para><b>For Beginners:</b> While TimeGPT works zero-shot, fine-tuning on your
    /// specific domain data can improve accuracy. Only a few hundred steps are typically needed.
    /// </para>
    /// </remarks>
    public void FineTune(List<Tensor<T>> trainingData, List<Tensor<T>> targets)
    {
        if (!_useNativeMode)
            throw new InvalidOperationException("Fine-tuning is only supported in native mode.");

        if (trainingData is null)
            throw new ArgumentNullException(nameof(trainingData));
        if (targets is null)
            throw new ArgumentNullException(nameof(targets));
        if (trainingData.Count == 0 || targets.Count == 0)
            throw new ArgumentException("Fine-tuning requires non-empty training data and targets.");
        if (trainingData.Count != targets.Count)
            throw new ArgumentException("Training data and targets must have the same number of samples.");

        if (_fineTuningSteps <= 0)
            return;

        var rand = _options.Seed is int seed
            ? RandomHelper.CreateSeededRandom(seed)
            : RandomHelper.CreateSecureRandom();

        // Fine-tuning is its own stage at its own learning rate: a fresh optimizer steps it, and the one that trained
        // the model (with its moments and schedule) is back in place afterwards.
        var trainedWith = InstalledTrainOptimizer;
        SetBaseTrainOptimizer(CreateRecipeOptimizer(_fineTuningLearningRate));
        try
        {
            for (int step = 0; step < _fineTuningSteps; step++)
            {
                int idx = rand.Next(trainingData.Count);
                Train(trainingData[idx], targets[idx]);
            }
        }
        finally
        {
            SetBaseTrainOptimizer(trainedWith);
        }
    }

    /// <summary>
    /// Shifts input tensor by appending predictions.
    /// </summary>
    /// <param name="input">Original input tensor.</param>
    /// <param name="predictions">Predictions to append.</param>
    /// <param name="stepsUsed">Number of prediction steps to use.</param>
    /// <returns>Shifted input tensor.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> For multi-step forecasting, we need to update
    /// the input with predictions so we can forecast further.
    /// </para>
    /// </remarks>
    protected override Tensor<T> ShiftInputWithPredictions(Tensor<T> input, Tensor<T> predictions, int stepsUsed)
    {
        var result = new Tensor<T>(input._shape);
        // Use effective context length based on actual input size
        int effectiveContext = Math.Min(_contextLength, input.Length);
        int steps = Math.Min(stepsUsed, effectiveContext);

        // Shift old values left - guard against input.Length < _contextLength
        for (int i = 0; i < effectiveContext - steps && i + steps < input.Length; i++)
        {
            result.Data.Span[i] = input.Data.Span[i + steps];
        }

        // Append predictions - guard against result and predictions bounds
        for (int i = 0; i < steps && i < predictions.Length; i++)
        {
            int targetIdx = effectiveContext - steps + i;
            if (targetIdx >= 0 && targetIdx < result.Length)
            {
                result.Data.Span[targetIdx] = predictions.Data.Span[i];
            }
        }

        return result;
    }

    /// <summary>
    /// Concatenates multiple prediction tensors into a single tensor.
    /// </summary>
    /// <param name="predictions">List of prediction tensors.</param>
    /// <param name="totalSteps">Total number of steps to include.</param>
    /// <returns>Concatenated predictions tensor.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> When doing forecasting in chunks, we combine
    /// all predictions into one final result.
    /// </para>
    /// </remarks>
    protected override Tensor<T> ConcatenatePredictions(List<Tensor<T>> predictions, int totalSteps)
    {
        if (predictions.Count == 0)
        {
            return new Tensor<T>(new[] { 1, totalSteps, _numFeatures });
        }

        // Determine dimensions from first prediction
        var first = predictions[0];
        int batchSize = first.Shape.Length > 0 ? first.Shape[0] : 1;
        int numFeatures = first.Shape.Length > 2 ? first.Shape[2] : _numFeatures;

        var result = new Tensor<T>(new[] { batchSize, totalSteps, numFeatures });
        int currentStep = 0;

        foreach (var pred in predictions)
        {
            int predSteps = pred.Shape.Length > 1 ? pred.Shape[1] : pred.Length / (batchSize * numFeatures);
            int stepsToCopy = Math.Min(predSteps, totalSteps - currentStep);

            for (int b = 0; b < batchSize; b++)
            {
                for (int t = 0; t < stepsToCopy; t++)
                {
                    // One feature row; indices grow with f, so the in-bounds part is a prefix.
                    int srcIdx = b * predSteps * numFeatures + t * numFeatures;
                    int dstIdx = b * totalSteps * numFeatures + (currentStep + t) * numFeatures;
                    int rowCount = Math.Min(numFeatures, Math.Min(pred.Length - srcIdx, result.Length - dstIdx));
                    if (rowCount > 0)
                    {
                        pred.Data.Span.Slice(srcIdx, rowCount).CopyTo(result.Data.Span.Slice(dstIdx, rowCount));
                    }
                }
            }

            currentStep += stepsToCopy;
            if (currentStep >= totalSteps)
                break;
        }

        return result;
    }

    #endregion

    #region IDisposable

    /// <summary>
    /// Releases resources used by the model.
    /// </summary>
    /// <param name="disposing">True if called from Dispose method.</param>
    /// <remarks>
    /// <para><b>For Beginners:</b> This ensures proper cleanup of resources,
    /// especially the ONNX session which uses native memory.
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

