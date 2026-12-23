using System.IO;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Finance.Interfaces;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.LossFunctions;
using AiDotNet.LearningRateSchedulers;
using AiDotNet.Models;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Validation;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.Helpers;
using Microsoft.ML.OnnxRuntime;
using OnnxTensors = Microsoft.ML.OnnxRuntime.Tensors;

using AiDotNet.Finance.Base;
namespace AiDotNet.Finance.Forecasting.Foundation;

/// <summary>
/// TOTO — Datadog's Time Series Foundation Model for Observability.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// TOTO is Datadog's domain-specific time series foundation model optimized for IT operations,
/// infrastructure monitoring, and observability. Pre-trained on 1 trillion data points from
/// the Datadog observability platform, it excels at SRE metrics and anomaly detection.
/// </para>
/// <para><b>For Beginners:</b> TOTO is a specialized model from Datadog, trained on 1 trillion
/// data points from real-world server monitoring. It excels at predicting system metrics
/// like CPU usage, memory consumption, and request latency. If you monitor infrastructure
/// and need to forecast capacity or detect anomalies before they cause outages, TOTO is
/// purpose-built for that domain.</para>
/// <para>
/// <b>Reference:</b> Datadog, "Introducing Toto: A state-of-the-art time series foundation model", 2025.
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Create a TOTO model (Datadog) for observability time series forecasting
/// // Pre-trained on 1 trillion data points from real-world infrastructure monitoring
/// var architecture = new NeuralNetworkArchitecture&lt;double&gt;(
///     inputType: InputType.OneDimensional,
///     taskType: NeuralNetworkTaskType.Regression,
///     inputHeight: 512, inputWidth: 1, inputDepth: 1, outputSize: 24);
///
/// // Training mode optimized for SRE metrics and anomaly detection
/// var model = new TOTO&lt;double&gt;(architecture);
///
/// // ONNX inference mode with pre-trained model
/// var onnxModel = new TOTO&lt;double&gt;(architecture, "toto.onnx");
/// </code>
/// </example>
[ModelDomain(ModelDomain.Finance)]
[ModelDomain(ModelDomain.TimeSeries)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelCategory(ModelCategory.Transformer)]
[ModelCategory(ModelCategory.FoundationModel)]
[ModelTask(ModelTask.Forecasting)]
[ModelTask(ModelTask.AnomalyDetection)]
[ModelComplexity(ModelComplexity.High)]
[ResearchPaper("Toto: Time Series Optimized Transformer for Observability", "https://arxiv.org/abs/2407.07874", Year = 2024, Authors = "Ben Cohen, Emaad Khwaja, Kan Wang, Charles Masson, Elise Ramé, Youssef Doubli, Othmane Abou-Amal")]
    [ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
public partial class TOTO<T> : TimeSeriesFoundationModelBase<T>
{
    #region Fields

    private readonly bool _useNativeMode;

    private readonly IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> _optimizer;
    private readonly ILossFunction<T> _lossFunction;
    private readonly TOTOOptions<T> _options;

    private int _contextLength;
    private int _forecastHorizon;
    private int _patchLength;
    private int _hiddenDimension;
    private int _numLayers;
    private int _numHeads;
    private int _intermediateSize;
    private double _dropout;
    private FoundationModelSize _modelSize;

    // Per-feature RevIN statistics (Kim et al. 2022) captured during
    // ApplyInstanceNormalization, used to denormalize the forecast back to the
    // input's scale so level-shifted inputs yield distinct forecasts.
    [Scratch]
    private Tensor<T>? _revinMean;
    [Scratch]
    private Tensor<T>? _revinStd;

    #endregion

    #region Properties

    /// <inheritdoc/>
    public override int SequenceLength => _contextLength;
    /// <inheritdoc/>
    public override int PredictionHorizon => _forecastHorizon;
    /// <inheritdoc/>
    public override int NumFeatures => 1;
    /// <inheritdoc/>
    public override int PatchSize => _patchLength;
    /// <inheritdoc/>
    public override int Stride => _patchLength;
    /// <inheritdoc/>
    public override bool IsChannelIndependent => true;
    /// <inheritdoc/>
    public override bool UseNativeMode => _useNativeMode;
    /// <summary>The published size this model is configured as.</summary>
    public FoundationModelSize ModelSize => _modelSize;
    /// <inheritdoc/>
    public override int MaxContextLength => _contextLength;
    /// <inheritdoc/>
    public override int MaxPredictionHorizon => _forecastHorizon;

    #endregion

    #region Constructors

    /// <summary>
    /// Creates a TOTO model using a pretrained ONNX model.
    /// </summary>
    public TOTO(
        NeuralNetworkArchitecture<T> architecture,
        string onnxModelPath,
        TOTOOptions<T>? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null)
        : base(architecture, lossFunction ?? new MeanSquaredErrorLoss<T>(), 0.0)
    {
        if (string.IsNullOrWhiteSpace(onnxModelPath))
            throw new ArgumentException("ONNX model path cannot be null or empty.", nameof(onnxModelPath));
        if (!File.Exists(onnxModelPath))
            throw new FileNotFoundException($"ONNX model not found: {onnxModelPath}");

        options ??= new TOTOOptions<T>();
        _options = options;
        Options = _options;

        _useNativeMode = false;
        OnnxModelPath = onnxModelPath;
        OnnxSession = new InferenceSession(onnxModelPath);

        CopyOptionsToFields(options);
        _optimizer = optimizer ?? CreatePaperOptimizer(options);
        _lossFunction = lossFunction ?? new MeanSquaredErrorLoss<T>();
        SetBaseTrainOptimizer(_optimizer);
    }

    /// <summary>
    /// Creates a TOTO model in native mode for training or fine-tuning.
    /// </summary>
    public TOTO(
        NeuralNetworkArchitecture<T> architecture,
        TOTOOptions<T>? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null)
        : base(architecture, lossFunction ?? new MeanSquaredErrorLoss<T>(), 0.0)
    {
        options ??= new TOTOOptions<T>();
        _options = options;
        Options = _options;

        _useNativeMode = true;
        OnnxSession = null;
        OnnxModelPath = null;

        CopyOptionsToFields(options);
        _optimizer = optimizer ?? CreatePaperOptimizer(options);
        _lossFunction = lossFunction ?? new MeanSquaredErrorLoss<T>();
        SetBaseTrainOptimizer(_optimizer);
        // Size the context window to the architecture's actual input so the patch
        // layers match the input the model is given (the options default assumes
        // paper scale, which need not match the configured architecture).
        if (architecture.InputSize > 0)
            _contextLength = architecture.InputSize;
        InitializeLayers();
    }

    private void CopyOptionsToFields(TOTOOptions<T> options)
    {
        Guard.Positive(options.ContextLength, nameof(options.ContextLength));
        Guard.Positive(options.ForecastHorizon, nameof(options.ForecastHorizon));
        Guard.Positive(options.PatchLength, nameof(options.PatchLength));
        Guard.Positive(options.HiddenDimension, nameof(options.HiddenDimension));
        Guard.Positive(options.NumLayers, nameof(options.NumLayers));
        Guard.Positive(options.NumHeads, nameof(options.NumHeads));
        if (double.IsNaN(options.LearningRate) || double.IsInfinity(options.LearningRate) || options.LearningRate <= 0.0)
            throw new ArgumentOutOfRangeException(nameof(options.LearningRate), "Learning rate must be finite and positive.");
        if (double.IsNaN(options.Beta1) || double.IsInfinity(options.Beta1) || options.Beta1 < 0.0 || options.Beta1 >= 1.0)
            throw new ArgumentOutOfRangeException(nameof(options.Beta1), "Beta1 must be finite and in [0, 1).");
        if (double.IsNaN(options.Beta2) || double.IsInfinity(options.Beta2) || options.Beta2 < 0.0 || options.Beta2 >= 1.0)
            throw new ArgumentOutOfRangeException(nameof(options.Beta2), "Beta2 must be finite and in [0, 1).");
        if (double.IsNaN(options.WeightDecay) || double.IsInfinity(options.WeightDecay) || options.WeightDecay < 0.0)
            throw new ArgumentOutOfRangeException(nameof(options.WeightDecay), "Weight decay must be finite and non-negative.");
        Guard.NonNegative(options.WarmupSteps, nameof(options.WarmupSteps));
        Guard.Positive(options.TotalTrainingSteps, nameof(options.TotalTrainingSteps));
        if (options.TotalTrainingSteps < options.WarmupSteps)
            throw new ArgumentException("Total training steps must be at least the warmup steps.", nameof(options));

        _contextLength = options.ContextLength;
        _forecastHorizon = options.ForecastHorizon;
        _patchLength = options.PatchLength;
        _hiddenDimension = options.HiddenDimension;
        _numLayers = options.NumLayers;
        _numHeads = options.NumHeads;
        _intermediateSize = options.IntermediateSize;
        _dropout = options.DropoutRate;
        _modelSize = options.ModelSize;
    }

    private IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> CreatePaperOptimizer(TOTOOptions<T> options)
    {
        return new AdamWOptimizer<T, Tensor<T>, Tensor<T>>(
            this,
            new AdamWOptimizerOptions<T, Tensor<T>, Tensor<T>>
            {
                InitialLearningRate = options.LearningRate,
                Beta1 = options.Beta1,
                Beta2 = options.Beta2,
                WeightDecay = options.WeightDecay,
                UseAdaptiveLearningRate = false,
                UseAdaptiveBetas = false,
                UseAMSGrad = false,
                EnableGradientClipping = false,
                LearningRateScheduler = new LinearWarmupScheduler(
                    baseLearningRate: options.LearningRate,
                    warmupSteps: options.WarmupSteps,
                    totalSteps: options.TotalTrainingSteps,
                    warmupInitLr: options.WarmupSteps > 0
                        ? options.LearningRate / options.WarmupSteps
                        : options.LearningRate,
                    decayMode: LinearWarmupScheduler.DecayMode.Cosine,
                    endLr: 0.0),
                SchedulerStepMode = SchedulerStepMode.StepPerBatch
            });
    }

    #endregion

    #region Initialization

    /// <inheritdoc/>
    protected override void InitializeLayers()
    {
        if (Architecture.Layers is not null && Architecture.Layers.Count > 0)
        {
            Layers.AddRange(Architecture.Layers);
        }
        else if (_useNativeMode)
        {
            Layers.AddRange(LayerHelper<T>.CreateDefaultTOTOLayers(
                _contextLength, _forecastHorizon, _patchLength,
                _hiddenDimension, _numLayers, _numHeads, _intermediateSize, _dropout));
        }
    }

    #endregion

    #region NeuralNetworkBase Overrides

    /// <inheritdoc/>
    public override bool SupportsTraining => _useNativeMode;

    /// <inheritdoc/>
    protected override Tensor<T> PredictCore(Tensor<T> input)
    {
        // As in ForecastCore: the native core reads its input as one series, so a [B, L, F] batch goes row by row.
        if (_useNativeMode && input.Rank == 3 && input.Shape[0] > 1)
            return PredictEachRow(input, PredictCore);

        return _useNativeMode ? ForwardNative(input) : ForecastOnnx(input);
    }

    // UpdateParameters was an empty override, silently dropping every restore. The base
    // distributes the vector over the declared enumeration.
    /// <inheritdoc/>
    public override ModelMetadata<T> GetModelMetadata()
    {
        return new ModelMetadata<T>
        {
            AdditionalInfo = new Dictionary<string, object>
            {
                { "NetworkType", "TOTO" },
                { "ContextLength", _contextLength },
                { "ForecastHorizon", _forecastHorizon },
                { "PatchLength", _patchLength },
                { "HiddenDimension", _hiddenDimension },
                { "NumLayers", _numLayers },
                { "NumHeads", _numHeads },
                { "ModelSize", _modelSize.ToString() },
                { "UseNativeMode", _useNativeMode },
                { "ParameterCount", GetParameterCount() }
            },
            ModelDataProvider = () => _useNativeMode ? this.Serialize() : Array.Empty<byte>()
        };
    }

    /// <inheritdoc/>


    /// <inheritdoc/>


    #endregion

    #region IForecastingModel Implementation

    /// <inheritdoc/>
    protected override Tensor<T> ForecastCore(Tensor<T> historicalData, double[]? quantiles)
    {
        // The native core treats its input as ONE series, so a [B, L, F] batch is forecast row by row: one forecast
        // per row, each equal to that row's forecast alone (#3004 item 5).
        if (_useNativeMode && historicalData.Rank == 3 && historicalData.Shape[0] > 1)
            return PredictEachRow(historicalData, row => ForecastCore(row, quantiles));

        if (quantiles is not null && quantiles.Length > 0)
            throw new NotSupportedException("TOTO does not support quantile forecasting. Pass null for point forecasts.");

        return _useNativeMode ? ForwardNative(historicalData) : ForecastOnnx(historicalData);
    }

    /// <inheritdoc/>
    public override Tensor<T> AutoregressiveForecast(Tensor<T> input, int steps)
    {
        if (steps <= 0)
            throw new ArgumentOutOfRangeException(nameof(steps), steps, "Steps must be positive.");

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
                currentInput = ShiftInputWithPredictions(currentInput, prediction, stepsUsed);
        }

        return ConcatenatePredictions(predictions, steps);
    }

    /// <inheritdoc/>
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
    public override Tensor<T> ApplyInstanceNormalization(Tensor<T> input)
        // RevIN forward (Kim et al. 2022), delegated to the shared tape-tracked helper. The previous
        // hand-rolled version accumulated mean/variance with scalar NumOps arithmetic and wrote the
        // output through result.Data.Span[...], which the autodiff tape cannot observe: the normalised
        // tensor came back as a LEAF, so no gradient could flow through the normalisation. RevIN is a
        // differentiable layer in the paper, not a preprocessing step.
        // Each instance of a [batch, steps, features] input is normalized by its own statistics, over time only:
        // pooling the reduction over the batch as well made a row's normalization depend on the other rows (#3027).
        => NormalizePerInstanceFeatureOnTape(
            input, input.Rank > 1 ? input.Shape[input.Rank - 1] : 1, DefaultRevInEpsilon, out _revinMean, out _revinStd);

    /// <summary>
    /// RevIN reverse step (Kim et al. 2022): restores each feature's mean/std to
    /// the forecast so it is on the input's original scale. Tape-connected.
    /// </summary>
    private Tensor<T> DenormalizeForecast(Tensor<T> forecast)
    {
        if (_revinMean is null || _revinStd is null)
            return forecast;
        int rowWidth = _revinMean.Shape[0] * _revinMean.Shape[_revinMean.Rank - 1];
        if (rowWidth <= 0 || forecast.Length % rowWidth != 0)
            return forecast;

        // Each instance's forecast gets that instance's own per-feature mean and std back.
        return DenormalizePerInstanceFeature(forecast, _revinMean, _revinStd);
    }

    /// <inheritdoc/>
    public override Dictionary<string, T> GetFinancialMetrics()
    {
        T lastLoss = LastLoss is not null ? LastLoss : NumOps.Zero;
        return new Dictionary<string, T>
        {
            ["ContextLength"] = NumOps.FromDouble(_contextLength),
            ["ForecastHorizon"] = NumOps.FromDouble(_forecastHorizon),
            ["PatchLength"] = NumOps.FromDouble(_patchLength),
            ["HiddenDimension"] = NumOps.FromDouble(_hiddenDimension),
            ["NumLayers"] = NumOps.FromDouble(_numLayers),
            ["LastLoss"] = lastLoss
        };
    }

    #endregion

    #region Forward/Backward Pass

    private Tensor<T> ForwardNative(Tensor<T> input)
    {
        var current = ApplyInstanceNormalization(input);

        // Flatten the whole series to a single batch row [1, length] so the patch
        // ReshapeLayer reshapes the entire sequence rather than mis-reading the
        // leading dimension as a batch axis.
        bool flattened = !(current.Rank == 2 && current.Shape[0] == 1);
        if (flattened)
            current = current.Reshape(new[] { 1, current.Length });

        // Helper emits a flat, sequentially-composable Layers list
        // (Reshape → Dense(patch) → N × TransformerEncoderLayer
        // (+ optional Dropout) → Flatten → Dense(head)).
        foreach (var layer in Layers)
            current = layer.Forward(current);

        // RevIN reverse: put the forecast back on the input's per-feature scale.
        current = DenormalizeForecast(current);

        if (flattened && current.Rank == 2 && current.Shape[0] == 1)
            current = Engine.Reshape(current, new[] { current.Shape[1] });

        return current;
    }

    /// <inheritdoc/>
    /// <remarks>
    /// TOTO's native forward normalizes the series and presents the patch
    /// reshape as one batch row. The base activation walker feeds the raw
    /// rank-1 series directly to <see cref="ReshapeLayer{T}"/>, which treats
    /// every scalar as a separate sample and cannot form a context patch.
    /// Mirror the real forward preparation so introspection observes the same
    /// paper path that prediction and training use.
    /// </remarks>
    public override Dictionary<string, Tensor<T>> GetNamedLayerActivations(Tensor<T> input)
    {
        if (!_useNativeMode)
            return base.GetNamedLayerActivations(input);

        bool wasTraining = IsTrainingMode;
        SetTrainingMode(false);
        try
        {
            var activations = new Dictionary<string, Tensor<T>>();
            var current = ApplyInstanceNormalization(input);
            if (!(current.Rank == 2 && current.Shape[0] == 1))
                current = current.Reshape(new[] { 1, current.Length });

            for (int i = 0; i < Layers.Count; i++)
            {
                current = Layers[i].Forward(current);
                activations[$"Layer_{i}_{Layers[i].GetType().Name}"] = current.Clone();
            }

            return activations;
        }
        finally
        {
            SetTrainingMode(wasTraining);
        }
    }

    /// <inheritdoc />
    protected override Tensor<T> ForecastOnnx(Tensor<T> input)
    {
        if (OnnxSession == null)
            throw new InvalidOperationException("ONNX session is not initialized.");

        int batchSize = input.Rank > 1 ? input.Shape[0] : 1;
        int seqLen = input.Rank > 1 ? input.Shape[1] : input.Length;
        int features = input.Rank > 2 ? input.Shape[2] : 1;

        var inputData = new float[batchSize * seqLen * features];
        NumOps.ToFloatSpan(input.AsSpan().Slice(0, Math.Min(input.Length, inputData.Length)), inputData.AsSpan(0, Math.Min(input.Length, inputData.Length)));

        var inputTensor = new OnnxTensors.DenseTensor<float>(
            inputData, new[] { batchSize, seqLen, features });

        var inputs = new List<NamedOnnxValue>
        {
            NamedOnnxValue.CreateFromTensor("input", inputTensor)
        };

        using var results = OnnxSession.Run(inputs);
        var outputTensor = results.First().AsTensor<float>();

        var outputShape = outputTensor.Dimensions.ToArray();
        var output = new Tensor<T>(outputShape);

        int totalElements = 1;
        foreach (var dim in outputShape) totalElements *= dim;

        NumOps.FromFloatSpan(outputTensor.ToDenseTensor().Buffer.Span.Slice(0, Math.Min(totalElements, output.Length)), output.Data.Span.Slice(0, Math.Min(totalElements, output.Length)));

        return output;
    }

    #endregion

    #region Parameter Estimation

    private new int GetParameterCount()
    {
        int numPatches = _contextLength / _patchLength;
        long total = (long)_patchLength * _hiddenDimension + _hiddenDimension;

        long perLayer = 4L * _hiddenDimension * _hiddenDimension + 4 * _hiddenDimension;
        perLayer += 2L * _hiddenDimension * _intermediateSize + _hiddenDimension + _intermediateSize;
        perLayer += 4L * _hiddenDimension;
        total += perLayer * _numLayers;

        total += 2L * _hiddenDimension;
        total += (long)numPatches * _hiddenDimension * _forecastHorizon;

        return (int)Math.Min(total, int.MaxValue);
    }

    #endregion
}
