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
using AiDotNet.Validation;
using Microsoft.ML.OnnxRuntime;
using OnnxTensors = Microsoft.ML.OnnxRuntime.Tensors;

using AiDotNet.Finance.Base;
namespace AiDotNet.Finance.Forecasting.Foundation;

/// <summary>
/// YingLong — Alibaba's Enterprise Time Series Foundation Model.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// YingLong is Alibaba's transformer-based time series foundation model designed for
/// general-purpose forecasting with a focus on cloud and enterprise workloads.
/// Pre-trained on large-scale data from Alibaba's data infrastructure.
/// </para>
/// <para><b>For Beginners:</b> YingLong is Alibaba's general-purpose time series forecasting
/// model, pre-trained on massive amounts of data from Alibaba's cloud infrastructure. It is
/// designed to handle enterprise-scale workloads like demand forecasting, capacity planning,
/// and resource allocation. Think of it as a forecasting model that has already learned from
/// one of the largest e-commerce and cloud platforms in the world.</para>
/// <para>
/// <b>Quantiles:</b> the model predicts the 99 levels 0.01 to 0.99 for every future step and trains them together with
/// the paper's weighted quantile loss (Equation 5 and Appendix B). <c>Forecast(input, levels)</c> returns
/// [batch, horizon, levels] for any of those levels; the point forecast is the median. Each level is its own output, as in
/// the paper, so the levels are not forced to be in order. Pass a loss function to train the point forecast with it instead.
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Create a YingLong model (Alibaba) for enterprise time series forecasting
/// // Pre-trained on massive data from Alibaba's cloud and e-commerce infrastructure
/// var architecture = new NeuralNetworkArchitecture&lt;double&gt;(
///     inputType: InputType.OneDimensional,
///     taskType: NeuralNetworkTaskType.Regression,
///     inputHeight: 512, inputWidth: 1, inputDepth: 1, outputSize: 24);
///
/// // Training mode with transformer backbone for enterprise workloads
/// var model = new YingLong&lt;double&gt;(architecture);
///
/// // ONNX inference mode with pre-trained model
/// var onnxModel = new YingLong&lt;double&gt;(architecture, "yinglong.onnx");
/// </code>
/// </example>
[ModelDomain(ModelDomain.Finance)]
[ModelDomain(ModelDomain.TimeSeries)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelCategory(ModelCategory.Transformer)]
[ModelCategory(ModelCategory.FoundationModel)]
[ModelTask(ModelTask.Forecasting)]
[ModelComplexity(ModelComplexity.High)]
[ResearchPaper("Output Scaling: YingLong-Delayed Chain of Thought in a Large Pretrained Time Series Forecasting Model", "https://arxiv.org/abs/2506.11029", Year = 2025, Authors = "Xue Wang, Tian Zhou, Jinyang Gao, Bolin Ding, Jingren Zhou")]
    [ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
public partial class YingLong<T> : TimeSeriesFoundationModelBase<T>
{
    #region Fields

    private readonly bool _useNativeMode;

    private readonly IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> _optimizer;
    private readonly ILossFunction<T> _lossFunction;
    private readonly YingLongOptions<T> _options;

    private int _contextLength;
    private int _forecastHorizon;
    private int _patchLength;
    private int _hiddenDimension;
    private int _numLayers;
    private int _numHeads;
    private int _intermediateSize;
    private double _dropout;
    private FoundationModelSize _modelSize;

    // The official head predicts the levels 0.01, 0.02, ..., 0.99 (quantitleLoss(99, ...) in the released model code).
    private const int LevelCount = 99;
    private static readonly double[] Levels = ForecastQuantiles<T>.EvenLevels(LevelCount);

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
    /// Creates a YingLong model using a pretrained ONNX model.
    /// </summary>
    public YingLong(
        NeuralNetworkArchitecture<T> architecture,
        string onnxModelPath,
        YingLongOptions<T>? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null)
        : base(architecture, lossFunction ?? new PublishedForecastLoss<T>(), 1.0)
    {
        if (string.IsNullOrWhiteSpace(onnxModelPath))
            throw new ArgumentException("ONNX model path cannot be null or empty.", nameof(onnxModelPath));
        if (!File.Exists(onnxModelPath))
            throw new FileNotFoundException($"ONNX model not found: {onnxModelPath}");

        options ??= new YingLongOptions<T>();
        _options = options;
        Options = _options;

        _useNativeMode = false;
        OnnxModelPath = onnxModelPath;
        OnnxSession = new InferenceSession(onnxModelPath);

        _optimizer = optimizer ?? CreatePaperOptimizer(options);
        _lossFunction = lossFunction ?? new PublishedForecastLoss<T>();

        CopyOptionsToFields(options);
    }

    /// <summary>
    /// Creates a YingLong model in native mode for training or fine-tuning.
    /// </summary>
    public YingLong(
        NeuralNetworkArchitecture<T> architecture,
        YingLongOptions<T>? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null)
        : base(architecture, lossFunction ?? new PublishedForecastLoss<T>(), 1.0)
    {
        options ??= new YingLongOptions<T>();
        _options = options;
        Options = _options;

        _useNativeMode = true;
        OnnxSession = null;
        OnnxModelPath = null;

        _optimizer = optimizer ?? CreatePaperOptimizer(options);
        _lossFunction = lossFunction ?? new PublishedForecastLoss<T>();
        // Wire it into the base slot. Without this _optimizer was assigned and never read: as a
        // Finance model, Train routes through FinancialModelBase -> TrainWithTape(.., TrainingOptimizer),
        // TrainingOptimizer defaults to null, and the framework default optimizer won instead.
        // Identical dead-dependency shape to LLMTime; MOIRAI wires it exactly this way.
        SetBaseTrainOptimizer(_optimizer);

        CopyOptionsToFields(options);
        InitializeLayers();
    }

    private IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> CreatePaperOptimizer(YingLongOptions<T> options)
    {
        // YingLong section 6.2: AdamW, lr=1e-4, weight decay=0.1,
        // beta1=0.9 and beta2=0.95. Keep these configurable while making
        // the paper recipe the native model's default.
        return new AdamWOptimizer<T, Tensor<T>, Tensor<T>>(
            this,
            new AdamWOptimizerOptions<T, Tensor<T>, Tensor<T>>
            {
                InitialLearningRate = options.LearningRate,
                WeightDecay = options.WeightDecay,
                Beta1 = options.Beta1,
                Beta2 = options.Beta2,
                UseAMSGrad = false,
                LearningRateScheduler = new AiDotNet.LearningRateSchedulers.LinearWarmupScheduler(
                    baseLearningRate: options.LearningRate,
                    warmupSteps: options.WarmupSteps,
                    totalSteps: options.TotalTrainingSteps,
                    // The first optimizer update is warmup step 1, not a
                    // zero-rate no-op: lr / warmupSteps matches the paper's
                    // linear ramp while preserving Train()'s update contract.
                    warmupInitLr: options.WarmupSteps > 0
                        ? options.LearningRate / options.WarmupSteps
                        : options.LearningRate,
                    decayMode: AiDotNet.LearningRateSchedulers.LinearWarmupScheduler.DecayMode.Cosine,
                    endLr: 0.0),
                SchedulerStepMode = AiDotNet.LearningRateSchedulers.SchedulerStepMode.StepPerBatch
            });
    }

    private void CopyOptionsToFields(YingLongOptions<T> options)
    {
        Guard.Positive(options.ContextLength, nameof(options.ContextLength));
        Guard.Positive(options.ForecastHorizon, nameof(options.ForecastHorizon));
        Guard.Positive(options.PatchLength, nameof(options.PatchLength));
        Guard.Positive(options.HiddenDimension, nameof(options.HiddenDimension));
        Guard.Positive(options.NumLayers, nameof(options.NumLayers));
        Guard.Positive(options.NumHeads, nameof(options.NumHeads));
        Guard.Positive(options.IntermediateSize, nameof(options.IntermediateSize));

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
            Layers.AddRange(LayerHelper<T>.CreateDefaultYingLongLayers(
                _contextLength, _forecastHorizon * LevelCount, _patchLength,
                _hiddenDimension, _numLayers, _numHeads, _intermediateSize, _dropout));
        }
    }

    #endregion

    #region Training

    /// <inheritdoc/>
    /// <remarks>The official loss (<c>quantitleLoss</c>): the pinball loss of the 99 levels, each divided by
    /// sqrt(q (1 - q)) and by the series' mean absolute target.</remarks>
    protected override IReadOnlyList<AiDotNet.Training.TrainingObjective<T>>? DefineTrainingObjectives(Tensor<T> input, Tensor<T> target)
    {
        if (!_useNativeMode || LossFunction is not PublishedForecastLoss<T>) return null;

        EnsureLayerRandomSeedsWired();
        var normalized = NormalizeInstanceReversibly(ForecastHead<T>.Rows(input), out var mean, out var std);
        var actual = ForecastHead<T>.Targets(target, normalized.Shape[0], _forecastHorizon);
        var scale = ForecastHead<T>.Column(std);
        var normalizedTarget = Engine.TensorDivide(Engine.TensorSubtract(actual, ForecastHead<T>.Column(mean)), scale);
        // The official loss compares on the series' own scale: there every error is scale times the normalized one.
        var weight = Engine.TensorDivide(scale, Engine.TensorAddScalar(
            Engine.ReduceMean(Engine.TensorAbs(actual), new[] { 1 }, keepDims: true), NumOps.FromDouble(1e-4)));
        return new[]
        {
            new AiDotNet.Training.TrainingObjective<T>(
                new[] { normalized.Contiguous(), normalizedTarget.Contiguous(), weight.Contiguous() },
                data => WeightedQuantileLoss(PredictLevels(data[0]), data[1], data[2])),
        };
    }

    /// <summary>
    /// The mean over series, steps and levels of seriesWeight x pinball / sqrt(q (1 - q)).
    /// </summary>
    /// <param name="predictions">Predictions [batch, horizon, 99].</param>
    /// <param name="target">Targets [batch, horizon].</param>
    /// <param name="seriesWeight">One weight per series [batch, 1].</param>
    internal static Tensor<T> WeightedQuantileLoss(Tensor<T> predictions, Tensor<T> target, Tensor<T> seriesWeight)
    {
        var engine = AiDotNetEngine.Current;
        var numOps = MathHelper.GetNumericOperations<T>();
        int batch = target.Shape[0];
        int horizon = target.Shape[1];
        var byLevel = new[] { target.Length, LevelCount };
        var bySeries = new[] { batch, horizon * LevelCount };
        var levelWeight = new Tensor<T>(new[] { 1, LevelCount }, new Vector<T>(
            Levels.Select(q => 1.0 / Math.Sqrt(q * (1.0 - q))).Select(numOps.FromDouble).ToArray()));

        var loss = engine.Reshape(ForecastQuantiles<T>.PinballLoss(predictions, target, Levels), byLevel);
        loss = engine.TensorMultiply(loss, engine.TensorBroadcastTo(levelWeight, byLevel).Contiguous());
        loss = engine.TensorMultiply(
            engine.Reshape(loss, bySeries), engine.TensorBroadcastTo(seriesWeight, bySeries).Contiguous());
        return engine.TensorMultiplyScalar(
            engine.ReduceSum(loss, null, keepDims: false), numOps.FromDouble(1.0 / loss.Length));
    }

    /// <inheritdoc/>
    protected override void OnMutableConstructorConfigurationRestored()
    {
        base.OnMutableConstructorConfigurationRestored();
        if (_useNativeMode) ForecastHead<T>.RequireWidth(Layers, _forecastHorizon, LevelCount, "YingLong");
    }

    #endregion

    #region NeuralNetworkBase Overrides

    /// <inheritdoc/>
    public override bool SupportsTraining => _useNativeMode;

    /// <inheritdoc/>
    protected override Tensor<T> PredictCore(Tensor<T> input)
    {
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
                { "NetworkType", "YingLong" },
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
        if (quantiles is { Length: > 0 })
        {
            ForecastQuantiles<T>.ValidateLevels(quantiles);
            if (!_useNativeMode) throw ForecastHead<T>.NoOnnxQuantiles("YingLong");
            return ForecastQuantiles<T>.SelectTrained(ForecastLevels(historicalData), Levels, quantiles);
        }

        return _useNativeMode ? ForwardNative(historicalData) : ForecastOnnx(historicalData);
    }

    /// <inheritdoc/>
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
        => NormalizeInstanceReversibly(input, out _, out _);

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

    /// <summary>
    /// Captures per-layer activations of the native forward pass. Mirrors
    /// <see cref="ForwardNative"/>'s instance-normalization + rank-1 -> [1, N] promotion so the
    /// first ReshapeLayer (which expects <c>contextLength</c> elements per sample) receives a
    /// batched tensor, rather than the base walk feeding the raw rank-1 input straight in.
    /// </summary>
    /// <remarks>
    /// Without this override NamedLayerActivations_ShouldBeNonEmpty threw
    /// "ReshapeLayer per-sample input element count (1) does not match output element count (1024)":
    /// the base implementation walks Layers directly, skipping the normalization and shape promotion
    /// that ForwardNative performs, so the very first layer saw a rank-1 tensor it cannot consume.
    /// MOMENT carries the identical override in this same folder for the identical reason.
    /// </remarks>
    public override Dictionary<string, Tensor<T>> GetNamedLayerActivations(Tensor<T> input)
    {
        if (input is null) throw new ArgumentNullException(nameof(input));

        var activations = new Dictionary<string, Tensor<T>>();
        if (!_useNativeMode || Layers.Count == 0)
            return activations;

        var current = ApplyInstanceNormalization(input);
        if (current.Rank == 1)
            current = current.Reshape(new[] { 1, current.Length });

        for (int i = 0; i < Layers.Count; i++)
        {
            current = Layers[i].Forward(current);
            activations[$"Layer_{i}_{Layers[i].GetType().Name}"] = current.Clone();
        }

        return activations;
    }

    /// <summary>The point forecast, the median: [batch, horizon], or [horizon] for a rank-1 input.</summary>
    private Tensor<T> ForwardNative(Tensor<T> input)
    {
        var median = ForecastHead<T>.Select(ForecastLevels(input), ForecastHead<T>.MedianIndex(Levels));
        return input.Rank == 1 ? Engine.Reshape(median, new[] { _forecastHorizon }) : median;
    }

    /// <summary>Every trained level on the series' own scale, [batch, horizon, levels].</summary>
    private Tensor<T> ForecastLevels(Tensor<T> input)
    {
        var normalized = NormalizeInstanceReversibly(ForecastHead<T>.Rows(input), out var mean, out var std);
        return DenormalizeInstance(PredictLevels(normalized), mean, std);
    }

    /// <summary>The network on normalized series [batch, context]: every trained level, [batch, horizon, levels].</summary>
    private Tensor<T> PredictLevels(Tensor<T> normalized)
    {
        var current = normalized;
        foreach (var layer in Layers)
            current = layer.Forward(current);
        return ForecastHead<T>.Read(current, normalized.Shape[0], _forecastHorizon, LevelCount, "YingLong");
    }

    /// <inheritdoc />
    protected override Tensor<T> ForecastOnnx(Tensor<T> input)
    {
        if (OnnxSession == null)
            throw new InvalidOperationException("ONNX session is not initialized.");

        // For rank-1 inputs, treat as [1, seqLen, 1] (single batch, single feature)
        int batchSize = input.Rank > 1 ? input.Shape[0] : 1;
        int seqLen = input.Rank > 1 ? input.Shape[1] : input.Length;
        int features = input.Rank > 2 ? input.Shape[2] : 1;

        var inputData = new float[batchSize * seqLen * features];
        NumOps.ToFloatSpan(input.AsSpan().Slice(0, Math.Min(input.Length, inputData.Length)), inputData.AsSpan(0, Math.Min(input.Length, inputData.Length)));

        var inputTensor = new OnnxTensors.DenseTensor<float>(
            inputData, new[] { batchSize, seqLen, features });

        string inputName = OnnxSession.InputMetadata.Keys.FirstOrDefault() ?? "input";
        var inputs = new List<NamedOnnxValue>
        {
            NamedOnnxValue.CreateFromTensor(inputName, inputTensor)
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
        total += (long)numPatches * _hiddenDimension * _forecastHorizon * LevelCount;

        return (int)Math.Min(total, int.MaxValue);
    }

    #endregion
}
