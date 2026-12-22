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
/// FlowState — IBM's SSM-based Time Series Foundation Model (9.1M parameters).
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// FlowState is IBM's State-Space Model based time series foundation model. Despite having
/// only 9.1M parameters (smallest in GIFT-Eval top 10), it outperforms models 20x its size
/// and generalizes to unseen timescales. It uses structured state spaces for linear-time
/// processing of long sequences.
/// </para>
/// <para><b>For Beginners:</b> FlowState is a compact forecasting model from IBM that punches
/// well above its weight. With only 9.1 million parameters (tiny by modern standards), it
/// outperforms models 20 times its size. It uses state-space models, which process data
/// like a conveyor belt rather than looking at everything at once, making it very efficient
/// with long sequences of data like years of daily stock prices.</para>
/// <para>
/// <b>Reference:</b> Graf et al., "FlowState: Sampling-Rate-Equivariant Time-Series Forecasting", 2025.
/// </para>
/// <para>
/// <b>Quantiles:</b> the model predicts the nine levels 0.1 to 0.9 for every future step and trains them together with the
/// quantile loss (Appendix D.1). <c>Forecast(input, levels)</c> returns [batch, horizon, levels] for any of those levels,
/// sorted so a higher level is never below a lower one, as in the official code; the point forecast is the median. Pass a
/// loss function to train the point forecast with it instead.
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Create a FlowState SSM-based foundation model (IBM, only 9.1M params)
/// // Uses structured state spaces for linear-time processing of long sequences
/// var architecture = new NeuralNetworkArchitecture&lt;double&gt;(
///     inputType: InputType.OneDimensional,
///     taskType: NeuralNetworkTaskType.Regression,
///     inputHeight: 512, inputWidth: 1, inputDepth: 1, outputSize: 24);
///
/// // Training mode with state-space model layers
/// var model = new FlowState&lt;double&gt;(architecture);
///
/// // ONNX inference mode with pre-trained model
/// var onnxModel = new FlowState&lt;double&gt;(architecture, "flowstate.onnx");
/// </code>
/// </example>
[ModelDomain(ModelDomain.Finance)]
[ModelDomain(ModelDomain.TimeSeries)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelCategory(ModelCategory.FoundationModel)]
[ModelTask(ModelTask.Forecasting)]
[ModelComplexity(ModelComplexity.High)]
[ResearchPaper("FlowState: Sampling-Rate-Equivariant Time-Series Forecasting", "https://arxiv.org/abs/2508.05287", Year = 2025, Authors = "Lars Graf, Thomas Ortner, Stanisław Woźniak, Angeliki Pantazi")]
    [ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[PaperOptimizer(OptimizerKind.AdamW, LearningRate = 1.5e-4, WeightDecay = 0.05, ReferenceBatchSize = 64,
                WarmupSteps = 38000, MaxGradientNorm = 5.0, MinLearningRate = 0,
                Schedule = LearningRateSchedulerType.CosineAnnealing, Phase = TrainingPhase.PreTraining,
                Source = "Graf et al. 2025, Table 7: AdamW at 1.5e-4 with weight decay 0.05, a batch size of 64, "
                        + "38,000 warmup steps of 800,000 under cosine annealing, gradients clipped at 5.0. The state "
                        + "space parameters use 5e-5 and no weight decay there. The model keeps its own optimizer and is "
                        + "verified against this record rather than built from it.")]
public partial class FlowState<T> : TimeSeriesFoundationModelBase<T>
{
    #region Fields

    private readonly bool _useNativeMode;
    private readonly List<ILayer<T>> _ssmLayers = [];
    private ILayer<T>? _inputProjection;
    private ILayer<T>? _outputProjection;

    private readonly IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> _optimizer;
    private readonly ILossFunction<T> _lossFunction;
    private readonly FlowStateOptions<T> _options;

    private int _contextLength;
    private int _forecastHorizon;
    private int _stateDimension;
    private int _hiddenDimension;
    private int _numLayers;
    private double _dropout;
    private int _ssmRank;
    private bool _useDiscretization;

    private double[] _levels = Array.Empty<double>();

    #endregion

    #region Properties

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
    /// <inheritdoc/>
    public override int MaxContextLength => _contextLength;
    /// <inheritdoc/>
    public override int MaxPredictionHorizon => _forecastHorizon;

    #endregion

    #region Constructors

    /// <summary>
    /// Creates a FlowState model using a pretrained ONNX model.
    /// </summary>
    public FlowState(
        NeuralNetworkArchitecture<T> architecture,
        string onnxModelPath,
        FlowStateOptions<T>? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null)
        : base(architecture, lossFunction ?? new PublishedForecastLoss<T>(), 1.0)
    {
        if (string.IsNullOrWhiteSpace(onnxModelPath))
            throw new ArgumentException("ONNX model path cannot be null or empty.", nameof(onnxModelPath));
        if (!File.Exists(onnxModelPath))
            throw new FileNotFoundException($"ONNX model not found: {onnxModelPath}");

        options ??= new FlowStateOptions<T>();
        _options = options;
        Options = _options;

        _useNativeMode = false;
        OnnxModelPath = onnxModelPath;
        OnnxSession = new InferenceSession(onnxModelPath);

        _optimizer = optimizer ?? PaperOptimizerFactory.VerifyHandBuilt(this,
            new AdamOptimizer<T, Tensor<T>, Tensor<T>>(this));
        _lossFunction = lossFunction ?? new PublishedForecastLoss<T>();

        CopyOptionsToFields(options);
    }

    /// <summary>
    /// Creates a FlowState model in native mode.
    /// </summary>
    public FlowState(
        NeuralNetworkArchitecture<T> architecture,
        FlowStateOptions<T>? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null)
        : base(architecture, lossFunction ?? new PublishedForecastLoss<T>(), 1.0)
    {
        options ??= new FlowStateOptions<T>();
        _options = options;
        Options = _options;

        _useNativeMode = true;
        OnnxSession = null;
        OnnxModelPath = null;

        _optimizer = optimizer ?? PaperOptimizerFactory.VerifyHandBuilt(this,
            new AdamOptimizer<T, Tensor<T>, Tensor<T>>(this));
        _lossFunction = lossFunction ?? new PublishedForecastLoss<T>();

        CopyOptionsToFields(options);
        InitializeLayers();
    }

    private void CopyOptionsToFields(FlowStateOptions<T> options)
    {
        _contextLength = options.ContextLength;
        _levels = ForecastHead<T>.TrainedLevels(options.QuantileLevels, nameof(options.QuantileLevels));
        _forecastHorizon = options.ForecastHorizon;
        _stateDimension = options.StateDimension;
        _hiddenDimension = options.HiddenDimension;
        _numLayers = options.NumLayers;
        _dropout = options.DropoutRate;
        _ssmRank = options.SSMRank;
        _useDiscretization = options.UseDiscretization;
    }

    #endregion

    #region Initialization

    /// <inheritdoc/>
    protected override void InitializeLayers()
    {
        if (Architecture.Layers is not null && Architecture.Layers.Count > 0)
        {
            Layers.AddRange(Architecture.Layers);
            ExtractLayerReferences();
        }
        else if (_useNativeMode)
        {
            Layers.AddRange(LayerHelper<T>.CreateDefaultFlowStateLayers(
                _contextLength, _forecastHorizon * _levels.Length,
                _stateDimension, _hiddenDimension, _numLayers, _dropout,
                _ssmRank, _useDiscretization));
            ExtractLayerReferences();
        }
    }

    private void ExtractLayerReferences()
    {
        int idx = 0;

        if (idx < Layers.Count)
            _inputProjection = Layers[idx++];

        _ssmLayers.Clear();
        int layersPerBlock = _dropout > 0 ? 5 : 4;
        int totalSSMLayers = _numLayers * layersPerBlock;

        for (int i = 0; i < totalSSMLayers && idx < Layers.Count; i++)
            _ssmLayers.Add(Layers[idx++]);

        if (idx < Layers.Count)
            _outputProjection = Layers[idx++];
    }

    #endregion

    #region Training

    /// <inheritdoc/>
    /// <remarks>
    /// The quantile loss of Appendix D.1: the pinball loss averaged over the future steps and the levels. Equation 55 prints
    /// its two cases the wrong way round (minimizing it would make the output for level q estimate the 1 - q quantile), so
    /// the standard pinball loss is used. The target is normalized with the statistics of the context, which is what the
    /// official normalization's "transform" mode is for.
    /// </remarks>
    protected override IReadOnlyList<AiDotNet.Training.TrainingObjective<T>>? DefineTrainingObjectives(Tensor<T> input, Tensor<T> target)
    {
        if (!_useNativeMode || LossFunction is not PublishedForecastLoss<T>) return null;

        EnsureLayerRandomSeedsWired();
        var normalized = NormalizeInstanceReversibly(ForecastHead<T>.Rows(input), out var mean, out var std);
        var actual = ForecastHead<T>.Targets(target, normalized.Shape[0], _forecastHorizon);
        var normalizedTarget = Engine.TensorDivide(
            Engine.TensorSubtract(actual, ForecastHead<T>.Column(mean)), ForecastHead<T>.Column(std));
        return new[]
        {
            new AiDotNet.Training.TrainingObjective<T>(
                new[] { normalized.Contiguous(), normalizedTarget.Contiguous() },
                data => QuantileLoss(PredictLevels(data[0]), data[1], _levels)),
        };
    }

    /// <summary>The mean pinball loss of predictions [batch, horizon, levels] against targets [batch, horizon].</summary>
    internal static Tensor<T> QuantileLoss(Tensor<T> predictions, Tensor<T> target, double[] levels)
    {
        var engine = AiDotNetEngine.Current;
        var loss = ForecastQuantiles<T>.PinballLoss(predictions, target, levels);
        return engine.TensorMultiplyScalar(engine.ReduceSum(loss, null, keepDims: false),
            MathHelper.GetNumericOperations<T>().FromDouble(1.0 / loss.Length));
    }

    /// <inheritdoc/>
    protected override void OnMutableConstructorConfigurationRestored()
    {
        base.OnMutableConstructorConfigurationRestored();
        if (_useNativeMode) ForecastHead<T>.RequireWidth(Layers, _forecastHorizon, _levels.Length, "FlowState");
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
                { "NetworkType", "FlowState" },
                { "ContextLength", _contextLength },
                { "ForecastHorizon", _forecastHorizon },
                { "StateDimension", _stateDimension },
                { "HiddenDimension", _hiddenDimension },
                { "NumLayers", _numLayers },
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
            if (!_useNativeMode) throw ForecastHead<T>.NoOnnxQuantiles("FlowState");
            return ForecastQuantiles<T>.SelectTrained(SortedLevels(historicalData), _levels, quantiles);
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
        var (mse, mae, count) = MeanSquaredAndAbsoluteError(predictions, actuals);

        return new Dictionary<string, T> { ["MSE"] = mse, ["MAE"] = mae, ["RMSE"] = NumOps.Sqrt(mse) };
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
            ["StateDimension"] = NumOps.FromDouble(_stateDimension),
            ["HiddenDimension"] = NumOps.FromDouble(_hiddenDimension),
            ["LastLoss"] = lastLoss
        };
    }

    #endregion

    #region Forward/Backward

    /// <summary>The point forecast, the median: [batch, horizon], or [horizon] for a rank-1 input.</summary>
    private Tensor<T> ForwardNative(Tensor<T> input) => Median(SortedLevels(input), input);

    /// <inheritdoc/>
    /// <remarks>The output trained as the median, before sorting: a sort passes no gradient.</remarks>
    protected override Tensor<T> ForwardNativeForTraining(Tensor<T> input) => Median(ForecastLevels(input), input);

    private Tensor<T> Median(Tensor<T> levels, Tensor<T> input)
    {
        var median = ForecastHead<T>.Select(levels, ForecastHead<T>.MedianIndex(_levels));
        return input.Rank == 1 ? Engine.Reshape(median, new[] { _forecastHorizon }) : median;
    }

    /// <summary>Every trained level in ascending order, as the official forward returns them.</summary>
    private Tensor<T> SortedLevels(Tensor<T> input)
    {
        using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        return Engine.TensorSort(ForecastLevels(input).Contiguous(), 2, false).Values;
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
        if (_inputProjection is not null)
            current = _inputProjection.Forward(current);
        foreach (var layer in _ssmLayers)
            current = layer.Forward(current);
        if (_outputProjection is not null)
            current = _outputProjection.Forward(current);
        return ForecastHead<T>.Read(current, normalized.Shape[0], _forecastHorizon, _levels.Length, "FlowState");
    }

    /// <inheritdoc/>
    /// <remarks>
    /// Mirrors <see cref="ForwardNative"/>'s preprocessing so the captured activations match
    /// the real forward pass: a bare rank-1 context is RevIN-normalized and given a leading
    /// batch axis before it reaches the input projection.
    /// </remarks>
    public override Dictionary<string, Tensor<T>> GetNamedLayerActivations(Tensor<T> input)
    {
        if (!_useNativeMode)
            return base.GetNamedLayerActivations(input);

        var activations = new Dictionary<string, Tensor<T>>();
        var current = ApplyInstanceNormalization(SqueezeUnivariateFeatureAxis(input));
        if (current.Rank == 1)
            current = current.Reshape(new[] { 1, current.Length });
        for (int i = 0; i < Layers.Count; i++)
        {
            current = Layers[i].Forward(current);
            activations[$"Layer_{i}_{Layers[i].GetType().Name}"] = current.Clone();
        }
        return activations;
    }

    /// <inheritdoc />
    protected override Tensor<T> ForecastOnnx(Tensor<T> input)
    {
        if (OnnxSession == null) throw new InvalidOperationException("ONNX session is not initialized.");
        int batchSize = input.Rank > 1 ? input.Shape[0] : 1;
        int seqLen = input.Rank > 1 ? input.Shape[1] : input.Length;
        int features = input.Rank > 2 ? input.Shape[2] : 1;
        var inputData = new float[batchSize * seqLen * features];
        NumOps.ToFloatSpan(input.AsSpan().Slice(0, Math.Min(input.Length, inputData.Length)), inputData.AsSpan(0, Math.Min(input.Length, inputData.Length)));
        var inputTensor = new OnnxTensors.DenseTensor<float>(inputData, new[] { batchSize, seqLen, features });
        var inputs = new List<NamedOnnxValue> { NamedOnnxValue.CreateFromTensor("input", inputTensor) };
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
        // Input projection
        long total = (long)_contextLength * _hiddenDimension + _hiddenDimension;

        // SSM layers: each has A, B, C, D matrices + norm
        long perLayer = (long)_stateDimension * _stateDimension; // A
        perLayer += (long)_stateDimension * _hiddenDimension; // B
        perLayer += (long)_hiddenDimension * _stateDimension; // C
        perLayer += _hiddenDimension; // D
        perLayer += 2L * _hiddenDimension; // norm
        total += perLayer * _numLayers;

        // Output projection
        total += (long)_hiddenDimension * _forecastHorizon + _forecastHorizon;

        return (int)Math.Min(total, int.MaxValue);
    }

    #endregion
}
