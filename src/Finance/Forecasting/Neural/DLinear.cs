using System.IO;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Finance.Base;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.LearningRateSchedulers;
using AiDotNet.LossFunctions;
using AiDotNet.Models;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.Optimizers;
using Microsoft.ML.OnnxRuntime;

namespace AiDotNet.Finance.Forecasting.Neural;

/// <summary>
/// DLinear: splits each window into its moving average and the rest, and maps both linearly to the forecast (Zeng et al.,
/// AAAI 2023).
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (typically float or double).</typeparam>
/// <remarks>
/// <para>
/// One map covers all steps of the forecast at once. Every series is forecast from its own history only; the series share their
/// weights unless <see cref="DLinearOptions{T}.Individual"/> is set. Standardize the data with training statistics first, as the
/// authors do.
/// </para>
/// <para>
/// <b>For Beginners:</b> DLinear draws a smooth line through the history (the trend), looks at what is left over (such as
/// a daily cycle), and learns one weighted sum for each. It has no hidden layers, trains in seconds, and is a baseline that
/// larger models often fail to beat.
/// </para>
/// <para>
/// <b>Reference:</b> Zeng et al., "Are Transformers Effective for Time Series Forecasting?", AAAI 2023,
/// https://arxiv.org/abs/2205.13504; checked against the authors' code, cure-lab/LTSF-Linear.
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Seven series, 336 steps of history, 96 steps ahead: [batch, 336, 7] in, [batch, 96, 7] out.
/// var architecture = new NeuralNetworkArchitecture&lt;double&gt;(
///     inputType: InputType.OneDimensional, taskType: NeuralNetworkTaskType.Regression, inputSize: 7, outputSize: 7);
/// var model = new DLinear&lt;double&gt;(architecture, new DLinearOptions&lt;double&gt; { LookbackWindow = 336 });
///
/// // One series in a table.
/// var result = await new AiModelBuilder&lt;double, Matrix&lt;double&gt;, Vector&lt;double&gt;&gt;()
///     .ConfigureModel(new DLinear&lt;double&gt;().AsTimeSeriesModel())
///     .BuildAsync(times, values);
/// </code>
/// </example>
[ModelDomain(ModelDomain.Finance)]
[ModelDomain(ModelDomain.TimeSeries)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelTask(ModelTask.Forecasting)]
[ModelComplexity(ModelComplexity.Low)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("Are Transformers Effective for Time Series Forecasting?", "https://arxiv.org/abs/2205.13504", Year = 2023, Authors = "Ailing Zeng, Muxi Chen, Lei Zhang, Qiang Xu")]
[PaperOptimizer(OptimizerKind.Adam, LearningRate = 1e-4, ReferenceBatchSize = 32,
                Schedule = LearningRateSchedulerType.Exponential, DecayRate = 0.5,
                ScheduleStepMode = SchedulerStepMode.StepPerEpoch,
                Provenance = RecipeProvenance.ReleasedCode,
                Source = "cure-lab/LTSF-Linear run_longExp.py: Adam, --learning_rate 0.0001, --batch_size 32, --train_epochs 10, --lradj type1, which halves the rate after every epoch.")]
public partial class DLinear<T> : ForecastingModelBase<T>
{
    private readonly bool _useNativeMode;
    private readonly IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> _optimizer;
    private readonly DLinearOptions<T> _options;
    private readonly int _sequenceLength;
    private readonly int _predictionHorizon;
    private readonly int _numFeatures;

    // True when the layers are the architecture's own.
    private bool _customLayers;

    // [LookbackWindow, LookbackWindow]; a window times it is the window's moving average.
    [Scratch]
    private readonly Tensor<T> _averaging;

    /// <inheritdoc/>
    public override int SequenceLength => _sequenceLength;

    /// <inheritdoc/>
    public override int PredictionHorizon => _predictionHorizon;

    /// <inheritdoc/>
    public override int NumFeatures => _numFeatures;

    /// <inheritdoc/>
    public override int PatchSize => 1;

    /// <inheritdoc/>
    public override int Stride => 1;

    /// <summary>Always true: a series is forecast from its own history only.</summary>
    public override bool IsChannelIndependent => true;

    /// <inheritdoc/>
    public override bool UseNativeMode => _useNativeMode;

    /// <inheritdoc/>
    public override bool SupportsTraining => _useNativeMode;

    private protected override bool ForwardIsLayerChain => false;

    /// <summary>Creates the model for one series, with the authors' defaults.</summary>
    public DLinear()
        : this(new NeuralNetworkArchitecture<T>(
            inputType: InputType.OneDimensional, taskType: NeuralNetworkTaskType.Regression, inputSize: 1, outputSize: 1))
    {
    }

    /// <summary>Creates a model that can be trained.</summary>
    /// <param name="architecture">The architecture; its input size is the number of series.</param>
    /// <param name="options">The options; the authors' defaults when null.</param>
    /// <param name="optimizer">The optimizer; Adam as in the authors' code when null.</param>
    /// <param name="lossFunction">The training loss; the one of the options when null.</param>
    /// <exception cref="ArgumentException">An option has a value the model cannot use.</exception>
    public DLinear(
        NeuralNetworkArchitecture<T> architecture,
        DLinearOptions<T>? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null)
        : base(architecture, lossFunction ?? options?.LossFunction ?? new MeanSquaredErrorLoss<T>(), options?.GradientClipNorm ?? 0.0)
    {
        _options = Checked(options);
        Options = _options;
        _useNativeMode = true;
        _sequenceLength = _options.LookbackWindow;
        _predictionHorizon = _options.ForecastHorizon;
        _numFeatures = ArchitectureAgreement.SequenceFeatureCount(architecture);
        _averaging = LinearForecasting.AveragingMatrix<T>(_sequenceLength, _options.MovingAverageKernel);
        _optimizer = optimizer ?? CreateForecastOptimizer(
            _options.LearningRate, _options.GradientClipNorm, _options.Epochs, _options.BatchSize);
        InitializeLayers();
    }

    /// <summary>Creates a model that forecasts with an ONNX file and cannot be trained.</summary>
    /// <param name="architecture">The architecture; its input size is the number of series.</param>
    /// <param name="onnxModelPath">The ONNX model file.</param>
    /// <param name="options">The options the file was made with.</param>
    /// <param name="optimizer">Not used by an ONNX model.</param>
    /// <param name="lossFunction">The loss that evaluation reports.</param>
    /// <exception cref="FileNotFoundException">There is no such file.</exception>
    public DLinear(
        NeuralNetworkArchitecture<T> architecture,
        string onnxModelPath,
        DLinearOptions<T>? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null)
        : base(architecture, lossFunction ?? options?.LossFunction ?? new MeanSquaredErrorLoss<T>(), options?.GradientClipNorm ?? 0.0)
    {
        if (string.IsNullOrWhiteSpace(onnxModelPath))
            throw new ArgumentException("ONNX model path cannot be null or empty.", nameof(onnxModelPath));
        if (!File.Exists(onnxModelPath))
            throw new FileNotFoundException($"ONNX model not found: {onnxModelPath}", onnxModelPath);
        _options = Checked(options);
        Options = _options;
        _useNativeMode = false;
        _sequenceLength = _options.LookbackWindow;
        _predictionHorizon = _options.ForecastHorizon;
        _numFeatures = ArchitectureAgreement.SequenceFeatureCount(architecture);
        _averaging = LinearForecasting.AveragingMatrix<T>(_sequenceLength, _options.MovingAverageKernel);
        _optimizer = optimizer ?? CreateForecastOptimizer(
            _options.LearningRate, _options.GradientClipNorm, _options.Epochs, _options.BatchSize);
        OnnxModelPath = onnxModelPath;
        OnnxSession = new InferenceSession(onnxModelPath);
    }

    private static DLinearOptions<T> Checked(DLinearOptions<T>? options)
    {
        options ??= new DLinearOptions<T>();
        var errors = options.Validate();
        if (errors.Count > 0) throw new ArgumentException(string.Join(" ", errors), nameof(options));
        return options;
    }

    // The architecture states the series, not the length of a window.
    /// <inheritdoc/>
    protected override int[]? TryGetArchitectureInputShape() => null;

    /// <summary>Builds the linear maps of the two parts of a window.</summary>
    /// <remarks>
    /// Layers from the architecture replace the maps. They run one after another on <c>[batch, series, 2 * LookbackWindow]</c>,
    /// the remainder followed by the trend, and must return <c>[batch, series, ForecastHorizon]</c>.
    /// </remarks>
    protected override void InitializeLayers()
    {
        if (!_useNativeMode) return;
        if (Architecture.Layers is { Count: > 0 } own)
        {
            _customLayers = true;
            Layers.AddRange(own);
            ValidateCustomLayersWithOwnershipRollback(Layers);
            return;
        }

        var random = RandomHelper.CreateSeededRandom(InitializationSeed);
        for (int i = 0; i < OfficialNames.Length; i++)
        {
            var map = new SeriesLinearLayer<T>(_numFeatures, SequenceLength, PredictionHorizon, _options.Individual);
            map.Initialize(random, _options.InitialWeights);
            Layers.Add(map);
        }
    }

    // The names of the maps in the authors' code, in the order of Layers.
    private static readonly string[] OfficialNames = { "Linear_Seasonal", "Linear_Trend" };

    /// <summary>The weights by the names of the authors' code, for loading and comparing them.</summary>
    internal IEnumerable<(string Name, Tensor<T> Tensor, int Series)> NamedTensors()
        => Layers.OfType<SeriesLinearLayer<T>>().SelectMany((map, i) => map.NamedTensors(OfficialNames[i]));

    private Tensor<T> Forward(Tensor<T> input)
        => LinearForecasting.EachSeries(Engine, "DLinear", input, SequenceLength, PredictionHorizon, _numFeatures, ForecastSeries);

    // [batch, series, LookbackWindow] to [batch, series, ForecastHorizon].
    private Tensor<T> ForecastSeries(Tensor<T> series)
    {
        int rows = series.Shape[0] * series.Shape[1];
        // models/DLinear.py: x = seasonal + trend, each with its own nn.Linear over time.
        var trend = Engine.Reshape(
            Engine.TensorMatMul(Engine.Reshape(series, new[] { rows, SequenceLength }), _averaging), series.Shape.ToArray());
        var seasonal = Engine.TensorSubtract(series, trend);
        return _customLayers
            ? RunLayers(Engine.TensorConcatenate(new[] { seasonal, trend }, 2))
            : Engine.TensorAdd(Layers[0].Forward(seasonal), Layers[1].Forward(trend));
    }

    private Tensor<T> RunLayers(Tensor<T> values)
    {
        foreach (var layer in Layers) values = layer.Forward(values);
        return values;
    }

    /// <inheritdoc/>
    protected override Tensor<T> PredictCore(Tensor<T> input) => Forecast(input);

    /// <inheritdoc/>
    protected override Tensor<T> ForwardNativeForTraining(Tensor<T> input) => Forward(input);

    /// <inheritdoc/>
    protected override Tensor<T> ForecastNative(Tensor<T> input, double[]? quantiles) => Forward(input);

    /// <inheritdoc/>
    protected override Tensor<T> ForecastCore(Tensor<T> input, double[]? quantiles)
    {
        RejectQuantiles(quantiles);
        if (input is null) throw new ArgumentNullException(nameof(input));
        return _useNativeMode ? ForecastNative(input, quantiles) : ForecastOnnx(input);
    }

    /// <summary>Returns the input: the model does not standardize its windows.</summary>
    /// <param name="input">The windows.</param>
    public override Tensor<T> ApplyInstanceNormalization(Tensor<T> input) => input;

    /// <inheritdoc/>
    public override ModelMetadata<T> GetModelMetadata() => new()
    {
        AdditionalInfo = new Dictionary<string, object>
        {
            { "NetworkType", "DLinear" },
            { "SequenceLength", SequenceLength },
            { "PredictionHorizon", PredictionHorizon },
            { "NumFeatures", _numFeatures },
            { "MovingAverageKernel", _options.MovingAverageKernel },
            { "Individual", _options.Individual },
            { "UseNativeMode", _useNativeMode },
            { "ParameterCount", GetParameterCount() },
        },
        ModelDataProvider = () => _useNativeMode ? this.Serialize() : Array.Empty<byte>(),
    };
}
