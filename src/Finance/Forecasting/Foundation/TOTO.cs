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
/// <b>Reference:</b> Cohen et al., "This Time is Different: An Observability Perspective on Time Series Foundation Models"
/// (Toto 1.0), 2025. https://arxiv.org/abs/2505.14766
/// </para>
/// <para>
/// <b>Quantiles:</b> for every step of the next patch the model predicts a mixture of Student-t distributions. It trains on
/// that mixture at every patch of the window, with the paper's sum of the negative log-likelihood and a robust loss of the
/// mixture mean. A forecast draws sample paths: it samples a patch, appends it to the series, predicts the next patch, and
/// repeats. <c>Forecast(input, levels)</c> returns the quantiles of the paths for any level between 0 and 1, as [batch,
/// horizon, levels], or [batch, horizon, features, levels] with more than one feature. The point forecast is their median.
/// The draws follow the options' <c>Seed</c>, so repeated calls agree. <c>AutoregressiveForecast</c> continues the same paths
/// for as many steps as asked, so a long forecast does not restart from a median. Pass a loss
/// function to train the mixture mean of the horizon with it instead.
/// </para>
/// <para>
/// <b>Custom layers:</b> layers given in the architecture receive patches [batch x features, patches, patchLength] and must
/// return [batch x features, patches x patchLength, 4 x components]: raw degrees of freedom, locations, raw scales and weight
/// logits of the patch after each input patch.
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
[ResearchPaper("This Time is Different: An Observability Perspective on Time Series Foundation Models", "https://arxiv.org/abs/2505.14766", Year = 2025, Authors = "Ben Cohen, Emaad Khwaja, Youssef Doubli, Salahidine Lemaachi, Chris Lettieri, Charles Masson, Hugo Miccinilli, Elise Ramé, Qiqi Ren, Afshin Rostamizadeh, Jean Ogier du Terrail, Anna-Monica Toon, Kan Wang, Stephan Xie, Zongzhe Xu, Viktoriya Zhukova, David Asker, Ameet Talwalkar, Othmane Abou-Amal")]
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

    private int _numFeatures;
    private int _mixtureComponents;
    private int _spacewiseCadence;
    private int _numSamples;
    private int _contextStride;
    private double _nllLossWeight;
    private double _robustLossDelta;

    // The official CausalPatchStdMeanScaler: a variance floor of 0.1, and scales within 10^10 of the whole window's scale.
    private const double MinimumVariance = 0.1;
    private const double GlobalScaleRange = 1e10;

    // The published optimizer settings that are not options: the last learning rate and AdamW's epsilon.
    private const double FinalLearningRate = 1e-5;
    private const double OptimizerEpsilon = 1e-7;

    private static readonly double LargestValue =
        MathHelper.GetNumericOperations<T>().ToDouble(MathHelper.GetNumericOperations<T>().MaxValue);

    private int ValuesPerStep => 4 * _mixtureComponents;
    private int PatchesPerForecast => (_forecastHorizon + _patchLength - 1) / _patchLength;

    #endregion

    #region Properties

    /// <inheritdoc/>
    public override int SequenceLength => _contextLength;
    /// <inheritdoc/>
    public override int PredictionHorizon => _forecastHorizon;
    /// <inheritdoc/>
    public override int NumFeatures => _numFeatures;
    /// <inheritdoc/>
    public override int PatchSize => _patchLength;
    /// <inheritdoc/>
    public override int Stride => _patchLength;
    /// <inheritdoc/>
    public override bool IsChannelIndependent => _numFeatures == 1 || _spacewiseCadence < 1 || _spacewiseCadence > _numLayers;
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
        : base(architecture, lossFunction ?? new PublishedForecastLoss<T>(), 1.0)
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
        _lossFunction = lossFunction ?? new PublishedForecastLoss<T>();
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
        : base(architecture, lossFunction ?? new PublishedForecastLoss<T>(), 1.0)
    {
        options ??= new TOTOOptions<T>();
        _options = options;
        Options = _options;

        _useNativeMode = true;
        OnnxSession = null;
        OnnxModelPath = null;

        CopyOptionsToFields(options);
        _optimizer = optimizer ?? CreatePaperOptimizer(options);
        _lossFunction = lossFunction ?? new PublishedForecastLoss<T>();
        SetBaseTrainOptimizer(_optimizer);
        // The architecture's input size may state the values of the window, its time steps or its features. A size that is
        // none of these is left for the agreement check of the first call to refuse.
        int stated = architecture.InputSize;
        if (stated > 0 && stated != _contextLength && stated != _numFeatures && stated % _numFeatures == 0)
            _contextLength = stated / _numFeatures;
        if (_contextStride > 0 && _contextStride >= _contextLength)
            throw new ArgumentException(
                $"The context stride of {_contextStride} steps must be smaller than the {_contextLength} steps the architecture gives the model.",
                nameof(options));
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
        Guard.Positive(options.IntermediateSize, nameof(options.IntermediateSize));
        Guard.Positive(options.NumFeatures, nameof(options.NumFeatures));
        Guard.Positive(options.NumMixtureComponents, nameof(options.NumMixtureComponents));
        Guard.Positive(options.NumSamples, nameof(options.NumSamples));
        if (options.SpacewiseLayerCadence != -1 && options.SpacewiseLayerCadence < 1)
            throw new ArgumentOutOfRangeException(nameof(options.SpacewiseLayerCadence), options.SpacewiseLayerCadence,
                "The cadence must be positive, or -1 for no attention across the series.");
        if (!(options.NllLossWeight >= 0.0 && options.NllLossWeight <= 1.0))
            throw new ArgumentOutOfRangeException(nameof(options.NllLossWeight), options.NllLossWeight, "The weight must be in [0, 1].");
        if (!(options.RobustLossDelta > 0.0) || double.IsInfinity(options.RobustLossDelta))
            throw new ArgumentOutOfRangeException(nameof(options.RobustLossDelta), options.RobustLossDelta, "Delta must be finite and positive.");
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
        Guard.NonNegative(options.StableSteps, nameof(options.StableSteps));
        if (options.TotalTrainingSteps < (long)options.WarmupSteps + options.StableSteps)
            throw new ArgumentException(
                $"The {options.TotalTrainingSteps} total training steps must cover the {options.WarmupSteps} warmup steps and the {options.StableSteps} stable steps.",
                nameof(options));

        options.Validate();

        _contextLength = options.ContextLength;
        _forecastHorizon = options.ForecastHorizon;
        _patchLength = options.PatchLength;
        _hiddenDimension = options.HiddenDimension;
        _numLayers = options.NumLayers;
        _numHeads = options.NumHeads;
        _intermediateSize = options.IntermediateSize;
        _dropout = options.DropoutRate;
        _modelSize = options.ModelSize;
        _numFeatures = options.NumFeatures;
        _mixtureComponents = options.NumMixtureComponents;
        _spacewiseCadence = options.SpacewiseLayerCadence;
        _numSamples = options.NumSamples;
        _contextStride = options.ContextStride;
        _nllLossWeight = options.NllLossWeight;
        _robustLossDelta = options.RobustLossDelta;
    }

    private IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> CreatePaperOptimizer(TOTOOptions<T> options)
    {
        // Table 6: warmup, a stable phase, then a decay by one minus the square root of the progress.
        var schedule = new WarmupStableDecayScheduler(
            options.LearningRate,
            options.WarmupSteps,
            options.WarmupSteps + options.StableSteps,
            options.TotalTrainingSteps - options.WarmupSteps - options.StableSteps,
            WarmupStableDecayScheduler.DecayShape.OneMinusSqrt,
            Math.Min(FinalLearningRate, options.LearningRate));
        // The official schedule gives the first update the rate of step 1; step 0 of the warmup has a rate of zero.
        schedule.Step();
        return new AdamWOptimizer<T, Tensor<T>, Tensor<T>>(
            this,
            new AdamWOptimizerOptions<T, Tensor<T>, Tensor<T>>
            {
                InitialLearningRate = options.LearningRate,
                Beta1 = options.Beta1,
                Beta2 = options.Beta2,
                WeightDecay = options.WeightDecay,
                Epsilon = OptimizerEpsilon,
                UseAdaptiveLearningRate = false,
                UseAdaptiveBetas = false,
                UseAMSGrad = false,
                EnableGradientClipping = false,
                LearningRateScheduler = schedule,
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
            Layers.AddRange(LayerHelper<T>.CreateTotoLayers(
                _patchLength, _hiddenDimension, _numLayers, _numHeads, _intermediateSize, _dropout,
                _numFeatures, _spacewiseCadence, _mixtureComponents));
        }
    }

    #endregion

    #region Training

    /// <inheritdoc/>
    /// <remarks>
    /// The published loss (paper Section 4) on every patch of the window and the horizon, each predicted from the patches
    /// before it. A loss function from the caller is applied to the mixture mean of the horizon instead.
    /// </remarks>
    protected override IReadOnlyList<AiDotNet.Training.TrainingObjective<T>>? DefineTrainingObjectives(Tensor<T> input, Tensor<T> target)
    {
        if (!_useNativeMode) return null;

        EnsureLayerRandomSeedsWired();
        var history = ReadSeries(input, _contextLength);
        int rows = history.Rows, horizon = _forecastHorizon;
        if (target.Length != rows * horizon)
            throw new ArgumentException(
                $"The target [{string.Join(", ", target.Shape.ToArray())}] must hold {horizon} future steps of {_numFeatures} features for each of the {rows / _numFeatures} samples.",
                nameof(target));

        // [padding, history, horizon, zeros up to a whole patch]; every patch but the last is an input.
        var future = ReadSeries(Engine.Reshape(target.Contiguous(), new[] { rows / _numFeatures, horizon, _numFeatures }), horizon, pad: false);
        int steps = history.Steps + PatchesPerForecast * _patchLength;
        int inputSteps = steps - _patchLength;
        var values = new double[rows * steps];
        for (int row = 0; row < rows; row++)
        {
            Array.Copy(history.Values, row * history.Steps, values, row * steps, history.Steps);
            Array.Copy(future.Values, row * horizon, values, row * steps + history.Steps, horizon);
        }

        var (location, scale) = PatchStatistics(values, rows, steps, inputSteps, _patchLength, history.Padding, inputSteps);
        var windows = ScaledPatches(values, rows, steps, 0, inputSteps, location, scale);

        if (LossFunction is not PublishedForecastLoss<T>)
        {
            int first = history.Steps - _patchLength;
            var locations = new double[rows * horizon];
            var scales = new double[rows * horizon];
            for (int i = 0; i < locations.Length; i++)
            {
                int patch = i / horizon * (inputSteps / _patchLength) + (first + i % horizon) / _patchLength;
                locations[i] = location[patch];
                scales[i] = scale[patch];
            }

            var shape = _numFeatures == 1
                ? new[] { rows, horizon }
                : new[] { rows / _numFeatures, horizon, _numFeatures };
            return new[]
            {
                new AiDotNet.Training.TrainingObjective<T>(
                    new[]
                    {
                        windows, ToTensor(locations, rows, horizon), ToTensor(scales, rows, horizon),
                        Engine.Reshape(target.Contiguous(), shape).Contiguous(),
                    },
                    data => LossFunction.ComputeTapeLoss(
                        ByTime(Engine.TensorAdd(Engine.TensorMultiply(
                            Engine.Reshape(Engine.TensorNarrow(MixtureMean(PredictMixture(data[0])), 1, first, horizon), new[] { rows, horizon }),
                            data[2]), data[1])),
                        data[3])),
            };
        }

        // Targets on the scale of the patch that predicts them. Padding does not count.
        var targets = new double[rows * inputSteps];
        var weights = new double[rows * inputSteps];
        int count = rows * (inputSteps - Math.Max(0, history.Padding - _patchLength) - (PatchesPerForecast * _patchLength - horizon));
        for (int i = 0; i < targets.Length; i++)
        {
            int row = i / inputSteps, t = i % inputSteps + _patchLength;
            if (t < history.Padding || t >= history.Steps + horizon) continue;
            int patch = row * (inputSteps / _patchLength) + i % inputSteps / _patchLength;
            targets[i] = (values[row * steps + t] - location[patch]) / scale[patch];
            weights[i] = 1.0 / count;
        }

        return new[]
        {
            new AiDotNet.Training.TrainingObjective<T>(
                new[] { windows, ToTensor(targets, rows, inputSteps), ToTensor(weights, rows, inputSteps) },
                data => CombinedLoss(PredictMixture(data[0]), data[1], data[2], _nllLossWeight, _robustLossDelta)),
        };
    }

    /// <summary>
    /// The official <c>CombinedLoss</c>: lambda times the negative log-likelihood plus (1 - lambda) times
    /// log(1 + ((mixture mean - target) / delta)^2 / 2), summed with the given weights.
    /// </summary>
    /// <param name="mixture">The network's output [rows, steps, 4 K]: K raw degrees of freedom, then K locations, K raw
    /// scales and K weight logits.</param>
    /// <param name="target">Scaled targets [rows, steps].</param>
    /// <param name="weights">The weight of each target, [rows, steps].</param>
    /// <param name="nllWeight">Lambda.</param>
    /// <param name="delta">Delta.</param>
    internal static Tensor<T> CombinedLoss(Tensor<T> mixture, Tensor<T> target, Tensor<T> weights, double nllWeight, double delta)
    {
        var engine = AiDotNetEngine.Current;
        var numOps = MathHelper.GetNumericOperations<T>();
        int rows = target.Shape[0], steps = target.Shape[1], components = mixture.Shape[2] / 4;

        var value = engine.TensorBroadcastTo(
            engine.Reshape(target, new[] { rows, steps, 1 }), new[] { rows, steps, components }).Contiguous();
        var logDensity = ForecastQuantiles<T>.MixtureLogDensity(Part(mixture, 3), ForecastQuantiles<T>.StudentTLogDensity(
            value, ForecastQuantiles<T>.DegreesOfFreedom(Part(mixture, 0)), Part(mixture, 1),
            ForecastQuantiles<T>.PositiveScale(Part(mixture, 2))));
        var error = engine.TensorSubtract(MixtureMean(mixture), target);
        var robust = engine.TensorLog(engine.TensorAddScalar(
            engine.TensorMultiplyScalar(engine.TensorSquare(error), numOps.FromDouble(0.5 / (delta * delta))), numOps.One));
        var loss = engine.TensorAdd(
            engine.TensorMultiplyScalar(logDensity, numOps.FromDouble(-nllWeight)),
            engine.TensorMultiplyScalar(robust, numOps.FromDouble(1.0 - nllWeight)));
        return engine.ReduceSum(engine.TensorMultiply(loss, weights), null, keepDims: false);
    }

    /// <summary>One of the four groups of K values, [rows, steps, K], recorded for training.</summary>
    private static Tensor<T> Part(Tensor<T> mixture, int index)
    {
        var engine = AiDotNetEngine.Current;
        int components = mixture.Shape[2] / 4;
        // Reshape copies the slice out and records it; Tensor.Contiguous would cut it off the gradient tape.
        return engine.Reshape(
            engine.TensorNarrow(mixture, 2, index * components, components),
            new[] { mixture.Shape[0], mixture.Shape[1], components });
    }

    /// <summary>The mean of each mixture, [rows, steps]: every component has more than two degrees of freedom, so its mean is
    /// its location.</summary>
    private static Tensor<T> MixtureMean(Tensor<T> mixture)
    {
        var engine = AiDotNetEngine.Current;
        return engine.ReduceSum(
            engine.TensorMultiply(engine.Softmax(Part(mixture, 3), 2), Part(mixture, 1)), new[] { 2 }, keepDims: false);
    }

    /// <inheritdoc/>
    protected override void OnMutableConstructorConfigurationRestored()
    {
        base.OnMutableConstructorConfigurationRestored();
        if (!_useNativeMode || Architecture.Layers is { Count: > 0 } || Layers.Count == 0
            || Layers[Layers.Count - 1] is TotoMixtureLayer<T>) return;
        throw new InvalidOperationException(
            "This TOTO model was saved before TOTO followed the Toto 1.0 paper (arXiv 2505.14766). Its layers cannot give the "
            + "published mixture forecast, so it cannot be loaded; create a new TOTO model and train it again.");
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
                { "NetworkType", "TOTO" },
                { "ContextLength", _contextLength },
                { "ForecastHorizon", _forecastHorizon },
                { "PatchLength", _patchLength },
                { "HiddenDimension", _hiddenDimension },
                { "NumLayers", _numLayers },
                { "NumHeads", _numHeads },
                { "NumFeatures", _numFeatures },
                { "NumMixtureComponents", _mixtureComponents },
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
            if (!_useNativeMode) throw ForecastHead<T>.NoOnnxQuantiles("TOTO");
            return ForecastQuantiles<T>.OfSamples(SamplePaths(historicalData, _forecastHorizon), quantiles);
        }

        return _useNativeMode ? ForwardNative(historicalData) : ForecastOnnx(historicalData);
    }

    /// <inheritdoc/>
    /// <remarks>
    /// The median of sample paths that run over all <paramref name="steps"/>, as one forecast with that horizon gives, in the
    /// shape [batch, steps, features]. An ONNX model has only its point forecast to continue from.
    /// </remarks>
    public override Tensor<T> AutoregressiveForecast(Tensor<T> input, int steps)
    {
        if (steps <= 0)
            throw new ArgumentOutOfRangeException(nameof(steps), steps, "Steps must be positive.");
        if (input is null) throw new ArgumentNullException(nameof(input));
        if (_useNativeMode)
        {
            RequireArchitectureAgreesWithInput();
            var median = InInferenceMode(() => ForecastQuantiles<T>.OfSamples(SamplePaths(input, steps), new[] { 0.5 }));
            return Engine.Reshape(
                median.Contiguous(), new[] { median.Length / (steps * _numFeatures), steps, _numFeatures });
        }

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
    /// <remarks>
    /// The official <c>CausalPatchStdMeanScaler</c>: each patch of each series is normalized with the mean and the standard
    /// deviation of the series up to the end of that patch, so no value depends on later patches or on other series.
    /// </remarks>
    public override Tensor<T> ApplyInstanceNormalization(Tensor<T> input)
    {
        var series = ReadSeries(input, int.MaxValue);
        var (location, scale) = PatchStatistics(
            series.Values, series.Rows, series.Steps, series.Steps, _patchLength, series.Padding, series.Steps);
        int steps = series.Steps - series.Padding, patches = series.Steps / _patchLength;
        var normalized = new double[series.Rows * steps];
        for (int i = 0; i < normalized.Length; i++)
        {
            int row = i / steps, t = series.Padding + i % steps;
            int patch = row * patches + t / _patchLength;
            // Time comes before the features within a sample.
            normalized[(row / _numFeatures * steps + i % steps) * _numFeatures + row % _numFeatures] =
                (series.Values[row * series.Steps + t] - location[patch]) / scale[patch];
        }

        return new Tensor<double>(normalized, input.Shape.ToArray()).Cast<T>();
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

    /// <summary>
    /// The point forecast, the median of the sample paths: [batch, horizon], or [batch, horizon, features]. A single series
    /// or sample without a batch axis gives a forecast without one.
    /// </summary>
    private Tensor<T> ForwardNative(Tensor<T> input)
    {
        var median = ForecastQuantiles<T>.OfSamples(SamplePaths(input, _forecastHorizon), new[] { 0.5 });
        int batch = median.Length / (_forecastHorizon * _numFeatures);
        var shape = _numFeatures == 1
            ? input.Rank == 1 ? new[] { _forecastHorizon } : new[] { batch, _forecastHorizon }
            : input.Rank < 3 ? new[] { _forecastHorizon, _numFeatures } : new[] { batch, _forecastHorizon, _numFeatures };
        return Engine.Reshape(median.Contiguous(), shape);
    }

    /// <inheritdoc/>
    /// <remarks>
    /// The mixture mean, extended patch by patch with itself (the official <c>generate_mean</c>). Gradients reach the weights
    /// through each patch's own prediction, not through the earlier predicted patches it is conditioned on. Training uses
    /// <see cref="DefineTrainingObjectives"/> instead.
    /// </remarks>
    protected override Tensor<T> ForwardNativeForTraining(Tensor<T> input)
    {
        var series = ReadSeries(input, _contextLength);
        int rows = series.Rows, steps = series.Steps;
        var values = series.Values;
        var patches = new Tensor<T>[PatchesPerForecast];
        for (int p = 0; p < patches.Length; p++)
        {
            var (location, scale) = PatchStatistics(values, rows, steps, steps, _patchLength, series.Padding, series.Steps);
            var mean = MixtureMean(PredictMixture(ScaledPatches(values, rows, steps, 0, steps, location, scale)));
            var last = Engine.Reshape(Engine.TensorNarrow(mean, 1, steps - _patchLength, _patchLength), new[] { rows, _patchLength });
            patches[p] = Engine.TensorAdd(
                Engine.TensorMultiply(last, LastPatch(scale, rows)), LastPatch(location, rows));
            if (p == patches.Length - 1) break;
            values = Extend(values, rows, steps, patches[p].ToArray().Select(NumOps.ToDouble).Select(ReplaceExtreme).ToArray());
            steps += _patchLength;
        }

        var forecast = patches.Length == 1 ? patches[0] : Engine.TensorConcatenate(patches, 1);
        forecast = ByTime(Engine.Reshape(Engine.TensorNarrow(forecast, 1, 0, _forecastHorizon), new[] { rows, _forecastHorizon }));
        return input.Rank == 1 && _numFeatures == 1 ? Engine.Reshape(forecast, new[] { _forecastHorizon }) : forecast;
    }

    /// <summary>Forecasts [batch x features, horizon] with the features last, or unchanged for one feature.</summary>
    private Tensor<T> ByTime(Tensor<T> rows)
    {
        if (_numFeatures == 1) return rows;
        int batch = rows.Shape[0] / _numFeatures;
        var bySeries = Engine.Reshape(rows, new[] { batch, _numFeatures, _forecastHorizon });
        return Engine.Reshape(
            Engine.TensorPermute(bySeries, new[] { 0, 2, 1 }), new[] { batch, _forecastHorizon, _numFeatures });
    }

    /// <summary>The statistics of each row's last patch as the column [rows, 1].</summary>
    private static Tensor<T> LastPatch(double[] statistics, int rows)
    {
        int patches = statistics.Length / rows;
        return ToTensor(Enumerable.Range(1, rows).Select(row => statistics[row * patches - 1]).ToArray(), rows, 1);
    }

    /// <summary>The network on scaled patches [rows, patches, patchLength]: a mixture for every step of the patch after each
    /// one, [rows, patches x patchLength, 4 K].</summary>
    private Tensor<T> PredictMixture(Tensor<T> patches)
    {
        var current = patches;
        foreach (var layer in Layers)
            current = layer.Forward(current);
        return Mixtures(current, patches);
    }

    private Tensor<T> Mixtures(Tensor<T> output, Tensor<T> patches)
    {
        int rows = patches.Shape[0], steps = patches.Shape[1] * _patchLength;
        if (output.Length != (long)rows * steps * ValuesPerStep)
            throw new InvalidOperationException(
                $"The last layer of this TOTO returned [{string.Join(", ", output.Shape.ToArray())}], but {ValuesPerStep} values are needed for each of [{rows}, {steps}] steps.");
        return Engine.Reshape(output, new[] { rows, steps, ValuesPerStep });
    }

    /// <summary>
    /// The network on the patches that follow those in <paramref name="memories"/>, one memory per layer; null when a custom
    /// layer cannot continue from a memory.
    /// </summary>
    private Tensor<T>? ContinueMixture(Tensor<T> patches, TotoAttentionMemory<T>[] memories)
    {
        for (int i = 1; i < Layers.Count - 1; i++)
            if (Layers[i] is not TotoTransformerLayer<T>) return null;
        if (Layers.Count < 2 || Layers[Layers.Count - 1] is not TotoMixtureLayer<T> || Layers[0] is not DenseLayer<T>) return null;

        var current = Layers[0].Forward(patches);
        for (int i = 1; i < Layers.Count - 1; i++)
            if (Layers[i] is TotoTransformerLayer<T> layer) current = layer.Continue(current, memories[i]);
        return Mixtures(Layers[Layers.Count - 1].Forward(current), patches);
    }

    /// <summary>
    /// Sample paths on the series' own scale, [batch, horizon, samples] or [batch, horizon, features, samples] (the official
    /// <c>generate_samples</c>). Every sample of the batch draws from its own stream with the same seed, so its paths do not
    /// depend on the rest of the batch.
    /// </summary>
    private Tensor<T> SamplePaths(Tensor<T> input, int horizon)
    {
        using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        // The caller's arena would keep every buffer of every patch until the call returns.
        using var noArena = AiDotNet.Tensors.Helpers.TensorArena.Suspend();
        var history = ReadSeries(input, _contextLength);
        int batch = history.Rows / _numFeatures;
        int block = horizon * _numFeatures * _numSamples;
        var paths = new double[batch * block];
        for (int b = 0; b < batch; b++)
        {
            var values = new double[_numFeatures * history.Steps];
            Array.Copy(history.Values, b * values.Length, values, 0, values.Length);
            SampleOne(values, history.Steps, history.Padding, horizon, paths, b * block);
        }

        return new Tensor<double>(paths, _numFeatures == 1
            ? new[] { batch, horizon, _numSamples }
            : new[] { batch, horizon, _numFeatures, _numSamples }).Cast<T>();
    }

    /// <summary>The paths of one sample whose history is [features, steps], written from <paramref name="offset"/>.</summary>
    private void SampleOne(double[] values, int steps, int padding, int horizon, double[] paths, int offset)
    {
        var random = RandomHelper.CreateSeededRandom((_options.Seed ?? 42) + 7);
        // The official sampler never drops anything: the sequence simply grows past the context it was given.
        var window = _contextStride > 0
            ? new StepWindow((_contextLength + _patchLength - 1) / _patchLength, _contextStride / _patchLength)
            : null;
        TotoAttentionMemory<T>[]? memories = null;
        int prefix = steps, dropped = 0, rows = _numFeatures, perPatch = _patchLength * ValuesPerStep;
        int count = (horizon + _patchLength - 1) / _patchLength;
        for (int p = 0; p < count; p++)
        {
            window?.Advance(dropped + steps / _patchLength);
            bool continues = p > 0 && (window is null || window.Continues);
            if (window is not null && window.Start > dropped)
            {
                // What is left is read as if it were the whole history: its scaling starts at its own first step too.
                int removed = (window.Start - dropped) * _patchLength;
                values = KeepLast(values, rows, steps, steps - removed);
                steps -= removed;
                padding = Math.Max(0, padding - removed);
                prefix = steps;
                dropped = window.Start;
            }

            if (!continues)
                memories = window is null || window.NextContinues
                    ? Layers.Select(_ => new TotoAttentionMemory<T>()).ToArray()
                    : null;

            var (location, scale) = PatchStatistics(values, rows, steps, steps, _patchLength, padding, prefix);
            // The first call reads the history, which all paths share; calls that continue need only the newest patch of every path.
            int start = continues ? steps - _patchLength : 0;
            var mixture = memories is null
                ? null
                : ContinueMixture(ScaledPatches(values, rows, steps, start, steps, location, scale), memories);
            mixture ??= PredictMixture(ScaledPatches(values, rows, steps, 0, steps, location, scale));
            var parameters = Engine.TensorNarrow(mixture, 1, mixture.Shape[1] - _patchLength, _patchLength)
                .Contiguous().ToArray().Select(NumOps.ToDouble).ToArray();

            if (p == 0)
                values = Enumerable.Range(0, _numSamples).SelectMany(_ => values).ToArray();
            int allRows = _numSamples * _numFeatures, patches = steps / _patchLength;
            var drawn = new double[allRows * _patchLength];
            for (int i = 0; i < drawn.Length; i++)
            {
                int row = i / _patchLength, t = i % _patchLength;
                int source = p == 0 ? row % _numFeatures : row;
                int statistics = (source + 1) * patches - 1;
                double draw = DrawMixture(parameters, source * perPatch + t * ValuesPerStep, _mixtureComponents, random);
                drawn[i] = ReplaceExtreme(draw * scale[statistics] + location[statistics]);
                int step = p * _patchLength + t;
                if (step < horizon)
                    paths[offset + (step * _numFeatures + row % _numFeatures) * _numSamples + row / _numFeatures] = drawn[i];
            }

            rows = allRows;
            values = Extend(values, rows, steps, drawn);
            steps += _patchLength;
        }
    }

    /// <summary>The last <paramref name="kept"/> steps of each row of [rows, steps].</summary>
    private static double[] KeepLast(double[] values, int rows, int steps, int kept)
    {
        var last = new double[rows * kept];
        for (int row = 0; row < rows; row++)
            Array.Copy(values, row * steps + steps - kept, last, row * kept, kept);
        return last;
    }

    /// <summary>[rows, steps] with one more patch per row.</summary>
    private static double[] Extend(double[] values, int rows, int steps, double[] patches)
    {
        int patch = patches.Length / rows;
        var extended = new double[values.Length + patches.Length];
        for (int row = 0; row < rows; row++)
        {
            Array.Copy(values, row * steps, extended, row * (steps + patch), steps);
            Array.Copy(patches, row * patch, extended, row * (steps + patch) + steps, patch);
        }

        return extended;
    }

    /// <summary>Zero for a value beyond half of what the numeric type can hold (the official <c>replace_extreme_values</c>).</summary>
    private static double ReplaceExtreme(double value)
        => double.IsNaN(value) || Math.Abs(value) >= LargestValue / 2 ? 0.0 : value;

    /// <summary>One draw from the mixture whose 4 K parameters begin at <paramref name="start"/>.</summary>
    internal static double DrawMixture(double[] values, int start, int components, Random random)
    {
        var logits = new double[components];
        Array.Copy(values, start + 3 * components, logits, 0, components);
        // A scale of exactly zero has no distribution; the official head clamps it to the type's epsilon.
        return ForecastQuantiles<T>.SampleMixture(logits, (k, source) => new Distributions.StudentTDistribution<double>(
            values[start + components + k],
            Math.Max(Softplus(values[start + 2 * components + k]), 1e-12),
            2.0 + Softplus(values[start + k])).Sample(source), random);
    }

    private static double Softplus(double x) => Math.Max(x, 0.0) + Math.Log(1.0 + Math.Exp(-Math.Abs(x)));

    /// <summary>Series as rows [batch x features, steps] of doubles, the features of a sample next to each other, with zeros
    /// before the history so the steps fill whole patches.</summary>
    private readonly struct SeriesRows
    {
        public SeriesRows(double[] values, int rows, int steps, int padding)
            => (Values, Rows, Steps, Padding) = (values, rows, steps, padding);

        public double[] Values { get; }
        public int Rows { get; }
        public int Steps { get; }
        public int Padding { get; }
    }

    /// <summary>
    /// Reads [batch, steps, features], [batch, steps] or [steps, 1] for one feature, [steps, features] for several, or
    /// [steps x features]. Only the last <paramref name="limit"/> steps are kept.
    /// </summary>
    private SeriesRows ReadSeries(Tensor<T> input, int limit, bool pad = true)
    {
        var shape = input.Shape.ToArray();
        int features = _numFeatures;
        int batch = shape.Length switch
        {
            1 => 1,
            2 => features == 1 && shape[1] != 1 ? shape[0] : 1,
            _ => shape[0],
        };
        int steps = batch == 0 ? 0 : input.Length / batch / features;
        if (steps == 0 || (long)batch * steps * features != input.Length || (shape.Length > 1 && shape[shape.Length - 1] != features && (features > 1 || (shape.Length > 2 && shape[1] != 1))))
            throw new ArgumentException(
                $"TOTO reads [batch, steps, {features}] values, not [{string.Join(", ", shape)}].", nameof(input));

        int kept = Math.Min(steps, limit);
        int padding = pad ? (_patchLength - kept % _patchLength) % _patchLength : 0;
        int total = kept + padding;
        var source = input.Contiguous().ToArray().Select(NumOps.ToDouble).ToArray();
        var values = new double[batch * features * total];
        for (int b = 0; b < batch; b++)
            for (int f = 0; f < features; f++)
                for (int t = 0; t < kept; t++)
                    values[(b * features + f) * total + padding + t] = source[(b * steps + steps - kept + t) * features + f];
        return new SeriesRows(values, batch * features, total, padding);
    }

    /// <summary>
    /// The location and scale of each patch, [rows, patches]: the mean and the unbiased standard deviation of the series up to
    /// the patch's last step, as the official <c>compute_causal_statistics</c> gives them.
    /// </summary>
    /// <param name="values">Series [rows, stride].</param>
    /// <param name="rows">The number of series.</param>
    /// <param name="stride">The steps each series holds.</param>
    /// <param name="steps">The steps to read, whole patches.</param>
    /// <param name="patchLength">Steps per patch.</param>
    /// <param name="padding">Leading steps that do not count.</param>
    /// <param name="prefix">The steps whose scale bounds the others: the given history while sampling.</param>
    internal static (double[] Location, double[] Scale) PatchStatistics(
        double[] values, int rows, int stride, int steps, int patchLength, int padding, int prefix)
    {
        int patches = steps / patchLength;
        var location = new double[rows * patches];
        var scale = new double[rows * patches];
        for (int row = 0; row < rows; row++)
        {
            double mean = 0, squares = 0, globalVariance = 0;
            for (int t = 0; t < steps; t++)
            {
                int seen = t - padding + 1;
                if (seen > 0)
                {
                    // Welford's update, which stays accurate for a small spread around a large level.
                    double x = values[row * stride + t];
                    double before = x - mean;
                    mean += before / seen;
                    squares += before * (x - mean);
                }

                if (t < prefix) globalVariance = squares / Math.Max(1, seen);
                if ((t + 1) % patchLength != 0) continue;
                int patch = row * patches + t / patchLength;
                location[patch] = mean;
                scale[patch] = Math.Sqrt(squares / Math.Max(1, seen - 1) + MinimumVariance);
            }

            double global = Math.Sqrt(globalVariance + MinimumVariance);
            for (int patch = row * patches; patch < (row + 1) * patches; patch++)
                scale[patch] = Math.Min(
                    Math.Max(scale[patch], Math.Max(MinimumVariance, global / GlobalScaleRange)), global * GlobalScaleRange);
        }

        return (location, scale);
    }

    /// <summary>The steps from <paramref name="from"/> to <paramref name="to"/> on their patches' scales,
    /// [rows, patches, patchLength].</summary>
    private Tensor<T> ScaledPatches(double[] values, int rows, int stride, int from, int to, double[] location, double[] scale)
    {
        int length = to - from, patchesPerRow = location.Length / rows;
        var scaled = new double[rows * length];
        for (int i = 0; i < scaled.Length; i++)
        {
            int row = i / length, t = from + i % length;
            int patch = row * patchesPerRow + t / _patchLength;
            scaled[i] = (values[row * stride + t] - location[patch]) / scale[patch];
        }

        return new Tensor<double>(scaled, new[] { rows, length / _patchLength, _patchLength }).Cast<T>();
    }

    private static Tensor<T> ToTensor(double[] values, int rows, int columns)
        => new Tensor<double>(values, new[] { rows, columns }).Cast<T>();

    /// <inheritdoc/>
    /// <remarks>The first layer reads the scaled patches of the window, as in a forecast.</remarks>
    public override Dictionary<string, Tensor<T>> GetNamedLayerActivations(Tensor<T> input)
    {
        if (!_useNativeMode)
            return base.GetNamedLayerActivations(input);

        bool wasTraining = IsTrainingMode;
        SetTrainingMode(false);
        try
        {
            var activations = new Dictionary<string, Tensor<T>>();
            var series = ReadSeries(input, _contextLength);
            var (location, scale) = PatchStatistics(
                series.Values, series.Rows, series.Steps, series.Steps, _patchLength, series.Padding, series.Steps);
            var current = ScaledPatches(series.Values, series.Rows, series.Steps, 0, series.Steps, location, scale);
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
        long d = _hiddenDimension, hidden = _intermediateSize;
        long total = (_patchLength + 1) * d;
        total += _numLayers * (2 * d + (d + 1) * 3 * d + (d + 1) * d + (d + 1) * 2 * hidden + (hidden + 1) * d);
        total += (d + 1) * d * _patchLength + (d + 1) * ValuesPerStep;
        return (int)Math.Min(total, int.MaxValue);
    }

    #endregion
}
