using AiDotNet.LearningRateSchedulers;
using System.IO;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Validation;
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
/// Chronos-Bolt — Fast Non-Autoregressive Time Series Forecasting from the Chronos Family.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// Chronos-Bolt uses an encoder-decoder architecture with direct quantile forecasting
/// (non-autoregressive), making it significantly faster than autoregressive Chronos v1/v2.
/// The encoder processes the input context and the decoder directly outputs all forecast
/// quantiles in a single forward pass without iterative generation.
/// </para>
/// <para><b>For Beginners:</b> Chronos-Bolt is a faster version of the Chronos time series
/// forecasting model from Amazon. While the original Chronos generates predictions one step
/// at a time (like writing a sentence word by word), Chronos-Bolt outputs all predictions at
/// once (like writing the whole sentence in one go). This makes it much faster while still
/// providing probabilistic forecasts that tell you the range of likely future values.</para>
/// <para>
/// <b>Reference:</b> Part of Amazon Chronos family, Nov 2024.
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Create a Chronos-Bolt for fast non-autoregressive time series forecasting
/// // Outputs all forecast quantiles in a single forward pass instead of iterative generation
/// var architecture = new NeuralNetworkArchitecture&lt;double&gt;(
///     inputType: InputType.OneDimensional,
///     taskType: NeuralNetworkTaskType.Regression,
///     inputHeight: 512, inputWidth: 1, inputDepth: 1, outputSize: 24);
///
/// // Training mode with direct quantile forecasting
/// var model = new ChronosBolt&lt;double&gt;(architecture);
///
/// // ONNX inference mode with pre-trained model
/// var onnxModel = new ChronosBolt&lt;double&gt;(architecture, "chronos_bolt.onnx");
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
[ResearchPaper("Chronos: Learning the Language of Time Series", "https://arxiv.org/abs/2403.07815", Year = 2024, Authors = "Abdul Fatir Ansari, Lorenzo Stella, Caner Turkmen, Xiyuan Zhang, Pedro Mercado, Huibin Shen, Oleksandr Shchur, Syama Sundar Rangapuram, Sebastian Pineda Arango, Shubham Kapoor, Jasper Zschiegner, Danielle C. Maddix, Hao Wang, Michael W. Mahoney, Kari Torkkola, Andrew Gordon Wilson, Michael Bohlke-Schneider, Yuyang Wang")]
[PaperOptimizer(OptimizerKind.AdamW, LearningRate = 0.001, WeightDecay = 0.01,
                Schedule = LearningRateSchedulerType.Polynomial, DecayRate = 1.0,
                MinLearningRate = 0,
                Source = "Ansari et al. 2024, Sec. 5.1: AdamW with weight decay 0.01, the learning rate annealed linearly from 0.001 to 0 over 200K training steps. Linear annealing is the polynomial schedule with power 1.")]
public partial class ChronosBolt<T> : TimeSeriesFoundationModelBase<T>, ITrainingObjectiveProvider<T>
{
    #region Fields

    private readonly bool _useNativeMode;
    // The published network (null when the architecture supplies its own layers).
    private ChronosBoltNetwork<T>? _network;

    private readonly IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> _optimizer;
    // The caller's loss, taken on the forecast in the input's scale; null trains on the published quantile loss.
    private readonly ILossFunction<T>? _customLoss;
    private readonly ChronosBoltOptions<T> _options;

    private int _contextLength;
    private int _forecastHorizon;
    private int _patchLength;
    private int _encoderHiddenDim;
    private int _decoderHiddenDim;
    private int _numEncoderLayers;
    private int _numDecoderLayers;
    private int _numHeads;
    private double _dropout;
    private FoundationModelSize _modelSize;
    private int _numQuantiles;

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
    /// Creates a Chronos-Bolt model using a pretrained ONNX model.
    /// </summary>
    public ChronosBolt(
        NeuralNetworkArchitecture<T> architecture,
        string onnxModelPath,
        ChronosBoltOptions<T>? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null)
        : base(architecture, lossFunction ?? new MeanSquaredErrorLoss<T>(), 1.0)
    {
        if (string.IsNullOrWhiteSpace(onnxModelPath))
            throw new ArgumentException("ONNX model path cannot be null or empty.", nameof(onnxModelPath));
        if (!File.Exists(onnxModelPath))
            throw new FileNotFoundException($"ONNX model not found: {onnxModelPath}");

        options ??= new ChronosBoltOptions<T>();
        _options = options;
        Options = _options;

        _useNativeMode = false;
        OnnxModelPath = onnxModelPath;
        OnnxSession = new InferenceSession(onnxModelPath);

        _optimizer = optimizer
    ?? CreateRecipeOptimizer(_options.LearningRate);
        _customLoss = lossFunction;

        CopyOptionsToFields(options);
    }

    /// <summary>
    /// Creates a Chronos-Bolt model in native mode.
    /// </summary>
    public ChronosBolt(
        NeuralNetworkArchitecture<T> architecture,
        ChronosBoltOptions<T>? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null)
        : base(architecture, lossFunction ?? new MeanSquaredErrorLoss<T>(), 1.0)
    {
        options ??= new ChronosBoltOptions<T>();
        _options = options;
        Options = _options;

        _useNativeMode = true;
        OnnxSession = null;
        OnnxModelPath = null;

        // Validated first: the optimizer below reads the training options.
        ValidateTrainingOptions(options);
        _optimizer = optimizer ?? CreatePublishedOptimizer();
        _customLoss = lossFunction;

        CopyOptionsToFields(options);
        InitializeLayers();
    }

    /// <summary>
    /// The training recipe of the Chronos code (scripts/training/train.py and its configurations; the paper's Sec. 5.1):
    /// AdamW with Hugging Face's gradient norm limit of 1 and a rate that falls linearly to
    /// <see cref="ChronosBoltOptions{T}.EndLearningRate"/> over <see cref="ChronosBoltOptions{T}.TotalSteps"/> steps,
    /// without a warmup unless <see cref="ChronosBoltOptions{T}.WarmupSteps"/> asks for one.
    /// </summary>
    private IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> CreatePublishedOptimizer() =>
        new AdamWOptimizer<T, Tensor<T>, Tensor<T>>(this, new AdamWOptimizerOptions<T, Tensor<T>, Tensor<T>>
        {
            InitialLearningRate = _options.LearningRate,
            WeightDecay = 0.01,
            // Hugging Face's Trainer decays neither biases nor normalization gains.
            ExcludeBiasAndNormFromWeightDecay = true,
            EnableGradientClipping = true,
            MaxGradientNorm = 1.0,
            LearningRateScheduler = new LinearWarmupScheduler(
                baseLearningRate: _options.LearningRate, warmupSteps: _options.WarmupSteps, totalSteps: _options.TotalSteps,
                // The first warmup step already trains, at one step's share of the rate.
                warmupInitLr: _options.LearningRate / Math.Max(1, _options.WarmupSteps),
                decayMode: LinearWarmupScheduler.DecayMode.Linear, endLr: _options.EndLearningRate),
            SchedulerStepMode = SchedulerStepMode.StepPerBatch,
        });

    /// <inheritdoc/>
    protected override IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> GetOrCreateBaseOptimizer()
        => _optimizer;

    private static void ValidateTrainingOptions(ChronosBoltOptions<T> options)
    {
        if (!(options.LearningRate > 0) || double.IsInfinity(options.LearningRate))
            throw new ArgumentOutOfRangeException(nameof(options), options.LearningRate, "LearningRate must be finite and positive.");
        if (!(options.EndLearningRate >= 0) || options.EndLearningRate > options.LearningRate)
            throw new ArgumentOutOfRangeException(nameof(options), options.EndLearningRate, "EndLearningRate must lie between 0 and LearningRate.");
        if (options.WarmupSteps < 0)
            throw new ArgumentOutOfRangeException(nameof(options), options.WarmupSteps, "WarmupSteps must not be negative.");
        if (options.TotalSteps < 1 || options.TotalSteps < options.WarmupSteps)
            throw new ArgumentOutOfRangeException(nameof(options), options.TotalSteps, "TotalSteps must be positive and at least WarmupSteps.");
    }

    private void CopyOptionsToFields(ChronosBoltOptions<T> options)
    {
        Guard.Positive(options.ContextLength, nameof(options.ContextLength));
        Guard.Positive(options.ForecastHorizon, nameof(options.ForecastHorizon));
        Guard.Positive(options.PatchLength, nameof(options.PatchLength));
        Guard.Positive(options.EncoderHiddenDim, nameof(options.EncoderHiddenDim));
        Guard.Positive(options.DecoderHiddenDim, nameof(options.DecoderHiddenDim));
        Guard.Positive(options.NumEncoderLayers, nameof(options.NumEncoderLayers));
        Guard.Positive(options.NumDecoderLayers, nameof(options.NumDecoderLayers));
        Guard.Positive(options.NumHeads, nameof(options.NumHeads));
        Guard.Positive(options.NumQuantiles, nameof(options.NumQuantiles));

        // T5 has one width: the decoder attends to the encoder's states and shares its embeddings.
        if (options.EncoderHiddenDim != options.DecoderHiddenDim)
            throw new ArgumentException(
                $"Chronos-Bolt has one model width: EncoderHiddenDim ({options.EncoderHiddenDim}) and DecoderHiddenDim ({options.DecoderHiddenDim}) must be equal.", nameof(options));
        if (options.EncoderHiddenDim % options.NumHeads != 0)
            throw new ArgumentException(
                $"EncoderHiddenDim ({options.EncoderHiddenDim}) must be divisible by NumHeads ({options.NumHeads}).", nameof(options));

        if (options.DropoutRate < 0.0 || options.DropoutRate >= 1.0)
            throw new ArgumentOutOfRangeException(nameof(options), $"DropoutRate must be in [0, 1) but was {options.DropoutRate}.");

        _contextLength = options.ContextLength;
        _forecastHorizon = options.ForecastHorizon;
        _patchLength = options.PatchLength;
        _encoderHiddenDim = options.EncoderHiddenDim;
        _decoderHiddenDim = options.DecoderHiddenDim;
        _numEncoderLayers = options.NumEncoderLayers;
        _numDecoderLayers = options.NumDecoderLayers;
        _numHeads = options.NumHeads;
        _dropout = options.DropoutRate;
        _modelSize = options.ModelSize;
        _numQuantiles = options.NumQuantiles;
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
            // d_ff is four times the width in every published size, and d_kv the width per head.
            _network = new ChronosBoltNetwork<T>(_contextLength, _forecastHorizon, _numQuantiles, _patchLength,
                _encoderHiddenDim, 4 * _encoderHiddenDim, _numHeads, _numEncoderLayers, _numDecoderLayers, _dropout);
            Layers.Add(_network);
        }
    }

    // 1: the published network. 0: the mean-pooled encoder with one decoder position per step of earlier releases.
    private const int NetworkLayoutVersion = 1;

    /// <inheritdoc/>
    protected override void RegisterState(ModelStateRegistry<T> state)
    {
        base.RegisterState(state);
        state.DeclareLayoutVersion("ChronosBolt.$networkLayout", NetworkLayoutVersion, saved =>
        {
            if (saved == 0)
                throw new InvalidDataException(
                    "This ChronosBolt was saved by an older version, whose network differs from the published one. "
                    + "These weights cannot be carried over. Train the model again.");
        });
    }

    #endregion

    #region NeuralNetworkBase Overrides

    // Files of earlier releases also list the layers of Layers under these names. Reading past them lets the layout version
    // above refuse such a file with its own message.
    private protected override bool IsUnusedSavedLayerGroup(string stableId)
        => stableId is "AiDotNet.Finance.Forecasting.Foundation.ChronosBolt<T>::_patchEmbedding"
            or "AiDotNet.Finance.Forecasting.Foundation.ChronosBolt<T>::_encoderLayers"
            or "AiDotNet.Finance.Forecasting.Foundation.ChronosBolt<T>::_decoderLayers"
            or "AiDotNet.Finance.Forecasting.Foundation.ChronosBolt<T>::_quantileHead"
            || base.IsUnusedSavedLayerGroup(stableId);

    /// <inheritdoc/>
    public override bool SupportsTraining => _useNativeMode;

    /// <inheritdoc/>
    protected override Tensor<T> PredictCore(Tensor<T> input)
    {
        // Force eval mode so the DropoutLayers emitted by the helper (when
        // options.DropoutRate > 0) are bypassed and repeated Predict calls
        // return bit-identical outputs. Without this, Predict_ShouldBeDeterministic
        // fails because dropout masks are resampled per forward pass.
        SetTrainingMode(false);
        return _useNativeMode ? ForwardNative(input) : ForecastOnnx(input);
    }

    /// <inheritdoc/>
    public override void SetTrainingMode(bool isTraining)
    {
        base.SetTrainingMode(isTraining);
        foreach (var layer in Layers)
            layer.SetTrainingMode(isTraining);
    }

    private protected override bool ForwardIsLayerChain => false;

    /// <summary>
    /// The raw quantiles [batch, horizon, quantiles] that <see cref="Predict"/> returns, kept on the tape.
    /// </summary>
    protected override Tensor<T> ForwardNativeForTraining(Tensor<T> input) => ForwardNative(input);

    /// <summary>
    /// The loss of <c>ChronosBoltModelForForecasting.forward</c>: twice the quantile loss between the target, normalized
    /// with the context's location and scale, and the normalized quantiles; averaged over the quantile levels, summed
    /// over the horizon and averaged over the batch. A loss passed to the constructor is taken on the forecast in the
    /// input's scale instead.
    /// </summary>
    /// <param name="input">The contexts.</param>
    /// <param name="target">One value per step (compared with every quantile), or one per step and quantile.</param>
    internal Tensor<T> TrainingLoss(Tensor<T> input, Tensor<T> target)
    {
        EnsureLayerRandomSeedsWired();
        var context = ToContext(input);
        int batch = context.Shape[0], steps = batch * _forecastHorizon;
        var shape = new[] { batch, _forecastHorizon, _numQuantiles };
        if (target.Length != steps && target.Length != steps * _numQuantiles)
            throw new ArgumentException(
                $"The target has {target.Length} values; ChronosBolt needs one for each of the {_forecastHorizon} steps of the {batch} series, "
                + $"or one for each step and each of the {_numQuantiles} quantiles.", nameof(target));
        var y = target.Length == steps * _numQuantiles
            ? Engine.Reshape(target, shape)
            : Engine.TensorBroadcastTo(Engine.Reshape(target, new[] { batch, _forecastHorizon, 1 }), shape);

        var normalized = Quantiles(NormalizeContext(context, out var loc, out var scale));
        if (_customLoss is { } custom) return custom.ComputeTapeLoss(DenormalizeOutput(normalized, loc, scale), y);

        var statistics = new[] { batch, 1, 1 };
        var scaled = Engine.TensorDivide(
            Engine.TensorSubtract(y, Engine.TensorBroadcastTo(Engine.Reshape(loc, statistics), shape)),
            Engine.TensorBroadcastTo(Engine.Reshape(scale, statistics), shape));
        var levels = new Tensor<double>(
            Enumerable.Range(1, _numQuantiles).Select(q => q / (_numQuantiles + 1.0)).ToArray(), new[] { 1, 1, _numQuantiles }).Cast<T>();
        var error = Engine.TensorSubtract(scaled, normalized);
        var weighted = Engine.TensorMultiply(error, Engine.TensorBroadcastTo(levels, shape));
        // max(level * error, (level - 1) * error)
        var loss = Engine.TensorMax(weighted, Engine.TensorSubtract(weighted, error));
        return Engine.TensorMultiplyScalar(
            Engine.ReduceSum(Engine.Reshape(loss, new[] { 1, loss.Length }), new[] { 0, 1 }, false),
            NumOps.FromDouble(2.0 / ((double)batch * _numQuantiles)));
    }

    /// <inheritdoc />
    protected override IReadOnlyList<AiDotNet.Training.TrainingObjective<T>>? DefineTrainingObjectives(Tensor<T> input, Tensor<T> target)
        => !_useNativeMode ? null : new[]
        {
            new AiDotNet.Training.TrainingObjective<T>(new[] { input, target }, data => TrainingLoss(data[0], data[1]))
            { Optimizer = _optimizer }
        };

    TrainingObjectiveKind ITrainingObjectiveProvider<T>.TrainingObjectiveKind => TrainingObjectiveKind.Supervised;

    Tensor<T> ITrainingObjectiveProvider<T>.ResolveTrainingTarget(Tensor<T> input, Tensor<T> proposedTarget) => proposedTarget;

    /// <inheritdoc />
    T ITrainingObjectiveProvider<T>.EvaluateTrainingObjective(Tensor<T> input, Tensor<T> target)
    {
        using var _ = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        return TrainingLoss(input, target).GetFlat(0);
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
                { "NetworkType", "ChronosBolt" },
                { "ContextLength", _contextLength },
                { "ForecastHorizon", _forecastHorizon },
                { "EncoderHiddenDim", _encoderHiddenDim },
                { "DecoderHiddenDim", _decoderHiddenDim },
                { "NumEncoderLayers", _numEncoderLayers },
                { "NumDecoderLayers", _numDecoderLayers },
                { "NumQuantiles", _numQuantiles },
                { "ModelSize", _modelSize.ToString() },
                { "UseNativeMode", _useNativeMode },
                { "ParameterCount", ParameterCount }
            },
            ModelDataProvider = () => _useNativeMode ? this.Serialize() : Array.Empty<byte>()
        };
    }

    #endregion

    #region IForecastingModel Implementation

    /// <inheritdoc/>
    /// <remarks>
    /// One row per series: a context <c>[L]</c> gives <c>[H]</c> (or <c>[H * Q]</c> for <paramref name="quantiles"/>),
    /// a batch <c>[B, L]</c> or <c>[B, L, 1]</c> gives <c>[B, H]</c> (or <c>[B, H * Q]</c>). The quantile layout is
    /// horizon-major within a row (index <c>t * Q + q</c>). As in the reference's <c>predict_quantiles</c>, the model's
    /// quantiles are sorted, so they never cross, and levels between two of them are interpolated. Values are in the
    /// input's scale: the forward inverts the instance normalization of the context.
    /// </remarks>
    protected override Tensor<T> ForecastCore(Tensor<T> historicalData, double[]? quantiles)
    {
        if (historicalData is null) throw new ArgumentNullException(nameof(historicalData));
        var rawOutput = _useNativeMode ? ForwardNative(historicalData) : ForecastOnnx(historicalData);

        bool unbatched = historicalData.Rank == 1;
        int batch = unbatched ? 1 : historicalData.Shape[0];
        int perRow = _forecastHorizon * _numQuantiles;
        if (rawOutput.Length != batch * perRow)
            throw new InvalidOperationException(
                $"ChronosBolt's quantile head produced {rawOutput.Length} values for {batch} series; expected {batch} x {_forecastHorizon} x {_numQuantiles}.");
        var heads = Engine.Reshape(rawOutput.Contiguous(), new[] { batch, _forecastHorizon, _numQuantiles });

        double[] levels = quantiles is null || quantiles.Length == 0 ? new[] { 0.5 } : quantiles;
        var shares = new double[_numQuantiles * levels.Length];
        for (int q = 0; q < levels.Length; q++)
        {
            var (lower, upper, share) = Bracket(levels[q]);
            shares[(lower * levels.Length) + q] = 1.0 - share;
            shares[(upper * levels.Length) + q] += share;
        }
        var weights = new Tensor<double>(shares, new[] { _numQuantiles, levels.Length }).Cast<T>();

        var sorted = Engine.TensorSort(heads, 2, false).Values;
        var selected = Engine.TensorMatMul(Engine.Reshape(sorted, new[] { batch * _forecastHorizon, _numQuantiles }), weights);
        int width = _forecastHorizon * levels.Length;
        return Engine.Reshape(selected, unbatched ? new[] { width } : new[] { batch, width });
    }

    // The two sorted quantiles around a level and the share of the upper one. The levels are k / (N + 1); beyond the
    // outermost one the reference repeats it.
    private (int Lower, int Upper, double Share) Bracket(double level)
    {
        if (!(level >= 0 && level <= 1))
            throw new ArgumentOutOfRangeException(nameof(level), level, "A quantile level must lie between 0 and 1.");
        double position = level * (_numQuantiles + 1) - 1;
        int lower = (int)Math.Floor(position);
        double share = position - lower;
        return (Math.Min(Math.Max(lower, 0), _numQuantiles - 1), Math.Min(Math.Max(lower + 1, 0), _numQuantiles - 1), share);
    }

    /// <inheritdoc/>
    /// <remarks>
    /// Beyond the horizon this rolls out as the reference's <c>ChronosBoltPipeline.predict</c>: every quantile path is
    /// appended to its own copy of the context, and the Q x Q quantiles forecast from them are reduced to Q empirical
    /// quantiles again. The result is the median.
    /// </remarks>
    public override Tensor<T> AutoregressiveForecast(Tensor<T> input, int steps)
    {
        if (input is null) throw new ArgumentNullException(nameof(input));
        if (steps < 1) throw new ArgumentOutOfRangeException(nameof(steps), "The number of steps must be positive.");
        if (steps <= _forecastHorizon)
        {
            var direct = Forecast(input, null);
            if (steps == _forecastHorizon) return direct;
            return direct.Rank == 1
                ? Engine.TensorSlice(direct, new[] { 0 }, new[] { steps })
                : Engine.TensorSlice(direct, new[] { 0, 0 }, new[] { direct.Shape[0], steps });
        }

        if (!_useNativeMode)
            throw new NotSupportedException($"An ONNX ChronosBolt forecasts at most its {_forecastHorizon} steps.");

        return InInferenceMode(() => RollOut(input, steps));
    }

    private Tensor<T> RollOut(Tensor<T> input, int steps)
    {
        using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        int horizon = _forecastHorizon, count = _numQuantiles;
        var context = ToContext(input);
        int batch = context.Shape[0], length = context.Shape[1];
        double[] Run(double[][] rows)
        {
            var window = new Tensor<double>(rows.SelectMany(row => row).ToArray(), new[] { rows.Length, rows[0].Length }).Cast<T>();
            return ForwardNative(window).Cast<double>().ToArray();
        }

        double[] values = context.Cast<double>().ToArray();
        var paths = new double[batch * count][];
        for (int b = 0; b < batch; b++)
            for (int q = 0; q < count; q++) paths[b * count + q] = values.AsSpan(b * length, length).ToArray();

        double[] first = ForwardNative(context).Cast<double>().ToArray();                            // [B, H, Q]
        var quantiles = first;
        var forecast = new double[batch * steps];
        var pool = new double[count * count];
        for (int done = 0; ; done += horizon)
        {
            for (int b = 0; b < batch; b++)
                for (int t = 0; t < horizon && done + t < steps; t++)
                {
                    var sorted = quantiles.AsSpan((b * horizon + t) * count, count).ToArray();
                    Array.Sort(sorted);
                    var (lower, upper, share) = Bracket(0.5);
                    forecast[b * steps + done + t] = sorted[lower] * (1 - share) + sorted[upper] * share;
                }

            if (done + horizon >= steps) break;

            for (int b = 0; b < batch; b++)
                for (int q = 0; q < count; q++)
                {
                    int b1 = b, q1 = q;
                    var current = quantiles;
                    var extended = paths[b * count + q].Concat(
                        Enumerable.Range(0, horizon).Select(t => current[(b1 * horizon + t) * count + q1])).ToArray();
                    paths[b * count + q] = extended.Skip(Math.Max(0, extended.Length - _contextLength)).ToArray();
                }

            double[] next = Run(paths);                                                              // [B * Q, H, Q]
            quantiles = new double[batch * horizon * count];
            for (int b = 0; b < batch; b++)
                for (int t = 0; t < horizon; t++)
                {
                    for (int path = 0; path < count; path++)
                        Array.Copy(next, ((b * count + path) * horizon + t) * count, pool, path * count, count);
                    Array.Sort(pool);
                    for (int q = 0; q < count; q++)
                    {
                        double position = (q + 1.0) / (count + 1.0) * (pool.Length - 1);
                        int lower = (int)Math.Floor(position);
                        int upper = Math.Min(lower + 1, pool.Length - 1);
                        quantiles[(b * horizon + t) * count + q] = pool[lower] + (pool[upper] - pool[lower]) * (position - lower);
                    }
                }
        }

        return new Tensor<double>(forecast, input.Rank == 1 ? new[] { steps } : new[] { batch, steps }).Cast<T>();
    }

    /// <inheritdoc/>
    public override Dictionary<string, T> Evaluate(Tensor<T> predictions, Tensor<T> actuals)
    {
        var (mse, mae, count) = MeanSquaredAndAbsoluteError(predictions, actuals);

        return new Dictionary<string, T> { ["MSE"] = mse, ["MAE"] = mae, ["RMSE"] = NumOps.Sqrt(mse) };
    }

    /// <inheritdoc/>
    /// <remarks>Chronos-Bolt's own InstanceNorm; see <see cref="NormalizeContext"/>.</remarks>
    public override Tensor<T> ApplyInstanceNormalization(Tensor<T> input) => NormalizeContext(input, out _, out _);

    /// <summary>The scale Chronos-Bolt's InstanceNorm gives a constant context.</summary>
    private const double InstanceNormEpsilon = 1e-5;

    /// <summary>
    /// Chronos-Bolt's InstanceNorm (amazon-science/chronos-forecasting, <c>chronos_bolt.py</c>), per series:
    /// <c>loc = mean(context)</c>, <c>scale = sqrt(mean((context - loc)^2))</c>, replaced by <c>eps</c> where it
    /// is zero, and the context mapped to <c>(context - loc) / scale</c>. The reference's NaN handling (nanmean) is not
    /// reproduced: the context here carries no missing values.
    /// </summary>
    /// <param name="input">The context <c>[L]</c>, <c>[B, L]</c> or <c>[B, L, 1]</c>.</param>
    /// <param name="loc">Receives the per-series location, <c>[B, 1]</c>.</param>
    /// <param name="scale">Receives the per-series scale, <c>[B, 1]</c>.</param>
    /// <returns>The normalized context in the input's shape, connected to the tape.</returns>
    private Tensor<T> NormalizeContext(Tensor<T> input, out Tensor<T> loc, out Tensor<T> scale)
    {
        int batch = input.Rank > 1 ? input.Shape[0] : 1;
        int length = batch > 0 ? input.Length / batch : 0;
        if (length <= 0) throw new ArgumentException("ChronosBolt needs a non-empty context.", nameof(input));

        var axis = new[] { 1 };
        var flat = Engine.Reshape(input.Contiguous(), new[] { batch, length });
        loc = Engine.ReduceMean(flat, axis, keepDims: true);
        var centered = Engine.TensorSubtract(flat, loc);
        var rms = Engine.TensorSqrt(Engine.ReduceMean(Engine.TensorMultiply(centered, centered), axis, keepDims: true));
        scale = Engine.TensorWhere(
            Engine.TensorEquals(rms, NumOps.Zero),
            Engine.TensorFullLike(rms, NumOps.FromDouble(InstanceNormEpsilon)),
            rms);
        return Engine.Reshape(Engine.TensorDivide(centered, scale), input.Shape.ToArray());
    }

    /// <summary>
    /// InstanceNorm's inverse, <c>x * scale + loc</c>, broadcast over every non-batch axis of the head's output
    /// <c>[B, ...]</c>.
    /// </summary>
    private Tensor<T> DenormalizeOutput(Tensor<T> output, Tensor<T> loc, Tensor<T> scale)
    {
        int batch = loc.Shape[0];
        if (output.Rank < 1 || output.Shape[0] != batch)
            throw new InvalidOperationException(
                $"ChronosBolt's output [{string.Join(", ", output.Shape.ToArray())}] has no batch axis of {batch} to de-normalize.");
        var statShape = new int[output.Rank];
        statShape[0] = batch;
        for (int i = 1; i < statShape.Length; i++) statShape[i] = 1;
        var shape = output.Shape.ToArray();
        var scaleFull = Engine.TensorBroadcastTo(Engine.Reshape(scale, statShape), shape);
        var locFull = Engine.TensorBroadcastTo(Engine.Reshape(loc, statShape), shape);
        return Engine.TensorAdd(Engine.TensorMultiply(output.Contiguous(), scaleFull), locFull);
    }

    /// <inheritdoc/>
    public override Dictionary<string, T> GetFinancialMetrics()
    {
        T lastLoss = LastLoss is not null ? LastLoss : NumOps.Zero;
        return new Dictionary<string, T>
        {
            ["ContextLength"] = NumOps.FromDouble(_contextLength),
            ["ForecastHorizon"] = NumOps.FromDouble(_forecastHorizon),
            ["NumQuantiles"] = NumOps.FromDouble(_numQuantiles),
            ["LastLoss"] = lastLoss
        };
    }

    #endregion

    #region Forward/Backward

    /// <summary>The input as contexts [batch, length], keeping only the last <c>ContextLength</c> values.</summary>
    private Tensor<T> ToContext(Tensor<T> input)
    {
        if (input.Rank > 3 || (input.Rank == 3 && input.Shape[2] != 1) || input.Length == 0)
            throw new ArgumentException(
                $"ChronosBolt reads one value per step: [length], [batch, length] or [batch, length, 1]; got [{string.Join(", ", input.Shape.ToArray())}].",
                nameof(input));
        int batch = input.Rank == 1 ? 1 : input.Shape[0], length = input.Length / batch;
        var context = Engine.Reshape(input.Contiguous(), new[] { batch, length });
        return length <= _contextLength
            ? context
            : Engine.TensorSlice(context, new[] { 0, length - _contextLength }, new[] { batch, _contextLength });
    }

    /// <summary>The normalized quantiles [batch, horizon, quantiles] of a normalized context [batch, length].</summary>
    private Tensor<T> Quantiles(Tensor<T> normalized)
    {
        if (_network is { } network) return network.Forward(normalized);

        // The architecture's own layers run in order.
        var output = normalized;
        foreach (var layer in Layers) output = layer.Forward(output);
        int batch = normalized.Shape[0];
        if (output.Length != batch * _forecastHorizon * _numQuantiles)
            throw new InvalidOperationException(
                $"The architecture's layers return {output.Length} values for {batch} series; ChronosBolt needs {batch} x {_forecastHorizon} x {_numQuantiles}.");
        return Engine.Reshape(output, new[] { batch, _forecastHorizon, _numQuantiles });
    }

    /// <summary>The quantiles in the input's scale: [batch, horizon, quantiles], without the batch axis for [length].</summary>
    private Tensor<T> ForwardNative(Tensor<T> input)
    {
        var normalized = Quantiles(NormalizeContext(ToContext(input), out var loc, out var scale));
        var output = DenormalizeOutput(normalized, loc, scale);
        return input.Rank == 1 ? Engine.Reshape(output, new[] { _forecastHorizon, _numQuantiles }) : output;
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

}
