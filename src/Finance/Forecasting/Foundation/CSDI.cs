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
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Validation;
using Microsoft.ML.OnnxRuntime;
using OnnxTensors = Microsoft.ML.OnnxRuntime.Tensors;

using AiDotNet.Finance.Base;
namespace AiDotNet.Finance.Forecasting.Foundation;

/// <summary>
/// CSDI — Conditional Score-based Diffusion Model for Probabilistic Time Series Imputation.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// CSDI uses score-based diffusion for non-autoregressive time series imputation and forecasting.
/// It conditions on observed values using a transformer-based denoiser and generates all missing
/// values simultaneously.
/// </para>
/// <para>
/// A forecast is an imputation whose missing part is the future, as in the paper: the window holds the
/// <see cref="SequenceLength"/> steps of history followed by the steps to forecast. The forecast is the median of the
/// sampled paths, and quantiles are read from the same paths. NaN in the history marks a value that was not observed;
/// the model fills it in together with the future.
/// </para>
/// <para><b>For Beginners:</b> CSDI fills in missing data points in time series and forecasts
/// future values using a diffusion process. Think of it like an artist restoring a damaged
/// painting: it looks at the intact parts and intelligently fills in the gaps. Unlike simpler
/// methods that fill one gap at a time, CSDI fills all missing values simultaneously, which
/// produces more consistent and realistic results.</para>
/// <para>
/// <b>Reference:</b> Tashiro et al., "CSDI: Conditional Score-based Diffusion Models for Probabilistic Time Series Imputation", NeurIPS 2021.
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Create a CSDI conditional score-based diffusion model for time series imputation
/// // Uses score-matching for probabilistic forecasting and missing value imputation
/// var architecture = new NeuralNetworkArchitecture&lt;double&gt;(
///     inputType: InputType.OneDimensional,
///     taskType: NeuralNetworkTaskType.Regression,
///     inputHeight: 512, inputWidth: 1, inputDepth: 1, outputSize: 24);
///
/// // Training mode with conditional score-based diffusion
/// var model = new CSDI&lt;double&gt;(architecture);
///
/// // ONNX inference mode with pre-trained model
/// var onnxModel = new CSDI&lt;double&gt;(architecture, "csdi.onnx");
/// </code>
/// </example>
[ModelDomain(ModelDomain.Finance)]
[ModelDomain(ModelDomain.TimeSeries)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelCategory(ModelCategory.Diffusion)]
[ModelCategory(ModelCategory.FoundationModel)]
[ModelTask(ModelTask.Forecasting)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("CSDI: Conditional Score-based Diffusion Models for Probabilistic Time Series Imputation", "https://arxiv.org/abs/2107.03502", Year = 2021, Authors = "Yusuke Tashiro, Jiaming Song, Yang Song, Stefano Ermon")]
[PaperOptimizer(OptimizerKind.Adam, LearningRate = 0.001, ReferenceBatchSize = 16,
                Schedule = LearningRateSchedulerType.MultiStep, DecayRate = 0.1,
                MilestoneFractions = [0.75, 0.90],
                Source = "Tashiro et al. 2021, hyperparameters: Adam at learning rate 0.001 decayed to 0.0001 and 0.00001 at 75% and 90% of the total epochs, batch size 16, 200 epochs. The decay points are kept as the fractions the paper states rather than transcribed into the step numbers of a 200-epoch run, which would be wrong at any other length.")]
public partial class CSDI<T> : TimeSeriesFoundationModelBase<T>, ITrainingObjectiveProvider<T>
{
    /// <inheritdoc/>
    protected override void Dispose(bool disposing)
    {
        base.Dispose(disposing);
    }

    #region Fields

    private readonly bool _useNativeMode;
    private CSDINetwork<T>? _network;

    private readonly IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> _optimizer;
    private readonly ILossFunction<T> _lossFunction;
    private readonly CSDIOptions<T> _options;

    private int _sequenceLength;
    private int _numFeatures;
    private int _hiddenDimension;
    private int _numResidualLayers;
    private int _numDiffusionSteps;

    /// <summary>
    /// Sample paths drawn per prediction, aggregated by median. Tashiro et al.
    /// (arXiv:2107.03502) define CSDI's deterministic output as "the median of 100 generated
    /// samples" - a single path is a draw from the predictive distribution, not the estimate.
    /// </summary>
    private int _numSamples;

    /// <summary>Seed for the sampling noise; null draws securely and is not reproducible.</summary>
    private int? _seed;
    private int _numHeads;
    private int _timeEmbeddingDim;
    private int _featureEmbeddingDim;
    private double _dropout;
    private double _betaStart;
    private double _betaEnd;
    private BetaSchedule _betaSchedule;

    // DDPM noise schedule (precomputed as generic vectors)
    [Buffer]
    private Vector<T> _betas = Vector<T>.Empty();
    [Buffer]
    private Vector<T> _alphas = Vector<T>.Empty();
    [Buffer]
    private Vector<T> _alphasCumprod = Vector<T>.Empty();
    [Buffer]
    private Vector<T> _sqrtAlphasCumprod = Vector<T>.Empty();
    [Buffer]
    private Vector<T> _sqrtOneMinusAlphasCumprod = Vector<T>.Empty();

    #endregion

    #region Properties

    /// <inheritdoc/>
    public override int SequenceLength => _sequenceLength;
    /// <inheritdoc/>
    public override int PredictionHorizon => _sequenceLength;
    /// <inheritdoc/>
    public override int NumFeatures => _numFeatures;
    /// <inheritdoc/>
    public override int PatchSize => 1;
    /// <inheritdoc/>
    public override int Stride => 1;
    /// <inheritdoc/>
    public override bool IsChannelIndependent => _numFeatures == 1;
    /// <inheritdoc/>
    public override bool UseNativeMode => _useNativeMode;
    /// <inheritdoc/>
    public override int MaxContextLength => _sequenceLength;
    /// <inheritdoc/>
    public override int MaxPredictionHorizon => _sequenceLength;

    #endregion

    #region Constructors

    public CSDI(
        NeuralNetworkArchitecture<T> architecture,
        string onnxModelPath,
        CSDIOptions<T>? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null)
        : base(architecture, lossFunction ?? new MeanSquaredErrorLoss<T>(), 1.0)
    {
        if (string.IsNullOrWhiteSpace(onnxModelPath))
            throw new ArgumentException("ONNX model path cannot be null or empty.", nameof(onnxModelPath));
        if (!File.Exists(onnxModelPath))
            throw new FileNotFoundException($"ONNX model not found: {onnxModelPath}");

        options ??= new CSDIOptions<T>();
        _options = options;
        Options = _options;
        _useNativeMode = false;
        OnnxModelPath = onnxModelPath;
        OnnxSession = new InferenceSession(onnxModelPath);
        _optimizer = optimizer
    ?? CreateRecipeOptimizer();
        _lossFunction = lossFunction ?? new MeanSquaredErrorLoss<T>();
        CopyOptionsToFields(options);
    }

    public CSDI(
        NeuralNetworkArchitecture<T> architecture,
        CSDIOptions<T>? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null)
        : base(architecture, lossFunction ?? new MeanSquaredErrorLoss<T>(), 1.0)
    {
        options ??= new CSDIOptions<T>();
        _options = options;
        Options = _options;
        _useNativeMode = true;
        OnnxSession = null;
        OnnxModelPath = null;
        _optimizer = optimizer
    ?? CreateRecipeOptimizer();
        _lossFunction = lossFunction ?? new MeanSquaredErrorLoss<T>();
        CopyOptionsToFields(options);
        InitializeLayers();
    }

    private void CopyOptionsToFields(CSDIOptions<T> options)
    {
        Guard.Positive(options.SequenceLength, nameof(options.SequenceLength));
        Guard.Positive(options.NumFeatures, nameof(options.NumFeatures));
        _sequenceLength = options.SequenceLength;
        _numFeatures = options.NumFeatures;
        _hiddenDimension = options.HiddenDimension;
        _numResidualLayers = options.NumResidualLayers;
        _numDiffusionSteps = options.NumDiffusionSteps;
        _numHeads = options.NumHeads;
        _timeEmbeddingDim = options.TimeEmbeddingDim;
        _featureEmbeddingDim = options.FeatureEmbeddingDim;
        _dropout = options.DropoutRate;
        _betaStart = options.BetaStart;
        _betaEnd = options.BetaEnd;
        _betaSchedule = options.BetaSchedule;
        _numSamples = Math.Max(1, options.NumSamples);
        _seed = options.Seed;
        ComputeNoiseSchedule();
    }

    private void ComputeNoiseSchedule()
    {
        if (_numDiffusionSteps <= 0)
            throw new ArgumentOutOfRangeException(nameof(CSDIOptions<T>.NumDiffusionSteps), "DiffusionSteps must be positive.");

        _betas = new Vector<T>(_numDiffusionSteps);
        _alphas = new Vector<T>(_numDiffusionSteps);
        _alphasCumprod = new Vector<T>(_numDiffusionSteps);
        _sqrtAlphasCumprod = new Vector<T>(_numDiffusionSteps);
        _sqrtOneMinusAlphasCumprod = new Vector<T>(_numDiffusionSteps);
        T one = NumOps.One;
        // The betas of the configured schedule, then alpha-bar as the running product of alphas.
        using var noGrad = new NoGradScope<T>();
        var betas = DiffusionBetaSchedules.Compute<T>(_betaSchedule, _betaStart, _betaEnd, _numDiffusionSteps);
        var alphas = Engine.TensorSubtract(Engine.TensorFullLike(betas, one), betas);
        var alphasCumprod = Engine.TensorCumProd(alphas, 0);
        _betas = betas.ToVector();
        _alphas = alphas.ToVector();
        _alphasCumprod = alphasCumprod.ToVector();
        _sqrtAlphasCumprod = Engine.TensorSqrt(alphasCumprod).ToVector();
        _sqrtOneMinusAlphasCumprod = Engine.TensorSqrt(Engine.TensorSubtract(Engine.TensorFullLike(alphasCumprod, one), alphasCumprod)).ToVector();
    }

    #endregion

    #region Initialization

    protected override void InitializeLayers()
    {
        if (!_useNativeMode) return;
        var network = new CSDINetwork<T>(
            _numFeatures, _hiddenDimension, _numResidualLayers, _numHeads, _timeEmbeddingDim, _featureEmbeddingDim, _dropout);
        if (Architecture.Layers is not null && Architecture.Layers.Count > 0)
        {
            network.BindTo(Architecture.Layers);
            Layers.AddRange(Architecture.Layers);
        }
        else
        {
            Layers.AddRange(network.Layers);
        }

        _network = network;
    }

    // A deserialize or clone replaces the layers, so the network takes the current ones before every use.
    private CSDINetwork<T> BoundNetwork()
    {
        var network = _network ?? throw new InvalidOperationException("CSDI has no native network in ONNX mode.");
        network.BindTo(Layers);
        return network;
    }

    /// <inheritdoc/>
    /// <remarks>The layers read channels, step embeddings and side information, which no walk over a chain can tell.</remarks>
    protected override void ResolveLazyLayerShapes()
    {
        if (!_useNativeMode || _network is null || LayerShapesResolved || Layers.Count == 0) return;
        var widths = _network.InputWidths;
        for (int i = 0; i < Layers.Count && i < widths.Count; i++)
            (Layers[i] as LayerBase<T>)?.ResolveShapesOnly(new[] { widths[i] });
        MarkLayerShapesResolved();
    }

    /// <inheritdoc/>
    /// <remarks>CSDI's layers form residual blocks, run once for every diffusion step.</remarks>
    private protected override bool ForwardIsLayerChain => false;

    #endregion

    #region NeuralNetworkBase Overrides

    /// <inheritdoc />
    public override bool SupportsTraining => _useNativeMode;

    /// <inheritdoc />
    protected internal override IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? TrainingOptimizer => _optimizer;

    /// <inheritdoc />
    protected override Tensor<T> PredictCore(Tensor<T> input) => _useNativeMode ? PointForecast(input) : ForecastOnnx(input);

    /// <inheritdoc />
    /// <remarks>
    /// Tashiro et al. 2021, Algorithm 1: every series gets a random diffusion step and noise, and the loss compares the
    /// predicted with the added noise where the target was observed. The draws are made here and travel as the step's
    /// data, so a compiled plan replays each step's own draws.
    /// </remarks>
    protected override IReadOnlyList<Training.TrainingObjective<T>>? DefineTrainingObjectives(Tensor<T> input, Tensor<T> target)
    {
        var window = ReadTrainingWindow(input, target);
        int rows = window.Values.Shape[0];
        var random = TrainingRandom;
        var steps = Enumerable.Range(0, rows).Select(_ => random.Next(_numDiffusionSteps)).ToArray();
        var data = DenoisingStep(window, steps, SeededNoiseTensors.StandardNormal<T>((int[])window.Values._shape.Clone(), random));
        return new[]
        {
            new Training.TrainingObjective<T>(data, DenoisingLoss)
            {
                Parameters = () => Training.TapeTrainingStep<T>.CollectParameters(Layers),
            },
        };
    }

    /// <summary>
    /// Tape-aware forward of the denoiser at the last diffusion step: the predicted noise of the future, in the shape of
    /// the forecast. <see cref="Predict"/> samples instead, which is not a differentiable path to train through.
    /// </summary>
    public override Tensor<T> ForwardForTraining(Tensor<T> input)
    {
        if (!_useNativeMode)
            throw new InvalidOperationException("Training is only supported in native mode.");

        IReadOnlyList<Tensor<T>> data;
        int batch;
        using (new NoGradScope<T>())
        {
            var history = ReadHistory(input, out _, out _);
            batch = history.Values.Shape[0];
            var window = AppendFuture(history, new Tensor<T>(new[] { batch, _numFeatures, PredictionHorizon }), null);
            var random = _seed.HasValue ? RandomHelper.CreateSeededRandom(_seed.Value) : RandomHelper.CreateSecureRandom();
            data = DenoisingStep(
                window, Enumerable.Repeat(_numDiffusionSteps - 1, batch).ToArray(),
                SeededNoiseTensors.StandardNormal<T>((int[])window.Values._shape.Clone(), random));
        }

        return AsForecast(PredictFutureNoise(data), input.Rank);
    }

    /// <summary>
    /// Windows [N, K, W], the history followed by the future: the values on the history's scale (0 where missing), 1 where
    /// the model may see a value, and 1 where the loss counts one.
    /// </summary>
    private readonly struct SeriesWindow
    {
        public SeriesWindow(Tensor<T> values, Tensor<T> seen, Tensor<T> scored)
        {
            Values = values;
            Seen = seen;
            Scored = scored;
        }

        public Tensor<T> Values { get; }

        public Tensor<T> Seen { get; }

        /// <summary>[N, K, H], the future only.</summary>
        public Tensor<T> Scored { get; }
    }

    // The history as [N, K, L], each feature normalized by its own observed mean and deviation, and its 1/0 mask.
    private (Tensor<T> Values, Tensor<T> Seen) ReadHistory(Tensor<T> input, out Vector<T> mean, out Vector<T> std)
    {
        var series = SeparateMissing(AsSeriesBatch(input, _sequenceLength, _numFeatures), out var observed);
        var shape = new[] { series.Shape[0], _numFeatures, _sequenceLength };
        var seen = observed is null ? null : SeriesToRows(observed);
        var rows = NormalizeObservedRows(SeriesToRows(series), seen, out mean, out std);
        return (Engine.Reshape(rows, shape),
            seen is null ? Engine.TensorFullLike(new Tensor<T>(shape), NumOps.One) : Engine.Reshape(seen, shape));
    }

    private SeriesWindow AppendFuture((Tensor<T> Values, Tensor<T> Seen) history, Tensor<T> future, Tensor<T>? scored) => new(
        Engine.TensorConcatenate(new[] { history.Values, future }, 2),
        Engine.TensorConcatenate(new[] { history.Seen, new Tensor<T>((int[])future._shape.Clone()) }, 2),
        scored ?? Engine.TensorFullLike(future, NumOps.One));

    private SeriesWindow ReadTrainingWindow(Tensor<T> input, Tensor<T> target)
    {
        if (target is null) throw new ArgumentNullException(nameof(target));
        using var noGrad = new NoGradScope<T>();
        var history = ReadHistory(input, out var mean, out var std);
        int batch = history.Values.Shape[0], rows = batch * _numFeatures;
        if (target.Length == 0 || target.Length % rows != 0)
            throw new ArgumentException(
                $"CSDI needs whole steps of {_numFeatures} features for each of the {batch} series, but the target is "
                + $"[{string.Join(", ", target._shape)}].", nameof(target));

        // The future on the history's scale: (x - mean) / std, with 0 where the target is missing.
        int horizon = target.Length / rows;
        var future = SeparateMissing(AsSeriesBatch(target, horizon, _numFeatures), out var observed);
        var perRow = new[] { rows, 1 };
        var scaled = Engine.TensorDivide(
            Engine.TensorSubtract(SeriesToRows(future), new Tensor<T>(perRow, mean)), new Tensor<T>(perRow, std));
        var scored = observed is null ? null : SeriesToRows(observed);
        if (scored is not null) scaled = Engine.TensorMultiply(scaled, scored);
        var shape = new[] { batch, _numFeatures, horizon };
        return AppendFuture(history, Engine.Reshape(scaled, shape), scored is null ? null : Engine.Reshape(scored, shape));
    }

    /// <summary>
    /// What the denoiser reads for windows noised at the given steps, one per row, and what it must return: the observed
    /// values, the noisy values of the rest, the mask, the step embedding, the future's noise and the scored positions.
    /// </summary>
    private IReadOnlyList<Tensor<T>> DenoisingStep(SeriesWindow window, int[] steps, Tensor<T> noise)
    {
        using var noGrad = new NoGradScope<T>();
        int rows = window.Values.Shape[0], horizon = window.Scored.Shape[2];
        Tensor<T> PerRow(Vector<T> schedule) =>
            new(new[] { rows, 1, 1 }, new Vector<T>(steps.Select(step => schedule[step]).ToArray()));

        var noisy = Engine.TensorAdd(
            Engine.TensorMultiply(window.Values, PerRow(_sqrtAlphasCumprod)),
            Engine.TensorMultiply(noise, PerRow(_sqrtOneMinusAlphasCumprod)));
        var hidden = Engine.TensorSubtract(Engine.TensorFullLike(window.Seen, NumOps.One), window.Seen);
        var futureNoise = Engine.TensorNarrow(noise, 2, noise.Shape[2] - horizon, horizon).Contiguous();
        return new[]
        {
            Engine.TensorMultiply(window.Values, window.Seen),
            Engine.TensorMultiply(noisy, hidden),
            window.Seen,
            BoundNetwork().StepEmbedding(steps),
            Engine.TensorMultiply(futureNoise, window.Scored),
            window.Scored,
        };
    }

    // The predicted noise of the future, [N, K, H].
    private Tensor<T> PredictFutureNoise(IReadOnlyList<Tensor<T>> data)
    {
        var predicted = BoundNetwork().PredictNoise(Engine, data[0], data[1], data[2], data[3]);
        int horizon = data[5].Shape[2];
        return Engine.TensorNarrow(predicted, 2, predicted.Shape[2] - horizon, horizon).Contiguous();
    }

    private Tensor<T> DenoisingLoss(IReadOnlyList<Tensor<T>> data)
        => LossFunction.ComputeTapeLoss(Engine.TensorMultiply(PredictFutureNoise(data), data[5]), data[4]);

    /// <summary>
    /// The stream training draws its timesteps and noise from: created once per model, seeded from
    /// <see cref="ModelOptions.Seed"/> when one is set, secure otherwise. One stream for the model's life still draws a
    /// fresh (t, epsilon) every step, so this does not fix training at one noise level (the concern CCDM documents for
    /// re-seeding per call); it makes a seeded model's training reproducible. It replaced a fresh secure generator per
    /// step, which ignored the configured seed while the sampler honoured it.
    /// </summary>
    private Random TrainingRandom => _trainingRandom ??= _seed.HasValue
        ? RandomHelper.CreateSeededRandom(_seed.Value)
        : RandomHelper.CreateSecureRandom();

    private Random? _trainingRandom;

    #region ITrainingObjectiveProvider

    /// <summary>
    /// CSDI learns by denoising score matching (Tashiro et al. 2021): <see cref="Train"/> minimizes the noise-prediction
    /// error at one random diffusion step per call, and <see cref="Predict"/> runs the reverse sampler on top of it.
    /// </summary>
    TrainingObjectiveKind ITrainingObjectiveProvider<T>.TrainingObjectiveKind =>
        TrainingObjectiveKind.DiffusionDenoising;

    /// <summary>The supplied target is the x_0 the denoiser learns to recover.</summary>
    Tensor<T> ITrainingObjectiveProvider<T>.ResolveTrainingTarget(Tensor<T> input, Tensor<T> proposedTarget)
        => proposedTarget;

    /// <summary>
    /// The noise-prediction loss over the shared fixed (timestep, noise) quadrature of
    /// <see cref="TimeSeriesFoundationModelBase{T}.BuildDeterministicDenoisingBatch"/>, through the same denoiser
    /// and the configured loss function as the training step. A training step reports the loss at a
    /// single random timestep, so two of them cannot show a trend; this returns the same value for the same parameters.
    /// Runs in inference mode under a no-gradient scope and changes nothing.
    /// </summary>
    T ITrainingObjectiveProvider<T>.EvaluateTrainingObjective(Tensor<T> input, Tensor<T> target)
    {
        if (!_useNativeMode)
            throw new InvalidOperationException("The training objective is only defined in native mode.");
        if (target.Length == 0) return NumOps.Zero;

        bool wasTraining = IsTrainingMode;
        SetTrainingMode(false);
        try
        {
            using var noGrad = new NoGradScope<T>();
            var window = ReadTrainingWindow(input, target);
            int batch = window.Values.Shape[0], horizon = window.Scored.Shape[2];

            // Every series at every step of the grid. Only the steps and the noise come from the shared batch.
            var (_, noise, timesteps) = BuildDeterministicDenoisingBatch(
                target, target.Length, _numDiffusionSteps, _sqrtAlphasCumprod, _sqrtOneMinusAlphasCumprod);
            int rows = timesteps.Length;
            Tensor<T> Repeat(Tensor<T> x) => Engine.TensorConcatenate(Enumerable.Repeat(x, rows).ToArray(), 0);
            var windows = new SeriesWindow(Repeat(window.Values), Repeat(window.Seen), Repeat(window.Scored));
            var futureNoise = Engine.Reshape(noise, new[] { rows * batch, _numFeatures, horizon });
            var allNoise = Engine.TensorConcatenate(
                new[] { new Tensor<T>(new[] { rows * batch, _numFeatures, _sequenceLength }), futureNoise }, 2);
            var steps = timesteps.SelectMany(step => Enumerable.Repeat(step, batch)).ToArray();
            return DenoisingLoss(DenoisingStep(windows, steps, allNoise)).ToVector()[0];
        }
        finally
        {
            SetTrainingMode(wasTraining);
        }
    }

    #endregion

    // UpdateParameters was an empty override, silently dropping every restore. The base
    // distributes the vector over the declared enumeration.
    /// <inheritdoc />
    public override ModelMetadata<T> GetModelMetadata() => new()
    {
        AdditionalInfo = new Dictionary<string, object>
        {
            { "NetworkType", "CSDI" }, { "SequenceLength", _sequenceLength },
            { "NumFeatures", _numFeatures }, { "HiddenDimension", _hiddenDimension },
            { "NumHeads", _numHeads }, { "TimeEmbeddingDim", _timeEmbeddingDim },
            { "FeatureEmbeddingDim", _featureEmbeddingDim }, { "NumDiffusionSteps", _numDiffusionSteps }, { "UseNativeMode", _useNativeMode }
        },
        ModelDataProvider = () => _useNativeMode ? this.Serialize() : Array.Empty<byte>()
    };





    #endregion

    #region IForecastingModel Implementation

    /// <inheritdoc />
    protected override Tensor<T> ForecastCore(Tensor<T> historicalData, double[]? quantiles)
    {
        if (quantiles is not { Length: > 0 })
            return _useNativeMode ? PointForecast(historicalData) : ForecastOnnx(historicalData);

        if (!_useNativeMode)
            throw new NotSupportedException(
                "An ONNX CSDI does not support quantile forecasting: only its point forecast is read. Use the native model.");
        ForecastQuantiles<T>.ValidateLevels(quantiles);
        return ForecastRows(historicalData, series =>
        {
            // [K, H, S] paths to [1, H, K x levels], the levels running fastest.
            var perFeature = ForecastQuantiles<T>.OfSamples(SamplePaths(series), quantiles);
            var perStep = Engine.TensorPermute(perFeature, new[] { 1, 0, 2 }).Contiguous();
            return Engine.Reshape(perStep, new[] { 1, PredictionHorizon, _numFeatures * quantiles.Length });
        });
    }

    /// <inheritdoc />
    public override Tensor<T> AutoregressiveForecast(Tensor<T> input, int steps)
    {
        // A window's steps are forecast at once; a longer forecast reads its own earlier steps as history.
        var predictions = new List<Tensor<T>>();
        var current = AsSeriesBatch(input, _sequenceLength, _numFeatures);
        int remaining = steps;
        while (remaining > 0)
        {
            var prediction = Forecast(current, null);
            predictions.Add(prediction);
            int used = Math.Min(PredictionHorizon, remaining);
            remaining -= used;
            if (remaining > 0) current = ShiftInputWithPredictions(current, prediction, used);
        }

        return ConcatenatePredictions(predictions, steps);
    }

    /// <inheritdoc />
    public override Dictionary<string, T> Evaluate(Tensor<T> predictions, Tensor<T> actuals)
    {
        var (mse, mae, count) = MeanSquaredAndAbsoluteError(predictions, actuals);

        return new Dictionary<string, T> { ["MSE"] = mse, ["MAE"] = mae, ["RMSE"] = NumOps.Sqrt(mse) };
    }

    /// <inheritdoc/>
    public override Tensor<T> ApplyInstanceNormalization(Tensor<T> input)
        => NormalizePerInstanceFeatureOnTape(
            AsSeriesBatch(input, _sequenceLength, _numFeatures), _numFeatures, DefaultRevInEpsilon, out _, out _);

    /// <inheritdoc />
    public override Dictionary<string, T> GetFinancialMetrics()
    {
        T lastLoss = LastLoss is not null ? LastLoss : NumOps.Zero;
        return new Dictionary<string, T> { ["SequenceLength"] = NumOps.FromDouble(_sequenceLength), ["NumFeatures"] = NumOps.FromDouble(_numFeatures), ["HiddenDimension"] = NumOps.FromDouble(_hiddenDimension), ["LastLoss"] = lastLoss };
    }

    #endregion

    #region Forward/Backward Pass

    /// <summary>Attention weights held at once, at most, while sampling; more paths than fit are drawn in turns.</summary>
    private const long MaxAttentionCells = 1L << 25;

    // One forecast per series. Each draws its noise from a stream of its own, so a row of a batch gets the forecast it
    // gets alone.
    private Tensor<T> ForecastRows(Tensor<T> input, Func<Tensor<T>, Tensor<T>> forecastOne)
        => PredictEachRow(AsSeriesBatch(input, _sequenceLength, _numFeatures), forecastOne);

    /// <summary>The median of the sampled paths, the paper's point forecast.</summary>
    private Tensor<T> PointForecast(Tensor<T> input)
    {
        var forecast = ForecastRows(input, series =>
        {
            int horizon = PredictionHorizon, cells = _numFeatures * horizon;
            var paths = SamplePaths(series);
            int samples = paths.Shape[2];
            var bySample = Engine.TensorPermute(Engine.Reshape(paths, new[] { cells, samples }), new[] { 1, 0 }).Contiguous();
            return RowsToSeries(
                Engine.Reshape(MedianAcrossSamples(bySample, samples, cells), new[] { _numFeatures, horizon }), _numFeatures);
        });
        return ShapeLike(forecast, input.Rank);
    }

    // [N, K, H] as the forecast of an input of the given rank.
    private Tensor<T> AsForecast(Tensor<T> rows, int inputRank) => ShapeLike(
        RowsToSeries(Engine.Reshape(rows, new[] { rows.Shape[0] * _numFeatures, rows.Shape[2] }), _numFeatures), inputRank);

    // [N, H, K], without the feature axis for one feature and without the batch axis for a flat window of it.
    private Tensor<T> ShapeLike(Tensor<T> forecast, int inputRank)
    {
        if (_numFeatures > 1) return forecast;
        int rows = forecast.Shape[0], horizon = forecast.Shape[1];
        return Engine.Reshape(forecast, inputRank == 1 && rows == 1 ? new[] { horizon } : new[] { rows, horizon });
    }

    /// <summary>
    /// Draws the configured number of paths of one series by reverse diffusion (Algorithm 2): the future and any missing
    /// history start as noise and are denoised together, always beside the observed values. Returns [K, H, S] on the
    /// series' own scale.
    /// </summary>
    /// <remarks>The paths of one turn form a batch, so every diffusion step is one pass of the network.</remarks>
    private Tensor<T> SamplePaths(Tensor<T> series)
    {
        using var noGrad = new NoGradScope<T>();
        var history = ReadHistory(series, out var mean, out var std);
        int horizon = PredictionHorizon, length = _sequenceLength + horizon;
        var window = AppendFuture(history, new Tensor<T>(new[] { 1, _numFeatures, horizon }), null);
        var known = Engine.TensorMultiply(window.Values, window.Seen);
        var hidden = Engine.TensorSubtract(Engine.TensorFullLike(window.Seen, NumOps.One), window.Seen);

        // x_(t-1) = (x_t - (1 - alpha_t) / sqrt(1 - alpha-bar_t) eps) / sqrt(alpha_t) + sigma_t z, with
        // sigma_t^2 = (1 - alpha-bar_(t-1)) / (1 - alpha-bar_t) beta_t.
        double[] beta = ToDoubles(_betas), alphaBar = ToDoubles(_alphasCumprod);
        T[] PerStep(Func<int, double> value) =>
            Enumerable.Range(0, _numDiffusionSteps).Select(t => NumOps.FromDouble(value(t))).ToArray();
        var noiseWeight = PerStep(t => beta[t] / Math.Sqrt(1 - alphaBar[t]));
        var scale = PerStep(t => 1 / Math.Sqrt(1 - beta[t]));
        var sigma = PerStep(t => t == 0 ? 0 : Math.Sqrt((1 - alphaBar[t - 1]) / (1 - alphaBar[t]) * beta[t]));

        var random = _seed.HasValue ? RandomHelper.CreateSeededRandom(_seed.Value) : RandomHelper.CreateSecureRandom();
        var network = BoundNetwork();
        long cellsPerPath = (long)_numHeads * _numFeatures * length * Math.Max(length, _numFeatures);
        int perTurn = (int)Math.Max(1, Math.Min(_numSamples, MaxAttentionCells / cellsPerPath));

        var turns = new List<Tensor<T>>();
        for (int drawn = 0; drawn < _numSamples; drawn += perTurn)
        {
            var shape = new[] { Math.Min(perTurn, _numSamples - drawn), _numFeatures, length };
            var hiddenRows = Engine.TensorBroadcastTo(hidden, shape).Contiguous();
            var x = SeededNoiseTensors.StandardNormal<T>(shape, random);
            for (int t = _numDiffusionSteps - 1; t >= 0; t--)
            {
                var noise = network.PredictNoise(
                    Engine, known, Engine.TensorMultiply(x, hiddenRows), window.Seen, network.StepEmbedding(new[] { t }));
                x = Engine.TensorMultiplyScalar(
                    Engine.TensorSubtract(x, Engine.TensorMultiplyScalar(noise, noiseWeight[t])), scale[t]);
                if (t > 0)
                    x = Engine.TensorAdd(
                        x, Engine.TensorMultiplyScalar(SeededNoiseTensors.StandardNormal<T>(shape, random), sigma[t]));
            }

            turns.Add(Engine.TensorNarrow(x, 2, _sequenceLength, horizon).Contiguous());
        }

        var paths = turns.Count == 1 ? turns[0] : Engine.TensorConcatenate(turns.ToArray(), 0);
        var byFeature = Engine.Reshape(
            Engine.TensorPermute(paths, new[] { 1, 2, 0 }).Contiguous(), new[] { _numFeatures, horizon * _numSamples });
        return Engine.Reshape(DenormalizeInstance(byFeature, mean, std), new[] { _numFeatures, horizon, _numSamples });
    }

    private double[] ToDoubles(Vector<T> values) => values.ToArray().Select(value => NumOps.ToDouble(value)).ToArray();

    /// <summary>
    /// Per-position median over the sample axis - the paper's deterministic estimate. The same
    /// sample set is what its 5% and 95% prediction intervals come from.
    /// </summary>
    private Tensor<T> MedianAcrossSamples(Tensor<T> paths, int samples, int outputLen)
    {
        // paths holds samples rows of outputLen values; sort each column and take its middle.
        using var noGrad = new NoGradScope<T>();
        var flat = Engine.Reshape(paths, new[] { paths.Length });
        var grid = Engine.Reshape(Engine.TensorNarrow(flat, 0, 0, samples * outputLen), new[] { samples, outputLen });
        if (Engine.TensorCountNonzero(Engine.TensorIsNan(grid)) > 0)
        {
            // NaN compares equal to everything under the reference comparer, so where it lands (and
            // which value becomes the median) depends on the comparison sort itself. Run that exact
            // sort for every column so NaN is placed precisely where it always was.
            var result = new Tensor<T>(new[] { outputLen });
            var column = new T[samples];
            for (int i = 0; i < outputLen; i++)
            {
                for (int s = 0; s < samples; s++) column[s] = paths[s * outputLen + i];
                Array.Sort(column, (a, b) => NumOps.LessThan(a, b) ? -1 : NumOps.LessThan(b, a) ? 1 : 0);
                result[i] = (samples % 2) == 1
                    ? column[samples / 2]
                    : NumOps.Divide(NumOps.Add(column[samples / 2 - 1], column[samples / 2]), NumOps.FromDouble(2.0));
            }

            return result;
        }

        var sorted = Engine.TensorSort(grid, 0, false).Values;
        var upper = Engine.Reshape(Engine.TensorNarrow(sorted, 0, samples / 2, 1), new[] { outputLen });
        if ((samples % 2) == 1)
        {
            return upper;
        }

        var lower = Engine.Reshape(Engine.TensorNarrow(sorted, 0, samples / 2 - 1, 1), new[] { outputLen });
        return Engine.TensorDivideScalar(Engine.TensorAdd(lower, upper), NumOps.FromDouble(2.0));
    }

    /// <inheritdoc />
    protected override Tensor<T> ForecastOnnx(Tensor<T> input)
    {
        if (OnnxSession == null) throw new InvalidOperationException("ONNX session is not initialized.");
        int batchSize = input.Rank > 1 ? input.Shape[0] : 1; int seqLen = input.Rank > 1 ? input.Shape[1] : input.Length; int features = input.Rank > 2 ? input.Shape[2] : 1;
        var inputData = new float[batchSize * seqLen * features];
        NumOps.ToFloatSpan(input.AsSpan().Slice(0, Math.Min(input.Length, inputData.Length)), inputData.AsSpan(0, Math.Min(input.Length, inputData.Length)));
        var inputTensor = new OnnxTensors.DenseTensor<float>(inputData, new[] { batchSize, seqLen, features });
        string inputName = OnnxSession.InputMetadata.Keys.FirstOrDefault() ?? "input";
        var inputs = new List<NamedOnnxValue> { NamedOnnxValue.CreateFromTensor(inputName, inputTensor) };
        using var results = OnnxSession.Run(inputs);
        var outputTensor = results.First().AsTensor<float>();
        var outputShape = outputTensor.Dimensions.ToArray();
        var output = new Tensor<T>(outputShape);
        int totalElements = 1; foreach (var dim in outputShape) totalElements *= dim;
        NumOps.FromFloatSpan(outputTensor.ToDenseTensor().Buffer.Span.Slice(0, Math.Min(totalElements, output.Length)), output.Data.Span.Slice(0, Math.Min(totalElements, output.Length)));
        return output;
    }

    #endregion
}
