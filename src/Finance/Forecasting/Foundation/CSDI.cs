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
    // The denoising network; its layers are this model's Layers, bound by position before every forward.
    private CSDINetwork<T>? _network;
    private ILayer<T>? _inputProjection;
    private readonly List<ILayer<T>> _residualLayers = [];
    private ILayer<T>? _outputProjection;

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
    public override bool IsChannelIndependent => false;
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
        _sequenceLength = options.SequenceLength;
        _numFeatures = options.NumFeatures;
        _hiddenDimension = options.HiddenDimension;
        _numResidualLayers = options.NumResidualLayers;
        _numDiffusionSteps = options.NumDiffusionSteps;
        _numHeads = options.NumHeads;
        _timeEmbeddingDim = options.TimeEmbeddingDim;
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
        using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        var betas = DiffusionBetaSchedules.Compute<T>(_betaSchedule, _betaStart, _betaEnd, _numDiffusionSteps);
        var alphas = Engine.TensorSubtract(Engine.TensorFullLike(betas, one), betas);
        var alphasCumprod = Engine.TensorCumProd(alphas, 0);
        _betas = betas.ToVector();
        _alphas = alphas.ToVector();
        _alphasCumprod = alphasCumprod.ToVector();
        _sqrtAlphasCumprod = Engine.TensorSqrt(alphasCumprod).ToVector();
        _sqrtOneMinusAlphasCumprod = Engine.TensorSqrt(Engine.TensorSubtract(Engine.TensorFullLike(alphasCumprod, one), alphasCumprod)).ToVector();
    }

    private T SampleStandardNormal(Random rand)
    {
        return NumOps.FromDouble(SeededNoiseTensors.NextStandardNormal(rand));
    }

    #endregion

    #region Initialization

    /// <summary>
    /// Publishes the denoising network through Layers. Caller-supplied layers are bound to the same roles by position; the
    /// forward is not a sequential chain, so a list that does not match the layout is refused.
    /// </summary>
    protected override void InitializeLayers()
    {
        if (!_useNativeMode) return;
        var network = new CSDINetwork<T>(
            _numFeatures, _hiddenDimension, _numResidualLayers, _numHeads, _timeEmbeddingDim, _options.FeatureEmbeddingDim, _dropout);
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
        ExtractLayerReferences();
    }

    private CSDINetwork<T> BoundNetwork()
    {
        var network = _network ?? throw new InvalidOperationException("CSDI has no native network in ONNX mode.");
        network.BindTo(Layers);
        return network;
    }

    private bool _lazyShapesProbed;

    // True while the probe runs: toggling training mode builds the parameter layout, which calls back here.
    private bool _lazyShapesProbing;

    /// <inheritdoc/>
    /// <remarks>The denoiser is not a sequential chain, so shapes resolve through one forward on a zero window.</remarks>
    protected override void ResolveLazyLayerShapes()
    {
        if (!_useNativeMode || _lazyShapesProbed || _lazyShapesProbing) return;
        _lazyShapesProbing = true;
        bool wasTraining = IsTrainingMode;
        try
        {
            if (wasTraining) SetTrainingMode(false);
            using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
            _ = ForwardForTraining(new Tensor<T>(new[] { 1, _sequenceLength, _numFeatures }));
            _lazyShapesProbed = true;
        }
        finally
        {
            try
            {
                if (wasTraining) SetTrainingMode(true);
            }
            finally
            {
                _lazyShapesProbing = false;
            }
        }
    }

    /// <summary>
    /// The denoiser on the windows of <paramref name="input"/> with a zero x_t at the middle diffusion step, <c>[B, SequenceLength]</c>.
    /// Training does not run through here: it denoises the noised targets (see <see cref="TryApplyLearningRule"/>).
    /// </summary>
    public override Tensor<T> ForwardForTraining(Tensor<T> input)
    {
        if (!_useNativeMode)
            throw new InvalidOperationException("Training is only supported in native mode.");
        MarkTrainingForwardOutsideOwnStep();
        int examples = input.Rank >= 3 || IsCompactWindowBatch(input) || (_numFeatures == 1 && input.Rank == 2 && input.Shape[1] > 1)
            ? input.Shape[0]
            : 1;
        var history = NormalizedHistory(input, examples, out _, out _);
        var steps = Enumerable.Repeat(_numDiffusionSteps / 2, examples).ToArray();
        return BoundNetwork().PredictNoise(
            Engine, new Tensor<T>(new[] { examples, _sequenceLength }), history, DiffusionTimestepEmbeddings(steps));
    }

    /// <inheritdoc/>
    /// <remarks>
    /// The layers are not a sequential chain, so the base's fold over Layers would feed them each other's output. One
    /// forward runs every layer in the order the model uses it, and that is what is recorded.
    /// </remarks>
    public override Dictionary<string, Tensor<T>> GetNamedLayerActivations(Tensor<T> input)
    {
        if (input is null) throw new ArgumentNullException(nameof(input));
        var activations = new Dictionary<string, Tensor<T>>();
        if (!_useNativeMode) return activations;

        using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        using var trace = new AiDotNet.NeuralNetworks.Graph.LayerForwardObserver<T>();
        _ = ForwardForTraining(input);
        foreach (var (layer, _, output) in trace.Calls)
        {
            if (output is null) continue;
            int index = Layers.IndexOf(layer);
            if (index < 0) continue;
            activations[$"Layer_{index}_{layer.GetType().Name}"] = output.Clone();
        }

        return activations;
    }

    /// <summary>
    /// The windows as <c>[examples, features, steps]</c>, every series of every window at zero mean and unit variance, and
    /// the statistics <c>[examples, 1]</c> of the first feature, the one that is forecast.
    /// </summary>
    private Tensor<T> NormalizedHistory(Tensor<T> input, int examples, out Tensor<T> mean, out Tensor<T> std)
    {
        int steps = examples < 1 ? 0 : input.Length / (examples * _numFeatures);
        if (steps < 1 || input.Length != examples * steps * _numFeatures)
            throw new ArgumentException(
                $"CSDI reads windows of time steps with {_numFeatures} features each; got [{string.Join(", ", input.Shape.ToArray())}].",
                nameof(input));
        var series = _numFeatures == 1
            ? Engine.Reshape(input, new[] { examples, steps })
            : Engine.Reshape(
                Engine.TensorPermute(Engine.Reshape(input, new[] { examples, steps, _numFeatures }), new[] { 0, 2, 1 }),
                new[] { examples * _numFeatures, steps });
        var normalized = NormalizeInstanceReversibly(series, out mean, out std);
        if (_numFeatures > 1)
        {
            var perSeries = new[] { examples, _numFeatures };
            mean = Engine.TensorNarrow(Engine.Reshape(mean, perSeries), 1, 0, 1).Contiguous();
            std = Engine.TensorNarrow(Engine.Reshape(std, perSeries), 1, 0, 1).Contiguous();
        }

        return Engine.Reshape(normalized, new[] { examples, _numFeatures, steps });
    }

    // 2: the published network. 1: a chain of dense layers that reads the step embedding. 0: the same with one sine value per step.
    private const int DenoiserLayoutVersion = 2;

    /// <inheritdoc/>
    protected override void RegisterState(ModelStateRegistry<T> state)
    {
        base.RegisterState(state);
        if (!_useNativeMode) return;
        state.DeclareLayoutVersion("CSDI.$denoiserLayout", DenoiserLayoutVersion, _ => { });
        state.RefuseLayoutsBelow("CSDI.$denoiserLayout", DenoiserLayoutVersion, _ =>
            "This CSDI was saved by an older version, whose denoiser was a chain of dense layers instead of the published network "
            + "with attention over time and over the features. These weights cannot be carried over. Train the model again.");
    }

    // The generated copy, rebind and state code of earlier releases names these three groups; the forward uses _network.
    private void ExtractLayerReferences()
    {
        int idx = 0;
        if (idx < Layers.Count)
            _inputProjection = Layers[idx++];
        _residualLayers.Clear();
        while (idx < Layers.Count - 1)
            _residualLayers.Add(Layers[idx++]);
        if (idx < Layers.Count)
            _outputProjection = Layers[idx++];
    }

    #endregion

    #region NeuralNetworkBase Overrides

    /// <inheritdoc />
    public override bool SupportsTraining => _useNativeMode;

    /// <inheritdoc />
    public override InputContractManifest GetInputContract(int[]? inputShape = null)
        => WindowBatchContract(inputShape, _useNativeMode);

    /// <inheritdoc />
    // The native core draws the paths of ONE series, so a batch of windows is predicted row by row: each row's forecast is
    // the one that window gets alone. An ONNX graph gets the whole batch, as before: it declares its own batch axis.
    protected override Tensor<T> PredictCore(Tensor<T> input)
        => _useNativeMode ? PredictEachRow(AsWindowBatch(input), ForwardNative) : ForecastOnnx(input);

    /// <summary>
    /// Univariate windows stacked as <c>[B, L]</c>, given the <c>[B, L, 1]</c> layout the per-row forecast splits. Any
    /// other input is returned as it is.
    /// </summary>
    private Tensor<T> AsWindowBatch(Tensor<T> input)
        => IsCompactWindowBatch(input)
            ? Engine.Reshape(input, new[] { input.Shape[0], input.Shape[1], 1 })
            : input;

    private bool IsCompactWindowBatch(Tensor<T> input)
        => _numFeatures == 1 && input.Rank == 2 && input.Shape[1] == _sequenceLength;

    /// <summary>
    /// The number of examples in a training call: the leading dimension when both the windows (<c>[B, L]</c> of a
    /// univariate series, or <c>[B, L, F]</c>) and the targets carry it, otherwise one series.
    /// </summary>
    private int CountTrainingExamples(Tensor<T> input, Tensor<T> target)
    {
        bool batchedInput = input.Rank >= 3 || IsCompactWindowBatch(input);
        return batchedInput && target.Rank >= 2 && input.Shape[0] > 1 && input.Shape[0] == target.Shape[0]
            ? input.Shape[0]
            : 1;
    }

    /// <inheritdoc />
    protected override bool TryApplyLearningRule(Tensor<T> input, Tensor<T> target)
    {
        if (!_useNativeMode)
            throw new InvalidOperationException("Training is only supported in native mode.");

        // CSDI-specific training: denoising-score-matching objective.
        // The original delegation to base.Train routed through
        // ForwardNative — which is the REVERSE-diffusion sampler (start
        // from noise, iteratively denoise). Training that against the
        // clean target is a category error: it supervises the sampler's
        // random noise output against target values instead of teaching
        // the denoiser to predict the noise that was added.
        //
        // Correct DDPM training loop:
        //   1. Sample timestep t ~ Uniform[0, T)
        //   2. Sample noise ε ~ N(0, I) with the same shape as target
        //   3. Form noised x_t = sqrt(α̅_t) * target + sqrt(1-α̅_t) * ε
        //   4. Predict ε_pred = denoiser(x_t, conditioning, t)
        //   5. Loss = MSE(ε_pred, ε)
        // All of steps 3-5 go through Engine ops so the tape records
        // the whole pipeline back into _inputProjection, the residual
        // stack, and _outputProjection.

        var loss = LossFunction;

        // One draw of (t, epsilon) feeds whichever path runs below. Hoisting it out of the
        // fused branch is what lets the eager path reuse DenoiserForwardFromSlots, so the two
        // paths share ONE denoiser graph instead of two hand-written ones that can drift
        // apart. Null means a degenerate (zero-length) target, so there is nothing to train.
        var slots = BuildCsdiSlots(input, target);
        if (slots is null)
            return true;

        // Every training entry point on the base puts the layers in training mode for the
        // duration of the step. This override is a training entry point too, and without
        // the call the residual stack's DropoutLayer stayed in inference mode for the whole
        // of training, so the configured DropoutRate (0.1 by default, the rate Tashiro et
        // al. 2021 report) was silently inert and the model trained an architecture the
        // caller never asked for.
        // Route through TrainDeclaredObjective so the step packs the fresh (t, epsilon) slot
        // draw onto the base's per-optimizer fused session AND publishes real parameter
        // gradients via ScatterFusedGradients / PublishEagerFallbackGradients on both the
        // compiled fused plan and any eager fallback.
        SetTrainingMode(true);
        try
        {
            TrainDeclaredObjective(new AiDotNet.Training.TrainingObjective<T>(
                slots,
                s => loss.ComputeTapeLoss(DenoiserForwardFromSlots(s), s[1]))
            {
                Optimizer = _optimizer,
                Parameters = CollectModelTrainableTensors,
            });
        }
        finally
        {
            SetTrainingMode(false);
        }

        return true;
    }

    /// <summary>
    /// The stream training draws its timesteps and noise from: created once per model, seeded from
    /// <see cref="ModelOptions.Seed"/> when one is set, secure otherwise. One stream for the model's life still draws a
    /// fresh (t, epsilon) every step, so this does not fix training at one noise level (the concern CCDM documents for
    /// re-seeding per call); it makes a seeded model's training reproducible. It replaced a fresh secure generator per
    /// step, which ignored the configured seed while the sampler honoured it.
    /// </summary>
    private Random TrainingRandom => _trainingRandom ??= (_seed ?? UsedSeed) is int seed
        ? RandomHelper.CreateSeededRandom(seed)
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
    /// <see cref="TimeSeriesFoundationModelBase{T}.BuildDeterministicDenoisingBatch"/>, through the same slots and
    /// denoiser graph the training step uses and the configured loss function. A training step reports the loss at a
    /// single random timestep, so two of them cannot show a trend; this returns the same value for the same parameters.
    /// Runs in inference mode under a no-gradient scope and changes nothing.
    /// </summary>
    T ITrainingObjectiveProvider<T>.EvaluateTrainingObjective(Tensor<T> input, Tensor<T> target)
    {
        if (!_useNativeMode)
            throw new InvalidOperationException("The training objective is only defined in native mode.");
        int targetLen = target.Length;
        if (targetLen <= 0) return NumOps.Zero;
        int examples = CountTrainingExamples(input, target);

        // The schedule ComputeNoiseSchedule already holds; only the timesteps and noise are taken from the batch.
        var (_, noise, timesteps) = BuildDeterministicDenoisingBatch(
            target, targetLen, _numDiffusionSteps, _sqrtAlphasCumprod, _sqrtOneMinusAlphasCumprod);

        bool wasTraining = IsTrainingMode;
        SetTrainingMode(false);
        try
        {
            using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
            double total = 0;
            for (int row = 0; row < timesteps.Length; row++)
            {
                var epsilon = new Tensor<T>(target._shape);
                for (int i = 0; i < targetLen; i++) epsilon.Data.Span[i] = noise.Data.Span[row * targetLen + i];
                var stepOfEachExample = new int[examples];
                for (int e = 0; e < examples; e++) stepOfEachExample[e] = timesteps[row];
                var slots = BuildCsdiSlots(input, target, stepOfEachExample, epsilon);
                total += NumOps.ToDouble(LossFunction.ComputeTapeLoss(DenoiserForwardFromSlots(slots), slots[1])[0]);
            }

            return NumOps.FromDouble(total / timesteps.Length);
        }
        finally
        {
            SetTrainingMode(wasTraining);
        }
    }

    #endregion
    /// <summary>
    /// Assembles the persistent-slot data for the MultiSlotFusedStep wire-up:
    /// samples (t, ε) host-side then packs everything the compiled forward
    /// needs as tensor slots, one row per example of the batch (Tashiro et al. 2021 draw a
    /// timestep per example). Slot layout:
    /// <list type="bullet">
    /// <item><description>[0] target — the clean values to denoise (Ho 2020 x_0), shape [B, H].</description></item>
    /// <item><description>[1] ε_true — freshly-sampled Gaussian noise, shape [B, H].</description></item>
    /// <item><description>[2] sqrtAlphaBar — cumulative α scaling at each example's t, shape [B, 1].</description></item>
    /// <item><description>[3] sqrtOneMinusAlphaBar — noise scaling at t, shape [B, 1].</description></item>
    /// <item><description>[4] step — the sinusoidal embedding of each example's timestep, shape [B, DiffusionTimestepEmbeddingDim].</description></item>
    /// <item><description>[5] conditioned — the observed windows, each series RevIN-normalized on its own, shape [B, features, seqLen].</description></item>
    /// </list>
    /// Returns null when the target is degenerate (zero length) so the caller
    /// falls back to eager training.
    /// </summary>
    private IReadOnlyList<Tensor<T>>? BuildCsdiSlots(Tensor<T> input, Tensor<T> target)
    {
        int targetLen = target.Length;
        if (targetLen <= 0) return null;

        var rand = TrainingRandom;
        var timesteps = new int[CountTrainingExamples(input, target)];
        for (int e = 0; e < timesteps.Length; e++) timesteps[e] = rand.Next(_numDiffusionSteps);
        var noiseData = new T[targetLen];
        for (int i = 0; i < targetLen; i++) noiseData[i] = SampleStandardNormal(rand);
        return BuildCsdiSlots(input, target, timesteps, new Tensor<T>(target._shape, new Vector<T>(noiseData)));
    }

    /// <summary>
    /// The slot tuple with example e at diffusion step <c>timesteps[e]</c> and with noise <paramref name="epsilonTrue"/>.
    /// The training step (a random draw) and the declared training objective (a fixed quadrature) both build their slots
    /// here, so they feed one denoiser graph.
    /// </summary>
    private IReadOnlyList<Tensor<T>> BuildCsdiSlots(Tensor<T> input, Tensor<T> target, int[] timesteps, Tensor<T> epsilonTrue)
    {
        int examples = timesteps.Length;
        var perExample = new[] { examples, 1 };
        var stepIndex = new Tensor<int>(new[] { examples }, new Vector<int>(timesteps));
        var sqrtAlphaBarT = Engine.Reshape(
            Engine.TensorIndexSelect(Tensor<T>.FromVector(_sqrtAlphasCumprod), stepIndex, 0), perExample);
        var sqrtOneMinusT = Engine.Reshape(
            Engine.TensorIndexSelect(Tensor<T>.FromVector(_sqrtOneMinusAlphasCumprod), stepIndex, 0), perExample);
        // The network projects the step embedding with two learned layers. The step used to
        // be the one value sin(2 pi t / (T - 1)), about 0 at the first, the middle and the last step alike.
        var stepEmbedding = DiffusionTimestepEmbeddings(timesteps);

        // Each window is scaled to zero mean and unit variance and its target with that window's statistics, so the
        // denoiser learns the normalized values the sampler produces (and ForwardNative maps back).
        var conditioned = NormalizedHistory(input, examples, out var windowMean, out var windowStd);
        var targetRows = new[] { examples, target.Length / examples };
        if (targetRows[1] * examples != target.Length)
            throw new ArgumentException(
                $"CSDI forecasts the first feature of each of the {examples} windows; got a target of {target.Length} values.",
                nameof(target));
        var normalizedTarget = Engine.TensorDivide(
            Engine.TensorSubtract(Engine.Reshape(target, targetRows), windowMean), windowStd);
        return new[] { normalizedTarget, Engine.Reshape(epsilonTrue, targetRows), sqrtAlphaBarT, sqrtOneMinusT, stepEmbedding, conditioned };
    }

    /// <summary>
    /// Fused-path denoiser forward: reads the slot tuple from
    /// <see cref="BuildCsdiSlots"/>, builds x_t via traceable engine
    /// arithmetic (no <c>.Data.Span</c> pack — the previous inline
    /// implementation froze the trace batch's x_t into the compiled plan),
    /// and runs the denoising network on it. Returns predicted noise aligned
    /// with the noise slot's shape.
    /// </summary>
    private Tensor<T> DenoiserForwardFromSlots(IReadOnlyList<Tensor<T>> slots)
    {
        var target = slots[0];
        var epsilonTrue = slots[1];
        var sqrtAlphaBarT = slots[2];
        var sqrtOneMinusT = slots[3];
        var stepEmbedding = slots[4];
        var conditioned = slots[5];

        // x_t = sqrt(α̅_t) * target + sqrt(1-α̅_t) * ε. The two factors are multiplied in as tensors: read as numbers
        // here, a compiled step would keep the first step's noise level for every later one.
        var scaledTarget = Engine.TensorMultiply(target, sqrtAlphaBarT);
        var scaledNoise = Engine.TensorMultiply(epsilonTrue, sqrtOneMinusT);
        var xt = Engine.TensorAdd(scaledTarget, scaledNoise);

        return BoundNetwork().PredictNoise(Engine, xt, conditioned, stepEmbedding);
    }

    // UpdateParameters was an empty override, silently dropping every restore. The base
    // distributes the vector over the declared enumeration.
    /// <inheritdoc />
    public override ModelMetadata<T> GetModelMetadata() => new()
    {
        AdditionalInfo = new Dictionary<string, object>
        {
            { "NetworkType", "CSDI" }, { "SequenceLength", _sequenceLength },
            { "NumFeatures", _numFeatures }, { "HiddenDimension", _hiddenDimension },
            { "NumDiffusionSteps", _numDiffusionSteps }, { "UseNativeMode", _useNativeMode }
        },
        ModelDataProvider = () => _useNativeMode ? this.Serialize() : Array.Empty<byte>()
    };





    #endregion

    #region IForecastingModel Implementation

    /// <inheritdoc />
    protected override Tensor<T> ForecastCore(Tensor<T> historicalData, double[]? quantiles)
    {
        // The native core treats its input as ONE series, so a [B, L, F] batch is forecast row by row: one forecast
        // per row, each equal to that row's forecast alone (#3004 item 5).
        if (_useNativeMode && AsWindowBatch(historicalData) is { Rank: 3 } windows && windows.Shape[0] > 1)
            return PredictEachRow(windows, row => ForecastCore(row, quantiles));

        if (quantiles is not null && quantiles.Length > 0)
            throw new NotSupportedException("CSDI does not support quantile forecasting. Pass null for point forecasts.");

        return _useNativeMode ? ForwardNative(historicalData) : ForecastOnnx(historicalData);
    }

    /// <inheritdoc />
    public override Tensor<T> AutoregressiveForecast(Tensor<T> input, int steps)
    {
        // CSDI is non-autoregressive — truncate output to requested steps
        var fullForecast = Forecast(input, null);
        if (steps >= fullForecast.Length) return fullForecast;
        var result = new Tensor<T>(new[] { steps });
        fullForecast.AsSpan().Slice(0, steps).CopyTo(result.Data.Span);
        return result;
    }

    /// <inheritdoc />
    public override Dictionary<string, T> Evaluate(Tensor<T> predictions, Tensor<T> actuals)
    {
        var (mse, mae, count) = MeanSquaredAndAbsoluteError(predictions, actuals);

        return new Dictionary<string, T> { ["MSE"] = mse, ["MAE"] = mae, ["RMSE"] = NumOps.Sqrt(mse) };
    }

    /// <inheritdoc/>
    /// <remarks>
    /// Traceable RevIN forward — same pattern as
    /// <see cref="TFC{T}.ApplyInstanceNormalization"/>. Uses
    /// <see cref="IEngine.ReduceMean{T}"/> / <see cref="IEngine.ReduceVariance{T}"/>
    /// / <see cref="IEngine.TensorSqrt{T}"/> / broadcast subtract+divide so the
    /// per-batch stats re-execute on every replay under a compiled fused plan.
    /// </remarks>
    public override Tensor<T> ApplyInstanceNormalization(Tensor<T> input)
    {
        if (input.Length == 0) return input;
        int batchSize = input.Rank > 1 ? input.Shape[0] : 1;
        if (batchSize <= 0) batchSize = 1;
        // Per-sample size is ALL non-batch elements, not just Shape[1]. The previous code used
        // input.Shape[1], which for a rank-3+ input (e.g. [1, 8, 8]) dropped every axis beyond 1 and
        // reshaped 64 elements into [1, 8] (8), throwing "Cannot reshape tensor with 64 elements to
        // shape [1, 8]". Flattening to [batch, perSample] keeps every element and normalizes per
        // sample over the whole sequence, regardless of rank.
        int seqLen = input.Length / batchSize;
        if (seqLen <= 0) return input;

        bool reshaped = !(input.Rank == 2 && input.Shape[1] == seqLen);
        var flat = reshaped ? Engine.Reshape(input, new[] { batchSize, seqLen }) : input;
        var mean = Engine.ReduceMean(flat, new[] { 1 }, keepDims: true);
        var variance = Engine.ReduceVariance(flat, new[] { 1 }, keepDims: true);
        var std = Engine.TensorSqrt(Engine.TensorAddScalar(variance, NumOps.FromDouble(1e-5)));
        var centered = Engine.TensorSubtract(flat, mean);
        var normalized = Engine.TensorDivide(centered, std);
        return reshaped ? Engine.Reshape(normalized, input._shape) : normalized;
    }

    /// <inheritdoc />
    public override Dictionary<string, T> GetFinancialMetrics()
    {
        T lastLoss = LastLoss is not null ? LastLoss : NumOps.Zero;
        return new Dictionary<string, T> { ["SequenceLength"] = NumOps.FromDouble(_sequenceLength), ["NumFeatures"] = NumOps.FromDouble(_numFeatures), ["HiddenDimension"] = NumOps.FromDouble(_hiddenDimension), ["LastLoss"] = lastLoss };
    }

    #endregion

    #region Forward/Backward Pass

    /// <summary>
    /// DDPM reverse process: iteratively denoise from pure noise conditioned on observed values.
    /// </summary>
    /// <summary>
    /// Reverse diffusion, drawing <c>_numSamples</c> paths and returning their per-position median.
    /// </summary>
    /// <remarks>
    /// <para>The paths are drawn as ONE BATCH, not in a loop: xt is [S, outputLen], so the reverse process runs exactly
    /// _numDiffusionSteps times and each step carries S rows through the network. A per-sample loop would multiply the
    /// layer-call count by S and leave every GEMM at batch 1.</para>
    ///
    /// <para>The history and the step embedding are identical across rows - only the noise differs.</para>
    /// </remarks>
    private Tensor<T> ForwardNative(Tensor<T> input)
    {
        // The sampler draws normalized values for the normalized window; the median is mapped back with the window's
        // mean and standard deviation, so Predict(a x + b) = a Predict(x) + b. It used to be returned in normalized
        // units (#3099).
        var history = NormalizedHistory(input, 1, out var seriesMean, out var seriesStd);
        bool addedBatchDim = input.Rank == 1;
        var network = BoundNetwork();

        int outputLen = _sequenceLength;
        int samples = Math.Max(1, _numSamples);
        var rand = _seed.HasValue
            ? RandomHelper.CreateSeededRandom(_seed.Value)
            : RandomHelper.CreateSecureRandom();

        var xt = new Tensor<T>(new[] { samples, outputLen });
        for (int i = 0; i < samples * outputLen; i++)
            xt.Data.Span[i] = SampleStandardNormal(rand);

        var observed = Engine.TensorBroadcastTo(history, new[] { samples, _numFeatures, history.Shape[2] }).Contiguous();
        T eps10 = NumOps.FromDouble(1e-10);

        // Per-step timestep embeddings and update coefficients, computed once for the whole schedule.
        var stepEmbeddings = DiffusionTimestepEmbeddings(Enumerable.Range(0, _numDiffusionSteps).ToArray());
        T[] noiseCoeffTable, sqrtAlphaTable, sigmaTable;
        using (new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>())
        {
            var betas = Tensor<T>.FromVector(_betas);
            var abar = Tensor<T>.FromVector(_alphasCumprod);
            // beta_t / (sqrt(1 - alpha-bar_t) + eps), sqrt(alpha_t) and sigma_t = sqrt(beta_t).
            var sqrtOneMinusAbar = Engine.TensorSqrt(Engine.TensorSubtract(Engine.TensorFullLike(abar, NumOps.One), abar));
            noiseCoeffTable = Engine.TensorDivide(betas, Engine.TensorAddScalar(sqrtOneMinusAbar, eps10)).ToArray();
            sqrtAlphaTable = Engine.TensorSqrt(Tensor<T>.FromVector(_alphas)).ToArray();
            sigmaTable = Engine.TensorSqrt(betas).ToArray();
        }

        for (int t = _numDiffusionSteps - 1; t >= 0; t--)
        {
            Tensor<T> eps;
            using (new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>())
            {
                eps = network.PredictNoise(Engine, xt, observed, Engine.TensorBroadcastTo(
                    Engine.TensorNarrow(stepEmbeddings, 0, t, 1), new[] { samples, DiffusionTimestepEmbeddingDim }).Contiguous());
            }

            T noiseCoeffT = noiseCoeffTable[t];
            T sqrtAlphaT = sqrtAlphaTable[t];
            T sigmaT = t > 0 ? sigmaTable[t] : NumOps.Zero;

            int epsCols = samples > 0 ? eps.Length / samples : 0;
            using (new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>())
            {
                // eps row s supplies its first outputLen columns (zero where it has fewer).
                var gridShape = new[] { samples, outputLen };
                int usedCols = Math.Min(epsCols, outputLen);
                Tensor<T> epsAligned;
                if (usedCols == 0)
                {
                    epsAligned = new Tensor<T>(gridShape);
                }
                else
                {
                    var epsGrid = Engine.Reshape(
                        Engine.TensorNarrow(Engine.Reshape(eps.Contiguous(), new[] { eps.Length }), 0, 0, samples * epsCols),
                        new[] { samples, epsCols });
                    var head = usedCols == epsCols ? epsGrid : Engine.TensorNarrow(epsGrid, 1, 0, usedCols).Contiguous();
                    epsAligned = usedCols == outputLen
                        ? head
                        : Engine.TensorConcatenate(new[] { head, new Tensor<T>(new[] { samples, outputLen - usedCols }) }, 1);
                }

                var meanT = Engine.TensorDivideScalar(
                    Engine.TensorSubtract(xt, Engine.TensorMultiplyScalar(epsAligned, noiseCoeffT)),
                    NumOps.Add(sqrtAlphaT, eps10));

                // Noise in the same row-major draw order; none is drawn at the last step.
                var z = new Tensor<T>(gridShape);
                if (t > 0)
                {
                    var zSpan = z.Data.Span;
                    for (int k = 0; k < samples * outputLen; k++)
                        zSpan[k] = SampleStandardNormal(rand);
                }

                xt = Engine.TensorAdd(meanT, Engine.TensorMultiplyScalar(z, sigmaT));
            }
        }

        var median = DenormalizeInstance(MedianAcrossSamples(xt, samples, outputLen), seriesMean, seriesStd);
        if (!addedBatchDim) return Engine.Reshape(median, new[] { 1, outputLen });
        return median;
    }

    /// <summary>
    /// Per-position median over the sample axis - the paper's deterministic estimate. The same
    /// sample set is what its 5% and 95% prediction intervals come from.
    /// </summary>
    private Tensor<T> MedianAcrossSamples(Tensor<T> paths, int samples, int outputLen)
    {
        // paths holds samples rows of outputLen values; sort each column and take its middle.
        using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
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
