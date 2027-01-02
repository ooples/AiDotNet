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
/// TSDiff — Self-Guiding Diffusion Models for Probabilistic Time Series Forecasting.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// TSDiff uses unconditional denoising diffusion as a self-supervised pretraining objective
/// with self-guided refinement for high-quality probabilistic forecasting.
/// </para>
/// <para><b>For Beginners:</b> TSDiff generates probabilistic forecasts using a three-step
/// process: predict, refine, and synthesize. It first learns general time series patterns
/// through diffusion (gradually adding and removing noise), then refines predictions using
/// the model's own internal guidance. This self-guided approach produces high-quality
/// forecasts with well-calibrated uncertainty estimates.</para>
/// <para>
/// <b>Reference:</b> Kollovieh et al., "Predict, Refine, Synthesize: Self-Guiding Diffusion Models for Probabilistic Time Series Forecasting", NeurIPS 2023.
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Create a TSDiff self-guiding diffusion model for probabilistic forecasting
/// // Three-step process: predict, refine, and synthesize with self-guided refinement
/// var architecture = new NeuralNetworkArchitecture&lt;double&gt;(
///     inputType: InputType.OneDimensional,
///     taskType: NeuralNetworkTaskType.Regression,
///     inputHeight: 512, inputWidth: 1, inputDepth: 1, outputSize: 24);
///
/// // Training mode with unconditional diffusion and self-guided refinement
/// var model = new TSDiff&lt;double&gt;(architecture);
///
/// // ONNX inference mode with pre-trained model
/// var onnxModel = new TSDiff&lt;double&gt;(architecture, "tsdiff.onnx");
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
[ResearchPaper("Predict, Refine, Synthesize: Self-Guiding Diffusion Models for Probabilistic Time Series Forecasting", "https://arxiv.org/abs/2307.11494", Year = 2023, Authors = "Marcel Kollovieh, Abdul Fatir Ansari, Michael Bohlke-Schneider, Jasper Zschiegner, Hao Wang, Yuyang Wang")]
[PaperOptimizer(OptimizerKind.Adam, LearningRate = 1e-3, ReferenceBatchSize = 64,
                Source = "Kollovieh et al. 2023, experimental setup: Adam for 1,000 epochs with a learning rate of 1e-3, each epoch 128 batches of 64 sequences.")]
public partial class TSDiff<T> : TimeSeriesFoundationModelBase<T>, ITrainingObjectiveProvider<T>
{
    #region Fields

    private readonly bool _useNativeMode;
    private ILayer<T>? _inputProjection;
    private readonly List<ILayer<T>> _residualLayers = [];
    private ILayer<T>? _outputProjection;

    private readonly IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> _optimizer;
    private readonly ILossFunction<T> _lossFunction;
    private readonly TSDiffOptions<T> _options;

    // The training draws: timesteps, noise and conditioning drops. One generator for the model's lifetime, seeded from
    // Options.Seed when set, so a seeded model trains reproducibly while every step still draws fresh values.
    private readonly Random _trainingRandom = RandomHelper.CreateSecureRandom();

    private int _sequenceLength;
    private int _forecastHorizon;
    private int _hiddenDimension;
    private int _numResidualBlocks;
    private int _numDiffusionSteps;
    private double _dropout;
    private double _betaStart;
    private double _betaEnd;
    private BetaSchedule _betaSchedule;
    private double _guidanceScale;
    private double _unconditionalProbability;
    private int _trainingBatchSize;
    private int _numSamples;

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

    /// <inheritdoc />
    public override int SequenceLength => _sequenceLength;
    /// <inheritdoc />
    public override int PredictionHorizon => _forecastHorizon;
    /// <inheritdoc />
    public override int NumFeatures => 1;
    /// <inheritdoc />
    public override int PatchSize => 1;
    /// <inheritdoc />
    public override int Stride => 1;
    /// <inheritdoc />
    public override bool IsChannelIndependent => true;
    /// <inheritdoc />
    public override bool UseNativeMode => _useNativeMode;
    /// <inheritdoc />
    public override int MaxContextLength => _sequenceLength;
    /// <inheritdoc />
    public override int MaxPredictionHorizon => _forecastHorizon;

    #endregion

    #region Constructors

    public TSDiff(NeuralNetworkArchitecture<T> architecture, string onnxModelPath,
        TSDiffOptions<T>? options = null, IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null, ILossFunction<T>? lossFunction = null)
        : base(architecture, lossFunction ?? new MeanSquaredErrorLoss<T>(), 1.0)
    {
        if (string.IsNullOrWhiteSpace(onnxModelPath)) throw new ArgumentException("ONNX model path cannot be null or empty.", nameof(onnxModelPath));
        if (!File.Exists(onnxModelPath)) throw new FileNotFoundException($"ONNX model not found: {onnxModelPath}");
        options ??= new TSDiffOptions<T>(); _options = options; Options = _options;
        _useNativeMode = false; OnnxModelPath = onnxModelPath; OnnxSession = new InferenceSession(onnxModelPath);
        _optimizer = optimizer
            ?? CreateRecipeOptimizer(options.LearningRate); _lossFunction = lossFunction ?? new MeanSquaredErrorLoss<T>();
        if (optimizer is null) AdoptConfiguredOptimizer(_optimizer);
        else SetBaseTrainOptimizer(optimizer);
        CopyOptionsToFields(options);
    }

    public TSDiff(NeuralNetworkArchitecture<T> architecture,
        TSDiffOptions<T>? options = null, IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null, ILossFunction<T>? lossFunction = null)
        : base(architecture, lossFunction ?? new MeanSquaredErrorLoss<T>(), 1.0)
    {
        options ??= new TSDiffOptions<T>(); _options = options; Options = _options;
        if ((options.Seed ?? UsedSeed) is int trainingSeed) _trainingRandom = RandomHelper.CreateSeededRandom(trainingSeed);
        _useNativeMode = true; OnnxSession = null; OnnxModelPath = null;
        _optimizer = optimizer
            ?? CreateRecipeOptimizer(options.LearningRate); _lossFunction = lossFunction ?? new MeanSquaredErrorLoss<T>();
        if (optimizer is null) AdoptConfiguredOptimizer(_optimizer);
        else SetBaseTrainOptimizer(optimizer);
        CopyOptionsToFields(options); InitializeLayers();
    }

    private void CopyOptionsToFields(TSDiffOptions<T> options)
    {
        Guard.Positive(options.SequenceLength, nameof(options.SequenceLength));
        Guard.Positive(options.ForecastHorizon, nameof(options.ForecastHorizon));
        Guard.Positive(options.HiddenDimension, nameof(options.HiddenDimension));
        Guard.Positive(options.NumResidualBlocks, nameof(options.NumResidualBlocks));
        Guard.Positive(options.NumDiffusionSteps, nameof(options.NumDiffusionSteps));

        if (options.BetaStart <= 0 || options.BetaEnd <= 0 || options.BetaEnd <= options.BetaStart)
            throw new ArgumentOutOfRangeException(nameof(options), "BetaStart and BetaEnd must be positive, and BetaEnd must be greater than BetaStart.");

        _sequenceLength = options.SequenceLength; _forecastHorizon = options.ForecastHorizon;
        _hiddenDimension = options.HiddenDimension; _numResidualBlocks = options.NumResidualBlocks;
        _numDiffusionSteps = options.NumDiffusionSteps;
        _dropout = options.DropoutRate; _betaStart = options.BetaStart;
        _betaEnd = options.BetaEnd; _betaSchedule = options.BetaSchedule; _guidanceScale = options.GuidanceScale;
        _unconditionalProbability = options.UnconditionalProbability;
        _trainingBatchSize = options.TrainingBatchSize;
        _numSamples = options.NumSamples;
        ComputeNoiseSchedule();
    }

    private void ComputeNoiseSchedule()
    {
        _betas = new Vector<T>(_numDiffusionSteps);
        _alphas = new Vector<T>(_numDiffusionSteps);
        _alphasCumprod = new Vector<T>(_numDiffusionSteps);
        _sqrtAlphasCumprod = new Vector<T>(_numDiffusionSteps);
        _sqrtOneMinusAlphasCumprod = new Vector<T>(_numDiffusionSteps);
        T one = NumOps.One;
        if (_numDiffusionSteps == 0)
        {
            // An empty schedule has no first alpha-bar; this is the index error the schedule always raised.
            throw new ArgumentOutOfRangeException("index");
        }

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

    protected override void InitializeLayers()
    {
        if (Architecture.Layers is not null && Architecture.Layers.Count > 0) { Layers.AddRange(Architecture.Layers); ExtractLayerReferences(); }
        else if (_useNativeMode) { Layers.AddRange(LayerHelper<T>.CreateDefaultTSDiffLayers(_sequenceLength, _forecastHorizon, _hiddenDimension, _numResidualBlocks, dropout: _dropout)); ExtractLayerReferences(); }
    }

    private void ExtractLayerReferences()
    {
        int idx = 0;
        if (idx < Layers.Count) _inputProjection = Layers[idx++];
        _residualLayers.Clear();
        while (idx < Layers.Count - 1) _residualLayers.Add(Layers[idx++]);
        if (idx < Layers.Count) _outputProjection = Layers[idx++];
    }

    #endregion

    #region NeuralNetworkBase Overrides

    /// <inheritdoc />
    public override bool SupportsTraining => _useNativeMode;
    /// <inheritdoc />
    // The native core reads its input as ONE series, so a [B, L, F] batch is predicted row by row (#2915). An ONNX
    // graph gets the whole batch, as before: it declares its own batch axis, which may be a fixed size.
    protected override Tensor<T> PredictCore(Tensor<T> input)
        => _useNativeMode ? PredictEachRow(WithBatchAxis(input), ForwardNative) : ForecastOnnx(input);

    // Both [B, L] and [B, L, 1] group independent windows. Keep [L, 1] as
    // one series, and leave the ONNX graph's declared batch shape alone.
    private Tensor<T> WithBatchAxis(Tensor<T> input)
        => input.Rank == 2 && input.Shape[0] > 1 && input.Shape[1] > 1 && input.Shape[1] == _sequenceLength
            ? Engine.Reshape(input, new[] { input.Shape[0], _sequenceLength, 1 })
            : input;

    /// <summary>
    /// One epsilon-prediction training step over the same denoiser graph the sampler runs.
    /// </summary>
    /// <remarks>
    /// What this replaces ran the whole Layers stack as a deterministic context-to-forecast
    /// regression head, while <see cref="ForwardNative"/> read the very same layer objects as a
    /// denoiser over an additively composed [x_t + condition + timestep] row. Nothing inference
    /// did had ever been trained. The two paths also pack different widths, and the input
    /// projection is lazily sized, so whichever path ran first baked the layer widths.
    ///
    /// Training now follows Ho et al. 2020 Algorithm 1: draw t uniformly, draw epsilon, form
    /// x_t = sqrt(alphaBar_t) * y + sqrt(1 - alphaBar_t) * epsilon, and regress the denoiser
    /// output onto epsilon through the configured <see cref="ILossFunction{T}"/>.
    ///
    /// With probability <c>UnconditionalProbability</c> the conditioning is dropped for the step.
    /// That is Ho and Salimans, "Classifier-Free Diffusion Guidance" (2022) Section 3: a single
    /// network is trained jointly on the conditional and unconditional objectives so the guidance
    /// blend in <see cref="ForwardNative"/> has a trained unconditional estimate to blend in. It
    /// is applied whatever the guidance scale, because GuidanceScale is an inference knob and
    /// raising it after training must not find a branch the model has never seen.
    ///
    /// The draws come from one generator kept for the model's lifetime, seeded from <c>Options.Seed</c> when set.
    /// Re-seeding on every call would hand each step the same t and the same epsilon, so the model would be fitted at
    /// one single noise level out of NumDiffusionSteps; advancing one generator keeps a seeded run reproducible and
    /// every step fresh.
    /// </remarks>
    /// <inheritdoc/>
    /// <remarks>
    /// The denoising objective of Ho et al. 2020: predict the noise mixed into the target at a sampled timestep. The
    /// draws and the denoiser's input rows are built here and travel as the step's data, so a compiled plan replays
    /// each step's own draws. The base class trains in training mode, so the denoiser's dropout is live.
    /// </remarks>
    protected override IReadOnlyList<Training.TrainingObjective<T>>? DefineTrainingObjectives(Tensor<T> input, Tensor<T> expectedOutput)
    {
        if (expectedOutput.Length <= 0) return Array.Empty<Training.TrainingObjective<T>>();

        // A batch of examples ([B, L] or [B, L, C] windows with [B, H] targets) trains each window on its own target:
        // every example is normalized with its own statistics and conditions only its own noise draws.
        expectedOutput = AlignWindowTargets(input, expectedOutput);
        int examples = CountTrainingExamples(input, expectedOutput);
        Tensor<T> rows, epsilonTrue;
        if (examples == 1)
        {
            (rows, epsilonTrue) = BuildTrainingRows(input, expectedOutput);
        }
        else
        {
            var rowParts = new Tensor<T>[examples];
            var noiseParts = new Tensor<T>[examples];
            for (int e = 0; e < examples; e++)
            {
                (rowParts[e], noiseParts[e]) = BuildTrainingRows(
                    Engine.TensorSliceAxis(input, 0, e), Engine.TensorSliceAxis(expectedOutput, 0, e));
            }

            rows = Engine.TensorConcatenate(rowParts, axis: 0);
            epsilonTrue = Engine.TensorConcatenate(noiseParts, axis: 0);
        }

        return new[]
        {
            new Training.TrainingObjective<T>(
                new[] { rows, epsilonTrue },
                data => _lossFunction.ComputeTapeLoss(DenoiseRows(data[0]), data[1]))
            {
                Parameters = () => Training.TapeTrainingStep<T>.CollectParameters(Layers),
            },
        };
    }

    /// <summary>
    /// The number of examples in a training call: the leading dimension when both the window (<c>[B, L]</c> with
    /// L &gt; 1, or <c>[B, L, C]</c>) and the target (<c>[B, H]</c> or deeper) carry it, otherwise one series.
    /// </summary>
    private static int CountTrainingExamples(Tensor<T> input, Tensor<T> expectedOutput)
    {
        bool batchedInput = input.Rank >= 3 || (input.Rank == 2 && input.Shape[1] > 1);
        return batchedInput && expectedOutput.Rank >= 2 && input.Shape[0] > 1 && input.Shape[0] == expectedOutput.Shape[0]
            ? input.Shape[0]
            : 1;
    }

    // A flattened target may carry multiple horizons. Preserve the example
    // boundary before either training or scoring reads the first horizon.
    private Tensor<T> AlignWindowTargets(Tensor<T> input, Tensor<T> target)
    {
        if (input.Rank < 2 || input.Shape[0] <= 1 || (input.Rank == 2 && input.Shape[1] == 1))
            return target;

        int windows = input.Shape[0];
        if (target.Rank == 1 && target.Length == (long)windows * _forecastHorizon)
            return Engine.Reshape(target, new[] { windows, _forecastHorizon });

        if (input.Rank >= 3 && (target.Rank < 2 || target.Shape[0] != windows))
            throw new ArgumentException($"Expected one target per window for {windows} windows.", nameof(target));

        return target;
    }

    /// <summary>The denoiser rows and true noise of one window and its target future.</summary>
    private (Tensor<T> Rows, Tensor<T> Noise) BuildTrainingRows(Tensor<T> input, Tensor<T> expectedOutput)
    {
        // The window is scaled to zero mean and unit variance and the target future with the window's statistics, so
        // the denoiser learns the normalized future the sampler draws (and ForwardNative maps back).
        var conditioned = NormalizeSeriesReversibly(input, out var seriesMean, out var seriesStd);
        var target = NormalizeLikeSeries(expectedOutput, seriesMean, seriesStd);
        var condHidden = conditioned.Rank == 2
            ? conditioned
            : Engine.Reshape(conditioned, new[] { 1, conditioned.Length });

        // The denoiser is sized for exactly one horizon, so the target is read into a row of
        // that width whatever the caller's framing. A shorter target leaves the tail at zero
        // rather than changing the packed width, which the lazily-sized input projection
        // would bake and then reject on the next call.
        int outputLen = _forecastHorizon;
        var rand = _trainingRandom;

        // One row per (timestep, noise) draw. Ho et al. 2020 Algorithm 1 draws a single t per
        // EXAMPLE and averages the step over a minibatch (128 in their Section 4); a caller
        // here hands us one example, so the minibatch is taken over the noise process instead.
        // Without it the gradient is a one-sample estimate of an expectation over
        // NumDiffusionSteps noise levels, so consecutive steps are dominated by which t came
        // up rather than by what the model learned - and the reported loss is too, which is
        // what made the training probes read as noise. The conditioning drop is decided per
        // row for the same reason: an all-or-nothing decision per step would train the two
        // branches in alternating bursts.
        int batch = Math.Max(1, _trainingBatchSize);
        var timesteps = new int[batch];
        var dropConditioning = new bool[batch];
        var targetFlat = Array.ConvertAll(target.ToArray(), NumOps.ToDouble);
        var sqrtAlphaFlat = Array.ConvertAll(_sqrtAlphasCumprod.ToArray(), NumOps.ToDouble);
        var sqrtOneMinusFlat = Array.ConvertAll(_sqrtOneMinusAlphasCumprod.ToArray(), NumOps.ToDouble);
        var epsArr = new double[batch * outputLen];
        var xtArr = new double[batch * outputLen];
        for (int b = 0; b < batch; b++)
        {
            int tb = rand.Next(_numDiffusionSteps);
            timesteps[b] = tb;
            dropConditioning[b] = rand.NextDouble() < _unconditionalProbability;
            double sqrtAlphaBar = sqrtAlphaFlat[tb];
            double sqrtOneMinus = sqrtOneMinusFlat[tb];
            for (int i = 0; i < outputLen; i++)
            {
                double noise = SeededNoiseTensors.NextStandardNormal(rand);
                double y = i < targetFlat.Length ? targetFlat[i] : 0.0;
                int flat = b * outputLen + i;
                epsArr[flat] = noise;
                xtArr[flat] = sqrtAlphaBar * y + sqrtOneMinus * noise;
            }
        }
        var epsilonTrue = new Tensor<T>(new[] { batch, outputLen }, new Vector<T>(Array.ConvertAll(epsArr, NumOps.FromDouble)));
        var xt = new Tensor<T>(new[] { batch, outputLen }, new Vector<T>(Array.ConvertAll(xtArr, NumOps.FromDouble)));
        // The denoiser's input row carries no parameter dependency (x_t, the conditioning copy and the timestep
        // encoding), so it is built here and handed to the shared fused session as the step's input: a compiled
        // plan replays each step's own draws.
        return (BuildDenoiserInput(xt, condHidden, timesteps, dropConditioning), epsilonTrue);
    }

    /// <summary>
    /// Tape-aware forward over the denoiser graph, at the noisiest step, from pure noise. This is
    /// the function <see cref="Train"/> fits and <see cref="ForwardNative"/> iterates, so a caller
    /// that records a tape over it is recording the graph inference actually uses.
    /// </summary>
    public override Tensor<T> ForwardForTraining(Tensor<T> input)
    {
        if (!_useNativeMode)
            throw new InvalidOperationException("Training is only supported in native mode.");

        return PredictEachRow(WithBatchAxis(input), ForwardTrainingWindow);
    }

    private Tensor<T> ForwardTrainingWindow(Tensor<T> input)
    {
        var conditioned = NormalizeSeriesReversibly(input, out _, out _);
        var condHidden = conditioned.Rank == 2
            ? conditioned
            : Engine.Reshape(conditioned, new[] { 1, conditioned.Length });

        var rand = _options.Seed.HasValue
            ? RandomHelper.CreateSeededRandom(_options.Seed.Value)
            : RandomHelper.CreateSecureRandom();
        var xt = new Tensor<T>(new[] { 1, _forecastHorizon });
        for (int i = 0; i < _forecastHorizon; i++)
            xt.Data.Span[i] = SampleStandardNormal(rand);

        return DenoiserForward(xt, condHidden, _numDiffusionSteps - 1);
    }

    /// <summary>
    /// The denoiser: one epsilon estimate for <paramref name="xt"/> at diffusion step
    /// <paramref name="t"/>, optionally conditioned on the encoded context.
    /// </summary>
    /// <remarks>
    /// Ho et al. 2020 Section 3.2 add the timestep to the residual stream through an embedding
    /// rather than concatenating it, so x_t, the conditioning and the timestep are summed at the
    /// hidden width. The sum is built with Engine ops because the conditioning arrives through
    /// ApplyInstanceNormalization and the whole composition has to stay on the tape. The
    /// unconditional estimate the guidance blend needs comes from the batched overload's drop
    /// mask, which zeroes the conditioning slots without changing the packed row width.
    /// </remarks>
    private Tensor<T> DenoiserForward(Tensor<T> xt, Tensor<T>? condHidden, int t)
        => DenoiserForward(xt, condHidden, new[] { t }, dropConditioning: null);

    /// <summary>
    /// The batched denoiser: one row per (x_t, timestep) pair. A <paramref name="timesteps"/> of
    /// length one means every row shares that step, which is what the sampler needs; one entry per
    /// row is what a training step needs, since each draw sits at its own noise level. A row whose
    /// <paramref name="dropConditioning"/> entry is set gets the unconditional estimate.
    /// </summary>
    private Tensor<T> DenoiserForward(
        Tensor<T> xt, Tensor<T>? condHidden, IReadOnlyList<int> timesteps, IReadOnlyList<bool>? dropConditioning)
        => DenoiseRows(BuildDenoiserInput(xt, condHidden, timesteps, dropConditioning));

    /// <summary>The denoiser's packed input rows: x_t, the conditioning and the timestep encoding.</summary>
    private Tensor<T> BuildDenoiserInput(
        Tensor<T> xt, Tensor<T>? condHidden, IReadOnlyList<int> timesteps, IReadOnlyList<bool>? dropConditioning)
    {
        // One row per sample path. The additive composition is built by a direct span fill
        // rather than traced engine arithmetic because none of its three parts carries a
        // parameter dependency: x_t is either prior noise or a noised target, the conditioning
        // is a normalized copy of the input, and the timestep encoding is a constant. Only the
        // layer chain below needs the tape.
        int rows = xt.Rank == 2 ? xt.Shape[0] : 1;
        int xtCols = rows > 0 ? xt.Length / rows : 0;
        var condFlat = condHidden is null
            ? null
            : (condHidden.Rank == 1 ? condHidden : Engine.Reshape(condHidden, new[] { condHidden.Length }));
        // The conditioning slots hold the LATEST condLen values of the normalized window, the ones next to the
        // forecast. They held the first HiddenDimension values, so with a window longer than that the most recent
        // observations never reached the denoiser (#3099).
        int condLen = condFlat is null ? 0 : Math.Min(condFlat.Length, _hiddenDimension);
        int condStart = condFlat is null ? 0 : condFlat.Length - condLen;

        // x_t, the conditioning and the timestep occupy SEPARATE slots of the packed row, and
        // _inputProjection maps the whole row to hidden width. Tashiro et al. 2021 (CSDI,
        // Section 3.3) feed the conditional observations as their own channel, and Kollovieh et
        // al. 2023 condition TSDiff the same way; only the timestep is added to the residual
        // stream (Ho et al. 2020 Section 3.2). Summing x_t INTO the conditioning slots, as this
        // did, leaves the denoiser unable to tell the noised target from its context - it saw one
        // blurred vector, and more training moved the sampler further from the target.
        int rowLen = xtCols + condLen + DiffusionTimestepEmbeddingDim;
        var packed = new Tensor<T>(new[] { rows, rowLen });
        var din = packed.Data.Span;
        var xtArr = xt.ToArray();
        var condArr = condFlat is null ? Array.Empty<T>() : condFlat.ToArray();
        T zero = NumOps.Zero;
        for (int r = 0; r < rows; r++)
        {
            int stepR = timesteps.Count == 1 ? timesteps[0] : timesteps[r];
            bool dropR = dropConditioning is not null
                && (dropConditioning.Count == 1 ? dropConditioning[0] : dropConditioning[r]);
            int baseIdx = r * rowLen;
            for (int i = 0; i < xtCols; i++)
            {
                int flat = r * xtCols + i;
                din[baseIdx + i] = flat < xtArr.Length ? xtArr[flat] : zero;
            }

            // The unconditional branch keeps the same row WIDTH with the conditioning zeroed, so
            // classifier-free guidance blends two estimates from one lazily-sized projection
            // rather than baking a second input width on the first unconditional call.
            if (dropR == false && condArr.Length > 0)
                for (int i = 0; i < condLen; i++) din[baseIdx + xtCols + i] = condArr[condStart + i];

            WriteDiffusionTimestepEmbedding(
                din.Slice(baseIdx + xtCols + condLen, DiffusionTimestepEmbeddingDim), stepR);
        }

        return packed;
    }

    /// <summary>The denoiser's layer chain over packed input rows.</summary>
    private Tensor<T> DenoiseRows(Tensor<T> packed)
    {
        var eps = packed;
        if (_inputProjection is not null) eps = _inputProjection.Forward(eps);
        foreach (var layer in _residualLayers) eps = layer.Forward(eps);
        if (_outputProjection is not null) eps = _outputProjection.Forward(eps);
        return eps;
    }

    // UpdateParameters was an empty override, silently dropping every restore. The base
    // distributes the vector over the declared enumeration.
    /// <inheritdoc />
    public override ModelMetadata<T> GetModelMetadata() => new()
    {
        AdditionalInfo = new Dictionary<string, object> { { "NetworkType", "TSDiff" }, { "SequenceLength", _sequenceLength }, { "ForecastHorizon", _forecastHorizon }, { "HiddenDimension", _hiddenDimension }, { "NumDiffusionSteps", _numDiffusionSteps }, { "GuidanceScale", _guidanceScale }, { "NumSamples", _numSamples }, { "UseNativeMode", _useNativeMode } },
        ModelDataProvider = () => _useNativeMode ? this.Serialize() : Array.Empty<byte>()
    };




    #endregion

    #region IForecastingModel Implementation

    /// <inheritdoc />
    protected override Tensor<T> ForecastCore(Tensor<T> historicalData, double[]? quantiles)
    {
        if (quantiles is not null && quantiles.Length > 0)
            throw new NotSupportedException("TSDiff does not support quantile forecasting. Pass null for point forecasts.");
        return PredictCore(historicalData);
    }
    /// <inheritdoc />
    public override Tensor<T> AutoregressiveForecast(Tensor<T> input, int steps) { var predictions = new List<Tensor<T>>(); var currentInput = input; int stepsRemaining = steps; while (stepsRemaining > 0) { var prediction = Forecast(currentInput, null); predictions.Add(prediction); int stepsUsed = Math.Min(_forecastHorizon, stepsRemaining); stepsRemaining -= stepsUsed; if (stepsRemaining > 0) currentInput = ShiftInputWithPredictions(currentInput, prediction, stepsUsed); } return ConcatenatePredictions(predictions, steps); }

    /// <inheritdoc />
    public override Dictionary<string, T> Evaluate(Tensor<T> predictions, Tensor<T> actuals) { var (mse, mae, count) = MeanSquaredAndAbsoluteError(predictions, actuals); return new Dictionary<string, T> { ["MSE"] = mse, ["MAE"] = mae, ["RMSE"] = NumOps.Sqrt(mse) }; }

    /// <inheritdoc />
    public override Tensor<T> ApplyInstanceNormalization(Tensor<T> input)
        // RevIN forward (Kim et al. 2022), delegated to the shared tape-tracked helper. The previous
        // hand-rolled version accumulated mean/variance with scalar NumOps arithmetic and wrote the
        // output through result.Data.Span[...], which the autodiff tape cannot observe: the normalised
        // tensor came back as a LEAF, so no gradient could flow through the normalisation. RevIN is a
        // differentiable layer in the paper, not a preprocessing step.
        => NormalizeInstanceOnTape(input, DefaultRevInEpsilon, out _, out _);

    /// <inheritdoc />
    public override Dictionary<string, T> GetFinancialMetrics() { T lastLoss = LastLoss is not null ? LastLoss : NumOps.Zero; return new Dictionary<string, T> { ["SequenceLength"] = NumOps.FromDouble(_sequenceLength), ["ForecastHorizon"] = NumOps.FromDouble(_forecastHorizon), ["GuidanceScale"] = NumOps.FromDouble(_guidanceScale), ["LastLoss"] = lastLoss }; }

    #endregion

    #region Forward/Backward Pass

    /// <summary>
    /// DDPM reverse process with self-guided diffusion refinement.
    /// TSDiff uses unconditional denoising as a pretraining objective, then refines
    /// predictions at inference by blending unconditional and conditioned noise estimates.
    /// </summary>
    private Tensor<T> ForwardNative(Tensor<T> input)
    {
        // The sampler draws the normalized future of the normalized window; the median is mapped back with the window's
        // mean and standard deviation, so Predict(a x + b) = a Predict(x) + b. It used to be returned in normalized units.
        var conditioned = NormalizeSeriesReversibly(input, out var seriesMean, out var seriesStd);
        bool addedBatchDim = false;
        if (conditioned.Rank == 1) { conditioned = conditioned.Reshape(new[] { 1, conditioned.Length }); addedBatchDim = true; }

        // Raw conditioning context. As in CSDI (Tashiro 2021) / the layer-helper
        // layout, _inputProjection projects the WHOLE packed per-step denoiser
        // input to hidden width — so the conditioning is packed RAW here, not
        // pre-projected (pre-projecting consumed _inputProjection on the
        // conditioning shape and let the raw packed input fall through to the
        // residual stack whose BatchNorm channels are hiddenDimension).
        var condHidden = conditioned.Rank == 2
            ? conditioned
            : Engine.Reshape(conditioned, new[] { 1, conditioned.Length });

        int outputLen = _forecastHorizon;
        // A diffusion forecaster is generative: one path carries the full spread of the
        // predictive distribution rather than its centre, so NumSamples paths are drawn as rows
        // and the per-position median is returned. That is the estimate Tashiro et al. (CSDI,
        // NeurIPS 2021) report and what the sibling CSDI implementation in this library does.
        // NumSamples was already declared on the options and simply never read here.
        int samples = Math.Max(1, _numSamples);

        // Restart the noise stream at the configured seed so Predict called twice on the same
        // input returns the same answer. Seeding here does not collapse the sample set: the
        // NumSamples paths draw successive values from the one stream and so still differ from
        // one another. With Seed null the draw is secure and deliberately not reproducible.
        var rand = _options.Seed.HasValue
            ? RandomHelper.CreateSeededRandom(_options.Seed.Value)
            : RandomHelper.CreateSecureRandom();

        // Start from pure Gaussian noise
        var xtInit = new double[samples * outputLen];
        for (int i = 0; i < xtInit.Length; i++)
            xtInit[i] = SeededNoiseTensors.NextStandardNormal(rand);
        var xt = new Tensor<T>(new[] { samples, outputLen }, new Vector<T>(Array.ConvertAll(xtInit, NumOps.FromDouble)));

        // Per-step update coefficients, computed once for the whole schedule.
        T eps10 = NumOps.FromDouble(1e-10);
        T guidanceT = NumOps.FromDouble(_guidanceScale);
        T zeroT = NumOps.Zero;
        T[] noiseCoeffTable, sqrtAlphaPlusEpsTable, sigmaTable;
        using (new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>())
        {
            var betas = Tensor<T>.FromVector(_betas);
            var abar = Tensor<T>.FromVector(_alphasCumprod);
            // beta_t / (sqrt(1 - alpha-bar_t) + eps), sqrt(alpha_t) + eps and sigma_t = sqrt(beta_t).
            var sqrtOneMinusAbar = Engine.TensorSqrt(Engine.TensorSubtract(Engine.TensorFullLike(abar, NumOps.One), abar));
            noiseCoeffTable = Engine.TensorDivide(betas, Engine.TensorAddScalar(sqrtOneMinusAbar, eps10)).ToArray();
            sqrtAlphaPlusEpsTable = Engine.TensorAddScalar(Engine.TensorSqrt(Tensor<T>.FromVector(_alphas)), eps10).ToArray();
            sigmaTable = Engine.TensorSqrt(betas).ToArray();
        }

        // Iterative DDPM reverse process: t = T-1 ... 0
        for (int t = _numDiffusionSteps - 1; t >= 0; t--)
        {
            var epsCond = DenoiserForward(xt, condHidden, t);

            // Self-guided diffusion: compute unconditional estimate (no conditioning)
            // eps_guided = eps_uncond + guidance_scale * (eps_cond - eps_uncond)
            // When guidance_scale > 1, this amplifies the conditioned signal
            Tensor<T> epsGuided;
            if (Math.Abs(_guidanceScale - 1.0) > 1e-6)
            {
                // Unconditional estimate: the same denoiser with the conditioning dropped,
                // which is the branch Train's conditioning dropout keeps trained.
                // Drop the conditioning by MASK, not by passing null: the packed row keeps its
                // width so both estimates go through the one lazily-sized input projection.
                var epsUncond = DenoiserForward(xt, condHidden, new[] { t }, new[] { true });

                // Classifier-free guidance blend (Ho and Salimans 2022):
                //   eps_guided = eps_uncond + scale * (eps_cond - eps_uncond)
                // Built out of Engine SIMD ops so the per-element work
                // vectorises at paper scale (outputLen x hiddenDim >= 1024).
                var delta = Engine.TensorSubtract(epsCond, epsUncond);
                var weighted = Engine.TensorMultiplyScalar(delta, guidanceT);
                epsGuided = Engine.TensorAdd(epsUncond, weighted);
            }
            else
            {
                epsGuided = epsCond;
            }

            // DDPM reverse step: x_{t-1} = (x_t - beta_t/sqrt(1-alpha_bar_t) * eps) / sqrt(alpha_t) + sigma_t * z
            T noiseCoeffT = noiseCoeffTable[t];
            T sqrtAlphaPlusEpsT = sqrtAlphaPlusEpsTable[t];
            T sigmaT = t > 0 ? sigmaTable[t] : zeroT;

            int epsCols = samples > 0 ? epsGuided.Length / samples : 0;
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
                        Engine.TensorNarrow(Engine.Reshape(epsGuided.Contiguous(), new[] { epsGuided.Length }), 0, 0, samples * epsCols),
                        new[] { samples, epsCols });
                    var head = usedCols == epsCols ? epsGrid : Engine.TensorNarrow(epsGrid, 1, 0, usedCols).Contiguous();
                    epsAligned = usedCols == outputLen
                        ? head
                        : Engine.TensorConcatenate(new[] { head, new Tensor<T>(new[] { samples, outputLen - usedCols }) }, 1);
                }

                var meanT = Engine.TensorDivideScalar(
                    Engine.TensorSubtract(xt, Engine.TensorMultiplyScalar(epsAligned, noiseCoeffT)),
                    sqrtAlphaPlusEpsT);

                // Noise in the same row-major draw order; none is drawn at the last step.
                Tensor<T> z;
                if (t > 0)
                {
                    var zArr = new double[samples * outputLen];
                    for (int k = 0; k < zArr.Length; k++)
                        zArr[k] = SeededNoiseTensors.NextStandardNormal(rand);
                    z = new Tensor<T>(gridShape, new Vector<T>(Array.ConvertAll(zArr, NumOps.FromDouble)));
                }
                else
                {
                    z = new Tensor<T>(gridShape);
                }

                xt = Engine.TensorAdd(meanT, Engine.TensorMultiplyScalar(z, sigmaT));
            }
        }

        var median = DenormalizeInstance(MedianAcrossSamples(xt, samples, outputLen), seriesMean, seriesStd);
        if (addedBatchDim) return median;
        return Engine.Reshape(median, new[] { 1, outputLen });
    }

    /// <summary>
    /// Per-position median over the sample axis - the deterministic estimate a probabilistic
    /// forecaster reports. The same sample set is what a prediction interval would come from.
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
            var pathsFlat = Array.ConvertAll(paths.ToArray(), NumOps.ToDouble);
            var outVals = new double[outputLen];
            var column = new double[samples];
            for (int i = 0; i < outputLen; i++)
            {
                for (int s = 0; s < samples; s++) column[s] = pathsFlat[s * outputLen + i];
                Array.Sort(column, (a, b) => a < b ? -1 : b < a ? 1 : 0);
                outVals[i] = (samples % 2) == 1
                    ? column[samples / 2]
                    : (column[samples / 2 - 1] + column[samples / 2]) / 2.0;
            }

            return new Tensor<T>(new[] { outputLen }, new Vector<T>(Array.ConvertAll(outVals, NumOps.FromDouble)));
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
    protected override Tensor<T> ForecastOnnx(Tensor<T> input) { if (OnnxSession == null) throw new InvalidOperationException("ONNX session is not initialized."); int batchSize = input.Rank > 1 ? input.Shape[0] : 1; int seqLen = input.Rank > 1 ? input.Shape[1] : input.Length; int features = input.Rank > 2 ? input.Shape[2] : 1; var inputData = new float[batchSize * seqLen * features]; NumOps.ToFloatSpan(input.AsSpan().Slice(0, Math.Min(input.Length, inputData.Length)), inputData.AsSpan(0, Math.Min(input.Length, inputData.Length))); var inputTensor = new OnnxTensors.DenseTensor<float>(inputData, new[] { batchSize, seqLen, features }); string inputName = OnnxSession.InputMetadata.Keys.FirstOrDefault() ?? "input"; var inputs = new List<NamedOnnxValue> { NamedOnnxValue.CreateFromTensor(inputName, inputTensor) }; using var results = OnnxSession.Run(inputs); var outputTensor = results.First().AsTensor<float>(); var outputShape = outputTensor.Dimensions.ToArray(); var output = new Tensor<T>(outputShape); int totalElements = 1; foreach (var dim in outputShape) totalElements *= dim; NumOps.FromFloatSpan(outputTensor.ToDenseTensor().Buffer.Span.Slice(0, Math.Min(totalElements, output.Length)), output.Data.Span.Slice(0, Math.Min(totalElements, output.Length))); return output; }


    #region ITrainingObjectiveProvider

    /// <summary>
    /// The learner is denoising diffusion, not supervised regression of the forecast onto the
    /// target: <see cref="Train"/> minimizes the noise-prediction error of Ho et al. 2020
    /// Algorithm 1, and the forecast is an ancestral sampler run on top of it.
    /// </summary>
    /// <remarks>
    /// <para>
    /// Declaring the objective is what lets a loss-trajectory probe measure the quantity training
    /// actually descends. Judging the model on the sampler instead measures something the
    /// optimizer never sees: the reverse chain divides by sqrt(alpha_bar_T) overall, about 16x on
    /// the T=100, beta_T=0.1 schedule Kollovieh et al. 2023 specify, so it magnifies whatever bias
    /// a partially trained noise predictor still has.
    /// </para>
    /// </remarks>
    TrainingObjectiveKind ITrainingObjectiveProvider<T>.TrainingObjectiveKind =>
        TrainingObjectiveKind.DiffusionDenoising;

    /// <summary>The supplied forecast target IS the x_0 the denoiser learns to recover.</summary>
    Tensor<T> ITrainingObjectiveProvider<T>.ResolveTrainingTarget(Tensor<T> input, Tensor<T> proposedTarget)
        => proposedTarget;

    /// <summary>
    /// Evaluates L_simple over a fixed (timestep, noise) quadrature, through the configured loss
    /// function so a caller who overrides it is scored on what the model is optimizing. Every row
    /// keeps its conditioning: the unconditional branch is a training-time dropout, not part of
    /// the objective being measured.
    /// </summary>
    T ITrainingObjectiveProvider<T>.EvaluateTrainingObjective(Tensor<T> input, Tensor<T> target)
    {
        if (!_useNativeMode)
            throw new InvalidOperationException("The training objective is only defined in native mode.");

        // Use the same example boundaries as DefineTrainingObjectives. A single
        // call to BuildDeterministicDenoisingBatch covers one horizon only. A
        // flattened batch would pair the first target with the last history
        // and could even resize the already trained projection.
        target = AlignWindowTargets(input, target);
        int examples = CountTrainingExamples(input, target);
        if (examples == 1) return EvaluateWindowObjective(input, target);

        T total = NumOps.Zero;
        for (int row = 0; row < examples; row++)
        {
            var score = EvaluateWindowObjective(
                Engine.TensorSliceAxis(input, 0, row), Engine.TensorSliceAxis(target, 0, row));
            total = NumOps.Add(total, score);
        }

        return NumOps.Divide(total, NumOps.FromDouble(examples));
    }

    private T EvaluateWindowObjective(Tensor<T> input, Tensor<T> target)
    {
        var conditioned = NormalizeSeriesReversibly(input, out var seriesMean, out var seriesStd);
        var condHidden = conditioned.Rank == 2
            ? conditioned
            : Engine.Reshape(conditioned, new[] { 1, conditioned.Length });

        var (noisy, noise, timesteps) = BuildDeterministicDenoisingBatch(
            NormalizeLikeSeries(target, seriesMean, seriesStd), _forecastHorizon, _numDiffusionSteps, _sqrtAlphasCumprod, _sqrtOneMinusAlphasCumprod);

        var predicted = DenoiserForward(noisy, condHidden, timesteps, dropConditioning: null);
        return _lossFunction.ComputeLoss(predicted, noise);
    }

    #endregion
    #endregion
}
