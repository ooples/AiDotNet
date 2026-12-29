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
using AiDotNet.Validation;
using Microsoft.ML.OnnxRuntime;
using OnnxTensors = Microsoft.ML.OnnxRuntime.Tensors;

using AiDotNet.Finance.Base;
namespace AiDotNet.Finance.Forecasting.Foundation;

/// <summary>
/// MG-TSD — Multi-Granularity Time Series Diffusion Model with Guided Learning.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// MG-TSD captures temporal patterns at multiple granularities using a coarse-to-fine
/// guidance mechanism where predictions at coarser levels guide fine-grained diffusion.
/// </para>
/// <para><b>For Beginners:</b> MG-TSD forecasts at multiple zoom levels simultaneously.
/// It first makes a rough forecast (like predicting monthly trends), then uses that to
/// guide a more detailed forecast (like daily values). This coarse-to-fine approach is
/// similar to how an artist first sketches the broad outlines before adding fine details,
/// resulting in more coherent and accurate probabilistic predictions.</para>
/// <para>
/// <b>Reference:</b> Fan et al., "MG-TSD: Multi-Granularity Time Series Diffusion Models with Guided Learning Process", ICLR 2024.
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Create an MG-TSD multi-granularity time series diffusion model
/// // Coarse-to-fine guidance: rough forecasts at monthly level guide daily predictions
/// var architecture = new NeuralNetworkArchitecture&lt;double&gt;(
///     inputType: InputType.OneDimensional,
///     taskType: NeuralNetworkTaskType.Regression,
///     inputHeight: 512, inputWidth: 1, inputDepth: 1, outputSize: 24);
///
/// // Training mode with multi-granularity guided diffusion
/// var model = new MGTSD&lt;double&gt;(architecture);
///
/// // ONNX inference mode with pre-trained model
/// var onnxModel = new MGTSD&lt;double&gt;(architecture, "mgtsd.onnx");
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
[ResearchPaper("MG-TSD: Multi-Granularity Time Series Diffusion Models with Guided Learning Process", "https://arxiv.org/abs/2403.05751", Year = 2024, Authors = "Xinyao Fan, Yueying Wu, Chang Xu, Yuhao Huang, Weiqing Liu, Jiang Bian")]
[PaperOptimizer(OptimizerKind.Adam, LearningRate = 1e-5, ReferenceBatchSize = 128,
                Source = "Fan et al. 2024, Sec. 4: the Adam optimizer with a fixed learning rate of "
                        + "1e-5 over 30 epochs, at a batch size of 128 on the Solar dataset.")]
public partial class MGTSD<T> : TimeSeriesFoundationModelBase<T>, ITrainingObjectiveProvider<T>
{
    #region Fields

    private readonly bool _useNativeMode;
    private ILayer<T>? _inputProjection;
    private readonly List<ILayer<T>> _denoisingLayers = [];
    private ILayer<T>? _outputProjection;

    private readonly IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> _optimizer;
    private readonly MGTSDOptions<T> _options;

    private int _contextLength;
    private int _forecastHorizon;
    private int _hiddenDimension;
    private int _numLayers;
    private int _numHeads;
    private int _diffusionSteps;
    private double _dropout;
    private double _betaStart;
    private double _betaEnd;
    private int _numGranularities;
    private double _guidanceWeight;

    // DDPM noise schedule (precomputed)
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

    // Diffusion-training scratch state, one row per window and granularity ([B * G, ...], the levels of a window next to
    // each other): the clean targets, x_t = √ᾱ_t·x_0 + √(1-ᾱ_t)·ε at each row's own timestep, and the guidance and
    // timestep slots. OnTrainingStepStarting draws them for the step's batch; ForwardForTraining runs the denoiser on them.
    [Scratch]
    private Tensor<T>? _trainX0;
    [Scratch]
    private Tensor<T>? _trainNoised;
    [Scratch]
    private Tensor<T>? _trainGuidanceAndStep;
    private int _trainStepCounter;

    #endregion

    #region Properties

    /// <inheritdoc />
    public override int SequenceLength => _contextLength;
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
    public override int MaxContextLength => _contextLength;
    /// <inheritdoc />
    public override int MaxPredictionHorizon => _forecastHorizon;

    #endregion

    #region Constructors

    public MGTSD(NeuralNetworkArchitecture<T> architecture, string onnxModelPath,
        MGTSDOptions<T>? options = null, IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null, ILossFunction<T>? lossFunction = null)
        : base(architecture, lossFunction ?? new MeanSquaredErrorLoss<T>(), 1.0)
    {
        if (string.IsNullOrWhiteSpace(onnxModelPath)) throw new ArgumentException("ONNX model path cannot be null or empty.", nameof(onnxModelPath));
        if (!File.Exists(onnxModelPath)) throw new FileNotFoundException($"ONNX model not found: {onnxModelPath}");
        options = ResolveOptions(architecture, options); _options = options; Options = _options;
        _useNativeMode = false; OnnxModelPath = onnxModelPath; OnnxSession = new InferenceSession(onnxModelPath);
        _optimizer = optimizer ?? CreateRecipeOptimizer();
        CopyOptionsToFields(options);
    }

    public MGTSD(NeuralNetworkArchitecture<T> architecture,
        MGTSDOptions<T>? options = null, IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null, ILossFunction<T>? lossFunction = null)
        : base(architecture, lossFunction ?? new MeanSquaredErrorLoss<T>(), 1.0)
    {
        options = ResolveOptions(architecture, options);
        _options = options;
        Options = _options;

        _useNativeMode = true;
        OnnxSession = null;
        OnnxModelPath = null;

        // Fan et al. ICLR 2024 report Adam with a fixed 1e-5 learning rate
        // for MG-TSD. Keep the native default on that paper scale: the larger
        // framework Adam/AdamW defaults overstep the single-batch diffusion
        // probe and produce the "loss(200 iters) > loss(50 iters)" pattern.
        _optimizer = optimizer ?? new AdamOptimizer<T, Tensor<T>, Tensor<T>>(this,
            new AdamOptimizerOptions<T, Tensor<T>, Tensor<T>>
            {
                InitialLearningRate = 1e-5,
                UseAdaptiveBetas = false
            });

        CopyOptionsToFields(options);
        InitializeLayers();
    }


    private static MGTSDOptions<T> ResolveOptions(
        NeuralNetworkArchitecture<T> architecture,
        MGTSDOptions<T>? options)
    {
        if (options is null)
        {
            options = new MGTSDOptions<T>();
            if (architecture.InputSize > 0) options.ContextLength = architecture.InputSize;
            if (architecture.OutputSize > 0) options.ForecastHorizon = architecture.OutputSize;
        }

        if (architecture.InputSize > 0 && architecture.InputSize != options.ContextLength)
        {
            throw new ArgumentException(
                $"Architecture input size ({architecture.InputSize}) must match MGTSD ContextLength ({options.ContextLength}).",
                nameof(architecture));
        }

        if (architecture.OutputSize > 0 && architecture.OutputSize != options.ForecastHorizon)
        {
            throw new ArgumentException(
                $"Architecture output size ({architecture.OutputSize}) must match MGTSD ForecastHorizon ({options.ForecastHorizon}).",
                nameof(architecture));
        }

        return options;
    }


    private void CopyOptionsToFields(MGTSDOptions<T> options)
    {
        Guard.Positive(options.ContextLength, nameof(options.ContextLength));
        Guard.Positive(options.ForecastHorizon, nameof(options.ForecastHorizon));
        if (options.HiddenDimension < 2)
            throw new ArgumentOutOfRangeException(nameof(options.HiddenDimension),
                "The denoiser requires at least two features for layer normalization.");
        Guard.Positive(options.NumLayers, nameof(options.NumLayers));
        Guard.Positive(options.NumHeads, nameof(options.NumHeads));
        Guard.Positive(options.DiffusionSteps, nameof(options.DiffusionSteps));
        Guard.Positive(options.NumGranularities, nameof(options.NumGranularities));

        if (options.BetaStart <= 0 || options.BetaEnd <= 0 || options.BetaEnd <= options.BetaStart)
            throw new ArgumentOutOfRangeException(nameof(options), "BetaStart and BetaEnd must be positive, and BetaEnd must be greater than BetaStart.");

        _contextLength = options.ContextLength;
        _forecastHorizon = options.ForecastHorizon;
        _hiddenDimension = options.HiddenDimension;
        _numLayers = options.NumLayers;
        _numHeads = options.NumHeads;
        _diffusionSteps = options.DiffusionSteps;
        _dropout = options.DropoutRate;
        _betaStart = options.BetaStart;
        _betaEnd = options.BetaEnd;
        _numGranularities = options.NumGranularities;
        _guidanceWeight = options.GuidanceWeight;
        ComputeNoiseSchedule();
    }

    private void ComputeNoiseSchedule()
    {
        _betas = new Vector<T>(_diffusionSteps);
        _alphas = new Vector<T>(_diffusionSteps);
        _alphasCumprod = new Vector<T>(_diffusionSteps);
        _sqrtAlphasCumprod = new Vector<T>(_diffusionSteps);
        _sqrtOneMinusAlphasCumprod = new Vector<T>(_diffusionSteps);
        T one = NumOps.One;
        T betaStartT = NumOps.FromDouble(_betaStart);
        T betaRangeT = NumOps.FromDouble(_betaEnd - _betaStart);
        T maxDenom = NumOps.FromDouble(Math.Max(1, _diffusionSteps - 1));

        if (_diffusionSteps == 0)
        {
            // An empty schedule has no first alpha-bar; this is the index error the schedule always raised.
            throw new ArgumentOutOfRangeException("index");
        }

        // Linear betas start + range * t / max(1, n - 1), then alpha-bar as the running product of alphas.
        using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        var steps = Engine.TensorArange<T>(0, _diffusionSteps, 1);
        var betas = Engine.TensorAddScalar(Engine.TensorDivideScalar(Engine.TensorMultiplyScalar(steps, betaRangeT), maxDenom), betaStartT);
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
        else if (_useNativeMode) { Layers.AddRange(LayerHelper<T>.CreateDefaultMGTSDLayers(_contextLength, _forecastHorizon, _hiddenDimension, _numLayers, _numHeads, _numGranularities, _dropout)); ExtractLayerReferences(); }

        // Manually resolve each sub-stage's lazy layers from its OWN known
        // input shape so ParameterCount reports correctly before any forward
        // — the base class's linear-chain ResolveLazyLayerShapes can't do this
        // because MGTSD's Layers list isn't a single end-to-end pipeline:
        // _inputProjection consumes [1, contextLength], _denoisingLayers
        // consume [1, forecastHorizon + hiddenDimension + forecastHorizon + DiffusionTimestepEmbeddingDim],
        // and _outputProjection consumes the denoising stack's output shape.
        // Propagating _inputProjection's output through the whole list would
        // lock the denoising stack to hiddenDimension and break every real
        // forward pass.
        if (_useNativeMode)
        {
            int denoiseLen = _forecastHorizon + _hiddenDimension + _forecastHorizon + DiffusionTimestepEmbeddingDim;
            try
            {
                if (_inputProjection is AiDotNet.NeuralNetworks.Layers.LayerBase<T> ip && !ip.IsShapeResolved)
                    ip.ResolveFromShape(new[] { 1, _contextLength });
            }
            catch (Exception ex)
            {
                System.Diagnostics.Trace.TraceWarning(
                    "MGTSD: skipped resolving input-projection shape [1,{0}] (left lazy) - {1}",
                    _contextLength, ex.Message);
            }
            int[] denoiseShape = new[] { 1, denoiseLen };
            foreach (var layer in _denoisingLayers)
            {
                if (layer is AiDotNet.NeuralNetworks.Layers.LayerBase<T> lb && !lb.IsShapeResolved)
                {
                    try { lb.ResolveFromShape(denoiseShape); }
                    catch (Exception ex)
                    {
                        System.Diagnostics.Trace.TraceWarning(
                            "MGTSD: stopped denoising-layer pre-resolution at {0} with shape [{1}] - {2}",
                            layer.GetType().Name, string.Join(",", denoiseShape), ex.Message);
                        break;
                    }
                    try
                    {
                        var outShape = lb.GetOutputShape();
                        if (outShape is { Length: > 0 } && System.Array.TrueForAll(outShape, d => d > 0))
                            denoiseShape = outShape;
                    }
                    catch (Exception ex)
                    {
                        System.Diagnostics.Trace.TraceWarning(
                            "MGTSD: failed reading output shape from {0}; keeping prior shape [{1}] - {2}",
                            layer.GetType().Name, string.Join(",", denoiseShape), ex.Message);
                    }
                }
            }
            try
            {
                if (_outputProjection is AiDotNet.NeuralNetworks.Layers.LayerBase<T> op && !op.IsShapeResolved)
                    op.ResolveFromShape(denoiseShape);
            }
            catch (Exception ex)
            {
                System.Diagnostics.Trace.TraceWarning(
                    "MGTSD: skipped resolving output-projection shape [{0}] (left lazy) - {1}",
                    string.Join(",", denoiseShape), ex.Message);
            }
        }
    }

    /// <summary>
    /// MGTSD's <see cref="NeuralNetworkBase{T}.Layers"/> chain consumes the
    /// concatenated [x_t | conditioning | guidance | t-embedding] pack of
    /// length forecastHorizon + hiddenDimension + forecastHorizon + 128
    /// (24 + 128 + 24 + 128 = 304 on the default options), NOT
    /// Architecture.InputWidth (168 = contextLength). Suppress the base
    /// class's architecture-driven ResolveLazyLayerShapes pre-walk so the
    /// lazy denoising-stack layers resolve from the actual 304-width pack
    /// the first time ForwardForTraining / ForwardNative builds it.
    /// Without this override the pre-walk locks every lazy layer in the
    /// stack to 128 and every real forward fails with "Tensors with shapes
    /// [1, 304] and [1, 128] cannot be broadcast" — same root cause as
    /// MisGAN / AutoDiffTabGenerator / GOGGLEGenerator.
    /// </summary>
    protected override int[]? TryGetArchitectureInputShape() => null;

    /// <summary>
    /// Override the base class's naive linear-chain Layers walk because MGTSD's
    /// Layers list isn't a single pipeline — it's [inputProjection,
    /// denoisingLayers..., outputProjection] where each stage takes a different
    /// input shape (contextLength → hidden, denoiseLen=fh+hd+fh+128 →
    /// denoise-stack output, denoise-stack output → forecastHorizon). Feeding
    /// the contextLength input straight through every layer crashes on the
    /// denoising-stack entry because the shapes don't match. Run the real
    /// forward path and snapshot its intermediate activations instead.
    /// </summary>
    public override Dictionary<string, Tensor<T>> GetNamedLayerActivations(Tensor<T> input)
    {
        if (!_useNativeMode) return base.GetNamedLayerActivations(input);

        var activations = new Dictionary<string, Tensor<T>>();
        var conditioned = WindowRows(ApplyInstanceNormalization(input));

        // Stage 1: input projection — context-length input → hidden representation.
        Tensor<T> condHidden = _inputProjection is not null
            ? _inputProjection.Forward(conditioned)
            : conditioned;
        if (_inputProjection is not null)
            activations[$"Layer_0_{_inputProjection.GetType().Name}"] = condHidden.Clone();

        // Stage 2: build the [x_t | cond | guidance | t] denoising pack and
        // walk the denoising stack on it. Use a zero noise tensor + the
        // mid-schedule timestep so the activation magnitudes are reasonable.
        int segLen = _forecastHorizon;
        int condLen = Math.Min(condHidden.Length, _hiddenDimension);
        int denoiseLen = segLen + condLen + segLen + DiffusionTimestepEmbeddingDim;
        var pack = new Tensor<T>(new[] { 1, denoiseLen });
        condHidden.Data.Span.Slice(0, condLen).CopyTo(pack.Data.Span.Slice(segLen, condLen));
        WriteDiffusionTimestepEmbedding(
            pack.Data.Span.Slice(denoiseLen - DiffusionTimestepEmbeddingDim, DiffusionTimestepEmbeddingDim), _diffusionSteps / 2);
        var current = pack;
        int layerIdx = 1;
        foreach (var layer in _denoisingLayers)
        {
            current = layer.Forward(current);
            activations[$"Layer_{layerIdx}_{layer.GetType().Name}"] = current.Clone();
            layerIdx++;
        }

        // Stage 3: output projection — denoising stack output → forecast.
        if (_outputProjection is not null)
        {
            current = _outputProjection.Forward(current);
            activations[$"Layer_{layerIdx}_{_outputProjection.GetType().Name}"] = current.Clone();
        }

        return activations;
    }

    // 1: the denoiser reads a step embedding of many frequencies. 0: one sine value per step.
    private const int DenoiserLayoutVersion = 1;

    /// <inheritdoc/>
    protected override void RegisterState(ModelStateRegistry<T> state)
    {
        base.RegisterState(state);
        if (!_useNativeMode) return;
        state.DeclareLayoutVersion("MGTSD.$denoiserLayout", DenoiserLayoutVersion, _ => { });
        state.RefuseLayoutsBelow("MGTSD.$denoiserLayout", DenoiserLayoutVersion, _ =>
            "This MGTSD was saved by an older version, whose denoiser was told the noise level as a single number that is the "
            + "same for almost clean and for pure-noise values. These weights cannot be carried over. Train the model again.");
    }

    private void ExtractLayerReferences()
    {
        int idx = 0;
        if (idx < Layers.Count) _inputProjection = Layers[idx++];
        _denoisingLayers.Clear();
        while (idx < Layers.Count - 1) _denoisingLayers.Add(Layers[idx++]);
        if (idx < Layers.Count) _outputProjection = Layers[idx++];
    }

    #endregion

    #region NeuralNetworkBase Overrides

    /// <inheritdoc />
    public override bool SupportsTraining => _useNativeMode;

    /// <inheritdoc />
    public override InputContractManifest GetInputContract(int[]? inputShape = null)
        => WindowBatchContract(inputShape, _useNativeMode);

    /// <inheritdoc />
    // The native core reads its input as ONE series, so a [B, L, F] batch is predicted row by row (#2915). An ONNX
    // graph gets the whole batch, as before: it declares its own batch axis, which may be a fixed size.
    protected override Tensor<T> PredictCore(Tensor<T> input)
        => _useNativeMode ? PredictEachRow(AsWindowBatch(input), ForwardNative) : ForecastOnnx(input);

    /// <summary>Windows stacked as <c>[B, L]</c>, given the <c>[B, L, 1]</c> layout the per-row forecast splits.</summary>
    private Tensor<T> AsWindowBatch(Tensor<T> input)
        => input.Rank == 2 && input.Shape[1] == _contextLength
            ? Engine.Reshape(input, new[] { input.Shape[0], input.Shape[1], 1 })
            : input;

    /// <summary>A training input as one row per window: <c>[B, L]</c> from <c>[L]</c>, <c>[L, 1]</c>, <c>[B, L]</c> or <c>[B, L, 1]</c>.</summary>
    private Tensor<T> TrainingWindows(Tensor<T> input)
    {
        int rows = input.Rank < 2 || (input.Length == _contextLength && input.Length != input.Shape[0] * _contextLength)
            ? 1
            : input.Shape[0];
        return Engine.Reshape(input, new[] { rows, input.Length / rows });
    }

    /// <summary>
    /// Tape-aware training forward. Runs the existing Layers stack as a
    /// deterministic context → forecast regression head so
    /// <c>NeuralNetworkBase.TrainWithTape</c> can record the tape, compute the
    /// user-injected loss, and step the optimizer.
    /// </summary>
    /// <remarks>
    /// Same bug family as CCDM / TimeDiff / TimeGrad / TSDiff: custom Train
    /// hand-built DDPM noise perturbation and fed <c>_denoisingLayers</c> a
    /// [noisyTarget | condHidden | t-embedding] tensor whose last-dim didn't
    /// match the layers' baked-in hiddenDim input sizes, then called
    /// <c>_optimizer.UpdateParameters(Layers)</c> without backward.
    /// Multi-granularity DDPM reverse process with guidance weighting stays
    /// in <see cref="ForwardNative"/> for probabilistic inference via
    /// <see cref="Predict"/>/<see cref="Forecast"/>.
    /// </remarks>
    /// <summary>
    /// Paper-faithful DDPM training step (x0-parameterization; MG-TSD §3, Ho et al. 2020).
    /// </summary>
    /// <remarks>
    /// Samples a diffusion timestep t and Gaussian noise ε, then trains the denoising network
    /// to reconstruct the clean (RevIN-normalized) target x_0 from the noised sample
    /// x_t = √ᾱ_t·x_0 + √(1-ᾱ_t)·ε conditioned on the encoded history — the x0-prediction form of
    /// the DDPM objective. x0-prediction (rather than ε-prediction) keeps the regression target
    /// FIXED across steps, so the loss is driveable toward 0 on a memorization task; the
    /// ε-prediction loss instead has an irreducible noise floor. Crucially, the denoising network
    /// here learns every granularity the sampler generates, on the SAME [x_t | cond | guidance | t] pack used at inference
    /// (<see cref="ForwardNative"/>), so its shared BatchNorm layers see one consistent feature
    /// width in both paths — fixing the train(128)/inference(177) shape mismatch that previously
    /// made the whole training-test family throw broadcast errors (issue #1464).
    /// </remarks>
    /// <summary>
    /// Route the base class's TrainWithTape path through the constructor's
    /// paper-aligned Adam optimizer (fixed lr=1e-5) rather than the framework
    /// default Adam (lr=1e-3). The default optimizer oversteps this
    /// diffusion denoiser on single-batch probes, producing the
    /// "loss(200 iters) > loss(50 iters)" pattern in
    /// MoreData_ShouldNotDegrade. Without this override, the
    /// `_optimizer = ...` field assignment in the ctor would only be
    /// observable through direct field access; the base class's TrainWithTape
    /// path resolves its optimizer through GetOrCreateBaseOptimizer, which
    /// returns its own default Adam unless an override (this) is provided.
    /// </summary>
    protected override IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> GetOrCreateBaseOptimizer()
    {
        return _optimizer ?? base.GetOrCreateBaseOptimizer();
    }

    /// <inheritdoc/>
    /// <remarks>
    /// Each step draws a diffusion timestep and noise for every window and granularity from the step counter's seed. The
    /// clean targets are the horizon normalized by its own window's statistics and averaged to each granularity (Fan et
    /// al. 2024, Sec. 3.2); a level is guided by the next coarser one, as <see cref="ForwardNative"/> generates them.
    /// </remarks>
    protected override void OnTrainingStepStarting(Tensor<T> input, Tensor<T> target)
    {
        base.OnTrainingStepStarting(input, target);
        int fh = _forecastHorizon;
        using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        var windows = TrainingWindows(input);
        int batch = windows.Shape[0];
        if (target.Length < batch || target.Length % batch != 0)
            throw new ArgumentException(
                $"MGTSD got {batch} windows and a target of {target.Length} values; every window needs its own horizon.", nameof(target));

        NormalizeInstanceReversibly(windows, out var mean, out var std);
        var horizons = Engine.Reshape(target, new[] { batch, target.Length / batch });
        if (horizons.Shape[1] > fh)
            horizons = Engine.TensorNarrow(horizons, 1, 0, fh).Contiguous();
        else if (horizons.Shape[1] < fh)
            horizons = Engine.TensorConcatenate(new[] { horizons, new Tensor<T>(new[] { batch, fh - horizons.Shape[1] }) }, 1);
        var finest = Engine.TensorDivide(Engine.TensorSubtract(horizons, mean), std);

        int rows = batch * _numGranularities;
        var (coarsen, guide) = GranularityMaps();
        var x0 = Engine.Reshape(Engine.TensorMatMul(finest, coarsen), new[] { rows, fh });
        var guidance = Engine.Reshape(Engine.TensorMatMul(finest, guide), new[] { rows, fh });

        int baseSeed = Architecture?.RandomSeed ?? 12345;
        var trainRand = RandomHelper.CreateSeededRandom(baseSeed + _trainStepCounter);
        _trainStepCounter++;
        var timesteps = new int[rows];
        for (int r = 0; r < rows; r++) timesteps[r] = trainRand.Next(_diffusionSteps);

        var noise = new Tensor<T>(new[] { rows, fh });
        SeededNoiseTensors.WriteStandardNormal(noise.AsWritableSpan(), trainRand);
        var perRow = new[] { rows, 1 };
        var stepIndex = new Tensor<int>(new[] { rows }, new Vector<int>(timesteps));
        var signalScale = Engine.Reshape(Engine.TensorIndexSelect(Tensor<T>.FromVector(_sqrtAlphasCumprod), stepIndex, 0), perRow);
        var noiseScale = Engine.Reshape(Engine.TensorIndexSelect(Tensor<T>.FromVector(_sqrtOneMinusAlphasCumprod), stepIndex, 0), perRow);

        // A coarse level fills only its first positions; the rest of its row stays zero, as in the sampler's pack.
        _trainNoised = Engine.TensorMultiply(
            Engine.TensorAdd(Engine.TensorMultiply(x0, signalScale), Engine.TensorMultiply(noise, noiseScale)),
            Engine.Reshape(Engine.TensorTile(GranularityMask(), new[] { batch, 1 }), new[] { rows, fh }));
        // The first dense layer of the denoiser is the learned projection of the step embedding, as in TSDiff and TimeDiff.
        // The step used to be the one value sin(2 pi t / (T - 1)), about 0 at the first, the middle and the last step alike.
        _trainGuidanceAndStep = Engine.TensorConcatenate(new[] { guidance, DiffusionTimestepEmbeddings(timesteps) }, 1);
        _trainX0 = Engine.Reshape(x0, new[] { batch, _numGranularities * fh });
    }

    /// <summary>The number of forecast steps at granularity <paramref name="level"/> (0 is the coarsest).</summary>
    private int GranularityLength(int level)
        => Math.Max(1, _forecastHorizon / (1 << (_numGranularities - 1 - level)));

    /// <summary>
    /// The <c>[H, G * H]</c> maps that turn a horizon into all its granularities at once: block averages, each level in
    /// its own H columns, and each level's guidance, the next coarser level repeated to its length and weighted.
    /// </summary>
    private (Tensor<T> Coarsen, Tensor<T> Guide) GranularityMaps()
    {
        int fh = _forecastHorizon;
        int columns = _numGranularities * fh;
        var coarsen = new double[fh * columns];
        var guide = new double[fh * columns];
        for (int g = 0; g < _numGranularities; g++)
        {
            int length = GranularityLength(g);
            var stepsInCell = new int[length];
            for (int i = 0; i < fh; i++) stepsInCell[i * length / fh]++;
            for (int i = 0; i < fh; i++)
            {
                int cell = i * length / fh;
                coarsen[(i * columns) + (g * fh) + cell] = 1.0 / stepsInCell[cell];
            }

            if (g == 0) continue;
            int coarser = GranularityLength(g - 1);
            for (int position = 0; position < length; position++)
            {
                int source = ((g - 1) * fh) + Math.Min(position * coarser / length, coarser - 1);
                for (int i = 0; i < fh; i++)
                    guide[(i * columns) + (g * fh) + position] = _guidanceWeight * coarsen[(i * columns) + source];
            }
        }

        var shape = new[] { fh, columns };
        return (new Tensor<T>(shape, new Vector<T>(ConversionsHelper.FromDoubles<T>(coarsen))),
            new Tensor<T>(shape, new Vector<T>(ConversionsHelper.FromDoubles<T>(guide))));
    }

    /// <summary>A <c>[1, G * H]</c> row with ones at the positions each granularity fills.</summary>
    private Tensor<T> GranularityMask()
    {
        var mask = new double[_numGranularities * _forecastHorizon];
        for (int g = 0; g < _numGranularities; g++)
            for (int i = 0; i < GranularityLength(g); i++) mask[(g * _forecastHorizon) + i] = 1.0;
        return new Tensor<T>(new[] { 1, mask.Length }, new Vector<T>(ConversionsHelper.FromDoubles<T>(mask)));
    }

    /// <inheritdoc/>
    protected override (Tensor<T> Input, Tensor<T>? Target) PrepareTrainingPair(Tensor<T> input, Tensor<T>? target, long draw)
        => (input, _trainX0 ?? target);

    /// <inheritdoc/>
    protected override void OnTrainingStepEnded(bool succeeded)
    {
        _trainX0 = null;
        _trainNoised = null;
        _trainGuidanceAndStep = null;
        base.OnTrainingStepEnded(succeeded);
    }

    /// <inheritdoc />
    // The noise draw of the denoising objective.
    private protected override bool StepHooksChangeTraining => true;

    /// <summary>
    /// Tape-aware training forward: runs the denoising network as an x0-predictor on the step's draw, over the same
    /// [x_t | cond | guidance | t] pack used at inference. Returns the predicted clean targets of every window at every
    /// granularity, <c>[B, G * H]</c>; outside a training step there is no draw, and it returns the finest level's
    /// prediction <c>[B, H]</c> from zeros.
    /// </summary>
    public override Tensor<T> ForwardForTraining(Tensor<T> input)
    {
        if (!_useNativeMode)
            throw new InvalidOperationException("Training is only supported in native mode.");

        var conditioned = NormalizeInstanceReversibly(TrainingWindows(input), out _, out _);
        int batch = conditioned.Shape[0];
        Tensor<T> condHidden = _inputProjection is not null ? _inputProjection.Forward(conditioned) : conditioned;

        int segLen = _forecastHorizon;
        int condWidth = condHidden.Length / batch;
        int condLen = Math.Min(condWidth, _hiddenDimension);
        int levels = _trainX0 is null ? 1 : _numGranularities;
        int rows = batch * levels;

        // The SAME [x_t | cond | guidance | t] pack used at inference. x_t, the guidance and the timesteps are this step's
        // draw, made by OnTrainingStepStarting; a compiled plan fills them in again before every replay. The conditioning
        // stays on the tape: it used to be cut off with a stop-gradient, so the input projection kept its random weights.
        var noised = Training.CompiledStepRandom<T>.Draw(new[] { rows, segLen }, t => CopyDraw(_trainNoised, t));
        var guidanceAndStep = Training.CompiledStepRandom<T>.Draw(new[] { rows, segLen + DiffusionTimestepEmbeddingDim }, t => CopyDraw(_trainGuidanceAndStep, t));
        var conditioning = Engine.Reshape(condHidden, new[] { batch, condWidth });
        if (condLen < condWidth) conditioning = Engine.TensorNarrow(conditioning, 1, 0, condLen).Contiguous();
        if (levels > 1) conditioning = Engine.TensorRepeatInterleave(conditioning, levels, 0);

        var predicted = Engine.TensorConcatenate(new[] { noised, conditioning, guidanceAndStep }, 1);
        foreach (var layer in _denoisingLayers) predicted = layer.Forward(predicted);
        if (_outputProjection is not null) predicted = _outputProjection.Forward(predicted);
        if (_trainX0 is null) return predicted;

        // The sampler reads only the positions a granularity fills, so only those are fitted.
        return Engine.TensorMultiply(Engine.Reshape(predicted, new[] { batch, levels * segLen }), GranularityMask());
    }

    /// <summary>Copies this step's draw into the forward's tensor; zeros outside a training step.</summary>
    private static void CopyDraw(Tensor<T>? draw, Tensor<T> destination)
    {
        if (draw is not null) draw.AsSpan().CopyTo(destination.AsWritableSpan());
    }

    /// <summary>
    /// Per-instance (RevIN) statistics over the input series: mean and (eps-stabilized) std.
    /// </summary>
    private (T mean, T std) ComputeInstanceStats(Tensor<T> input)
    {
        int len = Math.Max(1, input.Length);
        T mean = NumOps.Zero;
        double sumSquares = 0.0;
        if (input.Length > 0)
        {
            // Whole-series mean and population variance, the sum of squares in double so a Half sum past 65504
            // does not make the std infinite.
            using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
            var flat = Engine.Reshape(input.Contiguous(), new[] { input.Length });
            mean = NumOps.Divide(Engine.TensorSum(flat), NumOps.FromDouble(len));
            sumSquares = TensorReductionHelper.SumOfSquaresAsDouble(Engine, Engine.TensorSubtractScalar(flat, mean));
        }
        T std = NumOps.FromDouble(Math.Sqrt(sumSquares / len + 1e-5));
        return (mean, std);
    }

    // UpdateParameters was an empty override, silently dropping every restore. The base
    // distributes the vector over the declared enumeration.
    /// <inheritdoc />
    public override ModelMetadata<T> GetModelMetadata() => new()
    {
        AdditionalInfo = new Dictionary<string, object> { { "NetworkType", "MGTSD" }, { "ContextLength", _contextLength }, { "ForecastHorizon", _forecastHorizon }, { "HiddenDimension", _hiddenDimension }, { "DiffusionSteps", _diffusionSteps }, { "NumGranularities", _numGranularities }, { "GuidanceWeight", _guidanceWeight }, { "UseNativeMode", _useNativeMode } },
        ModelDataProvider = () => _useNativeMode ? this.Serialize() : Array.Empty<byte>()
    };




    #endregion

    #region IForecastingModel Implementation

    /// <inheritdoc />
    protected override Tensor<T> ForecastCore(Tensor<T> historicalData, double[]? quantiles) { if (_useNativeMode && historicalData is not null && AsWindowBatch(historicalData) is { Rank: 3 } windows && windows.Shape[0] > 1) return PredictEachRow(windows, row => ForecastCore(row, quantiles)); if (historicalData is null) throw new ArgumentNullException(nameof(historicalData)); if (quantiles is not null && quantiles.Length > 0) throw new NotSupportedException("MGTSD does not support quantile forecasting. Pass null for point forecasts."); return _useNativeMode ? ForwardNative(historicalData) : ForecastOnnx(historicalData); }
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
    public override Dictionary<string, T> GetFinancialMetrics() { T lastLoss = LastLoss is not null ? LastLoss : NumOps.Zero; return new Dictionary<string, T> { ["ContextLength"] = NumOps.FromDouble(_contextLength), ["ForecastHorizon"] = NumOps.FromDouble(_forecastHorizon), ["NumGranularities"] = NumOps.FromDouble(_numGranularities), ["LastLoss"] = lastLoss }; }

    #endregion

    #region Forward/Backward Pass

    /// <summary>
    /// A univariate window [B, L, 1] as the [B, L] rows the input projection reads, as the training forward reshapes
    /// it. Left rank 3, the projection acted on each time step's single value, and the conditioning slots took the
    /// first HiddenDimension values of that per-step output: the oldest step's projection, so the latest
    /// observations never reached the denoiser (#3099).
    /// </summary>
    private static Tensor<T> WindowRows(Tensor<T> conditioned)
    {
        if (conditioned.Rank == 3 && conditioned.Shape[2] == 1)
            return conditioned.Reshape(new[] { conditioned.Shape[0], conditioned.Shape[1] });
        if (conditioned.Rank == 1)
            return conditioned.Reshape(new[] { 1, conditioned.Length });
        return conditioned;
    }

    /// <summary>
    /// Multi-granularity DDPM reverse process with coarse-to-fine guided denoising.
    /// MG-TSD generates predictions at multiple temporal granularities (coarse → fine) and
    /// uses coarser predictions to guide finer-grained diffusion via the guidance weight.
    /// </summary>
    private Tensor<T> ForwardNative(Tensor<T> input)
    {
        var conditioned = ApplyInstanceNormalization(input);
        bool addedBatchDim = false;
        if (conditioned.Rank == 1) { conditioned = conditioned.Reshape(new[] { 1, conditioned.Length }); addedBatchDim = true; }
        conditioned = WindowRows(conditioned);

        Tensor<T> condHidden;
        if (_inputProjection is not null)
            condHidden = _inputProjection.Forward(conditioned);
        else
            condHidden = conditioned;

        int outputLen = _forecastHorizon;

        // RevIN: capture the input's instance statistics to de-normalize the forecast at the end,
        // mirroring the normalization applied to the training target in Train(). The denoising
        // network operates entirely in the normalized domain (its conditioning comes from the
        // instance-normalized history), so without de-normalization the forecast is invariant to
        // input scale/shift (ScaledInput_ShouldChangeOutput) and collapses to the same values for
        // different constant inputs (DifferentInputs_ShouldProduceDifferentOutputs).
        var (inMean, inStd) = ComputeInstanceStats(input);

        // Point-forecast inference must be DETERMINISTIC (Predict/Clone must reproduce the same
        // output for the same input + weights), so the DDPM reverse process is driven by a seeded
        // RNG keyed off the architecture seed rather than a fresh cryptographic RNG. Clone copies
        // the same Architecture (hence the same seed), so the cloned model walks an identical
        // noise trajectory. This is the established "deterministic point-forecast" convention for
        // the foundation forecasters.
        int diffusionSeed = Architecture?.RandomSeed ?? 12345;
        var rand = RandomHelper.CreateSeededRandom(diffusionSeed);

        // Multi-granularity: generate coarse predictions first, then refine
        // Granularity levels: g=0 (coarsest, len/2^(G-1)) to g=G-1 (finest, full length)
        Tensor<T>? coarseGuidance = null;

        // Per-step posterior coefficients (Ho et al. 2020, eqs. 6-7) and timestep embeddings, computed once
        // for the whole schedule; the reverse loop reads step t from these tables.
        var stepEmbeddings = DiffusionTimestepEmbeddings(Enumerable.Range(0, _diffusionSteps).ToArray());
        T[] coefX0Table, coefXtTable, sigmaTable;
        using (new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>())
        {
            T eps10Table = NumOps.FromDouble(1e-10);
            var betas = Tensor<T>.FromVector(_betas);
            var alphas = Tensor<T>.FromVector(_alphas);
            var abar = Tensor<T>.FromVector(_alphasCumprod);
            var ones = Engine.TensorFullLike(abar, NumOps.One);
            // alpha-bar_{t-1}, with alpha-bar_{-1} = 1.
            var abarPrev = _diffusionSteps > 1
                ? Engine.TensorConcatenate(new[] { Engine.TensorNarrow(ones, 0, 0, 1), Engine.TensorNarrow(abar, 0, 0, _diffusionSteps - 1) }, 0)
                : Engine.TensorNarrow(ones, 0, 0, 1);
            var oneMinusAbar = Engine.TensorAddScalar(Engine.TensorSubtract(ones, abar), eps10Table);
            var oneMinusAbarPrev = Engine.TensorAddScalar(Engine.TensorSubtract(ones, abarPrev), eps10Table);
            coefX0Table = Engine.TensorDivide(Engine.TensorMultiply(Engine.TensorSqrt(abarPrev), betas), oneMinusAbar).ToArray();
            coefXtTable = Engine.TensorDivide(Engine.TensorMultiply(Engine.TensorSqrt(alphas), oneMinusAbarPrev), oneMinusAbar).ToArray();
            sigmaTable = Engine.TensorSqrt(Engine.TensorDivide(Engine.TensorMultiply(betas, oneMinusAbarPrev), oneMinusAbar)).ToArray();
        }

        for (int g = 0; g < _numGranularities; g++)
        {
            // Compute granularity-specific output length
            int granLen = GranularityLength(g);

            // Start from noise
            var xt = new Tensor<T>(new[] { 1, granLen });
            for (int i = 0; i < granLen; i++)
                xt.Data.Span[i] = SampleStandardNormal(rand);

            // Pack layout is constant across the reverse-diffusion steps:
            // [x_t | condHidden | coarseGuidance | timestep embedding]. Only the x_t segment and the
            // timestep embedding change per step, so allocate the denoising-input buffer ONCE
            // per granularity and pre-fill the conditioning + guidance segments here instead of
            // rebuilding a fresh tensor and re-copying those segments on every one of the
            // _diffusionSteps iterations (issue #1464: per-step allocation + scalar-copy overhead).
            // The denoising network's input length is held CONSTANT across granularities so the
            // shared denoising layers — whose BatchNorm caches fixed per-feature statistics on its
            // first forward — see the same feature dimension at every granularity. The x_t and
            // coarse-guidance segments are sized to the maximum granularity length
            // (_forecastHorizon) and zero-padded beyond the current granularity's granLen; only the
            // first granLen denoiser outputs are consumed in the DDPM update below. Without this,
            // denoiseLen drifted per granularity (g0 = granLen0 + cond + 0 + 1 = 135,
            // g1 = granLen1 + cond + guideLen1 + 1 = 147, ...) and BatchNorm threw a broadcast
            // shape mismatch on the second granularity (issue #1464; previously masked because the
            // 21,504-wide layers timed the test out before inference was reached).
            int segLen = _forecastHorizon;
            int condLen = Math.Min(condHidden.Length, _hiddenDimension);
            int denoiseLen = segLen + condLen + segLen + DiffusionTimestepEmbeddingDim;
            var denoisingInput = new Tensor<T>(new[] { 1, denoiseLen });
            var denoiseSpan = denoisingInput.Data.Span;
            int condOffset = segLen;
            int guideOffset = segLen + condLen;
            int timestepOffset = segLen + condLen + segLen;
            int xtFill = Math.Min(granLen, segLen);

            // condHidden segment — invariant across steps.
            condHidden.Data.Span.Slice(0, condLen).CopyTo(denoiseSpan.Slice(condOffset, condLen));

            // coarse-guidance segment (upsampled to granLen, weighted, zero-padded to segLen) —
            // also invariant across steps.
            if (coarseGuidance is not null)
            {
                T guidanceWeightT = NumOps.FromDouble(_guidanceWeight);
                int guideFill = Math.Min(granLen, segLen);
                if (guideFill > 0)
                {
                    // Nearest-index upsample of the coarse level, weighted, written into its segment.
                    var coarseIndex = new int[guideFill];
                    for (int i = 0; i < guideFill; i++)
                        coarseIndex[i] = Math.Min(i * coarseGuidance.Length / Math.Max(1, granLen), coarseGuidance.Length - 1);
                    var coarseFlat = Engine.Reshape(coarseGuidance.Contiguous(), new[] { coarseGuidance.Length });
                    var weighted = Engine.TensorMultiplyScalar(
                        Engine.TensorIndexSelect(coarseFlat, new Tensor<int>(new[] { guideFill }, new Vector<int>(coarseIndex)), 0),
                        guidanceWeightT);
                    weighted.AsSpan().CopyTo(denoiseSpan.Slice(guideOffset, guideFill));
                }
            }

            // DDPM reverse process at this granularity
            for (int t = _diffusionSteps - 1; t >= 0; t--)
            {
                // Refresh only the per-step segments: x_t (zero-padded to segLen) and the
                // timestep embedding. The padding region [xtFill, segLen) stays zero across steps.
                xt.Data.Span.Slice(0, xtFill).CopyTo(denoiseSpan.Slice(0, xtFill));
                stepEmbeddings.AsSpan().Slice(t * DiffusionTimestepEmbeddingDim, DiffusionTimestepEmbeddingDim)
                    .CopyTo(denoiseSpan.Slice(timestepOffset, DiffusionTimestepEmbeddingDim));

                // The denoising network predicts the clean sample x̂_0 (x0-parameterization,
                // matching the training objective in ForwardForTraining), NOT the noise ε.
                var x0Pred = denoisingInput;
                foreach (var layer in _denoisingLayers) x0Pred = layer.Forward(x0Pred);
                if (_outputProjection is not null) x0Pred = _outputProjection.Forward(x0Pred);

                // Posterior q(x_{t-1} | x_t, x̂_0) mean + variance (Ho et al. 2020, eqs. 6–7):
                //   μ = (√ᾱ_{t-1}·β_t / (1-ᾱ_t))·x̂_0 + (√α_t·(1-ᾱ_{t-1}) / (1-ᾱ_t))·x_t
                //   σ² = β_t·(1-ᾱ_{t-1}) / (1-ᾱ_t)
                T coefX0 = coefX0Table[t];
                T coefXt = coefXtTable[t];
                T sigmaT = t > 0 ? sigmaTable[t] : NumOps.Zero;

                // Vectorised posterior step:
                //   mean = coefX0·x̂_0 + coefXt·x_t
                //   x_{t-1} = mean + σ_t·z   (z = 0 when t = 0)
                // Build the mean as Engine.TensorAdd(scaled_x0, scaled_xt) so
                // the per-element multiply/add runs in SIMD instead of a
                // per-position NumOps chain. Noise sampling is inherently
                // per-element, but we collect z once into a tensor and add
                // it via TensorAdd + TensorMultiplyScalar — same SIMD path.
                int len = Math.Min(granLen, xt.Length);
                if (len > 0)
                {
                    var x0Aligned = x0Pred.Length >= len
                        ? Engine.TensorNarrow(
                            x0Pred.Rank == 2 ? x0Pred : Engine.Reshape(x0Pred, new[] { 1, x0Pred.Length }),
                            dim: x0Pred.Rank == 2 ? 1 : 0, start: 0, length: len)
                        : x0Pred;
                    var xtAligned = Engine.TensorNarrow(
                        xt.Rank == 2 ? xt : Engine.Reshape(xt, new[] { 1, xt.Length }),
                        dim: xt.Rank == 2 ? 1 : 0, start: 0, length: len);
                    var scaledX0 = Engine.TensorMultiplyScalar(x0Aligned, coefX0);
                    var scaledXt = Engine.TensorMultiplyScalar(xtAligned, coefXt);
                    var meanTensor = Engine.TensorAdd(scaledX0, scaledXt);
                    Tensor<T> next = meanTensor;
                    if (t > 0)
                    {
                        var zData = new T[len];
                        for (int i = 0; i < len; i++) zData[i] = SampleStandardNormal(rand);
                        var z = new Tensor<T>(meanTensor._shape, new Vector<T>(zData));
                        var scaledZ = Engine.TensorMultiplyScalar(z, sigmaT);
                        next = Engine.TensorAdd(meanTensor, scaledZ);
                    }
                    next.Data.Span.Slice(0, len).CopyTo(xt.Data.Span.Slice(0, len));
                }
            }

            coarseGuidance = xt; // This granularity's output guides the next finer level
        }

        // Final output from finest granularity (in normalized space) — de-normalize via RevIN so
        // the forecast carries the input series' scale/offset.
        var result = coarseGuidance ?? new Tensor<T>(new[] { 1, outputLen });
        using (new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>())
        {
            // x * std + mean over the whole forecast.
            result = Engine.TensorAddScalar(Engine.TensorMultiplyScalar(result, inStd), inMean);
        }

        if (addedBatchDim && result.Rank == 2 && result.Shape[0] == 1) result = result.Reshape(new[] { result.Shape[1] });
        return result;
    }

    /// <inheritdoc />
    protected override Tensor<T> ForecastOnnx(Tensor<T> input) { if (OnnxSession == null) throw new InvalidOperationException("ONNX session is not initialized."); int batchSize = input.Rank > 1 ? input.Shape[0] : 1; int seqLen = input.Rank > 1 ? input.Shape[1] : input.Length; int features = input.Rank > 2 ? input.Shape[2] : 1; var inputData = new float[batchSize * seqLen * features]; NumOps.ToFloatSpan(input.AsSpan().Slice(0, Math.Min(input.Length, inputData.Length)), inputData.AsSpan(0, Math.Min(input.Length, inputData.Length))); var inputTensor = new OnnxTensors.DenseTensor<float>(inputData, new[] { batchSize, seqLen, features }); string inputName = OnnxSession.InputMetadata.Keys.FirstOrDefault() ?? "input"; var inputs = new List<NamedOnnxValue> { NamedOnnxValue.CreateFromTensor(inputName, inputTensor) }; using var results = OnnxSession.Run(inputs); var outputTensor = results.First().AsTensor<float>(); var outputShape = outputTensor.Dimensions.ToArray(); var output = new Tensor<T>(outputShape); int totalElements = 1; foreach (var dim in outputShape) totalElements *= dim; NumOps.FromFloatSpan(outputTensor.ToDenseTensor().Buffer.Span.Slice(0, Math.Min(totalElements, output.Length)), output.Data.Span.Slice(0, Math.Min(totalElements, output.Length))); return output; }

    #endregion

    #region ITrainingObjectiveProvider

    /// <summary>MG-TSD optimizes the multi-granularity x0-prediction DDPM denoising objective.</summary>
    TrainingObjectiveKind ITrainingObjectiveProvider<T>.TrainingObjectiveKind =>
        TrainingObjectiveKind.DiffusionDenoising;

    /// <summary>The supplied forecast target IS the finest-granularity x_0 the denoiser learns to recover.</summary>
    Tensor<T> ITrainingObjectiveProvider<T>.ResolveTrainingTarget(Tensor<T> input, Tensor<T> proposedTarget)
        => proposedTarget;

    /// <summary>
    /// Evaluates MG-TSD's multi-granularity x0-prediction denoising objective deterministically
    /// over a fixed grid of <see cref="TimeSeriesFoundationModelBase{T}.DeterministicDenoisingObjectiveRows"/>
    /// diffusion timesteps and fixed-seed noise, matching the training objective in
    /// <see cref="OnTrainingStepStarting"/> and <see cref="ForwardForTraining"/>.
    /// </summary>
    T ITrainingObjectiveProvider<T>.EvaluateTrainingObjective(Tensor<T> input, Tensor<T> target)
    {
        if (!_useNativeMode)
            throw new InvalidOperationException("The training objective is only defined in native mode.");

        bool wasTraining = IsTrainingMode;
        try
        {
            if (wasTraining) SetTrainingMode(false);
            return EvaluateDenoisingObjective(input, target);
        }
        finally
        {
            if (wasTraining) SetTrainingMode(true);
        }
    }

    private T EvaluateDenoisingObjective(Tensor<T> input, Tensor<T> target)
    {
        int fh = _forecastHorizon;
        using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();

        var windows = TrainingWindows(input);
        int batch = windows.Shape[0];
        if (target.Length < batch || target.Length % batch != 0)
            throw new ArgumentException(
                $"MGTSD got {batch} windows and a target of {target.Length} values; every window needs its own horizon.", nameof(target));

        var conditioned = NormalizeInstanceReversibly(windows, out var mean, out var std);
        var horizons = Engine.Reshape(target, new[] { batch, target.Length / batch });
        if (horizons.Shape[1] > fh)
            horizons = Engine.TensorNarrow(horizons, 1, 0, fh).Contiguous();
        else if (horizons.Shape[1] < fh)
            horizons = Engine.TensorConcatenate(new[] { horizons, new Tensor<T>(new[] { batch, fh - horizons.Shape[1] }) }, 1);
        var finest = Engine.TensorDivide(Engine.TensorSubtract(horizons, mean), std);

        int baseRows = checked(batch * _numGranularities);
        var (coarsen, guide) = GranularityMaps();
        var x0Base = Engine.Reshape(Engine.TensorMatMul(finest, coarsen), new[] { baseRows, fh });
        var guidanceBase = Engine.Reshape(Engine.TensorMatMul(finest, guide), new[] { baseRows, fh });

        Tensor<T> condHidden = _inputProjection is not null ? _inputProjection.Forward(conditioned) : conditioned;
        int condWidth = condHidden.Length / batch;
        int condLen = Math.Min(condWidth, _hiddenDimension);
        var condBase = Engine.Reshape(condHidden, new[] { batch, condWidth });
        if (condLen < condWidth) condBase = Engine.TensorNarrow(condBase, 1, 0, condLen).Contiguous();
        if (_numGranularities > 1) condBase = Engine.TensorRepeatInterleave(condBase, _numGranularities, 0);

        int gridCount = DeterministicDenoisingObjectiveRows;
        int totalRows = checked(gridCount * baseRows);
        var rand = RandomHelper.CreateSeededRandom(Architecture?.RandomSeed ?? 12345);
        var masks = Engine.Reshape(GranularityMask(), new[] { _numGranularities, fh });

        // Only elementwise means can be reduced independently. Custom losses may compare
        // rows, so give them the original layout once, without retaining denoiser activations.
        const int maxRows = 2048;
        bool meanLoss = LossFunction.GetType() == typeof(MeanSquaredErrorLoss<T>)
            || LossFunction.GetType() == typeof(MeanAbsoluteErrorLoss<T>);
        var allPredictions = meanLoss ? null : new Tensor<T>(new[] { totalRows, fh });
        double weightedLoss = 0;
        for (int offset = 0; offset < totalRows;)
        {
            BuildCancellation.ThrowIfRequested();
            int rows = Math.Min(maxRows, totalRows - offset);
            var timesteps = new int[rows];
            var indices = new int[rows];
            var levels = new int[rows];
            // Preserve the grid-major order and the single seeded stream across chunk boundaries.
            for (int r = 0; r < rows; r++)
            {
                int q = (offset + r) / baseRows;
                timesteps[r] = (int)((long)q * _diffusionSteps / gridCount);
                indices[r] = (offset + r) % baseRows;
                levels[r] = indices[r] % _numGranularities;
            }

            var rowIndex = new Tensor<int>(new[] { rows }, new Vector<int>(indices));
            var x0Tiled = Engine.TensorIndexSelect(x0Base, rowIndex, 0);
            var guidanceTiled = Engine.TensorIndexSelect(guidanceBase, rowIndex, 0);
            var condTiled = Engine.TensorIndexSelect(condBase, rowIndex, 0);
            var maskTiled = Engine.TensorIndexSelect(masks, new Tensor<int>(new[] { rows }, new Vector<int>(levels)), 0);
            var noise = new Tensor<T>(new[] { rows, fh });
            SeededNoiseTensors.WriteStandardNormal(noise.AsWritableSpan(), rand);
            var perRow = new[] { rows, 1 };
            var stepIndex = new Tensor<int>(new[] { rows }, new Vector<int>(timesteps));
            var signalScale = Engine.Reshape(Engine.TensorIndexSelect(Tensor<T>.FromVector(_sqrtAlphasCumprod), stepIndex, 0), perRow);
            var noiseScale = Engine.Reshape(Engine.TensorIndexSelect(Tensor<T>.FromVector(_sqrtOneMinusAlphasCumprod), stepIndex, 0), perRow);

            var noised = Engine.TensorMultiply(
                Engine.TensorAdd(Engine.TensorMultiply(x0Tiled, signalScale), Engine.TensorMultiply(noise, noiseScale)),
                maskTiled);
            var stepEmb = DiffusionTimestepEmbeddings(timesteps);
            var pack = Engine.TensorConcatenate(new[] { noised, condTiled, guidanceTiled, stepEmb }, 1);

            var predicted = pack;
            foreach (var layer in _denoisingLayers) predicted = layer.Forward(predicted);
            if (_outputProjection is not null) predicted = _outputProjection.Forward(predicted);

            predicted = Engine.TensorMultiply(predicted, maskTiled);
            if (allPredictions is null)
                weightedLoss += NumOps.ToDouble(LossFunction.ComputeLoss(predicted, x0Tiled)) * rows;
            else
                predicted.AsSpan().CopyTo(allPredictions.AsWritableSpan().Slice(offset * fh, rows * fh));
            offset += rows;
        }

        if (allPredictions is null) return NumOps.FromDouble(weightedLoss / totalRows);

        // ForwardForTraining and PrepareTrainingPair give each window all its granularities
        // as columns. Keep that layout, even if a denoiser chunk split a window. ComputeLoss
        // flattens its arguments, which changes how a row-wise custom loss reduces the data.
        var lossShape = new[] { checked(gridCount * batch), checked(_numGranularities * fh) };
        var prediction = Engine.Reshape(allPredictions, lossShape);
        var truth = Engine.Reshape(Engine.TensorTile(x0Base, new[] { gridCount, 1 }), lossShape);
        return LossFunction.ComputeTapeLoss(prediction, truth)[0];
    }

    #endregion
}
