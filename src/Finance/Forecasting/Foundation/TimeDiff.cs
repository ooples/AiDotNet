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
using AiDotNet.TimeSeries;
using Microsoft.ML.OnnxRuntime;
using OnnxTensors = Microsoft.ML.OnnxRuntime.Tensors;

using AiDotNet.Finance.Base;
namespace AiDotNet.Finance.Forecasting.Foundation;

/// <summary>
/// TimeDiff — Non-autoregressive Conditional Diffusion Models for Time Series Prediction.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// TimeDiff extends DDPM with future-mixup training augmentation and autoregressive initialization
/// at inference for high-quality non-autoregressive time series forecasting.
/// </para>
/// <para><b>For Beginners:</b> TimeDiff improves diffusion-based forecasting with two clever
/// tricks. During training, it mixes future values into the input (future-mixup) to help the
/// model learn what comes next. During prediction, it uses an initial rough forecast to guide
/// the diffusion process, producing all future values at once rather than one at a time, which
/// is both faster and more consistent.</para>
/// <para>
/// <b>Reference:</b> Shen &amp; Kwok, "Non-autoregressive Conditional Diffusion Models for Time Series Prediction", ICML 2023.
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Create a TimeDiff non-autoregressive conditional diffusion model
/// // Uses future-mixup training and autoregressive initialization for consistent forecasts
/// var architecture = new NeuralNetworkArchitecture&lt;double&gt;(
///     inputType: InputType.OneDimensional,
///     taskType: NeuralNetworkTaskType.Regression,
///     inputHeight: 512, inputWidth: 1, inputDepth: 1, outputSize: 24);
///
/// // Training mode with future-mixup augmentation
/// var model = new TimeDiff&lt;double&gt;(architecture);
///
/// // ONNX inference mode with pre-trained model
/// var onnxModel = new TimeDiff&lt;double&gt;(architecture, "timediff.onnx");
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
[ResearchPaper("Non-autoregressive Conditional Diffusion Models for Time Series Prediction", "https://arxiv.org/abs/2306.05043", Year = 2023, Authors = "Lifeng Shen, James Kwok")]
[PaperOptimizer(OptimizerKind.Adam, LearningRate = 1e-3, ReferenceBatchSize = 64,
                Source = "Shen and Kwok 2023, Sec. 5: Adam with a learning rate of 1e-3 and a batch "
                        + "size of 64, trained with early stopping for a maximum of 100 epochs.")]
public partial class TimeDiff<T> : TimeSeriesFoundationModelBase<T>, ITrainingObjectiveProvider<T>
{
    #region Fields

    private readonly bool _useNativeMode;
    private ILayer<T>? _inputProjection;
    private readonly List<ILayer<T>> _transformerLayers = [];
    private ILayer<T>? _outputProjection;

    private readonly IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> _optimizer;
    private readonly ILossFunction<T> _lossFunction;
    private readonly TimeDiffOptions<T> _options;

    private int _contextLength;
    private int _forecastHorizon;
    private int _numFeatures = 1;
    private int _hiddenDimension;
    private int _numLayers;
    private int _diffusionSteps;
    private double _dropout;
    private double _betaStart;
    private double _betaEnd;
    private int _trainingBatchSize;
    private bool _useFutureMixup;
    private bool _useAutoregressiveInit;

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
    [Buffer]
    private Vector<T> _alphasCumprodPrev = Vector<T>.Empty();

    #endregion

    #region Properties

    /// <inheritdoc />
    public override int SequenceLength => _contextLength;
    /// <inheritdoc />
    public override int PredictionHorizon => _forecastHorizon;
    /// <inheritdoc />
    public override int NumFeatures => _numFeatures;
    /// <inheritdoc />
    public override int PatchSize => 1;
    /// <inheritdoc />
    public override int Stride => 1;
    /// <inheritdoc />
    public override bool IsChannelIndependent => _numFeatures == 1;
    /// <inheritdoc />
    public override bool UseNativeMode => _useNativeMode;
    /// <inheritdoc />
    public override int MaxContextLength => _contextLength;
    /// <inheritdoc />
    public override int MaxPredictionHorizon => _forecastHorizon;

    #endregion

    #region Constructors

    public TimeDiff(NeuralNetworkArchitecture<T> architecture, string onnxModelPath,
        TimeDiffOptions<T>? options = null, IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null, ILossFunction<T>? lossFunction = null)
        : base(architecture, lossFunction ?? new MeanSquaredErrorLoss<T>(), 1.0)
    {
        if (string.IsNullOrWhiteSpace(onnxModelPath))
            throw new ArgumentException("ONNX model path cannot be null or empty.", nameof(onnxModelPath));
        if (!File.Exists(onnxModelPath))
            throw new FileNotFoundException($"ONNX model not found: {onnxModelPath}");

        options ??= new TimeDiffOptions<T>();
        _options = options;
        Options = _options;

        _useNativeMode = false;
        OnnxModelPath = onnxModelPath;
        OnnxSession = new InferenceSession(onnxModelPath);

        _optimizer = optimizer
            ?? CreateRecipeOptimizer(options.LearningRate);
        _lossFunction = lossFunction ?? new MeanSquaredErrorLoss<T>();

        CopyOptionsToFields(options);
    }

    public TimeDiff(NeuralNetworkArchitecture<T> architecture,
        TimeDiffOptions<T>? options = null, IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null, ILossFunction<T>? lossFunction = null)
        : base(architecture, lossFunction ?? new MeanSquaredErrorLoss<T>(), 1.0)
    {
        options ??= new TimeDiffOptions<T>();
        _options = options;
        Options = _options;

        _useNativeMode = true;
        OnnxSession = null;
        OnnxModelPath = null;

        _optimizer = optimizer
            ?? CreateRecipeOptimizer(options.LearningRate);
        _lossFunction = lossFunction ?? new MeanSquaredErrorLoss<T>();

        CopyOptionsToFields(options);
        InitializeLayers();
    }

    private void CopyOptionsToFields(TimeDiffOptions<T> options)
    {
        if (options.NumFeatures <= 0) throw new ArgumentOutOfRangeException(nameof(options), "NumFeatures must be positive.");
        _numFeatures = options.NumFeatures;
        _contextLength = options.ContextLength;
        _forecastHorizon = options.ForecastHorizon;
        _hiddenDimension = options.HiddenDimension;
        _numLayers = options.NumLayers;
        _diffusionSteps = options.DiffusionSteps;
        _dropout = options.DropoutRate;
        _betaStart = options.BetaStart;
        _betaEnd = options.BetaEnd;
        _trainingBatchSize = options.TrainingBatchSize;
        _useFutureMixup = options.UseFutureMixup;
        _useAutoregressiveInit = options.UseAutoregressiveInit;
        ComputeNoiseSchedule();
    }

    /// <summary>
    /// Builds the cosine variance schedule of Section 4.1, clamped to
    /// <c>[BetaStart, BetaEnd]</c>.
    /// </summary>
    /// <remarks>
    /// Section 4.1 states "K = 100 diffusion steps are used, with a cosine variance schedule
    /// (Rasul et al., 2021) starting from beta_1 = 10^-4 to beta_K = 10^-1". What this replaces
    /// interpolated beta LINEARLY between the two endpoints, which is a different schedule: the
    /// cosine schedule of Nichol and Dhariwal 2021 is defined on alpha_bar,
    /// alpha_bar_k = f(k)/f(0) with f(k) = cos^2(((k/K + s)/(1 + s)) * pi/2), and beta is read
    /// back off it as 1 - alpha_bar_k / alpha_bar_{k-1}. It destroys far less signal in the
    /// early steps than a linear schedule does, which is the whole reason that paper introduced
    /// it and the reason this one cites it.
    ///
    /// The two stated endpoints are the clamp rather than interpolation bounds, the same role
    /// the 0.999 cap plays in Nichol and Dhariwal. alpha_bar is accumulated from the CLAMPED
    /// betas, not from the raw cosine, so the schedule the sampler runs is the one the training
    /// step noises with.
    /// </remarks>
    private void ComputeNoiseSchedule()
    {
        if (_diffusionSteps <= 0)
            throw new ArgumentOutOfRangeException(nameof(_diffusionSteps), "DiffusionSteps must be positive.");

        int steps = _diffusionSteps;
        using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        T one = NumOps.One;

        // Squared-cosine alpha-bar at steps 0..K; beta_k = 1 - raw(k+1)/raw(k), the end beta when
        // raw(k) is not positive, clipped to [betaStart, betaEnd].
        var raw = CosineAlphaBar(Engine.TensorArange<T>(0, steps + 1, 1));
        var next = Engine.TensorNarrow(raw, 0, 1, steps);
        var previous = Engine.TensorNarrow(raw, 0, 0, steps);
        var ratioBeta = Engine.TensorSubtract(Engine.TensorFullLike(next, one), Engine.TensorDivide(next, previous));
        var betas = Engine.TensorClamp(
            Engine.TensorWhere(
                Engine.TensorGreaterThan(previous, NumOps.Zero),
                ratioBeta,
                Engine.TensorFullLike(ratioBeta, NumOps.FromDouble(_betaEnd))),
            NumOps.FromDouble(_betaStart),
            NumOps.FromDouble(_betaEnd));

        var alphas = Engine.TensorSubtract(Engine.TensorFullLike(betas, one), betas);
        var alphasCumprod = Engine.TensorCumProd(alphas, 0);
        var leadingOne = Engine.TensorFullLike(Engine.TensorNarrow(alphasCumprod, 0, 0, 1), one);
        var alphasCumprodPrev = steps == 1
            ? leadingOne
            : Engine.TensorConcatenate(new[] { leadingOne, Engine.TensorNarrow(alphasCumprod, 0, 0, steps - 1) }, 0);
        _betas = betas.ToVector();
        _alphas = alphas.ToVector();
        _alphasCumprod = alphasCumprod.ToVector();
        _alphasCumprodPrev = alphasCumprodPrev.ToVector();
        _sqrtAlphasCumprod = Engine.TensorSqrt(alphasCumprod).ToVector();
        _sqrtOneMinusAlphasCumprod = Engine.TensorSqrt(Engine.TensorMax(
            Engine.TensorSubtract(Engine.TensorFullLike(alphasCumprod, one), alphasCumprod), NumOps.Zero)).ToVector();
    }

    /// <summary>The unnormalized cosine alpha_bar of Nichol and Dhariwal 2021, Equation 17.</summary>
    private Tensor<T> CosineAlphaBar(Tensor<T> steps)
    {
        const double Offset = 0.008;
        var angle = Engine.TensorDivideScalar(
            Engine.TensorMultiplyScalar(
                Engine.TensorDivideScalar(
                    Engine.TensorAddScalar(Engine.TensorDivideScalar(steps, NumOps.FromDouble(_diffusionSteps)), NumOps.FromDouble(Offset)),
                    NumOps.FromDouble(1.0 + Offset)),
                NumOps.FromDouble(Math.PI)),
            NumOps.FromDouble(2.0));
        var cosine = Engine.TensorCos(angle);
        return Engine.TensorMultiply(cosine, cosine);
    }

    private T SampleStandardNormal(Random rand)
    {
        return NumOps.FromDouble(SeededNoiseTensors.NextStandardNormal(rand));
    }

    #endregion

    /// <summary>
    /// The stream training draws its diffusion steps, noise and mixup masks from: created once per model, seeded from
    /// <see cref="ModelOptions.Seed"/> when one is set, secure otherwise.
    /// </summary>
    private Random TrainingRandom => _trainingRandom ??= _options.Seed.HasValue
        ? RandomHelper.CreateSeededRandom(_options.Seed.Value)
        : RandomHelper.CreateSecureRandom();

    private Random? _trainingRandom;

    #region Initialization

    protected override void InitializeLayers()
    {
        if (Architecture.Layers is not null && Architecture.Layers.Count > 0) { Layers.AddRange(Architecture.Layers); ExtractLayerReferences(); }
        else if (_useNativeMode)
        {
            // Options.Seed already makes Predict reproducible; without this the denoiser's weights were drawn
            // unseeded whenever the architecture carried no seed of its own, so two models built from the same
            // seeded options disagreed before training started. The architecture's seed still wins when set.
            var previousScope = AiDotNet.NeuralNetworks.Layers.LayerInitializationSeedScope.CaptureScope();
            if (!Architecture.RandomSeed.HasValue && _options.Seed.HasValue)
                AiDotNet.NeuralNetworks.Layers.LayerInitializationSeedScope.ResetForModelConstruction(_options.Seed);
            try
            {
                Layers.AddRange(LayerHelper<T>.CreateDefaultTimeDiffLayers(_contextLength, OutputWidth, _hiddenDimension, _numLayers, dropout: _dropout));
            }
            finally
            {
                AiDotNet.NeuralNetworks.Layers.LayerInitializationSeedScope.RestoreScope(previousScope);
            }
            ExtractLayerReferences();
        }
    }

    private void ExtractLayerReferences()
    {
        int idx = 0;
        if (idx < Layers.Count) _inputProjection = Layers[idx++];
        _transformerLayers.Clear();
        while (idx < Layers.Count - 1) _transformerLayers.Add(Layers[idx++]);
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
        => _useNativeMode ? PredictNative(input) : ForecastOnnx(input);

    private Tensor<T> PredictNative(Tensor<T> input)
    {
        if (_numFeatures > 1) return PredictEachRow(AsSeriesBatch(input, _contextLength, _numFeatures), ForwardNative);
        bool rows = input.Rank == 2 && input.Shape[0] > 1 && input.Shape[1] == _contextLength;
        return PredictEachRow(rows ? AsSeriesBatch(input, _contextLength, 1) : input, ForwardNative);
    }

    // The values one series' forecast holds: every feature of every future step.
    private int OutputWidth => _forecastHorizon * _numFeatures;

    /// <summary>
    /// One training step of Algorithm 1: sample a batch of diffusion steps k, diffuse the
    /// target, and regress the denoiser's x_0 prediction onto the clean target.
    /// </summary>
    /// <remarks>
    /// What this replaces trained the Layers as a plain context-to-forecast regression head
    /// while the sampler read those very same Layers as a denoiser on a differently packed
    /// input, and its own remarks recorded that as out of scope. Nothing inference did had ever
    /// been trained, which is why the reverse chain ran away to about 1e16.
    ///
    /// Two things here are specific to this paper rather than to DDPM. Equation 19 is
    /// L_k = ||x_0 - x_theta(x_k, k|c)||^2, so the network predicts the DATA and not the noise:
    /// "Note that we predict the data x(x_k, k) for denoising, rather than predicting the noise
    /// epsilon(x_k, k). As time series data usually contain highly irregular noisy components,
    /// estimating the diffusion noise can be more difficult." And the conditioning c is
    /// (z_mix, z_ar) of Equation 13, where future mixup (Equation 14) blends the mapped past
    /// with the ground-truth future under an elementwise Uniform[0,1) mask - available here
    /// precisely because this is the training path.
    ///
    /// The draws come from <see cref="TrainingRandom"/>, one stream for the model's life seeded from
    /// <c>Options.Seed</c>. Re-seeding on every call would hand each call the same k and the same
    /// epsilon and fit the model at a single noise level; one stream still draws a fresh (k, epsilon)
    /// per step while making a seeded model's training reproducible. It replaced a fresh secure
    /// generator per call, which ignored the configured seed.
    /// </remarks>
    /// <inheritdoc/>
    /// <remarks>
    /// The denoising objective with the paper's future mixup and autoregressive initialization. The draws and the
    /// denoiser's input rows are built here and travel as the step's data, so a compiled plan replays each step's
    /// own draws. The base class trains in training mode, so the denoiser's dropout is live.
    /// </remarks>
    protected override IReadOnlyList<Training.TrainingObjective<T>>? DefineTrainingObjectives(Tensor<T> input, Tensor<T> expectedOutput)
    {
        if (expectedOutput.Length <= 0) return Array.Empty<Training.TrainingObjective<T>>();

        int outputLen = OutputWidth;
        var rand = TrainingRandom;
        Tensor<T> packedRows, clean;
        using (new NoGradScope<T>())
        {
            // Every series of the batch gets the same share of the step's rows, each with its own draws.
            int batch = TrainingSeriesCount(input, expectedOutput);
            // The target gets its window's statistics, so the denoiser learns the normalized future the sampler produces.
            var conditioned = ConditioningSeries(input, batch, out var mean, out var std);
            var targets = TargetRows(expectedOutput, batch, mean, std);
            int rows = Math.Max(batch, _trainingBatchSize);
            var timesteps = new int[rows];
            var series = new int[rows];
            var noise = new Tensor<T>(new[] { rows, outputLen });
            var mask = new double[rows * outputLen];
            for (int r = 0; r < rows; r++)
            {
                series[r] = r % batch;
                timesteps[r] = rand.Next(_diffusionSteps);
                for (int i = 0; i < outputLen; i++)
                {
                    noise.Data.Span[r * outputLen + i] = SampleStandardNormal(rand);
                    // Equation 14: each element of m_k is drawn from Uniform[0, 1).
                    if (_useFutureMixup) mask[r * outputLen + i] = rand.NextDouble();
                }
            }

            clean = SelectRows(targets, series);
            var noised = Engine.TensorAdd(
                Engine.TensorMultiply(AtSteps(_sqrtAlphasCumprod, timesteps), clean),
                Engine.TensorMultiply(AtSteps(_sqrtOneMinusAlphasCumprod, timesteps), noise));
            var mixed = SelectRows(MappedPast(conditioned), series);
            if (_useFutureMixup)
            {
                var m = new Tensor<T>(new[] { rows, outputLen }, ArimaEstimation.ToVector<T>(mask));
                mixed = Engine.TensorAdd(
                    Engine.TensorMultiply(m, mixed),
                    Engine.TensorMultiply(Engine.TensorSubtract(Engine.TensorFullLike(m, NumOps.One), m), clean));
            }

            // The denoiser's input rows carry no parameter dependency, so they are built here and handed to the shared
            // fused session as the step's input: a compiled plan replays each step's own draws.
            packedRows = BuildDenoiserInput(noised, mixed, SelectRows(BuildAutoregressiveInit(conditioned), series), timesteps);
        }

        return new[]
        {
            new Training.TrainingObjective<T>(
                new[] { packedRows, clean },
                data => _lossFunction.ComputeTapeLoss(DenoiseRows(data[0]), data[1]))
            {
                Parameters = () => Training.TapeTrainingStep<T>.CollectParameters(Layers),
            },
        };
    }

    /// <summary>
    /// Tape-aware forward over the denoiser graph, at the last diffusion step.
    /// </summary>
    /// <remarks>
    /// This exists so that callers which probe the training graph without a target - gradient
    /// reachability checks, parameter-movement probes - drive the same packed
    /// [x_k | z_mix | z_ar | step embedding] input that <see cref="Train"/> and the sampler
    /// drive. The input projection bakes its width on its first forward, so a probe that fed
    /// the raw context here would size the model for a shape neither of the real paths uses.
    /// </remarks>
    public override Tensor<T> ForwardForTraining(Tensor<T> input)
    {
        if (!_useNativeMode)
            throw new InvalidOperationException("Training is only supported in native mode.");

        var rand = _options.Seed.HasValue
            ? RandomHelper.CreateSeededRandom(_options.Seed.Value)
            : RandomHelper.CreateSecureRandom();
        Tensor<T> packed;
        using (new NoGradScope<T>())
        {
            var conditioned = ConditioningSeries(input, _numFeatures > 1 ? input.Length / (_contextLength * _numFeatures) : 1, out _, out _);
            int rows = conditioned.Shape[0];
            packed = BuildDenoiserInput(
                NoiseRows(rand, rows), MappedPast(conditioned), BuildAutoregressiveInit(conditioned),
                Enumerable.Repeat(_diffusionSteps - 1, rows).ToArray());
        }

        return DenoiseRows(packed);
    }

    // UpdateParameters was an empty override, silently dropping every restore. The base
    // distributes the vector over the declared enumeration.
    /// <inheritdoc />
    public override ModelMetadata<T> GetModelMetadata() => new()
    {
        AdditionalInfo = new Dictionary<string, object> { { "NetworkType", "TimeDiff" }, { "ContextLength", _contextLength }, { "ForecastHorizon", _forecastHorizon }, { "NumFeatures", _numFeatures }, { "HiddenDimension", _hiddenDimension }, { "DiffusionSteps", _diffusionSteps }, { "UseFutureMixup", _useFutureMixup }, { "UseAutoregressiveInit", _useAutoregressiveInit }, { "UseNativeMode", _useNativeMode } },
        ModelDataProvider = () => _useNativeMode ? this.Serialize() : Array.Empty<byte>()
    };




    #endregion

    #region IForecastingModel Implementation

    /// <inheritdoc />
    protected override Tensor<T> ForecastCore(Tensor<T> historicalData, double[]? quantiles)
    {
        RejectQuantiles(quantiles);
        return _useNativeMode ? PredictNative(historicalData) : ForecastOnnx(historicalData);
    }

    /// <inheritdoc />
    public override Tensor<T> AutoregressiveForecast(Tensor<T> input, int steps)
    {
        // TimeDiff is non-autoregressive — truncate output to requested steps
        var fullForecast = Forecast(input, null);
        if (_numFeatures > 1)
            return steps >= _forecastHorizon ? fullForecast : Engine.TensorNarrow(fullForecast, 1, 0, steps).Contiguous();
        if (steps >= fullForecast.Length) return fullForecast;
        var result = new Tensor<T>(new[] { steps });
        fullForecast.AsSpan().Slice(0, steps).CopyTo(result.Data.Span);
        return result;
    }

    /// <inheritdoc />
    public override Dictionary<string, T> Evaluate(Tensor<T> predictions, Tensor<T> actuals) { var (mse, mae, count) = MeanSquaredAndAbsoluteError(predictions, actuals); return new Dictionary<string, T> { ["MSE"] = mse, ["MAE"] = mae, ["RMSE"] = NumOps.Sqrt(mse) }; }

    /// <inheritdoc />
    public override Tensor<T> ApplyInstanceNormalization(Tensor<T> input)
        // RevIN forward (Kim et al. 2022), delegated to the shared tape-tracked helper. The previous
        // hand-rolled version accumulated mean/variance with scalar NumOps arithmetic and wrote the
        // output through result.Data.Span[...], which the autodiff tape cannot observe: the normalised
        // tensor came back as a LEAF, so no gradient could flow through the normalisation. RevIN is a
        // differentiable layer in the paper, not a preprocessing step.
        => _numFeatures > 1
            ? NormalizePerInstanceFeatureOnTape(input, _numFeatures, DefaultRevInEpsilon, out _, out _)
            : NormalizeInstanceOnTape(input, DefaultRevInEpsilon, out _, out _);

    /// <inheritdoc />
    public override Dictionary<string, T> GetFinancialMetrics() { T lastLoss = LastLoss is not null ? LastLoss : NumOps.Zero; return new Dictionary<string, T> { ["ContextLength"] = NumOps.FromDouble(_contextLength), ["ForecastHorizon"] = NumOps.FromDouble(_forecastHorizon), ["DiffusionSteps"] = NumOps.FromDouble(_diffusionSteps), ["LastLoss"] = lastLoss }; }

    #endregion

    #region Forward/Backward Pass

    /// <summary>
    /// Algorithm 2: run the reverse chain from x_K ~ N(0, I) down to k = 1 using the
    /// x_0-parameterized denoising step of Equation 18.
    /// </summary>
    /// <remarks>
    /// Two corrections to what this replaces. It ran the epsilon-parameterized DDPM step,
    /// x_{k-1} = (x_k - beta_k / sqrt(1 - alpha_bar_k) * eps) / sqrt(alpha_k), although this
    /// paper predicts the data; and it started the chain from a noised autoregressive guess.
    /// Algorithm 2 line 1 is unconditionally x_K ~ N(0, I) - z_ar enters through the CONDITION
    /// of Equation 13, not through the initial state, which is what the ablation in Table 4
    /// switches on and off.
    ///
    /// Equation 18 is the DDPM posterior mean with x_0 replaced by the prediction:
    ///   x_{k-1} = sqrt(alpha_k)(1 - alpha_bar_{k-1})/(1 - alpha_bar_k) * x_k
    ///           + sqrt(alpha_bar_{k-1}) * beta_k/(1 - alpha_bar_k) * x_theta(x_k, k|c)
    ///           + sigma_k * epsilon.
    /// sigma_k is the posterior standard deviation sqrt(beta_tilde_k), the partner of that
    /// mean, and is zero on the last step so the returned series is denoised. At k = 0,
    /// alpha_bar_{-1} = 1 makes the two coefficients 0 and 1, so the chain ends exactly at the
    /// prediction.
    /// </remarks>
    private Tensor<T> ForwardNative(Tensor<T> input)
    {
        int outputLen = OutputWidth;
        // The chain denoises the normalized future of the normalized window; the result is mapped back with the window's
        // mean and standard deviation, so Predict(a x + b) = a Predict(x) + b (#3099).
        var conditioned = ConditioningSeries(input, 1, out var seriesMean, out var seriesStd);

        // Restart the noise stream at the configured seed so Predict called twice on the same
        // input returns the same answer. With Seed null the draw is secure and not reproducible.
        var rand = _options.Seed.HasValue
            ? RandomHelper.CreateSeededRandom(_options.Seed.Value)
            : RandomHelper.CreateSecureRandom();

        var autoregressiveInit = BuildAutoregressiveInit(conditioned);

        // Equation 15: with the future unavailable at inference, the mixup branch collapses to
        // the mapped past alone.
        var mixed = MappedPast(conditioned);
        var xk = NoiseRows(rand, 1);

        T one = NumOps.One;
        T guard = NumOps.FromDouble(1e-10);
        var step = new int[1];

        // Equation 18's per-step coefficients, computed once for the whole schedule.
        T[] coefficientXkTable, coefficientX0Table, sigmaTable;
        using (new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>())
        {
            var betas = Tensor<T>.FromVector(_betas);
            var abar = Tensor<T>.FromVector(_alphasCumprod);
            var abarPrev = Tensor<T>.FromVector(_alphasCumprodPrev);
            var ones = Engine.TensorFullLike(abar, one);
            var oneMinusBar = Engine.TensorAddScalar(Engine.TensorSubtract(ones, abar), guard);
            var oneMinusPrev = Engine.TensorSubtract(ones, abarPrev);
            coefficientXkTable = Engine.TensorDivide(
                Engine.TensorMultiply(Engine.TensorSqrt(Tensor<T>.FromVector(_alphas)), oneMinusPrev), oneMinusBar).ToArray();
            coefficientX0Table = Engine.TensorDivide(Engine.TensorMultiply(Engine.TensorSqrt(abarPrev), betas), oneMinusBar).ToArray();
            sigmaTable = Engine.TensorSqrt(Engine.TensorDivide(Engine.TensorMultiply(oneMinusPrev, betas), oneMinusBar)).ToArray();
        }
        for (int k = _diffusionSteps - 1; k >= 0; k--)
        {
            step[0] = k;
            var predicted = DenoiseRows(BuildDenoiserInput(xk, mixed, autoregressiveInit, step));

            T coefficientXk = coefficientXkTable[k];
            T coefficientX0 = coefficientX0Table[k];
            T sigma = k > 0 ? sigmaTable[k] : NumOps.Zero;

            using (new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>())
            {
                // x_hat_0 is the prediction's first outputLen values (zero past its end).
                var gridShape = new[] { 1, outputLen };
                int usedLen = Math.Min(predicted.Length, outputLen);
                var x0Hat = new Tensor<T>(gridShape);
                if (usedLen > 0)
                    predicted.Contiguous().AsSpan().Slice(0, usedLen).CopyTo(x0Hat.Data.Span.Slice(0, usedLen));
                var mean = Engine.TensorAdd(
                    Engine.TensorMultiplyScalar(xk, coefficientXk),
                    Engine.TensorMultiplyScalar(x0Hat, coefficientX0));

                // Noise in the same order; none is drawn at the last step.
                var z = k > 0 ? NoiseRows(rand, 1) : new Tensor<T>(gridShape);

                xk = Engine.TensorAdd(mean, Engine.TensorMultiplyScalar(z, sigma));
            }
        }

        xk = DenormalizePerInstanceFeature(xk, seriesMean, seriesStd);
        if (_numFeatures > 1) return Engine.Reshape(xk, new[] { 1, _forecastHorizon, _numFeatures });
        return input.Rank == 1 ? Engine.Reshape(xk, new[] { outputLen }) : xk;
    }

    /// <inheritdoc />
    protected override Tensor<T> ForecastOnnx(Tensor<T> input) { if (OnnxSession == null) throw new InvalidOperationException("ONNX session is not initialized."); int batchSize = input.Shape[0]; int seqLen = input.Shape.Length > 1 ? input.Shape[1] : input.Length; int features = input.Shape.Length > 2 ? input.Shape[2] : 1; var inputData = new float[batchSize * seqLen * features]; NumOps.ToFloatSpan(input.AsSpan().Slice(0, Math.Min(input.Length, inputData.Length)), inputData.AsSpan(0, Math.Min(input.Length, inputData.Length))); var inputTensor = new OnnxTensors.DenseTensor<float>(inputData, new[] { batchSize, seqLen, features }); var inputs = new List<NamedOnnxValue> { NamedOnnxValue.CreateFromTensor("input", inputTensor) }; using var results = OnnxSession.Run(inputs); var outputTensor = results.First().AsTensor<float>(); var outputShape = outputTensor.Dimensions.ToArray(); var output = new Tensor<T>(outputShape); int totalElements = 1; foreach (var dim in outputShape) totalElements *= dim; NumOps.FromFloatSpan(outputTensor.ToDenseTensor().Buffer.Span.Slice(0, Math.Min(totalElements, output.Length)), output.Data.Span.Slice(0, Math.Min(totalElements, output.Length))); return output; }

    /// <summary>
    /// The denoiser's packed [x_k | z_mix | z_ar | diffusion-step embedding] rows, one per diffusion step in
    /// <paramref name="timesteps"/>.
    /// </summary>
    /// <remarks>
    /// Training and inference both go through here, which is the whole point of the method
    /// existing. The input projection from <c>LayerHelper&lt;T&gt;.CreateDefaultTimeDiffLayers</c>
    /// is lazily sized - it bakes its input width on the first forward it sees - so two paths
    /// packing different widths made the model order-dependent on top of being untrained.
    ///
    /// The row is the paper's own structure rather than the scalar sum it replaces. Section 3.3
    /// concatenates the step embedding p_k with the diffused input's embedding along the
    /// channel dimension and then concatenates the condition c with that, and Equation 13 makes
    /// c the pair (z_mix, z_ar). What was here instead added one scalar,
    /// sin(2*pi*k/(K-1)), to the elementwise sum of x_k and the conditioning: the sum is not
    /// invertible, so the denoiser could not tell which part a value came from, and the scalar
    /// is not injective in k - it gives step 10 and step 90 of a 100-step schedule the same
    /// encoding, so half the schedule was aliased onto the other half. The multi-frequency
    /// embedding of Equation 17 is shared with the sibling diffusion forecasters through
    /// <see cref="TimeSeriesFoundationModelBase{T}.WriteDiffusionTimestepEmbedding"/>.
    ///
    /// None of the packed row's parts carries a parameter dependency: x_k is either prior noise or a
    /// noised target, both conditioning components are functions of the normalized input, and
    /// the step encoding is a constant. Only the layer chain below needs the tape.
    /// </remarks>
    private Tensor<T> BuildDenoiserInput(
        Tensor<T> xk, Tensor<T> mixed, Tensor<T> autoregressiveInit, IReadOnlyList<int> timesteps)
    {
        var embedding = new Tensor<T>(new[] { timesteps.Count, DiffusionTimestepEmbeddingDim });
        for (int r = 0; r < timesteps.Count; r++)
            WriteDiffusionTimestepEmbedding(
                embedding.Data.Span.Slice(r * DiffusionTimestepEmbeddingDim, DiffusionTimestepEmbeddingDim), timesteps[r]);
        using var noGrad = new NoGradScope<T>();
        return Engine.TensorConcatenate(new[] { xk, mixed, autoregressiveInit, embedding }, 1);
    }

    /// <summary>The denoiser's layer chain over packed input rows, returning the predicted x_0.</summary>
    private Tensor<T> DenoiseRows(Tensor<T> packed)
    {
        var hidden = packed;
        if (_inputProjection is not null) hidden = _inputProjection.Forward(hidden);
        foreach (var layer in _transformerLayers) hidden = layer.Forward(hidden);
        if (_outputProjection is not null) hidden = _outputProjection.Forward(hidden);
        return hidden;
    }

    /// <summary>
    /// The normalized context as [series, steps, features]. A univariate input is <paramref name="batch"/> series of
    /// whatever length it has. <paramref name="mean"/> and <paramref name="std"/> are each series' own, [series, 1, features].
    /// </summary>
    private Tensor<T> ConditioningSeries(Tensor<T> input, int batch, out Tensor<T> mean, out Tensor<T> std)
    {
        var series = _numFeatures > 1
            ? AsSeriesBatch(input, _contextLength, _numFeatures)
            : Engine.Reshape(input.Contiguous(), new[] { batch, input.Length / batch, 1 });
        var normalized = NormalizePerInstanceFeatureOnTape(series, _numFeatures, DefaultRevInEpsilon, out mean, out std);
        return Engine.Reshape(normalized.Contiguous(), (int[])series._shape.Clone());
    }

    /// <summary>
    /// How many series a training pair holds: the leading axis of the input when the target has one forecast for each,
    /// one otherwise.
    /// </summary>
    private int TrainingSeriesCount(Tensor<T> input, Tensor<T> target)
    {
        if (_numFeatures > 1)
        {
            int batch = AsSeriesBatch(input, _contextLength, _numFeatures).Shape[0];
            if (target.Length != batch * OutputWidth)
                throw new ArgumentException(
                    $"TimeDiff's target holds {target.Length} values; [{batch}, {_forecastHorizon}, {_numFeatures}] needs {batch * OutputWidth}.",
                    nameof(target));
            return batch;
        }

        return input.Rank > 1 && target.Length == input.Shape[0] * OutputWidth ? input.Shape[0] : 1;
    }

    /// <summary>
    /// The target as [batch, horizon * features], normalized with its window's statistics; one series' target is cut or
    /// zero-filled to that width.
    /// </summary>
    private Tensor<T> TargetRows(Tensor<T> target, int batch, Tensor<T> mean, Tensor<T> std)
    {
        var rows = new Tensor<T>(new[] { batch, OutputWidth });
        int count = Math.Min(rows.Length, target.Length);
        target.Contiguous().AsSpan().Slice(0, count).CopyTo(rows.Data.Span);
        var series = Engine.Reshape(rows, new[] { batch, _forecastHorizon, _numFeatures });
        var normalized = Engine.Reshape(
            Engine.TensorDivide(Engine.TensorSubtract(series, mean), std), new[] { batch, OutputWidth }).Contiguous();
        if (count < rows.Length) normalized.Data.Span.Slice(count).Clear();
        return normalized;
    }

    private Tensor<T> SelectRows(Tensor<T> source, int[] rows)
        => Engine.TensorIndexSelect(source, new Tensor<int>(new[] { rows.Length }, new Vector<int>(rows)), 0);

    /// <summary>The schedule's value at every row's diffusion step, [rows, 1].</summary>
    private Tensor<T> AtSteps(Vector<T> table, int[] timesteps)
        => Engine.Reshape(SelectRows(Tensor<T>.FromVector(table), timesteps), new[] { timesteps.Length, 1 });

    private Tensor<T> NoiseRows(Random random, int rows)
    {
        var noise = new Tensor<T>(new[] { rows, OutputWidth });
        var values = noise.Data.Span;
        for (int i = 0; i < values.Length; i++) values[i] = SampleStandardNormal(random);
        return noise;
    }

    /// <summary>
    /// The mapped past F(x_{-L+1:0}) of Equation 15 over the horizon, [series, horizon * features].
    /// </summary>
    /// <remarks>
    /// The paper uses a convolution network for F. Here F is the trailing horizon-length window
    /// of the normalized context, which the learned input projection then maps jointly with the
    /// rest of the packed row - the same arrangement the sibling forecasters use, and the reason
    /// the conditioning is packed RAW rather than pre-projected.
    /// </remarks>
    private Tensor<T> MappedPast(Tensor<T> conditioned)
    {
        int batch = conditioned.Shape[0], steps = conditioned.Shape[1];
        using var noGrad = new NoGradScope<T>();
        Tensor<T> window;
        if (steps >= _forecastHorizon)
        {
            window = Engine.TensorNarrow(conditioned, 1, steps - _forecastHorizon, _forecastHorizon);
        }
        else
        {
            // A context shorter than the horizon repeats its first step.
            var parts = Enumerable.Repeat(Engine.TensorNarrow(conditioned, 1, 0, 1).Contiguous(), _forecastHorizon - steps).ToList();
            parts.Add(conditioned);
            window = Engine.TensorConcatenate(parts.ToArray(), 1);
        }

        return Engine.Reshape(window.Contiguous(), new[] { batch, OutputWidth });
    }

    /// <summary>
    /// The autoregressive initial guess z_ar of Equation 16, [series, horizon * features], or zeros when
    /// <c>UseAutoregressiveInit</c> is off.
    /// </summary>
    /// <remarks>
    /// Equation 16 is a linear map from the context columns with trainable W_i and B, pretrained
    /// for a few epochs against the ground-truth future. This implementation uses the fixed
    /// linear extrapolator that map degenerates to for a single series - the last observation
    /// carried forward along its last first difference - so there is no second model to
    /// pretrain and no second optimizer to keep in step. It is still the paper's role for z_ar:
    /// "this simple AR model cannot accurately approximate a complex nonlinear time series in
    /// general, [but] it can still capture simple patterns, such as short-term trends."
    /// </remarks>
    private Tensor<T> BuildAutoregressiveInit(Tensor<T> conditioned)
    {
        int batch = conditioned.Shape[0], steps = conditioned.Shape[1];
        if (!_useAutoregressiveInit) return new Tensor<T>(new[] { batch, OutputWidth });

        using var noGrad = new NoGradScope<T>();
        var shape = new[] { batch, _forecastHorizon, _numFeatures };
        var last = Engine.TensorNarrow(conditioned, 1, steps - 1, 1).Contiguous();
        var previous = steps > 1 ? Engine.TensorNarrow(conditioned, 1, steps - 2, 1).Contiguous() : last;
        var ahead = Engine.Reshape(
            Engine.TensorArange<T>(1, _forecastHorizon + 1, 1), new[] { 1, _forecastHorizon, 1 });
        var trend = Engine.TensorMultiply(
            Engine.TensorBroadcastTo(Engine.TensorSubtract(last, previous), shape), Engine.TensorBroadcastTo(ahead, shape));
        var guess = Engine.TensorAdd(Engine.TensorBroadcastTo(last, shape), trend);
        return Engine.Reshape(guess.Contiguous(), new[] { batch, OutputWidth });
    }


    #region ITrainingObjectiveProvider

    /// <summary>
    /// The learner is denoising diffusion, not supervised regression of the forecast onto the
    /// target: <see cref="Train"/> minimizes Equation 19, and <see cref="Predict"/> is a
    /// 100-step reverse chain run on top of it.
    /// </summary>
    /// <remarks>
    /// Declaring the objective is what lets a loss-trajectory probe measure the quantity
    /// training actually descends. Judging this model on the sampler instead measures something
    /// the optimizer never sees: the reverse chain compounds whatever bias a partially trained
    /// denoiser still carries over every one of its DiffusionSteps steps, so early in training
    /// that magnified bias moves the sampled path by far more than a handful of optimizer steps
    /// improve it, which reads as a model getting worse while its own objective is falling.
    /// </remarks>
    TrainingObjectiveKind ITrainingObjectiveProvider<T>.TrainingObjectiveKind =>
        TrainingObjectiveKind.DiffusionDenoising;

    /// <summary>The supplied forecast target IS the x_0 the denoiser learns to recover.</summary>
    Tensor<T> ITrainingObjectiveProvider<T>.ResolveTrainingTarget(Tensor<T> input, Tensor<T> proposedTarget)
        => proposedTarget;

    /// <summary>
    /// Equation 19 over a FIXED quadrature of diffusion steps and noise draws, scored through
    /// the model's configured loss function.
    /// </summary>
    /// <remarks>
    /// The quadrature is deterministic so two evaluations of an unchanged model agree, which is
    /// what makes a before/after comparison a statement about the parameters. Future mixup is
    /// left out for the same reason dropout is: Equation 15 already removes it outside training,
    /// it is an augmentation of the conditioning rather than part of the objective's definition,
    /// and mixing the ground-truth future into the measured input would make the number easier
    /// the closer the mask happened to fall to zero.
    /// </remarks>
    T ITrainingObjectiveProvider<T>.EvaluateTrainingObjective(Tensor<T> input, Tensor<T> target)
    {
        if (!_useNativeMode)
            throw new InvalidOperationException("The training objective is only defined in native mode.");

        using var noGrad = new NoGradScope<T>();
        // The quadrature is scored on the first series of a batch.
        int batch = TrainingSeriesCount(input, target);
        var conditioned = ConditioningSeries(input, batch, out var mean, out var std);
        var clean = TargetRows(target, batch, mean, std);
        if (batch > 1)
        {
            conditioned = Engine.TensorNarrow(conditioned, 0, 0, 1).Contiguous();
            clean = Engine.TensorNarrow(clean, 0, 0, 1).Contiguous();
        }

        var (noised, _, timesteps) = BuildDeterministicDenoisingBatch(
            clean, OutputWidth, _diffusionSteps, _sqrtAlphasCumprod, _sqrtOneMinusAlphasCumprod);

        var first = new int[timesteps.Length];
        var predicted = DenoiseRows(BuildDenoiserInput(
            noised, SelectRows(MappedPast(conditioned), first), SelectRows(BuildAutoregressiveInit(conditioned), first), timesteps));
        return _lossFunction.ComputeLoss(predicted, SelectRows(clean, first));
    }

    #endregion
    #endregion
}
