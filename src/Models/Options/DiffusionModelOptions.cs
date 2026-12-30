using AiDotNet.Enums;
using AiDotNet.Interfaces;

namespace AiDotNet.Models.Options;

/// <summary>
/// Configuration options for diffusion-based generative models.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// This options class provides configuration for all diffusion model parameters including
/// training hyperparameters, scheduler configuration, and generation settings.
/// </para>
/// <para><b>For Beginners:</b> Diffusion models work by learning to reverse a gradual noising process.
/// These options control how the model trains and generates samples:
/// <list type="bullet">
/// <item><description>LearningRate: How big of a step to take during training</description></item>
/// <item><description>TrainTimesteps: How many noise levels to use (more = finer control)</description></item>
/// <item><description>BetaStart/BetaEnd: How much noise at each step</description></item>
/// </list>
/// </para>
/// </remarks>
public class DiffusionModelOptions<T> : ModelOptions
{
    /// <summary>
    /// Initializes a new instance with default values.
    /// </summary>
    public DiffusionModelOptions()
    {
    }

    /// <summary>
    /// Initializes a new instance by copying from another instance.
    /// </summary>
    /// <param name="other">The options instance to copy from.</param>
    /// <exception cref="ArgumentNullException">Thrown when other is null.</exception>
    public DiffusionModelOptions(DiffusionModelOptions<T> other)
    {
        if (other == null)
            throw new ArgumentNullException(nameof(other));

        // Seed is declared on ModelOptions rather than in this file, so a copy constructor
        // written from the local declarations alone misses it. Losing it on a clone silently
        // changes deterministic initialization.
        Seed = other.Seed;
        LearningRate = other.LearningRate;
        OptimizerFactory = other.OptimizerFactory;
        TrainTimesteps = other.TrainTimesteps;
        BetaStart = other.BetaStart;
        BetaEnd = other.BetaEnd;
        BetaSchedule = other.BetaSchedule;
        PredictionType = other.PredictionType;
        ClipSample = other.ClipSample;
        RescaleBetasZeroSnr = other.RescaleBetasZeroSnr;
        TimestepSpacing = other.TimestepSpacing;
        StepsOffset = other.StepsOffset;
        SnrShiftScale = other.SnrShiftScale;
        DefaultInferenceSteps = other.DefaultInferenceSteps;
        LossFunction = other.LossFunction;
        UseGpuExecutionGraph = other.UseGpuExecutionGraph;
        LatentChannels = other.LatentChannels;
        TrainingSampleSpace = other.TrainingSampleSpace;
        NoisePredictor = new DiffusionNoisePredictorOptions(other.NoisePredictor);
        Vae = new DiffusionVaeOptions(other.Vae);
        ImageEncoder = new DiffusionImageEncoderOptions(other.ImageEncoder);
        Inpainting = new DiffusionInpaintingOptions(other.Inpainting);
    }

    private DiffusionNoisePredictorOptions _noisePredictor = new();
    private DiffusionVaeOptions _vae = new();
    private DiffusionImageEncoderOptions _imageEncoder = new();
    private DiffusionInpaintingOptions _inpainting = new();

    /// <summary>
    /// Gets or sets the size of the noise predictor (U-Net or diffusion transformer) the model builds when none is
    /// supplied to its constructor.
    /// </summary>
    /// <value>Every size unset, which builds the predictor from the model's paper.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Leave this alone for the published network. Set, for example,
    /// <c>NoisePredictor.BaseChannels = 64</c> to build a smaller U-Net of the same design.</para>
    /// </remarks>
    /// <exception cref="ArgumentNullException">The value is null.</exception>
    public DiffusionNoisePredictorOptions NoisePredictor
    {
        get => _noisePredictor;
        set => _noisePredictor = value ?? throw new ArgumentNullException(nameof(value));
    }

    /// <summary>
    /// Gets or sets the size of the VAE a latent diffusion model builds when none is supplied to its constructor.
    /// </summary>
    /// <value>Every size unset, which builds the VAE from the model's paper.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Leave this alone for the published autoencoder. Pixel-space models have no VAE and
    /// ignore it.</para>
    /// </remarks>
    /// <exception cref="ArgumentNullException">The value is null.</exception>
    public DiffusionVaeOptions Vae
    {
        get => _vae;
        set => _vae = value ?? throw new ArgumentNullException(nameof(value));
    }

    /// <summary>
    /// Gets or sets the size of the image encoder a model builds to condition on an image (IP-Adapter, Zero-1-to-3).
    /// </summary>
    /// <value>Every size unset, which builds the encoder from the model's paper.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Only models that read a reference image use this; text-to-image models ignore it.</para>
    /// </remarks>
    /// <exception cref="ArgumentNullException">The value is null.</exception>
    public DiffusionImageEncoderOptions ImageEncoder
    {
        get => _imageEncoder;
        set => _imageEncoder = value ?? throw new ArgumentNullException(nameof(value));
    }

    /// <summary>
    /// Gets or sets how a latent diffusion model fills in part of an image: the mask's edge, whether the original's pixels
    /// are put back, and whether only the area around the mask is generated.
    /// </summary>
    /// <value>The defaults of diffusers' inpainting pipelines.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Only inpainting uses this. Set <c>Inpainting.PreserveUnmaskedPixels = true</c> to keep
    /// everything outside the mask exactly as it was.</para>
    /// </remarks>
    /// <exception cref="ArgumentNullException">The value is null.</exception>
    public DiffusionInpaintingOptions Inpainting
    {
        get => _inpainting;
        set => _inpainting = value ?? throw new ArgumentNullException(nameof(value));
    }

    /// <summary>
    /// Gets or sets the learning rate for training parameter updates.
    /// </summary>
    /// <value>The learning rate, defaulting to 0.001.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> The learning rate controls how big each step is during training.
    /// A value of 0.001 means taking small, careful steps. If this value is too large, the model might
    /// overshoot the optimal solution. If it's too small, training will take a very long time.
    /// The default of 0.001 is a good starting point for most diffusion models.</para>
    /// </remarks>
    public double LearningRate { get; set; } = 0.001;

    /// <summary>
    /// Gets or sets the factory used to create the gradient-based optimizer for training updates.
    /// </summary>
    /// <value>
    /// A factory that creates a fresh <see cref="IGradientBasedOptimizer{T, TInput, TOutput}"/>,
    /// or <c>null</c> (the default) to use the model's industry-standard default optimizer.
    /// </value>
    /// <remarks>
    /// <para>
    /// When this is <c>null</c>, the diffusion model trains with the paper-faithful default: a plain
    /// <b>Adam</b> optimizer (Ho et al. 2020, DDPM Algorithm 1 — Adam, <i>not</i> AdamW) configured with
    /// the standard hyperparameters β₁ = 0.9, β₂ = 0.999, ε = 1e-8, <b>no weight decay</b>, and the
    /// learning rate from <see cref="LearningRate"/>. The non-paper extras of the Adam implementation
    /// (adaptive betas, adaptive learning rate, AMSGrad) are left off so the default reproduces the
    /// paper exactly.
    /// </para>
    /// <para>
    /// Set this to customize the optimizer at every level: a differently-tuned Adam (custom betas /
    /// epsilon / AMSGrad), AdamW with decoupled weight decay, SGD with momentum, or any custom
    /// <see cref="IGradientBasedOptimizer{T, TInput, TOutput}"/>. The factory must create a new optimizer
    /// instance for each model so moment buffers, step counters, and checkpointed optimizer state are
    /// never shared between copied option objects or cloned models.
    /// </para>
    /// <para><b>For Beginners:</b> The optimizer is the rule for turning each step's error signal into a
    /// weight update. Leave this unset to use the proven DDPM default (Adam); set a factory only to take
    /// full control of the optimizer yourself.</para>
    /// </remarks>
    public Func<IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>>? OptimizerFactory { get; set; }

    /// <summary>
    /// Gets or sets the number of timesteps used during training.
    /// </summary>
    /// <value>The number of training timesteps, defaulting to 1000.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> This controls how many discrete noise levels the model learns.
    /// More timesteps (like 1000) give finer control over the denoising process but require more
    /// computation. The default of 1000 is standard for DDPM/DDIM models.</para>
    /// </remarks>
    [AiDotNet.Attributes.PaperDefault(1000, Source = "Ho et al. 2020 (DDPM), Sec. 4: T = 1000 diffusion timesteps")]
    public int TrainTimesteps { get; set; } = 1000;

    /// <summary>
    /// Gets or sets the number of latent channels the model's VAE and noise predictor operate on.
    /// </summary>
    /// <value>
    /// The latent channel count, or <c>null</c> to use the model's own architectural default.
    /// </value>
    /// <remarks>
    /// <para>
    /// Nullable on purpose, following the options pattern: <c>null</c> means "use the value this
    /// architecture was designed around" rather than forcing every caller to know it. Latent
    /// diffusion models are not free to pick this arbitrarily — it must match the VAE and the
    /// predictor's input/output channels — so a model that cannot honour an override should say so
    /// rather than silently ignore it.
    /// </para>
    /// <para>
    /// This exists because the count was previously a <c>private const int LATENT_CHANNELS = 4</c>
    /// baked into each model, invisible and unreachable from the facade. Four is the Stable-Diffusion
    /// value and a fine DEFAULT, but SDXL-class and audio latent models legitimately differ, and a
    /// private const gives callers no way to say so.
    /// </para>
    /// <para><b>For Beginners:</b> A latent diffusion model does not work on pixels directly. It
    /// first compresses the image into a smaller "latent" form; this is how many channels that
    /// compressed form has. Leave it unset unless you know you need something else.</para>
    /// </remarks>
    public int? LatentChannels { get; set; }

    /// <summary>
    /// Gets or sets what a latent diffusion model's training sample is: an image to encode, or a latent.
    /// </summary>
    /// <value>
    /// <see cref="DiffusionTrainingSampleSpace.Image"/> by default: each sample is encoded by the VAE to the
    /// scaled latent the denoiser trains on (Rombach et al. 2022, section 3.3).
    /// </value>
    /// <remarks>
    /// <para>
    /// The model is told rather than left to guess from the tensor. A guess from the channel count fails
    /// whenever the image and the latent have the same depth (Imagen, DALL-E 2 and DeepFloyd IF use three of
    /// each), and then images reach the denoiser as pixels while generation runs it on latents.
    /// </para>
    /// <para>
    /// Set <see cref="DiffusionTrainingSampleSpace.Latent"/> when the training data is already encoded, for
    /// example latents cached once to skip the VAE on every step. Ignored by models that diffuse in pixel space.
    /// </para>
    /// <para><b>For Beginners:</b> Leave this alone and train on your images. Change it only if you have
    /// already run your images through the model's VAE yourself.</para>
    /// </remarks>
    [AiDotNet.Attributes.PaperDefault(DiffusionTrainingSampleSpace.Image, Source = "Rombach et al. 2022 (LDM), Sec. 3.3: training samples are images encoded by the VAE")]
    public DiffusionTrainingSampleSpace TrainingSampleSpace { get; set; } = DiffusionTrainingSampleSpace.Image;
    /// <summary>
    /// Gets or sets the starting beta value (noise variance at t=0).
    /// </summary>
    /// <value>The starting beta value, defaulting to 0.0001.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Beta start is the amount of noise added at the first timestep.
    /// It should be small since early timesteps should preserve most of the signal.
    /// The default of 0.0001 is from the original DDPM paper.</para>
    /// </remarks>
    public double BetaStart { get; set; } = 0.0001;

    /// <summary>
    /// Gets or sets the ending beta value (noise variance at t=T).
    /// </summary>
    /// <value>The ending beta value, defaulting to 0.02.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Beta end is the amount of noise added at the final timestep.
    /// It should be larger than beta start to ensure samples become nearly pure noise.
    /// The default of 0.02 is from the original DDPM paper.</para>
    /// </remarks>
    public double BetaEnd { get; set; } = 0.02;

    /// <summary>
    /// Gets or sets the type of beta schedule to use.
    /// </summary>
    /// <value>The beta schedule type, defaulting to Linear.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> The beta schedule determines how noise variance changes across timesteps.
    /// Linear is simplest and widely compatible. ScaledLinear is used by Stable Diffusion.
    /// SquaredCosine often provides better quality results.</para>
    /// </remarks>
    public BetaSchedule BetaSchedule { get; set; } = BetaSchedule.Linear;

    /// <summary>
    /// Gets or sets what the model is trained to predict.
    /// </summary>
    /// <value>The prediction type, defaulting to Epsilon (noise).</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> This must match what the diffusion model was trained to predict.
    /// Most models use Epsilon (noise) prediction. Some newer models use velocity prediction
    /// or direct sample prediction.</para>
    /// </remarks>
    [AiDotNet.Attributes.PaperDefault(DiffusionPredictionType.Epsilon, Source = "Ho et al. 2020 (DDPM), Sec. 3.2: epsilon (noise) prediction objective")]
    public DiffusionPredictionType PredictionType { get; set; } = DiffusionPredictionType.Epsilon;

    /// <summary>
    /// Gets or sets whether to clip predicted samples to [-1, 1].
    /// </summary>
    /// <value>True to clip samples, false otherwise. Defaults to false.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Clipping can prevent extreme values that might cause numerical
    /// instability, but may reduce output quality if the model is well-trained.
    /// Generally leave this as false unless you experience numerical issues.</para>
    /// </remarks>
    [AiDotNet.Attributes.PaperDefault(false, Source = "HuggingFace diffusers DDPMScheduler / DDIMScheduler latent default: clip_sample = False")]
    public bool ClipSample { get; set; } = false;

    /// <summary>
    /// Gets or sets whether the noise schedule is rescaled to zero terminal SNR (diffusers' <c>rescale_betas_zero_snr</c>).
    /// Default false; see <see cref="AiDotNet.Diffusion.Schedulers.SchedulerConfig{T}.RescaleBetasZeroSnr"/>.
    /// </summary>
    [AiDotNet.Attributes.PaperDefault(false, Source = "HuggingFace diffusers scheduler default: rescale_betas_zero_snr = False")]
    public bool RescaleBetasZeroSnr { get; set; } = false;

    /// <summary>
    /// Gets or sets how inference timesteps are spread over the training timesteps (diffusers' <c>timestep_spacing</c>).
    /// Default <see cref="TimestepSpacing.Trailing"/>.
    /// </summary>
    public TimestepSpacing TimestepSpacing { get; set; } = TimestepSpacing.Trailing;

    /// <summary>
    /// Gets or sets the offset added to every leading-spaced timestep (diffusers' <c>steps_offset</c>). Default 0.
    /// </summary>
    [AiDotNet.Attributes.PaperDefault(0, Source = "HuggingFace diffusers scheduler default: steps_offset = 0")]
    public int StepsOffset { get; set; } = 0;

    /// <summary>
    /// Gets or sets CogVideoX's SNR shift scale (diffusers' <c>snr_shift_scale</c>). Default 1 (no shift).
    /// </summary>
    [AiDotNet.Attributes.PaperDefault(1.0, Source = "HuggingFace diffusers CogVideoX scheduler default: snr_shift_scale = 1.0")]
    public double SnrShiftScale { get; set; } = 1.0;

    /// <summary>
    /// Gets or sets the default number of inference steps for generation.
    /// </summary>
    /// <value>
    /// 0, the model's own number: the published one for images generated from text or images, and at most 10 for
    /// <c>Predict</c>. A number passed to the call comes before this one.
    /// </value>
    /// <remarks>
    /// <para><b>For Beginners:</b> During generation, you don't need all 1000 training timesteps.
    /// Using fewer steps is much faster while still producing good quality.
    /// DDIM (Song et al. 2020, "Denoising Diffusion Implicit Models") shows 20 inference
    /// steps produce near-identical quality to 1000 on ImageNet-scale benchmarks;
    /// DPM-Solver (Lu et al. 2022) further demonstrates 10 steps suffice with a
    /// higher-order solver. The 10 of <c>Predict</c> sits inside the paper-validated range for the default
    /// DDIM/PNDM schedulers and fits the 120-second xUnit smoke test budget on
    /// channel-heavy UNets (e.g. SD-Inpainting's 9-channel input where each UNet
    /// forward takes ~5s on CPU). Callers needing full-quality 50+ step output
    /// (DDPM full-sampling per Ho et al. 2020) should pass the step count to
    /// <c>DiffusionModelBase&lt;T&gt;.Generate</c> directly.</para>
    /// </remarks>
    public int DefaultInferenceSteps { get; set; }

    /// <summary>
    /// Gets or sets the loss function for training.
    /// </summary>
    /// <value>The loss function, or null to use Mean Squared Error.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> The loss function measures how wrong the model's predictions are.
    /// Mean Squared Error (MSE) is standard for diffusion models since they predict continuous values.
    /// Leave as null to use the default MSE loss.</para>
    /// </remarks>
    public ILossFunction<T>? LossFunction { get; set; } = null;

    /// <summary>
    /// Gets or sets whether each synchronous denoising-step noise prediction runs inside a GPU
    /// deferred execution graph (device-resident, fused, multi-stream) instead of eager per-op
    /// dispatch. Default <c>false</c> (opt-in).
    /// </summary>
    /// <value><c>true</c> to record each synchronous denoising step into one fused GPU deferred
    /// execution graph (CUDA <c>DirectGpuTensorEngine</c> only); <c>false</c> (the default) to use
    /// eager per-op dispatch.</value>
    /// <remarks>
    /// <para>
    /// When enabled AND the active engine is a CUDA <c>DirectGpuTensorEngine</c>, each SYNCHRONOUS
    /// <see cref="Diffusion.DiffusionModelBase{T}.PredictNoise"/> call (the <c>Generate</c> path, via
    /// <c>PredictNoiseStep</c>) is recorded into one fused GPU execution graph (AiDotNet.Tensors #642)
    /// — keeping intermediates on-device across the forward, applying kernel fusion / multi-stream
    /// overlap / buffer reuse, and eliminating per-op host round-trips. This is the substrate a
    /// CUDA-graph capture replays.
    /// </para>
    /// <para><b>Applies to synchronous generation only.</b> The asynchronous loop (<c>GenerateAsync</c>
    /// → <c>PredictNoiseAsync</c>) routes through the compile host's async execution path and does NOT
    /// consult this flag, so enabling it has no effect on <c>GenerateAsync</c>.</para>
    /// <para><b>Correctness caveat — this is NOT an unconditional "never worse than eager" guarantee.</b>
    /// A deferred forward that throws a recoverable exception transparently falls back to the eager
    /// <see cref="Diffusion.DiffusionModelBase{T}.PredictNoise"/>, so <i>detected</i> failures are safe;
    /// but an op that is not yet deferred-correct can silently produce wrong-but-finite output, which
    /// the fallback CANNOT detect. <b>Requires AiDotNet.Tensors with the #642 deferred-graph correctness
    /// fixes</b> (GroupNorm arg-order, GroupNorm/InstanceNorm recording, FusedConv2D lazy download,
    /// GPU-resident in-place activations). Until every op a given model's forward uses is verified
    /// deferred-correct, leave this off. Validated end-to-end for the GroupNorm→Swish→Conv ResBlock;
    /// attention / up- &amp; down-sampling / concat / projection paths are pending the Tensors
    /// op-coverage audit.</para>
    /// <para><b>For Beginners:</b> a speed switch for GPU image/audio generation. Leave it off
    /// unless you've confirmed your model + Tensors version support it; when on, it makes the GPU
    /// do a whole denoising step as one batched job instead of hundreds of tiny ones.</para>
    /// </remarks>
    [AiDotNet.Attributes.PaperDefault(false, Source = "Library opt-in GPU deferred execution graph flag: defaults to false (eager dispatch)")]
    public bool UseGpuExecutionGraph { get; set; } = false;

    /// <summary>
    /// The noise process these options describe (training timesteps, beta schedule and range, sample clipping and
    /// prediction type) as a scheduler configuration, so a model's default scheduler samples the same process its
    /// options train.
    /// </summary>
    /// <param name="setAlphaToOne">The sampler-only <see cref="AiDotNet.Diffusion.Schedulers.SchedulerConfig{T}.SetAlphaToOne"/>
    /// of the checkpoint, which the training noise process does not involve.</param>
    internal AiDotNet.Diffusion.Schedulers.SchedulerConfig<T> CreateSchedulerConfig(bool setAlphaToOne = false)
    {
        var ops = MathHelper.GetNumericOperations<T>();
        return new AiDotNet.Diffusion.Schedulers.SchedulerConfig<T>(
            trainTimesteps: TrainTimesteps,
            betaStart: ops.FromDouble(BetaStart),
            betaEnd: ops.FromDouble(BetaEnd),
            betaSchedule: BetaSchedule,
            clipSample: ClipSample,
            predictionType: PredictionType)
        {
            RescaleBetasZeroSnr = RescaleBetasZeroSnr,
            TimestepSpacing = TimestepSpacing,
            StepsOffset = StepsOffset,
            SetAlphaToOne = setAlphaToOne,
            SnrShiftScale = SnrShiftScale,
        };
    }
}
