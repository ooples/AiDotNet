using System.Diagnostics.CodeAnalysis;
using AiDotNet.Attributes;
using AiDotNet.Diffusion.NoisePredictors;
using AiDotNet.Diffusion.VAE;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.LinearAlgebra;
using AiDotNet.Models;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.Diffusion.Schedulers;

namespace AiDotNet.Diffusion.FastGeneration;

/// <summary>
/// Consistency Model for single-step or few-step image generation.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// Consistency Models can generate high-quality images in a single step by learning to map
/// any point on a probability flow ODE trajectory directly to the trajectory's origin
/// (the clean data). This enables extremely fast generation compared to traditional
/// diffusion models that require 20-50+ steps.
/// </para>
/// <para>
/// <b>For Beginners:</b> Traditional diffusion models are like walking down a path one step
/// at a time - they need many steps to go from noise to a clear image. Consistency Models
/// are like teleportation - they can jump directly from any point on the path to the
/// destination (clean image).
///
/// Key advantages:
/// - Single-step generation possible (fastest mode)
/// - Progressive refinement: 1-step, 2-step, 4-step, etc.
/// - Quality improves with more steps but plateaus quickly
/// - Same or better quality as DDPM with 1000x fewer steps
///
/// How it works:
/// 1. The model learns that all points on a denoising path should map to the same clean image
/// 2. This "consistency" property allows direct prediction from any noise level
/// 3. The model can self-refine by treating its output as a new starting point
///
/// Use cases:
/// - Real-time image generation
/// - Interactive applications
/// - Mobile/edge deployment
/// - Batch processing at scale
/// </para>
/// <para>
/// Technical details:
/// - Based on probability flow ODEs (deterministic diffusion)
/// - Two training methods: distillation from pretrained diffusion, direct training
/// - Uses boundary condition f(x, eps) = x (identity at minimal noise)
/// - Supports multistep sampling for quality/speed tradeoff
///
/// Reference: Song et al., "Consistency Models", ICML 2023
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Create a Consistency Model
/// var model = new ConsistencyModel&lt;float&gt;();
///
/// // Single-step generation (fastest)
/// var image1 = model.GenerateFromText(
///     prompt: "A beautiful sunset over mountains",
///     numInferenceSteps: 1);
///
/// // Two-step generation (better quality)
/// var image2 = model.GenerateFromText(
///     prompt: "A beautiful sunset over mountains",
///     numInferenceSteps: 2);
///
/// // Four-step generation (highest quality)
/// var image4 = model.GenerateFromText(
///     prompt: "A beautiful sunset over mountains",
///     numInferenceSteps: 4);
///
/// // Generate with progressive refinement
/// var refined = model.GenerateWithProgressiveRefinement(
///     prompt: "Detailed landscape painting",
///     maxSteps: 4,
///     returnIntermediates: true);
/// </code>
/// </example>
[ModelDomain(ModelDomain.Vision)]
[ModelCategory(ModelCategory.Diffusion)]
[ModelTask(ModelTask.Generation)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("Consistency Models", "https://arxiv.org/abs/2303.01469", Year = 2023, Authors = "Song et al.")]
public partial class ConsistencyModel<T> : LatentDiffusionModelBase<T>
{
    /// <inheritdoc />
    /// <remarks>Registration order is serialization order, and matches the
    /// concatenation the previous hand-written GetParameters performed.</remarks>
    protected override void RegisterComponents()
    {
        RegisterParameterComponent(_noisePredictor);
    }

    #region Constants

    /// <summary>
    /// Number of latent channels in the VAE representation.
    /// </summary>
    /// <remarks>
    /// Standard 4-channel latent space shared with Stable Diffusion models.
    /// </remarks>
    private const int CM_LATENT_CHANNELS = 4;

    /// <summary>
    /// Spatial downsampling factor of the VAE.
    /// </summary>
    /// <remarks>
    /// Standard 8x downsampling: a 512x512 image becomes 64x64 in latent space.
    /// </remarks>
    private const int CM_VAE_SCALE_FACTOR = 8;

    #endregion

    #region Fields

    /// <summary>
    /// The noise predictor (U-Net or DiT).
    /// </summary>
    private UNetNoisePredictor<T> _noisePredictor;

    /// <summary>
    /// The VAE for encoding/decoding. Lazy so latent-input Predict (the
    /// model-family test path) doesn't pay VAE construction cost — the
    /// VAE is unused when <c>Generate</c>'s <c>inputIsLatent</c> branch
    /// short-circuits the DecodeFromLatent tail. Materialized on first
    /// access from <see cref="VAE"/>, <see cref="ParameterCount"/>,
    /// <see cref="GetParameters"/>, or <see cref="SetParameters"/>.
    /// Not <c>readonly</c> because <see cref="InitializeLayers"/> (called
    /// from ctor) assigns it; <c>[MemberNotNull]</c> on that method tells
    /// the nullable-analysis it will be non-null on return.
    /// </summary>
    private Lazy<StandardVAE<T>> _lazyVae;

    /// <summary>
    /// The VAE the caller supplied, or null for the default one built on first use. Kept under the constructor
    /// parameter's name so a configuration clone rebuilds with (a copy of) the same VAE; reading it from the lazy
    /// field was impossible, and every clone silently got the default 128-channel VAE instead.
    /// </summary>
    private readonly StandardVAE<T>? _vae;

    /// <summary>
    /// The conditioning module for text encoding.
    /// </summary>
    private readonly IConditioningModule<T>? _conditioner;

    /// <summary>
    /// The sigma schedule for the ODE.
    /// </summary>
    private readonly T[] _sigmas;

    /// <summary>
    /// Number of training timesteps.
    /// </summary>
    private readonly int _numTrainSteps;

    /// <summary>
    /// Minimum sigma value (epsilon).
    /// </summary>
    private readonly double _sigmaMin;

    /// <summary>
    /// Maximum sigma value.
    /// </summary>
    private readonly double _sigmaMax;

    /// <summary>
    /// Rho parameter for sigma schedule.
    /// </summary>
    private readonly double _rho;

    /// <summary>
    /// Whether this model was trained via distillation.
    /// </summary>
    private readonly bool _isDistilled;

    #endregion

    #region Properties

    /// <inheritdoc />
    public override INoisePredictor<T> NoisePredictor => _noisePredictor;

    /// <inheritdoc />
    public override IVAEModel<T> VAE => _lazyVae.Value;

    /// <inheritdoc />
    public override IConditioningModule<T>? Conditioner => _conditioner;

    /// <inheritdoc />
    public override int LatentChannels => CM_LATENT_CHANNELS;

    /// <inheritdoc />

    /// <summary>
    /// Gets the minimum sigma value used by this model.
    /// </summary>
    public double SigmaMin => _sigmaMin;

    /// <summary>
    /// Gets the maximum sigma value used by this model.
    /// </summary>
    public double SigmaMax => _sigmaMax;

    /// <summary>
    /// Gets whether this model was trained via distillation.
    /// </summary>
    public bool IsDistilled => _isDistilled;

    #endregion

    #region Constructor

    /// <summary>
    /// Initializes a new instance of ConsistencyModel with default parameters.
    /// </summary>
    /// <remarks>
    /// Creates a Consistency Model with standard parameters:
    /// - 18 training timesteps
    /// - Sigma range: 0.002 to 80
    /// - Rho: 7 (for sigma schedule)
    /// </remarks>
    /// <summary>
    /// Initializes a new instance of ConsistencyModel with full customization support.
    /// </summary>
    /// <param name="options">Configuration options for the diffusion model.</param>
    /// <param name="scheduler">Optional custom scheduler.</param>
    /// <param name="noisePredictor">Optional custom noise predictor.</param>
    /// <param name="vae">Optional custom VAE.</param>
    /// <param name="conditioner">Optional conditioning module for text encoding.</param>
    /// <param name="numTrainSteps">Number of training timesteps (default: 18).</param>
    /// <param name="sigmaMin">Minimum sigma value (default: 0.002).</param>
    /// <param name="sigmaMax">Maximum sigma value (default: 80.0).</param>
    /// <param name="rho">Rho parameter for sigma schedule (default: 7.0).</param>
    /// <param name="isDistilled">Whether the model was trained via distillation.</param>
    /// <param name="seed">Optional random seed for reproducibility.</param>
    public ConsistencyModel(
        NeuralNetworkArchitecture<T>? architecture = null,
        DiffusionModelOptions<T>? options = null,
        INoiseScheduler<T>? scheduler = null,
        UNetNoisePredictor<T>? noisePredictor = null,
        StandardVAE<T>? vae = null,
        IConditioningModule<T>? conditioner = null,
        int numTrainSteps = 18,
        double sigmaMin = 0.002,
        double sigmaMax = 80.0,
        double rho = 7.0,
        bool isDistilled = false,
        int? seed = null)
        : base(
            options ?? new DiffusionModelOptions<T>
            {
                TrainTimesteps = 18,
                // Song et al. 2023 ("Consistency Models") §4 reports
                // ImageNet-64 / LSUN single-step FID at 6.20 and 2-step
                // FID at 4.70 — the entire point of consistency-model
                // distillation is single-step or 2-step inference. Override
                // the DiffusionModelOptions default of 10 to the
                // paper-canonical 2 so `Predict()` doesn't run 10 redundant
                // denoising loops (the failing ScaledInput_ShouldChangeOutput
                // test calls `Predict` twice — at 10 steps that's 20 UNet
                // forwards, which times out at the 120s budget on CPU).
                DefaultInferenceSteps = 2,
                BetaStart = 0.00085,
                BetaEnd = 0.012,
                BetaSchedule = BetaSchedule.ScaledLinear
            },
            scheduler ?? new DDIMScheduler<T>(SchedulerConfig<T>.CreateStableDiffusion()),
            architecture)
    {
        _numTrainSteps = numTrainSteps;
        _sigmaMin = sigmaMin;
        _sigmaMax = sigmaMax;
        _rho = rho;
        _isDistilled = isDistilled;
        _conditioner = conditioner;

        _vae = vae;
        InitializeLayers(noisePredictor, vae, seed);

        // Precompute sigma schedule
        _sigmas = ComputeSigmaSchedule();
    }

    #endregion

    #region Layer Initialization

    /// <summary>
    /// Initializes the noise predictor (eager) and the lazy-VAE factory.
    /// UNet stays eager because PredictNoise runs every inference step
    /// (~95% of Predict cost per #1305 bottleneck analysis); deferring it
    /// would just shift cost. VAE is wrapped in <see cref="Lazy{T}"/> so
    /// latent-input Predict (skips DecodeFromLatent) avoids paying VAE
    /// construction. <see cref="LazyThreadSafetyMode.PublicationOnly"/>
    /// is appropriate because StandardVAE ctor is idempotent (no shared
    /// mutable state) and we don't want to pay full-locking ExecutionAndPublication
    /// overhead on every Predict.
    /// </summary>
    [MemberNotNull(nameof(_noisePredictor), nameof(_lazyVae))]
    private void InitializeLayers(
        UNetNoisePredictor<T>? noisePredictor,
        StandardVAE<T>? vae,
        int? seed)
    {
        // Consistency-distilled U-Net (eager — used on every PredictNoise)
        _noisePredictor = noisePredictor ?? new UNetNoisePredictor<T>(
            inputChannels: CM_LATENT_CHANNELS,
            outputChannels: CM_LATENT_CHANNELS,
            baseChannels: PredictorSize.BaseChannels ?? 320,
            channelMultipliers: new[] { 1, 2, 4, 4 },
            numResBlocks: PredictorSize.NumResBlocks ?? 2,
            attentionResolutions: new[] { 4, 2, 1 },
            contextDim: 768,
            architecture: Architecture,
            seed: seed,
            numHeads: PredictorSize.NumHeads ?? 8);

        // Standard SD VAE (lazy — constructed on first VAE access). Use
        // ExecutionAndPublication, not PublicationOnly: PublicationOnly lets
        // multiple threads run the factory concurrently on first access, which
        // for a heavyweight VAE (3 input channels -> 4 latent channels, 128
        // base, [1,2,4,4] multipliers, 2 resblocks/level) means duplicate
        // multi-MB allocations and avoidable CPU spikes whenever the latent-
        // input fast path is bypassed concurrently. ExecutionAndPublication
        // serialises the factory so the VAE is constructed exactly once.
        _lazyVae = new Lazy<StandardVAE<T>>(
            () => vae ?? new StandardVAE<T>(
                inputChannels: 3,
                latentChannels: CM_LATENT_CHANNELS,
                baseChannels: VaeSize.BaseChannels ?? 128,
                channelMultipliers: new[] { 1, 2, 4, 4 },
                numResBlocksPerLevel: VaeSize.NumResBlocksPerLevel ?? 2,
                seed: seed),
            LazyThreadSafetyMode.ExecutionAndPublication);
    }

    #endregion

    /// <summary>
    /// Multistep consistency sampling re-noise: x = denoised + sqrt(sigma_next^2 - sigma_min^2) z
    /// (Song et al. 2023, Algorithm 1; diffusers CMStochasticIterativeScheduler.step).
    /// </summary>
    /// <param name="denoised">The consistency-function output at the current sigma.</param>
    /// <param name="noise">Standard normal noise z with the same shape.</param>
    /// <param name="nextSigma">The sigma level to re-noise to.</param>
    /// <param name="sigmaMin">The boundary sigma, whose sample is already clean.</param>
    internal static Tensor<T> RenoiseToSigma(Tensor<T> denoised, Tensor<T> noise, T nextSigma, double sigmaMin)
    {
        var engine = AiDotNetEngine.Current;
        // In double, with a rounding-negative variance clamped to zero: at the minimum sigma a Half nextSigma
        // squared falls below sigmaMin^2, and the square root of the difference would be NaN.
        double sigma = NumOps.ToDouble(nextSigma);
        var noiseScale = NumOps.FromDouble(Math.Sqrt(Math.Max(0.0, sigma * sigma - sigmaMin * sigmaMin)));
        return engine.TensorAdd(denoised, engine.TensorMultiplyScalar(noise, noiseScale));
    }

    /// <summary>
    /// Computes the sigma schedule for the ODE.
    /// </summary>
    private T[] ComputeSigmaSchedule() => ComputeSigmaSchedule(_numTrainSteps, _sigmaMin, _sigmaMax, _rho);

    /// <summary>
    /// Karras sigma schedule sigma_i = (sigma_min^(1/rho) + (i / N) (sigma_max^(1/rho) - sigma_min^(1/rho)))^rho,
    /// i = 0..N, ascending.
    /// </summary>
    /// <remarks>
    /// Built in double and rounded to T once, like the loop it replaced: in Half, rounding t, the interpolation and
    /// then raising to rho = 7 compounds to roughly 0.7% relative error instead of one rounding (about 0.05%).
    /// </remarks>
    internal static T[] ComputeSigmaSchedule(int numTrainSteps, double sigmaMin, double sigmaMax, double rho)
    {
        var engine = AiDotNetEngine.Current;
        var oneOverRho = 1.0 / rho;
        var sigmaMinPow = Math.Pow(sigmaMin, oneOverRho);
        var sigmaMaxPow = Math.Pow(sigmaMax, oneOverRho);
        var t = engine.TensorDivideScalar(engine.TensorArange<double>(0, numTrainSteps + 1, 1), (double)numTrainSteps);
        var interpolated = engine.TensorAddScalar(engine.TensorMultiplyScalar(t, sigmaMaxPow - sigmaMinPow), sigmaMinPow);
        return engine.TensorPower(interpolated, rho).Cast<T>().ToArray();
    }

    #region Generation Methods

    /// <summary>
    /// Applies the consistency function to map from any noise level to clean data.
    /// </summary>
    /// <param name="x">The noisy sample.</param>
    /// <param name="sigma">The current noise level (sigma).</param>
    /// <param name="conditioning">Optional conditioning tensor.</param>
    /// <returns>The predicted clean sample.</returns>
    /// <remarks>
    /// The consistency function f(x, sigma) should satisfy:
    /// - f(x, sigma_min) = x (boundary condition at minimal noise)
    /// - f(x, sigma) = f(x', sigma') for all x, x' on same ODE trajectory
    /// </remarks>
    public virtual Tensor<T> ConsistencyFunction(Tensor<T> x, T sigma, Tensor<T>? conditioning)
    {
        var sigmaDouble = NumOps.ToDouble(sigma);

        // Skip denoising at boundary condition
        if (sigmaDouble <= _sigmaMin * 1.001)
        {
            return x;
        }

        // Scale for c_skip and c_out parameterization
        var sigmaData = 0.5; // Standard data sigma
        var cSkip = sigmaData * sigmaData / (sigmaDouble * sigmaDouble + sigmaData * sigmaData);
        var cOut = sigmaDouble * sigmaData / Math.Sqrt(sigmaDouble * sigmaDouble + sigmaData * sigmaData);
        var cIn = 1.0 / Math.Sqrt(sigmaDouble * sigmaDouble + sigmaData * sigmaData);

        // Scale input
        var scaledInput = ScaleTensor(x, cIn);

        // Get model prediction (predicts the denoised sample or noise)
        var timestep = SigmaToTimestep(sigmaDouble);
        var modelOutput = _noisePredictor.PredictNoise(scaledInput, timestep, conditioning);

        // Apply skip connection and output scaling
        // f(x, sigma) = c_skip * x + c_out * F(c_in * x, sigma)
        var cSkipT = NumOps.FromDouble(cSkip);
        var cOutT = NumOps.FromDouble(cOut);
        var skipTerm = Engine.TensorMultiplyScalar<T>(x, cSkipT);
        var outTerm = Engine.TensorMultiplyScalar<T>(modelOutput, cOutT);
        return Engine.TensorAdd<T>(skipTerm, outTerm);
    }

    /// <summary>
    /// Generates an image using consistency sampling.
    /// </summary>
    /// <param name="prompt">The text prompt describing the desired image.</param>
    /// <param name="negativePrompt">Optional negative prompt.</param>
    /// <param name="width">Image width (should be divisible by 8).</param>
    /// <param name="height">Image height (should be divisible by 8).</param>
    /// <param name="numInferenceSteps">Number of sampling steps (1, 2, 4, etc.).</param>
    /// <param name="guidanceScale">Classifier-free guidance scale.</param>
    /// <param name="seed">Optional random seed.</param>
    /// <returns>The generated image tensor.</returns>
    /// <remarks>
    /// For consistency models:
    /// - 1 step: Fastest, single forward pass
    /// - 2 steps: Good balance of speed and quality
    /// - 4 steps: Near-optimal quality
    /// - 8+ steps: Diminishing returns
    /// </remarks>
    public override Tensor<T> GenerateFromText(
        string prompt,
        string? negativePrompt = null,
        int width = 512,
        int height = 512,
        int numInferenceSteps = 2,
        double? guidanceScale = null,
        int? seed = null)
    {
        // Clamp steps to valid range for consistency model
        numInferenceSteps = Math.Max(1, Math.Min(numInferenceSteps, _numTrainSteps));

        // Get conditioning
        Tensor<T>? promptEmbedding = null;
        Tensor<T>? negativeEmbedding = null;

        if (_conditioner != null)
        {
            var promptTokens = _conditioner.Tokenize(prompt);
            promptEmbedding = _conditioner.EncodeText(promptTokens);

            var effectiveGuidanceScale = guidanceScale ?? GuidanceScale;
            if (effectiveGuidanceScale > 1.0)
            {
                if (!string.IsNullOrEmpty(negativePrompt))
                {
                    var negTokens = _conditioner.Tokenize(negativePrompt ?? string.Empty);
                    negativeEmbedding = _conditioner.EncodeText(negTokens);
                }
                else
                {
                    negativeEmbedding = _conditioner.GetUnconditionalEmbedding(1);
                }
            }
        }

        // Calculate latent dimensions
        var latentHeight = height / CM_VAE_SCALE_FACTOR;
        var latentWidth = width / CM_VAE_SCALE_FACTOR;
        var latentShape = new[] { 1, CM_LATENT_CHANNELS, latentHeight, latentWidth };

        // Initialize with noise at maximum sigma
        var rng = CreateInferenceRng(seed);
        var latents = SampleNoiseTensor(latentShape, rng);

        // Scale noise by sigma_max
        latents = ScaleTensor(latents, _sigmaMax);

        // Compute step indices for multistep sampling
        var stepIndices = ComputeStepIndices(numInferenceSteps);

        // Consistency sampling loop
        for (int i = 0; i < stepIndices.Length; i++)
        {
            var stepIdx = stepIndices[i];
            var sigma = _sigmas[stepIdx];

            // Apply consistency function
            Tensor<T> denoised;
            var effectiveGuidance = guidanceScale ?? GuidanceScale;

            if (effectiveGuidance > 1.0 && negativeEmbedding != null && promptEmbedding != null)
            {
                // Classifier-free guidance
                var condDenoised = ConsistencyFunction(latents, sigma, promptEmbedding);
                var uncondDenoised = ConsistencyFunction(latents, sigma, negativeEmbedding);
                denoised = ApplyGuidance(uncondDenoised, condDenoised, effectiveGuidance);
            }
            else
            {
                denoised = ConsistencyFunction(latents, sigma, promptEmbedding);
            }

            // If not the last step, add noise at the next sigma level
            if (i < stepIndices.Length - 1)
            {
                var nextIdx = stepIndices[i + 1];
                var nextSigma = _sigmas[nextIdx];

                // Add noise to reach the next sigma level: x = denoised + sqrt(sigma_next^2 - sigma_min^2) z
                // (Song et al. 2023, Algorithm 1; the sample at sigma_min is already the clean boundary)
                var noise = SampleNoiseTensor(latentShape, rng);
                latents = RenoiseToSigma(denoised, noise, nextSigma, _sigmaMin);
            }
            else
            {
                // Last step: use denoised result directly
                latents = denoised;
            }
        }

        // Decode to image
        return DecodeFromLatent(latents);
    }

    /// <summary>
    /// Generates images with progressive refinement, optionally returning intermediates.
    /// </summary>
    /// <param name="prompt">The text prompt describing the desired image.</param>
    /// <param name="negativePrompt">Optional negative prompt.</param>
    /// <param name="width">Image width.</param>
    /// <param name="height">Image height.</param>
    /// <param name="maxSteps">Maximum number of refinement steps.</param>
    /// <param name="returnIntermediates">Whether to return intermediate images.</param>
    /// <param name="guidanceScale">Classifier-free guidance scale.</param>
    /// <param name="seed">Optional random seed.</param>
    /// <returns>List of generated images at each step (if returnIntermediates) or just the final image.</returns>
    public virtual List<Tensor<T>> GenerateWithProgressiveRefinement(
        string prompt,
        string? negativePrompt = null,
        int width = 512,
        int height = 512,
        int maxSteps = 4,
        bool returnIntermediates = false,
        double? guidanceScale = null,
        int? seed = null)
    {
        var results = new List<Tensor<T>>();

        for (int steps = 1; steps <= maxSteps; steps *= 2)
        {
            var image = GenerateFromText(
                prompt,
                negativePrompt,
                width,
                height,
                steps,
                guidanceScale,
                seed);

            if (returnIntermediates || steps == maxSteps)
            {
                results.Add(image);
            }
        }

        return results;
    }

    /// <summary>
    /// Computes the step indices for multistep sampling.
    /// </summary>
    private int[] ComputeStepIndices(int numSteps)
    {
        if (numSteps == 1)
        {
            return new[] { _numTrainSteps };
        }

        // Evenly spaced steps from max to min
        var indices = new int[numSteps];
        for (int i = 0; i < numSteps; i++)
        {
            var t = (double)(numSteps - 1 - i) / (numSteps - 1);
            indices[i] = (int)Math.Round(t * _numTrainSteps);
        }

        return indices;
    }

    /// <summary>
    /// Converts sigma to timestep for the noise predictor.
    /// </summary>
    private int SigmaToTimestep(double sigma) => SigmaToTimestep(_sigmas, sigma);

    /// <summary>
    /// Converts sigma to a timestep on an ascending schedule sigma_0 (sigma_min) .. sigma_N (sigma_max).
    /// </summary>
    /// <param name="sigmas">The ascending sigma schedule of N + 1 levels.</param>
    /// <param name="sigma">The noise level to locate.</param>
    /// <returns>0 below the schedule, N at or above its top, otherwise i + (sigma - sigma_i) / (sigma_(i+1) - sigma_i)
    /// truncated, for the bracket sigma_i &lt;= sigma &lt; sigma_(i+1).</returns>
    internal static int SigmaToTimestep(T[] sigmas, double sigma)
    {
        // Find the bracket by counting the levels at or below sigma. The count is an index: count it in int
        // (a 0/1 sum in Half stops being exact past 2048 levels).
        var engine = AiDotNetEngine.Current;
        var schedule = new Tensor<T>(new[] { sigmas.Length }, new Vector<T>(sigmas));
        var sigmaT = NumOps.FromDouble(sigma);
        int atOrBelow = engine.TensorCountNonzero(engine.TensorLessEqual(schedule, Tensor<T>.CreateDefault(schedule._shape, sigmaT)));

        if (atOrBelow == 0)
            return 0;
        if (atOrBelow >= sigmas.Length)
            return sigmas.Length - 1;

        int i = atOrBelow - 1;
        var sigmaI = NumOps.ToDouble(sigmas[i]);
        var sigmaI1 = NumOps.ToDouble(sigmas[i + 1]);
        var t = (sigma - sigmaI) / (sigmaI1 - sigmaI + 1e-8);
        return (int)(i + t);
    }

    /// <summary>
    /// Scales a tensor by a scalar value.
    /// </summary>
    private Tensor<T> ScaleTensor(Tensor<T> tensor, double scale)
    {
        return Engine.TensorMultiplyScalar(tensor, NumOps.FromDouble(scale));
    }

    #endregion

    #region IParameterizable Implementation



    #endregion

    #region ICloneable Implementation

    #endregion

    #region Metadata

    /// <inheritdoc />
    public override ModelMetadata<T> GetModelMetadata()
    {
        var metadata = new ModelMetadata<T>
        {
            Name = "ConsistencyModel",
            Version = "1.0",
            Description = "Consistency Model for single-step or few-step image generation",
            FeatureCount = (int)System.Math.Min((long)int.MaxValue, ParameterCount),
            Complexity = ParameterCount
        };

        metadata.SetProperty("num_train_steps", _numTrainSteps);
        metadata.SetProperty("sigma_min", _sigmaMin);
        metadata.SetProperty("sigma_max", _sigmaMax);
        metadata.SetProperty("rho", _rho);
        metadata.SetProperty("is_distilled", _isDistilled);

        return metadata;
    }

    #endregion
}
