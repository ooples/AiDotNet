using AiDotNet.Enums;
using AiDotNet.Attributes;

namespace AiDotNet.Diffusion.Schedulers;

/// <summary>
/// DDPM (Denoising Diffusion Probabilistic Models) scheduler implementation.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// DDPM is the original diffusion model scheduler that uses a Markov chain of Gaussian
/// transitions to gradually denoise samples. It requires many steps (typically 1000) but
/// produces high-quality results with well-understood theoretical properties.
/// </para>
/// <para>
/// <b>For Beginners:</b> DDPM is the foundational method for diffusion image generation.
///
/// Think of it like restoring a photograph that has been progressively damaged:
/// - Training: Learn how each level of damage looks
/// - Generation: Start with pure static and remove damage one tiny step at a time
///
/// Key characteristics:
/// - Stochastic: Each step adds a small amount of random noise
/// - Many steps needed: Typically 1000 steps for good quality
/// - Well-studied: Strong theoretical guarantees on output quality
/// - Variance can be learned or fixed
///
/// The step formula:
/// x_{t-1} = (1/sqrt(alpha_t)) * (x_t - (beta_t / sqrt(1-alpha_cumprod_t)) * eps) + sigma_t * z
///
/// Where z is random noise and sigma_t controls the stochasticity.
/// </para>
/// <para>
/// <b>Reference:</b> Ho et al., "Denoising Diffusion Probabilistic Models", NeurIPS 2020
/// </para>
/// </remarks>
[ComponentType(ComponentType.Scheduler)]
[PipelineStage(PipelineStage.Training)]
public sealed class DDPMScheduler<T> : NoiseSchedulerBase<T>
{
    /// <inheritdoc />
    /// <remarks>diffusers keeps the exact zero terminal alpha_cumprod for this scheduler.</remarks>
    private protected override bool KeepsZeroTerminalSnr => true;

    /// <summary>
    /// Initializes a new instance of the DDPM scheduler.
    /// </summary>
    /// <param name="config">Configuration for the scheduler including beta schedule parameters.</param>
    /// <exception cref="ArgumentNullException">Thrown when config is null.</exception>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Create a DDPM scheduler with custom settings, or use
    /// <see cref="SchedulerConfig{T}.CreateDefault"/> for standard DDPM defaults (1000 steps).
    /// </para>
    /// <example>
    /// <code>
    /// var config = SchedulerConfig&lt;double&gt;.CreateDefault();
    /// var scheduler = new DDPMScheduler&lt;double&gt;(config);
    /// scheduler.SetTimesteps(1000);
    /// </code>
    /// </example>
    /// </remarks>
    public DDPMScheduler(SchedulerConfig<T> config) : base(config)
    {
    }

    /// <summary>
    /// Performs one DDPM denoising step.
    /// </summary>
    /// <param name="modelOutput">The model's noise prediction (epsilon) or sample prediction.</param>
    /// <param name="timestep">The current timestep in the diffusion process.</param>
    /// <param name="sample">The current noisy sample.</param>
    /// <param name="eta">Not directly used in DDPM (always stochastic). Included for interface compatibility.</param>
    /// <param name="noise">
    /// Random noise for stochastic sampling. Required for all timesteps except t=0.
    /// If null at non-zero timesteps, falls back to deterministic (no noise added).
    /// </param>
    /// <returns>The denoised sample for the previous timestep.</returns>
    /// <exception cref="ArgumentNullException">Thrown when modelOutput or sample is null.</exception>
    /// <exception cref="ArgumentException">Thrown when modelOutput and sample have different lengths.</exception>
    /// <exception cref="ArgumentOutOfRangeException">Thrown when timestep is out of range.</exception>
    /// <remarks>
    /// <para>
    /// The DDPM reverse step:
    /// 1. Predict x_0 from model output (depends on prediction type)
    /// 2. Compute mean: mu = (1/sqrt(alpha_t)) * (x_t - (beta_t/sqrt(1-alpha_bar_t)) * eps)
    /// 3. Add noise: x_{t-1} = mu + sigma_t * z (where z ~ N(0,I))
    /// </para>
    /// </remarks>
    public override Vector<T> Step(Vector<T> modelOutput, int timestep, Vector<T> sample, T eta, Vector<T>? noise = null)
    {
        ValidateStepParameters(modelOutput, sample, timestep);

        int t = timestep;

        // The step lands on the next inference timestep (or the clean end, alpha_cumprod = 1, after the last
        // one), so with a strided schedule the transition spans several training steps: its alpha is the ratio
        // of the cumulative products, not the single-step Alphas[t] (diffusers DDPMScheduler.step).
        T alphaCumprod = AlphasCumulativeProduct[t];
        int prevT = GetPreviousTimestep(t);
        T alphaCumprodPrev = prevT >= 0 ? AlphasCumulativeProduct[prevT] : NumOps.One;
        T alpha = NumOps.Divide(alphaCumprod, alphaCumprodPrev);
        T beta = NumOps.Subtract(NumOps.One, alpha);

        // Compute useful quantities
        T oneMinusAlphaCumprod = NumOps.Subtract(NumOps.One, alphaCumprod);
        T oneMinusAlphaCumprodPrev = NumOps.Subtract(NumOps.One, alphaCumprodPrev);
        T sqrtAlphaCumprod = NumOps.Sqrt(alphaCumprod);
        T sqrtOneMinusAlphaCumprod = NumOps.Sqrt(oneMinusAlphaCumprod);

        // Posterior mean coefficients:
        // mu = coeff1 * x_0 + coeff2 * x_t
        T coeff1 = NumOps.Divide(
            NumOps.Multiply(NumOps.Sqrt(alphaCumprodPrev), beta),
            oneMinusAlphaCumprod);
        T coeff2 = NumOps.Divide(
            NumOps.Multiply(NumOps.Sqrt(alpha), oneMinusAlphaCumprodPrev),
            oneMinusAlphaCumprod);

        // Posterior noise scale (except on the final step to the clean sample)
        bool addNoise = prevT >= 0 && noise != null;
        T sigma = NumOps.Zero;
        if (addNoise)
        {
            T variance = NumOps.Divide(
                NumOps.Multiply(beta, oneMinusAlphaCumprodPrev),
                oneMinusAlphaCumprod);

            T minVariance = NumOps.FromDouble(1e-20);
            if (NumOps.LessThan(variance, minVariance))
                variance = minVariance;

            sigma = NumOps.Sqrt(variance);
        }

        // Fused single-pass path when sample clipping is not active (1 allocation instead of 7-9).
        if (!Config.ClipSample && SchedulerTensorOps.CanUseFusedLinearCombine<T>())
        {
            T cSample;
            T cModel;
            switch (Config.PredictionType)
            {
                case DiffusionPredictionType.Sample:
                    cSample = coeff2;
                    cModel = coeff1;
                    break;

                case DiffusionPredictionType.VPrediction:
                    cSample = NumOps.Add(coeff2, NumOps.Multiply(coeff1, sqrtAlphaCumprod));
                    cModel = NumOps.Negate(NumOps.Multiply(coeff1, sqrtOneMinusAlphaCumprod));
                    break;

                default: // Epsilon
                    cSample = NumOps.Add(coeff2, NumOps.Divide(coeff1, sqrtAlphaCumprod));
                    cModel = NumOps.Negate(NumOps.Divide(NumOps.Multiply(coeff1, sqrtOneMinusAlphaCumprod), sqrtAlphaCumprod));
                    break;
            }

            return addNoise
                ? SchedulerTensorOps.LinearCombine3(sample, cSample, modelOutput, cModel, noise!, sigma)
                : SchedulerTensorOps.LinearCombine2(sample, cSample, modelOutput, cModel);
        }

        // Step 1: Predict x_0 based on prediction type
        Vector<T> predictedOriginal;
        switch (Config.PredictionType)
        {
            case DiffusionPredictionType.Sample:
                predictedOriginal = modelOutput;
                break;

            case DiffusionPredictionType.VPrediction:
                // x_0 = sqrt(alpha_cumprod) * x_t - sqrt(1-alpha_cumprod) * v
                predictedOriginal = SchedulerTensorOps.LinearCombine2(
                    sample, sqrtAlphaCumprod, modelOutput, NumOps.Negate(sqrtOneMinusAlphaCumprod));
                break;

            default: // Epsilon prediction
                // x_0 = (x_t - sqrt(1-alpha_cumprod) * eps) / sqrt(alpha_cumprod)
                var noiseTerm = Engine.Multiply(modelOutput, sqrtOneMinusAlphaCumprod);
                var numerator = Engine.Subtract(sample, noiseTerm);
                predictedOriginal = Engine.Divide(numerator, sqrtAlphaCumprod);
                break;
        }

        // Optionally clip predicted original
        predictedOriginal = ClipSampleIfNeeded(predictedOriginal);

        // Step 2 & 3: Compute posterior mean and optionally add noise
        return addNoise
            ? SchedulerTensorOps.LinearCombine3(predictedOriginal, coeff1, sample, coeff2, noise!, sigma)
            : SchedulerTensorOps.LinearCombine2(predictedOriginal, coeff1, sample, coeff2);
    }
}
