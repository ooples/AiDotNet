using AiDotNet.Enums;
using AiDotNet.Attributes;

namespace AiDotNet.Diffusion.Schedulers;

/// <summary>
/// LCM (Latent Consistency Model) scheduler for ultra-fast diffusion sampling.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// The LCM scheduler implements the sampling procedure for Latent Consistency Models,
/// which can generate high-quality images in just 1-8 steps. It uses a consistency
/// distillation approach where the model learns to directly predict the final output.
/// </para>
/// <para>
/// <b>For Beginners:</b> LCM is the fastest way to generate images with diffusion models.
///
/// The key insight:
/// - Normal diffusion: Needs 20-50 steps, each requiring a full model evaluation
/// - LCM: Needs only 2-8 steps by training the model to "skip ahead"
///
/// How it achieves this:
/// 1. A teacher model (e.g., Stable Diffusion) is trained normally
/// 2. The LCM student learns to predict what the teacher would produce after many steps
/// 3. At inference, the student can jump directly to near-final results
///
/// Key characteristics:
/// - Ultra-fast: 2-8 steps for good quality (vs 20-50 for normal methods)
/// - Compatible: Can be applied to existing Stable Diffusion models via LoRA
/// - Quality: Slight trade-off vs full-step methods, but excellent for interactive use
/// - Real-time: Enables near-real-time image generation
///
/// Common configurations:
/// - 4 steps with guidance 1.0: Fast, good quality
/// - 8 steps with guidance 1.5: Higher quality, still very fast
/// </para>
/// <para>
/// <b>Reference:</b> Luo et al., "Latent Consistency Models: Synthesizing High-Resolution Images with Few-Step Inference", 2023
/// </para>
/// </remarks>
[ComponentType(ComponentType.Scheduler)]
[PipelineStage(PipelineStage.Training)]
public sealed class LCMScheduler<T> : NoiseSchedulerBase<T>
{
    /// <summary>
    /// The number of original inference steps that each LCM step "skips" through.
    /// </summary>
    private readonly int _originalInferenceSteps;

    /// <summary>
    /// The consistency-model boundary-condition constants of diffusers' LCMScheduler
    /// (<c>sigma_data</c> and <c>timestep_scaling</c>).
    /// </summary>
    private const double LcmSigmaData = 0.5;
    private const double LcmTimestepScaling = 10.0;

    /// <summary>
    /// Initializes a new instance of the LCM scheduler.
    /// </summary>
    /// <param name="config">Configuration for the scheduler including beta schedule parameters.</param>
    /// <param name="originalInferenceSteps">
    /// The number of steps the original (teacher) model used. Default: 50.
    /// This is used to determine the timestep spacing for consistency sampling.
    /// </param>
    /// <exception cref="ArgumentNullException">Thrown when config is null.</exception>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Create an LCM scheduler for ultra-fast generation.
    /// Use 4-8 inference steps for the best speed/quality trade-off.
    /// </para>
    /// <example>
    /// <code>
    /// var config = SchedulerConfig&lt;double&gt;.CreateStableDiffusion();
    /// var scheduler = new LCMScheduler&lt;double&gt;(config, originalInferenceSteps: 50);
    /// scheduler.SetTimesteps(4); // Just 4 steps!
    /// </code>
    /// </example>
    /// </remarks>
    public LCMScheduler(SchedulerConfig<T> config, int originalInferenceSteps = 50) : base(config)
    {
        if (originalInferenceSteps <= 0)
            throw new ArgumentOutOfRangeException(nameof(originalInferenceSteps),
                "Original inference steps must be positive.");

        _originalInferenceSteps = originalInferenceSteps;
    }

    /// <summary>
    /// Sets up the inference timesteps for LCM's skipping schedule.
    /// </summary>
    /// <param name="inferenceSteps">Number of LCM steps (typically 2-8).</param>
    /// <remarks>
    /// LCM uses a special timestep schedule that skips through the original model's
    /// timesteps according to the consistency model's training.
    /// </remarks>
    public override void SetTimesteps(int inferenceSteps)
    {
        if (inferenceSteps <= 0)
            throw new ArgumentOutOfRangeException(nameof(inferenceSteps), "Inference steps must be positive.");

        if (inferenceSteps > _originalInferenceSteps)
            throw new ArgumentOutOfRangeException(nameof(inferenceSteps),
                $"Inference steps ({inferenceSteps}) cannot exceed the original inference steps ({_originalInferenceSteps}) the LCM was distilled on.");

        // diffusers LCMScheduler.set_timesteps: the distillation timesteps are
        // lcm_origin_timesteps = range(1, originalSteps + 1) * c - 1 (c = trainTimesteps / originalSteps), i.e.
        // 999, 979, ..., 19 for 50 original steps, and the inference schedule takes the entries at
        // floor(linspace(0, originalSteps, inferenceSteps, endpoint=False)) of that list, highest first.
        // Guard: prevents c = 0 when _originalInferenceSteps > TrainTimesteps
        int originalStride = Math.Max(1, Config.TrainTimesteps / _originalInferenceSteps);

        var timestepList = new List<int>();
        for (int i = 0; i < inferenceSteps; i++)
        {
            int index = (int)Math.Floor(i * ((double)_originalInferenceSteps / inferenceSteps));
            int originalStep = _originalInferenceSteps - index; // range(1, originalSteps + 1) reversed
            int timestep = originalStep * originalStride - 1;
            timestepList.Add(Math.Min(Math.Max(timestep, 0), Config.TrainTimesteps - 1));
        }

        // Apply LCM-specific timestep schedule
        SetTimestepArray(timestepList.ToArray());
    }

    /// <summary>
    /// Performs one LCM denoising step.
    /// </summary>
    /// <param name="modelOutput">The model's consistency prediction (predicts x_0 directly).</param>
    /// <param name="timestep">The current timestep in the diffusion process.</param>
    /// <param name="sample">The current noisy sample.</param>
    /// <param name="eta">
    /// Stochasticity parameter (0-1): the share of fresh noise in the re-noising. 0 is deterministic,
    /// 1 (with <paramref name="noise"/>) is diffusers' LCM sampling; the noise variance is 1 - alpha_next for every eta.
    /// </param>
    /// <param name="noise">Random noise for stochastic sampling when eta > 0.</param>
    /// <returns>The denoised sample for the previous timestep.</returns>
    /// <remarks>
    /// <para>
    /// LCM step procedure:
    /// 1. The model predicts x_0 (the clean image) directly
    /// 2. Apply the boundary condition denoised = c_out * x_0 + c_skip * x_t and re-noise it to the next
    ///    timestep: x_next = sqrt(alpha_next) * denoised + sqrt(1-alpha_next) * noise
    /// 3. At the final step, return the denoised sample (no noise added)
    ///
    /// This is much simpler than traditional schedulers because the consistency model
    /// already learned to predict the final output in one step.
    /// </para>
    /// </remarks>
    public override Vector<T> Step(Vector<T> modelOutput, int timestep, Vector<T> sample, T eta, Vector<T>? noise = null)
    {
        ValidateStepParameters(modelOutput, sample, timestep);

        // Convert model output to x_0 prediction based on prediction type
        Vector<T> predOriginal;
        T alphaCumprod = AlphasCumulativeProduct[timestep];
        T sqrtAlphaCumprod = NumOps.Sqrt(alphaCumprod);
        T sqrtOneMinusAlphaCumprod = NumOps.Sqrt(NumOps.Subtract(NumOps.One, alphaCumprod));

        switch (Config.PredictionType)
        {
            case DiffusionPredictionType.Sample:
                predOriginal = modelOutput;
                break;

            case DiffusionPredictionType.VPrediction:
                var vX0 = Engine.Multiply(sample, sqrtAlphaCumprod);
                var vEps = Engine.Multiply(modelOutput, sqrtOneMinusAlphaCumprod);
                predOriginal = Engine.Subtract(vX0, vEps);
                break;

            default: // Epsilon
                var noiseTerm = Engine.Multiply(modelOutput, sqrtOneMinusAlphaCumprod);
                var numerator = Engine.Subtract(sample, noiseTerm);
                predOriginal = Engine.Divide(numerator, sqrtAlphaCumprod);
                break;
        }

        predOriginal = ClipSampleIfNeeded(predOriginal);

        // Consistency-model boundary condition (diffusers get_scalings_for_boundary_condition_discrete with
        // sigma_data = 0.5 and timestep_scaling = 10): denoised = c_out * x_0 + c_skip * x_t.
        double scaledTimestep = timestep * LcmTimestepScaling;
        double boundaryDenominator = scaledTimestep * scaledTimestep + LcmSigmaData * LcmSigmaData;
        T cSkip = NumOps.FromDouble(LcmSigmaData * LcmSigmaData / boundaryDenominator);
        T cOut = NumOps.FromDouble(scaledTimestep / Math.Sqrt(boundaryDenominator));
        var denoised = Engine.Add(Engine.Multiply(predOriginal, cOut), Engine.Multiply(sample, cSkip));

        // Find the next timestep in the schedule
        int stepIndex = FindTimestepIndex(timestep);
        var timesteps = Timesteps;

        // If this is the last step, return the clean prediction
        if (stepIndex >= timesteps.Length - 1)
        {
            return denoised;
        }

        // Get alpha_cumprod for the next (lower noise) timestep
        int nextTimestep = timesteps[stepIndex + 1];
        T alphaCumprodNext = AlphasCumulativeProduct[nextTimestep];
        T sqrtAlphaCumprodNext = NumOps.Sqrt(alphaCumprodNext);
        T sqrtOneMinusAlphaCumprodNext = NumOps.Sqrt(NumOps.Subtract(NumOps.One, alphaCumprodNext));

        // LCM re-noises the denoised sample to the next timestep:
        // x_next = sqrt(alpha_next) * denoised + sqrt(1 - alpha_next) * z, with z a unit-variance noise.
        // diffusers draws z fresh (eta = 1 here). For eta in [0, 1) z mixes the noise implied by the current
        // sample with the fresh noise, z = sqrt(1 - eta^2) * eps_implied + eta * noise, so the variance stays
        // 1 - alpha_next for every eta (eta = 0 is the deterministic schedule).
        var scaledOriginal = Engine.Multiply(predOriginal, sqrtAlphaCumprod);
        var residual = Engine.Subtract(sample, scaledOriginal);
        var renoise = Engine.Divide(residual, sqrtOneMinusAlphaCumprod);

        if (NumOps.GreaterThan(eta, NumOps.Zero) && noise != null)
        {
            double etaValue = Math.Min(1.0, NumOps.ToDouble(eta));
            var keptNoise = Engine.Multiply(renoise, NumOps.FromDouble(Math.Sqrt(1.0 - etaValue * etaValue)));
            var freshNoise = Engine.Multiply(noise, NumOps.FromDouble(etaValue));
            renoise = Engine.Add(keptNoise, freshNoise);
        }

        var signalPart = Engine.Multiply(denoised, sqrtAlphaCumprodNext);
        var noisePart = Engine.Multiply(renoise, sqrtOneMinusAlphaCumprodNext);
        var prevSample = Engine.Add(signalPart, noisePart);

        return prevSample;
    }

    /// <summary>
    /// Finds the index of a timestep in the current schedule.
    /// </summary>
    private int FindTimestepIndex(int timestep)
    {
        var timesteps = Timesteps;
        for (int i = 0; i < timesteps.Length; i++)
        {
            if (timesteps[i] == timestep)
                return i;
        }

        int closestIdx = 0;
        int closestDist = Math.Abs(timesteps[0] - timestep);
        for (int i = 1; i < timesteps.Length; i++)
        {
            int dist = Math.Abs(timesteps[i] - timestep);
            if (dist < closestDist)
            {
                closestDist = dist;
                closestIdx = i;
            }
        }

        return closestIdx;
    }

    /// <inheritdoc />
    public override Dictionary<string, object> GetState()
    {
        var state = base.GetState();
        state["original_inference_steps"] = _originalInferenceSteps;
        return state;
    }
}
