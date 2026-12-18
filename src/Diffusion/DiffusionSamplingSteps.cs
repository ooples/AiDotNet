using AiDotNet.Diffusion.Schedulers;
using AiDotNet.Interfaces;

namespace AiDotNet.Diffusion;

/// <summary>
/// The scheduler-coordinate bookkeeping every diffusion sampling loop shares: scaling the starting noise, scaling the
/// sample to the denoiser's input coordinates for each step, and converting a forward-noised start into the
/// scheduler's sampling coordinates.
/// </summary>
/// <remarks>
/// <para>
/// Sigma-space schedulers (Euler, Euler ancestral, Heun, LMS, DPM++ SDE, the consistency sampler) carry the sample
/// x = x0 + sigma eps, while the denoiser was trained on the variance-preserving x_t = sqrt(a_t) x0 + sqrt(1 - a_t) eps.
/// diffusers bridges the two with <c>latents * scheduler.init_noise_sigma</c> at the start,
/// <c>scheduler.scale_model_input(latents, t)</c> before every denoiser call and the sigma-space <c>add_noise</c> for
/// image-to-X starts. Every loop that calls <see cref="INoiseScheduler{T}.Step"/> goes through these helpers, so a loop
/// cannot hand the scheduler's sample to the denoiser unscaled. For variance-preserving schedulers (DDIM, DDPM,
/// DPM-Solver++, UniPC) every helper is the identity.
/// </para>
/// </remarks>
internal static class DiffusionSamplingSteps
{
    /// <summary>
    /// Scales unit Gaussian initial noise to the scheduler's initial noise level (diffusers'
    /// <c>latents * scheduler.init_noise_sigma</c>). Call after <c>SetTimesteps</c>.
    /// </summary>
    internal static Tensor<T> ScaleInitialNoise<T>(INoiseScheduler<T> scheduler, Tensor<T> noise)
    {
        if (scheduler is null) throw new ArgumentNullException(nameof(scheduler));
        if (noise is null) throw new ArgumentNullException(nameof(noise));
        return scheduler is INoiseSchedulerInputScaling<T> scaling
            ? AiDotNetEngine.Current.TensorMultiplyScalar(noise, scaling.InitialNoiseSigma)
            : noise;
    }

    /// <summary>
    /// The denoiser input for <paramref name="sample"/> at <paramref name="timestep"/> (diffusers'
    /// <c>scheduler.scale_model_input</c>); the sample itself is not modified.
    /// </summary>
    internal static Tensor<T> ScaleModelInput<T>(INoiseScheduler<T> scheduler, Tensor<T> sample, int timestep)
    {
        if (scheduler is null) throw new ArgumentNullException(nameof(scheduler));
        if (sample is null) throw new ArgumentNullException(nameof(sample));
        return scheduler is INoiseSchedulerInputScaling<T> scaling ? scaling.ScaleModelInput(sample, timestep) : sample;
    }

    /// <summary>
    /// Converts a variance-preserving noisy sample sqrt(a_t) x0 + sqrt(1 - a_t) eps (what <c>AddNoise</c> returns)
    /// into the scheduler's sampling coordinates: unchanged for variance-preserving schedulers, and
    /// x0 + sigma_t eps = x / sqrt(a_t) for sigma-space ones (diffusers' Euler/LMS/Heun <c>add_noise</c>).
    /// </summary>
    internal static Vector<T> ToSchedulerSampleSpace<T>(INoiseScheduler<T> scheduler, Vector<T> varPreservingSample, int timestep)
    {
        if (scheduler is null) throw new ArgumentNullException(nameof(scheduler));
        if (varPreservingSample is null) throw new ArgumentNullException(nameof(varPreservingSample));
        if (scheduler is not INoiseSchedulerInputScaling<T>)
            return varPreservingSample;
        var ops = MathHelper.GetNumericOperations<T>();
        T sqrtAlphaCumprod = ops.Sqrt(scheduler.GetAlphaCumulativeProduct(timestep));
        return AiDotNetEngine.Current.Divide(varPreservingSample, sqrtAlphaCumprod);
    }

    /// <summary>
    /// The start of an image-to-X loop: <paramref name="clean"/> noised with <paramref name="noise"/> to
    /// <paramref name="timestep"/> by the scheduler's forward process, in the scheduler's sampling coordinates.
    /// </summary>
    internal static Tensor<T> NoiseToTimestep<T>(INoiseScheduler<T> scheduler, Tensor<T> clean, Tensor<T> noise, int timestep)
    {
        if (scheduler is null) throw new ArgumentNullException(nameof(scheduler));
        if (clean is null) throw new ArgumentNullException(nameof(clean));
        if (noise is null) throw new ArgumentNullException(nameof(noise));
        if (scheduler is NoiseSchedulerBase<T> scheduled)
            return new Tensor<T>(clean._shape, scheduled.AddNoiseOnSchedule(clean.ToVector(), noise.ToVector(), timestep));
        var noisy = scheduler.AddNoise(clean.ToVector(), noise.ToVector(), timestep);
        return new Tensor<T>(clean._shape, ToSchedulerSampleSpace(scheduler, noisy, timestep));
    }

    /// <summary>
    /// One step of a sampling loop: <paramref name="predictNoise"/> sees <paramref name="sample"/> scaled to the
    /// denoiser's input coordinates, and the scheduler steps the unscaled sample (eta = 0).
    /// </summary>
    /// <param name="scheduler">The scheduler driving the loop.</param>
    /// <param name="sample">The evolving sample, in the scheduler's sampling coordinates.</param>
    /// <param name="timestep">The current timestep.</param>
    /// <param name="predictNoise">The denoiser call for the step (both guidance branches); it receives the scaled input.</param>
    /// <returns>The sample at the next timestep, with the shape of <paramref name="sample"/>.</returns>
    internal static Tensor<T> DenoiseStep<T>(INoiseScheduler<T> scheduler, Tensor<T> sample, int timestep,
        Func<Tensor<T>, Tensor<T>> predictNoise)
    {
        if (scheduler is null) throw new ArgumentNullException(nameof(scheduler));
        if (sample is null) throw new ArgumentNullException(nameof(sample));
        if (predictNoise is null) throw new ArgumentNullException(nameof(predictNoise));

        var prediction = predictNoise(ScaleModelInput(scheduler, sample, timestep));
        var next = scheduler.Step(prediction.ToVector(), timestep, sample.ToVector(),
            MathHelper.GetNumericOperations<T>().Zero);
        return new Tensor<T>(sample._shape, next);
    }
}
