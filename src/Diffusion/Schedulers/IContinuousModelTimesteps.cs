namespace AiDotNet.Diffusion.Schedulers;

/// <summary>
/// A scheduler whose denoiser timesteps are continuous: each integer timestep of its schedule stands for a real
/// model timestep (EDM's c_noise), which the diffusion model hands the noise predictor.
/// </summary>
internal interface IContinuousModelTimesteps
{
    /// <summary>
    /// Whether this scheduler's current settings give the denoiser continuous timesteps. A scheduler that does so only
    /// in some configurations (Euler with Karras noise levels, flow matching with inverted sigmas) returns false
    /// otherwise, and is then treated as a scheduler with integer timesteps.
    /// </summary>
    bool HasContinuousModelTimesteps { get; }

    /// <summary>The continuous timestep the denoiser embeds at integer timestep <paramref name="timestep"/>.</summary>
    double ModelTimestep(int timestep);

    /// <summary>The denoiser coordinate for training-table noise, independent of any inference grid.</summary>
    double TrainingModelTimestep(int timestep);
}

/// <summary>Schedulers that recover a clean sample from EDM's preconditioned network output.</summary>
internal interface IEdmOutputPreconditioning
{
}
