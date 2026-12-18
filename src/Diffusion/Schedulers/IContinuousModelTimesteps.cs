namespace AiDotNet.Diffusion.Schedulers;

/// <summary>
/// A scheduler whose denoiser timesteps are continuous: each integer timestep of its schedule stands for a real
/// model timestep (EDM's c_noise), which the diffusion model hands the noise predictor.
/// </summary>
internal interface IContinuousModelTimesteps
{
    /// <summary>The continuous timestep the denoiser embeds at integer timestep <paramref name="timestep"/>.</summary>
    double ModelTimestep(int timestep);
}
