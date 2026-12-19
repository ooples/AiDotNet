namespace AiDotNet.Enums;

/// <summary>
/// How a flow-matching scheduler with resolution-dependent timestep shifting derives <c>mu</c> (the log of the shift)
/// for a sample.
/// </summary>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> Larger images need more of the sampling steps spent at high noise. These rules say how much
/// more, from the number of latent tokens the image has (and, for FLUX.2, the number of steps).
/// </para>
/// </remarks>
public enum FlowMatchingDynamicShiftRule
{
    /// <summary>
    /// diffusers' <c>calculate_shift</c> (FLUX.1): mu interpolates linearly from the base shift at the base token count
    /// to the max shift at the max token count.
    /// </summary>
    Linear,

    /// <summary>
    /// diffusers' <c>compute_empirical_mu(image_seq_len, num_steps)</c> (FLUX.2): above 4300 tokens
    /// mu = 0.00016927 n + 0.45666666; otherwise mu is interpolated in the step count between its 10-step value
    /// 8.73809524e-05 n + 1.89833333 and its 200-step value 0.00016927 n + 0.45666666.
    /// </summary>
    Flux2Empirical,

    /// <summary>
    /// The CogView4 pipeline's <c>calculate_shift</c> with the linear time shift (<c>time_shift_type="linear"</c>):
    /// mu = sqrt(n / base_image_seq_len) * max_shift + base_shift, and each noise level t becomes mu / (mu + 1 / t - 1).
    /// </summary>
    SquareRootLinearTimeShift
}
