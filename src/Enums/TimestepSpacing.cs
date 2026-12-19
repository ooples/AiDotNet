namespace AiDotNet.Enums;

/// <summary>
/// How a diffusion scheduler spreads its inference timesteps over the training timesteps (diffusers'
/// <c>timestep_spacing</c>).
/// </summary>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> A model trained on 1000 noise levels is sampled with far fewer steps. This setting picks which
/// of the 1000 levels those steps visit. Use the value in the checkpoint's <c>scheduler_config.json</c>: the model was
/// tuned for that grid.
/// </para>
/// </remarks>
public enum TimestepSpacing
{
    /// <summary>
    /// <c>"leading"</c>: <c>arange(0, N) * (T // N)</c> reversed, plus the steps offset. The grid starts at the clean
    /// end, so the noisiest step is below <c>T - 1</c>.
    /// </summary>
    Leading,

    /// <summary>
    /// <c>"linspace"</c>: <c>linspace(0, T - 1, N)</c> reversed. Euler-family schedulers keep the fractional values and
    /// interpolate their noise levels; the others round them.
    /// </summary>
    Linspace,

    /// <summary>
    /// <c>"trailing"</c>: <c>round(arange(T, 0, -T / N)) - 1</c>. The grid starts at the noisiest step <c>T - 1</c>
    /// (Lin et al. 2024, "Common Diffusion Noise Schedules and Sample Steps are Flawed").
    /// </summary>
    Trailing
}
