namespace AiDotNet.PhysicsInformed;

/// <summary>
/// Configuration options for <see cref="GpuPINNTrainer{T}"/>.
/// </summary>
/// <remarks>
/// <para>
/// The trainer runs every tensor operation on the process-wide engine (<c>AiDotNetEngine.Current</c>), or on the CPU
/// engine when <see cref="EnableGpu"/> is false; there is no separate GPU code path to tune. These options therefore
/// hold only what the trainer actually reads.
/// </para>
/// <para>
/// For Beginners:
/// - EnableGpu: whether training may use an installed GPU engine; false trains on the CPU
/// - VerboseLogging: trace the start, per-epoch progress and end of training
/// </para>
/// </remarks>
public class GpuPINNTrainingOptions
{
    /// <summary>
    /// Gets or sets whether the trainer uses a GPU engine when the process has one installed. Default: true.
    /// </summary>
    /// <remarks>
    /// With this true, training runs on the process-wide engine, so it uses the GPU when a GPU engine is installed.
    /// With this false, each <see cref="GpuPINNTrainer{T}.Train"/> call runs on the CPU engine even when a GPU
    /// engine is installed, and the process's engine is restored when the call returns.
    /// </remarks>
    public bool EnableGpu { get; set; } = true;

    /// <summary>
    /// Gets or sets whether to trace (System.Diagnostics.Trace) the start of training, each epoch's loss and the end of training. Default: false.
    /// </summary>
    public bool VerboseLogging { get; set; } = false;
}
