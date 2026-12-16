namespace AiDotNet.PhysicsInformed;

/// <summary>
/// Configuration options for <see cref="GpuPINNTrainer{T}"/>.
/// </summary>
/// <remarks>
/// <para>
/// The trainer runs every tensor operation on the process-wide engine (<c>AiDotNetEngine.Current</c>), so a GPU
/// engine accelerates training and the CPU engine does not; there is no separate GPU code path to tune. These
/// options therefore hold only what the trainer actually reads.
/// </para>
/// <para>
/// For Beginners:
/// - EnableGpu: whether the trainer may report and use a GPU engine when one is installed
/// - VerboseLogging: print the start, per-epoch progress and end of training
/// </para>
/// </remarks>
public class GpuPINNTrainingOptions
{
    /// <summary>
    /// Gets or sets whether the trainer uses a GPU engine when the process has one installed. Default: true.
    /// </summary>
    /// <remarks>
    /// The device is the process-wide engine's: install a GPU engine to train on the GPU, or switch the process to
    /// the CPU engine to train there. With this set to false, <see cref="GpuPINNTrainer{T}.IsUsingGpu"/> stays false
    /// and a training run on a GPU engine is reported with a trace warning, since the trainer cannot move work off
    /// the engine the network runs on.
    /// </remarks>
    public bool EnableGpu { get; set; } = true;

    /// <summary>
    /// Gets or sets whether to print the start of training, each epoch's loss and the end of training. Default: false.
    /// </summary>
    public bool VerboseLogging { get; set; } = false;
}
