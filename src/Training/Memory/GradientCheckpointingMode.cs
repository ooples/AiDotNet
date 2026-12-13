namespace AiDotNet.Training.Memory;

/// <summary>
/// When a training step uses gradient checkpointing (see <see cref="TrainingMemoryConfig.CheckpointingMode"/>).
/// </summary>
/// <remarks>
/// <para><b>For Beginners:</b> Checkpointing saves memory by recomputing some activations during the backward pass.
/// Automatic turns it on only for steps that would not otherwise fit in memory.</para>
/// </remarks>
public enum GradientCheckpointingMode
{
    /// <summary>Each step checkpoints only when its estimated footprint would not fit in available memory.</summary>
    Automatic = 0,

    /// <summary>Every step checkpoints.</summary>
    Always = 1,

    /// <summary>No step checkpoints.</summary>
    Never = 2,
}
