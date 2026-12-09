namespace AiDotNet.KnowledgeDistillation.Privileged;

/// <summary>
/// Settings of <see cref="PrivilegedDistillationTrainer{T}"/>.
/// </summary>
/// <remarks><para><b>For Beginners:</b> How long to train the teacher, the probe and the student, and in what batch
/// size.</para></remarks>
public sealed class PrivilegedDistillationOptions
{
    /// <summary>Gets or sets the passes over the data that train the teacher.</summary>
    public int TeacherEpochs { get; set; } = 50;

    /// <summary>Gets or sets the passes over the data that fit the probe before the student starts.</summary>
    public int ProbeWarmupEpochs { get; set; } = 20;

    /// <summary>Gets or sets the probe steps taken on each batch while the student trains (ADVISOR trains both
    /// together).</summary>
    public int ProbeStepsPerBatch { get; set; } = 1;

    /// <summary>Gets or sets the passes over the data that train the student.</summary>
    public int StudentEpochs { get; set; } = 50;

    /// <summary>Gets or sets the rows per batch.</summary>
    public int BatchSize { get; set; } = 64;

    /// <summary>Gets or sets the shuffling seed; null draws a secure random one.</summary>
    public int? Seed { get; set; }
}
