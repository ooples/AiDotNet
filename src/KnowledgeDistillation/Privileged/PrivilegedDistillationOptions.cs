namespace AiDotNet.KnowledgeDistillation.Privileged;

/// <summary>
/// Settings of <see cref="PrivilegedDistillationTrainer{T}"/>.
/// </summary>
/// <remarks><para><b>For Beginners:</b> How long to train the teacher, the probe and the student, and in what batch
/// size.</para></remarks>
public sealed class PrivilegedDistillationOptions
{
    /// <summary>Gets or sets the passes over the data that train the teacher.</summary>
    public int TeacherEpochs
    {
        get => _teacherEpochs;
        set => _teacherEpochs = NonNegative(value, nameof(TeacherEpochs));
    }
    private int _teacherEpochs = 50;

    /// <summary>Gets or sets the passes over the data that fit the probe before the student starts.</summary>
    public int ProbeWarmupEpochs
    {
        get => _probeWarmupEpochs;
        set => _probeWarmupEpochs = NonNegative(value, nameof(ProbeWarmupEpochs));
    }
    private int _probeWarmupEpochs = 20;

    /// <summary>Gets or sets the probe steps taken on each batch while the student trains (ADVISOR trains both
    /// together).</summary>
    public int ProbeStepsPerBatch
    {
        get => _probeStepsPerBatch;
        set => _probeStepsPerBatch = NonNegative(value, nameof(ProbeStepsPerBatch));
    }
    private int _probeStepsPerBatch = 1;

    /// <summary>Gets or sets the passes over the data that train the student.</summary>
    public int StudentEpochs
    {
        get => _studentEpochs;
        set => _studentEpochs = NonNegative(value, nameof(StudentEpochs));
    }
    private int _studentEpochs = 50;

    /// <summary>Gets or sets the rows per batch.</summary>
    public int BatchSize
    {
        get => _batchSize;
        set => _batchSize = Positive(value, nameof(BatchSize));
    }
    private int _batchSize = 64;

    /// <summary>Gets or sets the shuffling seed; null draws a secure random one.</summary>
    public int? Seed { get; set; }

    private static int NonNegative(int value, string name) =>
        value >= 0 ? value : throw new ArgumentOutOfRangeException(name, value, name + " cannot be negative.");

    private static int Positive(int value, string name) =>
        value > 0 ? value : throw new ArgumentOutOfRangeException(name, value, name + " must be positive.");
}
