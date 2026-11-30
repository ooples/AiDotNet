namespace AiDotNet.KnowledgeDistillation;

/// <summary>
/// Slot layout of the distillation loss-component accumulator. It matches the engine's
/// <c>AiDotNet.Tensors.Engines.DistillationLossComponents</c>, so an engine that computes the components inside its
/// fused kernel and the composed fallback fill the same tensor.
/// </summary>
/// <remarks>
/// Every slot holds a sum over rows: divide by <see cref="Rows"/> (or by <see cref="LabeledRows"/> for
/// <see cref="HardCrossEntropy"/>) for a mean.
/// </remarks>
internal static class DistillationComponentSlots
{
    /// <summary>Sum over rows of <c>T^2 * KL(teacher_T || student_T)</c>.</summary>
    public const int SoftKlTemperatureScaled = 0;

    /// <summary>Sum over labeled rows of the hard-label cross-entropy.</summary>
    public const int HardCrossEntropy = 1;

    /// <summary>Sum over rows of the entropy (nats) of the teacher distribution the soft term uses.</summary>
    public const int TeacherEntropy = 2;

    /// <summary>Rows whose student arg-max is a teacher arg-max.</summary>
    public const int Top1Agreement = 3;

    /// <summary>Rows accumulated.</summary>
    public const int Rows = 4;

    /// <summary>Accumulated rows that carried a hard-label term.</summary>
    public const int LabeledRows = 5;

    /// <summary>Length of the accumulator.</summary>
    public const int Count = 6;
}
