using System.Runtime.CompilerServices;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Training;

/// <summary>
/// The batch a training trace works on, recorded as graph nodes. The trace notes a host read of a recorded value only, so
/// a forward or a loss that read the plan's own input or target tensor and computed with the numbers kept the first
/// batch's in every later step, without an error.
/// </summary>
internal static class CompiledStepInput<T>
{
    private static readonly ConditionalWeakTable<Tensor<T>, Tensor<T>> Sources = new();

    /// <summary>
    /// <paramref name="value"/> behind an identity node that copies it again on every replay; the tensor itself outside a
    /// trace, and for a sparse tensor, whose layout a dense copy would lose.
    /// </summary>
    internal static Tensor<T> Record(Tensor<T> value, string name)
    {
        if (GraphMode.Current is not { } scope || value is SparseTensor<T>) return value;
        var recorded = scope.RecordUnary(
            LazyNodeType.Custom,
            name,
            value,
            value._shape,
            (replayEngine, result) => DirectGpuTensorEngine.CopyResultInto(replayEngine, value, result),
            // The batch is not trained: nothing to accumulate.
            static (_, _, _, _, _, _) => { });
        Sources.Add(recorded, value);
        return recorded;
    }

    /// <summary>
    /// The tensor behind a value from <see cref="Record"/>, for a check that only rejects a batch or recognizes its
    /// layout. No number read from it may enter the objective: the plan would keep the first batch's.
    /// </summary>
    internal static Tensor<T> ForCheck(Tensor<T> value)
        => Sources.TryGetValue(value, out var source) ? source : value;
}
