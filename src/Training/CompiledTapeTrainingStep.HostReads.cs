using AiDotNet.Helpers;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Training;

public static partial class CompiledTapeTrainingStep<T>
{
    /// <summary>
    /// Runs a training objective while a compiled plan traces it, and refuses the trace when the objective read one of
    /// the step's traced values on the host.
    /// </summary>
    /// <remarks>
    /// <para>
    /// A compiled plan replays the engine ops its trace recorded. A value the forward computes on the host from a traced
    /// value (it reads the value, a batch's mean or scale, a window of lags, an index, and builds a tensor from the
    /// numbers) is not one of those ops: the plan keeps the first batch's tensor as a constant and every later step
    /// trains on it. Nothing fails; the loss is computed with the first batch's numbers.
    /// </para>
    /// <para>
    /// The trace notes the first such read (<c>LazyTensorScope.HostReadOp</c>). A closure objective's guard already
    /// refuses a trace with one; this does the same for every other training trace, as <c>torch.compile</c> breaks its
    /// graph at a <c>.item()</c>: the step then trains on the eager tape, which computes the value from each batch, and
    /// the reason is the step's miss reason. A model keeps the compiled step by computing such values with engine ops,
    /// or by declaring them through <see cref="CompiledStepHostValue{T}"/> (a choice made from the step's values) or
    /// <see cref="CompiledStepRandom{T}"/> (fresh random numbers), which the plan computes again on every replay.
    /// </para>
    /// </remarks>
    internal static Tensor<T> TraceStepObjective(Func<Tensor<T>> objective)
    {
        var loss = objective();
        ThrowIfTraceReadStepValuesOnHost();
        return loss;
    }

    /// <summary>
    /// The step's input as the training trace running on this thread sees it: a traced copy of
    /// <paramref name="input"/>, so that a host read of the input itself (not only of a value computed from it) is noted
    /// and refused like any other (see <see cref="TraceStepObjective"/>). Outside a training trace, the input itself.
    /// </summary>
    /// <remarks>
    /// The plan's input slot holds the first batch while the forward is traced. A forward that read it on the host (its
    /// mean, its last values, a lag window) and built a tensor from the numbers kept that batch in the plan, and nothing
    /// noted the read: the slot is an ordinary tensor, not a traced value. Multiplying by one records a node that reads
    /// the slot on every replay, passes the gradient through unchanged and leaves every value as it is.
    /// </remarks>
    internal static Tensor<T> TraceStepInput(Tensor<T> input)
    {
        if (input.Length == 0 || GraphMode.Current is not { IsProbe: false, TraceKind: GraphTraceKind.Training })
            return input;
        return AiDotNet.Tensors.Engines.AiDotNetEngine.Current.TensorMultiplyScalar(
            input, MathHelper.GetNumericOperations<T>().One);
    }

    /// <summary>
    /// Throws when the training trace running on this thread read one of its traced values on the host (see
    /// <see cref="TraceStepObjective"/>); does nothing outside a training trace.
    /// </summary>
    internal static void ThrowIfTraceReadStepValuesOnHost()
    {
        if (GraphMode.Current is { IsProbe: false, TraceKind: GraphTraceKind.Training, HostReadOp: { } read })
            throw new CompiledTraceHostReadException(HostReadGraphBreakReason(read));
    }

    /// <summary>The miss reason of a training trace refused for a host read of <paramref name="op"/>'s output.</summary>
    internal static string HostReadGraphBreakReason(string op)
        => "graph break: the training forward read the output of '" + op + "' on the host while the compiled plan was "
            + "traced, so a value computed from it would stay the first batch's on every later step; the step trains on "
            + "the eager tape, which computes it from each batch (compute it with engine ops, or declare it through "
            + "CompiledStepHostValue or CompiledStepRandom, to keep the compiled step)";
}

/// <summary>
/// A training trace refused because its objective read one of the step's traced values on the host (see
/// <see cref="CompiledTapeTrainingStep{T}.TraceStepObjective"/>). An <see cref="InvalidOperationException"/>, so every
/// compiled step that declines a trace it cannot replay declines this one too; a step that would retrace on every call
/// remembers it instead.
/// </summary>
internal sealed class CompiledTraceHostReadException : InvalidOperationException
{
    internal CompiledTraceHostReadException(string message) : base(message) { }
}
