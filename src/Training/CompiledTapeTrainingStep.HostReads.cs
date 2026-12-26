using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Training;

public static partial class CompiledTapeTrainingStep<T>
{
    /// <summary>
    /// Runs a training objective while a compiled plan traces it, and refuses the trace when the objective read one of
    /// the step's traced values, its input and target included, on the host.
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
    internal static Tensor<T> TraceStepObjective(
        Func<Tensor<T>, Tensor<T>> forward, Tensor<T> input,
        Func<Tensor<T>, Tensor<T>, Tensor<T>> computeLoss, Tensor<T> target)
    {
        // Recorded, so that a read of the batch itself is noted like a read of any value computed from it.
        var tracedInput = CompiledStepInput<T>.Record(input, "StepInput");
        var tracedTarget = ReferenceEquals(input, target) ? tracedInput : CompiledStepInput<T>.Record(target, "StepTarget");
        var loss = computeLoss(forward(tracedInput), tracedTarget);
        ThrowIfTraceReadStepValuesOnHost();
        return loss;
    }

    /// <summary>
    /// Throws when the training trace running on this thread read one of its traced values on the host (see
    /// <see cref="TraceStepObjective"/>); does nothing outside a training trace.
    /// </summary>
    internal static void ThrowIfTraceReadStepValuesOnHost()
    {
        if (GraphMode.Current is { IsProbe: false, TraceKind: GraphTraceKind.Training, HostReadOp: { } read })
            throw new InvalidOperationException(HostReadGraphBreakReason(read));
    }

    /// <summary>The miss reason of a training trace refused for a host read of <paramref name="op"/>'s output.</summary>
    internal static string HostReadGraphBreakReason(string op)
        => "graph break: the training forward read the output of '" + op + "' on the host while the compiled plan was "
            + "traced, so a value computed from it would stay the first batch's on every later step; the step trains on "
            + "the eager tape, which computes it from each batch (compute it with engine ops, or declare it through "
            + "CompiledStepHostValue or CompiledStepRandom, to keep the compiled step)";
}

/// <summary>
/// What a training trace advances before its plan is refused: per-step draws and running buffers. The eager step that then
/// trains the same batch takes the same draws and counts the batch once.
/// </summary>
internal sealed class RefusedTraceUndo<T> : IDisposable
{
    private readonly (Tensor<T> Live, Tensor<T> Saved)[] _state;
    private readonly CompiledStepRandom<T>.CaptureScope _draws;

    internal RefusedTraceUndo(IReadOnlyList<Interfaces.ITrainableLayer<T>> layers, Func<IReadOnlyList<Tensor<T>>>? requestState,
        Tensor<T>[] trained)
    {
        _state = FusedTrainingSession<T>.Capture(FusedTrainingSession<T>.LiveStepState(layers, requestState, trained));
        _draws = CompiledStepRandom<T>.CaptureDraws();
    }

    /// <summary>Puts the running buffers back, and returns the draws for the eager step to replay.</summary>
    internal CompiledStepRandom<T>.CaptureScope Undo()
    {
        if (_state.Length > 0) FusedTrainingSession<T>.RestoreTrainedTensors(_state);
        // The draws are copied out of any arena that the caller closes before the eager step.
        using var noArena = Tensors.Helpers.TensorArena.Suspend();
        return _draws.Detached();
    }

    public void Dispose() => _draws.Dispose();
}

/// <summary>
/// <see cref="RefusedTraceUndo{T}"/> for an accumulated step, whose micro-batches all run again when one of them is refused.
/// </summary>
internal sealed class RefusedGroupUndo<T>
{
    private readonly (Tensor<T> Live, Tensor<T> Saved)[] _state;
    private readonly CompiledStepRandom<T>.CaptureScope _taken;

    internal RefusedGroupUndo(Func<IReadOnlyList<Tensor<T>>> state, Tensor<T>[] trained)
    {
        _state = FusedTrainingSession<T>.Capture(
            FusedTrainingSession<T>.LiveStepState(Array.Empty<Interfaces.ITrainableLayer<T>>(), state, trained));
        _taken = CompiledStepRandom<T>.CaptureDraws();
        _taken.Dispose();
    }

    /// <summary>Keeps what one micro-batch draws until the scope is disposed.</summary>
    internal IDisposable MicroBatch() => new MicroBatchScope(_taken);

    /// <summary>Puts the running buffers back, and returns the draws of all micro-batches for the eager step to replay.</summary>
    internal CompiledStepRandom<T>.CaptureScope Undo()
    {
        if (_state.Length > 0) FusedTrainingSession<T>.RestoreTrainedTensors(_state);
        return _taken;
    }

    private sealed class MicroBatchScope(CompiledStepRandom<T>.CaptureScope taken) : IDisposable
    {
        private readonly CompiledStepRandom<T>.CaptureScope _draws = CompiledStepRandom<T>.CaptureDraws();

        public void Dispose()
        {
            _draws.Dispose();
            // Copied now: the next micro-batch refills the same tensors.
            using var noArena = Tensors.Helpers.TensorArena.Suspend();
            var copy = _draws.Detached();
            taken.Draws.AddRange(copy.Draws);
            taken.Counters.AddRange(copy.Counters);
        }
    }
}
