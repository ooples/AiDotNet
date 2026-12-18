using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.LinearAlgebra;

namespace AiDotNet.DistributedTraining.Layers;

/// <summary>
/// Constructor-initializer validation guards for the tensor-parallel layers. Called from the base()
/// initializer so a null backend or non-positive dimension is rejected BEFORE the base layer constructor
/// dereferences the backend (world size / rank) or allocates shard tensors.
/// </summary>
internal static class TensorParallelGuards
{
    /// <summary>Validates the backend and dimensions and returns <paramref name="inputSize"/> so it can be
    /// used inline in a base() initializer expression.</summary>
    public static int ValidatedInputSize<T>(ICommunicationBackend<T> backend, int inputSize, int outputSize)
    {
        if (backend is null)
            throw new System.ArgumentNullException(nameof(backend));
        if (inputSize <= 0)
            throw new System.ArgumentOutOfRangeException(nameof(inputSize), inputSize, "Input size must be positive.");
        if (outputSize <= 0)
            throw new System.ArgumentOutOfRangeException(nameof(outputSize), outputSize, "Output size must be positive.");
        return inputSize;
    }

    /// <summary>Throws unless <paramref name="tensor"/> has exactly the shape <paramref name="dimensions"/>.</summary>
    public static void RequireShape<T>(Tensor<T> tensor, string parameterName, params int[] dimensions)
    {
        if (tensor is null)
            throw new System.ArgumentNullException(parameterName);
        var shape = tensor.Shape.ToArray();
        bool matches = shape.Length == dimensions.Length;
        for (int d = 0; matches && d < shape.Length; d++)
            matches = shape[d] == dimensions[d];
        if (!matches)
            throw new System.ArgumentException(
                $"Expected shape [{string.Join(", ", dimensions)}] but got [{string.Join(", ", shape)}].", parameterName);
    }

    /// <summary>
    /// The full logical contents of <paramref name="tensor"/> without a copy when its storage is contiguous;
    /// a non-contiguous view is materialized in logical order.
    /// </summary>
    public static System.ReadOnlySpan<T> LogicalValues<T>(Tensor<T> tensor)
        => tensor.TryGetContiguousSpan(out var span) ? span : tensor.ToArray();
}

/// <summary>
/// The output of an identity-forward <see cref="AutogradFunction{T}"/>.
/// </summary>
/// <remarks>
/// <see cref="AutogradFunction{T}.Apply"/> records the function as one tape step keyed by the tensor Forward
/// returned, and the gradient map is keyed by tensor identity. Returning the input itself makes the step's output and
/// input the same key: the backward then adds the input's gradient to itself (exactly 2x), and the step replaces
/// the input's own producer, so everything upstream of it stops receiving a gradient. A view is a distinct tensor
/// over the same storage, so the forward stays a no-op in values and memory while the step gets its own output.
/// </remarks>
internal static class AutogradIdentity
{
    /// <summary>A distinct tensor over <paramref name="input"/>'s storage (a copy only when it is not contiguous).</summary>
    public static Tensor<T> View<T>(Tensor<T> input) => input.Reshape(input._shape);
}

/// <summary>
/// Megatron-LM's <c>f</c> conjugate operator at the INPUT of a tensor-parallel region
/// (Shoeybi et al. 2019, §3): identity in the forward pass, all-reduce in the backward pass.
/// </summary>
/// <remarks>
/// A column-parallel linear replicates its input across the tensor-parallel ranks and each rank
/// produces a distinct slice of the output, so the true gradient of the (shared) input is the SUM
/// of every rank's local input-gradient. Placing this op at the region input makes the forward a
/// no-op while its tape backward all-reduces the incoming gradient, giving <c>dX = Σ_r dX_r</c>
/// without the layer needing a manual backward (the framework is tape-autodiff only).
/// </remarks>
internal sealed class CopyToTensorParallelRegion<T> : AutogradFunction<T>
{
    private readonly ICommunicationBackend<T> _backend;
    public CopyToTensorParallelRegion(ICommunicationBackend<T> backend) { _backend = backend; }

    public override Tensor<T> Forward(AutogradContext ctx, params Tensor<T>[] inputs) => AutogradIdentity.View(inputs[0]);

    public override Tensor<T>?[] Backward(AutogradContext ctx, Tensor<T> gradOutput)
    {
        if (_backend.WorldSize <= 1) return [gradOutput];
        var v = gradOutput.ToVector();
        _backend.AllReduce(v, ReductionOperation.Sum);
        return [Tensor<T>.FromVector(v).Reshape(gradOutput._shape)];
    }
}

/// <summary>
/// Megatron-LM's <c>ḡ</c> conjugate operator at the OUTPUT of a tensor-parallel region
/// (Shoeybi et al. 2019, §3): all-reduce in the forward pass, identity in the backward pass.
/// </summary>
/// <remarks>
/// A row-parallel linear consumes a partitioned input and each rank produces a PARTIAL sum of the
/// full output, so the forward must all-reduce the partials into the true output <c>Y = Σ_r Y_r</c>.
/// Because every rank then receives the identical downstream gradient of that summed output, the
/// backward is the identity (the per-rank input gradients differ and are computed locally by the
/// row-parallel matmul's own tape ops).
/// </remarks>
internal sealed class ReduceFromTensorParallelRegion<T> : AutogradFunction<T>
{
    private readonly ICommunicationBackend<T> _backend;
    public ReduceFromTensorParallelRegion(ICommunicationBackend<T> backend) { _backend = backend; }

    public override Tensor<T> Forward(AutogradContext ctx, params Tensor<T>[] inputs)
    {
        if (_backend.WorldSize <= 1) return AutogradIdentity.View(inputs[0]);
        var v = inputs[0].ToVector();
        _backend.AllReduce(v, ReductionOperation.Sum);
        return Tensor<T>.FromVector(v).Reshape(inputs[0]._shape);
    }

    public override Tensor<T>?[] Backward(AutogradContext ctx, Tensor<T> gradOutput) => [gradOutput];
}

/// <summary>
/// Tape-aware all-gather of a column-parallel region's output (Shoeybi et al. 2019, §3): the forward
/// AllGathers each rank's <c>[batch, localOut_r]</c> slice and re-lays it into the full
/// <c>[batch, fullOutputSize]</c> by output-column block; the backward returns THIS rank's output-column
/// slice of the incoming gradient. Implemented as an <see cref="AutogradFunction{T}"/> so the gather keeps
/// the gradient path to the local output (and hence to this rank's weight/bias shards) intact — a plain
/// value-copy gather would sever training and only forward-pass tests would notice.
/// </summary>
internal sealed class GatherFromTensorParallelRegion<T> : AutogradFunction<T>
{
    private readonly ICommunicationBackend<T> _backend;
    private readonly int _fullOutputSize;

    public GatherFromTensorParallelRegion(ICommunicationBackend<T> backend, int fullOutputSize)
    {
        _backend = backend;
        _fullOutputSize = fullOutputSize;
    }

    private int ShardCount(int rank)
        => _fullOutputSize / _backend.WorldSize + (rank < _fullOutputSize % _backend.WorldSize ? 1 : 0);

    private int ColumnStart(int rank)
    {
        int start = 0;
        for (int r = 0; r < rank; r++) start += ShardCount(r);
        return start;
    }

    public override Tensor<T> Forward(AutogradContext ctx, params Tensor<T>[] inputs)
    {
        var local = inputs[0];                      // [batch, localOut]
        if (_backend.WorldSize <= 1) return AutogradIdentity.View(local);
        // The output-column gather relies on an EQUAL per-rank AllGather count (every rank contributes
        // batch * localOut elements). ICommunicationBackend.AllGather / the NCCL/Gloo backends only support
        // a single sendCount per rank, so an uneven split (_fullOutputSize not divisible by the world size)
        // would misassemble the gathered output. Reject it up front rather than corrupting silently.
        if (_fullOutputSize % _backend.WorldSize != 0)
            throw new System.InvalidOperationException(
                $"GatherFromTensorParallelRegion requires the output size ({_fullOutputSize}) to be evenly " +
                $"divisible by the tensor-parallel world size ({_backend.WorldSize}); uneven shards need a " +
                "variable-count gather the backends do not provide. Use an output size divisible by the " +
                "world size, or gatherOutput=false feeding a following RowParallelLinear.");
        int batch = local._shape[0];
        var gathered = _backend.AllGather(local.ToVector()).AsSpan();
        var full = new Tensor<T>(new[] { batch, _fullOutputSize });
        var fullSpan = full.AsWritableSpan();
        int offset = 0, colBase = 0;
        for (int r = 0; r < _backend.WorldSize; r++)
        {
            int outR = ShardCount(r);
            for (int b = 0; b < batch; b++)
                gathered.Slice(offset + b * outR, outR).CopyTo(fullSpan.Slice(b * _fullOutputSize + colBase, outR));
            offset += batch * outR;
            colBase += outR;
        }
        return full;
    }

    public override Tensor<T>?[] Backward(AutogradContext ctx, Tensor<T> gradOutput)
    {
        // Adjoint of the column-gather: hand each rank back only its own output-column block.
        if (_backend.WorldSize <= 1) return [gradOutput];
        int batch = gradOutput._shape[0];
        int localOut = ShardCount(_backend.Rank);
        int colStart = ColumnStart(_backend.Rank);
        int fullOut = gradOutput._shape[1];
        var source = gradOutput.IsContiguous ? gradOutput.AsSpan() : gradOutput.Contiguous().AsSpan();
        var slice = new Tensor<T>(new[] { batch, localOut });
        var sliceSpan = slice.AsWritableSpan();
        for (int b = 0; b < batch; b++)
            source.Slice(b * fullOut + colStart, localOut).CopyTo(sliceSpan.Slice(b * localOut, localOut));
        return [slice];
    }
}

/// <summary>
/// Identity forward, all-reduce-AVERAGE backward: synchronizes the gradient of a REPLICATED parameter
/// across the data-parallel ranks. A parameter that is stored identically on every rank (e.g. the bias of
/// an FSDP/Stage-3 sharded linear, where only the weight is reduce-scattered) would otherwise receive a
/// different local-batch gradient on each rank and drift apart. Wrapping it in this op makes every rank
/// apply the mean gradient, keeping the replica consistent — the bias analogue of the weight's
/// reduce-scatter average.
/// </summary>
internal sealed class AverageGradientAcrossRanks<T> : AutogradFunction<T>
{
    private readonly ICommunicationBackend<T> _backend;
    public AverageGradientAcrossRanks(ICommunicationBackend<T> backend) { _backend = backend; }

    public override Tensor<T> Forward(AutogradContext ctx, params Tensor<T>[] inputs) => AutogradIdentity.View(inputs[0]);

    public override Tensor<T>?[] Backward(AutogradContext ctx, Tensor<T> gradOutput)
    {
        if (_backend.WorldSize <= 1) return [gradOutput];
        var v = gradOutput.ToVector();
        _backend.AllReduce(v, ReductionOperation.Average);
        return [Tensor<T>.FromVector(v).Reshape(gradOutput._shape)];
    }
}
