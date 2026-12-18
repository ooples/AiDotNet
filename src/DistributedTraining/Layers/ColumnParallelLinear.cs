using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.LinearAlgebra;
using AiDotNet.NeuralNetworks.Layers;

namespace AiDotNet.DistributedTraining.Layers;

/// <summary>
/// Megatron-LM column-parallel linear layer (Shoeybi et al. 2019, "Megatron-LM", §3). With the
/// framework convention <c>Y = X · Wᵀ</c> and <c>W = [outputSize, inputSize]</c>, the OUTPUT dimension
/// is partitioned across the tensor-parallel ranks: rank <c>r</c> owns the contiguous output slice
/// <c>W_r = W[start_r : start_r+localOut, :]</c> and computes its own output columns
/// <c>Y_r = X · W_rᵀ</c>. There is NO forward communication (the split output feeds a following
/// <see cref="RowParallelLinear{T}"/>); the input is wrapped in the <c>f</c> conjugate operator
/// (<see cref="CopyToTensorParallelRegion{T}"/>) whose tape backward all-reduces the input gradient
/// <c>dX = Σ_r dX_r</c>. Weight/bias-shard gradients are produced automatically by the tape from the
/// Engine matmul (no manual backward — the framework is tape-autodiff only).
/// </summary>
[LayerCategory(LayerCategory.Dense)]
[LayerTask(LayerTask.Projection)]
[LayerProperty(IsTrainable = true, ChangesShape = true, TestConstructorArgs = "new AiDotNet.DistributedTraining.InMemoryCommunicationBackend<double>(0, 1), 4, 8", TestInputShape = "1, 4")]
// Rank 2 [Batch, Features] and nothing else, read off ForwardTraced's own arithmetic: the matmul is
// against a rank-2 weightT ([inputSize, localOut]) and the bias is broadcast from a rank-2
// [1, _localOutputSize]. Those two shapes only line up with a rank-2 activation, so no other rank is
// declared -- this layer carries no ExpectedInputRank to force a wider claim.
//
// OutputAxesFor below is HAND-WRITTEN: the output width is a SHARD of the full width, and which of the
// two it is depends on _gatherOutput, which no probe can see.
[TensorLayout(TensorAxis.Batch, TensorAxis.Features, Direction = TensorLayoutDirection.Input)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Features, Direction = TensorLayoutDirection.Output)]
[AutoParameters]
public sealed partial class ColumnParallelLinear<T> : LayerBase<T>, IShapeContract
{
    private readonly ICommunicationBackend<T> _backend;
    private readonly CopyToTensorParallelRegion<T> _f;
    private readonly GatherFromTensorParallelRegion<T> _gather;
    private readonly int _inputSize;
    private readonly int _fullOutputSize;
    private readonly int _localOutputSize;
    private readonly bool _gatherOutput;

    private Tensor<T> _weightShard;   // [localOutputSize, inputSize]
    private Tensor<T> _biasShard;     // [localOutputSize]

    /// <inheritdoc />
    public override bool SupportsTraining => true;
    public int LocalOutputSize => _localOutputSize;

    /// <summary>Construction state: the 'outputSize' the layer was built with.</summary>
    private readonly int _outputSize;

    public ColumnParallelLinear(
        ICommunicationBackend<T> backend,
        int inputSize,
        int outputSize,
        bool gatherOutput = false,
        IActivationFunction<T>? activationFunction = null)
        : base([TensorParallelGuards.ValidatedInputSize(backend, inputSize, outputSize)],
               [gatherOutput ? outputSize : ShardCount(outputSize, backend.WorldSize, backend.Rank)],
               activationFunction ?? new AiDotNet.ActivationFunctions.IdentityActivation<T>())
    {
        _outputSize = outputSize;
        _backend = backend;
        _f = new CopyToTensorParallelRegion<T>(backend);
        _gather = new GatherFromTensorParallelRegion<T>(backend, outputSize);
        _inputSize = inputSize;
        _fullOutputSize = outputSize;
        _localOutputSize = ShardCount(outputSize, backend.WorldSize, backend.Rank);
        _gatherOutput = gatherOutput;

        _weightShard = new Tensor<T>([_localOutputSize, inputSize]);
        _biasShard = new Tensor<T>([_localOutputSize]);
        InitializeShard();
        RegisterTrainableParameter(_weightShard, PersistentTensorRole.Weights);
        RegisterTrainableParameter(_biasShard, PersistentTensorRole.Biases);
    }

    private static int ShardCount(int total, int worldSize, int rank)
        => total / worldSize + (rank < total % worldSize ? 1 : 0);

    private int ShardStart()
        => _backend.Rank * (_fullOutputSize / _backend.WorldSize)
           + System.Math.Min(_backend.Rank, _fullOutputSize % _backend.WorldSize);

    private void InitializeShard()
    {
        // Glorot on the FULL fan-in/fan-out so the sharded init matches the unsharded model's scale.
        double scale = System.Math.Sqrt(2.0 / (_inputSize + _fullOutputSize));
        var rng = AiDotNet.Tensors.Helpers.RandomHelper.CreateSecureRandom();
        // Drawn row by row, in the same order as before, and converted in one pass.
        var draws = new double[_localOutputSize * _inputSize];
        for (int k = 0; k < draws.Length; k++)
            draws[k] = (rng.NextDouble() * 2 - 1) * scale;
        ConversionsHelper.FromDoubles<T>(draws, _weightShard.AsWritableSpan());
        _biasShard.AsWritableSpan().Fill(NumOps.Zero);
        Engine.InvalidatePersistentTensor(_weightShard);
        Engine.InvalidatePersistentTensor(_biasShard);
    }

    /// <inheritdoc />
    /// <remarks>
    /// <para>
    /// THIS IS THE ONE CONTRACT IN THE LIBRARY THAT DIFFERS PER RANK — per tensor-parallel rank, not per
    /// tensor rank. Megatron's column parallelism partitions the OUTPUT dimension, so the width this
    /// layer actually produces is <c>_localOutputSize</c> (<c>ShardCount(outputSize, WorldSize, Rank)</c>),
    /// NOT the <c>outputSize</c> the caller passed. When <c>outputSize</c> does not divide evenly across
    /// the world, the low ranks each take one extra column, and two ranks of the same model legitimately
    /// report different output widths. Declaring the full width here would be wrong on every rank.
    /// </para>
    /// <para>
    /// The exception is <c>_gatherOutput</c>: the final line of <see cref="ForwardTraced"/> is
    /// <c>_gatherOutput ? _gather.Apply(local) : local</c>, and that all-gather re-assembles the shards
    /// back to the full width. Both branches are read from readonly fields set in the constructor, which
    /// is what makes <c>Fixed</c> legitimate here rather than a hardcoded observation.
    /// </para>
    /// </remarks>
    public IReadOnlyList<OutputAxisContract>? OutputAxesFor(int inputRank)
    {
        if (inputRank != 2) return null;

        // Mirrors the base ctor's own output-shape expression:
        //   [gatherOutput ? outputSize : ShardCount(outputSize, backend.WorldSize, backend.Rank)]
        int outWidth = _gatherOutput ? _fullOutputSize : _localOutputSize;
        if (outWidth <= 0) return null;

        return new[]
        {
            new OutputAxisContract(TensorAxis.Batch, AxisRelation.Same(TensorAxis.Batch)),
            new OutputAxisContract(TensorAxis.Features, AxisRelation.Fixed(outWidth)),
        };
    }

    /// <inheritdoc />
    protected override Tensor<T> ForwardTraced(Tensor<T> input)
    {
        // f: identity forward, all-reduce backward (sums this region's input-gradient contributions).
        var x = _f.Apply(input);
        var weightT = Engine.TensorTranspose(_weightShard);                  // [inputSize, localOut]
        var linear = Engine.TensorMatMul(x, weightT);                        // [batch, localOut]
        var biased = Engine.TensorAdd(linear, Engine.Reshape(_biasShard, new[] { 1, _localOutputSize }));
        var local = ApplyActivation(biased);
        // Tape-aware gather: forward AllGathers the output columns, backward returns this rank's column
        // slice so gradients still flow to _weightShard/_biasShard (a value-copy gather would sever them).
        return _gatherOutput ? _gather.Apply(local) : local;
    }

    /// <summary>Sets this rank's shard from the FULL weight/bias by slicing its output rows — used to
    /// build a parallel layer from an unsharded reference in equivalence tests.</summary>
    public void SetFromFullWeights(Tensor<T> fullWeight, Tensor<T> fullBias)
    {
        // This rank's output rows are one contiguous block of the row-major [fullOut, in] weight.
        TensorParallelGuards.RequireShape(fullWeight, nameof(fullWeight), _fullOutputSize, _inputSize);
        TensorParallelGuards.RequireShape(fullBias, nameof(fullBias), _fullOutputSize);
        int start = ShardStart();
        try
        {
            TensorParallelGuards.LogicalValues(fullWeight).Slice(start * _inputSize, _localOutputSize * _inputSize)
                .CopyTo(_weightShard.AsWritableSpan());
            TensorParallelGuards.LogicalValues(fullBias).Slice(start, _localOutputSize).CopyTo(_biasShard.AsWritableSpan());
        }
        finally
        {
            // Span writes do not bump Version; signal the change once per tensor, even after a partial copy.
            _weightShard.IncrementVersion();
            _biasShard.IncrementVersion();
            Engine.InvalidatePersistentTensor(_weightShard);
            Engine.InvalidatePersistentTensor(_biasShard);
        }
    }

    // Tape-native layer: the collected trainable shards (GetTrainableParameters) are updated by the
    // optimizer's Step(TapeStepContext); the manual per-layer update is the framework's legacy path
    // and is unused here (mirrors FullyConnectedLayer, whose gradient field is likewise never set).
    /// <inheritdoc />
    public override void UpdateParameters(T learningRate)
        => throw new System.InvalidOperationException(
            "ColumnParallelLinear is tape-native: parameters are updated by the optimizer's tape Step " +
            "on the registered trainable shards, not by the legacy per-layer UpdateParameters.");

    /// <inheritdoc />
    public override void ResetState() { }
}
