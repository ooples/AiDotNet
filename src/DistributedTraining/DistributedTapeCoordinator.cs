using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Runtime.InteropServices;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.LinearAlgebra;
using AiDotNet.MixedPrecision;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.DirectGpu;
#if !AIDN_LEGACY_TFM
using TensorPrimitives = System.Numerics.Tensors.TensorPrimitives;
#endif

namespace AiDotNet.DistributedTraining;

/// <summary>
/// Coordinates multi-rank tape-based training across <see cref="DistributedStrategy.DDP"/>,
/// <see cref="DistributedStrategy.ZeRO1"/>, <see cref="DistributedStrategy.ZeRO2"/>, and
/// <see cref="DistributedStrategy.FSDP"/> strategies, including initial parameter broadcast, token-weighted
/// step metadata reduction, overlapped bucketed gradient reduction, mixed-precision unscaling with synchronized
/// overflow detection, global-norm gradient clipping, sharded optimizer updates with <c>AllGather</c>, and
/// cross-world-size optimizer checkpoint consolidation.
/// </summary>
/// <remarks>
/// <para>
/// <see cref="SynchronizeUnscaleClipAndStep"/> enforces the canonical distributed mixed-precision training sequence:
/// (1) flush and await in-flight gradient buckets (<c>AllReduce</c> for DDP/ZeRO-1, <c>ReduceScatter</c> for ZeRO-2/FSDP),
/// (2) unscale reduced gradients by <c>1 / LossScaler.Scale</c> and agree across all ranks on <c>NaN</c>/<c>Inf</c> overflow
/// before restoring FP32 master weights,
/// (3) apply parameter regularization and exact global L2 norm clipping prior to the optimizer step (with a clip,
/// ZeRO-2/FSDP first gather the reduced shards so the norm is the one-process norm),
/// (4) execute either the full-parameter step (DDP) or the owned contiguous shard step followed by <c>AllGather</c>
/// (ZeRO-1/ZeRO-2/FSDP), and
/// (5) synchronize working weights from updated FP32 master weights and advance the dynamic loss scaler.
/// </para>
/// <para><b>For Beginners:</b> Think of <see cref="DistributedTapeCoordinator{T}"/> as the conductor that keeps multiple
/// GPUs or processes in lockstep on every training batch—making sure every rank starts from identical weights, weights
/// its gradients fairly when the final batch has an uneven number of tokens, clips gradients using the true global norm
/// across all ranks, and saves checkpoints that can be resumed on any number of GPUs.</para>
/// </remarks>
/// <example>
/// <code>
/// using var coordinator = new DistributedTapeCoordinator&lt;float&gt;(backend, DistributedStrategy.ZeRO2);
/// coordinator.EnsureInitialParametersSynchronized(trainableParameters);
/// var (rankWeight, globalLoss, globalTokens) = coordinator.SynchronizeStepMetadata(localTokens, localLoss);
/// coordinator.BeginBackwardStep(trainableParameters, rankWeight);
/// // During or after backward:
/// coordinator.SynchronizeUnscaleClipAndStep(
///     trainableParameters, gradients, optimizer,
///     mixedPrecisionContext: null, restoreFp32Masters: null, syncFp32MastersFromWorking: null,
///     regularizeGradients: null, maxGradNorm: 1.0, executeFullParameterStep: ctx =&gt; optimizer.Step(ctx));
/// </code>
/// </example>
/// <typeparam name="T">The numeric element type.</typeparam>
internal sealed class DistributedTapeCoordinator<T> : IDisposable
{
    private static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();

    private readonly Vector<T> _metadataBuffer = new Vector<T>(2);
    private readonly Vector<T> _singleElementBuffer = new Vector<T>(1);
    private readonly Dictionary<Tensor<T>, Tensor<T>> _persistentGradSlots =
        new Dictionary<Tensor<T>, Tensor<T>>(TensorReferenceComparer<Tensor<T>>.Instance);
    private readonly object _slotSync = new object();
    private float[]? _slotDownloadScratch;

    private GradientBucketReducer<T>? _reducer;
    private Tensor<T>?[]? _cachedInputParameters;
    private Tensor<T>[]? _cachedUniqueParameters;
    private int[]? _cachedUniqueParameterLengths;
    private int _cachedTotalElements;
    private Tensor<T>[]? _syncedParamSnapshot;
    private OwnedSegment[]? _ownedSegments;
    private Tensor<T>[]? _ownedSegmentValues;
    private (Tensor<T>[] Parameters, OwnedSegment[] Segments, ShardedParameterNorms<T> Norms)? _shardNorms;
    private Dictionary<Tensor<T>, Tensor<T>>? _segmentGradients;
    private WholeParameterShard<T>? _wholeShard;
    private Tensor<T>[]? _lastShardedParamsRef;
    private int[]? _lastShardedParamVersions;
    private int[]? _lastShardedParamGpuVersions;
    private int _lastShardedStart = -1;
    private int _lastShardedLength = -1;
    private Vector<T>? _gatherSendBuffer;
    private Vector<T>? _gradientGatherSendBuffer;
    private Dictionary<Tensor<float>, (IGpuBuffer Buffer, Tensor<float> BoundTensor)>? _persistentGradBuffers;
    private IDirectGpuBackend? _gpuBufferBackend;

    /// <summary>
    /// The part of one parameter that lies in this rank's shard. The optimizer steps each part as a tensor of its own,
    /// so its state (and its step count) belongs to the parameter: a parameter that got no gradient this step is left
    /// out of the step, as the one-process step leaves it out.
    /// </summary>
    private sealed class OwnedSegment
    {
        public OwnedSegment(int parameterIndex, int parameterOffset, int shardOffset, int length)
        {
            ParameterIndex = parameterIndex;
            ParameterOffset = parameterOffset;
            ShardOffset = shardOffset;
            Length = length;
            Value = new Tensor<T>(new[] { length });
            Gradient = new Tensor<T>(new[] { length });
        }

        public int ParameterIndex { get; }
        public int ParameterOffset { get; }
        public int ShardOffset { get; }
        public int Length { get; }
        public Tensor<T> Value { get; }
        public Tensor<T> Gradient { get; }
    }

    private long _stepStartTimestamp;
    private double _stepCommMilliseconds;
    private double _stepExposedCommMilliseconds;
    private bool _stepMetadataRecorded;
    private bool _backwardStepBegun;
    private bool _disposed;

    /// <summary>
    /// Initializes a new instance of the <see cref="DistributedTapeCoordinator{T}"/> class.
    /// </summary>
    /// <param name="backend">The distributed communication backend.</param>
    /// <param name="strategy">The distributed execution and sharding strategy.</param>
    /// <param name="configuration">Optional sharding configuration controlling communication overlap and bucket size.</param>
    /// <exception cref="ArgumentNullException">Thrown when <paramref name="backend"/> is null.</exception>
    /// <exception cref="NotSupportedException">Thrown when <paramref name="strategy"/> requires pipeline or tensor model-parallel execution not handled by data/ZeRO/FSDP tape coordination.</exception>
    public DistributedTapeCoordinator(
        ICommunicationBackend<T> backend,
        DistributedStrategy strategy,
        IShardingConfiguration<T>? configuration = null)
    {
        Backend = backend ?? throw new ArgumentNullException(nameof(backend));
        ValidateStrategy(strategy);
        Strategy = strategy;

        OverlapCommunication = configuration?.OverlapCommunication ?? true;
        GradientBucketSizeBytes = configuration is not null && configuration.GradientBucketSizeBytes > 0
            ? configuration.GradientBucketSizeBytes
            : 25 * 1024 * 1024;

        if (!Backend.IsInitialized)
        {
            Backend.Initialize();
        }
    }

    /// <summary>
    /// Gets the underlying communication backend.
    /// </summary>
    public ICommunicationBackend<T> Backend { get; }

    /// <summary>The shared memory the processes exchange through, or null when they use another backend.</summary>
    internal SharedMemoryCommunicationBackend<T>? SharedMemory => Backend is FailureSharingBackend<T> sharing
        ? sharing.SharedMemory
        : Backend as SharedMemoryCommunicationBackend<T>;

    /// <summary>
    /// Gets the active distributed training strategy.
    /// </summary>
    public DistributedStrategy Strategy { get; }

    /// <summary>
    /// Whether a compiled DDP step runs its optimizer update inside the compiled plan (the fused optimizer, a CUDA graph
    /// on the GPU), with the gradient all-reduce between the plan's backward and its update, instead of the reference
    /// path where the optimizer instance steps on the reduced gradients. Off by default; set from
    /// <see cref="Models.Options.StreamingTrainingOptions{T, TInput, TOutput}.DataParallelUpdateInCompiledPlan"/>.
    /// Every rank must use the same setting.
    /// </summary>
    internal bool CompiledOptimizerUpdate { get; set; }

    /// <summary>
    /// Gets this process's zero-based rank within the communication group.
    /// </summary>
    public int Rank => Backend.Rank;

    /// <summary>
    /// Gets the total number of participating ranks in the communication group.
    /// </summary>
    public int WorldSize => Backend.WorldSize;

    /// <summary>
    /// Gets whether asynchronous bucketed communication overlaps with backward propagation.
    /// </summary>
    public bool OverlapCommunication { get; }

    /// <summary>
    /// Gets the target capacity in bytes of each gradient communication bucket.
    /// </summary>
    public int GradientBucketSizeBytes { get; }

    /// <summary>
    /// Gets the exact token-weighted global loss computed during the most recent <see cref="SynchronizeStepMetadata"/> call.
    /// </summary>
    public double LastGlobalLoss { get; private set; }

    /// <summary>
    /// Gets the global valid token/element count summed across all ranks during the most recent <see cref="SynchronizeStepMetadata"/> call.
    /// </summary>
    public long LastGlobalTokenCount { get; private set; }

    /// <summary>
    /// Gets the raw wall-clock duration in milliseconds of the most recently completed distributed step.
    /// </summary>
    public double LastStepTotalMilliseconds { get; private set; }

    /// <summary>
    /// Gets the raw cumulative milliseconds spent in collective communication (including background overlapped collectives)
    /// during the most recently completed distributed step.
    /// </summary>
    public double LastStepCommunicationMilliseconds { get; private set; }

    /// <summary>
    /// Gets the raw non-overlapped wall-clock milliseconds spent blocked on collective communication on the main training
    /// thread during the most recently completed distributed step.
    /// </summary>
    public double LastStepExposedCommunicationMilliseconds { get; private set; }

    /// <summary>
    /// Gets the unclamped ratio <c>LastStepCommunicationMilliseconds / LastStepTotalMilliseconds</c> for the most recent step
    /// (<c>0.0</c> when <see cref="LastStepTotalMilliseconds"/> is zero).
    /// </summary>
    public double LastStepCommunicationShare { get; private set; }

    internal bool IsShardedStrategy =>
        Strategy == DistributedStrategy.ZeRO1 ||
        Strategy == DistributedStrategy.ZeRO2 ||
        Strategy == DistributedStrategy.ZeRO3 ||
        Strategy == DistributedStrategy.FSDP;

    private bool UseReduceScatter =>
        Strategy == DistributedStrategy.ZeRO2 ||
        Strategy == DistributedStrategy.ZeRO3 ||
        Strategy == DistributedStrategy.FSDP;

    private static void ValidateStrategy(DistributedStrategy strategy)
    {
        switch (strategy)
        {
            case DistributedStrategy.None:
            case DistributedStrategy.DDP:
            case DistributedStrategy.ZeRO1:
            case DistributedStrategy.ZeRO2:
            case DistributedStrategy.ZeRO3:
            case DistributedStrategy.FSDP:
            case DistributedStrategy.Hybrid:
                return;
            case DistributedStrategy.PipelineParallel:
            case DistributedStrategy.TensorParallel:
                throw new NotSupportedException(
                    $"DistributedStrategy.{strategy} requires stage/tensor graph partitioning and is not supported by DistributedTapeCoordinator. " +
                    "Supported strategies are DDP, ZeRO1, ZeRO2, ZeRO3, FSDP, and Hybrid.");
            default:
                throw new NotSupportedException($"Unsupported DistributedStrategy value '{strategy}'.");
        }
    }

    /// <summary>
    /// Gets a value indicating whether initial parameters have already been synchronized at least once since creation or reset.
    /// </summary>
    public bool HasSynchronizedInitialParameters => _syncedParamSnapshot is not null;

    /// <summary>
    /// Clears the cached initial-parameter broadcast marker so the next call to
    /// <see cref="EnsureInitialParametersSynchronized"/> re-broadcasts Rank 0's parameters.
    /// </summary>
    public void ResetParameterSync()
    {
        ThrowIfDisposed();
        _syncedParamSnapshot = null;
        _lastShardedParamsRef = null;
    }

    /// <summary>
    /// Coordinates lazy-layer warmup shapes across ranks so idle ranks (receiving an empty batch on the first step)
    /// can materialize lazy parameter shapes identically to active ranks before <see cref="EnsureInitialParametersSynchronized"/>.
    /// </summary>
    [AiDotNet.Attributes.ScalarKernel("Exchanges tensor rank shape metadata (1-8 dimensions) across ranks for lazy warmup")]
    internal bool CoordinateLazyWarmupShapes(
        bool localNeedsWarmup,
        int[]? localInputShape,
        int[]? localTargetShape,
        out int[]? donorInputShape,
        out int[]? donorTargetShape)
    {
        ThrowIfDisposed();
        donorInputShape = null;
        donorTargetShape = null;

        bool hasNonEmptyLocal = localInputShape is { Length: > 0 } && localTargetShape is { Length: > 0 };
        if (WorldSize <= 1)
        {
            if (localNeedsWarmup && hasNonEmptyLocal)
            {
                donorInputShape = localInputShape;
                donorTargetShape = localTargetShape;
                return true;
            }

            return false;
        }

        EnsureBackendInitialized();
        var localFlags = new Vector<T>(2);
        {
            Span<T> flagSpan = localFlags.AsWritableSpan();
            flagSpan[0] = NumOps.FromDouble(localNeedsWarmup ? 1.0 : 0.0);
            flagSpan[1] = NumOps.FromDouble(hasNonEmptyLocal ? 1.0 : 0.0);
        }

        var gatheredFlags = Backend.AllGather(localFlags);
        ReadOnlySpan<T> flagRead = gatheredFlags.AsSpan();
        bool anyNeedsWarmup = false;
        int donorRank = -1;
        for (int r = 0; r < WorldSize; r++)
        {
            if (NumOps.ToDouble(flagRead[r * 2]) > 0.5)
            {
                anyNeedsWarmup = true;
            }

            if (donorRank < 0 && NumOps.ToDouble(flagRead[(r * 2) + 1]) > 0.5)
            {
                donorRank = r;
            }
        }

        if (!anyNeedsWarmup || donorRank < 0)
        {
            return false;
        }

        var rankDims = new Vector<T>(10);
        if (Rank == donorRank && localInputShape is not null && localTargetShape is not null)
        {
            Span<T> dimSpan = rankDims.AsWritableSpan();
            WriteIntAsU7Chunks(dimSpan, 0, localInputShape.Length);
            WriteIntAsU7Chunks(dimSpan, 5, localTargetShape.Length);
        }

        rankDims = Backend.Broadcast(rankDims, donorRank);
        ReadOnlySpan<T> dimRead = rankDims.AsSpan();
        int inRank = ReadIntFromU7Chunks(dimRead, 0);
        int tgtRank = ReadIntFromU7Chunks(dimRead, 5);
        if (inRank <= 0 || tgtRank <= 0)
        {
            return false;
        }

        var shapeValues = new Vector<T>((inRank + tgtRank) * 5);
        if (Rank == donorRank && localInputShape is not null && localTargetShape is not null)
        {
            Span<T> valSpan = shapeValues.AsWritableSpan();
            for (int i = 0; i < inRank; i++)
            {
                WriteIntAsU7Chunks(valSpan, i * 5, localInputShape[i]);
            }

            for (int i = 0; i < tgtRank; i++)
            {
                WriteIntAsU7Chunks(valSpan, (inRank + i) * 5, localTargetShape[i]);
            }
        }

        shapeValues = Backend.Broadcast(shapeValues, donorRank);
        ReadOnlySpan<T> valRead = shapeValues.AsSpan();
        var resolvedIn = new int[inRank];
        var resolvedTgt = new int[tgtRank];
        for (int i = 0; i < inRank; i++)
        {
            resolvedIn[i] = ReadIntFromU7Chunks(valRead, i * 5);
        }

        for (int i = 0; i < tgtRank; i++)
        {
            resolvedTgt[i] = ReadIntFromU7Chunks(valRead, (inRank + i) * 5);
        }

        donorInputShape = resolvedIn;
        donorTargetShape = resolvedTgt;
        return true;
    }

    /// <summary>Whether <paramref name="local"/> holds on every rank (a min-reduce of one flag).</summary>
    [AiDotNet.Attributes.ScalarKernel("Exchanges one agreement flag across ranks")]
    internal bool AllRanks(bool local)
    {
        if (WorldSize <= 1) return local;
        EnsureBackendInitialized();
        var flag = new Vector<T>(1);
        flag.AsWritableSpan()[0] = local ? NumOps.One : NumOps.Zero;
        Backend.AllReduce(flag, ReductionOperation.Min);
        return NumOps.GreaterThan(flag.AsSpan()[0], NumOps.Zero);
    }

    /// <summary>
    /// The sum of <paramref name="local"/> over every rank; every rank must call it at the same point of a step. The
    /// value is exchanged as 7-bit chunks, so the sum is exact in any element type for any realistic rank count.
    /// </summary>
    [AiDotNet.Attributes.ScalarKernel("Exchanges one count across ranks as 7-bit chunks")]
    internal long SumAcrossRanks(long local)
    {
        if (local < 0) throw new ArgumentOutOfRangeException(nameof(local), local, "The count cannot be negative.");
        if (WorldSize <= 1) return local;
        EnsureBackendInitialized();
        const int Chunks = 9;   // 63 bits, 7 per chunk
        var sum = new Vector<T>(Chunks);
        Span<T> w = sum.AsWritableSpan();
        for (int c = 0; c < Chunks; c++) w[c] = NumOps.FromDouble((double)((local >> (7 * c)) & 0x7FL));
        Backend.AllReduce(sum, ReductionOperation.Sum);
        ReadOnlySpan<T> r = sum.AsSpan();
        long total = 0;
        for (int c = 0; c < Chunks; c++)
            total = checked(total + ((long)Math.Round(NumOps.ToDouble(r[c])) << (7 * c)));
        return total;
    }

    /// <summary>
    /// The counts a training objective divides by, summed (<paramref name="localSums"/>) and maxed
    /// (<paramref name="localMaxima"/>) over every rank, with this rank's first example among the
    /// <paramref name="localExamples"/> of every rank in rank order. Every rank must call it at the same point of a
    /// step; a rank with no rows passes empty counts and learns the others' lengths. Values are exchanged as 7-bit
    /// chunks in a slot per rank, so the result is exact in any element type.
    /// </summary>
    [AiDotNet.Attributes.ScalarKernel("Exchanges an objective's normalizing counts across ranks as 7-bit chunks")]
    internal ObjectiveNormalizers ReduceObjectiveNormalizers(long[] localSums, long[] localMaxima, long localExamples)
    {
        if (localSums is null) throw new ArgumentNullException(nameof(localSums));
        if (localMaxima is null) throw new ArgumentNullException(nameof(localMaxima));
        if (localExamples < 0) throw new ArgumentOutOfRangeException(nameof(localExamples), localExamples, "The count cannot be negative.");
        foreach (long value in localSums)
            if (value < 0) throw new ArgumentOutOfRangeException(nameof(localSums), value, "A count cannot be negative.");
        foreach (long value in localMaxima)
            if (value < 0) throw new ArgumentOutOfRangeException(nameof(localMaxima), value, "A count cannot be negative.");
        ThrowIfDisposed();
        if (WorldSize <= 1) return ObjectiveNormalizers.Local(localSums, localMaxima, localExamples);
        EnsureBackendInitialized();

        // The lengths first: a rank with no rows has nothing to count. Every rank sees the same lengths, so a mismatch
        // throws on every rank alike.
        var lengths = GatherAcrossRanks(new long[] { localSums.Length, localMaxima.Length });
        int sums = 0, maxima = 0;
        for (int r = 0; r < WorldSize; r++)
        {
            sums = Math.Max(sums, checked((int)lengths[r * 2]));
            maxima = Math.Max(maxima, checked((int)lengths[(r * 2) + 1]));
        }

        for (int r = 0; r < WorldSize; r++)
            if ((lengths[r * 2] != 0 && lengths[r * 2] != sums) || (lengths[(r * 2) + 1] != 0 && lengths[(r * 2) + 1] != maxima))
                throw new InvalidOperationException(
                    $"The ranks' objectives count different numbers of normalizers (rank {r}: {lengths[r * 2]} sums and {lengths[(r * 2) + 1]} maxima; others {sums} and {maxima}).");

        int width = checked(1 + sums + maxima);
        var local = new long[width];
        local[0] = localExamples;
        Array.Copy(localSums, 0, local, 1, localSums.Length);
        Array.Copy(localMaxima, 0, local, 1 + sums, localMaxima.Length);
        var all = GatherAcrossRanks(local);

        var totalSums = new long[sums];
        var totalMaxima = new long[maxima];
        long examples = 0, offset = 0;
        for (int r = 0; r < WorldSize; r++)
        {
            int row = r * width;
            if (r == Rank) offset = examples;
            examples = checked(examples + all[row]);
            for (int i = 0; i < sums; i++) totalSums[i] = checked(totalSums[i] + all[row + 1 + i]);
            for (int i = 0; i < maxima; i++) totalMaxima[i] = Math.Max(totalMaxima[i], all[row + 1 + sums + i]);
        }

        return new ObjectiveNormalizers(totalSums, totalMaxima, offset, examples, WorldSize);
    }

    // Every rank's local values, in rank order: each rank writes its values as 7-bit chunks into its own slot of one
    // Sum all-reduce, so every slot holds one rank's chunks exactly.
    private long[] GatherAcrossRanks(long[] local)
    {
        const int Chunks = 9;   // 63 bits, 7 per chunk
        int n = local.Length;
        var exchange = new Vector<T>(checked(WorldSize * n * Chunks));
        Span<T> w = exchange.AsWritableSpan();
        for (int i = 0; i < w.Length; i++) w[i] = NumOps.Zero;
        int start = Rank * n * Chunks;
        for (int i = 0; i < n; i++)
            for (int c = 0; c < Chunks; c++)
                w[start + (i * Chunks) + c] = NumOps.FromDouble((double)((local[i] >> (7 * c)) & 0x7FL));
        Backend.AllReduce(exchange, ReductionOperation.Sum);
        ReadOnlySpan<T> read = exchange.AsSpan();
        var all = new long[WorldSize * n];
        for (int j = 0; j < all.Length; j++)
        {
            long value = 0;
            for (int c = 0; c < Chunks; c++)
                value = checked(value + ((long)Math.Round(NumOps.ToDouble(read[(j * Chunks) + c])) << (7 * c)));
            all[j] = value;
        }

        return all;
    }

    /// <summary>
    /// Whether every rank holds the same <paramref name="values"/>. Each value is exchanged as 7-bit chunks, which any
    /// element type represents exactly (a float holds integers exactly only up to 2^24, so a gradient of 16,777,217
    /// elements compared as one float would disagree with itself).
    /// </summary>
    [AiDotNet.Attributes.ScalarKernel("Exchanges a few layout counts across ranks as 7-bit chunks")]
    internal bool RanksAgree(params long[] values)
    {
        if (values is null) throw new ArgumentNullException(nameof(values));
        if (WorldSize <= 1 || values.Length == 0) return true;
        EnsureBackendInitialized();
        const int Chunks = 10;   // 64 bits, 7 per chunk
        var min = new Vector<T>(values.Length * Chunks);
        Span<T> w = min.AsWritableSpan();
        for (int v = 0; v < values.Length; v++)
        {
            ulong u = unchecked((ulong)values[v]);
            for (int c = 0; c < Chunks; c++) w[v * Chunks + c] = NumOps.FromDouble((double)((u >> (7 * c)) & 0x7FUL));
        }
        var max = new Vector<T>(min.AsSpan().ToArray());
        Backend.AllReduce(min, ReductionOperation.Min);
        Backend.AllReduce(max, ReductionOperation.Max);
        ReadOnlySpan<T> lo = min.AsSpan(), hi = max.AsSpan();
        for (int i = 0; i < lo.Length; i++)
            if (!NumOps.Equals(lo[i], hi[i])) return false;
        return true;
    }

    /// <summary>
    /// A 64-bit FNV-1a fingerprint of the ordered layout of <paramref name="tensors"/>: the count, then each tensor's
    /// rank and dimensions in order. Two lists fingerprint alike when they have the same shapes in the same order.
    /// </summary>
    internal static long OrderedLayoutFingerprint(IReadOnlyList<Tensor<T>> tensors)
    {
        const ulong Prime = 1099511628211UL;
        ulong h = 14695981039346656037UL;
        void Mix(long value)
        {
            ulong u = unchecked((ulong)value);
            for (int b = 0; b < 8; b++)
            {
                h ^= (u >> (8 * b)) & 0xFFUL;
                h = unchecked(h * Prime);
            }
        }
        Mix(tensors.Count);
        foreach (var tensor in tensors)
        {
            int[] shape = tensor._shape;
            Mix(shape.Length);
            foreach (int d in shape) Mix(d);
        }
        return unchecked((long)h);
    }

    private static string DescribeShapes(IReadOnlyList<Tensor<T>> tensors)
    {
        var parts = new string[tensors.Count];
        for (int i = 0; i < parts.Length; i++) parts[i] = "[" + string.Join("x", tensors[i]._shape) + "]";
        return "[" + string.Join(", ", parts) + "]";
    }

    /// <summary>
    /// Broadcasts Rank 0's registered buffers (non-trainable persistent state such as batch-norm running statistics) to
    /// every other rank, as PyTorch DDP broadcasts module buffers from rank 0 when it wraps the model: without it each
    /// rank kept the buffers it initialized or loaded itself, and evaluation diverged across ranks.
    /// </summary>
    /// <param name="buffers">Every registered buffer of the model, in the same order on every rank.</param>
    /// <param name="invalidateCaches">Invoked after the buffers are overwritten.</param>
    public void BroadcastBuffers(IReadOnlyList<Tensor<T>> buffers, Action? invalidateCaches = null)
    {
        ThrowIfDisposed();
        if (buffers is null) throw new ArgumentNullException(nameof(buffers));
        if (WorldSize <= 1) return;
        EnsureBackendInitialized();
        var unique = new List<Tensor<T>>(buffers.Count);
        var seen = new HashSet<Tensor<T>>(TensorReferenceComparer<Tensor<T>>.Instance);
        long total = 0;
        foreach (var buffer in buffers)
        {
            if (buffer is null || buffer.Length == 0 || !seen.Add(buffer)) continue;
            unique.Add(buffer);
            total += buffer.Length;
        }
        // The layout must agree before any data moves (a rank with a different buffer set would unpack garbage), and
        // every rank reaches this agreement, including one with no buffers: a rank that returned early would leave the
        // others waiting in it until the collective timeout.
        // Count and total alone accept [1,3] against [2,2]; the ordered layout (each buffer's rank and dimensions, in
        // order) must match too, else part of rank 0's second buffer would land in this rank's first. The layout is
        // agreed as one fixed-width fingerprint so every rank exchanges the same number of values whatever it holds.
        if (!RanksAgree(unique.Count, total, OrderedLayoutFingerprint(unique)))
            throw new InvalidOperationException(
                $"Rank {Rank}: the ranks' models register different buffers ({unique.Count} tensors, {total} elements here, "
                + $"shapes {DescribeShapes(unique)}), "
                + "so rank 0's buffers cannot be broadcast onto them.");
        if (total == 0) return;
        var flat = new Vector<T>(checked((int)total));
        if (Rank == 0)
        {
            Span<T> dst = flat.AsWritableSpan();
            int offset = 0;
            foreach (var buffer in unique)
            {
                buffer.Contiguous().AsSpan().CopyTo(dst.Slice(offset, buffer.Length));
                offset += buffer.Length;
            }
        }
        flat = Backend.Broadcast(flat, root: 0);
        UnpackVectorIntoParameters(flat.AsSpan().Slice(0, (int)total), unique.ToArray(), preserveGpuWeightBuffers: false);
        invalidateCaches?.Invoke();
    }

    /// <summary>
    /// Broadcasts Rank 0's initial trainable parameters to all other ranks once per distinct parameter list.
    /// Subsequent calls with the identical parameter tensor list are idempotent no-ops until <see cref="ResetParameterSync"/> is called.
    /// </summary>
    /// <param name="trainableParameters">The ordered list of trainable parameter tensors.</param>
    /// <param name="invalidateCaches">Optional callback invoked after unpacking broadcast weights to invalidate cached views or buffers.</param>
    /// <exception cref="ObjectDisposedException">Thrown if this coordinator has been disposed.</exception>
    /// <exception cref="ArgumentNullException">Thrown if <paramref name="trainableParameters"/> is null.</exception>
    public void EnsureInitialParametersSynchronized(
        IReadOnlyList<Tensor<T>> trainableParameters,
        Action? invalidateCaches = null)
    {
        ThrowIfDisposed();
        if (trainableParameters is null)
        {
            throw new ArgumentNullException(nameof(trainableParameters));
        }

        var uniqueParams = GetOrDeduplicateParameters(trainableParameters, out int totalElements);
        if (MatchesSnapshot(_syncedParamSnapshot, uniqueParams))
        {
            return;
        }

        if (WorldSize <= 1 || totalElements <= 0)
        {
            _syncedParamSnapshot = uniqueParams;
            _lastShardedParamsRef = null;
            return;
        }

        EnsureBackendInitialized();

        var flat = new Vector<T>(totalElements);
        if (Rank == 0)
        {
            Span<T> dst = flat.AsWritableSpan();
            int offset = 0;
            for (int i = 0; i < uniqueParams.Length; i++)
            {
                var p = uniqueParams[i];
                p.AsSpan().CopyTo(dst.Slice(offset, p.Length));
                offset += p.Length;
            }
        }

        flat = Backend.Broadcast(flat, root: 0);
        UnpackVectorIntoParameters(flat.AsSpan().Slice(0, totalElements), uniqueParams, preserveGpuWeightBuffers: false);
        invalidateCaches?.Invoke();
        _syncedParamSnapshot = uniqueParams;
        _lastShardedParamsRef = null;
    }

    /// <summary>
    /// Returns the total number of valid target elements in <paramref name="targetBatch"/> (<c>0</c> when <paramref name="targetBatch"/> is null or empty).
    /// </summary>
    /// <param name="targetBatch">The local rank's target batch tensor, or <c>null</c> for an idle tail-batch rank.</param>
    /// <returns>The non-negative element count of <paramref name="targetBatch"/>.</returns>
    public static long CountValidElements(Tensor<T>? targetBatch)
    {
        return targetBatch is null ? 0L : targetBatch.Length;
    }

    /// <summary>
    /// The number of target elements <paramref name="loss"/>'s mean reduction divides by for
    /// <paramref name="targetBatch"/>: for cross-entropy the supervised rows, so ignored targets (the ignore index,
    /// padding) carry no weight, as PyTorch DDP with a loss normalized over the global count of valid tokens does.
    /// Losses that average over every target element (and a loss that did not score this target) count
    /// <see cref="CountValidElements(Tensor{T})"/>.
    /// </summary>
    public static long CountValidElements(Tensor<T>? targetBatch, ILossFunction<T>? loss)
    {
        if (targetBatch is null || targetBatch.Length == 0) return 0L;
        return loss is LossFunctions.LossFunctionBase<T> lossBase && lossBase.CountMeanReductionElements(targetBatch) is long counted
            ? counted
            : targetBatch.Length;
    }

    /// <summary>
    /// The number of target elements divided by in the mean reduction of the loss that actually scored the step's
    /// objective: <paramref name="scored"/> is what that loss reported while the objective was scored (or traced, for a
    /// compiled plan), so the rank weight describes the same reduction as the gradient it scales. With no report the
    /// objective's loss averages over every target element (no loss that leaves targets out of its mean scored it).
    /// An objective that divides by counts summed over every process reports its process weight instead (see
    /// <see cref="ObjectiveNormalizers"/>): each process then weighs the same, and the rank weight is 1 / WorldSize.
    /// </summary>
    internal static long CountValidElements(Tensor<T>? targetBatch, LossFunctions.MeanReductionRecord<T>? scored)
    {
        if (scored?.ProcessWeight is long processWeight) return processWeight;
        if (targetBatch is null || targetBatch.Length == 0) return 0L;
        return scored?.Loss is { } scoredLoss && scoredLoss.CountMeanReductionElements(targetBatch, scored.Layout) is long counted
            ? counted
            : targetBatch.Length;
    }

    /// <summary>
    /// Synchronizes local valid token counts and local unscaled mean losses across all ranks via a single 2-element
    /// <c>AllReduce(Sum)</c>, returning this rank's exact gradient weight <c>localTokenCount / GlobalTokens</c>,
    /// the global token-weighted mean loss, and the global valid token count.
    /// </summary>
    /// <param name="localTokenCount">Number of valid tokens/elements processed on this rank (<c>0</c> if idle on an uneven tail batch).</param>
    /// <param name="localUnscaledLoss">This rank's local unscaled mean loss over <paramref name="localTokenCount"/> elements.</param>
    /// <returns>A tuple containing <c>(RankWeight, GlobalLoss, GlobalTokens)</c>.</returns>
    /// <exception cref="ObjectDisposedException">Thrown if this coordinator has been disposed.</exception>
    /// <exception cref="ArgumentOutOfRangeException">Thrown if <paramref name="localTokenCount"/> is negative.</exception>
    public (double RankWeight, double GlobalLoss, long GlobalTokens) SynchronizeStepMetadata(
        long localTokenCount,
        double localUnscaledLoss)
    {
        ThrowIfDisposed();
        if (localTokenCount < 0)
        {
            throw new ArgumentOutOfRangeException(
                nameof(localTokenCount),
                localTokenCount,
                "Local token count cannot be negative.");
        }

        _stepStartTimestamp = Stopwatch.GetTimestamp();
        _stepCommMilliseconds = 0.0;
        _stepExposedCommMilliseconds = 0.0;
        _stepMetadataRecorded = true;

        double sanitizedLocalLoss = localTokenCount > 0 ? localUnscaledLoss : 0.0;

        if (WorldSize <= 1)
        {
            double singleRankWeight = localTokenCount > 0 ? 1.0 : 0.0;
            LastGlobalTokenCount = localTokenCount;
            LastGlobalLoss = sanitizedLocalLoss;
            return (singleRankWeight, sanitizedLocalLoss, localTokenCount);
        }

        EnsureBackendInitialized();

        {
            Span<T> writeSpan = _metadataBuffer.AsWritableSpan();
            writeSpan[0] = NumOps.FromDouble(localTokenCount);
            writeSpan[1] = NumOps.FromDouble(localTokenCount > 0 ? localUnscaledLoss * localTokenCount : 0.0);
        }

        long t0 = Stopwatch.GetTimestamp();
        Backend.AllReduce(_metadataBuffer, ReductionOperation.Sum);
        long t1 = Stopwatch.GetTimestamp();
        double elapsedMs = (t1 - t0) * 1000.0 / Stopwatch.Frequency;
        _stepCommMilliseconds += elapsedMs;
        _stepExposedCommMilliseconds += elapsedMs;

        ReadOnlySpan<T> readSpan = _metadataBuffer.AsSpan();
        double globalTokensDouble = NumOps.ToDouble(readSpan[0]);
        long globalTokens = globalTokensDouble > 0.0 ? (long)Math.Round(globalTokensDouble) : 0L;
        double weightedLossSum = NumOps.ToDouble(readSpan[1]);
        double globalLoss = globalTokens > 0 ? weightedLossSum / globalTokens : 0.0;
        double rankWeight = globalTokens > 0 ? (double)localTokenCount / globalTokens : 0.0;

        LastGlobalTokenCount = globalTokens;
        LastGlobalLoss = globalLoss;
        return (rankWeight, globalLoss, globalTokens);
    }

    /// <summary>
    /// Prepares the bucketed gradient reducer for the upcoming backward pass with the specified token-weighted <paramref name="rankWeight"/>.
    /// </summary>
    /// <param name="trainableParameters">The ordered list of trainable parameter tensors.</param>
    /// <param name="rankWeight">This rank's gradient scaling weight from <see cref="SynchronizeStepMetadata"/>.</param>
    /// <exception cref="ObjectDisposedException">Thrown if this coordinator has been disposed.</exception>
    /// <exception cref="ArgumentNullException">Thrown if <paramref name="trainableParameters"/> is null.</exception>
    public void BeginBackwardStep(IReadOnlyList<Tensor<T>> trainableParameters, double rankWeight)
    {
        ThrowIfDisposed();
        if (trainableParameters is null)
        {
            throw new ArgumentNullException(nameof(trainableParameters));
        }

        if (!_stepMetadataRecorded)
        {
            _stepStartTimestamp = Stopwatch.GetTimestamp();
            _stepCommMilliseconds = 0.0;
            _stepExposedCommMilliseconds = 0.0;
        }

        var reducer = EnsureReducer(trainableParameters);
        reducer.BeginStep(rankWeight);
        _backwardStepBegun = true;
    }

    /// <summary>
    /// Notifies the active <see cref="GradientBucketReducer{T}"/> that <paramref name="parameter"/>'s local backward
    /// gradient is ready so completed buckets can be reduced asynchronously while earlier layers finish differentiating.
    /// </summary>
    /// <param name="parameter">The trainable parameter tensor.</param>
    /// <param name="gradient">The parameter's local backward gradient.</param>
    public void OnParameterGradientReady(Tensor<T> parameter, Tensor<T> gradient)
    {
        ThrowIfDisposed();
        _reducer?.NotifyGradientReady(parameter, gradient);
    }

    /// <summary>
    /// Returns a persistent reusable host-backed destination gradient tensor for <paramref name="parameter"/>,
    /// eliminating per-step LOH allocations and GPU copy snapshots during overlapped distributed backward passes.
    /// </summary>
    internal Tensor<T> GetOrCreateGradientSlot(Tensor<T> parameter)
    {
        if (parameter is null)
        {
            throw new ArgumentNullException(nameof(parameter));
        }

        lock (_slotSync)
        {
            if (!_persistentGradSlots.TryGetValue(parameter, out var slot) ||
                slot is null ||
                slot.Length != parameter.Length)
            {
                if (slot is not null)
                {
                    if (typeof(T) == typeof(float) &&
                        (object)parameter is Tensor<float> pfKey &&
                        _persistentGradBuffers is not null &&
                        _persistentGradBuffers.TryGetValue(pfKey, out var oldBinding))
                    {
                        DetachAndDisposeGpuBinding(oldBinding.Buffer, oldBinding.BoundTensor);
                        _persistentGradBuffers.Remove(pfKey);
                    }

                    DisposeInternalCoordinatorTensor(slot, invalidateResidentWeight: true);
                }

                // The slot persists across steps, so it must not be owned by whatever TensorScope is active
                // (the last micro-batch scope would free it at the end of this step while the map still holds it).
                using (AiDotNet.Tensors.Engines.TensorScope.Suspend())
                {
                    slot = new Tensor<T>(parameter._shape);
                }

                _persistentGradSlots[parameter] = slot;
            }

            return slot;
        }
    }

    /// <summary>
    /// Copies <paramref name="sourceGradient"/> into the persistent reusable host-backed gradient slot
    /// for <paramref name="parameter"/> without per-step LOH allocations or stale GPU host-sync downloads.
    /// </summary>
    internal Tensor<T> CopyIntoGradientSlot(Tensor<T> parameter, Tensor<T> sourceGradient)
    {
        if (sourceGradient is null)
        {
            throw new ArgumentNullException(nameof(sourceGradient));
        }

        var slot = GetOrCreateGradientSlot(parameter);
        int length = Math.Min(slot.Length, sourceGradient.Length);
        if (length <= 0)
        {
            return slot;
        }

        var gpuEngine = AiDotNetEngine.Current as DirectGpuTensorEngine;
        if (slot._storageOffset == 0 && slot._storage.Length == slot.Length)
        {
            if (slot.GetBackingArrayForCacheLookupUnsafe() is { } slotBacking)
            {
                AiDotNet.Tensors.Helpers.HostSync.Remove(slotBacking);
            }

            AiDotNet.Tensors.Helpers.HostSync.Remove(slot.DataVector);
        }

        gpuEngine?.InvalidateResidentWeightBuffer(slot);

        if (typeof(T) == typeof(float) &&
            (object)sourceGradient is Tensor<float> srcFloat &&
            (object)slot is Tensor<float> slotFloat &&
            srcFloat.HasPendingGpuData &&
            srcFloat._gpuBuffer is { } srcGpuBuf &&
            srcFloat._gpuBackend is { } gpuBack &&
            srcGpuBuf.Handle != IntPtr.Zero &&
            slotFloat._storageOffset == 0 &&
            slotFloat.GetBackingArrayForCacheLookupUnsafe() is { } slotArr)
        {
            int srcOffset = srcFloat._storageOffset;
            int required = Math.Max(srcOffset + length, srcGpuBuf.Size);
            if (srcOffset == 0 && slotArr.Length >= required)
            {
                gpuBack.DownloadBuffer(srcGpuBuf, slotArr);
                slot.IncrementVersion();
                return slot;
            }

            lock (_slotSync)
            {
                if (_slotDownloadScratch is null || _slotDownloadScratch.Length < required)
                {
                    _slotDownloadScratch = new float[required];
                }

                gpuBack.DownloadBuffer(srcGpuBuf, _slotDownloadScratch);
                _slotDownloadScratch.AsSpan(srcOffset, length).CopyTo(slotArr.AsSpan(0, length));
            }

            slot.IncrementVersion();
            return slot;
        }

        sourceGradient.AsSpan().Slice(0, length).CopyTo(slot.AsWritableSpan().Slice(0, length));
        slot.IncrementVersion();
        return slot;
    }

    /// <summary>
    /// Completes gradient synchronization, unscales mixed-precision gradients with cross-rank overflow consensus,
    /// restores FP32 master weights, applies regularization and global-norm clipping prior to the optimizer step,
    /// executes the DDP or ZeRO/FSDP sharded parameter update (with <c>AllGather</c>), and synchronizes working weights.
    /// </summary>
    /// <param name="trainableParameters">The ordered list of trainable model parameters.</param>
    /// <param name="gradients">Dictionary of local/reduced parameter gradients.</param>
    /// <param name="optimizer">The gradient-based optimizer instance.</param>
    /// <param name="mixedPrecisionContext">Optional mixed-precision context providing dynamic loss scaling.</param>
    /// <param name="restoreFp32Masters">Optional callback restoring FP32 master weights into <paramref name="trainableParameters"/> before regularization and stepping.</param>
    /// <param name="syncFp32MastersFromWorking">Optional callback refreshing FP32 master snapshots and recasting working weights after stepping.</param>
    /// <param name="regularizeGradients">Optional callback adding explicit L1/L2/coupled regularization terms to gradients prior to global-norm clipping.</param>
    /// <param name="maxGradNorm">Maximum global L2 gradient norm (<c>&lt;= 0</c> disables model-level norm clipping).</param>
    /// <param name="executeFullParameterStep">Callback executing the full-parameter optimizer update on DDP (preserving GPU-resident optimizer paths).</param>
    /// <param name="invalidateLayerCaches">Optional callback invalidating cached layer views after parameter <c>AllGather</c>.</param>
    /// <returns><c>true</c> if the optimizer step executed; <c>false</c> if mixed-precision gradient overflow was detected and the step was skipped.</returns>
    /// <exception cref="ObjectDisposedException">Thrown if this coordinator has been disposed.</exception>
    /// <exception cref="ArgumentNullException">Thrown if <paramref name="trainableParameters"/> or <paramref name="gradients"/> is null.</exception>
    public bool SynchronizeUnscaleClipAndStep(
        IReadOnlyList<Tensor<T>> trainableParameters,
        Dictionary<Tensor<T>, Tensor<T>> gradients,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer,
        MixedPrecisionContext? mixedPrecisionContext,
        Action? restoreFp32Masters,
        Action? syncFp32MastersFromWorking,
        Action<IReadOnlyList<Tensor<T>>, Dictionary<Tensor<T>, Tensor<T>>>? regularizeGradients,
        double maxGradNorm,
        Action<TapeStepContext<T>>? executeFullParameterStep,
        Action? invalidateLayerCaches = null)
    {
        ThrowIfDisposed();
        if (trainableParameters is null)
        {
            throw new ArgumentNullException(nameof(trainableParameters));
        }

        if (gradients is null)
        {
            throw new ArgumentNullException(nameof(gradients));
        }

        if (optimizer is null && executeFullParameterStep is null)
        {
            throw new ArgumentException(
                "Either optimizer or executeFullParameterStep must be provided to SynchronizeUnscaleClipAndStep.",
                nameof(optimizer));
        }

        if (_stepStartTimestamp == 0L)
        {
            _stepStartTimestamp = Stopwatch.GetTimestamp();
            _stepCommMilliseconds = 0.0;
            _stepExposedCommMilliseconds = 0.0;
        }

        var reducer = EnsureReducer(trainableParameters);
        if (!_backwardStepBegun)
        {
            double defaultWeight = WorldSize <= 1 ? 1.0 : 1.0 / WorldSize;
            reducer.BeginStep(defaultWeight);
        }

        // (a) Flush & synchronize GradientBucketReducer (AllReduce for DDP/ZeRO1, ReduceScatter for ZeRO2/FSDP).
        reducer.FlushAndSynchronize(gradients, out Vector<T>? reducedLocalShard);
        _stepCommMilliseconds += reducer.LastTotalCollectiveMilliseconds;
        _stepExposedCommMilliseconds += reducer.LastExposedWaitMilliseconds;

        var uniqueParams = GetOrDeduplicateParameters(trainableParameters, out int totalElements);
        int worldSize = Math.Max(1, WorldSize);
        int shardSize = totalElements > 0 ? (int)(((long)totalElements + worldSize - 1L) / worldSize) : 0;
        int myStart = Rank * shardSize;
        int myValidLen = Math.Max(0, Math.Min(shardSize, totalElements - myStart));

        var ownedSegments = IsShardedStrategy
            ? EnsureOwnedSegments(uniqueParams, myStart, myValidLen)
            : Array.Empty<OwnedSegment>();
        if (UseReduceScatter)
        {
            var shardGpuEngine = AiDotNetEngine.Current as DirectGpuTensorEngine;
            foreach (var segment in ownedSegments)
            {
                PrepareTensorForFullHostOverwrite(segment.Gradient, shardGpuEngine);
                Span<T> target = segment.Gradient.AsWritableSpan();
                if (reducedLocalShard is not null && reducedLocalShard.Length >= segment.ShardOffset + segment.Length)
                {
                    reducedLocalShard.AsSpan().Slice(segment.ShardOffset, segment.Length).CopyTo(target);
                }
                else
                {
                    target.Clear();
                }

                segment.Gradient.IncrementVersion();
            }
        }

        // (b) Mixed-precision unscale (1.0 / scale) + cross-rank NaN/Inf overflow consensus.
        if (mixedPrecisionContext is not null)
        {
            double scale = mixedPrecisionContext.LossScaler?.Scale ?? 1.0;
            double invScale = !IsZeroDouble(scale) ? 1.0 / scale : 1.0;
            bool hasOverflow = false;

            if (UseReduceScatter)
            {
                foreach (var segment in ownedSegments)
                {
                    hasOverflow |= UnscaleAndDetectOverflow(segment.Gradient, invScale);
                }
            }
            else
            {
                for (int i = 0; i < uniqueParams.Length; i++)
                {
                    if (gradients.TryGetValue(uniqueParams[i], out var grad) &&
                        grad is not null &&
                        grad.Length > 0 &&
                        UnscaleAndDetectOverflow(grad, invScale))
                    {
                        hasOverflow = true;
                    }
                }
            }

            if (WorldSize > 1)
            {
                _singleElementBuffer.AsWritableSpan()[0] = NumOps.FromDouble(hasOverflow ? 1.0 : 0.0);

                long t0 = Stopwatch.GetTimestamp();
                Backend.AllReduce(_singleElementBuffer, ReductionOperation.Max);
                long t1 = Stopwatch.GetTimestamp();
                double flagMs = (t1 - t0) * 1000.0 / Stopwatch.Frequency;
                _stepCommMilliseconds += flagMs;
                _stepExposedCommMilliseconds += flagMs;

                hasOverflow = NumOps.ToDouble(_singleElementBuffer.AsSpan()[0]) > 0.0;
            }

            if (hasOverflow)
            {
                restoreFp32Masters?.Invoke();
                mixedPrecisionContext.LossScaler?.RecordOverflow();
                FinalizeStepDiagnostics();
                return false;
            }
        }

        // Restore FP32 master weights BEFORE regularization and optimizer update so coupled weight decay
        // and moment updates operate on full-precision weights rather than rounded working weights.
        restoreFp32Masters?.Invoke();

        var effectiveOptimizer = UnwrapGradientOptimizer(optimizer);
        var gradOptBase = effectiveOptimizer as GradientBasedOptimizerBase<T, Tensor<T>, Tensor<T>>;

        // (c) & (d) Regularization + Global-Norm Clipping BEFORE optimizer step, followed by DDP or sharded step.
        if (!IsShardedStrategy)
        {
            // Match the single-process update: clip ahead only when a regularizer must
            // run between clipping and Step. Otherwise Step applies the optimizer's
            // own clipping, including its norm-reduction arithmetic.
            if (regularizeGradients is not null && gradOptBase is { RegularizesAfterClip: true })
            {
                if (maxGradNorm > 0.0)
                {
                    ClipReducedGradients(trainableParameters, uniqueParams, gradients, maxGradNorm);
                }

                gradOptBase.ClipTapeGradientsAhead(uniqueParams, gradients);
                regularizeGradients(trainableParameters, gradients);
            }
            else
            {
                regularizeGradients?.Invoke(trainableParameters, gradients);
                if (maxGradNorm > 0.0)
                {
                    ClipReducedGradients(trainableParameters, uniqueParams, gradients, maxGradNorm);
                }
            }

            if (typeof(T) == typeof(float) &&
                AiDotNetEngine.Current is DirectGpuTensorEngine preStepGpuEngine &&
                preStepGpuEngine.GetBackend() is { } preStepGpuBackend)
            {
                for (int i = 0; i < uniqueParams.Length; i++)
                {
                    var p = uniqueParams[i];
                    if (gradients.TryGetValue(p, out var grad) && grad is not null && grad.Length > 0)
                    {
                        BindHostSynchronizedGpuGradient(
                            preStepGpuEngine,
                            preStepGpuBackend,
                            (Tensor<float>)(object)p,
                            (Tensor<float>)(object)grad);
                    }
                }
            }

            var fullContext = new TapeStepContext<T>(
                trainableParameters,
                gradients,
                NumOps.FromDouble(LastGlobalLoss));

            if (executeFullParameterStep is not null)
            {
                executeFullParameterStep(fullContext);
            }
            else if (effectiveOptimizer is not null)
            {
                effectiveOptimizer.Step(fullContext);
            }

            var ddpGpuEngine = AiDotNetEngine.Current as DirectGpuTensorEngine;
            for (int i = 0; i < uniqueParams.Length; i++)
            {
                var p = uniqueParams[i];
                if (!p.HasPendingGpuData && (ddpGpuEngine is null || !ddpGpuEngine.IsDeviceAuthoritative(p)))
                {
                    p.IncrementVersion();
                    ddpGpuEngine?.InvalidateResidentWeightBuffer(p);
                }
            }

            invalidateLayerCaches?.Invoke();
        }
        else if (gradOptBase is { StepsWholeParameters: true })
        {
            StepWholeParameters(
                reducer, trainableParameters, uniqueParams, gradients, ownedSegments, shardSize, gradOptBase,
                regularizeGradients, maxGradNorm, invalidateLayerCaches);
        }
        else
        {
            if (ownedSegments.Length > 0)
            {
                bool mpRestoredBeforeStep = mixedPrecisionContext is not null && restoreFp32Masters is not null;
                bool upToDate = !mpRestoredBeforeStep && IsShardedParameterSliceUpToDate(uniqueParams, myStart, myValidLen);
                foreach (var segment in ownedSegments)
                {
                    if (!upToDate) PackParameterSlice(uniqueParams[segment.ParameterIndex], segment);
                    EnsureOwnedParamShardGpuResident(segment.Value);
                }
            }

            double optClipNorm = gradOptBase is not null && !double.IsNaN(gradOptBase.TapeStepGradientClipNorm)
                ? gradOptBase.TapeStepGradientClipNorm
                : 0.0;

            // A global-norm clip on ZeRO-2 / FSDP takes the full reduced gradient, as ZeRO-1 has it: the norm of the full
            // gradient, summed per tensor in parameter order, is the norm the one-process step clips to. Summing each
            // rank's shard and adding the partial sums across ranks rounds differently, so the clipped step would
            // drift from the one-process run (by about 3e-8 over six steps). The ranks gather the reduced shards
            // into their full gradient tensors, which already hold this step's local gradients, so no rank keeps
            // more than the local backward produced.
            var segmentGradients = _segmentGradients ??=
                new Dictionary<Tensor<T>, Tensor<T>>(TensorReferenceComparer<Tensor<T>>.Instance);
            segmentGradients.Clear();
            bool clipsFullGradients = Strategy == DistributedStrategy.ZeRO1 || maxGradNorm > 0.0 || optClipNorm > 0.0;
            if (clipsFullGradients)
            {
                if (Strategy != DistributedStrategy.ZeRO1)
                {
                    GatherReducedShardsIntoGradients(reducer, uniqueParams, gradients, ownedSegments, shardSize);
                }

                // Full reduced gradients: regularize and clip globally on full gradients,
                // then slice this rank's owned contiguous shard for the sharded optimizer step.
                if (gradOptBase is { RegularizesAfterClip: true })
                {
                    if (maxGradNorm > 0.0)
                    {
                        ClipReducedGradients(trainableParameters, uniqueParams, gradients, maxGradNorm);
                    }

                    if (optClipNorm > 0.0)
                    {
                        ClipGradientsByGlobalNorm(uniqueParams, gradients, optClipNorm);
                    }

                    regularizeGradients?.Invoke(trainableParameters, gradients);
                }
                else
                {
                    regularizeGradients?.Invoke(trainableParameters, gradients);
                    if (maxGradNorm > 0.0)
                    {
                        ClipReducedGradients(trainableParameters, uniqueParams, gradients, maxGradNorm);
                    }

                    if (optClipNorm > 0.0)
                    {
                        ClipGradientsByGlobalNorm(uniqueParams, gradients, optClipNorm);
                    }
                }

                foreach (var segment in ownedSegments)
                {
                    if (gradients.TryGetValue(uniqueParams[segment.ParameterIndex], out var grad)
                        && grad is not null && grad.Length == uniqueParams[segment.ParameterIndex].Length)
                    {
                        PackGradientSlice(grad, segment);
                        segmentGradients[segment.Value] = segment.Gradient;
                    }
                }
            }
            else
            {
                // ZeRO-2 / FSDP with no clip: each rank regularizes only its ReduceScattered owned gradient shard.
                foreach (var segment in ownedSegments)
                {
                    if (reducer.ReceivedGradient(segment.ParameterIndex)) segmentGradients[segment.Value] = segment.Gradient;
                }

                if (ownedSegments.Length > 0) regularizeGradients?.Invoke(OwnedSegmentValues(ownedSegments), segmentGradients);
            }

            // LAMB and LARS scale each parameter by whole-parameter norms: the ranks that share one sum their squares.
            var shardNorms = gradOptBase is { ScalesByParameterNorms: true }
                ? EnsureShardNorms(uniqueParams, ownedSegments, shardSize)
                : null;
            shardNorms?.BeginStep();

            if (ownedSegments.Length > 0)
            {
                var segmentValues = OwnedSegmentValues(ownedSegments);
                if (typeof(T) == typeof(float) &&
                    AiDotNetEngine.Current is DirectGpuTensorEngine shardedGpuEngine &&
                    shardedGpuEngine.GetBackend() is { } shardedGpuBackend)
                {
                    foreach (var value in segmentValues)
                    {
                        if (segmentGradients.TryGetValue(value, out var segmentGradient))
                        {
                            BindHostSynchronizedGpuGradient(
                                shardedGpuEngine,
                                shardedGpuBackend,
                                (Tensor<float>)(object)value,
                                (Tensor<float>)(object)segmentGradient);
                        }
                    }
                }

                var shardContext = new TapeStepContext<T>(segmentValues, segmentGradients, NumOps.FromDouble(LastGlobalLoss));
                if (effectiveOptimizer is not null)
                {
                    if (gradOptBase is not null && optClipNorm > 0.0)
                    {
                        gradOptBase.MarkGradientsClippedAhead(segmentGradients);
                    }

                    if (shardNorms is not null && gradOptBase is not null) gradOptBase.StepSegments(shardContext, shardNorms);
                    else effectiveOptimizer.Step(shardContext);
                }
                else
                {
                    executeFullParameterStep?.Invoke(shardContext);
                }
            }

            // A rank without a segment takes part in the reduction too; after a step that ran it, this does nothing.
            shardNorms?.Reduce();

            if (shardSize > 0 && totalElements > 0)
            {
                if (WorldSize <= 1)
                {
                    if (ownedSegments.Length > 0)
                    {
                        if (_gatherSendBuffer is null || _gatherSendBuffer.Length < totalElements)
                        {
                            _gatherSendBuffer = new Vector<T>(totalElements);
                        }

                        CopyOwnedSegmentsToVector(ownedSegments, _gatherSendBuffer);
                        UnpackVectorIntoParameters(
                            _gatherSendBuffer.AsSpan().Slice(0, totalElements),
                            uniqueParams,
                            preserveGpuWeightBuffers: true);
                        RecordShardedParameterVersions(uniqueParams, myStart, myValidLen);
                    }
                }
                else
                {
                    if (_gatherSendBuffer is null || _gatherSendBuffer.Length != shardSize)
                    {
                        _gatherSendBuffer = new Vector<T>(shardSize);
                    }

                    CopyOwnedSegmentsToVector(ownedSegments, _gatherSendBuffer);

                    if (myValidLen < shardSize)
                    {
                        _gatherSendBuffer.AsWritableSpan().Slice(myValidLen, shardSize - myValidLen).Clear();
                    }

                    long t0 = Stopwatch.GetTimestamp();
                    Vector<T> gathered = Backend.AllGather(_gatherSendBuffer);
                    long t1 = Stopwatch.GetTimestamp();
                    double gatherMs = (t1 - t0) * 1000.0 / Stopwatch.Frequency;
                    _stepCommMilliseconds += gatherMs;
                    _stepExposedCommMilliseconds += gatherMs;

                    UnpackVectorIntoParameters(
                        gathered.AsSpan().Slice(0, totalElements),
                        uniqueParams,
                        preserveGpuWeightBuffers: true);
                    RecordShardedParameterVersions(uniqueParams, myStart, myValidLen);
                }

                invalidateLayerCaches?.Invoke();
            }
        }

        // (e) Sync working weights from updated FP32 master weights and record successful scaler update.
        syncFp32MastersFromWorking?.Invoke();
        mixedPrecisionContext?.LossScaler?.RecordSuccess();
        FinalizeStepDiagnostics();
        return true;
    }

    /// <summary>
    /// The sharded step of an optimizer whose update needs whole parameters
    /// (<see cref="GradientBasedOptimizerBase{T, TInput, TOutput}.StepsWholeParameters"/>). Every rank holds the full
    /// reduced gradients, regularized and clipped as the segment step does; each parameter is stepped whole by the one
    /// rank that owns it and keeps its state; then every rank gathers the updated parameters. A rank that owns no
    /// parameter steps too, since the optimizer may sum over all ranks within the step.
    /// </summary>
    /// <remarks>
    /// Communication per step, against the segment step: ZeRO-2 and FSDP gather the reduce-scattered gradient (the
    /// volume of one more all-reduce of the gradients), and the parameter gather sends the largest rank's share,
    /// at most an even share plus one parameter, instead of an even share. ScaledAdam adds one all-reduce of ten
    /// elements per parameter while its clipping is on, and D-Adaptation one of thirty elements per parameter.
    /// </remarks>
    private void StepWholeParameters(
        GradientBucketReducer<T> reducer,
        IReadOnlyList<Tensor<T>> trainableParameters,
        Tensor<T>[] uniqueParams,
        Dictionary<Tensor<T>, Tensor<T>> gradients,
        OwnedSegment[] ownedSegments,
        int shardSize,
        GradientBasedOptimizerBase<T, Tensor<T>, Tensor<T>> optimizer,
        Action<IReadOnlyList<Tensor<T>>, Dictionary<Tensor<T>, Tensor<T>>>? regularizeGradients,
        double maxGradNorm,
        Action? invalidateLayerCaches)
    {
        if (Strategy != DistributedStrategy.ZeRO1)
        {
            GatherReducedShardsIntoGradients(reducer, uniqueParams, gradients, ownedSegments, shardSize);
        }

        double optClipNorm = !double.IsNaN(optimizer.TapeStepGradientClipNorm) ? optimizer.TapeStepGradientClipNorm : 0.0;
        if (optimizer.RegularizesAfterClip)
        {
            if (maxGradNorm > 0.0) ClipReducedGradients(trainableParameters, uniqueParams, gradients, maxGradNorm);
            if (optClipNorm > 0.0) ClipGradientsByGlobalNorm(uniqueParams, gradients, optClipNorm);
            regularizeGradients?.Invoke(trainableParameters, gradients);
        }
        else
        {
            regularizeGradients?.Invoke(trainableParameters, gradients);
            if (maxGradNorm > 0.0) ClipReducedGradients(trainableParameters, uniqueParams, gradients, maxGradNorm);
            if (optClipNorm > 0.0) ClipGradientsByGlobalNorm(uniqueParams, gradients, optClipNorm);
        }

        var shard = EnsureWholeShard(uniqueParams);
        var owned = shard.Owned;
        if (typeof(T) == typeof(float) &&
            AiDotNetEngine.Current is DirectGpuTensorEngine wholeGpuEngine &&
            wholeGpuEngine.GetBackend() is { } wholeGpuBackend)
        {
            foreach (var p in owned)
            {
                if (gradients.TryGetValue(p, out var grad) && grad is not null && grad.Length > 0)
                {
                    BindHostSynchronizedGpuGradient(
                        wholeGpuEngine, wholeGpuBackend, (Tensor<float>)(object)p, (Tensor<float>)(object)grad);
                }
            }
        }

        // The gradients of every parameter go in, so a guard against non-finite gradients, and a clip, decide alike on
        // every rank; only the owned parameters are stepped.
        if (optClipNorm > 0.0) optimizer.MarkGradientsClippedAhead(gradients);
        optimizer.StepWholeParameters(new TapeStepContext<T>(owned, gradients, NumOps.FromDouble(LastGlobalLoss)), shard);

        int width = shard.LargestRankElements;
        if (WorldSize > 1 && width > 0)
        {
            if (_gatherSendBuffer is null || _gatherSendBuffer.Length != width)
            {
                _gatherSendBuffer = new Vector<T>(width);
            }

            _gatherSendBuffer.AsWritableSpan().Clear();
            int offset = 0;
            foreach (var p in owned)
            {
                CopySegmentToVector(p, offset, p.Length, _gatherSendBuffer);
                offset += p.Length;
            }

            long t0 = Stopwatch.GetTimestamp();
            Vector<T> gathered = Backend.AllGather(_gatherSendBuffer);
            long t1 = Stopwatch.GetTimestamp();
            double gatherMs = (t1 - t0) * 1000.0 / Stopwatch.Frequency;
            _stepCommMilliseconds += gatherMs;
            _stepExposedCommMilliseconds += gatherMs;

            for (int r = 0; r < WorldSize; r++)
            {
                var ranked = shard.OwnedBy(r);
                int length = 0;
                foreach (var p in ranked) length += p.Length;
                UnpackVectorIntoParameters(gathered.AsSpan().Slice(r * width, length), ranked, preserveGpuWeightBuffers: true);
            }
        }
        else
        {
            var gpuEngine = AiDotNetEngine.Current as DirectGpuTensorEngine;
            foreach (var p in owned)
            {
                if (!p.HasPendingGpuData && (gpuEngine is null || !gpuEngine.IsDeviceAuthoritative(p)))
                {
                    p.IncrementVersion();
                    gpuEngine?.InvalidateResidentWeightBuffer(p);
                }
            }
        }

        invalidateLayerCaches?.Invoke();
    }

    private WholeParameterShard<T> EnsureWholeShard(Tensor<T>[] uniqueParams)
    {
        if (_wholeShard is { } cached && ReferenceEquals(cached.Parameters, uniqueParams)) return cached;
        EnsureBackendInitialized();
        return _wholeShard = new WholeParameterShard<T>(Backend, uniqueParams, Rank, Math.Max(1, WorldSize));
    }

    /// <summary>
    /// Consolidates optimizer state across all ranks into a canonical 1-rank-compatible byte payload on Rank 0
    /// (returning <see cref="Array.Empty{T}"/> on non-zero ranks when <see cref="WorldSize"/> &gt; 1), enabling seamless
    /// checkpoint save/resume across different world sizes (<c>N</c>-rank to <c>1</c>-rank or <c>M</c>-rank).
    /// </summary>
    /// <param name="optimizer">The optimizer whose state should be consolidated and serialized.</param>
    /// <param name="trainableParameters">The ordered list of trainable model parameters defining the canonical per-parameter layout.</param>
    /// <returns>Canonical serialized optimizer bytes on Rank 0; empty byte array on non-zero ranks.</returns>
    /// <exception cref="ObjectDisposedException">Thrown if this coordinator has been disposed.</exception>
    /// <exception cref="ArgumentNullException">Thrown if <paramref name="optimizer"/> or <paramref name="trainableParameters"/> is null.</exception>
    public byte[] ConsolidateOptimizerStateBytes(
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> optimizer,
        IReadOnlyList<Tensor<T>> trainableParameters)
    {
        ThrowIfDisposed();
        if (optimizer is null)
        {
            throw new ArgumentNullException(nameof(optimizer));
        }

        if (trainableParameters is null)
        {
            throw new ArgumentNullException(nameof(trainableParameters));
        }

        var effectiveOptimizer = UnwrapGradientOptimizer(optimizer) ?? optimizer;

        if (!IsShardedStrategy)
        {
            return WorldSize <= 1 || Rank == 0
                ? effectiveOptimizer.Serialize()
                : Array.Empty<byte>();
        }

        var uniqueParams = GetOrDeduplicateParameters(trainableParameters, out int totalElements);
        if (uniqueParams.Length == 0 || totalElements <= 0)
        {
            return WorldSize <= 1 || Rank == 0
                ? effectiveOptimizer.Serialize()
                : Array.Empty<byte>();
        }

        if (effectiveOptimizer is GradientBasedOptimizerBase<T, Tensor<T>, Tensor<T>> { StepsWholeParameters: true } whole)
        {
            return ConsolidateWholeParameterStates(whole, uniqueParams);
        }

        if (effectiveOptimizer is not GradientBasedOptimizerBase<T, Tensor<T>, Tensor<T>> gradOpt ||
            !gradOpt.SupportsShardedTapeStateConsolidation)
        {
            if (WorldSize <= 1)
            {
                return effectiveOptimizer.Serialize();
            }

            throw new NotSupportedException(
                $"Sharded optimizer state consolidation across {WorldSize} ranks under {Strategy} is not supported for optimizer type '{effectiveOptimizer.GetType().Name}'. " +
                "Use an element-aligned GradientBasedOptimizerBase (such as AdamOptimizer, AdamWOptimizer with Float32/BFloat16 moments, SGD, Lion, or RMSProp), or use DistributedStrategy.DDP.");
        }

        EnsureBackendInitialized();

        int worldSize = Math.Max(1, WorldSize);
        int shardSize = (int)(((long)totalElements + worldSize - 1L) / worldSize);
        int myStart = Rank * shardSize;
        int myValidLen = Math.Max(0, Math.Min(shardSize, totalElements - myStart));

        var ownedSegments = EnsureOwnedSegments(uniqueParams, myStart, myValidLen);
        string[] stateKeys = gradOpt.GetSortedTapeStateKeyNames();
        var consolidatedPerField = Rank == 0
            ? new Dictionary<string, Dictionary<int, Tensor<T>>>(stateKeys.Length, StringComparer.Ordinal)
            : null;

        for (int f = 0; f < stateKeys.Length; f++)
        {
            string stateKey = stateKeys[f];
            var localShard = new Vector<T>(WorldSize <= 1 ? totalElements : shardSize);
            var hasState = new Vector<T>(uniqueParams.Length);
            CopySegmentStates(gradOpt, stateKey, ownedSegments, localShard, hasState);
            if (WorldSize > 1) Backend.AllReduce(hasState, ReductionOperation.Max);
            if (!AnySet(hasState)) continue;

            Vector<T> fullMoment = WorldSize > 1 ? Backend.AllGather(localShard) : localShard;
            if (Rank == 0 && consolidatedPerField is not null)
            {
                ReadOnlySpan<T> gatheredSpan = fullMoment.AsSpan();
                var perParamDict = new Dictionary<int, Tensor<T>>(uniqueParams.Length);
                int offset = 0;
                for (int pIdx = 0; pIdx < uniqueParams.Length; pIdx++)
                {
                    var param = uniqueParams[pIdx];
                    // No state is not zero state: ScheduleFree's iterates start at the weights.
                    if (IsSet(hasState, pIdx))
                    {
                        var paramMoment = new Tensor<T>(param._shape);
                        gatheredSpan.Slice(offset, param.Length).CopyTo(paramMoment.AsWritableSpan());
                        perParamDict[pIdx] = paramMoment;
                    }

                    offset += param.Length;
                }

                consolidatedPerField[stateKey] = perParamDict;
            }
        }

        var missedSteps = ConsolidateMissedSteps(gradOpt, ownedSegments, uniqueParams.Length);

        if (WorldSize > 1 && Rank != 0)
        {
            return Array.Empty<byte>();
        }

        return gradOpt.SerializeWithConsolidatedTapeStates(consolidatedPerField, missedSteps);
    }

    // Each rank owns whole parameters: every rank sends the state of its own to rank 0, which writes the one-process
    // payload. Any rank count can restore it. The ranks send their states one after the other.
    private byte[] ConsolidateWholeParameterStates(
        GradientBasedOptimizerBase<T, Tensor<T>, Tensor<T>> optimizer, Tensor<T>[] uniqueParams)
    {
        if (WorldSize <= 1) return optimizer.Serialize();

        var shard = EnsureWholeShard(uniqueParams);
        var owned = new List<(int Index, Tensor<T> Parameter)>();
        for (int i = 0; i < uniqueParams.Length; i++)
            if (shard.Owns(i)) owned.Add((i, uniqueParams[i]));
        byte[] mine = optimizer.ExportParameterStates(owned);

        var others = new List<byte[]>();
        for (int root = 0; root < WorldSize; root++)
        {
            byte[] part = BroadcastBytePayload(Rank == root ? mine : null, root);
            if (Rank == 0 && root != 0) others.Add(part);
        }

        return Rank == 0 ? optimizer.SerializeWithParameterStates(others) : Array.Empty<byte>();
    }

    // Writes the state tensors of this rank's segments into the shard's layout, and flags the parameters that have one.
    private static void CopySegmentStates(
        GradientBasedOptimizerBase<T, Tensor<T>, Tensor<T>> optimizer,
        string stateKey,
        OwnedSegment[] segments,
        Vector<T> shard,
        Vector<T> hasState)
    {
        Span<T> target = shard.AsWritableSpan();
        target.Clear();
        Span<T> flags = hasState.AsWritableSpan();
        T one = NumOps.One;
        for (int s = 0; s < segments.Length; s++)
        {
            var segment = segments[s];
            var state = optimizer.TryExtractShardTapeStateTensor(stateKey, segment.Value, s, segment.Length, out bool dispose);
            if (state is null) continue;
            try
            {
                state.AsSpan().Slice(0, segment.Length).CopyTo(target.Slice(segment.ShardOffset, segment.Length));
                flags[segment.ParameterIndex] = one;
            }
            finally
            {
                if (dispose) state.Dispose();
            }
        }
    }

    private static bool IsSet(Vector<T> flags, int index)
        => !EqualityComparer<T>.Default.Equals(flags.AsSpan()[index], NumOps.Zero);

    private static bool AnySet(Vector<T> flags)
    {
        for (int i = 0; i < flags.Length; i++)
            if (IsSet(flags, i)) return true;
        return false;
    }

    // Every rank knows the step counts of the parameters its shard touches; ranks sharing a parameter agree on it.
    private Dictionary<int, int> ConsolidateMissedSteps(
        GradientBasedOptimizerBase<T, Tensor<T>, Tensor<T>> optimizer, OwnedSegment[] segments, int parameterCount)
    {
        const int chunks = 5;
        var encoded = new Vector<T>(checked(parameterCount * chunks));
        Span<T> target = encoded.AsWritableSpan();
        target.Clear();
        for (int s = 0; s < segments.Length; s++)
        {
            WriteIntAsU7Chunks(
                target, segments[s].ParameterIndex * chunks, optimizer.MissedStepsOf(segments[s].Value, s));
        }

        if (WorldSize > 1) Backend.AllReduce(encoded, ReductionOperation.Max);

        var missed = new Dictionary<int, int>(parameterCount);
        ReadOnlySpan<T> gathered = encoded.AsSpan();
        for (int p = 0; p < parameterCount; p++) missed[p] = ReadIntFromU7Chunks(gathered, p * chunks);
        return missed;
    }

    /// <summary>
    /// Broadcasts consolidated 1-rank-format optimizer checkpoint bytes from Rank 0 to all ranks, deserializes the
    /// optimizer state, and—for sharded strategies (<see cref="DistributedStrategy.ZeRO1"/>, <see cref="DistributedStrategy.ZeRO2"/>,
    /// <see cref="DistributedStrategy.FSDP"/>)—reshards canonical per-parameter moment tensors onto each rank's owned
    /// parameter shard <c>[myStart .. myStart + myValidLen)</c>.
    /// </summary>
    /// <param name="optimizer">The optimizer instance to restore into on this rank.</param>
    /// <param name="trainableParameters">The ordered list of trainable model parameters defining the canonical layout.</param>
    /// <param name="rank0Bytes">Consolidated optimizer state bytes on Rank 0 (ignored on non-zero ranks when <see cref="WorldSize"/> &gt; 1).</param>
    /// <exception cref="ObjectDisposedException">Thrown if this coordinator has been disposed.</exception>
    /// <exception cref="ArgumentNullException">Thrown if <paramref name="optimizer"/> or <paramref name="trainableParameters"/> is null.</exception>
    public void RestoreOptimizerStateFromConsolidatedBytes(
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> optimizer,
        IReadOnlyList<Tensor<T>> trainableParameters,
        byte[]? rank0Bytes)
    {
        ThrowIfDisposed();
        if (optimizer is null)
        {
            throw new ArgumentNullException(nameof(optimizer));
        }

        if (trainableParameters is null)
        {
            throw new ArgumentNullException(nameof(trainableParameters));
        }

        var effectiveOptimizer = UnwrapGradientOptimizer(optimizer) ?? optimizer;
        int totalElements = 0;
        var uniqueParams = IsShardedStrategy
            ? GetOrDeduplicateParameters(trainableParameters, out totalElements)
            : Array.Empty<Tensor<T>>();

        if (IsShardedStrategy &&
            WorldSize > 1 &&
            uniqueParams.Length > 0 &&
            totalElements > 0 &&
            (effectiveOptimizer is not GradientBasedOptimizerBase<T, Tensor<T>, Tensor<T>> checkGradOpt ||
             !(checkGradOpt.SupportsShardedTapeStateConsolidation || checkGradOpt.StepsWholeParameters)))
        {
            throw new NotSupportedException(
                $"Sharded optimizer state restoration across {WorldSize} ranks under {Strategy} is not supported for optimizer type '{effectiveOptimizer.GetType().Name}'. " +
                "Use an element-aligned GradientBasedOptimizerBase (such as AdamOptimizer, AdamWOptimizer with Float32/BFloat16 moments, SGD, Lion, or RMSProp), or use DistributedStrategy.DDP.");
        }

        byte[] payload = BroadcastBytePayload(rank0Bytes, root: 0);
        if (payload.Length == 0)
        {
            return;
        }

        effectiveOptimizer.Deserialize(payload);
        if (WorldSize > 1
            && effectiveOptimizer is GradientBasedOptimizerBase<T, Tensor<T>, Tensor<T>> fusedRestoredOpt
            && fusedRestoredOpt.PeekPendingFusedOptimizerState() is not null)
        {
            var canonicalParams = uniqueParams.Length > 0
                ? uniqueParams
                : GetOrDeduplicateParameters(trainableParameters, out _);
            fusedRestoredOpt.MaterializePendingFusedOptimizerStateToEager(canonicalParams);
        }

        if (!IsShardedStrategy ||
            uniqueParams.Length == 0 ||
            totalElements <= 0 ||
            effectiveOptimizer is not GradientBasedOptimizerBase<T, Tensor<T>, Tensor<T>> gradOpt)
        {
            return;
        }

        // The payload holds the state of every parameter by its index; this rank keeps that of the ones it owns.
        if (gradOpt.StepsWholeParameters)
        {
            var shard = EnsureWholeShard(uniqueParams);
            gradOpt.KeepPendingParameterStates(shard.Owns);
            return;
        }

        int worldSize = Math.Max(1, WorldSize);
        int shardSize = (int)(((long)totalElements + worldSize - 1L) / worldSize);
        int myStart = Rank * shardSize;
        int myValidLen = Math.Max(0, Math.Min(shardSize, totalElements - myStart));

        // Allocate fresh segment tensors on checkpoint restore so any per-tensor backing-array or compressed-slot cache
        // in the optimizer cannot alias pre-restore moments. The next step packs the parameters into them.
        ReleaseOwnedSegments();
        var ownedSegments = EnsureOwnedSegments(uniqueParams, myStart, myValidLen);
        gradOpt.ReshardPendingTapeStates(
            uniqueParams,
            ownedSegments.Select(segment => (segment.ParameterIndex, segment.ParameterOffset, segment.Length)).ToArray());
    }

    private static void WriteIntAsU7Chunks(Span<T> dst, int offset, int value)
    {
        uint u = unchecked((uint)value);
        dst[offset] = NumOps.FromDouble((int)(u & 0x7FU));
        dst[offset + 1] = NumOps.FromDouble((int)((u >> 7) & 0x7FU));
        dst[offset + 2] = NumOps.FromDouble((int)((u >> 14) & 0x7FU));
        dst[offset + 3] = NumOps.FromDouble((int)((u >> 21) & 0x7FU));
        dst[offset + 4] = NumOps.FromDouble((int)((u >> 28) & 0x0FU));
    }

    private static int ReadIntFromU7Chunks(ReadOnlySpan<T> src, int offset)
    {
        uint c0 = (uint)((int)Math.Round(NumOps.ToDouble(src[offset])) & 0x7F);
        uint c1 = (uint)((int)Math.Round(NumOps.ToDouble(src[offset + 1])) & 0x7F);
        uint c2 = (uint)((int)Math.Round(NumOps.ToDouble(src[offset + 2])) & 0x7F);
        uint c3 = (uint)((int)Math.Round(NumOps.ToDouble(src[offset + 3])) & 0x7F);
        uint c4 = (uint)((int)Math.Round(NumOps.ToDouble(src[offset + 4])) & 0x0F);
        return unchecked((int)(c0 | (c1 << 7) | (c2 << 14) | (c3 << 21) | (c4 << 28)));
    }

    /// <summary>Gives every rank the root's bytes; empty when the root passed null or none.</summary>
    internal byte[] BroadcastBytePayload(byte[]? rank0Bytes, int root)
    {
        if (WorldSize <= 1)
        {
            return rank0Bytes ?? Array.Empty<byte>();
        }

        EnsureBackendInitialized();

        int localLen = Rank == root && rank0Bytes is not null ? rank0Bytes.Length : 0;
        var header = new Vector<T>(5);
        if (Rank == root)
        {
            WriteIntAsU7Chunks(header.AsWritableSpan(), 0, localLen);
        }

        header = Backend.Broadcast(header, root);
        int byteLength = ReadIntFromU7Chunks(header.AsSpan(), 0);

        if (byteLength <= 0)
        {
            return Array.Empty<byte>();
        }

        const int maxBytesPerChunk = 512 * 1024;
        var decoded = Rank == root && rank0Bytes is not null && rank0Bytes.Length == byteLength
            ? rank0Bytes
            : new byte[byteLength];
        int offset = 0;
        while (offset < byteLength)
        {
            int chunkLen = Math.Min(maxBytesPerChunk, byteLength - offset);
            var encoded = new Vector<T>(chunkLen * 2);
            if (Rank == root && rank0Bytes is not null)
            {
                PackBytesIntoSpan(rank0Bytes, offset, chunkLen, encoded.AsWritableSpan());
            }

            encoded = Backend.Broadcast(encoded, root);
            if (Rank != root)
            {
                UnpackBytesFromSpan(encoded.AsSpan(), decoded, offset, chunkLen);
            }

            offset += chunkLen;
        }

        return decoded;
    }

    [AiDotNet.Attributes.ScalarKernel("One-time checkpoint byte-to-T 7-bit packing (exact 0..127 integer values across all numeric types).")]
    private static void PackBytesIntoSpan(byte[] source, int sourceOffset, int count, Span<T> destination)
    {
        for (int i = 0; i < count; i++)
        {
            byte b = source[sourceOffset + i];
            destination[i * 2] = NumOps.FromDouble(b & 0x7F);
            destination[(i * 2) + 1] = NumOps.FromDouble((b >> 7) & 0x01);
        }
    }

    [AiDotNet.Attributes.ScalarKernel("One-time checkpoint T-to-byte 7-bit unpacking (exact 0..127 integer values across all numeric types).")]
    private static void UnpackBytesFromSpan(ReadOnlySpan<T> source, byte[] destination, int destinationOffset, int count)
    {
        for (int i = 0; i < count; i++)
        {
            int lo = (int)Math.Round(NumOps.ToDouble(source[i * 2])) & 0x7F;
            int hi = (int)Math.Round(NumOps.ToDouble(source[(i * 2) + 1])) & 0x01;
            destination[destinationOffset + i] = (byte)(lo | (hi << 7));
        }
    }

    /// <summary>
    /// Gathers every rank's reduce-scattered gradient shard and writes the full reduced gradient into
    /// <paramref name="gradients"/>, one tensor per parameter in canonical parameter order.
    /// </summary>
    private void GatherReducedShardsIntoGradients(
        GradientBucketReducer<T> reducer,
        Tensor<T>[] uniqueParams,
        Dictionary<Tensor<T>, Tensor<T>> gradients,
        OwnedSegment[] ownedSegments,
        int shardSize)
    {
        if (_gradientGatherSendBuffer is null || _gradientGatherSendBuffer.Length != shardSize)
        {
            _gradientGatherSendBuffer = new Vector<T>(shardSize);
        }

        Span<T> send = _gradientGatherSendBuffer.AsWritableSpan();
        send.Clear();
        foreach (var segment in ownedSegments)
        {
            segment.Gradient.AsSpan().CopyTo(send.Slice(segment.ShardOffset, segment.Length));
        }

        Vector<T> gathered = _gradientGatherSendBuffer;
        if (WorldSize > 1)
        {
            long t0 = Stopwatch.GetTimestamp();
            gathered = Backend.AllGather(_gradientGatherSendBuffer);
            long t1 = Stopwatch.GetTimestamp();
            double gatherMs = (t1 - t0) * 1000.0 / Stopwatch.Frequency;
            _stepCommMilliseconds += gatherMs;
            _stepExposedCommMilliseconds += gatherMs;
        }

        var gpuEngine = AiDotNetEngine.Current as DirectGpuTensorEngine;
        ReadOnlySpan<T> flat = gathered.AsSpan();
        int offset = 0;
        for (int i = 0; i < uniqueParams.Length; i++)
        {
            int length = uniqueParams[i].Length;
            if (!reducer.ReceivedGradient(i))
            {
                gradients.Remove(uniqueParams[i]);
                offset += length;
                continue;
            }

            // A rank with no local samples this step (the tail of an uneven epoch) brings no gradient tensors, yet it
            // owns a shard of the reduced gradient: give every parameter a destination so that shard is not dropped.
            if (!gradients.TryGetValue(uniqueParams[i], out var grad) || grad is null || grad.Length != length)
            {
                grad = GetOrCreateGradientSlot(uniqueParams[i]);
                gradients[uniqueParams[i]] = grad;
            }

            PrepareTensorForFullHostOverwrite(grad, gpuEngine);
            flat.Slice(offset, length).CopyTo(grad.AsWritableSpan());
            grad.IncrementVersion();

            offset += length;
        }
    }

    /// <summary>
    /// The clip a step over full (replicated) reduced gradients applies at the maximum norm, in place of the
    /// coordinator's own global-norm clip. A network sets it to its own clip, so a data-parallel step clips the reduced
    /// gradients exactly as the same network's one-process step clips its gradients (the same norm in the same order),
    /// and the pre-clip norm is recorded for the step's reported gradient norm. It returns false when it does not take
    /// the clip; the coordinator's own global-norm clip runs then.
    /// </summary>
    internal Func<IReadOnlyList<Tensor<T>>, Dictionary<Tensor<T>, Tensor<T>>, double, bool>? ReducedGradientClip { get; set; }

    private void ClipReducedGradients(
        IReadOnlyList<Tensor<T>> trainableParameters,
        Tensor<T>[] uniqueParams,
        Dictionary<Tensor<T>, Tensor<T>> gradients,
        double maxNorm)
    {
        if (ReducedGradientClip is { } clip && clip(trainableParameters, gradients, maxNorm))
        {
            return;
        }

        ClipGradientsByGlobalNorm(uniqueParams, gradients, maxNorm);
    }

    private static void ClipGradientsByGlobalNorm(
        Tensor<T>[] uniqueParams,
        Dictionary<Tensor<T>, Tensor<T>> gradients,
        double maxNorm)
    {
        if (maxNorm <= 0.0 || double.IsNaN(maxNorm) || double.IsInfinity(maxNorm))
        {
            return;
        }

        double totalNormSq = 0.0;
        for (int i = 0; i < uniqueParams.Length; i++)
        {
            if (gradients.TryGetValue(uniqueParams[i], out var grad) && grad is not null && grad.Length > 0)
            {
                totalNormSq += ComputeSumOfSquares(grad);
            }
        }

        if (double.IsNaN(totalNormSq) || double.IsInfinity(totalNormSq) || totalNormSq <= 0.0)
        {
            return;
        }

        double globalNorm = Math.Sqrt(totalNormSq);
        if (double.IsNaN(globalNorm) || double.IsInfinity(globalNorm) || globalNorm <= maxNorm)
        {
            return;
        }

        double clipScale = maxNorm / (globalNorm + 1e-6);
        for (int i = 0; i < uniqueParams.Length; i++)
        {
            if (gradients.TryGetValue(uniqueParams[i], out var grad) && grad is not null && grad.Length > 0)
            {
                ScaleTensorInPlace(grad, clipScale);
            }
        }
    }

    private static double ComputeSumOfSquares(Tensor<T> tensor)
    {
        if ((object)tensor is Tensor<float> tf)
        {
            ReadOnlySpan<float> span = tf.AsSpan();
#if !AIDN_LEGACY_TFM
            float sumF = TensorPrimitives.SumOfSquares(span);
            if (!float.IsInfinity(sumF))
            {
                return sumF;
            }
#endif
            return ComputeSumOfSquaresFloatWideSimd(span);
        }

        if ((object)tensor is Tensor<double> td)
        {
            ReadOnlySpan<double> span = td.AsSpan();
#if !AIDN_LEGACY_TFM
            return TensorPrimitives.SumOfSquares(span);
#else
            return ComputeSumOfSquaresDoubleSimdLegacy(span);
#endif
        }

        return ComputeSumOfSquaresGeneric(tensor.AsSpan());
    }

    private static double ComputeSumOfSquaresFloatWideSimd(ReadOnlySpan<float> span)
    {
        int length = span.Length;
        int i = 0;
        double sum = 0.0;
        if (System.Numerics.Vector.IsHardwareAccelerated && length >= System.Numerics.Vector<float>.Count)
        {
            int width = System.Numerics.Vector<float>.Count;
            int simdLen = length - (length % width);
            var vecs = MemoryMarshal.Cast<float, System.Numerics.Vector<float>>(span.Slice(0, simdLen));
            var accLo = System.Numerics.Vector<double>.Zero;
            var accHi = System.Numerics.Vector<double>.Zero;
            for (int v = 0; v < vecs.Length; v++)
            {
                System.Numerics.Vector.Widen(vecs[v], out var lo, out var hi);
                accLo += lo * lo;
                accHi += hi * hi;
            }

            var totalVec = accLo + accHi;
            sum += System.Numerics.Vector.Dot(totalVec, System.Numerics.Vector<double>.One);
            i = simdLen;
        }

        for (; i < length; i++)
        {
            double val = span[i];
            sum += val * val;
        }

        return sum;
    }

#if AIDN_LEGACY_TFM
    private static double ComputeSumOfSquaresDoubleSimdLegacy(ReadOnlySpan<double> span)
    {
        int length = span.Length;
        int i = 0;
        double sum = 0.0;
        if (System.Numerics.Vector.IsHardwareAccelerated && length >= System.Numerics.Vector<double>.Count)
        {
            int width = System.Numerics.Vector<double>.Count;
            int simdLen = length - (length % width);
            var vecs = MemoryMarshal.Cast<double, System.Numerics.Vector<double>>(span.Slice(0, simdLen));
            var acc = System.Numerics.Vector<double>.Zero;
            for (int v = 0; v < vecs.Length; v++)
            {
                var dv = vecs[v];
                acc += dv * dv;
            }

            sum += System.Numerics.Vector.Dot(acc, System.Numerics.Vector<double>.One);
            i = simdLen;
        }

        for (; i < length; i++)
        {
            double val = span[i];
            sum += val * val;
        }

        return sum;
    }
#endif

    [AiDotNet.Attributes.ScalarKernel("Generic T L2 norm sum-of-squares fallback after float and double fast paths.")]
    private static double ComputeSumOfSquaresGeneric(ReadOnlySpan<T> span)
    {
        double sum = 0.0;
        for (int i = 0; i < span.Length; i++)
        {
            double v = NumOps.ToDouble(span[i]);
            sum += v * v;
        }

        return sum;
    }

    private static bool IsZeroDouble(double value) => !(Math.Abs(value) > 0.0);

    private static bool IsUnitDouble(double value) => !(value < 1.0 || value > 1.0);

    private static bool IsUnitFloat(float value) => !(value < 1.0f || value > 1.0f);

    private static void ScaleTensorInPlace(Tensor<T> tensor, double scale)
    {
        if (tensor.Length == 0 || IsUnitDouble(scale))
        {
            return;
        }

        if ((object)tensor is Tensor<float> tf)
        {
            float factor = (float)scale;
            Span<float> span = tf.AsWritableSpan();
#if !AIDN_LEGACY_TFM
            TensorPrimitives.Multiply(span, factor, span);
#else
            ScaleFloatSimdLegacy(span, factor);
#endif
        }
        else if ((object)tensor is Tensor<double> td)
        {
            Span<double> span = td.AsWritableSpan();
#if !AIDN_LEGACY_TFM
            TensorPrimitives.Multiply(span, scale, span);
#else
            ScaleDoubleSimdLegacy(span, scale);
#endif
        }
        else
        {
            ScaleSpanGenericInPlace(tensor.AsWritableSpan(), scale);
        }

        tensor.IncrementVersion();
        if (AiDotNetEngine.Current is DirectGpuTensorEngine gpuEngine)
        {
            gpuEngine.InvalidateResidentWeightBuffer(tensor);
        }
    }

#if AIDN_LEGACY_TFM
    private static void ScaleFloatSimdLegacy(Span<float> span, float factor)
    {
        int length = span.Length;
        int i = 0;
        if (System.Numerics.Vector.IsHardwareAccelerated && length >= System.Numerics.Vector<float>.Count)
        {
            int width = System.Numerics.Vector<float>.Count;
            int simdLen = length - (length % width);
            var factorVec = new System.Numerics.Vector<float>(factor);
            var vecs = MemoryMarshal.Cast<float, System.Numerics.Vector<float>>(span.Slice(0, simdLen));
            for (int v = 0; v < vecs.Length; v++)
            {
                vecs[v] *= factorVec;
            }

            i = simdLen;
        }

        for (; i < length; i++)
        {
            span[i] *= factor;
        }
    }

    private static void ScaleDoubleSimdLegacy(Span<double> span, double factor)
    {
        int length = span.Length;
        int i = 0;
        if (System.Numerics.Vector.IsHardwareAccelerated && length >= System.Numerics.Vector<double>.Count)
        {
            int width = System.Numerics.Vector<double>.Count;
            int simdLen = length - (length % width);
            var factorVec = new System.Numerics.Vector<double>(factor);
            var vecs = MemoryMarshal.Cast<double, System.Numerics.Vector<double>>(span.Slice(0, simdLen));
            for (int v = 0; v < vecs.Length; v++)
            {
                vecs[v] *= factorVec;
            }

            i = simdLen;
        }

        for (; i < length; i++)
        {
            span[i] *= factor;
        }
    }
#endif

    [AiDotNet.Attributes.ScalarKernel("Generic T in-place gradient scaling fallback after float and double fast paths.")]
    private static void ScaleSpanGenericInPlace(Span<T> span, double scale)
    {
        T factor = NumOps.FromDouble(scale);
        for (int i = 0; i < span.Length; i++)
        {
            span[i] = NumOps.Multiply(span[i], factor);
        }
    }

    private static bool UnscaleAndDetectOverflow(Tensor<T> tensor, double invScale)
    {
        bool overflow;
        if ((object)tensor is Tensor<float> tf)
        {
            float factor = (float)invScale;
            Span<float> span = tf.AsWritableSpan();
            if (!IsUnitFloat(factor))
            {
#if !AIDN_LEGACY_TFM
                TensorPrimitives.Multiply(span, factor, span);
#else
                ScaleFloatSimdLegacy(span, factor);
#endif
            }

            overflow = ContainsNonFiniteFloatSimd(span);
        }
        else if ((object)tensor is Tensor<double> td)
        {
            Span<double> span = td.AsWritableSpan();
            if (!IsUnitDouble(invScale))
            {
#if !AIDN_LEGACY_TFM
                TensorPrimitives.Multiply(span, invScale, span);
#else
                ScaleDoubleSimdLegacy(span, invScale);
#endif
            }

            overflow = ContainsNonFiniteDoubleSimd(span);
        }
        else
        {
            overflow = UnscaleAndDetectOverflowGeneric(tensor.AsWritableSpan(), invScale);
        }

        tensor.IncrementVersion();
        if (AiDotNetEngine.Current is DirectGpuTensorEngine gpuEngine)
        {
            gpuEngine.InvalidateResidentWeightBuffer(tensor);
        }

        return overflow;
    }

    private static bool ContainsNonFiniteFloatSimd(ReadOnlySpan<float> span)
    {
        ReadOnlySpan<int> bits = MemoryMarshal.Cast<float, int>(span);
        int length = bits.Length;
        int i = 0;
        const int expMaskScalar = 0x7F800000;
        if (System.Numerics.Vector.IsHardwareAccelerated && length >= System.Numerics.Vector<int>.Count)
        {
            int width = System.Numerics.Vector<int>.Count;
            int simdLen = length - (length % width);
            var expMask = new System.Numerics.Vector<int>(expMaskScalar);
            var vecs = MemoryMarshal.Cast<int, System.Numerics.Vector<int>>(bits.Slice(0, simdLen));
            for (int v = 0; v < vecs.Length; v++)
            {
                if (System.Numerics.Vector.EqualsAny(vecs[v] & expMask, expMask))
                {
                    return true;
                }
            }

            i = simdLen;
        }

        for (; i < length; i++)
        {
            if ((bits[i] & expMaskScalar) == expMaskScalar)
            {
                return true;
            }
        }

        return false;
    }

    private static bool ContainsNonFiniteDoubleSimd(ReadOnlySpan<double> span)
    {
        ReadOnlySpan<long> bits = MemoryMarshal.Cast<double, long>(span);
        int length = bits.Length;
        int i = 0;
        const long expMaskScalar = 0x7FF0000000000000L;
        if (System.Numerics.Vector.IsHardwareAccelerated && length >= System.Numerics.Vector<long>.Count)
        {
            int width = System.Numerics.Vector<long>.Count;
            int simdLen = length - (length % width);
            var expMask = new System.Numerics.Vector<long>(expMaskScalar);
            var vecs = MemoryMarshal.Cast<long, System.Numerics.Vector<long>>(bits.Slice(0, simdLen));
            for (int v = 0; v < vecs.Length; v++)
            {
                if (System.Numerics.Vector.EqualsAny(vecs[v] & expMask, expMask))
                {
                    return true;
                }
            }

            i = simdLen;
        }

        for (; i < length; i++)
        {
            if ((bits[i] & expMaskScalar) == expMaskScalar)
            {
                return true;
            }
        }

        return false;
    }

    [AiDotNet.Attributes.ScalarKernel("Generic T mixed-precision unscale and NaN/Inf overflow detection fallback.")]
    private static bool UnscaleAndDetectOverflowGeneric(Span<T> span, double invScale)
    {
        T factor = NumOps.FromDouble(invScale);
        bool overflow = false;
        for (int i = 0; i < span.Length; i++)
        {
            T unscaled = NumOps.Multiply(span[i], factor);
            span[i] = unscaled;
            if (!overflow && (NumOps.IsNaN(unscaled) || NumOps.IsInfinity(unscaled)))
            {
                overflow = true;
            }
        }

        return overflow;
    }

    private GradientBucketReducer<T> EnsureReducer(IReadOnlyList<Tensor<T>> trainableParameters)
    {
        if (_reducer is { } existing &&
            existing.MatchesConfiguration(
                trainableParameters,
                GradientBucketSizeBytes,
                OverlapCommunication,
                UseReduceScatter))
        {
            existing.GradientSlotProvider ??= GetOrCreateGradientSlot;
            return existing;
        }

        _reducer?.Dispose();
        var created = new GradientBucketReducer<T>(
            Backend,
            trainableParameters,
            GradientBucketSizeBytes,
            OverlapCommunication,
            UseReduceScatter)
        {
            GradientSlotProvider = GetOrCreateGradientSlot
        };
        _reducer = created;
        return created;
    }

    private void ReleaseOwnedSegments()
    {
        if (_ownedSegments is not { } segments) return;
        _ownedSegments = null;
        _ownedSegmentValues = null;
        _segmentGradients = null;
        _shardNorms = null;
        _lastShardedParamsRef = null;
        foreach (var segment in segments)
        {
            if (_persistentGradBuffers is not null
                && (object)segment.Value is Tensor<float> key
                && _persistentGradBuffers.TryGetValue(key, out var binding))
            {
                _persistentGradBuffers.Remove(key);
                DetachAndDisposeGpuBinding(binding.Buffer, binding.BoundTensor);
            }

            DisposeInternalCoordinatorTensor(segment.Value, invalidateResidentWeight: true);
            DisposeInternalCoordinatorTensor(segment.Gradient, invalidateResidentWeight: false);
        }
    }

    private static void DisposeInternalCoordinatorTensor(Tensor<T>? tensor, bool invalidateResidentWeight)
    {
        if (tensor is null)
        {
            return;
        }

        if (tensor.GetBackingArrayForCacheLookupUnsafe() is { } backing)
        {
            AiDotNet.Tensors.Helpers.HostSync.Remove(backing);
        }

        AiDotNet.Tensors.Helpers.HostSync.Remove(tensor.DataVector);
        if (invalidateResidentWeight)
        {
            (AiDotNetEngine.Current as DirectGpuTensorEngine)?.InvalidateResidentWeightBuffer(tensor);
        }

        tensor.Dispose();
    }

    /// <summary>
    /// The segments of <c>[shardStart, shardStart + shardLength)</c> of the concatenated parameters, one per parameter
    /// it touches. They are kept while the layout stays the same, because the optimizer's state is keyed by them.
    /// </summary>
    private OwnedSegment[] EnsureOwnedSegments(Tensor<T>[] uniqueParams, int shardStart, int shardLength)
    {
        var layout = new List<(int ParameterIndex, int ParameterOffset, int ShardOffset, int Length)>();
        int shardEnd = shardStart + Math.Max(0, shardLength);
        int parameterStart = 0;
        for (int i = 0; i < uniqueParams.Length && parameterStart < shardEnd; i++)
        {
            int parameterEnd = parameterStart + uniqueParams[i].Length;
            int from = Math.Max(parameterStart, shardStart);
            int to = Math.Min(parameterEnd, shardEnd);
            if (to > from) layout.Add((i, from - parameterStart, from - shardStart, to - from));
            parameterStart = parameterEnd;
        }

        if (_ownedSegments is { } existing && existing.Length == layout.Count)
        {
            bool same = true;
            for (int s = 0; s < existing.Length && same; s++)
            {
                same = (existing[s].ParameterIndex, existing[s].ParameterOffset, existing[s].ShardOffset, existing[s].Length)
                    == layout[s];
            }

            if (same) return existing;
        }

        ReleaseOwnedSegments();
        var created = new OwnedSegment[layout.Count];
        for (int s = 0; s < created.Length; s++)
        {
            created[s] = new OwnedSegment(
                layout[s].ParameterIndex, layout[s].ParameterOffset, layout[s].ShardOffset, layout[s].Length);
        }

        _ownedSegments = created;
        return created;
    }

    // One list instance per layout: the optimizer's step keys its index fast path on it.
    private Tensor<T>[] OwnedSegmentValues(OwnedSegment[] segments)
        => _ownedSegmentValues ??= Array.ConvertAll(segments, segment => segment.Value);

    private ShardedParameterNorms<T> EnsureShardNorms(Tensor<T>[] uniqueParams, OwnedSegment[] segments, int shardSize)
    {
        if (_shardNorms is { } cached && ReferenceEquals(cached.Parameters, uniqueParams) && ReferenceEquals(cached.Segments, segments))
            return cached.Norms;

        var norms = new ShardedParameterNorms<T>(Backend, uniqueParams, shardSize);
        foreach (var segment in segments) norms.AddSegment(segment.Value, segment.ParameterIndex);
        _shardNorms = (uniqueParams, segments, norms);
        return norms;
    }

    private void CopyOwnedSegmentsToVector(OwnedSegment[] segments, Vector<T> destination)
    {
        foreach (var segment in segments) CopySegmentToVector(segment.Value, segment.ShardOffset, segment.Length, destination);
    }

    private void CopySegmentToVector(Tensor<T> value, int destinationOffset, int length, Vector<T> destination)
    {
        if (typeof(T) == typeof(float) &&
            (object)value is Tensor<float> pf &&
            (object)destination is Vector<float> dstFloat &&
            pf.HasPendingGpuData &&
            pf._gpuBuffer is { } shardBuf &&
            shardBuf.Handle != IntPtr.Zero &&
            pf._gpuBackend is { } gpuBack &&
            pf._gpuBufferVersion == pf.GpuCacheVersion)
        {
            int srcOffset = pf._storageOffset;
            int required = Math.Max(srcOffset + length, shardBuf.Size);
            lock (_slotSync)
            {
                if (_slotDownloadScratch is null || _slotDownloadScratch.Length < required)
                {
                    _slotDownloadScratch = new float[required];
                }

                gpuBack.DownloadBuffer(shardBuf, _slotDownloadScratch);
                _slotDownloadScratch.AsSpan(srcOffset, length).CopyTo(dstFloat.AsWritableSpan().Slice(destinationOffset, length));
            }

            return;
        }

        value.AsSpan().Slice(0, length).CopyTo(destination.AsWritableSpan().Slice(destinationOffset, length));
    }

    private bool IsShardedParameterSliceUpToDate(Tensor<T>[] uniqueParams, int shardStart, int shardLength)
    {
        if (!ReferenceEquals(_lastShardedParamsRef, uniqueParams) ||
            _lastShardedParamVersions is null ||
            _lastShardedParamGpuVersions is null ||
            _lastShardedParamVersions.Length != uniqueParams.Length ||
            _lastShardedParamGpuVersions.Length != uniqueParams.Length ||
            _lastShardedStart != shardStart ||
            _lastShardedLength != shardLength)
        {
            return false;
        }

        for (int i = 0; i < uniqueParams.Length; i++)
        {
            var p = uniqueParams[i];
            if (p.Version != _lastShardedParamVersions[i] ||
                p.GpuCacheVersion != _lastShardedParamGpuVersions[i])
            {
                return false;
            }
        }

        return true;
    }

    private void RecordShardedParameterVersions(Tensor<T>[] uniqueParams, int shardStart, int shardLength)
    {
        if (_lastShardedParamVersions is null || _lastShardedParamVersions.Length != uniqueParams.Length)
        {
            _lastShardedParamVersions = new int[uniqueParams.Length];
        }

        if (_lastShardedParamGpuVersions is null || _lastShardedParamGpuVersions.Length != uniqueParams.Length)
        {
            _lastShardedParamGpuVersions = new int[uniqueParams.Length];
        }

        for (int i = 0; i < uniqueParams.Length; i++)
        {
            var p = uniqueParams[i];
            _lastShardedParamVersions[i] = p.Version;
            _lastShardedParamGpuVersions[i] = p.GpuCacheVersion;
        }

        _lastShardedParamsRef = uniqueParams;
        _lastShardedStart = shardStart;
        _lastShardedLength = shardLength;
    }

    private static void EnsureOwnedParamShardGpuResident(Tensor<T> ownedParamShard)
    {
        if (typeof(T) != typeof(float) ||
            AiDotNetEngine.Current is not DirectGpuTensorEngine gpuEngine ||
            gpuEngine.GetBackend() is not { } gpuBackend)
        {
            return;
        }

        var pf = (Tensor<float>)(object)ownedParamShard;
        if (!pf.IsContiguous || pf._storageOffset != 0 || pf._storage.Length != pf.Length)
        {
            return;
        }

        if (pf.HasPendingGpuData || gpuEngine.IsDeviceAuthoritative(pf))
        {
            return;
        }

        if (pf._gpuBuffer is { } existingBuf &&
            existingBuf.Handle != IntPtr.Zero &&
            ReferenceEquals(pf._gpuBackend, gpuBackend) &&
            pf.GetLiveBackingArrayOrNull() is { } hostArr &&
            hostArr.Length <= existingBuf.Size)
        {
            gpuBackend.UploadBufferInPlace(hostArr, existingBuf);
            gpuEngine.CommitParameterUpdatedOnDevice(pf, existingBuf, gpuBackend, syncPoint: null);
            return;
        }

        if (gpuEngine.AcquireParameterBuffer(pf, out _) is { } acquiredBuf)
        {
            gpuEngine.CommitParameterUpdatedOnDevice(pf, acquiredBuf, gpuBackend, syncPoint: null);
        }
    }

    private void BindHostSynchronizedGpuGradient(
        DirectGpuTensorEngine gpuEngine,
        IDirectGpuBackend gpuBackend,
        Tensor<float> keyOwner,
        Tensor<float> gradFloat)
    {
        if (_gpuBufferBackend is { } existingBackend && !ReferenceEquals(existingBackend, gpuBackend))
        {
            ReleasePersistentGpuBuffers();
        }

        _gpuBufferBackend = gpuBackend;

        if (gradFloat.TryGetGpuBuffer() is not null &&
            ReferenceEquals(gradFloat._gpuBackend, gpuBackend) &&
            gradFloat._gpuBufferVersion == gradFloat.GpuCacheVersion)
        {
            return;
        }

        if (!gradFloat.IsContiguous ||
            gradFloat._storageOffset != 0 ||
            gradFloat._storage.Length != gradFloat.Length ||
            gradFloat.HasPendingGpuData ||
            gradFloat.GetLiveBackingArrayOrNull() is not { } hostArr ||
            hostArr.Length != gradFloat.Length)
        {
            return;
        }

        IGpuBuffer persistentBuf;
        _persistentGradBuffers ??= new Dictionary<Tensor<float>, (IGpuBuffer Buffer, Tensor<float> BoundTensor)>(
            TensorReferenceComparer<Tensor<float>>.Instance);

        if (_persistentGradBuffers.TryGetValue(keyOwner, out var existingEntry) &&
            existingEntry.Buffer.Handle != IntPtr.Zero &&
            existingEntry.Buffer.Size == gradFloat.Length)
        {
            persistentBuf = existingEntry.Buffer;
        }
        else
        {
            if (existingEntry.Buffer is not null)
            {
                DetachAndDisposeGpuBinding(existingEntry.Buffer, existingEntry.BoundTensor);
            }

            persistentBuf = gpuBackend.AllocateBuffer(gradFloat.Length);
        }

        _persistentGradBuffers[keyOwner] = (persistentBuf, gradFloat);

        gpuBackend.UploadBufferInPlace(hostArr, persistentBuf);
        gpuEngine.BindResidentBuffer(gradFloat, persistentBuf, gpuBackend);

        // Both hostArr and persistentBuf hold the identical reduced gradient; clear the pending D2H flag
        // armed by BindResidentBuffer while preserving ResidentHostMirror metadata so host reads (such as
        // GlobalGradientSquaredNorm or PublishParameterGradients) do not re-download 50 MB over PCIe.
        AiDotNet.Tensors.Helpers.HostSync.Remove(hostArr);
        gradFloat.Device = AiDotNet.Tensors.TensorDevice.CPU;
    }

    private static void DetachAndDisposeGpuBinding(IGpuBuffer buffer, Tensor<float>? boundTensor)
    {
        if (boundTensor is not null)
        {
            if (boundTensor.GetBackingArrayForCacheLookupUnsafe() is { } backing)
            {
                AiDotNet.Tensors.Helpers.HostSync.Remove(backing);
            }

            AiDotNet.Tensors.Helpers.HostSync.Remove(boundTensor.DataVector);
            if (ReferenceEquals(boundTensor._gpuBuffer, buffer))
            {
                boundTensor._gpuBuffer = null;
                boundTensor._ownsGpuBuffer = false;
                boundTensor._gpuBackend = null;
                boundTensor._gpuBufferVersion = -1;
                boundTensor.Device = AiDotNet.Tensors.TensorDevice.CPU;
            }
        }

        if (buffer.Handle != IntPtr.Zero)
        {
            buffer.Dispose();
        }
    }

    private void ReleasePersistentGpuBuffers()
    {
        if (_persistentGradBuffers is not null)
        {
            foreach (var kvp in _persistentGradBuffers)
            {
                DetachAndDisposeGpuBinding(kvp.Value.Buffer, kvp.Value.BoundTensor);
            }

            _persistentGradBuffers.Clear();
            _persistentGradBuffers = null;
        }

        _gpuBufferBackend = null;
    }

    private static void PrepareTensorForFullHostOverwrite(Tensor<T> tensor, DirectGpuTensorEngine? gpuEngine)
    {
        if (tensor._storageOffset == 0 && tensor._storage.Length == tensor.Length)
        {
            if (tensor.GetBackingArrayForCacheLookupUnsafe() is { } backing)
            {
                AiDotNet.Tensors.Helpers.HostSync.Remove(backing);
            }

            AiDotNet.Tensors.Helpers.HostSync.Remove(tensor.DataVector);
        }

        gpuEngine?.InvalidateResidentWeightBuffer(tensor);
    }

    private static void PackParameterSlice(Tensor<T> parameter, OwnedSegment segment)
    {
        var destination = segment.Value;
        if (destination._storageOffset == 0 && destination._storage.Length == destination.Length)
        {
            if (destination.GetBackingArrayForCacheLookupUnsafe() is { } shardBacking)
            {
                AiDotNet.Tensors.Helpers.HostSync.Remove(shardBacking);
            }

            AiDotNet.Tensors.Helpers.HostSync.Remove(destination.DataVector);
            destination.Device = AiDotNet.Tensors.TensorDevice.CPU;
        }

        parameter.AsSpan().Slice(segment.ParameterOffset, segment.Length).CopyTo(destination.AsWritableSpan());
        destination.IncrementVersion();
        if (typeof(T) != typeof(float) && AiDotNetEngine.Current is DirectGpuTensorEngine gpuEngine)
        {
            gpuEngine.InvalidateResidentWeightBuffer(destination);
        }
    }

    private static void PackGradientSlice(Tensor<T> gradient, OwnedSegment segment)
    {
        PrepareTensorForFullHostOverwrite(segment.Gradient, AiDotNetEngine.Current as DirectGpuTensorEngine);
        gradient.AsSpan().Slice(segment.ParameterOffset, segment.Length).CopyTo(segment.Gradient.AsWritableSpan());
        segment.Gradient.IncrementVersion();
    }

    private static void UnpackVectorIntoParameters(
        ReadOnlySpan<T> flatSource,
        Tensor<T>[] uniqueParams,
        bool preserveGpuWeightBuffers)
    {
        var gpuEngine = AiDotNetEngine.Current as DirectGpuTensorEngine;
        var gpuBackend = typeof(T) == typeof(float) ? gpuEngine?.GetBackend() : null;
        int offset = 0;
        for (int i = 0; i < uniqueParams.Length; i++)
        {
            var param = uniqueParams[i];
            int len = param.Length;

            if (gpuEngine is not null &&
                gpuBackend is not null &&
                (object)param is Tensor<float> pf &&
                pf.IsContiguous &&
                pf._storageOffset == 0 &&
                pf._storage.Length == pf.Length &&
                !DirectGpuTensorEngine.IsFlatParameterView(pf))
            {
                IGpuBuffer? existingPBuf = pf._gpuBuffer is { } b && b.Handle != IntPtr.Zero && ReferenceEquals(pf._gpuBackend, gpuBackend)
                    ? b
                    : (preserveGpuWeightBuffers ? gpuEngine.AcquireParameterBuffer(pf, out _) : null);

                if (pf.GetBackingArrayForCacheLookupUnsafe() is { } pArr)
                {
                    AiDotNet.Tensors.Helpers.HostSync.Remove(pArr);
                }

                AiDotNet.Tensors.Helpers.HostSync.Remove(pf.DataVector);
                pf.Device = AiDotNet.Tensors.TensorDevice.CPU;

                flatSource.Slice(offset, len).CopyTo(param.AsWritableSpan());

                if (existingPBuf is not null &&
                    existingPBuf.Handle != IntPtr.Zero &&
                    pf.GetLiveBackingArrayOrNull() is { } pHostArr &&
                    pHostArr.Length <= existingPBuf.Size)
                {
                    gpuBackend.UploadBufferInPlace(pHostArr, existingPBuf);
                    gpuEngine.CommitParameterUpdatedOnDevice(pf, existingPBuf, gpuBackend, syncPoint: null);
                    offset += len;
                    continue;
                }
            }

            PrepareTensorForFullHostOverwrite(param, gpuEngine);
            flatSource.Slice(offset, len).CopyTo(param.AsWritableSpan());
            param.IncrementVersion();
            offset += len;
        }
    }

    private Tensor<T>[] GetOrDeduplicateParameters(IReadOnlyList<Tensor<T>> parameters, out int totalElements)
    {
        var cachedInputs = _cachedInputParameters;
        var cachedUnique = _cachedUniqueParameters;
        var cachedLengths = _cachedUniqueParameterLengths;
        if (cachedInputs is not null &&
            cachedUnique is not null &&
            cachedLengths is not null &&
            parameters.Count == cachedInputs.Length)
        {
            bool match = true;
            for (int i = 0; i < cachedInputs.Length; i++)
            {
                if (!ReferenceEquals(parameters[i], cachedInputs[i]))
                {
                    match = false;
                    break;
                }
            }

            if (match)
            {
                for (int u = 0; u < cachedUnique.Length; u++)
                {
                    if (cachedUnique[u].Length != cachedLengths[u])
                    {
                        match = false;
                        break;
                    }
                }

                if (match)
                {
                    totalElements = _cachedTotalElements;
                    return cachedUnique;
                }
            }
        }

        var unique = DeduplicateParameters(parameters, out totalElements);
        var inputSnapshot = new Tensor<T>?[parameters.Count];
        for (int i = 0; i < parameters.Count; i++)
        {
            inputSnapshot[i] = parameters[i];
        }

        var uniqueLengths = new int[unique.Length];
        for (int u = 0; u < unique.Length; u++)
        {
            uniqueLengths[u] = unique[u].Length;
        }

        _cachedInputParameters = inputSnapshot;
        _cachedUniqueParameters = unique;
        _cachedUniqueParameterLengths = uniqueLengths;
        _cachedTotalElements = totalElements;
        return unique;
    }

    private static Tensor<T>[] DeduplicateParameters(IReadOnlyList<Tensor<T>> parameters, out int totalElements)
    {
        var seen = new HashSet<Tensor<T>>(TensorReferenceComparer<Tensor<T>>.Instance);
        var unique = new List<Tensor<T>>(parameters.Count);
        long sum = 0;
        for (int i = 0; i < parameters.Count; i++)
        {
            var p = parameters[i];
            if (p is not null && p.Length > 0 && seen.Add(p))
            {
                unique.Add(p);
                sum = checked(sum + p.Length);
            }
        }

        if (sum > int.MaxValue)
        {
            throw new OverflowException(
                $"Total trainable parameter element count ({sum}) exceeds single-vector indexing capacity ({int.MaxValue}).");
        }

        totalElements = (int)sum;
        return unique.ToArray();
    }

    private static bool MatchesSnapshot(Tensor<T>[]? snapshot, Tensor<T>[] current)
    {
        if (snapshot is null || snapshot.Length != current.Length)
        {
            return false;
        }

        if (ReferenceEquals(snapshot, current))
        {
            return true;
        }

        for (int i = 0; i < snapshot.Length; i++)
        {
            if (!ReferenceEquals(snapshot[i], current[i]) || snapshot[i].Length != current[i].Length)
            {
                return false;
            }
        }

        return true;
    }

    private static IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? UnwrapGradientOptimizer(
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer)
    {
        var current = optimizer;
        while (current is IShardedOptimizer<T, Tensor<T>, Tensor<T>> sharded &&
               sharded.WrappedOptimizer is IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> inner)
        {
            current = inner;
        }

        return current;
    }

    private void EnsureBackendInitialized()
    {
        if (!Backend.IsInitialized)
        {
            Backend.Initialize();
        }
    }

    private void FinalizeStepDiagnostics()
    {
        long endTimestamp = Stopwatch.GetTimestamp();
        double totalMs = _stepStartTimestamp > 0L
            ? (endTimestamp - _stepStartTimestamp) * 1000.0 / Stopwatch.Frequency
            : 0.0;

        LastStepTotalMilliseconds = totalMs;
        LastStepCommunicationMilliseconds = _stepCommMilliseconds;
        LastStepExposedCommunicationMilliseconds = _stepExposedCommMilliseconds;
        LastStepCommunicationShare = totalMs > 0.0 ? _stepCommMilliseconds / totalMs : 0.0;

        _stepStartTimestamp = 0L;
        _stepMetadataRecorded = false;
        _backwardStepBegun = false;
    }

    private void ThrowIfDisposed()
    {
        if (_disposed)
        {
            throw new ObjectDisposedException(nameof(DistributedTapeCoordinator<T>));
        }
    }

    /// <summary>
    /// Disposes owned bucket reducer buffers and releases temporary shard resources.
    /// </summary>
    public void Dispose()
    {
        if (_disposed)
        {
            return;
        }

        _disposed = true;
        _reducer?.Dispose();
        _reducer = null;
        ReleasePersistentGpuBuffers();
        lock (_slotSync)
        {
            foreach (var kvp in _persistentGradSlots)
            {
                DisposeInternalCoordinatorTensor(kvp.Value, invalidateResidentWeight: true);
            }

            _persistentGradSlots.Clear();
            _slotDownloadScratch = null;
        }

        ReleaseOwnedSegments();
        _lastShardedParamsRef = null;
        _lastShardedParamVersions = null;
        _lastShardedParamGpuVersions = null;
        _cachedInputParameters = null;
        _cachedUniqueParameters = null;
        _cachedUniqueParameterLengths = null;
        _gatherSendBuffer = null;
        _gradientGatherSendBuffer = null;
        _syncedParamSnapshot = null;
    }
}
