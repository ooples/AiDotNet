using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Compilation;

namespace AiDotNet.ComputerVision.Segmentation.PointCloud;

/// <summary>
/// Everything one training forward of the backbone takes from the host, computed before the step: the levels' geometry
/// (which depends only on the coordinates and this step's order shuffles) and the drop-path masks.
/// </summary>
/// <remarks>
/// <see cref="PointTransformerV3Encoder{T}.Stage"/> draws from the backbone's generator in the order the eager forward
/// does, so a compiled step consumes the draws the eager step would.
/// </remarks>
internal sealed class StagedPointCloud<T>
{
    internal StagedPointCloud(List<PointCloudLevel<T>> levels, PointCloudBlockDraws[][] encoderDraws,
        PointCloudBlockDraws[][] decoderDraws, int[]? voxelInverse, int points)
    {
        Levels = levels;
        EncoderDraws = encoderDraws;
        DecoderDraws = decoderDraws;
        VoxelInverse = voxelInverse;
        Points = points;
    }

    /// <summary>The levels, finest first; only the finest one's features are set.</summary>
    internal List<PointCloudLevel<T>> Levels { get; }

    internal PointCloudBlockDraws[][] EncoderDraws { get; }

    internal PointCloudBlockDraws[][] DecoderDraws { get; }

    /// <summary>The voxel of every input point, or null when each point is its own.</summary>
    internal int[]? VoxelInverse { get; }

    /// <summary>Input points of the whole batch.</summary>
    internal int Points { get; }

    internal int BatchCount => Levels[0].BatchCount;

    /// <summary>Per level: its rows, then the rows of its largest cloud.</summary>
    internal int[] Sizes()
    {
        var sizes = new int[Levels.Count * 2];
        for (int s = 0; s < Levels.Count; s++)
        {
            var level = Levels[s];
            var perCloud = new int[level.BatchCount];
            foreach (int cloud in level.Batch) perCloud[cloud]++;
            sizes[s * 2] = level.Count;
            sizes[s * 2 + 1] = perCloud.Max();
        }

        return sizes;
    }

    /// <summary>The largest <see cref="Sizes"/> when a cloud has at most <paramref name="pointsPerCloud"/> points.</summary>
    internal int[] SizeLimits(int pointsPerCloud)
    {
        var limits = new int[Levels.Count * 2];
        for (int s = 0; s < Levels.Count; s++)
        {
            limits[s * 2] = (int)Math.Min(int.MaxValue, (long)pointsPerCloud * BatchCount);
            limits[s * 2 + 1] = pointsPerCloud;
        }

        return limits;
    }
}

/// <summary>One block's drop-path factors per row (0, or 1 / keep), or null where the block drops nothing.</summary>
internal sealed class PointCloudBlockDraws
{
    internal PointCloudBlockDraws(double[]? attention, double[]? mlp)
    {
        Attention = attention;
        Mlp = mlp;
    }

    internal double[]? Attention { get; }

    internal double[]? Mlp { get; }
}

/// <summary>
/// A <see cref="StagedPointCloud{T}"/> padded to fixed capacities, as the tensors a compiled plan reads. Every batch of
/// one bucket gives tensors of the same shapes in the same order, so one plan replays them all.
/// </summary>
/// <remarks>
/// Padded rows never reach a real one: gathers for real rows name only real rows or the appended zero row, padded
/// attention keys score far below every real key, pooling sends padded rows to a cell that is cut off, and batch
/// statistics weight them zero. Whatever a padded row holds therefore changes neither the result nor a gradient.
/// </remarks>
internal sealed class PaddedPointCloud<T>
{
    private readonly StagedPointCloud<T> _staged;
    private readonly int _pointCapacity;
    private readonly Dictionary<int, Tensor<int>> _pointRows = new();

    /// <param name="staged">The batch.</param>
    /// <param name="capacities">At least <see cref="StagedPointCloud{T}.Sizes"/>, from <paramref name="offset"/> on.</param>
    /// <param name="offset">Where this cloud's capacities start.</param>
    /// <param name="pointCapacity">Points per cloud that <see cref="PointRows"/> pads to; zero keeps the real count.</param>
    internal PaddedPointCloud(StagedPointCloud<T> staged, int[] capacities, int offset = 0, int pointCapacity = 0)
    {
        _staged = staged;
        _pointCapacity = pointCapacity;
        Levels = new PaddedPointCloudLevel<T>[staged.Levels.Count];
        for (int s = 0; s < Levels.Length; s++)
            Levels[s] = new PaddedPointCloudLevel<T>(staged.Levels[s], capacities[offset + s * 2],
                capacities[offset + s * 2 + 1], s == 0 ? 0 : Levels[s - 1].Rows);

        var finest = staged.Levels[0];
        Features = PointCloudLeaves.PadRows(finest.Features, Levels[0].Rows);
        if (finest.Mask is not null)
        {
            var masked = PointCloudLeaves.ReadDoubles(finest.Mask);
            var kept = new double[masked.Length];
            for (int i = 0; i < kept.Length; i++) kept[i] = 1.0 - masked[i];
            Mask = PointCloudLeaves.Column<T>(masked, Levels[0].Rows);
            Keep = PointCloudLeaves.Column<T>(kept, Levels[0].Rows);
        }

        EncoderDraws = Pad(staged.EncoderDraws);
        DecoderDraws = Pad(staged.DecoderDraws);
    }

    /// <summary>The levels, finest first.</summary>
    internal PaddedPointCloudLevel<T>[] Levels { get; }

    /// <summary>The finest level's input features, <c>[rows, channels]</c>.</summary>
    internal Tensor<T> Features { get; }

    /// <summary>1 at masked rows (Sonata), or null when nothing is masked.</summary>
    internal Tensor<T>? Mask { get; }

    /// <summary>1 at the rows <see cref="Mask"/> leaves alone.</summary>
    internal Tensor<T>? Keep { get; }

    internal (Tensor<T>? Attention, Tensor<T>? Mlp)[][] EncoderDraws { get; }

    internal (Tensor<T>? Attention, Tensor<T>? Mlp)[][] DecoderDraws { get; }

    /// <summary>For every input point, its row on level <paramref name="level"/>. A padded point takes row 0, a real one, so
    /// that what the head computes for it is finite; every loss gives it no weight.</summary>
    internal Tensor<int> PointRows(int level)
    {
        if (!_pointRows.TryGetValue(level, out var rows))
            _pointRows[level] = rows = PointCloudLeaves.Rows(
                PointCloudLeaves.PadPoints(RealPointRows(level), _staged.BatchCount, _pointCapacity, 1, 0));
        return rows;
    }

    /// <summary><see cref="PointRows"/> without padded points.</summary>
    internal int[] RealPointRows(int level)
    {
        var rows = new int[_staged.Points];
        for (int i = 0; i < rows.Length; i++) rows[i] = _staged.VoxelInverse is { } voxel ? voxel[i] : i;
        for (int s = 1; s <= level; s++)
        {
            var inverse = _staged.Levels[s].PoolingInverse
                ?? throw new InvalidOperationException("Missing pooling cluster map.");
            for (int i = 0; i < rows.Length; i++) rows[i] = inverse[rows[i]];
        }

        return rows;
    }

    private (Tensor<T>?, Tensor<T>?)[][] Pad(PointCloudBlockDraws[][] draws)
    {
        var padded = new (Tensor<T>?, Tensor<T>?)[draws.Length][];
        for (int s = 0; s < draws.Length; s++)
        {
            padded[s] = new (Tensor<T>?, Tensor<T>?)[draws[s].Length];
            for (int i = 0; i < draws[s].Length; i++)
            {
                var block = draws[s][i];
                padded[s][i] = (
                    block.Attention is null ? null : PointCloudLeaves.Column<T>(block.Attention, Levels[s].Rows),
                    block.Mlp is null ? null : PointCloudLeaves.Column<T>(block.Mlp, Levels[s].Rows));
            }
        }

        return padded;
    }
}

/// <summary>One level of a <see cref="PaddedPointCloud{T}"/>: the index and weight tensors its modules read.</summary>
internal sealed class PaddedPointCloudLevel<T>
{
    private readonly PointCloudLevel<T> _level;
    private readonly int _largestCloud;
    private readonly int _parentRows;
    private readonly Dictionary<int, Tensor<int>> _neighbours = new();
    private readonly Dictionary<int, Tensor<T>> _zeroRows = new();
    private readonly Dictionary<(int Order, int PatchSize, int Heads), PaddedPatches<T>> _patches = new();
    private Tensor<T>? _rowWeights;
    private Tensor<T>? _unbiasing;
    private Tensor<int>? _cells;
    private Tensor<int>? _parentCells;
    private Tensor<int>? _realRows;

    internal PaddedPointCloudLevel(PointCloudLevel<T> level, int rows, int largestCloud, int parentRows)
    {
        if (rows < level.Count) throw new ArgumentException("The capacity is below the level's row count.", nameof(rows));
        _level = level;
        Rows = rows;
        _largestCloud = largestCloud;
        _parentRows = parentRows;
    }

    /// <summary>Rows after padding; the first <see cref="Count"/> are real.</summary>
    internal int Rows { get; }

    internal int Count => _level.Count;

    /// <summary><c>[rows, 1]</c>: 1 / <see cref="Count"/> at real rows, 0 at padded ones.</summary>
    internal Tensor<T> RowWeights
    {
        get
        {
            if (_rowWeights is not null) return _rowWeights;
            var weights = new double[Count];
            for (int i = 0; i < weights.Length; i++) weights[i] = 1.0 / Count;
            return _rowWeights = PointCloudLeaves.Column<T>(weights, Rows);
        }
    }

    /// <summary><c>[1]</c>: n / (n - 1), which turns the batch's variance into the unbiased one.</summary>
    internal Tensor<T> Unbiasing => _unbiasing ??= PointCloudLeaves.Values<T>(
        new[] { Count > 1 ? Count / (Count - 1.0) : 1.0 }, new[] { 1 });

    /// <summary>
    /// The cell of every pooled row, for a source of the parent's rows followed by one zero row per cell and one more.
    /// Real rows go to their cell and padded ones to the extra last cell. A cell no real row reaches takes its zero row,
    /// so it holds 0 rather than the -infinity of an empty maximum.
    /// </summary>
    internal Tensor<int> Cells
    {
        get
        {
            if (_cells is not null) return _cells;
            var inverse = PoolingInverse;
            var cells = new int[_parentRows + Rows + 1];
            for (int i = 0; i < _parentRows; i++) cells[i] = i < inverse.Length ? inverse[i] : Rows;
            for (int j = 0; j <= Rows; j++) cells[_parentRows + j] = j < Count ? Rows : j;
            return _cells = PointCloudLeaves.Rows(cells);
        }
    }

    /// <summary>For every row of the parent level, its row here (row 0 for a padded one, whose result nothing reads).</summary>
    internal Tensor<int> ParentCells
    {
        get
        {
            if (_parentCells is not null) return _parentCells;
            var cells = new int[_parentRows];
            PoolingInverse.CopyTo(cells, 0);
            return _parentCells = PointCloudLeaves.Rows(cells);
        }
    }

    /// <summary>Every row's own index, and row 0 for a padded row: a gather through it leaves no row of padding.</summary>
    internal Tensor<int> RealRows
    {
        get
        {
            if (_realRows is not null) return _realRows;
            var rows = new int[Rows];
            for (int i = 0; i < Count; i++) rows[i] = i;
            return _realRows = PointCloudLeaves.Rows(rows);
        }
    }

    private int[] PoolingInverse => _level.PoolingInverse
        ?? throw new InvalidOperationException("Missing pooling cluster map.");

    /// <summary>A <c>[1, channels]</c> zero row, the row index <see cref="Rows"/> names once it is appended.</summary>
    internal Tensor<T> ZeroRow(int channels)
    {
        if (!_zeroRows.TryGetValue(channels, out var row))
            _zeroRows[channels] = row = PointCloudLeaves.Values<T>(new double[channels], new[] { 1, channels });
        return row;
    }

    /// <summary>The padded <see cref="PointCloudLevel{T}.NeighbourTable"/>: an empty voxel and every neighbour of a
    /// padded row name the zero row.</summary>
    internal Tensor<int> Neighbours(int kernelSize)
    {
        if (_neighbours.TryGetValue(kernelSize, out var cached)) return cached;
        var table = _level.NeighbourTable(kernelSize);
        var padded = new int[Rows * kernelSize * kernelSize * kernelSize];
        for (int i = 0; i < padded.Length; i++) padded[i] = i < table.Length && table[i] < Count ? table[i] : Rows;
        return _neighbours[kernelSize] = PointCloudLeaves.Rows(padded);
    }

    /// <summary>
    /// The level's attention patches as one group of equal length. A patch shorter than that length is completed with
    /// the zero row, and its key column marks those keys.
    /// </summary>
    internal PaddedPatches<T> Patches(int orderIndex, int patchSize, int heads, double scale)
    {
        if (_patches.TryGetValue((orderIndex, patchSize, heads), out var cached)) return cached;
        int length = Math.Min(patchSize, _largestCloud);
        int count = _level.BatchCount * ((_largestCloud + patchSize - 1) / patchSize);
        var plan = _level.PatchPlan(orderIndex, patchSize);

        var gather = new int[count * length];
        for (int i = 0; i < gather.Length; i++) gather[i] = Rows;
        var keys = new double[count * heads * length];
        var ones = new double[keys.Length];
        for (int i = 0; i < ones.Length; i++) ones[i] = 1.0;

        // The plan numbers the outputs group after group; slot[r] is where output r sits once every patch is padded.
        var slot = new int[plan.Groups.Sum(group => group.Gather.Length)];
        int patch = 0, row = 0;
        foreach (var group in plan.Groups)
        {
            for (int p = 0; p < group.PatchCount; p++, patch++)
            {
                for (int t = 0; t < group.PatchLength; t++, row++)
                {
                    gather[patch * length + t] = group.Gather[p * group.PatchLength + t];
                    slot[row] = patch * length + t;
                }

                // An entirely padded patch keeps its zeros: its softmax stays an ordinary uniform one.
                for (int h = 0; h < heads; h++)
                    for (int t = group.PatchLength; t < length; t++)
                        keys[(patch * heads + h) * length + t] = PaddedPatches<T>.PaddedKeyScore / scale;
            }
        }

        var inverse = new int[Rows];
        for (int i = 0; i < Count; i++) inverse[i] = slot[plan.Inverse[i]];
        var shape = new[] { count, heads, length, 1 };
        return _patches[(orderIndex, patchSize, heads)] = new PaddedPatches<T>(count, length,
            PointCloudLeaves.Rows(gather), PointCloudLeaves.Rows(inverse),
            PointCloudLeaves.Values<T>(ones, shape), PointCloudLeaves.Values<T>(keys, shape),
            PointCloudLeaves.Values<T>(new double[keys.Length], shape));
    }
}

/// <summary>Attention patches of one length, with the extra channel that excludes padded keys.</summary>
/// <remarks>
/// The query's extra channel is 1 and the key's is 0, or a large negative number for a padded key, so the dot product
/// carries the mask itself: a real key's score is unchanged and a padded key's softmax weight underflows. No mask tensor of
/// <c>length * length</c> entries is needed.
/// </remarks>
internal sealed class PaddedPatches<T>
{
    /// <summary>The scaled score of a padded key: far below any real one, and finite.</summary>
    internal const double PaddedKeyScore = -1e6;

    internal PaddedPatches(int count, int length, Tensor<int> gather, Tensor<int> inverse, Tensor<T> queryChannel,
        Tensor<T> keyChannel, Tensor<T> valueChannel)
    {
        Count = count;
        Length = length;
        Gather = gather;
        Inverse = inverse;
        QueryChannel = queryChannel;
        KeyChannel = keyChannel;
        ValueChannel = valueChannel;
    }

    internal int Count { get; }

    internal int Length { get; }

    internal Tensor<int> Gather { get; }

    internal Tensor<int> Inverse { get; }

    internal Tensor<T> QueryChannel { get; }

    internal Tensor<T> KeyChannel { get; }

    internal Tensor<T> ValueChannel { get; }
}

/// <summary>
/// Builds the tensors a step hands its compiled plan. They are made outside any graph recording, so they are the plan's
/// inputs rather than nodes of it, and outside the step's arena, because the first step's tensors stay with the plan.
/// </summary>
internal static class PointCloudLeaves
{
    internal static Tensor<int> Rows(int[] rows)
    {
        using var arena = TensorArena.Suspend();
        return new Tensor<int>(rows, new[] { rows.Length });
    }

    internal static Tensor<T> Values<T>(double[] values, int[] shape)
    {
        using var arena = TensorArena.Suspend();
        using var recording = GraphMode.SuspendRecording();
        using var noGrad = new NoGradScope<T>();
        var data = new Tensor<double>(values, shape).Cast<T>().ToArray();
        return new Tensor<T>(data, shape);
    }

    /// <summary>A <c>[rows, 1]</c> tensor of <paramref name="values"/> followed by zeros.</summary>
    internal static Tensor<T> Column<T>(double[] values, int rows)
    {
        var padded = new double[rows];
        Array.Copy(values, padded, values.Length);
        return Values<T>(padded, new[] { rows, 1 });
    }

    /// <summary>A <c>[n, channels]</c> tensor extended to <paramref name="rows"/> rows of zeros.</summary>
    internal static Tensor<T> PadRows<T>(Tensor<T> source, int rows)
    {
        using var arena = TensorArena.Suspend();
        int channels = source.Shape[1];
        var padded = new T[rows * channels];
        var values = source.ToArray();
        Array.Copy(values, padded, values.Length);
        return new Tensor<T>(padded, new[] { rows, channels });
    }

    /// <summary>
    /// Extends each of <paramref name="clouds"/> equally long runs of <paramref name="values"/> to
    /// <paramref name="capacity"/> points of <paramref name="width"/> values. A capacity of zero leaves them as they are.
    /// </summary>
    internal static TValue[] PadPoints<TValue>(TValue[] values, int clouds, int capacity, int width, TValue fill)
    {
        int run = values.Length / Math.Max(1, clouds);
        int padded = capacity * width;
        if (capacity == 0 || run == padded) return values;
        if (run > padded) throw new ArgumentException("The capacity is below the point count.", nameof(capacity));
        var result = new TValue[clouds * padded];
        for (int c = 0; c < clouds; c++)
        {
            Array.Copy(values, c * run, result, c * padded, run);
            for (int i = run; i < padded; i++) result[c * padded + i] = fill;
        }

        return result;
    }

    /// <summary><see cref="PadPoints{TValue}(TValue[], int, int, int, TValue)"/> of a tensor, as one of <paramref name="shape"/>
    /// that nothing else holds.</summary>
    internal static Tensor<T> PadPoints<T>(Tensor<T> source, int clouds, int capacity, int width, T fill, int[] shape)
    {
        using var arena = TensorArena.Suspend();
        return new Tensor<T>(PadPoints(source.ToArray(), clouds, capacity, width, fill), shape);
    }

    /// <summary>A copy of <paramref name="source"/> that nothing else holds.</summary>
    internal static Tensor<T> Copy<T>(Tensor<T> source)
    {
        using var arena = TensorArena.Suspend();
        return new Tensor<T>(source.ToArray(), source.Shape.ToArray());
    }

    internal static double[] ReadDoubles<T>(Tensor<T> source)
    {
        using var arena = TensorArena.Suspend();
        using var recording = GraphMode.SuspendRecording();
        using var noGrad = new NoGradScope<T>();
        return source.Cast<double>().ToArray();
    }
}

/// <summary>
/// Two kernels of the padded forward as single nodes of a compiled plan. Called without a trace they are the engine
/// operation itself.
/// </summary>
internal static class PaddedPointCloudOps
{
    /// <summary>
    /// The engine's memory-linear attention. The operation it records by itself keeps an execution plan that a compiled
    /// step cannot compare between batches, and the one that can be compared stores every
    /// <c>[patches, heads, length, length]</c> score. This node stores the output and, in one more channel, the
    /// log-sum-exp per query its backward needs.
    /// </summary>
    /// <returns><c>[patches, heads, length, width]</c> or, in a trace, one channel more.</returns>
    internal static Tensor<T> Attention<T>(IEngine engine, Tensor<T> query, Tensor<T> key, Tensor<T> value, double scale)
    {
        if (GraphMode.Current is not { } scope)
            return engine.FlashAttention(query, key, value, scale, isCausal: false, out _, attentionBias: null);
        scope.BindEngineIfUnset(engine);
        return RecordAttention(scope, query, key, value, scale);
    }

    /// <summary>The maximum of the rows of each cell; ties go to the first row, as in the eager pooling.</summary>
    internal static Tensor<T> CellMaximum<T>(IEngine engine, Tensor<T> rows, Tensor<int> cells, int cellCount)
    {
        if (GraphMode.Current is not { } scope)
            return engine.ScatterMax(rows, cells, out _, 0, cellCount);
        scope.BindEngineIfUnset(engine);
        return RecordCellMaximum(scope, rows, cells, cellCount);
    }

    // Methods of their own: a plan compares everything the delegates capture, so they must not capture the engine or scope.
    private static Tensor<T> RecordAttention<T>(LazyTensorScope scope, Tensor<T> query, Tensor<T> key, Tensor<T> value,
        double scale)
    {
        int patches = query.Shape[0], heads = query.Shape[1], length = query.Shape[2], width = query.Shape[3];
        return scope.RecordVariadic(LazyNodeType.Custom, "PaddedPatchAttention", new[] { query, key, value },
            new[] { patches, heads, length, width + 1 },
            (replay, result) =>
            {
                using var noGrad = new NoGradScope<T>();
                var mixed = replay.FlashAttention(query, key, value, scale, isCausal: false, out var statistics,
                    attentionBias: null);
                DirectGpuTensorEngine.CopyResultInto(replay, replay.TensorConcatenate(
                    new[] { mixed, replay.Reshape(statistics, new[] { patches, heads, length, 1 }) }, 3), result);
            },
            AttentionBackward<T>, new object[] { scale });
    }

    private static void AttentionBackward<T>(Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> gradients)
    {
        int patches = inputs[0].Shape[0], heads = inputs[0].Shape[1], length = inputs[0].Shape[2], width = inputs[0].Shape[3];
        var start = new[] { 0, 0, 0, 0 };
        var shape = new[] { patches, heads, length, width };
        var statistics = engine.Reshape(
            engine.TensorSlice(output, new[] { 0, 0, 0, width }, new[] { patches, heads, length, 1 }),
            new[] { patches, heads, length });
        engine.FlashAttentionBackward(engine.TensorSlice(gradOutput, start, shape), inputs[0], inputs[1], inputs[2],
            engine.TensorSlice(output, start, shape), statistics, (double)savedState[0], isCausal: false,
            out var gradQuery, out var gradKey, out var gradValue, attentionBias: null);
        DifferentiableOps.AccumulateGrad(gradients, inputs[0], gradQuery, engine);
        DifferentiableOps.AccumulateGrad(gradients, inputs[1], gradKey, engine);
        DifferentiableOps.AccumulateGrad(gradients, inputs[2], gradValue, engine);
    }

    private static Tensor<T> RecordCellMaximum<T>(LazyTensorScope scope, Tensor<T> rows, Tensor<int> cells, int cellCount)
        => scope.RecordVariadic(LazyNodeType.Custom, "PaddedCellMaximum", new[] { rows },
            new[] { cellCount, rows.Shape[1] },
            (replay, result) =>
            {
                using var noGrad = new NoGradScope<T>();
                DirectGpuTensorEngine.CopyResultInto(replay, replay.ScatterMax(rows, cells, out _, 0, cellCount), result);
            },
            CellMaximumBackward<T>, new object[] { cells, cellCount });

    // The winning rows are found again from the step's own input: a tensor kept from the forward would have to be an
    // output of the node.
    private static void CellMaximumBackward<T>(Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> gradients)
    {
        Tensor<int>? winners;
        using (new NoGradScope<T>())
            engine.ScatterMax(inputs[0], (Tensor<int>)savedState[0], out winners, 0, (int)savedState[1]);
        if (winners is null) throw new InvalidOperationException("The engine's ScatterMax reported no winning rows.");
        DifferentiableOps.AccumulateGrad(gradients, inputs[0],
            engine.ScatterMaxBackward(gradOutput, winners, inputs[0].Shape.ToArray(), 0), engine);
    }
}
