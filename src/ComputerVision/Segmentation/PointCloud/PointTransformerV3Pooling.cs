namespace AiDotNet.ComputerVision.Segmentation.PointCloud;

/// <summary>
/// PTv3 grid pooling (Pointcept <c>SerializedPooling</c> / <c>GridPooling</c>): merges the points that
/// fall into one cell of a <c>stride</c>-times coarser grid, max-pooling their projected features.
/// </summary>
/// <remarks>
/// <para>
/// <c>feat = segment_max(Linear(feat)[indices])</c>, <c>coord = segment_mean(coord)</c>, then norm and
/// GELU. m1 clusters by <c>serialized_code &gt;&gt; 3 * log2(stride)</c>, m2 by <c>grid_coord // stride</c>;
/// both are the same partition (the parent cell of a Z-order or Hilbert code is the code shifted
/// right by three bits per level), so both are computed from the coarse grid here. The pooled level
/// is then serialized again: m1 keeps the shifted depth, m2 recomputes it from the coarse grid.
/// </para>
/// <para>The cluster map is kept on the pooled level so unpooling and Sonata's up-casting can scatter
/// features back to the parent points.</para>
/// </remarks>
internal sealed class PointTransformerV3Pooling<T>
{
    private readonly PtContext<T> _ctx;
    private readonly PtLinear<T> _projection;
    private readonly PtNorm<T> _norm;
    private readonly int _stride;
    private readonly PointTransformerV3Revision _revision;

    internal PointTransformerV3Pooling(PtContext<T> ctx, int inputChannels, int outputChannels, int stride,
        PointTransformerV3Revision revision, string name)
    {
        _ctx = ctx;
        _stride = stride;
        _revision = revision;
        _projection = new PtLinear<T>(ctx, inputChannels, outputChannels);
        _norm = revision == PointTransformerV3Revision.M1Base
            ? new PtBatchNorm<T>(ctx, outputChannels, name + ".norm")
            : new PtLayerNorm<T>(ctx, outputChannels);
    }

    internal PointCloudLevel<T> Forward(PointCloudLevel<T> level, IReadOnlyList<ISpaceFillingCurve> curves,
        bool shuffleOrders, bool training, Tensor<T>? inputShift = null)
    {
        var pooled = Pool(level, curves, shuffleOrders, training);
        var cluster = pooled.PoolingInverse ?? throw new InvalidOperationException("Missing pooling cluster map.");
        var engine = _ctx.Engine;
        Tensor<T> Maximum(Tensor<T> values) => engine.ScatterMax(values, PtOps.Indices(cluster), out _, 0, pooled.Count);
        var features = _norm.Project(_projection, level.Features, training, pool: Maximum, inputShift: inputShift);
        pooled.Features = engine.TensorGELU(features);
        return pooled;
    }

    /// <summary>
    /// The feature half of <see cref="Forward"/> on padded levels: <paramref name="x"/> has the finer level's rows and
    /// the result <paramref name="coarse"/>'s.
    /// </summary>
    internal Tensor<T> ForwardPadded(PaddedPointCloudLevel<T> coarse, Tensor<T> x, Tensor<T>? inputShift = null)
    {
        var engine = _ctx.Engine;
        Tensor<T> Maximum(Tensor<T> projected)
        {
            int channels = projected.Shape[1];
            var source = engine.TensorConcatenate(new[]
            {
                projected, engine.TensorBroadcastTo(coarse.ZeroRow(channels), new[] { coarse.Rows + 1, channels })
            }, 0);
            var cells = PaddedPointCloudOps.CellMaximum(engine, source, coarse.Cells, coarse.Rows + 1);
            return engine.TensorSlice(cells, new[] { 0, 0 }, new[] { coarse.Rows, channels });
        }
        return engine.TensorGELU(_norm.Project(_projection, x, true, coarse, Maximum, inputShift));
    }

    /// <summary>
    /// The geometry of the pooled level, including this step's order shuffle. Its features are still the finer level's.
    /// </summary>
    internal PointCloudLevel<T> Pool(PointCloudLevel<T> level, IReadOnlyList<ISpaceFillingCurve> curves,
        bool shuffleOrders, bool training)
    {
        int stride = _stride;
        int shift = PointSerialization.BitLength(stride) - 1;
        int depth = level.Serialization.Depth;
        // Pointcept m1: "if pooling_depth > point.serialized_depth: pooling_depth = 0".
        if (_revision == PointTransformerV3Revision.M1Base && shift > depth)
        {
            stride = 1;
            shift = 0;
        }

        int count = level.Count;
        var coarse = new int[count * 3];
        var keys = new long[count];
        for (int i = 0; i < count; i++)
        {
            int x = level.Grid[i * 3] / stride, y = level.Grid[i * 3 + 1] / stride, z = level.Grid[i * 3 + 2] / stride;
            coarse[i * 3] = x;
            coarse[i * 3 + 1] = y;
            coarse[i * 3 + 2] = z;
            keys[i] = ((long)level.Batch[i] << 48) | ((long)x << 32) | ((long)y << 16) | (long)z;
        }

        var sorted = PointSerialization.StableArgsort(keys);
        var cluster = new int[count];
        var heads = new List<int>();
        for (int j = 0; j < count; j++)
        {
            int point = sorted[j];
            if (j == 0 || keys[point] != keys[sorted[j - 1]]) heads.Add(point);
            cluster[point] = heads.Count - 1;
        }

        int pooled = heads.Count;
        var grid = new int[pooled * 3];
        var batch = new int[pooled];
        for (int c = 0; c < pooled; c++)
        {
            int head = heads[c];
            batch[c] = level.Batch[head];
            grid[c * 3] = coarse[head * 3];
            grid[c * 3 + 1] = coarse[head * 3 + 1];
            grid[c * 3 + 2] = coarse[head * 3 + 2];
        }

        int newDepth = _revision == PointTransformerV3Revision.M1Base
            ? depth - shift
            : PointSerialization.DepthFor(grid);
        var serialization = PointSerialization.Serialize(grid, batch, newDepth, curves);
        if (shuffleOrders && training) serialization = serialization.Permute(Shuffle(curves.Count));

        return new PointCloudLevel<T>(level.Features, SegmentMean(level.Coordinates, cluster, pooled),
            SegmentMean(level.OriginCoordinates, cluster, pooled), grid, batch, level.BatchCount, serialization)
        {
            Parent = level,
            PoolingInverse = cluster
        };
    }

    internal int[] Shuffle(int count) => PointTransformerV3Encoder<T>.RandomPermutation(_ctx.Random, count);

    private static double[] SegmentMean(double[] values, int[] cluster, int clusters)
    {
        var sums = new double[clusters * 3];
        var counts = new int[clusters];
        for (int i = 0; i < cluster.Length; i++)
        {
            int c = cluster[i];
            counts[c]++;
            sums[c * 3] += values[i * 3];
            sums[c * 3 + 1] += values[i * 3 + 1];
            sums[c * 3 + 2] += values[i * 3 + 2];
        }

        for (int c = 0; c < clusters; c++)
        {
            sums[c * 3] /= counts[c];
            sums[c * 3 + 1] /= counts[c];
            sums[c * 3 + 2] /= counts[c];
        }

        return sums;
    }
}

/// <summary>
/// PTv3 unpooling (Pointcept <c>SerializedUnpooling</c>): projects the coarse features and the skip
/// features to the decoder width and adds the coarse ones to every point of their cell.
/// </summary>
internal sealed class PointTransformerV3Unpooling<T>
{
    private readonly PtContext<T> _ctx;
    private readonly PtLinear<T> _projection;
    private readonly PtNorm<T> _norm;
    private readonly PtLinear<T> _skipProjection;
    private readonly PtNorm<T> _skipNorm;

    internal PointTransformerV3Unpooling(PtContext<T> ctx, int inputChannels, int skipChannels, int outputChannels,
        PointTransformerV3Revision revision, string name)
    {
        _ctx = ctx;
        _projection = new PtLinear<T>(ctx, inputChannels, outputChannels);
        _norm = MakeNorm(ctx, outputChannels, revision, name + ".proj");
        _skipProjection = new PtLinear<T>(ctx, skipChannels, outputChannels);
        _skipNorm = MakeNorm(ctx, outputChannels, revision, name + ".proj_skip");
    }

    internal Tensor<T> Forward(PointCloudLevel<T> coarse, PointCloudLevel<T> parent, bool training, Tensor<T>? skipShift = null)
    {
        var inverse = coarse.PoolingInverse
            ?? throw new InvalidOperationException("Unpooling needs the cluster map its pooling recorded.");
        var engine = _ctx.Engine;
        var up = engine.TensorGELU(_norm.Project(_projection, coarse.Features, training));
        var skip = engine.TensorGELU(_skipNorm.Project(_skipProjection, parent.Features, training, inputShift: skipShift));
        return engine.TensorAdd(skip, engine.TensorIndexSelect(up, PtOps.Indices(inverse), 0));
    }

    /// <summary>The same unpooling between padded levels.</summary>
    internal Tensor<T> ForwardPadded(PaddedPointCloudLevel<T> coarse, Tensor<T> coarseFeatures,
        PaddedPointCloudLevel<T> parent, Tensor<T> parentFeatures, Tensor<T>? skipShift = null)
    {
        var engine = _ctx.Engine;
        var up = engine.TensorGELU(_norm.Project(_projection, coarseFeatures, true, coarse));
        var skip = engine.TensorGELU(_skipNorm.Project(_skipProjection, parentFeatures, true, parent, inputShift: skipShift));
        return engine.TensorAdd(skip, engine.TensorIndexSelect(up, coarse.ParentCells, 0));
    }

    private static PtNorm<T> MakeNorm(PtContext<T> ctx, int channels, PointTransformerV3Revision revision, string name)
        => revision == PointTransformerV3Revision.M1Base
            ? new PtBatchNorm<T>(ctx, channels, name + ".norm")
            : new PtLayerNorm<T>(ctx, channels);
}
