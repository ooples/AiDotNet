using AiDotNet.Helpers;

namespace AiDotNet.ComputerVision.Segmentation.Common;

/// <summary>
/// Shared plumbing of the training-free segmenters (DiffCut, DiffSeg): host-side numerics on detached feature values,
/// and the mapping of a per-image set of discovered segments onto the model's fixed class axis.
/// </summary>
internal static class ParameterFreeSegmentation
{
    /// <summary>The logit given to class channels beyond the discovered segments: below every segment score.</summary>
    public const double UnusedChannelLogit = -2.0;

    [AiDotNet.Attributes.ScalarKernel("Host copy of detached values for the non-differentiable partition step.")]
    public static double[] Host<T>(Tensor<T> x)
    {
        var ops = MathHelper.GetNumericOperations<T>();
        var values = x.ToArray();
        var result = new double[values.Length];
        for (int i = 0; i < values.Length; i++) result[i] = ops.ToDouble(values[i]);
        return result;
    }

    [AiDotNet.Attributes.ScalarKernel("Builds a constant tensor from host values computed by the partition step.")]
    public static Tensor<T> Constant<T>(int[] shape, double[] values)
    {
        var ops = MathHelper.GetNumericOperations<T>();
        var data = new T[values.Length];
        for (int i = 0; i < values.Length; i++) data[i] = ops.FromDouble(values[i]);
        return new Tensor<T>(shape, new Vector<T>(data));
    }

    /// <summary>Columns of <paramref name="x"/> <c>[C, N]</c> scaled to unit L2 norm (<c>F.normalize(dim=channels)</c>).</summary>
    public static Tensor<T> NormalizeColumns<T>(IEngine engine, Tensor<T> x)
    {
        var ops = MathHelper.GetNumericOperations<T>();
        var norm = engine.TensorSqrt(engine.TensorAddScalar(engine.ReduceSum(engine.TensorMultiply(x, x), new[] { 0 }, true), ops.FromDouble(1e-24)));
        return engine.TensorDivide(x, engine.TensorBroadcastTo(norm, x.Shape.ToArray()));
    }

    /// <summary>
    /// Places <paramref name="segments"/> <c>[K, H, W]</c> on a <paramref name="classes"/>-channel axis
    /// <c>[1, classes, H, W]</c>: segment k on channel k; channels past the last segment get
    /// <see cref="UnusedChannelLogit"/>, and segments past the last channel are dropped.
    /// </summary>
    public static Tensor<T> ToClassChannels<T>(IEngine engine, Tensor<T> segments, int classes, double unusedChannelLogit = UnusedChannelLogit)
    {
        int k = segments.Shape[0], h = segments.Shape[1], w = segments.Shape[2];
        if (k > classes) segments = engine.TensorSlice(segments, new[] { 0, 0, 0 }, new[] { classes, h, w });
        else if (k < classes)
        {
            var filler = new double[(classes - k) * h * w];
            for (int i = 0; i < filler.Length; i++) filler[i] = unusedChannelLogit;
            segments = engine.TensorConcatenate(new[] { segments, Constant<T>(new[] { classes - k, h, w }, filler) }, 0);
        }
        return engine.Reshape(segments, new[] { 1, classes, h, w });
    }

    /// <summary>Eigenvalues (ascending) and eigenvectors (columns) of a symmetric matrix, by cyclic Jacobi rotations.</summary>
    public static (double[] Values, double[,] Vectors) SymmetricEigen(double[,] matrix)
    {
        int n = matrix.GetLength(0);
        var a = (double[,])matrix.Clone();
        var v = new double[n, n];
        for (int i = 0; i < n; i++) v[i, i] = 1;
        for (int sweep = 0; sweep < 100; sweep++)
        {
            double off = 0, total = 0;
            for (int p = 0; p < n; p++)
                for (int q = 0; q < n; q++)
                {
                    total += a[p, q] * a[p, q];
                    if (p != q) off += a[p, q] * a[p, q];
                }
            if (off <= 1e-30 * Math.Max(total, 1e-300)) break;
            for (int p = 0; p < n - 1; p++)
                for (int q = p + 1; q < n; q++)
                {
                    double apq = a[p, q];
                    if (Math.Abs(apq) < 1e-300) continue;
                    double theta = (a[q, q] - a[p, p]) / (2 * apq);
                    double t = Math.Sign(theta == 0 ? 1 : theta) / (Math.Abs(theta) + Math.Sqrt(theta * theta + 1));
                    double c = 1 / Math.Sqrt(t * t + 1), s = t * c;
                    for (int k = 0; k < n; k++)
                    {
                        double akp = a[k, p], akq = a[k, q];
                        a[k, p] = c * akp - s * akq;
                        a[k, q] = s * akp + c * akq;
                    }
                    for (int k = 0; k < n; k++)
                    {
                        double apk = a[p, k], aqk = a[q, k];
                        a[p, k] = c * apk - s * aqk;
                        a[q, k] = s * apk + c * aqk;
                    }
                    for (int k = 0; k < n; k++)
                    {
                        double vkp = v[k, p], vkq = v[k, q];
                        v[k, p] = c * vkp - s * vkq;
                        v[k, q] = s * vkp + c * vkq;
                    }
                }
        }
        var order = Enumerable.Range(0, n).OrderBy(i => a[i, i]).ToArray();
        var values = order.Select(i => a[i, i]).ToArray();
        var vectors = new double[n, n];
        for (int c = 0; c < n; c++)
            for (int r = 0; r < n; r++) vectors[r, c] = v[r, order[c]];
        return (values, vectors);
    }
}

/// <summary>
/// DiffCut's training-free segmentation (Couairon et al. 2024; PaulCouairon/DiffCut <c>recursive_normalized_cut.py</c>):
/// a recursive normalized cut of the patch-affinity graph of L2-normalized encoder features (affinity min-max scaled and
/// raised to α = 10, recursion stopped when the cut's NCut value reaches τ = 0.5), the masked mean feature of every
/// segment, and a high-resolution concept assignment that scores bilinearly upsampled features against those means.
/// </summary>
/// <remarks>
/// It holds no parameters. The partition is computed on detached feature values, as the reference computes it outside
/// autograd; the returned scores stay differentiable with respect to the features through the segment means and the
/// upsampled features.
/// </remarks>
internal static class DiffCutRecursiveNormalizedCut
{
    public const double Tau = 0.5;
    public const double Alpha = 10;

    /// <summary>
    /// Scores <c>[B, classes, maskHeight, maskWidth]</c>: per image the cosine-style similarity of every upsampled
    /// feature to each segment's mean feature, segments on the leading channels.
    /// </summary>
    public static Tensor<T> Forward<T>(IEngine engine, Tensor<T> features, int classes, int maskHeight, int maskWidth,
        double tau = Tau, double alpha = Alpha)
    {
        int b = features.Shape[0], c = features.Shape[1], h = features.Shape[2], w = features.Shape[3], n = h * w;
        var outputs = new Tensor<T>[b];
        for (int i = 0; i < b; i++)
        {
            var map = engine.TensorSlice(features, new[] { i, 0, 0, 0 }, new[] { 1, c, h, w });
            var normalized = ParameterFreeSegmentation.NormalizeColumns(engine, engine.Reshape(map, new[] { c, n }));
            var labels = Segment(ParameterFreeSegmentation.Host(normalized), c, n, tau, alpha, out int k);

            // Masked spatial marginal mean of the normalized features per segment: [K, n] · [n, C].
            var pooling = new double[k * n];
            var counts = new int[k];
            foreach (int label in labels) counts[label]++;
            for (int j = 0; j < n; j++) pooling[labels[j] * n + j] = 1.0 / (counts[labels[j]] + 1e-8);
            var means = engine.TensorMatMul(ParameterFreeSegmentation.Constant<T>(new[] { k, n }, pooling),
                engine.TensorPermute(normalized, new[] { 1, 0 }));

            // High-resolution concept assignment on the bilinearly upsampled normalized features.
            var upsampled = SpatialResampling.Resize(engine, engine.Reshape(normalized, new[] { 1, c, h, w }), maskHeight, maskWidth);
            var scores = engine.TensorMatMul(means, engine.Reshape(upsampled, new[] { c, maskHeight * maskWidth }));
            outputs[i] = ParameterFreeSegmentation.ToClassChannels(engine,
                engine.Reshape(scores, new[] { k, maskHeight, maskWidth }), classes);
        }
        return b == 1 ? outputs[0] : engine.TensorConcatenate(outputs, 0);
    }

    /// <summary>Segment labels (0..K−1) of the <paramref name="n"/> patches, from normalized features <c>[C, n]</c>.</summary>
    internal static int[] Segment(double[] normalized, int c, int n, double tau, double alpha, out int count)
    {
        var affinity = new double[n, n];
        double min = double.MaxValue, max = double.MinValue;
        for (int i = 0; i < n; i++)
            for (int j = 0; j < n; j++)
            {
                double dot = 0;
                for (int ch = 0; ch < c; ch++) dot += normalized[ch * n + i] * normalized[ch * n + j];
                affinity[i, j] = dot;
                min = Math.Min(min, dot);
                max = Math.Max(max, dot);
            }
        double range = max - min;
        for (int i = 0; i < n; i++)
            for (int j = 0; j < n; j++)
                affinity[i, j] = Math.Pow(range > 0 ? (affinity[i, j] - min) / range : 0.0, alpha);

        var clusters = new List<double[]>();
        Recurse(affinity, new double[n], new double[n], 0, tau, clusters);
        if (clusters.Count == 0) clusters.Add(new double[n]);

        // assemble_clusters: stack the bipartitions with increasing weights, then relabel the distinct sums in order.
        var mask = new double[n];
        double weight = 1;
        foreach (var cluster in clusters)
        {
            for (int j = 0; j < n; j++) mask[j] += weight * cluster[j];
            weight = mask.Max() + 1;
        }
        var distinct = mask.Distinct().OrderBy(v => v).ToList();
        count = distinct.Count;
        var index = distinct.Select((v, i) => (v, i)).ToDictionary(p => p.v, p => p.i);
        return mask.Select(v => index[v]).ToArray();
    }

    private static void Recurse(double[,] affinity, double[] painting, double[] mask, int level, double tau, List<double[]> clusters)
    {
        int n = painting.Length;
        // Mask out the explored area.
        var painted = new double[n];
        for (int i = 0; i < n; i++) painted[i] = painting[i] + mask[i] > 0 ? 1 : 0;
        var masked = new double[n, n];
        for (int i = 0; i < n; i++)
            for (int j = 0; j < n; j++) masked[i, j] = affinity[i, j] * (1 - painted[i] * painted[j]);

        // Below the root, a node whose row holds any zero affinity is dropped from the subgraph.
        var keep = new List<int>();
        for (int i = 0; i < n; i++)
        {
            bool hasZero = false;
            if (level > 0)
                for (int j = 0; j < n && !hasZero; j++) hasZero = masked[i, j] == 0;
            if (!hasZero) keep.Add(i);
        }
        int m = keep.Count;
        if (m <= 1) return;

        var a = new double[m, m];
        var degree = new double[m];
        for (int i = 0; i < m; i++)
            for (int j = 0; j < m; j++)
            {
                a[i, j] = masked[keep[i], keep[j]];
                degree[i] += a[i, j];
            }
        // A zero degree makes D^(-1/2) infinite; the reference's eigensolver fails there and no cut is taken.
        if (degree.Any(d => !(d > 0) || double.IsInfinity(d))) return;

        var symmetric = new double[m, m];
        for (int i = 0; i < m; i++)
            for (int j = 0; j < m; j++)
                symmetric[i, j] = ((i == j ? degree[i] : 0) - a[i, j]) / Math.Sqrt(degree[i] * degree[j]);
        var (_, vectors) = ParameterFreeSegmentation.SymmetricEigen(symmetric);
        var y = new double[m];
        for (int i = 0; i < m; i++) y[i] = vectors[i, 1] / Math.Sqrt(degree[i]);
        int largest = 0;
        for (int i = 1; i < m; i++) if (Math.Abs(y[i]) > Math.Abs(y[largest])) largest = i;
        double sign = Math.Sign(y[largest]);
        for (int i = 0; i < m; i++) y[i] *= sign;

        var (partition, ncut) = Bipartition(y, a, degree);
        var bipartition = new double[n];
        for (int i = 0; i < m; i++) bipartition[keep[i]] = partition[i];
        if (!(ncut < tau)) return;

        clusters.Add(bipartition);
        Recurse(masked, painted, bipartition.Select(v => 1 - v).ToArray(), level + 1, tau, clusters);
        Recurse(masked, painted, bipartition, level + 1, tau, clusters);
    }

    // The threshold (of 100 evenly spaced in 0.99·[min, max]) minimizing the NCut value of the split.
    private static (double[] Partition, double NCut) Bipartition(double[] y, double[,] a, double[] degree)
    {
        int m = y.Length;
        double low = y.Min() * 0.99, high = y.Max() * 0.99, total = degree.Sum();
        double best = double.PositiveInfinity;
        double[]? bestPartition = null;
        for (int t = 0; t < 100; t++)
        {
            double threshold = low + (high - low) * t / 99.0;
            var x = y.Select(v => v > threshold ? 1.0 : 0.0).ToArray();
            double k = 0;
            for (int i = 0; i < m; i++) if (x[i] > 0) k += degree[i];
            k /= total;
            double ratio = k / (1 - k);
            var z = x.Select(v => (1 + (2 * v - 1)) - ratio * (1 - (2 * v - 1))).ToArray();
            double numerator = 0, denominator = 0;
            for (int i = 0; i < m; i++)
            {
                denominator += z[i] * degree[i] * z[i];
                double row = degree[i] * z[i];
                for (int j = 0; j < m; j++) row -= a[i, j] * z[j];
                numerator += z[i] * row;
            }
            double value = numerator / denominator;
            if (double.IsNaN(value)) value = double.PositiveInfinity;
            if (bestPartition is null || value < best)
            {
                best = value;
                bestPartition = x;
            }
        }
        return (bestPartition ?? new double[m], best);
    }
}

/// <summary>
/// DiffSeg's training-free segmentation (Tian et al. 2024; google/diffseg <c>segmentor.py</c>): the self-attention
/// maps of the encoder's 1/8, 1/16 and 1/32 stages, aggregated onto the 1/8 grid (key axes bilinearly upsampled and
/// renormalized, query axes tiled, weighted by √tokens), iteratively merged from a 16×16 grid of anchors by symmetric
/// KL divergence (thresholds 0.9, 0.9, 0.9), refined by k-means initialized at the merged maps, upsampled to the input
/// resolution and read by non-maximum suppression (argmax over the maps). The output is the log of the upsampled
/// maps: the argmax (the reference's NMS) is unchanged, and as logits they are the per-pixel log-probabilities the maps are.
/// </summary>
/// <remarks>
/// It holds no parameters. The encoder here has no attention layers, so each stage's self-attention is the
/// parameter-free <c>softmax(FᵀF / √C)</c> of its features. Merging and k-means run on detached values (the reference
/// runs them in NumPy); the maps they produce are linear in the attention, so the output stays differentiable.
/// </remarks>
internal static class DiffSegAttentionMerging
{
    public const int AnchorsPerSide = 16;
    public static readonly double[] KlThresholds = { 0.9, 0.9, 0.9 };

    /// <summary>Added to the maps before the log; unused class channels sit below log of it.</summary>
    public const double MapFloor = 1e-12;

    /// <summary>Maps <c>[B, classes, height, width]</c> from the stage features (finest first, 1/8 resolution).</summary>
    public static Tensor<T> Forward<T>(IEngine engine, IReadOnlyList<Tensor<T>> stages, int classes, int height, int width,
        bool refine = true)
    {
        int b = stages[0].Shape[0];
        var outputs = new Tensor<T>[b];
        for (int i = 0; i < b; i++)
        {
            var attention = Aggregate(engine, stages, i, out int h, out int w);
            int n = h * w;
            var weights = MergeWeights(ParameterFreeSegmentation.Host(attention), h, w, refine, out int k);
            var maps = engine.TensorMatMul(ParameterFreeSegmentation.Constant<T>(new[] { k, n }, weights), attention);
            var upsampled = SpatialResampling.Resize(engine, engine.Reshape(maps, new[] { 1, k, h, w }), height, width);
            var logMaps = engine.TensorLog(engine.TensorAddScalar(upsampled, MathHelper.GetNumericOperations<T>().FromDouble(MapFloor)));
            outputs[i] = ParameterFreeSegmentation.ToClassChannels(engine, engine.Reshape(logMaps, new[] { k, height, width }), classes,
                Math.Log(MapFloor) - 1);
        }
        return b == 1 ? outputs[0] : engine.TensorConcatenate(outputs, 0);
    }

    /// <summary>The aggregated attention <c>[N, N]</c> of one image on the finest stage's grid (rows are queries).</summary>
    internal static Tensor<T> Aggregate<T>(IEngine engine, IReadOnlyList<Tensor<T>> stages, int item, out int h, out int w)
    {
        var ops = MathHelper.GetNumericOperations<T>();
        h = stages[0].Shape[2];
        w = stages[0].Shape[3];
        int n = h * w;
        double denominator = stages.Sum(s => Math.Sqrt(s.Shape[2] * s.Shape[3]));
        Tensor<T>? total = null;
        foreach (var stage in stages)
        {
            int c = stage.Shape[1], hs = stage.Shape[2], ws = stage.Shape[3], ns = hs * ws;
            if (h % hs != 0 || w % ws != 0) throw new InvalidOperationException("DiffSeg's stage grids must divide the finest grid.");
            var f = engine.Reshape(engine.TensorSlice(stage, new[] { item, 0, 0, 0 }, new[] { 1, c, hs, ws }), new[] { c, ns });
            var logits = engine.TensorMultiplyScalar(engine.TensorMatMul(engine.TensorPermute(f, new[] { 1, 0 }), f), ops.FromDouble(1.0 / Math.Sqrt(c)));
            var attention = engine.TensorSoftmax(logits, 1);                                                    // [ns, ns]
            var keys = SpatialResampling.Resize(engine, engine.Reshape(attention, new[] { ns, 1, hs, ws }), h, w);
            keys = engine.Reshape(keys, new[] { ns, n });
            keys = engine.TensorDivide(keys, engine.TensorBroadcastTo(engine.ReduceSum(keys, new[] { 1 }, true), new[] { ns, n }));
            var tiled = engine.Reshape(keys, new[] { hs, ws, n });
            if (h / hs > 1) tiled = engine.TensorRepeatInterleave(tiled, h / hs, 0);
            if (w / ws > 1) tiled = engine.TensorRepeatInterleave(tiled, w / ws, 1);
            var weighted = engine.TensorMultiplyScalar(engine.Reshape(tiled, new[] { n, n }), ops.FromDouble(Math.Sqrt(ns) / denominator));
            total = total is null ? weighted : engine.TensorAdd(total, weighted);
        }
        return total ?? throw new ArgumentException("DiffSeg needs at least one stage.", nameof(stages));
    }

    /// <summary>
    /// The rows <c>[K, N]</c> that combine the attention maps into the K final segment maps: iterative merging, then
    /// (with <paramref name="refine"/>) k-means membership averages.
    /// </summary>
    internal static double[] MergeWeights(double[] attention, int h, int w, bool refine, out int count)
    {
        int n = h * w;
        var logs = attention.Select(v => Math.Log(Math.Max(v, 1e-300))).ToArray();

        // The anchor grid: num_points evenly spaced indices per axis, centered (generate_sampling_grid).
        static int[] Axis(int side)
        {
            int points = Math.Min(AnchorsPerSide, side);
            if (points <= 1) return new[] { 0 };
            int segment = (side - 1) / (points - 1), length = segment * (points - 1), start = (side - 1 - length) / 2;
            return Enumerable.Range(0, points).Select(i => (int)(start + (double)length * i / (points - 1))).ToArray();
        }
        var anchors = (from x in Axis(h) from y in Axis(w) select x * w + y).ToList();

        // Rows of the current weights W [K, N] and their maps P = W · attention [K, N].
        var weights = new List<double[]>();
        foreach (int anchor in anchors)
        {
            var row = new double[n];
            int members = 0;
            for (int j = 0; j < n; j++)
                if (KL(attention, logs, anchor * n, attention, logs, j * n, n) < KlThresholds[0]) { row[j] = 1; members++; }
            for (int j = 0; j < n; j++) row[j] /= members;
            weights.Add(row);
        }
        var maps = weights.Select(row => Combine(row, attention, n)).ToList();

        for (int iteration = 1; iteration < KlThresholds.Length; iteration++)
        {
            var mapLogs = maps.Select(m => m.Select(v => Math.Log(Math.Max(v, 1e-300))).ToArray()).ToList();
            var matched = new HashSet<int>();
            var nextWeights = new List<double[]>();
            var nextMaps = new List<double[]>();
            for (int i = 0; i < maps.Count; i++)
            {
                if (matched.Contains(i)) continue;
                matched.Add(i);
                var members = Enumerable.Range(0, maps.Count)
                    .Where(j => KL(maps[i], mapLogs[i], 0, maps[j], mapLogs[j], 0, n) < KlThresholds[iteration]).ToList();
                if (members.Count == 0) continue;
                foreach (int j in members) matched.Add(j);
                var row = new double[n];
                var map = new double[n];
                foreach (int j in members)
                    for (int t = 0; t < n; t++)
                    {
                        row[t] += weights[j][t] / members.Count;
                        map[t] += maps[j][t] / members.Count;
                    }
                nextWeights.Add(row);
                nextMaps.Add(map);
            }
            weights = nextWeights;
            maps = nextMaps;
        }

        if (refine) weights = KMeansMembership(attention, n, maps);
        count = weights.Count;
        return weights.SelectMany(r => r).ToArray();
    }

    // Lloyd's k-means of the N attention maps from the merged maps; each final map averages its cluster's members.
    private static List<double[]> KMeansMembership(double[] attention, int n, List<double[]> initial)
    {
        int k = initial.Count;
        var centers = initial.Select(c => c.ToArray()).ToList();
        var labels = new int[n];
        for (int iteration = 0; iteration < 300; iteration++)
        {
            bool changed = iteration == 0;
            for (int p = 0; p < n; p++)
            {
                int best = 0;
                double bestDistance = double.PositiveInfinity;
                for (int c = 0; c < k; c++)
                {
                    double distance = 0;
                    for (int t = 0; t < n; t++)
                    {
                        double d = attention[p * n + t] - centers[c][t];
                        distance += d * d;
                    }
                    if (distance < bestDistance) { bestDistance = distance; best = c; }
                }
                if (labels[p] != best) { labels[p] = best; changed = true; }
            }
            if (!changed) break;
            for (int c = 0; c < k; c++)
            {
                var members = Enumerable.Range(0, n).Where(p => labels[p] == c).ToList();
                if (members.Count == 0) continue;
                var center = new double[n];
                foreach (int p in members)
                    for (int t = 0; t < n; t++) center[t] += attention[p * n + t] / members.Count;
                centers[c] = center;
            }
        }
        var rows = new List<double[]>();
        for (int c = 0; c < k; c++)
        {
            int size = labels.Count(l => l == c);
            if (size == 0) continue;
            var row = new double[n];
            for (int p = 0; p < n; p++) if (labels[p] == c) row[p] = 1.0 / size;
            rows.Add(row);
        }
        return rows;
    }

    private static double[] Combine(double[] row, double[] attention, int n)
    {
        var map = new double[n];
        for (int j = 0; j < n; j++)
        {
            if (row[j] == 0) continue;
            for (int t = 0; t < n; t++) map[t] += row[j] * attention[j * n + t];
        }
        return map;
    }

    // The symmetric KL divergence of the reference: ½Σ x(log x − log y) − ½Σ y(log x − log y).
    private static double KL(double[] x, double[] logX, int xOffset, double[] y, double[] logY, int yOffset, int n)
    {
        double sum = 0;
        for (int t = 0; t < n; t++)
            sum += (x[xOffset + t] - y[yOffset + t]) * (logX[xOffset + t] - logY[yOffset + t]);
        return sum / 2;
    }
}
