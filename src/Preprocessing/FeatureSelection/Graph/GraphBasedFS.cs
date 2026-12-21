using System.Buffers;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using AiDotNet.Helpers;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Enums;
using AiDotNet.Attributes;

namespace AiDotNet.Preprocessing.FeatureSelection.Graph;

/// <summary>
/// Graph-based Feature Selection using feature relationships.
/// </summary>
/// <remarks>
/// <para>
/// Constructs a graph where nodes are features and edges represent
/// relationships (like correlation). Uses graph centrality measures
/// to identify important features.
/// </para>
/// <para><b>For Beginners:</b> Imagine features as people in a social network.
/// Features that are "well connected" (correlated with many other features)
/// might be key features. We use social network analysis techniques
/// to find the most "influential" features.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type for calculations.</typeparam>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class GraphBasedFS<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, ISupervisedFeatureSelector<T>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;
    private readonly double _edgeThreshold;
    private readonly GraphCentralityMeasure _centralityMeasure;

    private Vector<T>? _centralityScores;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    /// <inheritdoc />
    public int NFeaturesToSelect => _nFeaturesToSelect;
    public Vector<T>? CentralityScores => _centralityScores;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public GraphBasedFS(
        int nFeaturesToSelect = 10,
        double edgeThreshold = 0.3,
        GraphCentralityMeasure centralityMeasure = GraphCentralityMeasure.PageRank,
        int[]? columnIndices = null)
        : base(columnIndices)
    {
        if (nFeaturesToSelect < 1)
            throw new ArgumentException("Number of features must be at least 1.", nameof(nFeaturesToSelect));

        _nFeaturesToSelect = nFeaturesToSelect;
        _edgeThreshold = edgeThreshold;
        _centralityMeasure = centralityMeasure;
    }

    /// <inheritdoc />
    protected override void FitCore(Matrix<T> data)
    {
        throw new InvalidOperationException(
            "GraphBasedFS requires target values. Use Fit(Matrix<T> data, Vector<T> target) instead.");
    }

    /// <inheritdoc />
    public void Fit(Matrix<T> data, Vector<T> target)
    {
        if (data.Rows != target.Length)
            throw new ArgumentException("Target length must match rows in data.");

        _nInputFeatures = data.Columns;
        int n = data.Rows;
        int p = data.Columns;

        if (Engine.GetType() == typeof(CpuEngine)
            && !GraphMode.IsActive
            && GradientTape<T>.Current is null
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            FitCpuFast(data, target, n, p);
            return;
        }

        var x = FilterStatisticTensorOps.AsTensor(data);

        // Compute feature-target correlations
        var targetCorrelations = FeatureScoringTensorOps.AbsoluteCorrelation(x, FilterStatisticTensorOps.AsTensor(target));

        // Build adjacency matrix based on feature correlations
        var adjacency = BuildAdjacencyMatrix(x, _edgeThreshold);

        // Compute centrality scores
        var centrality = _centralityMeasure switch
        {
            GraphCentralityMeasure.Degree => FeatureScoringTensorOps.Counts(Engine.TensorGreaterThan(adjacency, NumOps.Zero), 1),
            GraphCentralityMeasure.Eigenvector => ComputeEigenvectorCentrality(adjacency, p),
            GraphCentralityMeasure.Betweenness => BetweennessCentrality(adjacency),
            _ => ComputePageRank(adjacency, p)
        };

        // Combine centrality with target correlation
        var scores = Engine.TensorMultiply(centrality, targetCorrelations);
        _centralityScores = scores.ToVector();
        _selectedIndices = PreprocessingTensorOps.TopKIndicesSorted(scores, Math.Min(_nFeaturesToSelect, p));
        IsFitted = true;
    }

    // |r| between features where it reaches the edge threshold, 0 elsewhere and on the diagonal; a constant feature
    // has no edges. r is the master formula cov / ((n - 1) s_j1 s_j2), evaluated on columns divided by their largest
    // deviation (UnitDeviationCorrelationMatrix): the raw sums of squared deviations overflowed Half once the
    // deviations passed a few hundred (norm = inf turned every r into 0 and removed every edge).
    internal static Tensor<T> BuildAdjacencyMatrix(Tensor<T> x, double edgeThreshold)
    {
        var engine = AiDotNetEngine.Current;
        var ops = MathHelper.GetNumericOperations<T>();
        int p = x.Shape[1];
        var strength = engine.TensorAbs(FeatureScoringTensorOps.UnitDeviationCorrelationMatrix(x));
        var offDiagonal = PreprocessingTensorOps.OneMinus(engine.TensorEye<T>(p));
        var edge = engine.TensorMultiply(
            PreprocessingTensorOps.OneMinus(engine.TensorLessThan(strength, ops.FromDouble(edgeThreshold))), offDiagonal);
        return engine.TensorMultiply(strength, edge);
    }

    // PageRank (Page et al. 1999) on the weighted graph, 100 power steps from the uniform vector: the rank of a
    // node with no edges (dangling) is spread uniformly, as networkx.pagerank does.
    private Tensor<T> ComputePageRank(Tensor<T> adjacency, int p, double damping = 0.85, int maxIter = 100)
    {
        var outDegrees = Engine.ReduceSum(adjacency, new[] { 1 }, false);
        var transition = FilterStatisticTensorOps.GuardedDivide(
            adjacency, FilterStatisticTensorOps.ColumnBroadcast(outDegrees, p), 1e-10, NumOps.Zero);
        var dangling = PreprocessingTensorOps.OneMinus(Engine.TensorGreaterThan(outDegrees, NumOps.FromDouble(1e-10)));
        T d = NumOps.FromDouble(damping);
        T teleport = NumOps.FromDouble((1 - damping) / p);
        T spread = NumOps.FromDouble(damping / p);
        var scores = FilterStatisticTensorOps.Filled(new[] { p }, NumOps.FromDouble(1.0 / p));
        var transposed = Engine.TensorTranspose(transition);
        for (int iter = 0; iter < maxIter; iter++)
        {
            var flow = Engine.Reshape(Engine.TensorMatMul(transposed, Engine.Reshape(scores, new[] { p, 1 })), new[] { p });
            var danglingMass = Engine.TensorMultiplyScalar(Engine.ReduceSum(Engine.TensorMultiply(scores, dangling), new[] { 0 }, true), spread);
            scores = Engine.TensorAdd(
                Engine.TensorAddScalar(Engine.TensorMultiplyScalar(flow, d), teleport),
                Engine.TensorBroadcastTo(danglingMass, new[] { p }));
        }

        return scores;
    }

    // Eigenvector centrality: power iteration with A + I from the ones vector, L2-normalised each step (the shift
    // keeps the iteration from oscillating on bipartite graphs, as networkx.eigenvector_centrality does)
    private Tensor<T> ComputeEigenvectorCentrality(Tensor<T> adjacency, int p, int maxIter = 100)
    {
        var shifted = Engine.TensorAdd(adjacency, Engine.TensorEye<T>(p));
        var scores = FilterStatisticTensorOps.Filled(new[] { p, 1 }, NumOps.One);
        T epsilon = NumOps.FromDouble(1e-10);
        for (int iter = 0; iter < maxIter; iter++)
        {
            var next = Engine.TensorMatMul(shifted, scores);
            var norm = Engine.TensorAddScalar(Engine.TensorSqrt(Engine.ReduceSum(Engine.TensorSquare(next), new[] { 0 }, true)), epsilon);
            scores = Engine.TensorDivide(next, Engine.TensorBroadcastTo(norm, new[] { p, 1 }));
        }

        return Engine.Reshape(scores, new[] { p });
    }

    // Betweenness centrality (Freeman 1977) of the unweighted graph: sum over pairs s < t, both other than v, of
    // the share of shortest s-t paths through v, sigma_sv sigma_vt / sigma_st when d(s, v) + d(v, t) = d(s, t)
    // (networkx.betweenness_centrality, normalized=False). Distances and shortest-path counts come from a breadth-first
    // expansion of all sources at once, one adjacency product per distance until no new pair is reached. Run in
    // double, as master did: path counts overflow Half, and its distances are not exact past 2048.
    internal static Tensor<T> BetweennessCentrality(Tensor<T> adjacency) =>
        ComputeBetweennessCentrality(adjacency.Cast<double>(), adjacency.Shape[0]).Cast<T>();

    private static Tensor<TN> ComputeBetweennessCentrality<TN>(Tensor<TN> adjacency, int p)
    {
        var engine = AiDotNetEngine.Current;
        var ops = MathHelper.GetNumericOperations<TN>();
        TN zero = ops.Zero;
        TN unreachable = ops.FromDouble(double.PositiveInfinity);
        var linked = engine.TensorGreaterThan(adjacency, zero);
        var distance = engine.TensorWhere(engine.TensorEye<TN>(p),
            FilterStatisticTensorOps.Filled(new[] { p, p }, zero), FilterStatisticTensorOps.Filled(new[] { p, p }, unreachable));
        var paths = engine.TensorEye<TN>(p);
        // the distance levels 0 .. p - 1 as TN, so the loop compares against stored values
        var levels = engine.TensorArange<TN>(0, p, 1).ToArray();
        for (int step = 1; step < p; step++)
        {
            // the shortest s-t paths of length step end with an edge from a u at distance step - 1:
            // sigma_st = sum_u sigma_su [d(s, u) = step - 1] A_ut. Extending only those keeps the counts at the number
            // of shortest paths; extending every walk let the counts grow like degree^step, which overflowed double on
            // a dense graph with a long tail, and inf * 0 = NaN then hid every pair first reached after that
            var frontier = engine.TensorMultiply(paths, engine.TensorEquals(distance, levels[step - 1]));
            var walks = engine.TensorMatMul(frontier, linked);
            var reachedNow = engine.TensorMultiply(
                engine.TensorGreaterThan(walks, zero), engine.TensorEquals(distance, unreachable));

            // no pair at this distance: none is farther either (a farther shortest path passes through one)
            if (engine.TensorCountNonzero(reachedNow) == 0)
                break;

            distance = engine.TensorWhere(
                reachedNow, FilterStatisticTensorOps.Filled(new[] { p, p }, levels[step]), distance);
            paths = engine.TensorWhere(reachedNow, walks, paths);
        }

        // only pairs s < t with v different from both
        TN one = ops.One;
        var upper = engine.TensorTriu(FilterStatisticTensorOps.Filled(new[] { p, p }, one), 1);
        var scores = new TN[p];
        for (int v = 0; v < p; v++)
        {
            var toV = FilterStatisticTensorOps.ColumnBroadcast(PreprocessingTensorOps.ColumnVector(distance, v), p);
            var fromV = FilterStatisticTensorOps.RowBroadcast(PreprocessingTensorOps.ColumnVector(distance, v), p);
            var onPath = engine.TensorMultiply(engine.TensorEquals(engine.TensorAdd(toV, fromV), distance), upper);
            var notEnd = engine.TensorMultiply(
                FilterStatisticTensorOps.ColumnBroadcast(FeatureScoringTensorOps.ScatterToFeatures(
                    FilterStatisticTensorOps.Filled(new[] { 1 }, zero), new[] { v }, p, one), p),
                FilterStatisticTensorOps.RowBroadcast(FeatureScoringTensorOps.ScatterToFeatures(
                    FilterStatisticTensorOps.Filled(new[] { 1 }, zero), new[] { v }, p, one), p));
            var through = engine.TensorMultiply(
                FilterStatisticTensorOps.ColumnBroadcast(PreprocessingTensorOps.ColumnVector(paths, v), p),
                FilterStatisticTensorOps.RowBroadcast(PreprocessingTensorOps.ColumnVector(paths, v), p));
            var share = FilterStatisticTensorOps.GuardedDivide(through, paths, 0.5, zero);
            scores[v] = engine.TensorSum(engine.TensorMultiply(share, engine.TensorMultiply(onPath, notEnd)));
        }

        return new Tensor<TN>(scores, new[] { p });
    }

    /// <inheritdoc />
    public Matrix<T> FitTransform(Matrix<T> data, Vector<T> target)
    {
        Fit(data, target);
        return Transform(data);
    }

    /// <inheritdoc />
    protected override Matrix<T> TransformCore(Matrix<T> data)
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("GraphBasedFS has not been fitted.");

        if (Engine.GetType() == typeof(CpuEngine)
            && !GraphMode.IsActive
            && GradientTape<T>.Current is null
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            return SelectColumnsCpuFast(data, _selectedIndices);
        }

        return FilterStatisticTensorOps.SelectColumns(data, _selectedIndices);
    }

    private void FitCpuFast(Matrix<T> data, Vector<T> target, int n, int p)
    {
        if (p == 0 || n == 0)
        {
            _centralityScores = new Vector<T>(p);
            int numSel = Math.Min(_nFeaturesToSelect, p);
            var sel = new int[numSel];
            for (int k = 0; k < numSel; k++) sel[k] = k;
            _selectedIndices = sel;
            IsFitted = true;
            return;
        }

        bool isDouble = typeof(T) == typeof(double);
        double[] xNorm = ArrayPool<double>.Shared.Rent(p * n); // column-major [p, n] unit-L2 centered columns
        bool[] colValid = ArrayPool<bool>.Shared.Rent(p);
        double[] yCentered = ArrayPool<double>.Shared.Rent(n);
        double[] targetCorr = ArrayPool<double>.Shared.Rent(p);
        double[] adj = ArrayPool<double>.Shared.Rent(p * p);
        double[] centrality = ArrayPool<double>.Shared.Rent(p);
        double[] scores = ArrayPool<double>.Shared.Rent(p);
        int[] order = ArrayPool<int>.Shared.Rent(p);
        try
        {
            double ySum = 0.0;
            if (isDouble)
            {
                ReadOnlySpan<double> ySpan = Unsafe.As<Vector<double>>(target).AsSpan();
                for (int i = 0; i < n; i++) { yCentered[i] = ySpan[i]; ySum += ySpan[i]; }
            }
            else
            {
                ReadOnlySpan<float> ySpan = Unsafe.As<Vector<float>>(target).AsSpan();
                for (int i = 0; i < n; i++) { yCentered[i] = ySpan[i]; ySum += ySpan[i]; }
            }
            double yMean = ySum / n;
            double yMax = 0.0;
            for (int i = 0; i < n; i++)
            {
                double d = yCentered[i] - yMean;
                yCentered[i] = d;
                double a = Math.Abs(d);
                if (a > yMax) yMax = a;
            }
            bool yValid = false;
            if (yMax > 0.0)
            {
                double invYMax = 1.0 / yMax;
                double ySq = 0.0;
                for (int i = 0; i < n; i++)
                {
                    double ys = yCentered[i] * invYMax;
                    yCentered[i] = ys;
                    ySq += ys * ys;
                }
                double yNorm = Math.Sqrt(ySq);
                if (yNorm > 0.0)
                {
                    yValid = true;
                    double invY = 1.0 / yNorm;
                    for (int i = 0; i < n; i++) yCentered[i] *= invY;
                }
            }

            ReadOnlySpan<double> xSpanD = isDouble ? Unsafe.As<Matrix<double>>(data).AsSpan() : default;
            ReadOnlySpan<float> xSpanF = !isDouble ? Unsafe.As<Matrix<float>>(data).AsSpan() : default;
            ref double xRefD = ref (isDouble ? ref MemoryMarshal.GetReference(xSpanD) : ref Unsafe.NullRef<double>());
            ref float xRefF = ref (!isDouble ? ref MemoryMarshal.GetReference(xSpanF) : ref Unsafe.NullRef<float>());

            double invN = 1.0 / n;
            for (int j = 0; j < p; j++)
            {
                int colOff = j * n;
                double sum = 0.0;
                for (int i = 0; i < n; i++)
                {
                    double v = isDouble ? Unsafe.Add(ref xRefD, i * p + j) : Unsafe.Add(ref xRefF, i * p + j);
                    xNorm[colOff + i] = v;
                    sum += v;
                }
                double mean = sum * invN;
                double xMax = 0.0;
                for (int i = 0; i < n; i++)
                {
                    double d = xNorm[colOff + i] - mean;
                    xNorm[colOff + i] = d;
                    double a = Math.Abs(d);
                    if (a > xMax) xMax = a;
                }
                if (xMax > 0.0)
                {
                    double invXMax = 1.0 / xMax;
                    double sq = 0.0;
                    for (int i = 0; i < n; i++)
                    {
                        double xs = xNorm[colOff + i] * invXMax;
                        xNorm[colOff + i] = xs;
                        sq += xs * xs;
                    }
                    double norm = Math.Sqrt(sq);
                    if (norm > 0.0)
                    {
                        colValid[j] = true;
                        double invNorm = 1.0 / norm;
                        double dotY = 0.0;
                        for (int i = 0; i < n; i++)
                        {
                            double u = xNorm[colOff + i] * invNorm;
                            xNorm[colOff + i] = u;
                            if (yValid) dotY += u * yCentered[i];
                        }
                        targetCorr[j] = yValid ? Math.Abs(dotY) : 0.0;
                    }
                    else
                    {
                        colValid[j] = false;
                        targetCorr[j] = 0.0;
                    }
                }
                else
                {
                    colValid[j] = false;
                    targetCorr[j] = 0.0;
                }
            }

            // Build adjacency matrix [p, p]
            Array.Clear(adj, 0, p * p);
            double thresh = _edgeThreshold;
            for (int j1 = 0; j1 < p; j1++)
            {
                if (!colValid[j1]) continue;
                int off1 = j1 * n;
                for (int j2 = j1 + 1; j2 < p; j2++)
                {
                    if (!colValid[j2]) continue;
                    int off2 = j2 * n;
                    double dot = 0.0;
                    for (int i = 0; i < n; i++)
                        dot += xNorm[off1 + i] * xNorm[off2 + i];
                    double r = Math.Abs(dot);
                    if (r >= thresh)
                    {
                        adj[j1 * p + j2] = r;
                        adj[j2 * p + j1] = r;
                    }
                }
            }

            // Compute centrality
            switch (_centralityMeasure)
            {
                case GraphCentralityMeasure.Degree:
                    for (int i = 0; i < p; i++)
                    {
                        int deg = 0;
                        int row = i * p;
                        for (int j = 0; j < p; j++)
                            if (adj[row + j] > 0.0) deg++;
                        centrality[i] = deg;
                    }
                    break;

                case GraphCentralityMeasure.Eigenvector:
                {
                    double[] next = ArrayPool<double>.Shared.Rent(p);
                    try
                    {
                        for (int i = 0; i < p; i++) centrality[i] = 1.0;
                        for (int iter = 0; iter < 100; iter++)
                        {
                            double sq = 0.0;
                            for (int i = 0; i < p; i++)
                            {
                                int row = i * p;
                                double sum = centrality[i]; // + I
                                for (int j = 0; j < p; j++)
                                    sum += adj[row + j] * centrality[j];
                                next[i] = sum;
                                sq += sum * sum;
                            }
                            double invNorm = 1.0 / (Math.Sqrt(sq) + 1e-10);
                            for (int i = 0; i < p; i++) centrality[i] = next[i] * invNorm;
                        }
                    }
                    finally
                    {
                        ArrayPool<double>.Shared.Return(next);
                    }
                    break;
                }

                case GraphCentralityMeasure.Betweenness:
                {
                    int[] dist = ArrayPool<int>.Shared.Rent(p * p);
                    double[] paths = ArrayPool<double>.Shared.Rent(p * p);
                    int[] queue = ArrayPool<int>.Shared.Rent(p);
                    try
                    {
                        Array.Clear(centrality, 0, p);
                        for (int s = 0; s < p; s++)
                        {
                            int sOff = s * p;
                            for (int t = 0; t < p; t++)
                            {
                                dist[sOff + t] = -1;
                                paths[sOff + t] = 0.0;
                            }
                            dist[sOff + s] = 0;
                            paths[sOff + s] = 1.0;
                            int head = 0, tail = 0;
                            queue[tail++] = s;
                            while (head < tail)
                            {
                                int u = queue[head++];
                                int du = dist[sOff + u];
                                double pu = paths[sOff + u];
                                int uRow = u * p;
                                for (int w = 0; w < p; w++)
                                {
                                    if (!(adj[uRow + w] > 0.0)) continue;
                                    int dw = dist[sOff + w];
                                    if (dw < 0)
                                    {
                                        dist[sOff + w] = du + 1;
                                        paths[sOff + w] = pu;
                                        queue[tail++] = w;
                                    }
                                    else if (dw == du + 1)
                                    {
                                        paths[sOff + w] += pu;
                                    }
                                }
                            }
                        }

                        for (int v = 0; v < p; v++)
                        {
                            double sum = 0.0;
                            for (int s = 0; s < p; s++)
                            {
                                if (s == v) continue;
                                int dsv = dist[s * p + v];
                                if (dsv < 0) continue;
                                double psv = paths[s * p + v];
                                for (int t = s + 1; t < p; t++)
                                {
                                    if (t == v) continue;
                                    int dst = dist[s * p + t];
                                    if (dst < 0) continue;
                                    int dvt = dist[v * p + t];
                                    if (dvt >= 0 && dsv + dvt == dst)
                                    {
                                        double pst = paths[s * p + t];
                                        if (pst > 0.5)
                                            sum += (psv * paths[v * p + t]) / pst;
                                    }
                                }
                            }
                            centrality[v] = sum;
                        }
                    }
                    finally
                    {
                        ArrayPool<int>.Shared.Return(dist);
                        ArrayPool<double>.Shared.Return(paths);
                        ArrayPool<int>.Shared.Return(queue);
                    }
                    break;
                }

                default: // PageRank
                {
                    double[] trans = ArrayPool<double>.Shared.Rent(p * p);
                    bool[] dangling = ArrayPool<bool>.Shared.Rent(p);
                    double[] next = ArrayPool<double>.Shared.Rent(p);
                    try
                    {
                        for (int i = 0; i < p; i++)
                        {
                            int row = i * p;
                            double deg = 0.0;
                            for (int j = 0; j < p; j++) deg += adj[row + j];
                            if (deg > 1e-10)
                            {
                                dangling[i] = false;
                                double invDeg = 1.0 / deg;
                                for (int j = 0; j < p; j++) trans[j * p + i] = adj[row + j] * invDeg;
                            }
                            else
                            {
                                dangling[i] = true;
                                for (int j = 0; j < p; j++) trans[j * p + i] = 0.0;
                            }
                        }

                        const double Damping = 0.85;
                        double teleport = (1.0 - Damping) / p;
                        double spread = Damping / p;
                        double init = 1.0 / p;
                        for (int i = 0; i < p; i++) centrality[i] = init;

                        for (int iter = 0; iter < 100; iter++)
                        {
                            double dangSum = 0.0;
                            for (int i = 0; i < p; i++)
                                if (dangling[i]) dangSum += centrality[i];
                            double baseVal = teleport + dangSum * spread;

                            for (int i = 0; i < p; i++)
                            {
                                int row = i * p;
                                double flow = 0.0;
                                for (int j = 0; j < p; j++)
                                    flow += trans[row + j] * centrality[j];
                                next[i] = Damping * flow + baseVal;
                            }
                            Array.Copy(next, 0, centrality, 0, p);
                        }
                    }
                    finally
                    {
                        ArrayPool<double>.Shared.Return(trans);
                        ArrayPool<bool>.Shared.Return(dangling);
                        ArrayPool<double>.Shared.Return(next);
                    }
                    break;
                }
            }

            var scoreVec = new Vector<T>(p);
            for (int j = 0; j < p; j++)
            {
                order[j] = j;
                scores[j] = centrality[j] * targetCorr[j];
            }

            if (isDouble)
            {
                Span<double> dst = Unsafe.As<Vector<double>>(scoreVec).AsWritableSpan();
                for (int j = 0; j < p; j++) dst[j] = scores[j];
            }
            else
            {
                Span<float> dst = Unsafe.As<Vector<float>>(scoreVec).AsWritableSpan();
                for (int j = 0; j < p; j++) dst[j] = (float)scores[j];
            }

            Array.Sort(order, 0, p, Comparer<int>.Create((i1, i2) =>
            {
                int cmp = scores[i2].CompareTo(scores[i1]);
                return cmp != 0 ? cmp : i1.CompareTo(i2);
            }));

            int numToSelect = Math.Min(_nFeaturesToSelect, p);
            var selected = new int[numToSelect];
            for (int k = 0; k < numToSelect; k++) selected[k] = order[k];
            Array.Sort(selected);

            _centralityScores = scoreVec;
            _selectedIndices = selected;
            IsFitted = true;
        }
        finally
        {
            ArrayPool<double>.Shared.Return(xNorm);
            ArrayPool<bool>.Shared.Return(colValid);
            ArrayPool<double>.Shared.Return(yCentered);
            ArrayPool<double>.Shared.Return(targetCorr);
            ArrayPool<double>.Shared.Return(adj);
            ArrayPool<double>.Shared.Return(centrality);
            ArrayPool<double>.Shared.Return(scores);
            ArrayPool<int>.Shared.Return(order);
        }
    }

    private static Matrix<T> SelectColumnsCpuFast(Matrix<T> data, int[] selectedIndices)
    {
        int n = data.Rows;
        int p = data.Columns;
        int k = selectedIndices.Length;
        var result = new Matrix<T>(n, k);
        if (k == 0)
            return result;

        int[] indices = ArrayPool<int>.Shared.Rent(k);
        try
        {
            for (int c = 0; c < k; c++)
            {
                int column = selectedIndices[c];
                if ((uint)column >= (uint)p)
                    throw new ArgumentOutOfRangeException(nameof(selectedIndices));
                indices[c] = column;
            }

            if (n == 0)
                return result;

            var srcSpan = data.AsSpan();
            var dstSpan = result.AsWritableSpan();
            ref T srcRef = ref MemoryMarshal.GetReference(srcSpan);
            ref T dstRef = ref MemoryMarshal.GetReference(dstSpan);

            for (int r = 0; r < n; r++)
            {
                int srcRow = r * p;
                int dstRow = r * k;
                for (int c = 0; c < k; c++)
                    Unsafe.Add(ref dstRef, dstRow + c) = Unsafe.Add(ref srcRef, srcRow + indices[c]);
            }

            return result;
        }
        finally
        {
            ArrayPool<int>.Shared.Return(indices);
        }
    }

    /// <inheritdoc />
    protected override Matrix<T> InverseTransformCore(Matrix<T> data)
    {
        throw new NotSupportedException("GraphBasedFS does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("GraphBasedFS has not been fitted.");

        var mask = new bool[_nInputFeatures];
        foreach (int idx in _selectedIndices)
            mask[idx] = true;

        return mask;
    }

    /// <inheritdoc />
    public override string[] GetFeatureNamesOut(string[]? inputFeatureNames = null)
    {
        if (_selectedIndices is null) return [];

        if (inputFeatureNames is null)
            return _selectedIndices.Select(i => $"Feature{i}").ToArray();

        return _selectedIndices
            .Where(i => i < inputFeatureNames.Length)
            .Select(i => inputFeatureNames[i])
            .ToArray();
    }
}

/// <summary>Centrality measure GraphBasedFS ranks features by.</summary>
public enum GraphCentralityMeasure
{
    /// <summary>PageRank of the weighted correlation graph.</summary>
    PageRank,

    /// <summary>Number of neighbours.</summary>
    Degree,

    /// <summary>Principal eigenvector of the weighted adjacency.</summary>
    Eigenvector,

    /// <summary>Share of shortest paths between other features passing through the feature.</summary>
    Betweenness
}
