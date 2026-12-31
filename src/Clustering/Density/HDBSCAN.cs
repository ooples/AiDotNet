using AiDotNet.Attributes;
using AiDotNet.Clustering.Base;
using AiDotNet.Clustering.DistanceMetrics;
using AiDotNet.Clustering.Interfaces;
using AiDotNet.Clustering.Options;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;

namespace AiDotNet.Clustering.Density;

/// <summary>
/// HDBSCAN (Hierarchical Density-Based Spatial Clustering of Applications with Noise).
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// HDBSCAN extends DBSCAN by finding clusters at all density levels and selecting
/// the most stable clusters. It uses mutual reachability distance and minimum
/// spanning tree construction.
/// </para>
/// <para>
/// Algorithm steps:
/// 1. Compute core distances (distance to k-th nearest neighbor)
/// 2. Build mutual reachability graph
/// 3. Construct minimum spanning tree
/// 4. Build cluster hierarchy (condensed tree)
/// 5. Extract clusters using stability
/// </para>
/// <para><b>For Beginners:</b> HDBSCAN automatically finds the right density level.
///
/// The key insight:
/// - Instead of picking ONE epsilon (like DBSCAN)
/// - Look at how clusters form at ALL epsilon values
/// - Pick clusters that "live longest" in the hierarchy
///
/// Core distance: How far to reach k nearest neighbors
/// Mutual reachability: Max of core distances and actual distance
/// This makes sparse points "push away" from dense clusters.
///
/// Benefits:
/// - No epsilon to tune
/// - Finds varying-density clusters
/// - Robust noise detection
/// - Provides cluster hierarchy
/// </para>
/// <para><b>Privacy:</b> a saved file contains all training rows, because the rule for new rows compares
/// with them. Do not share the file if the data is private.</para>
/// </remarks>
/// <example>
/// <code>
/// var labels = new Vector&lt;double&gt;(new double[] { 0.0, 1.0, 0.0, 1.0 });
/// var newData = new Matrix&lt;double&gt;(new double[,] { { 1.0, 2.0 }, { 3.0, 4.0 }, { 5.0, 6.0 }, { 7.0, 8.0 } });
/// var dataMatrix = new Matrix&lt;double&gt;(new double[,] { { 1.0, 2.0 }, { 3.0, 4.0 }, { 5.0, 6.0 }, { 7.0, 8.0 } });
/// // Use AiModelBuilder facade for HDBSCAN clustering
/// var builder = new AiModelBuilder&lt;double, Matrix&lt;double&gt;, Vector&lt;double&gt;&gt;()
///     .ConfigureModel(new HDBSCAN&lt;double&gt;(new HDBSCANOptions&lt;double&gt;()));
///
/// var result = builder.Build(dataMatrix, labels);
/// var predictions = result.Predict(newData);
/// </code>
/// </example>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.Statistical)]
[ModelTask(ModelTask.Clustering)]
[ModelTask(ModelTask.AnomalyDetection)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Matrix<>), typeof(Vector<>))]
[ResearchPaper("Hierarchical Density Estimates for Data Clustering, Visualization, and Outlier Detection", "https://doi.org/10.1145/2733381", Year = 2015, Authors = "Ricardo J. G. B. Campello, Davoud Moulavi, Arthur Zimek, Jorg Sander")]
public partial class HDBSCAN<T> : ClusteringBase<T>
{
    private readonly HDBSCANOptions<T> _options;

    /// <inheritdoc/>
    public override ModelOptions GetOptions() => _options;
    private T[]? _outlierScores;
    private T[]? _probabilities;
    private List<CondensedTreeNode>? _condensedTree;

    // What hdbscan's approximate_predict needs (issue #2825): the training rows, their core distances, the condensed
    // tree (each point's parent cluster and the lambda it left at, each cluster's parent and birth lambda) and the
    // label of every cluster node lying inside a selected cluster
    private Matrix<T>? _trainingRows;
    private double[]? _trainingCoreDistances;
    private Dictionary<int, (int Parent, double Lambda)>? _pointExits;
    private Dictionary<int, (int Parent, double Lambda)>? _clusterBirths;
    private Dictionary<int, int>? _clusterNodeLabels;
    private int _treeRoot;

    /// <summary>
    /// Initializes a new HDBSCAN instance.
    /// </summary>
    /// <param name="options">The HDBSCAN options.</param>
    public HDBSCAN(HDBSCANOptions<T>? options = null)
        : base(options ??= new HDBSCANOptions<T>())
    {
        _options = options;
    }

    /// <summary>
    /// Gets the outlier scores for each point.
    /// </summary>
    public T[]? OutlierScores => _outlierScores;

    /// <summary>
    /// Gets the cluster membership probabilities.
    /// </summary>
    public T[]? Probabilities => _probabilities;

    /// <inheritdoc />

    /// <inheritdoc />
    public override bool SupportsParameterInitialization => false;

    /// <inheritdoc />
    public override IFullModel<T, Matrix<T>, Vector<T>> WithParameters(Vector<T> parameters)
    {
        var newInstance = (HDBSCAN<T>)CreateNewInstance();
        newInstance.SetParameters(parameters);
        return newInstance;
    }

    /// <inheritdoc />
    private protected override bool PredictsFromTrainingRows => true;

    /// <inheritdoc />
    public override void Train(Matrix<T> x, Vector<T> y)
    {
        int n = x.Rows;
        int d = x.Columns;
        BuildCancellation.ThrowIfRequested();
        IsTrained = false;
        NumFeatures = d;

        int minSamples = _options.MinSamples ?? _options.MinClusterSize;
        var metric = _options.DistanceMetric ?? new EuclideanDistance<T>();
        RetainLabelledTrainingRows(x);

        // Step 1: Compute distance matrix
        var distMatrix = metric.ComputePairwise(x);
        if (_options.Alpha <= 0)
        {
            throw new ArgumentOutOfRangeException(nameof(x), "HDBSCAN Alpha must be positive.");
        }

        double[] distDoubles = MatrixToDoubleArray(distMatrix, n, n, _options.Alpha);

        // Step 2: Compute core distances
        BuildCancellation.ThrowIfRequested();
        var coreDistances = ComputeCoreDistancesDirect(distDoubles, n, minSamples);

        // Step 3: Compute mutual reachability distances
        BuildCancellation.ThrowIfRequested();
        var mrdDoubles = ComputeMutualReachabilityDistancesDirect(distDoubles, coreDistances, n);

        // Step 4: Build minimum spanning tree
        BuildCancellation.ThrowIfRequested();
        var mst = BuildMinimumSpanningTreeDirect(mrdDoubles, n);

        // Step 5: Build the single-linkage dendrogram of the MST and condense it top-down
        var tree = BuildCondensedTree(SingleLinkageTree(mst, n), n, Math.Max(2, _options.MinClusterSize));
        var treeLambdas = new Tensor<double>(tree.Select(node => node.Lambda).ToArray(), new[] { tree.Count }).Cast<T>().ToArray();
        _condensedTree = tree.Select((node, i) => new CondensedTreeNode(node.Parent, node.Child, treeLambdas[i], node.Size)).ToList();

        var clusterLabels = ExtractClusters(tree, n);
        RetainPredictionData(x, coreDistances, tree, clusterLabels, n);

        // Compute probabilities and outlier scores
        ComputeProbabilitiesAndOutlierScores(clusterLabels, _condensedTree, n);

        // Set labels
        Labels = ClusteringTensorOps.FromIntArray<T>(clusterLabels);
        NumClusters = clusterLabels.Length == 0 ? 0 : Math.Max(-1, clusterLabels.Max()) + 1;

        // Compute cluster centers (mean of each cluster; noise is ignored)
        ClusterCenters = NumClusters > 0
            ? ClusteringTensorOps.ClusterMeans(x, Labels, NumClusters, out _)
            : new Matrix<T>(0, d);

        IsTrained = true;
    }

    private static double[] MatrixToDoubleArray(Matrix<T> matrix, int rows, int cols, double alpha)
    {
        int total = rows * cols;
        if (total == 0)
        {
            return Array.Empty<double>();
        }

        double invAlpha = alpha == 1.0 ? 1.0 : 1.0 / alpha;
        if (typeof(T) == typeof(double))
        {
            var result = new double[total];
            ref double srcRef = ref System.Runtime.CompilerServices.Unsafe.As<T, double>(
                ref System.Runtime.InteropServices.MemoryMarshal.GetReference(matrix.AsSpan()));
            if (alpha == 1.0)
            {
                for (int i = 0; i < total; i++)
                {
                    result[i] = System.Runtime.CompilerServices.Unsafe.Add(ref srcRef, i);
                }
            }
            else
            {
                for (int i = 0; i < total; i++)
                {
                    result[i] = System.Runtime.CompilerServices.Unsafe.Add(ref srcRef, i) * invAlpha;
                }
            }
            return result;
        }

        if (typeof(T) == typeof(float))
        {
            var result = new double[total];
            ref float srcRef = ref System.Runtime.CompilerServices.Unsafe.As<T, float>(
                ref System.Runtime.InteropServices.MemoryMarshal.GetReference(matrix.AsSpan()));
            if (alpha == 1.0)
            {
                for (int i = 0; i < total; i++)
                {
                    result[i] = System.Runtime.CompilerServices.Unsafe.Add(ref srcRef, i);
                }
            }
            else
            {
                for (int i = 0; i < total; i++)
                {
                    result[i] = System.Runtime.CompilerServices.Unsafe.Add(ref srcRef, i) * invAlpha;
                }
            }
            return result;
        }

        var converted = Tensor<T>.FromMatrix(matrix).Cast<double>().ToArray();
        if (alpha != 1.0)
        {
            for (int i = 0; i < converted.Length; i++)
            {
                converted[i] *= invAlpha;
            }
        }

        return converted;
    }

    private static double[] ComputeCoreDistancesDirect(double[] distMatrix, int n, int minSamples)
    {
        var coreDistances = new double[n];
        int k = Math.Min(minSamples - 1, n - 1);
        if (k <= 0)
        {
            return coreDistances;
        }

        var rowBuf = new double[n - 1];
        for (int i = 0; i < n; i++)
        {
            int rowOff = i * n;
            int idx = 0;
            for (int j = 0; j < i; j++) rowBuf[idx++] = distMatrix[rowOff + j];
            for (int j = i + 1; j < n; j++) rowBuf[idx++] = distMatrix[rowOff + j];
            Array.Sort(rowBuf);
            coreDistances[i] = rowBuf[k - 1];
        }

        return coreDistances;
    }

    private static double[] ComputeMutualReachabilityDistancesDirect(double[] distMatrix, double[] coreDistances, int n)
    {
        var mrd = new double[n * n];
        for (int i = 0; i < n; i++)
        {
            double ci = coreDistances[i];
            int rowOff = i * n;
            mrd[rowOff + i] = 0.0;
            for (int j = i + 1; j < n; j++)
            {
                double maxCore = ci >= coreDistances[j] ? ci : coreDistances[j];
                double d = distMatrix[rowOff + j];
                double val = d >= maxCore ? d : maxCore;
                mrd[rowOff + j] = val;
                mrd[j * n + i] = val;
            }
        }

        return mrd;
    }

    private List<MSTEdge> BuildMinimumSpanningTreeDirect(double[] mrdMatrix, int n)
    {
        var mst = new List<MSTEdge>(Math.Max(0, n - 1));
        if (n == 0)
        {
            return mst;
        }

        var minDist = new double[n];
        var inTree = new bool[n];
        var minFrom = new int[n];
        for (int i = 0; i < n; i++)
        {
            minDist[i] = double.MaxValue;
            minFrom[i] = -1;
        }

        minDist[0] = 0.0;

        for (int count = 0; count < n; count++)
        {
            BuildCancellation.ThrowIfRequested();
            int u = -1;
            double best = double.MaxValue;
            for (int i = 0; i < n; i++)
            {
                if (!inTree[i] && minDist[i] < best)
                {
                    best = minDist[i];
                    u = i;
                }
            }

            if (u < 0)
            {
                break;
            }

            inTree[u] = true;
            if (minFrom[u] >= 0)
            {
                mst.Add(new MSTEdge(minFrom[u], u, NumOps.FromDouble(best)));
            }

            int rowOff = u * n;
            for (int v = 0; v < n; v++)
            {
                if (!inTree[v])
                {
                    double w = mrdMatrix[rowOff + v];
                    if (w < minDist[v])
                    {
                        minDist[v] = w;
                        minFrom[v] = u;
                    }
                }
            }
        }

        // Stable sort by weight, preserving Prim's order on ties
        return mst.Select((edge, index) => (edge, index))
            .OrderBy(e => e.edge.Weight, Comparer<T>.Create((a, b) => NumOps.Compare(a, b)))
            .ThenBy(e => e.index)
            .Select(e => e.edge)
            .ToList();
    }

    /// <summary>
    /// The single-linkage dendrogram of the minimum spanning tree: merge m (node n + m) joins the two components the
    /// m-th lightest edge connects, at that edge's weight.
    /// </summary>
    private static (int Left, int Right, double Distance, int Size)[] SingleLinkageTree(List<MSTEdge> mst, int n)
    {
        var merges = new (int Left, int Right, double Distance, int Size)[mst.Count];
        var parent = new int[2 * n];
        var size = new int[2 * n];
        for (int i = 0; i < parent.Length; i++)
        {
            parent[i] = i;
            size[i] = i < n ? 1 : 0;
        }

        int FindRoot(int i)
        {
            int root = i;
            while (parent[root] != root) root = parent[root];
            while (parent[i] != root)
            {
                int next = parent[i];
                parent[i] = root;
                i = next;
            }

            return root;
        }

        var weights = new Tensor<T>(mst.Select(edge => edge.Weight).ToArray(), new[] { mst.Count }).Cast<double>().ToArray();
        for (int m = 0; m < mst.Count; m++)
        {
            int left = FindRoot(mst[m].U), right = FindRoot(mst[m].V), node = n + m;
            size[node] = size[left] + size[right];
            parent[left] = node;
            parent[right] = node;
            merges[m] = (left, right, weights[m], size[node]);
        }

        return merges;
    }

    /// <summary>
    /// Condenses the dendrogram top-down (Campello et al. 2013; scikit-learn's <c>_condense_tree</c>): where both sides
    /// of a split hold at least minClusterSize points they become new clusters; a smaller side's points fall out of
    /// the cluster at that split's lambda (1 / distance) and the larger side carries the cluster on.
    /// </summary>
    private static List<TreeEntry> BuildCondensedTree(
        (int Left, int Right, double Distance, int Size)[] merges, int n, int minClusterSize)
    {
        var tree = new List<TreeEntry>();
        if (n < 2 || merges.Length != n - 1)
        {
            return tree;
        }

        int root = 2 * n - 2;
        var relabel = new int[root + 1];
        var ignore = new bool[root + 1];
        relabel[root] = n;
        int nextLabel = n + 1;

        int CountOf(int node) => node >= n ? merges[node - n].Size : 1;

        void FallOut(int subtree, int cluster, double lambda)
        {
            foreach (int node in BreadthFirst(merges, n, subtree))
            {
                if (node < n) tree.Add(new TreeEntry(cluster, node, lambda, 1));
                ignore[node] = true;
            }
        }

        foreach (int node in BreadthFirst(merges, n, root))
        {
            if (ignore[node] || node < n) continue;

            var (left, right, distance, _) = merges[node - n];
            double lambda = distance > 0 ? 1.0 / distance : double.PositiveInfinity;
            int leftCount = CountOf(left), rightCount = CountOf(right), cluster = relabel[node];
            if (leftCount >= minClusterSize && rightCount >= minClusterSize)
            {
                relabel[left] = nextLabel++;
                tree.Add(new TreeEntry(cluster, relabel[left], lambda, leftCount));
                relabel[right] = nextLabel++;
                tree.Add(new TreeEntry(cluster, relabel[right], lambda, rightCount));
            }
            else if (leftCount < minClusterSize && rightCount < minClusterSize)
            {
                FallOut(left, cluster, lambda);
                FallOut(right, cluster, lambda);
            }
            else if (leftCount < minClusterSize)
            {
                relabel[right] = cluster;
                FallOut(left, cluster, lambda);
            }
            else
            {
                relabel[left] = cluster;
                FallOut(right, cluster, lambda);
            }
        }

        return tree;
    }

    /// <summary>Dendrogram nodes under <paramref name="start"/>, level by level, left before right.</summary>
    private static List<int> BreadthFirst((int Left, int Right, double Distance, int Size)[] merges, int n, int start)
    {
        var order = new List<int>();
        var level = new List<int> { start };
        while (level.Count > 0)
        {
            order.AddRange(level);
            var next = new List<int>();
            foreach (int node in level)
            {
                if (node >= n)
                {
                    next.Add(merges[node - n].Left);
                    next.Add(merges[node - n].Right);
                }
            }

            level = next;
        }

        return order;
    }

    /// <summary>
    /// Selects clusters from the condensed tree (excess of mass or leaves, then the cluster-selection-epsilon merge)
    /// and labels each point with the selected cluster it falls out of, or -1 (scikit-learn's <c>_get_clusters</c>
    /// and <c>_do_labelling</c>).
    /// </summary>
    private int[] ExtractClusters(List<TreeEntry> tree, int n)
    {
        var labels = Enumerable.Repeat(-1, n).ToArray();
        if (tree.Count == 0)
        {
            return labels;
        }

        static double LambdaOf(TreeEntry node) => node.Lambda;
        int root = tree.Min(node => node.Parent);
        var clusterTree = tree.Where(node => node.Size > 1).ToList();
        var birth = new Dictionary<int, double> { [root] = 0.0 };
        foreach (var node in clusterTree) birth[node.Child] = LambdaOf(node);

        // Stability of a cluster: sum over its entries of (lambda - birth lambda) * size
        var stability = new Dictionary<int, double>();
        foreach (var node in tree)
        {
            stability.TryGetValue(node.Parent, out double current);
            stability[node.Parent] = current + (LambdaOf(node) - birth[node.Parent]) * node.Size;
        }

        var childClusters = clusterTree.GroupBy(node => node.Parent).ToDictionary(g => g.Key, g => g.Select(c => c.Child).ToList());
        var nodes = stability.Keys.OrderByDescending(c => c).ToList();
        if (!_options.AllowSingleCluster) nodes.Remove(root);
        var isCluster = nodes.ToDictionary(c => c, _ => true);

        IEnumerable<int> Descendants(int cluster)
        {
            var stack = new Stack<int>();
            stack.Push(cluster);
            while (stack.Count > 0)
            {
                int current = stack.Pop();
                if (!childClusters.TryGetValue(current, out var kids)) continue;
                foreach (int kid in kids)
                {
                    yield return kid;
                    stack.Push(kid);
                }
            }
        }

        double epsilon = _options.ClusterSelectionEpsilon;
        if (_options.ClusterSelection == HDBSCANClusterSelection.EOM)
        {
            foreach (int cluster in nodes)
            {
                double subtree = childClusters.TryGetValue(cluster, out var kids) ? kids.Sum(k => stability[k]) : 0.0;
                if (subtree > stability[cluster])
                {
                    isCluster[cluster] = false;
                    stability[cluster] = subtree;
                }
                else
                {
                    foreach (int descendant in Descendants(cluster)) isCluster[descendant] = false;
                }
            }

            if (epsilon != 0 && clusterTree.Count > 0)
            {
                var selected = EpsilonSearch(isCluster.Where(p => p.Value).Select(p => p.Key).ToList(), clusterTree, root, epsilon, Descendants);
                foreach (int cluster in isCluster.Keys.ToList()) isCluster[cluster] = selected.Contains(cluster);
            }
        }
        else
        {
            var leaves = new List<int>();
            if (clusterTree.Count > 0)
            {
                var stack = new Stack<int>();
                stack.Push(root);
                while (stack.Count > 0)
                {
                    int current = stack.Pop();
                    if (childClusters.TryGetValue(current, out var kids)) { for (int k = kids.Count - 1; k >= 0; k--) stack.Push(kids[k]); }
                    else leaves.Add(current);
                }
            }

            var selected = leaves.Count == 0
                ? new HashSet<int> { root }
                : epsilon != 0 ? EpsilonSearch(leaves, clusterTree, root, epsilon, Descendants) : new HashSet<int>(leaves);
            foreach (int cluster in isCluster.Keys.ToList()) isCluster[cluster] = selected.Contains(cluster);
            if (leaves.Count == 0) isCluster[root] = true;
        }

        var clusters = isCluster.Where(p => p.Value).Select(p => p.Key).OrderBy(c => c).ToList();
        var labelOf = clusters.Select((c, i) => (c, i)).ToDictionary(p => p.c, p => p.i);

        // Each point belongs to the selected cluster reached by walking up through clusters that were not selected
        var parentOf = new Dictionary<int, int>();
        var pointLambda = new double[n];
        foreach (var node in tree)
        {
            if (!labelOf.ContainsKey(node.Child)) parentOf[node.Child] = node.Parent;
            if (node.Child < n) pointLambda[node.Child] = LambdaOf(node);
        }

        double rootMaxLambda = tree.Where(node => node.Parent == root).Select(LambdaOf).DefaultIfEmpty(0).Max();
        for (int i = 0; i < n; i++)
        {
            int current = i;
            while (parentOf.TryGetValue(current, out int up)) current = up;
            if (current != root)
            {
                if (labelOf.TryGetValue(current, out int label)) labels[i] = label;
            }
            else if (clusters.Count == 1 && _options.AllowSingleCluster && labelOf.TryGetValue(root, out int rootLabel))
            {
                bool keep = epsilon != 0 ? pointLambda[i] >= 1.0 / epsilon : pointLambda[i] >= rootMaxLambda;
                if (keep) labels[i] = rootLabel;
            }
        }

        return labels;
    }

    /// <summary>
    /// Replaces each selected cluster born at a distance below epsilon by its closest ancestor born above epsilon
    /// (scikit-learn's <c>_epsilon_search</c>; Malzer and Baum 2020).
    /// </summary>
    private HashSet<int> EpsilonSearch(List<int> leaves, List<TreeEntry> clusterTree, int root, double epsilon,
        Func<int, IEnumerable<int>> descendants)
    {
        var parentOf = clusterTree.ToDictionary(node => node.Child, node => node.Parent);
        var bornAt = clusterTree.ToDictionary(node => node.Child, node => 1.0 / node.Lambda);
        var selected = new HashSet<int>();
        var processed = new HashSet<int>();
        foreach (int leaf in leaves)
        {
            if (!bornAt.TryGetValue(leaf, out double leafEps) || leafEps >= epsilon)
            {
                selected.Add(leaf);
                continue;
            }

            if (processed.Contains(leaf)) continue;

            int chosen = leaf;
            while (true)
            {
                int up = parentOf[chosen];
                if (up == root)
                {
                    if (_options.AllowSingleCluster) chosen = up;
                    break;
                }

                chosen = up;
                if (bornAt[up] > epsilon) break;
            }

            selected.Add(chosen);
            foreach (int descendant in descendants(chosen)) processed.Add(descendant);
        }

        return selected;
    }

    private void ComputeProbabilitiesAndOutlierScores(int[] labels, List<CondensedTreeNode> condensedTree, int n)
    {
        // Points labeled to a cluster get probability=1, outlier=0; noise points (label = -1) get probability=0,
        // outlier=1. This covers points recovered via the union-find fallback (which never appear as a direct child
        // in the condensed tree) as well as the points recorded there, which use the same {0,1} scheme.
        // (Future work can derive richer per-point probability from the lambda at which the point left its cluster.)
        var inCluster = Engine.TensorGreaterThan(ClusteringTensorOps.FromIntArray<T>(labels).AsTensor(), NumOps.FromDouble(-0.5));
        _probabilities = inCluster.ToArray();
        _outlierScores = Engine.ScalarMinusTensor(NumOps.One, inCluster).ToArray();
    }

    /// <summary>
    /// Keeps what <see cref="ApproximatePredict"/> reads: the training rows and core distances, where each point left
    /// the condensed tree, where each cluster was born, and which cluster nodes lie inside a selected cluster (a node
    /// all of whose points carry one label; hdbscan's PredictionData.cluster_map).
    /// </summary>
    private void RetainPredictionData(Matrix<T> x, double[] coreDistances, List<TreeEntry> tree, int[] labels, int n)
    {
        _trainingRows = x.Clone();
        _trainingCoreDistances = coreDistances;
        _pointExits = new Dictionary<int, (int, double)>();
        _clusterBirths = new Dictionary<int, (int, double)>();
        _clusterNodeLabels = new Dictionary<int, int>();
        _treeRoot = tree.Count == 0 ? n : tree.Min(node => node.Parent);
        var children = new Dictionary<int, List<int>>();
        foreach (var node in tree)
        {
            if (node.Child < n) _pointExits[node.Child] = (node.Parent, node.Lambda);
            else _clusterBirths[node.Child] = (node.Parent, node.Lambda);
            if (!children.TryGetValue(node.Parent, out var list)) children[node.Parent] = list = new List<int>();
            list.Add(node.Child);
        }

        // The one label every point under a node carries, or -2 when they differ or include noise (post-order)
        var uniform = new Dictionary<int, int>();
        var stack = new Stack<(int Node, bool Expanded)>();
        if (tree.Count > 0) stack.Push((_treeRoot, false));
        while (stack.Count > 0)
        {
            var (node, expanded) = stack.Pop();
            if (node < n)
            {
                uniform[node] = labels[node] >= 0 ? labels[node] : -2;
                continue;
            }

            if (!expanded)
            {
                stack.Push((node, true));
                foreach (int child in children[node]) stack.Push((child, false));
                continue;
            }

            int label = uniform[children[node][0]];
            foreach (int child in children[node])
            {
                if (uniform[child] != label) label = -2;
            }

            uniform[node] = label;
            if (label >= 0) _clusterNodeLabels[node] = label;
        }
    }

    /// <summary>
    /// hdbscan's approximate_predict (McInnes, Healy and Astels 2017): among the 2 * MinSamples nearest training points,
    /// the one nearest in mutual reachability (the new point's core distance being its distance to the
    /// (MinSamples + 1)-th of them) gives the lambda at which the point joins the tree; it falls under that neighbour's
    /// parent cluster, moved up while the cluster was born at or above that lambda, and takes the label of the
    /// selected cluster it lands in, otherwise noise (-1).
    /// </summary>
    private int[] ApproximatePredict(Matrix<T> x)
    {
        var assigned = Enumerable.Repeat(-1, x.Rows).ToArray();
        if (_trainingRows is null || _trainingCoreDistances is null || _pointExits is null || _clusterBirths is null
            || _clusterNodeLabels is null || _clusterNodeLabels.Count == 0 || x.Rows == 0)
        {
            return assigned;
        }

        int n = _trainingRows.Rows;
        int minSamples = _options.MinSamples ?? _options.MinClusterSize;
        int k = Math.Min(2 * minSamples, n);
        var metric = _options.DistanceMetric ?? new EuclideanDistance<T>();
        var distMatrix = metric.ComputePairwise(x, _trainingRows);
        var all = MatrixToDoubleArray(distMatrix, x.Rows, n, _options.Alpha);

        var nearestIdx = new int[k];
        var nearestDist = new double[k];
        int corePos = Math.Min(minSamples, k - 1);

        for (int i = 0; i < x.Rows; i++)
        {
            int rowOff = i * n;
            int count = 0;
            for (int j = 0; j < n; j++)
            {
                double d = all[rowOff + j];
                if (count < k)
                {
                    int pos = count++;
                    while (pos > 0 && d < nearestDist[pos - 1])
                    {
                        nearestDist[pos] = nearestDist[pos - 1];
                        nearestIdx[pos] = nearestIdx[pos - 1];
                        pos--;
                    }
                    nearestDist[pos] = d;
                    nearestIdx[pos] = j;
                }
                else if (d < nearestDist[k - 1])
                {
                    int pos = k - 1;
                    while (pos > 0 && d < nearestDist[pos - 1])
                    {
                        nearestDist[pos] = nearestDist[pos - 1];
                        nearestIdx[pos] = nearestIdx[pos - 1];
                        pos--;
                    }
                    nearestDist[pos] = d;
                    nearestIdx[pos] = j;
                }
            }

            double pointCore = nearestDist[corePos];
            int neighbor = -1;
            double best = double.PositiveInfinity;
            for (int m = 0; m < count; m++)
            {
                int j = nearestIdx[m];
                double reach = Math.Max(Math.Max(_trainingCoreDistances[j], pointCore), nearestDist[m]);
                if (reach < best)
                {
                    best = reach;
                    neighbor = j;
                }
            }

            if (neighbor < 0 || !_pointExits.TryGetValue(neighbor, out var exit)) continue;
            double lambda = best > 0 ? 1.0 / best : double.MaxValue;
            int cluster = exit.Parent;
            if (exit.Lambda > lambda)
            {
                while (cluster > _treeRoot && _clusterBirths.TryGetValue(cluster, out var birth) && birth.Lambda >= lambda)
                {
                    cluster = birth.Parent;
                }
            }

            if (_clusterNodeLabels.TryGetValue(cluster, out int label)) assigned[i] = label;
        }

        return assigned;
    }

    /// <inheritdoc />
    public override Vector<T> Predict(Matrix<T> x)
    {
        ValidateIsTrained();

        // Training rows keep their fitted labels (noise included); any other row is labelled as hdbscan's
        // approximate_predict labels it
        return PredictKeepingTrainingLabels(x, ApproximatePredict);
    }

    /// <inheritdoc />
    public override Vector<T> FitPredict(Matrix<T> x)
    {
        Train(x);
        return Labels ?? new Vector<T>(0);
    }

    /// <summary>One condensed-tree entry while the tree is built: a child cluster or point leaving a parent at lambda.</summary>
    private readonly struct TreeEntry
    {
        public TreeEntry(int parent, int child, double lambda, int size)
        {
            Parent = parent;
            Child = child;
            Lambda = lambda;
            Size = size;
        }

        public int Parent { get; }

        public int Child { get; }

        public double Lambda { get; }

        public int Size { get; }
    }

    /// <summary>
    /// Represents an edge in the minimum spanning tree.
    /// </summary>
    private struct MSTEdge
    {
        public int U { get; }
        public int V { get; }
        public T Weight { get; }

        public MSTEdge(int u, int v, T weight)
        {
            U = u;
            V = v;
            Weight = weight;
        }
    }

    /// <summary>
    /// Represents a node in the condensed tree.
    /// </summary>
    public struct CondensedTreeNode
    {
        /// <summary>Parent cluster ID.</summary>
        public int Parent { get; }

        /// <summary>Child cluster or point ID.</summary>
        public int Child { get; }

        /// <summary>Lambda value (1/distance) at which this split occurred.</summary>
        public T Lambda { get; }

        /// <summary>Size of the child.</summary>
        public int Size { get; }

        /// <summary>
        /// Initializes a new CondensedTreeNode.
        /// </summary>
        public CondensedTreeNode(int parent, int child, T lambda, int size)
        {
            Parent = parent;
            Child = child;
            Lambda = lambda;
            Size = size;
        }
    }
}
