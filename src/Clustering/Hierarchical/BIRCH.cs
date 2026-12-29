using AiDotNet.Tensors.Engines;
using AiDotNet.Attributes;
using AiDotNet.Clustering.Base;
using AiDotNet.Clustering.DistanceMetrics;
using AiDotNet.Clustering.Interfaces;
using AiDotNet.Clustering.Options;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;

namespace AiDotNet.Clustering.Hierarchical;

/// <summary>
/// BIRCH (Balanced Iterative Reducing and Clustering using Hierarchies) clustering.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// BIRCH is designed for very large datasets. It builds a CF (Clustering Feature)
/// tree that summarizes the data, then optionally applies a global clustering
/// algorithm to the leaf entries.
/// </para>
/// <para>
/// Each node in the CF-tree stores:
/// - N: Number of points
/// - LS: Linear Sum (vector sum of points)
/// - SS: Squared Sum (sum of squared norms)
/// </para>
/// <para><b>For Beginners:</b> BIRCH creates a compressed summary of your data.
///
/// The process:
/// 1. Build a tree where each node summarizes nearby points
/// 2. The tree automatically adjusts to fit memory constraints
/// 3. Use the tree for fast approximate clustering
///
/// CF (Clustering Feature) = (N, LS, SS) where:
/// - N = count of points
/// - LS = sum of all point coordinates
/// - SS = sum of squared coordinates
///
/// From these, you can compute:
/// - Centroid = LS / N
/// - Radius = sqrt((SS/N) - (LS/N)²)
/// </para>
/// <para><b>Privacy:</b> prediction needs the centers of the small groups the tree is built from, so a saved file contains
/// them. A group of one row is that row, and with a small threshold most groups are. Do not share the file if the data is
/// private.</para>
/// </remarks>
/// <example>
/// <code>
/// var dataMatrix = new Matrix&lt;double&gt;(new double[,] { { 1.0, 2.0 }, { 1.5, 1.8 }, { 5.0, 8.0 }, { 8.0, 8.0 }, { 1.0, 0.6 }, { 9.0, 11.0 } });
/// var result = new AiModelBuilder&lt;double, Matrix&lt;double&gt;, Vector&lt;double&gt;&gt;()
///     .ConfigureModel(new BIRCH&lt;double&gt;(new BIRCHOptions&lt;double&gt;()))
///     .Build(dataMatrix);
///
/// // one cluster index per row
/// var assignments = result.Predict(dataMatrix);
/// </code>
/// </example>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.Statistical)]
[ModelTask(ModelTask.Clustering)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Matrix<>), typeof(Vector<>))]
[ResearchPaper("BIRCH: An Efficient Data Clustering Method for Very Large Databases", "https://doi.org/10.1145/233269.233324", Year = 1996, Authors = "Tian Zhang, Raghu Ramakrishnan, Miron Livny")]
public partial class BIRCH<T> : ClusteringBase<T>
{
    private readonly BIRCHOptions<T> _options;

    /// <inheritdoc/>
    public override ModelOptions GetOptions() => _options;
    private List<CFEntry>? _leafEntries;
    private Matrix<T>? _subclusterCenters;
    private int[]? _subclusterLabels;

    /// <summary>
    /// Initializes a new BIRCH instance.
    /// </summary>
    /// <param name="options">The BIRCH options.</param>
    public BIRCH(BIRCHOptions<T>? options = null)
        : base(options ??= new BIRCHOptions<T>())
    {
        _options = options;
    }

    /// <summary>
    /// Gets the leaf entries from the CF-tree.
    /// </summary>
    public IReadOnlyList<CFEntry>? LeafEntries => _leafEntries?.AsReadOnly();

    /// <inheritdoc />

    /// <inheritdoc />
    public override IFullModel<T, Matrix<T>, Vector<T>> WithParameters(Vector<T> parameters)
    {
        var newInstance = (BIRCH<T>)CreateNewInstance();
        newInstance.SetParameters(parameters);
        return newInstance;
    }

    /// <inheritdoc />
    public override void Train(Matrix<T> x, Vector<T> y)
    {
        int n = x.Rows;
        int d = x.Columns;
        AiDotNet.Helpers.BuildCancellation.ThrowIfRequested();
        if (_options.BranchingFactor < 2)
        {
            throw new ArgumentOutOfRangeException(nameof(x), "BIRCH BranchingFactor must be at least 2.");
        }

        IsTrained = false;
        NumFeatures = d;

        // Build the CF tree point by point (Zhang et al. 1996, as scikit-learn's Birch builds it): a point joins the
        // closest leaf subcluster when the merged radius stays within Threshold, a full node splits around its two
        // farthest subclusters, and a split propagates up to the root
        var tree = new CfTree(_options.Threshold, _options.BranchingFactor, d);
        const int cancellationCheckInterval = 32;
        var rows = Tensor<T>.FromMatrix(x).Contiguous().Cast<double>().ToArray();
        for (int i = 0; i < n; i++)
        {
            if (i % cancellationCheckInterval == 0) AiDotNet.Helpers.BuildCancellation.ThrowIfRequested();
            var point = new double[d];
            Array.Copy(rows, i * d, point, 0, d);
            tree.Insert(point);
        }

        // Leaf subclusters, leaf by leaf from the left
        AiDotNet.Helpers.BuildCancellation.ThrowIfRequested();
        var leaves = tree.LeafSubclusters();
        int count = leaves.Count;
        var linearSums = new Tensor<double>(leaves.SelectMany(s => s.LinearSum).ToArray(), new[] { count, d }).Cast<T>().ToMatrix();
        var squaredSums = new Tensor<double>(leaves.Select(s => s.SquaredSum).ToArray(), new[] { count }).Cast<T>().ToArray();
        _leafEntries = Enumerable.Range(0, count)
            .Select(i => new CFEntry(leaves[i].Count, linearSums.GetRow(i).ToArray(), squaredSums[i]))
            .ToList();
        _subclusterCenters = new Tensor<double>(leaves.SelectMany(s => s.Centroid).ToArray(), new[] { count, d }).Cast<T>().ToMatrix();

        // Global step: Ward agglomeration of the subcluster centroids into NumClusters (scikit-learn's default global
        // clusterer); with no NumClusters, or fewer subclusters than that, every subcluster is a cluster
        AiDotNet.Helpers.BuildCancellation.ThrowIfRequested();
        if (_options.NumClusters.HasValue && _options.NumClusters.Value <= count && count > 0)
        {
            var global = new AgglomerativeClustering<T>(new HierarchicalOptions<T>
            {
                NumClusters = _options.NumClusters.Value,
                Linkage = LinkageMethod.Ward
            });
            global.Train(_subclusterCenters, new Vector<T>(count));
            _subclusterLabels = ClusteringTensorOps.ToIntArray(global.Labels ?? new Vector<T>(count));
            NumClusters = _options.NumClusters.Value;
        }
        else
        {
            _subclusterLabels = Enumerable.Range(0, count).ToArray();
            NumClusters = count;
        }

        // Cluster centers: the point-weighted mean of each cluster's subcluster centroids
        var sizes = ClusteringTensorOps.FromIntArray<T>(leaves.Select(s => s.Count).ToArray());
        var members = Engine.TensorTranspose(ClusteringTensorOps.OneHotRows<T>(_subclusterLabels, NumClusters));
        var sums = Engine.TensorMatMul(members, Tensor<T>.FromMatrix(linearSums)).ToMatrix();
        var counts = Engine.TensorMatMul(members, Tensor<T>.FromVector(sizes, new[] { count, 1 })).ToVector();
        ClusterCenters = ClusteringTensorOps.RowsWherePositive(
            counts, ClusteringTensorOps.DivideRows(sums, counts), new Matrix<T>(NumClusters, d));

        AiDotNet.Helpers.BuildCancellation.ThrowIfRequested();
        IsTrained = true;
        Labels = _options.ComputeLabels ? Predict(x) : new Vector<T>(n);
    }

    /// <summary>A subcluster of the CF tree: its point count, linear sum and squared sum, and its child node.</summary>
    private sealed class Subcluster
    {
        public Subcluster(int d)
        {
            LinearSum = new double[d];
            Centroid = new double[d];
        }

        public Subcluster(double[] point)
        {
            Count = 1;
            LinearSum = (double[])point.Clone();
            Centroid = (double[])point.Clone();
            SquaredSum = SquaredNorm = Dot(point, point);
        }

        public int Count { get; private set; }

        public double[] LinearSum { get; private set; }

        public double SquaredSum { get; private set; }

        public double[] Centroid { get; private set; }

        public double SquaredNorm { get; private set; }

        public CfNode? Child { get; set; }

        public void Update(Subcluster other)
        {
            Count += other.Count;
            for (int j = 0; j < LinearSum.Length; j++) LinearSum[j] += other.LinearSum[j];
            SquaredSum += other.SquaredSum;
            Centroid = LinearSum.Select(v => v / Count).ToArray();
            SquaredNorm = Dot(Centroid, Centroid);
        }

        /// <summary>Absorbs <paramref name="nominee"/> when the merged radius is at most the threshold.</summary>
        public bool TryMerge(Subcluster nominee, double threshold)
        {
            double squaredSum = SquaredSum + nominee.SquaredSum;
            var linearSum = LinearSum.Zip(nominee.LinearSum, (a, b) => a + b).ToArray();
            int count = Count + nominee.Count;
            var centroid = linearSum.Select(v => (1.0 / count) * v).ToArray();
            double squaredNorm = Dot(centroid, centroid);
            if (squaredSum / count - squaredNorm > threshold * threshold) return false;

            (Count, LinearSum, SquaredSum, Centroid, SquaredNorm) = (count, linearSum, squaredSum, centroid, squaredNorm);
            return true;
        }

        public static double Dot(double[] a, double[] b)
        {
            double sum = 0;
            for (int j = 0; j < a.Length; j++) sum += a[j] * b[j];
            return sum;
        }
    }

    /// <summary>A CF-tree node; leaves are chained left to right.</summary>
    private sealed class CfNode
    {
        public CfNode(bool isLeaf) => IsLeaf = isLeaf;

        public bool IsLeaf { get; }

        public List<Subcluster> Subclusters { get; } = new List<Subcluster>();

        public CfNode? PreviousLeaf { get; set; }

        public CfNode? NextLeaf { get; set; }
    }

    /// <summary>The CF tree of scikit-learn's Birch (insert_cf_subcluster and _split_node).</summary>
    private sealed class CfTree
    {
        private readonly double _threshold;
        private readonly int _branchingFactor;
        private readonly int _d;
        private readonly CfNode _dummyLeaf = new CfNode(true);
        private CfNode _root = new CfNode(true);

        public CfTree(double threshold, int branchingFactor, int d)
        {
            _threshold = threshold;
            _branchingFactor = branchingFactor;
            _d = d;
            _dummyLeaf.NextLeaf = _root;
            _root.PreviousLeaf = _dummyLeaf;
        }

        public void Insert(double[] point)
        {
            if (!InsertInto(_root, new Subcluster(point))) return;

            var (first, second) = Split(_root);
            _root = new CfNode(false);
            _root.Subclusters.Add(first);
            _root.Subclusters.Add(second);
        }

        public List<Subcluster> LeafSubclusters()
        {
            var result = new List<Subcluster>();
            for (var leaf = _dummyLeaf.NextLeaf; leaf is not null; leaf = leaf.NextLeaf) result.AddRange(leaf.Subclusters);
            return result;
        }

        /// <summary>Inserts the subcluster under <paramref name="node"/>; true when the node now needs splitting.</summary>
        private bool InsertInto(CfNode node, Subcluster subcluster)
        {
            if (node.Subclusters.Count == 0)
            {
                node.Subclusters.Add(subcluster);
                return false;
            }

            // Closest subcluster by |c|^2 - 2 c.x (first on ties)
            int closest = 0;
            double best = double.PositiveInfinity;
            for (int i = 0; i < node.Subclusters.Count; i++)
            {
                var candidate = node.Subclusters[i];
                double score = -2.0 * Subcluster.Dot(candidate.Centroid, subcluster.Centroid) + candidate.SquaredNorm;
                if (score < best)
                {
                    best = score;
                    closest = i;
                }
            }

            var target = node.Subclusters[closest];
            if (target.Child is not null)
            {
                if (!InsertInto(target.Child, subcluster))
                {
                    target.Update(subcluster);
                    return false;
                }

                var (first, second) = Split(target.Child);
                node.Subclusters[closest] = first;
                node.Subclusters.Add(second);
                return node.Subclusters.Count > _branchingFactor;
            }

            if (target.TryMerge(subcluster, _threshold)) return false;

            node.Subclusters.Add(subcluster);
            return node.Subclusters.Count > _branchingFactor;
        }

        /// <summary>
        /// Splits a node around its two farthest subclusters: each subcluster goes to the seed it is strictly closer
        /// to the first seed than to the second, otherwise to the second.
        /// </summary>
        private (Subcluster First, Subcluster Second) Split(CfNode node)
        {
            var first = new Subcluster(_d) { Child = new CfNode(node.IsLeaf) };
            var second = new Subcluster(_d) { Child = new CfNode(node.IsLeaf) };
            var firstNode = first.Child;
            var secondNode = second.Child;
            if (node.IsLeaf)
            {
                if (node.PreviousLeaf is not null) node.PreviousLeaf.NextLeaf = firstNode;
                firstNode.PreviousLeaf = node.PreviousLeaf;
                firstNode.NextLeaf = secondNode;
                secondNode.PreviousLeaf = firstNode;
                secondNode.NextLeaf = node.NextLeaf;
                if (node.NextLeaf is not null) node.NextLeaf.PreviousLeaf = secondNode;
            }

            // Squared distances |a|^2 + |b|^2 - 2 a.b, clipped at zero with a zero diagonal (first maximum, row-major)
            int count = node.Subclusters.Count;
            var distance = new double[count, count];
            int seedA = 0, seedB = 0;
            double farthest = double.NegativeInfinity;
            for (int i = 0; i < count; i++)
            {
                for (int j = 0; j < count; j++)
                {
                    var a = node.Subclusters[i];
                    var b = node.Subclusters[j];
                    double value = i == j ? 0.0 : Math.Max(0.0, a.SquaredNorm - 2.0 * Subcluster.Dot(a.Centroid, b.Centroid) + b.SquaredNorm);
                    distance[i, j] = value;
                    if (value > farthest)
                    {
                        farthest = value;
                        seedA = i;
                        seedB = j;
                    }
                }
            }

            for (int i = 0; i < count; i++)
            {
                bool toFirst = i == seedA || distance[seedA, i] < distance[seedB, i];
                (toFirst ? firstNode : secondNode).Subclusters.Add(node.Subclusters[i]);
                (toFirst ? first : second).Update(node.Subclusters[i]);
            }

            return (first, second);
        }
    }

    /// <summary>Each row's cluster: the global cluster of its nearest leaf subcluster (scikit-learn's Birch.predict).</summary>
    public override Vector<T> Predict(Matrix<T> x)
    {
        ValidateIsTrained();
        ValidateFeatureCount(x);

        var centers = _subclusterCenters;
        var labels = _subclusterLabels;
        if (centers is null || labels is null || centers.Rows == 0)
        {
            return new Vector<T>(x.Rows);
        }

        var nearest = ClusteringTensorOps.NearestCenters(_options.DistanceMetric ?? new EuclideanDistance<T>(), x, centers);
        return ClusteringTensorOps.FromIntArray<T>(nearest.Select(s => labels[s]).ToArray());
    }

    /// <inheritdoc />
    public override Vector<T> FitPredict(Matrix<T> x)
    {
        Train(x);
        return Labels ?? new Vector<T>(0);
    }

    /// <summary>
    /// Represents a Clustering Feature (CF) entry.
    /// </summary>
    public class CFEntry
    {
        private static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();

        /// <summary>
        /// Number of points in the cluster.
        /// </summary>
        public int N { get; }

        /// <summary>
        /// Linear sum of points.
        /// </summary>
        public T[] LS { get; }

        /// <summary>
        /// Sum of squared norms.
        /// </summary>
        public T SS { get; }

        /// <summary>
        /// Initializes a new CFEntry.
        /// </summary>
        public CFEntry(int n, T[] ls, T ss)
        {
            N = n;
            LS = ls;
            SS = ss;
        }

        /// <summary>
        /// Creates a CFEntry from a single point.
        /// </summary>
        public static CFEntry FromPoint(T[] point)
        {
            var values = Vector<T>.FromArray(point);
            T ss = point.Length == 0 ? NumOps.Zero : CfEngine.DotProduct(values, values);
            return new CFEntry(1, (T[])point.Clone(), ss);
        }

        /// <summary>
        /// Merges two CFEntries.
        /// </summary>
        public static CFEntry Merge(CFEntry a, CFEntry b)
        {
            int d = Math.Max(a.LS.Length, b.LS.Length);
            var ls = d == 0 ? Array.Empty<T>() : CfEngine.Add(PadTo(a.LS, d), PadTo(b.LS, d)).ToArray();
            return new CFEntry(a.N + b.N, ls, NumOps.Add(a.SS, b.SS));
        }

        private static IEngine CfEngine => AiDotNetEngine.Current;

        /// <summary>The values as a length-d vector (zero-padded).</summary>
        private static Vector<T> PadTo(T[] values, int d)
            => values.Length == d
                ? Vector<T>.FromArray(values)
                : Vector<T>.Concatenate(new[] { Vector<T>.FromArray(values), new Vector<T>(d - values.Length) });

        /// <summary>
        /// Computes distance between two CFEntries.
        /// </summary>
        public static T Distance(CFEntry a, CFEntry b)
        {
            // Use centroid distance (shorter centroids are zero-padded)
            var ca = a.Centroid;
            var cb = b.Centroid;

            int d = Math.Max(ca.Length, cb.Length);
            if (d == 0)
            {
                return NumOps.Zero;
            }

            var diff = CfEngine.Subtract(PadTo(ca, d), PadTo(cb, d));
            return NumOps.Sqrt(CfEngine.DotProduct(diff, diff));
        }

        /// <summary>
        /// Gets the centroid of this entry.
        /// </summary>
        public T[] Centroid
        {
            get
            {
                if (N == 0 || LS.Length == 0) return LS;
                return CfEngine.Divide(Vector<T>.FromArray(LS), NumOps.FromDouble(N)).ToArray();
            }
        }

        /// <summary>
        /// Gets the radius of this entry.
        /// </summary>
        public T Radius
        {
            get
            {
                if (N <= 1) return NumOps.Zero;

                // Radius = sqrt((SS/N) - ||LS/N||²)
                var c = Vector<T>.FromArray(Centroid);
                T centroidNormSq = c.Length == 0 ? NumOps.Zero : CfEngine.DotProduct(c, c);

                T nT = NumOps.FromDouble(N);
                T variance = NumOps.Subtract(NumOps.Divide(SS, nT), centroidNormSq);
                return NumOps.GreaterThan(variance, NumOps.Zero) ? NumOps.Sqrt(variance) : NumOps.Zero;
            }
        }
    }

    /// <summary>
    /// Represents a node in the CF-tree.
    /// </summary>
    public class CFNode
    {
        /// <summary>
        /// The entries in this node.
        /// </summary>
        public List<CFEntry> Entries { get; } = new List<CFEntry>();

        /// <summary>
        /// Child nodes (for non-leaf nodes).
        /// </summary>
        public List<CFNode> Children { get; } = new List<CFNode>();

        /// <summary>
        /// Whether this is a leaf node.
        /// </summary>
        public bool IsLeaf { get; set; }

        private readonly int _branchingFactor;
        private readonly T _threshold;

        /// <summary>
        /// Initializes a new CFNode.
        /// </summary>
        public CFNode(int branchingFactor, T threshold, bool isLeaf)
        {
            _branchingFactor = branchingFactor;
            _threshold = threshold;
            IsLeaf = isLeaf;
        }
    }
}
