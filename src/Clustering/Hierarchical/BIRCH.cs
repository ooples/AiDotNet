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
public partial class BIRCH<T> : ClusteringBase<T>, IPartialFitModel<Matrix<T>>
{
    private readonly BIRCHOptions<T> _options;

    /// <inheritdoc/>
    public override ModelOptions GetOptions() => _options;
    private List<CFEntry>? _leafEntries;
    private Matrix<T>? _subclusterCenters;
    private int[]? _subclusterLabels;
    [AiDotNet.Attributes.Scratch] // declared in RegisterState as arrays
    private CfTree? _tree;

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
    public override IFullModel<T, Matrix<T>, Vector<T>> WithParameters(Vector<T> parameters)
    {
        var newInstance = (BIRCH<T>)CreateNewInstance();
        newInstance.SetParameters(parameters);
        return newInstance;
    }

    /// <inheritdoc />
    protected override void RegisterState(AiDotNet.Models.ModelStateRegistry<T> state)
    {
        base.RegisterState(state);
        ClearInOlderFiles(state, "BIRCH._subclusterCenters", () => _subclusterCenters = null);
        state.ResetWhenAbsent("BIRCH._subclusterLabels", () => _subclusterLabels = null);
        state.DeclareObject<CfTree.State>(
            "BIRCH._tree", () => _tree?.ToState(),
            saved => _tree = saved is null ? null : CfTree.FromState(saved));
        state.ResetWhenAbsent("BIRCH._tree", () => _tree = null);
    }

    /// <inheritdoc />
    public override void Train(Matrix<T> x, Vector<T> y)
    {
        x = TrainingColumns(x);
        _tree = null;
        Insert(x);
    }

    /// <summary>
    /// Adds rows to the tree and repeats the global clustering step. The first call starts the tree.
    /// </summary>
    /// <param name="x">The new rows, with the same columns as before.</param>
    /// <remarks>
    /// <para>
    /// Calls with parts of the data give the same tree as one call to Train with all of it in the same order. The labels are
    /// those of the new rows, and cluster numbers can change from call to call. Same as scikit-learn's <c>partial_fit</c>.
    /// </para>
    /// <para><b>For Beginners:</b> Use this when the data arrives in pieces or does not fit in memory: call it once per
    /// piece. The model can predict after each call.
    /// </para>
    /// </remarks>
    public void PartialFit(Matrix<T> x)
    {
        if (IsTrained && _tree is null)
        {
            throw new InvalidOperationException(
                "This model was saved by a release that left out the tree, so training cannot continue. Call Train with all rows.");
        }

        // A changed feature selection discards the fit, and the old tree with it.
        if (!IsTrained) _tree = null;
        if (_tree is not null && SelectedColumns(x).Columns != NumFeatures)
        {
            throw new ArgumentException($"The tree has {NumFeatures} columns, the new rows {x.Columns}.", nameof(x));
        }

        x = TrainingColumns(x, continues: _tree is not null);
        Insert(x);
    }

    // Builds the CF tree row by row (Zhang et al. 1996), as scikit-learn's Birch does: a row joins the closest leaf
    // subcluster when the merged radius stays within Threshold, a full node splits around its two farthest subclusters,
    // and a split propagates up to the root.
    private void Insert(Matrix<T> x)
    {
        int n = x.Rows, d = x.Columns;
        ValidateFit(n);
        var rows = HostDoubles.Of(x);
        HostDoubles.RequireFinite(rows, "Input data contains NaN or Infinity values.");
        NumFeatures = d;
        var tree = _tree ??= new CfTree(_options.Threshold, _options.BranchingFactor, d);
        for (int i = 0; i < n; i++) tree.Insert(new ArraySegment<double>(rows, i * d, d).ToArray());

        // Leaf subclusters, leaf by leaf from the left
        var leaves = tree.LeafSubclusters();
        int count = leaves.Count;
        var linearSums = HostDoubles.ToMatrix<T>(leaves.SelectMany(leaf => leaf.LinearSum).ToArray(), count, d);
        var squaredSums = HostDoubles.ToVector<T>(leaves.Select(leaf => leaf.SquaredSum).ToArray()).ToArray();
        _leafEntries = Enumerable.Range(0, count)
            .Select(i => new CFEntry(leaves[i].Count, linearSums.GetRow(i).ToArray(), squaredSums[i]))
            .ToList();
        _subclusterCenters = HostDoubles.ToMatrix<T>(leaves.SelectMany(leaf => leaf.Centroid).ToArray(), count, d);

        // Global step: Ward agglomeration of the subcluster centroids into NumClusters (scikit-learn's default global
        // clusterer). With no NumClusters, or fewer subclusters than that, every subcluster is a cluster.
        if (_options.NumClusters is { } clusters && clusters <= count)
        {
            var global = new AgglomerativeClustering<T>(new HierarchicalOptions<T>
            {
                NumClusters = clusters,
                Linkage = LinkageMethod.Ward,
                PredictionRule = ClusterPredictionRule.NearestCenter // only its labels are used
            });
            global.Train(_subclusterCenters, new Vector<T>(count));
            _subclusterLabels = ClusteringTensorOps.ToIntArray(
                global.Labels ?? throw new InvalidOperationException("The global clustering gave no labels."));
            NumClusters = clusters;
        }
        else
        {
            _subclusterLabels = Enumerable.Range(0, count).ToArray();
            NumClusters = count;
        }

        // Cluster centers: the mean of each cluster's rows
        var centers = new double[NumClusters * d];
        var sizes = new double[NumClusters];
        for (int i = 0; i < count; i++)
        {
            int cluster = _subclusterLabels[i];
            sizes[cluster] += leaves[i].Count;
            for (int c = 0; c < d; c++) centers[cluster * d + c] += leaves[i].LinearSum[c];
        }

        for (int at = 0; at < centers.Length; at++) centers[at] /= sizes[at / d];
        ClusterCenters = HostDoubles.ToMatrix<T>(centers, NumClusters, d);

        IsTrained = true;
        Labels = _options.ComputeLabels ? NearestSubclusterLabels(x) : null;
    }

    private void ValidateFit(int rows)
    {
        if (rows == 0) throw new ArgumentException("BIRCH needs at least one row.");
        if (_options.BranchingFactor < 2)
        {
            throw new ArgumentException($"BranchingFactor must be at least 2, not {_options.BranchingFactor}.");
        }

        if (!(_options.Threshold > 0)) throw new ArgumentException($"Threshold must be above zero, not {_options.Threshold}.");
        if (_options.NumClusters is < 1)
        {
            throw new ArgumentException($"NumClusters must be at least 1 or null, not {_options.NumClusters}.");
        }
    }

    /// <summary>Each row's cluster: the global cluster of its nearest leaf subcluster (scikit-learn's Birch.predict).</summary>
    public override Vector<T> Predict(Matrix<T> x)
    {
        x = SelectedColumns(x);
        ValidateIsTrained();
        return _subclusterCenters is null ? PredictByCenters(x) : NearestSubclusterLabels(x);
    }

    private Vector<T> NearestSubclusterLabels(Matrix<T> x)
    {
        if (_subclusterCenters is not { } centers || _subclusterLabels is not { } labels)
        {
            throw new InvalidOperationException("The model has no subclusters. Train it first.");
        }

        var nearest = ClusteringTensorOps.NearestCenters(_options.DistanceMetric ?? new EuclideanDistance<T>(), x, centers);
        return ClusteringTensorOps.FromIntArray<T>(nearest.Select(subcluster => labels[subcluster]).ToArray());
    }

    /// <inheritdoc />
    public override Vector<T> FitPredict(Matrix<T> x)
    {
        Train(x);
        return Labels ?? Predict(x);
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
}
