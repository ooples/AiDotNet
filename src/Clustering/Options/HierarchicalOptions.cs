using AiDotNet.Attributes;
using AiDotNet.Clustering.Interfaces;

namespace AiDotNet.Clustering.Options;

/// <summary>
/// Configuration options for Hierarchical (Agglomerative) clustering.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// Hierarchical clustering builds a tree (dendrogram) of clusters by successively
/// merging or splitting clusters based on distance. Agglomerative clustering
/// starts with each point as its own cluster and merges them bottom-up.
/// </para>
/// <para><b>For Beginners:</b> Hierarchical clustering creates a family tree of data.
///
/// How it works:
/// 1. Start with each point as its own cluster
/// 2. Find the two closest clusters
/// 3. Merge them into one
/// 4. Repeat until desired number of clusters
///
/// The result is a dendrogram (tree diagram) showing how clusters merge.
/// You can cut the tree at different levels to get different numbers of clusters.
///
/// Linkage methods determine "closest":
/// - Single: Nearest points in clusters (chain-like clusters)
/// - Complete: Farthest points in clusters (compact clusters)
/// - Average: Average of all pairwise distances
/// - Ward: Minimizes within-cluster variance (most popular)
/// </para>
/// </remarks>
public class HierarchicalOptions<T> : ClusteringOptions<T>
{
    /// <summary>
    /// Gets or sets the number of clusters to find.
    /// </summary>
    /// <value>The number of clusters. Default is 2.</value>
    /// <remarks>
    /// <para>
    /// The merge tree is always complete, so <c>GetLabelsForNClusters</c> gives any other number of clusters without
    /// another fit. Not used when <see cref="DistanceThreshold"/> is set.
    /// </para>
    /// </remarks>
    [PaperDefault(2, Source = "scikit-learn 1.10.0, AgglomerativeClustering: n_clusters=2")]
    public int NumClusters { get; set; } = 2;

    /// <summary>
    /// Gets or sets the linkage criterion for merging clusters.
    /// </summary>
    /// <value>The linkage method. Default is Ward.</value>
    [PaperDefault(LinkageMethod.Ward, Source = "scikit-learn 1.10.0, AgglomerativeClustering: linkage='ward'")]
    public LinkageMethod Linkage { get; set; } = LinkageMethod.Ward;

    /// <summary>
    /// Gets or sets the distance threshold for cluster formation.
    /// </summary>
    /// <value>
    /// Clusters whose distance is at or above this value are not merged, and the data decides the number of clusters.
    /// Null by default. Overrides <see cref="NumClusters"/>.
    /// </value>
    public double? DistanceThreshold { get; set; }

    /// <summary>
    /// Gets or sets the connectivity constraint matrix.
    /// </summary>
    /// <value>
    /// A matrix with a row and a column for each training row. A value other than zero makes two rows neighbors, and only
    /// clusters with neighboring rows are merged, for example adjacent pixels or regions. Groups without any link are
    /// joined through their closest rows, as in scikit-learn; <c>ConnectedComponents</c> of the model counts them. Works
    /// with Ward, complete, average and single linkage. Null by default. For many rows, <see cref="ConnectivityPairs"/>
    /// needs far less memory.
    /// </value>
    public Matrix<T>? Connectivity { get; set; }

    /// <summary>
    /// Gets or sets the pairs of neighboring rows, the sparse form of <see cref="Connectivity"/>.
    /// </summary>
    /// <value>
    /// Row numbers from 0. The order within a pair does not matter, and repeated pairs count once. Null by default. Only one
    /// of <see cref="Connectivity"/>, this and <see cref="ConnectivityNeighbors"/> can be set.
    /// </value>
    public IReadOnlyList<(int Row1, int Row2)>? ConnectivityPairs { get; set; }

    /// <summary>
    /// Gets or sets how many nearest rows count as the neighbors of each row.
    /// </summary>
    /// <value>
    /// Two rows are neighbors if either is among the nearest of the other, by the distance metric of the model. The same as
    /// passing scikit-learn's <c>kneighbors_graph</c> as connectivity. Null by default, for no constraint.
    /// </value>
    public int? ConnectivityNeighbors { get; set; }

    /// <summary>
    /// Gets or sets whether merging goes on until one cluster is left.
    /// </summary>
    /// <value>
    /// Default is true. With false, a fit with neighbor constraints stops at <see cref="NumClusters"/>, and
    /// <c>GetLabelsForNClusters</c> cannot give fewer clusters. The clusters
    /// are the same, but can be numbered differently.
    /// </value>
    /// <remarks>
    /// Stopping early only helps with very many clusters. For 20,000 rows with 10 neighbors each, average and complete
    /// linkage took about half the time at 2,000 clusters and no less at 100. Ward linkage gained nothing.
    /// Without neighbor constraints the tree is always complete. Cannot be false together with
    /// <see cref="DistanceThreshold"/>.
    /// </remarks>
    [PaperDefault(true, Source = "scikit-learn 1.10.0, AgglomerativeClustering: compute_full_tree='auto' is True below 100 clusters")]
    public bool BuildFullTree { get; set; } = true;
}

/// <summary>
/// Linkage methods for hierarchical clustering.
/// </summary>
/// <remarks>
/// <para>
/// The linkage method determines how the distance between two clusters is computed.
/// Different methods lead to different cluster shapes and behaviors.
/// </para>
/// </remarks>
public enum LinkageMethod
{
    /// <summary>
    /// Ward's minimum variance method.
    /// Minimizes within-cluster variance. Creates compact, spherical clusters.
    /// This is the most commonly used method and works well for most cases.
    /// </summary>
    Ward,

    /// <summary>
    /// Complete linkage (farthest neighbor).
    /// Uses maximum distance between points in different clusters.
    /// Creates compact clusters, but sensitive to outliers.
    /// </summary>
    Complete,

    /// <summary>
    /// Average linkage (UPGMA).
    /// Uses average distance between all pairs of points in different clusters.
    /// Good balance between single and complete linkage.
    /// </summary>
    Average,

    /// <summary>
    /// Single linkage (nearest neighbor).
    /// Uses minimum distance between points in different clusters.
    /// Can create "chaining" effect with elongated clusters.
    /// </summary>
    Single,

    /// <summary>
    /// Weighted average linkage (WPGMA).
    /// Averages the distances of the two merged clusters equally, whatever their sizes.
    /// </summary>
    Weighted,

    /// <summary>
    /// Centroid linkage (UPGMC).
    /// Uses the Euclidean distance between cluster centroids.
    /// A merge can have a smaller distance than the one before it.
    /// </summary>
    Centroid,

    /// <summary>
    /// Median linkage (WPGMC).
    /// Like centroid linkage, but the center of a merged cluster is the midpoint of the two centers.
    /// Needs the Euclidean distance.
    /// </summary>
    Median
}
