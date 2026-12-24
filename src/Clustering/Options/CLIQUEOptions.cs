using AiDotNet.Attributes;
namespace AiDotNet.Clustering.Options;

/// <summary>
/// Configuration options for CLIQUE subspace clustering.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// CLIQUE (CLustering In QUEst) is a grid-based, density-based algorithm
/// for identifying clusters in subspaces of high-dimensional data.
/// </para>
/// <para><b>For Beginners:</b> CLIQUE finds clusters that may only exist in some dimensions:
/// - Divides each dimension into bins (like a grid)
/// - Finds dense cells (many points in a small region)
/// - Connects adjacent dense cells into clusters
/// - Works bottom-up: starts with 1D, extends to 2D, 3D, etc.
///
/// Key insight: Sometimes clusters only appear when looking at a few features,
/// not all of them. CLIQUE finds these hidden patterns.
/// </para>
/// </remarks>
public class CLIQUEOptions<T> : ClusteringOptions<T>
{
    /// <summary>
    /// Gets or sets the number of intervals (bins) per dimension.
    /// </summary>
    /// <value>Number of grid cells per dimension. Default is 10.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> More intervals = finer grid = can find smaller clusters,
    /// but also more computation. Fewer intervals = faster but may miss small patterns.
    /// </para>
    /// </remarks>
    [PaperDefault(10, Source = "Agrawal et al. 1998, section 4.4, real data: 10 intervals")]
    public int NumIntervals { get; set; } = 10;

    /// <summary>
    /// Gets or sets the density threshold as a fraction of total points.
    /// </summary>
    /// <value>
    /// A cell is dense if more than this fraction of the points is in it.
    /// Default is 0.01 (1% of points), as in the paper's tests on real data. One point alone never makes a unit dense.
    /// </value>
    /// <remarks>
    /// <para><b>For Beginners:</b> This controls what counts as "dense":
    /// - Higher threshold = only very crowded regions become clusters
    /// - Lower threshold = more regions qualify as clusters
    /// Start with 0.01 and adjust based on results. With many features a low threshold finds clusters in very many
    /// combinations of them: raise it, or set MaxSubspaceDimensions or PruneSubspaces, if the training stops at MaxSubspaces.
    /// </para>
    /// </remarks>
    [PaperDefault(0.01, Source = "Agrawal et al. 1998, section 4.4, real data: selectivity threshold of 1%")]
    public double DensityThreshold { get; set; } = 0.01;

    /// <summary>
    /// Gets or sets the minimum number of points for a dense unit.
    /// </summary>
    /// <value>
    /// Minimum point count for a cell to be dense. Default is 0 (use fraction instead).
    /// </value>
    /// <remarks>
    /// <para>
    /// If set to a positive value, this overrides DensityThreshold.
    /// Useful when you want an absolute minimum rather than a fraction.
    /// </para>
    /// </remarks>
    public int MinPoints { get; set; } = 0;

    /// <summary>
    /// Gets or sets the maximum subspace dimensionality to explore.
    /// </summary>
    /// <value>
    /// Maximum number of dimensions to combine. Default is 0 (all dimensions).
    /// </value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Limits how many features can be combined:
    /// - Setting to 2 only finds clusters in pairs of features
    /// - Setting to 3 finds clusters in up to 3 features at once
    /// - 0 means no limit (but exponentially slower with more features)
    /// </para>
    /// </remarks>
    [PaperDefault(0, Source = "Agrawal et al. 1998: units grow until none is dense")]
    public int MaxSubspaceDimensions { get; set; } = 0;

    /// <summary>
    /// Gets or sets the share of the rows that must be in clusters of the subspace that gives the labels.
    /// </summary>
    /// <value>
    /// Between 0 and 1. Default is 0.5. The labels come from the subspace with the most rows in clusters, with one dimension more
    /// for as long as the best subspace still reaches this share. With 0 they come from the largest number of
    /// dimensions that has clusters. If no single dimension reaches the share, the best single dimension is used.
    /// </value>
    /// <remarks>
    /// <para>
    /// The paper does not label rows: it reports the clusters of every subspace and prefers subspaces whose clusters hold many
    /// rows. The limit of one half is this library's choice.
    /// </para>
    /// <para><b>For Beginners:</b> More features describe a group better, but fewer rows then fall in crowded cells.
    /// - Raise this to get fewer rows without a group (label -1)
    /// - Lower it to describe the groups by more features
    /// </para>
    /// </remarks>
    public double MinLabelCoverage { get; set; } = 0.5;

    /// <summary>
    /// Gets or sets whether each round keeps only the subspaces whose dense units hold many rows.
    /// </summary>
    /// <value>Default is false, which searches every subspace that can have dense units.</value>
    /// <remarks>
    /// <para>
    /// This is the pruning of section 3.1.2 of the paper. The subspaces of one size are sorted by the rows in their dense
    /// units and cut in two where the description of both parts is shortest. It makes training on many features much faster,
    /// but can miss clusters, as the paper also says.
    /// </para>
    /// <para><b>For Beginners:</b> Turn this on if your data has more than about 12 features and training is too slow.
    /// </para>
    /// </remarks>
    public bool PruneSubspaces { get; set; } = false;

    /// <summary>
    /// Gets or sets how many subspaces with dense units training may find before it stops with an error.
    /// </summary>
    /// <value>Default is 20000. 0 means no limit.</value>
    /// <remarks>
    /// <para>
    /// The number of subspaces can double with every feature, and each one takes time and memory for all rows. Without a limit,
    /// training on many features can run for hours or use up the memory. With 10000 rows or more, training first searches 2000
    /// random rows with a stricter threshold, and stops there if even those have too many subspaces.
    /// </para>
    /// <para><b>For Beginners:</b> If you see this error, limit the search with MaxSubspaceDimensions, raise DensityThreshold or
    /// turn on PruneSubspaces. Raise this limit only if you have the time and memory for a longer search.
    /// </para>
    /// </remarks>
    public int MaxSubspaces { get; set; } = 20000;
}
