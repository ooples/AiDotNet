using AiDotNet.Attributes;
using AiDotNet.Models.Options;

namespace AiDotNet.Clustering.Ensemble;

/// <summary>
/// Configuration options for Consensus (Ensemble) Clustering.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// Consensus clustering combines multiple clustering solutions to produce
/// a more robust final clustering. It works by aggregating partitions from
/// different algorithms or the same algorithm with different parameters.
/// </para>
/// <para><b>For Beginners:</b> Ensemble clustering is like taking a vote.
///
/// The idea:
/// 1. Run multiple clustering algorithms (or same algorithm multiple times)
/// 2. Each gives a different answer
/// 3. Combine the answers to get a more reliable result
///
/// Why it works:
/// - Different algorithms have different strengths
/// - Random initialization can give different results
/// - Combining reduces the impact of any single bad result
///
/// Common approaches:
/// - Co-association matrix: How often are points clustered together?
/// - Voting: Which cluster assignment is most popular?
/// </para>
/// </remarks>
public class ConsensusClusteringOptions<T> : ModelOptions
{
    /// <summary>
    /// Gets or sets the number of base clusterings to generate.
    /// </summary>
    /// <value>Number of base clusterings. Default is 10.</value>
    [PaperDefault(10, Source = "AiDotNet library default: base clustering ensemble size (Strehl & Ghosh 2003 evaluate varying ensemble sizes across experiments)")]
    public int NumBaseClusterings { get; set; } = 10;

    /// <summary>
    /// Gets or sets the consensus method.
    /// </summary>
    /// <value>Consensus method. Default is CoAssociation.</value>
    /// <remarks>
    /// CoAssociation and EvidenceAccumulation build the co-association matrix of NumBaseClusterings k-means runs
    /// with a random k in [2, sqrt(n)) and partition it with FinalAlgorithm. Voting runs k-means with k =
    /// NumClusters (which it requires), relabels each run onto the running votes and ignores FinalAlgorithm.
    /// </remarks>
    [PaperDefault(ConsensusMethod.CoAssociation, Source = "Fred & Jain 2005 (IEEE TPAMI 27(6):835-850): co-association matrix consensus")]
    public ConsensusMethod Method { get; set; } = ConsensusMethod.CoAssociation;

    /// <summary>
    /// Gets or sets the final clustering algorithm applied to the co-association matrix.
    /// </summary>
    /// <value>Final algorithm. Default is Hierarchical.</value>
    /// <remarks>Not used by ConsensusMethod.Voting.</remarks>
    [PaperDefault(FinalClusteringAlgorithm.Hierarchical, Source = "Fred & Jain 2005 (IEEE TPAMI 27(6):835-850): hierarchical clustering on 1 - C")]
    public FinalClusteringAlgorithm FinalAlgorithm { get; set; } = FinalClusteringAlgorithm.Hierarchical;

    /// <summary>
    /// Gets or sets the target number of clusters.
    /// </summary>
    /// <value>Target clusters, or null for automatic.</value>
    public int? NumClusters { get; set; }

}

/// <summary>
/// Methods for combining multiple clusterings.
/// </summary>
public enum ConsensusMethod
{
    /// <summary>
    /// Co-association matrix (the fraction of runs that put each pair together), partitioned by FinalAlgorithm;
    /// Hierarchical uses average linkage on 1 - C.
    /// </summary>
    CoAssociation,

    /// <summary>
    /// Evidence accumulation (Fred and Jain 2005): the co-association matrix, with single linkage on 1 - C when
    /// FinalAlgorithm is Hierarchical (EAC-SL). With Spectral it is the same as CoAssociation.
    /// </summary>
    EvidenceAccumulation,

    /// <summary>
    /// Cumulative voting (Dudoit and Fridlyand 2003): runs with k = NumClusters are relabelled by Hungarian
    /// matching onto the running votes; each point takes its most-voted label. Requires NumClusters.
    /// </summary>
    Voting
}

/// <summary>
/// Algorithm for final clustering of consensus matrix.
/// </summary>
public enum FinalClusteringAlgorithm
{
    /// <summary>
    /// Agglomerative clustering of 1 - C (average linkage, or single linkage for EvidenceAccumulation).
    /// </summary>
    Hierarchical,

    /// <summary>
    /// Spectral clustering with the co-association matrix as the precomputed affinity.
    /// </summary>
    Spectral
}
