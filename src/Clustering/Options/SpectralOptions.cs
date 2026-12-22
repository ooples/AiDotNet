using AiDotNet.Attributes;
using AiDotNet.Clustering.Interfaces;

namespace AiDotNet.Clustering.Options;

/// <summary>
/// Configuration options for Spectral Clustering.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// Spectral clustering uses the eigenvalues of a similarity matrix to perform
/// dimensionality reduction before clustering. It can find non-convex clusters
/// that K-Means cannot.
/// </para>
/// <para><b>For Beginners:</b> Spectral clustering finds clusters by analyzing connections.
///
/// Think of your data as a graph where:
/// - Each point is a node
/// - Similar points are connected by edges
/// - Clusters are groups of densely connected nodes
///
/// The algorithm:
/// 1. Build a similarity graph (like a social network)
/// 2. Find the "natural cuts" in this graph
/// 3. These cuts define your clusters
///
/// When to use:
/// - Clusters have unusual shapes (crescents, spirals)
/// - You can define a good similarity measure
/// - Data has clear connectivity patterns
/// </para>
/// </remarks>
public class SpectralOptions<T> : IterativeClusteringOptions<T>
{
    /// <summary>
    /// Initializes a new instance of SpectralOptions.
    /// </summary>
    public SpectralOptions()
    {
        MaxIterations = 300; // For internal KMeans
    }

    /// <summary>
    /// Gets or sets the number of clusters.
    /// </summary>
    /// <value>Number of clusters. Default is 8.</value>
    [PaperDefault(8, Source = "scikit-learn 1.10.0, SpectralClustering: n_clusters=8")]
    public int NumClusters { get; set; } = 8;

    /// <summary>
    /// Gets or sets the affinity/similarity method.
    /// </summary>
    /// <value>Affinity method. Default is RBF.</value>
    [PaperDefault(AffinityType.RBF, Source = "scikit-learn 1.10.0, SpectralClustering: affinity='rbf'")]
    public AffinityType Affinity { get; set; } = AffinityType.RBF;

    /// <summary>
    /// Gets or sets how many eigenvectors make up the embedding.
    /// </summary>
    /// <value>Null, the default, uses as many as <see cref="NumClusters"/>.</value>
    public int? NumComponents { get; set; }

    /// <summary>
    /// Gets or sets the gamma parameter of the RBF, polynomial and sigmoid kernels.
    /// </summary>
    /// <value>
    /// Gamma value. Default is 1.0, scikit-learn's SpectralClustering default. Set null for the data-scaled
    /// "scale" heuristic, 1 / (sum of the per-feature variances), or 1/n_features when every feature is constant;
    /// it suits features in large units, where gamma = 1.0 leaves almost every pair of points unconnected.
    /// </value>
    [PaperDefault(1.0, Source = "scikit-learn 1.10.0, SpectralClustering: gamma=1.0")]
    public double? Gamma { get; set; } = 1.0;

    /// <summary>
    /// Gets or sets the exponent of the polynomial kernel.
    /// </summary>
    /// <value>Default is 3. The other affinities ignore it.</value>
    [PaperDefault(3.0, Source = "scikit-learn 1.10.0, SpectralClustering: degree=3")]
    public double Degree { get; set; } = 3;

    /// <summary>
    /// Gets or sets the constant that the polynomial and sigmoid kernels add to the scaled product of two rows.
    /// </summary>
    /// <value>Default is 1. The other affinities ignore it.</value>
    [PaperDefault(1.0, Source = "scikit-learn 1.10.0, SpectralClustering: coef0=1")]
    public double Coef0 { get; set; } = 1;

    /// <summary>
    /// Gets or sets the number of neighbors for nearest neighbors affinity.
    /// </summary>
    /// <value>Number of neighbors, counting the row itself. Default is 10.</value>
    [PaperDefault(10, Source = "scikit-learn 1.10.0, SpectralClustering: n_neighbors=10")]
    public int NumNeighbors { get; set; } = 10;

    /// <summary>
    /// Gets or sets the eigenvalue solver method.
    /// </summary>
    /// <value>Eigen solver. Default is Arpack.</value>
    [PaperDefault(EigenSolver.Arpack, Source = "scikit-learn 1.10.0, SpectralClustering: eigen_solver=None, which means 'arpack'")]
    public EigenSolver EigenSolver { get; set; } = EigenSolver.Arpack;

    /// <summary>
    /// Gets or sets how exact the eigenvectors of the iterative solvers must be.
    /// </summary>
    /// <value>
    /// The largest residual relative to the size of the matrix. Null, the default, or 0 means 1e-10.
    /// <see cref="EigenSolver.Full"/> ignores it.
    /// </value>
    public double? EigenTolerance { get; set; }

    /// <summary>
    /// Gets or sets the type of Laplacian normalization.
    /// </summary>
    /// <value>Normalization type. Default is RandomWalk, which is what scikit-learn computes.</value>
    [PaperDefault(LaplacianNormalization.RandomWalk, Source = "scikit-learn 1.10.0, spectral_embedding: norm_laplacian=True")]
    public LaplacianNormalization Normalization { get; set; } = LaplacianNormalization.RandomWalk;

    /// <summary>
    /// Gets or sets the assignment strategy after spectral embedding.
    /// </summary>
    /// <value>Assignment method. Default is KMeans.</value>
    [PaperDefault(SpectralAssignment.KMeans, Source = "scikit-learn 1.10.0, SpectralClustering: assign_labels='kmeans'")]
    public SpectralAssignment AssignLabels { get; set; } = SpectralAssignment.KMeans;
}

/// <summary>
/// How similar two rows are.
/// </summary>
public enum AffinityType
{
    /// <summary>exp(-gamma * distance²).</summary>
    RBF = 0,

    /// <summary>
    /// 1 if each of two rows is among the nearest of the other, 0.5 if only one is, else 0. Needs little memory.
    /// </summary>
    NearestNeighbors = 1,

    /// <summary>The input is the matrix of affinities itself.</summary>
    Precomputed = 2,

    /// <summary>(gamma * x·y + coef0)^degree. The affinities of each row must not add up to less than zero.</summary>
    Polynomial = 3,

    /// <summary>tanh(gamma * x·y + coef0). The affinities of each row must not add up to less than zero.</summary>
    Sigmoid = 4,

    /// <summary>The input is a matrix of distances, from which the nearest neighbors are taken.</summary>
    PrecomputedNearestNeighbors = 5
}

/// <summary>
/// How the eigenvectors are computed. All find the same ones; they differ in speed and memory.
/// </summary>
public enum EigenSolver
{
    /// <summary>
    /// Block Krylov iteration with restarts, the kind of method ARPACK uses. Suits most data.
    /// </summary>
    Arpack = 0,

    /// <summary>
    /// Locally optimal block conjugate gradient. Keeps fewer vectors in memory and can need more iterations.
    /// </summary>
    Lobpcg = 1,

    /// <summary>
    /// LOBPCG with an algebraic multigrid preconditioner. Needs the fewest iterations on large graphs with few links per
    /// row, such as <see cref="AffinityType.NearestNeighbors"/>.
    /// </summary>
    Amg = 2,

    /// <summary>
    /// Every eigenvector, by a direct method. Exact, but the time grows with the cube of the number of rows.
    /// </summary>
    Full = 3
}

/// <summary>
/// Laplacian matrix normalization types.
/// </summary>
public enum LaplacianNormalization
{
    /// <summary>L = D - W. Clusters are balanced by their number of rows.</summary>
    Unnormalized = 0,

    /// <summary>
    /// Ng, Jordan and Weiss (2002): the eigenvectors of L = D^(-1/2) (D - W) D^(-1/2), with each row scaled to length 1.
    /// </summary>
    Normalized = 1,

    /// <summary>
    /// Shi and Malik (2000), the normalized cut: the eigenvectors of L = D^(-1) (D - W), the random walk on the graph. This
    /// is scikit-learn's method.
    /// </summary>
    RandomWalk = 2
}

/// <summary>
/// Label assignment methods after spectral embedding.
/// </summary>
public enum SpectralAssignment
{
    /// <summary>K-means on the embedding. Depends on the random seed.</summary>
    KMeans = 0,

    /// <summary>
    /// Searches the rotation that brings the embedding closest to a table of zeros and ones (Yu and Shi 2003). Less
    /// sensitive to the random seed than k-means.
    /// </summary>
    Discretize = 1,

    /// <summary>
    /// Reads the clusters from a QR factorization with pivoting (Damle, Minden and Ying 2019). Uses no random numbers.
    /// </summary>
    ClusterQR = 2
}
