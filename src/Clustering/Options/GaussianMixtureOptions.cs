using AiDotNet.Attributes;

namespace AiDotNet.Clustering.Options;

/// <summary>
/// The options that every Gaussian mixture has.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>Use <see cref="GMMOptions{T}"/> or <see cref="BayesianGMMOptions{T}"/>.</para>
/// <para><b>For Beginners:</b> These settings say how many groups to look for, which shapes they can have and how the search
/// for them starts.</para>
/// </remarks>
public abstract class GaussianMixtureOptions<T> : IterativeClusteringOptions<T>
{
    /// <summary>Initializes the options with scikit-learn's defaults.</summary>
    protected GaussianMixtureOptions()
    {
        MaxIterations = 100;
        Tolerance = 1e-3;
        NumInitializations = 1;
    }

    /// <summary>
    /// Gets or sets the number of mixture components.
    /// </summary>
    /// <value>The number of Gaussian components. Default is 1, which describes the data by a single Gaussian.</value>
    [PaperDefault(1, Source = "scikit-learn 1.10.0, GaussianMixture and BayesianGaussianMixture: n_components=1")]
    public int NumComponents { get; set; } = 1;

    /// <summary>
    /// Gets or sets the type of covariance parameters to use.
    /// </summary>
    /// <value>The covariance type. Default is Full.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> This controls cluster shape flexibility:
    /// - Full: Each cluster can be any ellipse shape (most flexible)
    /// - Tied: All clusters share the same ellipse shape
    /// - Diagonal: Clusters are axis-aligned ellipses
    /// - Spherical: All clusters are spheres (simplest)
    /// </para>
    /// </remarks>
    [PaperDefault(CovarianceType.Full, Source = "scikit-learn 1.10.0, GaussianMixture and BayesianGaussianMixture: covariance_type='full'")]
    public CovarianceType CovarianceType { get; set; } = CovarianceType.Full;

    /// <summary>
    /// Gets or sets the regularization added to the diagonal of covariance.
    /// </summary>
    /// <value>Regularization value. Default is 1e-6.</value>
    /// <remarks>
    /// Prevents singular covariance matrices that can occur with too few samples.
    /// </remarks>
    [PaperDefault(1e-6, Source = "scikit-learn 1.10.0, GaussianMixture and BayesianGaussianMixture: reg_covar=1e-6")]
    public double RegularizationCovariance { get; set; } = 1e-6;

    /// <summary>
    /// Gets or sets the initialization method.
    /// </summary>
    /// <value>The initialization method. Default is KMeans.</value>
    [PaperDefault(GMMInitMethod.KMeans, Source = "scikit-learn 1.10.0, GaussianMixture and BayesianGaussianMixture: init_params='kmeans'")]
    public GMMInitMethod InitMethod { get; set; } = GMMInitMethod.KMeans;

    /// <summary>
    /// Gets or sets whether training a fitted model again continues from its parameters instead of starting anew.
    /// </summary>
    /// <value>
    /// Default is false. With true, the second and later fits make a single run from the fitted parameters, as long as the
    /// number of components and features is unchanged.
    /// </value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Useful when you fit often on data that changes little, or want to add iterations to a
    /// fit that stopped too early.</para>
    /// </remarks>
    [PaperDefault(false, Source = "scikit-learn 1.10.0, GaussianMixture and BayesianGaussianMixture: warm_start=False")]
    public bool WarmStart { get; set; }
}

/// <summary>
/// Type of covariance parameters to estimate.
/// </summary>
public enum CovarianceType
{
    /// <summary>
    /// Each component has its own general covariance matrix.
    /// Most flexible, captures arbitrary ellipse shapes.
    /// </summary>
    Full,

    /// <summary>
    /// All components share the same general covariance matrix.
    /// Reduces parameters while allowing ellipse shapes.
    /// </summary>
    Tied,

    /// <summary>
    /// Each component has its own diagonal covariance matrix.
    /// Axis-aligned ellipses, fewer parameters than full.
    /// </summary>
    Diagonal,

    /// <summary>
    /// Each component has its own single variance.
    /// Spherical clusters only, fewest parameters.
    /// </summary>
    Spherical
}

/// <summary>
/// Initialization methods for GMM.
/// </summary>
public enum GMMInitMethod
{
    /// <summary>
    /// One k-means run: every row starts in its cluster. The default, and usually the best start.
    /// </summary>
    KMeans = 0,

    /// <summary>
    /// Random membership degrees for every row. All components then start near the middle of the data, so this needs more
    /// iterations and more runs.
    /// </summary>
    Random = 1,

    /// <summary>
    /// The components start at rows picked by k-means++, which spreads them out.
    /// </summary>
    KMeansPlusPlus = 2,

    /// <summary>
    /// The components start at different rows picked at random.
    /// </summary>
    RandomFromData = 3
}
