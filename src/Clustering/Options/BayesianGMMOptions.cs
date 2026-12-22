using AiDotNet.Attributes;

namespace AiDotNet.Clustering.Options;

/// <summary>
/// Configuration options for the Bayesian Gaussian mixture.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// A prior is what the model assumes before it sees the data. Every prior left at null follows from the data, as in
/// scikit-learn. <c>Tolerance</c> applies to the lower bound, which is a sum over the rows and not a mean.
/// </para>
/// <para><b>For Beginners:</b> Set <c>NumComponents</c> to more groups than you expect. To get fewer groups, lower
/// <see cref="WeightConcentrationPrior"/>; to get more, raise it. The other priors rarely need a change.</para>
/// </remarks>
[PaperDefault(nameof(MaxIterations), 100, Source = "scikit-learn 1.10.0, BayesianGaussianMixture: max_iter=100")]
[PaperDefault(nameof(Tolerance), 1e-3, Source = "scikit-learn 1.10.0, BayesianGaussianMixture: tol=1e-3")]
[PaperDefault(nameof(NumInitializations), 1, Source = "scikit-learn 1.10.0, BayesianGaussianMixture: n_init=1")]
public class BayesianGMMOptions<T> : GaussianMixtureOptions<T>
{
    /// <summary>
    /// Gets or sets which distribution the weights have before the data is seen.
    /// </summary>
    /// <value>Default is DirichletProcess.</value>
    [PaperDefault(WeightConcentrationPriorType.DirichletProcess, Source = "scikit-learn 1.10.0, BayesianGaussianMixture: weight_concentration_prior_type='dirichlet_process'")]
    public WeightConcentrationPriorType WeightConcentrationPriorType { get; set; } = WeightConcentrationPriorType.DirichletProcess;

    /// <summary>
    /// Gets or sets how many components the model expects to use: low values favor few, high values many.
    /// </summary>
    /// <value>A positive number, or null (the default) for 1 / NumComponents.</value>
    public double? WeightConcentrationPrior { get; set; }

    /// <summary>
    /// Gets or sets how strongly the means are pulled to <see cref="MeanPrior"/>, as a number of rows.
    /// </summary>
    /// <value>A positive number, or null (the default) for 1.</value>
    public double? MeanPrecisionPrior { get; set; }

    /// <summary>
    /// Gets or sets where the means are expected.
    /// </summary>
    /// <value>One value per feature, or null (the default) for the mean of the data.</value>
    public Vector<T>? MeanPrior { get; set; }

    /// <summary>
    /// Gets or sets how strongly the covariances are pulled to <see cref="CovariancePrior"/>, as a number of rows.
    /// </summary>
    /// <value>A number greater than the number of features minus 1, or null (the default) for the number of features.</value>
    public double? DegreesOfFreedomPrior { get; set; }

    /// <summary>
    /// Gets or sets the covariance that is expected, times <see cref="DegreesOfFreedomPrior"/>.
    /// </summary>
    /// <value>
    /// Null (the default) for the covariance of the data, or a tensor whose shape depends on <c>CovarianceType</c>:
    /// [features, features] for Full and Tied, [features] for Diagonal and [1] for Spherical.
    /// </value>
    public Tensor<T>? CovariancePrior { get; set; }

    /// <summary>
    /// Gets or sets the weight below which a component is removed after the fit.
    /// </summary>
    /// <value>At least 0 and less than 1. Default is 0, which keeps every component, as scikit-learn does.</value>
    /// <remarks>
    /// <para>The model then has only the remaining components, and <c>NumClusters</c> is their number. The heaviest one always
    /// stays. After a removal, a fit with <c>WarmStart</c> starts anew.</para>
    /// <para><b>For Beginners:</b> A value such as 0.01 removes groups that hold less than about 1% of the data.</para>
    /// </remarks>
    public double MinimumWeight { get; set; }
}

/// <summary>
/// The prior distribution of the weights of a Bayesian Gaussian mixture.
/// </summary>
public enum WeightConcentrationPriorType
{
    /// <summary>
    /// An approximate Dirichlet process: the components are ordered, and later ones get less weight. Unneeded components
    /// nearly disappear, so the result depends little on NumComponents.
    /// </summary>
    DirichletProcess = 0,

    /// <summary>
    /// A Dirichlet distribution over a fixed number of components, which treats them all alike.
    /// </summary>
    DirichletDistribution = 1
}
