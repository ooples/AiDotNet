using AiDotNet.Attributes;
using AiDotNet.Clustering.Base;
using AiDotNet.Clustering.Options;
using AiDotNet.Clustering.Partitioning;
using AiDotNet.Enums;
using AiDotNet.Extensions;
using AiDotNet.Interfaces;

namespace AiDotNet.Clustering.Probabilistic;

/// <summary>
/// Gaussian Mixture Model clustering using Expectation-Maximization.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// GMM represents data as a mixture of Gaussian distributions. Each cluster is
/// characterized by its mean, covariance, and mixing weight. The EM algorithm
/// iteratively refines these parameters.
/// </para>
/// <para>
/// Algorithm steps (EM):
/// 1. Start from responsibilities (by default the clusters of one k-means run) and estimate the parameters from them
/// 2. E-step: Compute the responsibility of each component for each point
/// 3. M-step: Update the parameters to maximize the expected log-likelihood
/// 4. Repeat until the mean log-likelihood per row changes by less than <c>Tolerance</c>
/// </para>
/// <para>
/// Defaults and results follow scikit-learn's <c>GaussianMixture</c>. The fit computes in double whatever
/// <typeparamref name="T"/> is. <c>LowerBound</c> is the mean log-likelihood per row that the best run reached. It belongs
/// to the last E step, so it is that of the parameters just before the last update.
/// </para>
/// <para><b>For Beginners:</b> GMM is like soft K-Means.
///
/// Instead of saying "this point belongs to cluster 2", GMM says
/// "this point has 70% chance of cluster 2, 25% chance of cluster 1, 5% chance of cluster 3".
///
/// This is useful when:
/// - Clusters overlap (points could belong to multiple groups)
/// - Clusters have different shapes (some wide, some narrow)
/// - You need uncertainty estimates for cluster assignments
///
/// The EM algorithm works by:
/// - E-step: For each point, estimate probability of belonging to each cluster
/// - M-step: Update cluster parameters based on these probabilities
/// - Repeat until stable
/// </para>
/// <para><b>Privacy:</b> a saved file contains the weights, means and covariances, not the training rows, unless
/// <see cref="ClusteringOptions{T}.SaveTrainingRows"/> is set. A component that holds a single row has that row as its
/// mean.</para>
/// </remarks>
/// <example>
/// <code>
/// var dataMatrix = new Matrix&lt;double&gt;(new double[,] { { 1.0, 2.0 }, { 1.5, 1.8 }, { 5.0, 8.0 }, { 8.0, 8.0 }, { 1.0, 0.6 }, { 9.0, 11.0 } });
/// var result = new AiModelBuilder&lt;double, Matrix&lt;double&gt;, Vector&lt;double&gt;&gt;()
///     .ConfigureModel(new GaussianMixtureModel&lt;double&gt;(new GMMOptions&lt;double&gt; { NumComponents = 2, Seed = 42 }))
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
[ResearchPaper("Maximum Likelihood from Incomplete Data via the EM Algorithm", "https://doi.org/10.1111/j.2517-6161.1977.tb01600.x")]
public partial class GaussianMixtureModel<T> : GaussianMixtureBase<T>
{
    private readonly GMMOptions<T> _options;

    /// <inheritdoc/>
    public override ModelOptions GetOptions() => _options;

    /// <summary>
    /// Initializes a new GaussianMixtureModel instance.
    /// </summary>
    /// <param name="options">The GMM options.</param>
    public GaussianMixtureModel(GMMOptions<T>? options = null)
        : base(options ??= new GMMOptions<T>())
    {
        _options = options;
    }

    /// <inheritdoc />
    /// <remarks>Files of 0.237.0 and older hold the mixture under the names of this class.</remarks>
    protected override void RegisterState(AiDotNet.Models.ModelStateRegistry<T> state)
    {
        base.RegisterState(state);
        DeclareFormerNames(state, nameof(GaussianMixtureModel<T>));
    }

    /// <inheritdoc />
    public override IFullModel<T, Matrix<T>, Vector<T>> WithParameters(Vector<T> parameters)
    {
        var newInstance = (GaussianMixtureModel<T>)CreateNewInstance();
        newInstance.SetParameters(parameters);
        return newInstance;
    }

    /// <inheritdoc />
    private protected override GaussianMixtureParameters Maximize(double[] rows, double[] responsibilities)
        => GaussianMixtureParameters.Maximize(
            rows, responsibilities, _options.NumComponents, _options.CovarianceType, _options.RegularizationCovariance, Normalized);

    /// <summary>The mean log-likelihood per row, as in scikit-learn: that of the parameters before the last update.</summary>
    private protected override double Bound(GaussianMixtureParameters parameters, double meanLogDensity, double entropy)
        => meanLogDensity;

    private static double[] Normalized(double[] totals)
    {
        double sum = totals.Sum();
        return Array.ConvertAll(totals, total => total / sum);
    }

    /// <inheritdoc />
    private protected override GaussianMixtureParameters StartingParameters(Matrix<T> x, double[] rows, Random random)
    {
        int k = _options.NumComponents, d = x.Columns;
        var type = _options.CovarianceType;
        var weights = GivenWeights();
        var means = GivenMeans(d);
        var precisions = GivenPrecisions(d);
        if (weights is not null && means is not null && precisions is not null)
        {
            return GaussianMixtureParameters.FromPrecisions(type, weights, means, precisions);
        }

        // Divided by the number of rows and not normalized, as in scikit-learn: responsibilities that pick single rows do
        // not sum to one per row.
        var estimated = GaussianMixtureParameters.Maximize(
            rows, StartingResponsibilities(x, random), k, type, _options.RegularizationCovariance,
            totals => Array.ConvertAll(totals, total => total / x.Rows));
        weights ??= estimated.Weights;
        means ??= estimated.Means;
        return precisions is null
            ? new GaussianMixtureParameters(type, weights, means, estimated.Covariances)
            : GaussianMixtureParameters.FromPrecisions(type, weights, means, precisions);
    }

    private double[]? GivenWeights()
    {
        if (_options.InitialWeights is not { } given) return null;
        var weights = HostDoubles.Of(given);
        if (weights.Length != _options.NumComponents)
        {
            throw new ArgumentException($"InitialWeights has {weights.Length} values for {_options.NumComponents} components.");
        }

        // The sum may miss one by the rounding of T.
        double allowed = typeof(T) == typeof(double) || typeof(T) == typeof(decimal) ? 1e-8 : 1e-3;
        if (weights.Any(weight => !(weight >= 0.0 && weight <= 1.0)) || !(Math.Abs(weights.Sum() - 1.0) <= allowed))
        {
            throw new ArgumentException("InitialWeights must lie between 0 and 1 and sum to 1.");
        }

        return weights;
    }

    private double[]? GivenMeans(int columns)
    {
        if (_options.InitialMeans is not { } given) return null;
        given = SelectedColumns(given);
        if (given.Rows != _options.NumComponents || given.Columns != columns)
        {
            throw new ArgumentException(
                $"InitialMeans is {given.Rows} x {given.Columns}; it must be {_options.NumComponents} x {columns}.");
        }

        var means = HostDoubles.Of(given);
        HostDoubles.RequireFinite(means, "InitialMeans contains NaN or infinite values.");
        return means;
    }

    private double[]? GivenPrecisions(int columns) => _options.InitialPrecisions is not { } given
        ? null
        : GivenMatrices(
            given, GaussianMixtureParameters.ShapeOf(_options.CovarianceType, _options.NumComponents, columns), columns,
            nameof(_options.InitialPrecisions));

    /// <summary>
    /// The Bayesian information criterion on the given rows. Compare models with different numbers of components or
    /// covariance types on the same rows: the lowest value is the best trade between fit and size.
    /// </summary>
    /// <param name="x">Input data.</param>
    /// <returns>The criterion; lower is better.</returns>
    public double Bic(Matrix<T> x) => -2.0 * MeanLogLikelihood(x) * x.Rows + FreeParameters() * Math.Log(x.Rows);

    /// <summary>
    /// The Akaike information criterion on the given rows. It is used like <see cref="Bic"/>, but penalizes additional
    /// components less.
    /// </summary>
    /// <param name="x">Input data.</param>
    /// <returns>The criterion; lower is better.</returns>
    public double Aic(Matrix<T> x) => -2.0 * MeanLogLikelihood(x) * x.Rows + 2.0 * FreeParameters();

    private double FreeParameters()
    {
        double k = NumClusters, d = NumFeatures;
        double covariance = _options.CovarianceType switch
        {
            CovarianceType.Full => k * d * (d + 1) / 2,
            CovarianceType.Tied => d * (d + 1) / 2,
            CovarianceType.Diagonal => k * d,
            _ => k
        };
        return covariance + k * d + k - 1;
    }
}
