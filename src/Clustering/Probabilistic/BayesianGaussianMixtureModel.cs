using AiDotNet.Attributes;
using AiDotNet.Clustering.Base;
using AiDotNet.Clustering.Options;
using AiDotNet.Enums;
using AiDotNet.Interfaces;

namespace AiDotNet.Clustering.Probabilistic;

/// <summary>
/// A Gaussian mixture fitted by variational Bayesian inference, which can find the number of components itself.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// Instead of single values, the fit finds distributions over the weights, means and covariances. A prior over the weights
/// lets components that the data doesn't need shrink towards zero, so <c>NumComponents</c> is an upper limit.
/// </para>
/// <para>
/// Defaults and results follow scikit-learn's <c>BayesianGaussianMixture</c>. The fit computes in double whatever
/// <typeparamref name="T"/> is. <c>LowerBound</c> is the evidence lower bound of the best run without its constant terms: it
/// compares runs on the same data, not models.
/// </para>
/// <para><b>For Beginners:</b> With <see cref="GaussianMixtureModel{T}"/> you must know how many groups there are. Here you give
/// a number that is large enough, and the model leaves the groups it doesn't need nearly empty. Set
/// <see cref="BayesianGMMOptions{T}.MinimumWeight"/>, for instance to 0.01, to remove those from the result.</para>
/// <para><b>Privacy:</b> a saved file contains the fitted distributions, not the training rows, unless
/// <see cref="ClusteringOptions{T}.SaveTrainingRows"/> is set.</para>
/// </remarks>
/// <example>
/// <code>
/// var dataMatrix = new Matrix&lt;double&gt;(new double[,] { { 1.0, 2.0 }, { 1.5, 1.8 }, { 5.0, 8.0 }, { 8.0, 8.0 }, { 1.0, 0.6 }, { 9.0, 11.0 } });
/// var result = new AiModelBuilder&lt;double, Matrix&lt;double&gt;, Vector&lt;double&gt;&gt;()
///     .ConfigureModel(new BayesianGaussianMixtureModel&lt;double&gt;(new BayesianGMMOptions&lt;double&gt; { NumComponents = 4, MinimumWeight = 0.05 }))
///     .Build(dataMatrix);
///
/// // one cluster index per row
/// var assignments = result.Predict(dataMatrix);
/// </code>
/// </example>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.Statistical)]
[ModelCategory(ModelCategory.Bayesian)]
[ModelTask(ModelTask.Clustering)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Matrix<>), typeof(Vector<>))]
[ResearchPaper("Variational Inference for Dirichlet Process Mixtures", "https://doi.org/10.1214/06-BA104")]
public partial class BayesianGaussianMixtureModel<T> : GaussianMixtureBase<T>
{
    private readonly BayesianGMMOptions<T> _options;

    [FittedParameter]
    private Matrix<T>? _weightConcentration;
    [FittedParameter]
    private Vector<T>? _meanPrecision;
    [FittedParameter]
    private Vector<T>? _degreesOfFreedom;

    // The priors of the running fit.
    [Scratch]
    private double[] _meanPrior = Array.Empty<double>();
    [Scratch]
    private double[] _covariancePrior = Array.Empty<double>();

    /// <summary>
    /// Initializes a new BayesianGaussianMixtureModel instance.
    /// </summary>
    /// <param name="options">The options, or null for scikit-learn's defaults.</param>
    public BayesianGaussianMixtureModel(BayesianGMMOptions<T>? options = null)
        : base(options ??= new BayesianGMMOptions<T>())
    {
        _options = options;
    }

    /// <inheritdoc/>
    public override ModelOptions GetOptions() => _options;

    /// <summary>
    /// Gets the parameters of the distribution over the weights, one row per component.
    /// </summary>
    /// <remarks>
    /// Two columns for a Dirichlet process: the parameters of the Beta distribution of each stick-breaking fraction. One
    /// column for a Dirichlet distribution.
    /// </remarks>
    public Matrix<T>? WeightConcentration => _weightConcentration;

    /// <summary>
    /// Gets how precisely each mean is known, in units of the component's precision: about the number of its rows.
    /// </summary>
    public Vector<T>? MeanPrecision => _meanPrecision;

    /// <summary>
    /// Gets the degrees of freedom of the distribution over each precision matrix: about the number of the component's rows.
    /// </summary>
    /// <remarks>All values are the same for a tied covariance.</remarks>
    public Vector<T>? DegreesOfFreedom => _degreesOfFreedom;

    /// <inheritdoc />
    public override IFullModel<T, Matrix<T>, Vector<T>> WithParameters(Vector<T> parameters)
    {
        var newInstance = (BayesianGaussianMixtureModel<T>)CreateNewInstance();
        newInstance.SetParameters(parameters);
        return newInstance;
    }

    /// <inheritdoc />
    private protected override void Prepare(Matrix<T> x, double[] rows)
    {
        int d = x.Columns;
        RequirePositive(_options.WeightConcentrationPrior, nameof(_options.WeightConcentrationPrior));
        RequirePositive(_options.MeanPrecisionPrior, nameof(_options.MeanPrecisionPrior));
        if (_options.DegreesOfFreedomPrior is { } freedom && !(freedom > d - 1 && !double.IsInfinity(freedom)))
        {
            throw new ArgumentException($"DegreesOfFreedomPrior must be greater than {d - 1} for {d} features, got {freedom}.");
        }

        if (!(_options.MinimumWeight >= 0.0 && _options.MinimumWeight < 1.0))
        {
            throw new ArgumentException($"MinimumWeight must be at least 0 and less than 1, got {_options.MinimumWeight}.");
        }

        if (_options.WeightConcentrationPriorType is not (WeightConcentrationPriorType.DirichletProcess
            or WeightConcentrationPriorType.DirichletDistribution))
        {
            throw new ArgumentException($"Unknown WeightConcentrationPriorType {_options.WeightConcentrationPriorType}.");
        }

        _meanPrior = GivenMean(d) ?? GaussianMixtureParameters.Mean(rows, d);
        _covariancePrior = GivenCovariance(d) ?? (x.Rows > 1
            ? GaussianMixtureParameters.Covariance(_options.CovarianceType, rows, d)
            : throw new ArgumentException("One row has no covariance to use as the prior: set CovariancePrior.", nameof(x)));
    }

    private static void RequirePositive(double? value, string name)
    {
        if (value is { } given && !(given > 0.0 && !double.IsInfinity(given)))
        {
            throw new ArgumentException($"{name} must be positive, got {given}.");
        }
    }

    private double[]? GivenMean(int columns)
    {
        if (_options.MeanPrior is not { } given) return null;
        var row = SelectedColumns(HostDoubles.ToMatrix<T>(HostDoubles.Of(given), 1, given.Length));
        if (row.Columns != columns)
        {
            throw new ArgumentException($"MeanPrior has {row.Columns} values for {columns} features.");
        }

        var mean = HostDoubles.Of(row);
        HostDoubles.RequireFinite(mean, "MeanPrior contains NaN or infinite values.");
        return mean;
    }

    private double[]? GivenCovariance(int columns)
    {
        if (_options.CovariancePrior is not { } given) return null;
        // One matrix, one value per feature or one value: the shape of a single component.
        var expected = _options.CovarianceType switch
        {
            CovarianceType.Diagonal => new[] { columns },
            CovarianceType.Spherical => new[] { 1 },
            _ => new[] { columns, columns }
        };
        return GivenMatrices(given, expected, columns, nameof(_options.CovariancePrior));
    }

    /// <inheritdoc />
    private protected override GaussianMixtureParameters StartingParameters(Matrix<T> x, double[] rows, Random random)
        => Maximize(rows, StartingResponsibilities(x, random));

    /// <inheritdoc />
    private protected override GaussianMixtureParameters Maximize(double[] rows, double[] responsibilities)
    {
        int k = _options.NumComponents, d = _meanPrior.Length;
        var type = _options.CovarianceType;
        var (counts, averages, scatter) = GaussianMixtureParameters.Estimate(
            rows, responsibilities, k, type, _options.RegularizationCovariance);

        double concentrationPrior = _options.WeightConcentrationPrior ?? 1.0 / k;
        double[] concentration;
        if (_options.WeightConcentrationPriorType == WeightConcentrationPriorType.DirichletDistribution)
        {
            concentration = Array.ConvertAll(counts, count => concentrationPrior + count);
        }
        else
        {
            concentration = new double[2 * k];
            double after = 0.0;
            for (int c = k - 1; c >= 0; c--)
            {
                concentration[2 * c] = 1.0 + counts[c];
                concentration[2 * c + 1] = concentrationPrior + after;
                after += counts[c];
            }
        }

        double precisionPrior = _options.MeanPrecisionPrior ?? 1.0;
        var meanPrecision = Array.ConvertAll(counts, count => precisionPrior + count);
        var means = new double[k * d];
        var shifts = new double[k * d];
        for (int c = 0; c < k; c++)
        {
            for (int j = 0; j < d; j++)
            {
                double average = averages[c * d + j];
                means[c * d + j] = (precisionPrior * _meanPrior[j] + counts[c] * average) / meanPrecision[c];
                shifts[c * d + j] = average - _meanPrior[j];
            }
        }

        double freedomPrior = _options.DegreesOfFreedomPrior ?? d;
        // Tied: every component gets the same share of the rows.
        double share = counts.Sum() / k;
        var freedom = Array.ConvertAll(counts, count => freedomPrior + (type == CovarianceType.Tied ? share : count));
        var covariances = new double[scatter.Length];
        if (type == CovarianceType.Tied)
        {
            for (int i = 0; i < covariances.Length; i++) covariances[i] = _covariancePrior[i] + scatter[i] * share;
            for (int c = 0; c < k; c++)
            {
                AddProduct(covariances, 0, shifts, c * d, d, precisionPrior / k * counts[c] / meanPrecision[c]);
            }

            for (int i = 0; i < covariances.Length; i++) covariances[i] /= freedom[0];
        }
        else
        {
            int size = covariances.Length / k;
            for (int c = 0; c < k; c++)
            {
                for (int i = 0; i < size; i++)
                {
                    covariances[c * size + i] = _covariancePrior[i] + counts[c] * scatter[c * size + i];
                }

                double pull = counts[c] * precisionPrior / meanPrecision[c];
                if (type == CovarianceType.Full) AddProduct(covariances, c * size, shifts, c * d, d, pull);
                else
                {
                    // Spherical: one value, with the mean over the features.
                    for (int j = 0; j < d; j++)
                    {
                        covariances[c * size + j % size] += pull * size / d * shifts[c * d + j] * shifts[c * d + j];
                    }
                }

                for (int i = 0; i < size; i++) covariances[c * size + i] /= freedom[c];
            }
        }

        return new BayesianMixtureParameters(type, concentration, meanPrecision, freedom, means, covariances);
    }

    // Adds scale * v v^T to a matrix that starts at the offset.
    private static void AddProduct(double[] matrices, int offset, double[] vectors, int start, int d, double scale)
    {
        for (int a = 0; a < d; a++)
        {
            for (int b = 0; b < d; b++) matrices[offset + a * d + b] += scale * vectors[start + a] * vectors[start + b];
        }
    }

    /// <summary>The evidence lower bound without its constant terms.</summary>
    private protected override double Bound(GaussianMixtureParameters parameters, double meanLogDensity, double entropy)
        => ((BayesianMixtureParameters)parameters).LowerBound(entropy);

    /// <summary>Removes the components below MinimumWeight. The heaviest one always stays.</summary>
    private protected override GaussianMixtureParameters Finish(GaussianMixtureParameters parameters)
    {
        double heaviest = parameters.Weights.Max();
        var kept = Enumerable.Range(0, parameters.Weights.Length)
            .Where(c => parameters.Weights[c] >= Math.Min(_options.MinimumWeight, heaviest)).ToArray();
        return kept.Length == parameters.Weights.Length
            ? parameters
            : ((BayesianMixtureParameters)parameters).Keep(kept, _options.CovarianceType);
    }

    /// <inheritdoc />
    private protected override void Publish(GaussianMixtureParameters parameters, int d)
    {
        base.Publish(parameters, d);
        var posterior = (BayesianMixtureParameters)parameters;
        int k = posterior.MeanPrecision.Length;
        _weightConcentration = HostDoubles.ToMatrix<T>(posterior.Concentration, k, posterior.Concentration.Length / k);
        _meanPrecision = HostDoubles.ToVector<T>(posterior.MeanPrecision);
        _degreesOfFreedom = HostDoubles.ToVector<T>(posterior.DegreesOfFreedom);
    }

    /// <inheritdoc />
    private protected override GaussianMixtureParameters FittedParameters()
    {
        var points = base.FittedParameters();
        if (_weightConcentration is null || _meanPrecision is null || _degreesOfFreedom is null)
        {
            throw new InvalidOperationException("Model must be trained before performing this operation.");
        }

        return new BayesianMixtureParameters(
            _options.CovarianceType, HostDoubles.Of(_weightConcentration), HostDoubles.Of(_meanPrecision),
            HostDoubles.Of(_degreesOfFreedom), points.Means, points.Covariances);
    }

    /// <summary>
    /// Computes the log density of each row, averaged over what the fit leaves uncertain about the means and covariances.
    /// </summary>
    /// <param name="x">The rows to evaluate.</param>
    /// <returns>One log density per row.</returns>
    /// <remarks>
    /// <para>
    /// This is the posterior predictive density, a mixture of Student t densities. scikit-learn has no equivalent:
    /// <c>ScoreSamples</c>, like its <c>score_samples</c>, uses one expected value per component instead.
    /// </para>
    /// <para><b>For Beginners:</b> With few training rows, the model can't know the groups exactly. This density takes that
    /// into account, so it gives unusual rows a more realistic, less extreme value. Use it to compare how well models
    /// describe new data. With many rows, it is close to <c>ScoreSamples</c>.</para>
    /// </remarks>
    public Vector<T> PredictiveLogDensity(Matrix<T> x)
    {
        ValidateIsTrained();
        var rows = CheckedRows(SelectedColumns(x));
        var posterior = (BayesianMixtureParameters)FittedParameters();
        return HostDoubles.ToVector<T>(
            posterior.PredictiveLogDensities(rows, _options.CovarianceType, _options.NumComponents));
    }
}
