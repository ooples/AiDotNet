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
/// <typeparamref name="T"/> is.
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
public partial class GaussianMixtureModel<T> : ClusteringBase<T>
{
    private readonly GMMOptions<T> _options;

    /// <inheritdoc/>
    public override ModelOptions GetOptions() => _options;
    [AiDotNet.Attributes.FittedParameter]
    private Vector<T>? _weights;
    [AiDotNet.Attributes.FittedParameter]
    private Matrix<T>? _means;
    [AiDotNet.Attributes.FittedParameter]
    private Tensor<T>? _covariances;
    private T _lowerBound = MathHelper.GetNumericOperations<T>().Zero;

    // Draws the samples of Sample; restarted by every fit, so that UsedSeed repeats them too.
    private Random _sampler;

    /// <summary>
    /// Initializes a new GaussianMixtureModel instance.
    /// </summary>
    /// <param name="options">The GMM options.</param>
    public GaussianMixtureModel(GMMOptions<T>? options = null)
        : base(options ??= new GMMOptions<T>())
    {
        _options = options;
        _sampler = RandomHelper.CreateSeededRandom(_options.Seed ?? 0);
        NumClusters = _options.NumComponents;
    }

    /// <summary>
    /// Gets the mixture weights: the share of the data each component accounts for. They sum to one.
    /// </summary>
    public Vector<T>? Weights => _weights;

    /// <summary>
    /// Gets the component means, one per row.
    /// </summary>
    public Matrix<T>? Means => _means;

    /// <summary>
    /// Gets the component covariances as [components, features, features], for every covariance type.
    /// </summary>
    public Tensor<T>? Covariances => _covariances;

    /// <summary>
    /// Gets the inverses of <see cref="Covariances"/>, as [components, features, features].
    /// </summary>
    public Tensor<T>? Precisions
    {
        get
        {
            if (_covariances is not { } covariances) return null;
            int k = covariances.Shape[0], d = covariances.Shape[1];
            var inverse = GaussianMixtureParameters.Inverse(
                CovarianceType.Full, covariances.Contiguous().Cast<double>().ToArray(), d);
            return new Tensor<double>(inverse, new[] { k, d, d }).Cast<T>();
        }
    }

    /// <summary>
    /// Gets the mean log-likelihood per row that the best run reached (scikit-learn's <c>lower_bound_</c>). It belongs to
    /// the last E step, so it is that of the parameters just before the last update.
    /// </summary>
    public T LowerBound => _lowerBound;

    /// <summary>
    /// Gets the seed the last fit drew from: the configured seed, or the random one chosen when none was configured. Null
    /// before fitting. Setting <c>Seed</c> to this value repeats the fit exactly.
    /// </summary>
    public int? UsedSeed { get; private set; }

    /// <inheritdoc />
    protected override void RegisterState(AiDotNet.Models.ModelStateRegistry<T> state)
    {
        base.RegisterState(state);
        FitSeed.Declare(state, nameof(UsedSeed), () => UsedSeed, seed => UsedSeed = seed);
    }

    /// <inheritdoc />
    public override IFullModel<T, Matrix<T>, Vector<T>> WithParameters(Vector<T> parameters)
    {
        var newInstance = (GaussianMixtureModel<T>)CreateNewInstance();
        newInstance.SetParameters(parameters);
        return newInstance;
    }

    /// <inheritdoc />
    /// <exception cref="InvalidOperationException">A component's covariance is not positive definite.</exception>
    public override void Train(Matrix<T> x, Vector<T> y)
    {
        x = TrainingColumns(x);
        ValidateOptions(x);
        var rows = HostDoubles.Of(x);
        HostDoubles.RequireFinite(rows, "A Gaussian mixture does not accept NaN or infinite values.");

        var random = FitSeed.Start(_options.Seed, out int seed);
        var previous = _options.WarmStart && IsTrained && _means is { } means && means.Rows == _options.NumComponents
            && means.Columns == x.Columns
            ? FittedParameters()
            : null;

        GaussianMixtureParameters? best = null;
        double bestBound = double.NegativeInfinity;
        int runs = previous is null ? _options.NumInitializations ?? 1 : 1;
        for (int run = 0; run < runs; run++)
        {
            var parameters = previous ?? StartingParameters(x, rows, random);
            var responsibilities = new double[x.Rows * _options.NumComponents];
            double bound = double.NegativeInfinity;
            for (int iteration = 0; iteration < _options.MaxIterations; iteration++)
            {
                double before = bound;
                bound = parameters.Expect(rows, responsibilities).Average();
                for (int i = 0; i < responsibilities.Length; i++) responsibilities[i] = Math.Exp(responsibilities[i]);
                parameters = GaussianMixtureParameters.Maximize(
                    rows, responsibilities, _options.NumComponents, _options.CovarianceType,
                    _options.RegularizationCovariance, Normalized);
                if (Math.Abs(bound - before) < _options.Tolerance) break;
            }

            if (best is not null && !(bound > bestBound)) continue;
            best = parameters;
            bestBound = bound;
        }

        if (best is null) throw new InvalidOperationException("No run was made.");
        UsedSeed = seed;
        _sampler = RandomHelper.CreateSeededRandom(unchecked(seed + 1));
        NumClusters = _options.NumComponents;
        _lowerBound = NumOps.FromDouble(bestBound);
        Publish(best, x.Columns);

        // From the final parameters, not from the last E step, which ran before the last update.
        Labels = MostLikely(x);
        IsTrained = true;
    }

    private void ValidateOptions(Matrix<T> x)
    {
        if (_options.NumComponents < 1)
        {
            throw new ArgumentException($"NumComponents must be at least 1, got {_options.NumComponents}.");
        }

        if (x.Rows < _options.NumComponents)
        {
            throw new ArgumentException(
                $"Number of samples ({x.Rows}) must be >= number of components ({_options.NumComponents}).");
        }

        if (x.Columns == 0) throw new ArgumentException("The data has no columns.", nameof(x));
        if (_options.MaxIterations < 1)
        {
            throw new ArgumentException($"MaxIterations must be at least 1, got {_options.MaxIterations}.");
        }

        if (_options.NumInitializations is < 1)
        {
            throw new ArgumentException($"NumInitializations must be at least 1, got {_options.NumInitializations}.");
        }

        if (!(_options.Tolerance >= 0)) throw new ArgumentException($"Tolerance must not be negative, got {_options.Tolerance}.");
        if (!(_options.RegularizationCovariance >= 0))
        {
            throw new ArgumentException(
                $"RegularizationCovariance must not be negative, got {_options.RegularizationCovariance}.");
        }
    }

    private static double[] Normalized(double[] totals)
    {
        double sum = totals.Sum();
        return Array.ConvertAll(totals, total => total / sum);
    }

    /// <summary>
    /// The parameters estimated from the starting responsibilities, each replaced by the configured one where given.
    /// </summary>
    private GaussianMixtureParameters StartingParameters(Matrix<T> x, double[] rows, Random random)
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

    /// <summary>[rows, components] responsibilities to start from, by <see cref="GMMOptions{T}.InitMethod"/>.</summary>
    private double[] StartingResponsibilities(Matrix<T> x, Random random)
    {
        int n = x.Rows, k = _options.NumComponents;
        var responsibilities = new double[n * k];
        switch (_options.InitMethod)
        {
            case GMMInitMethod.KMeans:
                var kmeans = new KMeans<T>(new KMeansOptions<T> { NumClusters = k, NumInitializations = 1, Seed = random.Next() });
                kmeans.Train(x, new Vector<T>(n));
                var labels = ClusteringTensorOps.ToIntArray(
                    kmeans.Labels ?? throw new InvalidOperationException("k-means assigned no labels."));
                for (int i = 0; i < n; i++) responsibilities[i * k + labels[i]] = 1.0;
                break;
            case GMMInitMethod.Random:
                for (int i = 0; i < n; i++)
                {
                    double sum = 0.0;
                    for (int c = 0; c < k; c++) sum += responsibilities[i * k + c] = random.NextDouble();
                    for (int c = 0; c < k; c++) responsibilities[i * k + c] /= sum;
                }

                break;
            case GMMInitMethod.RandomFromData:
                var order = Enumerable.Range(0, n).ToArray();
                for (int c = 0; c < k; c++)
                {
                    int other = random.Next(c, n);
                    (order[c], order[other]) = (order[other], order[c]);
                    responsibilities[order[c] * k + c] = 1.0;
                }

                break;
            case GMMInitMethod.KMeansPlusPlus:
                var chosen = KMeans<T>.PlusPlusRows(x, k, random.Next());
                for (int c = 0; c < k; c++) responsibilities[chosen[c] * k + c] = 1.0;
                break;
            default:
                throw new ArgumentException($"Unknown InitMethod {_options.InitMethod}.");
        }

        return responsibilities;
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

    private double[]? GivenPrecisions(int columns)
    {
        if (_options.InitialPrecisions is not { } given) return null;
        var expected = GaussianMixtureParameters.ShapeOf(_options.CovarianceType, _options.NumComponents, columns);
        var actual = given.Shape.ToArray();
        if (!actual.SequenceEqual(expected))
        {
            throw new ArgumentException(
                $"InitialPrecisions has shape [{string.Join(", ", actual)}]; covariance type {_options.CovarianceType} needs " +
                $"[{string.Join(", ", expected)}].");
        }

        var precisions = given.Contiguous().Cast<double>().ToArray();
        HostDoubles.RequireFinite(precisions, "InitialPrecisions contains NaN or infinite values.");
        if (_options.CovarianceType is CovarianceType.Diagonal or CovarianceType.Spherical)
        {
            if (precisions.Any(value => value <= 0.0)) throw new ArgumentException("InitialPrecisions must be positive.");
            return precisions;
        }

        for (int offset = 0; offset < precisions.Length; offset += columns * columns)
        {
            for (int i = 0; i < columns; i++)
            {
                for (int j = 0; j < i; j++)
                {
                    double below = precisions[offset + i * columns + j], above = precisions[offset + j * columns + i];
                    if (Math.Abs(below - above) > 1e-5 * Math.Abs(above) + 1e-8)
                    {
                        throw new ArgumentException("InitialPrecisions must be symmetric.");
                    }
                }
            }
        }

        return precisions;
    }

    /// <summary>Stores the parameters in <typeparamref name="T"/>, with one full covariance matrix per component.</summary>
    private void Publish(GaussianMixtureParameters parameters, int d)
    {
        int k = _options.NumComponents;
        _weights = HostDoubles.ToVector<T>(parameters.Weights);
        _means = HostDoubles.ToMatrix<T>(parameters.Means, k, d);
        ClusterCenters = _means.Clone();

        var full = new double[k * d * d];
        for (int c = 0; c < k; c++)
        {
            for (int i = 0; i < d; i++)
            {
                for (int j = 0; j < d; j++)
                {
                    full[(c * d + i) * d + j] = _options.CovarianceType switch
                    {
                        CovarianceType.Full => parameters.Covariances[(c * d + i) * d + j],
                        CovarianceType.Tied => parameters.Covariances[i * d + j],
                        CovarianceType.Diagonal => i == j ? parameters.Covariances[c * d + j] : 0.0,
                        _ => i == j ? parameters.Covariances[c] : 0.0
                    };
                }
            }
        }

        _covariances = new Tensor<double>(full, new[] { k, d, d }).Cast<T>();
    }

    /// <summary>The published parameters, in the shape of the covariance type.</summary>
    private GaussianMixtureParameters FittedParameters()
    {
        if (_weights is null || _means is null || _covariances is null)
        {
            throw new InvalidOperationException("Model must be trained before performing this operation.");
        }

        int k = _means.Rows, d = _means.Columns;
        var full = _covariances.Contiguous().Cast<double>().ToArray();
        var type = _options.CovarianceType;
        var covariances = type switch
        {
            CovarianceType.Full => full,
            CovarianceType.Tied => full.Take(d * d).ToArray(),
            CovarianceType.Diagonal => Enumerable.Range(0, k * d).Select(i => full[i * d + i % d]).ToArray(),
            _ => Enumerable.Range(0, k).Select(c => full[c * d * d]).ToArray()
        };
        return new GaussianMixtureParameters(type, HostDoubles.Of(_weights), HostDoubles.Of(_means), covariances);
    }

    /// <summary>The log density of each row, and its log responsibilities [rows, components].</summary>
    private double[] LogDensities(Matrix<T> x, out double[] logResponsibilities)
    {
        var parameters = FittedParameters();
        if (x.Columns * parameters.Weights.Length != parameters.Means.Length)
        {
            throw new ArgumentException(
                $"The data has {x.Columns} columns; the model was trained with {parameters.Means.Length / parameters.Weights.Length}.",
                nameof(x));
        }

        var rows = HostDoubles.Of(x);
        HostDoubles.RequireFinite(rows, "A Gaussian mixture does not accept NaN or infinite values.");
        logResponsibilities = new double[x.Rows * parameters.Weights.Length];
        return parameters.Expect(rows, logResponsibilities);
    }

    private Vector<T> MostLikely(Matrix<T> x)
    {
        LogDensities(x, out var logResponsibilities);
        int k = x.Rows == 0 ? 1 : logResponsibilities.Length / x.Rows;
        var labels = new int[x.Rows];
        for (int i = 0; i < logResponsibilities.Length; i++)
        {
            if (logResponsibilities[i] > logResponsibilities[i / k * k + labels[i / k]]) labels[i / k] = i % k;
        }

        return ClusteringTensorOps.FromIntArray<T>(labels);
    }

    /// <inheritdoc />
    public override Vector<T> Predict(Matrix<T> x)
    {
        ValidateIsTrained();
        return MostLikely(SelectedColumns(x));
    }

    /// <summary>
    /// Predicts probability of each component for each sample.
    /// </summary>
    /// <param name="x">Input data.</param>
    /// <returns>Matrix of probabilities [samples x components].</returns>
    public Matrix<T> PredictProba(Matrix<T> x)
    {
        ValidateIsTrained();
        x = SelectedColumns(x);
        LogDensities(x, out var probabilities);
        for (int i = 0; i < probabilities.Length; i++) probabilities[i] = Math.Exp(probabilities[i]);
        return HostDoubles.ToMatrix<T>(probabilities, x.Rows, NumClusters);
    }

    /// <summary>
    /// The log-likelihood of each row under the mixture: low values mark rows unlike the training data.
    /// </summary>
    /// <param name="x">The rows to score.</param>
    /// <returns>One log density per row.</returns>
    public Vector<T> ScoreSamples(Matrix<T> x)
    {
        ValidateIsTrained();
        return HostDoubles.ToVector<T>(LogDensities(SelectedColumns(x), out _));
    }

    /// <summary>
    /// The mean log-likelihood per row, the average of <see cref="ScoreSamples"/>: higher means a better description.
    /// </summary>
    /// <param name="x">Input data.</param>
    /// <returns>Mean log-likelihood per row.</returns>
    public T Score(Matrix<T> x) => NumOps.FromDouble(MeanLogLikelihood(x));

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

    private double MeanLogLikelihood(Matrix<T> x)
    {
        ValidateIsTrained();
        x = SelectedColumns(x);
        if (x.Rows == 0) throw new ArgumentException("There are no rows to score.", nameof(x));
        return LogDensities(x, out _).Average();
    }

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

    /// <inheritdoc />
    public override Vector<T> FitPredict(Matrix<T> x)
    {
        Train(x);
        return Labels ?? new Vector<T>(0);
    }

    /// <summary>
    /// Samples from the fitted mixture model. The draws continue from call to call and start again with each fit.
    /// </summary>
    /// <param name="numSamples">Number of samples to generate, at least 1.</param>
    /// <returns>Generated samples, one per row, in random order of their components.</returns>
    public Matrix<T> Sample(int numSamples)
    {
        ValidateIsTrained();
        if (numSamples < 1)
        {
            throw new ArgumentOutOfRangeException(nameof(numSamples), numSamples, "At least one sample must be drawn.");
        }

        var parameters = FittedParameters();
        var components = new int[numSamples];
        var samples = new double[numSamples * NumFeatures];
        for (int i = 0; i < numSamples; i++)
        {
            double threshold = _sampler.NextDouble() * parameters.Weights.Sum();
            while (components[i] < parameters.Weights.Length - 1 && threshold >= parameters.Weights[components[i]])
            {
                threshold -= parameters.Weights[components[i]];
                components[i]++;
            }

            for (int j = 0; j < NumFeatures; j++) samples[i * NumFeatures + j] = _sampler.NextGaussian();
        }

        parameters.Shape(samples, components);
        return HostDoubles.ToMatrix<T>(samples, numSamples, NumFeatures);
    }
}
