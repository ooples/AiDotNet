using AiDotNet.Attributes;
using AiDotNet.Clustering.Base;
using AiDotNet.Clustering.Options;
using AiDotNet.Clustering.Partitioning;
using AiDotNet.Enums;
using AiDotNet.Extensions;
using AiDotNet.Interfaces;

namespace AiDotNet.Clustering.Probabilistic;

/// <summary>
/// What the Gaussian mixture models share: the fitted mixture, its predictions and densities, sampling, and the training loop.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>Use <see cref="GaussianMixtureModel{T}"/> or <see cref="BayesianGaussianMixtureModel{T}"/>.</para>
/// <para><b>For Beginners:</b> A Gaussian mixture describes data as several overlapping bell-shaped groups. Each group has
/// a center (its mean), a shape (its covariance) and a size (its weight). For every row, the model gives the probability
/// of belonging to each group.</para>
/// </remarks>
public abstract partial class GaussianMixtureBase<T> : ClusteringBase<T>
{
    private protected override bool UsesDistanceMetric => false;

    private readonly GaussianMixtureOptions<T> _options;

    [AiDotNet.Attributes.FittedParameter]
    private Vector<T>? _weights;
    [AiDotNet.Attributes.FittedParameter]
    private Matrix<T>? _means;
    [AiDotNet.Attributes.FittedParameter]
    private Tensor<T>? _covariances;
    private T _lowerBound = MathHelper.GetNumericOperations<T>().Zero;

    // Draws the samples of Sample. Every fit, load and copy starts it again from UsedSeed, so that a seed repeats them too.
    [Scratch]
    private Random? _sampler;

    /// <summary>Initializes the mixture.</summary>
    /// <param name="options">The options.</param>
    protected GaussianMixtureBase(GaussianMixtureOptions<T> options)
        : base(options)
    {
        _options = options;
        NumClusters = options.NumComponents;
    }

    /// <summary>Reads the mixture from files that hold it under the names of a class, and never writes those names.</summary>
    private protected void DeclareFormerNames(AiDotNet.Models.ModelStateRegistry<T> state, string className)
    {
        state.Declare($"{className}.{nameof(_weights)}", () => _weights, value => _weights = value ?? _weights);
        state.Declare($"{className}.{nameof(_means)}", () => _means, value => _means = value ?? _means);
        state.Declare($"{className}.{nameof(_covariances)}", () => _covariances, value => _covariances = value ?? _covariances);
        state.DeclareScalar($"{className}.{nameof(_lowerBound)}", () => _lowerBound, value => _lowerBound = value);
        foreach (string name in new[] { nameof(_weights), nameof(_means), nameof(_covariances), nameof(_lowerBound) })
        {
            state.ReadOnlyFromLegacyPayloads($"{className}.{name}");
        }
    }

    /// <summary>Checks the options of the model, and derives from the data what its runs share.</summary>
    private protected virtual void Prepare(Matrix<T> x, double[] rows)
    {
    }

    /// <summary>The parameters a run starts from.</summary>
    private protected abstract GaussianMixtureParameters StartingParameters(Matrix<T> x, double[] rows, Random random);

    /// <summary>The M step.</summary>
    /// <param name="rows">The data [rows, columns].</param>
    /// <param name="responsibilities">The share of each component in each row [rows, components].</param>
    private protected abstract GaussianMixtureParameters Maximize(double[] rows, double[] responsibilities);

    /// <summary>The quantity whose change ends a run.</summary>
    /// <param name="parameters">The parameters after the M step.</param>
    /// <param name="meanLogDensity">The mean log density per row before it.</param>
    /// <param name="entropy">The entropy of the responsibilities that it used, summed over the rows.</param>
    private protected abstract double Bound(GaussianMixtureParameters parameters, double meanLogDensity, double entropy);

    /// <summary>Turns the parameters of the best run into those of the model.</summary>
    private protected virtual GaussianMixtureParameters Finish(GaussianMixtureParameters parameters) => parameters;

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
    /// Gets the value the best run reached of the quantity that training raises; see the class for which one it is.
    /// </summary>
    public T LowerBound => _lowerBound;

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
        Prepare(x, rows);

        GaussianMixtureParameters? best = null;
        double bestBound = double.NegativeInfinity;
        int runs = previous is null ? _options.NumInitializations ?? 1 : 1;
        for (int run = 0; run < runs; run++)
        {
            var parameters = previous ?? StartingParameters(x, rows, random);
            var responsibilities = new double[x.Rows * _options.NumComponents];
            double bound = previous is null ? double.NegativeInfinity : NumOps.ToDouble(_lowerBound);
            for (int iteration = 0; iteration < _options.MaxIterations; iteration++)
            {
                double before = bound;
                double meanLogDensity = parameters.Expect(rows, responsibilities).Average();
                double entropy = 0.0;
                for (int i = 0; i < responsibilities.Length; i++)
                {
                    double share = Math.Exp(responsibilities[i]);
                    if (share > 0.0) entropy -= share * responsibilities[i];
                    responsibilities[i] = share;
                }

                parameters = Maximize(rows, responsibilities);
                bound = Bound(parameters, meanLogDensity, entropy);
                if (Math.Abs(bound - before) < _options.Tolerance) break;
            }

            if (best is not null && !(bound > bestBound)) continue;
            best = parameters;
            bestBound = bound;
        }

        if (best is null) throw new InvalidOperationException("No run was made.");
        UsedSeed = seed;
        _sampler = null;
        _lowerBound = NumOps.FromDouble(bestBound);
        best = Finish(best);
        NumClusters = best.Weights.Length;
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

    /// <summary>[rows, components] responsibilities to start from, by <see cref="GMMOptions{T}.InitMethod"/>.</summary>
    private protected double[] StartingResponsibilities(Matrix<T> x, Random random)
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

    /// <summary>Stores the parameters in <typeparamref name="T"/>, with one full covariance matrix per component.</summary>
    private protected virtual void Publish(GaussianMixtureParameters parameters, int d)
    {
        int k = parameters.Weights.Length;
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
    private protected virtual GaussianMixtureParameters FittedParameters()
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

    /// <summary>The rows as doubles, if the trained model can take them.</summary>
    private protected double[] CheckedRows(Matrix<T> x)
    {
        if (_means is { } means && x.Columns != means.Columns)
        {
            throw new ArgumentException(
                $"The data has {x.Columns} columns; the model was trained with {means.Columns}.", nameof(x));
        }

        var rows = HostDoubles.Of(x);
        HostDoubles.RequireFinite(rows, "A Gaussian mixture does not accept NaN or infinite values.");
        return rows;
    }

    /// <summary>Matrices, or variances, that an option gives, checked for their shape and for being positive definite.</summary>
    private protected double[] GivenMatrices(Tensor<T> given, int[] shape, int columns, string option)
    {
        var actual = given.Shape.ToArray();
        if (!actual.SequenceEqual(shape))
        {
            throw new ArgumentException(
                $"{option} has shape [{string.Join(", ", actual)}]; covariance type {_options.CovarianceType} needs " +
                $"[{string.Join(", ", shape)}].");
        }

        var values = given.Contiguous().Cast<double>().ToArray();
        HostDoubles.RequireFinite(values, $"{option} contains NaN or infinite values.");
        if (_options.CovarianceType is CovarianceType.Diagonal or CovarianceType.Spherical)
        {
            if (values.Any(value => value <= 0.0)) throw new ArgumentException($"{option} must be positive.");
            return values;
        }

        for (int offset = 0; offset < values.Length; offset += columns * columns)
        {
            for (int i = 0; i < columns; i++)
            {
                for (int j = 0; j < i; j++)
                {
                    double below = values[offset + i * columns + j], above = values[offset + j * columns + i];
                    if (Math.Abs(below - above) > 1e-5 * Math.Abs(above) + 1e-8)
                    {
                        throw new ArgumentException($"{option} must be symmetric.");
                    }
                }
            }
        }

        if (!GaussianMixtureParameters.ArePositiveDefinite(values, columns))
        {
            throw new ArgumentException($"{option} must be positive definite.");
        }

        return values;
    }

    /// <summary>The log density of each row, and its log responsibilities [rows, components].</summary>
    private protected double[] LogDensities(Matrix<T> x, out double[] logResponsibilities)
    {
        var rows = CheckedRows(x);
        var parameters = FittedParameters();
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

    private protected double MeanLogLikelihood(Matrix<T> x)
    {
        ValidateIsTrained();
        x = SelectedColumns(x);
        if (x.Rows == 0) throw new ArgumentException("There are no rows to score.", nameof(x));
        return LogDensities(x, out _).Average();
    }

    /// <inheritdoc />
    public override Vector<T> FitPredict(Matrix<T> x)
    {
        Train(x);
        return Labels ?? new Vector<T>(0);
    }

    /// <summary>
    /// Samples from the fitted mixture model. The draws continue from call to call, and start again with each fit
    /// and in a loaded or copied model.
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

        var sampler = _sampler ??= RandomHelper.CreateSeededRandom(unchecked((UsedSeed ?? 0) + 1));
        var parameters = FittedParameters();
        var components = new int[numSamples];
        var samples = new double[numSamples * NumFeatures];
        for (int i = 0; i < numSamples; i++)
        {
            double threshold = sampler.NextDouble() * parameters.Weights.Sum();
            while (components[i] < parameters.Weights.Length - 1 && threshold >= parameters.Weights[components[i]])
            {
                threshold -= parameters.Weights[components[i]];
                components[i]++;
            }

            for (int j = 0; j < NumFeatures; j++) samples[i * NumFeatures + j] = sampler.NextGaussian();
        }

        parameters.Shape(samples, components);
        return HostDoubles.ToMatrix<T>(samples, numSamples, NumFeatures);
    }
}
