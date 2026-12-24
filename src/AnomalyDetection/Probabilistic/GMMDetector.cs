using AiDotNet.Attributes;
using AiDotNet.Clustering.Options;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.AnomalyDetection.Probabilistic;

/// <summary>
/// Detects anomalies using Gaussian Mixture Models (GMM).
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> GMM models data as a mixture of several Gaussian distributions.
/// Points with low probability under this model are anomalies - they don't fit well
/// into any of the learned Gaussian clusters.
/// </para>
/// <para>
/// The algorithm works by:
/// 1. Fit a mixture of k Gaussians using Expectation-Maximization
/// 2. For each point, compute its probability under the mixture model
/// 3. Points with low probability are anomalies
/// </para>
/// <para>
/// <b>When to use:</b>
/// - Data is a mixture of Gaussian clusters
/// - Different clusters have different shapes/sizes
/// - You need probabilistic anomaly scores
/// </para>
/// <para>
/// <b>Industry Standard Defaults:</b>
/// - Components: 1 (PyOD); use more when normal data forms several groups
/// - Covariance type: full, so a component can stretch along any direction
/// - Contamination: 0.1 (10%)
/// </para>
/// </remarks>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.Clustering)]
[ModelCategory(ModelCategory.Statistical)]
[ModelTask(ModelTask.AnomalyDetection)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Matrix<>), typeof(Vector<>))]
[ResearchPaper("Pattern Recognition and Machine Learning", "https://www.springer.com/gp/book/9780387310732")]
public partial class GMMDetector<T> : AnomalyDetectorBase<T>
{
    private int _nComponents;
    private readonly int _maxIterations;
    private CovarianceType _covarianceType;
    private readonly double _tolerance;
    private readonly double _regCovar;
    private readonly int _nInit;

    // The fitted mixture. Means are [component, feature]. For full and tied covariances _precisionFactors holds the
    // inverse Cholesky factor of each component ([component, feature, feature], lower triangular), otherwise the
    // inverse standard deviations ([component, feature]). _logNormalizers holds log(weight) - log det / 2.
    private double[]? _componentMeans;
    private double[]? _precisionFactors;
    private double[]? _logNormalizers;
    private int _nFeatures;
    // The mixture in a file of version 0, null otherwise: [component, feature] means and variances, and the variance of every column
    private Tensor<T>? _means;
    private Tensor<T>? _variances;
    private Vector<T>? _globalVariance;
    // Whether a row whose likelihood is too small for T scores 1000, as in version 0
    private bool _scoresUnderflow;

    // Version 1: full-covariance mixtures scored by log-likelihood replaced a diagonal approximation.
    private protected override int ScoringVersion => 1;

    private protected override bool ReadsOldFilesByName => true;

    /// <inheritdoc/>
    private protected override bool CanLoad(int savedVersion) => true;

    /// <inheritdoc/>
    protected override void RegisterState(AiDotNet.Models.ModelStateRegistry<T> state)
    {
        base.RegisterState(state);
        // Generated state saves the precision factors, but their layout depends on this enum.
        // In particular, a re-saved release mixture has diagonal factors even on a default (full) reader.
        state.DeclareInt32("GMMDetector.$covarianceType", () => (int)_covarianceType, value =>
        {
            if (!Enum.IsDefined(typeof(CovarianceType), value))
                throw new System.IO.InvalidDataException("GMMDetector: unknown saved covariance type.");
            _covarianceType = (CovarianceType)value;
        });
    }

    /// <inheritdoc/>
    /// <remarks>It was a mixture with diagonal covariances, which is one of the present shapes.</remarks>
    private protected override void AdoptOldFile(int savedVersion)
    {
        if (_means is not { } means || _variances is not { } variances || _globalVariance is not { } spread
            || OldParameters is not { } saved || means.Rank != 2 || saved.Length <= means.Shape[0])
            throw new System.IO.InvalidDataException("GMMDetector: the file has no mixture.");
        int k = means.Shape[0];
        int d = means.Shape[1];
        // The weights are the end of the parameter vector
        if (k == 0 || d == 0 || spread.Length != d || variances.Rank != 2 || variances.Shape[0] != k || variances.Shape[1] != d)
            throw new System.IO.InvalidDataException("GMMDetector: the saved mixture dimensions do not agree.");
        double[] weights = AnomalyTensorOps.ToDoubles(saved.GetSubVector(saved.Length - k, k).AsTensor());
        if (Math.Abs(weights.Sum() - 1.0) > 1e-4)
            throw new System.IO.InvalidDataException("GMMDetector: the weights in the file do not add up to 1.");
        double[] variance = AnomalyTensorOps.ToDoubles(variances);
        double[] floors = AnomalyTensorOps.ToDoubles(spread.AsTensor()).Select(x => Math.Max(0.01 * x, 1e-6)).ToArray();
        var factors = new double[k * d];
        var normalizers = new double[k];
        for (int c = 0; c < k; c++)
        {
            normalizers[c] = Math.Log(weights[c]);
            for (int j = 0; j < d; j++)
            {
                factors[c * d + j] = 1.0 / Math.Sqrt(Math.Max(variance[c * d + j], floors[j]));
                normalizers[c] += Math.Log(factors[c * d + j]);
            }
        }

        _componentMeans = AnomalyTensorOps.ToDoubles(means);
        (_precisionFactors, _logNormalizers) = (factors, normalizers);
        (_nComponents, _nFeatures, _covarianceType) = (k, d, CovarianceType.Diagonal);
        (_means, _variances, _globalVariance) = (null, null, null);
        _scoresUnderflow = true;
        AllowForRounding();
    }

    /// <summary>
    /// Gets the number of mixture components.
    /// </summary>
    public int NComponents => _nComponents;

    /// <summary>Gets the shape each component's covariance may take.</summary>
    public CovarianceType CovarianceType => _covarianceType;

    /// <summary>Gets the gain in mean log-likelihood below which EM stops.</summary>
    public double Tolerance => _tolerance;

    /// <summary>Gets the value added to the diagonal of every covariance.</summary>
    public double RegCovar => _regCovar;

    /// <summary>Gets the number of random starts, of which the most likely mixture is kept.</summary>
    public int NInit => _nInit;

    /// <summary>
    /// Creates a new GMM anomaly detector.
    /// </summary>
    /// <param name="nComponents">Number of Gaussian components. Default is 1.</param>
    /// <param name="maxIterations">Maximum EM iterations. Default is 100.</param>
    /// <param name="contamination">Expected proportion of anomalies. Default is 0.1 (10%).</param>
    /// <param name="randomSeed">Random seed for reproducibility. Default is 42.</param>
    /// <param name="covarianceType">
    /// The covariance shape: full (default), one tied matrix, diagonal, or spherical. Full needs the most rows.
    /// </param>
    /// <param name="tolerance">EM stops when the mean log-likelihood gains less than this. Default is 0.001.</param>
    /// <param name="regCovar">Added to every covariance diagonal to keep it positive. Default is 1e-6.</param>
    /// <param name="nInit">Number of k-means starts; the most likely result is kept. Default is 1.</param>
    public GMMDetector(int nComponents = 1, int maxIterations = 100, double contamination = 0.1, int randomSeed = 42,
        CovarianceType covarianceType = CovarianceType.Full, double tolerance = 1e-3, double regCovar = 1e-6,
        int nInit = 1)
        : base(contamination, randomSeed)
    {
        if (nComponents < 1)
        {
            throw new ArgumentOutOfRangeException(nameof(nComponents), "NComponents must be at least 1.");
        }

        if (maxIterations < 1)
        {
            throw new ArgumentOutOfRangeException(nameof(maxIterations), "MaxIterations must be at least 1.");
        }

        if (!Enum.IsDefined(typeof(CovarianceType), covarianceType))
        {
            throw new ArgumentOutOfRangeException(nameof(covarianceType), "Unknown covariance type.");
        }

        if (!(tolerance >= 0.0))
        {
            throw new ArgumentOutOfRangeException(nameof(tolerance), "Tolerance must not be negative.");
        }

        if (!(regCovar >= 0.0))
        {
            throw new ArgumentOutOfRangeException(nameof(regCovar), "RegCovar must not be negative.");
        }

        if (nInit < 1)
        {
            throw new ArgumentOutOfRangeException(nameof(nInit), "NInit must be at least 1.");
        }

        _nComponents = nComponents;
        _maxIterations = maxIterations;
        _covarianceType = covarianceType;
        _tolerance = tolerance;
        _regCovar = regCovar;
        _nInit = nInit;
    }

    private bool HasMatrixCovariance
        => _covarianceType == CovarianceType.Full || _covarianceType == CovarianceType.Tied;

    /// <inheritdoc/>
    public override void Fit(Matrix<T> X)
    {
        ValidateInput(X);

        int n = X.Rows;
        int d = X.Columns;
        if (n < _nComponents || n < 2)
        {
            throw new ArgumentException(
                $"A mixture of {_nComponents} components needs at least {Math.Max(2, _nComponents)} samples. Got {n}.",
                nameof(X));
        }

        _scoresUnderflow = false;
        var x = AnomalyTensorOps.ToFiniteDoubles(AnomalyTensorOps.ToTensor(X), nameof(X));
        var random = RandomHelper.CreateSeededRandom(_randomSeed);
        double best = double.NegativeInfinity;
        (double[] Means, double[] Factors, double[] Normalizers)? kept = null;
        int starts = _nComponents == 1 ? 1 : _nInit;
        for (int start = 0; start < starts; start++)
        {
            var responsibilities = KMeansResponsibilities(x, n, d, random);
            var mixture = MaximizationStep(x, n, d, responsibilities);
            double previous = double.NegativeInfinity;
            double likelihood = previous;
            for (int iteration = 0; iteration < _maxIterations; iteration++)
            {
                likelihood = ExpectationStep(x, n, d, mixture, responsibilities);
                mixture = MaximizationStep(x, n, d, responsibilities);
                if (Math.Abs(likelihood - previous) < _tolerance)
                {
                    break;
                }

                previous = likelihood;
            }

            if (kept is null || likelihood > best)
            {
                best = likelihood;
                kept = mixture;
            }
        }

        var (means, factors, normalizers) = kept ?? throw new InvalidOperationException("EM produced no mixture.");
        _componentMeans = means;
        _precisionFactors = factors;
        _logNormalizers = normalizers;
        _nFeatures = d;
        SetThresholdFromContamination(Score(x, n));
        _isFitted = true;
    }

    /// <inheritdoc/>
    /// <remarks>The score is the negative log-likelihood of the row under the mixture (PyOD's <c>decision_function</c>).</remarks>
    public override Vector<T> ScoreAnomalies(Matrix<T> X)
    {
        EnsureFitted();
        ValidateInput(X);

        if (X.Columns != _nFeatures)
        {
            throw new ArgumentException(
                $"Input has {X.Columns} features, but model was fitted with {_nFeatures} features.",
                nameof(X));
        }

        return Score(AnomalyTensorOps.ToFiniteDoubles(AnomalyTensorOps.ToTensor(X), nameof(X)), X.Rows);
    }

    private Vector<T> Score(double[] x, int n)
    {
        var mixture = (
            Means: _componentMeans ?? throw new InvalidOperationException("Model not properly fitted."),
            Factors: _precisionFactors ?? throw new InvalidOperationException("Model not properly fitted."),
            Normalizers: _logNormalizers ?? throw new InvalidOperationException("Model not properly fitted."));
        int d = _nFeatures;
        var scores = new double[n];
        var densities = _scoresUnderflow ? new double[n] : null;
        CpuParallelSettings.ParallelForOrSerial(0, n, Work(n, d), i =>
        {
            var logs = new double[_nComponents];
            scores[i] = -LogDensity(x, i * d, d, mixture, logs);
            if (densities is not null) densities[i] = Math.Exp(-scores[i]);
        });
        if (densities is null) return RowDistances.ToVector<T>(scores);

        // Old files used 1000 when a density underflowed in the detector's numeric type.
        // Convert the whole column before testing so a tiny positive double can still round to zero in T.
        var positive = Engine.TensorGreaterThan(AnomalyTensorOps.FromDoubles<T>(densities, n), NumOps.Zero);
        return Engine.TensorWhere(positive, AnomalyTensorOps.FromDoubles<T>(scores, n),
            Tensor<T>.CreateDefault(new[] { n }, AnomalyTensorOps.SaturatingFromDouble<T>(1000.0))).ToVector();
    }

    private long Work(int n, int d) => (long)n * _nComponents * d * (HasMatrixCovariance ? d : 1);

    // Mean log-likelihood of the rows; responsibilities ([n, components]) are overwritten.
    private double ExpectationStep(double[] x, int n, int d,
        (double[] Means, double[] Factors, double[] Normalizers) mixture, double[] responsibilities)
    {
        int k = _nComponents;
        var logDensities = new double[n];
        CpuParallelSettings.ParallelForOrSerial(0, n, Work(n, d), i =>
        {
            var logs = new double[k];
            double total = LogDensity(x, i * d, d, mixture, logs);
            logDensities[i] = total;
            for (int c = 0; c < k; c++)
            {
                responsibilities[i * k + c] = Math.Exp(logs[c] - total);
            }
        });

        double sum = 0.0;
        foreach (double value in logDensities)
        {
            sum += value;
        }

        return sum / n;
    }

    // log sum_c weight_c N(x | c), by log-sum-exp so that densities far below the smallest double still rank.
    // logs receives each component's term.
    private double LogDensity(double[] x, int offset, int d,
        (double[] Means, double[] Factors, double[] Normalizers) mixture, double[] logs)
    {
        double constant = 0.5 * d * Math.Log(2.0 * Math.PI);
        double largest = double.NegativeInfinity;
        for (int c = 0; c < logs.Length; c++)
        {
            double squared = 0.0;
            int mean = c * d;
            if (HasMatrixCovariance)
            {
                int factor = c * d * d;
                for (int row = 0; row < d; row++)
                {
                    double projection = 0.0;
                    for (int column = 0; column <= row; column++)
                    {
                        projection += mixture.Factors[factor + row * d + column]
                            * (x[offset + column] - mixture.Means[mean + column]);
                    }

                    squared += projection * projection;
                }
            }
            else
            {
                for (int j = 0; j < d; j++)
                {
                    double z = (x[offset + j] - mixture.Means[mean + j]) * mixture.Factors[mean + j];
                    squared += z * z;
                }
            }

            logs[c] = mixture.Normalizers[c] - constant - 0.5 * squared;
            largest = Math.Max(largest, logs[c]);
        }

        if (double.IsNegativeInfinity(largest))
        {
            return largest;
        }

        double sum = 0.0;
        foreach (double value in logs)
        {
            sum += Math.Exp(value - largest);
        }

        return largest + Math.Log(sum);
    }

    // scikit-learn's M step: weights, means and regularized covariances of the responsibilities.
    private (double[] Means, double[] Factors, double[] Normalizers) MaximizationStep(double[] x, int n, int d,
        double[] responsibilities)
    {
        int k = _nComponents;
        var counts = new double[k];
        var means = new double[k * d];
        for (int i = 0; i < n; i++)
        {
            for (int c = 0; c < k; c++)
            {
                double weight = responsibilities[i * k + c];
                counts[c] += weight;
                for (int j = 0; j < d; j++)
                {
                    means[c * d + j] += weight * x[i * d + j];
                }
            }
        }

        double total = 0.0;
        for (int c = 0; c < k; c++)
        {
            counts[c] += 10.0 * 2.220446049250313e-16;
            total += counts[c];
            for (int j = 0; j < d; j++)
            {
                means[c * d + j] /= counts[c];
            }
        }

        var normalizers = new double[k];
        double[] factors;
        if (HasMatrixCovariance)
        {
            factors = new double[k * d * d];
            var pooled = new double[d * d];
            for (int c = 0; c < k; c++)
            {
                var scatter = _covarianceType == CovarianceType.Tied ? pooled : new double[d * d];
                AddScatter(x, n, d, responsibilities, c, means, scatter);
                if (_covarianceType == CovarianceType.Full)
                {
                    normalizers[c] = InvertFactor(scatter, d, counts[c], factors, c * d * d);
                }
            }

            if (_covarianceType == CovarianceType.Tied)
            {
                normalizers[0] = InvertFactor(pooled, d, total, factors, 0);
                for (int c = 1; c < k; c++)
                {
                    normalizers[c] = normalizers[0];
                    Array.Copy(factors, 0, factors, c * d * d, d * d);
                }
            }
        }
        else
        {
            factors = new double[k * d];
            for (int i = 0; i < n; i++)
            {
                for (int c = 0; c < k; c++)
                {
                    double weight = responsibilities[i * k + c];
                    for (int j = 0; j < d; j++)
                    {
                        double difference = x[i * d + j] - means[c * d + j];
                        factors[c * d + j] += weight * difference * difference;
                    }
                }
            }

            for (int c = 0; c < k; c++)
            {
                double average = 0.0;
                for (int j = 0; j < d; j++)
                {
                    factors[c * d + j] = factors[c * d + j] / counts[c] + _regCovar;
                    average += factors[c * d + j] / d;
                }

                for (int j = 0; j < d; j++)
                {
                    double variance = _covarianceType == CovarianceType.Spherical ? average : factors[c * d + j];
                    if (!(variance > 0.0))
                    {
                        throw SingularCovariance();
                    }

                    factors[c * d + j] = 1.0 / Math.Sqrt(variance);
                    normalizers[c] -= 0.5 * Math.Log(variance);
                }
            }
        }

        for (int c = 0; c < k; c++)
        {
            normalizers[c] += Math.Log(counts[c] / total);
        }

        return (means, factors, normalizers);
    }

    // Adds sum_i r_ic (x_i - mean_c)(x_i - mean_c)' (lower triangle) to scatter.
    private void AddScatter(double[] x, int n, int d, double[] responsibilities, int component, double[] means,
        double[] scatter)
    {
        CpuParallelSettings.ParallelForOrSerial(0, d, (long)n * d * d / 2, row =>
        {
            var line = new double[row + 1];
            for (int i = 0; i < n; i++)
            {
                double weighted = responsibilities[i * _nComponents + component]
                    * (x[i * d + row] - means[component * d + row]);
                if (weighted == 0.0)
                {
                    continue;
                }

                for (int column = 0; column <= row; column++)
                {
                    line[column] += weighted * (x[i * d + column] - means[component * d + column]);
                }
            }

            for (int column = 0; column <= row; column++)
            {
                scatter[row * d + column] += line[column];
            }
        });
    }

    // Writes the inverse Cholesky factor of scatter / count + regCovar I and returns -log det / 2.
    private double InvertFactor(double[] scatter, int d, double count, double[] target, int offset)
    {
        var lower = new double[d * d];
        double logDeterminant = 0.0;
        for (int i = 0; i < d; i++)
        {
            for (int j = 0; j <= i; j++)
            {
                double sum = scatter[i * d + j] / count + (i == j ? _regCovar : 0.0);
                for (int m = 0; m < j; m++)
                {
                    sum -= lower[i * d + m] * lower[j * d + m];
                }

                if (i != j)
                {
                    lower[i * d + j] = sum / lower[j * d + j];
                    continue;
                }

                if (!(sum > 0.0))
                {
                    throw SingularCovariance();
                }

                lower[i * d + i] = Math.Sqrt(sum);
                logDeterminant += Math.Log(sum);
            }
        }

        for (int column = 0; column < d; column++)
        {
            for (int row = column; row < d; row++)
            {
                double sum = row == column ? 1.0 : 0.0;
                for (int m = column; m < row; m++)
                {
                    sum -= lower[row * d + m] * target[offset + m * d + column];
                }

                target[offset + row * d + column] = sum / lower[row * d + row];
            }
        }

        return -0.5 * logDeterminant;
    }

    private static InvalidOperationException SingularCovariance()
        => new InvalidOperationException(
            "A mixture component's covariance is not positive definite. Use fewer components or a larger regCovar, " +
            "or scale the features to similar ranges.");

    // One-hot responsibilities of a k-means clustering (k-means++ start, Lloyd iterations), scikit-learn's
    // init_params='kmeans'.
    private double[] KMeansResponsibilities(double[] x, int n, int d, Random random)
    {
        int k = _nComponents;
        var responsibilities = new double[n * k];
        var labels = new int[n];
        if (k > 1)
        {
            var centers = new double[k * d];
            var nearest = new double[n];
            Array.Copy(x, random.Next(n) * d, centers, 0, d);
            for (int i = 0; i < n; i++)
            {
                nearest[i] = SquaredDistance(x, i * d, centers, 0, d);
            }

            for (int c = 1; c < k; c++)
            {
                double target = random.NextDouble() * nearest.Sum();
                int chosen = 0;
                for (int i = 0; i < n; i++)
                {
                    if (nearest[i] > 0.0)
                    {
                        chosen = i;
                        target -= nearest[i];
                        if (target < 0.0) break;
                    }
                }

                Array.Copy(x, chosen * d, centers, c * d, d);
                for (int i = 0; i < n; i++)
                {
                    nearest[i] = Math.Min(nearest[i], SquaredDistance(x, i * d, centers, c * d, d));
                }
            }

            for (int iteration = 0; iteration < 300; iteration++)
            {
                bool changed = iteration == 0;
                for (int i = 0; i < n; i++)
                {
                    int best = 0;
                    double bestDistance = double.PositiveInfinity;
                    for (int c = 0; c < k; c++)
                    {
                        double distance = SquaredDistance(x, i * d, centers, c * d, d);
                        if (distance < bestDistance)
                        {
                            bestDistance = distance;
                            best = c;
                        }
                    }

                    changed |= labels[i] != best;
                    labels[i] = best;
                }

                if (!changed)
                {
                    break;
                }

                var sums = new double[k * d];
                var counts = new int[k];
                for (int i = 0; i < n; i++)
                {
                    counts[labels[i]]++;
                    for (int j = 0; j < d; j++)
                    {
                        sums[labels[i] * d + j] += x[i * d + j];
                    }
                }

                // An empty cluster keeps its centre
                for (int c = 0; c < k; c++)
                {
                    for (int j = 0; counts[c] > 0 && j < d; j++)
                    {
                        centers[c * d + j] = sums[c * d + j] / counts[c];
                    }
                }
            }
        }

        for (int i = 0; i < n; i++)
        {
            responsibilities[i * k + labels[i]] = 1.0;
        }

        return responsibilities;
    }

    private static double SquaredDistance(double[] a, int aOffset, double[] b, int bOffset, int d)
    {
        double sum = 0.0;
        for (int j = 0; j < d; j++)
        {
            double difference = a[aOffset + j] - b[bOffset + j];
            sum += difference * difference;
        }

        return sum;
    }
}
