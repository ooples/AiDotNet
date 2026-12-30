using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.AnomalyDetection.DistanceBased;

/// <summary>
/// Detects anomalies using SOS (Stochastic Outlier Selection).
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> SOS is based on the concept of affinity - how likely a point is to be
/// selected as a neighbor by other points. If a point has low affinity (other points rarely
/// select it as a neighbor), it is likely an outlier.
/// </para>
/// <para>
/// The algorithm works by:
/// 1. Compute pairwise affinities using Gaussian kernel
/// 2. Normalize affinities (like t-SNE probabilities)
/// 3. Compute binding probability for each point
/// 4. Points with low binding probability are outliers
/// </para>
/// <para>
/// <b>When to use:</b>
/// - When you want a probabilistic interpretation of outlierness
/// - Medium-sized datasets
/// - When local density variations exist
/// </para>
/// <para>
/// <b>Industry Standard Defaults:</b>
/// - Perplexity: 4.5
/// - Contamination: 0.1 (10%)
/// </para>
/// <para>
/// Reference: Janssens, J.H.M., et al. (2012). "Stochastic Outlier Selection." Technical Report.
/// </para>
/// <para>
/// The affinity uses the squared distance, as in the paper. The authors' package and PyOD use the distance itself; set
/// squaredDistances to false for that.
/// </para>
/// <para>
/// <b>Saved files contain the training rows:</b> new rows are compared with them, so the detector cannot score without
/// them. Do not share a saved detector when its training data is private.
/// </para>
/// </remarks>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.Statistical)]
[ModelTask(ModelTask.AnomalyDetection)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Matrix<>), typeof(Vector<>))]
[ResearchPaper("Stochastic Outlier Selection", "https://jmlr.org/papers/v14/janssens13a.html")]
public partial class SOSDetector<T> : AnomalyDetectorBase<T>
{
    // Version 1: the bandwidth search and the score of near-certain bindings changed.
    private protected override int ScoringVersion => 1;

    /// <inheritdoc/>
    private protected override string? RetrainReason(int savedVersion) =>
        "Older versions let the other rows being scored change a row's score, or lost precision when one neighbour was almost certain.";

    private readonly double _perplexity;
    private readonly DistanceMetricType _metric;
    private readonly double _tolerance;
    private readonly bool _squaredDistances;
    [Buffer]
    private Matrix<T>? _trainingData;

    // Per training row i: a_ij = exp(-precision_i * (D_ij - nearest_i)), D the dissimilarity, and the sum of a_ij over the other rows.
    // Measuring from the nearest row changes no probability and keeps the sum at 1 or more.
    private double[]? _precisions;
    private double[]? _nearest;
    private double[]? _affinitySums;

    // The limit of PyOD's and the authors' bandwidth search
    private const int MaxSearchSteps = 5000;

    /// <summary>
    /// Gets the perplexity parameter.
    /// </summary>
    public double Perplexity => _perplexity;

    /// <summary>
    /// Gets the distance between rows.
    /// </summary>
    public DistanceMetricType Metric => _metric;

    /// <summary>
    /// Gets how close the bandwidth search gets to the logarithm of the perplexity.
    /// </summary>
    public double Tolerance => _tolerance;

    /// <summary>
    /// Gets whether the affinity uses the squared distance, as in the paper.
    /// </summary>
    public bool SquaredDistances => _squaredDistances;

    /// <summary>
    /// Creates a new SOS anomaly detector.
    /// </summary>
    /// <param name="perplexity">
    /// Perplexity parameter (similar to t-SNE). Controls the effective number of neighbors.
    /// Default is 4.5, as in PyOD and the authors' package.
    /// </param>
    /// <param name="contamination">Expected proportion of anomalies. Default is 0.1 (10%).</param>
    /// <param name="randomSeed">Random seed for reproducibility. Default is 42.</param>
    /// <param name="metric">
    /// The distance between rows. Default is Euclidean. Mahalanobis uses the covariance of the training rows.
    /// </param>
    /// <param name="tolerance">
    /// How close the search for each row's bandwidth gets to the logarithm of the perplexity. Default is 1e-5.
    /// </param>
    /// <param name="squaredDistances">
    /// Default is true: the affinity uses the squared distance, as in the paper. False uses the distance itself, which
    /// gives the scores of the authors' package and PyOD.
    /// </param>
    public SOSDetector(double perplexity = 4.5, double contamination = 0.1, int randomSeed = 42,
        DistanceMetricType metric = DistanceMetricType.Euclidean, double tolerance = 1e-5, bool squaredDistances = true)
        : base(contamination, randomSeed)
    {
        if (!(perplexity >= 1) || double.IsInfinity(perplexity))
        {
            throw new ArgumentOutOfRangeException(nameof(perplexity),
                "Perplexity must be at least 1. Recommended is 4.5.");
        }

        if (!(tolerance > 0) || double.IsInfinity(tolerance))
        {
            throw new ArgumentOutOfRangeException(nameof(tolerance), "Tolerance must be positive. Recommended is 1e-5.");
        }

        _perplexity = perplexity;
        _metric = RowDistances.Checked(metric);
        _tolerance = tolerance;
        _squaredDistances = squaredDistances;
    }

    /// <inheritdoc/>
    public override void Fit(Matrix<T> X)
    {
        ValidateInput(X);

        int n = X.Rows;
        if (_perplexity > n - 1)
        {
            throw new ArgumentException(
                $"Perplexity ({_perplexity}) cannot exceed the number of other points ({n - 1}): no bandwidth reaches it, " +
                "and every point would bind every other uniformly. Use a smaller perplexity or more samples.",
                nameof(X));
        }

        var rows = RowDistances.Create(X, _metric);
        var precisions = new double[n];
        var nearest = new double[n];
        var dissimMatrix = new double[n * n];
        var sums = rows.Score(rows.Fitted, (i, distances) =>
        {
            int rowOffset = i * n;
            double least = double.PositiveInfinity;
            for (int j = 0; j < n; j++)
            {
                double d = Dissimilarity(distances[j]);
                dissimMatrix[rowOffset + j] = d;
                if (j != i && d < least) least = d;
            }

            for (int j = 0; j < n; j++)
            {
                distances[j] = dissimMatrix[rowOffset + j] - least;
            }

            nearest[i] = least;
            precisions[i] = FindPrecision(distances, n, i, out double sum);
            return sum;
        });

        // The score of row j: the probability that no other row binds to it (Janssens et al. 2012)
        // Reuse the precomputed dissimilarity matrix instead of recomputing all N x N distances.
        var scores = new double[n];
        for (int j = 0; j < n; j++)
        {
            double unbound = 1.0;
            for (int i = 0; i < n; i++)
            {
                if (i != j)
                {
                    double affinity = Math.Exp(-precisions[i] * (dissimMatrix[i * n + j] - nearest[i]));
                    unbound *= 1.0 - affinity / sums[i];
                }
            }

            scores[j] = Math.Max(0.0, unbound);
        }

        // A copy: changing the caller's matrix afterwards must not change the fitted model
        _trainingData = X.Clone();
        _precisions = precisions;
        _nearest = nearest;
        _affinitySums = sums;
        SetThresholdFromContamination(RowDistances.ToVector<T>(scores));
        _isFitted = true;
    }

    private double Dissimilarity(double distance) => _squaredDistances ? distance * distance : distance;

    private double Unbound(double[] distances, double[] precisions, double[] nearest, double[] sums, int row)
    {
        double unbound = 1.0;
        for (int i = 0; i < sums.Length; i++)
        {
            if (i != row) unbound *= 1.0 - Affinity(distances[i], precisions[i], nearest[i]) / sums[i];
        }

        return Math.Max(0.0, unbound);
    }

    private double Affinity(double distance, double precision, double nearest)
        => Math.Exp(-precision * (Dissimilarity(distance) - nearest));

    // The authors' search: double or halve the precision until the target is bracketed, then bisect. When more rows
    // tie for nearest than the perplexity asks for, no precision reaches it, and the rows that tie share the binding.
    private double FindPrecision(double[] excessDissimilarities, int n, int self, out double sum)
    {
        double target = Math.Log(_perplexity);
        double low = double.NegativeInfinity;
        double high = double.PositiveInfinity;
        double precision = 1.0;
        for (int step = 0; ; step++)
        {
            if ((step & 63) == 0) BuildCancellation.ThrowIfRequested();
            sum = 0.0;
            double weighted = 0.0;
            for (int j = 0; j < n; j++)
            {
                if (j == self) continue;
                double excess = excessDissimilarities[j];
                double affinity = Math.Exp(-precision * excess);
                sum += affinity;
                weighted += excess * affinity;
            }

            double difference = Math.Log(sum) + precision * weighted / sum - target;
            if (Math.Abs(difference) <= _tolerance || step == MaxSearchSteps)
            {
                return precision;
            }

            double next;
            if (difference > 0.0)
            {
                low = precision;
                next = double.IsPositiveInfinity(high) ? precision * 2.0 : (precision + high) / 2.0;
            }
            else
            {
                high = precision;
                next = double.IsNegativeInfinity(low) ? precision / 2.0 : (precision + low) / 2.0;
            }

            if (next == precision || next == 0.0 || double.IsInfinity(next))
            {
                return precision;
            }

            precision = next;
        }
    }

    /// <inheritdoc/>
    /// <remarks>
    /// Each row is scored on its own against the fitted training set: it joins the training points as one more
    /// point, each training point keeping its fitted bandwidth, and its score is the probability that no
    /// training point binds to it. A row equal to a training row gets the score that row had in training. The score
    /// of a row does not depend on the other rows of X; PyOD's does, because it only compares them with each other.
    /// </remarks>
    public override Vector<T> ScoreAnomalies(Matrix<T> X)
    {
        EnsureFitted();
        ValidateInput(X);

        if (_trainingData is not { } trainingData || _precisions is not { } precisions || _nearest is not { } nearest
            || _affinitySums is not { } sums)
        {
            throw new InvalidOperationException("Model not properly fitted.");
        }

        var rows = RowDistances.Create(trainingData, _metric);
        var query = rows.Prepare(X);
        return RowDistances.ToVector<T>(rows.Score(query, (q, distances) =>
        {
            int same = rows.FirstEqual(query, q);
            if (same >= 0)
            {
                return Unbound(distances, precisions, nearest, sums, same);
            }

            // b_iq = a_iq / (sum_i + a_iq), so 1 - b_iq = sum_i / (sum_i + a_iq)
            double unbound = 1.0;
            for (int i = 0; i < rows.Count; i++)
            {
                unbound *= sums[i] / (sums[i] + Affinity(distances[i], precisions[i], nearest[i]));
            }

            return unbound;
        }));
    }
}
