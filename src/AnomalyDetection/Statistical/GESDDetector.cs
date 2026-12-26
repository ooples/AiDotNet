using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.AnomalyDetection.Statistical;

/// <summary>
/// Detects anomalies with Rosner's generalized extreme Studentized deviate (GESD) test.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> The test removes the most extreme value again and again and checks each time whether it was
/// too extreme for normal data. That way several outliers cannot hide each other.
/// </para>
/// <para>
/// <b>Implementation</b>, for every feature:
/// 1. Compute |x - mean| / std for each value
/// 2. Remove the most extreme value, recompute the mean and deviation, and repeat up to maxOutliers times
/// 3. The outliers are all values removed up to the last step whose statistic exceeds its critical value
/// </para>
/// <para>
/// <b>When to use:</b>
/// - Data is approximately normally distributed
/// - Several outliers may hide each other from a single-outlier test
/// </para>
/// <para>
/// <b>Industry Standard Defaults:</b>
/// - Alpha (significance level): 0.05 (5%)
/// - Contamination: none, so the test itself decides which rows are outliers
/// </para>
/// <para>
/// Reference: Rosner, B. (1983). "Percentage Points for a Generalized ESD Many-Outlier Procedure."
/// Technometrics.
/// </para>
/// </remarks>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.Statistical)]
[ModelTask(ModelTask.AnomalyDetection)]
[ModelComplexity(ModelComplexity.Low)]
[ModelInput(typeof(Matrix<>), typeof(Vector<>))]
[ResearchPaper("Percentage Points for a Generalized ESD Many-Outlier Procedure", "https://doi.org/10.2307/1268549", Year = 1983, Authors = "Bernard Rosner")]
public partial class GESDDetector<T> : AnomalyDetectorBase<T>
{
    // Keep the original margin for float and double. Half needs one full step above 1 to survive storage.
    private const double RemovedScoreMargin = 1e-6;
    private const double HalfStepAboveOne = 1.0 / 1024.0;

    private protected override bool HasOwnThreshold => true;

    // Scores are in units of the test's cut-off.
    private protected override double OwnThreshold => 1.0;

    // Version 1: scores became distances in units of the sequential test's cut-off.
    private protected override int ScoringVersion => 1;

    /// <inheritdoc/>
    private protected override bool CanLoad(int savedVersion) => true;

    /// <inheritdoc/>
    /// <remarks>The score is still the largest standardized deviation; only what the columns are divided by has changed, and that is saved.</remarks>
    private protected override void AdoptOldFile(int savedVersion)
    {
        _skipsConstantColumns = LoadedFromRelease;
        AllowForRounding();
    }

    /// <inheritdoc/>
    private protected override ReplacedDetector? Replaces => new("AiDotNet.AnomalyDetection.Statistical.ESDDetector`1",
        ("ESDDetector._means", "GESDDetector._means", false),
        ("ESDDetector._stds", "GESDDetector._stds", false),
        ("ESDDetector._criticalValue", "GESDDetector._criticalValues", true),
        ("ESDDetector._nFeatures", "GESDDetector._nFeatures", false));

    /// <inheritdoc/>
    /// <remarks>Its score was the largest standardized deviation as well, and it labelled by the threshold in the file.</remarks>
    private protected override void AdoptReplacedFile()
    {
        _skipsConstantColumns = true;
        AllowForRounding();
    }

    private readonly double _alpha;
    private readonly int? _maxOutliers;
    [Buffer]
    private Vector<T>? _means;
    [Buffer]
    private Vector<T>? _stds;
    [Buffer]
    private Vector<T>? _criticalValues;
    private int _nFeatures;
    // True for a file of a release up to 0.237.1, which left out the columns that were constant in training
    private bool _skipsConstantColumns;

    /// <summary>
    /// Gets the significance level (alpha) for the test.
    /// </summary>
    public double Alpha => _alpha;

    /// <summary>
    /// Gets the maximum number of outliers to detect, or null when it follows from the number of training rows.
    /// </summary>
    public int? MaxOutliersCount => _maxOutliers;

    /// <summary>
    /// Gets the critical value of the first step of the test, for all training rows, or 0 before fitting.
    /// </summary>
    /// <remarks>
    /// It applies to the statistic |x - mean| / std of the whole sample. ScoreAnomalies is already divided by the
    /// test's cut-off, so compare its scores with 1.
    /// </remarks>
    public T CriticalValue => _criticalValues is null ? NumOps.Zero : _criticalValues[0];

    /// <summary>The Rosner critical values lambda_1..lambda_r (set by Fit).</summary>
    internal Vector<T>? CriticalValues => _criticalValues;

    /// <summary>
    /// Creates a new GESD anomaly detector.
    /// </summary>
    /// <param name="maxOutliers">
    /// Maximum number of outliers to detect. Default is 10. Null takes the contamination share of the training rows
    /// (10% when no contamination is given), at least 1.
    /// </param>
    /// <param name="alpha">
    /// The significance level for the test. Default is 0.05 (5%).
    /// </param>
    /// <param name="contamination">
    /// The share of training rows to flag. Null (the default) flags by the generalized ESD test at <paramref name="alpha"/> instead.
    /// </param>
    /// <param name="randomSeed">
    /// Random seed for reproducibility. Default is 42.
    /// </param>
    public GESDDetector(int? maxOutliers = 10, double alpha = 0.05, double? contamination = null, int randomSeed = 42)
        : base(contamination, randomSeed)
    {
        if (maxOutliers is < 1)
        {
            throw new ArgumentOutOfRangeException(nameof(maxOutliers),
                "Maximum outliers must be at least 1.");
        }

        if (!(alpha > 0 && alpha < 1))
        {
            throw new ArgumentOutOfRangeException(nameof(alpha),
                "Alpha must be between 0 and 1. Recommended value is 0.05.");
        }

        _maxOutliers = maxOutliers;
        _alpha = alpha;
    }

    /// <inheritdoc/>
    /// <remarks>
    /// Runs Rosner's (1983) sequential test on every feature. The mean and deviation of the values left after removing
    /// the outliers become the reference for scoring, and the cut-off for a value is Grubbs' critical value for that
    /// value joined to them, which is the comparison the last step of the test makes.
    /// </remarks>
    public override void Fit(Matrix<T> X)
    {
        ValidateInput(X);

        int n = X.Rows;
        int d = X.Columns;
        int maxOutliers = _maxOutliers ?? Math.Max(1, (int)(n * _contamination));
        // lambda_r needs t on n - r - 1 >= 1 degrees of freedom, so two samples must remain after r removals
        if (n - maxOutliers < 2)
        {
            throw new ArgumentException(
                $"Number of samples ({n}) must exceed maximum outliers ({maxOutliers}) by at least two.",
                nameof(X));
        }

        var values = AnomalyTensorOps.ToFiniteDoubles(AnomalyTensorOps.ToTensor(X), nameof(X));
        var critical = new double[maxOutliers];
        for (int i = 0; i < critical.Length; i++)
        {
            critical[i] = GrubbsCriticalValue(n - i);
        }

        var means = new double[d];
        var scales = new double[d];
        var removed = new bool[n];
        for (int j = 0; j < d; j++)
        {
            var (mean, deviation, outliers) = SequentialTest(values, n, d, j, critical);
            foreach (int row in outliers)
            {
                removed[row] = true;
            }

            means[j] = mean;
            scales[j] = deviation * CutoffInDeviations(n - outliers.Count);
        }

        _nFeatures = d;
        _skipsConstantColumns = false;
        _means = RowDistances.ToVector<T>(means);
        _stds = RowDistances.ToVector<T>(scales);
        _criticalValues = RowDistances.ToVector<T>(critical);

        // A value removed early can lie nearer the final mean than the last one removed; the test still counts it
        // as an outlier, so its training score is held above the cut-off.
        var trainingScores = AnomalyTensorOps.ToDoubles(AnomalyTensorOps.MaxStandardizedDeviation(X, _means, _stds).AsTensor());
        for (int i = 0; i < n; i++)
        {
            if (removed[i] && !(trainingScores[i] > 1.0))
            {
                trainingScores[i] = OwnThreshold + (typeof(T) == typeof(Half) ? HalfStepAboveOne : RemovedScoreMargin);
            }
            else if (!removed[i] && _useOwnThreshold && trainingScores[i] > OwnThreshold)
            {
                // Rosner's test declares at most maxOutliers values of a column to be outliers, also if the next one is as far out
                trainingScores[i] = OwnThreshold;
            }
        }

        SetThresholdFromContamination(RowDistances.ToVector<T>(trainingScores));
        _isFitted = true;
    }

    /// <inheritdoc/>
    /// <remarks>
    /// The score is the distance from the mean of the clean values divided by the test's cut-off distance, the largest
    /// over the features: above 1, the test calls the value an outlier.
    /// </remarks>
    public override Vector<T> ScoreAnomalies(Matrix<T> X)
    {
        EnsureFitted();
        ValidateInput(X);

        var means = _means ?? throw new InvalidOperationException("Model not properly fitted.");
        var stds = _stds ?? throw new InvalidOperationException("Model not properly fitted.");
        if (X.Columns != _nFeatures)
        {
            throw new ArgumentException(
                $"Input has {X.Columns} features, but model was fitted with {_nFeatures} features.",
                nameof(X));
        }

        return AnomalyTensorOps.MaxStandardizedDeviation(X, means, stds, _skipsConstantColumns);
    }

    // Removes the most extreme value up to r times. The outliers are the values removed up to the last step whose
    // statistic exceeds its critical value; the mean and deviation are those of the values that are left then.
    private static (double Mean, double Deviation, List<int> Outliers) SequentialTest(double[] values, int n, int d,
        int column, double[] critical)
    {
        var rows = new List<int>(n);
        for (int i = 0; i < n; i++)
        {
            rows.Add(i);
        }

        var order = new List<int>(critical.Length);
        var (mean, deviation) = MeanDeviation(values, d, column, rows);
        double bestMean = mean;
        double bestDeviation = deviation;
        int outlierCount = 0;
        for (int step = 0; step < critical.Length && deviation > 0.0; step++)
        {
            int farthest = 0;
            double distance = -1.0;
            for (int i = 0; i < rows.Count; i++)
            {
                double candidate = Math.Abs(values[rows[i] * d + column] - mean);
                if (candidate > distance)
                {
                    distance = candidate;
                    farthest = i;
                }
            }

            bool exceeds = distance / deviation > critical[step];
            order.Add(rows[farthest]);
            rows.RemoveAt(farthest);
            (mean, deviation) = MeanDeviation(values, d, column, rows);
            if (exceeds)
            {
                outlierCount = order.Count;
                bestMean = mean;
                bestDeviation = deviation;
            }
        }

        return (bestMean, bestDeviation, order.GetRange(0, outlierCount));
    }

    // Mean and sample standard deviation (n - 1); exactly (value, 0) when all values are the same.
    private static (double Mean, double Deviation) MeanDeviation(double[] values, int d, int column, List<int> rows)
    {
        double first = values[rows[0] * d + column];
        double sum = 0.0;
        bool constant = true;
        foreach (int row in rows)
        {
            double value = values[row * d + column];
            constant &= value == first;
            sum += value;
        }

        if (constant)
        {
            return (first, 0.0);
        }

        double mean = sum / rows.Count;
        double squares = 0.0;
        foreach (int row in rows)
        {
            double difference = values[row * d + column] - mean;
            squares += difference * difference;
        }

        return (mean, Math.Sqrt(squares / (rows.Count - 1)));
    }

    // Rosner's lambda_i for n observations depends only on N = n - i + 1, the number still in the sample, and equals
    // the two-sided Grubbs critical value for N: (N - 1) t / sqrt((N - 2 + t^2) N), t = t(1 - alpha / (2N), N - 2).
    private double GrubbsCriticalValue(int sampleSize)
    {
        double t = AnomalyTensorOps.StudentTQuantile(1 - _alpha / (2.0 * sampleSize), sampleSize - 2);
        return (sampleSize - 1) * t / Math.Sqrt((sampleSize - 2 + t * t) * sampleSize);
    }

    // The distance from the mean of m values, in their standard deviations, at which one more value reaches the
    // critical value R of the m + 1 values together. With a = m / (m + 1), the joined statistic satisfies
    // R^2 = m a^2 z^2 / (m - 1 + a z^2), solved here for z.
    private double CutoffInDeviations(int m)
    {
        double critical = GrubbsCriticalValue(m + 1);
        double a = m / (m + 1.0);
        return Math.Sqrt(critical * critical * (m - 1) / (a * (m * a - critical * critical)));
    }
}
