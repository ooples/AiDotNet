using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.AnomalyDetection.TimeSeries;

/// <summary>
/// Detects anomalies in time series data using Seasonal Hybrid ESD (S-H-ESD).
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> S-H-ESD combines seasonal decomposition with the Generalized ESD test
/// to detect anomalies in time series data. It handles seasonality by removing the seasonal
/// pattern before testing for outliers, making it effective for data with daily, weekly, or
/// yearly patterns.
/// </para>
/// <para>
/// The algorithm works by:
/// 1. Decompose the time series using STL (Seasonal and Trend decomposition using Loess)
/// 2. Extract the residual component (data after removing trend and seasonality)
/// 3. Apply GESD test on the residuals to find anomalies
/// </para>
/// <para>
/// <b>When to use:</b>
/// - Time series data with seasonal patterns
/// - Detecting anomalies that deviate from expected seasonal behavior
/// - Server metrics, website traffic, sensor data with regular patterns
/// </para>
/// <para>
/// <b>Industry Standard Defaults:</b>
/// - Season length: 7 (weekly pattern)
/// - Alpha: 0.05 (5% significance level)
/// - Max anomalies: 10% of data (the contamination, Twitter's <c>max_anoms</c>)
/// </para>
/// <para>
/// Reference: Twitter's "AnomalyDetection" package, based on Rosner (1983) GESD test.
/// </para>
/// </remarks>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelDomain(ModelDomain.TimeSeries)]
[ModelCategory(ModelCategory.TimeSeriesModel)]
[ModelCategory(ModelCategory.Statistical)]
[ModelTask(ModelTask.AnomalyDetection)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Matrix<>), typeof(Vector<>))]
[ResearchPaper("Automatic Anomaly Detection in the Cloud Via Statistical Learning", "https://arxiv.org/abs/1704.07706")]
public partial class SeasonalHybridESDDetector<T> : AnomalyDetectorBase<T>
{
    private readonly int _seasonLength;
    private readonly double _alpha;
    private readonly int? _maxAnomalies;
    private Vector<T>? _seasonalPattern;

    private T _trend;


    private T _residualStd;

    private int _nSamples;

    private T _residualCenter = MathHelper.GetNumericOperations<T>().Zero;

    private int _anomalyCount;

    // The fitted decomposition in double, which the scores are computed from.
    private double[] _patternD = Array.Empty<double>();
    private double _levelD;
    private double _centerD;
    private double _scaleD;

    /// <summary>
    /// Gets the season length (period).
    /// </summary>
    public int SeasonLength => _seasonLength;

    /// <summary>
    /// Gets the significance level.
    /// </summary>
    public double Alpha => _alpha;

    /// <summary>
    /// Creates a new Seasonal Hybrid ESD anomaly detector.
    /// </summary>
    /// <param name="seasonLength">
    /// Length of the seasonal period (e.g., 7 for weekly, 24 for hourly daily pattern).
    /// Default is 7.
    /// </param>
    /// <param name="alpha">
    /// Significance level for the ESD test. Default is 0.05 (5%).
    /// </param>
    /// <param name="maxAnomalies">
    /// Maximum number of anomalies the generalized ESD test may flag. If null, the contamination fraction of the
    /// training series is used.
    /// </param>
    /// <param name="contamination">
    /// The largest share of the series the generalized ESD test may flag (Twitter's <c>max_anoms</c>): the test
    /// examines at most <c>floor(contamination x n)</c> candidates, and flags those whose statistic exceeds its
    /// critical value at <paramref name="alpha"/>. It is an upper bound, not a quota: the test can flag fewer, or
    /// none. Ignored when <paramref name="maxAnomalies"/> is given. Default is 0.1 (10%).
    /// </param>
    /// <param name="randomSeed">Random seed for reproducibility. Default is 42.</param>
    public SeasonalHybridESDDetector(int seasonLength = 7, double alpha = 0.05, int? maxAnomalies = null,
        double contamination = 0.1, int randomSeed = 42)
        : base(contamination, randomSeed)
    {
        _residualStd = NumOps.Zero;
        _trend = NumOps.Zero;
        if (seasonLength < 2)
        {
            throw new ArgumentOutOfRangeException(nameof(seasonLength),
                "SeasonLength must be at least 2. Common values are 7 (weekly) or 24 (hourly/daily).");
        }

        if (alpha <= 0 || alpha >= 1)
        {
            throw new ArgumentOutOfRangeException(nameof(alpha),
                "Alpha must be between 0 and 1. Recommended value is 0.05.");
        }

        _seasonLength = seasonLength;
        _alpha = alpha;
        _maxAnomalies = maxAnomalies;
    }

    public override void Fit(Matrix<T> X)
    {
        ValidateInput(X);

        if (X.Columns != 1)
        {
            throw new ArgumentException(
                "S-H-ESD expects univariate time series (1 column). For multivariate data, apply to each feature separately.",
                nameof(X));
        }

        int n = X.Rows;
        _nSamples = n;

        // Validate series length is sufficient for seasonal decomposition
        if (n < _seasonLength)
        {
            throw new ArgumentException(
                $"Time series length ({n}) must be at least the season length ({_seasonLength}).",
                nameof(X));
        }

        double[] y = X.GetColumn(0).AsTensor().Cast<double>().ToArray();
        double[] residuals = DecomposeTimeSeries(y);

        // Generalized ESD on the residuals (Rosner 1983), with the median and the MAD in place of the mean and the
        // standard deviation (Hochenbaum, Vallis and Kejariwal 2017): the anomalies are the first k points removed,
        // k the last step whose statistic exceeds its critical value.
        // At most maxAnomalies candidates, by default the contamination share of the series (Twitter's max_anoms,
        // trunc(n x max_anoms)).
        int maxAnomalies = _maxAnomalies ?? (int)Math.Floor(_contamination * n);
        maxAnomalies = Math.Max(0, Math.Min(maxAnomalies, n - 2));
        var anomalies = GeneralizedEsd(residuals, maxAnomalies, _alpha);

        // Predict flags a point when its score is above the threshold: the threshold is the largest score among the
        // points the test kept (the largest of all when it found none), so the training points flagged are the
        // test's anomalies whenever they are the highest-scoring ones (removing a point moves the median and the MAD
        // only slightly, so they almost always are).
        var trainingScores = ScoreAnomaliesInternal(X);
        double[] scores = trainingScores.AsTensor().Cast<double>().ToArray();
        var flagged = new HashSet<int>(anomalies);
        double threshold = double.NegativeInfinity;
        for (int i = 0; i < n; i++)
        {
            if (!flagged.Contains(i) && scores[i] > threshold) threshold = scores[i];
        }

        if (double.IsNegativeInfinity(threshold)) threshold = scores.Min() - 1;
        _threshold = NumOps.FromDouble(threshold);
        SetTrainingScores(trainingScores);
        _anomalyCount = anomalies.Count;

        _isFitted = true;
    }

    /// <summary>The number of anomalies the generalized ESD test found in the training series.</summary>
    public int AnomalyCount => _anomalyCount;

    private static double Median(IReadOnlyList<double> values)
    {
        var sorted = values.ToArray();
        Array.Sort(sorted);
        int m = sorted.Length / 2;
        return sorted.Length % 2 == 1 ? sorted[m] : 0.5 * (sorted[m - 1] + sorted[m]);
    }

    // R's mad(): 1.4826 times the median absolute deviation from the median.
    private static double Mad(IReadOnlyList<double> values, double median)
        => 1.4826 * Median(values.Select(v => Math.Abs(v - median)).ToArray());

    // The ESD's scale: the MAD, unless more than half the values sit at the median, where it is 0 or only the
    // decomposition's rounding (below 1e-9 of the largest deviation; relative, so a series and its multiple are
    // treated alike). R's test stops at an exact 0 and divides by the rounding otherwise; here the root-mean-square
    // deviation from the median (summed in double) takes over, so a lone spike on an exactly periodic series is
    // still tested. A series whose values all equal the median has scale 0.
    private static double Scale(IReadOnlyList<double> values, double center)
    {
        double mad = Mad(values, center);
        double largest = 0, sumSquares = 0;
        foreach (double v in values)
        {
            largest = Math.Max(largest, Math.Abs(v - center));
            sumSquares += (v - center) * (v - center);
        }

        return mad > 1e-9 * largest ? mad : Math.Sqrt(sumSquares / values.Count);
    }

    private static List<int> GeneralizedEsd(double[] residuals, int maxAnomalies, double alpha)
    {
        int n = residuals.Length;
        var remaining = Enumerable.Range(0, n).ToList();
        var removed = new List<int>();
        int count = 0;
        for (int i = 1; i <= maxAnomalies; i++)
        {
            var values = remaining.Select(k => residuals[k]).ToArray();
            double median = Median(values);
            double sigma = Scale(values, median);
            if (!(sigma > 0)) break;

            int worst = 0;
            double r = double.NegativeInfinity;
            for (int k = 0; k < values.Length; k++)
            {
                double deviation = Math.Abs(values[k] - median) / sigma;
                if (deviation > r)
                {
                    r = deviation;
                    worst = k;
                }
            }

            removed.Add(remaining[worst]);
            remaining.RemoveAt(worst);

            double p = 1 - alpha / (2.0 * (n - i + 1));
            double t = AnomalyTensorOps.StudentTQuantile(p, n - i - 1);
            double lambda = t * (n - i) / Math.Sqrt((n - i - 1 + t * t) * (n - i + 1));
            if (r > lambda) count = i;
        }

        return removed.GetRange(0, count);
    }

    /// <inheritdoc/>
    public override Vector<T> ScoreAnomalies(Matrix<T> X)
    {
        EnsureFitted();
        return ScoreAnomaliesInternal(X);
    }

    private Vector<T> ScoreAnomaliesInternal(Matrix<T> X)
    {
        ValidateInput(X);

        if (X.Columns != 1)
        {
            throw new ArgumentException(
                "S-H-ESD expects univariate time series (1 column).",
                nameof(X));
        }

        var seasonalPattern = _seasonalPattern ?? throw new InvalidOperationException("_seasonalPattern has not been initialized.");

        // Score: the robust z-score |r - median(r)| / MAD(r) of the residual r = x - seasonal - median(x), with the
        // training residuals' median and MAD (the first step of the ESD test); 0 for a zero scale.
        if (!NumOps.GreaterThan(_residualStd, NumOps.Zero))
        {
            return new Vector<T>(X.Rows);
        }

        // In double: for Half the series' level and the seasonal pattern are far coarser than the residuals.
        double[] x = X.GetColumn(0).AsTensor().Cast<double>().ToArray();
        double[] pattern = _patternD.Length > 0 ? _patternD : seasonalPattern.AsTensor().Cast<double>().ToArray();
        // (The double copies are absent from a detector restored without them: the stored T values then serve.)
        bool haveDouble = _patternD.Length > 0;
        double offset = haveDouble ? _levelD + _centerD : NumOps.ToDouble(_trend) + NumOps.ToDouble(_residualCenter);
        double scale = haveDouble ? _scaleD : NumOps.ToDouble(_residualStd);
        var scores = new double[x.Length];
        for (int i = 0; i < x.Length; i++) scores[i] = Math.Abs(x[i] - pattern[i % pattern.Length] - offset) / scale;
        return new Vector<double>(scores).AsTensor().Cast<T>().ToVector();
    }

    // The residuals x - seasonal - median(x), the seasonal component from R's stl(x, s.window = "periodic",
    // robust = TRUE) as Twitter's AnomalyDetection takes it: s.window 10 n + 1 with degree 0 (a cycle-subseries
    // mean), t.window the smallest odd integer >= 1.5 period / (1 - 1.5 / s.window), l.window the smallest odd
    // integer >= period, jumps a tenth of each window rounded up, one inner pass and fifteen robustness passes, and
    // the seasonal component then averaged over each phase.
    private double[] DecomposeTimeSeries(double[] y)
    {
        int n = y.Length;
        int period = _seasonLength;
        int seasonalWindow = 10 * n + 1;
        int trendWindow = NextOdd((int)Math.Ceiling(1.5 * period / (1 - 1.5 / seasonalWindow)));
        int lowPassWindow = NextOdd(period);
        var (_, seasonal) = AiDotNet.TimeSeries.StlLoess.Decompose(
            y, period, seasonalWindow, trendWindow, lowPassWindow,
            seasonalDegree: 0, trendDegree: 1, lowPassDegree: 1,
            seasonalJump: (seasonalWindow + 9) / 10, trendJump: (trendWindow + 9) / 10, lowPassJump: (lowPassWindow + 9) / 10,
            innerPasses: 1, robustPasses: 15, robustCutoff: 0.001);

        var pattern = new double[period];
        var counts = new int[period];
        for (int i = 0; i < n; i++)
        {
            pattern[i % period] += seasonal[i];
            counts[i % period]++;
        }

        for (int k = 0; k < period; k++) pattern[k] = counts[k] > 0 ? pattern[k] / counts[k] : 0;
        _seasonalPattern = new Vector<double>(pattern).AsTensor().Cast<T>().ToVector();

        double level = Median(y);
        _trend = NumOps.FromDouble(level);
        var residuals = new double[n];
        for (int i = 0; i < n; i++) residuals[i] = y[i] - pattern[i % period] - level;

        double center = Median(residuals);
        double scale = Scale(residuals, center);

        _residualCenter = NumOps.FromDouble(center);
        _residualStd = NumOps.FromDouble(scale > 0 && !double.IsNaN(scale) ? scale : 0);
        _patternD = pattern;
        _levelD = level;
        _centerD = center;
        _scaleD = scale > 0 && !double.IsNaN(scale) ? scale : 0;
        return residuals;
    }

    private static int NextOdd(int x) => x % 2 == 0 ? x + 1 : x;
}
