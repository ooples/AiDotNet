using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.AnomalyDetection.Statistical;

/// <summary>
/// Detects anomalies using percentile-based thresholds.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> This detector uses percentiles to identify extreme values. Points
/// that fall below the low percentile or above the high percentile are flagged as anomalies.
/// It's simple and effective for univariate or feature-wise anomaly detection.
/// </para>
/// <para>
/// The algorithm works by:
/// 1. Compute the specified percentiles for each feature
/// 2. For each point, check if values are outside the percentile bounds
/// 3. Score based on how far outside the bounds a point falls
/// </para>
/// <para>
/// <b>When to use:</b>
/// - Simple univariate anomaly detection
/// - When you don't want to assume a distribution
/// - As a baseline method
/// </para>
/// <para>
/// <b>Industry Standard Defaults:</b>
/// - Low percentile: 5 (5th percentile)
/// - High percentile: 95 (95th percentile)
/// - Contamination: none, so the method's own cut-off labels the rows
/// </para>
/// </remarks>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.Statistical)]
[ModelTask(ModelTask.AnomalyDetection)]
[ModelComplexity(ModelComplexity.Low)]
[ModelInput(typeof(Matrix<>), typeof(Vector<>))]
[ResearchPaper("Exploratory Data Analysis", "https://doi.org/10.1002/bimj.4710230408")]
public partial class PercentileDetector<T> : AnomalyDetectorBase<T>
{
    // True for a detector from a file of a version that ignored features without spread. It keeps scoring that way.
    private bool _skipsConstantFeatures;

    /// <inheritdoc/>
    private protected override Action<AiDotNet.Models.ModelStateRegistry<T>>? EarlierState => state =>
    {
        RegisterSkippedConstantFeatures(state, "PercentileDetector._skipsConstantFeatures", skips => _skipsConstantFeatures = skips);
    };

    private protected override bool HasOwnThreshold => true;

    // The score is the distance outside the two percentiles, so any positive score is an anomaly.
    private protected override double OwnThreshold => 0.0;

    private readonly double _lowPercentile;
    private readonly double _highPercentile;
    [AiDotNet.Attributes.FittedParameter]
    private Vector<T>? _lowThresholds;
    [AiDotNet.Attributes.FittedParameter]
    private Vector<T>? _highThresholds;
    [Buffer]
    private Vector<T>? _ranges;

    /// <summary>
    /// Gets the low percentile threshold.
    /// </summary>
    public double LowPercentile => _lowPercentile;

    /// <summary>
    /// Gets the high percentile threshold.
    /// </summary>
    public double HighPercentile => _highPercentile;

    /// <summary>
    /// Creates a new Percentile anomaly detector.
    /// </summary>
    /// <param name="lowPercentile">Low percentile threshold. Default is 5.</param>
    /// <param name="highPercentile">High percentile threshold. Default is 95.</param>
    /// <param name="contamination">
    /// The share of training rows to flag. Null (the default) flags by the two percentiles instead.
    /// </param>
    /// <param name="randomSeed">Random seed for reproducibility. Default is 42.</param>
    public PercentileDetector(double lowPercentile = 5, double highPercentile = 95,
        double? contamination = null, int randomSeed = 42)
        : base(contamination, randomSeed)
    {
        if (!(lowPercentile >= 0 && lowPercentile <= 100))
        {
            throw new ArgumentOutOfRangeException(nameof(lowPercentile),
                "LowPercentile must be between 0 and 100.");
        }

        if (!(highPercentile >= 0 && highPercentile <= 100))
        {
            throw new ArgumentOutOfRangeException(nameof(highPercentile),
                "HighPercentile must be between 0 and 100.");
        }

        if (lowPercentile >= highPercentile)
        {
            throw new ArgumentException(
                "LowPercentile must be less than HighPercentile.");
        }

        _lowPercentile = lowPercentile;
        _highPercentile = highPercentile;
    }

    /// <inheritdoc/>
    public override void Fit(Matrix<T> X)
    {
        ValidateInput(X);

        // Per-feature percentiles of the sorted columns and the range between them
        var engine = Engine;
        var (sorted, _) = engine.TensorSort(AnomalyTensorOps.ToTensor(X), 0, false);
        var low = AnomalyTensorOps.SortedColumnPercentile(sorted, _lowPercentile);
        var high = AnomalyTensorOps.SortedColumnPercentile(sorted, _highPercentile);
        _lowThresholds = low.ToVector();
        _highThresholds = high.ToVector();
        _ranges = engine.TensorSubtract(high, low).ToVector();

        _skipsConstantFeatures = false;
        // Calculate scores for training data to set threshold
        var trainingScores = ScoreAnomaliesInternal(X);
        SetThresholdFromContamination(trainingScores);

        _isFitted = true;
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

        var lowThresholds = _lowThresholds;
        var highThresholds = _highThresholds;
        var ranges = _ranges;

        if (lowThresholds == null || highThresholds == null || ranges == null)
        {
            throw new InvalidOperationException("Model not properly fitted.");
        }

        // Distance below the low percentile or above the high percentile, relative to the range;
        // the point's score is the largest across features
        return AnomalyTensorOps.MaxOutsideBand(X, lowThresholds.AsTensor(), highThresholds.AsTensor(), ranges.AsTensor(),
            _skipsConstantFeatures);
    }
}
