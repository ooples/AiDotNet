using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.AnomalyDetection.Statistical;

/// <summary>
/// Detects anomalies using the Z-Score method (standard score).
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> The Z-Score measures how many standard deviations a value is from the mean.
/// A Z-Score of 0 means the value equals the mean. A Z-Score of 2 means the value is 2 standard
/// deviations above the mean. Points with extreme Z-Scores (typically |Z| > 3) are anomalies.
/// </para>
/// <para>
/// <b>When to use:</b>
/// - Your data is approximately normally distributed
/// - You want a simple, interpretable method
/// - You have single-variable or multi-variable data where anomalies are extreme in at least one dimension
/// </para>
/// <para>
/// <b>Industry Standard Defaults:</b>
/// - Threshold: 3.0 (flags ~0.3% of normally distributed data)
/// - Contamination: none, so the method's own cut-off labels the rows
/// </para>
/// </remarks>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.Statistical)]
[ModelTask(ModelTask.AnomalyDetection)]
[ModelComplexity(ModelComplexity.Low)]
[ModelInput(typeof(Matrix<>), typeof(Vector<>))]
[ResearchPaper("Exploratory Data Analysis", "https://doi.org/10.1002/bimj.4710230408")]
public partial class ZScoreDetector<T> : AnomalyDetectorBase<T>
{
    // Version 1: a file of version 0 can come from a release that labelled rows by the cut-off of the test, not by the
    // threshold it saved.
    private protected override int ScoringVersion => 1;

    /// <inheritdoc/>
    private protected override bool CanLoad(int savedVersion) => true;

    /// <inheritdoc/>
    /// <remarks>The file does not contain <see cref="ZThreshold"/>: the setting of this detector applies.</remarks>
    private protected override void AdoptOldFile(int savedVersion)
    {
        if (!LoadedFromRelease) return;
        _threshold = NumOps.FromDouble(_zThreshold);
        _skipsConstantColumns = true;
    }

    private protected override bool HasOwnThreshold => true;

    // A row is an anomaly when |z| exceeds the configured threshold.
    private protected override double OwnThreshold => _zThreshold;

    // Not readonly: an ensemble builds this detector in Fit, so a fresh instance must learn its configuration from the saved state.
    private double _zThreshold;
    // These fitted statistics are absent on a fresh detector. They join the persistent state once
    // Fit materializes them, but their absence must not make the independently constructed
    // threshold slot unreadable.
    [Buffer(Availability = AiDotNet.Models.Parameters.ParameterAvailability.Conditional)]
    private Vector<T>? _means;
    [Buffer(Availability = AiDotNet.Models.Parameters.ParameterAvailability.Conditional)]
    private Vector<T>? _stds;
    // True for a file of a release up to 0.237.1, which left out the columns that were constant in training
    private bool _skipsConstantColumns;

    /// <summary>
    /// Gets the Z-Score cut-off. Predict flags the rows above it unless a contamination was given.
    /// </summary>
    public double ZThreshold => _zThreshold;

    /// <summary>
    /// Gets the fitted mean values for each feature.
    /// </summary>
    public Vector<T>? Means => _means;

    /// <summary>
    /// Gets the fitted standard deviation values for each feature.
    /// </summary>
    public Vector<T>? StandardDeviations => _stds;

    /// <summary>
    /// Creates a new Z-Score anomaly detector.
    /// </summary>
    /// <param name="zThreshold">
    /// A row is an anomaly when a feature lies more than this many standard deviations from its mean. Default is 3.
    /// Common values:
    /// - 2.0: More sensitive, flags ~5% of normal data
    /// - 3.0: Standard, flags ~0.3% of normal data
    /// - 4.0: Less sensitive, flags ~0.006% of normal data
    /// </param>
    /// <param name="contamination">
    /// The share of training rows to flag. Null (the default) flags by <paramref name="zThreshold"/> instead.
    /// </param>
    /// <param name="randomSeed">Random seed for reproducibility.</param>
    public ZScoreDetector(double zThreshold = 3.0, double? contamination = null, int randomSeed = 42)
        : base(contamination, randomSeed)
    {
        if (!(zThreshold > 0) || double.IsInfinity(zThreshold))
        {
            throw new ArgumentOutOfRangeException(nameof(zThreshold),
                "Z-Score threshold must be finite and positive. Common values are 2.0, 3.0, or 4.0.");
        }

        _zThreshold = zThreshold;
    }

    /// <inheritdoc/>
    public override void Fit(Matrix<T> X)
    {
        ValidateInput(X);

        int nFeatures = X.Columns;

        // Calculate mean and standard deviation for each feature
        (_means, _stds) = AnomalyTensorOps.ColumnMeanStd(X);
        _skipsConstantColumns = false;

        // Calculate anomaly scores for training data and set threshold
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

        var stds = _stds ?? throw new InvalidOperationException("_stds has not been initialized.");
        var means = _means ?? throw new InvalidOperationException("_means has not been initialized.");

        if (X.Columns != stds.Length)
        {
            throw new ArgumentException(
                $"Input has {X.Columns} features, but model was fitted with {stds.Length} features.",
                nameof(X));
        }

        // Maximum absolute Z-score |x - mean| / std across features (constant, zero-std features skipped)
        return AnomalyTensorOps.MaxStandardizedDeviation(X, means, stds, _skipsConstantColumns);
    }
}
