using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.Tensors.LinearAlgebra;
using Newtonsoft.Json;

namespace AiDotNet.AnomalyDetection.Statistical;

/// <summary>
/// Detects anomalies using Median Absolute Deviation (MAD).
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> MAD is a robust measure of spread that uses the median instead of
/// the mean. Unlike standard deviation, MAD is resistant to outliers. Points far from the
/// median (in terms of MAD units) are flagged as anomalies.
/// </para>
/// <para>
/// The algorithm works by:
/// 1. Compute the median of each feature
/// 2. Compute MAD = median(|x - median|) for each feature
/// 3. Score points based on their deviation from median in MAD units
/// 4. High scores indicate anomalies
/// </para>
/// <para>
/// <b>When to use:</b>
/// - Data with heavy-tailed distributions
/// - When outliers may skew standard statistics
/// - As a robust alternative to Z-score
/// </para>
/// <para>
/// <b>Industry Standard Defaults:</b>
/// - Threshold: 3.5 MAD units
/// - Scale factor: 1.4826 (for Gaussian consistency)
/// - Contamination: none, so the method's own cut-off labels the rows
/// </para>
/// <para>
/// Reference: Leys, C., et al. (2013). "Detecting outliers: Do not use standard deviation
/// around the mean, use absolute deviation around the median." Journal of Experimental Social Psychology.
/// </para>
/// </remarks>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.Statistical)]
[ModelTask(ModelTask.AnomalyDetection)]
[ModelComplexity(ModelComplexity.Low)]
[ModelInput(typeof(Matrix<>), typeof(Vector<>))]
[ResearchPaper("Detecting outliers: Do not use standard deviation around the mean, use absolute deviation around the median", "https://doi.org/10.1016/j.jesp.2013.03.013", Year = 2013, Authors = "Christophe Leys, Christophe Ley, Olivier Klein, Philippe Bernard, Laurent Licata")]
public partial class MADDetector<T> : AnomalyDetectorBase<T>, ITrainingNoticeSource
{
    private protected override bool HasOwnThreshold => true;

    // A row is an anomaly when its scaled deviation from the median exceeds the configured threshold.
    private protected override double OwnThreshold => _madThreshold;

    // Version 1: the state holds the MADs without the scale factor.
    private protected override int ScoringVersion => 1;

    /// <inheritdoc/>
    private protected override bool CanLoad(int savedVersion) => true;

    /// <inheritdoc/>
    /// <remarks>Its MADs contain the scale factor already.</remarks>
    private protected override void AdoptOldFile(int savedVersion)
    {
        _releaseFactor = 1.0;
        _assumesCutoff = false;
        AllowForRounding();
    }

    /// <inheritdoc/>
    private protected override ReplacedDetector? Replaces => new("AiDotNet.AnomalyDetection.Statistical.ModifiedZScoreDetector`1",
        ("ModifiedZScoreDetector._medians", "MADDetector._medians", false),
        ("ModifiedZScoreDetector._mads", "MADDetector._mads", false));

    /// <inheritdoc/>
    /// <remarks>
    /// Its score was 0.6745 |x - median| / MAD, and it labelled by its own cut-off instead of the threshold in the file. The file
    /// does not contain that cut-off: <see cref="MADThreshold"/> applies, which has the same default of 3.5. A notice says so when it
    /// is the default. A whole result does contain the cut-off, in the description of the detector.
    /// </remarks>
    private protected override void AdoptReplacedFile()
    {
        _releaseFactor = 0.6745;
        _threshold = NumOps.FromDouble(_madThreshold);
        _assumesCutoff = !_hasReleaseCutoff && _madThreshold == DefaultThreshold;
    }

    IReadOnlyList<string> ITrainingNoticeSource.TrainingNotices => _assumesCutoff
        ? new[]
        {
            "This detector was saved as a ModifiedZScoreDetector by an older version. The file does not contain the cut-off; 3.5 is " +
            "used. Set madThreshold if the detector was trained with another value.",
        }
        : Array.Empty<string>();

    // The cut-off of a ModifiedZScoreDetector under its old name, in a result saved by a release up to 0.237.1. Read only.
    [JsonProperty("ModifiedZThreshold")]
    private double ReleaseCutoff
    {
        set
        {
            RequirePositive(value, "ModifiedZThreshold", "Recommended is 3.5.");
            _madThreshold = value;
            _hasReleaseCutoff = true;
        }
    }

    private const double DefaultThreshold = 3.5;

    // Not readonly: a file keeps it, and a result of a release sets it under its old name
    private double _madThreshold;
    [AiDotNet.Attributes.Scratch]
    private bool _hasReleaseCutoff;
    // True for a file of a ModifiedZScoreDetector whose cut-off is unknown
    private bool _assumesCutoff;
    private readonly double _scaleFactor;
    [Buffer]
    private Vector<T>? _medians;
    [Buffer]
    private Vector<T>? _mads;
    // For a file of a release up to 0.237.1, what the score multiplies the deviation by instead of using the scale factor; else 0
    private double _releaseFactor;

    /// <summary>
    /// Gets the MAD threshold for anomaly detection.
    /// </summary>
    public double MADThreshold => _madThreshold;

    /// <summary>
    /// Gets the fitted median of each feature, or null before fitting.
    /// </summary>
    public Vector<T>? Medians => _medians;

    /// <summary>
    /// Gets the fitted median absolute deviation of each feature, without the scale factor, or null before fitting.
    /// </summary>
    public Vector<T>? MADs => _mads;

    /// <summary>
    /// Creates a new MAD anomaly detector.
    /// </summary>
    /// <param name="madThreshold">
    /// Number of MAD units beyond which a point is considered anomalous. Default is 3.5.
    /// </param>
    /// <param name="scaleFactor">
    /// Scale factor for MAD (1.4826 for consistency with std for normal data). Default is 1.4826.
    /// </param>
    /// <param name="contamination">
    /// The share of training rows to flag. Null (the default) flags by <paramref name="madThreshold"/> instead.
    /// </param>
    /// <param name="randomSeed">Random seed for reproducibility. Default is 42.</param>
    public MADDetector(double madThreshold = 3.5, double scaleFactor = 1.4826,
        double? contamination = null, int randomSeed = 42)
        : base(contamination, randomSeed)
    {
        RequirePositive(madThreshold, nameof(madThreshold), "Recommended is 3.5.");

        RequirePositive(scaleFactor, nameof(scaleFactor), "Standard is 1.4826.");

        _madThreshold = madThreshold;
        _scaleFactor = scaleFactor;
    }

    /// <inheritdoc/>
    public override void Fit(Matrix<T> X)
    {
        ValidateInput(X);

        // Per-feature median and MAD
        var data = AnomalyTensorOps.ToTensor(X);
        var medians = AnomalyTensorOps.ColumnMedians(data);
        _medians = medians.ToVector();
        _mads = AnomalyTensorOps.ColumnMads(data, medians).ToVector();
        _releaseFactor = 0.0;
        _assumesCutoff = false;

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

        var medians = _medians;
        var mads = _mads;

        if (medians == null || mads == null)
        {
            throw new InvalidOperationException("Model not properly fitted.");
        }

        if (_releaseFactor > 0.0)
        {
            return AnomalyTensorOps.MaxScaledDeviation(X, medians, mads, true, NumOps.FromDouble(_releaseFactor), skipsConstant: true);
        }

        // Largest |x - median| / (scaleFactor * MAD) across features
        var scaled = Engine.TensorMultiplyScalar(mads.AsTensor(), NumOps.FromDouble(_scaleFactor)).ToVector();
        return AnomalyTensorOps.MaxStandardizedDeviation(X, medians, scaled);
    }
}
