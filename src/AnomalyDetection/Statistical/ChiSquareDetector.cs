using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.AnomalyDetection.Statistical;

/// <summary>
/// Detects anomalies using the Chi-Square test for multivariate data.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> The Chi-Square (Mahalanobis distance) detector identifies outliers
/// by measuring how far a point is from the center of the data, accounting for correlations
/// between features. Points far from the center in Mahalanobis distance are anomalies.
/// </para>
/// <para>
/// The algorithm computes:
/// D^2 = (x - mean)' * Cov^(-1) * (x - mean)
/// This squared Mahalanobis distance follows a Chi-Square distribution with p degrees of freedom
/// (where p = number of features) under the assumption of multivariate normality.
/// </para>
/// <para>
/// <b>When to use:</b>
/// - Multivariate data (multiple correlated features)
/// - Data is approximately multivariate normal
/// - You want to account for correlations between features
/// </para>
/// <para>
/// <b>Industry Standard Defaults:</b>
/// - Alpha (significance level): 0.05 (5%)
/// </para>
/// </remarks>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.Statistical)]
[ModelTask(ModelTask.AnomalyDetection)]
[ModelComplexity(ModelComplexity.Low)]
[ModelInput(typeof(Matrix<>), typeof(Vector<>))]
[ResearchPaper("Contributions to the Mathematical Theory of Evolution", "https://doi.org/10.1098/rsta.1900.0009")]
public partial class ChiSquareDetector<T> : AnomalyDetectorBase<T>
{
    // Version 1: a file of version 0 can come from a release that labelled rows by the cut-off of the test, not by the
    // threshold it saved.
    private protected override int ScoringVersion => 1;

    /// <inheritdoc/>
    private protected override bool CanLoad(int savedVersion) => true;

    /// <inheritdoc/>
    /// <remarks>The file contains the critical value.</remarks>
    private protected override void AdoptOldFile(int savedVersion)
    {
        if (LoadedFromRelease) _threshold = _chiSquareCritical;
    }

    private protected override bool HasOwnThreshold => true;

    // The chi-square critical value at the configured significance level.
    private protected override double OwnThreshold => NumOps.ToDouble(_chiSquareCritical);

    private readonly double _alpha;
    [Buffer]
    private Vector<T>? _mean;
    [Buffer]
    private Matrix<T>? _covarianceInverse;

    private T _chiSquareCritical;

    private int _nFeatures;

    /// <summary>
    /// Gets the significance level (alpha) for the test.
    /// </summary>
    public double Alpha => _alpha;

    /// <summary>
    /// Gets the Chi-Square critical value based on the fitted degrees of freedom (number of features) and alpha.
    /// Predict flags the rows above it unless a contamination was given.
    /// </summary>
    public T ChiSquareCritical => _chiSquareCritical;

    /// <summary>
    /// Creates a new Chi-Square anomaly detector.
    /// </summary>
    /// <param name="alpha">
    /// The significance level for the test. Default is 0.05 (5%).
    /// </param>
    /// <param name="contamination">
    /// The share of training rows to flag. Null (the default) flags by the critical value at <paramref name="alpha"/> instead.
    /// </param>
    /// <param name="randomSeed">
    /// Random seed for reproducibility. Default is 42.
    /// </param>
    public ChiSquareDetector(double alpha = 0.05, double? contamination = null, int randomSeed = 42)
        : base(contamination, randomSeed)
    {
        _chiSquareCritical = NumOps.Zero;
        RequireSignificance(alpha, nameof(alpha));

        _alpha = alpha;
    }

    /// <inheritdoc/>
    public override void Fit(Matrix<T> X)
    {
        ValidateInput(X);

        if (X.Rows <= X.Columns)
        {
            throw new ArgumentException(
                $"Number of samples ({X.Rows}) must be greater than number of features ({X.Columns}) for covariance estimation.",
                nameof(X));
        }

        int n = X.Rows;
        _nFeatures = X.Columns;
        int p = _nFeatures;

        // Calculate mean
        var engine = Engine;
        var data = AnomalyTensorOps.ToTensor(X);
        var mean = engine.ReduceMean(data, new[] { 0 }, false);
        _mean = mean.ToVector();

        // Calculate (sample) covariance matrix
        var covariance = AnomalyTensorOps.Covariance(AnomalyTensorOps.SubtractRow(data, mean), NumOps.FromDouble(n - 1));

        // Exact inverse of the covariance (no ridge; throws when it is singular)
        _covarianceInverse = AnomalyTensorOps.InvertCovariance(covariance, nameof(ChiSquareDetector<T>)).ToMatrix();

        // Exact chi-square quantile (a gamma distribution with shape p / 2 and scale 2)
        _chiSquareCritical = NumOps.FromDouble(AnomalyTensorOps.ChiSquareQuantile(p, 1 - _alpha));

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

        if (X.Columns != _nFeatures)
        {
            throw new ArgumentException(
                $"Input has {X.Columns} features, but model was fitted with {_nFeatures} features.",
                nameof(X));
        }

        // Capture nullable fields into local variables
        var mean = _mean;
        var covarianceInverse = _covarianceInverse;

        if (mean == null || covarianceInverse == null)
        {
            throw new InvalidOperationException("Model not properly fitted.");
        }

        // Mahalanobis distance squared: D^2 = (x - mean)' * Cov^(-1) * (x - mean)
        var centered = AnomalyTensorOps.SubtractRow(AnomalyTensorOps.ToTensor(X), mean.AsTensor());
        return AnomalyTensorOps.MahalanobisSquared(centered, AnomalyTensorOps.ToTensor(covarianceInverse)).ToVector();
    }
}
