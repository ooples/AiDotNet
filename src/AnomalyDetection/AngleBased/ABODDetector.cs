using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.AnomalyDetection.AngleBased;

/// <summary>
/// Detects anomalies using Angle-Based Outlier Detection (ABOD).
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> ABOD detects outliers by analyzing the angles formed between
/// a point and all pairs of other points. Outliers tend to have angles that point in
/// similar directions (low variance), while inliers have diverse angle patterns.
/// </para>
/// <para>
/// The algorithm works by:
/// 1. For each point p and each pair of other points (a, b), compute
///    &lt;a - p, b - p&gt; / (|a - p|^2 |b - p|^2), the cosine of the angle scaled down by the distances
/// 2. The angle-based outlier factor (ABOF) is the variance of these values: unweighted, as PyOD computes it, or
///    with DistanceWeighted the paper's, in which distant pairs count less
/// 3. Low variance indicates the point is an outlier; the anomaly score is -ABOF, as in PyOD
/// </para>
/// <para>
/// <b>When to use:</b>
/// - High-dimensional data (works better than distance-based methods)
/// - When the "curse of dimensionality" affects other methods
/// - Data has complex structure
/// </para>
/// <para>
/// <b>Industry Standard Defaults:</b>
/// - Contamination: 0.1 (10%)
/// - For large datasets, use FastABOD variant
/// </para>
/// <para>
/// Reference: Kriegel, H., et al. (2008). "Angle-Based Outlier Detection in High-dimensional Data." KDD.
/// </para>
/// <para>
/// <b>Saved files contain the training rows:</b> new rows are compared with them, so the detector cannot score without
/// them. Do not share a saved detector when its training data is private.
/// </para>
/// </remarks>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.Statistical)]
[ModelTask(ModelTask.AnomalyDetection)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Matrix<>), typeof(Vector<>))]
[ResearchPaper("Angle-Based Outlier Detection in High-dimensional Data", "https://doi.org/10.1145/1401890.1401946", Year = 2008, Authors = "Hans-Peter Kriegel, Matthias Schubert, Arthur Zimek")]
public partial class ABODDetector<T> : AnomalyDetectorBase<T>
{
    // Version 1: a row on a pile of duplicates scores lowest instead of highest.
    private protected override int ScoringVersion => 1;

    /// <inheritdoc/>
    private protected override string? RetrainReason(int savedVersion) =>
        "Older versions left the squared distances out of the formula, or gave a row on a pile of duplicates the highest score.";

    // Not readonly: a saved detector keeps its settings
    private bool _distanceWeighted;
    [Buffer]
    private Matrix<T>? _trainingData;

    /// <summary>
    /// Gets whether pairs of distant points count less, as in the paper.
    /// </summary>
    public bool DistanceWeighted => _distanceWeighted;

    /// <summary>
    /// Creates a new ABOD anomaly detector.
    /// </summary>
    /// <param name="contamination">Expected proportion of anomalies. Default is 0.1 (10%).</param>
    /// <param name="randomSeed">Random seed for reproducibility. Default is 42.</param>
    /// <param name="distanceWeighted">
    /// Whether each pair of points weighs 1 over the product of their distances, as in the paper. Default is false:
    /// all pairs weigh the same, as in PyOD.
    /// </param>
    public ABODDetector(double contamination = 0.1, int randomSeed = 42, bool distanceWeighted = false)
        : base(contamination, randomSeed)
    {
        _distanceWeighted = distanceWeighted;
    }

    /// <inheritdoc/>
    public override void Fit(Matrix<T> X)
    {
        ValidateInput(X);

        if (X.Rows < 3)
        {
            throw new ArgumentException(
                "ABOD requires at least 3 samples.",
                nameof(X));
        }

        var rows = RowDistances.Create(X);
        var scores = Score(rows, rows.Fitted);

        // A copy: changing the caller's matrix afterwards must not change the fitted model
        _trainingData = X.Clone();
        SetThresholdFromContamination(scores);
        _isFitted = true;
    }

    /// <inheritdoc/>
    /// <remarks>
    /// Training points equal to the scored row form no angle and are left out, so a training row gets the score it had in
    /// training.
    /// </remarks>
    public override Vector<T> ScoreAnomalies(Matrix<T> X)
    {
        EnsureFitted();
        ValidateInput(X);
        var rows = RowDistances.Create(_trainingData ?? throw new InvalidOperationException("Model not properly fitted."));
        return Score(rows, rows.Prepare(X));
    }

    // A low angle variance marks an outlier; the score is minus the variance, as in PyOD, so higher is more anomalous.
    private Vector<T> Score(RowDistances rows, RowDistances.Query query)
    {
        int d = rows.Columns;
        var training = rows.Fitted.Values;
        var scores = new double[query.Count];
        var token = AiDotNet.Helpers.BuildCancellation.Token;
        try
        {
            CpuParallelSettings.ParallelForOrSerial(0, scores.Length, (long)scores.Length * rows.Count * d * d, i =>
            {
                token.ThrowIfCancellationRequested();
                scores[i] = -AngleVariance.Compute(training, null, 0, rows.Count, d, query.Values, i * d, _distanceWeighted);
            });
        }
        catch (AggregateException error) when (AiDotNet.Helpers.BuildCancellation.Caused(error, token))
        {
            // The parallel loop wraps it, and callers that let a cancellation through look for the bare exception
            throw new OperationCanceledException("The scoring was cancelled.", error, token);
        }

        return RowDistances.ToVector<T>(scores);
    }
}
