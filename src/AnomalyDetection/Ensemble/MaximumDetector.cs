using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.AnomalyDetection.Ensemble;

/// <summary>
/// Combines multiple anomaly detectors using maximum score strategy.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> This ensemble method takes the maximum anomaly score across all base
/// detectors. If ANY detector thinks a point is anomalous, it gets a high score. This is
/// useful when you want to catch anomalies that only specific detectors can find.
/// </para>
/// <para>
/// The algorithm works by:
/// 1. Train each base detector on the data
/// 2. Normalize scores from each detector to [0,1]
/// 3. Take the maximum normalized score for each point
/// 4. Points with high max score are anomalies
/// </para>
/// <para>
/// <b>When to use:</b>
/// - When different anomaly types need different detectors
/// - When you want high recall (catch most anomalies)
/// - When false negatives are costly
/// </para>
/// <para>
/// <b>Saved files contain training rows</b> whenever a base detector keeps them, as the neighbour-based ones do. Do not share
/// a saved detector when its training data is private.
/// </para>
/// </remarks>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.Ensemble)]
[ModelTask(ModelTask.AnomalyDetection)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Matrix<>), typeof(Vector<>))]
[ResearchPaper("Outlier Ensembles: An Introduction", "https://doi.org/10.1007/978-3-319-54765-7")]
public partial class MaximumDetector<T> : AnomalyDetectorBase<T>
{
    /// <inheritdoc/>
    /// <remarks>
    /// Version 1: the base detectors have fewer values in the parameter vector. The scores are the same.
    /// Version 2: the scores are standardized instead of divided by their range in training.
    /// </remarks>
    private protected override int ScoringVersion => 2;

    private protected override bool ReadsOldFilesByName => true;

    /// <inheritdoc/>
    private protected override bool CanLoad(int savedVersion) => true;

    /// <inheritdoc/>
    private protected override void AdoptOldFile(int savedVersion)
    {
        if (savedVersion == 0) AllowForRounding();
    }

    // Files up to scoring version 1 hold the range of each detector's training scores instead of its mean and deviation. They
    // keep the scores their threshold was set for: each score as a share of that range.
    private protected override Action<AiDotNet.Models.ModelStateRegistry<T>>? EarlierState => state =>
    {
        state.ResetWhenAbsent("MaximumDetector._scoreLimits", () => _scoreLimits = null);
        state.ResetWhenAbsent("MaximumDetector._scoreMeans", () => _scoreMeans = null);
        state.ResetWhenAbsent("MaximumDetector._scoreDeviations", () => _scoreDeviations = null);
    };

    private List<IAnomalyDetector<T>>? _baseDetectors;
    private List<(T Min, T Max)>? _trainingScoreRanges;
    private Vector<T>? _scoreLimits;
    private Vector<T>? _scoreMeans;
    private Vector<T>? _scoreDeviations;

    /// <summary>
    /// Creates a new Maximum ensemble anomaly detector.
    /// </summary>
    /// <param name="contamination">Expected proportion of anomalies. Default is 0.1 (10%).</param>
    /// <param name="randomSeed">Random seed for reproducibility. Default is 42.</param>
    public MaximumDetector(double contamination = 0.1, int randomSeed = 42)
        : base(contamination, randomSeed)
    {
    }

    /// <inheritdoc/>
    public override void Fit(Matrix<T> X)
    {
        ValidateInput(X);

        int n = X.Rows;

        // Guard against tiny datasets - need at least 2 samples for neighbor-based methods
        if (n < 2)
        {
            throw new ArgumentException(
                $"MaximumDetector requires at least 2 samples, but got {n}.",
                nameof(X));
        }

        int k = Math.Max(1, Math.Min(10, n - 1));

        // Create default base detectors
        _baseDetectors = new List<IAnomalyDetector<T>>
        {
            new DistanceBased.LocalOutlierFactor<T>(
                numNeighbors: k,
                contamination: _contamination,
                randomSeed: _randomSeed),

            new TreeBased.IsolationForest<T>(
                numTrees: 100,
                maxSamples: Math.Min(256, n),
                contamination: _contamination,
                randomSeed: _randomSeed + 1),

            new DistanceBased.KNNDetector<T>(
                k: k,
                contamination: _contamination,
                randomSeed: _randomSeed + 2)
        };

        // Fit all base detectors
        foreach (var detector in _baseDetectors)
        {
            detector.Fit(X);
        }

        // The scores the detectors gave their own training rows, on one scale (PyOD's standardizer). A share of the range, as in
        // earlier versions, let the largest training score of a detector decide how much its other scores count.
        var training = DetectorScores.FitStandardization(DetectorScores.Stack(_baseDetectors.Select(DetectorScores.OfTraining)),
            out _scoreLimits, out _scoreMeans, out _scoreDeviations);
        _trainingScoreRanges = null;

        SetThresholdFromContamination(Engine.ReduceMax(training, new[] { 1 }, false).ToVector());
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

        var baseDetectors = _baseDetectors ?? throw new InvalidOperationException("Model not properly fitted.");
        if (_scoreLimits is { } limits && _scoreMeans is { } means && _scoreDeviations is { } deviations)
        {
            var standardized = DetectorScores.Standardize(DetectorScores.Stack(baseDetectors.Select(detector => detector.ScoreAnomalies(X))),
                limits, means, deviations, out var beyond);
            return DetectorScores.Raise(Engine.ReduceMax(standardized, new[] { 1 }, false), beyond).ToVector();
        }

        var scoreRanges = _trainingScoreRanges;
        if (scoreRanges == null || scoreRanges.Count != baseDetectors.Count)
        {
            throw new InvalidOperationException("Model not properly fitted.");
        }

        // Collect and normalize scores from all detectors
        var allScores = new List<Vector<T>>();

        for (int detectorIndex = 0; detectorIndex < baseDetectors.Count; detectorIndex++)
        {
            var scores = DetectorScores.Finite(baseDetectors[detectorIndex].ScoreAnomalies(X));
            var range = scoreRanges[detectorIndex];
            var normalizedScores = NormalizeScores(scores, range.Min, range.Max);
            allScores.Add(normalizedScores);
        }

        // Take maximum of normalized scores
        return AnomalyTensorOps.ElementwiseMaxIgnoringNaN(allScores, X.Rows);
    }

    private Vector<T> NormalizeScores(Vector<T> scores, T min, T max)
    {
        T range = NumOps.Subtract(max, min);
        T eps = NumOps.FromDouble(1e-10);

        if (!NumOps.GreaterThan(range, eps) || scores.Length == 0)
        {
            return new Vector<T>(scores.Length);
        }

        // Dividing by a range below 1 can overflow
        return DetectorScores.Finite(
            Engine.TensorDivideScalar(Engine.TensorSubtractScalar(scores.AsTensor(), min), range).ToVector());
    }
}
