using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.AnomalyDetection.Ensemble;

/// <summary>
/// Combines multiple anomaly detectors using score averaging.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> This ensemble method combines the predictions of multiple anomaly
/// detectors by averaging their standardized scores. This is one of the simplest and most
/// effective ensemble techniques.
/// </para>
/// <para>
/// The algorithm works by:
/// 1. Train each base detector on the data
/// 2. Standardize the scores of each detector by their mean and standard deviation in training
/// 3. Average the standardized scores
/// 4. Points with high average score are anomalies
/// </para>
/// <para>
/// <b>When to use:</b>
/// - When you want robust predictions from multiple detectors
/// - To reduce variance in anomaly scores
/// - As a simple baseline ensemble
/// </para>
/// <para>
/// <b>Industry Standard Defaults:</b>
/// - Default detectors: LOF, IsolationForest, KNN
/// - Contamination: 0.1 (10%)
/// </para>
/// <para>
/// <b>Saved files contain training rows</b> whenever a base detector keeps them, as the neighbour-based ones do. Do not share
/// a saved detector when its training data is private.
/// </para>
/// </remarks>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.Ensemble)]
[ModelTask(ModelTask.AnomalyDetection)]
[ModelComplexity(ModelComplexity.Low)]
[ModelInput(typeof(Matrix<>), typeof(Vector<>))]
[ResearchPaper("Outlier Ensembles: An Introduction", "https://doi.org/10.1007/978-3-319-54765-7")]
public partial class AveragingDetector<T> : AnomalyDetectorBase<T>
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
        state.ResetWhenAbsent("AveragingDetector._scoreLimits", () => _scoreLimits = null);
        state.ResetWhenAbsent("AveragingDetector._scoreMeans", () => _scoreMeans = null);
        state.ResetWhenAbsent("AveragingDetector._scoreDeviations", () => _scoreDeviations = null);
    };

    private List<IAnomalyDetector<T>>? _baseDetectors;
    private List<(T Min, T Max)>? _trainingScoreRanges;
    private Vector<T>? _scoreLimits;
    private Vector<T>? _scoreMeans;
    private Vector<T>? _scoreDeviations;

    /// <summary>
    /// Creates a new Averaging ensemble anomaly detector with default base detectors.
    /// </summary>
    /// <param name="contamination">Expected proportion of anomalies. Default is 0.1 (10%).</param>
    /// <param name="randomSeed">Random seed for reproducibility. Default is 42.</param>
    public AveragingDetector(double contamination = 0.1, int randomSeed = 42)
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
                $"AveragingDetector requires at least 2 samples, but got {n}.",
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

        foreach (var detector in _baseDetectors) detector.Fit(X);

        // The scores the detectors gave their own training rows, on one scale (PyOD's standardizer). A share of the range, as in
        // earlier versions, let the largest training score of a detector decide how much its other scores count.
        var training = DetectorScores.FitStandardization(DetectorScores.Stack(_baseDetectors.Select(DetectorScores.OfTraining)),
            out _scoreLimits, out _scoreMeans, out _scoreDeviations);
        _trainingScoreRanges = null;

        SetThresholdFromContamination(DetectorScores.Mean(training).ToVector());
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

        var baseDetectors = _baseDetectors;
        if (baseDetectors == null)
        {
            throw new InvalidOperationException("Model not properly fitted.");
        }

        if (_scoreLimits is { } limits && _scoreMeans is { } means && _scoreDeviations is { } deviations)
        {
            var standardized = DetectorScores.Standardize(DetectorScores.Stack(baseDetectors.Select(detector => detector.ScoreAnomalies(X))),
                limits, means, deviations, out var beyond);
            return DetectorScores.Raise(DetectorScores.Mean(standardized), beyond).ToVector();
        }

        var trainingRanges = _trainingScoreRanges ?? throw new InvalidOperationException("Model not properly fitted.");

        // Collect and normalize scores from all detectors using training min/max
        var allScores = new List<Vector<T>>();

        for (int d = 0; d < baseDetectors.Count; d++)
        {
            var scores = DetectorScores.Finite(baseDetectors[d].ScoreAnomalies(X));
            var (trainMin, trainMax) = trainingRanges[d];
            var normalizedScores = NormalizeScores(scores, trainMin, trainMax);
            allScores.Add(normalizedScores);
        }

        // Average the normalized scores
        return AnomalyTensorOps.ElementwiseMean(allScores);
    }

    private Vector<T> NormalizeScores(Vector<T> scores, T trainMin, T trainMax)
    {
        // Normalize using training min/max, clamp to [0, 1]; constant scores map to the midpoint
        return AnomalyTensorOps.NormalizeToTrainingRange(scores, trainMin, trainMax);
    }
}
