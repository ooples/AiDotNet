using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.AnomalyDetection.Ensemble;

/// <summary>
/// Detects anomalies using SUOD (Scalable Unsupervised Outlier Detection).
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> SUOD is an acceleration framework that combines multiple
/// anomaly detection algorithms efficiently. It uses approximation techniques to
/// speed up detection while maintaining accuracy.
/// </para>
/// <para>
/// The algorithm works by:
/// 1. Train multiple diverse base detectors
/// 2. Use random projection for dimensionality reduction
/// 3. Average the standardized scores
/// </para>
/// <para>
/// <b>When to use:</b>
/// - Large datasets where speed matters
/// - When you want ensemble benefits with good performance
/// - As a general-purpose robust detector
/// </para>
/// <para>
/// <b>Industry Standard Defaults:</b>
/// - Base detectors: those of PyOD's SUOD: LOF with 15 and 20 neighbours, HBOS with 10 and 20 bins, COPOD, and Isolation
///   Forests of 50, 100 and 150 trees
/// - Contamination: 0.1 (10%)
/// </para>
/// <para>
/// Reference: Zhao, Y., et al. (2021). "SUOD: Accelerating Large-Scale Unsupervised
/// Heterogeneous Outlier Detection." MLSys.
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
[ResearchPaper("SUOD: Accelerating Large-Scale Unsupervised Heterogeneous Outlier Detection", "https://doi.org/10.48550/arXiv.2003.05731", Year = 2021, Authors = "Yue Zhao, Xiyang Hu, Cheng Cheng, Cong Wang, Changlin Wan, Wen Wang, Jianing Yang, Haoping Bai, Zheng Li, Cao Xiao, Yunlong Wang, Zhi Qiao, Jiashu Sun, Leman Akoglu")]
public partial class SUODDetector<T> : AnomalyDetectorBase<T>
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
        state.ResetWhenAbsent("SUODDetector._scoreLimits", () => _scoreLimits = null);
        state.ResetWhenAbsent("SUODDetector._scoreMeans", () => _scoreMeans = null);
        state.ResetWhenAbsent("SUODDetector._scoreDeviations", () => _scoreDeviations = null);
    };

    // The first detectors, which measure distances between rows
    private const int ProjectedDetectors = 2;

    private readonly bool _useRandomProjection;
    private readonly int _nProjectedFeatures;
    private List<IAnomalyDetector<T>>? _baseDetectors;
    private List<(T Min, T Max)>? _trainingScoreRanges;
    private Vector<T>? _scoreLimits;
    private Vector<T>? _scoreMeans;
    private Vector<T>? _scoreDeviations;
    [Buffer]
    private Matrix<T>? _projectionMatrix;

    /// <summary>
    /// Gets whether random projection is used.
    /// </summary>
    public bool UseRandomProjection => _useRandomProjection;

    /// <summary>
    /// Creates a new SUOD anomaly detector.
    /// </summary>
    /// <param name="useRandomProjection">
    /// Whether to use random projection for dimensionality reduction. Default is true.
    /// </param>
    /// <param name="nProjectedFeatures">
    /// Number of features after projection. Default is 10.
    /// Only used if useRandomProjection is true.
    /// </param>
    /// <param name="contamination">Expected proportion of anomalies. Default is 0.1 (10%).</param>
    /// <param name="randomSeed">Random seed for reproducibility. Default is 42.</param>
    public SUODDetector(bool useRandomProjection = true, int nProjectedFeatures = 10,
        double contamination = 0.1, int randomSeed = 42)
        : base(contamination, randomSeed)
    {
        if (nProjectedFeatures < 1)
        {
            throw new ArgumentOutOfRangeException(nameof(nProjectedFeatures),
                "NProjectedFeatures must be at least 1. Recommended is 10.");
        }

        _useRandomProjection = useRandomProjection;
        _nProjectedFeatures = nProjectedFeatures;
    }

    /// <inheritdoc/>
    public override void Fit(Matrix<T> X)
    {
        ValidateInput(X);

        // The neighbour-based detectors see the rows through a random projection each, the others lose by one (SUOD's
        // rp_clf_list). An empty matrix gives the parameter manifest a resolved zero-length slot.
        bool projects = _useRandomProjection && X.Columns > _nProjectedFeatures;
        _projectionMatrix = projects ? CreateRandomProjectionMatrix(X.Columns) : new Matrix<T>(0, 0);

        // The detectors PyOD's SUOD combines unless it is given others
        IAnomalyDetector<T> Neighbours(int k, int seed) => new DistanceBased.LocalOutlierFactor<T>(
            Math.Max(1, Math.Min(k, X.Rows - 1)), _contamination, _randomSeed + seed);
        IAnomalyDetector<T> Forest(int trees, int seed) => new TreeBased.IsolationForest<T>(
            trees, Math.Min(256, X.Rows), _contamination, _randomSeed + seed);
        _baseDetectors = new List<IAnomalyDetector<T>>
        {
            Neighbours(15, 0),
            Neighbours(20, 1),
            new Probabilistic.HBOSDetector<T>(10, contamination: _contamination, randomSeed: _randomSeed + 2),
            new Probabilistic.HBOSDetector<T>(20, contamination: _contamination, randomSeed: _randomSeed + 3),
            new Probabilistic.COPODDetector<T>(_contamination, _randomSeed + 4),
            Forest(50, 5),
            Forest(100, 6),
            Forest(150, 7),
        };
        for (int d = 0; d < _baseDetectors.Count; d++) _baseDetectors[d].Fit(RowsFor(d, X));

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

        var baseDetectors = _baseDetectors ?? throw new InvalidOperationException("Model not properly fitted.");
        if (_scoreLimits is { } limits && _scoreMeans is { } means && _scoreDeviations is { } deviations)
        {
            var standardized = DetectorScores.Standardize(DetectorScores.Stack(baseDetectors.Select((detector, d) => detector.ScoreAnomalies(RowsFor(d, X)))),
                limits, means, deviations, out var beyond);
            return DetectorScores.Raise(DetectorScores.Mean(standardized), beyond).ToVector();
        }

        // An older file: one projection for all detectors, and the mean without the highest and lowest score
        var processedData = _projectionMatrix is { Rows: > 0 } projection ? Project(X, projection) : X;

        // Collect scores from all detectors
        var allScores = new List<Vector<T>>();
        var trainingRanges = _trainingScoreRanges ?? throw new InvalidOperationException("Model not properly fitted.");

        for (int d = 0; d < baseDetectors.Count; d++)
        {
            var scores = DetectorScores.Finite(baseDetectors[d].ScoreAnomalies(processedData));
            var (trainMin, trainMax) = trainingRanges[d];
            var normalizedScores = NormalizeScores(scores, trainMin, trainMax);
            allScores.Add(normalizedScores);
        }

        // Combine using robust average (trimmed mean)
        var engine = Engine;
        var (sorted, _) = engine.TensorSort(engine.TensorStack(allScores.Select(s => s.AsTensor()).ToArray(), 0), 0, false);

        // Trimmed mean (exclude highest and lowest if we have enough detectors)
        int detectors = allScores.Count;
        var kept = detectors > 2
            ? engine.TensorSlice(sorted, new[] { 1, 0 }, new[] { detectors - 2, X.Rows })
            : sorted;
        int count = detectors > 2 ? detectors - 2 : detectors;
        return engine.TensorDivideScalar(engine.ReduceSum(kept, new[] { 0 }, false), NumOps.FromDouble(count)).ToVector();
    }

    // The rows as the detector at this place sees them
    private Matrix<T> RowsFor(int detector, Matrix<T> X)
        => detector < ProjectedDetectors && _projectionMatrix is { Rows: > 0 } projection
            ? Project(X, projection.GetSubMatrix(0, detector * _nProjectedFeatures, projection.Rows, _nProjectedFeatures))
            : X;

    private Vector<T> NormalizeScores(Vector<T> scores, T trainMin, T trainMax)
    {
        // Min-max normalization, clamped to [0, 1] (0.5 everywhere for a constant training range)
        return AnomalyTensorOps.NormalizeToTrainingRange(scores, trainMin, trainMax);
    }

    // Gaussian random projections (SUOD's "basic" Johnson-Lindenstrauss transform), side by side
    private Matrix<T> CreateRandomProjectionMatrix(int originalDimensions)
    {
        var matrix = new Matrix<T>(originalDimensions, ProjectedDetectors * _nProjectedFeatures);
        SeededNoiseTensors.WriteStandardNormal(matrix.AsWritableSpan(), _random, 1.0 / Math.Sqrt(_nProjectedFeatures));
        return matrix;
    }

    private Matrix<T> Project(Matrix<T> X, Matrix<T> projection)
        => Engine.TensorMatMul(AnomalyTensorOps.ToTensor(X), AnomalyTensorOps.ToTensor(projection)).ToMatrix();
}
