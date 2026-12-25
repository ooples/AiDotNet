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
/// 3. Combine scores using robust averaging
/// </para>
/// <para>
/// <b>When to use:</b>
/// - Large datasets where speed matters
/// - When you want ensemble benefits with good performance
/// - As a general-purpose robust detector
/// </para>
/// <para>
/// <b>Industry Standard Defaults:</b>
/// - Base detectors: LOF, k-NN, Isolation Forest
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
    /// <remarks>Version 1: the base detectors have fewer values in the parameter vector. The scores are the same.</remarks>
    private protected override int ScoringVersion => 1;

    private protected override bool ReadsOldFilesByName => true;

    /// <inheritdoc/>
    private protected override bool CanLoad(int savedVersion) => true;

    /// <inheritdoc/>
    private protected override void AdoptOldFile(int savedVersion) => AllowForRounding();

    private readonly bool _useRandomProjection;
    private readonly int _nProjectedFeatures;
    private List<IAnomalyDetector<T>>? _baseDetectors;
    private List<(T Min, T Max)>? _trainingScoreRanges;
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

        Matrix<T> processedData = X;

        // Apply random projection if enabled and beneficial
        if (_useRandomProjection && X.Columns > _nProjectedFeatures)
        {
            _projectionMatrix = CreateRandomProjectionMatrix(X.Columns);
            processedData = ApplyProjection(X);
        }
        else
        {
            // This optional [Buffer] is absent by configuration, not waiting for a shape. An
            // explicit empty matrix gives the parameter manifest a resolved zero-length slot.
            _projectionMatrix = new Matrix<T>(0, 0);
        }

        // Create diverse base detectors
        _baseDetectors = new List<IAnomalyDetector<T>>();

        int k = Math.Min(10, processedData.Rows - 1);

        _trainingScoreRanges = new List<(T Min, T Max)>();

        // Detector 1: LOF
        var lof = new DistanceBased.LocalOutlierFactor<T>(
            numNeighbors: k,
            contamination: _contamination,
            randomSeed: _randomSeed);
        lof.Fit(processedData);
        _baseDetectors.Add(lof);
        AddTrainingRange(DetectorScores.Finite(lof.ScoreAnomalies(processedData)));

        // Detector 2: k-NN
        var knn = new DistanceBased.KNNDetector<T>(
            k: k,
            contamination: _contamination,
            randomSeed: _randomSeed + 1);
        knn.Fit(processedData);
        _baseDetectors.Add(knn);
        AddTrainingRange(DetectorScores.Finite(knn.ScoreAnomalies(processedData)));

        // Detector 3: Isolation Forest
        var iforest = new TreeBased.IsolationForest<T>(
            numTrees: 50,
            maxSamples: Math.Min(256, processedData.Rows),
            contamination: _contamination,
            randomSeed: _randomSeed + 2);
        iforest.Fit(processedData);
        _baseDetectors.Add(iforest);
        AddTrainingRange(iforest.ScoreAnomalies(processedData));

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

        Matrix<T> processedData = X;
        if (_projectionMatrix is { Rows: > 0 })
        {
            processedData = ApplyProjection(X);
        }

        // Collect scores from all detectors
        var allScores = new List<Vector<T>>();
        var baseDetectors = _baseDetectors ?? throw new InvalidOperationException("Model not properly fitted.");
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

    private void AddTrainingRange(Vector<T> scores)
    {
        var ranges = _trainingScoreRanges ?? throw new InvalidOperationException("Training ranges have not been initialized.");
        ranges.Add(AnomalyTensorOps.MinMaxIgnoringNaN(scores));
    }

    private Vector<T> NormalizeScores(Vector<T> scores, T trainMin, T trainMax)
    {
        // Min-max normalization, clamped to [0, 1] (0.5 everywhere for a constant training range)
        return AnomalyTensorOps.NormalizeToTrainingRange(scores, trainMin, trainMax);
    }

    private Matrix<T> CreateRandomProjectionMatrix(int originalDimensions)
    {
        // Gaussian random projection
        var matrix = new Matrix<T>(originalDimensions, _nProjectedFeatures);
        double scale = 1.0 / Math.Sqrt(_nProjectedFeatures);

        SeededNoiseTensors.WriteStandardNormal(matrix.AsWritableSpan(), _random, scale);

        return matrix;
    }

    private Matrix<T> ApplyProjection(Matrix<T> X)
    {
        var projection = _projectionMatrix ?? throw new InvalidOperationException("_projectionMatrix has not been initialized.");
        return Engine.TensorMatMul(AnomalyTensorOps.ToTensor(X), AnomalyTensorOps.ToTensor(projection)).ToMatrix();
    }
}
