using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.AnomalyDetection.Ensemble;

/// <summary>
/// Detects anomalies using Feature Bagging ensemble method.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> Feature Bagging creates multiple anomaly detectors, each trained on
/// a random subset of features. The final score is the combination of all detector scores.
/// This helps handle high-dimensional data where different feature subsets may reveal different anomalies.
/// </para>
/// <para>
/// The algorithm works by:
/// 1. Create n_estimators base detectors
/// 2. Each detector uses a random subset of features
/// 3. Train each detector on its feature subset
/// 4. Combine scores using averaging or maximum
/// </para>
/// <para>
/// <b>When to use:</b>
/// - High-dimensional data
/// - When different feature combinations may reveal different anomalies
/// - When you want more robust detection than single-detector methods
/// </para>
/// <para>
/// <b>Industry Standard Defaults:</b>
/// - N estimators: 10
/// - Max features: 1.0. Each detector gets a random number of features between half of them and this share, as in the paper
///   (which stops one short of all) and in PyOD
/// - Base detector: Local Outlier Factor with 20 neighbours, as in PyOD
/// - Contamination: 0.1 (10%)
/// </para>
/// <para>
/// Reference: Lazarevic, A., Kumar, V. (2005). "Feature Bagging for Outlier Detection." KDD.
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
[ResearchPaper("Feature Bagging for Outlier Detection", "https://doi.org/10.1145/1081870.1081891", Year = 2005, Authors = "Aleksandar Lazarevic, Vipin Kumar")]
public partial class FeatureBaggingDetector<T> : AnomalyDetectorBase<T>
{
    /// <inheritdoc/>
    /// <remarks>Version 1: the base detectors have fewer values in the parameter vector. The scores are the same.</remarks>
    private protected override int ScoringVersion => 1;

    private protected override bool ReadsOldFilesByName => true;

    /// <inheritdoc/>
    private protected override bool CanLoad(int savedVersion) => true;

    /// <inheritdoc/>
    private protected override void AdoptOldFile(int savedVersion) => AllowForRounding();

    private protected override Action<AiDotNet.Models.ModelStateRegistry<T>>? EarlierState => state =>
    {
        state.ResetWhenAbsent("FeatureBaggingDetector._inputFeatureCount", () => _inputFeatureCount = 0);
    };

    private readonly int _nEstimators;
    private readonly double _maxFeatures;
    private readonly CombinationMethod _combination;
    private List<IAnomalyDetector<T>>? _baseDetectors;
    private List<int[]>? _featureSubsets;
    private int _inputFeatureCount;

    /// <summary>
    /// Gets the number of estimators.
    /// </summary>
    public int NEstimators => _nEstimators;

    /// <summary>
    /// Gets the maximum features fraction.
    /// </summary>
    public double MaxFeatures => _maxFeatures;

    /// <summary>
    /// Method for combining detector scores.
    /// </summary>
    public enum CombinationMethod
    {
        /// <summary>Average of all detector scores.</summary>
        Average,
        /// <summary>Maximum of all detector scores.</summary>
        Maximum
    }

    /// <summary>
    /// Creates a new Feature Bagging anomaly detector.
    /// </summary>
    /// <param name="nEstimators">Number of base detectors. Default is 10.</param>
    /// <param name="maxFeatures">
    /// Largest share of the features a detector gets. Each draws its own number of features between half of them and this
    /// share, and never all of them; a share of 0.5 or less is the size of every subset. Default is 1.0: between d/2 and d-1 of d
    /// features, as in Lazarevic and Kumar (2005).
    /// </param>
    /// <param name="combination">Method for combining scores. Default is Average.</param>
    /// <param name="contamination">Expected proportion of anomalies. Default is 0.1 (10%).</param>
    /// <param name="randomSeed">Random seed for reproducibility. Default is 42.</param>
    public FeatureBaggingDetector(int nEstimators = 10, double maxFeatures = 1.0,
        CombinationMethod combination = CombinationMethod.Average,
        double contamination = 0.1, int randomSeed = 42)
        : base(contamination, randomSeed)
    {
        if (nEstimators < 1)
        {
            throw new ArgumentOutOfRangeException(nameof(nEstimators),
                "NEstimators must be at least 1. Recommended is 10.");
        }

        if (maxFeatures <= 0 || maxFeatures > 1)
        {
            throw new ArgumentOutOfRangeException(nameof(maxFeatures),
                "MaxFeatures must be between 0 (exclusive) and 1 (inclusive). Recommended is 1.0.");
        }

        _nEstimators = nEstimators;
        _maxFeatures = maxFeatures;
        _combination = combination;
    }

    /// <inheritdoc/>
    public override void Fit(Matrix<T> X)
    {
        ValidateInput(X);

        int nFeatures = X.Columns;
        _inputFeatureCount = nFeatures;
        int largest = Math.Max(1, Math.Min(nFeatures - 1, (int)(nFeatures * _maxFeatures)));
        int smallest = Math.Min(largest, Math.Max(1, nFeatures / 2));

        // Create base detectors and feature subsets
        _baseDetectors = new List<IAnomalyDetector<T>>();
        _featureSubsets = new List<int[]>();

        for (int e = 0; e < _nEstimators; e++)
        {
            // Generate random feature subset
            var featureSubset = GenerateFeatureSubset(nFeatures, smallest, largest, e);
            _featureSubsets.Add(featureSubset);

            // Create subset data
            var subsetData = ExtractFeatureSubset(X, featureSubset);

            // Create and train base detector (using LOF as default)
            var detector = new DistanceBased.LocalOutlierFactor<T>(
                numNeighbors: Math.Min(20, X.Rows - 1),
                contamination: _contamination,
                randomSeed: _randomSeed + e);

            detector.Fit(subsetData);
            _baseDetectors.Add(detector);
        }

        // Calculate scores for training data to set threshold
        var trainingScores = Combine(_baseDetectors.Select(DetectorScores.OfTraining));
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

        var featureSubsets = _featureSubsets ?? throw new InvalidOperationException("_featureSubsets has not been initialized.");
        var baseDetectors = _baseDetectors ?? throw new InvalidOperationException("_baseDetectors has not been initialized.");

        if (_inputFeatureCount > 0 && X.Columns != _inputFeatureCount)
        {
            throw new ArgumentException(
                $"Input data has {X.Columns} columns, but model was fitted with {_inputFeatureCount} features.",
                nameof(X));
        }

        // Validate feature indices are within bounds of input data
        foreach (var subset in featureSubsets)
        {
            if (subset.Any(idx => idx >= X.Columns))
            {
                throw new ArgumentException(
                    $"Input data has {X.Columns} columns but trained feature subsets reference column indices up to {subset.Max()}.");
            }
        }

        var allScores = new List<Vector<T>>();

        // Get scores from each base detector
        for (int e = 0; e < _nEstimators; e++)
        {
            var subsetData = ExtractFeatureSubset(X, featureSubsets[e]);
            var detectorScores = baseDetectors[e].ScoreAnomalies(subsetData);
            allScores.Add(detectorScores);
        }

        return Combine(allScores);
    }

    private Vector<T> Combine(IEnumerable<Vector<T>> scores)
    {
        T nEst = NumOps.FromDouble(_nEstimators);
        var stacked = Engine.TensorStack(scores.Select(s => s.AsTensor()).ToArray(), 0);

        if (_combination == CombinationMethod.Average)
        {
            return DetectorScores.Finite(Engine.TensorDivideScalar(Engine.ReduceSum(stacked, new[] { 0 }, false), nEst).ToVector());
        }

        // Maximum: a NaN score never wins the comparison, so it counts as MinValue.
        var comparable = Engine.TensorMaskedFill(stacked, Engine.TensorIsNan(stacked), NumOps.MinValue);
        return DetectorScores.Finite(Engine.ReduceMax(comparable, new[] { 0 }, false).ToVector());
    }

    private int[] GenerateFeatureSubset(int totalFeatures, int smallest, int largest, int seed)
    {
        var random = RandomHelper.CreateSeededRandom(_randomSeed + seed);
        int subsetSize = random.Next(smallest, largest + 1);
        var allFeatures = Enumerable.Range(0, totalFeatures).ToList();

        // Shuffle
        for (int i = allFeatures.Count - 1; i > 0; i--)
        {
            int j = random.Next(i + 1);
            int temp = allFeatures[i];
            allFeatures[i] = allFeatures[j];
            allFeatures[j] = temp;
        }

        return allFeatures.Take(subsetSize).OrderBy(x => x).ToArray();
    }

    private Matrix<T> ExtractFeatureSubset(Matrix<T> X, int[] featureIndices)
    {
        return AnomalyTensorOps.SelectColumns(AnomalyTensorOps.ToTensor(X), featureIndices).ToMatrix();
    }
}
