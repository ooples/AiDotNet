using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.AnomalyDetection.Statistical;

/// <summary>
/// Detects anomalies using Dixon's Q Test for small datasets.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> Dixon's Q Test is designed for detecting a single outlier in small datasets
/// (typically n &lt; 25). It compares the gap between the suspect value and its nearest neighbor
/// to the range of the entire dataset.
/// </para>
/// <para>
/// The test statistic is: Q = gap / range
/// where gap = |suspect value - nearest value| and range = max - min.
/// </para>
/// <para>
/// <b>When to use:</b>
/// - Small datasets (n &lt; 25, ideally 3-10 samples)
/// - You suspect exactly one outlier
/// - Data is approximately normally distributed
/// </para>
/// <para>
/// <b>Industry Standard Defaults:</b>
/// - Alpha (significance level): 0.05 (5%)
/// </para>
/// <para>
/// Reference: Dixon, W. J. (1950). "Analysis of Extreme Values."
/// Annals of Mathematical Statistics.
/// </para>
/// </remarks>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.Statistical)]
[ModelTask(ModelTask.AnomalyDetection)]
[ModelComplexity(ModelComplexity.Low)]
[ModelInput(typeof(Matrix<>), typeof(Vector<>))]
[ResearchPaper("Analysis of Extreme Values", "https://doi.org/10.1214/aoms/1177729747", Year = 1950, Authors = "Wilfrid J. Dixon")]
public partial class DixonQTestDetector<T> : AnomalyDetectorBase<T>
{
    // True for a detector from a file of a version that ignored features without spread. It keeps scoring that way.
    private bool _skipsConstantFeatures;

    /// <inheritdoc/>
    private protected override Action<AiDotNet.Models.ModelStateRegistry<T>>? EarlierState => state =>
    {
        RegisterSkippedConstantFeatures(state, "DixonQTestDetector._skipsConstantFeatures", skips => _skipsConstantFeatures = skips);
    };

    // Version 1: a file of version 0 can come from a release that labelled rows by the cut-off of the test, not by the
    // threshold it saved.
    private protected override int ScoringVersion => 1;

    /// <inheritdoc/>
    private protected override bool CanLoad(int savedVersion) => true;

    /// <inheritdoc/>
    /// <remarks>The file does not contain <see cref="Alpha"/>: the setting of this detector applies.</remarks>
    private protected override void AdoptOldFile(int savedVersion)
    {
        if (LoadedFromRelease) _threshold = NumOps.FromDouble(ReleasedCriticalValue(_nSamples, _alpha));
    }

    // The critical value up to 0.237.1. Its table is the one for a two-sided level of 0.10, and it was used for 0.05.
    private static double ReleasedCriticalValue(int n, double alpha)
    {
        double[] table =
        {
            0.941, 0.765, 0.642, 0.560, 0.507, 0.468, 0.437, 0.412, 0.392, 0.376, 0.361, 0.349, 0.338, 0.329, 0.320, 0.313, 0.306,
            0.300, 0.295, 0.290, 0.285, 0.281, 0.277,
        };
        double value = n > 25 ? 0.27 + 1.0 / n : table[n - 3];
        return alpha == 0.05 ? value : Math.Min(1.0, value * (Math.Log(0.05) / Math.Log(alpha)));
    }

    private protected override bool HasOwnThreshold => true;

    // The two-sided critical value of Dixon's Q for the fitted sample size.
    private protected override double OwnThreshold => GetQCritical(_nSamples);

    private readonly double _alpha;
    [Buffer]
    private Vector<T>? _minValues;
    [Buffer]
    private Vector<T>? _maxValues;
    [Buffer]
    private Vector<T>? _ranges;
    [Buffer]
    private Vector<T>? _secondMin;
    [Buffer]
    private Vector<T>? _secondMax;
    private int _nFeatures;
    private int _nSamples;

    /// <summary>
    /// Gets the significance level (alpha) for the test.
    /// </summary>
    public double Alpha => _alpha;

    /// <summary>
    /// Creates a new Dixon's Q Test anomaly detector.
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
    public DixonQTestDetector(double alpha = 0.05, double? contamination = null, int randomSeed = 42)
        : base(contamination, randomSeed)
    {
        if (!(alpha > 0 && alpha < 1))
        {
            throw new ArgumentOutOfRangeException(nameof(alpha),
                "Alpha must be between 0 and 1. Recommended value is 0.05.");
        }

        _alpha = alpha;
    }

    /// <inheritdoc/>
    public override void Fit(Matrix<T> X)
    {
        ValidateInput(X);

        if (X.Rows < 3)
        {
            throw new ArgumentException(
                $"Dixon's Q Test requires at least 3 samples. Got {X.Rows}.",
                nameof(X));
        }

        _nFeatures = X.Columns;
        _nSamples = X.Rows;

        // Smallest, second smallest, second largest and largest value of each feature
        var engine = Engine;
        var (sorted, _) = engine.TensorSort(AnomalyTensorOps.ToTensor(X), 0, false);
        var minValues = engine.TensorSliceAxis(sorted, 0, 0);
        var maxValues = engine.TensorSliceAxis(sorted, 0, X.Rows - 1);
        _minValues = minValues.ToVector();
        _maxValues = maxValues.ToVector();
        _secondMin = engine.TensorSliceAxis(sorted, 0, 1).ToVector();
        _secondMax = engine.TensorSliceAxis(sorted, 0, X.Rows - 2).ToVector();
        _ranges = engine.TensorSubtract(maxValues, minValues).ToVector();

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

        if (X.Columns != _nFeatures)
        {
            throw new ArgumentException(
                $"Input has {X.Columns} features, but model was fitted with {_nFeatures} features.",
                nameof(X));
        }

        var ranges = _ranges ?? throw new InvalidOperationException("_ranges has not been initialized.");
        var secondMin = _secondMin ?? throw new InvalidOperationException("_secondMin has not been initialized.");
        var secondMax = _secondMax ?? throw new InvalidOperationException("_secondMax has not been initialized.");

        // Dixon's Q measures how extreme a point is by comparing the gap between the suspect value and
        // its nearest neighbour to the total range: at or above the high end Q = (x - secondMax) / range,
        // at or below the low end Q = (secondMin - x) / range, 0 in the interior. Zero-range features are
        // skipped and the point's score is the largest Q across features.
        return AnomalyTensorOps.MaxOutsideBand(X, secondMin.AsTensor(), secondMax.AsTensor(), ranges.AsTensor(),
            _skipsConstantFeatures);
    }

    /// <summary>
    /// Gets the two-sided critical value of Dixon's Q = gap / range for a normal sample.
    /// </summary>
    /// <param name="n">The sample size, at least 3.</param>
    /// <returns>The Q that a clean sample exceeds, at either end, with probability <see cref="Alpha"/>.</returns>
    /// <remarks>
    /// Numerically integrates the probability that either end exceeds the cutoff, counting simultaneous
    /// exceedances once. At 5% the cutoffs round to 0.710 for n = 5 and 0.466 for n = 10.
    /// Accuracy can decrease for extreme significance levels as normal probabilities round to zero or one.
    /// </remarks>
    /// <exception cref="ArgumentOutOfRangeException">Thrown when n is below 3.</exception>
    public double GetQCritical(int n)
    {
        if (n < 3)
        {
            throw new ArgumentOutOfRangeException(nameof(n), "Dixon's Q test needs at least 3 samples.");
        }

        return DixonQDistribution.TwoSidedCriticalValue(n, _alpha);
    }
}
