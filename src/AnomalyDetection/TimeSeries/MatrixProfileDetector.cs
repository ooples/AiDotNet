using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.AnomalyDetection.TimeSeries;

/// <summary>
/// Detects anomalies using Matrix Profile for time series discord detection.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> Matrix Profile computes the distance to the nearest neighbor subsequence
/// for every subsequence in a time series. Subsequences with no similar matches (discords)
/// are anomalies. It's one of the most powerful time series anomaly detection methods.
/// </para>
/// <para>
/// The algorithm works by:
/// 1. Extract all subsequences of length m
/// 2. For each subsequence, find the nearest neighbor (excluding trivial matches)
/// 3. Store these distances as the Matrix Profile
/// 4. High values in the Matrix Profile indicate discords (anomalies)
/// </para>
/// <para>
/// <b>When to use:</b>
/// - Time series pattern anomaly detection
/// - Finding unusual subsequences
/// - Discord discovery in time series
/// </para>
/// <para>
/// <b>Industry Standard Defaults:</b>
/// - Subsequence length: 50 (or approximately one period)
/// - Exclusion zone: m/4
/// - Contamination: 0.1 (10%)
/// </para>
/// <para>
/// Reference: Yeh, C.C.M., et al. (2016). "Matrix Profile I: All Pairs Similarity Joins for
/// Time Series: A Unifying View." IEEE ICDM.
/// </para>
/// </remarks>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelDomain(ModelDomain.TimeSeries)]
[ModelCategory(ModelCategory.TimeSeriesModel)]
[ModelCategory(ModelCategory.InstanceBased)]
[ModelTask(ModelTask.AnomalyDetection)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Matrix<>), typeof(Vector<>))]
[ResearchPaper("Matrix Profile I: All Pairs Similarity Joins for Time Series: A Unifying View", "https://doi.org/10.1109/ICDM.2016.0179", Year = 2016, Authors = "Chin-Chia Michael Yeh, Yan Zhu, Liudmila Ulanova, Nurjahan Begum, Yifei Ding, Hoang Anh Dau, Diego Furtado Silva, Abdullah Mueen, Eamonn Keogh")]
public partial class MatrixProfileDetector<T> : AnomalyDetectorBase<T>
{
    /// <summary>Weight for the value-deviation component in the combined anomaly score.</summary>
    private const double ValueDeviationWeight = 0.1;

    private readonly int _subsequenceLength;
    private readonly int _exclusionZone;
    [Buffer]
    private Vector<T>? _matrixProfile;
    [Buffer]
    private Vector<T>? _trainingValues;

    // Upper bound on the elements of one block of the subsequence distance matrix.
    private const int ProfileBlockElements = 1 << 22;

    /// <summary>
    /// Gets the subsequence length.
    /// </summary>
    public int SubsequenceLength => _subsequenceLength;

    /// <summary>
    /// Gets the exclusion zone size.
    /// </summary>
    public int ExclusionZone => _exclusionZone;

    /// <summary>
    /// Creates a new Matrix Profile anomaly detector.
    /// </summary>
    /// <param name="subsequenceLength">Length of subsequences. Default is 50.</param>
    /// <param name="exclusionZone">
    /// Size of exclusion zone for trivial match prevention. -1 means auto (m/4). Default is -1.
    /// </param>
    /// <param name="contamination">Expected proportion of anomalies. Default is 0.1 (10%).</param>
    /// <param name="randomSeed">Random seed for reproducibility. Default is 42.</param>
    public MatrixProfileDetector(int subsequenceLength = 50, int exclusionZone = -1,
        double contamination = 0.1, int randomSeed = 42)
        : base(contamination, randomSeed)
    {
        if (subsequenceLength < 4)
        {
            throw new ArgumentOutOfRangeException(nameof(subsequenceLength),
                "SubsequenceLength must be at least 4. Recommended is 50 or one period length.");
        }

        if (exclusionZone < -1)
        {
            throw new ArgumentOutOfRangeException(nameof(exclusionZone),
                "ExclusionZone must be -1 (auto), 0 (no exclusion), or a positive value.");
        }

        _subsequenceLength = subsequenceLength;
        // -1 = auto (m/4), 0 = no exclusion zone, positive = explicit value
        _exclusionZone = exclusionZone == -1 ? subsequenceLength / 4 : exclusionZone;
    }

    /// <inheritdoc/>
    private protected override void CheckSettingsOfOldFile()
    {
        if (_trainingValues is not { } values) return;
        if (_matrixProfile?.Length != values.Length - _subsequenceLength + 1) throw OtherSettings("subsequenceLength");
        RequireSame(_matrixProfile, ComputeMatrixProfile(values.AsTensor()).ToVector(), "exclusion zone");
    }

    /// <inheritdoc/>
    public override void Fit(Matrix<T> X)
    {
        ValidateInput(X);

        if (X.Columns != 1)
        {
            throw new ArgumentException(
                "Matrix Profile expects univariate time series (1 column).",
                nameof(X));
        }

        int n = X.Rows;

        if (n < _subsequenceLength + 1)
        {
            throw new ArgumentException(
                $"Time series length ({n}) must be greater than subsequence length ({_subsequenceLength}).",
                nameof(X));
        }

        // Extract values
        var engine = Engine;
        var series = engine.Reshape(AnomalyTensorOps.ToTensor(X), new[] { n });
        _trainingValues = series.ToVector();

        // Compute Matrix Profile (all-pairs z-normalized subsequence distances)
        _matrixProfile = ComputeMatrixProfile(series).ToVector();

        // Calculate scores for training data to set threshold
        var trainingScores = ScoreAnomaliesInternal(X);
        SetThresholdFromContamination(trainingScores);

        _isFitted = true;
    }

    // The z-normalized subsequences of length m ([n - m + 1, m]); population std floored at 1e-10.
    private Tensor<T> NormalizedSubsequences(Tensor<T> series)
    {
        var engine = Engine;
        var windows = engine.TensorUnfold(series, 0, _subsequenceLength, 1);
        var (std, mean) = engine.TensorStdMean(windows, new[] { 1 }, 0, false);
        var flooredStd = engine.TensorMax(std, NumOps.FromDouble(1e-10));
        return AnomalyTensorOps.DivideColumn(engine.TensorSubtract(windows,
            AnomalyTensorOps.BroadcastColumn(mean, _subsequenceLength)), flooredStd);
    }

    private Tensor<T> ComputeMatrixProfile(Tensor<T> series)
    {
        var engine = Engine;
        var normalized = NormalizedSubsequences(series);
        int profileLength = normalized.Shape[0];

        // Nearest-neighbour distance of every subsequence, skipping the exclusion zone |i - j| <= zone
        // (MaxValue when every other subsequence is excluded). Rows are processed in bounded blocks and only
        // their row minima are kept, so the full [P, P] distance matrix is never materialised; the band of
        // block rows first..first+count-1 is j - r in [first - zone, first + zone] for local row r.
        int zone = Math.Min(_exclusionZone, profileLength);
        int rowsPerBlock = Math.Max(1, Math.Min(profileLength, ProfileBlockElements / Math.Max(1, profileLength)));
        var minima = new List<Tensor<T>>();
        for (int first = 0; first < profileLength; first += rowsPerBlock)
        {
            int count = Math.Min(rowsPerBlock, profileLength - first);
            var block = engine.TensorSlice(normalized, new[] { first, 0 }, new[] { count, _subsequenceLength });
            var distances = AnomalyTensorOps.PairwiseDistances(block, normalized);
            var ones = Tensor<T>.CreateOnes(new[] { count, profileLength });
            var band = engine.TensorSubtract(engine.TensorTril(ones, first + zone), engine.TensorTril(ones, first - zone - 1));
            var excluded = engine.TensorEqScalar(band, NumOps.One);
            minima.Add(engine.TensorAmin(engine.TensorMaskedFill(distances, excluded, NumOps.MaxValue), new[] { 1 }, false));
        }

        return minima.Count == 1 ? minima[0] : engine.TensorConcatenate(minima.ToArray(), 0);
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

        if (X.Columns != 1)
        {
            throw new ArgumentException(
                "Matrix Profile expects univariate time series (1 column).",
                nameof(X));
        }

        int n = X.Rows;
        var engine = Engine;
        var values = engine.Reshape(AnomalyTensorOps.ToTensor(X), new[] { n });

        var trainingValues = _trainingValues;
        if (trainingValues == null)
        {
            throw new InvalidOperationException("Model not properly fitted.");
        }

        // One scoring rule for every input (issue #2969): the matrix profile of the SCORED series, a self-join
        // with the exclusion zone, so a series scores the same at time t however it was obtained. An AB-join
        // against the training subsequences without trivial-match exclusion scored every point of a series that
        // overlaps the training data at 0. Only a series too short for a self-join (some subsequence with no other
        // subsequence outside its exclusion zone) is joined against the training subsequences instead.
        int m = _subsequenceLength;
        int profileLength = n - m + 1;
        Tensor<T> profile;
        bool isSameData = n == trainingValues.Length && _matrixProfile is not null
            && NumOps.Equals(engine.TensorSum(engine.TensorAbs(engine.TensorSubtract(values, trainingValues.AsTensor()))), NumOps.Zero);
        // A self-join is usable only when EVERY subsequence has a neighbour outside its exclusion zone. Row i's
        // farthest neighbour is max(i, P - 1 - i) away, smallest for the middle row: ceil((P - 1) / 2). Otherwise
        // some profile rows keep the "no neighbour" sentinel, which the max over windows would spread to their
        // points as a score of 1.
        bool selfJoinCovers = profileLength >= 2 && profileLength / 2 > _exclusionZone;
        if (isSameData && selfJoinCovers && _matrixProfile is not null)
        {
            // The self-join of the training series, computed once in Fit.
            profile = _matrixProfile.AsTensor();
        }
        else if (selfJoinCovers)
        {
            profile = ComputeMatrixProfile(values);
        }
        else if (profileLength >= 1)
        {
            profile = TrainingJoinProfile(values, trainingValues);
        }
        else
        {
            // No subsequence fits: only the value deviation is left.
            profile = Tensor<T>.CreateZeros(new[] { 0 });
        }

        // For each time point, the MAXIMUM profile value across all subsequences that contain that point (at
        // least 0), plus a point-level value deviation that singles out the anomalous point inside a
        // high-discord subsequence.
        T scale = NumOps.FromDouble(2 * Math.Sqrt(m));
        Tensor<T> maxProfileValue;
        if (profile.Length == 0)
        {
            maxProfileValue = Tensor<T>.CreateZeros(new[] { n });
        }
        else
        {
            var padding = Tensor<T>.CreateZeros(new[] { Math.Max(m - 1, 1) });
            var padded = m > 1 ? engine.TensorConcatenate(new[] { padding, profile, padding }, 0) : profile;
            maxProfileValue = engine.TensorMax(
                engine.ReduceMax(engine.TensorUnfold(padded, 0, m, 1), new[] { 1 }, false), NumOps.Zero);
        }

        var profileScore = engine.TensorDivideScalar(maxProfileValue, scale);

        // Value deviation against the fitted series (global population std, 1 when below 1e-10), so a point's
        // deviation does not depend on which other points were scored with it.
        var (globalStd, globalMean) = engine.TensorStdMean(trainingValues.AsTensor(), new[] { 0 }, 0, true);
        var floorMask = engine.TensorLessThan(globalStd, NumOps.FromDouble(1e-10));
        var safeStd = engine.TensorWhere(floorMask, Tensor<T>.CreateOnes(new[] { 1 }), globalStd);
        var valueDeviation = engine.TensorDivide(
            engine.TensorAbs(engine.TensorSubtract(values, engine.TensorBroadcastTo(globalMean, new[] { n }))),
            engine.TensorBroadcastTo(safeStd, new[] { n }));

        // Combined score (weighted sum), at most 1
        var score = engine.TensorAdd(profileScore,
            engine.TensorMultiplyScalar(valueDeviation, NumOps.FromDouble(ValueDeviationWeight)));
        return engine.TensorMin(score, NumOps.One).ToVector();
    }

    /// <summary>
    /// Nearest-neighbour distance of every subsequence of a series too short for a self-join to the training
    /// subsequences.
    /// </summary>
    private Tensor<T> TrainingJoinProfile(Tensor<T> values, Vector<T> trainingValues)
    {
        var engine = Engine;
        var trainNormalized = NormalizedSubsequences(trainingValues.AsTensor());
        var testNormalized = NormalizedSubsequences(values);
        return AnomalyTensorOps.MapRowBlocks(testNormalized, trainNormalized.Shape[0],
            block => engine.TensorAmin(AnomalyTensorOps.PairwiseDistances(block, trainNormalized), new[] { 1 }, false));
    }
}
