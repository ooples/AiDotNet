using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.AnomalyDetection.DistanceBased;

/// <summary>
/// Detects anomalies using Local Correlation Integral (LOCI).
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> LOCI is a density-based outlier detection method that automatically
/// determines the appropriate neighborhood size. It computes a Multi-Granularity Deviation
/// Factor (MDEF) that indicates how much a point's local density deviates from its
/// neighborhood's density.
/// </para>
/// <para>
/// The algorithm works by:
/// 1. For radii r up to the largest pairwise distance, count every point's neighbours within alpha * r
/// 2. MDEF(p, r) = 1 - n(p, alpha r) / mean of n(q, alpha r) over the sampling neighbourhood N(p, r)
///    (Papadimitriou et al. 2003), and sigma_MDEF the standard deviation of those counts over that mean
/// 3. The score is the largest MDEF / sigma_MDEF over the radii whose sampling neighbourhood holds at least
///    KMax points; the paper flags MDEF &gt; 3 sigma_MDEF. A point denser than its neighbourhood (negative MDEF)
///    scores low.
/// </para>
/// <para>
/// <b>When to use:</b>
/// - When you don't want to manually tune neighborhood size
/// - Data has varying local densities
/// - You want automatic threshold determination
/// </para>
/// <para>
/// <b>Industry Standard Defaults:</b>
/// - Alpha: 0.5 (neighborhood multiplier)
/// - Contamination: 0.1 (10%)
/// </para>
/// <para>
/// Reference: Papadimitriou, S., et al. (2003). "LOCI: Fast Outlier Detection Using
/// the Local Correlation Integral." ICDE.
/// </para>
/// </remarks>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.InstanceBased)]
[ModelTask(ModelTask.AnomalyDetection)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Matrix<>), typeof(Vector<>))]
[ResearchPaper("LOCI: Fast Outlier Detection Using the Local Correlation Integral", "https://doi.org/10.1109/ICDE.2003.1260802", Year = 2003, Authors = "Spiros Papadimitriou, Hiroyuki Kitagawa, Phillip B. Gibbons, Christos Faloutsos")]
public partial class LOCIDetector<T> : AnomalyDetectorBase<T>
{
    /// <summary>Number of radii r = maxDistance * i / NumRadii, i = 1..NumRadii, at which MDEF is evaluated.</summary>
    private const int NumRadii = 60;

    private readonly double _alpha;
    private readonly int _kMax;
    [Buffer]
    private Matrix<T>? _trainingData;

    private T _maxRadius;


    /// <summary>
    /// Gets the alpha parameter (sampling neighborhood ratio).
    /// </summary>
    public double Alpha => _alpha;

    /// <summary>
    /// Gets the smallest sampling neighbourhood size at which MDEF is evaluated (the paper's n_min, 20).
    /// </summary>
    public int KMax => _kMax;

    /// <summary>
    /// Creates a new LOCI anomaly detector.
    /// </summary>
    /// <param name="alpha">
    /// Neighborhood multiplier. The counting neighborhood radius is alpha times the sampling radius r.
    /// Default is 0.5. Must be between 0 and 1.
    /// </param>
    /// <param name="kMax">
    /// Smallest sampling neighbourhood N(p, r) at which MDEF is evaluated (the paper's n_min). Default is 20.
    /// </param>
    /// <param name="contamination">Expected proportion of anomalies. Default is 0.1 (10%).</param>
    /// <param name="randomSeed">Random seed for reproducibility. Default is 42.</param>
    public LOCIDetector(double alpha = 0.5, int kMax = 20, double contamination = 0.1, int randomSeed = 42)
        : base(contamination, randomSeed)
    {
        _maxRadius = NumOps.Zero;
        if (alpha <= 0 || alpha > 1)
        {
            throw new ArgumentOutOfRangeException(nameof(alpha),
                "Alpha must be between 0 (exclusive) and 1 (inclusive). Recommended value is 0.5.");
        }

        if (kMax < 1)
        {
            throw new ArgumentOutOfRangeException(nameof(kMax),
                "KMax must be at least 1. Recommended value is 20.");
        }

        _alpha = alpha;
        _kMax = kMax;
    }

    /// <inheritdoc/>
    private protected override string? SettingsAnOldFileCannotShow => "the alpha and kMax";

    /// <inheritdoc/>
    private protected override void CheckSettingsOfOldFile()
    {
        if (_trainingData is { } rows) RequireThresholdOf(ScoreAnomaliesInternal(rows), "alpha or kMax");
    }

    /// <inheritdoc/>
    public override void Fit(Matrix<T> X)
    {
        ValidateInput(X);

        if (X.Rows < 3)
        {
            throw new ArgumentException(
                "LOCI requires at least 3 samples.",
                nameof(X));
        }

        _trainingData = X;

        // The radius grid reaches the largest pairwise distance of the training data
        _maxRadius = MaxPairwiseDistance(AnomalyTensorOps.ToTensor(X));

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

        var trainingData = _trainingData ?? throw new InvalidOperationException("Model not properly fitted.");
        var engine = Engine;
        int nTraining = trainingData.Rows;
        var training = AnomalyTensorOps.ToTensor(trainingData);

        // Sampling radii r_i = maxDistance * i / NumRadii and counting radii alpha * r_i
        var radii = engine.TensorDivideScalar(
            engine.TensorMultiplyScalar(engine.TensorArange<T>(1, NumRadii + 1, 1), _maxRadius), NumOps.FromDouble(NumRadii));
        var countingRadii = engine.TensorMultiplyScalar(radii, NumOps.FromDouble(_alpha));

        // Counting neighbourhood sizes n(q, alpha r) of every training point (itself included) for every radius,
        // from bounded blocks of training rows (only a [block, nTraining] distance matrix is live)
        var trainingParts = new List<Tensor<T>>[NumRadii];
        for (int ri = 0; ri < NumRadii; ri++)
        {
            trainingParts[ri] = new List<Tensor<T>>();
        }

        int rowsPerBlock = Math.Max(1, Math.Min(nTraining, LociBlockElements / Math.Max(1, nTraining)));
        for (int first = 0; first < nTraining; first += rowsPerBlock)
        {
            int count = Math.Min(rowsPerBlock, nTraining - first);
            var blockDistances = AnomalyTensorOps.PairwiseDistances(
                engine.TensorSlice(training, new[] { first, 0 }, new[] { count, training.Shape[1] }), training);
            for (int ri = 0; ri < NumRadii; ri++)
            {
                trainingParts[ri].Add(engine.ReduceSum(
                    WithinRadius(blockDistances, engine.TensorSlice(countingRadii, new[] { ri }, new[] { 1 })), new[] { 1 }, false));
            }
        }

        var trainingCounts = new Tensor<T>[NumRadii];
        for (int ri = 0; ri < NumRadii; ri++)
        {
            trainingCounts[ri] = trainingParts[ri].Count == 1
                ? trainingParts[ri][0]
                : engine.TensorConcatenate(trainingParts[ri].ToArray(), 0);
        }

        // Query rows are scored in bounded blocks: only a [block, nTraining] distance matrix is live
        var queries = AnomalyTensorOps.ToTensor(X);
        var scores = AnomalyTensorOps.MapRowBlocks(queries, nTraining,
            query => ScoreBlock(query, training, trainingCounts, radii, countingRadii)).ToArray();

        // A query farther from some training point than the training extent widens the data's extent, so its
        // radii run to its own largest distance (the extent of the training points plus it)
        var queryExtent = AnomalyTensorOps.MapRowBlocks(queries, nTraining,
            query => engine.ReduceMax(AnomalyTensorOps.PairwiseDistances(query, training), new[] { 1 }, false));
        var beyond = engine.TensorGreaterThan(queryExtent, _maxRadius);
        int farCount = (int)Math.Round(NumOps.ToDouble(engine.TensorSum(beyond)));
        if (farCount > 0)
        {
            var farRows = engine.TensorSlice(AnomalyTensorOps.StableOrder(beyond, descending: true), new[] { 0 }, new[] { farCount });
            var farScores = ScoreBeyondExtent(engine.TensorGather(queries, farRows, 0),
                engine.TensorGather(queryExtent, farRows, 0), training);
            var positions = farRows.ToArray();
            var values = farScores.ToArray();
            for (int f = 0; f < farCount; f++)
            {
                scores[positions[f]] = values[f];
            }
        }

        return new Vector<T>(scores);
    }

    // Scores of queries beyond the training extent, each on its own radius grid up to its extent. The training
    // counts n(o, alpha r) at those radii come from every training row's sorted distances (binary search).
    private Tensor<T> ScoreBeyondExtent(Tensor<T> queries, Tensor<T> extents, Tensor<T> training)
    {
        var engine = Engine;
        int farCount = queries.Shape[0];
        int nTraining = training.Shape[0];
        // r_i = extent * i / NumRadii, as the training grid
        var steps = engine.TensorArange<T>(1, NumRadii + 1, 1);
        var radii = engine.TensorDivideScalar(
            engine.TensorMatMul(engine.Reshape(extents, new[] { farCount, 1 }), engine.Reshape(steps, new[] { 1, NumRadii })),
            NumOps.FromDouble(NumRadii));
        var countingRadii = engine.TensorMultiplyScalar(radii, NumOps.FromDouble(_alpha));
        var flatCounting = engine.Reshape(countingRadii, new[] { farCount * NumRadii });

        // [nTraining, farCount * NumRadii] counts, from bounded blocks of training rows
        var parts = new List<Tensor<T>>();
        int rowsPerBlock = Math.Max(1, Math.Min(nTraining, LociBlockElements / Math.Max(1, nTraining + farCount * NumRadii)));
        for (int first = 0; first < nTraining; first += rowsPerBlock)
        {
            int count = Math.Min(rowsPerBlock, nTraining - first);
            var blockDistances = AnomalyTensorOps.PairwiseDistances(
                engine.TensorSlice(training, new[] { first, 0 }, new[] { count, training.Shape[1] }), training);
            var (sorted, _) = engine.TensorSort(blockDistances, 1, false);
            var thresholds = AnomalyTensorOps.BroadcastRow(flatCounting, count);
            parts.Add(engine.TensorSearchSorted(sorted, thresholds, right: true).Cast<T>());
        }

        var counts = parts.Count == 1 ? parts[0] : engine.TensorConcatenate(parts.ToArray(), 0);
        var results = new Tensor<T>[farCount];
        for (int f = 0; f < farCount; f++)
        {
            var countsPerRadius = new Tensor<T>[NumRadii];
            for (int ri = 0; ri < NumRadii; ri++)
            {
                countsPerRadius[ri] = engine.Reshape(
                    engine.TensorSlice(counts, new[] { 0, f * NumRadii + ri }, new[] { nTraining, 1 }), new[] { nTraining });
            }

            results[f] = ScoreBlock(engine.TensorSlice(queries, new[] { f, 0 }, new[] { 1, queries.Shape[1] }), training,
                countsPerRadius, engine.Reshape(engine.TensorSlice(radii, new[] { f, 0 }, new[] { 1, NumRadii }), new[] { NumRadii }),
                engine.Reshape(engine.TensorSlice(countingRadii, new[] { f, 0 }, new[] { 1, NumRadii }), new[] { NumRadii }));
        }

        return engine.TensorConcatenate(results, 0);
    }

    // Upper bound on the elements of one [rows, nTraining] block of distances.
    private const int LociBlockElements = 1 << 22;

    // LOCI scores of one block of query rows. A query equal to a training row is that row (the first such row);
    // any other query joins the training points as one more point, so its own count and the counts of the
    // training points near it include it. Score = max over the radii with |N(p, r)| >= n_min of
    // MDEF(p, r) / sigma_MDEF(p, r) (0 when sigma_MDEF is 0, where MDEF is 0 too).
    private Tensor<T> ScoreBlock(Tensor<T> query, Tensor<T> training, Tensor<T>[] trainingCounts, Tensor<T> radii,
        Tensor<T> countingRadii)
    {
        var engine = Engine;
        int m = query.Shape[0];
        int nTraining = training.Shape[0];
        var distances = AnomalyTensorOps.PairwiseDistances(query, training);
        var equal = engine.TensorEquals(distances, Tensor<T>.CreateZeros(new[] { m, nTraining }));
        var isTrainingRow = engine.ReduceMax(equal, new[] { 1 }, false);
        var joins = engine.ScalarMinusTensor(NumOps.One, isTrainingRow);
        var joinsWide = AnomalyTensorOps.BroadcastColumn(joins, nTraining);
        var zeros = Tensor<T>.CreateZeros(new[] { m });
        var ones = Tensor<T>.CreateOnes(new[] { m });
        T minimumSize = NumOps.FromDouble(Math.Min(_kMax, nTraining) - 0.5);

        var best = engine.Fill(m, NumOps.MinValue).AsTensor();
        var evaluated = zeros;
        for (int ri = 0; ri < NumRadii; ri++)
        {
            var sampling = WithinRadius(distances, engine.TensorSlice(radii, new[] { ri }, new[] { 1 }));
            var near = WithinRadius(distances, engine.TensorSlice(countingRadii, new[] { ri }, new[] { 1 }));

            // n(p, alpha r) and n(q, alpha r) for the training points q (plus the query when it joins)
            var ownCount = engine.TensorAdd(engine.ReduceSum(near, new[] { 1 }, false), joins);
            var counts = engine.TensorAdd(AnomalyTensorOps.BroadcastRow(trainingCounts[ri], m), engine.TensorMultiply(near, joinsWide));

            // Mean and population variance of the counts over N(p, r) (p itself included)
            var size = engine.TensorAdd(engine.ReduceSum(sampling, new[] { 1 }, false), joins);
            var mean = engine.TensorDivide(engine.TensorAdd(
                engine.ReduceSum(engine.TensorMultiply(sampling, counts), new[] { 1 }, false),
                engine.TensorMultiply(joins, ownCount)), size);
            var deviation = engine.TensorSubtract(counts, AnomalyTensorOps.BroadcastColumn(mean, nTraining));
            var ownDeviation = engine.TensorSubtract(ownCount, mean);
            var variance = engine.TensorDivide(engine.TensorAdd(
                engine.ReduceSum(engine.TensorMultiply(sampling, engine.TensorSquare(deviation)), new[] { 1 }, false),
                engine.TensorMultiply(joins, engine.TensorSquare(ownDeviation))), size);

            // MDEF / sigma_MDEF = (1 - n(p) / mean) / (std / mean) = (mean - n(p)) / std
            var std = engine.TensorSqrt(variance);
            var positiveStd = engine.TensorGreaterThan(std, NumOps.Zero);
            var ratio = engine.TensorWhere(positiveStd,
                engine.TensorDivide(engine.TensorNegate(ownDeviation), engine.TensorWhere(positiveStd, std, ones)), zeros);

            var usable = engine.TensorGreaterThan(size, minimumSize);
            evaluated = engine.TensorMax(evaluated, usable);
            best = engine.TensorWhere(engine.TensorMultiply(usable, engine.TensorGreaterThan(ratio, best)), ratio, best);
        }

        return engine.TensorWhere(evaluated, best, zeros);
    }

    // 1 where distance <= radius (a [1] tensor), else 0; not-greater-than, so NaN distances count as within.
    private Tensor<T> WithinRadius(Tensor<T> distances, Tensor<T> radius)
    {
        var engine = Engine;
        var radiusB = engine.TensorBroadcastTo(engine.Reshape(radius, new[] { 1, 1 }), new[] { distances.Shape[0], distances.Shape[1] });
        return engine.ScalarMinusTensor(NumOps.One, engine.TensorGreaterThan(distances, radiusB));
    }

    // The largest distance between two training points, from bounded blocks of rows.
    private T MaxPairwiseDistance(Tensor<T> data)
    {
        var engine = Engine;
        int n = data.Shape[0];
        int rowsPerBlock = Math.Max(1, Math.Min(n, LociBlockElements / Math.Max(1, n)));
        var maxima = new List<Tensor<T>>();
        for (int first = 0; first < n; first += rowsPerBlock)
        {
            int count = Math.Min(rowsPerBlock, n - first);
            var block = AnomalyTensorOps.PairwiseDistances(engine.TensorSlice(data, new[] { first, 0 }, new[] { count, data.Shape[1] }), data);
            maxima.Add(engine.ReduceMax(engine.Reshape(block, new[] { count * n }), new[] { 0 }, true));
        }

        return engine.TensorMaxValue(engine.TensorConcatenate(maxima.ToArray(), 0));
    }
}
