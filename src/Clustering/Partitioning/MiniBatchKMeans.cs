using AiDotNet.Attributes;
using AiDotNet.Clustering.Base;
using AiDotNet.Clustering.DistanceMetrics;
using AiDotNet.Clustering.Interfaces;
using AiDotNet.Clustering.Options;
using AiDotNet.Clustering.SpatialIndex;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.Tensors.Helpers;

namespace AiDotNet.Clustering.Partitioning;

/// <summary>
/// Mini-Batch K-Means clustering algorithm for large-scale clustering.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// Mini-Batch K-Means uses small random batches of data to update cluster centers,
/// making it much faster than standard K-Means for large datasets while producing
/// similar results.
/// </para>
/// <para>
/// Algorithm steps:
/// 1. Initialize k cluster centers
/// 2. For each iteration:
///    a. Sample a mini-batch of points
///    b. Assign each sample to its nearest center
///    c. Update centers using a gradient descent-like step
/// 3. Repeat until convergence or max iterations
/// </para>
/// <para><b>For Beginners:</b> Think of Mini-Batch K-Means as "K-Means on a diet."
///
/// Instead of looking at all your data in each step (which is slow for big data),
/// it only looks at a random sample. This is much faster but gives nearly the
/// same result.
///
/// Speed comparison:
/// - 1 million points: Standard K-Means ~minutes, Mini-Batch ~seconds
/// - 10 million points: Standard K-Means ~hours, Mini-Batch ~minutes
///
/// The trade-off is slightly less optimal clustering, but usually the
/// difference is very small (a few percent in inertia).
/// </para>
/// </remarks>
/// <example>
/// <code>
/// var dataMatrix = new Matrix&lt;double&gt;(new double[,] { { 1.0, 2.0 }, { 3.0, 4.0 }, { 5.0, 6.0 }, { 7.0, 8.0 } });
/// var labels = new Vector&lt;double&gt;(new double[] { 0.0, 1.0, 0.0, 1.0 });
/// var newData = new Matrix&lt;double&gt;(new double[,] { { 1.0, 2.0 }, { 3.0, 4.0 }, { 5.0, 6.0 }, { 7.0, 8.0 } });
/// // Use AiModelBuilder facade for mini-batch K-Means clustering
/// var builder = new AiModelBuilder&lt;double, Matrix&lt;double&gt;, Vector&lt;double&gt;&gt;()
///     .ConfigureModel(new MiniBatchKMeans&lt;double&gt;(new MiniBatchKMeansOptions&lt;double&gt; { NumClusters = 2 }));
///
/// var result = builder.Build(dataMatrix, labels);
/// var predictions = result.Predict(newData);
/// </code>
/// </example>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.Statistical)]
[ModelTask(ModelTask.Clustering)]
[ModelComplexity(ModelComplexity.Low)]
[ModelInput(typeof(Matrix<>), typeof(Vector<>))]
[ResearchPaper("Web-Scale K-Means Clustering", "https://doi.org/10.1145/1772690.1772862", Year = 2010, Authors = "David Sculley")]
public partial class MiniBatchKMeans<T> : ClusteringBase<T>, ISampleWeightedModel<T, Matrix<T>, Vector<T>>
{
    private const int RowsPerBlock = 1024;

    private readonly MiniBatchKMeansOptions<T> _options;
    private Random _random;
    private int _numIterations;

    // What PartialFit continues from: the total weight each center has averaged, the batch size the reassignment
    // schedule counts in, and the rows seen since the last reassignment.
    private double[] _centerWeights = Array.Empty<double>();
    private int _scheduledBatchSize;
    private int _rowsSinceReassignment;

    /// <inheritdoc/>
    public override ModelOptions GetOptions() => _options;

    /// <summary>
    /// Initializes a new MiniBatchKMeans instance.
    /// </summary>
    /// <param name="options">The MiniBatchKMeans options.</param>
    public MiniBatchKMeans(MiniBatchKMeansOptions<T>? options = null)
        : base(options ??= new MiniBatchKMeansOptions<T>())
    {
        _options = options;
        _random = RandomHelper.CreateSeededRandom(_options.Seed ?? 0);
        _options.DistanceMetric ??= new EuclideanDistance<T>();
        NumClusters = _options.NumClusters;
    }

    /// <summary>
    /// Gets the seed the last <see cref="Train(Matrix{T}, Vector{T})"/>, or the first <see cref="PartialFit(Matrix{T})"/>,
    /// drew from: the configured seed, or the random one chosen when none was configured. Null before fitting. Setting
    /// <c>Seed</c> to this value repeats the fit exactly.
    /// </summary>
    public int? UsedSeed { get; private set; }

    /// <summary>
    /// Gets the number of passes over the data that training drew, rounded up (scikit-learn's <c>n_iter_</c>).
    /// </summary>
    public int NumIterations => _numIterations;

    /// <inheritdoc />
    protected override void RegisterState(AiDotNet.Models.ModelStateRegistry<T> state)
    {
        base.RegisterState(state);
        DistanceMetricState.Declare(state, () => _options);
        FitSeed.Declare(state, nameof(UsedSeed), () => UsedSeed, seed => UsedSeed = seed);
    }

    /// <inheritdoc />
    protected override void OnParametersRestored()
    {
        base.OnParametersRestored();
        if (ClusterCenters is not { Rows: > 0, Columns: > 0 }) return;
        Labels = null;
        Inertia = NumOps.Zero;
        IsTrained = true;
    }

    /// <inheritdoc />
    public override IFullModel<T, Matrix<T>, Vector<T>> WithParameters(Vector<T> parameters)
    {
        var newInstance = (MiniBatchKMeans<T>)CreateNewInstance();
        newInstance.SetParameters(parameters);
        return newInstance;
    }

    /// <inheritdoc />
    public override void Train(Matrix<T> x, Vector<T> y) => Fit(x, null);

    /// <inheritdoc />
    public bool SupportsSampleWeights => true;

    /// <inheritdoc />
    /// <remarks>Rows are drawn into the batches in proportion to their weight, which must not be negative.</remarks>
    public void Train(Matrix<T> x, Vector<T> y, Vector<T> sampleWeights)
        => Fit(x, TrainingWeights.Validate(sampleWeights, x.Rows, allowNegative: false));

    /// <summary>
    /// Moves the centers by one batch, creating them from it on the first call. <c>Labels</c> and <c>Inertia</c> then
    /// describe this batch.
    /// </summary>
    /// <param name="x">The batch. The first one needs at least as many rows as there are clusters.</param>
    /// <remarks>
    /// <para><b>For Beginners:</b> Use this when the data arrives in pieces or does not fit in memory: call it once per
    /// piece. The model can predict after the first call, and training can continue after <c>Train</c> as well.
    /// </para>
    /// </remarks>
    public void PartialFit(Matrix<T> x) => FitBatch(x, null);

    /// <summary>
    /// Moves the centers by one batch whose rows count for their weights.
    /// </summary>
    /// <param name="x">The batch. The first one needs at least as many rows as there are clusters.</param>
    /// <param name="sampleWeights">One weight per row, not negative and not all zero.</param>
    public void PartialFit(Matrix<T> x, Vector<T> sampleWeights)
        => FitBatch(x, TrainingWeights.Validate(sampleWeights, x.Rows, allowNegative: false));

    /// <inheritdoc />
    public override Vector<T> FitPredict(Matrix<T> x)
    {
        Train(x);
        return Labels ?? throw new InvalidOperationException("Training failed to produce cluster labels.");
    }

    /// <inheritdoc />
    public override Vector<T> Predict(Matrix<T> x)
    {
        x = SelectedColumns(x);
        var centers = FittedCenters();
        ValidateBatch(x, centers.Columns);
        return ClusteringTensorOps.FromIntArray<T>(
            Assign(new Batch(x, null), RowMetric.ToRowMajor(centers), RowMetric.Of(_options.DistanceMetric)).Labels);
    }

    /// <inheritdoc />
    public override Matrix<T> Transform(Matrix<T> x)
    {
        x = SelectedColumns(x);
        var centers = FittedCenters();
        ValidateBatch(x, centers.Columns);
        return (_options.DistanceMetric ?? new EuclideanDistance<T>()).ComputePairwise(x, centers);
    }

    private Matrix<T> FittedCenters()
    {
        ValidateIsTrained();
        return ClusterCenters ?? throw new InvalidOperationException("The model has no cluster centers.");
    }

    /// <summary>Row-major rows with their optional weights.</summary>
    private sealed class Batch
    {
        public Batch(Matrix<T> x, double[]? weights)
            : this(RowMetric.ToRowMajor(x), x.Rows, x.Columns, weights)
        {
        }

        public Batch(double[] values, int rows, int columns, double[]? weights)
        {
            Values = values;
            Rows = rows;
            Columns = columns;
            Weights = weights;
        }

        public double[] Values { get; }

        public int Rows { get; }

        public int Columns { get; }

        public double[]? Weights { get; }

        public double Weight(int row) => Weights is null ? 1.0 : Weights[row];

        public Batch Select(int[] rows, bool keepWeights)
        {
            var values = new double[rows.Length * Columns];
            for (int i = 0; i < rows.Length; i++) Array.Copy(Values, rows[i] * Columns, values, i * Columns, Columns);
            var weights = keepWeights && Weights is { } all ? Array.ConvertAll(rows, row => all[row]) : null;
            return new Batch(values, rows.Length, Columns, weights);
        }
    }

    private void Fit(Matrix<T> x, double[]? weights)
    {
        x = TrainingColumns(x);
        ValidateFirstBatch(x, weights);
        var metric = RowMetric.Of(_options.DistanceMetric);
        var data = new Batch(x, weights);
        BeginFit(x);

        // Every start is scored on the same drawn rows, and the best one is trained.
        int initSize = InitSize(data.Rows);
        var validation = data.Select(DrawUniform(data.Rows, initSize), keepWeights: true);
        int starts = _options.InitialCenters is not null
            ? 1
            : _options.NumInitializations ?? (_options.InitMethod == KMeansInitMethod.Random ? 3 : 1);
        var centers = Array.Empty<double>();
        double bestInertia = double.PositiveInfinity;
        for (int start = 0; start < starts; start++)
        {
            var candidate = InitialCenters(data, initSize, metric);
            double inertia = Assign(validation, candidate, metric).Inertia;
            if (start > 0 && !(inertia < bestInertia)) continue;
            bestInertia = inertia;
            centers = candidate;
        }

        double tolerance = _options.Tolerance > 0 ? _options.Tolerance * MeanFeatureVariance(data) : 0.0;
        var cumulative = weights is null ? null : Cumulate(weights);
        long steps = (long)_options.MaxIterations * data.Rows / _scheduledBatchSize;
        double? smoothed = null, lowest = null;
        double smoothing = Math.Min(1.0, _scheduledBatchSize * 2.0 / (data.Rows + 1));
        int withoutImprovement = 0;
        long step = 0;
        while (step < steps)
        {
            // Drawn in proportion to the weights, each drawn row then counts once.
            var drawn = cumulative is null
                ? DrawUniform(data.Rows, _scheduledBatchSize)
                : DrawWeighted(cumulative, _scheduledBatchSize);
            var before = tolerance > 0 ? (double[])centers.Clone() : centers;
            double inertia = Step(data.Select(drawn, keepWeights: false), centers, metric) / _scheduledBatchSize;
            step++;

            // The first batch is scored by the starting centers, so it says nothing about progress.
            if (step == 1) continue;
            smoothed = smoothed is null ? inertia : smoothed.Value * (1 - smoothing) + inertia * smoothing;
            if (tolerance > 0 && SquaredShift(before, centers) <= tolerance) break;

            if (lowest is null || smoothed < lowest)
            {
                withoutImprovement = 0;
                lowest = smoothed;
            }
            else
            {
                withoutImprovement++;
            }

            if (_options.MaxNoImprovement > 0 && withoutImprovement >= _options.MaxNoImprovement) break;
        }

        _numIterations = (int)Math.Ceiling(step * (double)_scheduledBatchSize / data.Rows);
        Publish(data, centers, metric);
    }

    private void FitBatch(Matrix<T> x, double[]? weights)
    {
        x = TrainingColumns(x, continues: ClusterCenters is { Rows: > 0, Columns: > 0 });
        var metric = RowMetric.Of(_options.DistanceMetric);
        double[] centers;
        Batch batch;
        if (ClusterCenters is { Rows: > 0, Columns: > 0 } fitted)
        {
            ValidateOptions();
            ValidateBatch(x, fitted.Columns);
            batch = new Batch(x, weights);
            centers = RowMetric.ToRowMajor(fitted);

            // Centers set as parameters come without a history: the first batch then replaces those it reaches.
            if (_centerWeights.Length != fitted.Rows) _centerWeights = new double[fitted.Rows];
            if (_scheduledBatchSize < 1) _scheduledBatchSize = Math.Min(_options.BatchSize, x.Rows);
        }
        else
        {
            ValidateFirstBatch(x, weights);
            batch = new Batch(x, weights);
            BeginFit(x);
            _numIterations = 0;
            centers = InitialCenters(batch, InitSize(batch.Rows), metric);
        }

        Step(batch, centers, metric);
        Publish(batch, centers, metric);
    }

    /// <summary>Starts a new random stream, so a seeded refit on the same data gives the same clusters.</summary>
    private void BeginFit(Matrix<T> x)
    {
        _random = FitSeed.Start(_options.Seed, out int seed);
        UsedSeed = seed;
        NumFeatures = x.Columns;
        NumClusters = _options.NumClusters;
        _centerWeights = new double[NumClusters];
        _scheduledBatchSize = Math.Min(_options.BatchSize, x.Rows);
        _rowsSinceReassignment = 0;
    }

    private void Publish(Batch data, double[] centers, RowMetric metric)
    {
        int clusters = centers.Length / data.Columns;
        var matrix = new Matrix<T>(clusters, data.Columns);
        for (int c = 0; c < clusters; c++)
        {
            for (int j = 0; j < data.Columns; j++) matrix[c, j] = NumOps.FromDouble(centers[c * data.Columns + j]);
        }

        var (labels, inertia) = Assign(data, centers, metric);
        ClusterCenters = matrix;
        Labels = ClusteringTensorOps.FromIntArray<T>(labels);
        Inertia = NumOps.FromDouble(inertia);
        IsTrained = true;
    }

    /// <summary>
    /// One batch: assign its rows, move each center to the weighted mean of every row it has been given so far, and
    /// now and then restart centers that are given too few. Returns the batch's inertia before the move.
    /// </summary>
    private double Step(Batch batch, double[] centers, RowMetric metric)
    {
        // Decided before the batch is counted, so a center without rows is restarted one batch later.
        _rowsSinceReassignment += _scheduledBatchSize;
        bool reassign = Array.IndexOf(_centerWeights, 0.0) >= 0 || _rowsSinceReassignment >= 10L * _centerWeights.Length;
        if (reassign) _rowsSinceReassignment = 0;

        int columns = batch.Columns;
        var (labels, inertia) = Assign(batch, centers, metric);
        var sums = new double[centers.Length];
        var added = new double[_centerWeights.Length];
        for (int i = 0; i < batch.Rows; i++)
        {
            double weight = batch.Weight(i);
            added[labels[i]] += weight;
            for (int j = 0; j < columns; j++) sums[labels[i] * columns + j] += weight * batch.Values[i * columns + j];
        }

        for (int c = 0; c < added.Length; c++)
        {
            if (!(added[c] > 0.0)) continue;
            double total = _centerWeights[c] + added[c];
            for (int j = c * columns; j < (c + 1) * columns; j++)
            {
                centers[j] = (centers[j] * _centerWeights[c] + sums[j]) / total;
            }

            _centerWeights[c] = total;
        }

        if (reassign) RestartSmallCenters(batch, centers);
        return inertia;
    }

    /// <summary>
    /// Moves centers given less than <c>ReassignmentRatio</c> of the most-used center's weight, or none at all with
    /// <c>ReassignEmptyClusters</c>, to random rows of the batch, at most half as many as it has rows. A moved center
    /// takes the smallest weight of those kept, so that it is not moved again at once.
    /// </summary>
    private void RestartSmallCenters(Batch batch, double[] centers)
    {
        int clusters = _centerWeights.Length;
        double largest = _centerWeights.Max();
        var byWeight = Enumerable.Range(0, clusters).OrderBy(c => _centerWeights[c]).ToArray();
        var moving = byWeight
            .Where(c => _centerWeights[c] < _options.ReassignmentRatio * largest
                || (_options.ReassignEmptyClusters && _centerWeights[c] == 0.0))
            .Take(clusters - 1)
            .ToArray();
        if (moving.Length > 0.5 * batch.Rows) moving = moving.Take((int)(0.5 * batch.Rows)).ToArray();
        if (moving.Length == 0) return;

        double smallestKept = byWeight.Except(moving).Min(c => _centerWeights[c]);
        var rows = DrawDistinct(batch.Rows, moving.Length);
        for (int i = 0; i < moving.Length; i++)
        {
            Array.Copy(batch.Values, rows[i] * batch.Columns, centers, moving[i] * batch.Columns, batch.Columns);
            _centerWeights[moving[i]] = smallestKept;
        }
    }

    /// <summary>The nearest center of every row (the first on a tie), and the weighted sum of squared distances.</summary>
    private static (int[] Labels, double Inertia) Assign(Batch data, double[] centers, RowMetric metric)
    {
        int columns = data.Columns, clusters = columns == 0 ? 0 : centers.Length / columns;
        var labels = new int[data.Rows];
        int blocks = (data.Rows + RowsPerBlock - 1) / RowsPerBlock;
        var inertias = new double[blocks];
        void AssignBlock(int block)
        {
            int end = Math.Min(data.Rows, (block + 1) * RowsPerBlock);
            double inertia = 0.0;
            for (int i = block * RowsPerBlock; i < end; i++)
            {
                int best = 0;
                double nearest = double.PositiveInfinity;
                for (int c = 0; c < clusters; c++)
                {
                    double distance = metric.Reduced(data.Values, i * columns, centers, c * columns, columns);
                    if (distance < nearest)
                    {
                        nearest = distance;
                        best = c;
                    }
                }

                labels[i] = best;
                inertia += data.Weight(i) * Squared(nearest, metric);
            }

            inertias[block] = inertia;
        }

        if (metric.IsCustom)
        {
            for (int block = 0; block < blocks; block++) AssignBlock(block);
        }
        else
        {
            CpuParallelSettings.ParallelForOrSerial(0, blocks, (long)data.Rows * columns * clusters, AssignBlock);
        }

        return (labels, inertias.Sum());
    }

    private static double Squared(double reduced, RowMetric metric)
    {
        if (metric.ReducedIsSquared) return reduced;
        double distance = metric.FromReduced(reduced);
        return distance * distance;
    }

    private double[] InitialCenters(Batch data, int initSize, RowMetric metric)
    {
        if (_options.InitialCenters is { } given) return RowMetric.ToRowMajor(SelectedColumns(given));

        // Drawn from a sample when the data is larger, unless too few of the sampled rows carry weight.
        var sample = data;
        if (initSize < data.Rows)
        {
            var drawn = data.Select(DrawUniform(data.Rows, initSize), keepWeights: true);
            if (PositiveRows(drawn.Weights, drawn.Rows) >= _options.NumClusters) sample = drawn;
        }

        var rows = _options.InitMethod == KMeansInitMethod.Random ? RandomRows(sample) : SpreadRows(sample, metric);
        return sample.Select(rows, keepWeights: false).Values;
    }

    /// <summary>Distinct rows, drawn in proportion to their weights.</summary>
    private int[] RandomRows(Batch sample)
    {
        if (sample.Weights is not { } weights) return DrawDistinct(sample.Rows, _options.NumClusters);
        var remaining = (double[])weights.Clone();
        var rows = new int[_options.NumClusters];
        for (int c = 0; c < rows.Length; c++)
        {
            rows[c] = DrawWeighted(Cumulate(remaining), 1)[0];
            remaining[rows[c]] = 0.0;
        }

        return rows;
    }

    /// <summary>
    /// k-means++: each next center is the best of 2 + ln(k) rows drawn in proportion to their weighted squared distance to
    /// the nearest center so far, as in scikit-learn.
    /// </summary>
    private int[] SpreadRows(Batch sample, RowMetric metric)
    {
        int columns = sample.Columns, trials = 2 + (int)Math.Log(_options.NumClusters);
        var chosen = new int[_options.NumClusters];
        chosen[0] = sample.Weights is null
            ? _random.Next(sample.Rows)
            : DrawWeighted(Cumulate(sample.Weights), 1)[0];

        double[] Lowered(double[]? nearest, int candidate)
        {
            var lowered = new double[sample.Rows];
            for (int i = 0; i < lowered.Length; i++)
            {
                double squared = Squared(
                    metric.Reduced(sample.Values, i * columns, sample.Values, candidate * columns, columns), metric);
                lowered[i] = nearest is null ? squared : Math.Min(nearest[i], squared);
            }

            return lowered;
        }

        double Potential(double[] nearest)
        {
            double total = 0.0;
            for (int i = 0; i < nearest.Length; i++) total += sample.Weight(i) * nearest[i];
            return total;
        }

        var closest = Lowered(null, chosen[0]);
        for (int c = 1; c < chosen.Length; c++)
        {
            var share = new double[closest.Length];
            for (int i = 0; i < share.Length; i++) share[i] = sample.Weight(i) * closest[i];
            var candidates = DrawWeighted(Cumulate(share), trials);
            double lowest = double.PositiveInfinity;
            var best = closest;
            for (int t = 0; t < trials; t++)
            {
                var lowered = Lowered(closest, candidates[t]);
                double potential = Potential(lowered);
                if (t > 0 && !(potential < lowest)) continue;
                lowest = potential;
                best = lowered;
                chosen[c] = candidates[t];
            }

            closest = best;
        }

        return chosen;
    }

    private int InitSize(int rows)
    {
        int size = _options.InitSize ?? (int)Math.Min(int.MaxValue, 3L * _scheduledBatchSize);
        if (size < _options.NumClusters) size = (int)Math.Min(int.MaxValue, 3L * _options.NumClusters);
        return Math.Min(size, rows);
    }

    private int[] DrawUniform(int rows, int count)
    {
        var drawn = new int[count];
        for (int i = 0; i < count; i++) drawn[i] = _random.Next(rows);
        return drawn;
    }

    private int[] DrawDistinct(int rows, int count)
    {
        var order = Enumerable.Range(0, rows).ToArray();
        for (int i = 0; i < count; i++)
        {
            int j = _random.Next(i, rows);
            (order[i], order[j]) = (order[j], order[i]);
        }

        return order.Take(count).ToArray();
    }

    /// <summary>Rows drawn with replacement in proportion to the weights behind the running sums; row 0 when all are zero.</summary>
    private int[] DrawWeighted(double[] cumulative, int count)
    {
        double total = cumulative[cumulative.Length - 1];
        var drawn = new int[count];
        for (int i = 0; i < count; i++)
        {
            // The first running sum above the threshold: never a row of weight zero while any row has weight.
            double threshold = _random.NextDouble() * total;
            int low = 0, high = cumulative.Length;
            while (low < high)
            {
                int middle = low + ((high - low) >> 1);
                if (cumulative[middle] <= threshold) low = middle + 1;
                else high = middle;
            }

            // Rounding can put the threshold at the total itself: that is the last row with weight.
            drawn[i] = low < cumulative.Length ? low : Array.IndexOf(cumulative, total);
        }

        return drawn;
    }

    private static double[] Cumulate(double[] weights)
    {
        var cumulative = new double[weights.Length];
        double running = 0.0;
        for (int i = 0; i < weights.Length; i++) cumulative[i] = running += weights[i];
        return cumulative;
    }

    private static int PositiveRows(double[]? weights, int rows)
        => weights is null ? rows : weights.Count(weight => weight > 0.0);

    private static double SquaredShift(double[] before, double[] after)
    {
        double total = 0.0;
        for (int i = 0; i < after.Length; i++) total += (after[i] - before[i]) * (after[i] - before[i]);
        return total;
    }

    private static double MeanFeatureVariance(Batch data)
    {
        double total = 0.0;
        for (int j = 0; j < data.Columns; j++)
        {
            double mean = 0.0, variance = 0.0;
            for (int i = 0; i < data.Rows; i++) mean += data.Values[i * data.Columns + j];
            mean /= data.Rows;
            for (int i = 0; i < data.Rows; i++)
            {
                double deviation = data.Values[i * data.Columns + j] - mean;
                variance += deviation * deviation;
            }

            total += variance / data.Rows;
        }

        return total / data.Columns;
    }

    private void ValidateOptions()
    {
        void RequirePositive(int? value, string name)
        {
            if (value < 1) throw new ArgumentException($"{name} must be at least 1, got {value}.");
        }

        RequirePositive(_options.NumClusters, nameof(_options.NumClusters));
        RequirePositive(_options.BatchSize, nameof(_options.BatchSize));
        RequirePositive(_options.MaxIterations, nameof(_options.MaxIterations));
        RequirePositive(_options.NumInitializations, nameof(_options.NumInitializations));
        RequirePositive(_options.InitSize, nameof(_options.InitSize));
        if (_options.MaxNoImprovement < 0)
        {
            throw new ArgumentException($"MaxNoImprovement must not be negative, got {_options.MaxNoImprovement}.");
        }

        if (!(_options.Tolerance >= 0))
        {
            throw new ArgumentException($"Tolerance must not be negative, got {_options.Tolerance}.");
        }

        if (!(_options.ReassignmentRatio >= 0))
        {
            throw new ArgumentException($"ReassignmentRatio must not be negative, got {_options.ReassignmentRatio}.");
        }
    }

    private void ValidateFirstBatch(Matrix<T> x, double[]? weights)
    {
        ValidateOptions();
        ValidateBatch(x, x.Columns);
        RowMetric.Of(_options.DistanceMetric).ValidateColumns(x.Columns);
        if (x.Rows < _options.NumClusters)
        {
            throw new ArgumentException(
                $"Number of samples ({x.Rows}) must be at least the number of clusters ({_options.NumClusters}).");
        }

        if (_options.InitialCenters is { } centers)
        {
            var given = SelectedColumns(centers);
            if (given.Rows != _options.NumClusters || given.Columns != x.Columns)
            {
                throw new ArgumentException(
                    $"InitialCenters is {given.Rows}x{given.Columns}, but {_options.NumClusters}x{x.Columns} is needed.");
            }

            if (ClusteringTensorOps.ContainsNonFinite(given))
            {
                throw new ArgumentException("The initial centers contain NaN or Infinity values.");
            }
        }
        else if (_options.InitMethod == KMeansInitMethod.Custom)
        {
            throw new ArgumentException("InitMethod is Custom, but InitialCenters is not set.");
        }
        else if (PositiveRows(weights, x.Rows) < _options.NumClusters)
        {
            throw new ArgumentException(
                $"The initial centers are drawn from rows with a positive weight, and there are fewer than {_options.NumClusters}.");
        }
    }

    private static void ValidateBatch(Matrix<T> x, int columns)
    {
        if (x.Rows == 0 || x.Columns == 0) throw new ArgumentException("The data is empty.", nameof(x));
        if (x.Columns != columns)
        {
            throw new ArgumentException($"Input columns ({x.Columns}) must match training data columns ({columns}).");
        }

        if (ClusteringTensorOps.ContainsNonFinite(x))
        {
            throw new ArgumentException("Input data contains NaN or Infinity values.", nameof(x));
        }
    }
}
