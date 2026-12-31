using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using AiDotNet.Attributes;
using AiDotNet.Clustering.Base;
using AiDotNet.Clustering.DistanceMetrics;
using AiDotNet.Clustering.Interfaces;
using AiDotNet.Clustering.Options;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Compilation;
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
///     .ConfigureModel(new MiniBatchKMeans&lt;double&gt;(new MiniBatchKMeansOptions&lt;double&gt;()));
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
public partial class MiniBatchKMeans<T> : ClusteringBase<T>
{
    private readonly MiniBatchKMeansOptions<T> _options;

    /// <inheritdoc/>
    public override ModelOptions GetOptions() => _options;
    private Random _random;
    private int _numIterations;
    private int[] _centerCounts;

    /// <summary>
    /// Initializes a new MiniBatchKMeans instance with the specified options.
    /// </summary>
    /// <param name="options">The MiniBatchKMeans configuration options.</param>
    public MiniBatchKMeans(MiniBatchKMeansOptions<T>? options = null)
        : base(options ??= new MiniBatchKMeansOptions<T>())
    {
        _options = options;
        _random = _options.Seed.HasValue
            ? RandomHelper.CreateSeededRandom(_options.Seed.Value)
            : RandomHelper.CreateSeededRandom(42);
        _centerCounts = new int[_options.NumClusters];

        if (_options.DistanceMetric is null)
        {
            _options.DistanceMetric = new EuclideanDistance<T>();
        }

        // Set NumClusters from options
        NumClusters = _options.NumClusters;
    }

    /// <summary>
    /// Gets the number of iterations from the last fit.
    /// </summary>
    public int NumIterations => _numIterations;

    /// <inheritdoc />

    /// <inheritdoc />
    public override IFullModel<T, Matrix<T>, Vector<T>> WithParameters(Vector<T> parameters)
    {
        var newInstance = (MiniBatchKMeans<T>)CreateNewInstance();
        newInstance.SetParameters(parameters);
        return newInstance;
    }

    /// <inheritdoc />
    private protected override void RestartOwnStream(int seed) => _random = RandomHelper.CreateSeededRandom(seed);

    /// <inheritdoc />
    public override void Train(Matrix<T> x, Vector<T> y)
    {
        ApplyChangedSeed();
        ValidateInputData(x);
        var (centers, iterations) = FitMiniBatch(x);
        _numIterations = iterations;

        // Labels and inertia of the final centers on all the data
        ClusterCenters = centers;
        Labels = AssignLabels(x, centers);
        Inertia = ComputeInertia(x, Labels, centers);
        // The algorithm's own clusters are kept: no distance rule merges them afterwards (issue #2884).

        // Members per center over all the data.
        _centerCounts = Labels is not null && NumClusters > 0
            ? ClusteringTensorOps.ToIntArray(ClusteringTensorOps.ClusterCounts(Labels, NumClusters))
            : new int[NumClusters];

        IsTrained = true;
    }

    /// <summary>
    /// Mini-batch k-means (Sculley 2010) as scikit-learn's MiniBatchKMeans runs it. NumInitializations candidate
    /// initializations, each on InitSize rows drawn with replacement, are scored by inertia on one validation draw
    /// and the best is kept. Then MaxIterations * n / BatchSize steps each draw a batch with replacement and move
    /// every center to the running mean of all the points it has been assigned (a per-center learning rate of
    /// 1 / count). Every 10 * NumClusters points, centers whose count is below ReassignmentRatio times the largest
    /// count move to random batch points. Training stops early when the centers move less than Tolerance times the
    /// mean feature variance, or when the smoothed batch inertia has not improved for MaxNoImprovement steps.
    /// </summary>
    private (Matrix<T> Centers, int Iterations) FitMiniBatch(Matrix<T> x)
    {
        int n = x.Rows, d = x.Columns, k = _options.NumClusters;
        int batchSize = Math.Max(1, Math.Min(_options.BatchSize, n));
        int initSize = _options.InitSize ?? 3 * batchSize;
        if (initSize < k) initSize = 3 * k;
        initSize = Math.Min(initSize, n);

        var data = Tensor<T>.FromMatrix(x).Contiguous().Cast<double>().ToArray();
        double tolerance = Options.Tolerance > 0 ? Options.Tolerance * MeanFeatureVariance(data, n, d) : 0.0;

        // Candidate initializations, scored on one validation draw
        var validation = ClusteringTensorOps.SelectRows(x, DrawWithReplacement(n, initSize));
        int numInits = _options.InitMethod == KMeansInitMethod.Custom ? 1 : Math.Max(1, _options.NumInitializations);
        Matrix<T>? initial = null;
        double bestInertia = double.PositiveInfinity;
        for (int init = 0; init < numInits; init++)
        {
            var candidate = _options.InitMethod == KMeansInitMethod.Custom && _options.InitialCenters is not null
                ? _options.InitialCenters
                : InitializeCenters(ClusteringTensorOps.SelectRows(x, DrawWithReplacement(n, initSize)));
            double inertia = NumOps.ToDouble(ComputeInertia(validation, AssignLabels(validation, candidate), candidate));
            if (inertia < bestInertia)
            {
                bestInertia = inertia;
                initial = candidate;
            }
        }

        var centers = Tensor<T>.FromMatrix(initial ?? InitializeCenters(x)).Contiguous().Cast<double>().ToArray();
        var updated = new double[k * d];
        var counts = new double[k];
        var rows = new int[batchSize];
        var labels = new int[batchSize];
        var sums = new double[k * d];
        var added = new double[k];
        var move = new bool[k];
        var orderScratch = new int[k];
        var pointsScratch = new int[batchSize];

        double? ewaInertia = null, ewaInertiaMin = null;
        int noImprovement = 0, sinceReassign = 0;
        long steps = (long)_options.MaxIterations * n / batchSize;
        int step = 0;
        for (; step < steps; step++)
        {
            DrawWithReplacementInto(n, rows);

            // Assign the batch to the current centers directly from data (zero batch copy)
            double batchInertia = 0;
            for (int b = 0; b < batchSize; b++)
            {
                int rowOff = rows[b] * d;
                int best = 0;
                double bestDistance = double.PositiveInfinity;
                for (int c = 0; c < k; c++)
                {
                    double distance = SquaredDistanceDouble(data, rowOff, centers, c * d, d);
                    if (distance < bestDistance)
                    {
                        bestDistance = distance;
                        best = c;
                    }
                }

                labels[b] = best;
                batchInertia += bestDistance;
            }

            // Each center moves to the running mean of every point assigned to it so far
            Array.Clear(sums, 0, sums.Length);
            Array.Clear(added, 0, added.Length);
            for (int b = 0; b < batchSize; b++)
            {
                int lbl = labels[b];
                added[lbl]++;
                AddRowDouble(sums, lbl * d, data, rows[b] * d, d);
            }

            bool hasZeroCount = false;
            for (int c = 0; c < k; c++)
            {
                int cOff = c * d;
                double addC = added[c];
                if (addC == 0)
                {
                    Array.Copy(centers, cOff, updated, cOff, d);
                    if (counts[c] == 0) hasZeroCount = true;
                    continue;
                }

                double prior = counts[c];
                double total = prior + addC;
                double invTotal = 1.0 / total;
                UpdateCenterRowDouble(updated, centers, sums, cOff, d, prior, invTotal);
                counts[c] = total;
            }

            // Random reassignment of centers that collect too few points
            sinceReassign += batchSize;
            bool reassign = hasZeroCount || sinceReassign >= 10 * k;
            if (reassign)
            {
                sinceReassign = 0;
                ReassignSmallCenters(updated, counts, data, rows, batchSize, d, move, orderScratch, pointsScratch);
            }

            double centerShift = 0;
            if (tolerance > 0)
            {
                centerShift = SquaredDistanceDouble(updated, 0, centers, 0, updated.Length);
            }

            // Swap buffers to avoid cloning centers every step
            (centers, updated) = (updated, centers);

            // Early stopping on the center shift and the exponentially smoothed mean batch inertia
            if (step == 0) continue;
            double meanInertia = batchInertia / batchSize;
            double alpha = Math.Min(1.0, batchSize * 2.0 / (n + 1));
            ewaInertia = ewaInertia is null ? meanInertia : ewaInertia.Value * (1 - alpha) + meanInertia * alpha;
            if (tolerance > 0 && centerShift <= tolerance)
            {
                step++;
                break;
            }

            if (ewaInertiaMin is null || ewaInertia < ewaInertiaMin)
            {
                noImprovement = 0;
                ewaInertiaMin = ewaInertia;
            }
            else
            {
                noImprovement++;
            }

            if (_options.MaxNoImprovement > 0 && noImprovement >= _options.MaxNoImprovement)
            {
                step++;
                break;
            }
        }

        return (new Tensor<double>(centers, new[] { k, d }).Cast<T>().ToMatrix(), step);
    }

    /// <summary>
    /// Moves the centers whose count is below ReassignmentRatio times the largest count (and, when
    /// ReassignEmptyClusters is set, the centers no point has reached) to distinct random batch points, at most half
    /// the batch keeping the largest counts, and gives them the smallest remaining count.
    /// </summary>
    private void ReassignSmallCenters(
        double[] centers,
        double[] counts,
        double[] data,
        int[] rows,
        int batchSize,
        int d,
        bool[] move,
        int[] orderScratch,
        int[] pointsScratch)
    {
        int k = counts.Length;
        double max = double.NegativeInfinity;
        for (int c = 0; c < k; c++)
        {
            if (counts[c] > max) max = counts[c];
        }

        int moving = 0;
        double threshold = _options.ReassignmentRatio * max;
        bool checkRatio = _options.ReassignmentRatio > 0;
        bool reassignEmpty = _options.ReassignEmptyClusters;
        for (int c = 0; c < k; c++)
        {
            bool shouldMove = (checkRatio && counts[c] < threshold) || (reassignEmpty && counts[c] == 0);
            move[c] = shouldMove;
            if (shouldMove) moving++;
        }

        int maxMove = (int)(0.5 * batchSize);
        if (moving > 0.5 * batchSize)
        {
            for (int c = 0; c < k; c++) orderScratch[c] = c;
            Array.Sort(orderScratch, (a, b) => counts[a].CompareTo(counts[b]));
            for (int i = maxMove; i < k; i++)
            {
                int c = orderScratch[i];
                if (move[c])
                {
                    move[c] = false;
                    moving--;
                }
            }
        }

        if (moving == 0 || moving == k) return;

        for (int i = 0; i < batchSize; i++) pointsScratch[i] = i;
        for (int i = 0; i < moving; i++)
        {
            int j = _random.Next(i, batchSize);
            (pointsScratch[i], pointsScratch[j]) = (pointsScratch[j], pointsScratch[i]);
        }

        double smallestKept = double.PositiveInfinity;
        for (int c = 0; c < k; c++)
        {
            if (!move[c] && counts[c] < smallestKept) smallestKept = counts[c];
        }

        int next = 0;
        for (int c = 0; c < k; c++)
        {
            if (!move[c]) continue;
            Array.Copy(data, rows[pointsScratch[next++]] * d, centers, c * d, d);
            counts[c] = smallestKept;
        }
    }

    /// <summary>The mean over features of the population variance of each feature.</summary>
    private static double MeanFeatureVariance(double[] data, int n, int d)
    {
        if (n == 0 || d == 0) return 0.0;
        var means = new double[d];
        for (int i = 0; i < n; i++)
        {
            AddRowDouble(means, 0, data, i * d, d);
        }

        double invN = 1.0 / n;
        for (int j = 0; j < d; j++) means[j] *= invN;

        double totalVar = 0.0;
        for (int j = 0; j < d; j++)
        {
            double mean = means[j];
            double featureSum = 0.0;
            for (int i = 0; i < n; i++)
            {
                double diff = data[i * d + j] - mean;
                featureSum += diff * diff;
            }
            totalVar += featureSum * invN;
        }

        return totalVar / d;
    }

    /// <summary><paramref name="count"/> row indices drawn uniformly with replacement.</summary>
    private int[] DrawWithReplacement(int n, int count)
    {
        var rows = new int[count];
        DrawWithReplacementInto(n, rows);
        return rows;
    }

    private void DrawWithReplacementInto(int n, int[] rows)
    {
        for (int i = 0; i < rows.Length; i++) rows[i] = _random.Next(n);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static double SquaredDistanceDouble(double[] a, int aOff, double[] b, int bOff, int len)
    {
        ref double aRef = ref MemoryMarshal.GetReference(a.AsSpan());
        ref double bRef = ref MemoryMarshal.GetReference(b.AsSpan());
        return SquaredDistanceDoubleRef(ref Unsafe.Add(ref aRef, aOff), ref Unsafe.Add(ref bRef, bOff), len);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static double SquaredDistanceDoubleRef(ref double aRef, ref double bRef, int len)
    {
        int j = 0;
        double sum = 0.0;
        int vecLen = System.Numerics.Vector<double>.Count;
        if (System.Numerics.Vector.IsHardwareAccelerated && len >= vecLen)
        {
            var acc = System.Numerics.Vector<double>.Zero;
            int limit = len - vecLen;
            for (; j <= limit; j += vecLen)
            {
                var va = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref aRef, j)));
                var vb = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref bRef, j)));
                var diff = va - vb;
                acc += diff * diff;
            }
            sum = System.Numerics.Vector.Dot(acc, System.Numerics.Vector<double>.One);
        }

        for (; j < len; j++)
        {
            double diff = Unsafe.Add(ref aRef, j) - Unsafe.Add(ref bRef, j);
            sum += diff * diff;
        }
        return sum;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static float SquaredDistanceFloatRef(ref float aRef, ref float bRef, int len)
    {
        int j = 0;
        float sum = 0.0f;
        int vecLen = System.Numerics.Vector<float>.Count;
        if (System.Numerics.Vector.IsHardwareAccelerated && len >= vecLen)
        {
            var acc = System.Numerics.Vector<float>.Zero;
            int limit = len - vecLen;
            for (; j <= limit; j += vecLen)
            {
                var va = Unsafe.ReadUnaligned<System.Numerics.Vector<float>>(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref aRef, j)));
                var vb = Unsafe.ReadUnaligned<System.Numerics.Vector<float>>(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref bRef, j)));
                var diff = va - vb;
                acc += diff * diff;
            }
            sum = System.Numerics.Vector.Dot(acc, System.Numerics.Vector<float>.One);
        }

        for (; j < len; j++)
        {
            float diff = Unsafe.Add(ref aRef, j) - Unsafe.Add(ref bRef, j);
            sum += diff * diff;
        }
        return sum;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void AddRowDouble(double[] dst, int dstOff, double[] src, int srcOff, int len)
    {
        ref double dRef = ref Unsafe.Add(ref MemoryMarshal.GetReference(dst.AsSpan()), dstOff);
        ref double sRef = ref Unsafe.Add(ref MemoryMarshal.GetReference(src.AsSpan()), srcOff);
        int j = 0;
        int vecLen = System.Numerics.Vector<double>.Count;
        if (System.Numerics.Vector.IsHardwareAccelerated && len >= vecLen)
        {
            int limit = len - vecLen;
            for (; j <= limit; j += vecLen)
            {
                var vd = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref dRef, j)));
                var vs = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref sRef, j)));
                Unsafe.WriteUnaligned(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref dRef, j)), vd + vs);
            }
        }
        for (; j < len; j++)
        {
            Unsafe.Add(ref dRef, j) += Unsafe.Add(ref sRef, j);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void UpdateCenterRowDouble(double[] dst, double[] centers, double[] sums, int off, int len, double prior, double invTotal)
    {
        ref double dRef = ref Unsafe.Add(ref MemoryMarshal.GetReference(dst.AsSpan()), off);
        ref double cRef = ref Unsafe.Add(ref MemoryMarshal.GetReference(centers.AsSpan()), off);
        ref double sRef = ref Unsafe.Add(ref MemoryMarshal.GetReference(sums.AsSpan()), off);
        int j = 0;
        int vecLen = System.Numerics.Vector<double>.Count;
        if (System.Numerics.Vector.IsHardwareAccelerated && len >= vecLen)
        {
            var vPrior = new System.Numerics.Vector<double>(prior);
            var vInvTotal = new System.Numerics.Vector<double>(invTotal);
            int limit = len - vecLen;
            for (; j <= limit; j += vecLen)
            {
                var vc = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref cRef, j)));
                var vs = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref sRef, j)));
                Unsafe.WriteUnaligned(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref dRef, j)), (vc * vPrior + vs) * vInvTotal);
            }
        }
        for (; j < len; j++)
        {
            Unsafe.Add(ref dRef, j) = (Unsafe.Add(ref cRef, j) * prior + Unsafe.Add(ref sRef, j)) * invTotal;
        }
    }

    /// <summary>
    /// Performs a partial fit on a batch of data (for online/streaming learning).
    /// </summary>
    /// <param name="x">The batch of data to fit.</param>
    public void PartialFit(Matrix<T> x)
    {
        ApplyChangedSeed();
        if (ClusterCenters is null)
        {
            // First call: initialize centers
            int initSize = _options.InitSize ?? Math.Min(3 * _options.BatchSize, x.Rows);
            var initData = SampleBatch(x, initSize);
            ClusterCenters = InitializeCenters(initData);
            _centerCounts = new int[_options.NumClusters];
        }

        // Update centers with this batch
        UpdateCentersWithBatch(x);
    }

    /// <inheritdoc />
    public override Vector<T> Predict(Matrix<T> x)
    {
        ValidateIsTrained();
        ValidatePredictInput(x);

        // Return stored labels for in-sample prediction (preserves merge results)
        if (Labels is not null && ReferenceEquals(x, TrainingDataRef))
            return new Vector<T>(Labels);

        if (ClusterCenters is null)
            throw new InvalidOperationException("MiniBatchKMeans: ClusterCenters not initialized. Call Train() first.");

        return AssignLabels(x, ClusterCenters);
    }

    /// <inheritdoc />
    public override Matrix<T> Transform(Matrix<T> x)
    {
        ValidateIsTrained();
        ValidatePredictInput(x);

        if (ClusterCenters is null)
            throw new InvalidOperationException("MiniBatchKMeans: ClusterCenters not initialized. Call Train() first.");

        return ComputeDistancesToCenters(x, ClusterCenters);
    }

    /// <inheritdoc />
    public override Vector<T> FitPredict(Matrix<T> x)
    {
        Train(x);
        return Labels ?? throw new InvalidOperationException("Training failed to produce cluster labels.");
    }

    private void UpdateCentersWithBatch(Matrix<T> batch, Matrix<T>? centers = null)
    {
        centers ??= ClusterCenters ?? throw new InvalidOperationException("Cluster centers not initialized.");
        var distanceMetric = _options.DistanceMetric ?? new EuclideanDistance<T>();

        // Assign each point in the batch to its nearest center
        var batchDistances = distanceMetric.ComputePairwise(batch, centers);
        var nearestCenters = ClusteringTensorOps.ArgMinRows(batchDistances);
        var distances = ClusteringTensorOps.MinRows(batchDistances);

        // Streaming average: processing the batch points one by one with eta = 1 / count is the running mean
        // c <- (N * c + sum of new points) / (N + m) for a center with N earlier and m new points, evaluated as
        // c * (N / (N + m)) + sum * (1 / (N + m)). Both factors come from the int counts and are at most one, so
        // no count enters T: a running count in half precision is rounded above 2048 and infinite above 65504,
        // which would turn the center into NaN.
        int k = centers.Rows;
        var batchLabels = ClusteringTensorOps.FromIntArray<T>(nearestCenters);
        var sums = ClusteringTensorOps.ClusterSums(batch, batchLabels, k, out var batchCounts);
        var added = ClusteringTensorOps.CountIds(nearestCenters, k);
        var keepFraction = new double[k];
        var stepSize = new double[k];
        for (int c = 0; c < k; c++)
        {
            double prior = c < _centerCounts.Length ? _centerCounts[c] : 0;
            double total = prior + added[c];
            keepFraction[c] = total > 0 ? prior / total : 1.0;
            stepSize[c] = total > 0 ? 1.0 / total : 0.0;
        }

        var shape = new[] { k, centers.Columns };
        var keep = Engine.TensorBroadcastTo(new Tensor<double>(keepFraction, new[] { k, 1 }).Cast<T>(), shape);
        var step = Engine.TensorBroadcastTo(new Tensor<double>(stepSize, new[] { k, 1 }).Cast<T>(), shape);
        var averaged = Engine.TensorAdd(
            Engine.TensorMultiply(Tensor<T>.FromMatrix(centers), keep),
            Engine.TensorMultiply(Tensor<T>.FromMatrix(sums), step)).ToMatrix();
        var updated = ClusteringTensorOps.RowsWherePositive(batchCounts, averaged, centers);
        centers.SetSubMatrix(0, 0, updated);

        for (int c = 0; c < added.Length && c < _centerCounts.Length; c++)
        {
            _centerCounts[c] += added[c];
        }

        // Handle empty clusters
        if (_options.ReassignEmptyClusters)
        {
            ReassignEmptyClusters(batch, centers, nearestCenters, distances);
        }
    }

    private void ReassignEmptyClusters(Matrix<T> batch, Matrix<T> centers, int[] assignments, Vector<T> distances)
    {
        // The point farthest from its assigned center (first one on ties; point 0 when every distance is zero)
        int farthestIdx = distances.Length > 0 ? ClusteringTensorOps.ArgMax(distances) : 0;
        for (int k = 0; k < centers.Rows && k < _centerCounts.Length; k++)
        {
            if (_centerCounts[k] == 0)
            {
                // Reassign this center to the farthest point
                Engine.SetRow(centers, k, batch.GetRow(farthestIdx));
                _centerCounts[k] = 1;
            }
        }
    }

    private Matrix<T> SampleBatch(Matrix<T> x, int batchSize)
    {
        batchSize = Math.Min(batchSize, x.Rows);

        // Fisher-Yates shuffle for random sampling without replacement
        var indices = new int[x.Rows];
        for (int i = 0; i < x.Rows; i++)
        {
            indices[i] = i;
        }

        for (int i = 0; i < batchSize; i++)
        {
            int j = _random.Next(i, x.Rows);
            int temp = indices[i];
            indices[i] = indices[j];
            indices[j] = temp;
        }

        return ClusteringTensorOps.SelectRows(x, indices.Take(batchSize).ToArray());
    }

    private Matrix<T> InitializeCenters(Matrix<T> x)
    {
        return _options.InitMethod switch
        {
            KMeansInitMethod.Custom when _options.InitialCenters is not null => _options.InitialCenters,
            KMeansInitMethod.KMeansPlusPlus => InitializeKMeansPlusPlus(x),
            _ => InitializeRandom(x)
        };
    }

    private Matrix<T> InitializeRandom(Matrix<T> x)
    {
        var selectedIndices = new HashSet<int>();
        var order = new int[_options.NumClusters];

        for (int k = 0; k < _options.NumClusters; k++)
        {
            int idx;
            do
            {
                idx = _random.Next(x.Rows);
            } while (selectedIndices.Contains(idx));

            selectedIndices.Add(idx);
            order[k] = idx;
        }

        return ClusteringTensorOps.SelectRows(x, order);
    }

    private Matrix<T> InitializeKMeansPlusPlus(Matrix<T> x)
    {
        var distanceMetric = _options.DistanceMetric ?? new EuclideanDistance<T>();
        var chosen = new int[_options.NumClusters];

        // Choose first center randomly
        chosen[0] = _random.Next(x.Rows);

        // Choose remaining centers with probability proportional to the squared distance to the nearest chosen one
        Vector<T>? minDistances = null;
        for (int k = 1; k < _options.NumClusters; k++)
        {
            var distances = ClusteringTensorOps.DistancesToPoint(distanceMetric, x, x.GetRow(chosen[k - 1]));
            var distSquared = Engine.Multiply(distances, distances);
            minDistances = minDistances is null ? distSquared : Engine.Min(minDistances, distSquared);
            chosen[k] = ClusteringTensorOps.SampleProportional(minDistances, _random);
        }

        return ClusteringTensorOps.SelectRows(x, chosen);
    }

    private Vector<T> AssignLabels(Matrix<T> x, Matrix<T> centers)
    {
        var distanceMetric = _options.DistanceMetric ?? new EuclideanDistance<T>();
        if (CanUseDirectEuclideanHostPath(distanceMetric))
        {
            int n = x.Rows;
            int d = x.Columns;
            if (centers.Columns != d)
            {
                throw new ArgumentException(
                    "Input and centers must have matching feature counts.",
                    nameof(centers));
            }
            int k = centers.Rows;
            var result = new Vector<T>(n);
            if (n == 0 || k == 0) return result;

            if (typeof(T) == typeof(double))
            {
                ref double xRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(x.AsSpan()));
                ref double cRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(centers.AsSpan()));
                ref double rRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                for (int i = 0; i < n; i++)
                {
                    ref double xi = ref Unsafe.Add(ref xRef, i * d);
                    int best = 0;
                    double bestDist = double.PositiveInfinity;
                    for (int c = 0; c < k; c++)
                    {
                        double dist = SquaredDistanceDoubleRef(ref xi, ref Unsafe.Add(ref cRef, c * d), d);
                        if (dist < bestDist)
                        {
                            bestDist = dist;
                            best = c;
                        }
                    }
                    if (double.IsInfinity(bestDist))
                    {
                        for (int c = 0; c < k; c++)
                        {
                            double dist = ScaledEuclideanDoubleRef(ref xi, ref Unsafe.Add(ref cRef, c * d), d);
                            if (dist < bestDist)
                            {
                                bestDist = dist;
                                best = c;
                            }
                        }
                    }
                    Unsafe.Add(ref rRef, i) = best;
                }
                return result;
            }
            else
            {
                ref float xRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(x.AsSpan()));
                ref float cRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(centers.AsSpan()));
                ref float rRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                for (int i = 0; i < n; i++)
                {
                    ref float xi = ref Unsafe.Add(ref xRef, i * d);
                    int best = 0;
                    float bestDist = float.PositiveInfinity;
                    for (int c = 0; c < k; c++)
                    {
                        float dist = SquaredDistanceFloatRef(ref xi, ref Unsafe.Add(ref cRef, c * d), d);
                        if (dist < bestDist)
                        {
                            bestDist = dist;
                            best = c;
                        }
                    }
                    if (float.IsInfinity(bestDist))
                    {
                        for (int c = 0; c < k; c++)
                        {
                            float dist = ScaledEuclideanFloatRef(ref xi, ref Unsafe.Add(ref cRef, c * d), d);
                            if (dist < bestDist)
                            {
                                bestDist = dist;
                                best = c;
                            }
                        }
                    }
                    Unsafe.Add(ref rRef, i) = best;
                }
                return result;
            }
        }

        return ClusteringTensorOps.FromIntArray<T>(ClusteringTensorOps.NearestCenters(distanceMetric, x, centers));
    }

    private static double ScaledEuclideanDoubleRef(ref double aRef, ref double bRef, int len)
    {
        double scale = 0.0;
        for (int j = 0; j < len; j++)
        {
            double diff = Unsafe.Add(ref aRef, j) - Unsafe.Add(ref bRef, j);
            if (double.IsNaN(diff)) return double.NaN;
            double ad = Math.Abs(diff);
            if (ad > scale) scale = ad;
        }
        if (scale == 0.0) return 0.0;
        if (double.IsInfinity(scale)) return double.PositiveInfinity;
        double sum = 0.0;
        for (int j = 0; j < len; j++)
        {
            double u = (Unsafe.Add(ref aRef, j) - Unsafe.Add(ref bRef, j)) / scale;
            sum += u * u;
        }
        return scale * Math.Sqrt(sum);
    }

    private static float ScaledEuclideanFloatRef(ref float aRef, ref float bRef, int len)
    {
        float scale = 0.0f;
        for (int j = 0; j < len; j++)
        {
            float diff = Unsafe.Add(ref aRef, j) - Unsafe.Add(ref bRef, j);
            if (float.IsNaN(diff)) return float.NaN;
            float ad = Math.Abs(diff);
            if (ad > scale) scale = ad;
        }
        if (scale == 0.0f) return 0.0f;
        if (float.IsInfinity(scale)) return float.PositiveInfinity;
        double sum = 0.0;
        for (int j = 0; j < len; j++)
        {
            float u = (Unsafe.Add(ref aRef, j) - Unsafe.Add(ref bRef, j)) / scale;
            sum += u * u;
        }
        return scale * (float)Math.Sqrt(sum);
    }

    private static bool CanUseDirectEuclideanHostPath(IDistanceMetric<T> metric)
        => (typeof(T) == typeof(double) || typeof(T) == typeof(float))
            && metric.GetType() == typeof(EuclideanDistance<T>)
            && AiDotNetEngine.Current.GetType() == typeof(CpuEngine)
            && !GraphMode.IsActive
            && GradientTape<T>.Current is null;

    private new T ComputeInertia(Matrix<T> x, Vector<T> labels, Matrix<T> centers)
    {
        // Squared distance of every sample to its assigned center (labels outside the centers are skipped)
        var distanceMetric = _options.DistanceMetric ?? new EuclideanDistance<T>();
        var distances = ClusteringTensorOps.AssignedDistances(distanceMetric, x, labels, centers);
        return Engine.DotProduct(distances, distances);
    }

    private Matrix<T> ComputeDistancesToCenters(Matrix<T> x, Matrix<T> centers)
    {
        var distanceMetric = _options.DistanceMetric ?? new EuclideanDistance<T>();
        return distanceMetric.ComputePairwise(x, centers);
    }

    private void ValidateInputData(Matrix<T> x)
    {
        if (x.Rows < _options.NumClusters)
        {
            throw new ArgumentException(
                $"Number of samples ({x.Rows}) must be at least the number of clusters ({_options.NumClusters}).");
        }
    }

    private void ValidatePredictInput(Matrix<T> x)
    {
        if (ClusterCenters is not null && x.Columns != ClusterCenters.Columns)
        {
            throw new ArgumentException(
                $"Input columns ({x.Columns}) must match training data columns ({ClusterCenters.Columns}).");
        }
    }
}
