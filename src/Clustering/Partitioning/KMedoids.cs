using AiDotNet.Attributes;
using AiDotNet.Clustering.Base;
using AiDotNet.Clustering.DistanceMetrics;
using AiDotNet.Clustering.Interfaces;
using AiDotNet.Clustering.Options;
using AiDotNet.Enums;
using AiDotNet.Interfaces;

namespace AiDotNet.Clustering.Partitioning;

/// <summary>
/// K-Medoids (PAM - Partitioning Around Medoids) clustering implementation.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// K-Medoids clusters data into k groups using medoids (actual data points)
/// as cluster centers. It minimizes the sum of dissimilarities between
/// points and their assigned medoids.
/// </para>
/// <para>
/// 1. Choose k rows as medoids (<see cref="KMedoidsOptions{T}.Init"/>)
/// 2. Swap a medoid with another row when that lowers the sum of the distances
///    (<see cref="KMedoidsOptions{T}.Algorithm"/>)
/// 3. Repeat until no swap helps
/// </para>
/// <para>
/// The results are those of the reference implementation by Schubert and Lenssen, the Python package <c>kmedoids</c>. The
/// distances between all rows are kept in memory; <see cref="CLARANS{T}"/> does without them.
/// </para>
/// <para><b>For Beginners:</b> K-Medoids is K-Means with real data points as centers.
///
/// Key benefits:
/// - More robust to outliers than K-Means
/// - Works with any distance metric
/// - Cluster centers are interpretable (they're real data points)
///
/// Example use case:
/// - Clustering customers: The medoid is a "typical" customer
/// - You can examine this customer directly
/// - With K-Means, the center might not represent any real customer
/// </para>
/// <para><b>Privacy:</b> the cluster centers are rows of the training data, and a saved file contains them.</para>
/// </remarks>
/// <example>
/// <code>
/// var dataMatrix = new Matrix&lt;double&gt;(new double[,] { { 1.0, 2.0 }, { 1.5, 1.8 }, { 5.0, 8.0 }, { 8.0, 8.0 }, { 1.0, 0.6 }, { 9.0, 11.0 } });
/// var result = new AiModelBuilder&lt;double, Matrix&lt;double&gt;, Vector&lt;double&gt;&gt;()
///     .ConfigureModel(new KMedoids&lt;double&gt;(new KMedoidsOptions&lt;double&gt;()))
///     .Build(dataMatrix);
///
/// // the cluster each training row was assigned to (Predict places rows the model has not seen)
/// var labels = result.GetClusterLabels();
/// </code>
/// </example>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.Statistical)]
[ModelTask(ModelTask.Clustering)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Matrix<>), typeof(Vector<>))]
[ResearchPaper("Finding Groups in Data: An Introduction to Cluster Analysis", "https://doi.org/10.1002/9780470316801", Year = 1990, Authors = "Leonard Kaufman, Peter J. Rousseeuw")]
public partial class KMedoids<T> : ClusteringBase<T>, ITrainingNoticeSource
{
    private readonly KMedoidsOptions<T> _options;

    /// <inheritdoc/>
    public override ModelOptions GetOptions() => _options;
    private int[]? _medoidIndices;
    private int _numIterations;
    private bool _notConverged;

    /// <summary>
    /// Initializes a new KMedoids instance.
    /// </summary>
    /// <param name="options">The KMedoids options.</param>
    public KMedoids(KMedoidsOptions<T>? options = null)
        : base(options ??= new KMedoidsOptions<T>())
    {
        _options = options;
    }

    /// <summary>
    /// Gets the indices of medoid points in the original data.
    /// </summary>
    public int[]? MedoidIndices => _medoidIndices;

    /// <summary>
    /// Gets how often the kept start went through the rows.
    /// </summary>
    public int NumIterations => _numIterations;

    IReadOnlyList<string> ITrainingNoticeSource.TrainingNotices => _notConverged
        ? new[] { $"KMedoids stopped after {_numIterations} iterations, before it was finished. Increase MaxIterations." }
        : Array.Empty<string>();

    /// <inheritdoc />
    private protected override bool ColumnsAreFeatures => !_options.PrecomputedDistances;

    /// <inheritdoc />
    public override IFullModel<T, Matrix<T>, Vector<T>> WithParameters(Vector<T> parameters)
    {
        var newInstance = (KMedoids<T>)CreateNewInstance();
        newInstance.SetParameters(parameters);
        return newInstance;
    }

    /// <inheritdoc />
    public override void Train(Matrix<T> x, Vector<T> y)
    {
        x = TrainingColumns(x);
        int n = x.Rows, k = _options.NumClusters;
        ValidateFit(x);
        var rows = HostDoubles.Of(x);
        HostDoubles.RequireFinite(rows, "Input data contains NaN or Infinity values.");
        NumFeatures = x.Columns;
        NumClusters = k;
        var random = FitSeed.Start(_options.Seed, out int seed);
        UsedSeed = seed;

        double[] distances = _options.PrecomputedDistances ? rows : ClusterRowDistances.AllPairs(x, rows, _options.DistanceMetric);
        MedoidSwaps? best = null;
        bool fixedStart = _options.InitialMedoids is not null || _options.Init == KMedoidsInit.Build;
        for (int start = 0; start < (fixedStart ? 1 : _options.NumInitializations); start++)
        {
            var swaps = new MedoidSwaps(Initialize(distances, n, k, random), n, (i, j) => distances[(long)i * n + j]);
            int iterations = Improve(ref swaps, distances, n, out bool converged);
            if (best is not null && swaps.Loss >= best.Loss) continue;
            best = swaps;
            _numIterations = iterations;
            _notConverged = !converged;
        }

        if (best is null) throw new InvalidOperationException("No start was run.");
        _medoidIndices = best.Medoids;
        Labels = ClusteringTensorOps.FromIntArray<T>(best.Nearest);
        Inertia = NumOps.FromDouble(best.Loss);

        // The algorithm's own clusters are kept: no distance rule merges them afterwards (issue #2884).
        ClusterCenters = ClusteringTensorOps.SelectRows(x, best.Medoids);
        IsTrained = true;
    }

    private void ValidateFit(Matrix<T> x)
    {
        int n = x.Rows, k = _options.NumClusters;
        if (k < 1 || k > n) throw new ArgumentException($"NumClusters must be between 1 and the number of rows ({n}), not {k}.");
        if (_options.MaxIterations < 0) throw new ArgumentException($"MaxIterations must be zero or more, not {_options.MaxIterations}.");
        if (_options.NumInitializations < 1)
        {
            throw new ArgumentException($"NumInitializations must be at least 1, not {_options.NumInitializations}.");
        }

        if (_options.PrecomputedDistances && n != x.Columns)
        {
            throw new ArgumentException($"Precomputed distances must be a square matrix, not {n}x{x.Columns}.");
        }

        if (_options.InitialMedoids is { } given
            && (given.Length != k || given.Distinct().Count() != k || given.Any(row => row < 0 || row >= n)))
        {
            throw new ArgumentException($"InitialMedoids must be {k} different rows from 0 to {n - 1}.");
        }
    }

    private int[] Initialize(double[] distances, int n, int k, Random random)
    {
        if (_options.InitialMedoids is { } given) return (int[])given.Clone();
        switch (_options.Init)
        {
            case KMedoidsInit.Build: return Build(distances, n, k);
            case KMedoidsInit.KMedoidsPlusPlus: return PlusPlus(distances, n, k, random);
            case KMedoidsInit.Random: return Sample(n, k, random);
            default: throw new ArgumentOutOfRangeException(nameof(_options.Init), _options.Init, "Unknown initialization.");
        }
    }

    /// <summary>Draws <paramref name="k"/> different numbers below <paramref name="n"/>, each set with the same chance.</summary>
    internal static int[] Sample(int n, int k, Random random)
    {
        var order = Enumerable.Range(0, n).ToArray();
        for (int i = 0; i < k; i++)
        {
            int other = random.Next(i, n);
            (order[i], order[other]) = (order[other], order[i]);
        }

        return order.Take(k).ToArray();
    }

    // Each next medoid is drawn in proportion to the squared distance to the nearest medoid so far.
    private static int[] PlusPlus(double[] distances, int n, int k, Random random)
    {
        var medoids = new List<int> { random.Next(n) };
        var nearest = new double[n];
        Array.Copy(distances, (long)medoids[0] * n, nearest, 0, n);
        while (medoids.Count < k)
        {
            double left = random.NextDouble() * nearest.Sum(distance => distance * distance);
            int next = -1;
            for (int row = 0; row < n; row++)
            {
                if (medoids.Contains(row)) continue;
                next = row; // the last row left, if all of them equal a medoid
                left -= nearest[row] * nearest[row];
                if (left < 0) break;
            }

            medoids.Add(next);
            for (int row = 0; row < n; row++) nearest[row] = Math.Min(nearest[row], distances[(long)next * n + row]);
        }

        return medoids.ToArray();
    }

    // BUILD (Kaufman and Rousseeuw 1990): the most central row, then each time the row that lowers the loss most.
    private static int[] Build(double[] distances, int n, int k)
    {
        var medoids = new List<int>();
        var nearest = Enumerable.Repeat(double.PositiveInfinity, n).ToArray();
        while (medoids.Count < k)
        {
            var losses = new double[n];
            Parallel.For(0, n, candidate =>
            {
                double loss = 0;
                for (int row = 0; row < n; row++) loss += Math.Min(nearest[row], distances[(long)candidate * n + row]);
                losses[candidate] = loss;
            });
            int best = -1;
            for (int candidate = 0; candidate < n; candidate++)
            {
                if (!medoids.Contains(candidate) && (best < 0 || losses[candidate] < losses[best])) best = candidate;
            }

            medoids.Add(best);
            for (int row = 0; row < n; row++) nearest[row] = Math.Min(nearest[row], distances[(long)best * n + row]);
        }

        return medoids.ToArray();
    }

    // Returns the number of passes over the rows.
    private int Improve(ref MedoidSwaps swaps, double[] distances, int n, out bool converged)
    {
        converged = false;
        int lastSwap = -1;
        for (int iteration = 1; iteration <= _options.MaxIterations; iteration++)
        {
            converged = _options.Algorithm switch
            {
                KMedoidsAlgorithm.FasterPAM => !SwapAnyBetter(swaps, distances, n, ref lastSwap),
                KMedoidsAlgorithm.FastPAM => !SwapBest(swaps, distances, n, eachMedoid: false),
                KMedoidsAlgorithm.PAM => !SwapBest(swaps, distances, n, eachMedoid: true),
                KMedoidsAlgorithm.Alternate => !Recenter(ref swaps, distances, n),
                _ => throw new ArgumentOutOfRangeException(nameof(_options.Algorithm), _options.Algorithm, "Unknown algorithm.")
            };
            if (converged) return iteration;

            // One medoid is the most central row after a single swap, except for Alternate and FasterPAM, which look again.
            if (swaps.Medoids.Length == 1 && _options.Algorithm != KMedoidsAlgorithm.Alternate) return iteration;
        }

        return _options.MaxIterations;
    }

    // One pass over the rows that makes every swap that helps, at once.
    private static bool SwapAnyBetter(MedoidSwaps swaps, double[] distances, int n, ref int lastSwap)
    {
        bool swapped = false;
        double before = swaps.Loss;
        var candidate = new double[n];
        for (int row = 0; row < n; row++)
        {
            if (row == lastSwap) break; // everything after it was tried with these medoids
            if (swaps.IsMedoid(row)) continue;
            Array.Copy(distances, (long)row * n, candidate, 0, n);
            var (change, medoid) = swaps.BestFor(candidate, 0);
            if (!(change < 0)) continue;
            double loss = swaps.Loss;
            swaps.Swap(medoid, row, candidate, 0);
            lastSwap = row;
            swapped = true;
            if (swaps.Loss >= loss) break; // only rounding is left
        }

        return swapped && swaps.Loss < before;
    }

    // Makes the best of all swaps. PAM tries each medoid on its own, FastPAM all of them at once; they choose the same.
    private static bool SwapBest(MedoidSwaps swaps, double[] distances, int n, bool eachMedoid)
    {
        var best = new (double Change, int Medoid)[n];
        Parallel.For(0, n, () => new double[n], (row, _, candidate) =>
        {
            if (swaps.IsMedoid(row)) return candidate;
            Array.Copy(distances, (long)row * n, candidate, 0, n);
            if (!eachMedoid)
            {
                best[row] = swaps.BestFor(candidate, 0);
                return candidate;
            }

            for (int m = 0; m < swaps.Medoids.Length; m++)
            {
                double change = swaps.ChangeOf(m, candidate, 0);
                if (change < best[row].Change) best[row] = (change, m);
            }

            return candidate;
        }, _ => { });

        int chosen = 0;
        for (int row = 1; row < n; row++)
        {
            if (best[row].Change < best[chosen].Change) chosen = row;
        }

        if (!(best[chosen].Change < 0)) return false;
        double before = swaps.Loss;
        var distancesOfChosen = new double[n];
        Array.Copy(distances, (long)chosen * n, distancesOfChosen, 0, n);
        swaps.Swap(best[chosen].Medoid, chosen, distancesOfChosen, 0);
        return swaps.Loss < before;
    }

    // Makes the most central row of each cluster its medoid, and assigns the rows again.
    private static bool Recenter(ref MedoidSwaps swaps, double[] distances, int n)
    {
        var nearest = swaps.Nearest;
        var medoids = (int[])swaps.Medoids.Clone();
        for (int m = 0; m < medoids.Length; m++)
        {
            var members = Enumerable.Range(0, n).Where(row => nearest[row] == m).ToArray();
            double Total(int center) => members.Sum(row => distances[(long)center * n + row]);
            double least = members.Length == 0 ? 0 : Total(medoids[m]);
            foreach (int member in members)
            {
                double total = Total(member);
                if (!(total < least)) continue;
                least = total;
                medoids[m] = member;
            }
        }

        var moved = new MedoidSwaps(medoids, n, (i, j) => distances[(long)i * n + j]);
        if (!(moved.Loss < swaps.Loss)) return false;
        swaps = moved;
        return true;
    }

    /// <summary>
    /// Labels each row by its nearest medoid. With precomputed distances, <paramref name="x"/> holds the distance of each new
    /// row to every training row.
    /// </summary>
    public override Vector<T> Predict(Matrix<T> x)
    {
        x = SelectedColumns(x);
        ValidateIsTrained();
        if (ClusterCenters is null || _medoidIndices is null) throw new InvalidOperationException("The model has no medoids. Train it first.");
        if (_options.PrecomputedDistances)
        {
            return ClusteringTensorOps.FromIntArray<T>(ClusteringTensorOps.ArgMinRows(
                ClusteringTensorOps.SelectColumns(Tensor<T>.FromMatrix(x), _medoidIndices).ToMatrix()));
        }

        return ClusteringTensorOps.FromIntArray<T>(
            ClusteringTensorOps.NearestCenters(_options.DistanceMetric ?? new EuclideanDistance<T>(), x, ClusterCenters));
    }

    /// <inheritdoc />
    public override Vector<T> FitPredict(Matrix<T> x)
    {
        Train(x);
        return Labels ?? throw new InvalidOperationException("Training failed to produce cluster labels.");
    }

    /// <summary>
    /// Gets the medoid points as a matrix.
    /// </summary>
    /// <param name="originalData">The original training data.</param>
    /// <returns>Matrix containing medoid points.</returns>
    public Matrix<T> GetMedoids(Matrix<T> originalData)
    {
        ValidateIsTrained();

        if (_medoidIndices is null || _medoidIndices.Length == 0)
        {
            return new Matrix<T>(0, originalData.Columns);
        }

        return ClusteringTensorOps.SelectRows(originalData, _medoidIndices);
    }
}
