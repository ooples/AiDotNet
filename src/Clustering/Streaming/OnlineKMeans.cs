using AiDotNet.Attributes;
using AiDotNet.Clustering.Base;
using AiDotNet.Clustering.DistanceMetrics;
using AiDotNet.Clustering.Interfaces;
using AiDotNet.Clustering.Options;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.Tensors.Helpers;

namespace AiDotNet.Clustering.Streaming;

/// <summary>
/// Online K-Means clustering for streaming data.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// Online K-Means processes data points one at a time, updating cluster
/// centers incrementally. This is suitable for streaming data or when
/// memory is limited.
/// </para>
/// <para>
/// Algorithm:
/// 1. Initialize K cluster centers
/// 2. For each incoming point:
///    a. Find the nearest cluster center
///    b. Move that center slightly toward the point
///    c. Update cluster assignment
/// 3. Optionally decay learning rate over time
/// </para>
/// <para><b>For Beginners:</b> Online K-Means learns continuously.
///
/// Think of it like learning a new skill:
/// - Each example you see teaches you a little bit
/// - You don't need to remember every example
/// - Your understanding improves over time
///
/// The learning rate is like "how much you learn from each example":
/// - High: Quick learner, but might forget old lessons
/// - Low: Slow learner, but very stable knowledge
///
/// Use cases:
/// - Real-time sensor data
/// - Social media streams
/// - Financial market data
/// - Any data that arrives continuously
/// </para>
/// </remarks>
/// <example>
/// <code>
/// var dataMatrix = new Matrix&lt;double&gt;(new double[,] { { 1.0, 2.0 }, { 1.5, 1.8 }, { 5.0, 8.0 }, { 8.0, 8.0 }, { 1.0, 0.6 }, { 9.0, 11.0 } });
/// var result = new AiModelBuilder&lt;double, Matrix&lt;double&gt;, Vector&lt;double&gt;&gt;()
///     .ConfigureModel(new OnlineKMeans&lt;double&gt;(new OnlineKMeansOptions&lt;double&gt;()))
///     .Build(dataMatrix);
///
/// // the cluster each training row was assigned to (Predict places rows the model has not seen)
/// var labels = result.GetClusterLabels();
/// </code>
/// </example>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.Statistical)]
[ModelTask(ModelTask.Clustering)]
[ModelComplexity(ModelComplexity.Low)]
[ModelInput(typeof(Matrix<>), typeof(Vector<>))]
[ResearchPaper("Mini-Batch K-Means Clustering", "https://www.eecs.tufts.edu/~dsculley/papers/fastkmeans.pdf")]
public partial class OnlineKMeans<T> : ClusteringBase<T>, IPartialFitModel<Matrix<T>>
{
    private readonly OnlineKMeansOptions<T> _options;

    /// <inheritdoc/>
    public override ModelOptions GetOptions() => _options;

    private protected override bool UsesDistanceMetric => false;
    private Matrix<T> _centers = new Matrix<T>(0, 0);
    private int[] _clusterCounts = Array.Empty<int>();
    private long _totalPointsSeen;

    /// <summary>
    /// Initializes a new Online K-Means instance.
    /// </summary>
    /// <param name="options">The Online K-Means options.</param>
    public OnlineKMeans(OnlineKMeansOptions<T>? options = null)
        : base(options ??= new OnlineKMeansOptions<T>())
    {
        _options = options;
    }

    /// <summary>
    /// Gets the total number of points seen during training.
    /// </summary>
    public long TotalPointsSeen => _totalPointsSeen;

    /// <summary>
    /// Gets the current learning rate.
    /// </summary>
    public double CurrentLearningRate { get; private set; }

    /// <inheritdoc />
    public override IFullModel<T, Matrix<T>, Vector<T>> WithParameters(Vector<T> parameters)
    {
        var newInstance = (OnlineKMeans<T>)CreateNewInstance();
        newInstance.SetParameters(parameters);
        return newInstance;
    }

    /// <inheritdoc />
    public override void Train(Matrix<T> x, Vector<T> y) => Fit(x, Math.Max(1, _options.MaxIterations));

    /// <summary>
    /// Moves the centers by each new row, in the order given. The first call chooses the centers from its rows.
    /// </summary>
    /// <param name="x">The new rows. The first call needs at least one.</param>
    /// <remarks>
    /// Unlike Train, it goes through the rows once, also with a higher MaxIterations. The labels are those of the new rows.
    /// </remarks>
    public void PartialFit(Matrix<T> x)
    {
        // A changed feature selection discards the fit, and the old centers with it.
        if (_centers.Rows == 0 || !IsTrained)
        {
            Fit(x, 1);
            return;
        }

        if (SelectedColumns(x).Columns != _centers.Columns)
        {
            throw new ArgumentException($"The model has {_centers.Columns} columns, the new rows {x.Columns}.", nameof(x));
        }

        HostDoubles.RequireFinite(HostDoubles.Of(x), "Input data contains NaN or Infinity values.");
        x = TrainingColumns(x, continues: true);
        for (int i = 0; i < x.Rows; i++) AddPoint(x.GetRow(i));
        FinishFit(x);
    }

    private void Fit(Matrix<T> x, int numPasses)
    {
        if (x.Rows == 0) throw new ArgumentException("Online k-means needs at least one row to choose its centers.", nameof(x));
        x = TrainingColumns(x);
        HostDoubles.RequireFinite(HostDoubles.Of(x), "Input data contains NaN or Infinity values.");
        ValidateOptions();
        int n = x.Rows;
        int d = x.Columns;
        int k = _options.NumClusters;
        NumFeatures = d;
        NumClusters = k;

        var rand = FitSeed.Start(_options.Seed, out int seed);
        UsedSeed = seed;

        // Train fits from scratch like every other model (PartialFit is the warm-start path): fresh centers,
        // fresh per-center counts and a fresh point counter.
        _totalPointsSeen = 0;
        InitializeCenters(x, k, d, rand);

        CurrentLearningRate = _options.LearningRate ?? 1.0;

        for (int pass = 0; pass < numPasses; pass++)
        {
            // Process each point: every update changes the centers the next point is compared with
            for (int i = 0; i < n; i++)
            {
                var point = x.GetRow(i);

                // Find nearest center
                int nearest = FindNearestCenter(point, k);

                // Update center
                Absorb(point, nearest);
            }
        }

        FinishFit(x);
    }

    private void ValidateOptions()
    {
        if (_options.NumClusters < 1) throw new ArgumentException($"NumClusters must be at least 1, not {_options.NumClusters}.");
        if (_options.LearningRate is { } rate && !(rate > 0 && rate <= 1))
        {
            throw new ArgumentException($"LearningRate must be above 0 and at most 1, not {rate}.");
        }

        if (!(_options.MinLearningRate >= 0)) throw new ArgumentException($"MinLearningRate must be zero or more, not {_options.MinLearningRate}.");
    }

    private void FinishFit(Matrix<T> x)
    {
        // Set results — clone internal centers to base class property (avoid aliasing)
        ClusterCenters = _centers.Clone();

        // A point's label is its nearest final center (as Predict gives it), not the center it was moved to during
        // the last pass: later updates in that pass can move centers past it
        var labels = ClusteringTensorOps.ArgMinRows(ClusteringTensorOps.SquaredDistances(x, _centers));
        Labels = ClusteringTensorOps.FromIntArray<T>(labels);

        // The algorithm's own clusters are kept: no distance rule merges them afterwards (issue #2884).
        IsTrained = true;
    }

    private void InitializeCenters(Matrix<T> x, int k, int d, Random rand)
    {
        _clusterCounts = new int[k];

        // K-Means++ initialization: select well-separated initial centers
        // First center: random data point
        var chosen = new int[k];
        chosen[0] = rand.Next(x.Rows);

        // Subsequent centers: choose proportional to squared distance from nearest existing center
        Vector<T>? distances = null;
        for (int c = 1; c < k; c++)
        {
            var toLast = ClusteringTensorOps.SquaredDistancesToPoint(x.GetRow(chosen[c - 1]), x);
            distances = distances is null ? toLast : Engine.Min(distances, toLast);
            chosen[c] = ClusteringTensorOps.SampleProportional(distances, rand);
        }

        _centers = k > 0 ? ClusteringTensorOps.SelectRows(x, chosen) : new Matrix<T>(0, d);
    }

    private int FindNearestCenter(Vector<T> point, int k)
    {
        var centers = _centers.Rows == k ? _centers : _centers.GetSubMatrix(0, 0, k, _centers.Columns);
        return ClusteringTensorOps.ArgMin(ClusteringTensorOps.SquaredDistancesToPoint(point, centers));
    }

    /// <summary>
    /// Moves the nearest center toward the point and updates the counters: the per-center rate 1/v[c] of
    /// Sculley's mini-batch k-means by default, or the configured fixed (optionally decaying) rate.
    /// </summary>
    private void Absorb(Vector<T> point, int clusterIdx)
    {
        _totalPointsSeen++;

        // Saturate rather than wrap: past int.MaxValue points the rate 1/v[c] stays at about 4.7e-10 (the running
        // mean barely moves either way), where a wrapped negative count would push the center away from the data.
        // The counter stays an int so checkpoints written with it keep loading.
        if (_clusterCounts[clusterIdx] < int.MaxValue)
        {
            _clusterCounts[clusterIdx]++;
        }

        if (_options.LearningRate is double fixedRate)
        {
            UpdateCenter(point, clusterIdx, CurrentLearningRate);
            if (_options.DecayLearningRate)
            {
                CurrentLearningRate = Math.Max(
                    _options.MinLearningRate,
                    fixedRate / (1 + _totalPointsSeen * 0.0001));
            }
        }
        else
        {
            CurrentLearningRate = 1.0 / _clusterCounts[clusterIdx];
            UpdateCenter(point, clusterIdx, CurrentLearningRate);
        }
    }

    private void UpdateCenter(Vector<T> point, int clusterIdx, double rate)
    {
        // center += lr * (point - center)
        T lr = NumOps.FromDouble(rate);
        var center = _centers.GetRow(clusterIdx);
        Engine.SetRow(_centers, clusterIdx, Engine.Add(center, Engine.Multiply(Engine.Subtract(point, center), lr)));
    }

    /// <summary>
    /// Processes a single data point (true online/streaming mode).
    /// </summary>
    /// <param name="point">The data point to process.</param>
    /// <returns>The cluster assignment for this point.</returns>
    public int PartialFit(Vector<T> point)
    {
        // A changed feature selection discards the fit, and the old centers with it.
        if (_centers.Rows == 0 || !IsTrained)
        {
            throw new InvalidOperationException("Model must be initialized before calling PartialFit. " +
                "Call Train with initial data first, or use InitializeWithRandom.");
        }

        int nearest = AddPoint(TrainingColumns(ClusteringTensorOps.TileRow(point, 1).ToMatrix(), continues: true).GetRow(0));
        ClusterCenters = _centers.Clone();
        return nearest;
    }

    private int AddPoint(Vector<T> point)
    {
        if (_totalPointsSeen == 0 && _options.LearningRate is double rate)
        {
            CurrentLearningRate = rate;
        }

        int nearest = FindNearestCenter(point, NumClusters);
        Absorb(point, nearest);
        return nearest;
    }

    /// <summary>
    /// Initializes centers randomly for streaming mode.
    /// </summary>
    /// <param name="numFeatures">Number of features in the data.</param>
    /// <param name="minValues">Minimum values for each feature.</param>
    /// <param name="maxValues">Maximum values for each feature.</param>
    public void InitializeWithRandom(int numFeatures, T[]? minValues = null, T[]? maxValues = null)
    {
        ValidateOptions();
        int k = _options.NumClusters;
        if (minValues is not null) minValues = SelectedColumns(new Vector<T>(minValues)).ToArray();
        if (maxValues is not null) maxValues = SelectedColumns(new Vector<T>(maxValues)).ToArray();
        int d = TrainingColumns(new Matrix<T>(0, numFeatures)).Columns;
        NumClusters = k;

        _centers = new Matrix<T>(k, d);
        _clusterCounts = new int[k];
        _totalPointsSeen = 0;

        var rand = FitSeed.Start(_options.Seed, out int seed);
        UsedSeed = seed;

        for (int c = 0; c < k; c++)
        {
            for (int j = 0; j < d; j++)
            {
                T min = minValues is not null ? minValues[j] : NumOps.Zero;
                T max = maxValues is not null ? maxValues[j] : NumOps.One;
                T range = NumOps.Subtract(max, min);
                _centers[c, j] = NumOps.Add(min, NumOps.Multiply(NumOps.FromDouble(rand.NextDouble()), range));
            }
        }

        ClusterCenters = _centers.Clone();
        Labels = null;

        IsTrained = true;
    }

    /// <inheritdoc />
    public override Vector<T> Predict(Matrix<T> x)
    {
        x = SelectedColumns(x);
        ValidateIsTrained();

        int n = x.Rows;
        int k = NumClusters;
        if (n == 0 || k == 0)
        {
            return new Vector<T>(n);
        }

        var centers = _centers.Rows == k ? _centers : _centers.GetSubMatrix(0, 0, k, _centers.Columns);
        return ClusteringTensorOps.FromIntArray<T>(
            ClusteringTensorOps.ArgMinRows(ClusteringTensorOps.SquaredDistances(x, centers)));
    }

    /// <inheritdoc />
    public override Vector<T> FitPredict(Matrix<T> x)
    {
        Train(x);
        if (Labels is null)
        {
            throw new InvalidOperationException("Train did not produce labels. This indicates a bug in the training implementation.");
        }
        return Labels;
    }
}
