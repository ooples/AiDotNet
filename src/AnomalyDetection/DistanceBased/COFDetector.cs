using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.AnomalyDetection.DistanceBased;

/// <summary>
/// Detects anomalies using Connectivity-Based Outlier Factor (COF).
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> COF improves on LOF by considering the connectivity pattern
/// of a point's neighborhood. It detects outliers that are connected differently
/// from their neighbors (e.g., points in low-density corridors).
/// </para>
/// <para>
/// The chain through the neighbours follows the paper: each step adds the neighbour closest to any point already in
/// the chain. PyOD's COF walks the neighbours in order of their distance to the point instead; set greedyPath to false for that.
/// </para>
/// <para>
/// Reference: Tang, J., et al. (2002). "Enhancing Effectiveness of Outlier Detections for Low Density Patterns." PAKDD.
/// </para>
/// <para>
/// <b>Saved files contain the training rows:</b> new rows are compared with them, so the detector cannot score without
/// them. Do not share a saved detector when its training data is private.
/// </para>
/// </remarks>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.Statistical)]
[ModelTask(ModelTask.AnomalyDetection)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Matrix<>), typeof(Vector<>))]
[ResearchPaper("Connectivity-Based Outlier Factor", "https://dl.acm.org/doi/10.1145/775047.775149")]
public partial class COFDetector<T> : AnomalyDetectorBase<T>
{
    // Version 1: a point whose neighbours are all duplicates scores the largest finite value, not 1.
    private protected override int ScoringVersion => 1;

    private protected override bool ReadsOldFilesByName => true;

    /// <inheritdoc/>
    private protected override bool CanLoad(int savedVersion) => true;

    /// <inheritdoc/>
    /// <remarks>Only the score of a point whose neighbours are all duplicates changed since.</remarks>
    private protected override void AdoptOldFile(int savedVersion)
    {
        var saved = _chainingDistances
            ?? throw new System.IO.InvalidDataException("COFDetector: the file has no chaining distances.");
        _chainDistances = AnomalyTensorOps.ToDoubles(saved.AsTensor());
        _chainingDistances = null;
        _duplicatesScoreOne = true;
        _metric = DistanceMetricType.Euclidean;
        _greedyPath = true;
        AllowForRounding();
    }

    // Not readonly: a saved detector keeps its settings
    private int _k;
    private DistanceMetricType _metric;
    private bool _greedyPath;
    [Buffer]
    private Matrix<T>? _trainingData;
    private double[]? _chainDistances;
    // The same distances in a file of version 0, null otherwise
    private Vector<T>? _chainingDistances;
    // Whether every point whose neighbours are all duplicates scores 1, as in version 0
    private bool _duplicatesScoreOne;

    /// <summary>
    /// Gets the number of neighbors used for detection.
    /// </summary>
    public int K => _k;

    /// <summary>
    /// Gets the distance between rows.
    /// </summary>
    public DistanceMetricType Metric => _metric;

    /// <summary>
    /// Gets whether the chain through the neighbours always adds the one closest to the chain, as in the paper.
    /// </summary>
    public bool GreedyPath => _greedyPath;

    /// <summary>
    /// Creates a new COF anomaly detector.
    /// </summary>
    /// <param name="k">
    /// Number of nearest neighbors. Default is 20. With fewer training rows, all the other rows are used.
    /// </param>
    /// <param name="contamination">Expected proportion of anomalies. Default is 0.1 (10%).</param>
    /// <param name="randomSeed">Random seed for reproducibility. Default is 42.</param>
    /// <param name="metric">
    /// The distance between rows. Default is Euclidean. Mahalanobis uses the covariance of the training rows.
    /// </param>
    /// <param name="greedyPath">
    /// Default is true, the paper's chain: each step adds the neighbour closest to any point already in it. False walks the
    /// neighbours in order of their distance to the point, which gives PyOD's scores.
    /// </param>
    public COFDetector(int k = 20, double contamination = 0.1, int randomSeed = 42,
        DistanceMetricType metric = DistanceMetricType.Euclidean, bool greedyPath = true)
        : base(contamination, randomSeed)
    {
        if (k < 1)
        {
            throw new ArgumentOutOfRangeException(nameof(k),
                "K must be at least 1. Recommended is 20.");
        }

        _k = k;
        _metric = RowDistances.Checked(metric);
        _greedyPath = greedyPath;
    }

    /// <inheritdoc/>
    public override void Fit(Matrix<T> X)
    {
        ValidateInput(X);
        if (X.Rows < 2)
        {
            throw new ArgumentException("COF needs at least 2 samples.", nameof(X));
        }

        // The threshold comes from leave-one-out scores: no training row is its own neighbour
        var rows = RowDistances.Create(X, _metric);
        int k = NeighborCount(X.Rows);
        var distances = rows.Nearest(rows.Fitted, k, true, out var neighbors);
        var chains = ChainDistances(rows, distances, neighbors, k);

        // A copy: changing the caller's matrix afterwards must not change the fitted model
        _trainingData = X.Clone();
        _chainDistances = chains;
        _duplicatesScoreOne = false;
        SetThresholdFromContamination(RowDistances.ToVector<T>(Factors(chains, neighbors, k, chains)));
        _isFitted = true;
    }

    /// <inheritdoc/>
    /// <remarks>
    /// Every row is scored as new data, so a training row passed back in counts itself among its neighbours.
    /// </remarks>
    public override Vector<T> ScoreAnomalies(Matrix<T> X)
    {
        EnsureFitted();
        ValidateInput(X);
        var trainingData = _trainingData ?? throw new InvalidOperationException("Model not properly fitted.");
        var trainingChains = _chainDistances ?? throw new InvalidOperationException("Model not properly fitted.");
        var rows = RowDistances.Create(trainingData, _metric);
        int k = NeighborCount(trainingData.Rows);
        var distances = rows.Nearest(rows.Prepare(X), k, false, out var neighbors);
        return RowDistances.ToVector<T>(Factors(ChainDistances(rows, distances, neighbors, k), neighbors, k, trainingChains));
    }

    private int NeighborCount(int trainingRows) => Math.Min(_k, trainingRows - 1);

    // COF: the chaining distance of a point over the mean of its neighbours'.
    private double[] Factors(double[] chains, int[] neighbors, int k, double[] trainingChains)
    {
        var factors = new double[chains.Length];
        for (int i = 0; i < factors.Length; i++)
        {
            double mean = 0.0;
            for (int j = 0; j < k; j++)
            {
                mean += trainingChains[neighbors[i * k + j]];
            }

            mean /= k;

            // Neighbours that are all duplicates have distance 0: a duplicate itself is as connected as they are, and
            // a point away from them is infinitely less connected
            factors[i] = mean > 0.0 ? chains[i] / mean : (chains[i] > 0.0 && !_duplicatesScoreOne ? double.PositiveInfinity : 1.0);
        }

        return factors;
    }

    // Average chaining distance of every row over its k neighbours (Tang et al. 2002, definitions 1 to 4). The chain
    // starts at the row. Each step adds the remaining neighbour closest to any point already in the chain, and step s
    // costs that distance with weight 2 (k - s) / (k (k + 1)).
    private double[] ChainDistances(RowDistances rows, double[] distances, int[] neighbors, int k)
    {
        int m = distances.Length / k;
        var chains = new double[m];
        CpuParallelSettings.ParallelForOrSerial(0, m, (long)m * k * k * rows.Columns, i =>
        {
            var edges = new double[k];
            Array.Copy(distances, i * k, edges, 0, k);
            var used = new bool[k];
            double sum = 0.0;
            for (int s = 0; s < k; s++)
            {
                int next = s;
                if (_greedyPath)
                {
                    next = Array.IndexOf(used, false);
                    for (int j = next + 1; j < k; j++)
                    {
                        if (!used[j] && edges[j] < edges[next]) next = j;
                    }
                }

                used[next] = true;
                sum += (k - s) * edges[next];
                for (int j = 0; j < k; j++)
                {
                    if (!used[j])
                    {
                        edges[j] = Math.Min(edges[j], rows.Between(neighbors[i * k + j], neighbors[i * k + next]));
                    }
                }
            }

            chains[i] = 2.0 * sum / ((double)k * (k + 1));
        });

        return chains;
    }
}
