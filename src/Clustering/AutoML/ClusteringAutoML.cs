using AiDotNet.Clustering.Base;
using AiDotNet.Attributes;
using AiDotNet.AutoML;
using AiDotNet.Clustering.AutoK;
using AiDotNet.Clustering.Density;
using AiDotNet.Clustering.Evaluation;
using AiDotNet.Clustering.Interfaces;
using AiDotNet.Clustering.Options;
using AiDotNet.Clustering.Partitioning;
using AiDotNet.Clustering.Probabilistic;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Tensors.Helpers;

namespace AiDotNet.Clustering.AutoML;

/// <summary>
/// Automatic machine learning for clustering - selects best algorithm and parameters.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// ClusteringAutoML provides automatic selection of clustering algorithms
/// and hyperparameters. It evaluates multiple algorithms with various
/// configurations and returns the best performing model.
/// </para>
/// <para><b>For Beginners:</b> AutoML takes the guesswork out of clustering.
///
/// Instead of manually trying:
/// - Different algorithms (KMeans, DBSCAN, etc.)
/// - Different parameters (K values, epsilon, etc.)
/// - Evaluating results yourself
///
/// AutoML does it all automatically:
/// 1. Tries multiple algorithms
/// 2. Searches parameter spaces
/// 3. Evaluates with multiple metrics
/// 4. Returns the best solution
///
/// Just provide your data and AutoML finds the best clustering!
/// </para>
/// </remarks>
/// <example>
/// <code>
/// var dataMatrix = new Matrix&lt;double&gt;(new double[,] { { 1.0, 2.0 }, { 3.0, 4.0 }, { 5.0, 6.0 }, { 7.0, 8.0 } });
/// var options = new ClusteringAutoMLOptions();
/// var clusteringAutoML = new ClusteringAutoML&lt;double&gt;(options);
/// var result = clusteringAutoML.Fit(dataMatrix);
/// var bestModel = result.BestResult;
/// </code>
/// </example>
[ComponentType(ComponentType.Optimizer)]
[PipelineStage(PipelineStage.Training)]
public class ClusteringAutoML<T> : UnsupervisedAutoMLBase<T>
{
    private readonly ClusteringAutoMLOptions _options;
    private readonly ClusteringEvaluator<T> _evaluator;

    /// <summary>
    /// Initializes a new ClusteringAutoML instance.
    /// </summary>
    /// <param name="options">AutoML configuration options.</param>
    public ClusteringAutoML(ClusteringAutoMLOptions? options = null)
    {
        _options = options ?? new ClusteringAutoMLOptions();
        _evaluator = new ClusteringEvaluator<T>();
        // NumOps available from base class
    }

    /// <summary>
    /// Runs automatic clustering algorithm and parameter selection.
    /// </summary>
    /// <param name="data">The data matrix to cluster.</param>
    /// <returns>The best clustering result found.</returns>
    public ClusteringAutoMLResult<T> Fit(Matrix<T> data)
    {
        var kRange = _options.KRange.Distinct().OrderBy(k => k).ToArray();
        if ((_options.TryKMeans || _options.TryGaussianMixture || _options.TryFuzzyCMeans || _options.TryAutoK) && (kRange.Length == 0 || kRange[0] < 1))
        {
            throw new ArgumentException("KRange needs at least one number of clusters, all of them 1 or more.");
        }

        var rand = FitSeed.Start(_options.RandomSeed, out int seed);
        var trials = Trials(data, kRange, seed, rand).ToList();
        var allResults = new List<ClusteringTrialResult<T>>();
        var warnings = new List<string>();
        BestScore = double.NaN;
        TrialsEvaluated = 0;
        var watch = System.Diagnostics.Stopwatch.StartNew();
        foreach (var (name, parameters, model) in trials)
        {
            if (TrialsEvaluated >= MaxTrials || watch.Elapsed >= TimeLimit)
            {
                string limit = TrialsEvaluated >= MaxTrials ? $"{nameof(MaxTrials)} ({MaxTrials})" : $"{nameof(TimeLimit)} ({TimeLimit})";
                warnings.Add($"{limit} ended the search after {TrialsEvaluated} of {trials.Count} trials.");
                break;
            }

            TrialsEvaluated++;
            string description = $"{name} ({string.Join(", ", parameters.Select(parameter => $"{parameter.Key}={parameter.Value}"))})";
            try
            {
                var labels = model.FitPredict(data);
                var evaluation = _evaluator.EvaluateAll(data, labels);
                if (name is "XMeans" or "GMeans") parameters["FinalClusters"] = evaluation.NumClusters;
                if (evaluation.NumClusters < 2) warnings.Add($"{description}: {evaluation.NumClusters} clusters, so there is nothing to compare.");
                else allResults.Add(new ClusteringTrialResult<T> { AlgorithmName = name, Parameters = parameters, Labels = labels, Evaluation = evaluation });
            }
            catch (Exception error) when (error is not OutOfMemoryException)
            {
                warnings.Add($"{description}: {error.Message}");
            }
        }

        // The metrics leave noise out, so a clustering that calls nearly everything noise would win. For the ranking, the noise is a
        // cluster of its own, as in scikit-learn.
        var scores = _evaluator.RankScores(allResults.Select(result => WithNoiseAsCluster(data, result)).ToList());
        for (int i = 0; i < allResults.Count; i++) allResults[i].CompositeScore = scores[i];

        // Rank results by composite score
        var rankedResults = allResults.OrderByDescending(r => r.CompositeScore).ToList();
        var bestResult = rankedResults.FirstOrDefault();
        if (bestResult is not null && bestResult.Evaluation.InternalMetrics.TryGetValue(PrimaryMetric, out double best)) BestScore = best;

        return new ClusteringAutoMLResult<T>
        {
            BestResult = bestResult,
            AllTrials = rankedResults,
            Warnings = warnings,
            TotalTrials = TrialsEvaluated,
            SuccessfulTrials = rankedResults.Count
        };
    }

    private Dictionary<string, double> WithNoiseAsCluster(Matrix<T> data, ClusteringTrialResult<T> result)
    {
        var labels = ClusteringTensorOps.ToIntArray(result.Labels);
        if (labels.All(label => label >= 0)) return result.Evaluation.InternalMetrics;
        int noise = labels.Max() + 1;
        return _evaluator.EvaluateInternal(data, ClusteringTensorOps.FromIntArray<T>(labels.Select(label => label < 0 ? noise : label).ToArray()));
    }

    private IEnumerable<(string Name, Dictionary<string, object> Parameters, IClustering<T> Model)> Trials(
        Matrix<T> data, int[] kRange, int seed, Random rand)
    {
        int iterations = _options.MaxIterationsPerTrial;
        if (_options.TryKMeans)
        {
            foreach (int k in kRange)
            {
                yield return ("KMeans", new() { ["K"] = k }, new KMeans<T>(new KMeansOptions<T>
                {
                    NumClusters = k, MaxIterations = iterations, NumInitializations = 10, Seed = seed
                }));
            }
        }

        if (_options.TryDBSCAN)
        {
            foreach (double eps in EstimateEpsRange(data, rand))
            {
                foreach (int minPts in _options.MinPtsRange)
                {
                    yield return ("DBSCAN", new() { ["Epsilon"] = eps, ["MinPoints"] = minPts },
                        new DBSCAN<T>(new DBSCANOptions<T> { Epsilon = eps, MinPoints = minPts }));
                }
            }
        }

        if (_options.TryGaussianMixture)
        {
            foreach (int k in kRange)
            {
                yield return ("GaussianMixture", new() { ["NumComponents"] = k },
                    new GaussianMixtureModel<T>(new GMMOptions<T> { NumComponents = k, MaxIterations = iterations, Seed = seed }));
            }
        }

        if (_options.TryFuzzyCMeans)
        {
            foreach (int k in kRange)
            {
                foreach (double m in _options.FuzzinessRange)
                {
                    yield return ("FuzzyCMeans", new() { ["NumClusters"] = k, ["Fuzziness"] = m }, new FuzzyCMeans<T>(new FuzzyCMeansOptions<T>
                    {
                        NumClusters = k, Fuzziness = m, MaxIterations = iterations, Seed = seed
                    }));
                }
            }
        }

        if (_options.TryAutoK)
        {
            int most = kRange[kRange.Length - 1];
            yield return ("XMeans", new() { ["MaxClusters"] = most },
                new XMeans<T>(new XMeansOptions<T> { MaxClusters = most, MaxIterations = iterations, Seed = seed }));
            yield return ("GMeans", new() { ["MaxClusters"] = most },
                new GMeans<T>(new GMeansOptions<T> { MaxClusters = most, MaxIterations = iterations, Seed = seed }));
        }
    }

    private double[] EstimateEpsRange(Matrix<T> data, Random random)
    {
        int n = data.Rows;
        int sampleSize = Math.Min(100, n);

        // Sample distances to estimate scale
        var distances = new List<double>();

        for (int i = 0; i < sampleSize; i++)
        {
            int idx1 = random.Next(n);
            int idx2 = random.Next(n);
            if (idx1 == idx2) continue;

            double dist = ComputeDistance(data, idx1, idx2);
            if (dist > 0) distances.Add(dist);
        }

        if (distances.Count == 0)
        {
            return new[] { 0.1, 0.5, 1.0 };
        }

        distances.Sort();

        // Use percentiles to estimate eps range
        double p10 = distances[(int)(distances.Count * 0.1)];
        double p25 = distances[(int)(distances.Count * 0.25)];
        double p50 = distances[(int)(distances.Count * 0.5)];

        return new[] { p10, p25, p50 }.Distinct().ToArray();
    }

    private double ComputeDistance(Matrix<T> data, int i, int j)
    {
        return NumOps.ToDouble(VectorHelper.EuclideanDistance(data.GetRow(i), data.GetRow(j)));
    }
}

/// <summary>
/// Configuration options for ClusteringAutoML.
/// </summary>
public class ClusteringAutoMLOptions
{
    /// <summary>
    /// Range of K values to try for K-based algorithms.
    /// </summary>
    public IEnumerable<int> KRange { get; set; } = Enumerable.Range(2, 9); // 2-10

    /// <summary>
    /// Range of MinPoints values for DBSCAN.
    /// </summary>
    public IEnumerable<int> MinPtsRange { get; set; } = new[] { 3, 5, 7 };

    /// <summary>
    /// Range of fuzziness values for Fuzzy C-Means.
    /// </summary>
    public IEnumerable<double> FuzzinessRange { get; set; } = new[] { 1.5, 2.0, 2.5 };

    /// <summary>
    /// Whether to try KMeans algorithm.
    /// </summary>
    public bool TryKMeans { get; set; } = true;

    /// <summary>
    /// Whether to try DBSCAN algorithm.
    /// </summary>
    public bool TryDBSCAN { get; set; } = true;

    /// <summary>
    /// Whether to try Gaussian Mixture algorithm.
    /// </summary>
    public bool TryGaussianMixture { get; set; } = true;

    /// <summary>
    /// Whether to try Fuzzy C-Means algorithm.
    /// </summary>
    public bool TryFuzzyCMeans { get; set; } = true;

    /// <summary>
    /// Whether to try Auto-K algorithms (X-Means, G-Means).
    /// </summary>
    public bool TryAutoK { get; set; } = true;

    /// <summary>
    /// Maximum iterations per trial.
    /// </summary>
    public int MaxIterationsPerTrial { get; set; } = 100;

    /// <summary>
    /// Random seed for reproducibility.
    /// </summary>
    public int? RandomSeed { get; set; }
}

/// <summary>
/// Result from a single AutoML trial.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
public class ClusteringTrialResult<T>
{
    /// <summary>
    /// Name of the algorithm used.
    /// </summary>
    public string AlgorithmName { get; set; } = string.Empty;

    /// <summary>
    /// Parameters used for this trial.
    /// </summary>
    public Dictionary<string, object> Parameters { get; set; } = new();

    /// <summary>
    /// The cluster labels produced.
    /// </summary>
    public Vector<T> Labels { get; set; } = new Vector<T>(0);

    /// <summary>
    /// Full evaluation results.
    /// </summary>
    public ClusteringEvaluationResult Evaluation { get; set; } = new();

    /// <summary>
    /// Composite score for ranking.
    /// </summary>
    public double CompositeScore { get; set; }
}

/// <summary>
/// Complete result from ClusteringAutoML.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
public class ClusteringAutoMLResult<T>
{
    /// <summary>
    /// The best result found.
    /// </summary>
    public ClusteringTrialResult<T>? BestResult { get; set; }

    /// <summary>
    /// All successful trials, ranked by score.
    /// </summary>
    public List<ClusteringTrialResult<T>> AllTrials { get; set; } = new();

    /// <summary>
    /// Gets or sets why trials have no result: their errors, fewer than two clusters, or a limit that ended the search.
    /// </summary>
    public List<string> Warnings { get; set; } = new();

    /// <summary>
    /// Total number of trials attempted.
    /// </summary>
    public int TotalTrials { get; set; }

    /// <summary>
    /// Number of successful trials.
    /// </summary>
    public int SuccessfulTrials { get; set; }

    /// <summary>
    /// Gets a summary of the best result.
    /// </summary>
    public string GetSummary()
    {
        if (BestResult is null)
        {
            return "No successful clustering found.";
        }

        var sb = new System.Text.StringBuilder();
        sb.AppendLine($"Best Algorithm: {BestResult.AlgorithmName}");
        sb.AppendLine($"Number of Clusters: {BestResult.Evaluation.NumClusters}");
        sb.AppendLine($"Composite Score: {BestResult.CompositeScore:F4}");
        sb.AppendLine("Parameters:");
        foreach (var kvp in BestResult.Parameters)
        {
            sb.AppendLine($"  {kvp.Key}: {kvp.Value}");
        }
        sb.AppendLine("Metrics:");
        foreach (var kvp in BestResult.Evaluation.InternalMetrics)
        {
            sb.AppendLine($"  {kvp.Key}: {kvp.Value:F4}");
        }

        return sb.ToString();
    }
}
