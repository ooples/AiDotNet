using AiDotNet.Clustering.Base;
using AiDotNet.Attributes;
using AiDotNet.Clustering.Interfaces;
using AiDotNet.Enums;

namespace AiDotNet.Clustering.Evaluation;

/// <summary>
/// Comprehensive evaluator for clustering results.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// ClusteringEvaluator provides a unified interface to compute multiple
/// cluster validity indices and metrics. It supports both internal metrics
/// (using only the data) and external metrics (comparing to ground truth).
/// </para>
/// <para><b>For Beginners:</b> This is your "one-stop shop" for evaluating clusters.
///
/// Instead of calling each metric separately:
/// - Create a ClusteringEvaluator
/// - Call EvaluateAll() to get all metrics at once
/// - Compare different clusterings easily
///
/// The evaluator handles:
/// - Internal validity: How well-structured are the clusters?
/// - External validity: How well do clusters match known labels?
/// - Model selection: Which K is best? Which algorithm works best?
///
/// Use this when:
/// - Comparing different clustering algorithms
/// - Tuning parameters (like number of clusters)
/// - Validating clustering results
/// </para>
/// </remarks>
[ComponentType(ComponentType.Evaluator)]
[PipelineStage(PipelineStage.Evaluation)]
public class ClusteringEvaluator<T>
{
    private readonly INumericOperations<T> _numOps;
    private readonly List<IClusterMetric<T>> _internalMetrics;
    private readonly List<IExternalClusterMetric<T>> _externalMetrics;
    private readonly Dictionary<string, Exception> _failures = new(StringComparer.Ordinal);

    /// <summary>The metrics that threw, by name. Their value is NaN.</summary>
    internal IReadOnlyDictionary<string, Exception> Failures => _failures;

    /// <summary>
    /// Initializes a new ClusteringEvaluator with default metrics.
    /// </summary>
    public ClusteringEvaluator()
    {
        _numOps = MathHelper.GetNumericOperations<T>();
        _internalMetrics = new List<IClusterMetric<T>>
        {
            new SilhouetteScore<T>(),
            new DaviesBouldinIndex<T>(),
            new CalinskiHarabaszIndex<T>(),
            new DunnIndex<T>(),
            new ConnectivityIndex<T>()
        };

        _externalMetrics = new List<IExternalClusterMetric<T>>
        {
            new AdjustedRandIndex<T>(),
            new NormalizedMutualInformation<T>(),
            new VMeasure<T>(),
            new FowlkesMallowsIndex<T>()
        };
    }

    /// <summary>
    /// Adds a custom internal metric to the evaluator.
    /// </summary>
    /// <param name="metric">The metric to add.</param>
    public void AddInternalMetric(IClusterMetric<T> metric)
    {
        _internalMetrics.Add(metric);
    }

    /// <summary>
    /// Adds a custom external metric to the evaluator.
    /// </summary>
    /// <param name="metric">The metric to add.</param>
    public void AddExternalMetric(IExternalClusterMetric<T> metric)
    {
        _externalMetrics.Add(metric);
    }

    /// <summary>
    /// Evaluates all internal metrics for a clustering result.
    /// </summary>
    /// <param name="data">The data matrix.</param>
    /// <param name="labels">The cluster assignments.</param>
    /// <returns>Dictionary of metric name to value.</returns>
    public Dictionary<string, double> EvaluateInternal(Matrix<T> data, Vector<T> labels)
    {
        var results = new Dictionary<string, double>();
        foreach (var metric in _internalMetrics) results[metric.Name] = ValueOf(metric.Name, () => metric.Compute(data, labels));
        return results;
    }

    /// <summary>
    /// Evaluates all external metrics for a clustering result.
    /// </summary>
    /// <param name="trueLabels">The ground truth labels.</param>
    /// <param name="predictedLabels">The predicted cluster assignments.</param>
    /// <returns>Dictionary of metric name to value.</returns>
    public Dictionary<string, double> EvaluateExternal(Vector<T> trueLabels, Vector<T> predictedLabels)
    {
        var results = new Dictionary<string, double>();
        foreach (var metric in _externalMetrics)
        {
            results[GetMetricName(metric)] = ValueOf(GetMetricName(metric), () => metric.Compute(trueLabels, predictedLabels));
        }

        return results;
    }

    /// <summary>
    /// Evaluates all metrics for a clustering result.
    /// </summary>
    /// <param name="data">The data matrix.</param>
    /// <param name="predictedLabels">The predicted cluster assignments.</param>
    /// <param name="trueLabels">Optional ground truth labels for external metrics.</param>
    /// <returns>Complete evaluation results.</returns>
    public ClusteringEvaluationResult EvaluateAll(Matrix<T> data, Vector<T> predictedLabels, Vector<T>? trueLabels = null)
    {
        var result = new ClusteringEvaluationResult
        {
            InternalMetrics = EvaluateInternal(data, predictedLabels)
        };

        if (trueLabels is not null)
        {
            result.ExternalMetrics = EvaluateExternal(trueLabels, predictedLabels);
        }

        // Compute summary statistics
        result.NumClusters = CountUniqueClusters(predictedLabels);
        result.NumPoints = predictedLabels.Length;
        result.ClusterSizes = ComputeClusterSizes(predictedLabels);

        return result;
    }

    /// <summary>
    /// Compares multiple clustering results and ranks them.
    /// </summary>
    /// <param name="data">The data matrix.</param>
    /// <param name="labelsList">List of different clustering label assignments.</param>
    /// <param name="algorithmNames">Optional names for each algorithm.</param>
    /// <returns>Ranked comparison results.</returns>
    public List<ClusteringComparisonResult> CompareClusterings(
        Matrix<T> data,
        List<Vector<T>> labelsList,
        List<string>? algorithmNames = null)
    {
        var results = new List<ClusteringComparisonResult>();

        for (int i = 0; i < labelsList.Count; i++)
        {
            var labels = labelsList[i];
            var eval = EvaluateAll(data, labels);

            var comparison = new ClusteringComparisonResult
            {
                AlgorithmName = algorithmNames?[i] ?? $"Algorithm {i + 1}",
                NumClusters = eval.NumClusters,
                Evaluation = eval
            };

            results.Add(comparison);
        }

        var scores = RankScores(results.Select(result => result.Evaluation.InternalMetrics).ToList());
        for (int i = 0; i < results.Count; i++) results[i].CompositeScore = scores[i];

        // Rank by composite score
        return results.OrderByDescending(r => r.CompositeScore).ToList();
    }

    /// <summary>
    /// Finds the optimal number of clusters using multiple criteria.
    /// </summary>
    /// <param name="data">The data matrix.</param>
    /// <param name="clusteringFunction">Function that takes K and returns labels.</param>
    /// <param name="kRange">Range of K values to test.</param>
    /// <returns>Analysis results for each K.</returns>
    public OptimalKAnalysis FindOptimalK(
        Matrix<T> data,
        Func<int, Vector<T>> clusteringFunction,
        (int min, int max) kRange)
    {
        var analysis = new OptimalKAnalysis
        {
            KRange = kRange,
            Results = new Dictionary<int, Dictionary<string, double>>(),
            Recommendations = new Dictionary<string, int>()
        };

        if (kRange.min < 1 || kRange.max < kRange.min)
        {
            throw new ArgumentException($"The range {kRange.min} to {kRange.max} is not a valid range of cluster numbers.", nameof(kRange));
        }

        // The metrics compare clusters, so one cluster has values but cannot be recommended.
        var candidates = new List<int>();
        for (int k = kRange.min; k <= kRange.max; k++)
        {
            var labels = clusteringFunction(k);
            analysis.Results[k] = EvaluateInternal(data, labels);
            if (CountUniqueClusters(labels) >= 2) candidates.Add(k);
        }

        foreach (var metric in _internalMetrics)
        {
            var defined = candidates.Where(k => !double.IsNaN(analysis.Results[k][metric.Name])).ToList();
            if (defined.Count == 0) continue;
            analysis.Recommendations[metric.Name] = metric.HigherIsBetter
                ? defined.OrderByDescending(k => analysis.Results[k][metric.Name]).First()
                : defined.OrderBy(k => analysis.Results[k][metric.Name]).First();
        }

        if (analysis.Recommendations.Count == 0)
        {
            throw new InvalidOperationException(
                $"No clustering with {kRange.min} to {kRange.max} clusters has two clusters or more, so there is nothing to compare.");
        }

        // Consensus recommendation: the most common K, and the smallest of those on ties
        analysis.ConsensusK = analysis.Recommendations.Values
            .GroupBy(k => k)
            .OrderByDescending(g => g.Count())
            .ThenBy(g => g.Key)
            .First()
            .Key;

        return analysis;
    }

    private int CountUniqueClusters(Vector<T> labels)
    {
        var unique = new HashSet<int>();
        var labelsIds = ClusteringTensorOps.ToIntArray(labels);
        for (int i = 0; i < labels.Length; i++)
        {
            int label = labelsIds[i];
            if (label >= 0)
            {
                unique.Add(label);
            }
        }
        return unique.Count;
    }

    private int[] ComputeClusterSizes(Vector<T> labels)
    {
        return ClusteringTensorOps.ToIntArray(labels).Where(label => label >= 0).GroupBy(label => label).OrderBy(group => group.Key).Select(group => group.Count()).ToArray();
    }

    /// <summary>
    /// Scores several clusterings of the same data from 0 to 1 by their ranks: for each metric, the fraction of the other
    /// clusterings that one is better than (half for equal ones), averaged over the metrics. The metrics have different scales, so
    /// their values cannot be averaged.
    /// </summary>
    internal double[] RankScores(IReadOnlyList<Dictionary<string, double>> evaluations)
    {
        var metrics = _internalMetrics.Where(metric => evaluations.All(values => values.ContainsKey(metric.Name))).ToList();
        if (evaluations.Count < 2 || metrics.Count == 0) return Enumerable.Repeat(1.0, evaluations.Count).ToArray();

        // An undefined value is worse than every other.
        double Value(IClusterMetric<T> metric, int i)
        {
            double value = evaluations[i][metric.Name];
            return double.IsNaN(value) ? double.NegativeInfinity : metric.HigherIsBetter ? value : -value;
        }

        return Enumerable.Range(0, evaluations.Count).Select(i => metrics.Average(metric =>
        {
            double own = Value(metric, i);
            return Enumerable.Range(0, evaluations.Count).Where(j => j != i)
                .Average(j => own > Value(metric, j) ? 1.0 : own == Value(metric, j) ? 0.5 : 0);
        })).ToArray();
    }

    // One metric that fails does not cost the others.
    private double ValueOf(string name, Func<double> compute)
    {
        _failures.Remove(name);
        try
        {
            return compute();
        }
        catch (Exception error) when (error is not OutOfMemoryException)
        {
            _failures[name] = error;
            System.Diagnostics.Trace.TraceWarning($"{name} could not be computed: {error.Message}");
            return double.NaN;
        }
    }

    private string GetMetricName(IExternalClusterMetric<T> metric)
    {
        return metric switch
        {
            AdjustedRandIndex<T> => "Adjusted Rand Index",
            NormalizedMutualInformation<T> => "Normalized Mutual Information",
            VMeasure<T> => "V-Measure",
            FowlkesMallowsIndex<T> => "Fowlkes-Mallows Index",
            _ => metric.GetType().Name
        };
    }
}

/// <summary>
/// Results from clustering evaluation.
/// </summary>
public class ClusteringEvaluationResult
{
    /// <summary>
    /// Gets or sets the internal metric values.
    /// </summary>
    public Dictionary<string, double> InternalMetrics { get; set; } = new();

    /// <summary>
    /// Gets or sets the external metric values.
    /// </summary>
    public Dictionary<string, double> ExternalMetrics { get; set; } = new();

    /// <summary>
    /// Gets or sets the number of clusters.
    /// </summary>
    public int NumClusters { get; set; }

    /// <summary>
    /// Gets or sets the number of data points.
    /// </summary>
    public int NumPoints { get; set; }

    /// <summary>
    /// Gets or sets the size of each cluster.
    /// </summary>
    public int[] ClusterSizes { get; set; } = Array.Empty<int>();
}

/// <summary>
/// Results from comparing multiple clusterings.
/// </summary>
public class ClusteringComparisonResult
{
    /// <summary>
    /// Gets or sets the algorithm name.
    /// </summary>
    public string AlgorithmName { get; set; } = string.Empty;

    /// <summary>
    /// Gets or sets the number of clusters.
    /// </summary>
    public int NumClusters { get; set; }

    /// <summary>
    /// Gets or sets the full evaluation result.
    /// </summary>
    public ClusteringEvaluationResult Evaluation { get; set; } = new();

    /// <summary>
    /// Gets or sets the composite score for ranking.
    /// </summary>
    public double CompositeScore { get; set; }
}

/// <summary>
/// Analysis results for finding optimal K.
/// </summary>
public class OptimalKAnalysis
{
    /// <summary>
    /// Gets or sets the range of K values tested.
    /// </summary>
    public (int min, int max) KRange { get; set; }

    /// <summary>
    /// Gets or sets the metric values for each K.
    /// </summary>
    public Dictionary<int, Dictionary<string, double>> Results { get; set; } = new();

    /// <summary>
    /// Gets or sets the recommended K for each metric.
    /// </summary>
    public Dictionary<string, int> Recommendations { get; set; } = new();

    /// <summary>
    /// Gets or sets the consensus K (most recommended).
    /// </summary>
    public int ConsensusK { get; set; }
}
