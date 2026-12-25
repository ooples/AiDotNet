using Newtonsoft.Json;

namespace AiDotNet.Models.Results;


/// <summary>
/// Aggregates results from all folds in a cross-validation procedure.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
/// <typeparam name="TInput">The type of input data (e.g., Matrix&lt;T&gt; for tabular data, Tensor&lt;T&gt; for images).</typeparam>
/// <typeparam name="TOutput">The type of output data (e.g., Vector&lt;T&gt; for predictions, custom types for other formats).</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> Cross-validation helps you understand how well your model will perform
/// on new data by testing it on several different train/test splits. This class combines
/// the results from all those tests to give you an overall picture of your model's performance.
/// </para>
/// </remarks>
public class CrossValidationResult<T, TInput, TOutput>
{
    /// <summary>
    /// Gets the individual results for each fold.
    /// </summary>
    public List<FoldResult<T, TInput, TOutput>> FoldResults { get; }

    /// <summary>
    /// Gets the number of folds used in cross-validation.
    /// </summary>
    public int FoldCount => FoldResults.Count;

    /// <summary>
    /// Why there are no scores, or <c>null</c> when there are.
    /// </summary>
    /// <remarks>
    /// <para>The predictions of causal models cannot be compared with the targets. For them
    /// <see cref="R2Stats"/>, <see cref="RMSEStats"/>, <see cref="MAEStats"/> and <see cref="GetMetricStats"/> throw an
    /// error with this text. Check this property first to avoid the error.</para>
    /// <para><b>For Beginners:</b> If this has a text, the usual scores don't exist for your model, and the text says what
    /// to look at instead.</para>
    /// </remarks>
    [JsonIgnore] // every fold has it
    public string? NoScoreReason { get; }

    /// <summary>
    /// Gets basic statistics (mean, standard deviation, etc.) for R² values across folds.
    /// </summary>
    /// <exception cref="InvalidOperationException">There are no scores; <see cref="NoScoreReason"/> says why.</exception>
    [JsonIgnore] // the constructor computes it from the folds
    public BasicStats<T> R2Stats => MissingScores.Read(_r2Stats, NoScoreReason, nameof(R2Stats));
    private readonly BasicStats<T> _r2Stats = BasicStats<T>.Empty();

    /// <summary>
    /// Gets basic statistics for RMSE values across folds.
    /// </summary>
    /// <exception cref="InvalidOperationException">There are no scores; <see cref="NoScoreReason"/> says why.</exception>
    [JsonIgnore] // the constructor computes it from the folds
    public BasicStats<T> RMSEStats => MissingScores.Read(_rmseStats, NoScoreReason, nameof(RMSEStats));
    private readonly BasicStats<T> _rmseStats = BasicStats<T>.Empty();

    /// <summary>
    /// Gets basic statistics for MAE values across folds.
    /// </summary>
    /// <exception cref="InvalidOperationException">There are no scores; <see cref="NoScoreReason"/> says why.</exception>
    [JsonIgnore] // the constructor computes it from the folds
    public BasicStats<T> MAEStats => MissingScores.Read(_maeStats, NoScoreReason, nameof(MAEStats));
    private readonly BasicStats<T> _maeStats = BasicStats<T>.Empty();

    /// <summary>
    /// Gets a dictionary of feature importance scores aggregated across all folds.
    /// </summary>
    [JsonIgnore] // the constructor computes it from the folds
    public Dictionary<string, BasicStats<T>> FeatureImportanceStats { get; }

    /// <summary>
    /// Gets basic statistics for Silhouette Score values across folds, or null if not applicable.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> When cross-validating clustering algorithms, this property contains
    /// statistics about how well items fit into their assigned clusters across all folds.
    /// Higher values (closer to 1) indicate better clustering quality. This will be null if the
    /// model doesn't perform clustering or if clustering metrics couldn't be calculated.
    /// </para>
    /// </remarks>
    [JsonIgnore] // the constructor computes it from the folds
    public BasicStats<T>? SilhouetteScoreStats { get; }

    /// <summary>
    /// Gets basic statistics for Calinski-Harabasz Index values across folds, or null if not applicable.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This property contains statistics about how well-separated and compact
    /// clusters are across all folds. Higher values indicate better clustering. This will be null if the
    /// model doesn't perform clustering or if the metric couldn't be calculated.
    /// </para>
    /// </remarks>
    [JsonIgnore] // the constructor computes it from the folds
    public BasicStats<T>? CalinskiHarabaszIndexStats { get; }

    /// <summary>
    /// Gets basic statistics for Davies-Bouldin Index values across folds, or null if not applicable.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This property contains statistics about the average similarity between
    /// each cluster and its most similar neighbor across all folds. Lower values indicate better
    /// clustering (more distinct clusters). This will be null if the model doesn't perform clustering
    /// or if the metric couldn't be calculated.
    /// </para>
    /// </remarks>
    [JsonIgnore] // the constructor computes it from the folds
    public BasicStats<T>? DaviesBouldinIndexStats { get; }

    /// <summary>
    /// Gets basic statistics for Adjusted Rand Index values across folds, or null if not applicable.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This property contains statistics about how well the clustering matches
    /// known ground truth labels across all folds. Values closer to 1 indicate better agreement with
    /// the ground truth. This will be null if ground truth labels aren't available or if the model
    /// doesn't perform clustering.
    /// </para>
    /// </remarks>
    [JsonIgnore] // the constructor computes it from the folds
    public BasicStats<T>? AdjustedRandIndexStats { get; }

    /// <summary>
    /// Gets the statistics of the concordance index over the folds that allow it.
    /// </summary>
    /// <value>Null for models other than survival models, and when no fold allows this score.</value>
    [JsonIgnore] // the constructor computes it from the folds
    public BasicStats<T>? ConcordanceIndexStats { get; }

    /// <summary>
    /// Gets the average time taken to train the model across all folds.
    /// </summary>
    [JsonIgnore] // the constructor computes it from the folds
    public TimeSpan AverageTrainingTime { get; }

    /// <summary>
    /// Gets the total time taken for the entire cross-validation process.
    /// </summary>
    public TimeSpan TotalTime { get; }

    /// <summary>
    /// Creates a new instance of the CrossValidationResult class.
    /// </summary>
    /// <param name="foldResults">The results from each individual fold.</param>
    /// <param name="totalTime">The total time taken for the entire cross-validation process.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This constructor takes the results from each fold of cross-validation
    /// and calculates summary statistics to give you an overall view of how well your model performs.
    /// It helps you understand both the average performance and how consistent that performance is
    /// across different subsets of your data.
    /// </para>
    /// </remarks>
    public CrossValidationResult(List<FoldResult<T, TInput, TOutput>> foldResults, TimeSpan totalTime)
    {
        FoldResults = foldResults;
        TotalTime = totalTime;

        // Calculate average training time
        AverageTrainingTime = TimeSpan.FromTicks(
            (long)foldResults.Average(r => r.TrainingTime.Ticks)
        );

        NoScoreReason = foldResults.Select(fold => fold.NoScoreReason).FirstOrDefault(reason => reason is not null);
        if (NoScoreReason is null)
        {
            // Gather metrics from all folds
            var r2Values = new Vector<T>([.. foldResults.Select(r => r.ValidationPredictionStats.R2)]);
            var rmseValues = new Vector<T>([.. foldResults.Select(r => r.ValidationErrors.RMSE)]);
            var maeValues = new Vector<T>([.. foldResults.Select(r => r.ValidationErrors.MAE)]);

            // Use our existing BasicStats class to calculate statistics across folds
            _r2Stats = new BasicStats<T>(new BasicStatsInputs<T> { Values = r2Values });
            _rmseStats = new BasicStats<T>(new BasicStatsInputs<T> { Values = rmseValues });
            _maeStats = new BasicStats<T>(new BasicStatsInputs<T> { Values = maeValues });
        }

        // Aggregate feature importance scores across folds
        FeatureImportanceStats = AggregateFeatureImportance(foldResults);

        ConcordanceIndexStats = SurvivalStatsOver(foldResults, MetricType.ConcordanceIndex);

        // Aggregate clustering metrics if available
        var foldsWithClustering = foldResults.Where(r => r.ClusteringMetrics != null).ToList();
        if (foldsWithClustering.Any())
        {
            // Silhouette Score
            var silhouetteScores = ExtractClusteringMetricValues(foldsWithClustering, m => m.SilhouetteScore);
            if (silhouetteScores.Length > 0)
            {
                SilhouetteScoreStats = new BasicStats<T>(new BasicStatsInputs<T>
                {
                    Values = new Vector<T>(silhouetteScores)
                });
            }

            // Calinski-Harabasz Index
            var calinskiHarabaszScores = ExtractClusteringMetricValues(foldsWithClustering, m => m.CalinskiHarabaszIndex);
            if (calinskiHarabaszScores.Length > 0)
            {
                CalinskiHarabaszIndexStats = new BasicStats<T>(new BasicStatsInputs<T>
                {
                    Values = new Vector<T>(calinskiHarabaszScores)
                });
            }

            // Davies-Bouldin Index
            var daviesBouldinScores = ExtractClusteringMetricValues(foldsWithClustering, m => m.DaviesBouldinIndex);
            if (daviesBouldinScores.Length > 0)
            {
                DaviesBouldinIndexStats = new BasicStats<T>(new BasicStatsInputs<T>
                {
                    Values = new Vector<T>(daviesBouldinScores)
                });
            }

            // Adjusted Rand Index
            var adjustedRandIndexScores = ExtractClusteringMetricValues(foldsWithClustering, m => m.AdjustedRandIndex);
            if (adjustedRandIndexScores.Length > 0)
            {
                AdjustedRandIndexStats = new BasicStats<T>(new BasicStatsInputs<T>
                {
                    Values = new Vector<T>(adjustedRandIndexScores)
                });
            }
        }
    }

    /// <summary>A copy with the statistics of every fold but without the values and row numbers of its data.</summary>
    internal CrossValidationResult<T, TInput, TOutput> WithoutRows()
        => new(FoldResults.Select(fold => fold.WithoutRows()).ToList(), TotalTime);

    /// <summary>
    /// Combines feature importance scores from all folds and calculates statistics.
    /// </summary>
    /// <param name="foldResults">The results from each individual fold.</param>
    /// <returns>A dictionary mapping feature names to their importance statistics.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This method takes the feature importance scores from each fold
    /// and calculates statistics like mean and standard deviation. This helps you understand
    /// which features are consistently important across different subsets of your data.
    /// </para>
    /// </remarks>
    private Dictionary<string, BasicStats<T>> AggregateFeatureImportance(List<FoldResult<T, TInput, TOutput>> foldResults)
    {
        var result = new Dictionary<string, BasicStats<T>>();

        // Get all unique feature names from all folds
        var allFeatures = foldResults
            .SelectMany(r => r.FeatureImportance.Keys)
            .Distinct()
            .ToList();

        // For each feature, gather its importance scores from all folds
        foreach (var feature in allFeatures)
        {
            var values = foldResults
                .Where(r => r.FeatureImportance.ContainsKey(feature))
                .Select(r => r.FeatureImportance[feature])
                .ToArray();

            // Calculate statistics for this feature using our existing BasicStats class
            result[feature] = new BasicStats<T>(new BasicStatsInputs<T>
            {
                Values = new Vector<T>(values)
            });
        }

        return result;
    }

    /// <summary>
    /// Gets summary statistics for a specific metric across all folds.
    /// </summary>
    /// <param name="metricType">The type of the metric to analyze.</param>
    /// <returns>Basic statistics for the specified metric.</returns>
    /// <exception cref="ArgumentException">Thrown when an invalid metric type is provided.</exception>
    /// <exception cref="InvalidOperationException">There are no scores; <see cref="NoScoreReason"/> says why.</exception>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This method lets you get statistics (mean, standard deviation, etc.)
    /// for any metric across all folds. It helps you understand not just the average performance,
    /// but also how consistent that performance is across different data splits.
    /// </para>
    /// </remarks>
    public BasicStats<T> GetMetricStats(MetricType metricType)
    {
        MissingScores.Read(metricType, NoScoreReason, $"The metric {metricType}");
        try
        {
            if (SurvivalStats.Has(metricType))
            {
                return SurvivalStatsOver(FoldResults, metricType)
                    ?? throw new ArgumentException($"Metric '{metricType}' not found in fold results", nameof(metricType));
            }

            var values = FoldResults.Select(fold =>
            {
                // Try to get the metric from ValidationPredictionStats
                if (fold.ValidationPredictionStats.HasMetric(metricType))
                    return fold.ValidationPredictionStats.GetMetric(metricType);

                // If not found, try to get it from ValidationErrors
                if (fold.ValidationErrors.HasMetric(metricType))
                    return fold.ValidationErrors.GetMetric(metricType);

                // If still not found, throw an exception
                throw new ArgumentException($"Metric '{metricType}' not found in fold results", nameof(metricType));
            }).ToArray();

            return new BasicStats<T>(new BasicStatsInputs<T>
            {
                Values = new Vector<T>(values)
            });
        }
        catch (ArgumentException ex)
        {
            throw new ArgumentException($"Error retrieving metric '{metricType}': {ex.Message}", nameof(metricType), ex);
        }
    }

    /// <summary>
    /// Generates a comprehensive summary report of the cross-validation results.
    /// </summary>
    /// <returns>A string containing the summary report.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This method creates a human-readable report that summarizes
    /// how well your model performed across all folds of cross-validation. It includes
    /// key metrics, their variability, and feature importance information.
    /// </para>
    /// </remarks>
    public string GenerateReport()
    {
        var report = new StringBuilder();

        report.AppendLine("Cross-Validation Summary Report");
        report.AppendLine("==============================");
        report.AppendLine($"Number of Folds: {FoldCount}");
        report.AppendLine($"Total Time: {TotalTime.TotalSeconds:F2} seconds");
        report.AppendLine($"Average Training Time: {AverageTrainingTime.TotalSeconds:F2} seconds");
        report.AppendLine();

        if (NoScoreReason is not null)
        {
            report.AppendLine($"Performance Metrics: none. {NoScoreReason}");
            report.AppendLine();
            AppendFeatureImportance(report);
            return report.ToString();
        }

        report.AppendLine("Performance Metrics (Mean ± Standard Deviation):");
        if (FoldResults.Any(fold => fold.SurvivalStats is not null))
        {
            void AppendScore(string name, BasicStats<T>? score) => report.AppendLine(
                score is null ? $"{name}: not available for these folds" : $"{name}: {score.Mean} ± {score.StandardDeviation}");
            AppendScore("Concordance index", ConcordanceIndexStats);
        }
        else
        {
            report.AppendLine($"R² Score: {R2Stats.Mean} ± {R2Stats.StandardDeviation}");
            report.AppendLine($"RMSE: {RMSEStats.Mean} ± {RMSEStats.StandardDeviation}");
            report.AppendLine($"MAE: {MAEStats.Mean} ± {MAEStats.StandardDeviation}");
        }

        report.AppendLine();

        // Add other metrics that might be of interest
        try
        {
            var mapeStats = GetMetricStats(MetricType.MAPE);
            report.AppendLine($"MAPE: {mapeStats.Mean} ± {mapeStats.StandardDeviation}");
        }
        catch (ArgumentException)
        {
            // Metric not available, skip
        }

        AppendFeatureImportance(report);
        return report.ToString();
    }

    private void AppendFeatureImportance(StringBuilder report)
    {
        if (FeatureImportanceStats.Count > 0)
        {
            report.AppendLine("Feature Importance (Mean ± Standard Deviation):");

            // Sort features by mean importance (descending)
            var sortedFeatures = FeatureImportanceStats
                .OrderByDescending(kv => kv.Value.Mean)
                .ToList();

            foreach (var kvp in sortedFeatures)
            {
                var feature = kvp.Key;
                var stats = kvp.Value;
                report.AppendLine($"- {feature}: {stats.Mean:F4} ± {stats.StandardDeviation:F4}");
            }
        }
    }

    /// <summary>
    /// The statistics of one survival score over the folds that have it, or null when none has.
    /// </summary>
    private static BasicStats<T>? SurvivalStatsOver(List<FoldResult<T, TInput, TOutput>> folds, MetricType metric)
    {
        double[] values = folds.Select(fold => fold.SurvivalStats?.Get(metric)).OfType<double>().ToArray();
        return values.Length == 0
            ? null
            : new BasicStats<T>(new BasicStatsInputs<T> { Values = new Vector<T>(ConversionsHelper.FromDoubles<T>(values)) });
    }

    /// <summary>
    /// Extracts non-null clustering metric values from fold results using a selector function.
    /// </summary>
    private static T[] ExtractClusteringMetricValues(
        List<FoldResult<T, TInput, TOutput>> folds,
        Func<ClusteringMetrics<T>, T?> selector)
    {
        var values = new List<T>();
        foreach (var fold in folds)
        {
            if (fold.ClusteringMetrics is not null)
            {
                var metricValue = selector(fold.ClusteringMetrics);
                if (metricValue is T value)
                {
                    values.Add(value);
                }
            }
        }

        return values.ToArray();
    }
}
