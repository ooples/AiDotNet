using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.Interpretability.Helpers;

namespace AiDotNet.Interpretability.Explainers;

/// <summary>
/// Represents the result of a Feature Interaction analysis.
/// </summary>
/// <typeparam name="T">The numeric type for calculations.</typeparam>
public class FeatureInteractionResult<T>
{
    private static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();

    /// <summary>
    /// Gets or sets the feature names.
    /// </summary>
    public string[] FeatureNames { get; set; } = Array.Empty<string>();

    /// <summary>
    /// Gets or sets the pairwise H-statistics ((featureI, featureJ) -> H value).
    /// </summary>
    public Dictionary<(int, int), T> PairwiseHStatistics { get; set; } = new();

    /// <summary>
    /// Gets or sets the overall H-statistics for each feature.
    /// </summary>
    public T[] OverallHStatistics { get; set; } = Array.Empty<T>();

    /// <summary>
    /// Gets the interpretation of an H-statistic value.
    /// </summary>
    public static string InterpretHStatistic(double h)
    {
        if (h < 0.05) return "Negligible";
        if (h < 0.20) return "Weak";
        if (h < 0.50) return "Moderate";
        return "Strong";
    }

    /// <summary>
    /// Returns a human-readable summary.
    /// </summary>
    public override string ToString()
    {
        var lines = new List<string> { "Feature Interaction Analysis (H-statistics):" };
        lines.Add("");

        // Overall interactions
        lines.Add("Overall Interactions:");
        if (FeatureNames.Length > 0 && OverallHStatistics.Length > 0)
        {
            var overallDoubles = AiDotNetEngine.Current
                .TensorCast<T, double>(new Tensor<T>(OverallHStatistics, new[] { OverallHStatistics.Length }))
                .ToArray();
            for (int i = 0; i < FeatureNames.Length; i++)
            {
                double h = overallDoubles[i];
                lines.Add($"  {FeatureNames[i]}: H = {h:F4} ({InterpretHStatistic(h)})");
            }
        }

        // Top pairwise interactions
        lines.Add("");
        lines.Add("Top Pairwise Interactions:");
        var pairEntries = PairwiseHStatistics.ToArray();
        if (pairEntries.Length > 0)
        {
            var pairValues = new T[pairEntries.Length];
            for (int i = 0; i < pairEntries.Length; i++)
                pairValues[i] = pairEntries[i].Value;

            var pairTensor = new Tensor<T>(pairValues, new[] { pairValues.Length });
            var order = ExplainerTensorOps<T>.StableDescendingOrder(pairTensor);
            var pairDoubles = AiDotNetEngine.Current.TensorCast<T, double>(pairTensor).ToArray();
            int count = Math.Min(10, order.Length);
            for (int i = 0; i < count; i++)
            {
                int idx = order[i];
                var kvp = pairEntries[idx];
                double h = pairDoubles[idx];
                lines.Add($"  {FeatureNames[kvp.Key.Item1]} x {FeatureNames[kvp.Key.Item2]}: H = {h:F4} ({InterpretHStatistic(h)})");
            }
        }

        return string.Join(Environment.NewLine, lines);
    }
}
