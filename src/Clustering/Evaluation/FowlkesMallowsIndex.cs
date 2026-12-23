using AiDotNet.Clustering.Base;
using AiDotNet.Attributes;
using AiDotNet.Clustering.Interfaces;
using AiDotNet.Enums;

namespace AiDotNet.Clustering.Evaluation;

/// <summary>
/// Computes the Fowlkes-Mallows Index for cluster-label agreement.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// The Fowlkes-Mallows Index (FMI) is the geometric mean of precision and recall
/// for pairs of points. It measures similarity between two clusterings and requires
/// ground truth labels.
/// </para>
/// <para>
/// Formula: FM = sqrt(TP / (TP + FP) * TP / (TP + FN))
/// where:
/// - TP = pairs correctly put in same cluster
/// - FP = pairs incorrectly put in same cluster
/// - FN = pairs incorrectly put in different clusters
/// </para>
/// <para><b>For Beginners:</b> The FM Index measures agreement between clusterings.
///
/// For every pair of points, ask two questions:
/// 1. Are they in the same true class?
/// 2. Are they in the same predicted cluster?
///
/// Possible outcomes:
/// - TP: Both same class AND same cluster (correct!)
/// - TN: Both different class AND different cluster (correct!)
/// - FP: Different class but same cluster (wrong!)
/// - FN: Same class but different cluster (wrong!)
///
/// FM Index = sqrt(Precision * Recall)
/// - Precision: Of pairs we grouped together, how many should be?
/// - Recall: Of pairs that should be together, how many did we group?
///
/// Range: 0 (no agreement) to 1 (perfect agreement)
/// Random clustering: FM ≈ sqrt(1/K) where K is number of clusters
/// </para>
/// </remarks>
[ComponentType(ComponentType.Evaluator)]
[PipelineStage(PipelineStage.Evaluation)]
public class FowlkesMallowsIndex<T> : IClusterMetric<T>, IExternalClusterMetric<T>
{
    /// <inheritdoc />
    public string Name => "Fowlkes-Mallows Index";

    /// <inheritdoc />
    public bool HigherIsBetter => true;

    /// <summary>
    /// Computes FM Index comparing predicted labels to true labels.
    /// </summary>
    /// <param name="data">The data matrix (not used, can be null).</param>
    /// <param name="predictedLabels">The predicted cluster assignments.</param>
    /// <param name="trueLabels">The ground truth class labels.</param>
    /// <returns>FM Index between 0 and 1.</returns>
    public double ComputeWithTrueLabels(Matrix<T>? data, Vector<T> predictedLabels, Vector<T> trueLabels)
    {
        var (both, trueOnly, predictedOnly, _) = LabelAgreement.Of(trueLabels, predictedLabels).Pairs;
        return both == 0 ? 0 : Math.Sqrt((double)both / (both + trueOnly)) * Math.Sqrt((double)both / (both + predictedOnly));
    }

    /// <inheritdoc />
    public double Compute(Matrix<T> data, Vector<T> labels)
    {
        throw new InvalidOperationException(
            $"{Name} compares labels with the true labels. Call ComputeWithTrueLabels, or add it to the evaluator as an external metric.");
    }

    /// <inheritdoc />
    double IExternalClusterMetric<T>.Compute(Vector<T> trueLabels, Vector<T> predictedLabels)
    {
        return ComputeWithTrueLabels(null, predictedLabels, trueLabels);
    }
}
