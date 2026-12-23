using AiDotNet.Clustering.Base;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.Interfaces;

namespace AiDotNet.Clustering.Evaluation;

/// <summary>
/// Adjusted Rand Index for comparing cluster assignments.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// The Adjusted Rand Index (ARI) measures agreement between two clusterings,
/// adjusted for chance. Values range from -1 to 1:
/// - 1: Perfect agreement
/// - 0: Random labeling (expected by chance)
/// - Negative: Less agreement than random
/// </para>
/// <para>
/// ARI = (RI - Expected_RI) / (max(RI) - Expected_RI)
/// Where RI is the Rand Index (fraction of pairs that agree).
/// </para>
/// <para><b>For Beginners:</b> ARI measures how well clusterings agree.
///
/// Consider all pairs of points:
/// - True Positive: Same cluster in both
/// - True Negative: Different clusters in both
/// - Pairs that disagree: One says same, other says different
///
/// Rand Index = (TP + TN) / (all pairs)
/// But random clusterings can have high RI by chance!
///
/// Adjusted Rand Index corrects for this:
/// - ARI = 1: Perfect match
/// - ARI = 0: No better than random
/// - ARI &lt; 0: Worse than random (rare)
/// </para>
/// </remarks>
[ComponentType(ComponentType.Evaluator)]
[PipelineStage(PipelineStage.Evaluation)]
public class AdjustedRandIndex<T> : IExternalClusterMetric<T>
{
    /// <summary>
    /// Initializes a new AdjustedRandIndex instance.
    /// </summary>
    public AdjustedRandIndex()
    {
    }

    /// <inheritdoc />
    public double Compute(Vector<T> trueLabels, Vector<T> predictedLabels)
    {
        return LabelAgreement.Of(trueLabels, predictedLabels).AdjustedRand;
    }
}
