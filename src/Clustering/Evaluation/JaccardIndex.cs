using AiDotNet.Clustering.Base;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.Interfaces;

namespace AiDotNet.Clustering.Evaluation;

/// <summary>
/// Jaccard Index for comparing clustering results against ground truth.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// The Jaccard Index measures the similarity between two clusterings by computing
/// the ratio of pairs that are in the same cluster in both clusterings to pairs
/// that are in the same cluster in at least one clustering.
/// </para>
/// <para>
/// Jaccard = a / (a + b + c)
/// Where:
/// - a = pairs in same cluster in both clusterings
/// - b = pairs in same cluster only in true labels
/// - c = pairs in same cluster only in predicted labels
/// </para>
/// <para><b>For Beginners:</b> Jaccard Index asks "How similar are the groupings?"
///
/// It compares every pair of points:
/// - "Are these two together in the true groups?"
/// - "Are these two together in the predicted groups?"
///
/// Then it calculates:
/// - Agreement = Both say together OR both say apart
/// - Jaccard = Pairs together in both / Pairs together in at least one
///
/// Values range from 0 (completely different) to 1 (identical clusterings).
/// Higher is better!
/// </para>
/// </remarks>
[ComponentType(ComponentType.Evaluator)]
[PipelineStage(PipelineStage.Evaluation)]
public class JaccardIndex<T> : IExternalClusterMetric<T>
{
    /// <summary>
    /// Initializes a new JaccardIndex instance.
    /// </summary>
    public JaccardIndex()
    {
    }

    /// <inheritdoc />
    public double Compute(Vector<T> trueLabels, Vector<T> predictedLabels)
    {
        var (both, trueOnly, predictedOnly, _) = LabelAgreement.Of(trueLabels, predictedLabels).Pairs;
        long denominator = both + trueOnly + predictedOnly;
        return denominator > 0 ? (double)both / denominator : 1; // no pairs that are together in either
    }

    /// <summary>
    /// Computes the pair confusion matrix components.
    /// </summary>
    /// <param name="trueLabels">The ground truth labels.</param>
    /// <param name="predictedLabels">The clustering assignments.</param>
    /// <returns>Tuple of (a, b, c, d) where a=same in both, b=same in true only, c=same in pred only, d=different in both.</returns>
    public (long A, long B, long C, long D) ComputePairConfusionMatrix(Vector<T> trueLabels, Vector<T> predictedLabels)
    {
        return LabelAgreement.Of(trueLabels, predictedLabels).Pairs;
    }
}

/// <summary>
/// Rand Index and Adjusted Rand Index for comparing clustering results.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// The Rand Index measures the percentage of pair decisions that agree between
/// two clusterings. The Adjusted Rand Index corrects for chance agreement.
/// </para>
/// <para><b>For Beginners:</b>
/// Rand Index asks "What fraction of pairs do we agree on?"
/// - If true labels say "together", do we also say "together"?
/// - If true labels say "apart", do we also say "apart"?
///
/// Adjusted Rand Index goes further by asking "How much better than random?"
/// - ARI = 0 means no better than random
/// - ARI = 1 means perfect agreement
/// - ARI can be negative if worse than random
/// </para>
/// </remarks>
public class RandIndex<T> : IExternalClusterMetric<T>
{
    private readonly bool _adjusted;

    /// <summary>
    /// Initializes a new RandIndex instance.
    /// </summary>
    /// <param name="adjusted">If true, compute Adjusted Rand Index. Default is false.</param>
    public RandIndex(bool adjusted = false)
    {
        _adjusted = adjusted;
    }

    /// <inheritdoc />
    public double Compute(Vector<T> trueLabels, Vector<T> predictedLabels)
    {
        var agreement = LabelAgreement.Of(trueLabels, predictedLabels);
        if (_adjusted) return agreement.AdjustedRand;
        var (both, trueOnly, predictedOnly, neither) = agreement.Pairs;
        long pairs = both + trueOnly + predictedOnly + neither;
        return pairs > 0 ? (double)(both + neither) / pairs : 1;
    }
}
