using AiDotNet.Clustering.Base;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.Interfaces;

namespace AiDotNet.Clustering.Evaluation;

/// <summary>
/// Normalized Mutual Information for comparing cluster assignments.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// Normalized Mutual Information (NMI) measures the mutual information
/// between two clusterings, normalized to range [0, 1]:
/// - 1: Perfect agreement
/// - 0: No mutual information (independent)
/// </para>
/// <para>
/// NMI = 2 * I(U, V) / (H(U) + H(V))
/// Where:
/// - I(U, V) = Mutual information between clusterings U and V
/// - H(U), H(V) = Entropy of each clustering
/// </para>
/// <para><b>For Beginners:</b> NMI measures shared information between clusterings.
///
/// Mutual Information asks:
/// "How much does knowing clustering U tell me about clustering V?"
///
/// Entropy H(U) measures uncertainty:
/// - Low entropy: Few clusters, predictable
/// - High entropy: Many equal-sized clusters, less predictable
///
/// NMI normalizes by average entropy so:
/// - NMI = 1: Knowing U completely determines V
/// - NMI = 0: U tells nothing about V (independent)
///
/// Unlike ARI, NMI is always non-negative.
/// </para>
/// </remarks>
[ComponentType(ComponentType.Evaluator)]
[PipelineStage(PipelineStage.Evaluation)]
public class NormalizedMutualInformation<T> : IExternalClusterMetric<T>
{
    private readonly NMINormalization _normalization;
    /// <summary>
    /// Initializes a new NormalizedMutualInformation instance.
    /// </summary>
    /// <param name="normalization">Normalization method. Default is Arithmetic.</param>
    public NormalizedMutualInformation(NMINormalization normalization = NMINormalization.Arithmetic)
    {
        _normalization = normalization;
    }

    /// <inheritdoc />
    public double Compute(Vector<T> trueLabels, Vector<T> predictedLabels)
    {
        var agreement = LabelAgreement.Of(trueLabels, predictedLabels);
        if (agreement.IsTrivial) return 1;
        double hU = agreement.TrueEntropy, hV = agreement.PredictedEntropy;
        double normalizer = _normalization switch
        {
            NMINormalization.Geometric => Math.Sqrt(hU * hV),
            NMINormalization.Min => Math.Min(hU, hV),
            NMINormalization.Max => Math.Max(hU, hV),
            _ => (hU + hV) / 2
        };

        // One cluster tells nothing about several classes.
        return normalizer > 0 ? agreement.MutualInformation / normalizer : 0;
    }
}

/// <summary>
/// Normalization methods for NMI.
/// </summary>
public enum NMINormalization
{
    /// <summary>
    /// Arithmetic mean of entropies: (H(U) + H(V)) / 2
    /// </summary>
    Arithmetic,

    /// <summary>
    /// Geometric mean of entropies: sqrt(H(U) * H(V))
    /// </summary>
    Geometric,

    /// <summary>
    /// Minimum of entropies: min(H(U), H(V))
    /// </summary>
    Min,

    /// <summary>
    /// Maximum of entropies: max(H(U), H(V))
    /// </summary>
    Max
}
