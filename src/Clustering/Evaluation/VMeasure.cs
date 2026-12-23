using AiDotNet.Clustering.Base;
using AiDotNet.Attributes;
using AiDotNet.Clustering.Interfaces;
using AiDotNet.Enums;

namespace AiDotNet.Clustering.Evaluation;

/// <summary>
/// Computes the V-Measure for cluster-label agreement.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// V-Measure is the harmonic mean of homogeneity and completeness, providing
/// a single metric that balances both properties. It requires ground truth labels.
/// </para>
/// <para>
/// Components:
/// - Homogeneity: Each cluster contains only members of a single class
/// - Completeness: All members of a given class are assigned to the same cluster
/// - V-Measure: 2 * (homogeneity * completeness) / (homogeneity + completeness)
/// </para>
/// <para><b>For Beginners:</b> V-Measure combines two important properties:
///
/// Homogeneity: "Is each cluster pure?"
/// - A cluster is pure if it contains only one type of item
/// - Example: A "cats" cluster should have only cats
///
/// Completeness: "Is each class together?"
/// - All items of the same type should be in the same cluster
/// - Example: All cats should be in the same cluster
///
/// V-Measure balances these:
/// - High homogeneity + low completeness = many small pure clusters
/// - Low homogeneity + high completeness = one big impure cluster
/// - High V-Measure = both are high (ideal)
///
/// V-Measure ranges from 0 to 1, where 1 is perfect agreement.
/// </para>
/// </remarks>
[ComponentType(ComponentType.Evaluator)]
[PipelineStage(PipelineStage.Evaluation)]
public class VMeasure<T> : IClusterMetric<T>, IExternalClusterMetric<T>
{
    private readonly double _beta;

    /// <summary>
    /// Initializes a new VMeasure instance.
    /// </summary>
    /// <param name="beta">Weight for completeness vs homogeneity. Default is 1.0 (equal weight).</param>
    public VMeasure(double beta = 1.0)
    {
        if (!(beta >= 0)) throw new ArgumentOutOfRangeException(nameof(beta), "Beta must be zero or more.");
        _beta = beta;
    }

    /// <inheritdoc />
    public string Name => "V-Measure";

    /// <inheritdoc />
    public bool HigherIsBetter => true;

    /// <summary>
    /// Computes V-Measure comparing predicted labels to true labels.
    /// </summary>
    /// <param name="data">The data matrix (not used, can be null).</param>
    /// <param name="predictedLabels">The predicted cluster assignments.</param>
    /// <param name="trueLabels">The ground truth class labels.</param>
    /// <returns>V-Measure score between 0 and 1.</returns>
    public double ComputeWithTrueLabels(Matrix<T>? data, Vector<T> predictedLabels, Vector<T> trueLabels)
    {
        var agreement = LabelAgreement.Of(trueLabels, predictedLabels);
        double homogeneity = agreement.Homogeneity, completeness = agreement.Completeness;
        return homogeneity + completeness == 0
            ? 0
            : (1 + _beta) * homogeneity * completeness / (_beta * homogeneity + completeness);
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

    /// <summary>
    /// Computes homogeneity score.
    /// </summary>
    public double ComputeHomogeneity(Vector<T> predictedLabels, Vector<T> trueLabels)
    {
        return LabelAgreement.Of(trueLabels, predictedLabels).Homogeneity;
    }

    /// <summary>
    /// Computes completeness score.
    /// </summary>
    public double ComputeCompleteness(Vector<T> predictedLabels, Vector<T> trueLabels)
    {
        return LabelAgreement.Of(trueLabels, predictedLabels).Completeness;
    }
}
