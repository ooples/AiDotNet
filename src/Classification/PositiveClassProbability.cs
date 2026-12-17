using System;
using AiDotNet.Interfaces;

namespace AiDotNet.Classification;

/// <summary>
/// Reads the probability of the positive class (label value 1) from the output of a binary
/// base classifier used by a meta / multi-label wrapper.
/// </summary>
/// <remarks>
/// <para>
/// Wrappers such as binary relevance, classifier chains, multi-output and one-vs-rest train one
/// binary classifier per label on 0/1 targets. When a label column holds a single class in training
/// (for example a rare label that is never positive), the base classifier only knows that class and
/// <c>PredictProbabilities</c> returns a single column. Reading "column 1, else column 0" would then
/// report P(absent) = 1 as P(present). This helper looks the positive class up in the estimator's
/// <see cref="IClassifier{T}.ClassLabels"/>, exactly as scikit-learn's wrappers index <c>classes_</c>:
/// the probability is 0 when the positive class was never seen and 1 when it is the only class seen.
/// </para>
/// </remarks>
internal static class PositiveClassProbability
{
    /// <summary>
    /// Returns P(label = 1) for every row of <paramref name="probabilities"/>.
    /// </summary>
    /// <param name="estimator">The trained binary base classifier that produced the probabilities.</param>
    /// <param name="probabilities">The [samples, classes] probability matrix, columns in ClassLabels order.</param>
    internal static Vector<T> Extract<T>(IClassifier<T> estimator, Matrix<T> probabilities)
    {
        var numOps = MathHelper.GetNumericOperations<T>();
        var labels = estimator.ClassLabels;
        if (labels is null || labels.Length == 0 || labels.Length != probabilities.Columns)
        {
            // No label metadata to resolve the column: assume the 0/1 column order of a binary classifier.
            return probabilities.Columns == 0
                ? new Vector<T>(probabilities.Rows)
                : probabilities.GetColumn(probabilities.Columns > 1 ? 1 : 0);
        }

        int column = Array.IndexOf(labels.ToArray(), numOps.One);
        return column < 0
            ? new Vector<T>(probabilities.Rows)
            : probabilities.GetColumn(column);
    }
}
