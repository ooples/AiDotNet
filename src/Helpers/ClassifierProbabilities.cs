using AiDotNet.Classification;
using AiDotNet.Classification.SVM;
using AiDotNet.Classification.Ordinal;
using AiDotNet.Interfaces;

namespace AiDotNet.Helpers;

/// <summary>
/// Asks a classifier for probabilities when it has them. A support vector classifier has them only when it was told to.
/// </summary>
internal static class ClassifierProbabilities
{
    /// <summary>The classifier as a source of probabilities, or null when it has none.</summary>
    internal static IProbabilisticClassifier<T>? Of<T>(object? classifier)
        => classifier is ProbabilisticClassifierBase<T> { GivesProbabilities: false } ? null : classifier as IProbabilisticClassifier<T>;

    /// <summary>
    /// The class probabilities, or null when the classifier has none. The ordinal models have them without being an
    /// <see cref="IProbabilisticClassifier{T}"/>.
    /// </summary>
    internal static Matrix<T>? Predict<T>(object? classifier, Matrix<T> input)
        => classifier is OrdinalClassifierBase<T> ordinal
            ? ordinal.PredictProbabilities(input)
            : Of<T>(classifier)?.PredictProbabilities(input);

    /// <summary>
    /// The class probabilities, else the decision values squashed into the range from 0 to 1 (a sigmoid for two classes, a
    /// softmax for more), else null. The squashed values rank rows and classes but are not calibrated.
    /// </summary>
    internal static Matrix<T>? OrSquashedDecisions<T>(object? classifier, Matrix<T> input)
    {
        if (Predict(classifier, input) is { } probabilities) return probabilities;
        if (classifier is not IDecisionFunctionClassifier<T> scoring) return null;
        // Pairwise margins are not class logits. Even a width check cannot
        // distinguish the two layouts for three classes. Only these built-in
        // implementations explicitly return one score per class.
        int classes = scoring.NumClasses;
        var type = scoring.GetType();
        if (classes < 2 || classes > 2 && type != typeof(SupportVectorClassifier<T>)
            && type != typeof(NuSupportVectorClassifier<T>) && type != typeof(LinearSupportVectorClassifier<T>)) return null;
        var decisions = scoring.DecisionFunction(input);
        int rows = decisions.Rows;
        if (rows != input.Rows || decisions.Columns != (classes == 2 ? 1 : classes)) return null;
        double[] values = DoubleArrays.From(decisions);
        var squashed = new double[rows * classes];
        for (int i = 0; i < rows; i++)
        {
            int at = i * classes;
            if (decisions.Columns == 1) squashed[at + 1] = values[i];
            else Array.Copy(values, at, squashed, at, classes);
            double largest = double.NegativeInfinity, total = 0.0;
            for (int c = 0; c < classes; c++) largest = Math.Max(largest, squashed[at + c]);
            for (int c = 0; c < classes; c++) total += squashed[at + c] = Math.Exp(squashed[at + c] - largest);
            for (int c = 0; c < classes; c++) squashed[at + c] /= total;
        }

        return DoubleArrays.ToMatrix<T>(squashed, rows, classes);
    }
}
