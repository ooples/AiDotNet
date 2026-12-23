using AiDotNet.Classification;
using AiDotNet.Classification.SVM;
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
    /// Whether the decision values are one column for two classes and else one per class. Other classifiers may give one per
    /// pair of classes, which for three classes can't be told apart.
    /// </summary>
    internal static bool GivesClassScores<T>(object? classifier, int classes)
        => classifier is SVMBase<T> or LinearSupportVectorClassifier<T> || (classes == 2 && classifier is IDecisionFunctionClassifier<T>);

    /// <summary>
    /// The class probabilities, else the decision values squashed into the range from 0 to 1 (a sigmoid for two classes, a
    /// softmax for more), else null, also when the values may be per pair of classes. The squashed values rank rows and
    /// classes but are not calibrated.
    /// </summary>
    internal static Matrix<T>? OrSquashedDecisions<T>(object? classifier, Matrix<T> input)
    {
        if (Of<T>(classifier) is { } probabilistic) return probabilistic.PredictProbabilities(input);
        if (classifier is not IDecisionFunctionClassifier<T> scoring) return null;
        var decisions = scoring.DecisionFunction(input);
        if (decisions.Columns != 1 && !GivesClassScores<T>(classifier, decisions.Columns)) return null;
        int rows = decisions.Rows, classes = Math.Max(2, decisions.Columns);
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
