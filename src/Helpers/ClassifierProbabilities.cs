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
    /// Whether the decision values are one column for two classes and else one per class. Others may give one per pair of
    /// classes, which for three classes has the same width, so only the built-in classifiers are trusted.
    /// </summary>
    internal static bool GivesClassScores<T>(object? classifier, int classes)
    {
        if (classes < 2 || classifier is not IDecisionFunctionClassifier<T>) return false;
        var type = classifier.GetType();
        return classes == 2 || type == typeof(SupportVectorClassifier<T>) || type == typeof(NuSupportVectorClassifier<T>)
            || type == typeof(LinearSupportVectorClassifier<T>);
    }

    /// <summary>
    /// The class probabilities, else the decision values squashed into the range from 0 to 1 (a sigmoid for two classes, a
    /// softmax for more), else null. The squashed values rank rows and classes but are not calibrated.
    /// </summary>
    internal static Matrix<T>? OrSquashedDecisions<T>(object? classifier, Matrix<T> input)
    {
        if (Of<T>(classifier) is { } probabilistic) return probabilistic.PredictProbabilities(input);
        if (classifier is not IDecisionFunctionClassifier<T> scoring) return null;
        int classes = scoring.NumClasses;
        if (!GivesClassScores<T>(scoring, classes)) return null;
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
