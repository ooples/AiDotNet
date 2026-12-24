using AiDotNet.Classification.Ordinal;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Classification;

/// <summary>
/// What the models that train one yes-or-no classifier per label share: the default base model and the order of a chain.
/// </summary>
internal static class LabelChain
{
    /// <summary>
    /// Logistic regression with an L2 penalty of 1, scikit-learn's default (C = 1). With two classes the ordinal model is plain
    /// logistic regression.
    /// </summary>
    /// <remarks>
    /// Gaussian naive Bayes suits a chain badly: an earlier label is constant within a class, so it gets hardly any variance and
    /// then outweighs all real features.
    /// </remarks>
    internal static IClassifier<T> DefaultBase<T>()
        => new OrdinalLogisticRegression<T>(new OrdinalLogisticRegressionOptions<T> { Regularization = 1.0 });

    /// <summary>The given order after a check, else a shuffled one, else 0, 1, 2 and so on.</summary>
    internal static int[] Order(int[]? given, bool shuffle, Random random, int labels)
    {
        var order = Enumerable.Range(0, labels).ToArray();
        if (given is not null)
        {
            if (!given.OrderBy(label => label).SequenceEqual(order))
            {
                throw new ArgumentException(
                    $"The chain order must name each of the {labels} labels once, from 0 to {labels - 1}, but is [{string.Join(", ", given)}].");
            }

            return given.ToArray();
        }

        for (int i = labels - 1; shuffle && i > 0; i--)
        {
            int j = random.Next(i + 1);
            (order[i], order[j]) = (order[j], order[i]);
        }

        return order;
    }

    /// <summary>The decision value for "label present", higher meaning more likely, or null when the link has none.</summary>
    internal static Vector<T>? PositiveDecision<T>(IClassifier<T> link, Matrix<T> input)
    {
        if (link is not IDecisionFunctionClassifier<T> scoring) return null;
        var decisions = scoring.DecisionFunction(input);
        return decisions.Columns == 1 ? decisions.GetColumn(0) : null;
    }
}
