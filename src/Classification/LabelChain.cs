using AiDotNet.Classification.Meta;
using AiDotNet.Classification.Ordinal;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Classification;

/// <summary>What <see cref="LabelChain.Predict"/> returns for every link.</summary>
internal enum LabelChainOutput
{
    /// <summary>The predicted label, 0 or 1.</summary>
    Label,

    /// <summary>The probability of the label, or the predicted label when the link has no probabilities.</summary>
    Probability,

    /// <summary>The probability, else the decision value, else the predicted label: whatever ranks the labels best.</summary>
    Rank,
}

/// <summary>
/// What the models that train one yes-or-no classifier per label share: the default base model, and training and running a chain.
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
    /// <param name="usedSeed">The seed of the shuffle, or null when nothing was shuffled.</param>
    internal static int[] Order<T>(ClassifierChainOptions<T> options, int labels, out int? usedSeed)
    {
        usedSeed = null;
        var order = Enumerable.Range(0, labels).ToArray();
        if (options.Order is { } given)
        {
            if (!given.OrderBy(label => label).SequenceEqual(order))
            {
                throw new ArgumentException(
                    $"The chain order must name each of the {labels} labels once, from 0 to {labels - 1}, but is [{string.Join(", ", given)}].");
            }

            return given.ToArray();
        }

        if (!options.RandomOrder || labels < 2) return order;
        var random = FitSeed.Start(options.Seed, out int used);
        usedSeed = used;
        for (int i = labels - 1; i > 0; i--)
        {
            int j = random.Next(i + 1);
            (order[i], order[j]) = (order[j], order[i]);
        }

        return order;
    }

    /// <summary>Trains one link per label. <paramref name="labels"/> and the result are in chain order.</summary>
    internal static IClassifier<T>[] Train<T>(
        Matrix<T> x, IReadOnlyList<Vector<T>> labels, Func<IClassifier<T>> create, ClassifierChainOptions<T> options)
    {
        options.Validate();
        var links = new IClassifier<T>[labels.Count];
        var previous = new List<Vector<T>>(labels.Count);
        for (int i = 0; i < links.Length; i++)
        {
            var rows = Append(x, previous);
            links[i] = create();
            if (i == 0) Require(links[i], options.ChainMethod);
            links[i].Train(rows, labels[i]);
            if (i + 1 == links.Length) break;
            previous.Add(options.CrossValidationFolds is { } folds
                ? HeldOut(rows, labels[i], create, folds, options.ChainMethod)
                : labels[i]);
        }

        return links;
    }

    /// <summary>Runs the chain. <paramref name="links"/> and the result are in chain order.</summary>
    internal static Vector<T>[] Predict<T>(
        Matrix<T> x, IReadOnlyList<IClassifier<T>> links, ClassifierChainMethod method, LabelChainOutput output)
    {
        var results = new Vector<T>[links.Count];
        var previous = new List<Vector<T>>(links.Count);
        for (int i = 0; i < results.Length; i++)
        {
            var link = links[i];
            var rows = Append(x, previous);
            Vector<T>? label = null;
            Vector<T> Label() => label ??= Labels(link, rows);
            results[i] = output switch
            {
                LabelChainOutput.Probability => Probability(link, rows) ?? Label(),
                LabelChainOutput.Rank => Probability(link, rows) ?? Decision(link, rows) ?? Label(),
                _ => Label(),
            };
            if (i + 1 < results.Length)
            {
                previous.Add(method == ClassifierChainMethod.Predict ? Label() : Handed(link, rows, method));
            }
        }

        return results;
    }

    // What a link hands on, for rows it was not trained on: every fold is predicted by a model trained on the other folds.
    private static Vector<T> HeldOut<T>(
        Matrix<T> x, Vector<T> labels, Func<IClassifier<T>> create, int folds, ClassifierChainMethod method)
    {
        int[] foldOf = Folds(labels, folds);
        T[] all = labels.ToArray();
        var values = new T[all.Length];
        for (int fold = 0; fold < folds; fold++)
        {
            int[] held = Enumerable.Range(0, foldOf.Length).Where(row => foldOf[row] == fold).ToArray();
            int[] kept = Enumerable.Range(0, foldOf.Length).Where(row => foldOf[row] != fold).ToArray();
            if (held.Length == 0) continue;
            var model = create();
            model.Train(x.GetRows(kept), new Vector<T>(Array.ConvertAll(kept, row => all[row])));
            T[] handed = Handed(model, x.GetRows(held), method).ToArray();
            for (int i = 0; i < held.Length; i++) values[held[i]] = handed[i];
        }

        return new Vector<T>(values);
    }

    /// <summary>
    /// The fold of every row, as scikit-learn's StratifiedKFold without shuffling deals them: every fold gets its share of each
    /// class, and within a class the first rows go to the first fold.
    /// </summary>
    internal static int[] Folds<T>(Vector<T> labels, int folds)
    {
        T[] all = labels.ToArray();
        var classes = Enumerable.Range(0, all.Length).GroupBy(row => all[row]).Select(rows => rows.ToArray()).ToArray();
        int largest = classes.Length == 0 ? 0 : classes.Max(rows => rows.Length);
        if (largest < folds)
        {
            throw new ArgumentException(
                $"CrossValidationFolds is {folds}, but no class of a label has more than {largest} rows. Lower it.");
        }

        var foldOf = new int[all.Length];
        int start = 0;
        foreach (int[] rows in classes)
        {
            int next = 0;
            for (int fold = 0; fold < folds; fold++)
            {
                // Deal the sorted labels out like cards; this fold's share of the class is what lands on it.
                int first = ((fold - start) % folds + folds) % folds;
                int share = first < rows.Length ? 1 + (rows.Length - 1 - first) / folds : 0;
                for (int i = 0; i < share; i++) foldOf[rows[next++]] = fold;
            }

            start += rows.Length;
        }

        return foldOf;
    }

    internal static Matrix<T> Append<T>(Matrix<T> x, IReadOnlyList<Vector<T>> previous)
    {
        if (previous.Count == 0) return x;
        var parts = new Tensor<T>[previous.Count + 1];
        parts[0] = Tensor<T>.FromMatrix(x);
        for (int p = 0; p < previous.Count; p++) parts[p + 1] = previous[p].AsTensor().Reshape(x.Rows, 1);
        return AiDotNetEngine.Current.TensorConcatenate(parts, 1).ToMatrix();
    }

    private static void Require<T>(IClassifier<T> link, ClassifierChainMethod method)
    {
        bool gives = method switch
        {
            ClassifierChainMethod.Predict => true,
            ClassifierChainMethod.DecisionFunction => link is IDecisionFunctionClassifier<T>,
            _ => link is OrdinalClassifierBase<T> || ClassifierProbabilities.Of<T>(link) is not null,
        };
        if (!gives) throw Missing(link, method);
    }

    private static InvalidOperationException Missing<T>(IClassifier<T> link, ClassifierChainMethod method) => new(
        $"ChainMethod is {method}, but the base classifier {TrainingWeights.NameOf(link)} gives no "
        + (method == ClassifierChainMethod.DecisionFunction ? "decision values." : "probabilities.")
        + " Use another base classifier or ChainMethod.");

    private static Vector<T> Handed<T>(IClassifier<T> link, Matrix<T> rows, ClassifierChainMethod method) => method switch
    {
        ClassifierChainMethod.Predict => Labels(link, rows),
        ClassifierChainMethod.DecisionFunction => Decision(link, rows) ?? throw Missing(link, method),
        ClassifierChainMethod.PredictProbability => Probability(link, rows) ?? throw Missing(link, method),
        _ => Logarithm(Probability(link, rows) ?? throw Missing(link, method)),
    };

    private static Vector<T> Labels<T>(IClassifier<T> link, Matrix<T> rows)
    {
        var predicted = link.Predict(rows).AsTensor();
        var half = new Tensor<T>(new[] { predicted.Length });
        var engine = AiDotNetEngine.Current;
        engine.TensorFill(half, MathHelper.GetNumericOperations<T>().FromDouble(0.5));
        return engine.TensorGreaterEqual(predicted, half).ToVector();
    }

    private static Vector<T>? Probability<T>(IClassifier<T> link, Matrix<T> rows)
        => ClassifierProbabilities.Predict<T>(link, rows) is { } probabilities
            ? PositiveClassProbability.Extract(link, probabilities)
            : null;

    // The decision value for "label present", higher meaning more likely, or null when the link has none.
    private static Vector<T>? Decision<T>(IClassifier<T> link, Matrix<T> rows)
    {
        if (link is not IDecisionFunctionClassifier<T> scoring) return null;
        var decisions = scoring.DecisionFunction(rows);
        return decisions.Columns == 1 ? decisions.GetColumn(0) : null;
    }

    private static Vector<T> Logarithm<T>(Vector<T> probabilities)
        => DoubleArrays.ToVector<T>(Array.ConvertAll(DoubleArrays.From(probabilities), p => Math.Log(Math.Max(p, 1e-15))));
}
