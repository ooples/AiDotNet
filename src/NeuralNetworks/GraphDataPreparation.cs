using AiDotNet.Data;
using AiDotNet.Preprocessing;
using AiDotNet.Preprocessing.DataPreparation;

namespace AiDotNet.NeuralNetworks;

/// <summary>The nodes of one graph, or the graphs of several, by what a training does with them.</summary>
/// <param name="Training">Learned from.</param>
/// <param name="Validation">Choose the best epoch and stop the training.</param>
/// <param name="Test">Scored after the training.</param>
/// <param name="Unused">In no split, and hidden wherever the held-out ones are hidden.</param>
internal sealed record GraphSplitRows(int[] Training, int[] Validation, int[] Test, int[] Unused)
{
    /// <summary>Checks a split that comes from outside: every row exists and is used once.</summary>
    internal GraphSplitRows Checked(int count, string source)
    {
        var seen = new HashSet<int>();
        foreach (int row in Training.Concat(Validation).Concat(Test))
        {
            if (row < 0 || row >= count) throw new InvalidOperationException($"{source} chose row {row}, but the rows are numbered 0 to {count - 1}.");
            if (!seen.Add(row))
            {
                throw new NotSupportedException(
                    $"{source} chose row {row} more than once, as sampling with repeats does. Training on graphs uses every node or graph "
                    + "at most once.");
            }
        }

        if (Training.Length == 0) throw new InvalidOperationException($"{source} left nothing to learn from.");
        return this;
    }
}

/// <summary>
/// What the build does to the node features and labels of graphs before training: how it splits them, and the
/// transformations it fits on the training part.
/// </summary>
/// <typeparam name="T">The numeric type of the graphs.</typeparam>
internal sealed class GraphDataPreparation<T>(
    PreprocessingPipeline<T, Tensor<T>, Tensor<T>>? features,
    PreprocessingPipeline<T, Tensor<T>, Tensor<T>>? labels,
    IDataSplitter<T>? splitter)
{
    internal bool HasSplitter => splitter is not null;

    /// <summary>
    /// The same transformations for a fold, which brings its own split. Fitting them there also changes them here, so
    /// <see cref="GraphTrainingSet{T}.FitPreparationAgain"/> follows the last fold.
    /// </summary>
    internal GraphDataPreparation<T> ForFold() => new(features, labels, splitter: null);

    /// <summary>Splits node numbers, or graph numbers, with the configured splitter.</summary>
    /// <param name="rows">The node features, or null when whole graphs are split.</param>
    /// <param name="targets">The labels with one row per item, or null when graphs with node labels are split.</param>
    /// <param name="count">The number of nodes or graphs.</param>
    internal GraphSplitRows Split(Tensor<T>? rows, Tensor<T>? targets, int count)
    {
        if (splitter is null) throw new InvalidOperationException("No data splitter is configured.");
        string name = $"The data splitter '{splitter.Description}'";
        if (splitter.RequiresLabels && targets is null)
            throw new NotSupportedException($"{name} needs one label for each graph, but these graphs have labels for their nodes.");
        var x = (rows ?? RowNumbers(count)).ToMatrix();
        var y = targets is null ? null : ClassNumbers(targets);
        var split = splitter.Split(x, y);
        if (split.ValidationIndices is { } validation)
            return new GraphSplitRows(split.TrainIndices, validation, split.TestIndices, []).Checked(count, name);

        // A splitter of two parts splits its training part once more, so that early stopping never sees the test part.
        var outer = new GraphSplitRows(split.TrainIndices, [], split.TestIndices, []).Checked(count, name);
        try
        {
            var inner = splitter.Split(BatchGather.Rows(x, outer.Training), y is null ? null : BatchGather.Elements(y, outer.Training));
            int[] Rows(int[] chosen) => chosen.Select(row => outer.Training[row]).ToArray();
            return new GraphSplitRows(
                Rows(inner.TrainIndices), Rows(inner.ValidationIndices ?? inner.TestIndices), outer.Test, []).Checked(count, name);
        }
        catch (Exception ex) when (ex is ArgumentException or InvalidOperationException)
        {
            System.Diagnostics.Trace.TraceWarning(
                $"[AiDotNet] {name} could not split its training part once more, so there is no validation part: {ex.Message}");
            return outer;
        }
    }

    /// <summary>Fits the transformations on the training rows.</summary>
    internal void Fit(Tensor<T> trainingFeatures, Tensor<T> trainingLabels)
    {
        features?.Fit(trainingFeatures);
        labels?.Fit(trainingLabels);
    }

    internal Tensor<T> Features(Tensor<T> rows) => features is null ? rows : SameRows(features.Transform(rows), rows, "ConfigurePreprocessing");

    internal Tensor<T> Labels(Tensor<T> rows) => labels is null ? rows : SameRows(labels.Transform(rows), rows, "ConfigureTargetScaling");

    /// <summary>Puts scaled labels or predictions back into their own units, where the scaling can be undone.</summary>
    internal Tensor<T> InOwnUnits(Tensor<T> rows) => labels is { SupportsInverseTransform: true } ? labels.InverseTransform(rows) : rows;

    /// <summary>The number of the class of each row, or the only column.</summary>
    internal static Vector<T> ClassNumbers(Tensor<T> labels)
    {
        if (labels.Shape[1] == 1) return labels.ToVector();
        int[] classes = AiDotNetEngine.Current.TensorArgMax(labels, 1).ToVector().ToArray();
        return new Vector<T>(ConversionsHelper.FromDoubles<T>(Array.ConvertAll(classes, number => (double)number)));
    }

    internal static Tensor<T> RowNumbers(int count)
        => new([count, 1], new Vector<T>(ConversionsHelper.FromDoubles<T>(Enumerable.Range(0, count).Select(row => (double)row).ToArray())));

    private static Tensor<T> SameRows(Tensor<T> changed, Tensor<T> rows, string setting)
        => changed.Rank == 2 && changed.Shape[0] == rows.Shape[0]
            ? changed
            : throw new InvalidOperationException(
                $"The transformation of {setting} must keep one row for each node or graph: it turned [{string.Join(", ", rows.Shape.ToArray())}] "
                + $"into [{string.Join(", ", changed.Shape.ToArray())}].");
}
