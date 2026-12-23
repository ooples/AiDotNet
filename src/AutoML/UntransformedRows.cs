using AiDotNet.CrossValidators;
using AiDotNet.Models.Inputs;

namespace AiDotNet.AutoML;

/// <summary>
/// The search's training rows before any transform, so that a cross-validated trial can fit the transforms on the
/// training rows of each fold.
/// </summary>
internal sealed class UntransformedRows<T, TInput, TOutput>
{
    private readonly Func<TInput, TOutput, PreparedFold<T, TInput, TOutput>> _prepare;
    private readonly bool _rowsKept;
    private readonly object _preparing = new();

    /// <param name="features">The features of the training rows.</param>
    /// <param name="targets">Their targets.</param>
    /// <param name="rowsKept">Whether the transformed training rows are these rows, one for one.</param>
    /// <param name="prepare">Fits the transforms on a fold's training rows.</param>
    /// <param name="rowData">The rows' weights and other per-row data, or null. Its validation set is untransformed too.</param>
    public UntransformedRows(
        TInput features, TOutput targets, bool rowsKept, Func<TInput, TOutput, PreparedFold<T, TInput, TOutput>> prepare,
        TrainingRowData<T, TInput, TOutput>? rowData = null)
    {
        Features = features;
        Targets = targets;
        _rowsKept = rowsKept;
        _prepare = prepare;
        RowData = rowData;
    }

    public TInput Features { get; }

    public TOutput Targets { get; }

    public TrainingRowData<T, TInput, TOutput>? RowData { get; }

    // Trials can run in parallel, and data preparation is one shared object.
    public PreparedFold<T, TInput, TOutput> Prepare(TInput features, TOutput targets)
    {
        lock (_preparing) return _prepare(features, targets);
    }

    /// <summary>The rows for a trial on part of the data.</summary>
    /// <param name="selected">The transformed rows the trial trains on, and how many there are; null for all.</param>
    /// <param name="count">How many rows there are here.</param>
    public int[] RowsFor((int[] Rows, int Of)? selected, int count)
    {
        if (selected is not { } part) return Enumerable.Range(0, count).ToArray();
        if (_rowsKept) return part.Rows.ToArray();

        // Data preparation added or removed rows, so take the same share, spread evenly.
        int share = Math.Max(1, (int)Math.Round(count * (double)part.Rows.Length / part.Of));
        return Enumerable.Range(0, share).Select(i => (int)((long)i * count / share)).ToArray();
    }
}
