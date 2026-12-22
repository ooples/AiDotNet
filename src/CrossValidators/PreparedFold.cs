using AiDotNet.Preprocessing;

namespace AiDotNet.CrossValidators;

/// <summary>
/// One fold's training rows after the configured preparation, and what was learned from them for the other rows.
/// </summary>
internal sealed class PreparedFold<T, TInput, TOutput>
{
    private readonly Func<TInput, TInput>? _features;
    private readonly PreprocessingPipeline<T, TOutput, TOutput>? _targets;

    public PreparedFold(
        TInput trainingFeatures, TOutput trainingTargets, Func<TInput, TInput>? features = null,
        PreprocessingPipeline<T, TOutput, TOutput>? targets = null)
    {
        TrainingFeatures = trainingFeatures;
        TrainingTargets = trainingTargets;
        _features = features;
        _targets = targets;
    }

    /// <summary>The rows to train on. There can be more or fewer than went in.</summary>
    public TInput TrainingFeatures { get; }

    public TOutput TrainingTargets { get; }

    public TInput Features(TInput rows) => _features is null ? rows : _features(rows);

    public bool ScalesTargets => _targets is not null;

    public TOutput Targets(TOutput rows) => _targets is null ? rows : _targets.Transform(rows);

    /// <summary>Untransformed targets in the units of <see cref="ScoredPredictions"/>.</summary>
    public TOutput ScoredTargets(TOutput rows) => _targets is { SupportsInverseTransform: false } ? Targets(rows) : rows;

    /// <summary>Predictions in the original units of the targets, or as they are when those cannot be restored.</summary>
    public TOutput ScoredPredictions(TOutput predictions)
        => _targets is { SupportsInverseTransform: true } ? _targets.InverseTransform(predictions) : predictions;

    /// <summary>Row data whose own validation set went through the same transforms.</summary>
    public TrainingRowData<T, TInput, TOutput>? RowData(TrainingRowData<T, TInput, TOutput>? rowData)
    {
        if (rowData is null || rowData.ValidationFeatures is not { } features || rowData.ValidationLabels is not { } labels)
        {
            return rowData;
        }

        var prepared = TrainingRows.Copy(rowData);
        (prepared.ValidationFeatures, prepared.ValidationLabels) = (Features(features), Targets(labels));
        return prepared;
    }
}
