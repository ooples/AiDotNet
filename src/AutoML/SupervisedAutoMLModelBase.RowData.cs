using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.Models.Inputs;
using AiDotNet.NeuralNetworks;

namespace AiDotNet.AutoML;

// Sample weights and other per-row data during a search: which candidates can use them, and how they follow their rows.
public abstract partial class SupervisedAutoMLModelBase<T, TInput, TOutput>
{
    /// <summary>The running search's row data, in the order of its training rows.</summary>
    private TrainingRowData<T, TInput, TOutput>? _rowData;

    /// <summary>Whether the query groups decide the folds, so that a candidate need not use them itself.</summary>
    internal bool GroupsDecideTheFolds => CrossValidationOptions?.ValidationType == CrossValidationType.GroupKFold;

    /// <inheritdoc/>
    /// <remarks>
    /// <para>
    /// Every trial, every fold and every member of a final ensemble trains with the entries of its own rows.
    /// </para>
    /// <para>
    /// A candidate that cannot use a validation set is still tried, because the search uses the set to score it. In the
    /// same way <see cref="CrossValidationType.GroupKFold"/> uses the query groups to keep each group in one fold.
    /// </para>
    /// </remarks>
    public override async Task<IFullModel<T, TInput, TOutput>> SearchWithRowDataAsync(
        TInput inputs,
        TOutput targets,
        TInput validationInputs,
        TOutput validationTargets,
        TrainingRowData<T, TInput, TOutput> rowData,
        TimeSpan timeLimit,
        CancellationToken cancellationToken = default)
    {
        if (rowData is null) throw new ArgumentNullException(nameof(rowData));
        if (TrainingRows.IsEmpty(rowData))
        {
            return await SearchAsync(
                inputs, targets, validationInputs, validationTargets, timeLimit, cancellationToken).ConfigureAwait(false);
        }

        TrainingRows.Validate(rowData, ConversionsHelper.GetSampleCount<T, TInput>(inputs));
        if (Interlocked.CompareExchange(ref _rowData, rowData, null) is not null)
        {
            throw new InvalidOperationException("This search is already running with row data.");
        }

        List<Type>? configured = null;
        try
        {
            PrepareDefaults(inputs, targets);
            CheckCrossValidation(targets, rowData.QueryGroups is not null);
            configured = await SkipCandidatesThatCannotUseAsync(rowData).ConfigureAwait(false);
            return await SearchAsync(
                inputs, targets, validationInputs, validationTargets, timeLimit, cancellationToken).ConfigureAwait(false);
        }
        finally
        {
            if (configured is not null) SetCandidates(configured);
            _rowData = null;
        }
    }

    /// <summary>Fills in the metric and the candidates that the search would choose itself.</summary>
    private protected virtual void PrepareDefaults(TInput inputs, TOutput targets) => EnsureDefaultOptimizationMetric(targets);

    /// <summary>Removes the candidates that cannot use the row data, and reports why.</summary>
    /// <returns>The candidates as they were.</returns>
    private async Task<List<Type>> SkipCandidatesThatCannotUseAsync(TrainingRowData<T, TInput, TOutput> rowData)
    {
        List<Type> candidates;
        lock (_lock) candidates = _candidateModels.ToList();

        var skipped = new Dictionary<Type, string>();
        foreach (var candidate in candidates.Distinct())
        {
            if (await WhyItCannotUseAsync(candidate, rowData).ConfigureAwait(false) is { } reason)
            {
                skipped[candidate] = reason;
                ReportSkippedCandidate(candidate, reason);
            }
        }

        if (skipped.Count > 0 && candidates.All(skipped.ContainsKey))
        {
            throw new NotSupportedException(
                $"No candidate model can use the row data. {string.Join(" ", skipped.Values)}");
        }

        if (skipped.Count > 0) SetCandidates(candidates.Where(candidate => !skipped.ContainsKey(candidate)).ToList());
        return candidates;
    }

    private async Task<string?> WhyItCannotUseAsync(Type candidate, TrainingRowData<T, TInput, TOutput> rowData)
    {
        IFullModel<T, TInput, TOutput> model;
        try
        {
            model = await CreateModelAsync(
                candidate, new Dictionary<string, object> { [ModelTypeKey] = candidate }).ConfigureAwait(false);
        }
        catch (Exception ex) when (ex is ArgumentException or InvalidOperationException or NotSupportedException)
        {
            // It may need sampled settings. If it cannot be created at all, its trials report that.
            return null;
        }

        try
        {
            if (TrainingRows.ForSearchedModel(model, rowData, GroupsDecideTheFolds) is { } needed)
            {
                TrainingRows.RequireSupport(model, needed);
            }

            return null;
        }
        catch (NotSupportedException ex)
        {
            return ex.Message;
        }
        finally
        {
            (model as IDisposable)?.Dispose();
        }
    }

    private void SetCandidates(List<Type> candidates)
    {
        lock (_lock)
        {
            _candidateModels.Clear();
            _candidateModels.AddRange(candidates);
        }
    }

    /// <summary>The row data of a trial that trains on part of the rows, or on all of them.</summary>
    private TrainingRowData<T, TInput, TOutput>? SelectedRowData((int[] Rows, int Of)? selectedRows)
        => selectedRows is { } part ? TrainingRows.Select(_rowData, part.Rows) : _rowData;

    /// <summary>The running search's row data, or null.</summary>
    private protected TrainingRowData<T, TInput, TOutput>? RowData => _rowData;

    private void TrainCandidate(
        IFullModel<T, TInput, TOutput> model, TInput inputs, TOutput targets, TrainingRowData<T, TInput, TOutput>? rowData)
    {
        if (TrainingRows.ForSearchedModel(model, rowData, GroupsDecideTheFolds) is { } used)
        {
            TrainingRows.Train(model, inputs, targets, used);
            return;
        }

        // A network trains in batches; every other model trains on all rows at once.
        NeuralBatchHelper.TrainMaybeBatched(model, inputs, targets);
    }
}
