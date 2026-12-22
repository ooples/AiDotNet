using AiDotNet.Optimizers;

namespace AiDotNet.CrossValidators;

/// <summary>
/// The training of a cross-validated trial's folds, kept so that a search that promotes the trial goes on with each of
/// them: every fold has its own model and its own optimizer.
/// </summary>
internal sealed class FoldRuns<T, TInput, TOutput>
{
    /// <summary>One list for each time the validator trains a set of folds.</summary>
    public List<List<FoldRun<T, TInput, TOutput>>> Validations { get; } = new();

    private Func<IFullModel<T, TInput, TOutput>, OptimizerBase<T, TInput, TOutput>>? _createOptimizer;
    private int _next;

    /// <summary>The epoch of the whole run to stop at for now, or null to train to the end.</summary>
    public int? PauseAfterEpochs { get; private set; }

    /// <summary>Whether the validator trained its folds here in this stage, and not in some way of its own.</summary>
    public bool Used => _next > 0;

    public void BeginStage(
        int? pauseAfterEpochs, Func<IFullModel<T, TInput, TOutput>, OptimizerBase<T, TInput, TOutput>> createOptimizer)
    {
        PauseAfterEpochs = pauseAfterEpochs;
        _createOptimizer = createOptimizer;
        _next = 0;
    }

    /// <summary>The folds to go on with; an empty list to fill in the first stage.</summary>
    public List<FoldRun<T, TInput, TOutput>> NextValidation()
    {
        if (_next == Validations.Count) Validations.Add(new List<FoldRun<T, TInput, TOutput>>());
        return Validations[_next++];
    }

    public FoldRun<T, TInput, TOutput> Start(
        int[] trainingRows, int[] validationRows, IFullModel<T, TInput, TOutput> model)
    {
        var createOptimizer = _createOptimizer ?? throw new InvalidOperationException("The folds have no stage to train in.");
        return new FoldRun<T, TInput, TOutput>(trainingRows, validationRows, model, createOptimizer(model));
    }
}

/// <summary>One fold in training.</summary>
internal sealed class FoldRun<T, TInput, TOutput>
{
    public FoldRun(
        int[] trainingRows, int[] validationRows, IFullModel<T, TInput, TOutput> model,
        OptimizerBase<T, TInput, TOutput> optimizer)
    {
        TrainingRows = trainingRows;
        ValidationRows = validationRows;
        Model = model;
        Optimizer = optimizer;
    }

    public int[] TrainingRows { get; }

    public int[] ValidationRows { get; }

    public IFullModel<T, TInput, TOutput> Model { get; }

    public OptimizerBase<T, TInput, TOutput> Optimizer { get; }

    /// <summary>The transforms fitted in the first stage and the rows they gave; null when nothing is configured.</summary>
    public PreparedFold<T, TInput, TOutput>? Prepared { get; set; }

    /// <summary>Whether a fold loaded from a file has nothing left to train, so that it only has to be scored.</summary>
    public bool HasEnded { get; set; }

    /// <summary>The scores of a fold that has nothing left to train, or null.</summary>
    public FoldResult<T, TInput, TOutput>? Finished { get; set; }
}
