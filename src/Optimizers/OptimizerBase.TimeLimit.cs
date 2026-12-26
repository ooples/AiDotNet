using System.Diagnostics;

namespace AiDotNet.Optimizers;

// OptimizationAlgorithmOptions.MaxTrainingTime: the clock of one training, asked between batches and after each epoch.
public abstract partial class OptimizerBase<T, TInput, TOutput>
{
    private Stopwatch? _trainingTime;

    /// <summary>Whether the next run shares the time of the last one, as the final fit on all rows does.</summary>
    internal bool ContinuesTimeLimit { get; set; }

    /// <summary>Whether a run started its clock since <see cref="ForgetTimeLimit"/>.</summary>
    internal bool TimeLimitStarted => _trainingTime is not null;

    /// <summary>Whether the time limit ended the last run, or cut off part of its last epoch.</summary>
    internal bool StoppedByTimeLimit { get; private set; }

    /// <summary>Whether the time is used up.</summary>
    internal bool TimeLimitReached
        => _trainingTime is { } time && Options.MaxTrainingTime is { } limit && time.Elapsed >= limit;

    /// <summary>Starts the clock of a run, unless it continues the last one.</summary>
    internal void StartTimeLimit()
    {
        StoppedByTimeLimit = false;
        if (ContinuesTimeLimit) return;
        _trainingTime = Options.MaxTrainingTime is null ? null : Stopwatch.StartNew();
    }

    internal void ForgetTimeLimit()
    {
        _trainingTime = null;
        StoppedByTimeLimit = false;
    }

    /// <summary>Whether an epoch ends before its next batch because the time is used up.</summary>
    internal bool TimeLimitCutsEpoch()
    {
        if (!TimeLimitReached) return false;
        StoppedByTimeLimit = true;
        return true;
    }

    /// <summary>Whether the run ends after this epoch because the time is used up; the reason is then recorded.</summary>
    /// <param name="epoch">The epoch that ended, counted from 0.</param>
    internal bool TimeLimitEndsRun(int epoch)
    {
        // A limit that passes during the last planned epoch changes nothing.
        if (!TimeLimitReached || (!StoppedByTimeLimit && epoch + 1 >= Options.MaxIterations)) return false;
        StoppedByTimeLimit = true;
        EarlyStopReason = $"the time limit of {Options.MaxTrainingTime} was reached in epoch {epoch + 1}";
        return true;
    }
}
