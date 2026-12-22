namespace AiDotNet.LearningRateSchedulers;

/// <summary>
/// A paper's per-step schedule, which is built with its optimizer and rebuilt for the length of the run once that is known.
/// </summary>
internal sealed class PaperSchedule
{
    private readonly Func<int, ILearningRateScheduler?> _build;

    /// <param name="scheduler">The scheduler the optimizer was built with.</param>
    /// <param name="build">Builds the same schedule for a number of optimizer steps.</param>
    internal PaperSchedule(ILearningRateScheduler scheduler, Func<int, ILearningRateScheduler?> build)
    {
        Scheduler = scheduler;
        _build = build;
    }

    /// <summary>The scheduler built last. Another one on the optimizer was set by the user.</summary>
    internal ILearningRateScheduler Scheduler { get; private set; }

    /// <summary>The scheduler for a run of <paramref name="steps"/> optimizer steps.</summary>
    internal ILearningRateScheduler FitTo(long steps)
    {
        Scheduler = _build((int)Math.Min(int.MaxValue, Math.Max(1, steps))) ?? Scheduler;
        return Scheduler;
    }
}
