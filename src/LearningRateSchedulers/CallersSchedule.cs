using System.Runtime.CompilerServices;

namespace AiDotNet.LearningRateSchedulers;

/// <summary>
/// Which schedules a caller chose, as opposed to one a network's recipe made. A recipe's schedule may be fitted to the
/// length of a run; a caller's stays as it is, also after the network was saved and loaded.
/// </summary>
internal static class CallersSchedule
{
    private static readonly ConditionalWeakTable<ILearningRateScheduler, object> s_schedules = new();

    public static void Mark(ILearningRateScheduler? schedule)
    {
        if (schedule is not null) s_schedules.GetValue(schedule, _ => new object());
    }

    public static bool Is(ILearningRateScheduler? schedule) => schedule is not null && s_schedules.TryGetValue(schedule, out _);
}
