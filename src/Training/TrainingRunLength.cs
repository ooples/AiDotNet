namespace AiDotNet.Training;

/// <summary>
/// The length every training loop gives to the learning-rate schedules before its first step: the updates and epochs the
/// loop will really run, or 0 for one that is not known beforehand, for which a schedule holds its peak rate.
/// </summary>
internal static class TrainingRunLength
{
    /// <summary>Counts the updates a loop will make and the epochs, whole or partial, it will enter.</summary>
    /// <param name="updatesPerEpoch">The updates of a whole epoch, or 0 when not known.</param>
    /// <param name="epochs">The epochs left, the first of which can be partly done.</param>
    /// <param name="updateBudget">The updates after which the loop stops, or null.</param>
    /// <param name="updatesInFirstEpoch">The updates left in the first epoch, or null for a whole one.</param>
    internal static (long Updates, long Epochs) Of(
        long updatesPerEpoch, long epochs, long? updateBudget = null, long? updatesInFirstEpoch = null)
    {
        if (updatesPerEpoch <= 0) return (Math.Max(0, updateBudget ?? 0), 0);
        if (epochs <= 0) return (0, 0);

        long first = updatesInFirstEpoch ?? updatesPerEpoch;
        long all = first + updatesPerEpoch * (epochs - 1);
        if (updateBudget is not { } budget || budget >= all) return (all, epochs);
        long later = Math.Max(0, budget - first);
        return (budget, 1 + (later + updatesPerEpoch - 1) / updatesPerEpoch);
    }
}
