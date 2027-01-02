using AiDotNet.LearningRateSchedulers;

namespace AiDotNet.Optimizers;

/// <summary>An optimizer that takes the learning-rate schedule of a saved model, whatever types it works with.</summary>
internal interface ISavedScheduleReceiver
{
    /// <summary>Continues on <paramref name="saved"/>, or on no schedule when it is null.</summary>
    /// <param name="saved">The schedule at the position training left it.</param>
    /// <param name="onUndo">Takes what puts the replaced schedule back, for a load that is rejected after all.</param>
    void ReceiveSavedSchedule(ILearningRateScheduler? saved, Action<Action> onUndo);

    /// <summary>
    /// Takes the paper recipe's hooks of <paramref name="source"/>, an optimizer of the same type this one was rebuilt
    /// from for a copy of its model: whether the schedule in use is the recipe's, the recipe's schedule for a run of a
    /// given length and its fit to a batch size. Options cannot carry them, so without this a copy kept the schedule's
    /// position but not its owner, and training it again ran on past the end of the earlier run's schedule (at its
    /// final rate, 0 for a cosine decay) where the original and a loaded model fit the schedule to the longer run.
    /// </summary>
    /// <param name="source">The optimizer this one copies.</param>
    void AdoptRecipeOf(object source);
}
