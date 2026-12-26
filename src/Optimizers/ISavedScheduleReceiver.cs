using AiDotNet.LearningRateSchedulers;

namespace AiDotNet.Optimizers;

/// <summary>An optimizer that takes the learning-rate schedule of a saved model, whatever types it works with.</summary>
internal interface ISavedScheduleReceiver
{
    /// <summary>Continues on <paramref name="saved"/>, or on no schedule when it is null.</summary>
    /// <param name="saved">The schedule at the position training left it.</param>
    /// <param name="onUndo">Takes what puts the replaced schedule back, for a load that is rejected after all.</param>
    void ReceiveSavedSchedule(ILearningRateScheduler? saved, Action<Action> onUndo);
}
