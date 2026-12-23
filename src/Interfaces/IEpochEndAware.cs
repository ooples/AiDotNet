namespace AiDotNet.Interfaces;

/// <summary>
/// A model that must finish something at the end of each epoch, such as a step on samples whose gradients it has collected but
/// not applied yet, or a learning rate that falls per epoch.
/// </summary>
/// <remarks>
/// <c>AiModelBuilder</c> calls it after the epoch's last training sample and before the held-out evaluation, so that the
/// evaluation, early stopping and the best model's snapshot see the finished step.
/// </remarks>
internal interface IEpochEndAware
{
    /// <summary>Finishes the epoch.</summary>
    void OnEpochEnd();
}
