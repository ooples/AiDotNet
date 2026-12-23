namespace AiDotNet.Interfaces;

/// <summary>
/// Implemented by models that have something to tell the caller about their last training, for the result's TrainingNotices.
/// </summary>
internal interface ITrainingNoticeSource
{
    /// <summary>Gets what the last training has to report; empty when there is nothing.</summary>
    IReadOnlyList<string> TrainingNotices { get; }
}
