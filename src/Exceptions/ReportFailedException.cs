using AiDotNet.Enums;
using AiDotNet.Models.Results;

namespace AiDotNet.Exceptions;

/// <summary>
/// Thrown when a failed report stops a build. <see cref="Result"/> holds the trained model, so a long run isn't lost;
/// <see cref="Exception.InnerException"/> is the report's own failure.
/// </summary>
public sealed class ReportFailedException<T, TInput, TOutput> : AiDotNetException
{
    internal ReportFailedException(
        BuildReport report, Exception failure, int attempts, Exception? handlerException, int? failedRank,
        AiModelResult<T, TInput, TOutput>? result, bool trainingCompleted)
        : base($"The report {report} failed{(failedRank is { } rank ? $" in process {rank}" : "")}: {failure.Message}", failure)
    {
        Report = report;
        Attempts = attempts;
        HandlerException = handlerException;
        FailedRank = failedRank;
        Result = result;
        TrainingCompleted = trainingCompleted;
    }

    /// <summary>The report that failed first.</summary>
    public BuildReport Report { get; }

    /// <summary>How often that report ran.</summary>
    public int Attempts { get; }

    /// <summary>
    /// What was trained, or null when training hadn't started. <see cref="TrainingCompleted"/> says whether it is the
    /// whole training.
    /// </summary>
    public AiModelResult<T, TInput, TOutput>? Result { get; }

    /// <summary>False when the failure cut training short, or it hadn't started.</summary>
    public bool TrainingCompleted { get; }

    /// <summary>What the <see cref="AiDotNet.Interfaces.IReportFailureHandler"/> threw, if it failed itself.</summary>
    public Exception? HandlerException { get; }

    /// <summary>The process in which the report failed, or null outside distributed training.</summary>
    public int? FailedRank { get; }
}
