namespace AiDotNet.Enums;

/// <summary>
/// What a build does when one of its reports fails, as answered by an <see cref="AiDotNet.Interfaces.IReportFailureHandler"/>.
/// </summary>
public enum ReportFailureAction
{
    /// <summary>Finish training and the other reports, then throw a
    /// <see cref="AiDotNet.Exceptions.ReportFailedException{T, TInput, TOutput}"/> that holds the result.</summary>
    Stop = 0,

    /// <summary>Go on; the report is named in the result's training notices.</summary>
    Continue = 1,

    /// <summary>Run the report again, up to <see cref="AiDotNet.Models.Options.ReportFailureOptions.MaxRetries"/> times.</summary>
    Retry = 2,

    /// <summary>End training at the end of the current epoch, skip the remaining reports and throw. Before training has
    /// started, throw at once.</summary>
    StopNow = 3,
}
