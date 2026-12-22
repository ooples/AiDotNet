using AiDotNet.Enums;

namespace AiDotNet.Interfaces;

/// <summary>
/// Decides what a build does when a report that <see cref="AiDotNet.Models.Options.ReportFailureOptions.StopOn"/> names fails.
/// </summary>
/// <remarks>
/// <para><b>For Beginners:</b> a report, such as the drift report, can fail while the model itself is fine. With this you
/// choose per failure: stop, go on without the report, or try it again.</para>
/// </remarks>
public interface IReportFailureHandler
{
    /// <summary>Called on every failure, also of a repeated attempt.</summary>
    /// <param name="report">The report that failed: always a single flag.</param>
    /// <param name="exception">The failure. A <see cref="NotSupportedException"/> also stands for a report that doesn't
    /// cover the data or the model.</param>
    /// <param name="attempts">How often the report has run so far: 1 at the first failure.</param>
    /// <returns>What to do. An exception thrown here counts as <see cref="ReportFailureAction.Stop"/>, except an
    /// <see cref="OperationCanceledException"/>, which passes through.</returns>
    ReportFailureAction OnReportFailed(BuildReport report, Exception exception, int attempts);
}
