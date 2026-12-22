using AiDotNet.Enums;
using AiDotNet.Interfaces;

namespace AiDotNet.Models.Options;

/// <summary>
/// Which failed reports stop a build, and how. Without these options a failed report is only named in the result's
/// training notices.
/// </summary>
/// <remarks>
/// <para>In distributed training, give every process the same options: they agree with each other on when to stop.</para>
/// </remarks>
public class ReportFailureOptions
{
    /// <summary>
    /// The reports whose failure stops the build, or is put to <see cref="Handler"/>. Default:
    /// <see cref="BuildReport.All"/>, which means every report that is configured. Naming a single report that isn't
    /// configured makes the build throw at its start.
    /// </summary>
    public BuildReport StopOn { get; set; } = BuildReport.All;

    /// <summary>Decides per failure. Default: null, which means stop.</summary>
    public IReportFailureHandler? Handler { get; set; }

    /// <summary>
    /// How often a report runs again when <see cref="Handler"/> answers <see cref="ReportFailureAction.Retry"/>. After that
    /// the build stops. Default: 3.
    /// </summary>
    public int MaxRetries { get; set; } = 3;

    /// <summary>
    /// Asks the training monitor for issues after every this many optimizer steps, besides at the end of every epoch, so
    /// that a long epoch can be cut short. Default: 0 (only at the end of an epoch).
    /// </summary>
    /// <remarks>
    /// Training also ends there when the monitor finds an issue, as it does at the end of an epoch. A model that is fitted
    /// in one go has no steps to stop between.
    /// </remarks>
    public int MonitorCheckEveryNSteps { get; set; }

    /// <summary>
    /// In distributed training, whether every process throws when a report stops the build in one of them. Default: false
    /// (only the one where it failed). Set it to the same value in every process: they exchange a message at the end.
    /// </summary>
    public bool AllRanksThrow { get; set; }

    /// <summary>Checks the values.</summary>
    /// <exception cref="ArgumentOutOfRangeException"><see cref="StopOn"/> has an unknown flag, or
    /// <see cref="MaxRetries"/> or <see cref="MonitorCheckEveryNSteps"/> is negative.</exception>
    public void Validate()
    {
        if ((StopOn & ~BuildReport.All) != 0)
            throw new ArgumentOutOfRangeException(nameof(StopOn), StopOn, "StopOn has a flag that is no BuildReport.");
        if (MaxRetries < 0)
            throw new ArgumentOutOfRangeException(nameof(MaxRetries), MaxRetries, "MaxRetries must not be negative.");
        if (MonitorCheckEveryNSteps < 0)
        {
            throw new ArgumentOutOfRangeException(
                nameof(MonitorCheckEveryNSteps), MonitorCheckEveryNSteps, "MonitorCheckEveryNSteps must not be negative.");
        }
    }
}
