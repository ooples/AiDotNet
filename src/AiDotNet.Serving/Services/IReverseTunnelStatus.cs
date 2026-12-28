using System;
using AiDotNet.Serving.Configuration;

namespace AiDotNet.Serving.Services;

/// <summary>
/// Read-only runtime status of the optional managed reverse tunnel.
/// Never exposes tunnel tokens or credentials.
/// </summary>
public interface IReverseTunnelStatus
{
    /// <summary>Gets whether the managed reverse tunnel is enabled in configuration.</summary>
    bool IsEnabled { get; }

    /// <summary>Gets whether the tunnel child process is currently running.</summary>
    bool IsRunning { get; }

    /// <summary>Gets the configured reverse-tunnel provider.</summary>
    ReverseTunnelProvider Provider { get; }

    /// <summary>Gets the discovered public HTTPS URL of the tunnel, if announced by the tunnel process.</summary>
    string? PublicUrl { get; }

    /// <summary>Gets the number of times the tunnel process has been restarted after unexpected exit.</summary>
    int RestartCount { get; }

    /// <summary>Gets the most recent non-sensitive error message, if any.</summary>
    string? LastError { get; }

    /// <summary>Gets the UTC timestamp when the current tunnel process was started, if running.</summary>
    DateTimeOffset? StartedAtUtc { get; }
}
