namespace AiDotNet.Helpers;

/// <summary>
/// How long a license seat taken by this process is expected to live, sent to the license server as
/// <c>seat_mode</c>.
/// </summary>
internal enum LicenseSeatMode
{
    /// <summary>A developer workstation or long-lived server: the seat keeps its lease for the key's full
    /// activation lease (7 days by default) after the last validation.</summary>
    Persistent,

    /// <summary>A CI job or short-lived container: the seat is a short lease (2 hours by default) that the server
    /// frees on its own soon after the process stops validating, so throwaway machines do not hold seats for a
    /// week.</summary>
    Ephemeral
}

/// <summary>
/// The seat mode this process presents to the license server.
/// </summary>
/// <remarks>
/// <para><b>Why:</b> the server counts one seat per <c>machine_id_hash</c>, leased for 7 days after the last
/// validation. The machine id comes from <c>/etc/machine-id</c>, the Windows MachineGuid or the macOS platform UUID.
/// A Docker container usually has no <c>/etc/machine-id</c>, so the id falls back to
/// <c>hostname|user|os</c>, and a container's hostname is its random container id. Every CI container was therefore a
/// brand-new machine holding a seat for a week, and a few days of CI exhausted a 10-seat key
/// ("The configured license key has reached its maximum number of developer seats").</para>
/// <para>The mode is <see cref="LicenseSeatMode.Ephemeral"/> on a recognised CI system (the <c>CI</c>,
/// <c>GITHUB_ACTIONS</c>, <c>TF_BUILD</c>, <c>GITLAB_CI</c>, <c>BUILDKITE</c>, <c>JENKINS_URL</c> or
/// <c>TEAMCITY_VERSION</c> variables those systems set) and inside a container that has no persistent machine id;
/// otherwise it is <see cref="LicenseSeatMode.Persistent"/>. An ephemeral seat still counts toward the limit while it
/// is in use; it simply stops counting shortly after the process stops validating.</para>
/// </remarks>
internal static class LicenseSeatIdentity
{
    private const string LinuxMachineIdPath = "/etc/machine-id";
    private static readonly string[] ContainerMarkerPaths = { "/.dockerenv", "/run/.containerenv" };

    // Variables a CI system sets to a truthy value.
    private static readonly string[] CiFlagVariables = { "CI", "GITHUB_ACTIONS", "TF_BUILD", "GITLAB_CI", "BUILDKITE" };

    // Variables whose mere presence identifies a CI system.
    private static readonly string[] CiPresenceVariables = { "JENKINS_URL", "TEAMCITY_VERSION" };

    /// <summary>The seat mode of this process (see the class remarks for how it is resolved).</summary>
    internal static LicenseSeatMode GetSeatMode() =>
        GetSeatMode(System.Environment.GetEnvironmentVariable, SafeFileExists, SafeReadMachineId);

    internal static LicenseSeatMode GetSeatMode(
        Func<string, string?> readEnv,
        Func<string, bool> fileExists,
        Func<string?> readLinuxMachineId)
    {
        if (readEnv is null) throw new ArgumentNullException(nameof(readEnv));
        if (fileExists is null) throw new ArgumentNullException(nameof(fileExists));
        if (readLinuxMachineId is null) throw new ArgumentNullException(nameof(readLinuxMachineId));

        if (IsCi(readEnv))
        {
            return LicenseSeatMode.Ephemeral;
        }

        if (IsContainerWithoutMachineId(fileExists, readLinuxMachineId))
        {
            return LicenseSeatMode.Ephemeral;
        }

        return LicenseSeatMode.Persistent;
    }

    /// <summary>The <c>seat_mode</c> value sent to the license server.</summary>
    internal static string ToWireValue(LicenseSeatMode mode) => mode switch
    {
        LicenseSeatMode.Ephemeral => "ephemeral",
        _ => "persistent"
    };

    private static bool IsCi(Func<string, string?> readEnv)
    {
        foreach (string name in CiFlagVariables)
        {
            string? value = readEnv(name);
            if (value is null) continue;
            string v = value.Trim();
            if (v == "1" || string.Equals(v, "true", StringComparison.OrdinalIgnoreCase))
            {
                return true;
            }
        }

        foreach (string name in CiPresenceVariables)
        {
            string? value = readEnv(name);
            if (value is not null && value.Trim().Length > 0)
            {
                return true;
            }
        }

        return false;
    }

    private static bool IsContainerWithoutMachineId(Func<string, bool> fileExists, Func<string?> readLinuxMachineId)
    {
        bool inContainer = false;
        foreach (string marker in ContainerMarkerPaths)
        {
            if (fileExists(marker))
            {
                inContainer = true;
                break;
            }
        }

        if (!inContainer)
        {
            return false;
        }

        string? machineId = readLinuxMachineId();
        return machineId is null || machineId.Trim().Length == 0;
    }

    private static bool SafeFileExists(string path)
    {
        try
        {
            return File.Exists(path);
        }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException or System.Security.SecurityException)
        {
            System.Diagnostics.Trace.TraceWarning("LicenseSeatIdentity: cannot probe " + path + ": " + ex.GetType().Name);
            return false;
        }
    }

    private static string? SafeReadMachineId()
    {
        try
        {
            return File.Exists(LinuxMachineIdPath) ? File.ReadAllText(LinuxMachineIdPath) : null;
        }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException or System.Security.SecurityException)
        {
            System.Diagnostics.Trace.TraceWarning("LicenseSeatIdentity: cannot read " + LinuxMachineIdPath + ": " + ex.GetType().Name);
            return null;
        }
    }
}
