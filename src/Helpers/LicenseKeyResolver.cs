using AiDotNet.Models;

namespace AiDotNet.Helpers;

/// <summary>
/// Resolves a license key string from multiple sources using a priority-based fallback chain.
/// </summary>
/// <remarks>
/// <para><b>Resolution order:</b></para>
/// <list type="number">
/// <item><description>Explicit <see cref="AiDotNetLicenseKey"/> instance (key property)</description></item>
/// <item><description><c>AIDOTNET_LICENSE_KEY</c> environment variable</description></item>
/// <item><description>The file named by the <c>AIDOTNET_LICENSE_FILE</c> environment variable</description></item>
/// <item><description><c>~/.aidotnet/license.key</c> file</description></item>
/// </list>
/// <para>A license file is read as its first line that is neither blank nor a <c>#</c> comment, so an
/// enterprise offline license file (comment header plus one <c>aidn2.</c> token line) can be used as-is.</para>
/// <para>Returns null when no source provides a key.</para>
/// </remarks>
internal static class LicenseKeyResolver
{
    /// <summary>
    /// The environment variable name checked for a license key.
    /// </summary>
    internal const string EnvVarName = "AIDOTNET_LICENSE_KEY";

    /// <summary>
    /// The file name (relative to the user home directory) checked for a license key.
    /// </summary>
    internal const string LicenseFileName = ".aidotnet/license.key";

    /// <summary>
    /// The environment variable naming a license file to read, for hosts (services, containers, air-gapped
    /// servers) where the license does not live in the running account's home directory.
    /// </summary>
    internal const string FileEnvVarName = "AIDOTNET_LICENSE_FILE";

    /// <summary>
    /// Resolves a license key string from the fallback chain.
    /// </summary>
    /// <param name="licenseKey">An explicit license key object, or null.</param>
    /// <returns>The resolved key string, or null if none was found.</returns>
    public static string? Resolve(AiDotNetLicenseKey? licenseKey)
    {
        // 1. Explicit license key object
        string? explicitKey = licenseKey?.Key;
        if (explicitKey is not null && explicitKey.Trim().Length > 0)
        {
            return explicitKey.Trim();
        }

        // 2. Environment variable
        string? envValue = System.Environment.GetEnvironmentVariable(EnvVarName);
        if (envValue is not null && envValue.Trim().Length > 0)
        {
            return envValue.Trim();
        }

        // 3. File named by AIDOTNET_LICENSE_FILE
        string? configuredPath = System.Environment.GetEnvironmentVariable(FileEnvVarName);
        if (configuredPath is not null && configuredPath.Trim().Length > 0)
        {
            string? configuredValue = ReadLicenseFile(configuredPath.Trim());
            if (configuredValue is not null && configuredValue.Trim().Length > 0)
            {
                return configuredValue.Trim();
            }

            System.Diagnostics.Trace.TraceWarning(
                "LicenseKeyResolver: " + FileEnvVarName + " is set but the file is missing, unreadable or holds no key.");
        }

        // 4. File in user home directory
        string? fileValue = ReadHomeLicenseFile();
        if (fileValue is not null && fileValue.Trim().Length > 0)
        {
            return fileValue.Trim();
        }

        return null;
    }

    private static readonly System.Threading.AsyncLocal<string?> HomeLicensePathOverride = new();

    /// <summary>
    /// TEST-ONLY: replaces the ~/.aidotnet/license.key location for the current flow, so a test is not
    /// affected by a real license file on the machine running it.
    /// </summary>
    internal static IDisposable OverrideHomeLicensePathForTesting(string path)
    {
        string? previous = HomeLicensePathOverride.Value;
        HomeLicensePathOverride.Value = path;
        return new HomeOverrideScope(previous);
    }

    private sealed class HomeOverrideScope : IDisposable
    {
        private readonly string? _previous;

        public HomeOverrideScope(string? previous) => _previous = previous;

        public void Dispose() => HomeLicensePathOverride.Value = _previous;
    }

    private static string? ReadHomeLicenseFile()
    {
        string? overridePath = HomeLicensePathOverride.Value;
        if (overridePath is not null)
        {
            return ReadLicenseFile(overridePath);
        }

        string home;
        try
        {
            home = System.Environment.GetFolderPath(System.Environment.SpecialFolder.UserProfile);
        }
        catch (System.Security.SecurityException ex)
        {
            System.Diagnostics.Trace.TraceWarning("LicenseKeyResolver: cannot resolve the home directory: {0}", ex.Message);
            return null;
        }

        if (string.IsNullOrWhiteSpace(home))
        {
            return null;
        }

        return ReadLicenseFile(Path.Combine(home, LicenseFileName));
    }

    private static string? ReadLicenseFile(string path)
    {
        try
        {
            if (!File.Exists(path))
            {
                return null;
            }

            // Read first non-empty, non-comment line
            foreach (string line in File.ReadLines(path))
            {
                string trimmed = line.Trim();
                if (trimmed.Length > 0 && !trimmed.StartsWith("#", StringComparison.Ordinal))
                {
                    return trimmed;
                }
            }
        }
        catch (IOException ex)
        {
            System.Diagnostics.Trace.TraceWarning("LicenseKeyResolver: failed to read license file: {0}", ex.Message);
        }
        catch (UnauthorizedAccessException ex)
        {
            System.Diagnostics.Trace.TraceWarning("LicenseKeyResolver: insufficient permissions for license file: {0}", ex.Message);
        }

        return null;
    }
}
