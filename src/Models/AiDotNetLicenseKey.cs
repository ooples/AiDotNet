using AiDotNet.Validation;

namespace AiDotNet.Models;

/// <summary>
/// Represents a license key for AiDotNet model encryption and online validation.
/// </summary>
/// <remarks>
/// <para><b>For Beginners:</b> When you purchase a license for AiDotNet, you receive a license key.
/// This class wraps that key along with optional configuration for connecting to a license server.
/// You pass it to <c>AiModelBuilder</c> so encrypted models can be loaded and saved.</para>
///
/// <para><b>Usage:</b></para>
/// <code>
/// // Default: validate against the built-in AiDotNet license server.
/// // (ServerUrl defaults to null, which routes to the built-in license host (api.aidotnet.dev, with the
/// // legacy Supabase host as transport-failure fallback; AIDOTNET_LICENSE_ENDPOINT overrides it) —
/// // it does NOT mean "offline." If the server is unreachable, validation falls back
/// // through the OfflineGracePeriod cache window.)
/// var license = new AiDotNetLicenseKey("aidn.abc123.secretXYZ");
///
/// // Offline-only: no network at all. Only signed `aidn2.{claims}.{sig}` tokens (for example an
/// // Enterprise offline license file) are accepted; legacy `aidn.{id}.{sig}` HMAC keys and
/// // server-validated `AIDN-PROD-*` / `AIDN-DEV-*` keys are rejected because the SDK
/// // can't cryptographically verify them locally.
/// var license2 = new AiDotNetLicenseKey("aidn2.eyJzdWIiOi....signature")
/// {
///     ServerUrl = "",  // explicit empty string == offline-only
/// };
///
/// // Custom server: validate against your own license endpoint.
/// var license3 = new AiDotNetLicenseKey("aidn.abc123.secretXYZ")
/// {
///     ServerUrl = "https://license3.example.com",
///     Environment = "production",
///     OfflineGracePeriod = TimeSpan.FromDays(14),
///     EnableTelemetry = true
/// };
///
/// var builder = new AiModelBuilder&lt;double, double[], double&gt;(license3);
/// </code>
/// </remarks>
public sealed class AiDotNetLicenseKey
{
    /// <summary>
    /// Gets the license key string (e.g., "aidn.{id}.{secret}").
    /// </summary>
    public string Key { get; }

    /// <summary>
    /// Gets or sets the URL of the license validation server.
    /// </summary>
    /// <remarks>
    /// <list type="bullet">
    ///   <item><c>null</c> (default) — the validator calls the built-in license host
    ///         (<c>https://api.aidotnet.dev/functions/v1/validate-license</c>), retrying once against the legacy
    ///         Supabase host only when that host is unreachable or answers with a 5xx. The
    ///         <c>AIDOTNET_LICENSE_ENDPOINT</c> environment variable replaces the host (base URL, no fallback).</item>
    ///   <item><c>""</c> (explicit empty) — opt into offline-only mode. Only Ed25519-signed
    ///         <c>aidn2.{claims}.{sig}</c> tokens are accepted; legacy <c>aidn.{id}.{sig}</c> HMAC keys and
    ///         <c>AIDN-PROD-*</c> server-validated keys are rejected since the SDK can't cryptographically
    ///         verify them. An <c>aidn2</c> token is always verified locally on the default endpoint, and
    ///         one whose signing key this build does not embed is rejected without contacting any server.</item>
    ///   <item>Custom URL — online validation against your own license endpoint, with no fallback.</item>
    /// </list>
    /// </remarks>
    public string? ServerUrl { get; set; }

    /// <summary>
    /// Gets or sets the environment label sent during validation (e.g., "production", "staging", "development").
    /// </summary>
    public string? Environment { get; set; }

    /// <summary>
    /// Gets or sets the duration that a cached validation result remains trusted when the server is unreachable.
    /// Defaults to 7 days.
    /// </summary>
    public TimeSpan OfflineGracePeriod { get; set; } = TimeSpan.FromDays(7);

    /// <summary>
    /// Gets or sets whether advisory machine-ID telemetry is sent to the license server during validation.
    /// Defaults to true.
    /// </summary>
    public bool EnableTelemetry { get; set; } = true;

    /// <summary>
    /// Creates a new <see cref="AiDotNetLicenseKey"/> with the specified key string.
    /// </summary>
    /// <param name="key">The license key string. Must not be null or whitespace.</param>
    /// <exception cref="ArgumentNullException">Thrown when <paramref name="key"/> is null.</exception>
    /// <exception cref="ArgumentException">Thrown when <paramref name="key"/> is empty or whitespace.</exception>
    public AiDotNetLicenseKey(string key)
    {
        Guard.NotNullOrWhiteSpace(key);
        Key = key;
    }

    /// <summary>
    /// Returns this machine's license id hash: the value an enterprise offline license file is bound to.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> An offline license file can be locked to one machine so that a copied
    /// file is useless anywhere else. Run this on the host that will use the file and send the printed
    /// value to whoever issues the file. It is a one-way SHA-256 hash: it identifies the machine without
    /// revealing the underlying machine id.</para>
    /// <para>The binding is a deterrent, not hardware attestation: it is derived from the OS machine id
    /// (Windows MachineGuid, Linux /etc/machine-id, macOS IOPlatformUUID), which a cloned VM image shares and
    /// an administrator can change. Treat a machine-bound file as a secret all the same.</para>
    /// <para>Call it from the same account and the same target framework the licensed application runs
    /// under. On .NET Framework (and wherever the OS machine id cannot be read) the hash is derived from the
    /// host name, user name and OS description, so a different account produces a different value.</para>
    /// </remarks>
    /// <returns>A 64-character lowercase hexadecimal string.</returns>
    public static string GetMachineIdHash() => AiDotNet.Helpers.LicenseValidator.GetMachineIdHash();
}
