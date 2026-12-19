using System.Security.Cryptography;
using System.Text;
using AiDotNet.Enums;
using AiDotNet.Models;
using Newtonsoft.Json;

namespace AiDotNet.Helpers;

/// <summary>
/// Client-side license validator that contacts the AiDotNet license server (Supabase Edge Function)
/// and caches the result for an offline grace period.
/// </summary>
/// <remarks>
/// <para><b>For Beginners:</b> When a license has a <see cref="AiDotNetLicenseKey.ServerUrl"/>
/// (or uses the default server), this validator contacts the server to check whether the key is valid,
/// what tier it belongs to, and whether the machine activation limit has been reached.
/// If the server is unreachable, the validator uses its cached result until the offline grace
/// period expires.</para>
///
/// <para>When no server URL is configured (offline-only mode), the validator performs offline
/// format/signature validation and returns <see cref="LicenseKeyStatus.Active"/> for valid keys.</para>
///
/// <para><b>Default server:</b> When <see cref="AiDotNetLicenseKey.ServerUrl"/> is null the validator calls
/// <c>/functions/v1/validate-license</c> on the hosts from <see cref="LicensingEndpoints"/>: the SDK's own
/// domain first, then the legacy Supabase host only when the first fails at the transport level or with a
/// 5xx. Set <see cref="AiDotNetLicenseKey.ServerUrl"/> to use one custom URL with no fallback.</para>
/// </remarks>
internal sealed class LicenseValidator
{
    private static readonly TimeSpan OnlineCacheLifetime = TimeSpan.FromHours(1);
    private readonly AiDotNetLicenseKey _licenseKey;
    private readonly Func<DateTimeOffset> _utcNow;
    private readonly System.Threading.SemaphoreSlim _validationGate = new(1, 1);
    private volatile LicenseValidationResult? _cached;
    private LicenseValidationResult? _lastOnline;
    private DateTimeOffset _onlineCheckedAt;
    private string? _lastServerUrl;
    private bool _hasLocalResult;
    private int _outageGeneration;
    private string? _lastUnavailableEndpoint;

#if !AIDN_LEGACY_TFM
    private static readonly System.Net.Http.HttpClient SharedHttpClient =
        LicensingHttp.CreateHttpClient(TimeSpan.FromSeconds(15));
    private readonly System.Net.Http.HttpClient _httpClient = SharedHttpClient;

    internal LicenseValidator(AiDotNetLicenseKey licenseKey, Func<DateTimeOffset> utcNow,
        System.Net.Http.HttpClient httpClient) : this(licenseKey, utcNow)
    {
        _httpClient = httpClient;
    }
#endif

    /// <summary>
    /// Gets the most recent cached validation result, or null if no validation has been performed.
    /// </summary>
    internal LicenseValidationResult? CachedResult => _cached;

    public LicenseValidator(AiDotNetLicenseKey licenseKey) : this(licenseKey, () => DateTimeOffset.UtcNow)
    {
    }

    internal LicenseValidator(AiDotNetLicenseKey licenseKey, Func<DateTimeOffset> utcNow)
    {
        _licenseKey = licenseKey ?? throw new ArgumentNullException(nameof(licenseKey));
        _utcNow = utcNow;
    }

    /// <summary>
    /// Validates the license key. Uses the default AiDotNet license server unless
    /// <see cref="AiDotNetLicenseKey.ServerUrl"/> is set to a custom URL or explicitly
    /// set to empty string for offline-only mode.
    /// </summary>
    /// <returns>A <see cref="LicenseValidationResult"/> describing the current key status.</returns>
    public LicenseValidationResult Validate()
    {
        int previousOutage = System.Threading.Volatile.Read(ref _outageGeneration);
        _validationGate.Wait();
        try
        {
            string? serverUrl = _licenseKey.ServerUrl;
            var local = TryValidateLocally(serverUrl);
            if (local is not null) return local;

            string endpoint = serverUrl ?? DefaultEndpointsKey;
            if (previousOutage != _outageGeneration && _lastUnavailableEndpoint == endpoint)
                return AfterUnavailable();
            var observedRevocation = OnlineLicenseServices.ReadRevocationVersion(_licenseKey.Key);
            LicenseValidationResult response;
            try
            {
                response = ValidateOnline(endpoint);
            }
            // A non-fatal failure is an unreachable server (cache and grace period apply); a fatal runtime error is not
            // an outage and propagates, exactly as in the seat renewal (EphemeralSeatRenewal.IsFatal).
            catch (Exception ex) when (!EphemeralSeatRenewal.IsFatal(ex))
            {
                System.Diagnostics.Trace.TraceWarning("LicenseValidator: online validation failed: " + ex.Message);
                return RecordOutage(endpoint);
            }

            return AfterOnline(response, endpoint, observedRevocation);
        }
        finally
        {
            _validationGate.Release();
        }
    }

    private LicenseValidationResult? TryValidateLocally(string? serverUrl)
    {
        if (!string.Equals(_lastServerUrl, serverUrl, StringComparison.Ordinal))
        {
            _lastServerUrl = serverUrl;
            _lastOnline = null;
            _cached = null;
            _hasLocalResult = false;
        }

        bool asymmetric = AsymmetricLicenseVerifier.LooksLikeToken(_licenseKey.Key);
        bool explicitOffline = (serverUrl is not null && serverUrl.Trim().Length == 0) || OfflineOnlyRequested();
        // An aidn2 token is a self-contained signed credential and is ALWAYS verified locally, whatever the
        // endpoint: it is never sent to a server, so no server answer can override a local verdict (bad
        // signature, wrong machine, wrong scope, revoked) or clear a recorded revocation, and a token this build
        // cannot check (unknown kid, malformed, extra whitespace) is rejected here rather than transmitted.
        // A connected host only fetches the anonymous signed revocation list in the background.
        bool offline = asymmetric || explicitOffline;
        if (offline)
        {
            // Only for a token this build can verify: one whose signing key it does not embed is rejected without
            // contacting any server (AiDotNetLicenseKey.ServerUrl), not even for the anonymous revocation list.
            if (asymmetric && !explicitOffline
                && AsymmetricLicenseVerifier.TryGetKid(_licenseKey.Key.Trim(), out string tokenKid)
                && LicensePublicKeyProvider.TryGetPublicKey(tokenKid, out _))
            {
                OnlineLicenseServices.RefreshRevocationListInBackground(ResolveValidateUrls());
            }

            if (OnlineLicenseServices.HasRecordedRevocation(MarkerKey(asymmetric)))
            {
                _hasLocalResult = false;
                return _cached = OnlineLicenseServices.RecordedRevocation();
            }
            // A signed v2 token's expiry, scope and signed revocation list can change between calls.
            if (!asymmetric && _hasLocalResult) return _cached;
            _hasLocalResult = true;
            return _cached = asymmetric || IsOfflineVerifiableKeyFormat(_licenseKey.Key)
                ? ValidateOffline()
                : new LicenseValidationResult(LicenseKeyStatus.Invalid,
                    message: "Offline-only mode requires a signed aidn2.{claims}.{signature} license token. " +
                             "Legacy HMAC aidn.{id}.{signature} keys are no longer accepted offline, and " +
                             "server-validated keys require online validation.");
        }

        _hasLocalResult = false;
        // Preserve shorter caller-specified windows, including zero (always revalidate).
        var window = _licenseKey.OfflineGracePeriod < OnlineCacheLifetime ? _licenseKey.OfflineGracePeriod : OnlineCacheLifetime;
        return TryReuseOnlineSuccess(window);
    }

    // A signed revocation list that denies this token is recorded durably (the same per-key marker an online
    // revocation writes), so the denial outlives that list: a revocation list expires (fail-open), but the
    // token stays refused on this machine for the rest of its own lifetime.
    private LicenseValidationResult PersistIfRevoked(LicenseValidationResult result)
    {
        if (result.Status == LicenseKeyStatus.Revoked
            && !OnlineLicenseServices.RecordRevocation(MarkerKey(AsymmetricLicenseVerifier.LooksLikeToken(_licenseKey.Key))))
        {
            System.Diagnostics.Trace.TraceWarning(
                "LicenseValidator: a revoked license token could not be recorded durably; check license-cache permissions.");
        }

        return result;
    }

    // The text a per-key revocation marker is keyed by. A signed token is identified by its trimmed text, so
    // surrounding whitespace neither escapes a marker nor creates another one (its jti denial, recorded by
    // LicenseRevocationProvider, covers every spelling anyway).
    private string MarkerKey(bool asymmetric) => asymmetric ? _licenseKey.Key.Trim() : _licenseKey.Key;

    /// <summary>
    /// The environment variable that puts a host in fully offline mode (no network at all, including the
    /// background revocation-list refresh) without code changes: <c>1</c> or <c>true</c>.
    /// </summary>
    internal const string OfflineEnvVarName = "AIDOTNET_LICENSE_OFFLINE";

    internal static bool OfflineOnlyRequested()
    {
        string? value;
        try
        {
            value = System.Environment.GetEnvironmentVariable(OfflineEnvVarName)?.Trim();
        }
        catch (System.Security.SecurityException ex)
        {
            System.Diagnostics.Trace.TraceWarning("LicenseValidator: unable to read " + OfflineEnvVarName + ": " + ex.Message);
            return false;
        }

        return string.Equals(value, "1", StringComparison.Ordinal)
            || string.Equals(value, "true", StringComparison.OrdinalIgnoreCase);
    }

    private LicenseValidationResult? TryReuseOnlineSuccess(TimeSpan window)
    {
        if (_lastOnline?.Status != LicenseKeyStatus.Active) return null;
        // A background seat renewal was denied: the cached Active is stale, so it is never reused.
        if (EphemeralSeatRenewal.TryGetDenial(_licenseKey, out _)) return null;
        var now = _utcNow();
        var age = now - _onlineCheckedAt;
        if (age < TimeSpan.Zero || age >= window) return null;

        if (OnlineLicenseServices.HasRecordedRevocation(_licenseKey.Key))
            return _cached = _lastOnline = OnlineLicenseServices.RecordedRevocation();
        return _cached = GetSignedDenial(now) ?? _lastOnline;
    }

    private LicenseValidationResult? GetSignedDenial(DateTimeOffset now)
    {
        // An explicit endpoint can validate a signed token online. Its cached answer is still
        // subject to any expiry or signed revocation that this build can independently verify.
        if (AsymmetricLicenseVerifier.IsAsymmetricKeyFormat(_licenseKey.Key))
        {
            var signed = PersistIfRevoked(AsymmetricLicenseVerifier.Verify(_licenseKey.Key, now));
            if (signed.Status is LicenseKeyStatus.Revoked or LicenseKeyStatus.Expired)
                return signed;
        }

        return null;
    }

    private LicenseValidationResult AfterOnline(LicenseValidationResult result, string endpoint, (string? Memory, string? Durable) observedRevocation)
    {
        if (result.Status == LicenseKeyStatus.ValidationPending)
            return RecordOutage(endpoint, result);

        _lastUnavailableEndpoint = null;
        _onlineCheckedAt = _utcNow();
        if (result.Status == LicenseKeyStatus.Active)
        {
            var signedDenial = GetSignedDenial(_onlineCheckedAt);
            if (signedDenial is not null) return _cached = _lastOnline = signedDenial;
            if (!OnlineLicenseServices.TryClearRevocation(_licenseKey.Key, observedRevocation))
                return _cached = _lastOnline = OnlineLicenseServices.RecordedRevocation();
            // The server accepts the key again, so an earlier denial's receipt withdrawal no longer applies. If it
            // cannot be cleared the new receipt stays unusable (fail closed: an outage then denies persistence).
            OnlineLicenseServices.ClearReceiptWithdrawal(_licenseKey.Key);
            // A revocation recorded after the clear above (for example by a concurrent validation) wins.
            if (!OnlineValidationAttestation.RecordUnlessRevoked(_licenseKey.Key, result.Capabilities))
                return _cached = _lastOnline = OnlineLicenseServices.RecordedRevocation();
            // The server accepts the key again: a denial an earlier background renewal recorded no longer applies.
            EphemeralSeatRenewal.ClearDenial(_licenseKey);
            OnlineLicenseServices.RefreshInBackground(ResolveValidateUrls(), _licenseKey.Key, GetMachineIdHash());
            // A short ephemeral lease must be renewed while the process works, not only when it next saves or loads.
            EphemeralSeatRenewal.TrackIfEphemeral(_licenseKey);
        }
        else if (result.Status == LicenseKeyStatus.Revoked)
        {
            if (!OnlineLicenseServices.RecordRevocation(_licenseKey.Key))
                result = new LicenseValidationResult(LicenseKeyStatus.Revoked,
                    message: "License revoked; durable offline revocation is incomplete. Check license-cache permissions.");
        }
        else if (result.Status is LicenseKeyStatus.Expired or LicenseKeyStatus.Invalid or LicenseKeyStatus.SeatLimitReached)
        {
            // A definitive denial withdraws the earlier online success: a later outage, even after a restart, must
            // not let its receipt grant persistence again. Two independent records: a withdrawal marker (which
            // makes any receipt for this key unusable until the next successful validation) and deleting the
            // receipt itself. Either one alone closes the path.
            bool marked = OnlineLicenseServices.RecordReceiptWithdrawal(_licenseKey.Key);
            bool deleted = OnlineValidationAttestation.TryInvalidate(_licenseKey.Key);
            if (!marked && !deleted)
                System.Diagnostics.Trace.TraceWarning(
                    "LicenseValidator: the previous online-validation receipt could not be withdrawn after a denial; " +
                    "check license-cache permissions.");
        }

        return _cached = _lastOnline = result;
    }

    private LicenseValidationResult RecordOutage(string endpoint, LicenseValidationResult? pending = null)
    {
        _lastUnavailableEndpoint = endpoint;
        System.Threading.Interlocked.Increment(ref _outageGeneration);
        return AfterUnavailable(pending);
    }

    private LicenseValidationResult AfterUnavailable(LicenseValidationResult? pending = null)
    {
        var signedDenial = GetSignedDenial(_utcNow());
        if (signedDenial is not null) return _cached = signedDenial;
        // The server denied this key's seat renewal and cannot be reached to say otherwise: that denial is the latest
        // verdict, so neither the cached Active, its grace window nor an offline token may outlive it.
        if (EphemeralSeatRenewal.TryGetDenial(_licenseKey, out var renewalDenial))
            return _cached = new LicenseValidationResult(renewalDenial, tier: _cached?.Tier,
                message: "The license server denied this machine's seat renewal (" + renewalDenial + ").");
        if (_lastOnline is not null && _lastOnline.Status != LicenseKeyStatus.Active)
            return _cached = _lastOnline;

        var token = OnlineLicenseServices.TryValidateCachedOfflineToken(_licenseKey.Key);
        if (token?.Status == LicenseKeyStatus.Revoked)
            return _cached = token;

        var grace = TryReuseOnlineSuccess(_licenseKey.OfflineGracePeriod);
        if (grace is not null) return grace;

        if (token is not null) return _cached = token;
        if (_lastOnline is not null || _cached?.Status == LicenseKeyStatus.Active || _cached?.Status == LicenseKeyStatus.Expired)
            return _cached = new LicenseValidationResult(LicenseKeyStatus.Expired, tier: _cached?.Tier,
                message: "License server unreachable and grace period exceeded.");

        return _cached = pending ?? new LicenseValidationResult(LicenseKeyStatus.ValidationPending,
            message: "License server unreachable. Initial validation pending.");
    }

    /// <summary>
    /// Validates the license key offline using format checks and HMAC signature verification
    /// when a build key is available. This prevents garbage or empty keys from being accepted.
    /// </summary>
    private LicenseValidationResult ValidateOffline()
    {
        // Reject empty or whitespace-only keys
        if (string.IsNullOrWhiteSpace(_licenseKey.Key))
        {
            return new LicenseValidationResult(
                LicenseKeyStatus.Invalid,
                message: "License key is empty or missing.");
        }

        // aidn2 asymmetric tokens: verify the signature against the embedded PUBLIC key selected by the
        // token's kid, then enforce exp. This is the industry-standard, strictly-stronger path — the
        // verifier holds only a public key, so it CANNOT forge a token. Fails closed on any problem
        // (bad signature, unknown kid, no embedded public key, expired).
        if (AsymmetricLicenseVerifier.LooksLikeToken(_licenseKey.Key))
        {
            return PersistIfRevoked(AsymmetricLicenseVerifier.Verify(_licenseKey.Key.Trim(), _utcNow()));
        }

        // Legacy v1 aidn.{id}.{signature} keys were verified with HMAC-SHA256 against the build key embedded
        // in every released package. A symmetric key that ships in the binary can be extracted and used to
        // forge keys, so offline HMAC verification was removed: offline use requires an aidn2 token, whose
        // Ed25519 public key cannot sign anything. See docs/licensing/offline-license-migration.md.
        return new LicenseValidationResult(
            LicenseKeyStatus.Invalid,
            message: "Offline validation requires a signed aidn2 license token. Legacy aidn.{id}.{signature} " +
                     "HMAC keys are no longer accepted offline; request an aidn2 offline license file.");
    }

    /// <summary>
    /// Returns true if the key has the legacy signed format: aidn.{id}.{signature} with a 32-byte signature.
    /// The id and signature segments are base64url-encoded (RFC 4648 §5):
    /// alphanumeric plus '-' and '_' (no padding). Such keys are no longer verified offline (the HMAC
    /// build key could be extracted from the package); this only classifies the format.
    /// </summary>
    /// <remarks>
    /// Accepting the base64url URL-safe alphabet matters because signed keys
    /// elsewhere in the codebase (issuer / Stripe webhook) emit base64url-
    /// encoded HMAC-SHA256 tags via WebEncoders.Base64UrlEncode — those tags
    /// routinely contain '-' / '_'. A stricter alphanumeric-only check would
    /// misclassify those legitimate signed keys as "not signed" and route them
    /// through online validation instead of the offline HMAC path. Originally
    /// landed in PR #1256 follow-up.
    /// </remarks>
    internal static bool IsSignedKeyFormat(string key)
    {
        if (key is null) return false;
        var parts = key.Split('.');
        if (parts.Length != 3 || parts[0] != "aidn" || parts[1].Length == 0 || parts[2].Length == 0)
            return false;

        for (int i = 0; i < parts[1].Length; i++)
            if (!IsBase64UrlChar(parts[1][i])) return false;
        for (int i = 0; i < parts[2].Length; i++)
            if (!IsBase64UrlChar(parts[2][i])) return false;

        // The signature of an OFFLINE-verifiable key is an HMAC-SHA256 tag — exactly 32 bytes.
        // Keys whose signature segment decodes to any other length are NOT offline-HMAC keys
        // (e.g. short-form server-validated keys that merely share the `aidn.` prefix). Classifying
        // them as signed routes them to the offline-only HMAC path (ServerUrl == "") where a
        // sub-32-byte signature can never match a 32-byte HMAC tag → 100% false rejection on
        // official builds, even for keys the license SERVER accepts. Returning false here lets such
        // keys fall through to server validation (ServerUrl == null) instead.
        return Base64UrlByteLength(parts[2]) == 32;
    }

    /// <summary>
    /// Returns the decoded byte length of a base64url (RFC 4648 §5, no padding) segment, or -1 if it
    /// is not valid base64url. Used to distinguish a 32-byte HMAC signature (offline-verifiable) from
    /// shorter server-key identifiers that share the <c>aidn.</c> prefix.
    /// </summary>
    private static int Base64UrlByteLength(string b64url)
    {
        try
        {
            string s = b64url.Replace('-', '+').Replace('_', '/');
            switch (s.Length % 4)
            {
                case 1: return -1;                 // never a valid base64 length
                case 2: s += "=="; break;
                case 3: s += "="; break;
            }
            return Convert.FromBase64String(s).Length;
        }
        catch (FormatException)
        {
            return -1;
        }
    }

    /// <summary>
    /// Base64url alphabet (RFC 4648 §5): A–Z, a–z, 0–9, '-', '_'. No padding.
    /// </summary>
    private static bool IsBase64UrlChar(char c)
    {
        return (c >= 'A' && c <= 'Z')
            || (c >= 'a' && c <= 'z')
            || (c >= '0' && c <= '9')
            || c == '-'
            || c == '_';
    }

    /// <summary>
    /// Returns true if the key is in server-validated format: AIDN-{segments}-{hex}
    /// These keys require online validation against the license server.
    /// </summary>
    internal static bool IsServerValidatedKeyFormat(string key)
    {
        var parts = key.Split('-');
        if (parts.Length < 4 || !parts[0].Equals("AIDN", StringComparison.OrdinalIgnoreCase))
            return false;

        // Last segment must be at least 8 hex characters
        string lastPart = parts[^1];
        if (lastPart.Length < 8) return false;

        for (int i = 0; i < lastPart.Length; i++)
        {
            char c = lastPart[i];
            if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F')))
                return false;
        }

        return true;
    }

    /// <summary>
    /// Validates key format — accepts asymmetric (aidn2), legacy signed (aidn), or
    /// server-validated (AIDN-*) formats.
    /// </summary>
    internal static bool ValidateKeyFormat(string key)
    {
        return AsymmetricLicenseVerifier.IsAsymmetricKeyFormat(key)
            || IsSignedKeyFormat(key)
            || IsServerValidatedKeyFormat(key);
    }

    /// <summary>
    /// Returns true if the key is in a format that can be verified LOCALLY (offline): an asymmetric
    /// <c>aidn2.</c> token, verified against the embedded Ed25519 public key. Legacy <c>aidn.</c> HMAC keys
    /// and server-validated <c>AIDN-*</c> keys are excluded.
    /// </summary>
    internal static bool IsOfflineVerifiableKeyFormat(string key)
    {
        return AsymmetricLicenseVerifier.IsAsymmetricKeyFormat(key);
    }

    // The outage-tracking identity of the default hosts (no ServerUrl): every host of LicensingEndpoints, in order.
    private static string DefaultEndpointsKey => string.Join(" | ", LicensingEndpoints.ValidateLicenseUrls());

    /// <summary>
    /// The validate-license URLs to try, in order: the caller's explicit <see cref="AiDotNetLicenseKey.ServerUrl"/>
    /// alone (no fallback), or the <see cref="LicensingEndpoints"/> hosts.
    /// </summary>
    private IReadOnlyList<string> ResolveValidateUrls()
    {
        string? custom = _licenseKey.ServerUrl;
        return custom is not null ? new[] { custom } : LicensingEndpoints.ValidateLicenseUrls();
    }

    // endpoint is the outage-tracking identity (Validate); the request goes to ResolveValidateUrls().
    private LicenseValidationResult ValidateOnline(string endpoint)
    {
        var requestBody = BuildRequestBody();
        string json = JsonConvert.SerializeObject(requestBody);

        // A definitive primary answer (2xx/4xx) is returned as-is; only a transport failure or 5xx moves on to
        // the next host. The final host's exception propagates to Validate()'s outage handling.
        var response = LicensingHttp.SendWithFallback(ResolveValidateUrls(), url => PostJson(url, json));
        return ParseResponse(response.Body, response.StatusCode);
    }

    // The client: a test's LicensingHttp override, else this validator's (an injected one, or the shared one).
    private LicensingHttpResponse PostJson(string url, string json)
    {
        var client = LicensingHttp.OverrideClient;
#if AIDN_LEGACY_TFM
        if (client is null)
        {
            return LicensingHttp.SendWebClient(TimeSpan.FromSeconds(15), "POST", url, json);
        }
#else
        client ??= _httpClient;
#endif
        return LicensingHttp.Send(client, System.Net.Http.HttpMethod.Post, url, json);
    }

    /// <summary>
    /// Builds the request body for the license validation endpoint.
    /// Includes machine_id_hash (always) and optional hostname/os_description (when telemetry is enabled).
    /// Also tags the request with <c>package=AiDotNet</c> so server-side analytics
    /// can break validation traffic down by client SDK origin (issue #1195 §2d).
    /// AiDotNet.Tensors sends <c>package=AiDotNet.Tensors</c> from its own validator.
    /// </summary>
    internal Dictionary<string, string?> BuildRequestBody()
    {
        var body = new Dictionary<string, string?>
        {
            ["license_key"] = _licenseKey.Key,
            ["machine_id_hash"] = GetMachineIdHash(),
            // Issue #1195 §2d: tag this request with the package name so the
            // server's analytics can attribute validation calls to AiDotNet
            // vs AiDotNet.Tensors. The server does NOT gate on this field —
            // it always returns the full capability set the user's tier
            // authorises, regardless of which package asked.
            ["package"] = "AiDotNet",
            // A CI job or throwaway container asks for a short seat lease, so the seat frees itself soon after the
            // container exits instead of being held for the key's full activation lease (see LicenseSeatIdentity).
            ["seat_mode"] = LicenseSeatIdentity.ToWireValue(LicenseSeatIdentity.GetSeatMode())
        };

        if (_licenseKey.EnableTelemetry)
        {
            try { body["hostname"] = System.Environment.MachineName; }
            catch (Exception ex) when (!EphemeralSeatRenewal.IsFatal(ex))
            {
                System.Diagnostics.Trace.TraceWarning("LicenseValidator: unable to read MachineName: " + ex.Message);
            }

            try
            {
                body["os_description"] = System.Runtime.InteropServices.RuntimeInformation.OSDescription;
            }
            catch (Exception ex) when (!EphemeralSeatRenewal.IsFatal(ex))
            {
                System.Diagnostics.Trace.TraceWarning("LicenseValidator: unable to read OSDescription: " + ex.Message);
            }
        }

        return body;
    }

    /// <summary>
    /// Generates a one-way SHA-256 hash of the machine fingerprint for license activation tracking.
    /// Uses a different salt than telemetry to prevent correlation between the two systems.
    /// </summary>
    internal static string GetMachineIdHash()
    {
        string rawId = MachineFingerprint.GetMachineId();
        byte[] bytes = Encoding.UTF8.GetBytes("license-validation:" + rawId);

#if AIDN_LEGACY_TFM
        using var sha = SHA256.Create();
        byte[] hash = sha.ComputeHash(bytes);
#else
        byte[] hash = SHA256.HashData(bytes);
#endif

        var sb = new StringBuilder(hash.Length * 2);
        for (int i = 0; i < hash.Length; i++)
        {
            sb.Append(hash[i].ToString("x2"));
        }

        return sb.ToString();
    }

#if !AIDN_LEGACY_TFM
    private async System.Threading.Tasks.Task<LicenseValidationResult> ValidateOnlineAsync(
        string endpoint, System.Threading.CancellationToken cancellationToken)
    {
        var requestBody = BuildRequestBody();
        string json = JsonConvert.SerializeObject(requestBody);
        var client = LicensingHttp.OverrideClient ?? _httpClient;
        var response = await LicensingHttp.SendWithFallbackAsync(
            ResolveValidateUrls(),
            (url, ct) => LicensingHttp.SendAsync(client, System.Net.Http.HttpMethod.Post, url, json, null, ct),
            cancellationToken).ConfigureAwait(false);

        return ParseResponse(response.Body, response.StatusCode);
    }

    /// <summary>
    /// Asynchronously validates the configured license key, avoiding sync-over-async.
    /// Prefer this over <see cref="Validate"/> in async contexts to prevent thread pool starvation.
    /// </summary>
    public async System.Threading.Tasks.Task<LicenseValidationResult> ValidateAsync(
        System.Threading.CancellationToken cancellationToken = default)
    {
        int previousOutage = System.Threading.Volatile.Read(ref _outageGeneration);
        await _validationGate.WaitAsync(cancellationToken).ConfigureAwait(false);
        try
        {
            string? serverUrl = _licenseKey.ServerUrl;
            var local = TryValidateLocally(serverUrl);
            if (local is not null) return local;

            string endpoint = serverUrl ?? DefaultEndpointsKey;
            if (previousOutage != _outageGeneration && _lastUnavailableEndpoint == endpoint)
                return AfterUnavailable();
            var observedRevocation = OnlineLicenseServices.ReadRevocationVersion(_licenseKey.Key);
            LicenseValidationResult response;
            try
            {
                response = await ValidateOnlineAsync(endpoint, cancellationToken).ConfigureAwait(false);
            }
            catch (Exception ex) when (!cancellationToken.IsCancellationRequested && !EphemeralSeatRenewal.IsFatal(ex))
            {
                System.Diagnostics.Trace.TraceWarning("LicenseValidator: online validation failed: " + ex.Message);
                return RecordOutage(endpoint);
            }

            return AfterOnline(response, endpoint, observedRevocation);
        }
        finally
        {
            _validationGate.Release();
        }
    }
#endif

    /// <summary>
    /// Parses the JSON response from the Supabase Edge Function validate-license endpoint.
    /// The response schema is: { valid: bool, tier?: string, error?: string, message?: string,
    /// license_id?: string, activation_id?: string, current_activations?: int, max_activations?: int,
    /// capabilities?: string[] }
    /// </summary>
    /// <remarks>
    /// <para>The <c>capabilities</c> field was introduced in issue #1195. Older
    /// server deployments don't include it; this parser tolerates both shapes
    /// and surfaces an empty list rather than failing — that way a stale
    /// server doesn't break validation, it just doesn't grant any tensor-side
    /// capabilities until it's updated.</para>
    /// </remarks>
    internal static LicenseValidationResult ParseResponse(string responseJson, int httpStatusCode)
    {
        var obj = JsonConvert.DeserializeAnonymousType(responseJson, new
        {
            valid = false,
            tier = (string?)null,
            error = (string?)null,
            message = (string?)null,
            license_id = (string?)null,
            activation_id = (string?)null,
            current_activations = (int?)null,
            max_activations = (int?)null,
            capabilities = (string[]?)null
        });

        if (obj is null)
        {
            return new LicenseValidationResult(LicenseKeyStatus.Invalid, message: "Invalid server response.");
        }

        // Map the Edge Function response to our LicenseKeyStatus enum
        LicenseKeyStatus status;
        if (obj.valid)
        {
            status = LicenseKeyStatus.Active;
        }
        else
        {
            status = obj.error switch
            {
                "invalid_key" => LicenseKeyStatus.Invalid,
                "license_expired" => LicenseKeyStatus.Expired,
                "license_revoked" => LicenseKeyStatus.Revoked,
                "license_suspended" => LicenseKeyStatus.Revoked,
                "activation_limit" => LicenseKeyStatus.SeatLimitReached,
                "server_error" => LicenseKeyStatus.ValidationPending,
                "missing_fields" => LicenseKeyStatus.Invalid,
                "method_not_allowed" => LicenseKeyStatus.Invalid,
                _ => httpStatusCode >= 500 ? LicenseKeyStatus.ValidationPending : LicenseKeyStatus.Invalid
            };
        }

        return new LicenseValidationResult(
            status,
            tier: obj.tier,
            seatsUsed: obj.current_activations ?? 0,
            seatsMax: obj.max_activations,
            validatedAt: DateTimeOffset.UtcNow,
            message: obj.message,
            capabilities: obj.capabilities);
    }
}
