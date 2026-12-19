using System.Text;
using AiDotNet.Enums;
using AiDotNet.Models;
using Newtonsoft.Json;

namespace AiDotNet.Helpers;

/// <summary>
/// Client glue for the v2 hybrid online→offline licensing model: fetches the signed revocation list (CRL)
/// and mints/caches short-lived offline <c>aidn2</c> tokens off a SUCCESSFUL online validation, so an
/// <c>AIDN-*</c> server key keeps working — with the correct capabilities and while staying revocable — after
/// the machine goes offline.
/// </summary>
/// <remarks>
/// <para><b>For Beginners:</b> An <c>AIDN-*</c> key normally must phone home to the license server on every
/// run. That breaks air-gapped / offline use. This helper closes the gap: right after a successful online
/// check, it (a) downloads the signed revocation list so leaked keys can be denied even offline, and (b) asks
/// the server for a short-lived, machine-locked offline token and caches it. Next time the server is
/// unreachable, the SDK verifies that cached token locally (against the embedded public key) instead of
/// failing — until the token expires and a fresh online check is needed.</para>
///
/// <para><b>Fail-open / best-effort:</b> every network + disk operation here is wrapped so a failure NEVER
/// breaks or blocks the validation that triggered it. The refresh runs on a background task (off the hot
/// path) and is throttled so it doesn't hit the network on every validation. The offline fallback only ever
/// GRANTS when a genuinely signature-valid, unexpired, machine-matched token is present — it can't weaken
/// security, only preserve availability.</para>
/// </remarks>
internal static class OnlineLicenseServices
{
    /// <summary>Minimum spacing between background refreshes (per machine, tracked by cache-file mtime), so a
    /// tight validate loop doesn't hammer the endpoints. Well inside the offline token's exp so it stays fresh.</summary>
    private static readonly TimeSpan RefreshInterval = TimeSpan.FromHours(12);

    private static readonly object FileLock = new();
    private static readonly System.Collections.Concurrent.ConcurrentDictionary<string, string> VolatileRevocations = new();
    private static string? _cacheDirOverrideForTests;

#if !AIDN_LEGACY_TFM
    private static readonly System.Net.Http.HttpClient Http = LicensingHttp.CreateHttpClient(TimeSpan.FromSeconds(10));
#endif

    private static string CacheDir => _cacheDirOverrideForTests ?? Path.Combine(
        Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), ".aidotnet");

    private static string CrlPath => Path.Combine(CacheDir, "revocations.crl");

    /// <summary>Durable record of token ids (jti) and signing-key ids (kid) a verified revocation list denied.</summary>
    internal static string RevokedTokensPath => Path.Combine(CacheDir, "revoked-tokens.txt");

    // One cache file per key (keyed by a short hash of the key, never the plaintext key) so multiple keys on
    // one machine don't clobber each other's offline tokens.
    private static string TokenPath(string licenseKey) =>
        Path.Combine(CacheDir, "offline-" + ShortHash(licenseKey) + ".token");

    private static bool IsRevokedAt(string path) => VolatileRevocations.ContainsKey(path) || File.Exists(path + ".revoked");

    internal static bool HasRecordedRevocation(string licenseKey) => IsRevokedAt(TokenPath(licenseKey));

    // ── Withdrawn online-validation receipts ──
    // A definitive server denial (expired, invalid, seat limit) withdraws the key's outage receipt. Deleting the
    // receipt can fail (permissions, a held lock); this marker is the second, independent record, so a restart
    // during a later outage cannot let a surviving receipt authorise persistence. It does not change any
    // validation status; it only makes the receipt unusable. A later successful online validation clears it.
    private static string ReceiptWithdrawalPath(string licenseKey) => TokenPath(licenseKey) + ".receipt-withdrawn";

    internal static bool RecordReceiptWithdrawal(string licenseKey)
    {
        try
        {
            lock (FileLock)
            {
                Directory.CreateDirectory(CacheDir);
                File.WriteAllText(ReceiptWithdrawalPath(licenseKey), "withdrawn");
            }

            return true;
        }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException or System.Security.SecurityException)
        {
            System.Diagnostics.Trace.TraceWarning("OnlineLicenseServices: unable to record a receipt withdrawal: " + ex.Message);
            return false;
        }
    }

    internal static bool HasReceiptWithdrawal(string licenseKey) => File.Exists(ReceiptWithdrawalPath(licenseKey));

    internal static bool ClearReceiptWithdrawal(string licenseKey)
    {
        try
        {
            lock (FileLock)
            {
                File.Delete(ReceiptWithdrawalPath(licenseKey));
            }

            return true;
        }
        catch (DirectoryNotFoundException)
        {
            return true;
        }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException or System.Security.SecurityException)
        {
            System.Diagnostics.Trace.TraceWarning("OnlineLicenseServices: unable to clear a receipt withdrawal: " + ex.Message);
            return false;
        }
    }

    internal static (string? Memory, string? Durable) ReadRevocationVersion(string licenseKey)
    {
        string path = TokenPath(licenseKey);
        VolatileRevocations.TryGetValue(path, out string? memory);
        string marker = path + ".revoked";
        if (!File.Exists(marker)) return (memory, null);
        try { return (memory, File.ReadAllText(marker)); }
        catch (FileNotFoundException) { return (memory, null); }
        catch (DirectoryNotFoundException) { return (memory, null); }
        catch (IOException) { return (memory, UnreadableMarker); }
        catch (UnauthorizedAccessException) { return (memory, UnreadableMarker); }
    }

    private const string UnreadableMarker = "unreadable";

    internal static LicenseValidationResult RecordedRevocation() =>
        new(LicenseKeyStatus.Revoked, message: "License was revoked by the server.");

    // An authoritative server revocation also takes precedence over the older machine attestation
    // used by the persistence guard on a fresh process. Reactivation requires a successful online check.
    internal static bool RecordRevocation(string licenseKey)
    {
        string path = TokenPath(licenseKey);
        string version = Guid.NewGuid().ToString("N");
        try
        {
            using var mutex = LicenseCacheMutex.Acquire("AiDotNet-license-revocation-" + ShortHash(licenseKey));
            lock (FileLock)
            {
                Directory.CreateDirectory(CacheDir);
                File.WriteAllText(path + ".revoked", version);
                VolatileRevocations.TryRemove(path, out _);
                TryDeleteToken(path);
            }
            return true;
        }
        catch (Exception ex)
        {
            System.Diagnostics.Trace.TraceWarning("Unable to persist license revocation: " + ex.Message);
            // Preserve the denial in this process even if the credential cache has become read-only.
            // Attempt both independent invalidations: either surviving grant can authorize offline use.
            lock (FileLock)
            {
                VolatileRevocations[path] = version;
                bool tokenRemoved = TryDeleteToken(path);
                bool receiptRemoved = OnlineValidationAttestation.TryInvalidate(licenseKey);
                // A self-contained signed key can still be presented after restart without either file.
                return tokenRemoved && receiptRemoved && !LicenseValidator.IsOfflineVerifiableKeyFormat(licenseKey);
            }
        }
    }

    private static bool TryDeleteToken(string path)
    {
        try { File.Delete(path); return true; }
        catch (DirectoryNotFoundException) { return true; }
        catch (Exception ex)
        {
            System.Diagnostics.Trace.TraceWarning("Unable to invalidate the offline license token: " + ex.Message);
            return false;
        }
    }

    // Only a validation begun after observing the current denial may reactivate the key. The
    // version and per-key mutex keep overlapping validators and SDK processes from clearing a newer denial.
    internal static bool TryClearRevocation(string licenseKey, (string? Memory, string? Durable) observed)
    {
        if (!HasRecordedRevocation(licenseKey)) return true;
        if (observed == default || observed.Durable == UnreadableMarker) return false;
        try
        {
            string path = TokenPath(licenseKey);
            using var mutex = LicenseCacheMutex.Acquire("AiDotNet-license-revocation-" + ShortHash(licenseKey));
            lock (FileLock)
            {
                if (!IsRevokedAt(path)) return true;
                if (ReadRevocationVersion(licenseKey) != observed) return false;
                if (!TryDeleteToken(path)) return false;
                if (File.Exists(path + ".revoked")) File.Delete(path + ".revoked");
                VolatileRevocations.TryRemove(path, out _);
                return true;
            }
        }
        catch (Exception ex)
        {
            System.Diagnostics.Trace.TraceWarning("Unable to clear previous license revocation: " + ex.Message);
            return false;
        }
    }

    /// <summary>TEST-ONLY: redirects the cache directory so tests don't touch the real user profile.</summary>
    internal static IDisposable OverrideCacheDirForTesting(string dir)
    {
        var previous = _cacheDirOverrideForTests;
        _cacheDirOverrideForTests = dir;
        return new CacheDirScope(previous);
    }

    /// <summary>TEST-ONLY: writes an offline token to the same per-key cache path <see cref="RefreshCore"/> uses.</summary>
    internal static void CacheOfflineTokenForTesting(string licenseKey, string token) =>
        WriteAtomic(TokenPath(licenseKey), token);

    /// <summary>TEST-ONLY: writes a CRL to the same cache path a background refresh would.</summary>
    internal static void CacheCrlForTesting(string crl) => WriteAtomic(CrlPath, crl);

    // ───────────────────────── refresh (background, off the hot path) ─────────────────────────

    /// <summary>
    /// Fire-and-forget refresh triggered after a successful ONLINE validation: pulls the latest signed CRL and
    /// (for a server <c>AIDN-*</c> key) mints + caches a fresh offline token. Never blocks the caller and never
    /// throws. Throttled by <see cref="RefreshInterval"/>.
    /// </summary>
    /// <param name="validateUrls">The validate-license URLs the validator tried, in order. Sibling functions are
    /// derived from each and called with the same primary-to-legacy fallback rule (<see cref="LicensingHttp"/>).</param>
    /// <param name="licenseKey">The license key that was just validated online.</param>
    /// <param name="machineIdHash">The machine hash sent with the validation.</param>
    internal static void RefreshInBackground(IReadOnlyList<string> validateUrls, string licenseKey, string machineIdHash)
    {
        if (!ShouldRefresh())
        {
            return;
        }

        try
        {
#if AIDN_LEGACY_TFM
            var thread = new System.Threading.Thread(() => RefreshCore(validateUrls, licenseKey, machineIdHash))
            {
                IsBackground = true,
                Name = "aidotnet-license-refresh"
            };
            thread.Start();
#else
            _ = System.Threading.Tasks.Task.Run(() => RefreshCore(validateUrls, licenseKey, machineIdHash));
#endif
        }
        catch (Exception ex)
        {
            // Even scheduling the work is best-effort — a thread-pool/thread failure must not surface.
            System.Diagnostics.Trace.TraceWarning(
                "OnlineLicenseServices: failed to schedule refresh: " + ex.GetType().Name + ": " + ex.Message);
        }
    }

    /// <summary>Minimum spacing between revocation-list-only refreshes (aidn2 tokens on connected hosts).</summary>
    private static readonly TimeSpan RevocationListRefreshInterval = TimeSpan.FromDays(1);
    private static long _lastRevocationListAttemptTicks;

    /// <summary>TEST-ONLY: the test host sets this so validations never reach the network in the background.</summary>
    internal static bool RevocationListRefreshDisabledForTesting { get; set; }

    /// <summary>
    /// Fetches the signed revocation list in the background, at most once a day, for a host that validates a
    /// signed aidn2 token locally but is not in offline-only mode. The request is an anonymous GET of
    /// get-revocations: no license key, token, machine id or other license data is sent. Never blocks the
    /// caller and never throws; a failure is retried on a later validation, no sooner than the interval.
    /// </summary>
    internal static void RefreshRevocationListInBackground(IReadOnlyList<string> validateUrls)
    {
        if (RevocationListRefreshDisabledForTesting && LicensingHttp.OverrideClient is null) return;
        long now = DateTime.UtcNow.Ticks;
        long last = System.Threading.Interlocked.Read(ref _lastRevocationListAttemptTicks);
        if (now - last < RevocationListRefreshInterval.Ticks) return;
        // A cached list that is still fresh (perhaps fetched by another process) defers the next attempt only
        // until it turns stale, not for a whole interval from now.
        DateTime cachedAt = CachedCrlWriteTimeUtc();
        bool stale = RevocationListIsStale();
        long next = stale ? now : Math.Min(now, cachedAt.Ticks);
        if (System.Threading.Interlocked.CompareExchange(ref _lastRevocationListAttemptTicks, next, last) != last) return;
        if (!stale) return;

        try
        {
#if AIDN_LEGACY_TFM
            var done = new System.Threading.Tasks.TaskCompletionSource<bool>();
            var thread = new System.Threading.Thread(() =>
            {
                try
                {
                    RefreshRevocationListNow(validateUrls);
                }
                finally
                {
                    done.TrySetResult(true);
                }
            })
            {
                IsBackground = true,
                Name = "aidotnet-license-crl-refresh"
            };
            System.Threading.Volatile.Write(ref _lastBackgroundRefresh, done.Task);
            thread.Start();
#else
            System.Threading.Volatile.Write(
                ref _lastBackgroundRefresh, System.Threading.Tasks.Task.Run(() => RefreshRevocationListNow(validateUrls)));
#endif
        }
        catch (Exception ex)
        {
            System.Diagnostics.Trace.TraceWarning(
                "OnlineLicenseServices: failed to schedule the revocation-list refresh: " + ex.GetType().Name + ": " + ex.Message);
        }
    }

    // The most recently scheduled background refresh. It never faults (RefreshRevocationListNow never throws).
    private static System.Threading.Tasks.Task _lastBackgroundRefresh = CompletedTask();

    private static System.Threading.Tasks.Task CompletedTask()
    {
        var done = new System.Threading.Tasks.TaskCompletionSource<bool>();
        done.SetResult(true);
        return done.Task;
    }

    /// <summary>
    /// TEST-ONLY: completes once the most recently scheduled background revocation-list refresh has fetched,
    /// installed and cached its list (or given up), so a test can wait for it instead of sleeping.
    /// </summary>
    internal static System.Threading.Tasks.Task LastBackgroundRefreshForTesting =>
        System.Threading.Volatile.Read(ref _lastBackgroundRefresh);

    /// <summary>TEST-ONLY: resets the in-process revocation-list refresh throttle.</summary>
    internal static void ResetRevocationListThrottleForTesting() =>
        System.Threading.Interlocked.Exchange(ref _lastRevocationListAttemptTicks, 0);

    private static bool RevocationListIsStale()
    {
        try
        {
            lock (FileLock)
            {
                return !File.Exists(CrlPath) || DateTime.UtcNow - File.GetLastWriteTimeUtc(CrlPath) >= RevocationListRefreshInterval;
            }
        }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException)
        {
            System.Diagnostics.Trace.TraceWarning("OnlineLicenseServices: cannot read the cached revocation list's age: " + ex.Message);
            return true;
        }
    }

    /// <summary>Fetches, verifies, installs and caches the signed revocation list (anonymous GET). Never throws.</summary>
    internal static void RefreshRevocationListNow(IReadOnlyList<string> validateUrls)
    {
        try
        {
            var crlUrls = DeriveFunctionUrls(validateUrls, "get-revocations");
            if (crlUrls.Count == 0) return;
            string crl = LicensingHttp.SendWithFallback(crlUrls, url => Send(url, null)).Body;
            if (crl.Trim().Length > 0 && LicenseRevocationProvider.TryInstallFetched(crl, DateTimeOffset.UtcNow))
            {
                WriteAtomic(CrlPath, crl);
            }
        }
        catch (Exception ex) when (!EphemeralSeatRenewal.IsFatal(ex))
        {
            System.Diagnostics.Trace.TraceWarning(
                "OnlineLicenseServices: revocation-list refresh failed: " + ex.GetType().Name + ": " + ex.Message);
        }
    }

    private static void RefreshCore(IReadOnlyList<string> validateUrls, string licenseKey, string machineIdHash)
    {
        // CRL first: cheapest, benefits every key type (revocation enforcement offline).
        try
        {
            var crlUrls = DeriveFunctionUrls(validateUrls, "get-revocations");
            if (crlUrls.Count > 0)
            {
                // The CRL is signature-verified by TryInstallFetched, so the host it came from does not matter.
                string crl = LicensingHttp.SendWithFallback(crlUrls, url => Send(url, null)).Body;
                if (crl.Trim().Length > 0 &&
                    LicenseRevocationProvider.TryInstallFetched(crl, DateTimeOffset.UtcNow))
                {
                    WriteAtomic(CrlPath, crl);
                }
            }
        }
        catch (Exception ex)
        {
            System.Diagnostics.Trace.TraceWarning(
                "OnlineLicenseServices: CRL refresh failed: " + ex.GetType().Name + ": " + ex.Message);
        }

        // Offline token: only meaningful for a server AIDN-* key (aidn./aidn2. keys already verify offline).
        try
        {
            if (LicenseValidator.IsServerValidatedKeyFormat(licenseKey))
            {
                var issueUrls = DeriveFunctionUrls(validateUrls, "issue-license");
                if (issueUrls.Count > 0)
                {
                    string body = JsonConvert.SerializeObject(new
                    {
                        license_key = licenseKey,
                        machine_id_hash = machineIdHash,
                        package = "AiDotNet",
                        seat_mode = LicenseSeatIdentity.ToWireValue(LicenseSeatIdentity.GetSeatMode())
                    });
                    string resp = LicensingHttp.SendWithFallback(issueUrls, url => Send(url, body)).Body;
                    string? token = ExtractOfflineToken(resp);
                    // Only cache a token that actually verifies against THIS build's embedded public key — a
                    // token we can't verify is useless offline, and caching it would just fail later.
                    if (token is not null &&
                        AsymmetricLicenseVerifier.Verify(token, DateTimeOffset.UtcNow).Status == LicenseKeyStatus.Active)
                    {
                        string path = TokenPath(licenseKey);
                        lock (FileLock)
                        {
                            if (!IsRevokedAt(path)) WriteAtomic(path, token);
                        }
                    }
                }
            }
        }
        catch (Exception ex)
        {
            System.Diagnostics.Trace.TraceWarning(
                "OnlineLicenseServices: offline-token issue failed: " + ex.GetType().Name + ": " + ex.Message);
        }
    }

    // ───────────────────────── offline consumption ─────────────────────────

    /// <summary>
    /// Offline fallback used when the license server is unreachable: returns the cached offline <c>aidn2</c>
    /// token's active or revoked status, or a recorded server revocation. Returns null when no usable
    /// token or revocation is available. An explicit revocation outranks earlier offline entitlements.
    /// </summary>
    internal static LicenseValidationResult? TryValidateCachedOfflineToken(string licenseKey)
    {
        try
        {
            string path = TokenPath(licenseKey);
            string token;
            lock (FileLock)
            {
                if (IsRevokedAt(path))
                    return RecordedRevocation();

                if (!File.Exists(path))
                {
                    return null;
                }

                token = File.ReadAllText(path).Trim();
            }

            if (!AsymmetricLicenseVerifier.IsAsymmetricKeyFormat(token))
            {
                return null;
            }

            var result = AsymmetricLicenseVerifier.Verify(token, DateTimeOffset.UtcNow);
            return result.Status is LicenseKeyStatus.Active or LicenseKeyStatus.Revoked ? result : null;
        }
        catch (Exception ex)
        {
            System.Diagnostics.Trace.TraceWarning(
                "OnlineLicenseServices: cached offline token read failed: " + ex.GetType().Name + ": " + ex.Message);
            return null;
        }
    }

    /// <summary>Last-write time of the cached CRL, or <see cref="DateTime.MinValue"/> when there is none.</summary>
    internal static DateTime CachedCrlWriteTimeUtc()
    {
        try
        {
            var info = new FileInfo(CrlPath);
            return info.Exists ? info.LastWriteTimeUtc : DateTime.MinValue;
        }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException or System.Security.SecurityException)
        {
            System.Diagnostics.Trace.TraceWarning("OnlineLicenseServices: cannot stat the cached CRL: " + ex.Message);
            return DateTime.MinValue;
        }
    }

    /// <summary>Reads the last-fetched CRL from disk (or null). Used by <see cref="LicenseRevocationProvider"/>
    /// to enforce the most recent online revocation list even on a fully offline start.</summary>
    internal static string? ReadCachedCrl()
    {
        try
        {
            lock (FileLock)
            {
                return File.Exists(CrlPath) ? File.ReadAllText(CrlPath) : null;
            }
        }
        catch (Exception ex)
        {
            System.Diagnostics.Trace.TraceWarning(
                "OnlineLicenseServices: cached CRL read failed: " + ex.GetType().Name + ": " + ex.Message);
            return null;
        }
    }

    // ───────────────────────── helpers ─────────────────────────

    /// <summary>
    /// Derives a sibling edge-function URL (e.g. get-revocations, issue-license) from the validate-license URL
    /// by swapping the trailing function segment. Returns null when the URL isn't the expected
    /// <c>…/validate-license</c> shape (e.g. a custom test stub), so callers simply skip the feature.
    /// </summary>
    internal static string? DeriveFunctionUrl(string validateUrl, string functionName)
    {
        if (string.IsNullOrEmpty(validateUrl))
        {
            return null;
        }

        const string marker = "/validate-license";
        int i = validateUrl.LastIndexOf(marker, StringComparison.OrdinalIgnoreCase);
        if (i < 0)
        {
            return null;
        }

        // Preserve anything after the segment (e.g. a query string) though normally there is none.
        string tail = validateUrl[(i + marker.Length)..];
        return validateUrl[..i] + "/" + functionName + tail;
    }

    /// <summary>Derives <paramref name="functionName"/> from each validate URL, skipping ones of another shape.</summary>
    internal static IReadOnlyList<string> DeriveFunctionUrls(IReadOnlyList<string> validateUrls, string functionName)
    {
        var urls = new List<string>(validateUrls.Count);
        foreach (string validateUrl in validateUrls)
        {
            string? derived = DeriveFunctionUrl(validateUrl, functionName);
            if (derived is not null)
            {
                urls.Add(derived);
            }
        }

        return urls;
    }

    private static string? ExtractOfflineToken(string responseJson)
    {
        if (responseJson.Trim().Length == 0)
        {
            return null;
        }

        try
        {
            var obj = JsonConvert.DeserializeAnonymousType(responseJson, new { valid = false, offline_token = (string?)null });
            return obj is { valid: true } && !string.IsNullOrWhiteSpace(obj.offline_token) ? obj.offline_token : null;
        }
        catch (JsonException)
        {
            return null;
        }
    }

    /// <summary>True when no cache file exists yet or the freshest one is older than <see cref="RefreshInterval"/>.</summary>
    private static bool ShouldRefresh()
    {
        try
        {
            DateTime newest = DateTime.MinValue;
            lock (FileLock)
            {
                if (Directory.Exists(CacheDir))
                {
                    if (File.Exists(CrlPath))
                    {
                        newest = File.GetLastWriteTimeUtc(CrlPath);
                    }

                    foreach (string f in Directory.EnumerateFiles(CacheDir, "offline-*.token"))
                    {
                        DateTime t = File.GetLastWriteTimeUtc(f);
                        if (t > newest)
                        {
                            newest = t;
                        }
                    }
                }
            }

            return DateTime.UtcNow - newest >= RefreshInterval;
        }
        catch
        {
            // If we can't tell how fresh the cache is, err toward refreshing (still throttled by the fact that
            // it only runs after a successful online validation).
            return true;
        }
    }

    private static void WriteAtomic(string path, string content)
    {
        lock (FileLock)
        {
            string? dir = Path.GetDirectoryName(path);
            if (!string.IsNullOrEmpty(dir))
            {
                Directory.CreateDirectory(dir);
            }

            // Write to a temp file then swap it in, so a concurrent reader never sees a half-written file. The
            // temp name is unique per write: another process writing the same cache file at the same time has
            // its own temp file, and the destination is replaced in one step (never deleted first), so neither
            // writer can remove the other's completed file.
            string tmp = path + "." + Guid.NewGuid().ToString("N") + ".tmp";
            try
            {
                File.WriteAllText(tmp, content);
                if (!File.Exists(path))
                {
                    try
                    {
                        File.Move(tmp, path);
                        return;
                    }
                    catch (IOException) when (File.Exists(path))
                    {
                        // Another writer created the file first: replace it below.
                    }
                }

                // File.Move cannot overwrite on net471 / netstandard2.0; File.Replace swaps atomically everywhere.
                AiDotNet.Data.RobustFileOps.ReplaceWithRetry(tmp, path, destinationBackupPath: null);
            }
            finally
            {
                try
                {
                    if (File.Exists(tmp))
                    {
                        File.Delete(tmp);
                    }
                }
                catch (Exception ex) when (ex is IOException or UnauthorizedAccessException)
                {
                    System.Diagnostics.Trace.TraceWarning("OnlineLicenseServices: failed to remove a temporary file: " + ex.Message);
                }
            }
        }
    }

    private static string ShortHash(string value)
    {
        byte[] bytes = Encoding.UTF8.GetBytes("license-cache:" + value);
#if AIDN_LEGACY_TFM
        using var sha = System.Security.Cryptography.SHA256.Create();
        byte[] hash = sha.ComputeHash(bytes);
#else
        byte[] hash = System.Security.Cryptography.SHA256.HashData(bytes);
#endif
        var sb = new StringBuilder(16);
        for (int i = 0; i < 8; i++)
        {
            sb.Append(hash[i].ToString("x2"));
        }

        return sb.ToString();
    }

    /// <summary>GET when <paramref name="json"/> is null, else POST it. HTTP error responses come back with
    /// their status so the fallback rule can inspect them; transport failures throw.</summary>
    private static LicensingHttpResponse Send(string url, string? json)
    {
        var client = LicensingHttp.OverrideClient;
#if AIDN_LEGACY_TFM
        if (client is null)
        {
            return LicensingHttp.SendWebClient(TimeSpan.FromSeconds(10), "POST", url, json);
        }
#else
        client ??= Http;
#endif
        var method = json is null ? System.Net.Http.HttpMethod.Get : System.Net.Http.HttpMethod.Post;
        return LicensingHttp.Send(client, method, url, json);
    }

    private sealed class CacheDirScope : IDisposable
    {
        private readonly string? _previous;
        public CacheDirScope(string? previous) => _previous = previous;
        public void Dispose() => _cacheDirOverrideForTests = _previous;
    }
}
