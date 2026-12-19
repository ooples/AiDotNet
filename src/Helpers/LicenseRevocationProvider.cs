using Newtonsoft.Json;
using Org.BouncyCastle.Crypto.Parameters;
using Org.BouncyCastle.Crypto.Signers;

namespace AiDotNet.Helpers;

/// <summary>
/// Offline revocation deny-list (CRL) for <c>aidn2.</c> tokens. Lets a specific leaked token
/// (<c>jti</c>) or a compromised signing key (<c>kid</c>) be killed BEFORE its <c>exp</c>.
/// </summary>
/// <remarks>
/// <para><b>For Beginners:</b> A signed license can't be "un-signed", so if a token leaks we need a way
/// to reject it before it naturally expires. The server publishes a small <b>signed</b> list of revoked
/// token ids / key ids. Clients ship an embedded copy (refreshed each release) and may also fetch a
/// newer one when they validate online. Because the list is signed with the same private key, nobody can
/// forge or tamper with it — the client verifies it with the embedded PUBLIC key, exactly like a token.</para>
///
/// <para><b>Fail-open by design:</b> revocation is ADDITIVE. A build with no CRL, or a CRL that is
/// expired / unsigned / malformed, revokes nothing — the token's own <c>exp</c> and bindings still bound
/// it. Only a valid (signature-verified, unexpired) CRL can revoke.</para>
///
/// <para><b>Wire format (JWS-style, sign-over-exact-bytes like aidn2):</b></para>
/// <code>
/// { "kid": "&lt;signing kid&gt;",
///   "payload": "&lt;base64url(payload_json)&gt;",   // { "iat":.., "exp":.., "rkids":[..], "rjti":[..] }
///   "sig": "&lt;base64url(ed25519 sig over the decoded payload bytes)&gt;" }
/// </code>
/// The signature is computed over the RAW bytes recovered by base64url-decoding <c>payload</c>, so there
/// is no JSON canonicalization ambiguity (identical guarantee to <see cref="AsymmetricLicenseVerifier"/>).
/// </remarks>
internal static class LicenseRevocationProvider
{
    /// <summary>Embedded manifest resource holding the release-time CRL (may be absent).</summary>
    private const string ResourceName = "AiDotNet.LicenseRevocation";

    private const int Ed25519SignatureSize = 64;

    /// <summary>Upper bound for a Unix-seconds timestamp (9999-12-31T23:59:59Z, the max
    /// <see cref="DateTimeOffset"/> can represent) so a signed but out-of-range <c>exp</c> can never make
    /// <see cref="DateTimeOffset.FromUnixTimeSeconds"/> throw.</summary>
    private const long MaxUnixSeconds = 253402300799L;

    private static readonly object _lock = new();
    private static bool _embeddedLoaded;
    private static bool _diskCacheLoaded;
    private static DateTime _diskCacheStamp;
    private static Crl? _embedded;   // release-embedded CRL (verified once)
    private static Crl? _fetched;    // newer CRL installed from an online refresh (verified on install)

    /// <summary>
    /// The environment variable naming a signed CRL file to load, for air-gapped hosts that never fetch one.
    /// The file has the same signed envelope as the online CRL (verified against the embedded public key) and
    /// is typically issued with a longer lifetime by the admin revocation-list export.
    /// </summary>
    internal const string CrlFileEnvVarName = "AIDOTNET_LICENSE_CRL_FILE";

    /// <summary>Upper bound on a CRL file. A real list is kilobytes; anything far larger is rejected unread.</summary>
    private const long MaxCrlFileBytes = 16L * 1024 * 1024;

    // CRL loaded from AIDOTNET_LICENSE_CRL_FILE (verified on load), and the file state it was loaded from.
    // Guarded by _fileGate, never by _lock, so file I/O and verification never block other revocation checks.
    private static readonly object _fileGate = new();
    private static string? _fileCrlPath;
    private static DateTime _fileCrlWriteTimeUtc;
    private static long _fileCrlLength = -1;
    private static Crl? _fileCrl;

    /// <summary>
    /// Returns true when this token is revoked: a valid (signature-verified, unexpired) CRL denies its
    /// <paramref name="kid"/> or <paramref name="jti"/>, or one did earlier on this machine. Every currently
    /// valid CRL is consulted (the release-embedded copy, the online-fetched copy and the
    /// AIDOTNET_LICENSE_CRL_FILE copy); revocation is additive, so a denial in any of them applies.
    /// </summary>
    /// <remarks>
    /// A denial is recorded durably by token id (<c>jti</c>, until the token's own <paramref name="exp"/>) or by
    /// signing-key id (<c>kid</c>, permanently), never by the token's text, so it outlives the list that
    /// announced it and cannot be escaped by presenting the same signed claims in a different encoding.
    /// </remarks>
    internal static bool IsRevoked(string? kid, string? jti, long exp)
    {
        foreach (var crl in Effective())
        {
            if (kid is { Length: > 0 } && crl.RevokedKids.Contains(kid))
            {
                RecordDenial("kid", kid, 0);
                return true;
            }

            if (jti is { Length: > 0 } && crl.RevokedJti.Contains(jti))
            {
                RecordDenial("jti", jti, exp);
                return true;
            }
        }

        return IsRecordedDenial(kid, jti);
    }

    // ───────────── durable denials (revoked-tokens.txt: "kind<TAB>id<TAB>exp" per line) ─────────────

    private static readonly object _denialGate = new();
    private static string? _denialPath;
    private static DateTime _denialWriteTimeUtc;
    private static Dictionary<string, long> _denials = new(StringComparer.Ordinal);
    // False when the file on disk could not be read completely (too large, unreadable): it is then never
    // rewritten, so a partial view can't overwrite denials recorded earlier.
    private static bool _denialsComplete = true;
    // Denials seen by this process, per recorded-revocations file. They hold even when persisting them fails.
    private static readonly HashSet<string> _sessionDenials = new(StringComparer.Ordinal);

    private static string SessionKey(string denialKey) => OnlineLicenseServices.RevokedTokensPath + "\n" + denialKey;

    private static bool IsRecordedDenial(string? kid, string? jti)
    {
        lock (_denialGate)
        {
            string? kidKey = kid is { Length: > 0 } ? "kid\t" + kid : null;
            string? jtiKey = jti is { Length: > 0 } ? "jti\t" + jti : null;
            if ((kidKey is not null && _sessionDenials.Contains(SessionKey(kidKey)))
                || (jtiKey is not null && _sessionDenials.Contains(SessionKey(jtiKey))))
            {
                return true;
            }

            var denials = LoadDenialsNoLock();
            return (kidKey is not null && denials.ContainsKey(kidKey)) || (jtiKey is not null && denials.ContainsKey(jtiKey));
        }
    }

    private static Dictionary<string, long> LoadDenialsNoLock()
    {
        string path = OnlineLicenseServices.RevokedTokensPath;
        try
        {
            var info = new FileInfo(path);
            DateTime stamp = info.Exists ? info.LastWriteTimeUtc : DateTime.MinValue;
            if (string.Equals(path, _denialPath, StringComparison.Ordinal) && stamp == _denialWriteTimeUtc) return _denials;

            var loaded = new Dictionary<string, long>(StringComparer.Ordinal);
            bool complete = true;
            if (info.Exists && info.Length > MaxCrlFileBytes)
            {
                complete = false;
                System.Diagnostics.Trace.TraceWarning(
                    "LicenseRevocationProvider: the recorded-revocations file is over its size limit and is ignored.");
            }
            else if (info.Exists)
            {
                foreach (string line in File.ReadAllLines(path))
                {
                    string[] parts = line.Split('\t');
                    if (parts.Length != 3 || (parts[0] != "jti" && parts[0] != "kid") || parts[1].Length == 0) continue;
                    if (!long.TryParse(parts[2], System.Globalization.NumberStyles.Integer,
                            System.Globalization.CultureInfo.InvariantCulture, out long exp)) continue;
                    loaded[parts[0] + "\t" + parts[1]] = exp;
                }
            }

            _denialPath = path;
            _denialWriteTimeUtc = stamp;
            _denials = loaded;
            _denialsComplete = complete;
        }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException or System.Security.SecurityException)
        {
            // Keep the previous view, but never rewrite the file from it.
            _denialsComplete = false;
            System.Diagnostics.Trace.TraceWarning(
                "LicenseRevocationProvider: failed to read recorded revocations: " + ex.GetType().Name + ": " + ex.Message);
        }

        return _denials;
    }

    private static void RecordDenial(string kind, string id, long exp)
    {
        string key = kind + "\t" + id;
        lock (_denialGate)
        {
            _sessionDenials.Add(SessionKey(key));
        }

        // An id that would corrupt the line format is held for this process only. Signed ids are UUIDs or
        // short key names in practice.
        if (id.IndexOfAny(new[] { '\t', '\n', '\r' }) >= 0) return;
        string? temp = null;
        try
        {
            using var mutex = LicenseCacheMutex.Acquire("AiDotNet-license-denials");
            lock (_denialGate)
            {
                // Force a fresh read so a denial another process just recorded is not lost.
                _denialPath = null;
                var denials = new Dictionary<string, long>(LoadDenialsNoLock(), StringComparer.Ordinal);
                if (!_denialsComplete) return;
                if (denials.TryGetValue(key, out long existing) && (existing == 0 || existing >= exp)) return;
                denials[key] = exp;

                long now = DateTimeOffset.UtcNow.ToUnixTimeSeconds();
                long skew = (long)AsymmetricLicenseVerifier.ClockSkew.TotalSeconds;
                var sb = new System.Text.StringBuilder();
                foreach (var entry in denials)
                {
                    // Drop jti denials whose token is no longer accepted anyway: the verifier accepts a token
                    // until exp + ClockSkew, so the denial is kept until then. Kid denials (exp 0) are kept.
                    if (entry.Value > 0 && entry.Value + skew < now) continue;
                    sb.Append(entry.Key).Append('\t')
                      .Append(entry.Value.ToString(System.Globalization.CultureInfo.InvariantCulture)).Append('\n');
                }

                string path = OnlineLicenseServices.RevokedTokensPath;
                string? dir = Path.GetDirectoryName(path);
                if (!string.IsNullOrEmpty(dir)) Directory.CreateDirectory(dir);
                temp = path + "." + Guid.NewGuid().ToString("N") + ".tmp";
                File.WriteAllText(temp, sb.ToString());
                if (File.Exists(path)) File.Replace(temp, path, null);
                else File.Move(temp, path);
                temp = null;
                _denialPath = null;
            }
        }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException or System.Security.SecurityException
                                       or TimeoutException)
        {
            // The denial still holds for this process (_sessionDenials); only persisting it failed.
            System.Diagnostics.Trace.TraceWarning(
                "LicenseRevocationProvider: failed to record a revocation: " + ex.GetType().Name + ": " + ex.Message);
        }
        finally
        {
            if (temp is not null)
            {
                try
                {
                    File.Delete(temp);
                }
                catch (Exception ex) when (ex is IOException or UnauthorizedAccessException)
                {
                    System.Diagnostics.Trace.TraceWarning("LicenseRevocationProvider: failed to remove a temporary file: " + ex.Message);
                }
            }
        }
    }

    /// <summary>
    /// Installs a CRL obtained from an ONLINE refresh. Verified and expiry-checked here; ignored (kept at
    /// the previous state) if it fails to verify, is expired, or is older than the one already installed.
    /// Returns true when it was accepted and installed.
    /// </summary>
    internal static bool TryInstallFetched(string json, DateTimeOffset nowUtc)
    {
        var candidate = ParseAndVerify(json, nowUtc);
        if (candidate is null) return false;

        lock (_lock)
        {
            if (_fetched is not null)
            {
                // A STRICTLY OLDER CRL (replay) must never shrink the deny-list — reject it.
                if (candidate.Iat < _fetched.Iat) return false;

                // SAME-SECOND CRL: iat has only one-second precision, so a second, additive CRL issued in
                // the same second as the first must NOT be discarded (that would leave newly-revoked tokens
                // usable). Merge the deny-lists (union) and keep the later expiry instead of dropping it.
                if (candidate.Iat == _fetched.Iat)
                {
                    _fetched = Merge(_fetched, candidate);
                    return true;
                }
            }

            _fetched = candidate;
            return true;
        }
    }

    /// <summary>Unions two same-iat CRLs' deny-lists, keeping the later expiry — additive so no revocation
    /// issued within the same second is lost.</summary>
    private static Crl Merge(Crl a, Crl b)
    {
        var kids = new HashSet<string>(a.RevokedKids, StringComparer.Ordinal);
        kids.UnionWith(b.RevokedKids);
        var jti = new HashSet<string>(a.RevokedJti, StringComparer.Ordinal);
        jti.UnionWith(b.RevokedJti);
        return new Crl(a.Iat, Math.Max(a.Exp, b.Exp), kids, jti);
    }

    /// <summary>TEST-ONLY: sets the effective fetched CRL (already-parsed) or clears both to a known state.</summary>
    internal static void OverrideForTesting(string? crlJson, DateTimeOffset nowUtc)
    {
        lock (_lock)
        {
            _embeddedLoaded = true;
            // Also mark the disk cache as "handled" so a test's explicit CRL isn't silently overridden by a
            // real ~/.aidotnet/revocations.crl left on the machine — tests must be deterministic.
            _diskCacheLoaded = true;
            _diskCacheStamp = OnlineLicenseServices.CachedCrlWriteTimeUtc();
            _embedded = null;
            _fetched = crlJson is null ? null : ParseAndVerify(crlJson, nowUtc);
        }

        lock (_fileGate)
        {
            // Re-read AIDOTNET_LICENSE_CRL_FILE on next use (normally unset in tests).
            _fileCrlPath = null;
            _fileCrlLength = -1;
            _fileCrl = null;
        }
    }

    /// <summary>The CURRENTLY-VALID CRLs among the embedded, fetched and file copies. A CRL whose <c>exp</c>
    /// has since passed is excluded here (not only at install time), so a CRL that was valid when loaded does
    /// not remain authoritative forever. Tokens it denied while valid stay denied: the validator records
    /// each denial durably (see LicenseValidator).</summary>
    private static List<Crl> Effective()
    {
        var now = DateTimeOffset.UtcNow;
        Crl? fileCrl = CurrentFileCrl(now);
        lock (_lock)
        {
            EnsureEmbeddedLoadedNoLock();
            EnsureDiskCacheLoadedNoLock();
            var result = new List<Crl>(3);
            if (IsCurrentlyValid(_embedded, now) && _embedded is not null) result.Add(_embedded);
            if (IsCurrentlyValid(_fetched, now) && _fetched is not null) result.Add(_fetched);
            if (IsCurrentlyValid(fileCrl, now) && fileCrl is not null) result.Add(fileCrl);
            return result;
        }
    }

    /// <summary>
    /// Returns the CRL named by <see cref="CrlFileEnvVarName"/>, re-reading the file whenever the variable, the
    /// file's write time or its length changes (so a replaced list takes effect without a restart, and a file
    /// that was missing or invalid is retried once it changes). A missing, oversized, unreadable, unsigned or
    /// expired file revokes nothing and is reported as a trace warning.
    /// </summary>
    private static Crl? CurrentFileCrl(DateTimeOffset now)
    {
        string? path;
        try
        {
            path = Environment.GetEnvironmentVariable(CrlFileEnvVarName)?.Trim();
        }
        catch (System.Security.SecurityException ex)
        {
            System.Diagnostics.Trace.TraceWarning(
                "LicenseRevocationProvider: unable to read " + CrlFileEnvVarName + ": " + ex.Message);
            path = null;
        }

        lock (_fileGate)
        {
            if (path is null || path.Length == 0)
            {
                _fileCrlPath = null;
                _fileCrlLength = -1;
                _fileCrl = null;
                return null;
            }

            try
            {
                var info = new FileInfo(path);
                if (!info.Exists)
                {
                    if (_fileCrlLength != -2 || !string.Equals(path, _fileCrlPath, StringComparison.Ordinal))
                    {
                        System.Diagnostics.Trace.TraceWarning(
                            "LicenseRevocationProvider: " + CrlFileEnvVarName + " names a file that does not exist.");
                    }

                    _fileCrlPath = path;
                    _fileCrlLength = -2;
                    _fileCrl = null;
                    return null;
                }

                if (string.Equals(path, _fileCrlPath, StringComparison.Ordinal)
                    && info.LastWriteTimeUtc == _fileCrlWriteTimeUtc
                    && info.Length == _fileCrlLength)
                {
                    return _fileCrl;
                }

                _fileCrlPath = path;
                _fileCrlWriteTimeUtc = info.LastWriteTimeUtc;
                _fileCrlLength = info.Length;
                _fileCrl = null;
                if (info.Length > MaxCrlFileBytes)
                {
                    System.Diagnostics.Trace.TraceWarning(
                        "LicenseRevocationProvider: the " + CrlFileEnvVarName + " file is too large to be a revocation list.");
                    return null;
                }

                _fileCrl = ParseAndVerify(File.ReadAllText(path), now);
                if (_fileCrl is null)
                {
                    System.Diagnostics.Trace.TraceWarning(
                        "LicenseRevocationProvider: the " + CrlFileEnvVarName + " file is not a valid, unexpired, signed revocation list.");
                }

                return _fileCrl;
            }
            catch (Exception ex) when (ex is IOException or UnauthorizedAccessException or System.Security.SecurityException
                                           or ArgumentException or NotSupportedException)
            {
                // Forget the file state so the next check retries the read.
                _fileCrlLength = -1;
                _fileCrl = null;
                System.Diagnostics.Trace.TraceWarning(
                    "LicenseRevocationProvider: failed to read the " + CrlFileEnvVarName + " file: " + ex.GetType().Name + ": " + ex.Message);
                return null;
            }
        }
    }

    /// <summary>A CRL is currently valid when it has no expiry (<c>exp&lt;=0</c>) or its expiry is still in the
    /// future. <c>exp</c> is bounded at parse time, so <see cref="DateTimeOffset.FromUnixTimeSeconds"/> is safe.</summary>
    private static bool IsCurrentlyValid(Crl? c, DateTimeOffset now) =>
        c is not null && (c.Exp <= 0 || DateTimeOffset.FromUnixTimeSeconds(c.Exp) >= now);

    /// <summary>
    /// Loads the last online-fetched CRL cached on disk (by <see cref="OnlineLicenseServices"/>), so revocation
    /// is enforced even on a fully-offline start that never refreshes, and reloads it whenever the file changes,
    /// so a list another process fetched reaches this one too. A newer iat wins over what is in memory, and a
    /// same-iat list is merged with it.
    /// Fail-open on any error.
    /// </summary>
    private static void EnsureDiskCacheLoadedNoLock()
    {
        DateTime stamp = OnlineLicenseServices.CachedCrlWriteTimeUtc();
        if (_diskCacheLoaded && stamp == _diskCacheStamp) return;
        _diskCacheLoaded = true;
        _diskCacheStamp = stamp;
        try
        {
            string? json = OnlineLicenseServices.ReadCachedCrl();
            if (json is null) return;
            var candidate = ParseAndVerify(json, DateTimeOffset.UtcNow);
            if (candidate is null) return;
            // Same rule as TryInstallFetched: a newer list replaces, a same-second list (iat has one-second
            // precision, and another process may have cached an additive list in the same second) is merged,
            // and an older one is ignored.
            if (_fetched is null || candidate.Iat > _fetched.Iat) _fetched = candidate;
            else if (candidate.Iat == _fetched.Iat) _fetched = Merge(_fetched, candidate);
        }
        catch (Exception ex)
        {
            System.Diagnostics.Trace.TraceWarning(
                "LicenseRevocationProvider: failed to load cached CRL: " + ex.GetType().Name + ": " + ex.Message);
        }
    }

    private static void EnsureEmbeddedLoadedNoLock()
    {
        if (_embeddedLoaded) return;
        _embeddedLoaded = true;
        try
        {
            var assembly = typeof(LicenseRevocationProvider).Assembly;
            using var stream = assembly.GetManifestResourceStream(ResourceName);
            if (stream is null || stream.Length == 0) return;
            using var reader = new StreamReader(stream, System.Text.Encoding.UTF8);
            _embedded = ParseAndVerify(reader.ReadToEnd(), DateTimeOffset.UtcNow);
        }
        catch (Exception ex)
        {
            System.Diagnostics.Trace.TraceWarning(
                "LicenseRevocationProvider: failed to load embedded CRL: " + ex.GetType().Name + ": " + ex.Message);
        }
    }

    /// <summary>
    /// Parses a CRL envelope, verifies its Ed25519 signature against the embedded public key selected by
    /// its <c>kid</c>, and enforces expiry. Returns null on any problem (fail-open: not enforced).
    /// </summary>
    internal static Crl? ParseAndVerify(string json, DateTimeOffset nowUtc)
    {
        if (string.IsNullOrWhiteSpace(json)) return null;

        Envelope? env;
        try { env = JsonConvert.DeserializeObject<Envelope>(json); }
        catch (JsonException) { return null; }
        if (env is null || string.IsNullOrEmpty(env.kid) ||
            string.IsNullOrEmpty(env.payload) || string.IsNullOrEmpty(env.sig))
        {
            return null;
        }

        byte[] payloadBytes, sig;
        try
        {
            payloadBytes = Base64UrlHelper.Decode((env.payload ?? throw new InvalidOperationException("env.payload is null where it is required.")));
            sig = Base64UrlHelper.Decode((env.sig ?? throw new InvalidOperationException("env.sig is null where it is required.")));
        }
        catch (FormatException) { return null; }

        if (payloadBytes.Length == 0 || sig.Length != Ed25519SignatureSize) return null;
        if (!LicensePublicKeyProvider.TryGetPublicKey((env.kid ?? throw new InvalidOperationException("env.kid is null where it is required.")), out byte[] publicKey)) return null;

        try
        {
            var verifier = new Ed25519Signer();
            verifier.Init(false, new Ed25519PublicKeyParameters(publicKey, 0));
            verifier.BlockUpdate(payloadBytes, 0, payloadBytes.Length);
            if (!verifier.VerifySignature(sig)) return null;
        }
        catch (Exception ex)
        {
            System.Diagnostics.Trace.TraceWarning(
                "LicenseRevocationProvider: CRL signature verification error: " + ex.GetType().Name + ": " + ex.Message);
            return null;
        }

        Payload? p;
        try { p = JsonConvert.DeserializeObject<Payload>(System.Text.Encoding.UTF8.GetString(payloadBytes)); }
        catch (Exception ex) when (ex is JsonException or ArgumentException) { return null; }
        if (p is null) return null;

        // Reject an out-of-range signed exp BEFORE converting it — FromUnixTimeSeconds throws outside
        // [DateTimeOffset.Min, Max], and a garbage exp must never be trusted. (exp==0 => no expiry.)
        if (p.exp < 0 || p.exp > MaxUnixSeconds) return null;

        // Ignore an already-expired CRL: it is stale, not authoritative. The client should refetch; offline
        // the token's own exp still applies. The stored exp is ALSO enforced at access time in Effective(),
        // so a CRL valid now does not stay authoritative past its expiry.
        if (p.exp > 0 && DateTimeOffset.FromUnixTimeSeconds(p.exp) < nowUtc) return null;

        return new Crl(
            p.iat,
            p.exp,
            new HashSet<string>(p.rkids ?? Array.Empty<string>(), StringComparer.Ordinal),
            new HashSet<string>(p.rjti ?? Array.Empty<string>(), StringComparer.Ordinal));
    }

    internal sealed class Crl
    {
        internal long Iat { get; }
        internal long Exp { get; }
        internal HashSet<string> RevokedKids { get; }
        internal HashSet<string> RevokedJti { get; }
        internal Crl(long iat, long exp, HashSet<string> kids, HashSet<string> jti)
        {
            Iat = iat; Exp = exp; RevokedKids = kids; RevokedJti = jti;
        }
    }

    private sealed class Envelope
    {
        public string? kid { get; set; }
        public string? payload { get; set; }
        public string? sig { get; set; }
    }

    private sealed class Payload
    {
        public long iat { get; set; }
        public long exp { get; set; }
        public string[]? rkids { get; set; }
        public string[]? rjti { get; set; }
    }
}
