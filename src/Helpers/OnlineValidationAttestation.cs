using System.Globalization;
using System.Security.Cryptography;
using System.Text;

namespace AiDotNet.Helpers;

/// <summary>
/// Tamper-evident, machine-bound record that a license key has completed at least one SUCCESSFUL ONLINE validation
/// against the license server.
/// </summary>
/// <remarks>
/// <para><b>Why:</b> the persistence gate honours <c>LicenseKeyStatus.ValidationPending</c> — the status returned
/// when the license server is unreachable and the key was never validated in this process — by ALLOWING the
/// operation during an offline grace window. On its own that is a bypass: simply blocking the license server (a
/// firewall rule, an <c>/etc/hosts</c> entry) yields <c>ValidationPending</c> forever and therefore unbounded
/// unlicensed persistence. This attestation closes it: <c>ValidationPending</c> is honoured ONLY when the key has a
/// recorded successful ONLINE validation within <see cref="AttestationValidity"/>. A key that has ever validated
/// online — e.g. a community/open-source key — keeps working fully offline for <see cref="AttestationValidity"/>
/// after each success, so genuinely-offline licensed users are not inconvenienced; a never-validated key that can't
/// reach the server is denied.</para>
/// <para><b>Protection:</b> the plaintext key is NEVER written — only its SHA-256 hash. The record is HMAC-SHA256
/// signed with a key derived from the machine fingerprint (same scheme as <see cref="TrialStateManager"/>), so the
/// file cannot be forged, its timestamp cannot be back-dated, and it cannot be copied to another machine. Signed
/// (aidn.*) keys are unaffected — they verify offline by HMAC and return <c>Active</c>, never <c>ValidationPending</c>.</para>
/// </remarks>
internal static class OnlineValidationAttestation
{
    /// <summary>How long a successful online validation lets the key keep operating while the server is
    /// unreachable. Generous (a licensed user validates online at least monthly) but bounded, so a permanently
    /// blocked server eventually fails closed.</summary>
    internal static readonly TimeSpan AttestationValidity = TimeSpan.FromDays(30);

    private static readonly object FileLock = new();
    private static string? _pathOverrideForTests;

    private static string GetPath() => _pathOverrideForTests ?? Path.Combine(
        Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), ".aidotnet", "validation.att");

    /// <summary>TEST-ONLY: redirects the attestation file so tests don't touch the real user profile.</summary>
    internal static IDisposable OverridePathForTesting(string path)
    {
        var previous = _pathOverrideForTests;
        _pathOverrideForTests = path;
        return new PathOverrideScope(previous);
    }

    /// <summary>Records a successful ONLINE validation of <paramref name="licenseKey"/>. Best-effort: an IO failure
    /// never breaks the validation that just succeeded.</summary>
    public static void Record(string licenseKey) => RecordUnlessRevoked(licenseKey);

    /// <summary>Records a successful online validation together with the capabilities the server granted.</summary>
    internal static void Record(string licenseKey, IReadOnlyCollection<string> capabilities) =>
        RecordUnlessRevoked(licenseKey, capabilities);

    /// <summary>
    /// Records a successful online validation unless a revocation for the key has been recorded in the meantime.
    /// The revocation check runs under the receipt lock, and a revocation always records its denial before it
    /// invalidates the receipt, so a validation that passed its revocation check earlier can never write a receipt
    /// after a concurrent revocation has invalidated it.
    /// </summary>
    /// <returns>False only when a recorded revocation blocked the receipt; IO failures stay best-effort (true).</returns>
    internal static bool RecordUnlessRevoked(string licenseKey, IReadOnlyCollection<string>? capabilities = null)
    {
        if (string.IsNullOrWhiteSpace(licenseKey))
        {
            return true;
        }

        try
        {
            // The granted capabilities are part of the signed receipt, so an outage can only extend what the
            // server actually granted (a community key's receipt never unlocks saving). Capability names are
            // plain tokens; anything carrying a separator is dropped rather than allowed to forge a field.
            var caps = new List<string>();
            if (capabilities is not null)
            {
                foreach (string cap in capabilities)
                {
                    if (!string.IsNullOrEmpty(cap) && cap.IndexOfAny(new[] { '|', ',', '\n', '\r' }) < 0) caps.Add(cap);
                }
            }

            string data = KeyHash(licenseKey) + "|" +
                DateTimeOffset.UtcNow.ToUnixTimeSeconds().ToString(CultureInfo.InvariantCulture) + "|" +
                string.Join(",", caps);
            string payload = data + "\n" + Sign(data);
            string path = GetPath();
            string? dir = Path.GetDirectoryName(path);
            using var mutex = AcquireReceiptMutex(path);
            lock (FileLock)
            {
                if (OnlineLicenseServices.HasRecordedRevocation(licenseKey))
                {
                    return false;
                }

                if (!string.IsNullOrEmpty(dir))
                {
                    Directory.CreateDirectory(dir);
                }

                File.WriteAllText(path, payload);
            }
        }
        catch (Exception ex)
        {
            System.Diagnostics.Trace.TraceWarning(
                "OnlineValidationAttestation: failed to record: " + ex.GetType().Name + ": " + ex.Message);
        }

        return true;
    }

    /// <summary>Returns true when a valid, machine-matched, key-matched attestation exists whose timestamp is within
    /// <paramref name="window"/> of now (and not implausibly in the future). Fails closed on any error.</summary>
    public static bool HasValidWithin(string licenseKey, TimeSpan window) =>
        TryReadValid(licenseKey, window, out _);

    /// <summary>
    /// True when a receipt for <paramref name="licenseKey"/> recorded within <paramref name="window"/> lists
    /// <paramref name="capability"/> among the capabilities the server granted. Receipts written before
    /// capabilities were recorded grant nothing.
    /// </summary>
    internal static bool HasCapabilityWithin(string licenseKey, TimeSpan window, string capability)
    {
        if (string.IsNullOrEmpty(capability)) return HasValidWithin(licenseKey, window);
        return TryReadValid(licenseKey, window, out var caps) && Array.IndexOf(caps, capability) >= 0;
    }

    private static bool TryReadValid(string licenseKey, TimeSpan window, out string[] capabilities)
    {
        capabilities = Array.Empty<string>();
        if (string.IsNullOrWhiteSpace(licenseKey))
        {
            return false;
        }

        // A definitive denial withdrew this key's receipt; the marker holds even if deleting the receipt failed.
        if (OnlineLicenseServices.HasReceiptWithdrawal(licenseKey))
        {
            return false;
        }

        try
        {
            string path = GetPath();
            string payload;
            lock (FileLock)
            {
                if (!File.Exists(path))
                {
                    return false;
                }

                payload = File.ReadAllText(path);
            }

            int newline = payload.IndexOf('\n');
            if (newline <= 0)
            {
                return false;
            }

            string data = payload[..newline];
            string signature = payload[(newline + 1)..].Trim();

            // Tamper / wrong-machine check: the HMAC is keyed to this machine, so a copied or edited file fails here.
            if (!ConstantTimeEquals(Sign(data), signature))
            {
                return false;
            }

            string[] parts = data.Split('|');
            // Key hash, time and granted capabilities. Only the current receipt layout is read.
            if (parts.Length != 3)
            {
                return false;
            }

            // The attestation must belong to THIS license key.
            if (!ConstantTimeEquals(parts[0], KeyHash(licenseKey)))
            {
                return false;
            }

            if (!long.TryParse(parts[1], NumberStyles.Integer, CultureInfo.InvariantCulture, out long unix))
            {
                return false;
            }

            DateTimeOffset when = DateTimeOffset.FromUnixTimeSeconds(unix);
            DateTimeOffset now = DateTimeOffset.UtcNow;

            // A timestamp in the future means the clock was rolled back (or the record forged) — reject.
            if (when > now.AddMinutes(5))
            {
                return false;
            }

            if (when + window <= now)
            {
                return false;
            }

            if (parts[2].Length > 0)
            {
                capabilities = parts[2].Split(',');
            }

            return true;
        }
        catch
        {
            return false;
        }
    }

    /// <summary>Invalidates this key's prior-success receipt without deleting another license's receipt.</summary>
    internal static bool TryInvalidate(string licenseKey)
    {
        try
        {
            string path = GetPath();
            using var mutex = AcquireReceiptMutex(path);
            lock (FileLock)
            {
                if (File.ReadAllText(path).StartsWith(KeyHash(licenseKey) + "|", StringComparison.Ordinal))
                    File.Delete(path);
                return true;
            }
        }
        catch (FileNotFoundException) { return true; }
        catch (DirectoryNotFoundException) { return true; }
        catch (Exception ex)
        {
            System.Diagnostics.Trace.TraceWarning("Unable to invalidate the license attestation: " + ex.Message);
            return false;
        }
    }

    /// <summary>TEST-ONLY: holds the receipt's cross-process lock on the calling thread until disposed.</summary>
    internal static IDisposable HoldReceiptLockForTesting() => AcquireReceiptMutex(GetPath());

    private static LicenseCacheMutex AcquireReceiptMutex(string path)
    {
        string fullPath = Path.GetFullPath(path);
        bool windows = Path.DirectorySeparatorChar == '\\';
        string hash = KeyHash(windows ? fullPath.ToUpperInvariant() : fullPath).Replace('/', '-');
        return LicenseCacheMutex.Acquire((windows ? "Global\\" : "") + "AiDotNet-license-receipt-" + hash);
    }

    /// <summary>SHA-256 hash of the key (domain-separated) so the plaintext key never touches disk.</summary>
    private static string KeyHash(string key)
    {
        byte[] bytes = Encoding.UTF8.GetBytes("license-attest:" + key);
#if AIDN_LEGACY_TFM
        using var sha = SHA256.Create();
        return Convert.ToBase64String(sha.ComputeHash(bytes));
#else
        return Convert.ToBase64String(SHA256.HashData(bytes));
#endif
    }

    /// <summary>HMAC-SHA256 with a machine-derived key (same domain-separated scheme as TrialStateManager) — binds
    /// the attestation to this machine and makes the timestamp unforgeable.</summary>
    private static string Sign(string data)
    {
        string machineId = MachineFingerprint.GetMachineId();
        byte[] keyMaterial = Encoding.UTF8.GetBytes("AiDotNet.OnlineValidation.v1:" + machineId);
#if AIDN_LEGACY_TFM
        using var sha = SHA256.Create();
        byte[] signingKey = sha.ComputeHash(keyMaterial);
#else
        byte[] signingKey = SHA256.HashData(keyMaterial);
#endif
        using var hmac = new HMACSHA256(signingKey);
        return Convert.ToBase64String(hmac.ComputeHash(Encoding.UTF8.GetBytes(data)));
    }

    private static bool ConstantTimeEquals(string a, string b)
    {
        if (a.Length != b.Length)
        {
            return false;
        }

        int result = 0;
        for (int i = 0; i < a.Length; i++)
        {
            result |= a[i] ^ b[i];
        }

        return result == 0;
    }

    private sealed class PathOverrideScope : IDisposable
    {
        private readonly string? _previous;
        public PathOverrideScope(string? previous) => _previous = previous;
        public void Dispose() => _pathOverrideForTests = _previous;
    }
}
