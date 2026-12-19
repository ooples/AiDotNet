using System;
using System.IO;
using System.Security.Cryptography;
using System.Text;
using AiDotNet.Helpers;
using Xunit;

namespace AiDotNet.Tests.Helpers;

/// <summary>
/// Tests the online-validation attestation that closes the "block the license server → unbounded ValidationPending
/// → free persistence" bypass. The attestation must: honour a recent record for the SAME key, reject a different
/// key, reject when absent (never validated), reject once the window lapses, and reject a tampered file.
/// </summary>
public sealed class OnlineValidationAttestationTests : IDisposable
{
    private readonly string _dir;
    private readonly string _path;
    private readonly IDisposable _override;

    public OnlineValidationAttestationTests()
    {
        _dir = Path.Combine(Path.GetTempPath(), "aidn-att-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(_dir);
        _path = Path.Combine(_dir, "validation.att");
        _override = OnlineValidationAttestation.OverridePathForTesting(_path);
    }

    public void Dispose()
    {
        _override.Dispose();
        try { Directory.Delete(_dir, recursive: true); } catch { /* best effort */ }
    }

    [Fact]
    public void Recorded_key_is_valid_within_window()
    {
        OnlineValidationAttestation.Record("aidn.abc.def");
        Assert.True(OnlineValidationAttestation.HasValidWithin("aidn.abc.def", TimeSpan.FromDays(30)));
    }

    [Fact]
    public void Different_key_is_not_honoured()
    {
        OnlineValidationAttestation.Record("aidn.abc.def");
        Assert.False(OnlineValidationAttestation.HasValidWithin("AIDN-PROD-somethingelse", TimeSpan.FromDays(30)));
    }

    [Fact]
    public void Absent_attestation_fails_closed()
    {
        // Never recorded — this is the bypass case (blocked server, never validated) and MUST be denied.
        Assert.False(OnlineValidationAttestation.HasValidWithin("aidn.abc.def", TimeSpan.FromDays(30)));
    }

    [Fact]
    public void Lapsed_window_is_rejected()
    {
        OnlineValidationAttestation.Record("aidn.abc.def");
        // A zero-length window means "must have validated in the last instant" — the just-written record is already
        // outside it, proving the time bound is enforced (a permanently-blocked server eventually fails closed).
        Assert.False(OnlineValidationAttestation.HasValidWithin("aidn.abc.def", TimeSpan.Zero));
    }

    [Fact]
    public void Tampered_file_is_rejected()
    {
        OnlineValidationAttestation.Record("aidn.abc.def");
        // Flip the signature line — the HMAC no longer verifies, so the record is rejected.
        var lines = File.ReadAllText(_path);
        File.WriteAllText(_path, lines + "TAMPER");
        Assert.False(OnlineValidationAttestation.HasValidWithin("aidn.abc.def", TimeSpan.FromDays(30)));

        // Garbage content is also rejected.
        File.WriteAllText(_path, "not-a-valid-envelope");
        Assert.False(OnlineValidationAttestation.HasValidWithin("aidn.abc.def", TimeSpan.FromDays(30)));
    }

    [Fact]
    public void Receipt_without_the_capabilities_field_is_rejected()
    {
        // A correctly signed receipt in the earlier two-field layout (key hash | time). Only the current layout
        // (key hash | time | capabilities) is read, so it grants nothing.
        const string key = "aidn.abc.def";
        string keyHash = Convert.ToBase64String(Sha256(Encoding.UTF8.GetBytes("license-attest:" + key)));
        string data = keyHash + "|" + DateTimeOffset.UtcNow.ToUnixTimeSeconds().ToString(System.Globalization.CultureInfo.InvariantCulture);
        byte[] signingKey = Sha256(Encoding.UTF8.GetBytes("AiDotNet.OnlineValidation.v1:" + MachineFingerprint.GetMachineId()));
        string signature;
        using (var hmac = new HMACSHA256(signingKey))
        {
            signature = Convert.ToBase64String(hmac.ComputeHash(Encoding.UTF8.GetBytes(data)));
        }

        File.WriteAllText(_path, data + "\n" + signature);
        Assert.False(OnlineValidationAttestation.HasValidWithin(key, TimeSpan.FromDays(30)));

        // The same receipt with the capabilities field (empty) is the current layout and is honoured, so the
        // rejection above comes from the layout alone.
        data += "|";
        using (var hmac = new HMACSHA256(signingKey))
        {
            signature = Convert.ToBase64String(hmac.ComputeHash(Encoding.UTF8.GetBytes(data)));
        }

        File.WriteAllText(_path, data + "\n" + signature);
        Assert.True(OnlineValidationAttestation.HasValidWithin(key, TimeSpan.FromDays(30)));
    }

    private static byte[] Sha256(byte[] bytes)
    {
        using var sha = SHA256.Create();
        return sha.ComputeHash(bytes);
    }
}
