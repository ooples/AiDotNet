using System;
using System.Collections.Generic;
using System.IO;
using System.Text.RegularExpressions;
using System.Threading.Tasks;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Models;
using Xunit;

namespace AiDotNet.Tests.Helpers;

/// <summary>
/// Enterprise offline license files: a one-year aidn2 token minted by the admin-issue-offline-license edge
/// function, read from a license file, and verified with no network access for its whole lifetime.
/// </summary>
[Collection("License")]
public class OfflineLicenseFileTests
{
    // Cross-language golden vector: produced by website/supabase/functions/_shared/aidn2.ts
    // signOfflineLicenseToken (the edge function's signer) with a throwaway Ed25519 key whose private half was
    // discarded. Only its public half is here. Proves the TypeScript signer and the C# verifier agree on the
    // wire format, claim names and the one-year lifetime.
    private const string GoldenKid = "golden-offline-kid";
    private const string GoldenPublicKey = "6tL6QN9heh-TCs87LSBX6XtXHh2WCrgUI3XjPAlTe8s";
    private const long GoldenIat = 1798000000;
    private const string GoldenToken =
        "aidn2.eyJzdWIiOiIxMTExMTExMS0yMjIyLTQzMzMtODQ0NC01NTU1NTU1NTU1NTUiLCJ0aWVyIjoiZW50ZXJwcmlzZSIsInNlYXRzIjox" +
        "LCJpYXQiOjE3OTgwMDAwMDAsImV4cCI6MTgyOTUzNjAwMCwia2lkIjoiZ29sZGVuLW9mZmxpbmUta2lkIiwiYWxnIjoiRWREU0EiLCJqdGki" +
        "OiI5OTk5OTk5OS04ODg4LTQ3NzctODY2Ni01NTU1NTU1NTU1NTUiLCJjYXBzIjpbInRlbnNvcnM6c2F2ZSIsInRlbnNvcnM6bG9hZCIsIm1v" +
        "ZGVsOnNhdmUiLCJtb2RlbDpsb2FkIiwib2ZmbGluZSJdfQ.Lcg6t4t8yIPSHBxWYiuPJwdWeEsJBBbkmx8Xtp1b7txP_N79V9Ky7BvyBQBAe" +
        "JLcsfvQSmVLXBplZ76Gp4JLDA";
    private const string GoldenJti = "99999999-8888-4777-8666-555555555555";

    private static readonly DateTimeOffset GoldenIssued = DateTimeOffset.FromUnixTimeSeconds(GoldenIat);

    private static Dictionary<string, byte[]> KeysWithGolden()
    {
        var keys = LicenseTestSupport.DefaultTestKeySet();
        keys[GoldenKid] = Base64UrlHelper.Decode(GoldenPublicKey);
        return keys;
    }

    // Default ServerUrl (null): an aidn2 token whose kid this build embeds is verified locally, never online.
    private static LicenseValidationResult ValidateAt(string token, DateTimeOffset now) =>
        new LicenseValidator(new AiDotNetLicenseKey(token), () => now).Validate();

    private static string OneYearToken(string? mach = null, string? kid = null,
        Org.BouncyCastle.Crypto.AsymmetricKeyParameter? signingKey = null, string jti = "offline-issuance-1") =>
        LicenseTestSupport.SignedKeyV2(
            sub: "license-1", tier: "enterprise", seats: 1,
            iat: DateTimeOffset.UtcNow, exp: DateTimeOffset.UtcNow.AddDays(365),
            kid: kid, signingKey: signingKey, jti: jti,
            caps: new[] { "tensors:save", "tensors:load", "model:save", "model:load", LicenseCapabilities.Offline },
            mach: mach);

    [Fact(Timeout = 60000)]
    public async Task Valid_EdgeFunctionToken_IsActiveOfflineForItsWholeYear()
    {
        await Task.Yield();
        using var _ = LicenseTestSupport.WithLicensePublicKeys(KeysWithGolden());

        foreach (var at in new[] { GoldenIssued.AddHours(1), GoldenIssued.AddDays(180), GoldenIssued.AddDays(364) })
        {
            var result = ValidateAt(GoldenToken, at);
            Assert.Equal(LicenseKeyStatus.Active, result.Status);
            Assert.Equal("enterprise", result.Tier);
            Assert.True(result.HasCapability(LicenseCapabilities.Offline));
            Assert.True(result.HasCapability(LicenseCapabilities.ModelSave));
            Assert.Equal(GoldenIssued.AddDays(365), result.ExpiresAt);
        }
    }

    [Fact(Timeout = 60000)]
    public async Task Expired_EdgeFunctionToken_IsExpiredAfterOneYear()
    {
        await Task.Yield();
        using var _ = LicenseTestSupport.WithLicensePublicKeys(KeysWithGolden());

        var result = ValidateAt(GoldenToken, GoldenIssued.AddDays(365).AddHours(1));
        Assert.Equal(LicenseKeyStatus.Expired, result.Status);
    }

    [Fact(Timeout = 60000)]
    public async Task Valid_MachineBoundFile_IsActiveOnThisMachine()
    {
        await Task.Yield();
        var result = ValidateAt(OneYearToken(mach: AiDotNetLicenseKey.GetMachineIdHash()), DateTimeOffset.UtcNow);
        Assert.Equal(LicenseKeyStatus.Active, result.Status);
        Assert.True(result.HasCapability(LicenseCapabilities.Offline));
    }

    [Fact(Timeout = 60000)]
    public async Task WrongMachine_IsInvalid()
    {
        await Task.Yield();
        var result = ValidateAt(OneYearToken(mach: new string('0', 64)), DateTimeOffset.UtcNow);
        Assert.Equal(LicenseKeyStatus.Invalid, result.Status);
        Assert.Contains("different machine", result.Message, StringComparison.OrdinalIgnoreCase);
    }

    [Fact(Timeout = 60000)]
    public async Task TamperedSignature_IsInvalid()
    {
        await Task.Yield();
        using var _ = LicenseTestSupport.WithLicensePublicKeys(KeysWithGolden());
        int lastDot = GoldenToken.LastIndexOf('.');
        char flipped = GoldenToken[lastDot + 1] == 'A' ? 'B' : 'A';
        string tampered = GoldenToken.Substring(0, lastDot + 1) + flipped + GoldenToken.Substring(lastDot + 2);

        var result = ValidateAt(tampered, GoldenIssued.AddHours(1));
        Assert.Equal(LicenseKeyStatus.Invalid, result.Status);
    }

    [Fact(Timeout = 60000)]
    public async Task TamperedClaims_ExtendedExpiry_IsInvalid()
    {
        await Task.Yield();
        using var _ = LicenseTestSupport.WithLicensePublicKeys(KeysWithGolden());
        var parts = GoldenToken.Split('.');
        string claims = System.Text.Encoding.UTF8.GetString(Base64UrlHelper.Decode(parts[1]));
        string extended = claims.Replace("\"exp\":1829536000", "\"exp\":1893456000");
        Assert.NotEqual(claims, extended);
        string forged = parts[0] + "." + Base64UrlHelper.Encode(System.Text.Encoding.UTF8.GetBytes(extended)) + "." + parts[2];

        var result = ValidateAt(forged, GoldenIssued.AddDays(400));
        Assert.Equal(LicenseKeyStatus.Invalid, result.Status);
    }

    [Fact(Timeout = 60000)]
    public async Task WrongKid_UnknownToThisBuild_IsInvalid()
    {
        await Task.Yield();
        // The golden token's kid is not embedded in the default key set.
        var result = new LicenseValidator(new AiDotNetLicenseKey(GoldenToken) { ServerUrl = string.Empty },
            () => GoldenIssued.AddHours(1)).Validate();
        Assert.Equal(LicenseKeyStatus.Invalid, result.Status);
        Assert.Contains("kid", result.Message, StringComparison.OrdinalIgnoreCase);
    }

    [Fact(Timeout = 60000)]
    public async Task WrongKid_NamingAnotherEmbeddedKey_IsInvalid()
    {
        await Task.Yield();
        using var _ = LicenseTestSupport.WithLicensePublicKeys(KeysWithGolden());
        // Signed by the test key but claiming the golden kid: verified against the wrong public key.
        var result = ValidateAt(OneYearToken(kid: GoldenKid), DateTimeOffset.UtcNow);
        Assert.Equal(LicenseKeyStatus.Invalid, result.Status);
    }

    [Fact(Timeout = 60000)]
    public async Task ForeignSigningKey_IsInvalid()
    {
        await Task.Yield();
        var result = ValidateAt(OneYearToken(signingKey: LicenseTestSupport.CreateForeignSigningKey()), DateTimeOffset.UtcNow);
        Assert.Equal(LicenseKeyStatus.Invalid, result.Status);
    }

    [Fact(Timeout = 60000)]
    public async Task RevokedIssuance_InSignedRevocationList_IsRevoked()
    {
        await Task.Yield();
        using var _ = LicenseTestSupport.WithLicensePublicKeys(KeysWithGolden());
        // The revocation is recorded durably; keep that record out of the collection's shared cache so the
        // other golden-token tests still see an unrevoked token.
        using var cache = new TempCacheDir();
        try
        {
            LicenseRevocationProvider.OverrideForTesting(
                LicenseTestSupport.SignedCrlV2(revokedJti: new[] { GoldenJti }), DateTimeOffset.UtcNow);
            var result = ValidateAt(GoldenToken, GoldenIssued.AddHours(1));
            Assert.Equal(LicenseKeyStatus.Revoked, result.Status);
        }
        finally
        {
            LicenseRevocationProvider.OverrideForTesting(null, DateTimeOffset.UtcNow);
        }
    }

    [Fact(Timeout = 60000)]
    public async Task LicenseFile_FromAidotnetLicenseFileEnvVar_YieldsTheTokenLine()
    {
        await Task.Yield();
        string path = Path.Combine(Path.GetTempPath(), "aidotnet-license-test-" + Guid.NewGuid().ToString("N") + ".lic");
        string token = OneYearToken(mach: AiDotNetLicenseKey.GetMachineIdHash());
        // Same layout the edge function's buildLicenseFile emits: '#' header lines, then the token.
        File.WriteAllText(path, string.Join("\n", new[]
        {
            "# AiDotNet Enterprise offline license file",
            "# License: license-1",
            "# Expires: 2027-12-18T00:00:00.000Z",
            "# Install: save as ~/.aidotnet/license.key, or set AIDOTNET_LICENSE_FILE to this file's path.",
            token,
            string.Empty,
        }));
        try
        {
            using var keyEnv = new EnvScope(LicenseKeyResolver.EnvVarName, null);
            using var fileEnv = new EnvScope(LicenseKeyResolver.FileEnvVarName, path);

            string? resolved = LicenseKeyResolver.Resolve(null);
            Assert.Equal(token, resolved);
            Assert.Equal(LicenseKeyStatus.Active, ValidateAt(resolved ?? string.Empty, DateTimeOffset.UtcNow).Status);
        }
        finally
        {
            File.Delete(path);
        }
    }

    [Fact(Timeout = 60000)]
    public async Task LicenseFile_ExplicitKeyEnvVar_TakesPrecedenceOverFile()
    {
        await Task.Yield();
        string path = Path.Combine(Path.GetTempPath(), "aidotnet-license-test-" + Guid.NewGuid().ToString("N") + ".lic");
        File.WriteAllText(path, "# header\nfrom-file\n");
        try
        {
            using var keyEnv = new EnvScope(LicenseKeyResolver.EnvVarName, "from-env");
            using var fileEnv = new EnvScope(LicenseKeyResolver.FileEnvVarName, path);
            Assert.Equal("from-env", LicenseKeyResolver.Resolve(null));
        }
        finally
        {
            File.Delete(path);
        }
    }

    [Fact(Timeout = 60000)]
    public async Task GetMachineIdHash_IsTheValueTheVerifierBindsTo()
    {
        await Task.Yield();
        string hash = AiDotNetLicenseKey.GetMachineIdHash();
        Assert.Matches(new Regex("^[0-9a-f]{64}$", RegexOptions.None, TimeSpan.FromSeconds(1)), hash);
        Assert.Equal(LicenseValidator.GetMachineIdHash(), hash);
    }

    private sealed class TempCacheDir : IDisposable
    {
        private readonly string _dir = Path.Combine(Path.GetTempPath(), "aidotnet-license-cache-" + Guid.NewGuid().ToString("N"));
        private readonly IDisposable _scope;

        public TempCacheDir() => _scope = OnlineLicenseServices.OverrideCacheDirForTesting(_dir);

        public void Dispose()
        {
            _scope.Dispose();
            if (Directory.Exists(_dir)) Directory.Delete(_dir, recursive: true);
        }
    }

    private sealed class EnvScope : IDisposable
    {
        private readonly string _name;
        private readonly string? _previous;

        public EnvScope(string name, string? value)
        {
            _name = name;
            _previous = Environment.GetEnvironmentVariable(name);
            Environment.SetEnvironmentVariable(name, value);
        }

        public void Dispose() => Environment.SetEnvironmentVariable(_name, _previous);
    }
}
