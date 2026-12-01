using System;
using System.IO;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using Xunit;

namespace AiDotNet.Tests.Helpers;

/// <summary>
/// The SDK trusts both license-signing keys: <c>prod-2026a</c> (hosted Supabase, legacy host) and
/// <c>selfhost-2026a</c> (the self-hosted stack behind <see cref="LicensingEndpoints.PrimaryBaseUrl"/>).
/// These tests use the committed key manifest (src/BuildKey/LicensePublicKey.json, embedded as
/// <c>AiDotNet.LicensePublicKey</c>) and a real token minted by https://api.aidotnet.dev/functions/v1/issue-license.
/// </summary>
[Collection("License")]
public class SelfHostedLicenseKeyTests
{
    // Issued 2026-12-01 by api.aidotnet.dev for a smoke-test license (since revoked) with
    // machine_id_hash "aidotnet-selfhost-token-test". Claims: kid=selfhost-2026a, tier=community,
    // iat=1796145255, exp=iat+14d, jti=sub=02d5fa53-0372-4334-a598-c9d4b6045478.
    private const string SelfHostedToken =
        "aidn2.eyJzdWIiOiIwMmQ1ZmE1My0wMzcyLTQzMzQtYTU5OC1jOWQ0YjYwNDU0NzgiLCJ0aWVyIjoiY29tbXVuaXR5Iiwic2VhdHMiOjEs" +
        "ImlhdCI6MTc5NjE0NTI1NSwiZXhwIjoxNzk3MzU0ODU1LCJraWQiOiJzZWxmaG9zdC0yMDI2YSIsImFsZyI6IkVkRFNBIiwianRpIjoiMDJk" +
        "NWZhNTMtMDM3Mi00MzM0LWE1OTgtYzlkNGI2MDQ1NDc4IiwiY2FwcyI6WyJ0ZW5zb3JzOmxvYWQiXSwibWFjaCI6ImFpZG90bmV0LXNlbGZo" +
        "b3N0LXRva2VuLXRlc3QifQ" +
        ".F1oxFSFx4kCV10xEhiORuAniVw5gAF8GUK8rXJayxb1dseI4KJ0vmLdZYHjUcVK50_TWB6g9zibItLi5aQldCQ";

    private static readonly DateTimeOffset WithinValidity = DateTimeOffset.FromUnixTimeSeconds(1796145255 + 3600);

    [Fact(Timeout = 60000)]
    public async Task EmbeddedManifest_TrustsHostedAndSelfHostedSigningKeys()
    {
        await Task.Yield();
        var keys = LoadEmbeddedManifest();

        Assert.Contains("prod-2026a", keys.Keys);
        Assert.Contains("selfhost-2026a", keys.Keys);
        Assert.All(keys.Values, k => Assert.Equal(LicensePublicKeyProvider.Ed25519PublicKeySize, k.Length));
        Assert.False(keys["prod-2026a"].SequenceEqual(keys["selfhost-2026a"]));
    }

    [Fact(Timeout = 60000)]
    public async Task TokenIssuedByNewHost_SignatureVerifiesAgainstEmbeddedKey()
    {
        await Task.Yield();
        using (LicenseTestSupport.WithLicensePublicKeys(LoadEmbeddedManifest()))
        {
            LicenseRevocationProvider.OverrideForTesting(null, WithinValidity);
            try
            {
                var result = AsymmetricLicenseVerifier.Verify(SelfHostedToken, WithinValidity);

                // The signature, kid and expiry checks all pass; the only failure left is the node-lock, because
                // the token is bound to the smoke-test machine id and not to this machine. A bad signature or an
                // unknown kid is reported before the machine binding is ever looked at.
                Assert.Equal(LicenseKeyStatus.Invalid, result.Status);
                Assert.Contains("bound to a different machine", result.Message, StringComparison.OrdinalIgnoreCase);
            }
            finally
            {
                LicenseRevocationProvider.OverrideForTesting(null, DateTimeOffset.UtcNow);
            }
        }
    }

    [Fact(Timeout = 60000)]
    public async Task TokenIssuedByNewHost_TamperedClaims_FailSignature()
    {
        await Task.Yield();
        // Same signature over different claims (tier community -> enterprise).
        string[] parts = SelfHostedToken.Split('.');
        string claims = System.Text.Encoding.UTF8.GetString(FromBase64Url(parts[1]))
            .Replace("\"tier\":\"community\"", "\"tier\":\"enterprise\"");
        string forged = parts[0] + "." + ToBase64Url(System.Text.Encoding.UTF8.GetBytes(claims)) + "." + parts[2];

        using (LicenseTestSupport.WithLicensePublicKeys(LoadEmbeddedManifest()))
        {
            var result = AsymmetricLicenseVerifier.Verify(forged, WithinValidity);

            Assert.Equal(LicenseKeyStatus.Invalid, result.Status);
            Assert.Contains("signature verification failed", result.Message, StringComparison.OrdinalIgnoreCase);
        }
    }

    [Fact(Timeout = 60000)]
    public async Task TokenIssuedByNewHost_WithoutSelfHostedKey_IsRejected()
    {
        // A build that only trusts the hosted key (older SDKs) cannot verify a self-hosted token.
        await Task.Yield();
        var hostedOnly = LoadEmbeddedManifest()
            .Where(kv => kv.Key == "prod-2026a")
            .ToDictionary(kv => kv.Key, kv => kv.Value, StringComparer.Ordinal);

        using (LicenseTestSupport.WithLicensePublicKeys(hostedOnly))
        {
            var result = AsymmetricLicenseVerifier.Verify(SelfHostedToken, WithinValidity);

            Assert.Equal(LicenseKeyStatus.Invalid, result.Status);
            Assert.Contains("selfhost-2026a", result.Message, StringComparison.Ordinal);
        }
    }

    private static System.Collections.Generic.Dictionary<string, byte[]> LoadEmbeddedManifest()
    {
        var assembly = typeof(LicensePublicKeyProvider).Assembly;
        using var stream = assembly.GetManifestResourceStream("AiDotNet.LicensePublicKey")
            ?? throw new InvalidOperationException(
                "AiDotNet.LicensePublicKey is not embedded; src/BuildKey/LicensePublicKey.json is missing.");
        using var reader = new StreamReader(stream);
        return LicensePublicKeyProvider.Parse(reader.ReadToEnd())
            ?? throw new InvalidOperationException("The embedded license public-key manifest has no usable key.");
    }

    private static byte[] FromBase64Url(string value)
    {
        string s = value.Replace('-', '+').Replace('_', '/');
        return Convert.FromBase64String(s.PadRight(s.Length + (4 - s.Length % 4) % 4, '='));
    }

    private static string ToBase64Url(byte[] bytes) =>
        Convert.ToBase64String(bytes).Replace('+', '-').Replace('/', '_').TrimEnd('=');
}
