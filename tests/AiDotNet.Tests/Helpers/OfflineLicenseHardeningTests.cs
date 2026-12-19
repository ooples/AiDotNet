using System;
using System.Collections.Generic;
using System.Linq;
using System.Net;
using System.Net.Http;
using System.Text;
using System.Threading;
using System.Threading.Tasks;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Models;
using Xunit;

namespace AiDotNet.Tests.Helpers;

/// <summary>
/// Hardening of signed aidn2 license tokens (Codex review, pass 2): local verification can't be overridden
/// by a server (N3), non-canonical or padded spellings never leave the machine (N4), connected hosts refresh
/// the revocation list anonymously (N5), revocations are recorded by token id (N6), and an outage receipt
/// only extends the capabilities the server granted.
/// </summary>
[Collection("License")]
public class OfflineLicenseHardeningTests
{
    private const string CustomValidateUrl = "https://custom.test/functions/v1/validate-license";
    private const string ServerSaysValid = "{\"valid\":true,\"tier\":\"enterprise\",\"capabilities\":[\"model:save\",\"model:load\"]}";

    private static string Token(string jti = "hardening-1", string sub = "hardening-license", DateTimeOffset? exp = null) =>
        LicenseTestSupport.SignedKeyV2(sub: sub, tier: "enterprise", jti: jti, exp: exp, caps: LicenseTestSupport.AllCapabilities);

    // ───────────── N3: a server can't override local verification ─────────────

    [Fact(Timeout = 60000)]
    public async Task Aidn2_ForgedToken_WithCustomServerSayingValid_IsInvalid_AndNeverSent()
    {
        await Task.Yield();
        using var cache = LicenseTestSupport.WithTempLicenseCache();
        string forged = LicenseTestSupport.SignedKeyV2(signingKey: LicenseTestSupport.CreateForeignSigningKey(),
            caps: LicenseTestSupport.AllCapabilities);
        var handler = new RecordingHandler(_ => ServerSaysValid);

        LicenseValidationResult result;
        using (LicensingHttp.OverrideClientForTesting(new HttpClient(handler)))
        {
            result = new LicenseValidator(new AiDotNetLicenseKey(forged) { ServerUrl = CustomValidateUrl }).Validate();
        }

        Assert.Equal(LicenseKeyStatus.Invalid, result.Status);
        Assert.DoesNotContain(handler.Requests, r => r.Body.Contains(forged.Split('.')[2]));
    }

    [Fact(Timeout = 60000)]
    public async Task Aidn2_RevokedLocally_CustomServerSayingValid_CannotClearIt()
    {
        await Task.Yield();
        using var cache = LicenseTestSupport.WithTempLicenseCache();
        string token = Token(jti: "hardening-revoked");
        var handler = new RecordingHandler(_ => ServerSaysValid);
        try
        {
            LicenseRevocationProvider.OverrideForTesting(
                LicenseTestSupport.SignedCrlV2(revokedJti: new[] { "hardening-revoked" }), DateTimeOffset.UtcNow);
            using (LicensingHttp.OverrideClientForTesting(new HttpClient(handler)))
            {
                var key = new AiDotNetLicenseKey(token) { ServerUrl = CustomValidateUrl };
                Assert.Equal(LicenseKeyStatus.Revoked, new LicenseValidator(key).Validate().Status);
                Assert.Equal(LicenseKeyStatus.Revoked, new LicenseValidator(key).Validate().Status);
            }
        }
        finally
        {
            LicenseRevocationProvider.OverrideForTesting(null, DateTimeOffset.UtcNow);
        }

        Assert.DoesNotContain(handler.Requests, r => r.Method == HttpMethod.Post);
    }

    // ───────────── N4: whitespace and non-canonical spellings ─────────────

    [Fact(Timeout = 60000)]
    public async Task Aidn2_WithSurroundingWhitespace_IsVerifiedLocally_NotSentOnline()
    {
        await Task.Yield();
        using var cache = LicenseTestSupport.WithTempLicenseCache();
        string token = "  " + Token(jti: "hardening-ws") + "\r\n";
        var handler = new RecordingHandler(_ => ServerSaysValid);

        LicenseValidationResult result;
        using (LicensingHttp.OverrideClientForTesting(new HttpClient(handler)))
        {
            result = new LicenseValidator(new AiDotNetLicenseKey(token) { ServerUrl = CustomValidateUrl }).Validate();
        }

        Assert.Equal(LicenseKeyStatus.Active, result.Status);
        Assert.DoesNotContain(handler.Requests, r => r.Method == HttpMethod.Post);
    }

    [Theory(Timeout = 60000)]
    [InlineData("padded")]
    [InlineData("trailing-bits")]
    [InlineData("malformed")]
    public async Task Aidn2_NonCanonicalOrMalformed_IsRejectedLocally_NotSentOnline(string variant)
    {
        await Task.Yield();
        using var cache = LicenseTestSupport.WithTempLicenseCache();
        string token = Token(jti: "hardening-canonical");
        string[] parts = token.Split('.');
        string mutated = variant switch
        {
            "padded" => parts[0] + "." + parts[1] + "==." + parts[2],
            // The 64-byte signature encodes to 86 characters; its last character carries 2 unused bits.
            "trailing-bits" => parts[0] + "." + parts[1] + "." + parts[2].Substring(0, 85) + FlipUnusedBits(parts[2][85]),
            _ => "aidn2.not-a-token",
        };
        Assert.NotEqual(token, mutated);
        var handler = new RecordingHandler(_ => ServerSaysValid);

        LicenseValidationResult result;
        using (LicensingHttp.OverrideClientForTesting(new HttpClient(handler)))
        {
            result = new LicenseValidator(new AiDotNetLicenseKey(mutated) { ServerUrl = CustomValidateUrl }).Validate();
        }

        Assert.Equal(LicenseKeyStatus.Invalid, result.Status);
        Assert.DoesNotContain(handler.Requests, r => r.Method == HttpMethod.Post);
    }

    private static char FlipUnusedBits(char c)
    {
        const string alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";
        int value = alphabet.IndexOf(c);
        return alphabet[value ^ 0x1];
    }

    // ───────────── N5: anonymous revocation-list refresh ─────────────

    [Fact(Timeout = 60000)]
    public async Task RevocationListRefresh_IsAnAnonymousGet_AndInstallsTheList()
    {
        await Task.Yield();
        using var cache = LicenseTestSupport.WithTempLicenseCache();
        string token = Token(jti: "hardening-crl-refresh");
        string crl = LicenseTestSupport.SignedCrlV2(revokedJti: new[] { "hardening-crl-refresh" });
        var handler = new RecordingHandler(url => url.Contains("get-revocations") ? crl : ServerSaysValid);
        try
        {
            LicenseRevocationProvider.OverrideForTesting(null, DateTimeOffset.UtcNow);
            using (LicensingHttp.OverrideClientForTesting(new HttpClient(handler)))
            {
                OnlineLicenseServices.RefreshRevocationListNow(new[] { CustomValidateUrl });
            }

            var request = Assert.Single(handler.Requests);
            Assert.Equal(HttpMethod.Get, request.Method);
            Assert.Equal("https://custom.test/functions/v1/get-revocations", request.Url);
            Assert.Equal(string.Empty, request.Body);
            Assert.False(request.HasAuthorization);
            Assert.Equal(LicenseKeyStatus.Revoked,
                new LicenseValidator(new AiDotNetLicenseKey(token) { ServerUrl = string.Empty }).Validate().Status);
        }
        finally
        {
            LicenseRevocationProvider.OverrideForTesting(null, DateTimeOffset.UtcNow);
        }
    }

    [Fact(Timeout = 60000)]
    public async Task Aidn2_OnAConnectedHost_RefreshesTheRevocationListInTheBackground()
    {
        await Task.Yield();
        using var cache = LicenseTestSupport.WithTempLicenseCache();
        var handler = new RecordingHandler(url => url.Contains("get-revocations") ? LicenseTestSupport.SignedCrlV2() : ServerSaysValid);
        OnlineLicenseServices.ResetRevocationListThrottleForTesting();
        try
        {
            using (LicensingHttp.OverrideClientForTesting(new HttpClient(handler)))
            {
                var result = new LicenseValidator(new AiDotNetLicenseKey(Token(jti: "hardening-bg")) { ServerUrl = CustomValidateUrl }).Validate();
                Assert.Equal(LicenseKeyStatus.Active, result.Status);
            }

            var deadline = DateTime.UtcNow.AddSeconds(20);
            while (handler.Requests.Count == 0 && DateTime.UtcNow < deadline)
            {
                await Task.Delay(50);
            }

            var request = Assert.Single(handler.Requests);
            Assert.Equal(HttpMethod.Get, request.Method);
            Assert.EndsWith("/get-revocations", request.Url);
            Assert.Equal(string.Empty, request.Body);

            // The refresh has fetched, installed and cached the list: wait for it, then check the cache write
            // landed in this test's cache directory (not the real one).
            Task refresh = OnlineLicenseServices.LastBackgroundRefreshForTesting;
            Assert.Same(refresh, await Task.WhenAny(refresh, Task.Delay(TimeSpan.FromSeconds(30))));
            Assert.True(System.IO.File.Exists(System.IO.Path.Combine(cache.Directory, "revocations.crl")));
        }
        finally
        {
            OnlineLicenseServices.ResetRevocationListThrottleForTesting();
        }
    }

    [Fact(Timeout = 60000)]
    public async Task Aidn2_InFullyOfflineMode_MakesNoRequestAtAll()
    {
        await Task.Yield();
        using var cache = LicenseTestSupport.WithTempLicenseCache();
        var handler = new RecordingHandler(_ => LicenseTestSupport.SignedCrlV2());
        OnlineLicenseServices.ResetRevocationListThrottleForTesting();
        try
        {
            using (LicensingHttp.OverrideClientForTesting(new HttpClient(handler)))
            {
                var result = new LicenseValidator(new AiDotNetLicenseKey(Token(jti: "hardening-silent")) { ServerUrl = string.Empty }).Validate();
                Assert.Equal(LicenseKeyStatus.Active, result.Status);
            }

            await Task.Delay(500);
            Assert.Empty(handler.Requests);
        }
        finally
        {
            OnlineLicenseServices.ResetRevocationListThrottleForTesting();
        }
    }

    [Fact(Timeout = 60000)]
    public async Task RevocationList_WrittenByAnotherProcess_IsPickedUp()
    {
        // Another process refreshed the cached list on disk; this process must not keep using what it
        // loaded at startup until its own next refresh.
        await Task.Yield();
        using var cache = LicenseTestSupport.WithTempLicenseCache();
        string token = Token(jti: "hardening-other-process");
        try
        {
            LicenseRevocationProvider.OverrideForTesting(null, DateTimeOffset.UtcNow);
            Assert.Equal(LicenseKeyStatus.Active, ValidateOffline(token).Status);

            OnlineLicenseServices.CacheCrlForTesting(
                LicenseTestSupport.SignedCrlV2(revokedJti: new[] { "hardening-other-process" }));
            Assert.Equal(LicenseKeyStatus.Revoked, ValidateOffline(token).Status);
        }
        finally
        {
            LicenseRevocationProvider.OverrideForTesting(null, DateTimeOffset.UtcNow);
        }
    }

    // ───────────── N6: revocations are recorded by token id ─────────────

    [Fact(Timeout = 60000)]
    public async Task Revocation_IsRecordedByTokenId_AndOutlivesTheList_ForEverySpellingOfTheToken()
    {
        await Task.Yield();
        using var cache = LicenseTestSupport.WithTempLicenseCache();
        string token = Token(jti: "hardening-n6");
        try
        {
            LicenseRevocationProvider.OverrideForTesting(
                LicenseTestSupport.SignedCrlV2(revokedJti: new[] { "hardening-n6" }), DateTimeOffset.UtcNow);
            Assert.Equal(LicenseKeyStatus.Revoked, ValidateOffline(token).Status);
        }
        finally
        {
            LicenseRevocationProvider.OverrideForTesting(null, DateTimeOffset.UtcNow);
        }

        // The list is gone; the same token, the same token with whitespace, and the cached-offline-token path
        // all stay revoked because the record is keyed by the verified jti, not by the token text.
        Assert.Equal(LicenseKeyStatus.Revoked, ValidateOffline(token).Status);
        Assert.Equal(LicenseKeyStatus.Revoked, ValidateOffline(" " + token + "\n").Status);
        Assert.Equal(LicenseKeyStatus.Revoked, AsymmetricLicenseVerifier.Verify(token, DateTimeOffset.UtcNow).Status);

        // An unrelated token is untouched.
        Assert.Equal(LicenseKeyStatus.Active, ValidateOffline(Token(jti: "hardening-n6-other")).Status);
    }

    private static LicenseValidationResult ValidateOffline(string token) =>
        new LicenseValidator(new AiDotNetLicenseKey(token) { ServerUrl = string.Empty }).Validate();

    // ───────────── (b) an outage receipt only extends what the server granted ─────────────

    [Fact(Timeout = 60000)]
    public async Task OutageReceipt_GrantsOnlyTheCapabilitiesTheServerGranted()
    {
        await Task.Yield();
        string path = System.IO.Path.Combine(System.IO.Path.GetTempPath(), "aidotnet-att-" + Guid.NewGuid().ToString("N"));
        const string key = "AIDN-TEST-OUTAGE-CAPS";
        var pending = new LicenseValidationResult(LicenseKeyStatus.ValidationPending);
        try
        {
            using (OnlineValidationAttestation.OverridePathForTesting(path))
            {
                OnlineValidationAttestation.Record(key, new[] { LicenseCapabilities.ModelLoad });

                Assert.True(ModelPersistenceGuard.IsLicensedFor(pending, key, LicenseCapabilities.ModelLoad));
                Assert.False(ModelPersistenceGuard.IsLicensedFor(pending, key, LicenseCapabilities.ModelSave));

                // A receipt without capabilities (an earlier SDK's format, or a server that granted none)
                // proves a validation happened but licenses no persistence.
                OnlineValidationAttestation.Record(key);
                Assert.True(OnlineValidationAttestation.HasValidWithin(key, OnlineValidationAttestation.AttestationValidity));
                Assert.False(ModelPersistenceGuard.IsLicensedFor(pending, key, LicenseCapabilities.ModelLoad));
            }
        }
        finally
        {
            if (System.IO.File.Exists(path)) System.IO.File.Delete(path);
        }
    }

    [Fact(Timeout = 60000)]
    public async Task OutageReceipt_InTheEarlierTwoFieldFormat_IsRejected()
    {
        // A receipt written by an earlier SDK: "<key hash>|<unix time>" and its machine-keyed HMAC, built here
        // byte for byte the way that SDK wrote it. Serialized formats are internal until v1, so only the
        // current layout is read and this receipt is refused outright, even where no capability is required.
        await Task.Yield();
        string path = System.IO.Path.Combine(System.IO.Path.GetTempPath(), "aidotnet-att-" + Guid.NewGuid().ToString("N"));
        const string key = "AIDN-TEST-LEGACY-RECEIPT";
        try
        {
            string keyHash;
            using (var sha = System.Security.Cryptography.SHA256.Create())
            {
                keyHash = Convert.ToBase64String(sha.ComputeHash(Encoding.UTF8.GetBytes("license-attest:" + key)));
            }

            string data = keyHash + "|" + DateTimeOffset.UtcNow.AddMinutes(-1).ToUnixTimeSeconds()
                .ToString(System.Globalization.CultureInfo.InvariantCulture);
            byte[] signingKey;
            using (var sha = System.Security.Cryptography.SHA256.Create())
            {
                signingKey = sha.ComputeHash(Encoding.UTF8.GetBytes("AiDotNet.OnlineValidation.v1:" + MachineFingerprint.GetMachineId()));
            }

            string signature;
            using (var hmac = new System.Security.Cryptography.HMACSHA256(signingKey))
            {
                signature = Convert.ToBase64String(hmac.ComputeHash(Encoding.UTF8.GetBytes(data)));
            }

            System.IO.File.WriteAllText(path, data + "\n" + signature);
            using (OnlineValidationAttestation.OverridePathForTesting(path))
            {
                Assert.False(OnlineValidationAttestation.HasValidWithin(key, OnlineValidationAttestation.AttestationValidity));
                Assert.False(ModelPersistenceGuard.IsLicensedFor(
                    new LicenseValidationResult(LicenseKeyStatus.ValidationPending), key, LicenseCapabilities.ModelSave));
                Assert.False(ModelPersistenceGuard.IsLicensedFor(
                    new LicenseValidationResult(LicenseKeyStatus.ValidationPending), key, LicenseCapabilities.None));
            }
        }
        finally
        {
            if (System.IO.File.Exists(path)) System.IO.File.Delete(path);
        }
    }

    [Fact(Timeout = 60000)]
    public async Task OutageReceipt_NeverAppliesToASignedToken()
    {
        // A signed aidn2 token is verified locally and is never pending; a receipt can't stand in for it.
        await Task.Yield();
        string path = System.IO.Path.Combine(System.IO.Path.GetTempPath(), "aidotnet-att-" + Guid.NewGuid().ToString("N"));
        string token = Token(jti: "hardening-receipt");
        try
        {
            using (OnlineValidationAttestation.OverridePathForTesting(path))
            {
                OnlineValidationAttestation.Record(token, LicenseTestSupport.AllCapabilities);
                Assert.False(ModelPersistenceGuard.IsLicensedFor(
                    new LicenseValidationResult(LicenseKeyStatus.ValidationPending), token, LicenseCapabilities.ModelSave));
            }
        }
        finally
        {
            if (System.IO.File.Exists(path)) System.IO.File.Delete(path);
        }
    }

    private sealed class RecordedRequest
    {
        public RecordedRequest(HttpMethod method, string url, string body, bool hasAuthorization)
        {
            Method = method;
            Url = url;
            Body = body;
            HasAuthorization = hasAuthorization;
        }

        public HttpMethod Method { get; }
        public string Url { get; }
        public string Body { get; }
        public bool HasAuthorization { get; }
    }

    private sealed class RecordingHandler : HttpMessageHandler
    {
        private readonly Func<string, string> _respond;
        private readonly List<RecordedRequest> _requests = new();

        public RecordingHandler(Func<string, string> respond) => _respond = respond;

        public IReadOnlyList<RecordedRequest> Requests
        {
            get
            {
                lock (_requests)
                {
                    return _requests.ToList();
                }
            }
        }

        protected override async Task<HttpResponseMessage> SendAsync(HttpRequestMessage request, CancellationToken cancellationToken)
        {
            string body = request.Content is null ? string.Empty : await request.Content.ReadAsStringAsync().ConfigureAwait(false);
            string url = request.RequestUri?.ToString() ?? string.Empty;
            lock (_requests)
            {
                _requests.Add(new RecordedRequest(request.Method, url, body, request.Headers.Authorization is not null));
            }

            return new HttpResponseMessage(HttpStatusCode.OK)
            {
                Content = new StringContent(_respond(url), Encoding.UTF8, "application/json")
            };
        }
    }

    // ───────────── offline mode silences telemetry; cache writes are atomic per writer ─────────────

    [Fact(Timeout = 60000)]
    public async Task OfflineMode_TelemetryIsNeitherQueuedNorSent()
    {
        await Task.Yield();
        var handler = new RecordingHandler(_ => "{}");
        string? previous = Environment.GetEnvironmentVariable(LicenseValidator.OfflineEnvVarName);
        using var collector = new LicensingTelemetryCollector(new HttpClient(handler), flushIntervalMs: 600_000, enabled: true)
        {
            PrimaryAnonKey = "test-primary-anon-key",
            LegacyAnonKey = "test-legacy-anon-key",
        };
        try
        {
            // Queued while online, then offline mode is switched on: the queued event never leaves the host.
            Environment.SetEnvironmentVariable(LicenseValidator.OfflineEnvVarName, null);
            collector.RecordLicensedOperation("persistence");
            Assert.Equal(1, collector.QueueCount);

            Environment.SetEnvironmentVariable(LicenseValidator.OfflineEnvVarName, "1");
            collector.RecordLicensedOperation("persistence");
            Assert.Equal(1, collector.QueueCount);
            Assert.Equal(0, await collector.FlushAsync());
            Assert.Equal(0, collector.QueueCount);
            Assert.Empty(handler.Requests);

            // Offline mode off again: telemetry works as configured.
            Environment.SetEnvironmentVariable(LicenseValidator.OfflineEnvVarName, null);
            collector.RecordLicensedOperation("persistence");
            Assert.Equal(1, await collector.FlushAsync());
            Assert.NotEmpty(handler.Requests);
        }
        finally
        {
            Environment.SetEnvironmentVariable(LicenseValidator.OfflineEnvVarName, previous);
        }
    }

    [Fact(Timeout = 60000)]
    public async Task CachedRevocationList_IsWritten_WhileAnotherWriterHoldsItsTempFile()
    {
        // Another process mid-write used to share the one "<file>.tmp" name, so its open temp file blocked this
        // write (and an unlucky interleaving deleted the other writer's finished file). Each write now has its
        // own temp file and replaces the destination in one step.
        await Task.Yield();
        using var cache = LicenseTestSupport.WithTempLicenseCache();
        System.IO.Directory.CreateDirectory(cache.Directory);
        string crlPath = System.IO.Path.Combine(cache.Directory, "revocations.crl");
        using (new System.IO.FileStream(crlPath + ".tmp", System.IO.FileMode.Create, System.IO.FileAccess.Write, System.IO.FileShare.None))
        {
            OnlineLicenseServices.CacheCrlForTesting("first");
            Assert.Equal("first", System.IO.File.ReadAllText(crlPath));

            // An existing file is replaced, not deleted and recreated.
            OnlineLicenseServices.CacheCrlForTesting("second");
            Assert.Equal("second", System.IO.File.ReadAllText(crlPath));
        }

        // No temp files of this writer are left behind.
        Assert.Equal(
            new[] { "revocations.crl", "revocations.crl.tmp" },
            System.IO.Directory.GetFiles(cache.Directory).Select(f => System.IO.Path.GetFileName(f)!).OrderBy(n => n, StringComparer.Ordinal).ToArray());
    }

    [Fact(Timeout = 60000)]
    public async Task Aidn2_WithAnUnknownSigningKey_IsRejectedWithoutContactingAnyServer()
    {
        // Not even the anonymous revocation-list refresh: such a token is rejected locally (ServerUrl remarks).
        await Task.Yield();
        using var cache = LicenseTestSupport.WithTempLicenseCache();
        string unknownKid = LicenseTestSupport.SignedKeyV2(kid: "kid-this-build-does-not-embed",
            signingKey: LicenseTestSupport.CreateForeignSigningKey(), caps: LicenseTestSupport.AllCapabilities);
        var handler = new RecordingHandler(_ => LicenseTestSupport.SignedCrlV2());
        OnlineLicenseServices.ResetRevocationListThrottleForTesting();
        try
        {
            using (LicensingHttp.OverrideClientForTesting(new HttpClient(handler)))
            {
                Assert.Equal(LicenseKeyStatus.Invalid, new LicenseValidator(new AiDotNetLicenseKey(unknownKid)).Validate().Status);
            }

            Task refresh = OnlineLicenseServices.LastBackgroundRefreshForTesting;
            Assert.Same(refresh, await Task.WhenAny(refresh, Task.Delay(TimeSpan.FromSeconds(30))));
            Assert.Empty(handler.Requests);

            // A token this build can verify, under the same conditions, does refresh the list.
            using (LicensingHttp.OverrideClientForTesting(new HttpClient(handler)))
            {
                Assert.Equal(LicenseKeyStatus.Active, new LicenseValidator(new AiDotNetLicenseKey(Token(jti: "known-kid"))).Validate().Status);
                refresh = OnlineLicenseServices.LastBackgroundRefreshForTesting;
                Assert.Same(refresh, await Task.WhenAny(refresh, Task.Delay(TimeSpan.FromSeconds(30))));
            }

            Assert.Single(handler.Requests);
        }
        finally
        {
            OnlineLicenseServices.ResetRevocationListThrottleForTesting();
        }
    }

    [Fact(Timeout = 60000)]
    public async Task RecordedDenial_IsKeptThroughTheTokensClockSkewWindow()
    {
        // The verifier accepts a token until exp + ClockSkew, so pruning the recorded revocations must not drop
        // its denial before then.
        await Task.Yield();
        using var cache = LicenseTestSupport.WithTempLicenseCache();
        long now = DateTimeOffset.UtcNow.ToUnixTimeSeconds();
        long justExpired = now - 60;
        long longGone = now - (long)AsymmetricLicenseVerifier.ClockSkew.TotalSeconds - 60;
        try
        {
            LicenseRevocationProvider.OverrideForTesting(
                LicenseTestSupport.SignedCrlV2(revokedJti: new[] { "skew-a", "skew-b", "skew-c" }), DateTimeOffset.UtcNow);
            Assert.True(LicenseRevocationProvider.IsRevoked(null, "skew-a", justExpired));
            Assert.True(LicenseRevocationProvider.IsRevoked(null, "skew-b", longGone));
            // A later denial rewrites (and prunes) the file.
            Assert.True(LicenseRevocationProvider.IsRevoked(null, "skew-c", now + 3600));

            string[] lines = System.IO.File.ReadAllLines(OnlineLicenseServices.RevokedTokensPath);
            Assert.Contains(lines, l => l.StartsWith("jti\tskew-a\t", StringComparison.Ordinal));
            Assert.DoesNotContain(lines, l => l.StartsWith("jti\tskew-b\t", StringComparison.Ordinal));
            Assert.Contains(lines, l => l.StartsWith("jti\tskew-c\t", StringComparison.Ordinal));
        }
        finally
        {
            LicenseRevocationProvider.OverrideForTesting(null, DateTimeOffset.UtcNow);
        }
    }

    [Fact(Timeout = 60000)]
    public async Task CachedRevocationList_FromTheSameSecond_IsMergedNotIgnored()
    {
        // Another process caches an additive list signed in the same second as the one in memory: both lists'
        // revocations apply (iat has one-second precision), as for a fetched list.
        await Task.Yield();
        using var cache = LicenseTestSupport.WithTempLicenseCache();
        long iat = DateTimeOffset.UtcNow.ToUnixTimeSeconds();
        long exp = DateTimeOffset.UtcNow.AddHours(1).ToUnixTimeSeconds();
        try
        {
            LicenseRevocationProvider.OverrideForTesting(
                LicenseTestSupport.SignedCrlV2(revokedJti: new[] { "same-second-a" }, iat: iat), DateTimeOffset.UtcNow);
            Assert.False(LicenseRevocationProvider.IsRevoked(null, "same-second-b", exp));

            OnlineLicenseServices.CacheCrlForTesting(LicenseTestSupport.SignedCrlV2(revokedJti: new[] { "same-second-b" }, iat: iat));
            Assert.True(LicenseRevocationProvider.IsRevoked(null, "same-second-b", exp));
            Assert.True(LicenseRevocationProvider.IsRevoked(null, "same-second-a", exp));

            // An older cached list is still ignored.
            OnlineLicenseServices.CacheCrlForTesting(LicenseTestSupport.SignedCrlV2(revokedJti: new[] { "older-c" }, iat: iat - 10));
            Assert.False(LicenseRevocationProvider.IsRevoked(null, "older-c", exp));
        }
        finally
        {
            LicenseRevocationProvider.OverrideForTesting(null, DateTimeOffset.UtcNow);
        }
    }
}
