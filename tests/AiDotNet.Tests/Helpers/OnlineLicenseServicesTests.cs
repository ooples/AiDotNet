using System;
using System.IO;
using System.Threading.Tasks;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Models;
using Xunit;

namespace AiDotNet.Tests.Helpers;

/// <summary>
/// Tests the v2 client glue: sibling-URL derivation, the cached offline aidn2 token fallback (used when the
/// server is unreachable), and the on-disk CRL cache round-trip. Runs in the License collection so the
/// fixture's test public key is embedded and offline aidn2 verification succeeds.
/// </summary>
[Collection("License")]
public class OnlineLicenseServicesTests
{
    private const string ServerKey = "AIDN-PROD-COMMUNITY-0123456789abcdef0123456789abcdef";

    [Fact(Timeout = 60000)]
    public async Task PersistenceGuard_RevalidatesWhenBuilderChangesEndpointForSameKey()
    {
        await Task.Yield();
        using var dir = new TempCacheDir();
        using var cache = OnlineLicenseServices.OverrideCacheDirForTesting(dir.Path);
        using var attestation = OnlineValidationAttestation.OverridePathForTesting(Path.Combine(dir.Path, "validation.att"));
        var key = new AiDotNetLicenseKey(LicenseTestSupport.SignedKeyV2()) { ServerUrl = string.Empty };
        using var scope = ModelPersistenceGuard.SetActiveLicenseKey(key);
        ModelPersistenceGuard.EnforceBeforeLoad();
        key.ServerUrl = "http://127.0.0.1:1/check";
        Assert.Throws<AiDotNet.Exceptions.LicenseRequiredException>(ModelPersistenceGuard.EnforceBeforeLoad);
    }

#if !NET471
    [Fact(Timeout = 60000)]
    public async Task OnlineCache_RefreshesAfterOneHour_AndRemembersRevocationAcrossOutages()
    {
        using var dir = new TempCacheDir();
        using var cache = OnlineLicenseServices.OverrideCacheDirForTesting(dir.Path);
        using var attestation = OnlineValidationAttestation.OverridePathForTesting(Path.Combine(dir.Path, "validation.att"));
        var clock = DateTimeOffset.UtcNow;
        using var server = new SimulatedProvider();
        using var http = new System.Net.Http.HttpClient(server);
        var key = new AiDotNetLicenseKey(ServerKey) { ServerUrl = "https://provider.invalid/check" };
        var validator = new LicenseValidator(key, () => clock, http);

        var active = validator.Validate();
        Assert.Equal(LicenseKeyStatus.Active, active.Status);
        server.Response = """{"valid":false,"error":"license_revoked"}""";
        clock = clock.AddMinutes(59);
        Assert.Same(active, await validator.ValidateAsync());
        Assert.Equal(1, server.Calls);

        string token = LicenseTestSupport.SignedKeyV2(mach: LicenseValidator.GetMachineIdHash());
        OnlineLicenseServices.CacheOfflineTokenForTesting(ServerKey, token);
        clock = clock.AddMinutes(1);
        Assert.Equal(LicenseKeyStatus.Revoked, (await validator.ValidateAsync()).Status);
        Assert.Equal(2, server.Calls);

        server.Response = null;
        var restarted = new LicenseValidator(key, () => clock, http);
        Assert.Equal(LicenseKeyStatus.Revoked, restarted.Validate().Status);
        server.Response = """{"valid":true}""";
        Assert.Equal(LicenseKeyStatus.Active, (await restarted.ValidateAsync()).Status);
        Assert.Null(OnlineLicenseServices.TryValidateCachedOfflineToken(ServerKey));
    }

    [Fact(Timeout = 60000)]
    public async Task OnlineCache_OutagePreservesOriginalGraceDeadline()
    {
        using var dir = new TempCacheDir();
        using var cache = OnlineLicenseServices.OverrideCacheDirForTesting(dir.Path);
        using var attestation = OnlineValidationAttestation.OverridePathForTesting(Path.Combine(dir.Path, "validation.att"));
        var start = DateTimeOffset.UtcNow;
        var clock = start;
        using var server = new SimulatedProvider();
        using var http = new System.Net.Http.HttpClient(server);
        var validator = new LicenseValidator(new AiDotNetLicenseKey(ServerKey) { ServerUrl = "https://provider.invalid/check" },
            () => clock, http);
        var active = await validator.ValidateAsync();
        Assert.Equal(LicenseKeyStatus.Active, active.Status);

        server.Response = null;
        clock = start.AddHours(2);
        Assert.Same(active, validator.Validate());
        Assert.Equal(2, server.Calls);
        clock = start.AddDays(7);
        Assert.Equal(LicenseKeyStatus.Expired, (await validator.ValidateAsync()).Status);
        Assert.Equal(3, server.Calls);
    }

    private sealed class SimulatedProvider : System.Net.Http.HttpMessageHandler
    {
        internal string? Response { get; set; } = """{"valid":true}""";
        internal int Calls { get; private set; }
        internal Task? HoldResponse { get; set; }

        protected override async Task<System.Net.Http.HttpResponseMessage> SendAsync(System.Net.Http.HttpRequestMessage request,
            System.Threading.CancellationToken cancellationToken)
        {
            Calls++;
            if (HoldResponse is not null) await HoldResponse.ConfigureAwait(false);
            if (Response is null) throw new System.Net.Http.HttpRequestException("Simulated outage");
            return new System.Net.Http.HttpResponseMessage(System.Net.HttpStatusCode.OK)
            {
                Content = new System.Net.Http.StringContent(Response)
            };
        }
    }

    [Theory(Timeout = 60000)]
    [InlineData(false)]
    [InlineData(true)]
    public async Task ConcurrentRevocation_RejectsCachedOfflineAndOlderInflightGrants(bool alreadyRevoked)
    {
        using var dir = new TempCacheDir();
        using var cache = OnlineLicenseServices.OverrideCacheDirForTesting(dir.Path);
        using var attestation = OnlineValidationAttestation.OverridePathForTesting(Path.Combine(dir.Path, "validation.att"));
        var signed = LicenseTestSupport.SignedKeyV2();
        var online = new AiDotNetLicenseKey(signed) { ServerUrl = "https://provider.invalid/check" };
        var offline = new LicenseValidator(new AiDotNetLicenseKey(signed) { ServerUrl = string.Empty });
        using var fast = new SimulatedProvider();
        using var http = new System.Net.Http.HttpClient(fast);
        var active = new LicenseValidator(online, () => DateTimeOffset.UtcNow, http);
        var other = new LicenseValidator(online, () => DateTimeOffset.UtcNow, http);
        Assert.Equal(LicenseKeyStatus.Active, active.Validate().Status);
        Assert.Equal(LicenseKeyStatus.Active, offline.Validate().Status);

        fast.Response = """{"valid":false,"error":"license_revoked"}""";
        if (alreadyRevoked) Assert.Equal(LicenseKeyStatus.Revoked, other.Validate().Status);
        var release = new TaskCompletionSource<bool>(TaskCreationOptions.RunContinuationsAsynchronously);
        using var delayed = new SimulatedProvider { HoldResponse = release.Task };
        using var delayedHttp = new System.Net.Http.HttpClient(delayed);
        var outstanding = new LicenseValidator(online, () => DateTimeOffset.UtcNow, delayedHttp).ValidateAsync();
        try
        {
            Assert.Equal(1, delayed.Calls);
            Assert.Equal(LicenseKeyStatus.Revoked, (await other.ValidateAsync()).Status);
            Assert.Equal(LicenseKeyStatus.Revoked, offline.Validate().Status);
            Assert.Equal(LicenseKeyStatus.Revoked, (await active.ValidateAsync()).Status);
        }
        finally { release.SetResult(true); }
        Assert.Equal(LicenseKeyStatus.Revoked, (await outstanding).Status);
        Assert.Equal(LicenseKeyStatus.Revoked, offline.Validate().Status);

        fast.Response = """{"valid":true}""";
        Assert.Equal(LicenseKeyStatus.Active, (await other.ValidateAsync()).Status);
        Assert.Equal(LicenseKeyStatus.Active, offline.Validate().Status);
    }

    [Fact(Timeout = 60000)]
    public async Task SignedRevocation_OverridesEarlierOnlineSuccess()
    {
        using var dir = new TempCacheDir();
        using var cache = OnlineLicenseServices.OverrideCacheDirForTesting(dir.Path);
        using var attestation = OnlineValidationAttestation.OverridePathForTesting(Path.Combine(dir.Path, "validation.att"));
        using var http = new System.Net.Http.HttpClient(new SimulatedProvider());
        var now = DateTimeOffset.UtcNow;
        var key = new AiDotNetLicenseKey(LicenseTestSupport.SignedKeyV2(jti: "online-token"))
        {
            ServerUrl = "https://provider.invalid/check"
        };
        var validator = new LicenseValidator(key, () => now, http);
        LicenseRevocationProvider.OverrideForTesting(null, now);
        try
        {
            Assert.Equal(LicenseKeyStatus.Active, validator.Validate().Status);
            Assert.True(LicenseRevocationProvider.TryInstallFetched(
                LicenseTestSupport.SignedCrlV2(revokedJti: new[] { "online-token" }), now));
            Assert.Equal(LicenseKeyStatus.Revoked, (await validator.ValidateAsync()).Status);
            // A newer provider response may not reinstate an independently revoked signed token.
            var fresh = new LicenseValidator(key, () => now, http);
            Assert.Equal(LicenseKeyStatus.Revoked, fresh.Validate().Status);
            var expired = new AiDotNetLicenseKey(LicenseTestSupport.SignedKeyV2(exp: now.AddHours(-2)))
                { ServerUrl = key.ServerUrl };
            Assert.Equal(LicenseKeyStatus.Expired, (await new LicenseValidator(expired, () => now, http).ValidateAsync()).Status);
        }
        finally
        {
            LicenseRevocationProvider.OverrideForTesting(null, now);
        }
    }
#endif

    [Theory(Timeout = 60000)]
    [InlineData(false)]
    [InlineData(true)]
    public async Task SignedRevocation_ReachesAnAlreadyActiveValidator(bool diskFallback)
    {
        await Task.Yield();
        using var dir = new TempCacheDir();
        using var cache = OnlineLicenseServices.OverrideCacheDirForTesting(dir.Path);
        var now = DateTimeOffset.UtcNow;
        string token = LicenseTestSupport.SignedKeyV2(jti: "previously-active", mach: LicenseValidator.GetMachineIdHash());
        OnlineLicenseServices.CacheOfflineTokenForTesting(ServerKey, token);
        var key = diskFallback
            ? new AiDotNetLicenseKey(ServerKey) { ServerUrl = "http://127.0.0.1:1/check" }
            : new AiDotNetLicenseKey(token) { ServerUrl = string.Empty };
        var validator = new LicenseValidator(key);
        LicenseRevocationProvider.OverrideForTesting(null, now);
        try
        {
            Assert.Equal(LicenseKeyStatus.Active, validator.Validate().Status);
            Assert.True(LicenseRevocationProvider.TryInstallFetched(
                LicenseTestSupport.SignedCrlV2(revokedJti: new[] { "previously-active" }), now));
            Assert.Equal(LicenseKeyStatus.Revoked, validator.Validate().Status);
        }
        finally
        {
            LicenseRevocationProvider.OverrideForTesting(null, now);
        }
    }

    [Fact(Timeout = 60000)]
    public async Task SignedOfflineToken_ExpiresOnAnAlreadyActiveValidator()
    {
        await Task.Yield();
        var clock = DateTimeOffset.UtcNow;
        string token = LicenseTestSupport.SignedKeyV2(exp: clock.AddHours(1));
        var validator = new LicenseValidator(new AiDotNetLicenseKey(token) { ServerUrl = string.Empty }, () => clock);
        Assert.Equal(LicenseKeyStatus.Active, validator.Validate().Status);
        clock = clock.AddHours(2);
        Assert.Equal(LicenseKeyStatus.Expired, validator.Validate().Status);
    }

    // ───────────── sibling URL derivation ─────────────

    [Fact(Timeout = 60000)]
    public async Task DeriveFunctionUrl_SwapsTrailingSegment()
    {
        await Task.Yield();
        const string validate = "https://yfkqwpgjahoamlgckjib.supabase.co/functions/v1/validate-license";
        Assert.Equal("https://yfkqwpgjahoamlgckjib.supabase.co/functions/v1/get-revocations",
            OnlineLicenseServices.DeriveFunctionUrl(validate, "get-revocations"));
        Assert.Equal("https://yfkqwpgjahoamlgckjib.supabase.co/functions/v1/issue-license",
            OnlineLicenseServices.DeriveFunctionUrl(validate, "issue-license"));
    }

    [Fact(Timeout = 60000)]
    public async Task DeriveFunctionUrl_ReturnsNullForNonMatchingUrl()
    {
        await Task.Yield();
        Assert.Null(OnlineLicenseServices.DeriveFunctionUrl("https://example.test/custom-endpoint", "get-revocations"));
        Assert.Null(OnlineLicenseServices.DeriveFunctionUrl("", "get-revocations"));
    }

    // ───────────── cached offline token fallback ─────────────

    [Fact(Timeout = 60000)]
    public async Task CachedOfflineToken_ValidAndMachineBound_ReturnsActiveWithCaps()
    {
        await Task.Yield();
        using var dir = new TempCacheDir();
        using var _ = OnlineLicenseServices.OverrideCacheDirForTesting(dir.Path);

        string token = LicenseTestSupport.SignedKeyV2(
            mach: LicenseValidator.GetMachineIdHash(),
            caps: new[] { "model:save", "tensors:save" });
        OnlineLicenseServices.CacheOfflineTokenForTesting(ServerKey, token);

        var result = OnlineLicenseServices.TryValidateCachedOfflineToken(ServerKey);

        Assert.NotNull(result);
        Assert.Equal(LicenseKeyStatus.Active, result.Status);
        Assert.True(result.HasCapability("model:save"));
        Assert.True(result.HasCapability("tensors:save"));
    }

    [Fact(Timeout = 60000)]
    public async Task CachedOfflineToken_BoundToDifferentMachine_ReturnsNull()
    {
        await Task.Yield();
        using var dir = new TempCacheDir();
        using var _ = OnlineLicenseServices.OverrideCacheDirForTesting(dir.Path);

        string token = LicenseTestSupport.SignedKeyV2(mach: "some-other-machine-hash");
        OnlineLicenseServices.CacheOfflineTokenForTesting(ServerKey, token);

        Assert.Null(OnlineLicenseServices.TryValidateCachedOfflineToken(ServerKey));
    }

    [Fact(Timeout = 60000)]
    public async Task CachedOfflineToken_Expired_ReturnsNull()
    {
        await Task.Yield();
        using var dir = new TempCacheDir();
        using var _ = OnlineLicenseServices.OverrideCacheDirForTesting(dir.Path);

        string token = LicenseTestSupport.SignedKeyV2(
            mach: LicenseValidator.GetMachineIdHash(),
            exp: DateTimeOffset.UtcNow.AddDays(-1));
        OnlineLicenseServices.CacheOfflineTokenForTesting(ServerKey, token);

        Assert.Null(OnlineLicenseServices.TryValidateCachedOfflineToken(ServerKey));
    }

    [Fact(Timeout = 60000)]
    public async Task CachedOfflineToken_None_ReturnsNull()
    {
        await Task.Yield();
        using var dir = new TempCacheDir();
        using var _ = OnlineLicenseServices.OverrideCacheDirForTesting(dir.Path);

        Assert.Null(OnlineLicenseServices.TryValidateCachedOfflineToken(ServerKey));
    }

    // ───────────── end-to-end: server unreachable → offline token grants Active ─────────────

    [Fact(Timeout = 60000)]
    public async Task Validate_ServerUnreachable_FallsBackToCachedOfflineToken()
    {
        await Task.Yield();
        using var dir = new TempCacheDir();
        using var _ = OnlineLicenseServices.OverrideCacheDirForTesting(dir.Path);

        // Cache a machine-bound offline token for this server key.
        string token = LicenseTestSupport.SignedKeyV2(
            mach: LicenseValidator.GetMachineIdHash(),
            caps: new[] { "model:save" });
        OnlineLicenseServices.CacheOfflineTokenForTesting(ServerKey, token);

        // Point at a port that refuses instantly so the online attempt fails fast (no 15s wait), driving the
        // catch → offline-token fallback path.
        var key = new AiDotNetLicenseKey(ServerKey) { ServerUrl = "http://127.0.0.1:1/validate-license" };
        var result = new LicenseValidator(key).Validate();

        Assert.Equal(LicenseKeyStatus.Active, result.Status);
        Assert.True(result.HasCapability("model:save"));
    }

    // ───────────── CRL disk cache round-trip ─────────────

    [Fact(Timeout = 60000)]
    public async Task ReadCachedCrl_RoundTripsWhatWasCached()
    {
        await Task.Yield();
        using var dir = new TempCacheDir();
        using var _ = OnlineLicenseServices.OverrideCacheDirForTesting(dir.Path);

        Assert.Null(OnlineLicenseServices.ReadCachedCrl());

        string crl = LicenseTestSupport.SignedCrlV2(revokedJti: new[] { "abc" });
        OnlineLicenseServices.CacheCrlForTesting(crl);

        Assert.Equal(crl, OnlineLicenseServices.ReadCachedCrl());
    }

    private sealed class TempCacheDir : IDisposable
    {
        public string Path { get; }

        public TempCacheDir()
        {
            Path = System.IO.Path.Combine(System.IO.Path.GetTempPath(), "aidn-cache-" + Guid.NewGuid().ToString("N"));
            Directory.CreateDirectory(Path);
        }

        public void Dispose()
        {
            try { Directory.Delete(Path, recursive: true); }
            catch (IOException) { }
            catch (UnauthorizedAccessException) { }
        }
    }
}
