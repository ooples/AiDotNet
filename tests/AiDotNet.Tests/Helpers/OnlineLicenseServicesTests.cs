using System;
using System.IO;
using System.Linq;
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
        // A server-validated key: an aidn2 token is verified locally whatever the endpoint (Codex N3), so only
        // a server key's result can depend on the endpoint. The new endpoint revokes the key.
        var key = new AiDotNetLicenseKey(ServerKey) { ServerUrl = "https://first.invalid/check" };
        using var provider = new SimulatedProvider
        {
            ResponseFor = url => url.StartsWith("https://first.invalid", StringComparison.Ordinal)
                ? """{"valid":true,"capabilities":["model:load"]}"""
                : """{"valid":false,"error":"license_revoked"}"""
        };
        using var http = new System.Net.Http.HttpClient(provider);
        using var client = LicensingHttp.OverrideClientForTesting(http);
        using var scope = ModelPersistenceGuard.SetActiveLicenseKey(key);
        ModelPersistenceGuard.EnforceBeforeLoad();
        key.ServerUrl = "https://second.invalid/check";
        Assert.Throws<AiDotNet.Exceptions.LicenseRequiredException>(ModelPersistenceGuard.EnforceBeforeLoad);
    }

    private sealed class SimulatedProvider : System.Net.Http.HttpMessageHandler
    {
        internal string? Response { get; set; } = """{"valid":true}""";
        internal Func<string, string?>? ResponseFor { get; set; }
        internal int Calls { get; private set; }
        internal Task? HoldResponse { get; set; }

        protected override async Task<System.Net.Http.HttpResponseMessage> SendAsync(System.Net.Http.HttpRequestMessage request,
            System.Threading.CancellationToken cancellationToken)
        {
            Calls++;
            if (HoldResponse is not null) await HoldResponse.ConfigureAwait(false);
            string? response = ResponseFor is null ? Response : ResponseFor(request.RequestUri?.ToString() ?? string.Empty);
            if (response is null) throw new System.Net.Http.HttpRequestException("Simulated outage");
            return new System.Net.Http.HttpResponseMessage(System.Net.HttpStatusCode.OK)
            {
                Content = new System.Net.Http.StringContent(response)
            };
        }
    }

#if !NET471
    [Fact(Timeout = 60000)]
    public async Task OnlineCache_RefreshesAfterOneHour_AndRemembersRevocationAcrossOutages()
    {
        await Task.Yield();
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
        await Task.Yield();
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


    [Theory(Timeout = 60000)]
    [InlineData(false)]
    [InlineData(true)]
    public async Task ConcurrentRevocation_RejectsCachedOfflineAndOlderInflightGrants(bool alreadyRevoked)
    {
        await Task.Yield();
        using var dir = new TempCacheDir();
        using var cache = OnlineLicenseServices.OverrideCacheDirForTesting(dir.Path);
        using var attestation = OnlineValidationAttestation.OverridePathForTesting(Path.Combine(dir.Path, "validation.att"));
        // The server is authoritative for a server-validated key; an aidn2 token is never sent to it (Codex
        // N3). The "cached offline" grant is the signed token cached for that server key, which a server
        // revocation must refuse too.
        var online = new AiDotNetLicenseKey(ServerKey) { ServerUrl = "https://provider.invalid/check" };
        OnlineLicenseServices.CacheOfflineTokenForTesting(ServerKey,
            LicenseTestSupport.SignedKeyV2(mach: LicenseValidator.GetMachineIdHash()));
        Func<LicenseKeyStatus?> cachedOffline = () => OnlineLicenseServices.TryValidateCachedOfflineToken(ServerKey)?.Status;
        using var fast = new SimulatedProvider();
        using var http = new System.Net.Http.HttpClient(fast);
        var active = new LicenseValidator(online, () => DateTimeOffset.UtcNow, http);
        var other = new LicenseValidator(online, () => DateTimeOffset.UtcNow, http);
        Assert.Equal(LicenseKeyStatus.Active, active.Validate().Status);
        Assert.Equal(LicenseKeyStatus.Active, cachedOffline());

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
            Assert.Equal(LicenseKeyStatus.Revoked, cachedOffline());
            Assert.Equal(LicenseKeyStatus.Revoked, (await active.ValidateAsync()).Status);
        }
        finally { release.SetResult(true); }
        Assert.Equal(LicenseKeyStatus.Revoked, (await outstanding).Status);
        Assert.Equal(LicenseKeyStatus.Revoked, cachedOffline());

        fast.Response = """{"valid":true}""";
        Assert.Equal(LicenseKeyStatus.Active, (await other.ValidateAsync()).Status);
        // Re-activation clears the durable revocation. The revoked cached token was discarded, so there is no
        // cached grant until the next background refresh mints one; what matters is that nothing stays revoked.
        Assert.False(OnlineLicenseServices.HasRecordedRevocation(ServerKey));
        Assert.NotEqual(LicenseKeyStatus.Revoked, cachedOffline());
    }

    [Theory(Timeout = 60000)]
    [InlineData(0)]
    [InlineData(7)]
    public async Task Outage_QueuedRefreshesShareFailure_IndependentCallRetries(int graceDays)
    {
        await Task.Yield();
        using var dir = new TempCacheDir();
        using var cache = OnlineLicenseServices.OverrideCacheDirForTesting(dir.Path);
        using var attestation = OnlineValidationAttestation.OverridePathForTesting(Path.Combine(dir.Path, "validation.att"));
        using var provider = new SimulatedProvider();
        using var http = new System.Net.Http.HttpClient(provider);
        var key = new AiDotNetLicenseKey(ServerKey)
            { ServerUrl = "https://provider.invalid/check", OfflineGracePeriod = TimeSpan.FromDays(graceDays) };
        var now = DateTimeOffset.UtcNow;
        var validator = new LicenseValidator(key, () => now, http);
        Assert.Equal(LicenseKeyStatus.Active, validator.Validate().Status);
        now = now.AddHours(2);
        var release = new TaskCompletionSource<bool>(TaskCreationOptions.RunContinuationsAsynchronously);
        provider.HoldResponse = release.Task;
        provider.Response = null;
        var callers = Enumerable.Range(0, 10).Select(_ => validator.ValidateAsync()).ToArray();
        Assert.Equal(2, provider.Calls);
        release.SetResult(true);
        var results = await Task.WhenAll(callers);
        Assert.All(results, r => Assert.Equal(graceDays == 0 ? LicenseKeyStatus.Expired : LicenseKeyStatus.Active, r.Status));
        Assert.Equal(2, provider.Calls);
        now = now.AddDays(7);
        Assert.Equal(LicenseKeyStatus.Expired, validator.Validate().Status);
        Assert.Equal(3, provider.Calls);
    }

    [Theory(Timeout = 60000)]
    [InlineData(false)]
    [InlineData(true)]
    public async Task RestartDuringOutage_SignedDenialPrecedesPriorSuccess(bool revoke)
    {
        await Task.Yield();
        using var dir = new TempCacheDir();
        using var cache = OnlineLicenseServices.OverrideCacheDirForTesting(dir.Path);
        using var attestation = OnlineValidationAttestation.OverridePathForTesting(Path.Combine(dir.Path, "validation.att"));
        var now = DateTimeOffset.UtcNow;
        var key = new AiDotNetLicenseKey(LicenseTestSupport.SignedKeyV2(jti: "restart", exp: now.AddHours(1)))
            { ServerUrl = "https://provider.invalid/check" };
        using var provider = new SimulatedProvider();
        using var http = new System.Net.Http.HttpClient(provider);
        LicenseRevocationProvider.OverrideForTesting(null, now);
        try
        {
            Assert.Equal(LicenseKeyStatus.Active, new LicenseValidator(key, () => now, http).Validate().Status);
            // Codex N3: the token is verified locally; the server is never consulted, so it never records an
            // online success that could outrank the signed denial below.
            Assert.Equal(0, provider.Calls);
            Assert.False(OnlineValidationAttestation.HasValidWithin(key.Key, TimeSpan.FromDays(30)));
            if (revoke)
                Assert.True(LicenseRevocationProvider.TryInstallFetched(LicenseTestSupport.SignedCrlV2(revokedJti: new[] { "restart" }), now));
            else
                now = now.AddHours(2);
            provider.Response = null;
            var result = await new LicenseValidator(key, () => now, http).ValidateAsync();
            Assert.Equal(revoke ? LicenseKeyStatus.Revoked : LicenseKeyStatus.Expired, result.Status);
        }
        finally { LicenseRevocationProvider.OverrideForTesting(null, now); }
    }

    [Theory(Timeout = 60000)]
    [InlineData(false)]
    [InlineData(true)]
    public async Task MarkerWriteFailure_InvalidatesBothGrantsAndReportsIncompleteCleanup(bool blockReceipt)
    {
        await Task.Yield();
        using var dir = new TempCacheDir();
        using var cache = OnlineLicenseServices.OverrideCacheDirForTesting(dir.Path);
        string receipt = Path.Combine(dir.Path, "att");
        using var attestation = OnlineValidationAttestation.OverridePathForTesting(receipt);
        OnlineValidationAttestation.Record(ServerKey);
        Assert.True(OnlineValidationAttestation.HasValidWithin(ServerKey, TimeSpan.FromDays(30)));
        OnlineLicenseServices.CacheOfflineTokenForTesting(ServerKey, LicenseTestSupport.SignedKeyV2());
        string token = Directory.GetFiles(dir.Path, "*.token")[0];
        Directory.CreateDirectory(token + ".revoked"); // file creation there must fail on every platform
        if (blockReceipt)
        {
            File.Delete(receipt);
            Directory.CreateDirectory(receipt);
        }
        using var provider = new SimulatedProvider { Response = """{"valid":false,"error":"license_revoked"}""" };
        using var http = new System.Net.Http.HttpClient(provider);
        var key = new AiDotNetLicenseKey(ServerKey) { ServerUrl = "https://provider.invalid/check" };
        var result = await new LicenseValidator(key, () => DateTimeOffset.UtcNow, http).ValidateAsync();
        Assert.Equal(LicenseKeyStatus.Revoked, result.Status);
        Assert.Equal(blockReceipt, result.Message?.IndexOf("incomplete", StringComparison.Ordinal) >= 0);
        Assert.False(File.Exists(token));
        Assert.False(OnlineValidationAttestation.HasValidWithin(ServerKey, TimeSpan.FromDays(30)));
        Assert.Equal(LicenseKeyStatus.Revoked, OnlineLicenseServices.TryValidateCachedOfflineToken(ServerKey)?.Status);

        var memory = OnlineLicenseServices.ReadRevocationVersion(ServerKey);
        Assert.NotNull(memory.Memory);
        Assert.Null(memory.Durable);
        Directory.Delete(token + ".revoked");
        string durable = Guid.NewGuid().ToString("N");
        File.WriteAllText(token + ".revoked", durable);
        var both = OnlineLicenseServices.ReadRevocationVersion(ServerKey);
        Assert.Equal((memory.Memory, durable), both);
        Assert.False(OnlineLicenseServices.TryClearRevocation(ServerKey, memory));
        Assert.True(OnlineLicenseServices.TryClearRevocation(ServerKey, both));
    }

    [Fact(Timeout = 60000)]
    public async Task CacheMutex_TimesOutAndCanBeAcquiredAfterRelease()
    {
        await Task.Yield();
        string name = "AiDotNet-test-" + Guid.NewGuid().ToString("N");
        var acquired = new TaskCompletionSource<bool>(TaskCreationOptions.RunContinuationsAsynchronously);
        using var release = new System.Threading.ManualResetEventSlim();
        var owner = Task.Factory.StartNew(() =>
        {
            using var held = LicenseCacheMutex.Acquire(name);
            acquired.SetResult(true);
            release.Wait(TimeSpan.FromSeconds(30));
        }, System.Threading.CancellationToken.None, TaskCreationOptions.LongRunning, TaskScheduler.Default);
        try
        {
            await acquired.Task;
            Assert.Throws<TimeoutException>(() => { using var held = LicenseCacheMutex.Acquire(name); });
        }
        finally
        {
            release.Set();
            await owner;
        }
        using var reacquired = LicenseCacheMutex.Acquire(name);
    }

    [Fact(Timeout = 60000)]
    public async Task ReceiptInvalidation_PreservesAnotherKeysReceipt()
    {
        await Task.Yield();
        using var dir = new TempCacheDir();
        using var attestation = OnlineValidationAttestation.OverridePathForTesting(Path.Combine(dir.Path, "validation.att"));
        const string otherKey = "other-receipt";
        OnlineValidationAttestation.Record(otherKey);
        Assert.True(OnlineValidationAttestation.TryInvalidate(ServerKey));
        Assert.True(OnlineValidationAttestation.HasValidWithin(otherKey, TimeSpan.FromDays(30)));
        Assert.True(OnlineValidationAttestation.TryInvalidate(otherKey));
        Assert.False(OnlineValidationAttestation.HasValidWithin(otherKey, TimeSpan.FromDays(30)));
    }

    [Fact(Timeout = 60000)]
    public async Task Reactivation_MustRemoveStaleTokenBeforeClearingRevocation()
    {
        await Task.Yield();
        using var dir = new TempCacheDir();
        using var cache = OnlineLicenseServices.OverrideCacheDirForTesting(dir.Path);
        OnlineLicenseServices.CacheOfflineTokenForTesting(ServerKey, LicenseTestSupport.SignedKeyV2());
        string token = Directory.GetFiles(dir.Path, "*.token")[0];
        File.Delete(token);
        Directory.CreateDirectory(token); // token deletion now fails, while marker creation still succeeds
        Assert.True(OnlineLicenseServices.RecordRevocation(ServerKey));
        var version = OnlineLicenseServices.ReadRevocationVersion(ServerKey);
        Assert.False(OnlineLicenseServices.TryClearRevocation(ServerKey, version));
        Assert.True(OnlineLicenseServices.HasRecordedRevocation(ServerKey));
        Directory.Delete(token);
        OnlineLicenseServices.CacheOfflineTokenForTesting(ServerKey, LicenseTestSupport.SignedKeyV2());
        Assert.True(OnlineLicenseServices.TryClearRevocation(ServerKey, version));
        Assert.False(File.Exists(token));
        Assert.False(OnlineLicenseServices.HasRecordedRevocation(ServerKey));
    }

    [Fact(Timeout = 60000)]
    public async Task SignedRevocation_OverridesEarlierOnlineSuccess()
    {
        await Task.Yield();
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

    [Fact(Timeout = 120000)]
    public async Task Denial_WhoseReceiptCannotBeDeleted_StillWithdrawsItAcrossARestart()
    {
        // A definitive denial must withdraw the earlier online success even when the receipt file cannot be
        // deleted (here its cross-process lock is held, so the delete times out): a validator started later,
        // during an outage, must not let that receipt authorise persistence. The next successful online
        // validation restores it.
        await Task.Yield();
        // A key of its own: validation results are cached per key in this process, and other tests here use ServerKey.
        const string WithdrawnKey = "AIDN-PROD-COMMUNITY-fedcba9876543210fedcba9876543210";
        using var dir = new TempCacheDir();
        using var cache = OnlineLicenseServices.OverrideCacheDirForTesting(dir.Path);
        string receipt = Path.Combine(dir.Path, "validation.att");
        using var attestation = OnlineValidationAttestation.OverridePathForTesting(receipt);
        var key = new AiDotNetLicenseKey(WithdrawnKey) { ServerUrl = "https://provider.invalid/check" };
        using var provider = new SimulatedProvider
        {
            Response = """{"valid":true,"tier":"pro","capabilities":["model:save","model:load"]}"""
        };
        using var http = new System.Net.Http.HttpClient(provider);
        using var httpScope = LicensingHttp.OverrideClientForTesting(http);
        var pending = new LicenseValidationResult(LicenseKeyStatus.ValidationPending);

        Assert.Equal(LicenseKeyStatus.Active, new LicenseValidator(key).Validate().Status);
        Assert.True(ModelPersistenceGuard.IsLicensedFor(pending, WithdrawnKey, LicenseCapabilities.ModelSave));

        var locked = new TaskCompletionSource<bool>(TaskCreationOptions.RunContinuationsAsynchronously);
        using var release = new System.Threading.ManualResetEventSlim();
        var holder = Task.Factory.StartNew(() =>
        {
            using (OnlineValidationAttestation.HoldReceiptLockForTesting())
            {
                locked.SetResult(true);
                release.Wait(TimeSpan.FromSeconds(60));
            }
        }, System.Threading.CancellationToken.None, TaskCreationOptions.LongRunning, TaskScheduler.Default);
        try
        {
            await locked.Task;
            provider.Response = """{"valid":false,"error":"license_expired"}""";
            Assert.Equal(LicenseKeyStatus.Expired, new LicenseValidator(key).Validate().Status);
        }
        finally
        {
            release.Set();
            await holder;
        }

        // The receipt could not be deleted, yet it no longer grants anything.
        Assert.True(File.Exists(receipt));
        provider.Response = null;
        var restarted = new LicenseValidator(key).Validate();
        Assert.Equal(LicenseKeyStatus.ValidationPending, restarted.Status);
        Assert.False(ModelPersistenceGuard.IsLicensedFor(restarted, WithdrawnKey, LicenseCapabilities.ModelSave));
        Assert.False(ModelPersistenceGuard.IsLicensedFor(restarted, WithdrawnKey, LicenseCapabilities.None));

        // A fresh successful validation clears the withdrawal.
        provider.Response = """{"valid":true,"tier":"pro","capabilities":["model:save","model:load"]}""";
        Assert.Equal(LicenseKeyStatus.Active, new LicenseValidator(key).Validate().Status);
        Assert.True(ModelPersistenceGuard.IsLicensedFor(pending, WithdrawnKey, LicenseCapabilities.ModelSave));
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
