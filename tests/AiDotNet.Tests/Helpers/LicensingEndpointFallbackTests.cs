using System;
using System.Collections.Generic;
using System.IO;
using System.Net;
using System.Net.Http;
using System.Net.Sockets;
using System.Text;
using System.Threading;
using System.Threading.Tasks;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Models;
using Xunit;

namespace AiDotNet.Tests.Helpers;

/// <summary>
/// Tests the primary-to-legacy host fallback of license validation through a fake HTTP handler: a definitive
/// primary answer (2xx/4xx) is final, while a transport failure or 5xx retries once on the legacy host. Runs in
/// the non-parallel License collection because some tests set the process-wide endpoint override variable.
/// </summary>
[Collection("License")]
public class LicensingEndpointFallbackTests : IDisposable
{
    private const string ServerKey = "AIDN-PROD-COMMUNITY-0123456789abcdef0123456789abcdef";
    private const string ValidJson = "{\"valid\":true,\"tier\":\"community\",\"capabilities\":[\"model:save\"]}";

    private static readonly string PrimaryValidateUrl =
        LicensingEndpoints.PrimaryBaseUrl + "/functions/v1/validate-license";

    private static readonly string LegacyValidateUrl =
        LicensingEndpoints.LegacyBaseUrl + "/functions/v1/validate-license";

    private readonly string _tempDir;
    private readonly IDisposable _cacheScope;
    private readonly IDisposable _attestationScope;
    private readonly string? _previousEndpointEnv;

    public LicensingEndpointFallbackTests()
    {
        _tempDir = Path.Combine(Path.GetTempPath(), "aidn-endpoint-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(_tempDir);
        _cacheScope = OnlineLicenseServices.OverrideCacheDirForTesting(_tempDir);
        _attestationScope = OnlineValidationAttestation.OverridePathForTesting(Path.Combine(_tempDir, "validation.att"));
        _previousEndpointEnv = Environment.GetEnvironmentVariable(LicensingEndpoints.EndpointEnvVar);
        Environment.SetEnvironmentVariable(LicensingEndpoints.EndpointEnvVar, null);
    }

    public void Dispose()
    {
        Environment.SetEnvironmentVariable(LicensingEndpoints.EndpointEnvVar, _previousEndpointEnv);
        _attestationScope.Dispose();
        _cacheScope.Dispose();
        try { Directory.Delete(_tempDir, recursive: true); }
        catch (IOException) { }
        catch (UnauthorizedAccessException) { }
    }

    [Fact(Timeout = 60000)]
    public async Task PrimarySuccess_UsesPrimaryOnly()
    {
        await Task.Yield();
        var handler = new FakeLicenseHandler(url => Json(HttpStatusCode.OK, ValidJson));

        var result = Validate(handler, new AiDotNetLicenseKey(ServerKey));

        Assert.Equal(LicenseKeyStatus.Active, result.Status);
        Assert.Equal(new[] { PrimaryValidateUrl }, handler.ValidateCalls);
    }

    [Theory(Timeout = 60000)]
    [InlineData(HttpStatusCode.Forbidden, "invalid_key", LicenseKeyStatus.Invalid)]
    [InlineData(HttpStatusCode.Forbidden, "license_revoked", LicenseKeyStatus.Revoked)]
    [InlineData(HttpStatusCode.NotFound, "license_expired", LicenseKeyStatus.Expired)]
    public async Task Primary4xx_IsFinal_NoLegacyCall(HttpStatusCode status, string error, LicenseKeyStatus expected)
    {
        await Task.Yield();
        // The legacy host would say Active: it must never be asked once the primary gave a definitive no.
        var handler = new FakeLicenseHandler(url => url == PrimaryValidateUrl
            ? Json(status, "{\"valid\":false,\"error\":\"" + error + "\"}")
            : Json(HttpStatusCode.OK, ValidJson));

        var result = Validate(handler, new AiDotNetLicenseKey(ServerKey));

        Assert.Equal(expected, result.Status);
        Assert.Equal(new[] { PrimaryValidateUrl }, handler.ValidateCalls);
    }

    [Fact(Timeout = 60000)]
    public async Task PrimaryConnectionFailure_RetriesLegacy()
    {
        await Task.Yield();
        var handler = new FakeLicenseHandler(url => url == PrimaryValidateUrl
            ? throw new HttpRequestException("No such host is known. (api.aidotnet.dev:443)")
            : Json(HttpStatusCode.OK, ValidJson));

        var result = Validate(handler, new AiDotNetLicenseKey(ServerKey));

        Assert.Equal(LicenseKeyStatus.Active, result.Status);
        Assert.Equal(new[] { PrimaryValidateUrl, LegacyValidateUrl }, handler.ValidateCalls);
    }

    [Fact(Timeout = 60000)]
    public async Task PrimaryTimeout_RetriesLegacy()
    {
        await Task.Yield();
        var handler = new FakeLicenseHandler(url => url == PrimaryValidateUrl
            ? throw new TaskCanceledException("The request was canceled due to the configured HttpClient.Timeout.")
            : Json(HttpStatusCode.OK, ValidJson));

        var result = Validate(handler, new AiDotNetLicenseKey(ServerKey));

        Assert.Equal(LicenseKeyStatus.Active, result.Status);
        Assert.Equal(new[] { PrimaryValidateUrl, LegacyValidateUrl }, handler.ValidateCalls);
    }

    [Theory(Timeout = 60000)]
    [InlineData(HttpStatusCode.InternalServerError)]
    [InlineData(HttpStatusCode.BadGateway)]
    [InlineData(HttpStatusCode.ServiceUnavailable)]
    public async Task Primary5xx_RetriesLegacy_AndUsesItsAnswer(HttpStatusCode primaryStatus)
    {
        await Task.Yield();
        var handler = new FakeLicenseHandler(url => url == PrimaryValidateUrl
            ? Json(primaryStatus, "<html>upstream error</html>")
            : Json(HttpStatusCode.Forbidden, "{\"valid\":false,\"error\":\"license_revoked\"}"));

        var result = Validate(handler, new AiDotNetLicenseKey(ServerKey));

        Assert.Equal(LicenseKeyStatus.Revoked, result.Status);
        Assert.Equal(new[] { PrimaryValidateUrl, LegacyValidateUrl }, handler.ValidateCalls);
    }

    [Fact(Timeout = 60000)]
    public async Task BothHostsUnreachable_KeepsExistingPendingBehaviour()
    {
        await Task.Yield();
        var handler = new FakeLicenseHandler(url => throw new HttpRequestException("Connection refused"));

        var result = Validate(handler, new AiDotNetLicenseKey(ServerKey));

        Assert.Equal(LicenseKeyStatus.ValidationPending, result.Status);
        Assert.Equal(new[] { PrimaryValidateUrl, LegacyValidateUrl }, handler.ValidateCalls);
    }

    [Fact(Timeout = 60000)]
    public async Task ExplicitServerUrl_IsUsedAlone_WithoutFallback()
    {
        await Task.Yield();
        const string custom = "https://licensing.example.test/functions/v1/validate-license";
        var handler = new FakeLicenseHandler(url => throw new HttpRequestException("Connection refused"));

        var result = Validate(handler, new AiDotNetLicenseKey(ServerKey) { ServerUrl = custom });

        Assert.Equal(LicenseKeyStatus.ValidationPending, result.Status);
        Assert.Equal(new[] { custom }, handler.ValidateCalls);
    }

    [Fact(Timeout = 60000)]
    public async Task EnvOverride_IsHonoured_WithoutFallback()
    {
        await Task.Yield();
        Environment.SetEnvironmentVariable(LicensingEndpoints.EndpointEnvVar, "https://licensing.example.test/");
        const string expected = "https://licensing.example.test/functions/v1/validate-license";

        var ok = new FakeLicenseHandler(url => Json(HttpStatusCode.OK, ValidJson));
        Assert.Equal(LicenseKeyStatus.Active, Validate(ok, new AiDotNetLicenseKey(ServerKey)).Status);
        Assert.Equal(new[] { expected }, ok.ValidateCalls);

        // An operator-chosen host is never silently swapped for the legacy one.
        var down = new FakeLicenseHandler(url => throw new HttpRequestException("Connection refused"));
        Assert.Equal(LicenseKeyStatus.ValidationPending, Validate(down, new AiDotNetLicenseKey(ServerKey)).Status);
        Assert.Equal(new[] { expected }, down.ValidateCalls);
    }

    [Theory(Timeout = 60000)]
    [InlineData("https://licensing.example.test", "https://licensing.example.test")]
    [InlineData("  https://licensing.example.test/  ", "https://licensing.example.test")]
    [InlineData("https://licensing.example.test/functions/v1/validate-license", "https://licensing.example.test")]
    [InlineData("https://licensing.example.test/rest/v1/telemetry_events", "https://licensing.example.test")]
    [InlineData("http://localhost:54321", "http://localhost:54321")]
    public async Task ResolveHosts_EnvOverride_ReplacesBothHosts(string raw, string expectedBase)
    {
        await Task.Yield();
        var hosts = LicensingEndpoints.ResolveHosts(name => name == LicensingEndpoints.EndpointEnvVar ? raw : null);

        var host = Assert.Single(hosts);
        Assert.Equal(expectedBase, host.BaseUrl);
        Assert.Equal(LicensingHostKind.Override, host.Kind);
    }

    [Theory(Timeout = 60000)]
    [InlineData(null)]
    [InlineData("")]
    [InlineData("   ")]
    [InlineData("not a url")]
    [InlineData("ftp://licensing.example.test")]
    // The endpoint path is appended to the base; after a fragment or query it would never reach the server's path.
    [InlineData("https://licensing.example.test/#region")]
    [InlineData("https://licensing.example.test/?region=eu")]
    public async Task ResolveHosts_NoUsableOverride_PrimaryThenLegacy(string? raw)
    {
        await Task.Yield();
        var hosts = LicensingEndpoints.ResolveHosts(name => raw);

        Assert.Equal(2, hosts.Count);
        Assert.Equal(LicensingEndpoints.PrimaryBaseUrl, hosts[0].BaseUrl);
        Assert.Equal(LicensingHostKind.Primary, hosts[0].Kind);
        Assert.Equal(LicensingEndpoints.LegacyBaseUrl, hosts[1].BaseUrl);
        Assert.Equal(LicensingHostKind.Legacy, hosts[1].Kind);
    }

    [Fact(Timeout = 60000)]
    public async Task SendWithFallback_CallerCancellation_IsNotRetried()
    {
        using var cts = new CancellationTokenSource();
        cts.Cancel();
        var calls = new List<string>();

        await Assert.ThrowsAnyAsync<OperationCanceledException>(() => LicensingHttp.SendWithFallbackAsync(
            new[] { "https://a.test", "https://b.test" },
            (url, ct) =>
            {
                calls.Add(url);
                ct.ThrowIfCancellationRequested();
                return Task.FromResult(new LicensingHttpResponse(200, string.Empty));
            },
            cts.Token));

        Assert.Equal(new[] { "https://a.test" }, calls);
    }

#if !NETFRAMEWORK
    [Fact(Timeout = 60000)]
    public async Task ValidateAsync_Primary5xx_RetriesLegacy()
    {
        var handler = new FakeLicenseHandler(url => url == PrimaryValidateUrl
            ? Json(HttpStatusCode.ServiceUnavailable, string.Empty)
            : Json(HttpStatusCode.OK, ValidJson));

        LicenseValidationResult result;
        using (LicensingHttp.OverrideClientForTesting(new HttpClient(handler)))
        {
            result = await new LicenseValidator(new AiDotNetLicenseKey(ServerKey)).ValidateAsync();
        }

        Assert.Equal(LicenseKeyStatus.Active, result.Status);
        Assert.Equal(new[] { PrimaryValidateUrl, LegacyValidateUrl }, handler.ValidateCalls);
    }
#endif

    [Fact(Timeout = 60000)]
    public async Task PrimaryDefinitiveStatus_WithUnreadableBody_IsFinal_NoLegacyCall()
    {
        // The primary's headers say 403 but its body cannot be read. The status is still the primary's final answer,
        // so the request must not move on to the legacy host (which could answer differently).
        await Task.Yield();
        var handler = new FakeLicenseHandler(url => url == PrimaryValidateUrl
            ? Unreadable(HttpStatusCode.Forbidden)
            : Json(HttpStatusCode.OK, ValidJson));

        var result = Validate(handler, new AiDotNetLicenseKey(ServerKey));

        Assert.NotEqual(LicenseKeyStatus.Active, result.Status);
        Assert.Equal(new[] { PrimaryValidateUrl }, handler.ValidateCalls);
    }

    [Fact(Timeout = 60000)]
    public async Task SendAsync_UnreadableBody_KeepsNon5xxStatus_And5xxStillFails()
    {
        await Task.Yield();
        using var forbidden = new HttpClient(new FakeLicenseHandler(_ => Unreadable(HttpStatusCode.Forbidden)));
        var response = await LicensingHttp.SendAsync(
            forbidden, HttpMethod.Post, PrimaryValidateUrl, "{}", null, CancellationToken.None);
        Assert.Equal(403, response.StatusCode);
        Assert.Equal(string.Empty, response.Body);

        // A 5xx is retryable anyway, so its body-read failure propagates as a transport failure.
        using var unavailable = new HttpClient(new FakeLicenseHandler(_ => Unreadable(HttpStatusCode.ServiceUnavailable)));
        // HttpClient wraps the stream's IOException in an HttpRequestException on newer runtimes.
        var ex = await Assert.ThrowsAnyAsync<Exception>(() => LicensingHttp.SendAsync(
            unavailable, HttpMethod.Post, PrimaryValidateUrl, "{}", null, CancellationToken.None));
        Assert.True(LicensingHttp.IsTransportFailure(ex, CancellationToken.None));
    }

    private static HttpResponseMessage Unreadable(HttpStatusCode status) =>
        new(status) { Content = new StreamContent(new FailingReadStream()) };

    /// <summary>A response body whose read fails mid-transfer, as when the connection drops after the headers.</summary>
    private sealed class FailingReadStream : Stream
    {
        public override bool CanRead => true;
        public override bool CanSeek => false;
        public override bool CanWrite => false;
        public override long Length => throw new NotSupportedException();
        public override long Position
        {
            get => throw new NotSupportedException();
            set => throw new NotSupportedException();
        }

        public override int Read(byte[] buffer, int offset, int count) =>
            throw new IOException("The connection was closed while reading the body.");

        public override Task<int> ReadAsync(byte[] buffer, int offset, int count, CancellationToken cancellationToken) =>
            Task.FromException<int>(new IOException("The connection was closed while reading the body."));

        public override void Flush() { }
        public override long Seek(long offset, SeekOrigin origin) => throw new NotSupportedException();
        public override void SetLength(long value) => throw new NotSupportedException();
        public override void Write(byte[] buffer, int offset, int count) => throw new NotSupportedException();
    }

    private static LicenseValidationResult Validate(FakeLicenseHandler handler, AiDotNetLicenseKey key)
    {
        using (LicensingHttp.OverrideClientForTesting(new HttpClient(handler)))
        {
            return new LicenseValidator(key).Validate();
        }
    }

    private static HttpResponseMessage Json(HttpStatusCode status, string body) =>
        new(status) { Content = new StringContent(body, Encoding.UTF8, "application/json") };

    /// <summary>
    /// Answers validate-license requests through <c>respond</c> and records their URLs. Background refresh
    /// calls (get-revocations, issue-license) get a 404 and are not recorded, so they cannot touch the cache.
    /// </summary>
    private sealed class FakeLicenseHandler : HttpMessageHandler
    {
        private readonly Func<string, HttpResponseMessage> _respond;
        private readonly List<string> _validateCalls = new();

        public FakeLicenseHandler(Func<string, HttpResponseMessage> respond) => _respond = respond;

        public string[] ValidateCalls
        {
            get
            {
                lock (_validateCalls)
                {
                    return _validateCalls.ToArray();
                }
            }
        }

        protected override Task<HttpResponseMessage> SendAsync(
            HttpRequestMessage request, CancellationToken cancellationToken)
        {
            string url = request.RequestUri?.ToString() ?? string.Empty;
            if (!url.EndsWith("/validate-license", StringComparison.Ordinal))
            {
                return Task.FromResult(new HttpResponseMessage(HttpStatusCode.NotFound));
            }

            lock (_validateCalls)
            {
                _validateCalls.Add(url);
            }

            return Task.FromResult(_respond(url));
        }
    }

    [Fact(Timeout = 60000)]
    public async Task LicensingHttpClient_DoesNotFollowRedirects_SoAPrimary3xxIsFinal()
    {
        // A loopback server: /primary answers 307 -> /moved, and /moved answers 503. Following the redirect would
        // surface the 503 and send the request on to the legacy host; the primary's own 3xx must be the answer.
        var listener = new TcpListener(IPAddress.Loopback, 0);
        listener.Start();
        int port = ((IPEndPoint)listener.LocalEndpoint).Port;
        var served = new List<string>();
        var server = Task.Run(async () =>
        {
            for (int i = 0; i < 2; i++)
            {
                TcpClient tcp;
                try { tcp = await listener.AcceptTcpClientAsync().ConfigureAwait(false); }
                catch (ObjectDisposedException) { return; }
                catch (SocketException) { return; }
                using (tcp)
                using (var stream = tcp.GetStream())
                {
                    var reader = new StreamReader(stream, Encoding.ASCII);
                    string requestLine = await reader.ReadLineAsync().ConfigureAwait(false) ?? string.Empty;
                    while (!string.IsNullOrEmpty(await reader.ReadLineAsync().ConfigureAwait(false))) { }
                    string path = requestLine.Split(' ').Length > 1 ? requestLine.Split(' ')[1] : string.Empty;
                    lock (served) served.Add(path);
                    string response = path == "/primary"
                        ? "HTTP/1.1 307 Temporary Redirect\r\nLocation: /moved\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
                        : "HTTP/1.1 503 Service Unavailable\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
                    byte[] bytes = Encoding.ASCII.GetBytes(response);
                    await stream.WriteAsync(bytes, 0, bytes.Length).ConfigureAwait(false);
                }
            }
        });

        try
        {
            using var client = LicensingHttp.CreateHttpClient(TimeSpan.FromSeconds(20));
            var response = await LicensingHttp.SendAsync(
                client, HttpMethod.Get, $"http://127.0.0.1:{port}/primary", null, null, CancellationToken.None);

            Assert.Equal(307, response.StatusCode);
            Assert.False(LicensingHttp.IsRetryableStatus(response.StatusCode));
            lock (served) Assert.Equal(new[] { "/primary" }, served);
        }
        finally
        {
            listener.Stop();
            await Task.WhenAny(server, Task.Delay(5000));
        }
    }

    [Fact(Timeout = 60000)]
    public async Task RenewalDenial_IsNotHiddenBehindACachedActive()
    {
        await Task.Yield();
        var key = new AiDotNetLicenseKey(ServerKey) { ServerUrl = "https://custom.example/functions/v1/validate-license" };
        string id = EphemeralSeatRenewal.RenewalIdFor(key);
        bool serverUp = true;
        var handler = new FakeLicenseHandler(_ =>
            serverUp ? Json(HttpStatusCode.OK, ValidJson) : throw new HttpRequestException("license server down"));

        void RenewalAnswers(LicenseKeyStatus status)
        {
            // Replaces any renewal a successful validation started on a CI runner (ephemeral seat mode).
            EphemeralSeatRenewal.Stop(id);
            EphemeralSeatRenewal.Track(id, () => status, TimeSpan.FromHours(1));
            Assert.True(EphemeralSeatRenewal.RenewNow(id));
        }

        try
        {
            using (LicensingHttp.OverrideClientForTesting(new HttpClient(handler)))
            {
                // One long-lived validator, as ModelPersistenceGuard keeps.
                var validator = new LicenseValidator(key);
                Assert.Equal(LicenseKeyStatus.Active, validator.Validate().Status);
                Assert.Single(handler.ValidateCalls);

                // A renewal that only failed to reach the server records nothing: the cached Active is reused.
                RenewalAnswers(LicenseKeyStatus.ValidationPending);
                Assert.Equal(LicenseKeyStatus.Active, validator.Validate().Status);
                Assert.Single(handler.ValidateCalls);

                // A definitive renewal denial: the next check asks the server instead of reusing the cached Active,
                // and the server accepting the key clears the denial.
                RenewalAnswers(LicenseKeyStatus.SeatLimitReached);
                Assert.True(EphemeralSeatRenewal.IsDenied(id));
                Assert.Equal(LicenseKeyStatus.Active, validator.Validate().Status);
                Assert.Equal(2, handler.ValidateCalls.Length);
                Assert.False(EphemeralSeatRenewal.IsDenied(id));

                // Denied again and the server unreachable: the denial wins over the cached Active and its grace.
                RenewalAnswers(LicenseKeyStatus.SeatLimitReached);
                serverUp = false;
                Assert.Equal(LicenseKeyStatus.SeatLimitReached, validator.Validate().Status);
                Assert.Equal(LicenseKeyStatus.SeatLimitReached, new LicenseValidator(key).Validate().Status);
            }
        }
        finally
        {
            EphemeralSeatRenewal.Stop(id);
            EphemeralSeatRenewal.ClearDenial(id);
        }
    }
}
