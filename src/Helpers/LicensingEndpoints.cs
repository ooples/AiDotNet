using System.Net.Http;

namespace AiDotNet.Helpers;

/// <summary>
/// The single place that decides which hosts the SDK's licensing and telemetry calls go to.
/// </summary>
/// <remarks>
/// <para><b>For Beginners:</b> The license server, the revocation list, the offline-token issuer and the
/// telemetry sink all live on one Supabase-shaped API host. Every caller asks this class for the host list
/// instead of hard-coding a URL, so moving the API to a new domain is a one-line change here.</para>
///
/// <para><b>Host order:</b> the SDK calls <see cref="PrimaryBaseUrl"/> first. When that host fails at the
/// transport level (DNS, connection, timeout) or answers with a 5xx, the call is retried once against
/// <see cref="LegacyBaseUrl"/>. A definitive answer from the primary (any 2xx, 3xx or 4xx — e.g. an invalid
/// or revoked key) is final and never retried elsewhere, so a revoked key cannot be re-validated on the
/// other host. See <see cref="LicensingHttp"/> for the retry loop.</para>
///
/// <para><b>Override:</b> set the <c>AIDOTNET_LICENSE_ENDPOINT</c> environment variable to a base URL
/// (e.g. <c>https://licensing.example.com</c>) to send every call there. An override is an explicit operator
/// choice, so it is used on its own, without the legacy fallback. An explicit
/// <see cref="Models.AiDotNetLicenseKey.ServerUrl"/> still wins for license validation.</para>
/// </remarks>
internal static class LicensingEndpoints
{
    /// <summary>
    /// Base URL of the self-hosted AiDotNet API (Supabase-compatible paths). Change it here only.
    /// </summary>
    /// <remarks>NOTE: api.aidotnet.dev is planned but not live yet. Until it resolves, every call falls back
    /// to <see cref="LegacyBaseUrl"/> after the primary's DNS/connection failure.</remarks>
    internal const string PrimaryBaseUrl = "https://api.aidotnet.dev";

    /// <summary>
    /// Base URL of the original hosted Supabase project. Kept alive for older SDK installs and used as the
    /// fallback host by this SDK.
    /// </summary>
    internal const string LegacyBaseUrl = "https://yfkqwpgjahoamlgckjib.supabase.co";

    /// <summary>
    /// The public anon key of the self-hosted Supabase stack at <see cref="PrimaryBaseUrl"/>.
    /// </summary>
    /// <remarks>This is the stack's <c>anon</c>-role JWT (payload <c>{"role":"anon"}</c>), which is public by
    /// design: row-level security only lets it INSERT into <c>telemetry_events</c>. It is NOT the service-role
    /// key. Only calls that send an <c>apikey</c> header (telemetry inserts into <c>/rest/v1</c>) use it; license
    /// validation sends no anon key. If this is ever emptied, telemetry skips the primary host and goes straight
    /// to the legacy host.</remarks>
    internal const string PrimaryAnonKey =
        "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJyb2xlIjoiYW5vbiIsImlzcyI6InN1cGFiYXNlIiwiaWF0IjoxNzk2MDcyOTYxLCJleHAiOjE5NTM3NTI5NjF9.cPDFtNj143oIMaslZoOmhRlgvmejuCDDN83tq6oiu48";

    /// <summary>
    /// The public anon key the SDK sends to <see cref="LegacyBaseUrl"/>. Empty, as before this change: the
    /// SDK does not ship a key, so telemetry only posts when a caller sets one.
    /// </summary>
    internal const string LegacyAnonKey = "";

    /// <summary>Environment variable that overrides the API base URL.</summary>
    internal const string EndpointEnvVar = "AIDOTNET_LICENSE_ENDPOINT";

    private const string FunctionsSegment = "/functions/v1/";
    private const string RestSegment = "/rest/v1/";

    /// <summary>Resolves the hosts to try, in order, using the process environment.</summary>
    internal static IReadOnlyList<LicensingHost> ResolveHosts() => ResolveHosts(ReadEnvironment);

    /// <summary>Resolves the hosts to try, in order, reading the override through <paramref name="getEnv"/>.</summary>
    internal static IReadOnlyList<LicensingHost> ResolveHosts(Func<string, string?> getEnv)
    {
        if (getEnv is null) throw new ArgumentNullException(nameof(getEnv));

        string? raw = getEnv(EndpointEnvVar);
        if (raw is not null && raw.Trim().Length > 0)
        {
            string? overrideBase = NormalizeBaseUrl(raw);
            if (overrideBase is not null)
            {
                return new[] { new LicensingHost(overrideBase, LicensingHostKind.Override) };
            }

            System.Diagnostics.Trace.TraceWarning(
                "LicensingEndpoints: ignoring " + EndpointEnvVar + " because it is not an absolute http(s) URL.");
        }

        return new[]
        {
            new LicensingHost(PrimaryBaseUrl, LicensingHostKind.Primary),
            new LicensingHost(LegacyBaseUrl, LicensingHostKind.Legacy)
        };
    }

    /// <summary>Builds <c>{base}/functions/v1/{name}</c>.</summary>
    internal static string FunctionUrl(string baseUrl, string functionName) =>
        baseUrl.TrimEnd('/') + FunctionsSegment + functionName;

    /// <summary>Builds <c>{base}/rest/v1/telemetry_events</c>.</summary>
    internal static string TelemetryUrl(string baseUrl) =>
        baseUrl.TrimEnd('/') + RestSegment + "telemetry_events";

    /// <summary>The validate-license URL of every host to try, in order.</summary>
    internal static IReadOnlyList<string> ValidateLicenseUrls() =>
        ResolveHosts().Select(h => FunctionUrl(h.BaseUrl, "validate-license")).ToArray();

    /// <summary>
    /// Normalises an override value to a base URL: trims it, drops a trailing slash, and drops any
    /// <c>/functions/v1/…</c> or <c>/rest/v1/…</c> suffix, so both <c>https://host</c> and
    /// <c>https://host/functions/v1/validate-license</c> work. Returns null when it is not an absolute http(s) URL, or
    /// when it carries a query or fragment: the endpoint path is appended to the base, and appended after a <c>?</c> or
    /// <c>#</c> it would never reach the server's path.
    /// </summary>
    internal static string? NormalizeBaseUrl(string raw)
    {
        string value = raw.Trim();
        foreach (string segment in new[] { FunctionsSegment, RestSegment })
        {
            int i = value.IndexOf(segment, StringComparison.OrdinalIgnoreCase);
            if (i >= 0)
            {
                value = value.Substring(0, i);
            }
        }

        value = value.TrimEnd('/');
        if (!Uri.TryCreate(value, UriKind.Absolute, out Uri? uri) || uri is null)
        {
            return null;
        }

        bool isHttp = string.Equals(uri.Scheme, "https", StringComparison.OrdinalIgnoreCase)
            || string.Equals(uri.Scheme, "http", StringComparison.OrdinalIgnoreCase);
        return isHttp && uri.Query.Length == 0 && uri.Fragment.Length == 0 ? value : null;
    }

    private static string? ReadEnvironment(string name)
    {
        try
        {
            return Environment.GetEnvironmentVariable(name);
        }
        catch (Exception ex)
        {
            System.Diagnostics.Trace.TraceWarning(
                "LicensingEndpoints: unable to read " + name + ": " + ex.Message);
            return null;
        }
    }
}

/// <summary>Which configured host a <see cref="LicensingHost"/> is.</summary>
internal enum LicensingHostKind
{
    /// <summary>The SDK's own domain (<see cref="LicensingEndpoints.PrimaryBaseUrl"/>).</summary>
    Primary,

    /// <summary>The original hosted Supabase project (<see cref="LicensingEndpoints.LegacyBaseUrl"/>).</summary>
    Legacy,

    /// <summary>A base URL set through <see cref="LicensingEndpoints.EndpointEnvVar"/>.</summary>
    Override
}

/// <summary>One API host the licensing client can call.</summary>
internal sealed class LicensingHost
{
    internal LicensingHost(string baseUrl, LicensingHostKind kind)
    {
        BaseUrl = baseUrl;
        Kind = kind;
    }

    /// <summary>Scheme + host (+ optional path prefix), without a trailing slash.</summary>
    internal string BaseUrl { get; }

    /// <summary>Which configured host this is.</summary>
    internal LicensingHostKind Kind { get; }
}

/// <summary>Status and body of one licensing HTTP exchange.</summary>
internal sealed class LicensingHttpResponse
{
    internal LicensingHttpResponse(int statusCode, string body)
    {
        StatusCode = statusCode;
        Body = body;
    }

    /// <summary>HTTP status code.</summary>
    internal int StatusCode { get; }

    /// <summary>Response body (empty when there was none).</summary>
    internal string Body { get; }
}

/// <summary>
/// Sends licensing requests and applies the primary-to-legacy fallback rule.
/// </summary>
/// <remarks>
/// <para><b>Fallback rule:</b> every URL but the last is tried once; the caller moves to the next URL only when
/// the attempt fails at the transport level (<see cref="HttpRequestException"/>, a <c>WebException</c> without
/// a response, an I/O or socket error, or a timeout) or the response is a 5xx. Any other response is returned
/// as-is. The last URL's outcome — response or exception — is returned to the caller unchanged, so the
/// existing offline and cached-token handling sees exactly what it saw before. A caller-requested
/// cancellation is never treated as a failure to retry.</para>
/// </remarks>
internal static class LicensingHttp
{
    private static readonly AsyncLocal<HttpClient?> ClientOverride = new();

    /// <summary>
    /// TEST-ONLY: routes licensing HTTP calls made on the current async flow (and work it starts) through
    /// <paramref name="client"/>, e.g. one wrapping a fake handler. Other tests running in parallel are unaffected.
    /// </summary>
    internal static IDisposable OverrideClientForTesting(HttpClient client)
    {
        if (client is null) throw new ArgumentNullException(nameof(client));
        HttpClient? previous = ClientOverride.Value;
        ClientOverride.Value = client;
        return new OverrideScope(previous);
    }

    /// <summary>The HttpClient installed by <see cref="OverrideClientForTesting"/> on this flow, if any.</summary>
    internal static HttpClient? OverrideClient => ClientOverride.Value;

    /// <summary>
    /// Creates an HttpClient for the licensing and telemetry hosts with automatic redirects off. The fallback rule
    /// treats a host's own 3xx as its final answer; following it would let the redirect target's 5xx send the request
    /// on to the legacy host.
    /// </summary>
    internal static HttpClient CreateHttpClient(TimeSpan timeout) =>
        new HttpClient(new HttpClientHandler { AllowAutoRedirect = false }, disposeHandler: true) { Timeout = timeout };

    /// <summary>True when the response should make the caller try the next host.</summary>
    internal static bool IsRetryableStatus(int statusCode) => statusCode >= 500 && statusCode <= 599;

    /// <summary>True when <paramref name="ex"/> means the host could not be reached or did not answer in time.</summary>
    internal static bool IsTransportFailure(Exception ex, CancellationToken cancellationToken)
    {
        if (ex is OperationCanceledException)
        {
            // HttpClient reports its own timeout as TaskCanceledException; a caller's cancellation is not a failure.
            return !cancellationToken.IsCancellationRequested;
        }

        if (ex is System.Net.WebException webEx)
        {
            // A WebException that carries a response is an HTTP answer, handled by status code instead.
            return webEx.Response is null;
        }

        return ex is HttpRequestException
            || ex is TimeoutException
            || ex is IOException
            || ex is System.Net.Sockets.SocketException;
    }

    /// <summary>Sends to each URL in order, falling back per the rule above.</summary>
    internal static LicensingHttpResponse SendWithFallback(
        IReadOnlyList<string> urls, Func<string, LicensingHttpResponse> send)
    {
        if (urls is null || urls.Count == 0) throw new ArgumentException("At least one URL is required.", nameof(urls));
        if (send is null) throw new ArgumentNullException(nameof(send));

        for (int i = 0; i < urls.Count - 1; i++)
        {
            try
            {
                var response = send(urls[i]);
                if (!IsRetryableStatus(response.StatusCode))
                {
                    return response;
                }

                TraceFallback(urls[i], "HTTP " + response.StatusCode);
            }
            catch (Exception ex) when (IsTransportFailure(ex, CancellationToken.None))
            {
                TraceFallback(urls[i], ex.GetType().Name + ": " + ex.Message);
            }
        }

        return send(urls[urls.Count - 1]);
    }

    /// <summary>Async form of <see cref="SendWithFallback"/>.</summary>
    internal static async Task<LicensingHttpResponse> SendWithFallbackAsync(
        IReadOnlyList<string> urls,
        Func<string, CancellationToken, Task<LicensingHttpResponse>> send,
        CancellationToken cancellationToken)
    {
        if (urls is null || urls.Count == 0) throw new ArgumentException("At least one URL is required.", nameof(urls));
        if (send is null) throw new ArgumentNullException(nameof(send));

        for (int i = 0; i < urls.Count - 1; i++)
        {
            try
            {
                var response = await send(urls[i], cancellationToken).ConfigureAwait(false);
                if (!IsRetryableStatus(response.StatusCode))
                {
                    return response;
                }

                TraceFallback(urls[i], "HTTP " + response.StatusCode);
            }
            catch (Exception ex) when (IsTransportFailure(ex, cancellationToken))
            {
                TraceFallback(urls[i], ex.GetType().Name + ": " + ex.Message);
            }
        }

        return await send(urls[urls.Count - 1], cancellationToken).ConfigureAwait(false);
    }

    /// <summary>Sends one request through <paramref name="client"/> and reads the body.</summary>
    internal static async Task<LicensingHttpResponse> SendAsync(
        HttpClient client,
        HttpMethod method,
        string url,
        string? jsonBody,
        IEnumerable<KeyValuePair<string, string>>? headers,
        CancellationToken cancellationToken)
    {
        using var request = new HttpRequestMessage(method, url);
        if (jsonBody is not null)
        {
            request.Content = new StringContent(jsonBody, Encoding.UTF8, "application/json");
        }

        if (headers is not null)
        {
            foreach (var header in headers)
            {
                request.Headers.Add(header.Key, header.Value);
            }
        }

        // Headers first: once the status is known, a failure while reading the body must not hide it. A 2xx/3xx/4xx
        // is the host's final answer (e.g. license_revoked); an unreadable body there must not send the request on
        // to the legacy host, which could answer differently.
        using var response = await client
            .SendAsync(request, HttpCompletionOption.ResponseHeadersRead, cancellationToken)
            .ConfigureAwait(false);
        int statusCode = (int)response.StatusCode;
        string body;
        try
        {
            body = await ReadBodyAsync(response, client.Timeout, cancellationToken).ConfigureAwait(false);
        }
        catch (Exception ex) when (!IsRetryableStatus(statusCode) && !cancellationToken.IsCancellationRequested)
        {
            System.Diagnostics.Trace.TraceWarning(
                "LicensingHttp: " + url + " answered HTTP " + statusCode + " but its body could not be read (" +
                ex.GetType().Name + ": " + ex.Message + "); keeping the status, with an empty body.");
            body = string.Empty;
        }

        return new LicensingHttpResponse(statusCode, body);
    }

    /// <summary>
    /// Reads the response body within <paramref name="timeout"/> (the client's timeout, which with
    /// <see cref="HttpCompletionOption.ResponseHeadersRead"/> no longer covers the body).
    /// </summary>
    private static async Task<string> ReadBodyAsync(
        HttpResponseMessage response, TimeSpan timeout, CancellationToken cancellationToken)
    {
        if (response.Content is null)
        {
            return string.Empty;
        }

        using var timeoutSource = CancellationTokenSource.CreateLinkedTokenSource(cancellationToken);
        if (timeout != Timeout.InfiniteTimeSpan)
        {
            timeoutSource.CancelAfter(timeout);
        }

#if AIDN_LEGACY_TFM
        Task<string> read = response.Content.ReadAsStringAsync();
        Task finished = await Task.WhenAny(read, Task.Delay(Timeout.Infinite, timeoutSource.Token)).ConfigureAwait(false);
        if (!ReferenceEquals(finished, read))
        {
            // Abort the stalled read and observe its eventual fault so it is not reported as unobserved.
            response.Dispose();
            _ = read.ContinueWith(
                t => t.Exception, CancellationToken.None, TaskContinuationOptions.OnlyOnFaulted, TaskScheduler.Default);
            cancellationToken.ThrowIfCancellationRequested();
            throw new TimeoutException("Reading the response body timed out.");
        }

        return await read.ConfigureAwait(false);
#else
        return await response.Content.ReadAsStringAsync(timeoutSource.Token).ConfigureAwait(false);
#endif
    }

    /// <summary>Synchronous form of <see cref="SendAsync"/> for the existing sync call sites.</summary>
    internal static LicensingHttpResponse Send(
        HttpClient client, HttpMethod method, string url, string? jsonBody) =>
        SendAsync(client, method, url, jsonBody, null, CancellationToken.None)
            .ConfigureAwait(false).GetAwaiter().GetResult();

#if AIDN_LEGACY_TFM
    /// <summary>
    /// Sends one request with <see cref="TimedWebClient"/> (legacy targets). An HTTP error response is returned
    /// as a <see cref="LicensingHttpResponse"/>; a transport failure propagates as a <c>WebException</c>.
    /// </summary>
    internal static LicensingHttpResponse SendWebClient(TimeSpan timeout, string method, string url, string? jsonBody)
    {
        using var client = new TimedWebClient(timeout);
        try
        {
            if (jsonBody is null)
            {
                string downloaded = client.DownloadString(url);
                return new LicensingHttpResponse(client.LastStatusCode ?? 200, downloaded);
            }

            client.Headers[System.Net.HttpRequestHeader.ContentType] = "application/json";
            string uploaded = client.UploadString(url, method, jsonBody);
            return new LicensingHttpResponse(client.LastStatusCode ?? 200, uploaded);
        }
        catch (System.Net.WebException ex) when (ex.Response is System.Net.HttpWebResponse httpResponse)
        {
            using var stream = httpResponse.GetResponseStream() ?? Stream.Null;
            using var reader = new StreamReader(stream);
            return new LicensingHttpResponse((int)httpResponse.StatusCode, reader.ReadToEnd());
        }
    }
#endif

    private static void TraceFallback(string url, string reason) =>
        System.Diagnostics.Trace.TraceWarning(
            "LicensingHttp: " + url + " failed (" + reason + "); trying the fallback host.");

    private sealed class OverrideScope : IDisposable
    {
        private readonly HttpClient? _previous;
        public OverrideScope(HttpClient? previous) => _previous = previous;
        public void Dispose() => ClientOverride.Value = _previous;
    }
}
