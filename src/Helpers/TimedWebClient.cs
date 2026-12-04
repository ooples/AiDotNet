#if AIDN_LEGACY_TFM
using System;
using System.Net;

namespace AiDotNet.Helpers;

/// <summary>
/// <see cref="WebClient"/> with a bounded request and read/write timeout, for the targets without
/// <c>System.Net.Http.HttpClient</c> (net462, net471, netstandard2.0). A plain WebClient waits up to 100 s per request
/// (and indefinitely while reading), where the modern HttpClient paths it replaces are bounded, so a stalled license
/// server held validation and the background refresh thread far longer than on the modern targets.
/// </summary>
internal sealed class TimedWebClient : WebClient
{
    private readonly int _timeoutMilliseconds;

    internal TimedWebClient(TimeSpan timeout)
    {
        if (timeout <= TimeSpan.Zero) throw new ArgumentOutOfRangeException(nameof(timeout));
        _timeoutMilliseconds = (int)Math.Min(int.MaxValue, timeout.TotalMilliseconds);
    }

    /// <summary>The status code of the last response, so a 3xx (not followed, see below) is reported as such.</summary>
    internal int? LastStatusCode { get; private set; }

    protected override WebRequest GetWebRequest(Uri address)
    {
        var request = base.GetWebRequest(address);
        request.Timeout = _timeoutMilliseconds;
        if (request is HttpWebRequest http)
        {
            http.ReadWriteTimeout = _timeoutMilliseconds;
            // A host's 3xx is its final answer for the licensing fallback rule; following it would let the redirect
            // target's 5xx send the request on to the legacy host.
            http.AllowAutoRedirect = false;
        }

        return request;
    }

    protected override WebResponse GetWebResponse(WebRequest request)
    {
        var response = base.GetWebResponse(request);
        LastStatusCode = (response as HttpWebResponse) is { } http ? (int)http.StatusCode : null;
        return response;
    }
}
#endif
