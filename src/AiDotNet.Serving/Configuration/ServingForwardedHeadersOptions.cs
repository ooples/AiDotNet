using System.Net;

namespace AiDotNet.Serving.Configuration;

/// <summary>
/// Trusted reverse proxies (<c>ServingSecurity:ForwardedHeaders</c>): when enabled, the client address is taken from
/// <c>X-Forwarded-For</c> on requests that arrive from a listed proxy, so per-client rate limits partition by the real
/// client instead of by the proxy.
/// </summary>
/// <remarks>
/// <para>
/// Off by default. When on, at least one proxy address or network must be listed: the header is honoured only on a
/// connection from one of them, and never from anywhere else, because any client can send <c>X-Forwarded-For</c>.
/// Trusting it from everyone would let a caller pick its own rate-limit bucket. The framework's implicit loopback
/// entries are removed, so only what is configured here is trusted.
/// </para>
/// <para>
/// <see cref="ForwardLimit"/> is how many proxy hops are unwound (one for a single load balancer). Only
/// <c>X-Forwarded-For</c> is processed; the scheme and host are left as received.
/// </para>
/// </remarks>
public sealed class ServingForwardedHeadersOptions
{
    /// <summary>Gets or sets whether <c>X-Forwarded-For</c> is honoured from the listed proxies (default <c>false</c>).</summary>
    public bool Enabled { get; set; }

    /// <summary>Gets or sets the IP addresses of trusted proxies, for example <c>10.0.0.4</c> or <c>fd00::4</c>.</summary>
    public List<string> KnownProxies { get; set; } = new();

    /// <summary>Gets or sets trusted proxy networks in CIDR notation, for example <c>10.0.0.0/24</c>.</summary>
    public List<string> KnownNetworks { get; set; } = new();

    /// <summary>Gets or sets how many proxy hops are unwound from <c>X-Forwarded-For</c> (default 1, at most 10).</summary>
    public int ForwardLimit { get; set; } = 1;

    /// <summary>
    /// Validates these settings and throws <see cref="InvalidOperationException"/> naming the first invalid one.
    /// </summary>
    /// <param name="configurationPath">The configuration path used in error messages.</param>
    public void Validate(string configurationPath)
    {
        if (string.IsNullOrWhiteSpace(configurationPath))
        {
            configurationPath = $"{ServingSecurityOptions.SectionName}:ForwardedHeaders";
        }

        if (KnownProxies is null || KnownNetworks is null)
        {
            throw new InvalidOperationException($"{configurationPath}: KnownProxies and KnownNetworks cannot be null.");
        }

        if (ForwardLimit < 1 || ForwardLimit > 10)
        {
            throw new InvalidOperationException($"{configurationPath}:{nameof(ForwardLimit)} must be between 1 and 10.");
        }

        for (int i = 0; i < KnownProxies.Count; i++)
        {
            if (!IPAddress.TryParse(KnownProxies[i]?.Trim(), out _))
            {
                throw new InvalidOperationException($"{configurationPath}:{nameof(KnownProxies)}:{i} is not an IP address.");
            }
        }

        for (int i = 0; i < KnownNetworks.Count; i++)
        {
            if (!IPNetwork.TryParse(KnownNetworks[i]?.Trim(), out var network))
            {
                throw new InvalidOperationException(
                    $"{configurationPath}:{nameof(KnownNetworks)}:{i} is not a CIDR network such as 10.0.0.0/24.");
            }

            if (network.PrefixLength == 0)
            {
                throw new InvalidOperationException(
                    $"{configurationPath}:{nameof(KnownNetworks)}:{i} covers every address (prefix length 0); list the " +
                    "proxies' own networks instead.");
            }
        }

        if (Enabled && KnownProxies.Count == 0 && KnownNetworks.Count == 0)
        {
            throw new InvalidOperationException(
                $"{configurationPath}: Enabled is true, so at least one of KnownProxies or KnownNetworks must be listed; " +
                "forwarded headers are never trusted from every address.");
        }
    }

    /// <summary>The parsed proxy addresses. Call after <see cref="Validate"/>.</summary>
    internal IEnumerable<IPAddress> ParsedProxies() => KnownProxies.Select(p => IPAddress.Parse(p.Trim()));

    /// <summary>The parsed proxy networks. Call after <see cref="Validate"/>.</summary>
    internal IEnumerable<IPNetwork> ParsedNetworks() => KnownNetworks.Select(n => IPNetwork.Parse(n.Trim()));
}
