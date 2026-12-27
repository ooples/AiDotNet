using System;
using System.Collections.Generic;

namespace AiDotNet.Serving.Configuration;

/// <summary>
/// Optional managed reverse-tunnel settings (<c>ServingOptions:ReverseTunnel</c>) for exposing
/// a local <c>AiDotNet.Serving</c> instance behind an external tunnel daemon (such as
/// <c>cloudflared</c>, <c>ngrok</c>, or a custom tunnel binary).
/// </summary>
/// <remarks>
/// <para>
/// Disabled by default (<see cref="Enabled"/> is <c>false</c>). When enabled, the host starts
/// and monitors the configured tunnel executable via <see cref="Services.ReverseTunnelHostedService"/>
/// and, when <see cref="TrustForwardedHeaders"/> is <c>true</c>, honors
/// <c>X-Forwarded-For</c>, <c>X-Forwarded-Proto</c>, and <c>X-Forwarded-Host</c> headers arriving
/// from the local loopback interface (<c>127.0.0.1</c> / <c>::1</c>).
/// </para>
/// </remarks>
public sealed class ServingReverseTunnelOptions
{
    /// <summary>
    /// Gets or sets whether the managed reverse tunnel is enabled. Default is <c>false</c>.
    /// </summary>
    public bool Enabled { get; set; }

    /// <summary>
    /// Gets or sets the tunnel provider to run when <see cref="Enabled"/> is <c>true</c>.
    /// Default is <see cref="ReverseTunnelProvider.None"/>.
    /// </summary>
    public ReverseTunnelProvider Provider { get; set; } = ReverseTunnelProvider.None;

    /// <summary>
    /// Gets or sets the path to the tunnel executable. When <see cref="Provider"/> is
    /// <see cref="ReverseTunnelProvider.Cloudflared"/> and this value is empty, <c>cloudflared</c>
    /// is resolved from <c>PATH</c>. Required when <see cref="Provider"/> is
    /// <see cref="ReverseTunnelProvider.Custom"/>.
    /// </summary>
    public string BinaryPath { get; set; } = string.Empty;

    /// <summary>
    /// Gets or sets an optional tunnel authentication token (for example, a named Cloudflare tunnel token).
    /// Supports <c>secret://env/NAME</c> and <c>secret://file/name</c> references resolved at startup.
    /// Never written to logs or exposed via status endpoints.
    /// </summary>
    public string? TunnelToken { get; set; }

    /// <summary>
    /// Gets or sets the local origin URL forwarded by the tunnel (for example, <c>http://127.0.0.1:52432</c>).
    /// When null or empty, defaults to <c>http://127.0.0.1:{ServingOptions.Port}</c>.
    /// </summary>
    public string? LocalUrl { get; set; }

    /// <summary>
    /// Gets or sets extra CLI arguments appended to the tunnel command. For
    /// <see cref="ReverseTunnelProvider.Custom"/>, the placeholder <c>{local_url}</c> is substituted
    /// with the resolved local origin URL.
    /// </summary>
    public List<string> ExtraArguments { get; set; } = new();

    /// <summary>
    /// Gets or sets whether the tunnel process is restarted automatically if it exits unexpectedly.
    /// Default is <c>true</c>.
    /// </summary>
    public bool RestartOnExit { get; set; } = true;

    /// <summary>
    /// Gets or sets the delay in seconds before restarting an exited tunnel process.
    /// Default is 5 seconds (valid range: 1 to 300).
    /// </summary>
    public int RestartDelaySeconds { get; set; } = 5;

    /// <summary>
    /// Gets or sets whether <c>X-Forwarded-For</c>, <c>X-Forwarded-Proto</c>, and
    /// <c>X-Forwarded-Host</c> headers from the local loopback tunnel daemon are honored when
    /// <see cref="Enabled"/> is <c>true</c>. Default is <c>true</c>.
    /// </summary>
    public bool TrustForwardedHeaders { get; set; } = true;

    /// <summary>
    /// Validates these settings and throws <see cref="InvalidOperationException"/> naming the first invalid one.
    /// </summary>
    /// <param name="configurationPath">The configuration path prefix used in error messages.</param>
    public void Validate(string configurationPath = "ServingOptions:ReverseTunnel")
    {
        if (string.IsNullOrWhiteSpace(configurationPath))
        {
            configurationPath = "ServingOptions:ReverseTunnel";
        }

        if (ExtraArguments is null)
        {
            throw new InvalidOperationException($"{configurationPath}:{nameof(ExtraArguments)} cannot be null.");
        }

        for (int i = 0; i < ExtraArguments.Count; i++)
        {
            if (string.IsNullOrWhiteSpace(ExtraArguments[i]))
            {
                throw new InvalidOperationException(
                    $"{configurationPath}:{nameof(ExtraArguments)}:{i} cannot be null or whitespace.");
            }
        }

        if (RestartDelaySeconds < 1 || RestartDelaySeconds > 300)
        {
            throw new InvalidOperationException(
                $"{configurationPath}:{nameof(RestartDelaySeconds)} must be between 1 and 300 (was {RestartDelaySeconds}).");
        }

        if (!string.IsNullOrWhiteSpace(LocalUrl))
        {
            if (!Uri.TryCreate(LocalUrl.Trim(), UriKind.Absolute, out var parsed) ||
                (!string.Equals(parsed.Scheme, Uri.UriSchemeHttp, StringComparison.OrdinalIgnoreCase) &&
                 !string.Equals(parsed.Scheme, Uri.UriSchemeHttps, StringComparison.OrdinalIgnoreCase)))
            {
                throw new InvalidOperationException(
                    $"{configurationPath}:{nameof(LocalUrl)} must be an absolute http or https URL.");
            }
        }

        if (!Enabled)
        {
            return;
        }

        if (Provider is not (ReverseTunnelProvider.Cloudflared or ReverseTunnelProvider.Custom))
        {
            throw new InvalidOperationException(
                $"{configurationPath}:{nameof(Provider)} must be set to Cloudflared or Custom when Enabled is true.");
        }

        if (Provider == ReverseTunnelProvider.Custom && string.IsNullOrWhiteSpace(BinaryPath))
        {
            throw new InvalidOperationException(
                $"{configurationPath}:{nameof(BinaryPath)} is required when Provider is Custom.");
        }
    }
}
