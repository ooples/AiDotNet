namespace AiDotNet.Serving.Configuration;

/// <summary>
/// Supported reverse-tunnel backends for exposing a local <c>AiDotNet.Serving</c> instance
/// through an outbound tunnel process without opening inbound firewall ports.
/// </summary>
public enum ReverseTunnelProvider
{
    /// <summary>
    /// No managed reverse tunnel process is started.
    /// </summary>
    None = 0,

    /// <summary>
    /// Managed <c>cloudflared</c> tunnel (either a quick tunnel via <c>--url</c> or a named tunnel via <c>--token</c>).
    /// </summary>
    Cloudflared = 1,

    /// <summary>
    /// Custom external tunnel binary configured via <see cref="ServingReverseTunnelOptions.BinaryPath"/>
    /// and <see cref="ServingReverseTunnelOptions.ExtraArguments"/>.
    /// </summary>
    Custom = 2
}
