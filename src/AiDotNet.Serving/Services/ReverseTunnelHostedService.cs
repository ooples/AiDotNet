using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Text.RegularExpressions;
using System.Threading;
using System.Threading.Tasks;
using AiDotNet.Serving.Configuration;
using AiDotNet.Serving.Security;
using AiDotNet.Validation;
using Microsoft.Extensions.Hosting;
using Microsoft.Extensions.Logging;
using Microsoft.Extensions.Options;

namespace AiDotNet.Serving.Services;

/// <summary>
/// Holds the effective listening port resolved once at startup (honoring <c>PORT</c> or
/// <see cref="ServingOptions.Port"/>) so Kestrel and <see cref="ReverseTunnelHostedService"/>
/// agree on the local origin port.
/// </summary>
internal sealed record ServingEffectivePort(int Port);

/// <summary>
/// Optional background service that launches, monitors, and gracefully shuts down an external
/// reverse-tunnel binary (such as <c>cloudflared</c> or a custom tunnel executable) when
/// <see cref="ServingReverseTunnelOptions.Enabled"/> is <c>true</c>.
/// </summary>
public sealed class ReverseTunnelHostedService : BackgroundService
{
    private static readonly TimeSpan PumpDrainTimeout = TimeSpan.FromSeconds(2);

    private static readonly Regex PublicUrlPattern = new(
        @"https://[a-zA-Z0-9-]+(?:\.[a-zA-Z0-9-]+)+(?::\d+)?(?:/[^\s""'<>|]*)?",
        RegexOptions.Compiled | RegexOptions.IgnoreCase,
        TimeSpan.FromMilliseconds(250));

    private static readonly string[] IgnoredHosts =
    {
        "developers.cloudflare.com",
        "www.cloudflare.com",
        "cloudflare.com",
        "github.com",
        "aka.ms"
    };

    private readonly IOptions<ServingOptions> _servingOptions;
    private readonly ReverseTunnelStatus _status;
    private readonly ILogger<ReverseTunnelHostedService> _logger;
    private readonly int? _effectivePort;
    private long _processGeneration;

    /// <summary>
    /// Initializes a new instance of <see cref="ReverseTunnelHostedService"/>.
    /// </summary>
    public ReverseTunnelHostedService(
        IOptions<ServingOptions> servingOptions,
        ReverseTunnelStatus status,
        ILogger<ReverseTunnelHostedService> logger)
        : this(servingOptions, status, logger, effectivePort: null)
    {
    }

    internal ReverseTunnelHostedService(
        IOptions<ServingOptions> servingOptions,
        ReverseTunnelStatus status,
        ILogger<ReverseTunnelHostedService> logger,
        ServingEffectivePort? effectivePort)
    {
        Guard.NotNull(servingOptions);
        Guard.NotNull(status);
        Guard.NotNull(logger);
        _servingOptions = servingOptions;
        _status = status;
        _logger = logger;
        _effectivePort = effectivePort?.Port;
    }

    /// <inheritdoc />
    protected override async Task ExecuteAsync(CancellationToken stoppingToken)
    {
        var serving = _servingOptions.Value;
        var tunnel = serving.ReverseTunnel ?? new ServingReverseTunnelOptions();
        _status.MarkConfigured(tunnel.Enabled, tunnel.Provider);

        if (!tunnel.Enabled)
        {
            return;
        }

        tunnel.Validate("ServingOptions:ReverseTunnel");
        int listeningPort = _effectivePort ?? serving.Port;
        var (fileName, arguments, environment) = BuildProcessArguments(tunnel, listeningPort);
        string safeArgs = RedactSensitiveArguments(arguments);

        bool hasStartedOnce = false;
        bool isRestartAttempt = false;

        while (!stoppingToken.IsCancellationRequested)
        {
            using var process = new Process
            {
                StartInfo = CreateStartInfo(fileName, arguments, environment),
                EnableRaisingEvents = true
            };

            try
            {
                if (!process.Start())
                {
                    const string msg = "Reverse tunnel process failed to start.";
                    _status.MarkStopped(msg);
                    _logger.LogError(msg);
                    if (!tunnel.RestartOnExit)
                    {
                        return;
                    }
                    await DelayRestartAsync(tunnel.RestartDelaySeconds, stoppingToken).ConfigureAwait(false);
                    continue;
                }
            }
            catch (Exception ex) when (ex is not OperationCanceledException)
            {
                string sanitized = LogSanitizer.Sanitize(ex.Message) ?? "Unknown error";
                _status.MarkStopped(sanitized);
                _logger.LogError(ex, "Failed to start reverse tunnel executable '{FileName}'.", LogSanitizer.Sanitize(fileName));
                if (!tunnel.RestartOnExit)
                {
                    return;
                }
                await DelayRestartAsync(tunnel.RestartDelaySeconds, stoppingToken).ConfigureAwait(false);
                continue;
            }

            long generation = Interlocked.Increment(ref _processGeneration);
            _status.MarkStarted(DateTimeOffset.UtcNow, incrementRestart: isRestartAttempt);
            hasStartedOnce = true;
            isRestartAttempt = false;

            _logger.LogInformation(
                "Started reverse tunnel ({Provider}): {FileName} {Arguments}",
                tunnel.Provider,
                LogSanitizer.Sanitize(fileName),
                safeArgs);

            using var processCts = CancellationTokenSource.CreateLinkedTokenSource(stoppingToken);
            var stdoutTask = PumpStreamAsync(process.StandardOutput, generation, processCts.Token);
            var stderrTask = PumpStreamAsync(process.StandardError, generation, processCts.Token);

            try
            {
                await process.WaitForExitAsync(stoppingToken).ConfigureAwait(false);
            }
            catch (OperationCanceledException)
            {
                TerminateProcessSafely(process);
                await DrainPumpsBoundedAsync(stdoutTask, stderrTask, processCts).ConfigureAwait(false);
                _status.MarkStopped();
                return;
            }

            await DrainPumpsBoundedAsync(stdoutTask, stderrTask, processCts).ConfigureAwait(false);

            int exitCode = process.ExitCode;
            string exitMsg = $"Reverse tunnel exited with code {exitCode}.";
            _status.MarkStopped(exitMsg);
            _logger.LogWarning("Reverse tunnel process exited with code {ExitCode}.", exitCode);

            if (!tunnel.RestartOnExit || stoppingToken.IsCancellationRequested)
            {
                return;
            }

            isRestartAttempt = hasStartedOnce;
            await DelayRestartAsync(tunnel.RestartDelaySeconds, stoppingToken).ConfigureAwait(false);
        }
    }

    /// <summary>
    /// Builds the executable name, discrete argument list, and process environment variables for the
    /// configured reverse tunnel. Uses <see cref="ProcessStartInfo.ArgumentList"/> semantics (no shell
    /// string concatenation) and passes named-tunnel tokens via <c>TUNNEL_TOKEN</c> rather than CLI flags.
    /// </summary>
    internal static (string FileName, IReadOnlyList<string> Arguments, IReadOnlyDictionary<string, string> Environment)
        BuildProcessArguments(ServingReverseTunnelOptions options, int fallbackPort)
    {
        Guard.NotNull(options);
        options.Validate("ServingOptions:ReverseTunnel");

        string localUrl = string.IsNullOrWhiteSpace(options.LocalUrl)
            ? $"http://127.0.0.1:{fallbackPort}"
            : options.LocalUrl.Trim();

        var args = new List<string>();
        var env = new Dictionary<string, string>(StringComparer.Ordinal);
        string fileName;

        switch (options.Provider)
        {
            case ReverseTunnelProvider.Cloudflared:
                fileName = string.IsNullOrWhiteSpace(options.BinaryPath)
                    ? "cloudflared"
                    : options.BinaryPath.Trim();
                args.Add("tunnel");
                args.Add("--no-autoupdate");
                if (!string.IsNullOrWhiteSpace(options.TunnelToken))
                {
                    // Pass the named-tunnel token via TUNNEL_TOKEN environment variable (supported by
                    // cloudflared >= 2022.5) so the secret never appears in process command-line listings.
                    args.Add("run");
                    env["TUNNEL_TOKEN"] = options.TunnelToken.Trim();
                }
                else
                {
                    args.Add("--url");
                    args.Add(localUrl);
                }

                foreach (var extra in options.ExtraArguments)
                {
                    args.Add(extra.Trim());
                }
                break;

            case ReverseTunnelProvider.Custom:
                fileName = options.BinaryPath.Trim();
                foreach (var extra in options.ExtraArguments)
                {
                    args.Add(extra.Trim().Replace("{local_url}", localUrl, StringComparison.Ordinal));
                }
                break;

            default:
                throw new InvalidOperationException(
                    $"Unsupported reverse tunnel provider '{options.Provider}'.");
        }

        return (fileName, args, env);
    }

    /// <summary>
    /// Formats a tunnel argument list for safe logging with any sensitive option values redacted.
    /// </summary>
    internal static string RedactSensitiveArguments(IReadOnlyList<string> arguments)
    {
        if (arguments is null || arguments.Count == 0)
        {
            return string.Empty;
        }

        var redacted = new List<string>(arguments.Count);
        bool redactNext = false;
        for (int i = 0; i < arguments.Count; i++)
        {
            string arg = arguments[i];
            if (redactNext)
            {
                redacted.Add("***");
                redactNext = false;
                continue;
            }

            int eq = arg.IndexOf('=');
            if (eq > 0)
            {
                string key = arg.Substring(0, eq);
                if (IsSensitiveOptionName(key))
                {
                    redacted.Add(key + "=***");
                    continue;
                }
            }
            else if (IsSensitiveOptionName(arg))
            {
                redacted.Add(arg);
                redactNext = true;
                continue;
            }

            redacted.Add(LogSanitizer.Sanitize(arg) ?? string.Empty);
        }

        return string.Join(' ', redacted);
    }

    private static bool IsSensitiveOptionName(string option)
    {
        if (string.IsNullOrWhiteSpace(option) || !option.StartsWith('-'))
        {
            return false;
        }

        if (string.Equals(option, "-t", StringComparison.OrdinalIgnoreCase))
        {
            return true;
        }

        return option.Contains("token", StringComparison.OrdinalIgnoreCase) ||
               option.Contains("secret", StringComparison.OrdinalIgnoreCase) ||
               option.Contains("key", StringComparison.OrdinalIgnoreCase) ||
               option.Contains("password", StringComparison.OrdinalIgnoreCase) ||
               option.Contains("passwd", StringComparison.OrdinalIgnoreCase) ||
               option.Contains("credential", StringComparison.OrdinalIgnoreCase);
    }

    /// <summary>
    /// Extracts a public HTTPS tunnel URL from a tunnel log line, ignoring documentation/vendor links.
    /// </summary>
    internal static string? TryExtractPublicUrl(string? line)
    {
        if (string.IsNullOrWhiteSpace(line))
        {
            return null;
        }

        MatchCollection matches;
        try
        {
            matches = PublicUrlPattern.Matches(line);
        }
        catch (RegexMatchTimeoutException)
        {
            return null;
        }

        foreach (Match match in matches)
        {
            string candidate = match.Value.TrimEnd('.', ',', ';', ')', ']', '}');
            if (!Uri.TryCreate(candidate, UriKind.Absolute, out var uri))
            {
                continue;
            }

            bool ignored = false;
            foreach (string host in IgnoredHosts)
            {
                if (string.Equals(uri.Host, host, StringComparison.OrdinalIgnoreCase))
                {
                    ignored = true;
                    break;
                }
            }

            if (!ignored)
            {
                return candidate;
            }
        }

        return null;
    }

    private static ProcessStartInfo CreateStartInfo(
        string fileName,
        IReadOnlyList<string> arguments,
        IReadOnlyDictionary<string, string> environment)
    {
        var startInfo = new ProcessStartInfo
        {
            FileName = fileName,
            UseShellExecute = false,
            CreateNoWindow = true,
            RedirectStandardOutput = true,
            RedirectStandardError = true
        };

        foreach (var arg in arguments)
        {
            startInfo.ArgumentList.Add(arg);
        }

        foreach (var kvp in environment)
        {
            startInfo.Environment[kvp.Key] = kvp.Value;
        }

        return startInfo;
    }

    private async Task PumpStreamAsync(System.IO.StreamReader reader, long generation, CancellationToken ct)
    {
        try
        {
            while (!ct.IsCancellationRequested)
            {
                string? line = await reader.ReadLineAsync(ct).ConfigureAwait(false);
                if (line is null)
                {
                    break;
                }

                string? publicUrl = TryExtractPublicUrl(line);
                if (!string.IsNullOrEmpty(publicUrl) &&
                    generation == Volatile.Read(ref _processGeneration) &&
                    !string.Equals(_status.PublicUrl, publicUrl, StringComparison.Ordinal))
                {
                    _status.SetPublicUrl(publicUrl);
                    _logger.LogInformation("Reverse tunnel public URL detected: {PublicUrl}", LogSanitizer.Sanitize(publicUrl));
                }
            }
        }
        catch (OperationCanceledException)
        {
            // Normal shutdown or bounded post-exit drain cancellation
        }
        catch (Exception ex)
        {
            _logger.LogDebug(ex, "Reverse tunnel output stream reader stopped.");
        }
    }

    private static async Task DrainPumpsBoundedAsync(Task stdoutTask, Task stderrTask, CancellationTokenSource processCts)
    {
        var allPumps = Task.WhenAll(stdoutTask, stderrTask);
        try
        {
            var completed = await Task.WhenAny(allPumps, Task.Delay(PumpDrainTimeout)).ConfigureAwait(false);
            if (completed != allPumps)
            {
                processCts.Cancel();
                await Task.WhenAny(allPumps, Task.Delay(TimeSpan.FromMilliseconds(250))).ConfigureAwait(false);
            }
            else
            {
                await allPumps.ConfigureAwait(false);
            }
        }
        catch (OperationCanceledException)
        {
            // Normal shutdown
        }
    }

    private static async Task DelayRestartAsync(int delaySeconds, CancellationToken ct)
    {
        try
        {
            await Task.Delay(TimeSpan.FromSeconds(delaySeconds), ct).ConfigureAwait(false);
        }
        catch (OperationCanceledException)
        {
            // Normal shutdown
        }
    }

    private void TerminateProcessSafely(Process process)
    {
        try
        {
            if (!process.HasExited)
            {
                process.Kill(entireProcessTree: true);
            }
        }
        catch (Exception ex)
        {
            _logger.LogDebug(ex, "Error terminating reverse tunnel process during shutdown.");
        }
    }
}
