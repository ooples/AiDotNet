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
/// Optional background service that launches, monitors, and gracefully shuts down an external
/// reverse-tunnel binary (such as <c>cloudflared</c> or a custom tunnel executable) when
/// <see cref="ServingReverseTunnelOptions.Enabled"/> is <c>true</c>.
/// </summary>
public sealed class ReverseTunnelHostedService : BackgroundService
{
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

    /// <summary>
    /// Initializes a new instance of <see cref="ReverseTunnelHostedService"/>.
    /// </summary>
    public ReverseTunnelHostedService(
        IOptions<ServingOptions> servingOptions,
        ReverseTunnelStatus status,
        ILogger<ReverseTunnelHostedService> logger)
    {
        Guard.NotNull(servingOptions);
        Guard.NotNull(status);
        Guard.NotNull(logger);
        _servingOptions = servingOptions;
        _status = status;
        _logger = logger;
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
        var (fileName, arguments) = BuildProcessArguments(tunnel, serving.Port);
        string safeArgs = RedactSensitiveArguments(arguments);

        while (!stoppingToken.IsCancellationRequested)
        {
            using var process = new Process
            {
                StartInfo = CreateStartInfo(fileName, arguments),
                EnableRaisingEvents = true
            };

            try
            {
                if (!process.Start())
                {
                    const string msg = "Reverse tunnel process failed to start.";
                    _status.MarkStopped(msg, incrementRestart: tunnel.RestartOnExit);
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
                _status.MarkStopped(sanitized, incrementRestart: tunnel.RestartOnExit);
                _logger.LogError(ex, "Failed to start reverse tunnel executable '{FileName}'.", LogSanitizer.Sanitize(fileName));
                if (!tunnel.RestartOnExit)
                {
                    return;
                }
                await DelayRestartAsync(tunnel.RestartDelaySeconds, stoppingToken).ConfigureAwait(false);
                continue;
            }

            _status.MarkStarted(DateTimeOffset.UtcNow);
            _logger.LogInformation(
                "Started reverse tunnel ({Provider}): {FileName} {Arguments}",
                tunnel.Provider,
                LogSanitizer.Sanitize(fileName),
                safeArgs);

            var stdoutTask = PumpStreamAsync(process.StandardOutput, stoppingToken);
            var stderrTask = PumpStreamAsync(process.StandardError, stoppingToken);

            try
            {
                await process.WaitForExitAsync(stoppingToken).ConfigureAwait(false);
            }
            catch (OperationCanceledException)
            {
                TerminateProcessSafely(process);
                _status.MarkStopped();
                await AwaitPumpsSafelyAsync(stdoutTask, stderrTask).ConfigureAwait(false);
                return;
            }

            await AwaitPumpsSafelyAsync(stdoutTask, stderrTask).ConfigureAwait(false);

            int exitCode = process.ExitCode;
            string exitMsg = $"Reverse tunnel exited with code {exitCode}.";
            _status.MarkStopped(exitMsg, incrementRestart: tunnel.RestartOnExit && !stoppingToken.IsCancellationRequested);
            _logger.LogWarning("Reverse tunnel process exited with code {ExitCode}.", exitCode);

            if (!tunnel.RestartOnExit || stoppingToken.IsCancellationRequested)
            {
                return;
            }

            await DelayRestartAsync(tunnel.RestartDelaySeconds, stoppingToken).ConfigureAwait(false);
        }
    }

    /// <summary>
    /// Builds the executable name and discrete argument list for the configured reverse tunnel.
    /// Uses <see cref="ProcessStartInfo.ArgumentList"/> semantics (no shell string concatenation).
    /// </summary>
    internal static (string FileName, IReadOnlyList<string> Arguments) BuildProcessArguments(
        ServingReverseTunnelOptions options,
        int fallbackPort)
    {
        Guard.NotNull(options);
        options.Validate("ServingOptions:ReverseTunnel");

        string localUrl = string.IsNullOrWhiteSpace(options.LocalUrl)
            ? $"http://127.0.0.1:{fallbackPort}"
            : options.LocalUrl.Trim();

        var args = new List<string>();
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
                    args.Add("run");
                    args.Add("--token");
                    args.Add(options.TunnelToken.Trim());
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

        return (fileName, args);
    }

    /// <summary>
    /// Formats a tunnel argument list for safe logging with any token values redacted.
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

            if (string.Equals(arg, "--token", StringComparison.OrdinalIgnoreCase) ||
                string.Equals(arg, "-t", StringComparison.OrdinalIgnoreCase) ||
                string.Equals(arg, "--authtoken", StringComparison.OrdinalIgnoreCase))
            {
                redacted.Add(arg);
                redactNext = true;
                continue;
            }

            int eq = arg.IndexOf('=');
            if (eq > 0)
            {
                string key = arg.Substring(0, eq);
                if (key.Contains("token", StringComparison.OrdinalIgnoreCase) ||
                    key.Contains("secret", StringComparison.OrdinalIgnoreCase) ||
                    key.Contains("key", StringComparison.OrdinalIgnoreCase))
                {
                    redacted.Add(key + "=***");
                    continue;
                }
            }

            redacted.Add(LogSanitizer.Sanitize(arg) ?? string.Empty);
        }

        return string.Join(' ', redacted);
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

    private static ProcessStartInfo CreateStartInfo(string fileName, IReadOnlyList<string> arguments)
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

        return startInfo;
    }

    private async Task PumpStreamAsync(System.IO.StreamReader reader, CancellationToken ct)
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
                if (!string.IsNullOrEmpty(publicUrl) && !string.Equals(_status.PublicUrl, publicUrl, StringComparison.Ordinal))
                {
                    _status.SetPublicUrl(publicUrl);
                    _logger.LogInformation("Reverse tunnel public URL detected: {PublicUrl}", LogSanitizer.Sanitize(publicUrl));
                }
            }
        }
        catch (OperationCanceledException)
        {
            // Normal shutdown
        }
        catch (Exception ex)
        {
            _logger.LogDebug(ex, "Reverse tunnel output stream reader stopped.");
        }
    }

    private static async Task AwaitPumpsSafelyAsync(Task stdoutTask, Task stderrTask)
    {
        try
        {
            await Task.WhenAll(stdoutTask, stderrTask).ConfigureAwait(false);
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
