using System;
using AiDotNet.Serving.Configuration;

namespace AiDotNet.Serving.Services;

/// <summary>
/// Thread-safe runtime state tracker for <see cref="ReverseTunnelHostedService"/>.
/// </summary>
public sealed class ReverseTunnelStatus : IReverseTunnelStatus
{
    private readonly object _sync = new();
    private bool _isEnabled;
    private bool _isRunning;
    private ReverseTunnelProvider _provider = ReverseTunnelProvider.None;
    private string? _publicUrl;
    private int _restartCount;
    private string? _lastError;
    private DateTimeOffset? _startedAtUtc;

    /// <inheritdoc />
    public bool IsEnabled { get { lock (_sync) { return _isEnabled; } } }

    /// <inheritdoc />
    public bool IsRunning { get { lock (_sync) { return _isRunning; } } }

    /// <inheritdoc />
    public ReverseTunnelProvider Provider { get { lock (_sync) { return _provider; } } }

    /// <inheritdoc />
    public string? PublicUrl { get { lock (_sync) { return _publicUrl; } } }

    /// <inheritdoc />
    public int RestartCount { get { lock (_sync) { return _restartCount; } } }

    /// <inheritdoc />
    public string? LastError { get { lock (_sync) { return _lastError; } } }

    /// <inheritdoc />
    public DateTimeOffset? StartedAtUtc { get { lock (_sync) { return _startedAtUtc; } } }

    internal void MarkConfigured(bool enabled, ReverseTunnelProvider provider)
    {
        lock (_sync)
        {
            _isEnabled = enabled;
            _provider = provider;
        }
    }

    internal void MarkStarted(DateTimeOffset startedAtUtc, bool incrementRestart = false)
    {
        lock (_sync)
        {
            _isRunning = true;
            _startedAtUtc = startedAtUtc;
            _lastError = null;
            _publicUrl = null;
            if (incrementRestart)
            {
                _restartCount++;
            }
        }
    }

    internal void SetPublicUrl(string publicUrl)
    {
        lock (_sync)
        {
            _publicUrl = publicUrl;
        }
    }

    internal void MarkStopped(string? error = null)
    {
        lock (_sync)
        {
            _isRunning = false;
            _startedAtUtc = null;
            if (error is not null)
            {
                _lastError = error;
            }
        }
    }
}
