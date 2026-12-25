namespace AiDotNet.Helpers;

/// <summary>
/// The cancellation token of the build that is running, for models whose training method takes no token.
/// </summary>
/// <remarks>
/// It flows into the tasks and parallel loops the build starts. A long loop calls <see cref="ThrowIfRequested"/> once per
/// pass, so a cancelled build ends within one pass and lets go of its memory. Outside a build it does nothing.
/// </remarks>
internal static class BuildCancellation
{
    private static readonly AsyncLocal<CancellationToken> Ambient = new();

    /// <summary>Makes <paramref name="token"/> the current one until the scope is disposed.</summary>
    internal static IDisposable Enter(CancellationToken token)
    {
        var scope = new Scope(Ambient.Value);
        Ambient.Value = token;
        return scope;
    }

    /// <summary>The token of the running build, or one that is never cancelled.</summary>
    internal static CancellationToken Token => Ambient.Value;

    /// <summary>Ends the work with an <see cref="OperationCanceledException"/> when the build was cancelled.</summary>
    internal static void ThrowIfRequested() => Ambient.Value.ThrowIfCancellationRequested();

    /// <summary>Whether <paramref name="error"/> reports the cancellation of <paramref name="token"/> and no other failure.</summary>
    internal static bool Caused(AggregateException error, CancellationToken token)
        => token.IsCancellationRequested && error.Flatten().InnerExceptions is { Count: > 0 } all
            && all.All(inner => inner is OperationCanceledException);

    private sealed class Scope(CancellationToken previous) : IDisposable
    {
        public void Dispose() => Ambient.Value = previous;
    }
}
