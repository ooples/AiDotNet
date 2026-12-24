namespace AiDotNet.Training;

/// <summary>
/// Turns dropout off in all layers for the training steps that the current thread runs inside the scope, without changing the
/// model. Batch normalization and other training behaviour stay on.
/// </summary>
internal static class DropoutSwitch
{
    [ThreadStatic]
    private static int t_offDepth;

    /// <summary>Gets whether layers must not drop anything on this thread.</summary>
    public static bool IsOff => t_offDepth > 0;

    /// <summary>Turns dropout off until the scope is disposed.</summary>
    public static IDisposable Off() => new Scope();

    private sealed class Scope : IDisposable
    {
        private bool _disposed;

        public Scope() => t_offDepth++;

        public void Dispose()
        {
            if (_disposed) return;
            _disposed = true;
            t_offDepth--;
        }
    }
}
