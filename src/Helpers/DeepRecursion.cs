using System.Runtime.CompilerServices;
using System.Runtime.ExceptionServices;

namespace AiDotNet.Helpers;

/// <summary>
/// Lets a method that calls itself go deeper than one thread's stack.
/// </summary>
/// <remarks>
/// A decision tree without a depth limit can be as deep as it has rows, and a full stack ends the process without an error
/// that a caller could handle. A recursive method asks <see cref="HasRoom"/> first and, if the stack is nearly full, continues
/// in <see cref="OnNewStack{TResult}"/>.
/// </remarks>
internal static class DeepRecursion
{
    private const int StackBytes = 64 * 1024 * 1024;

    /// <summary>Whether this thread's stack has room for another call.</summary>
    internal static bool HasRoom()
    {
#if NET5_0_OR_GREATER
        return RuntimeHelpers.TryEnsureSufficientExecutionStack();
#else
        try
        {
            RuntimeHelpers.EnsureSufficientExecutionStack();
            return true;
        }
        catch (InsufficientExecutionStackException)
        {
            return false;
        }
#endif
    }

    /// <summary>Runs <paramref name="work"/> on a stack of its own and waits for it.</summary>
    internal static TResult OnNewStack<TResult>(Func<TResult> work)
    {
        TResult? result = default;
        ExceptionDispatchInfo? failure = null;
        var thread = new Thread(() =>
        {
            try { result = work(); }
            catch (Exception exception) { failure = ExceptionDispatchInfo.Capture(exception); }
        }, StackBytes) { IsBackground = true };
        thread.Start();
        thread.Join();
        failure?.Throw();
        return result!;
    }

    /// <summary>Runs <paramref name="work"/> on a stack of its own and waits for it.</summary>
    internal static void OnNewStack(Action work) => OnNewStack(() => { work(); return true; });
}
