using System.Runtime.ExceptionServices;
using System.Threading;
using AiDotNet.Helpers;

namespace AiDotNet.TreeBoosting;

/// <summary>Runs numbered pieces of work on several threads.</summary>
/// <remarks>
/// Threads take one piece at a time, and the caller works too, so a thread the system has set aside holds up at most
/// the piece it is on. <see cref="System.Threading.Tasks.Parallel"/> hands out growing ranges, which leaves the others
/// waiting for a whole range when there are few, large pieces.
/// </remarks>
internal sealed class WorkSharing
{
    private readonly Action<int> _body;
    private readonly int _count;
    private readonly ManualResetEventSlim _finished = new(false);
    private int _next = -1;
    private int _done;
    private ExceptionDispatchInfo? _failure;

    private WorkSharing(int count, Action<int> body)
    {
        _count = count;
        _body = body;
    }

    /// <summary>
    /// The number of threads a limit allows; -1 stands for every processor. Always 1 on platforms without threads
    /// (WebAssembly), whatever the limit.
    /// </summary>
    public static int Threads(ParallelOptions limit)
        => ParallelProcessingHelper.RunsOnCallingThread ? 1
            : limit.MaxDegreeOfParallelism > 0 ? limit.MaxDegreeOfParallelism : Environment.ProcessorCount;

    /// <summary>Calls <paramref name="body"/> once for each number below <paramref name="count"/> and waits for all.</summary>
    /// <param name="count">The number of pieces.</param>
    /// <param name="limit">The thread limit.</param>
    /// <param name="body">Does one piece. Its first exception is rethrown here, after the other pieces have run.</param>
    public static void For(int count, ParallelOptions limit, Action<int> body)
    {
        int helpers = Math.Min(Threads(limit), count) - 1;
        if (helpers <= 0)
        {
            for (int i = 0; i < count; i++) body(i);
            return;
        }

        var work = new WorkSharing(count, body);
        // With the caller's execution context: a body may read the engine that is selected in it.
        for (int i = 0; i < helpers; i++) ThreadPool.QueueUserWorkItem(state => (state as WorkSharing)?.Take(), work);
        work.Take();
        // A helper that starts late finds nothing left, so only pieces already begun are waited for.
        work._finished.Wait();
        work._failure?.Throw();
    }

    private void Take()
    {
        int piece;
        while ((piece = Interlocked.Increment(ref _next)) < _count)
        {
            try
            {
                _body(piece);
            }
            catch (Exception exception)
            {
                Interlocked.CompareExchange(ref _failure, ExceptionDispatchInfo.Capture(exception), null);
            }

            if (Interlocked.Increment(ref _done) == _count) _finished.Set();
        }
    }
}
