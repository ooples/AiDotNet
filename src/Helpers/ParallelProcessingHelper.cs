namespace AiDotNet.Helpers;

/// <summary>
/// Helper class for executing multiple tasks in parallel to improve performance.
/// </summary>
/// <remarks>
/// <b>For Beginners:</b> This class helps your AI models run faster by doing multiple calculations 
/// at the same time, similar to having multiple people working on different parts of a project
/// simultaneously instead of one person doing everything sequentially.
/// </remarks>
public static class ParallelProcessingHelper
{
    private static readonly bool HasOneThread = System.Runtime.InteropServices.RuntimeInformation.IsOSPlatform(
        System.Runtime.InteropServices.OSPlatform.Create("BROWSER"));

    // Lets a test take the single-thread path on its own thread.
    [ThreadStatic]
    private static bool t_onCallingThread;

    /// <summary>
    /// Whether work must run on the calling thread because there is no other one, as on platforms without
    /// threads (WebAssembly): a thread that waits there for queued work waits for itself.
    /// </summary>
    internal static bool RunsOnCallingThread => HasOneThread || t_onCallingThread;

    /// <summary>Takes the single-thread path on this thread until the result is disposed.</summary>
    internal static IDisposable ForceCallingThread() => new CallingThreadScope();

    /// <summary><see cref="Task.Run{TResult}(Func{TResult})"/>, or the work done now when there is only one thread.</summary>
    internal static Task<T> Run<T>(Func<T> work)
    {
        if (!RunsOnCallingThread) return Task.Run(work);
        try
        {
            return Task.FromResult(work());
        }
        catch (Exception ex)
        {
            return Task.FromException<T>(ex);
        }
    }

    /// <summary><see cref="Task.Run(Action)"/>, or the work done now when there is only one thread.</summary>
    internal static Task Run(Action work) => Run(() =>
    {
        work();
        return true;
    });

    /// <summary>
    /// Waits for asynchronous work without capturing the caller's synchronization context. With only one thread the work
    /// runs on it, which completes as long as everything it starts goes through this class.
    /// </summary>
    internal static T WaitFor<T>(Func<Task<T>> work)
        => (RunsOnCallingThread ? work() : Task.Run(work)).GetAwaiter().GetResult();

    /// <inheritdoc cref="WaitFor{T}(Func{Task{T}})"/>
    internal static void WaitFor(Func<Task> work)
        => (RunsOnCallingThread ? work() : Task.Run(work)).GetAwaiter().GetResult();

    private sealed class CallingThreadScope : IDisposable
    {
        private readonly bool _previous = t_onCallingThread;

        internal CallingThreadScope() => t_onCallingThread = true;

        public void Dispose() => t_onCallingThread = _previous;
    }

    /// <summary>
    /// Executes multiple functions in parallel with controlled concurrency.
    /// </summary>
    /// <typeparam name="T">The type of result returned by each function.</typeparam>
    /// <param name="taskFunctions">Collection of functions to execute in parallel.</param>
    /// <param name="maxDegreeOfParallelism">Maximum number of tasks to run simultaneously. 
    /// If not specified, defaults to the number of processor cores.</param>
    /// <returns>A list containing all the results from the executed functions.</returns>
    /// <remarks>
    /// <b>For Beginners:</b> This method takes a collection of "work items" (functions) and runs them
    /// in parallel. It controls how many can run at once to prevent overloading your computer.
    /// 
    /// For example, if you have 100 data processing tasks but set maxDegreeOfParallelism to 4,
    /// only 4 will run at once. As each one finishes, a new one starts until all are complete.
    /// 
    /// This is useful for AI tasks like processing multiple datasets or training several models
    /// at the same time.
    /// </remarks>
    public static async Task<List<T>> ProcessTasksInParallel<T>(IEnumerable<Func<T>> taskFunctions, int? maxDegreeOfParallelism = null)
    {
        var processorCount = maxDegreeOfParallelism ?? Environment.ProcessorCount;
        var allFunctions = taskFunctions.ToList();

        if (RunsOnCallingThread) return allFunctions.Select(function => function()).ToList();

        // Use indexed tasks to preserve submission order regardless of completion order
        var indexedTasks = new Task<(int index, T result)>[allFunctions.Count];
        using var semaphore = new SemaphoreSlim(processorCount);

        for (int i = 0; i < allFunctions.Count; i++)
        {
            var func = allFunctions[i];
            var idx = i;
            await semaphore.WaitAsync().ConfigureAwait(false);
            indexedTasks[i] = Task.Run(() =>
            {
                try
                {
                    return (idx, func());
                }
                finally
                {
                    semaphore.Release();
                }
            });
        }

        var completedResults = await Task.WhenAll(indexedTasks).ConfigureAwait(false);
        return completedResults.OrderBy(r => r.index).Select(r => r.result).ToList();
    }

    /// <summary>
    /// Executes multiple pre-created tasks in parallel batches with controlled concurrency.
    /// </summary>
    /// <typeparam name="T">The type of result returned by each task.</typeparam>
    /// <param name="tasks">Collection of tasks to execute in parallel.</param>
    /// <param name="maxDegreeOfParallelism">Maximum number of tasks to run simultaneously in each batch.
    /// If not specified, defaults to the number of processor cores.</param>
    /// <returns>A list containing all the results from the executed tasks.</returns>
    /// <remarks>
    /// <b>For Beginners:</b> This method is similar to the one above but works with tasks that are already
    /// created. It processes these tasks in batches, with each batch containing a number of tasks
    /// equal to your processor count (or the value you specify).
    /// 
    /// Think of it like having a pile of homework assignments and deciding to complete them in
    /// batches of 4 at a time. You finish all 4 in the current batch before moving to the next batch.
    /// 
    /// This approach is useful when you already have a collection of tasks (like model training jobs)
    /// and want to process them efficiently without overwhelming your system.
    /// </remarks>
    public static async Task<List<T>> ProcessTasksInParallel<T>(IEnumerable<Task<T>> tasks, int? maxDegreeOfParallelism = null)
    {
        var results = new List<T>();
        var processorCount = maxDegreeOfParallelism ?? Environment.ProcessorCount;
        var taskList = tasks.ToList();

        while (taskList.Count > 0)
        {
            var batch = taskList.Take(processorCount).ToList();
            taskList = [.. taskList.Skip(processorCount)];

            var completedTasks = await Task.WhenAll(batch).ConfigureAwait(false);
            results.AddRange(completedTasks);
        }

        return results;
    }
}
