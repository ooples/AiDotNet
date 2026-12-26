namespace AiDotNet.AutoML;

/// <summary>What every AutoML search does about its time limit: the deadline, the token that carries it, the report.</summary>
internal static class SearchLimit
{
    /// <summary>The different trial errors that the error of a search quotes.</summary>
    private const int MaxSampleErrors = 3;

    /// <summary>The end of a search that starts now. A limit beyond the calendar is none.</summary>
    internal static DateTime DeadlineAfter(TimeSpan timeLimit)
    {
        var now = DateTime.UtcNow;
        return timeLimit < DateTime.MaxValue - now ? now.Add(timeLimit) : DateTime.MaxValue;
    }

    /// <summary>A source that is cancelled with either token, and at the deadline when there is one.</summary>
    internal static CancellationTokenSource LimitTo(DateTime? deadlineUtc, CancellationToken caller, CancellationToken outer)
    {
        var limit = CancellationTokenSource.CreateLinkedTokenSource(caller, outer);
        if (deadlineUtc is DateTime deadline)
        {
            var remaining = deadline - DateTime.UtcNow;
            if (remaining <= TimeSpan.Zero)
                limit.Cancel();
            else if (remaining.TotalMilliseconds < int.MaxValue) // The longest a timer can wait: 24 days.
                limit.CancelAfter(remaining);
        }

        return limit;
    }

    /// <summary>Whether the error reports a cancellation and nothing else, also out of a parallel loop.</summary>
    internal static bool IsCancellation(Exception error)
        => error is OperationCanceledException
            || error is AggregateException several && several.Flatten().InnerExceptions is { Count: > 0 } all
                && all.All(inner => inner is OperationCanceledException);

    /// <summary>
    /// Ends the search instead of recording <paramref name="error"/> as a failed trial when it was cancelled: a parallel loop
    /// reports what the cancel stopped together with what failed.
    /// </summary>
    internal static void ThrowIfCancelled(Exception error, CancellationToken caller, CancellationToken outer)
    {
        if (caller.IsCancellationRequested || outer.IsCancellationRequested)
            throw new OperationCanceledException("The AutoML search was cancelled.", error, caller.IsCancellationRequested ? caller : outer);
    }

    /// <summary>What a trial that the limit stopped is recorded with.</summary>
    internal static TimeoutException Stopped(Exception cause) => new("The trial was stopped at the time limit of the search.", cause);

    /// <summary>The error of a search that ends without a single finished trial, with the reasons.</summary>
    internal static InvalidOperationException NoFinishedTrial(
        IReadOnlyCollection<(bool Success, string? Error)> trials, int stopped, TimeSpan timeLimit, string advice)
    {
        int failed = trials.Count(t => !t.Success);
        var reasons = trials
            .Where(t => !t.Success && !string.IsNullOrWhiteSpace(t.Error))
            .Select(t => t.Error)
            .Distinct(StringComparer.Ordinal)
            .Take(MaxSampleErrors)
            .ToArray();

        string message = "AutoML failed to find a valid model configuration within the given budget. " +
            $"Trials: {trials.Count} (success: {trials.Count - failed}, failed: {failed}, of which {stopped} stopped at the time limit of {timeLimit}).";
        if (stopped > 0) message += " Raise the time limit, or " + advice + ".";
        if (reasons.Length > 0) message += $" Sample errors: {string.Join(" | ", reasons)}";
        return new InvalidOperationException(message);
    }
}
