namespace AiDotNet.ReinforcementLearning.ReplayBuffers;

/// <summary>Reads consecutive experiences from a replay buffer.</summary>
internal static class ReplayBufferSequences
{
    /// <summary>
    /// The experience in <paramref name="slot"/> and those stored after it: at most <paramref name="length"/>, ending with
    /// the episode's last one (terminal or cut by a time limit) or with the newest one stored.
    /// </summary>
    internal static List<Experience<T, TState, TAction>> From<T, TState, TAction>(
        IReplayBufferState<T, TState, TAction> buffer, int slot, int length)
    {
        var entries = buffer.Entries;
        if ((uint)slot >= (uint)entries.Count) throw new ArgumentOutOfRangeException(nameof(slot), slot, "The slot holds no experience.");
        var sequence = new List<Experience<T, TState, TAction>>();
        while (sequence.Count < length)
        {
            var entry = entries[slot];
            sequence.Add(entry);
            slot = (slot + 1) % entries.Count;
            // The cursor is the oldest experience's slot, so the one before it is the newest.
            if (entry.Done || entry.Truncated || slot == buffer.Cursor) break;
        }

        return sequence;
    }
}
