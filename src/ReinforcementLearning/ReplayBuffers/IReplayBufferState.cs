namespace AiDotNet.ReinforcementLearning.ReplayBuffers;

/// <summary>What a replay buffer exposes so that an agent can save its contents and continue from them.</summary>
internal interface IReplayBufferState<T, TState, TAction>
{
    /// <summary>The slot the next experience overwrites once the buffer is full.</summary>
    int Cursor { get; }

    /// <summary>The stored experiences in slot order.</summary>
    IReadOnlyList<Experience<T, TState, TAction>> Entries { get; }

    /// <summary>The random source the buffer samples with.</summary>
    Random Random { get; }

    /// <summary>Replaces the contents with <paramref name="entries"/>, given in slot order.</summary>
    void Restore(IEnumerable<Experience<T, TState, TAction>> entries, int cursor);
}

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
