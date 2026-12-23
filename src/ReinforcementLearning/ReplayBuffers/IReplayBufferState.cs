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
