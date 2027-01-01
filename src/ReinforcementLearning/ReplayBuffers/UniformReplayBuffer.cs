namespace AiDotNet.ReinforcementLearning.ReplayBuffers;

/// <summary>
/// A replay buffer that samples experiences uniformly at random.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
/// <typeparam name="TState">The type representing the state observation (e.g., Vector&lt;T&gt;, Tensor&lt;T&gt;).</typeparam>
/// <typeparam name="TAction">The type representing the action (e.g., Vector&lt;T&gt; for continuous, int for discrete).</typeparam>
/// <remarks>
/// <para>
/// This is the standard replay buffer used in algorithms like DQN. Experiences are stored
/// in a circular buffer and sampled uniformly at random for training. All experiences have
/// an equal probability of being selected, regardless of their importance or recency.
/// </para>
/// <para><b>For Beginners:</b>
/// This replay buffer treats all experiences equally - it's like having a bag of memories
/// and pulling out random ones to learn from. When the buffer is full, the oldest memories
/// get replaced with new ones.
///
/// **Key Properties:**
/// - **Uniform Sampling**: Every experience has an equal chance of being picked
/// - **Circular Buffer**: Old experiences are automatically removed when capacity is reached
/// - **No Prioritization**: Unlike prioritized replay, doesn't favor "important" experiences
///
/// **When to Use:**
/// - Good starting point for most RL algorithms
/// - Works well when all experiences are roughly equally valuable
/// - Simpler and faster than prioritized variants
/// </para>
/// </remarks>
public class UniformReplayBuffer<T, TState, TAction> : IReplayBuffer<T, TState, TAction>, IReplayBufferState<T, TState, TAction>
{
    private readonly List<Experience<T, TState, TAction>> _buffer;
    private readonly Random _random;
    private readonly bool _sampleWithReplacement;
    private int _position;

    /// <inheritdoc/>
    public int Capacity { get; }

    /// <inheritdoc/>
    public int Count => _buffer.Count;

    internal bool SampleWithReplacement => _sampleWithReplacement;

    /// <summary>
    /// Initializes a new instance with default settings.
    /// </summary>
    private const int DefaultCapacity = 10000;

    public UniformReplayBuffer()
        : this(DefaultCapacity)
    {
    }

    /// <summary>
    /// Initializes a new instance of the UniformReplayBuffer class.
    /// </summary>
    /// <param name="capacity">Maximum number of experiences to store.</param>
    /// <param name="seed">Optional random seed for reproducibility.</param>
    /// <remarks>
    /// <b>For Beginners:</b> Capacity determines how many experiences the buffer remembers.
    /// Larger buffers have more diverse experiences but use more memory.
    /// Common values: 10,000 for simple problems, 100,000-1,000,000 for complex ones.
    /// </remarks>
    /// <param name="sampleWithReplacement">
    /// Whether one batch may hold the same experience more than once, as in the DQN, DDPG, TD3 and SAC authors' code.
    /// False draws distinct experiences.
    /// </param>
    public UniformReplayBuffer(int capacity, int? seed = null, bool sampleWithReplacement = false)
    {
        if (capacity <= 0)
            throw new ArgumentException("Capacity must be positive", nameof(capacity));

        Capacity = capacity;
        _buffer = new List<Experience<T, TState, TAction>>(Math.Min(capacity, 1024));
        _sampleWithReplacement = sampleWithReplacement;
        _random = seed.HasValue ? RandomHelper.CreateSeededRandom(seed.Value) : RandomHelper.CreateSecureRandom();
        _position = 0;
    }

    /// <inheritdoc/>
    public void Add(Experience<T, TState, TAction> experience)
    {
        if (_buffer.Count < Capacity)
        {
            _buffer.Add(experience);
        }
        else
        {
            // Circular buffer - overwrite oldest experience
            _buffer[_position] = experience;
            _position = (_position + 1) % Capacity;
        }
    }

    /// <inheritdoc/>
    public List<Experience<T, TState, TAction>> Sample(int batchSize)
    {
        if (!CanSample(batchSize))
            throw new InvalidOperationException($"Cannot sample {batchSize} experiences. Buffer only contains {Count} experiences.");

        int count = _buffer.Count;
        var batch = new List<Experience<T, TState, TAction>>(batchSize);
        if (_sampleWithReplacement)
        {
            for (int i = 0; i < batchSize; i++)
                batch.Add(_buffer[_random.Next(count)]);
            return batch;
        }

#if NETFRAMEWORK || NETSTANDARD2_0
        var seen = new HashSet<int>();
#else
        var seen = new HashSet<int>(batchSize);
#endif
        while (seen.Count < batchSize)
        {
            int idx = _random.Next(count);
            if (seen.Add(idx))
                batch.Add(_buffer[idx]);
        }

        return batch;
    }

    int IReplayBufferState<T, TState, TAction>.Cursor => _position;

    IReadOnlyList<Experience<T, TState, TAction>> IReplayBufferState<T, TState, TAction>.Entries => _buffer;

    Random IReplayBufferState<T, TState, TAction>.Random => _random;

    void IReplayBufferState<T, TState, TAction>.Restore(IEnumerable<Experience<T, TState, TAction>> entries, int cursor)
    {
        Clear();
        _buffer.AddRange(entries);
        _position = cursor;
    }

    /// <summary>
    /// Samples a batch of experiences with their buffer indices.
    /// </summary>
    /// <param name="batchSize">Number of experiences to sample.</param>
    /// <returns>A tuple containing the list of sampled experiences and their corresponding buffer indices.</returns>
    /// <remarks>
    /// <para>
    /// This method is useful for multi-agent scenarios where additional per-agent data is stored
    /// separately and needs to be retrieved using the buffer index.
    /// </para>
    /// <para><b>For Beginners:</b> Sometimes you need to know where in the buffer each sampled
    /// experience came from. This method returns both the experiences and their positions,
    /// which is useful for advanced techniques like updating priorities in prioritized replay.
    /// </para>
    /// </remarks>
    public (List<Experience<T, TState, TAction>> Experiences, List<int> Indices) SampleWithIndices(int batchSize)
    {
        if (!CanSample(batchSize))
            throw new InvalidOperationException($"Cannot sample {batchSize} experiences. Buffer only contains {Count} experiences.");

        int count = _buffer.Count;
        var experiences = new List<Experience<T, TState, TAction>>(batchSize);
        var indices = new List<int>(batchSize);
        if (_sampleWithReplacement)
        {
            for (int i = 0; i < batchSize; i++)
            {
                int idx = _random.Next(count);
                indices.Add(idx);
                experiences.Add(_buffer[idx]);
            }
            return (experiences, indices);
        }

#if NETFRAMEWORK || NETSTANDARD2_0
        var seen = new HashSet<int>();
#else
        var seen = new HashSet<int>(batchSize);
#endif
        while (seen.Count < batchSize)
        {
            int idx = _random.Next(count);
            if (seen.Add(idx))
            {
                indices.Add(idx);
                experiences.Add(_buffer[idx]);
            }
        }

        return (experiences, indices);
    }

    /// <summary>
    /// Samples up to <paramref name="length"/> TEMPORALLY-CONSECUTIVE experiences starting at a random
    /// valid position — the trajectory window MuZero's K-step unroll needs (not independent
    /// transitions). The window is truncated at the first terminal (Done) transition so the unroll
    /// never crosses an episode boundary. Returns fewer than <paramref name="length"/> when the buffer
    /// is smaller than the window or a terminal is hit early.
    /// </summary>
    public List<Experience<T, TState, TAction>> SampleSequence(int length)
    {
        if (length < 1)
            throw new ArgumentOutOfRangeException(nameof(length), "Sequence length must be positive.");

        int count = _buffer.Count;
        var seq = new List<Experience<T, TState, TAction>>();
        if (count == 0) return seq;

        // Pick a random start over the logical (temporal) timeline. When the circular buffer has
        // wrapped (full), the oldest experience is at _position, so logical index l maps to physical
        // (_position + l) % Capacity; otherwise _position == 0 and logical == physical.
        int windowStarts = Math.Max(1, count - length + 1);
        int logicalStart = _random.Next(windowStarts);
        return SequenceFromLogical(logicalStart, length);
    }

    /// <summary>The physical slot the next <see cref="Add"/> writes, so a caller can keep per-slot data.</summary>
    internal int NextWriteSlot => _buffer.Count < Capacity ? _buffer.Count : _position;

    /// <summary>
    /// The window of up to <paramref name="length"/> experiences starting at physical slot
    /// <paramref name="physicalStart"/>, in temporal order, cut at an episode end or at the newest experience.
    /// </summary>
    internal List<Experience<T, TState, TAction>> SequenceFromSlot(int physicalStart, int length)
    {
        if (length < 1)
            throw new ArgumentOutOfRangeException(nameof(length), "Sequence length must be positive.");
        if ((uint)physicalStart >= (uint)_buffer.Count)
            throw new ArgumentOutOfRangeException(nameof(physicalStart), "The slot holds no experience.");

        bool wrapped = _buffer.Count >= Capacity;
        int logicalStart = wrapped ? ((physicalStart - _position + Capacity) % Capacity) : physicalStart;
        return SequenceFromLogical(logicalStart, length);
    }

    private List<Experience<T, TState, TAction>> SequenceFromLogical(int logicalStart, int length)
    {
        int count = _buffer.Count;
        int maxLen = Math.Min(length, Math.Max(0, count - logicalStart));
        var seq = new List<Experience<T, TState, TAction>>(maxLen);
        bool wrapped = count >= Capacity;
        for (int l = 0; l < length && logicalStart + l < count; l++)
        {
            int phys = wrapped ? ((_position + logicalStart + l) % Capacity) : (logicalStart + l);
            var exp = _buffer[phys];
            seq.Add(exp);
            if (exp.Done || exp.Truncated) break; // stop at the episode boundary — do not unroll across it
        }
        return seq;
    }

    /// <inheritdoc/>
    public bool CanSample(int batchSize)
    {
        return _sampleWithReplacement ? _buffer.Count > 0 : _buffer.Count >= batchSize;
    }

    /// <inheritdoc/>
    public void Clear()
    {
        _buffer.Clear();
        _position = 0;
    }
}
