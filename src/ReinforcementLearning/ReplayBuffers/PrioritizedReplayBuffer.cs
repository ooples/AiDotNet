using System;
using System.Collections.Generic;
using System.Linq;

namespace AiDotNet.ReinforcementLearning.ReplayBuffers;

/// <summary>
/// Proportional prioritized experience replay (Schaul et al., 2016, "Prioritized Experience Replay"): transition i is
/// drawn with probability p_i^alpha / sum_k p_k^alpha.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// A batch of k is stratified, as in the paper's appendix B.2.1: the total priority is split into k equal ranges and one
/// transition is drawn from each. A sum tree makes adding, drawing and reweighting O(log n).
/// </para>
/// <para><b>For Beginners:</b> The agent looks more often at the experiences it was most wrong about.</para>
/// </remarks>
public class PrioritizedReplayBuffer<T> : IReplayBuffer<T, Vector<T>, Vector<T>>, IReplayBufferState<T, Vector<T>, Vector<T>>
{
    private const int DefaultCapacity = 10000;

    private readonly List<Experience<T, Vector<T>, Vector<T>>> _buffer;
    private readonly Random _random;

    // Heap-ordered sum and minimum trees over p^alpha; the leaves start at _leaves.
    private double[] _sums;
    private double[] _minimums;
    private int _leaves;
    private int _position;
    private double _maxPriority = 1.0;
    private double _alpha;

    /// <summary>Initializes a buffer of 10,000 experiences.</summary>
    public PrioritizedReplayBuffer()
        : this(DefaultCapacity)
    {
    }

    /// <summary>Initializes a buffer.</summary>
    /// <param name="capacity">The number of experiences kept; the oldest is overwritten.</param>
    /// <param name="seed">The random seed, or null for a random one.</param>
    /// <param name="alpha">How strongly priorities count: 0 is uniform. The paper uses 0.6 for proportional replay.</param>
    public PrioritizedReplayBuffer(int capacity, int? seed = null, double alpha = 0.6)
    {
        if (capacity <= 0) throw new ArgumentOutOfRangeException(nameof(capacity), capacity, "Capacity must be positive.");
        CheckAlpha(alpha);
        Capacity = capacity;
        _alpha = alpha;
        _random = seed.HasValue ? RandomHelper.CreateSeededRandom(seed.Value) : RandomHelper.CreateSecureRandom();
        _buffer = new List<Experience<T, Vector<T>, Vector<T>>>(Math.Min(capacity, 1024));
        _leaves = 1;
        _sums = new double[2];
        _minimums = [double.PositiveInfinity, double.PositiveInfinity];
    }

    /// <inheritdoc/>
    public int Capacity { get; }

    /// <summary>How strongly priorities count at the moment.</summary>
    internal double Alpha => _alpha;

    // New entries inherit the largest priority ever observed, even if that slot was overwritten.
    internal double MaximumPriority => _maxPriority;

    internal void SetAlpha(double alpha)
    {
        if (alpha == _alpha) return;
        CheckAlpha(alpha);
        _alpha = alpha;
        Rebuild();
    }

    /// <inheritdoc/>
    public int Count => _buffer.Count;

    /// <summary>Adds an experience with the highest priority seen so far, so that it is replayed at least once soon.</summary>
    public void Add(Vector<T> state, Vector<T> action, T reward, Vector<T> nextState, bool done)
        => Add(new Experience<T, Vector<T>, Vector<T>>(state.Clone(), action.Clone(), reward, nextState.Clone(), done));

    /// <summary>Adds an experience with the highest priority seen so far, so that it is replayed at least once soon.</summary>
    public void Add(Experience<T, Vector<T>, Vector<T>> experience)
    {
        if (experience is null) throw new ArgumentNullException(nameof(experience));
        int slot = _position;
        if (_buffer.Count < Capacity)
        {
            slot = _buffer.Count;
            _buffer.Add(experience);
            if (_buffer.Count > _leaves) Rebuild();
        }
        else
        {
            _buffer[slot] = experience;
            _position = (_position + 1) % Capacity;
        }

        SetPriority(slot, _maxPriority);
    }

    /// <summary>Draws a batch by priority; the importance weights are only available from the other overload.</summary>
    public List<Experience<T, Vector<T>, Vector<T>>> Sample(int batchSize)
        => DrawSlots(batchSize).Select(slot => _buffer[slot]).ToList();

    /// <summary>Draws a batch by priority together with its slots and importance-sampling weights.</summary>
    /// <param name="batchSize">The number of experiences.</param>
    /// <param name="alpha">How strongly priorities count: 0 is uniform.</param>
    /// <param name="beta">How far the weights correct for the unequal probabilities: 1 corrects fully.</param>
    /// <returns>The experiences, their slots, and the weights (N * P(i))^-beta divided by the largest possible weight.</returns>
    public (List<Experience<T, Vector<T>, Vector<T>>> Batch, List<int> Indices, List<double> Weights) Sample(
        int batchSize, double alpha, double beta)
    {
        SetAlpha(alpha);

        var slots = DrawSlots(batchSize);
        // The largest weight belongs to the least likely transition; N and the total cancel out of the ratio.
        double least = _minimums[1];
        var weights = slots.Select(slot => Math.Pow(_sums[_leaves + slot] / least, -beta)).ToList();
        return (slots.Select(slot => _buffer[slot]).ToList(), slots, weights);
    }

    /// <summary>Sets the priorities of drawn experiences to their new absolute errors plus <paramref name="epsilon"/>.</summary>
    public void UpdatePriorities(List<int> indices, List<double> priorities, double epsilon)
    {
        if (indices is null) throw new ArgumentNullException(nameof(indices));
        if (priorities is null) throw new ArgumentNullException(nameof(priorities));
        if (indices.Count != priorities.Count)
            throw new ArgumentException($"Expected {indices.Count} priorities, got {priorities.Count}.", nameof(priorities));
        for (int i = 0; i < indices.Count; i++)
        {
            double priority = priorities[i] + epsilon;
            if (!(priority > 0.0) || double.IsInfinity(priority))
                throw new ArgumentOutOfRangeException(nameof(priorities), priority, "A priority must be positive and finite.");
            _maxPriority = Math.Max(_maxPriority, priority);
            SetPriority(indices[i], priority);
        }
    }

    /// <inheritdoc/>
    public bool CanSample(int batchSize) => _buffer.Count > 0 && _buffer.Count >= batchSize;

    /// <inheritdoc/>
    public void Clear()
    {
        _buffer.Clear();
        _position = 0;
        _maxPriority = 1.0;
        Rebuild();
    }

    int IReplayBufferState<T, Vector<T>, Vector<T>>.Cursor => _position;

    IReadOnlyList<Experience<T, Vector<T>, Vector<T>>> IReplayBufferState<T, Vector<T>, Vector<T>>.Entries => _buffer;

    Random IReplayBufferState<T, Vector<T>, Vector<T>>.Random => _random;

    void IReplayBufferState<T, Vector<T>, Vector<T>>.Restore(
        IEnumerable<Experience<T, Vector<T>, Vector<T>>> entries, int cursor)
        => Restore(entries, cursor, maximum: null);

    internal void Restore(
        IEnumerable<Experience<T, Vector<T>, Vector<T>>> entries, int cursor, double? maximum)
    {
        var restored = entries.ToList();
        if (restored.Count > Capacity || cursor < 0 || cursor >= Capacity
            || restored.Any(entry => !(entry.Priority > 0.0) || double.IsInfinity(entry.Priority)))
            throw new InvalidDataException("The saved prioritized replay entries or cursor are invalid.");
        double currentMax = restored.Aggregate(1.0, (max, entry) => Math.Max(max, entry.Priority));
        if (maximum is { } saved && (!(saved >= currentMax) || double.IsInfinity(saved)))
            throw new InvalidDataException("The saved maximum replay priority is invalid.");
        Clear();
        _buffer.AddRange(restored);
        _position = cursor;
        _maxPriority = maximum ?? currentMax;
        Rebuild();
    }

    private static void CheckAlpha(double alpha)
    {
        if (!(alpha >= 0.0) || double.IsInfinity(alpha))
            throw new ArgumentOutOfRangeException(nameof(alpha), alpha, "Alpha must be zero or positive.");
    }

    private List<int> DrawSlots(int batchSize)
    {
        if (batchSize <= 0) throw new ArgumentOutOfRangeException(nameof(batchSize), batchSize, "A batch must hold an experience.");
        if (_buffer.Count == 0) throw new InvalidOperationException("The buffer holds no experience to sample.");
        double range = _sums[1] / batchSize;
        return Enumerable.Range(0, batchSize).Select(k => Find((k + _random.NextDouble()) * range)).ToList();
    }

    private int Find(double mass)
    {
        int node = 1;
        while (node < _leaves)
        {
            node *= 2;
            // An empty right branch is never entered, so rounding at the far end still lands on a stored experience.
            if (mass >= _sums[node] && _sums[node + 1] > 0.0)
            {
                mass -= _sums[node];
                node++;
            }
        }

        return node - _leaves;
    }

    private void SetPriority(int slot, double priority)
    {
        _buffer[slot].Priority = priority;
        int node = _leaves + slot;
        _sums[node] = _minimums[node] = Math.Pow(priority, _alpha);
        for (node /= 2; node >= 1; node /= 2) Combine(node);
    }

    private void Combine(int node)
    {
        _sums[node] = _sums[2 * node] + _sums[2 * node + 1];
        _minimums[node] = Math.Min(_minimums[2 * node], _minimums[2 * node + 1]);
    }

    private void Rebuild()
    {
        _leaves = 1;
        while (_leaves < _buffer.Count) _leaves *= 2;
        _sums = new double[2 * _leaves];
        _minimums = Enumerable.Repeat(double.PositiveInfinity, 2 * _leaves).ToArray();
        for (int slot = 0; slot < _buffer.Count; slot++)
            _sums[_leaves + slot] = _minimums[_leaves + slot] = Math.Pow(_buffer[slot].Priority, _alpha);
        for (int node = _leaves - 1; node >= 1; node--) Combine(node);
    }
}
