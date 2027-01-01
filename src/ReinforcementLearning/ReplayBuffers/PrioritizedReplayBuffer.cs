using System;
using System.Buffers;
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
        Rebuild(_buffer, alpha, _maxPriority);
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
        // A caller may submit the same record more than once. Each slot owns its priority.
        var stored = experience with { Priority = _maxPriority };
        int slot = _buffer.Count < Capacity ? _buffer.Count : _position;
        if (slot == _leaves)
            Rebuild(_buffer, _alpha, _maxPriority, appendMaximum: true);
        else
            SetMass(slot, CheckedMass(_maxPriority, _alpha));

        if (_buffer.Count < Capacity) _buffer.Add(stored);
        else
        {
            _buffer[slot] = stored;
            _position = (_position + 1) % Capacity;
        }
    }

    /// <summary>Draws a batch by priority; the importance weights are only available from the other overload.</summary>
    public List<Experience<T, Vector<T>, Vector<T>>> Sample(int batchSize)
    {
        if (batchSize <= 0) throw new ArgumentOutOfRangeException(nameof(batchSize), batchSize, "A batch must hold an experience.");
        if (_buffer.Count == 0) throw new InvalidOperationException("The buffer holds no experience to sample.");
        double range = _sums[1] / batchSize;
        var batch = new List<Experience<T, Vector<T>, Vector<T>>>(batchSize);
        for (int k = 0; k < batchSize; k++)
        {
            int slot = Find((k + _random.NextDouble()) * range);
            batch.Add(_buffer[slot]);
        }
        return batch;
    }

    /// <summary>Draws a batch by priority together with its slots and importance-sampling weights.</summary>
    /// <param name="batchSize">The number of experiences.</param>
    /// <param name="alpha">How strongly priorities count: 0 is uniform.</param>
    /// <param name="beta">How far the weights correct for the unequal probabilities: 1 corrects fully.</param>
    /// <returns>The experiences, their slots, and the weights (N * P(i))^-beta divided by the largest possible weight.</returns>
    public (List<Experience<T, Vector<T>, Vector<T>>> Batch, List<int> Indices, List<double> Weights) Sample(
        int batchSize, double alpha, double beta)
    {
        SetAlpha(alpha);
        if (batchSize <= 0) throw new ArgumentOutOfRangeException(nameof(batchSize), batchSize, "A batch must hold an experience.");
        if (_buffer.Count == 0) throw new InvalidOperationException("The buffer holds no experience to sample.");

        double range = _sums[1] / batchSize;
        // The largest weight belongs to the least likely transition; N and the total cancel out of the ratio.
        double least = _minimums[1];
        double negBeta = -beta;
        var batch = new List<Experience<T, Vector<T>, Vector<T>>>(batchSize);
        var slots = new List<int>(batchSize);
        var weights = new List<double>(batchSize);
        for (int k = 0; k < batchSize; k++)
        {
            int slot = Find((k + _random.NextDouble()) * range);
            slots.Add(slot);
            batch.Add(_buffer[slot]);
            weights.Add(Math.Pow(_sums[_leaves + slot] / least, negBeta));
        }
        return (batch, slots, weights);
    }

    /// <summary>Sets the priorities of drawn experiences to their new absolute errors plus <paramref name="epsilon"/>.</summary>
    public void UpdatePriorities(List<int> indices, List<double> priorities, double epsilon)
    {
        if (indices is null) throw new ArgumentNullException(nameof(indices));
        if (priorities is null) throw new ArgumentNullException(nameof(priorities));
        int count = indices.Count;
        if (count != priorities.Count)
            throw new ArgumentException($"Expected {count} priorities, got {priorities.Count}.", nameof(priorities));
        if (count == 0) return;

        // Validate all inputs and compute masses up front so a bad later priority cannot leave
        // earlier entries or the historical maximum modified.
        double[] stagedPriorities = ArrayPool<double>.Shared.Rent(count);
        double[] stagedMasses = ArrayPool<double>.Shared.Rent(count);
        try
        {
            int bufferCount = _buffer.Count;
            double maximum = _maxPriority;
            double upperBound = _sums[1];
            for (int i = 0; i < count; i++)
            {
                int slot = indices[i];
                if ((uint)slot >= (uint)bufferCount)
                    throw new ArgumentOutOfRangeException(nameof(indices), slot, "The replay slot is not occupied.");
                double priority = priorities[i] + epsilon;
                if (!(priority > 0.0) || double.IsInfinity(priority))
                    throw new ArgumentOutOfRangeException(nameof(priorities), priority, "A priority must be positive and finite.");
                double mass = CheckedMass(priority, _alpha);
                stagedPriorities[i] = priority;
                stagedMasses[i] = mass;
                maximum = Math.Max(maximum, priority);
                upperBound += mass;
            }

            if (upperBound < double.MaxValue * 0.5)
            {
                // Fast path: root sum is guaranteed finite, so we can apply updates directly in-place
                // without allocating staging dictionaries. Duplicate slots naturally take the last update.
                int leaves = _leaves;
                double[] sums = _sums;
                double[] minimums = _minimums;
                for (int i = 0; i < count; i++)
                {
                    int slot = indices[i];
                    _buffer[slot] = _buffer[slot] with { Priority = stagedPriorities[i] };
                    int leaf = leaves + slot;
                    double mass = stagedMasses[i];
                    sums[leaf] = minimums[leaf] = mass;
                    for (int node = leaf >> 1; node >= 1; node >>= 1)
                    {
                        int left = node << 1;
                        sums[node] = sums[left] + sums[left + 1];
                        minimums[node] = Math.Min(minimums[left], minimums[left + 1]);
                    }
                }
                _maxPriority = maximum;
                return;
            }

            // Rare overflow-guard fallback: stage tree nodes so CheckTotal can throw without mutating state.
            var changes = new Dictionary<int, double>(count);
            var nodes = new Dictionary<int, (double Sum, double Minimum)>();
            (double Sum, double Minimum) Read(int node) =>
                nodes.TryGetValue(node, out var staged) ? staged : (_sums[node], _minimums[node]);

            for (int i = 0; i < count; i++)
            {
                int slot = indices[i];
                double mass = stagedMasses[i];
                changes[slot] = stagedPriorities[i];
                int leaf = _leaves + slot;
                nodes[leaf] = (mass, mass);
                for (int node = leaf / 2; node >= 1; node /= 2)
                {
                    var left = Read(2 * node);
                    var right = Read(2 * node + 1);
                    nodes[node] = (left.Sum + right.Sum, Math.Min(left.Minimum, right.Minimum));
                }
            }
            CheckTotal(nodes[1].Sum);

            foreach (var change in changes) _buffer[change.Key] = _buffer[change.Key] with { Priority = change.Value };
            foreach (var update in nodes)
            {
                _sums[update.Key] = update.Value.Sum;
                _minimums[update.Key] = update.Value.Minimum;
            }
            _maxPriority = maximum;
        }
        finally
        {
            ArrayPool<double>.Shared.Return(stagedPriorities);
            ArrayPool<double>.Shared.Return(stagedMasses);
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
        Rebuild(_buffer, _alpha, _maxPriority);
    }

    int IReplayBufferState<T, Vector<T>, Vector<T>>.Cursor => _position;

    IReadOnlyList<Experience<T, Vector<T>, Vector<T>>> IReplayBufferState<T, Vector<T>, Vector<T>>.Entries => _buffer;

    Random IReplayBufferState<T, Vector<T>, Vector<T>>.Random => _random;

    void IReplayBufferState<T, Vector<T>, Vector<T>>.Restore(
        IEnumerable<Experience<T, Vector<T>, Vector<T>>> entries, int cursor)
        => Restore(entries, cursor, maximum: null);

    internal void Restore(
        IEnumerable<Experience<T, Vector<T>, Vector<T>>> entries, int cursor, double? maximum, double? alpha = null)
    {
        var restored = entries.ToList();
        if (restored.Count > Capacity || cursor < 0 || cursor >= Capacity
            || restored.Any(entry => entry is null || !(entry.Priority > 0.0) || double.IsInfinity(entry.Priority)))
            throw new InvalidDataException("The saved prioritized replay entries or cursor are invalid.");
        double currentMax = restored.Aggregate(1.0, (max, entry) => Math.Max(max, entry.Priority));
        if (maximum is { } saved && (!(saved >= currentMax) || double.IsInfinity(saved)))
            throw new InvalidDataException("The saved maximum replay priority is invalid.");
        try
        {
            Rebuild(restored, alpha ?? _alpha, maximum ?? currentMax);
        }
        catch (ArgumentOutOfRangeException ex)
        {
            throw new InvalidDataException("Invalid saved replay priority mass.", ex);
        }
        _buffer.Clear();
        _buffer.AddRange(restored);
        _position = cursor;
        _maxPriority = maximum ?? currentMax;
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

    private static double CheckedMass(double priority, double alpha)
    {
        double mass = Math.Pow(priority, alpha);
        if (!(mass > 0.0) || double.IsInfinity(mass))
            throw new ArgumentOutOfRangeException(nameof(priority), priority,
                "Priority raised to alpha must be positive and finite.");
        return mass;
    }

    // All leaves have finite, nonnegative mass. An overflow anywhere in the tree reaches its root.
    private static void CheckTotal(double total)
    {
        if (double.IsInfinity(total))
            throw new ArgumentOutOfRangeException("priorities", "The total replay priority mass must be finite.");
    }

    private void SetMass(int slot, double mass)
    {
        int leaf = _leaves + slot;
        double total = mass;
        for (int node = leaf; node > 1; node /= 2) total += _sums[node ^ 1];
        CheckTotal(total);

        _sums[leaf] = _minimums[leaf] = mass;
        for (int node = leaf / 2; node >= 1; node /= 2)
        {
            _sums[node] = _sums[2 * node] + _sums[2 * node + 1];
            _minimums[node] = Math.Min(_minimums[2 * node], _minimums[2 * node + 1]);
        }
    }

    // Stage the replacement off to the side. An invalid exponent or checkpoint must leave the live tree usable.
    private void Rebuild(IReadOnlyList<Experience<T, Vector<T>, Vector<T>>> entries, double alpha,
        double maximum, bool appendMaximum = false)
    {
        CheckAlpha(alpha);
        double maximumMass = CheckedMass(maximum, alpha);
        int count = entries.Count + (appendMaximum ? 1 : 0);
        int leaves = 1;
        while (leaves < count) leaves = checked(leaves * 2);
        var sums = new double[checked(2 * leaves)];
        var minimums = new double[sums.Length];
        for (int i = 0; i < minimums.Length; i++) minimums[i] = double.PositiveInfinity;
        for (int slot = 0; slot < entries.Count; slot++)
            sums[leaves + slot] = minimums[leaves + slot] = CheckedMass(entries[slot].Priority, alpha);
        if (appendMaximum) sums[leaves + entries.Count] = minimums[leaves + entries.Count] = maximumMass;
        for (int node = leaves - 1; node >= 1; node--)
        {
            sums[node] = sums[2 * node] + sums[2 * node + 1];
            minimums[node] = Math.Min(minimums[2 * node], minimums[2 * node + 1]);
        }
        CheckTotal(sums[1]);
        _alpha = alpha;
        _leaves = leaves;
        _sums = sums;
        _minimums = minimums;
    }
}
