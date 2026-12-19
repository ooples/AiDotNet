using AiDotNet.Interfaces;

namespace AiDotNet.Pruning;

/// <summary>
/// Channels pruned together: the weights that score them, how many to keep at a pruning ratio, and how to prune them
/// (zeroing them during training, removing them physically, or both).
/// </summary>
internal sealed class ChannelGroup<T>
{
    private readonly Func<IReadOnlyList<ChannelWeight<T>>> _weights;
    private readonly Func<double, int> _keepCount;
    private readonly Action<bool[]>? _mask;
    private readonly Action<int[]>? _slim;
    private readonly int _unit;
    private double[]? _importance;

    /// <param name="name">A name for messages.</param>
    /// <param name="channels">The channels the group holds now.</param>
    /// <param name="weights">The weights scoring the channels (read when scoring, so replaced tensors are followed).</param>
    /// <param name="keepCount">The channels to keep at a pruning ratio.</param>
    /// <param name="mask">Zeroes channels during training, or null when the group is only pruned by removal.</param>
    /// <param name="slim">Removes channels physically, or null when the network cannot lose them.</param>
    /// <param name="slimWhenPruned">Whether each pruning removes the channels right away (rather than zeroing them
    /// until training ends).</param>
    /// <param name="unit">How many adjacent underlying channels each group channel stands for (a rotary attention's
    /// dimension pairs); the weights, the mask and the removal see the underlying channels.</param>
    public ChannelGroup(string name, int channels, Func<IReadOnlyList<ChannelWeight<T>>> weights, Func<double, int> keepCount,
        Action<bool[]>? mask, Action<int[]>? slim, bool slimWhenPruned, int unit = 1)
    {
        if (unit < 1) throw new ArgumentOutOfRangeException(nameof(unit), "A channel stands for at least one underlying channel.");
        _unit = unit;
        if (mask is null && (slim is null || !slimWhenPruned))
            throw new ArgumentException($"Channel group {name} can neither be masked nor removed when pruned.", nameof(mask));
        Name = name;
        Channels = channels;
        _weights = weights;
        _keepCount = keepCount;
        _mask = mask;
        _slim = slim;
        SlimWhenPruned = slimWhenPruned;
        Kept = Enumerable.Repeat(true, channels).ToArray();
    }

    public string Name { get; }

    /// <summary>The channels the group holds now (fewer after a removal at pruning time).</summary>
    public int Channels { get; private set; }

    /// <summary>Which channels are still in use (zeroed channels are false).</summary>
    public bool[] Kept { get; private set; }

    public bool SlimWhenPruned { get; }

    public bool CanSlim => _slim is not null;

    /// <summary>The gradient batches added to the Taylor importance since the last pruning.</summary>
    public int ImportanceSamples { get; private set; }

    /// <summary>Adds one step's Taylor importance from the gradients keyed by weight tensor.</summary>
    public void Accumulate(IPruningStrategy<T> strategy, IReadOnlyDictionary<Tensor<T>, Tensor<T>> gradients)
    {
        var total = _importance ??= new double[Channels];
        bool any = false;
        foreach (var weight in _weights())
        {
            if (!gradients.TryGetValue(weight.Weight, out var gradient) || gradient is null) continue;
            var scores = ChannelSlicing.Scores(strategy, weight, gradient, Channels * _unit);
            for (int c = 0; c < scores.Length; c++) total[c / _unit] += scores[c];
            any = true;
        }
        if (any) ImportanceSamples++;
    }

    /// <summary>The importance of each channel: the Taylor importance gathered, or the strategy's score of the weights
    /// as they are now.</summary>
    public double[] Importance(IPruningStrategy<T> strategy, bool taylor)
    {
        if (taylor)
        {
            if (_importance is null || ImportanceSamples == 0)
                throw new InvalidOperationException(
                    $"Taylor importance needs gradients, but no training step published gradients for {Name} before it " +
                    "was pruned. Train for at least StructuredPruningOptions.ImportanceSteps steps, or turn UseTaylorImportance off.");
            return _importance;
        }
        var total = new double[Channels];
        foreach (var weight in _weights())
        {
            var scores = ChannelSlicing.Scores(strategy, weight, null, Channels * _unit);
            for (int c = 0; c < scores.Length; c++) total[c / _unit] += scores[c];
        }
        return total;
    }

    /// <summary>The L2 norm of each channel's weights: how a pruning at completion scores the channels when no gradients
    /// are left to gather Taylor importance from.</summary>
    private double[] MagnitudeImportance()
    {
        var total = new double[Channels];
        foreach (var weight in _weights())
        {
            var scores = ChannelSlicing.MagnitudeScores(weight, Channels * _unit);
            for (int c = 0; c < scores.Length; c++) total[c / _unit] += scores[c];
        }
        return total;
    }

    /// <summary>Prunes to the channels kept at <paramref name="ratio"/>, choosing the most important of those still in
    /// use. Returns whether channels were removed physically.</summary>
    /// <param name="strategy">The strategy scoring the weights.</param>
    /// <param name="taylor">Whether channels are scored by the Taylor importance gathered from training gradients.</param>
    /// <param name="ratio">The pruning ratio.</param>
    /// <param name="completing">Whether this pruning happens when training has ended: Taylor importance then falls back
    /// to the weights' magnitude when none was gathered since the last pruning (no more gradients will come), instead
    /// of failing part-way through the remaining prunings.</param>
    public bool Prune(IPruningStrategy<T> strategy, bool taylor, double ratio, bool completing = false)
    {
        if (Channels == 0) return false;
        var importance = taylor && completing && (_importance is null || ImportanceSamples == 0)
            ? MagnitudeImportance()
            : Importance(strategy, taylor);
        int alive = Kept.Count(k => k);
        int keep = Math.Min(Math.Max(1, _keepCount(ratio)), alive);
        var order = Enumerable.Range(0, Channels).Where(c => Kept[c])
            .OrderByDescending(c => importance[c]).ThenBy(c => c).Take(keep).OrderBy(c => c).ToArray();
        _importance = null;
        ImportanceSamples = 0;
        if (SlimWhenPruned && _slim is not null)
        {
            _slim(Underlying(order));
            Channels = order.Length;
            Kept = Enumerable.Repeat(true, Channels).ToArray();
            return true;
        }
        var kept = new bool[Channels];
        foreach (int c in order) kept[c] = true;
        Kept = kept;
        _mask?.Invoke(Underlying(kept));
        return false;
    }

    private bool[] Underlying(bool[] kept)
        => _unit == 1 ? kept : Enumerable.Range(0, kept.Length * _unit).Select(c => kept[c / _unit]).ToArray();

    private int[] Underlying(int[] kept)
        => _unit == 1 ? kept : kept.SelectMany(c => Enumerable.Range(c * _unit, _unit)).ToArray();

    /// <summary>Zeroes the pruned channels again (an optimizer step moves zeroed weights).</summary>
    public void Remask()
    {
        if (_mask is not null && Kept.Any(k => !k)) _mask(Underlying(Kept));
    }

    /// <summary>Removes the zeroed channels physically, when the network can lose them.</summary>
    public bool SlimZeroed()
    {
        if (_slim is null || SlimWhenPruned || Kept.All(k => k)) return false;
        _slim(Underlying(Enumerable.Range(0, Channels).Where(c => Kept[c]).ToArray()));
        return true;
    }

    /// <summary>Removes the channels <paramref name="kept"/> marks unused (the same group of a copy of the network).</summary>
    public bool SlimZeroed(bool[] kept)
    {
        if (kept.Length != Channels) throw new ArgumentException($"{Name} has {Channels} channels, not {kept.Length}.", nameof(kept));
        Kept = (bool[])kept.Clone();
        return SlimZeroed();
    }

    /// <summary>The usual rounding: keep <c>n − round(n·ratio)</c> channels, a whole multiple of
    /// <paramref name="multiple"/> (rounded down, at least one multiple).</summary>
    public static int KeepAtRatio(int channels, double ratio, int multiple = 1)
    {
        int keep = channels - PruningCounts.ToPrune(channels, ratio);
        if (multiple > 1) keep = Math.Max(multiple, keep - keep % multiple);
        return Math.Max(1, Math.Min(keep, channels));
    }
}
