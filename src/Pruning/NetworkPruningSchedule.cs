using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;

namespace AiDotNet.Pruning;

/// <summary>
/// A network that chooses its own channel groups for each pruning, because its widths are tied together in ways its
/// layer list does not show (SlimSAM's ViT: one embedding width through every block, and per-head widths).
/// </summary>
internal interface IStructuredSlimmingNetwork<T>
{
    /// <summary>The groups pruning <paramref name="pruning"/> (0-based) of <paramref name="prunings"/> prunes.</summary>
    IReadOnlyList<ChannelGroup<T>> PruningGroups(int pruning, int prunings, StructuredPruningOptions options);
}

/// <summary>
/// Structured pruning of one network during training. Attached to the network, it sees every optimizer step and every
/// published gradient: it gathers channel importance over <see cref="StructuredPruningOptions.ImportanceSteps"/> steps,
/// prunes on the schedule, keeps pruned channels at zero, and when training ends removes them physically wherever the
/// network can lose them.
/// </summary>
/// <remarks>
/// <para>The channel groups come from the network itself when it implements
/// <see cref="IStructuredSlimmingNetwork{T}"/>. Otherwise they come from its layers: an attention layer's per-head
/// widths, and, when the layers are the network's literal chain, each dense layer's or convolution's outputs together
/// with the normalizations, activations and dropout that follow it and the next layer that reads them. A chain that
/// ends in that next layer, through layers that keep a zero channel at zero, is removed physically: when training ends,
/// or as soon as it is pruned when removing changes what the rest compute (a layer normalization in the chain, an
/// attention layer's head width). Any other group stays zeroed.</para>
/// </remarks>
internal sealed class NetworkPruningSchedule<T>
{
    private readonly IPruningStrategy<T> _strategy;
    private readonly StructuredPruningOptions _options;
    private NeuralNetworkBase<T>? _network;
    private List<ChannelGroup<T>>? _layerGroups;
    private IReadOnlyList<ChannelGroup<T>>? _networkGroups;
    private int _steps;

    public NetworkPruningSchedule(IPruningStrategy<T> strategy, StructuredPruningOptions options)
    {
        _strategy = strategy ?? throw new ArgumentNullException(nameof(strategy));
        _options = options ?? throw new ArgumentNullException(nameof(options));
    }

    /// <summary>The prunings done so far.</summary>
    public int Prunings { get; private set; }

    /// <summary>Runs when training reaches the last pruning (the builder restarts best-epoch tracking there).</summary>
    public Action? FinalPruningReached { get; set; }

    /// <summary>The optimizer steps seen so far.</summary>
    public int Steps => _steps;

    /// <summary>The groups pruned with zeroed channels (the network's layer groups), for inspection.</summary>
    internal IReadOnlyList<ChannelGroup<T>> LayerGroups => _layerGroups ?? (IReadOnlyList<ChannelGroup<T>>)Array.Empty<ChannelGroup<T>>();

    private int NextPruningStep => _options.ImportanceSteps + Prunings * _options.StepsBetweenPrunings;

    private bool Finished => Prunings >= _options.PruningIterations;

    /// <summary>Starts pruning <paramref name="network"/> as it trains.</summary>
    public void Attach(NeuralNetworkBase<T> network)
    {
        if (network is null) throw new ArgumentNullException(nameof(network));
        if (network.PruningSchedule is not null && !ReferenceEquals(network.PruningSchedule, this))
            throw new InvalidOperationException("The network is already being pruned.");
        _network = network;
        network.PruningSchedule = this;
    }

    /// <summary>Follows the network again from the first step, as a new schedule would.</summary>
    internal void Restart(NeuralNetworkBase<T> network)
    {
        Prunings = 0;
        _steps = 0;
        _layerGroups = null;
        _networkGroups = null;
        Attach(network);
    }

    /// <summary>Stops following the network (idempotent).</summary>
    public void Detach()
    {
        if (_network is not null && ReferenceEquals(_network.PruningSchedule, this)) _network.PruningSchedule = null;
        _network = null;
    }

    /// <summary>Adds a step's gradients to the Taylor importance, during the steps that decide the next pruning.</summary>
    internal void ObserveGradients(NeuralNetworkBase<T> network, IReadOnlyDictionary<Tensor<T>, Tensor<T>> gradients)
    {
        if (!_options.UseTaylorImportance || Finished || _steps < NextPruningStep - _options.ImportanceSteps) return;
        foreach (var group in Groups(network)) group.Accumulate(_strategy, gradients);
    }

    /// <summary>Counts a finished optimizer step, prunes when the schedule says so, and zeroes pruned channels again.</summary>
    internal void AfterOptimizerStep(NeuralNetworkBase<T> network)
    {
        _steps++;
        if (!Finished && _steps >= NextPruningStep)
        {
            Prune(network);
            if (Finished) FinalPruningReached?.Invoke();
        }
        Remask();
    }

    /// <summary>
    /// Ends pruning: the prunings training did not reach happen now (so the network always ends at the target ratio),
    /// zeroed channels are removed wherever the network can lose them, and the schedule detaches.
    /// </summary>
    public void Complete(NeuralNetworkBase<T> network)
    {
        if (network is null) throw new ArgumentNullException(nameof(network));
        try
        {
            // No gradients come after training: a Taylor pruning with no importance gathered since the previous one
            // (every catch-up pruning after the first) scores the channels by their weights' magnitude.
            while (!Finished) Prune(network, completing: true);
            Remask();
            bool slimmed = false;
            foreach (var group in _layerGroups ?? new List<ChannelGroup<T>>()) slimmed |= group.SlimZeroed();
            if (slimmed) network.InvalidateAfterPruning();
        }
        finally
        {
            Detach();
        }
    }

    /// <summary>
    /// Ends pruning on <paramref name="network"/> (see <see cref="Complete(NeuralNetworkBase{T})"/>) and on
    /// <paramref name="snapshot"/>, a copy of it the optimizer kept as its best: the snapshot loses the same zeroed
    /// channels. Returns the pruned snapshot, or null when it cannot be pruned the same way: the last pruning happened
    /// only now (best-epoch tracking restarts after it, so no snapshot is from after it), or its layers differ.
    /// </summary>
    public NeuralNetworkBase<T>? Complete(NeuralNetworkBase<T> network, NeuralNetworkBase<T> snapshot)
    {
        if (snapshot is null) throw new ArgumentNullException(nameof(snapshot));
        bool prunedInTraining = Finished;
        var zeroed = _layerGroups?.Select(group => group.SlimWhenPruned ? null : (bool[])group.Kept.Clone()).ToList();
        Complete(network);
        if (!prunedInTraining) return null;
        // A network that declares its own groups removes them when they are pruned: the snapshot already lost them.
        if (zeroed is null || network is IStructuredSlimmingNetwork<T>) return snapshot;
        var groups = LayerGroupsOf(snapshot, _options);
        if (groups.Count != zeroed.Count) return null;
        for (int i = 0; i < groups.Count; i++)
            if (zeroed[i] is { } kept && groups[i].Channels != kept.Length) return null;
        bool slimmed = false;
        for (int i = 0; i < groups.Count; i++)
            if (zeroed[i] is { } kept) slimmed |= groups[i].SlimZeroed(kept);
        if (slimmed) snapshot.InvalidateAfterPruning();
        return snapshot;
    }

    private void Prune(NeuralNetworkBase<T> network, bool completing = false)
    {
        int pruning = Prunings;
        double ratio = _options.TargetRatio * (pruning + 1) / _options.PruningIterations;
        bool slimmed = false;
        foreach (var group in Groups(network))
            slimmed |= group.Prune(_strategy, _options.UseTaylorImportance, ratio, completing);
        Prunings++;
        _networkGroups = null;
        if (slimmed) network.InvalidateAfterPruning();
    }

    private void Remask()
    {
        if (_layerGroups is null) return;
        foreach (var group in _layerGroups) group.Remask();
    }

    private IReadOnlyList<ChannelGroup<T>> Groups(NeuralNetworkBase<T> network)
    {
        if (network is IStructuredSlimmingNetwork<T> slimming)
            return _networkGroups ??= slimming.PruningGroups(Prunings, _options.PruningIterations, _options);
        return _layerGroups ??= LayerGroupsOf(network, _options);
    }

    /// <summary>The channel groups the layers of <paramref name="network"/> give (see the class remarks).</summary>
    internal static List<ChannelGroup<T>> LayerGroupsOf(NeuralNetworkBase<T> network, StructuredPruningOptions options)
    {
        var groups = new List<ChannelGroup<T>>();
        var layers = network.Layers;
        bool chain = network.IsLiteralLayerChain;
        for (int i = 0; i < layers.Count; i++)
        {
            if (layers[i] is not IChannelPrunableLayer<T> layer || layer.PrunableChannels <= 1) continue;
            if (layer.PruningRole == ChannelPruningRole.SelfContained)
            {
                groups.Add(AttentionGroup(layer, i, options.RoundToHeadCount));
                continue;
            }
            if (layer.PruningRole != ChannelPruningRole.Producer || !chain || !layer.ZeroChannelOutputsZero) continue;

            var through = new List<ILayer<T>>();
            bool exact = layer.CanSlim, reachesOutput = true;
            IChannelPrunableLayer<T>? reader = null;
            for (int j = i + 1; j < layers.Count; j++)
            {
                var next = layers[j];
                if (next is IChannelPrunableLayer<T> { PruningRole: ChannelPruningRole.PerChannel } perChannel)
                {
                    through.Add(next);
                    exact &= perChannel.CanSlim;
                    continue;
                }
                if (next is DropoutLayer<T>
                    || next is ActivationLayer<T> activation && ChannelSlicing.MapsZeroToZero(activation.ScalarActivation, activation.VectorActivation))
                {
                    through.Add(next);
                    continue;
                }
                reachesOutput = false;
                if (next is IChannelPrunableLayer<T> { PruningRole: ChannelPruningRole.Producer } consumer
                    && consumer.CanSlimInputs && consumer.ChannelsFirst == layer.ChannelsFirst)
                    reader = consumer;
                else
                    exact = false;
                break;
            }
            // The network's own outputs are never pruned.
            if (reachesOutput) continue;
            groups.Add(ChainGroup(layer, i, through, exact ? reader : null));
        }
        return groups;
    }

    private static ChannelGroup<T> ChainGroup(IChannelPrunableLayer<T> producer, int index, List<ILayer<T>> through,
        IChannelPrunableLayer<T>? reader)
    {
        int channels = producer.PrunableChannels;
        bool channelsFirst = producer.ChannelsFirst;
        void Mask(bool[] keep)
        {
            producer.ZeroChannels(keep);
            foreach (var layer in through)
                if (layer is IChannelPrunableLayer<T> perChannel) perChannel.ZeroChannels(keep);
        }
        Action<int[]>? slim = null;
        bool slimWhenPruned = false;
        if (reader is not null)
        {
            slim = keep =>
            {
                int before = producer.PrunableChannels;
                producer.SlimChannels(keep);
                foreach (var layer in through)
                {
                    if (layer is IChannelPrunableLayer<T> perChannel) perChannel.SlimChannels(keep);
                    else if (layer is LayerBase<T> passing) passing.ResizeChannelShapes(before, keep.Length, channelsFirst, input: true, output: true);
                }
                reader.SlimInputChannels(keep);
            };
            // A layer normalization between them normalizes over the whole width, so removing channels changes what
            // the rest compute: the chain loses them when they are pruned, and training adapts.
            slimWhenPruned = through.Any(layer => layer is IChannelPrunableLayer<T> { SlimChangesFunction: true });
        }
        return new ChannelGroup<T>($"layer {index} ({producer.GetType().Name}) outputs", channels,
            () => producer.ChannelWeights, ratio => ChannelGroup<T>.KeepAtRatio(channels, ratio), Mask, slim, slimWhenPruned);
    }

    private static ChannelGroup<T> AttentionGroup(IChannelPrunableLayer<T> attention, int index, bool perHead)
    {
        int width = attention.PrunableChannels, heads = Math.Max(1, attention.ChannelHeads);
        // Rounded to the head count, every head keeps the same dimensions: the group is one head's width, and each
        // channel stands for that dimension in every head. Only then can the width be removed (heads stay equal); the
        // attention scale follows the head width, so it is removed as soon as it is pruned.
        // A rotary layer turns pairs of dimensions, so pairs are pruned whole (and its frequency table follows).
        bool grouped = perHead && width % heads == 0;
        int unit = Math.Max(1, attention.ChannelUnit);
        int perHeadWidth = grouped ? width / heads : width;
        if (perHeadWidth % unit != 0) unit = 1;
        int channels = perHeadWidth / unit;
        Action<int[]>? slim = grouped && attention.CanSlim ? attention.SlimChannels : null;
        return new ChannelGroup<T>($"layer {index} ({attention.GetType().Name}) attention width", channels,
            () => attention.ChannelWeights, ratio => ChannelGroup<T>.KeepAtRatio(channels, ratio), attention.ZeroChannels,
            slim, slimWhenPruned: slim is not null, unit);
    }
}
