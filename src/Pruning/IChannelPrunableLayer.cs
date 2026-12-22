namespace AiDotNet.Pruning;

/// <summary>How a layer takes part in channel pruning.</summary>
internal enum ChannelPruningRole
{
    /// <summary>The layer makes its channels (a dense layer's outputs, a convolution's filters); the next layer reads them.</summary>
    Producer,

    /// <summary>The layer holds one set of parameters per channel and passes the channels through (a normalization).</summary>
    PerChannel,

    /// <summary>The layer prunes a width that stays inside it (an attention layer's per-head dimensions).</summary>
    SelfContained,
}

/// <summary>A weight tensor scored for channel pruning: index <c>i</c> of <see cref="Axis"/> belongs to channel <c>i</c>.</summary>
internal readonly struct ChannelWeight<T>
{
    public ChannelWeight(Tensor<T> weight, int axis)
    {
        Weight = weight;
        Axis = axis;
    }

    public Tensor<T> Weight { get; }

    public int Axis { get; }
}

/// <summary>
/// The contract a layer implements to be pruned channel by channel: it says which of its weights run over its channels,
/// zeroes pruned channels during training, and physically removes them when the pruning is made permanent.
/// </summary>
internal interface IChannelPrunableLayer<T>
{
    /// <summary>How the layer takes part.</summary>
    ChannelPruningRole PruningRole { get; }

    /// <summary>The channels the layer prunes (0 while its weights are not built yet).</summary>
    int PrunableChannels { get; }

    /// <summary>The attention heads sharing the channels (1 for layers without heads).</summary>
    int ChannelHeads { get; }

    /// <summary>How many adjacent channels are pruned as one (2 for rotary attention, whose rotations each turn a pair
    /// of dimensions; 1 otherwise).</summary>
    int ChannelUnit { get; }

    /// <summary>Whether the channel axis of the layer's activations is the first per-sample axis (convolutions) rather
    /// than the last (dense layers).</summary>
    bool ChannelsFirst { get; }

    /// <summary>The weights whose given axis runs over the channels.</summary>
    IReadOnlyList<ChannelWeight<T>> ChannelWeights { get; }

    /// <summary>Whether a channel whose weights are all zero outputs exactly zero (the layer's activation maps 0 to 0).</summary>
    bool ZeroChannelOutputsZero { get; }

    /// <summary>Zeroes the channels <paramref name="keep"/> marks false. A mask shorter than the channel axis repeats
    /// (channel <c>i</c> follows entry <c>i % keep.Length</c>), which is how heads share one mask.</summary>
    void ZeroChannels(bool[] keep);

    /// <summary>Whether removing zeroed channels leaves the layer computing what it computed with them zeroed.</summary>
    bool CanSlim { get; }

    /// <summary>Whether removing channels changes what the remaining ones compute (a layer normalization's statistics,
    /// an attention layer's scale), so they are removed as soon as they are pruned and training adapts, rather than zeroed
    /// until training ends.</summary>
    bool SlimChangesFunction { get; }

    /// <summary>Keeps only the channels <paramref name="keep"/> lists (ascending), on the output side.</summary>
    void SlimChannels(int[] keep);

    /// <summary>Whether the layer can drop input channels (it reads its input through one weight per input channel).</summary>
    bool CanSlimInputs { get; }

    /// <summary>Keeps only the input channels <paramref name="keep"/> lists (ascending).</summary>
    void SlimInputChannels(int[] keep);

    /// <summary>
    /// Takes back every removed channel, input channels included, with the weights of <paramref name="original"/>: a copy
    /// of this layer made before it was pruned.
    /// </summary>
    void RestoreChannels(IChannelPrunableLayer<T> original);
}
