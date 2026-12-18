using AiDotNet.Pruning;

namespace AiDotNet.NeuralNetworks.Layers;

/// <summary>
/// Structured pruning of a layer normalization over the last axis: one scale and shift per feature. A pruned feature's
/// scale and shift are zeroed, so it outputs zero. Removing features changes the mean and variance the layer normalizes
/// by, so the generic schedule keeps them zeroed rather than removing them; networks that prune and then keep training
/// (SlimSAM) remove them with <see cref="IChannelPrunableLayer{T}.SlimChannels"/>.
/// </summary>
public partial class LayerNormalizationLayer<T> : IChannelPrunableLayer<T>
{
    ChannelPruningRole IChannelPrunableLayer<T>.PruningRole => ChannelPruningRole.PerChannel;

    int IChannelPrunableLayer<T>.PrunableChannels => _gamma.Length;

    int IChannelPrunableLayer<T>.ChannelHeads => 1;

    bool IChannelPrunableLayer<T>.ChannelsFirst => false;

    IReadOnlyList<ChannelWeight<T>> IChannelPrunableLayer<T>.ChannelWeights
        => _gamma.Length > 0 ? new[] { new ChannelWeight<T>(_gamma, 0) } : Array.Empty<ChannelWeight<T>>();

    bool IChannelPrunableLayer<T>.ZeroChannelOutputsZero => true;

    void IChannelPrunableLayer<T>.ZeroChannels(bool[] keep)
    {
        if (_gamma.Length == 0) return;
        if (ChannelSlicing.ZeroInPlace(_gamma, 0, keep)) Engine.InvalidatePersistentTensor(_gamma);
        if (ChannelSlicing.ZeroInPlace(_beta, 0, keep)) Engine.InvalidatePersistentTensor(_beta);
    }

    bool IChannelPrunableLayer<T>.CanSlim => false;

    void IChannelPrunableLayer<T>.SlimChannels(int[] keep)
    {
        int before = _gamma.Length;
        var gamma = ChannelSlicing.Keep(_gamma, 0, keep);
        var beta = ChannelSlicing.Keep(_beta, 0, keep);
        ReplaceTrainableParameter(_gamma, gamma, PersistentTensorRole.NormalizationParams);
        ReplaceTrainableParameter(_beta, beta, PersistentTensorRole.NormalizationParams);
        _gamma = gamma;
        _beta = beta;
        _featureSize = keep.Length;
        _gammaGradient = null;
        _betaGradient = null;
        _gammaVelocity = null;
        _betaVelocity = null;
        ResizeChannelShapes(before, keep.Length, channelsFirst: false, input: true, output: true);
    }

    bool IChannelPrunableLayer<T>.CanSlimInputs => false;

    void IChannelPrunableLayer<T>.SlimInputChannels(int[] keep)
        => throw new NotSupportedException("A layer normalization's features are pruned with the layer that makes them.");
}
