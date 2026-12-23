using AiDotNet.Pruning;

namespace AiDotNet.NeuralNetworks.Layers;

/// <summary>
/// Structured pruning of a layer normalization over the last axis: one scale and shift per feature. It drops pruned
/// features when the whole width it normalizes is pruned together (the layer making them and the layer reading them lose
/// the same channels). Removing features changes the mean and variance it normalizes by, so they are removed as soon as
/// they are pruned and training adapts, as SlimSAM does; where they cannot be removed they are zeroed.
/// </summary>
public partial class LayerNormalizationLayer<T> : IChannelPrunableLayer<T>
{
    ChannelPruningRole IChannelPrunableLayer<T>.PruningRole => ChannelPruningRole.PerChannel;

    int IChannelPrunableLayer<T>.PrunableChannels => _gamma.Length;

    int IChannelPrunableLayer<T>.ChannelHeads => 1;

    int IChannelPrunableLayer<T>.ChannelUnit => 1;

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

    bool IChannelPrunableLayer<T>.CanSlim => _gamma.Length > 0;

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

    bool IChannelPrunableLayer<T>.SlimChangesFunction => true;

    bool IChannelPrunableLayer<T>.CanSlimInputs => false;

    void IChannelPrunableLayer<T>.SlimInputChannels(int[] keep)
        => throw new NotSupportedException("A layer normalization's features are pruned with the layer that makes them.");

    void IChannelPrunableLayer<T>.RestoreChannels(IChannelPrunableLayer<T> original)
    {
        var full = (LayerNormalizationLayer<T>)original;
        var gamma = full._gamma.Clone();
        var beta = full._beta.Clone();
        ReplaceTrainableParameter(_gamma, gamma, PersistentTensorRole.NormalizationParams);
        ReplaceTrainableParameter(_beta, beta, PersistentTensorRole.NormalizationParams);
        _gamma = gamma;
        _beta = beta;
        _featureSize = full._featureSize;
        _gammaGradient = null;
        _betaGradient = null;
        _gammaVelocity = null;
        _betaVelocity = null;
        RestoreDeclaredShapes(full);
    }
}
