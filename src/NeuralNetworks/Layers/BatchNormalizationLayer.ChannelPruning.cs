using AiDotNet.Pruning;

namespace AiDotNet.NeuralNetworks.Layers;

/// <summary>Structured pruning of a batch normalization: one scale, shift and pair of running statistics per channel, so
/// removing a channel removes exactly its own parameters. A pruned channel's scale and shift are zeroed, so it outputs
/// zero.</summary>
public partial class BatchNormalizationLayer<T> : IChannelPrunableLayer<T>
{
    ChannelPruningRole IChannelPrunableLayer<T>.PruningRole => ChannelPruningRole.PerChannel;

    int IChannelPrunableLayer<T>.PrunableChannels => _gamma.Length;

    int IChannelPrunableLayer<T>.ChannelHeads => 1;

    int IChannelPrunableLayer<T>.ChannelUnit => 1;

    bool IChannelPrunableLayer<T>.ChannelsFirst => true;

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
        _runningMean = ChannelSlicing.Keep(_runningMean, 0, keep);
        _runningVariance = ChannelSlicing.Keep(_runningVariance, 0, keep);
        RegisterRunningStatisticBuffers();
        _numFeatures = keep.Length;
        _gammaGradient = null;
        _betaGradient = null;
        _gammaVelocity = null;
        _betaVelocity = null;
        ResetState();
        ResizeChannelShapes(before, keep.Length, channelsFirst: true, input: true, output: true);
    }

    bool IChannelPrunableLayer<T>.SlimChangesFunction => false;

    bool IChannelPrunableLayer<T>.CanSlimInputs => false;

    void IChannelPrunableLayer<T>.SlimInputChannels(int[] keep)
        => throw new NotSupportedException("A batch normalization's channels are pruned with the layer that makes them.");

    void IChannelPrunableLayer<T>.RestoreChannels(IChannelPrunableLayer<T> original)
    {
        var full = (BatchNormalizationLayer<T>)original;
        var gamma = full._gamma.Clone();
        var beta = full._beta.Clone();
        ReplaceTrainableParameter(_gamma, gamma, PersistentTensorRole.NormalizationParams);
        ReplaceTrainableParameter(_beta, beta, PersistentTensorRole.NormalizationParams);
        _gamma = gamma;
        _beta = beta;
        _runningMean = full._runningMean.Clone();
        _runningVariance = full._runningVariance.Clone();
        RegisterRunningStatisticBuffers();
        _numFeatures = full._numFeatures;
        _gammaGradient = null;
        _betaGradient = null;
        _gammaVelocity = null;
        _betaVelocity = null;
        ResetState();
        RestoreDeclaredShapes(full);
    }
}
