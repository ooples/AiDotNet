using AiDotNet.Pruning;

namespace AiDotNet.NeuralNetworks.Layers;

/// <summary>Structured pruning of a dense layer: its outputs are the channels (the columns of its
/// <c>[inputs, outputs]</c> weights and its biases), and it reads input channels through the rows of its weights.</summary>
public partial class DenseLayer<T> : IChannelPrunableLayer<T>
{
    ChannelPruningRole IChannelPrunableLayer<T>.PruningRole => ChannelPruningRole.Producer;

    int IChannelPrunableLayer<T>.PrunableChannels => _isInitialized && _weights.Rank == 2 ? _weights.Shape[1] : 0;

    int IChannelPrunableLayer<T>.ChannelHeads => 1;

    int IChannelPrunableLayer<T>.ChannelUnit => 1;

    bool IChannelPrunableLayer<T>.ChannelsFirst => false;

    IReadOnlyList<ChannelWeight<T>> IChannelPrunableLayer<T>.ChannelWeights
        => _isInitialized && _weights.Rank == 2 ? new[] { new ChannelWeight<T>(_weights, 1) } : Array.Empty<ChannelWeight<T>>();

    bool IChannelPrunableLayer<T>.ZeroChannelOutputsZero => ChannelSlicing.MapsZeroToZero(ScalarActivation, VectorActivation);

    void IChannelPrunableLayer<T>.ZeroChannels(bool[] keep)
    {
        if (!_isInitialized || _weights.Rank != 2) return;
        if (ChannelSlicing.ZeroInPlace(_weights, 1, keep)) Engine.InvalidatePersistentTensor(_weights);
        if (UseBias && ChannelSlicing.ZeroInPlace(_biases, 0, keep)) Engine.InvalidatePersistentTensor(_biases);
    }

    bool IChannelPrunableLayer<T>.CanSlim => _isInitialized && _weights.Rank == 2 && !LowPrecisionResident;

    void IChannelPrunableLayer<T>.SlimChannels(int[] keep)
    {
        int before = _weights.Shape[1];
        var weights = ChannelSlicing.Keep(_weights, 1, keep);
        ReplaceTrainableParameter(_weights, weights, PersistentTensorRole.Weights);
        _weights = weights;
        if (UseBias)
        {
            var biases = ChannelSlicing.Keep(_biases, 0, keep);
            ReplaceTrainableParameter(_biases, biases, PersistentTensorRole.Biases);
            _biases = biases;
        }
        _outputSize = keep.Length;
        ForgetTrainingState();
        ResizeChannelShapes(before, keep.Length, channelsFirst: false, input: false, output: true);
    }

    bool IChannelPrunableLayer<T>.SlimChangesFunction => false;

    bool IChannelPrunableLayer<T>.CanSlimInputs => _isInitialized && _weights.Rank == 2 && !LowPrecisionResident;

    void IChannelPrunableLayer<T>.SlimInputChannels(int[] keep)
    {
        int before = _weights.Shape[0];
        var weights = ChannelSlicing.Keep(_weights, 0, keep);
        ReplaceTrainableParameter(_weights, weights, PersistentTensorRole.Weights);
        _weights = weights;
        ForgetTrainingState();
        ResizeChannelShapes(before, keep.Length, channelsFirst: false, input: true, output: false);
    }

    /// <summary>Drops gradients and momentum sized for the weights before pruning.</summary>
    private void ForgetTrainingState()
    {
        _weightsGradient = null;
        _biasesGradient = null;
        _weightsVelocity = null;
        _biasesVelocity = null;
    }

    void IChannelPrunableLayer<T>.RestoreChannels(IChannelPrunableLayer<T> original)
    {
        var full = (DenseLayer<T>)original;
        var weights = full._weights.Clone();
        ReplaceTrainableParameter(_weights, weights, PersistentTensorRole.Weights);
        _weights = weights;
        if (UseBias)
        {
            var biases = full._biases.Clone();
            ReplaceTrainableParameter(_biases, biases, PersistentTensorRole.Biases);
            _biases = biases;
        }
        _outputSize = full._outputSize;
        ForgetTrainingState();
        RestoreDeclaredShapes(full);
    }
}
