using AiDotNet.Pruning;

namespace AiDotNet.NeuralNetworks.Layers;

/// <summary>Structured pruning of a convolution: its filters are the channels (the first axis of its
/// <c>[outputs, inputs, k, k]</c> kernels and its biases), and it reads input channels through the second axis. Grouped
/// convolutions are not pruned.</summary>
public partial class ConvolutionalLayer<T> : IChannelPrunableLayer<T>
{
    private bool PrunableKernels => _isInitialized && Groups == 1 && _kernels.Rank == 4;

    ChannelPruningRole IChannelPrunableLayer<T>.PruningRole => ChannelPruningRole.Producer;

    int IChannelPrunableLayer<T>.PrunableChannels => PrunableKernels ? _kernels.Shape[0] : 0;

    int IChannelPrunableLayer<T>.ChannelHeads => 1;

    int IChannelPrunableLayer<T>.ChannelUnit => 1;

    bool IChannelPrunableLayer<T>.ChannelsFirst => true;

    IReadOnlyList<ChannelWeight<T>> IChannelPrunableLayer<T>.ChannelWeights
        => PrunableKernels ? new[] { new ChannelWeight<T>(_kernels, 0) } : Array.Empty<ChannelWeight<T>>();

    bool IChannelPrunableLayer<T>.ZeroChannelOutputsZero => ChannelSlicing.MapsZeroToZero(ScalarActivation, VectorActivation);

    void IChannelPrunableLayer<T>.ZeroChannels(bool[] keep)
    {
        if (!PrunableKernels) return;
        if (ChannelSlicing.ZeroInPlace(_kernels, 0, keep)) Engine.InvalidatePersistentTensor(_kernels);
        if (UseBias && ChannelSlicing.ZeroInPlace(_biases, 0, keep)) Engine.InvalidatePersistentTensor(_biases);
    }

    bool IChannelPrunableLayer<T>.CanSlim => PrunableKernels;

    void IChannelPrunableLayer<T>.SlimChannels(int[] keep)
    {
        int before = _kernels.Shape[0];
        var kernels = ChannelSlicing.Keep(_kernels, 0, keep);
        ReplaceTrainableParameter(_kernels, kernels, PersistentTensorRole.Weights);
        _kernels = kernels;
        if (UseBias)
        {
            var biases = ChannelSlicing.Keep(_biases, 0, keep);
            ReplaceTrainableParameter(_biases, biases, PersistentTensorRole.Biases);
            _biases = biases;
        }
        OutputDepth = keep.Length;
        ForgetTrainingState();
        ResizeChannelShapes(before, keep.Length, channelsFirst: true, input: false, output: true);
    }

    bool IChannelPrunableLayer<T>.SlimChangesFunction => false;

    bool IChannelPrunableLayer<T>.CanSlimInputs => PrunableKernels;

    void IChannelPrunableLayer<T>.SlimInputChannels(int[] keep)
    {
        int before = _kernels.Shape[1];
        var kernels = ChannelSlicing.Keep(_kernels, 1, keep);
        ReplaceTrainableParameter(_kernels, kernels, PersistentTensorRole.Weights);
        _kernels = kernels;
        InputDepth = keep.Length;
        ForgetTrainingState();
        ResizeChannelShapes(before, keep.Length, channelsFirst: true, input: true, output: false);
    }

    /// <summary>Drops gradients and momentum sized for the kernels before pruning.</summary>
    private void ForgetTrainingState()
    {
        _kernelsGradient = null;
        _biasesGradient = null;
        _kernelsVelocity = null;
        _biasesVelocity = null;
    }

    void IChannelPrunableLayer<T>.RestoreChannels(IChannelPrunableLayer<T> original)
    {
        var full = (ConvolutionalLayer<T>)original;
        var kernels = full._kernels.Clone();
        ReplaceTrainableParameter(_kernels, kernels, PersistentTensorRole.Weights);
        _kernels = kernels;
        if (UseBias)
        {
            var biases = full._biases.Clone();
            ReplaceTrainableParameter(_biases, biases, PersistentTensorRole.Biases);
            _biases = biases;
        }
        InputDepth = full.InputDepth;
        OutputDepth = full.OutputDepth;
        ForgetTrainingState();
        RestoreDeclaredShapes(full);
    }
}
