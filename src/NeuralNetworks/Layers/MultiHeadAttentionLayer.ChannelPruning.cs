using AiDotNet.Pruning;

namespace AiDotNet.NeuralNetworks.Layers;

/// <summary>
/// Structured pruning of multi-head attention's inner width: dimension <c>j</c> of head <c>h</c> is column
/// <c>h·headDim + j</c> of the query, key and value projections and row <c>h·headDim + j</c> of the output projection.
/// Pruned dimensions are zeroed (the attention scale stays that of the full head width, so the zeroed layer computes
/// what the remaining dimensions alone would at that scale). The width is not removed physically: this layer's
/// projections are square in the embedding width.
/// </summary>
public partial class MultiHeadAttentionLayer<T> : IChannelPrunableLayer<T>
{
    private bool PrunableProjections => _queryWeights.Rank == 2 && _queryWeights.Length > 0 && _outputWeights.Rank == 2;

    ChannelPruningRole IChannelPrunableLayer<T>.PruningRole => ChannelPruningRole.SelfContained;

    int IChannelPrunableLayer<T>.PrunableChannels => PrunableProjections ? _queryWeights.Shape[1] : 0;

    int IChannelPrunableLayer<T>.ChannelHeads => _headCount;

    bool IChannelPrunableLayer<T>.ChannelsFirst => false;

    IReadOnlyList<ChannelWeight<T>> IChannelPrunableLayer<T>.ChannelWeights => PrunableProjections
        ? new[]
        {
            new ChannelWeight<T>(_queryWeights, 1), new ChannelWeight<T>(_keyWeights, 1),
            new ChannelWeight<T>(_valueWeights, 1), new ChannelWeight<T>(_outputWeights, 0),
        }
        : Array.Empty<ChannelWeight<T>>();

    bool IChannelPrunableLayer<T>.ZeroChannelOutputsZero => true;

    void IChannelPrunableLayer<T>.ZeroChannels(bool[] keep)
    {
        if (!PrunableProjections) return;
        void Zero(Tensor<T>? tensor, int axis)
        {
            if (tensor is not null && tensor.Length > 0 && ChannelSlicing.ZeroInPlace(tensor, axis, keep))
                Engine.InvalidatePersistentTensor(tensor);
        }
        Zero(_queryWeights, 1);
        Zero(_keyWeights, 1);
        Zero(_valueWeights, 1);
        Zero(_outputWeights, 0);
        if (_useQueryBias) Zero(_queryBias, 0);
        if (_useValueBias) Zero(_valueBias, 0);
    }

    bool IChannelPrunableLayer<T>.CanSlim => false;

    void IChannelPrunableLayer<T>.SlimChannels(int[] keep)
        => throw new NotSupportedException("Multi-head attention's inner width is pruned by zeroing; its projections stay square.");

    bool IChannelPrunableLayer<T>.CanSlimInputs => false;

    void IChannelPrunableLayer<T>.SlimInputChannels(int[] keep)
        => throw new NotSupportedException("Multi-head attention reads its whole embedding width.");
}
