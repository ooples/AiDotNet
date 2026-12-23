using AiDotNet.Enums;
using AiDotNet.Pruning;

namespace AiDotNet.NeuralNetworks.Layers;

/// <summary>
/// Structured pruning of multi-head attention's inner (query, key and value) width, separate from its embedding width as
/// in SlimSAM's pruned ViT: dimension <c>j</c> of head <c>h</c> is column <c>h·headDim + j</c> of the query, key and value
/// projections (and their biases) and row <c>h·headDim + j</c> of the output projection. The same dimensions are pruned
/// in every head, so heads stay equal; removing them narrows the projections, and the attention scale follows the new
/// head width. With rotary positions, dimensions are removed in their rotation pairs and the rotary frequency table
/// keeps the remaining pairs' frequencies.
/// </summary>
public partial class MultiHeadAttentionLayer<T> : IChannelPrunableLayer<T>
{
    private bool PrunableProjections => _queryWeights.Rank == 2 && _queryWeights.Length > 0 && _outputWeights.Rank == 2;

    ChannelPruningRole IChannelPrunableLayer<T>.PruningRole => ChannelPruningRole.SelfContained;

    int IChannelPrunableLayer<T>.PrunableChannels => PrunableProjections ? _queryWeights.Shape[1] : 0;

    int IChannelPrunableLayer<T>.ChannelHeads => _headCount;

    int IChannelPrunableLayer<T>.ChannelUnit => _ropeLayer is null ? 1 : 2;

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

    bool IChannelPrunableLayer<T>.CanSlim => PrunableProjections;

    /// <summary>Keeps the head dimensions <paramref name="keep"/> lists (indices within one head) in every head.</summary>
    void IChannelPrunableLayer<T>.SlimChannels(int[] keep)
    {
        int headDim = InnerHeadDimension;
        int[]? pairs = null;
        if (_ropeLayer is not null)
        {
            if (keep.Length % 2 != 0)
                throw new ArgumentException("Rotary attention keeps whole rotation pairs of dimensions.", nameof(keep));
            pairs = new int[keep.Length / 2];
            for (int p = 0; p < pairs.Length; p++)
            {
                if (keep[2 * p] % 2 != 0 || keep[2 * p + 1] != keep[2 * p] + 1)
                    throw new ArgumentException("Rotary attention keeps whole rotation pairs of dimensions.", nameof(keep));
                pairs[p] = keep[2 * p] / 2;
            }
        }
        var inner = new int[_headCount * keep.Length];
        for (int h = 0; h < _headCount; h++)
            for (int j = 0; j < keep.Length; j++)
            {
                if (keep[j] < 0 || keep[j] >= headDim)
                    throw new ArgumentOutOfRangeException(nameof(keep), $"Head dimension {keep[j]} is outside 0..{headDim - 1}.");
                inner[h * keep.Length + j] = h * headDim + keep[j];
            }
        Tensor<T> Slim(Tensor<T> tensor, int axis, PersistentTensorRole role)
        {
            var slimmed = ChannelSlicing.Keep(tensor, axis, inner);
            ReplaceTrainableParameter(tensor, slimmed, role);
            return slimmed;
        }
        _queryWeights = Slim(_queryWeights, 1, PersistentTensorRole.Weights);
        _keyWeights = Slim(_keyWeights, 1, PersistentTensorRole.Weights);
        _valueWeights = Slim(_valueWeights, 1, PersistentTensorRole.Weights);
        _outputWeights = Slim(_outputWeights, 0, PersistentTensorRole.Weights);
        if (pairs is not null) _ropeLayer?.KeepPairs(pairs);
        if (_useQueryBias && _queryBias is { Length: > 0 } queryBias) _queryBias = Slim(queryBias, 0, PersistentTensorRole.Biases);
        if (_useValueBias && _valueBias is { Length: > 0 } valueBias) _valueBias = Slim(valueBias, 0, PersistentTensorRole.Biases);
        ForgetTrainingState();
    }

    void IChannelPrunableLayer<T>.RestoreChannels(IChannelPrunableLayer<T> original)
    {
        var full = (MultiHeadAttentionLayer<T>)original;
        // Attention that was never run holds no projections, so none were narrowed.
        if (!full.PrunableProjections) return;
        Tensor<T> Restore(Tensor<T> pruned, Tensor<T> source, PersistentTensorRole role)
        {
            var restored = source.Clone();
            ReplaceTrainableParameter(pruned, restored, role);
            return restored;
        }
        _queryWeights = Restore(_queryWeights, full._queryWeights, PersistentTensorRole.Weights);
        _keyWeights = Restore(_keyWeights, full._keyWeights, PersistentTensorRole.Weights);
        _valueWeights = Restore(_valueWeights, full._valueWeights, PersistentTensorRole.Weights);
        _outputWeights = Restore(_outputWeights, full._outputWeights, PersistentTensorRole.Weights);
        if (_useQueryBias && _queryBias is { Length: > 0 } queryBias && full._queryBias is { Length: > 0 } fullQueryBias)
            _queryBias = Restore(queryBias, fullQueryBias, PersistentTensorRole.Biases);
        if (_useValueBias && _valueBias is { Length: > 0 } valueBias && full._valueBias is { Length: > 0 } fullValueBias)
            _valueBias = Restore(valueBias, fullValueBias, PersistentTensorRole.Biases);
        if (_ropeLayer?.KeptPairs is not null)
        {
            // A new rotary table turns every pair; the original may itself have been pruned before.
            ConfigurePositionalEncoding(PositionalEncoding, _ropeTheta, _positionalMaxSequenceLength);
            if (full._ropeLayer?.KeptPairs is { } kept) RestoreRotaryKeptPairs(kept);
        }
        ForgetTrainingState();
        RestoreDeclaredShapes(full);
    }

    /// <summary>Drops gradients, momentum and cached projections sized for the width before.</summary>
    private void ForgetTrainingState()
    {
        _queryWeightsGradient = null;
        _keyWeightsGradient = null;
        _valueWeightsGradient = null;
        _outputWeightsGradient = null;
        _queryWeightsVelocity = null;
        _keyWeightsVelocity = null;
        _valueWeightsVelocity = null;
        _outputWeightsVelocity = null;
        _lastProjectedQueries = null;
        _lastProjectedKeys = null;
        _lastProjectedValues = null;
        _lastAttentionContext = null;
    }

    bool IChannelPrunableLayer<T>.SlimChangesFunction => true;

    bool IChannelPrunableLayer<T>.CanSlimInputs => false;

    void IChannelPrunableLayer<T>.SlimInputChannels(int[] keep)
        => throw new NotSupportedException("Multi-head attention reads its whole embedding width.");

    /// <summary>The rotation pairs structured pruning kept, as metadata text (empty while all are kept).</summary>
    internal string RotaryKeptPairsText => _ropeLayer?.KeptPairs is { } kept
        ? string.Join(",", kept.Select(pair => pair.ToString(System.Globalization.CultureInfo.InvariantCulture)))
        : string.Empty;

    /// <summary>Restores the rotation pairs a pruned layer kept, after its rotary encoding is configured again.</summary>
    internal void RestoreRotaryKeptPairs(IReadOnlyList<int> pairs)
    {
        if (_ropeLayer is null)
            throw new InvalidOperationException("Rotation pairs were saved for an attention layer without rotary positions.");
        _ropeLayer.KeepPairs(pairs);
    }

    /// <summary>
    /// Gives <paramref name="clone"/> (rebuilt from this layer's constructor arguments) this layer's positional encoding
    /// and, when structured pruning narrowed this layer's attention width, the same narrowed projections (with the
    /// clone's own fresh weights, which a parameter install then overwrites) and, for rotary positions, the rotation
    /// pairs pruning kept, so the clone has this layer's shapes and rotates the same way.
    /// </summary>
    internal void CopyPositionalEncodingTo(MultiHeadAttentionLayer<T> clone)
    {
        if (clone is null) throw new ArgumentNullException(nameof(clone));
        if (PositionalEncoding != PositionalEncodingType.None || clone.PositionalEncoding != PositionalEncodingType.None)
            clone.ConfigurePositionalEncoding(PositionalEncoding, _ropeTheta, _positionalMaxSequenceLength);
        var kept = _ropeLayer?.KeptPairs;
        int width = InnerHeadDimension;
        bool narrowed = PrunableProjections && width < _headDimension && clone._headCount == _headCount;
        // A clone not yet run allocates its projections at full width on first use: allocate them now to narrow them.
        if (narrowed) clone.EnsureWeightsAllocated();
        if (narrowed && clone.PrunableProjections && width < clone.InnerHeadDimension)
        {
            // An architecture-only clone installs no tensors, so it must be narrowed itself: the rotary encoding
            // checks the queries' head width against the pairs it rotates.
            int[] keep = kept is not null && clone._ropeLayer is not null
                ? kept.SelectMany(pair => new[] { 2 * pair, 2 * pair + 1 }).ToArray()
                : Enumerable.Range(0, width).ToArray();
            ((IChannelPrunableLayer<T>)clone).SlimChannels(keep);
        }
        else if (kept is not null)
        {
            clone.RestoreRotaryKeptPairs(kept);
        }
    }
}
