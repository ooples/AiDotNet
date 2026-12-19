using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Pruning;

namespace AiDotNet.ComputerVision.Segmentation.Foundation;

/// <summary>
/// SlimSAM's alternate slimming of SAM's ViT (Chen et al. 2023, <c>prune_distill_step1.py</c> and <c>step2.py</c>): one
/// pruning narrows the embedding width, which every block shares through its residual stream; the other narrows each
/// block's bottlenecks, the attention width (the same dimensions in every head, so heads stay equal) and the MLP width.
/// Channels are removed physically at each pruning and training goes on with the slimmer network, as the paper's
/// distillation does.
/// </summary>
internal sealed partial class SamViTImageEncoder<T>
{
    private int _originalDim, _originalMlp;

    /// <summary>The embedding, attention and MLP widths now.</summary>
    public (int Embedding, int Attention, int Mlp) Widths
        => (PatchProjection.OutputDepth, Prunable(Blocks[0].Qkv).PrunableChannels / 3, _mlp);

    private static IChannelPrunableLayer<T> Prunable(LayerBase<T> layer) => (IChannelPrunableLayer<T>)layer;

    private static Tensor<T> WeightOf(LayerBase<T> layer)
    {
        var weights = Prunable(layer).ChannelWeights;
        if (weights.Count == 0) throw new InvalidOperationException($"{layer.GetType().Name} has no weights to prune yet.");
        return weights[0].Weight;
    }

    /// <summary>
    /// The groups pruning <paramref name="pruning"/> of <paramref name="prunings"/> narrows. With one pruning it narrows
    /// every width at once; otherwise prunings alternate, the embedding first, each kind reaching an equal share of
    /// <see cref="StructuredPruningOptions.TargetRatio"/> each time. Widths are measured against the encoder's widths at
    /// the first pruning; with <see cref="StructuredPruningOptions.RoundToHeadCount"/> the embedding keeps the attention
    /// width (heads × kept head dimensions) and the MLP a multiple of the head count.
    /// </summary>
    /// <param name="afterSlim">Runs after each removal (the model records its new widths).</param>
    public IReadOnlyList<ChannelGroup<T>> PruningGroups(int pruning, int prunings, StructuredPruningOptions options, Action afterSlim)
    {
        if (_plain)
            throw new NotSupportedException("Structured slimming covers SAM's windowed ViT, not EfficientSAM's plain ViT.");
        if (_originalDim == 0)
        {
            _originalDim = PatchProjection.OutputDepth;
            _originalMlp = _mlp;
        }
        int heads = Configuration.EncoderHeads, headDim = _originalDim / heads;

        bool embedding, bottleneck;
        double ratio;
        if (prunings == 1)
        {
            embedding = bottleneck = true;
            ratio = options.TargetRatio;
        }
        else
        {
            int kind = pruning % 2;
            int ofKind = kind == 0 ? (prunings + 1) / 2 : prunings / 2;
            ratio = options.TargetRatio * (pruning / 2 + 1) / ofKind;
            embedding = kind == 0;
            bottleneck = kind == 1;
        }

        int keptHeadDim = Math.Max(1, headDim - PruningCounts.ToPrune(headDim, ratio));
        var groups = new List<ChannelGroup<T>>();
        if (embedding)
        {
            int keep = options.RoundToHeadCount ? heads * keptHeadDim : ChannelGroup<T>.KeepAtRatio(_originalDim, ratio);
            groups.Add(new ChannelGroup<T>("SAM ViT embedding", PatchProjection.OutputDepth, EmbeddingWeights, _ => keep,
                mask: null, slim: k => { SlimEmbedding(k); afterSlim(); }, slimWhenPruned: true));
        }
        if (bottleneck)
        {
            int keepMlp = ChannelGroup<T>.KeepAtRatio(_originalMlp, ratio, options.RoundToHeadCount ? heads : 1);
            for (int i = 0; i < Blocks.Count; i++)
            {
                var block = Blocks[i];
                int currentHeadDim = Prunable(block.Qkv).PrunableChannels / 3 / heads;
                groups.Add(new ChannelGroup<T>($"SAM ViT block {i} attention", currentHeadDim, () => HeadWeights(block), _ => keptHeadDim,
                    mask: null, slim: k => { SlimHeads(block, k); afterSlim(); }, slimWhenPruned: true));
                groups.Add(new ChannelGroup<T>($"SAM ViT block {i} MLP", Prunable(block.Mlp1).PrunableChannels,
                    () => new[] { new ChannelWeight<T>(WeightOf(block.Mlp1), 1), new ChannelWeight<T>(WeightOf(block.Mlp2), 0) },
                    _ => keepMlp, mask: null, slim: k => { SlimMlp(block, k); afterSlim(); }, slimWhenPruned: true));
            }
        }
        return groups;
    }

    /// <summary>
    /// Narrows a newly built encoder to an <paramref name="embedding"/> width and an <paramref name="attention"/> width
    /// (heads × each head's dimensions), keeping the leading channels: a pruned SlimSAM whose two widths differ is
    /// rebuilt at a shared width covering both and narrowed to each.
    /// </summary>
    public void NarrowTo(int embedding, int attention)
    {
        int heads = Configuration.EncoderHeads;
        if (attention <= 0 || attention % heads != 0)
            throw new ArgumentException($"The attention width {attention} must be a positive multiple of the {heads} heads.", nameof(attention));
        int headDim = attention / heads, width = PatchProjection.OutputDepth;
        if (embedding <= 0 || embedding > width || headDim > Prunable(Blocks[0].Qkv).PrunableChannels / 3 / heads)
            throw new ArgumentException("The encoder is narrowed, not widened.");
        if (headDim < Prunable(Blocks[0].Qkv).PrunableChannels / 3 / heads)
        {
            var keepHead = Enumerable.Range(0, headDim).ToArray();
            foreach (var block in Blocks) SlimHeads(block, keepHead);
        }
        if (embedding < width) SlimEmbedding(Enumerable.Range(0, embedding).ToArray());
    }

    /// <summary>Every weight that reads or writes the embedding width, with the axis that runs over it.</summary>
    private IReadOnlyList<ChannelWeight<T>> EmbeddingWeights()
    {
        var weights = new List<ChannelWeight<T>>
        {
            new(WeightOf(PatchProjection), 0),
            new(PositionTable.Weights, 1),
            new(WeightOf(NeckInput), 1),
        };
        foreach (var block in Blocks)
        {
            weights.Add(new(WeightOf(block.Norm1), 0));
            weights.Add(new(WeightOf(block.Qkv), 0));
            weights.Add(new(WeightOf(block.Projection), 1));
            weights.Add(new(WeightOf(block.Norm2), 0));
            weights.Add(new(WeightOf(block.Mlp1), 0));
            weights.Add(new(WeightOf(block.Mlp2), 1));
        }
        return weights;
    }

    /// <summary>The weights over a block's attention width; index <c>i</c> of each belongs to head dimension
    /// <c>i mod headDim</c>.</summary>
    private static IReadOnlyList<ChannelWeight<T>> HeadWeights(EncoderBlock block)
    {
        var weights = new List<ChannelWeight<T>> { new(WeightOf(block.Qkv), 1), new(WeightOf(block.Projection), 0) };
        if (block.RelativeHeight is not null) weights.Add(new(block.RelativeHeight.Weights, 1));
        if (block.RelativeWidth is not null) weights.Add(new(block.RelativeWidth.Weights, 1));
        return weights;
    }

    private void SlimEmbedding(int[] keep)
    {
        Prunable(PatchProjection).SlimChannels(keep);
        PositionTable.ReplaceOutputs(KeepColumns(PositionTable.Weights, PositionRows, keep));
        foreach (var block in Blocks)
        {
            Prunable(block.Norm1).SlimChannels(keep);
            Prunable(block.Qkv).SlimInputChannels(keep);
            Prunable(block.Projection).SlimChannels(keep);
            Prunable(block.Norm2).SlimChannels(keep);
            Prunable(block.Mlp1).SlimInputChannels(keep);
            Prunable(block.Mlp2).SlimChannels(keep);
        }
        SlimNeckInputs(keep);
        Configuration = Configuration with { EncoderDim = keep.Length };
    }

    /// <summary>A <c>[1, rows·width]</c> table viewed as <c>[rows, width]</c>, keeping the columns <paramref name="keep"/>
    /// lists, as <c>[1, rows·kept]</c>.</summary>
    private static Tensor<T> KeepColumns(Tensor<T> table, int rows, int[] keep)
    {
        int width = table.Length / rows;
        var kept = ChannelSlicing.Keep(ChannelSlicing.FromValues<T>(ChannelSlicing.Values(table), new[] { rows, width }), 1, keep);
        return ChannelSlicing.FromValues<T>(ChannelSlicing.Values(kept), new[] { 1, rows * keep.Length });
    }

    private void SlimHeads(EncoderBlock block, int[] keep)
    {
        int heads = Configuration.EncoderHeads;
        int inner = Prunable(block.Qkv).PrunableChannels / 3, headDim = inner / heads;
        var qkv = new List<int>(3 * heads * keep.Length);
        var projection = new List<int>(heads * keep.Length);
        for (int part = 0; part < 3; part++)
            for (int h = 0; h < heads; h++)
                foreach (int j in keep)
                {
                    qkv.Add(part * inner + h * headDim + j);
                    if (part == 0) projection.Add(h * headDim + j);
                }
        Prunable(block.Qkv).SlimChannels(qkv.ToArray());
        Prunable(block.Projection).SlimInputChannels(projection.ToArray());
        if (block.RelativeHeight is not null)
            block.RelativeHeight.ReplaceOutputs(KeepColumns(block.RelativeHeight.Weights, 2 * block.Span - 1, keep));
        if (block.RelativeWidth is not null)
            block.RelativeWidth.ReplaceOutputs(KeepColumns(block.RelativeWidth.Weights, 2 * block.Span - 1, keep));
    }

    private void SlimMlp(EncoderBlock block, int[] keep)
    {
        Prunable(block.Mlp1).SlimChannels(keep);
        Prunable(block.Mlp2).SlimInputChannels(keep);
        _mlp = keep.Length;
        Configuration = Configuration with { EncoderMlpDim = keep.Length };
    }
}
