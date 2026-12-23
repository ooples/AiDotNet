using AiDotNet.ActivationFunctions;
using AiDotNet.Attributes;
using AiDotNet.Initialization;
using AiDotNet.NeuralNetworks.Layers;

namespace AiDotNet.Diffusion.NoisePredictors;

/// <summary>
/// The spatial transformer at each attention site of the latent-diffusion U-Net (Rombach et al. 2022, LDM's
/// <c>SpatialTransformer</c>; diffusers' <c>Transformer2DModel</c>).
/// </summary>
/// <remarks>
/// <para>
/// <c>x + proj_out(blocks(proj_in(GroupNorm(x))))</c> over the H*W tokens, where each of the <c>depth</c> blocks is
/// diffusers' <c>BasicTransformerBlock</c>: LayerNorm, self-attention, LayerNorm, cross-attention to the text context,
/// LayerNorm, GEGLU feed-forward (width 4C), each with a residual. The attention projections are bias-free except the
/// output projection, as in diffusers' <c>Attention</c>. The token projections are linear maps: Stable Diffusion 1.x
/// stores them as 1x1 convolutions and 2.x/XL as linear layers, which is the same map with the same parameter count.
/// </para>
/// <para>
/// Without a context (an unconditional call) the cross-attention is skipped, as the U-Net skipped its separate
/// cross-attention block before.
/// </para>
/// <para>
/// A site can stack several such transformers, one per context (AudioLDM 2's <c>cross_attention_dim</c> list
/// [None, 768, 1024]), each with its own residual. A context width of 0 is diffusers' <c>None</c>: the
/// cross-attention has the site's own width and attends to the site's tokens, as diffusers' <c>Attention</c> does
/// without <c>encoder_hidden_states</c> (AudioLDM's transformers). The contexts reach the site concatenated along the
/// feature axis in slot order.
/// </para>
/// <para>
/// With <c>onlyCrossAttention</c> (diffusers' <c>only_cross_attention</c>, the Stable Diffusion x4 upscaler's outer
/// levels) each block's first attention also attends to the text context instead of to the site's tokens, so the
/// block holds two cross-attentions.
/// </para>
/// <para>
/// A context width of <see cref="NoCrossAttention"/> leaves the cross-attention and its normalization out of the blocks: a
/// U-Net for image tasks that reads no text.
/// </para>
/// </remarks>
[ElementWiseShape(Note = "The spatial transformer is a residual block; it preserves [B, C, H, W].")]
internal sealed partial class UNetTransformer2DLayer<T> : LayerBase<T>
{
    /// <summary>The context width of a transformer whose blocks have no cross-attention.</summary>
    internal const int NoCrossAttention = -1;

    private readonly int _channels;
    private readonly int[] _contextWidths;
    private readonly int _headCount;
    private readonly int _depth;
    private readonly bool _onlyCrossAttention;
    private readonly List<Tower> _towers;

    private sealed class TransformerBlock
    {
        public required LayerNormalizationLayer<T> Norm1 { get; init; }
        public required DiffusionAttentionLayer<T> SelfAttention { get; init; }
        public LayerNormalizationLayer<T>? Norm2 { get; init; }
        public DiffusionAttentionLayer<T>? CrossAttention { get; init; }
        public required LayerNormalizationLayer<T> Norm3 { get; init; }
        public required DenseLayer<T> FeedForwardValue { get; init; }
        public required DenseLayer<T> FeedForwardGate { get; init; }
        public required DenseLayer<T> FeedForwardDown { get; init; }

        public IEnumerable<ILayer<T>> Layers()
        {
            yield return Norm1;
            yield return SelfAttention;
            if (Norm2 is not null) yield return Norm2;
            if (CrossAttention is not null) yield return CrossAttention;
            yield return Norm3;
            yield return FeedForwardValue;
            yield return FeedForwardGate;
            yield return FeedForwardDown;
        }
    }

    /// <summary>One Transformer2DModel: GroupNorm, proj_in, the blocks, proj_out, around its own residual.</summary>
    private sealed class Tower
    {
        public required int ContextWidth { get; init; }
        public required GroupNormalizationLayer<T> Norm { get; init; }
        public required DenseLayer<T> ProjectionIn { get; init; }
        public required List<TransformerBlock> Blocks { get; init; }
        public required DenseLayer<T> ProjectionOut { get; init; }

        public IEnumerable<ILayer<T>> Layers()
        {
            yield return Norm;
            yield return ProjectionIn;
            foreach (var block in Blocks)
            {
                foreach (var layer in block.Layers()) yield return layer;
            }
            yield return ProjectionOut;
        }
    }

    /// <summary>The number of transformer blocks (diffusers' <c>transformer_layers_per_block</c>).</summary>
    internal int Depth => _depth;

    /// <summary>Every layer except the blocks' self-attentions.</summary>
    internal IEnumerable<ILayer<T>> LayersOutsideSelfAttention()
    {
        var selfAttentions = _towers.SelectMany(tower => tower.Blocks).Select(block => block.SelfAttention).ToList();
        return ParameterLayers().Where(layer => !selfAttentions.Any(attention => ReferenceEquals(attention, layer)));
    }

    /// <inheritdoc />
    public override bool SupportsTraining => true;

    /// <summary>Builds the spatial transformer without allocating its weights.</summary>
    /// <param name="channels">The feature width C.</param>
    /// <param name="contextDimension">The width of the cross-attention context (the text encoder's hidden size).</param>
    /// <param name="headCount">The attention heads; must divide <paramref name="channels"/>.</param>
    /// <param name="depth">The number of transformer blocks.</param>
    /// <param name="onlyCrossAttention">Whether each block's first attention also attends to the context.</param>
    internal UNetTransformer2DLayer(int channels, int contextDimension, int headCount, int depth = 1, bool onlyCrossAttention = false)
        : this(channels, new[] { contextDimension }, headCount, depth, onlyCrossAttention)
    {
        if (contextDimension <= 0) throw new ArgumentOutOfRangeException(nameof(contextDimension));
    }

    /// <summary>Builds a stack of spatial transformers, one per context, without allocating their weights.</summary>
    /// <param name="channels">The feature width C.</param>
    /// <param name="contextWidths">
    /// Each transformer's context width; 0 attends to the site's own tokens. <see cref="NoCrossAttention"/>, on its own, leaves
    /// the cross-attention out.
    /// </param>
    /// <param name="headCount">The attention heads; must divide <paramref name="channels"/>.</param>
    /// <param name="depth">The number of blocks in each transformer.</param>
    /// <param name="onlyCrossAttention">
    /// Whether each block's first attention also attends to the context (diffusers' <c>only_cross_attention</c>).
    /// </param>
    internal UNetTransformer2DLayer(int channels, int[] contextWidths, int headCount, int depth = 1, bool onlyCrossAttention = false)
        : base([channels, -1, -1], [channels, -1, -1])
    {
        if (channels <= 0) throw new ArgumentOutOfRangeException(nameof(channels));
        if (contextWidths is null || contextWidths.Length == 0) throw new ArgumentException("Give at least one context width.", nameof(contextWidths));
        bool crossAttends = !(contextWidths.Length == 1 && contextWidths[0] == NoCrossAttention);
        if (crossAttends && contextWidths.Any(width => width < 0)) throw new ArgumentOutOfRangeException(nameof(contextWidths));
        if (headCount <= 0 || channels % headCount != 0)
            throw new ArgumentException($"The head count {headCount} must divide the {channels} channels.", nameof(headCount));
        if (depth <= 0) throw new ArgumentOutOfRangeException(nameof(depth));

        _channels = channels;
        _contextWidths = (int[])contextWidths.Clone();
        _headCount = headCount;
        _depth = depth;
        _onlyCrossAttention = onlyCrossAttention;

        int feedForwardWidth = checked(channels * 4);
        _towers = new List<Tower>(_contextWidths.Length);
        foreach (int contextWidth in _contextWidths)
        {
            var blocks = new List<TransformerBlock>(depth);
            for (int i = 0; i < depth; i++)
            {
                blocks.Add(new TransformerBlock
                {
                    Norm1 = new LayerNormalizationLayer<T>(channels),
                    SelfAttention = new DiffusionAttentionLayer<T>(
                        channels, onlyCrossAttention && contextWidth > 0 ? contextWidth : channels, headCount),
                    Norm2 = crossAttends ? new LayerNormalizationLayer<T>(channels) : null,
                    CrossAttention = crossAttends
                        ? new DiffusionAttentionLayer<T>(channels, contextWidth == 0 ? channels : contextWidth, headCount) : null,
                    Norm3 = new LayerNormalizationLayer<T>(channels),
                    // GEGLU: proj(x) splits into a value half and a gate half, value * GELU(gate), with the exact GELU.
                    FeedForwardValue = Linear(channels, feedForwardWidth, new IdentityActivation<T>()),
                    FeedForwardGate = Linear(channels, feedForwardWidth, new ExactGELUActivation<T>()),
                    FeedForwardDown = Linear(feedForwardWidth, channels, new IdentityActivation<T>()),
                });
            }
            _towers.Add(new Tower
            {
                ContextWidth = contextWidth,
                // Transformer2DModel's GroupNorm: 32 groups, eps 1e-6.
                Norm = new GroupNormalizationLayer<T>(DiffusionResBlock<T>.ComputeNumGroups(channels, 32), channels, 1e-6),
                ProjectionIn = Linear(channels, channels, new IdentityActivation<T>()),
                Blocks = blocks,
                ProjectionOut = Linear(channels, channels, new IdentityActivation<T>()),
            });
        }

        foreach (var layer in ParameterLayers()) RegisterSubLayer(layer);
    }

    /// <inheritdoc />
    protected override Tensor<T> ForwardTraced(Tensor<T> input) => Forward(input, (Tensor<T>?)null);

    /// <summary>Runs the transformer(s) over <paramref name="input"/> [B, C, H, W], attending to <paramref name="context"/>.</summary>
    /// <param name="input">The feature map.</param>
    /// <param name="context">
    /// The text context [B, N, D] or [N, D] (shared by the batch), or null to skip cross-attention. With several
    /// context slots, D is the sum of their widths (the contexts concatenated in slot order) or one slot's width.
    /// </param>
    /// <returns>The feature map, same shape.</returns>
    public Tensor<T> Forward(Tensor<T> input, Tensor<T>? context)
    {
        if (input is null) throw new ArgumentNullException(nameof(input));
        if (input.Rank != 4)
            throw new ArgumentException($"The spatial transformer takes [batch, channels, height, width]; got rank {input.Rank}.", nameof(input));
        if (input.Shape[1] != _channels)
            throw new ArgumentException($"Expected {_channels} channels; got {input.Shape[1]}.", nameof(input));

        int batch = input.Shape[0];
        if (context is not null && _contextWidths[0] == NoCrossAttention)
            throw new ArgumentException("This transformer has no cross-attention, so it can't read a context.", nameof(context));
        var contextBatch = context is null ? null : NormalizeContext(context, batch);
        int total = _contextWidths.Sum();
        int offset = 0;
        var x = input;
        foreach (var tower in _towers)
        {
            Tensor<T>? towerContext = null;
            if (tower.ContextWidth > 0 && contextBatch is not null)
            {
                int width = contextBatch.Shape[2];
                if (width == total)
                    towerContext = width == tower.ContextWidth ? contextBatch : Engine.TensorNarrow(contextBatch, 2, offset, tower.ContextWidth);
                else if (width == tower.ContextWidth)
                    towerContext = contextBatch;
            }
            x = ForwardTower(tower, x, towerContext);
            offset += tower.ContextWidth;
        }

        ResolveShapes([_channels, input.Shape[2], input.Shape[3]], [_channels, input.Shape[2], input.Shape[3]]);
        return x;
    }

    /// <summary>Runs the stacked transformers, each attending to its own entry of <paramref name="contexts"/>.</summary>
    /// <param name="input">The feature map [B, C, H, W].</param>
    /// <param name="contexts">One context per transformer ([B, N, D] or [N, D], or null to skip its cross-attention).</param>
    public Tensor<T> Forward(Tensor<T> input, IReadOnlyList<Tensor<T>?> contexts)
    {
        if (input is null) throw new ArgumentNullException(nameof(input));
        if (contexts is null) throw new ArgumentNullException(nameof(contexts));
        if (contexts.Count != _towers.Count)
            throw new ArgumentException($"Expected {_towers.Count} contexts; got {contexts.Count}.", nameof(contexts));
        if (input.Rank != 4 || input.Shape[1] != _channels)
            throw new ArgumentException($"Expected [batch, {_channels}, height, width].", nameof(input));

        int batch = input.Shape[0];
        var x = input;
        for (int i = 0; i < _towers.Count; i++)
        {
            var tower = _towers[i];
            var context = contexts[i];
            Tensor<T>? towerContext = null;
            if (tower.ContextWidth > 0 && context is not null)
            {
                towerContext = NormalizeContext(context, batch);
                if (towerContext.Shape[2] != tower.ContextWidth)
                    throw new ArgumentException(
                        $"Context {i} must be {tower.ContextWidth} wide; got {towerContext.Shape[2]}.", nameof(contexts));
            }
            x = ForwardTower(tower, x, towerContext);
        }

        ResolveShapes([_channels, input.Shape[2], input.Shape[3]], [_channels, input.Shape[2], input.Shape[3]]);
        return x;
    }

    /// <summary>
    /// The output of the last transformer block's self-attention (diffusers' <c>transformer_blocks[-1].attn1</c>, after
    /// <c>to_out</c> and before its residual) as tokens [B, H*W, C]: the features DiffCut reads. The layer must hold one
    /// transformer; the rest of the forward pass is skipped.
    /// </summary>
    internal Tensor<T> LastSelfAttention(Tensor<T> input, Tensor<T>? context)
    {
        if (input is null) throw new ArgumentNullException(nameof(input));
        if (_towers.Count != 1)
            throw new InvalidOperationException("The last self-attention is defined for a layer with one transformer.");
        if (input.Rank != 4 || input.Shape[1] != _channels)
            throw new ArgumentException($"Expected [batch, {_channels}, height, width].", nameof(input));
        var tower = _towers[0];
        int batch = input.Shape[0], tokenCount = input.Shape[2] * input.Shape[3];
        var contextBatch = context is null || tower.ContextWidth <= 0 ? null : NormalizeContext(context, batch);
        var hidden = tower.Norm.Forward(input);
        var tokens = Engine.Reshape(Engine.TensorPermute(hidden, [0, 2, 3, 1]).Contiguous(), [batch, tokenCount, _channels]);
        tokens = tower.ProjectionIn.Forward(tokens);
        for (int i = 0; ; i++)
        {
            var block = tower.Blocks[i];
            var attention = block.SelfAttention.Forward(block.Norm1.Forward(tokens));
            if (i == tower.Blocks.Count - 1) return attention;
            tokens = Engine.TensorAdd(tokens, attention);
            tokens = AddCrossAttention(tower, block, tokens, contextBatch);
            var normed = Engine.Reshape(block.Norm3.Forward(tokens), [batch * tokenCount, _channels]);
            var feedForward = block.FeedForwardDown.Forward(Engine.TensorMultiply(block.FeedForwardValue.Forward(normed), block.FeedForwardGate.Forward(normed)));
            tokens = Engine.TensorAdd(tokens, Engine.Reshape(feedForward, [batch, tokenCount, _channels]));
        }
    }

    private Tensor<T> AddCrossAttention(Tower tower, TransformerBlock block, Tensor<T> tokens, Tensor<T>? context)
    {
        if (block.Norm2 is not { } norm || block.CrossAttention is not { } attention) return tokens;
        if (tower.ContextWidth == 0)
        {
            // diffusers' attn2 without encoder_hidden_states attends to its own (normalized) input.
            var normed = norm.Forward(tokens);
            return Engine.TensorAdd(tokens, attention.Forward(normed, normed));
        }
        return context is null ? tokens : Engine.TensorAdd(tokens, attention.Forward(norm.Forward(tokens), context));
    }

    private Tensor<T> ForwardTower(Tower tower, Tensor<T> input, Tensor<T>? context)
    {
        int batch = input.Shape[0];
        int height = input.Shape[2];
        int width = input.Shape[3];
        int tokenCount = height * width;

        var hidden = tower.Norm.Forward(input);
        var tokens = Engine.Reshape(Engine.TensorPermute(hidden, [0, 2, 3, 1]).Contiguous(), [batch, tokenCount, _channels]);
        tokens = tower.ProjectionIn.Forward(tokens);

        foreach (var block in tower.Blocks)
        {
            if (!_onlyCrossAttention || tower.ContextWidth <= 0)
                tokens = Engine.TensorAdd(tokens, block.SelfAttention.Forward(block.Norm1.Forward(tokens)));
            else if (context is not null)
                tokens = Engine.TensorAdd(tokens, block.SelfAttention.Forward(block.Norm1.Forward(tokens), context));
            tokens = AddCrossAttention(tower, block, tokens, context);

            var normed = Engine.Reshape(block.Norm3.Forward(tokens), [batch * tokenCount, _channels]);
            var value = block.FeedForwardValue.Forward(normed);
            var gate = block.FeedForwardGate.Forward(normed);
            var feedForward = block.FeedForwardDown.Forward(Engine.TensorMultiply(value, gate));
            tokens = Engine.TensorAdd(tokens, Engine.Reshape(feedForward, [batch, tokenCount, _channels]));
        }

        tokens = tower.ProjectionOut.Forward(tokens);
        var bhwc = Engine.Reshape(tokens, [batch, height, width, _channels]);
        return Engine.TensorAdd(input, Engine.TensorPermute(bhwc, [0, 3, 1, 2]).Contiguous());
    }

    /// <inheritdoc />
    public override void UpdateParameters(T learningRate)
    {
        foreach (var layer in ParameterLayers()) layer.UpdateParameters(learningRate);
    }

    /// <inheritdoc />
    public override void SetTrainingMode(bool isTraining)
    {
        base.SetTrainingMode(isTraining);
        foreach (var layer in ParameterLayers()) layer.SetTrainingMode(isTraining);
    }

    /// <inheritdoc />
    public override void ResetState()
    {
        foreach (var layer in ParameterLayers()) layer.ResetState();
    }

    internal override Dictionary<string, string> GetMetadata()
    {
        var metadata = base.GetMetadata();
        metadata["Channels"] = _channels.ToString(System.Globalization.CultureInfo.InvariantCulture);
        metadata["ContextDimension"] = string.Join(",", _contextWidths.Select(w => w.ToString(System.Globalization.CultureInfo.InvariantCulture)));
        metadata["HeadCount"] = _headCount.ToString(System.Globalization.CultureInfo.InvariantCulture);
        metadata["Depth"] = _depth.ToString(System.Globalization.CultureInfo.InvariantCulture);
        metadata["OnlyCrossAttention"] = _onlyCrossAttention ? "true" : "false";
        return metadata;
    }

    private static DenseLayer<T> Linear(int inputDimension, int outputDimension, IActivationFunction<T> activation)
    {
        var layer = new DenseLayer<T>(outputDimension, activation, InitializationStrategies<T>.Lazy);
        layer.ResolveShapesOnly([inputDimension]);
        return layer;
    }

    private Tensor<T> NormalizeContext(Tensor<T> context, int batch)
    {
        Tensor<T> contextBatch = context.Rank switch
        {
            2 => Engine.Reshape(context, [1, context.Shape[0], context.Shape[1]]),
            3 => context,
            _ => throw new ArgumentException("The text context must be [N, D] or [B, N, D].", nameof(context))
        };
        int width = contextBatch.Shape[2];
        if (width != _contextWidths.Sum() && !_contextWidths.Contains(width))
            throw new ArgumentException(
                $"Expected a context width of {string.Join(" or ", _contextWidths.Where(w => w > 0).Distinct())}" +
                $"{(_contextWidths.Count(w => w > 0) > 1 ? $" (or {_contextWidths.Sum()} for all of them)" : string.Empty)}; got {width}.",
                nameof(context));
        if (contextBatch.Shape[0] == batch) return contextBatch;
        if (contextBatch.Shape[0] != 1)
            throw new ArgumentException(
                $"Expected one shared context or a batch of {batch}; got {contextBatch.Shape[0]}.", nameof(context));
        return Engine.TensorBroadcastTo(contextBatch, [batch, contextBatch.Shape[1], width]);
    }

    /// <summary>Loads a diffusers <c>Transformer2DModel</c>, whose projections are convolutions or linear layers.</summary>
    internal void LoadTorchWeights(AiDotNet.ModelLoading.TorchTensorSource source, string name)
    {
        if (_towers.Count != 1)
            throw new NotSupportedException("Stacked transformers with contexts of their own have no published layout to load.");
        var tower = _towers[0];
        UNetNoisePredictor<T>.LoadNorm(tower.Norm, _channels, source, $"{name}.norm");
        LoadProjection(tower.ProjectionIn, source, $"{name}.proj_in");
        LoadProjection(tower.ProjectionOut, source, $"{name}.proj_out");
        for (int i = 0; i < tower.Blocks.Count; i++)
        {
            var block = tower.Blocks[i];
            string at = $"{name}.transformer_blocks.{i}";
            UNetNoisePredictor<T>.LoadNorm(block.Norm1, _channels, source, $"{at}.norm1");
            if (block.Norm2 is not null) UNetNoisePredictor<T>.LoadNorm(block.Norm2, _channels, source, $"{at}.norm2");
            UNetNoisePredictor<T>.LoadNorm(block.Norm3, _channels, source, $"{at}.norm3");
            block.SelfAttention.LoadTorchWeights(source, $"{at}.attn1");
            block.CrossAttention?.LoadTorchWeights(source, $"{at}.attn2");
            LoadGatedProjection(block, source, $"{at}.ff.net.0.proj");
            UNetNoisePredictor<T>.Load(block.FeedForwardDown, 4 * _channels, _channels, source, $"{at}.ff.net.2");
        }
    }

    // Stable Diffusion 1.x stores 1x1 convolutions, 2.x and XL linear layers: the same matrix.
    private void LoadProjection(DenseLayer<T> layer, AiDotNet.ModelLoading.TorchTensorSource source, string name)
    {
        bool convolution = source.ShapeOf($"{name}.weight") is { Length: 4 };
        var weights = layer.GetWeights();
        source.CopyTransposedTo($"{name}.weight",
            convolution ? new[] { _channels, _channels, 1, 1 } : new[] { _channels, _channels }, _channels, _channels, weights);
        var biases = layer.GetBiases();
        source.CopyTo($"{name}.bias", new[] { _channels }, biases);
        Engine.InvalidatePersistentTensor(weights);
        Engine.InvalidatePersistentTensor(biases);
    }

    // The published layer is one projection whose first half of outputs are the values and second half the gates.
    [AiDotNet.Attributes.ScalarKernel("Splits a stored matrix into two transposed ones while it is read.")]
    private void LoadGatedProjection(TransformerBlock block, AiDotNet.ModelLoading.TorchTensorSource source, string name)
    {
        int width = 4 * _channels, channels = _channels;
        Tensor<T>[] weights = { block.FeedForwardValue.GetWeights(), block.FeedForwardGate.GetWeights() };
        Tensor<T>[] biases = { block.FeedForwardValue.GetBiases(), block.FeedForwardGate.GetBiases() };
        source.ReadChunks($"{name}.weight", new[] { 2 * width, channels }, (start, values) =>
        {
            for (int k = 0; k < values.Length; k++)
            {
                int index = start + k, output = index / channels;
                weights[output / width].AsWritableSpan()[index % channels * width + output % width] = NumOps.FromDouble(values[k]);
            }
        });
        source.ReadChunks($"{name}.bias", new[] { 2 * width }, (start, values) =>
        {
            for (int k = 0; k < values.Length; k++)
                biases[(start + k) / width].AsWritableSpan()[(start + k) % width] = NumOps.FromDouble(values[k]);
        });
        foreach (var tensor in weights.Concat(biases))
        {
            tensor.IncrementVersion();
            Engine.InvalidatePersistentTensor(tensor);
        }
    }

    private IEnumerable<ILayer<T>> ParameterLayers()
    {
        foreach (var tower in _towers)
        {
            foreach (var layer in tower.Layers()) yield return layer;
        }
    }
}
