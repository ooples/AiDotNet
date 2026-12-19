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
/// </remarks>
[ElementWiseShape(Note = "The spatial transformer is a residual block; it preserves [B, C, H, W].")]
internal sealed partial class UNetTransformer2DLayer<T> : LayerBase<T>
{
    private readonly int _channels;
    private readonly int _contextDimension;
    private readonly int _headCount;
    private readonly int _depth;

    private readonly GroupNormalizationLayer<T> _norm;
    private readonly DenseLayer<T> _projectionIn;
    private readonly List<TransformerBlock> _blocks;
    private readonly DenseLayer<T> _projectionOut;

    private sealed class TransformerBlock
    {
        public required LayerNormalizationLayer<T> Norm1 { get; init; }
        public required DiffusionAttentionLayer<T> SelfAttention { get; init; }
        public required LayerNormalizationLayer<T> Norm2 { get; init; }
        public required DiffusionAttentionLayer<T> CrossAttention { get; init; }
        public required LayerNormalizationLayer<T> Norm3 { get; init; }
        public required DenseLayer<T> FeedForwardValue { get; init; }
        public required DenseLayer<T> FeedForwardGate { get; init; }
        public required DenseLayer<T> FeedForwardDown { get; init; }

        public IEnumerable<ILayer<T>> Layers()
        {
            yield return Norm1;
            yield return SelfAttention;
            yield return Norm2;
            yield return CrossAttention;
            yield return Norm3;
            yield return FeedForwardValue;
            yield return FeedForwardGate;
            yield return FeedForwardDown;
        }
    }

    /// <summary>The number of transformer blocks (diffusers' <c>transformer_layers_per_block</c>).</summary>
    internal int Depth => _depth;

    /// <inheritdoc />
    public override bool SupportsTraining => true;

    /// <summary>Builds the spatial transformer without allocating its weights.</summary>
    /// <param name="channels">The feature width C.</param>
    /// <param name="contextDimension">The width of the cross-attention context (the text encoder's hidden size).</param>
    /// <param name="headCount">The attention heads; must divide <paramref name="channels"/>.</param>
    /// <param name="depth">The number of transformer blocks.</param>
    internal UNetTransformer2DLayer(int channels, int contextDimension, int headCount, int depth = 1)
        : base([channels, -1, -1], [channels, -1, -1])
    {
        if (channels <= 0) throw new ArgumentOutOfRangeException(nameof(channels));
        if (contextDimension <= 0) throw new ArgumentOutOfRangeException(nameof(contextDimension));
        if (headCount <= 0 || channels % headCount != 0)
            throw new ArgumentException($"The head count {headCount} must divide the {channels} channels.", nameof(headCount));
        if (depth <= 0) throw new ArgumentOutOfRangeException(nameof(depth));

        _channels = channels;
        _contextDimension = contextDimension;
        _headCount = headCount;
        _depth = depth;

        // Transformer2DModel's GroupNorm: 32 groups, eps 1e-6.
        _norm = new GroupNormalizationLayer<T>(DiffusionResBlock<T>.ComputeNumGroups(channels, 32), channels, 1e-6);
        _projectionIn = Linear(channels, channels, new IdentityActivation<T>());
        _blocks = new List<TransformerBlock>(depth);
        int feedForwardWidth = checked(channels * 4);
        for (int i = 0; i < depth; i++)
        {
            _blocks.Add(new TransformerBlock
            {
                Norm1 = new LayerNormalizationLayer<T>(channels),
                SelfAttention = new DiffusionAttentionLayer<T>(channels, channels, headCount),
                Norm2 = new LayerNormalizationLayer<T>(channels),
                CrossAttention = new DiffusionAttentionLayer<T>(channels, contextDimension, headCount),
                Norm3 = new LayerNormalizationLayer<T>(channels),
                // GEGLU: proj(x) splits into a value half and a gate half, value * GELU(gate).
                FeedForwardValue = Linear(channels, feedForwardWidth, new IdentityActivation<T>()),
                FeedForwardGate = Linear(channels, feedForwardWidth, new GELUActivation<T>()),
                FeedForwardDown = Linear(feedForwardWidth, channels, new IdentityActivation<T>()),
            });
        }
        _projectionOut = Linear(channels, channels, new IdentityActivation<T>());

        foreach (var layer in ParameterLayers()) RegisterSubLayer(layer);
    }

    /// <inheritdoc />
    protected override Tensor<T> ForwardTraced(Tensor<T> input) => Forward(input, null);

    /// <summary>Runs the transformer over <paramref name="input"/> [B, C, H, W], attending to <paramref name="context"/>.</summary>
    /// <param name="input">The feature map.</param>
    /// <param name="context">The text context [B, N, D] or [N, D] (shared by the batch), or null to skip cross-attention.</param>
    /// <returns>The feature map, same shape.</returns>
    public Tensor<T> Forward(Tensor<T> input, Tensor<T>? context)
    {
        if (input is null) throw new ArgumentNullException(nameof(input));
        if (input.Rank != 4)
            throw new ArgumentException($"The spatial transformer takes [batch, channels, height, width]; got rank {input.Rank}.", nameof(input));
        if (input.Shape[1] != _channels)
            throw new ArgumentException($"Expected {_channels} channels; got {input.Shape[1]}.", nameof(input));

        int batch = input.Shape[0];
        int height = input.Shape[2];
        int width = input.Shape[3];
        int tokenCount = height * width;
        var contextBatch = context is null ? null : NormalizeContext(context, batch);

        var hidden = _norm.Forward(input);
        var tokens = Engine.Reshape(Engine.TensorPermute(hidden, [0, 2, 3, 1]).Contiguous(), [batch, tokenCount, _channels]);
        tokens = _projectionIn.Forward(tokens);

        foreach (var block in _blocks)
        {
            tokens = Engine.TensorAdd(tokens, block.SelfAttention.Forward(block.Norm1.Forward(tokens)));
            if (contextBatch is not null)
                tokens = Engine.TensorAdd(tokens, block.CrossAttention.Forward(block.Norm2.Forward(tokens), contextBatch));

            var normed = Engine.Reshape(block.Norm3.Forward(tokens), [batch * tokenCount, _channels]);
            var value = block.FeedForwardValue.Forward(normed);
            var gate = block.FeedForwardGate.Forward(normed);
            var feedForward = block.FeedForwardDown.Forward(Engine.TensorMultiply(value, gate));
            tokens = Engine.TensorAdd(tokens, Engine.Reshape(feedForward, [batch, tokenCount, _channels]));
        }

        tokens = _projectionOut.Forward(tokens);
        var bhwc = Engine.Reshape(tokens, [batch, height, width, _channels]);
        var output = Engine.TensorAdd(input, Engine.TensorPermute(bhwc, [0, 3, 1, 2]).Contiguous());
        ResolveShapes([_channels, height, width], [_channels, height, width]);
        return output;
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
        metadata["ContextDimension"] = _contextDimension.ToString(System.Globalization.CultureInfo.InvariantCulture);
        metadata["HeadCount"] = _headCount.ToString(System.Globalization.CultureInfo.InvariantCulture);
        metadata["Depth"] = _depth.ToString(System.Globalization.CultureInfo.InvariantCulture);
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
        if (contextBatch.Shape[2] != _contextDimension)
            throw new ArgumentException(
                $"Expected a context width of {_contextDimension}; got {contextBatch.Shape[2]}.", nameof(context));
        if (contextBatch.Shape[0] == batch) return contextBatch;
        if (contextBatch.Shape[0] != 1)
            throw new ArgumentException(
                $"Expected one shared context or a batch of {batch}; got {contextBatch.Shape[0]}.", nameof(context));
        return Engine.TensorBroadcastTo(contextBatch, [batch, contextBatch.Shape[1], _contextDimension]);
    }

    private IEnumerable<ILayer<T>> ParameterLayers()
    {
        yield return _norm;
        yield return _projectionIn;
        foreach (var block in _blocks)
        {
            foreach (var layer in block.Layers()) yield return layer;
        }
        yield return _projectionOut;
    }
}
