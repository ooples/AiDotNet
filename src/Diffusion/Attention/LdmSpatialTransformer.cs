using AiDotNet.Attributes;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks.Attention;
using AiDotNet.NeuralNetworks.Layers;

namespace AiDotNet.Diffusion.Attention;

/// <summary>
/// The feed-forward network of an LDM transformer block.
/// </summary>
public enum LdmFeedForwardType
{
    /// <summary>GEGLU (Shazeer 2020): <c>Linear(C, 2·mult·C)</c> split into a value and a GELU gate, then
    /// <c>Linear(mult·C, C)</c>. LDM's <c>FeedForward(glu=True)</c> and diffusers' default <c>"geglu"</c>.</summary>
    Geglu,

    /// <summary>GELU MLP: <c>Linear(C, mult·C)</c>, GELU, <c>Linear(mult·C, C)</c> (diffusers <c>"gelu"</c>).</summary>
    Gelu
}

/// <summary>
/// One LDM <c>BasicTransformerBlock</c> (Rombach et al. 2022; diffusers <c>attention.BasicTransformerBlock</c>):
/// <c>x += attn1(norm1(x))</c>, <c>x += attn2(norm2(x), context)</c>, <c>x += ff(norm3(x))</c> on [B, L, C] tokens.
/// </summary>
/// <remarks>
/// Both attentions project query, key and value without bias and the output with bias, which is what
/// <see cref="CrossAttentionLayer{T}"/> holds; self-attention is that layer with the normalized tokens as its context.
/// For C = 320 and a 768-wide context the block has 2,340,160 parameters, as diffusers' SD 1.5 block.
/// </remarks>
/// <typeparam name="T">The numeric type.</typeparam>
[AutoParameters]
[ElementWiseShape]
public partial class LdmTransformerBlock<T> : LayerBase<T>
{
    private readonly int _channels;
    private readonly int _feedForwardHidden;
    private readonly LdmFeedForwardType _feedForward;
    private readonly LayerNormalizationLayer<T> _norm1;
    private readonly CrossAttentionLayer<T> _attn1;
    private readonly LayerNormalizationLayer<T> _norm2;
    private readonly CrossAttentionLayer<T>? _attn2;
    private readonly LayerNormalizationLayer<T> _norm3;
    private readonly DenseLayer<T> _ffIn;
    private readonly DenseLayer<T> _ffOut;

    /// <summary>
    /// Creates the block from its parts, which the owner builds so their shapes are known before any forward.
    /// </summary>
    /// <param name="channels">Token width C.</param>
    /// <param name="feedForwardHidden">The feed-forward hidden width (mult·C); GEGLU's input projection is twice it.</param>
    /// <param name="feedForward">The feed-forward type.</param>
    /// <param name="norm1">LayerNorm before self-attention.</param>
    /// <param name="attn1">Self-attention (context width C).</param>
    /// <param name="norm2">LayerNorm before cross-attention.</param>
    /// <param name="norm3">LayerNorm before the feed-forward.</param>
    /// <param name="ffIn">The feed-forward input projection.</param>
    /// <param name="ffOut">The feed-forward output projection.</param>
    /// <param name="attn2">Cross-attention to the conditioning, or null (default) for an unconditional block.</param>
    public LdmTransformerBlock(
        int channels,
        int feedForwardHidden,
        LdmFeedForwardType feedForward,
        LayerNormalizationLayer<T> norm1,
        CrossAttentionLayer<T> attn1,
        LayerNormalizationLayer<T> norm2,
        LayerNormalizationLayer<T> norm3,
        DenseLayer<T> ffIn,
        DenseLayer<T> ffOut,
        CrossAttentionLayer<T>? attn2 = null)
        : base(new[] { 1, -1, channels }, new[] { 1, -1, channels })
    {
        if (channels <= 0) throw new ArgumentOutOfRangeException(nameof(channels), "Channels must be positive.");
        if (feedForwardHidden <= 0)
            throw new ArgumentOutOfRangeException(nameof(feedForwardHidden), "The feed-forward width must be positive.");
        _channels = channels;
        _feedForwardHidden = feedForwardHidden;
        _feedForward = feedForward;
        _norm1 = norm1 ?? throw new ArgumentNullException(nameof(norm1));
        _attn1 = attn1 ?? throw new ArgumentNullException(nameof(attn1));
        _norm2 = norm2 ?? throw new ArgumentNullException(nameof(norm2));
        _attn2 = attn2;
        _norm3 = norm3 ?? throw new ArgumentNullException(nameof(norm3));
        _ffIn = ffIn ?? throw new ArgumentNullException(nameof(ffIn));
        _ffOut = ffOut ?? throw new ArgumentNullException(nameof(ffOut));
    }

    /// <inheritdoc />
    public override bool SupportsTraining => true;

    /// <summary>Whether the block cross-attends to a conditioning sequence.</summary>
    public bool HasCrossAttention => _attn2 is not null;

    /// <inheritdoc />
    protected override Tensor<T> ForwardTraced(Tensor<T> input) => ForwardWithContext(input, null);

    /// <summary>
    /// Runs the block on [B, L, C] tokens. Without a context the cross-attention is skipped, as the U-Net did for an
    /// unconditional forward.
    /// </summary>
    public Tensor<T> ForwardWithContext(Tensor<T> tokens, Tensor<T>? context)
    {
        if (tokens is null) throw new ArgumentNullException(nameof(tokens));
        var normed = _norm1.Forward(tokens);
        var x = Engine.TensorAdd(tokens, _attn1.Forward(normed, normed));
        if (_attn2 is not null && context is not null)
            x = Engine.TensorAdd(x, _attn2.Forward(_norm2.Forward(x), context));

        var projected = _ffIn.Forward(_norm3.Forward(x));
        Tensor<T> hidden;
        if (_feedForward == LdmFeedForwardType.Geglu)
        {
            int axis = projected.Rank - 1;
            var value = Engine.TensorNarrow(projected, axis, 0, _feedForwardHidden);
            var gate = Engine.GELU(Engine.TensorNarrow(projected, axis, _feedForwardHidden, _feedForwardHidden));
            hidden = Engine.TensorMultiply(value, gate);
        }
        else
        {
            hidden = Engine.GELU(projected);
        }

        return Engine.TensorAdd(x, _ffOut.Forward(hidden));
    }

    /// <inheritdoc />
    public override void ResetState()
    {
        foreach (var sub in GetSubLayers()) sub.ResetState();
    }

    /// <inheritdoc />
    public override void UpdateParameters(T learningRate)
    {
        foreach (var sub in GetSubLayers()) sub.UpdateParameters(learningRate);
    }
}

/// <summary>
/// LDM's <c>SpatialTransformer</c> (diffusers <c>Transformer2DModel</c>): GroupNorm, an input projection to tokens,
/// a stack of <see cref="LdmTransformerBlock{T}"/>, an output projection and a residual, on [B, C, H, W] features.
/// </summary>
/// <remarks>
/// The projections are 1x1 convolutions (SD 1.x, LDM <c>use_linear_in_transformer=False</c>) or linear layers on the
/// tokens (SD 2.x and SDXL, <c>use_linear_projection=True</c>); the two have the same parameter count. For C = 320
/// with one block and a 768-wide context the module has 2,546,240 parameters, as diffusers' SD 1.5
/// <c>down_blocks.0.attentions.0</c>.
/// </remarks>
/// <typeparam name="T">The numeric type.</typeparam>
[AutoParameters]
[ElementWiseShape]
public partial class LdmSpatialTransformer<T> : LayerBase<T>
{
    private readonly int _channels;
    private readonly int _spatialSize;
    private readonly bool _linearProjection;
    private readonly GroupNormalizationLayer<T> _norm;
    private readonly ILayer<T> _projIn;
    private readonly List<LdmTransformerBlock<T>> _blocks;
    private readonly ILayer<T> _projOut;

    /// <summary>
    /// Creates the module from its parts, which the owner builds so their shapes are known before any forward.
    /// </summary>
    /// <param name="channels">Feature channels C (the transformer works at width C).</param>
    /// <param name="spatialSize">The nominal feature-map side, for the declared shapes.</param>
    /// <param name="linearProjection">True for linear token projections, false for 1x1 convolutions.</param>
    /// <param name="norm">The GroupNorm (32 groups, eps 1e-6 in LDM).</param>
    /// <param name="projIn">The input projection: a 1x1 convolution on [B, C, H, W] or a linear layer on tokens.</param>
    /// <param name="blocks">The transformer blocks (depth).</param>
    /// <param name="projOut">The output projection, of the same kind as <paramref name="projIn"/>.</param>
    public LdmSpatialTransformer(
        int channels,
        int spatialSize,
        bool linearProjection,
        GroupNormalizationLayer<T> norm,
        ILayer<T> projIn,
        List<LdmTransformerBlock<T>> blocks,
        ILayer<T> projOut)
        : base(new[] { 1, channels, spatialSize, spatialSize }, new[] { 1, channels, spatialSize, spatialSize })
    {
        if (channels <= 0) throw new ArgumentOutOfRangeException(nameof(channels), "Channels must be positive.");
        _channels = channels;
        _spatialSize = spatialSize;
        _linearProjection = linearProjection;
        _norm = norm ?? throw new ArgumentNullException(nameof(norm));
        _projIn = projIn ?? throw new ArgumentNullException(nameof(projIn));
        _blocks = blocks ?? throw new ArgumentNullException(nameof(blocks));
        if (_blocks.Count == 0) throw new ArgumentException("A spatial transformer needs at least one block.", nameof(blocks));
        _projOut = projOut ?? throw new ArgumentNullException(nameof(projOut));
    }

    /// <inheritdoc />
    public override bool SupportsTraining => true;

    /// <summary>The number of transformer blocks.</summary>
    public int Depth => _blocks.Count;

    /// <summary>The transformer blocks, in order.</summary>
    public IReadOnlyList<LdmTransformerBlock<T>> Blocks => _blocks;

    /// <inheritdoc />
    protected override Tensor<T> ForwardTraced(Tensor<T> input) => ForwardWithContext(input, null);

    /// <summary>
    /// <c>x + proj_out(blocks(proj_in(norm(x)), context))</c> on [B, C, H, W] features.
    /// </summary>
    public Tensor<T> ForwardWithContext(Tensor<T> input, Tensor<T>? context)
    {
        if (input is null) throw new ArgumentNullException(nameof(input));
        if (input.Rank != 4)
            throw new ArgumentException($"Expected [B, C, H, W] features, got rank {input.Rank}.", nameof(input));
        int batch = input.Shape[0], channels = input.Shape[1], height = input.Shape[2], width = input.Shape[3];
        int length = height * width;

        var h = _norm.Forward(input);
        Tensor<T> tokens;
        if (_linearProjection)
        {
            tokens = _projIn.Forward(ToTokens(h, batch, channels, length));
        }
        else
        {
            var projected = _projIn.Forward(h);
            tokens = ToTokens(projected, batch, projected.Shape[1], length);
        }

        foreach (var block in _blocks)
            tokens = block.ForwardWithContext(tokens, context);

        Tensor<T> output;
        if (_linearProjection)
        {
            output = FromTokens(_projOut.Forward(tokens), batch, channels, height, width);
        }
        else
        {
            output = _projOut.Forward(FromTokens(tokens, batch, tokens.Shape[2], height, width));
        }

        return Engine.TensorAdd(input, output);
    }

    private Tensor<T> ToTokens(Tensor<T> x, int batch, int channels, int length) =>
        Engine.Reshape(Engine.TensorPermute(x, new[] { 0, 2, 3, 1 }), new[] { batch, length, channels });

    private Tensor<T> FromTokens(Tensor<T> tokens, int batch, int channels, int height, int width) =>
        Engine.TensorPermute(Engine.Reshape(tokens, new[] { batch, height, width, channels }), new[] { 0, 3, 1, 2 });

    /// <inheritdoc />
    public override void ResetState()
    {
        foreach (var sub in GetSubLayers()) sub.ResetState();
    }

    /// <inheritdoc />
    public override void UpdateParameters(T learningRate)
    {
        foreach (var sub in GetSubLayers()) sub.UpdateParameters(learningRate);
    }
}
