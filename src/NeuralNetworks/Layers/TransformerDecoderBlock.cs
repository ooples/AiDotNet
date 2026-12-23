using System.Collections.Generic;
using AiDotNet.ActivationFunctions;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Interfaces;

namespace AiDotNet.NeuralNetworks.Layers;

/// <summary>
/// Transformer decoder block: self-attention, attention over the encoder's output, and a position-wise feed-forward
/// network, each with a residual connection and layer normalization before the sublayer or after the sum.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// With <see cref="TransformerNormPlacement.PreNorm"/>:
/// </para>
/// <list type="number">
/// <item>a = x + Dropout(SelfAttention(LayerNorm(x)))</item>
/// <item>b = a + Dropout(CrossAttention(LayerNorm(a), memory))</item>
/// <item>z = b + Dropout(FFN(LayerNorm(b)))</item>
/// </list>
/// <para>
/// With <see cref="TransformerNormPlacement.PostNorm"/> (Vaswani et al. 2017) each sum is normalized instead of each
/// sublayer's input. The memory is the encoder's output. Without one, the second attention reads the decoder's own stream.
/// </para>
/// </remarks>
[LayerCategory(LayerCategory.Attention)]
[LayerTask(LayerTask.SequenceModeling)]
[LayerProperty(IsTrainable = true, HasTrainingMode = true, TestInputShape = "1, 4, 8", TestConstructorArgs = "8, 2, 16, 0.0")]
// SHAPE-PRESERVING. All three sublayers of ForwardCore end in a residual add against the stream they
// were given - `TensorAdd(input, s)`, `TensorAdd(afterSelf, c)`, `TensorAdd(afterCross, ffnReshaped)` -
// and the FFN detour explicitly restores the stream's own dimensions with
// `Engine.Reshape(ffnDownOut, afterCross._shape)`. Matching layouts therefore say everything and the
// generator derives Same(role) per axis.
//
// The ENCODER OUTPUT does not enter this contract, and that is the point rather than an omission.
// This block takes two inputs (ForwardTracedMany), but the cross-attention consumes the encoder side
// as keys/values only: its result is added to the DECODER stream, so the output is sized by the
// decoder stream alone. The encoder sequence length is free to differ and does not reach the output.
[TensorLayout(TensorAxis.Batch, TensorAxis.Time, TensorAxis.Features,
    Direction = TensorLayoutDirection.Input,
    Note = "The decoder stream. A second input, the encoder output, may have a different sequence length and does not size the result.")]
[TensorLayout(TensorAxis.Batch, TensorAxis.Time, TensorAxis.Features,
    Direction = TensorLayoutDirection.Output)]
[AutoParameters]
public partial class TransformerDecoderBlock<T> : LayerBase<T>, IShapeContract
{
    private readonly int _hiddenSize;
    private readonly int _numHeads;
    private readonly int _ffnDim;
    private readonly double _dropoutRate;
    private readonly IActivationFunction<T> _ffnActivation;
    private readonly TransformerNormPlacement _normPlacement;
    private readonly double _layerNormEpsilon;

    // Widened from the concrete MultiHeadAttentionLayer/DenseLayer types so the
    // inference optimizer / LoRA configuration can swap in wrapped implementations
    // (QuantizedAttentionLayer, QuantizedDenseLayer, StandardLoRAAdapter) via the
    // Replace* hooks below. All members used in this class are LayerBase<T> surface.
    // NOTE: _crossAttention intentionally keeps its concrete type and has NO replace
    // hook — its two-input (decoder stream, encoder output) forward contract is
    // satisfied only by MultiHeadAttentionLayer's params-Forward; the layer-level
    // wrappers are single-input by design and would silently break true cross-attention.
    [SubLayerInput("1, _hiddenSize")]
    private LayerBase<T> _selfAttention;
    [SubLayerInput("_hiddenSize")]
    private readonly LayerNormalizationLayer<T> _norm1;
    [SubLayerInput("1, _hiddenSize")]
    private readonly MultiHeadAttentionLayer<T> _crossAttention;
    [SubLayerInput("_hiddenSize")]
    private readonly LayerNormalizationLayer<T> _norm2;
    [SubLayerInput("_hiddenSize")]
    private LayerBase<T> _ffnUp;
    [SubLayerInput("_ffnDim")]
    private LayerBase<T> _ffnDown;
    [SubLayerInput("_hiddenSize")]
    private readonly LayerNormalizationLayer<T> _norm3;
    private readonly DropoutLayer<T>? _selfDropout;
    private readonly DropoutLayer<T>? _crossDropout;
    private readonly DropoutLayer<T>? _ffnDropout;

    /// <inheritdoc />
    public override bool SupportsTraining => true;

    /// <summary>Initialises a transformer decoder block.</summary>
    /// <param name="hiddenSize">Model (input/output) feature dimension.</param>
    /// <param name="numHeads">Number of attention heads. Must divide <paramref name="hiddenSize"/>.</param>
    /// <param name="ffnDim">Inner dimension of the feed-forward network.</param>
    /// <param name="dropoutRate">Dropout probability on each sublayer output (0 disables).</param>
    /// <param name="ffnActivation">The feed-forward inner activation; null uses ReLU (Vaswani 2017). Whisper's
    /// decoder uses GELU.</param>
    /// <param name="normPlacement">Whether each LayerNorm precedes its sublayer (the default) or follows the residual sum.</param>
    /// <param name="layerNormEpsilon">The LayerNorms' variance epsilon.</param>
    public TransformerDecoderBlock(int hiddenSize, int numHeads, int ffnDim, double dropoutRate = 0.0,
        IActivationFunction<T>? ffnActivation = null,
        TransformerNormPlacement normPlacement = TransformerNormPlacement.PreNorm,
        double layerNormEpsilon = NumericalStabilityHelper.LargeEpsilon)
        : base(new[] { hiddenSize }, new[] { hiddenSize })
    {
        if (!(layerNormEpsilon > 0) || double.IsInfinity(layerNormEpsilon))
            throw new ArgumentOutOfRangeException(nameof(layerNormEpsilon), "Must be positive and finite.");
        if (hiddenSize <= 0) throw new ArgumentOutOfRangeException(nameof(hiddenSize));
        if (numHeads <= 0) throw new ArgumentOutOfRangeException(nameof(numHeads));
        if (ffnDim <= 0) throw new ArgumentOutOfRangeException(nameof(ffnDim));

        _hiddenSize = hiddenSize;
        _numHeads = numHeads;
        _ffnDim = ffnDim;
        _dropoutRate = dropoutRate;
        _ffnActivation = ffnActivation ?? new ReLUActivation<T>();
        _normPlacement = normPlacement;
        _layerNormEpsilon = layerNormEpsilon;

        _selfAttention = new MultiHeadAttentionLayer<T>(numHeads, hiddenSize / numHeads, activationFunction: new IdentityActivation<T>());
        _norm1 = new LayerNormalizationLayer<T>(hiddenSize, layerNormEpsilon);
        _crossAttention = new MultiHeadAttentionLayer<T>(numHeads, hiddenSize / numHeads, activationFunction: new IdentityActivation<T>());
        _norm2 = new LayerNormalizationLayer<T>(hiddenSize, layerNormEpsilon);
        _ffnUp = new DenseLayer<T>(ffnDim, _ffnActivation);
        _ffnDown = new DenseLayer<T>(hiddenSize, new IdentityActivation<T>() as IActivationFunction<T>);
        _norm3 = new LayerNormalizationLayer<T>(hiddenSize, layerNormEpsilon);
        if (dropoutRate > 0)
        {
            _selfDropout = new DropoutLayer<T>(dropoutRate);
            _crossDropout = new DropoutLayer<T>(dropoutRate);
            _ffnDropout = new DropoutLayer<T>(dropoutRate);
        }

        RegisterSubLayer(_selfAttention);
        RegisterSubLayer(_norm1);
        RegisterSubLayer(_crossAttention);
        RegisterSubLayer(_norm2);
        RegisterSubLayer(_ffnUp);
        RegisterSubLayer(_ffnDown);
        RegisterSubLayer(_norm3);
        if (_selfDropout is not null) RegisterSubLayer(_selfDropout);
        if (_crossDropout is not null) RegisterSubLayer(_crossDropout);
        if (_ffnDropout is not null) RegisterSubLayer(_ffnDropout);
    }

    /// <summary>Model (feature) dimension — persisted for deserialization.</summary>
    public int HiddenSize => _hiddenSize;
    /// <summary>Number of attention heads — persisted for deserialization.</summary>
    public int NumHeads => _numHeads;
    /// <summary>Feed-forward inner dimension — persisted for deserialization.</summary>
    public int FfnDim => _ffnDim;
    /// <summary>Dropout probability — persisted for deserialization.</summary>
    public double DropoutRate => _dropoutRate;
    /// <summary>Where each LayerNorm sits relative to its residual connection.</summary>
    public TransformerNormPlacement NormPlacement => _normPlacement;
    /// <summary>The LayerNorms' variance epsilon.</summary>
    public double LayerNormEpsilon => _layerNormEpsilon;

    /// <summary>The LayerNorms of the self-attention, the cross-attention and the feed-forward network, for weight import.</summary>
    internal (LayerBase<T> SelfAttention, LayerBase<T> CrossAttention, LayerBase<T> FeedForward) Norms => (_norm1, _norm2, _norm3);

    /// <summary>The block's current self-attention sublayer (replaceable via <see cref="ReplaceSelfAttention"/>).</summary>
    public LayerBase<T> SelfAttentionLayer => _selfAttention;

    /// <summary>
    /// The block's cross-attention sublayer. Read-only: its two-input
    /// (decoder stream, encoder output) forward contract is satisfied only by
    /// <see cref="MultiHeadAttentionLayer{T}"/>, so no replace hook is offered —
    /// the single-input layer wrappers (quantized/LoRA) would silently break
    /// true cross-attention.
    /// </summary>
    public MultiHeadAttentionLayer<T> CrossAttentionLayer => _crossAttention;

    /// <summary>The block's current FFN up-projection (hiddenSize → ffnDim) sublayer.</summary>
    public LayerBase<T> FfnUpLayer => _ffnUp;

    /// <summary>The block's current FFN down-projection (ffnDim → hiddenSize) sublayer.</summary>
    public LayerBase<T> FfnDownLayer => _ffnDown;

    /// <summary>
    /// Swaps the self-attention sublayer (e.g. for a <c>QuantizedAttentionLayer</c> or a
    /// LoRA adapter) — the composite counterpart of replacing <c>model.Layers[i]</c> for
    /// discrete layouts. Keeps the registered-sublayer list (gradient-tape parameter
    /// discovery) consistent. The replacement must consume and produce the same
    /// <c>[..., seq, hiddenSize]</c> shapes.
    /// </summary>
    public void ReplaceSelfAttention(LayerBase<T> replacement)
    {
        if (replacement is null) throw new ArgumentNullException(nameof(replacement));
        UnregisterSubLayer(_selfAttention);
        _selfAttention = replacement;
        RegisterSubLayer(_selfAttention);
    }

    /// <summary>
    /// Swaps the FFN up-projection sublayer. Same consistency contract as
    /// <see cref="ReplaceSelfAttention"/>; must map <c>[N, hiddenSize] → [N, ffnDim]</c>.
    /// </summary>
    public void ReplaceFfnUp(LayerBase<T> replacement)
    {
        if (replacement is null) throw new ArgumentNullException(nameof(replacement));
        UnregisterSubLayer(_ffnUp);
        _ffnUp = replacement;
        RegisterSubLayer(_ffnUp);
    }

    /// <summary>
    /// Swaps the FFN down-projection sublayer. Same consistency contract as
    /// <see cref="ReplaceSelfAttention"/>; must map <c>[N, ffnDim] → [N, hiddenSize]</c>.
    /// </summary>
    public void ReplaceFfnDown(LayerBase<T> replacement)
    {
        if (replacement is null) throw new ArgumentNullException(nameof(replacement));
        UnregisterSubLayer(_ffnDown);
        _ffnDown = replacement;
        RegisterSubLayer(_ffnDown);
    }

    /// <summary>
    /// The forward pass without an encoder's output: the second attention reads the decoder's own stream. An
    /// encoder-decoder calls <see cref="Forward(Tensor{T}, Tensor{T})"/>.
    /// </summary>
    protected override Tensor<T> ForwardTraced(Tensor<T> input) => ForwardCore(input, null, null, null, null);

    /// <summary>
    /// The forward pass over an encoder's output, which gives the second attention its keys and values (Vaswani et al.
    /// 2017, section 3.2.3).
    /// </summary>
    /// <param name="input">The decoder stream <c>[..., seq, hiddenSize]</c>.</param>
    /// <param name="encoderOutput">The encoder stack's output <c>[..., srcSeq, hiddenSize]</c>.</param>
    public Tensor<T> Forward(Tensor<T> input, Tensor<T> encoderOutput) => ForwardCore(input, encoderOutput, null, null, null);

    /// <summary>
    /// The forward pass with key-padding masks, 1 for a real position and 0 for padding: nothing attends to padding.
    /// </summary>
    /// <param name="input">The decoder stream <c>[batch, seq, hiddenSize]</c>.</param>
    /// <param name="encoderOutput">The encoder stack's output <c>[batch, srcSeq, hiddenSize]</c>.</param>
    /// <param name="inputMask">The decoder positions' mask <c>[batch, seq]</c>, or null.</param>
    /// <param name="encoderMask">The encoder positions' mask <c>[batch, srcSeq]</c>, or null.</param>
    /// <param name="scoreBias">
    /// A term added to the scores of both attentions, for a decoder that continues the encoder's own stream, or null.
    /// </param>
    internal Tensor<T> ForwardMasked(Tensor<T> input, Tensor<T>? encoderOutput, Tensor<T>? inputMask, Tensor<T>? encoderMask, Tensor<T>? scoreBias = null) =>
        ForwardCore(input, encoderOutput, inputMask, encoderMask, scoreBias);

    /// <summary>Takes the decoder stream, and optionally the encoder's output after it.</summary>
    protected override Tensor<T> ForwardTracedMany(params Tensor<T>[] inputs)
    {
        if (inputs.Length == 1) return ForwardCore(inputs[0], null, null, null, null);
        if (inputs.Length == 2) return ForwardCore(inputs[0], inputs[1], null, null, null);
        throw new ArgumentException(
            $"TransformerDecoderBlock supports 1 input (decoder-only) or 2 inputs (decoder stream + encoder output); got {inputs.Length}.");
    }

    private Tensor<T> ForwardCore(Tensor<T> input, Tensor<T>? encoderOutput, Tensor<T>? inputMask, Tensor<T>? encoderMask, Tensor<T>? scoreBias) =>
        Connect(input,
            stream => inputMask is null && scoreBias is null ? _selfAttention.Forward(stream)
                : TransformerEncoderBlock<T>.Attend(Masked(_selfAttention), stream, stream, inputMask, scoreBias),
            stream => encoderOutput is null && encoderMask is null && scoreBias is null ? _crossAttention.Forward(stream)
                : TransformerEncoderBlock<T>.Attend(_crossAttention, stream, encoderOutput ?? stream, encoderMask, scoreBias));

    private static MultiHeadAttentionLayer<T> Masked(LayerBase<T> attention) => attention as MultiHeadAttentionLayer<T>
        ?? throw new NotSupportedException($"A key-padding mask needs a MultiHeadAttentionLayer; this block's attention is {attention.GetType().Name}.");

    /// <summary>Whether <see cref="Step"/> can run: its self-attention is one that keeps keys and values.</summary>
    internal bool SupportsSteps => _selfAttention.GetType() == typeof(MultiHeadAttentionLayer<T>) && _crossAttention.SupportsSteps
        && ((MultiHeadAttentionLayer<T>)_selfAttention).SupportsSteps;

    /// <summary>The keys and values of the encoder's output, which stay the same for every step.</summary>
    internal (Tensor<T> Keys, Tensor<T> Values) ReadMemory(Tensor<T> encoderOutput) => _crossAttention.ProjectKeysAndValues(encoderOutput);

    /// <summary>One more position <c>[batch, 1, hiddenSize]</c> of a sequence whose earlier positions are in <paramref name="written"/>.</summary>
    /// <param name="input">The new position.</param>
    /// <param name="written">The self-attention's keys and values so far, null at the first step; receives the new ones too.</param>
    /// <param name="memory">What <see cref="ReadMemory"/> returned.</param>
    /// <param name="encoderMask">The encoder positions' mask, or null.</param>
    internal Tensor<T> Step(Tensor<T> input, ref (Tensor<T> Keys, Tensor<T> Values)? written,
        (Tensor<T> Keys, Tensor<T> Values) memory, Tensor<T>? encoderMask)
    {
        var self = Masked(_selfAttention);
        var all = written;
        var output = Connect(input,
            stream =>
            {
                var (keys, values) = self.ProjectKeysAndValues(stream);
                all = all is { } before
                    ? (Engine.TensorConcatenate(new[] { before.Keys, keys }, 2), Engine.TensorConcatenate(new[] { before.Values, values }, 2))
                    : (keys, values);
                return self.Attend(stream, all.Value, null);
            },
            stream => _crossAttention.Attend(stream, memory, encoderMask));
        written = all;
        return output;
    }

    // The residual connections, norms and dropout around the two attentions and the feed-forward network.
    private Tensor<T> Connect(Tensor<T> input, Func<Tensor<T>, Tensor<T>> selfAttention, Func<Tensor<T>, Tensor<T>> crossAttention)
    {
        bool postNorm = _normPlacement == TransformerNormPlacement.PostNorm;
        Tensor<T> Residual(Tensor<T> stream, LayerNormalizationLayer<T> norm, Func<Tensor<T>, Tensor<T>> sublayer, DropoutLayer<T>? dropout)
        {
            var change = sublayer(postNorm ? stream : norm.Forward(stream));
            if (dropout is not null) change = dropout.Forward(change);
            var sum = Engine.TensorAdd(stream, change);
            return postNorm ? norm.Forward(sum) : sum;
        }

        var afterSelf = Residual(input, _norm1, selfAttention, _selfDropout);
        var afterCross = Residual(afterSelf, _norm2, crossAttention, _crossDropout);
        return Residual(afterCross, _norm3, FeedForward, _ffnDropout);
    }

    // DenseLayer takes [N, features], so the leading axes are flattened around it.
    private Tensor<T> FeedForward(Tensor<T> stream)
    {
        int width = stream.Shape[stream.Shape.Length - 1];
        var rows = Engine.Reshape(stream, new[] { stream.Length / width, width });
        return Engine.Reshape(_ffnDown.Forward(_ffnUp.Forward(rows)), stream._shape);
    }

    /// <summary>
    /// The block itself keeps nothing between calls; it keeps whatever one of its sublayers keeps. A derived block may
    /// keep more, so it counts as keeping a result.
    /// </summary>
    protected internal override bool KeepsResultsBetweenCalls =>
        GetType() != typeof(TransformerDecoderBlock<T>) || new LayerBase<T>?[] { _selfAttention, _norm1, _crossAttention, _norm2, _ffnUp, _ffnDown, _norm3, _selfDropout, _crossDropout, _ffnDropout }
            .Any(layer => layer is not null && layer.KeepsResultsBetweenCalls);

    /// <inheritdoc/>
    public override void SetTrainingMode(bool isTraining)
    {
        base.SetTrainingMode(isTraining);
        _selfAttention.SetTrainingMode(isTraining);
        _norm1.SetTrainingMode(isTraining);
        _crossAttention.SetTrainingMode(isTraining);
        _norm2.SetTrainingMode(isTraining);
        _ffnUp.SetTrainingMode(isTraining);
        _ffnDown.SetTrainingMode(isTraining);
        _norm3.SetTrainingMode(isTraining);
        _selfDropout?.SetTrainingMode(isTraining);
        _crossDropout?.SetTrainingMode(isTraining);
        _ffnDropout?.SetTrainingMode(isTraining);
    }

    private LayerBase<T>[] Subs => new LayerBase<T>[]
        { _selfAttention, _norm1, _crossAttention, _norm2, _ffnUp, _ffnDown, _norm3 };

    /// <inheritdoc/>
    public override void ClearGradients()
    {
        base.ClearGradients();
        foreach (var l in Subs) l.ClearGradients();
    }

    /// <inheritdoc/>
    public override void UpdateParameters(T learningRate)
    {
        foreach (var l in Subs) l.UpdateParameters(learningRate);
    }

    /// <inheritdoc/>
    public override void ResetState()
    {
        foreach (var l in Subs) l.ResetState();
        _selfDropout?.ResetState();
        _crossDropout?.ResetState();
        _ffnDropout?.ResetState();
    }

    /// <summary>Persists ctor params for deserialization (no (int[] inputShape) ctor).</summary>
    internal override Dictionary<string, string> GetMetadata()
    {
        var metadata = base.GetMetadata();
        metadata["HiddenSize"] = _hiddenSize.ToString(System.Globalization.CultureInfo.InvariantCulture);
        metadata["NumHeads"] = _numHeads.ToString(System.Globalization.CultureInfo.InvariantCulture);
        metadata["FfnDim"] = _ffnDim.ToString(System.Globalization.CultureInfo.InvariantCulture);
        metadata["DropoutRate"] = _dropoutRate.ToString(System.Globalization.CultureInfo.InvariantCulture);
        metadata["NormPlacement"] = _normPlacement.ToString();
        metadata["LayerNormEpsilon"] = _layerNormEpsilon.ToString("R", System.Globalization.CultureInfo.InvariantCulture);
        // The FFN activation is a constructor argument, so it is persisted as TransformerEncoderBlock persists its own.
        var ffnActivationType = _ffnActivation.GetType();
        string? qualifiedName = ffnActivationType.AssemblyQualifiedName;
        metadata["FfnActivationType"] = qualifiedName ?? ffnActivationType.FullName ?? string.Empty;
        // Both attentions' causal mask, attention dropout and positional encoding are configured AFTER construction
        // (an autoregressive decoder sets UseCausalMask on SelfAttentionLayer), so the constructor arguments above
        // cannot rebuild them. A replaced self-attention (LoRA / quantized wrapper) is not rebuilt by the deserializer
        // either way, so only a hosted MultiHeadAttentionLayer's settings are written.
        if (_selfAttention is MultiHeadAttentionLayer<T> selfAttention)
            selfAttention.WriteConfigurationMetadata(metadata, SelfAttentionMetadataPrefix);
        _crossAttention.WriteConfigurationMetadata(metadata, CrossAttentionMetadataPrefix);
        return metadata;
    }

    /// <summary>Key prefix under which <see cref="GetMetadata"/> persists the self-attention's settings.</summary>
    internal const string SelfAttentionMetadataPrefix = "SelfAttn.";

    /// <summary>Key prefix under which <see cref="GetMetadata"/> persists the cross-attention's settings.</summary>
    internal const string CrossAttentionMetadataPrefix = "CrossAttn.";
}
