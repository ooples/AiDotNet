using System.Collections.Generic;
using AiDotNet.ActivationFunctions;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Interfaces;

namespace AiDotNet.NeuralNetworks.Layers;

/// <summary>
/// Transformer encoder block — multi-head self-attention and a position-wise feed-forward network,
/// each wrapped in a residual (skip) connection with layer normalization applied before the sublayer
/// (Pre-LN, the default) or after the residual sum (Post-LN).
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// Block structure (Pre-LN, Xiong et al. 2020 "On Layer Normalization in the
/// Transformer Architecture"; the residual/FFN design is Vaswani 2017 §3.1):
/// </para>
/// <list type="number">
/// <item>y = x + Dropout(SelfAttention(LayerNorm(x)))</item>
/// <item>z = y + Dropout(FFN(LayerNorm(y)))</item>
/// </list>
/// <para>
/// With <see cref="TransformerNormPlacement.PostNorm"/> it is the original ordering instead, which
/// BERT and wav2vec 2.0 BASE use: y = LayerNorm(x + Dropout(SelfAttention(x))),
/// z = LayerNorm(y + Dropout(FFN(y))).
/// </para>
/// <para>
/// The <b>residual connections</b> (the <c>x +</c> / <c>y +</c> terms) are the
/// defining feature of the transformer: they let the input signal flow
/// unattenuated through arbitrarily deep stacks. Without them the attention/FFN
/// output REPLACES the hidden state each layer, the token-identity signal is
/// washed out (empirically ~60× per layer), and the network mode-collapses to
/// an input-independent constant output — the root cause of issue #1380.
/// </para>
/// <para>
/// <b>Pre-LN vs Post-LN:</b> normalizing the sublayer INPUT (Pre-LN) rather than
/// the residual SUM (Post-LN, the original 2017 ordering) keeps the residual
/// path un-normalized, so gradients flow cleanly through depth and the model
/// trains stably WITHOUT learning-rate warmup. Post-LN converges far slower
/// without warmup; Pre-LN is the ordering used by every modern transformer
/// (GPT-2 onward, LLaMA, etc.) and trains measurably faster here.
/// </para>
/// <para><b>For Beginners:</b> A residual connection means "add the layer's
/// input back to its output." It's like keeping a copy of the original so
/// nothing important gets lost as the data passes through. Transformers
/// literally cannot learn without them.</para>
/// </remarks>
[LayerCategory(LayerCategory.Attention)]
[LayerTask(LayerTask.SequenceModeling)]
[LayerProperty(IsTrainable = true, HasTrainingMode = true, Cost = ComputeCost.High, TestInputShape = "1, 4, 64", TestConstructorArgs = "64, 4, 256, 0.0")]
// SHAPE-PRESERVING. Both Pre-LN sublayers close with a residual add against the stream they were
// given - `TensorAdd(input, attnOut)` and `TensorAdd(afterAttn, ffnReshaped)` - and the FFN detour
// through the 2-D DenseLayers restores the stream's own dimensions with
// `Engine.Reshape(ffnDownOut, afterAttn._shape)`. The feed-forward width is therefore internal: it is
// projected back to hiddenSize before the add, so it never reaches the output.
//
// Rank 3 is declared rather than [ElementWiseShape], which would claim every rank down to 1: the
// self-attention sublayer needs a sequence axis as well as a feature axis, so rank 1 is not this
// layer's to accept. The batch axis is optional: an unbatched [time, features] sequence (PyTorch's unbatched (S, E)
// TransformerEncoderLayer input) computes exactly what the same sequence does as a batch of one, which
// TransformerEncoderBlockUnbatchedTests holds. Matching layouts let the generator derive Same(role) per axis.
[TensorLayout(TensorAxis.Batch, TensorAxis.Time, TensorAxis.Features,
    BatchOptional = true, Direction = TensorLayoutDirection.Input)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Time, TensorAxis.Features,
    BatchOptional = true, Direction = TensorLayoutDirection.Output)]
[AutoParameters]
public partial class TransformerEncoderBlock<T> : LayerBase<T>, IShapeContract
{
    private readonly int _hiddenSize;
    private readonly int _numHeads;
    private readonly int _ffnDim;
    private readonly double _dropoutRate;
    private readonly TransformerNormPlacement _normPlacement;
    private readonly double _layerNormEpsilon;
    private readonly double _ffnDropoutRate;
    // The FFN inner activation, retained so it round-trips through serialization
    // (the FFN Dense layer is reconstructed from the block's metadata, not its own).
    private readonly IActivationFunction<T> _ffnActivation;

    // Widened from MultiHeadAttentionLayer<T> so InferenceOptimizer can swap in a
    // rewritten attention implementation (FlashAttentionLayer, CachedMultiHeadAttention,
    // PagedCachedMultiHeadAttention) via ReplaceAttention. All members used below
    // (Forward/ParameterCount/Get-SetParameters/gradients/state) are LayerBase<T> surface.
    [SubLayerInput("1, _hiddenSize")]
    private LayerBase<T> _attention;
    [SubLayerInput("_hiddenSize")]
    private readonly LayerNormalizationLayer<T> _norm1;
    // Widened from DenseLayer<T> (same rationale as _attention) so the inference
    // optimizer / LoRA configuration can swap in wrapped implementations
    // (QuantizedDenseLayer, StandardLoRAAdapter) via ReplaceFfnUp/ReplaceFfnDown.
    [SubLayerInput("_hiddenSize")]
    private LayerBase<T> _ffnUp;
    [SubLayerInput("_ffnDim")]
    private LayerBase<T> _ffnDown;
    [SubLayerInput("_hiddenSize")]
    private readonly LayerNormalizationLayer<T> _norm2;
    private readonly DropoutLayer<T>? _attnDropout;
    private readonly DropoutLayer<T>? _ffnDropout;
    private readonly DropoutLayer<T>? _ffnInnerDropout;

    /// <inheritdoc />
    public override bool SupportsTraining => true;

    /// <summary>
    /// Initialises a transformer encoder block.
    /// </summary>
    /// <param name="hiddenSize">Model (input/output) feature dimension.</param>
    /// <param name="numHeads">Number of self-attention heads. Must divide <paramref name="hiddenSize"/>.</param>
    /// <param name="ffnDim">Inner dimension of the feed-forward network (typically 4× hiddenSize).</param>
    /// <param name="dropoutRate">Dropout probability applied to each sublayer's output before the
    /// residual add (Vaswani §5.4). 0 disables dropout.</param>
    /// <param name="ffnActivation">The feed-forward inner activation; null uses ReLU (Vaswani 2017).</param>
    /// <param name="normPlacement">Whether each LayerNorm precedes its sublayer (the default) or follows
    /// the residual sum. A paper's block must use the paper's placement: the two compute different functions.</param>
    /// <param name="layerNormEpsilon">The LayerNorms' variance epsilon: BERT uses 1e-12 (the released
    /// <c>layer_norm_eps</c>), and a checkpoint reproduces only with its own value.</param>
    /// <param name="ffnDropoutRate">Dropout probability after the feed-forward inner activation (torch's
    /// <c>TransformerEncoderLayer</c> and the Vision Transformer drop there too). 0 disables it.</param>
    public TransformerEncoderBlock(int hiddenSize, int numHeads, int ffnDim, double dropoutRate = 0.0,
        IActivationFunction<T>? ffnActivation = null,
        TransformerNormPlacement normPlacement = TransformerNormPlacement.PreNorm,
        double layerNormEpsilon = NumericalStabilityHelper.LargeEpsilon,
        double ffnDropoutRate = 0.0)
        : base(new[] { hiddenSize }, new[] { hiddenSize })
    {
        if (!(layerNormEpsilon > 0) || double.IsInfinity(layerNormEpsilon))
            throw new ArgumentOutOfRangeException(nameof(layerNormEpsilon), "Must be positive and finite.");
        if (!(ffnDropoutRate >= 0 && ffnDropoutRate < 1))
            throw new ArgumentOutOfRangeException(nameof(ffnDropoutRate), "Must be at least 0 and below 1.");
        if (hiddenSize <= 0)
            throw new ArgumentOutOfRangeException(nameof(hiddenSize));
        if (numHeads <= 0)
            throw new ArgumentOutOfRangeException(nameof(numHeads));
        if (ffnDim <= 0)
            throw new ArgumentOutOfRangeException(nameof(ffnDim));
        if (hiddenSize % numHeads != 0)
            throw new ArgumentException(
                $"Hidden size ({hiddenSize}) must be evenly divisible by the number of attention heads ({numHeads}).",
                nameof(hiddenSize));

        _hiddenSize = hiddenSize;
        _numHeads = numHeads;
        _ffnDim = ffnDim;
        _dropoutRate = dropoutRate;
        _normPlacement = normPlacement;
        _layerNormEpsilon = layerNormEpsilon;
        _ffnDropoutRate = ffnDropoutRate;

        _attention = new MultiHeadAttentionLayer<T>(numHeads, hiddenSize / numHeads, activationFunction: new IdentityActivation<T>());
        // Size the norms eagerly (their featureSize is known = hiddenSize) so they are
        // not lazy; the Dense FFN layers still resolve their input dim on first forward.
        _norm1 = new LayerNormalizationLayer<T>(hiddenSize, layerNormEpsilon);
        // FFN inner activation defaults to ReLU (original Transformer, Vaswani 2017);
        // BERT-class encoders pass GELU (Devlin 2018) to stay paper-faithful.
        _ffnActivation = ffnActivation ?? new ReLUActivation<T>();
        _ffnUp = new DenseLayer<T>(ffnDim, _ffnActivation);
        _ffnDown = new DenseLayer<T>(hiddenSize, new IdentityActivation<T>() as IActivationFunction<T>);
        _norm2 = new LayerNormalizationLayer<T>(hiddenSize, layerNormEpsilon);
        if (dropoutRate > 0)
        {
            _attnDropout = new DropoutLayer<T>(dropoutRate);
            _ffnDropout = new DropoutLayer<T>(dropoutRate);
        }
        if (ffnDropoutRate > 0) _ffnInnerDropout = new DropoutLayer<T>(ffnDropoutRate);

        // Register every sublayer so the gradient tape (TapeTrainingStep.CollectParameters)
        // recursively discovers their trainable tensors. Without this every weight inside
        // this block would stay frozen during training.
        RegisterSubLayer(_attention);
        RegisterSubLayer(_norm1);
        RegisterSubLayer(_ffnUp);
        RegisterSubLayer(_ffnDown);
        RegisterSubLayer(_norm2);
        if (_attnDropout is not null) RegisterSubLayer(_attnDropout);
        if (_ffnDropout is not null) RegisterSubLayer(_ffnDropout);
        if (_ffnInnerDropout is not null) RegisterSubLayer(_ffnInnerDropout);
    }

    /// <summary>
    /// The block's current self-attention sublayer. A freshly constructed block hosts a
    /// <see cref="MultiHeadAttentionLayer{T}"/>; <see cref="ReplaceAttention"/> (used by
    /// the inference optimizer's attention rewrites) may swap in a
    /// <c>FlashAttentionLayer</c> / <c>CachedMultiHeadAttention</c> /
    /// <c>PagedCachedMultiHeadAttention</c>.
    /// </summary>
    public LayerBase<T> AttentionLayer => _attention;

    /// <summary>
    /// Swaps the block's self-attention sublayer for <paramref name="replacement"/> —
    /// the composite-layer counterpart of the inference optimizer assigning a rewritten
    /// attention layer into <c>model.Layers[i]</c> for discrete layouts. Keeps the
    /// registered-sublayer list (the gradient tape's recursive parameter discovery) and
    /// the cached parameter count consistent.
    /// </summary>
    /// <param name="replacement">The attention layer to host. Must consume and produce
    /// the same <c>[..., seq, hiddenSize]</c> shapes as the layer it replaces.</param>
    public void ReplaceAttention(LayerBase<T> replacement)
    {
        if (replacement is null) throw new ArgumentNullException(nameof(replacement));
        UnregisterSubLayer(_attention);
        _attention = replacement;
        RegisterSubLayer(_attention);
    }

    /// <summary>The block's current FFN up-projection (hiddenSize → ffnDim) sublayer.</summary>
    public LayerBase<T> FfnUpLayer => _ffnUp;

    /// <summary>The block's current FFN down-projection (ffnDim → hiddenSize) sublayer.</summary>
    public LayerBase<T> FfnDownLayer => _ffnDown;

    /// <summary>
    /// The block's attention-sublayer LayerNorm: applied to the attention input under Pre-LN, and to the attention
    /// residual sum under Post-LN. Exposed for weight import.
    /// </summary>
    internal LayerBase<T> Norm1Layer => _norm1;

    /// <summary>
    /// The block's FFN-sublayer LayerNorm: applied to the FFN input under Pre-LN, and to the FFN residual sum under
    /// Post-LN. Exposed for weight import.
    /// </summary>
    internal LayerBase<T> Norm2Layer => _norm2;

    /// <summary>
    /// Swaps the FFN up-projection sublayer (e.g. for a <c>QuantizedDenseLayer</c> or a
    /// LoRA adapter). Same registered-sublayer/parameter-count consistency contract as
    /// <see cref="ReplaceAttention"/>. The replacement must map
    /// <c>[N, hiddenSize] → [N, ffnDim]</c>.
    /// </summary>
    public void ReplaceFfnUp(LayerBase<T> replacement)
    {
        if (replacement is null) throw new ArgumentNullException(nameof(replacement));
        UnregisterSubLayer(_ffnUp);
        _ffnUp = replacement;
        RegisterSubLayer(_ffnUp);
    }

    /// <summary>
    /// Swaps the FFN down-projection sublayer (e.g. for a <c>QuantizedDenseLayer</c> or a
    /// LoRA adapter). Same registered-sublayer/parameter-count consistency contract as
    /// <see cref="ReplaceAttention"/>. The replacement must map
    /// <c>[N, ffnDim] → [N, hiddenSize]</c>.
    /// </summary>
    public void ReplaceFfnDown(LayerBase<T> replacement)
    {
        if (replacement is null) throw new ArgumentNullException(nameof(replacement));
        UnregisterSubLayer(_ffnDown);
        _ffnDown = replacement;
        RegisterSubLayer(_ffnDown);
    }

    /// <summary>Model (feature) dimension — persisted for deserialization.</summary>
    public int HiddenSize => _hiddenSize;
    /// <summary>Number of attention heads — persisted for deserialization.</summary>
    public int NumHeads => _numHeads;
    /// <summary>Feed-forward inner dimension — persisted for deserialization.</summary>
    public int FfnDim => _ffnDim;
    /// <summary>Dropout probability — persisted for deserialization.</summary>
    public double DropoutRate => _dropoutRate;
    /// <summary>Where each LayerNorm sits relative to its residual connection — persisted for deserialization.</summary>
    public TransformerNormPlacement NormPlacement => _normPlacement;
    /// <summary>The LayerNorms' variance epsilon.</summary>
    public double LayerNormEpsilon => _layerNormEpsilon;
    /// <summary>Dropout probability after the feed-forward inner activation.</summary>
    public double FfnDropoutRate => _ffnDropoutRate;

    /// <summary>
    /// Forward pass. All shape ops route through <see cref="LayerBase{T}.Engine"/> and every
    /// transformation goes through a registered sublayer's Forward, so the gradient tape records
    /// the residual additions and sublayer outputs (no custom Backward is needed).
    /// </summary>
    protected override Tensor<T> ForwardTraced(Tensor<T> input) => ForwardCore(input, null);

    /// <summary>
    /// <c>Forward(input)</c>, or <c>Forward(input, keyPaddingMask)</c> with a <c>[batch, seq]</c> (or <c>[seq]</c>)
    /// mask that is 1 for a real token and 0 for padding: no token attends to a padding token (torch's
    /// <c>src_key_padding_mask</c>). The attention sublayer must be a <see cref="MultiHeadAttentionLayer{T}"/> to take
    /// a mask.
    /// </summary>
    protected override Tensor<T> ForwardTracedMany(params Tensor<T>[] inputs)
    {
        if (inputs is null || inputs.Length == 0 || inputs.Length > 2)
            throw new ArgumentException("TransformerEncoderBlock takes the input and an optional key-padding mask.", nameof(inputs));
        return ForwardCore(inputs[0], inputs.Length == 2 ? inputs[1] : null);
    }

    private Tensor<T> ForwardCore(Tensor<T> input, Tensor<T>? keyPaddingMask)
    {
        // Sublayer 1: self-attention with a PRE-norm residual — afterAttn = x + Attn(Norm(x)).
        // Pre-LN (Xiong et al. 2020) keeps the residual path un-normalized so gradients flow
        // cleanly through depth and the model trains stably WITHOUT learning-rate warmup. The
        // original Post-LN ordering — Norm(x + Attn(x)) — converges far slower without warmup,
        // which is why every modern transformer uses Pre-LN.
        // Post-LN instead normalizes each residual SUM: afterAttn = Norm(x + Attn(x)), out = Norm(afterAttn + FFN(afterAttn)).
        bool postNorm = _normPlacement == TransformerNormPlacement.PostNorm;
        var attnIn = postNorm ? input : _norm1.Forward(input);
        Tensor<T> attnOut;
        if (keyPaddingMask is null)
            attnOut = _attention.Forward(attnIn);
        else if (_attention is MultiHeadAttentionLayer<T> mha)
            attnOut = mha.Forward(attnIn, attnIn, attnIn, keyPaddingMask);
        else
            throw new NotSupportedException(
                $"A key-padding mask needs a MultiHeadAttentionLayer; this block's attention is {_attention.GetType().Name}.");
        if (_attnDropout is not null) attnOut = _attnDropout.Forward(attnOut);
        var afterAttn = Engine.TensorAdd(input, attnOut);
        if (postNorm) afterAttn = _norm1.Forward(afterAttn);

        // Sublayer 2: position-wise FFN with a PRE-norm residual — out = afterAttn + FFN(Norm(afterAttn)).
        // DenseLayer expects 2D [N, hiddenSize]; flatten the leading dims, run the FFN, reshape back.
        int rank = afterAttn.Shape.Length;
        int featureDim = afterAttn.Shape[rank - 1];
        int flatN = 1;
        for (int i = 0; i < rank - 1; i++) flatN *= afterAttn.Shape[i];

        var normed2 = postNorm ? afterAttn : _norm2.Forward(afterAttn);
        var normed2Flat = Engine.Reshape(normed2, new[] { flatN, featureDim });
        var ffnUpOut = _ffnUp.Forward(normed2Flat);
        if (_ffnInnerDropout is not null) ffnUpOut = _ffnInnerDropout.Forward(ffnUpOut);
        var ffnDownOut = _ffnDown.Forward(ffnUpOut);
        var ffnReshaped = Engine.Reshape(ffnDownOut, afterAttn._shape);
        if (_ffnDropout is not null) ffnReshaped = _ffnDropout.Forward(ffnReshaped);

        var output = Engine.TensorAdd(afterAttn, ffnReshaped);
        return postNorm ? _norm2.Forward(output) : output;
    }

    /// <summary>
    /// The block itself keeps nothing between calls; it keeps whatever one of its sublayers keeps. A derived block may
    /// keep more, so it counts as keeping a result.
    /// </summary>
    protected internal override bool KeepsResultsBetweenCalls =>
        GetType() != typeof(TransformerEncoderBlock<T>) || new LayerBase<T>?[] { _attention, _norm1, _ffnUp, _ffnDown, _norm2, _attnDropout, _ffnDropout, _ffnInnerDropout }
            .Any(layer => layer is not null && layer.KeepsResultsBetweenCalls);

    /// <inheritdoc/>
    public override void SetTrainingMode(bool isTraining)
    {
        base.SetTrainingMode(isTraining);
        _attention.SetTrainingMode(isTraining);
        _norm1.SetTrainingMode(isTraining);
        _ffnUp.SetTrainingMode(isTraining);
        _ffnDown.SetTrainingMode(isTraining);
        _norm2.SetTrainingMode(isTraining);
        _attnDropout?.SetTrainingMode(isTraining);
        _ffnDropout?.SetTrainingMode(isTraining);
        _ffnInnerDropout?.SetTrainingMode(isTraining);
    }

    private static void SetSubParams(LayerBase<T> layer, Vector<T> source, ref int offset)
    {
        int count = (int)layer.ParameterCount;
        if (count == 0) return;
        var slice = source.Slice(offset, count);
        layer.SetParameters(slice);
        offset += count;
    }

    /// <inheritdoc/>
    public override void ClearGradients()
    {
        base.ClearGradients();
        _attention.ClearGradients();
        _norm1.ClearGradients();
        _ffnUp.ClearGradients();
        _ffnDown.ClearGradients();
        _norm2.ClearGradients();
    }

    /// <inheritdoc/>
    public override void UpdateParameters(T learningRate)
    {
        _attention.UpdateParameters(learningRate);
        _norm1.UpdateParameters(learningRate);
        _ffnUp.UpdateParameters(learningRate);
        _ffnDown.UpdateParameters(learningRate);
        _norm2.UpdateParameters(learningRate);
    }

    /// <inheritdoc/>
    public override void ResetState()
    {
        _attention.ResetState();
        _norm1.ResetState();
        _ffnUp.ResetState();
        _ffnDown.ResetState();
        _norm2.ResetState();
        _attnDropout?.ResetState();
        _ffnDropout?.ResetState();
        _ffnInnerDropout?.ResetState();
    }

    /// <summary>
    /// Persists the constructor's full parameter set so
    /// <c>DeserializationHelper.CreateLayerFromType</c> can reconstruct the block
    /// (it has no <c>(int[] inputShape)</c> constructor). Without these the deser
    /// path cannot rebuild the sublayers before loading their weights.
    /// </summary>
    internal override Dictionary<string, string> GetMetadata()
    {
        var metadata = base.GetMetadata();
        metadata["HiddenSize"] = _hiddenSize.ToString(System.Globalization.CultureInfo.InvariantCulture);
        metadata["NumHeads"] = _numHeads.ToString(System.Globalization.CultureInfo.InvariantCulture);
        metadata["FfnDim"] = _ffnDim.ToString(System.Globalization.CultureInfo.InvariantCulture);
        metadata["DropoutRate"] = _dropoutRate.ToString(System.Globalization.CultureInfo.InvariantCulture);
        metadata["FfnDropoutRate"] = _ffnDropoutRate.ToString("R", System.Globalization.CultureInfo.InvariantCulture);
        metadata["NormPlacement"] = _normPlacement.ToString();
        metadata["LayerNormEpsilon"] = _layerNormEpsilon.ToString("R", System.Globalization.CultureInfo.InvariantCulture);
        // Persist the FFN inner activation so the deserialized block rebuilds the
        // same FFN (BERT GELU vs Vaswani ReLU); without this a cloned block always
        // fell back to the constructor default and diverged from the original.
        var ffnActivationType = _ffnActivation.GetType();
        string? qualifiedName = ffnActivationType.AssemblyQualifiedName;
        metadata["FfnActivationType"] = qualifiedName ?? ffnActivationType.FullName ?? string.Empty;
        // The hosted attention's causal mask, attention dropout and positional encoding are set on it AFTER this
        // constructor runs (a GPT-style decoder sets UseCausalMask through AttentionLayer), so the constructor
        // arguments above cannot rebuild them. A replaced attention (LoRA / quantized wrapper) is not rebuilt by the
        // deserializer either way, so only the hosted MultiHeadAttentionLayer's settings are written.
        if (_attention is MultiHeadAttentionLayer<T> attention)
            attention.WriteConfigurationMetadata(metadata, AttentionMetadataPrefix);
        return metadata;
    }

    /// <summary>Key prefix under which <see cref="GetMetadata"/> persists the hosted attention's settings.</summary>
    internal const string AttentionMetadataPrefix = "Attn.";
}
