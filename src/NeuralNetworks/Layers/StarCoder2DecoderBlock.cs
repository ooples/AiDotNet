using System.Collections.Generic;
using AiDotNet.ActivationFunctions;
using AiDotNet.Attributes;
using AiDotNet.Interfaces;

namespace AiDotNet.NeuralNetworks.Layers;

/// <summary>
/// StarCoder2 pre-LN decoder block: <c>y = x + Attn(LayerNorm(x))</c> then <c>z = y + MLP(LayerNorm(y))</c>,
/// where the norms are true (mean-centered) LayerNorms <em>with bias</em>, the attention projections carry
/// biases, and the FFN is a non-gated two-matrix GELU MLP (<c>c_proj(gelu(c_fc(x)))</c>) with biases.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
[LayerCategory(LayerCategory.Attention)]
[LayerTask(LayerTask.SequenceModeling)]
[LayerProperty(IsTrainable = false, HasTrainingMode = false, TestInputShape = "1, 4, 8", TestConstructorArgs = "8, 16, new AiDotNet.NeuralNetworks.Layers.MultiHeadAttentionLayer<double>(2, 4)")]
// Shape-preserving at rank 3 [Batch, Time, Features], which the residual structure guarantees rather
// than merely happens to satisfy: ForwardTraced ends at TensorAdd(afterAttn, ffnOut), and TensorAdd
// requires both operands to match - so the block's output is pinned to afterAttn's shape, which is
// itself TensorAdd(input, attnOut). The FFN's flatten/reshape round-trips through afterAttn._shape.
//
// ffnDim is INTERIOR and correctly absent: _cFc widens to it and _cProj projects straight back to
// hiddenSize, so the widening never appears in a tensor the caller sees. Axis roles are named rather
// than left to [ElementWiseShape] because they are real here - this block mixes across Time, so a
// downstream chain check should know which axis is the sequence.
[TensorLayout(TensorAxis.Batch, TensorAxis.Time, TensorAxis.Features,
    Direction = TensorLayoutDirection.Input)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Time, TensorAxis.Features,
    Direction = TensorLayoutDirection.Output)]
[AutoParameters]
public partial class StarCoder2DecoderBlock<T> : LayerBase<T>, IShapeContract
{
    // Every child reads the block input; only the down-projection reads the expanded width.
    // Chained sizing walked registration order instead and built the second projection from
    // the first's output, so a restore met a differently shaped layer than the checkpoint.
    [SubLayerInput("_hiddenSize")]
    private readonly LayerNormalizationLayer<T> _norm1;
    [SubLayerInput("1, _hiddenSize")]
    private readonly LayerBase<T> _attention;
    [SubLayerInput("_hiddenSize")]
    private readonly LayerNormalizationLayer<T> _norm2;
    [SubLayerInput("_hiddenSize")]
    private readonly DenseLayer<T> _cFc;
    [SubLayerInput("_ffnDim")]
    private readonly DenseLayer<T> _cProj;
    private readonly int _hiddenSize;

    /// <inheritdoc />
    public override bool SupportsTraining => false;

    /// <summary>Pre-attention LayerNorm (with bias).</summary>
    public LayerNormalizationLayer<T> Norm1 => _norm1;

    /// <summary>Pre-MLP LayerNorm (with bias).</summary>
    public LayerNormalizationLayer<T> Norm2 => _norm2;

    /// <summary>The self-attention sublayer (with projection biases).</summary>
    public LayerBase<T> AttentionLayer => _attention;

    /// <summary>The FFN up projection (<c>c_fc</c>: hidden -&gt; ffnDim, GELU, with bias).</summary>
    public DenseLayer<T> CFc => _cFc;

    /// <summary>The FFN down projection (<c>c_proj</c>: ffnDim -&gt; hidden, with bias).</summary>
    public DenseLayer<T> CProj => _cProj;

    /// <summary>The model (input/output) feature dimension.</summary>
    public int HiddenSize => _hiddenSize;

    /// <summary>Construction state: the 'ffnDim' the layer was built with.</summary>
    private readonly int _ffnDim;

    /// <summary>Construction state: the 'layerNormEpsilon' the layer was built with.</summary>
    private readonly double _layerNormEpsilon;

    /// <summary>Construction state: the 'ffnActivation' the layer was built with.</summary>
    private readonly IActivationFunction<T> _ffnActivation;

    /// <summary>Creates a StarCoder2 decoder block.</summary>
    /// <param name="hiddenSize">Input/output feature dimension.</param>
    /// <param name="ffnDim">FFN inner dimension.</param>
    /// <param name="attention">Pre-constructed self-attention sublayer (with projection biases).</param>
    /// <param name="layerNormEpsilon">LayerNorm epsilon.</param>
    public StarCoder2DecoderBlock(int hiddenSize, int ffnDim, LayerBase<T> attention, double layerNormEpsilon = 1e-5)
        : this(hiddenSize, ffnDim, attention, layerNormEpsilon, new GELUActivation<T>())
    {
    }

    /// <summary>Creates the block with the feed-forward activation its checkpoint's <c>hidden_act</c> names.</summary>
    /// <param name="hiddenSize">Input/output feature dimension.</param>
    /// <param name="ffnDim">FFN inner dimension.</param>
    /// <param name="attention">Pre-constructed self-attention sublayer.</param>
    /// <param name="layerNormEpsilon">LayerNorm epsilon.</param>
    /// <param name="ffnActivation">The feed-forward activation after <c>c_fc</c> (tanh GELU for released StarCoder2 checkpoints).</param>
    internal StarCoder2DecoderBlock(int hiddenSize, int ffnDim, LayerBase<T> attention, double layerNormEpsilon, IActivationFunction<T> ffnActivation)
        : base(new[] { -1, hiddenSize }, new[] { -1, hiddenSize })
    {
        _ffnActivation = ffnActivation ?? throw new ArgumentNullException(nameof(ffnActivation));
        _layerNormEpsilon = layerNormEpsilon;
        _ffnDim = ffnDim;
        Guard.NotNull(attention);
        _hiddenSize = hiddenSize;
        _attention = attention;
        _norm1 = new LayerNormalizationLayer<T>(hiddenSize, layerNormEpsilon);
        _norm2 = new LayerNormalizationLayer<T>(hiddenSize, layerNormEpsilon);

        // Non-gated MLP: c_fc (GELU, with bias) then c_proj (linear, with bias).
        _cFc = new DenseLayer<T>(ffnDim, activationFunction: _ffnActivation);
        _cProj = new DenseLayer<T>(hiddenSize, activationFunction: new IdentityActivation<T>());

        foreach (var l in SubLayers()) RegisterSubLayer(l);
    }

    /// <inheritdoc/>
    protected override Tensor<T> ForwardTraced(Tensor<T> input)
    {
        var normed1 = _norm1.Forward(input);
        var attnOut = _attention.Forward(normed1);
        var afterAttn = Engine.TensorAdd(input, attnOut);

        var normed2 = _norm2.Forward(afterAttn);

        int rank = afterAttn.Shape.Length;
        int featureDim = afterAttn.Shape[rank - 1];
        int flatN = 1;
        for (int i = 0; i < rank - 1; i++) flatN *= afterAttn.Shape[i];

        var flat = Engine.Reshape(normed2, new[] { flatN, featureDim });
        var up = _cFc.Forward(flat);          // gelu(c_fc(x))
        var down = _cProj.Forward(up);        // c_proj(...)
        var ffnOut = Engine.Reshape(down, afterAttn._shape);

        return Engine.TensorAdd(afterAttn, ffnOut);
    }

    private IEnumerable<LayerBase<T>> SubLayers()
    {
        yield return _norm1;
        yield return _attention;
        yield return _norm2;
        yield return _cFc;
        yield return _cProj;
    }

    /// <inheritdoc/>
    public override void ClearGradients()
    {
        base.ClearGradients();
        foreach (var l in SubLayers()) l.ClearGradients();
    }

    /// <inheritdoc/>
    public override void UpdateParameters(T learningRate)
    {
        foreach (var l in SubLayers()) l.UpdateParameters(learningRate);
    }

    /// <inheritdoc/>
    public override void ResetState()
    {
        foreach (var l in SubLayers()) l.ResetState();
    }
}
