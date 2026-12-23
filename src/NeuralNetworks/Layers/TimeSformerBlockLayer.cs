using AiDotNet.ActivationFunctions;
using AiDotNet.Attributes;
using AiDotNet.Interfaces;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.NeuralNetworks.Layers;

/// <summary>
/// TimeSformer encoder block with divided space-time attention.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// Implements the Bertasius et al. TimeSformer block pattern: temporal attention is
/// applied across frames for each spatial patch, spatial attention is then applied
/// within each frame, and a position-wise FFN follows. Residual connections and
/// pre-layer-normalization match modern transformer training practice.
/// </remarks>
[LayerCategory(LayerCategory.Attention)]
[LayerTask(LayerTask.SequenceModeling)]
[LayerProperty(IsTrainable = true, HasTrainingMode = true, TestInputShape = "1, 17, 8", TestConstructorArgs = "8, 2, 32, 4")]
// RANK 3 ONLY, and that is enforced, not assumed: Forward opens with
// `if (input.Rank != 3) throw ... "expects [batch, sequence, hidden] input"`, which is also where the
// axis names come from. The hidden axis is pinned to _hiddenSize by the next guard.
//
// Shape is carried through unchanged. The block reshapes hard - patches are split off the CLS token,
// permuted into [batch*spatialPatches, frames, hidden] for temporal attention and back - but every
// stage is reassembled: the final line is `Engine.TensorAdd(sequenceOut, ffn)` where sequenceOut is
// the CLS token re-concatenated with the full patch sequence, so [batch, sequence, hidden] comes back
// out. Matching layouts therefore say everything, and the generator derives Same(role) per axis.
[TensorLayout(TensorAxis.Batch, TensorAxis.Time, TensorAxis.Features,
    Direction = TensorLayoutDirection.Input,
    Note = "Sequence is one CLS token plus frames*spatialPatches patch tokens.")]
[TensorLayout(TensorAxis.Batch, TensorAxis.Time, TensorAxis.Features,
    Direction = TensorLayoutDirection.Output)]
[AutoParameters]
public sealed partial class TimeSformerBlockLayer<T> : LayerBase<T>, IShapeContract
{
    private readonly int _hiddenSize;
    private readonly int _numHeads;
    private readonly int _ffnDim;
    private readonly int _configuredFrames;

    [SubLayerInput("_hiddenSize")]
    private readonly LayerNormalizationLayer<T> _temporalNorm;
    [SubLayerInput("1, _hiddenSize")]
    private readonly MultiHeadAttentionLayer<T> _temporalAttention;
    // The official divided space-time block projects the temporal attention output through temporal_fc, a D x D
    // linear layer, before the residual add (facebookresearch/TimeSformer vit.py, Block, divided_space_time).
    [SubLayerInput("_hiddenSize")]
    private readonly DenseLayer<T> _temporalFc;
    [SubLayerInput("_hiddenSize")]
    private readonly LayerNormalizationLayer<T> _spatialNorm;
    [SubLayerInput("1, _hiddenSize")]
    private readonly MultiHeadAttentionLayer<T> _spatialAttention;
    [SubLayerInput("_hiddenSize")]
    private readonly LayerNormalizationLayer<T> _ffnNorm;
    private readonly IActivationFunction<T> _ffnActivation;
    [SubLayerInput("_hiddenSize")]
    private readonly DenseLayer<T> _ffnUp;
    [SubLayerInput("_ffnDim")]
    private readonly DenseLayer<T> _ffnDown;

    /// <inheritdoc />
    public override bool SupportsTraining => true;

    public TimeSformerBlockLayer(
        int hiddenSize,
        int numHeads,
        int ffnDim,
        int numFrames,
        IActivationFunction<T>? ffnActivation = null)
        : base(new[] { hiddenSize }, new[] { hiddenSize })
    {
        if (hiddenSize <= 0)
            throw new ArgumentOutOfRangeException(nameof(hiddenSize));
        if (numHeads <= 0)
            throw new ArgumentOutOfRangeException(nameof(numHeads));
        if (hiddenSize % numHeads != 0)
            throw new ArgumentException("hiddenSize must be divisible by numHeads.", nameof(numHeads));
        if (ffnDim <= 0)
            throw new ArgumentOutOfRangeException(nameof(ffnDim));
        if (numFrames <= 0)
            throw new ArgumentOutOfRangeException(nameof(numFrames));

        _hiddenSize = hiddenSize;
        _numHeads = numHeads;
        _ffnDim = ffnDim;
        _configuredFrames = numFrames;
        _ffnActivation = ffnActivation ?? new GELUActivation<T>();

        var identity = new IdentityActivation<T>() as IActivationFunction<T>;
        _temporalNorm = new LayerNormalizationLayer<T>(hiddenSize);
        _temporalAttention = new MultiHeadAttentionLayer<T>(numHeads, hiddenSize / numHeads, activationFunction: identity);
        _temporalFc = new DenseLayer<T>(hiddenSize, identity);
        _spatialNorm = new LayerNormalizationLayer<T>(hiddenSize);
        _spatialAttention = new MultiHeadAttentionLayer<T>(numHeads, hiddenSize / numHeads, activationFunction: identity);
        _ffnNorm = new LayerNormalizationLayer<T>(hiddenSize);
        _ffnUp = new DenseLayer<T>(ffnDim, _ffnActivation);
        _ffnDown = new DenseLayer<T>(hiddenSize, new IdentityActivation<T>() as IActivationFunction<T>);

        RegisterSubLayer(_temporalNorm);
        RegisterSubLayer(_temporalAttention);
        RegisterSubLayer(_temporalFc);
        RegisterSubLayer(_spatialNorm);
        RegisterSubLayer(_spatialAttention);
        RegisterSubLayer(_ffnNorm);
        RegisterSubLayer(_ffnUp);
        RegisterSubLayer(_ffnDown);
    }

    /// <summary>
    /// Runs divided attention using the actual frame count from the video tokenizer.
    /// </summary>
    public Tensor<T> Forward(Tensor<T> input, int frameCount)
    {
        if (input is null)
            throw new ArgumentNullException(nameof(input));
        if (input.Rank != 3)
            throw new ArgumentException("TimeSformerBlockLayer expects [batch, sequence, hidden] input.", nameof(input));
        if (input.Shape[2] != _hiddenSize)
            throw new ArgumentException(
                $"Hidden dimension mismatch: expected {_hiddenSize}, got {input.Shape[2]}.",
                nameof(input));
        if (input.Shape[1] < 2)
            throw new ArgumentException("TimeSformer input must include a CLS token and at least one patch token.", nameof(input));

        int batch = input.Shape[0];
        int sequence = input.Shape[1];
        int patchTokens = sequence - 1;
        int frames = ResolveFrameCount(patchTokens, frameCount);
        int spatialPatches = patchTokens / frames;

        var cls = Engine.TensorSlice(input, [0, 0, 0], [batch, 1, _hiddenSize]);
        var patches = Engine.TensorSlice(input, [0, 1, 0], [batch, patchTokens, _hiddenSize]);
        var patches4D = Engine.Reshape(patches, [batch, frames, spatialPatches, _hiddenSize]);

        var temporalInput = Engine.TensorPermute(patches4D, [0, 2, 1, 3]);
        temporalInput = Engine.Reshape(temporalInput, [batch * spatialPatches, frames, _hiddenSize]);
        // res_temporal = temporal_fc(temporal_attn(temporal_norm1(x))); xt = x + res_temporal.
        var temporalAttn = _temporalFc.Forward(_temporalAttention.Forward(_temporalNorm.Forward(temporalInput)));
        var temporalOut = Engine.TensorAdd(temporalInput, temporalAttn);
        var temporal4D = Engine.Reshape(temporalOut, [batch, spatialPatches, frames, _hiddenSize]);
        var patchesAfterTemporal = Engine.TensorPermute(temporal4D, [0, 2, 1, 3]);

        var clsPerFrame = Engine.Reshape(cls, [batch, 1, 1, _hiddenSize]);
        clsPerFrame = Engine.TensorTile(clsPerFrame, [1, frames, 1, 1]);
        clsPerFrame = Engine.Reshape(clsPerFrame, [batch * frames, 1, _hiddenSize]);
        var spatialTokens = Engine.Reshape(patchesAfterTemporal, [batch * frames, spatialPatches, _hiddenSize]);
        var spatialInput = Engine.TensorConcatenate(new[] { clsPerFrame, spatialTokens }, axis: 1);
        var spatialAttn = _spatialAttention.Forward(_spatialNorm.Forward(spatialInput));
        var spatialOut = Engine.TensorAdd(spatialInput, spatialAttn);

        var clsFrames = Engine.TensorSlice(spatialOut, [0, 0, 0], [batch * frames, 1, _hiddenSize]);
        clsFrames = Engine.Reshape(clsFrames, [batch, frames, _hiddenSize]);
        var clsUpdated = Engine.ReduceMean(clsFrames, [1], keepDims: false);
        clsUpdated = Engine.Reshape(clsUpdated, [batch, 1, _hiddenSize]);

        var patchOut = Engine.TensorSlice(spatialOut, [0, 1, 0], [batch * frames, spatialPatches, _hiddenSize]);
        var patchSequence = Engine.Reshape(patchOut, [batch, patchTokens, _hiddenSize]);
        var sequenceOut = Engine.TensorConcatenate(new[] { clsUpdated, patchSequence }, axis: 1);

        var normed = _ffnNorm.Forward(sequenceOut);
        var flat = Engine.Reshape(normed, [batch * sequence, _hiddenSize]);
        var ffnUp = _ffnUp.Forward(flat);
        var ffnDown = _ffnDown.Forward(ffnUp);
        var ffn = Engine.Reshape(ffnDown, [batch, sequence, _hiddenSize]);

        return Engine.TensorAdd(sequenceOut, ffn);
    }

    /// <inheritdoc />
    protected override Tensor<T> ForwardTraced(Tensor<T> input)
    {
        return Forward(input, _configuredFrames);
    }

    /// <inheritdoc />
    public override void ClearGradients()
    {
        base.ClearGradients();
        foreach (var layer in ParameterLayers)
            layer.ClearGradients();
    }

    /// <inheritdoc />
    public override void UpdateParameters(T learningRate)
    {
        foreach (var layer in ParameterLayers)
            layer.UpdateParameters(learningRate);
    }

    /// <inheritdoc />
    public override void SetTrainingMode(bool isTraining)
    {
        base.SetTrainingMode(isTraining);
        foreach (var layer in ParameterLayers)
            layer.SetTrainingMode(isTraining);
    }

    /// <inheritdoc />
    public override void ResetState()
    {
        foreach (var layer in ParameterLayers)
            layer.ResetState();
    }

    internal override Dictionary<string, string> GetMetadata()
    {
        var metadata = base.GetMetadata();
        metadata["HiddenSize"] = _hiddenSize.ToString(System.Globalization.CultureInfo.InvariantCulture);
        metadata["NumHeads"] = _numHeads.ToString(System.Globalization.CultureInfo.InvariantCulture);
        metadata["FfnDim"] = _ffnDim.ToString(System.Globalization.CultureInfo.InvariantCulture);
        metadata["NumFrames"] = _configuredFrames.ToString(System.Globalization.CultureInfo.InvariantCulture);
        var ffnActivationType = _ffnActivation.GetType();
        string? qualifiedName = ffnActivationType.AssemblyQualifiedName;
        metadata["FfnActivationType"] = qualifiedName ?? ffnActivationType.FullName ?? string.Empty;
        return metadata;
    }

    private LayerBase<T>[] ParameterLayers =>
    [
        _temporalNorm,
        _temporalAttention,
        _temporalFc,
        _spatialNorm,
        _spatialAttention,
        _ffnNorm,
        _ffnUp,
        _ffnDown
    ];

    private Vector<T> ConcatenateLayerVectors(Func<LayerBase<T>, Vector<T>> selector)
    {
        var layers = ParameterLayers;
        if (layers.Length == 0)
            return new Vector<T>(0);

        var result = selector(layers[0]);
        for (int i = 1; i < layers.Length; i++)
            result = Vector<T>.Concatenate(result, selector(layers[i]));

        return result;
    }

    private static void SetSubParams(LayerBase<T> layer, Vector<T> source, ref int offset)
    {
        int count = (int)layer.ParameterCount;
        if (count == 0)
            return;

        var slice = source.Slice(offset, count);
        layer.SetParameters(slice);
        offset += count;
    }

    private int ResolveFrameCount(int patchTokens, int requestedFrameCount)
    {
        int preferred = requestedFrameCount > 0 ? requestedFrameCount : _configuredFrames;
        if (preferred > 0 && patchTokens % preferred == 0)
            return preferred;

        int max = Math.Min(Math.Max(1, preferred), patchTokens);
        for (int frames = max; frames >= 1; frames--)
        {
            if (patchTokens % frames == 0)
                return frames;
        }

        return 1;
    }
}
