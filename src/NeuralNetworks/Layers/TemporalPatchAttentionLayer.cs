using AiDotNet.Attributes;
using AiDotNet.Interfaces;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.NeuralNetworks.Layers;

/// <summary>Applies multi-head attention to a clip's patch features across frames at each spatial location.</summary>
[LayerCategory(LayerCategory.Attention)]
[LayerTask(LayerTask.SequenceModeling)]
[LayerProperty(IsTrainable = true, HasTrainingMode = true, TestInputShape = "3, 8, 2, 3", TestConstructorArgs = "2, 4, 0.0")]
[ElementWiseShape(Note = "The attended patches retain the clip layout.")]
[AutoParameters]
internal partial class TemporalPatchAttentionLayer<T> : LayerBase<T>
{
    private readonly int _headCount;
    private readonly int _headDimension;
    private readonly double _dropoutRate;
    private readonly MultiHeadAttentionLayer<T> _attention;

    /// <summary>Creates a temporal attention block for one NCHW clip with N frames.</summary>
    public TemporalPatchAttentionLayer([LayerState] int headCount, [LayerState] int headDimension,
        [LayerState] double dropoutRate)
        : base(new[] { headCount * headDimension, -1, -1 }, new[] { headCount * headDimension, -1, -1 })
    {
        _headCount = headCount;
        _headDimension = headDimension;
        _dropoutRate = dropoutRate;
        _attention = new MultiHeadAttentionLayer<T>(headCount, headDimension)
            .ConfigureAttentionDropout(dropoutRate);
        RegisterSubLayer(_attention);
    }

    /// <inheritdoc/>
    public override bool SupportsTraining => true;

    /// <inheritdoc/>
    protected override Tensor<T> ForwardTraced(Tensor<T> input)
    {
        if (input.Rank != 4 || input.Shape[1] != _headCount * _headDimension)
            throw new ArgumentException("Expected a clip with shape [frames, heads * headDimension, height, width].", nameof(input));

        int frames = input.Shape[0], channels = input.Shape[1], height = input.Shape[2], width = input.Shape[3];
        var patches = Engine.TensorPermute(input, new[] { 2, 3, 0, 1 }).Contiguous();
        var tokens = Engine.Reshape(patches, new[] { height * width, frames, channels });
        var attended = _attention.Forward(tokens);
        var grid = Engine.Reshape(attended, new[] { height, width, frames, channels });
        return Engine.TensorAdd(input, Engine.TensorPermute(grid, new[] { 2, 3, 0, 1 }).Contiguous());
    }

    /// <inheritdoc/>
    public override void ResetState() => _attention.ResetState();

    internal override Dictionary<string, string> GetMetadata()
    {
        var metadata = base.GetMetadata();
        var culture = System.Globalization.CultureInfo.InvariantCulture;
        metadata["HeadCount"] = _headCount.ToString(culture);
        metadata["HeadDimension"] = _headDimension.ToString(culture);
        metadata["DropoutRate"] = _dropoutRate.ToString("R", culture);
        return metadata;
    }
}
