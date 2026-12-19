using AiDotNet.Attributes;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks.Layers;

namespace AiDotNet.Diffusion.NoisePredictors;

/// <summary>
/// LDM's <c>Upsample(use_conv=True)</c> (diffusers <c>Upsample2D</c>): nearest-neighbour 2x upsampling followed by a
/// 3x3 convolution, on [B, C, H, W] (or unbatched [C, H, W]) features.
/// </summary>
/// <remarks>
/// A C-channel module has 9·C² + C parameters (diffusers SD 1.5 <c>up_blocks.0.upsamplers.0</c>: 14,746,880 at
/// C = 1280), against 16·C² + C for the 4x4 transposed convolution it replaces.
/// </remarks>
/// <typeparam name="T">The numeric type.</typeparam>
[TensorLayout(TensorAxis.Batch, TensorAxis.Channels, TensorAxis.Height, TensorAxis.Width,
    BatchOptional = true, Direction = TensorLayoutDirection.Input)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Channels, TensorAxis.Height, TensorAxis.Width,
    BatchOptional = true, Direction = TensorLayoutDirection.Output)]
[AutoParameters]
public partial class LdmUpsample<T> : LayerBase<T>, IShapeContract
{
    private readonly int _channels;
    private readonly ConvolutionalLayer<T> _conv;

    /// <summary>
    /// Creates the module around its 3x3, stride-1, padding-1 convolution, which the owner builds so its shape is
    /// known before any forward.
    /// </summary>
    /// <param name="channels">Input and output channels C.</param>
    /// <param name="conv">The C-to-C 3x3 convolution applied after the nearest upsampling.</param>
    public LdmUpsample(int channels, ConvolutionalLayer<T> conv)
        : base(new[] { 1, channels, -1, -1 }, new[] { 1, channels, -1, -1 })
    {
        if (channels <= 0) throw new ArgumentOutOfRangeException(nameof(channels), "Channels must be positive.");
        _channels = channels;
        _conv = conv ?? throw new ArgumentNullException(nameof(conv));
    }

    /// <inheritdoc />
    public override bool SupportsTraining => true;

    /// <inheritdoc />
    public IReadOnlyList<OutputAxisContract>? OutputAxesFor(int inputRank)
    {
        if (inputRank is not (3 or 4)) return null;
        var channels = new OutputAxisContract(TensorAxis.Channels, AxisRelation.Same(TensorAxis.Channels));
        var height = new OutputAxisContract(TensorAxis.Height, AxisRelation.Scaled(TensorAxis.Height, 2));
        var width = new OutputAxisContract(TensorAxis.Width, AxisRelation.Scaled(TensorAxis.Width, 2));
        return inputRank == 3
            ? new[] { channels, height, width }
            : new[] { new OutputAxisContract(TensorAxis.Batch, AxisRelation.Same(TensorAxis.Batch)), channels, height, width };
    }

    /// <inheritdoc />
    protected override Tensor<T> ForwardTraced(Tensor<T> input)
    {
        if (input is null) throw new ArgumentNullException(nameof(input));
        return _conv.Forward(Engine.Upsample(input, 2, 2));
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
