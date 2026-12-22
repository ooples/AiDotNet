using AiDotNet.ActivationFunctions;
using AiDotNet.Attributes;
using AiDotNet.Initialization;
using AiDotNet.NeuralNetworks.Layers;

namespace AiDotNet.Diffusion.NoisePredictors;

/// <summary>
/// The latent-diffusion U-Net's upsampler: nearest-neighbour 2x upsampling followed by a 3x3 convolution (LDM's
/// <c>Upsample(use_conv=True)</c>, diffusers' <c>Upsample2D</c>).
/// </summary>
[TensorLayout(TensorAxis.Batch, TensorAxis.Channels, TensorAxis.Height, TensorAxis.Width,
    BatchOptional = true, Direction = TensorLayoutDirection.Input)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Channels, TensorAxis.Height, TensorAxis.Width,
    BatchOptional = true, Direction = TensorLayoutDirection.Output)]
internal sealed partial class UNetUpsample2DLayer<T> : LayerBase<T>, IShapeContract
{
    /// <summary>Channels pass through and both spatial axes double (nearest 2x, then a same-padded 3x3 convolution).</summary>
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

    private readonly int _channels;
    private readonly ConvolutionalLayer<T> _conv;

    internal ConvolutionalLayer<T> Convolution => _conv;

    /// <inheritdoc />
    public override bool SupportsTraining => true;

    /// <summary>Builds the upsampler for <paramref name="channels"/> channels without allocating its weights.</summary>
    internal UNetUpsample2DLayer(int channels)
        : base([channels, -1, -1], [channels, -1, -1])
    {
        if (channels <= 0) throw new ArgumentOutOfRangeException(nameof(channels));
        _channels = channels;
        _conv = ConvolutionalLayer<T>.WithInputDepth(
            channels, channels, kernelSize: 3, stride: 1, padding: 1,
            activationFunction: new IdentityActivation<T>(),
            initializationStrategy: InitializationStrategies<T>.Lazy);
        RegisterSubLayer(_conv);
    }

    /// <inheritdoc />
    protected override Tensor<T> ForwardTraced(Tensor<T> input)
    {
        if (input is null) throw new ArgumentNullException(nameof(input));
        if (input.Rank is not (3 or 4))
            throw new ArgumentException(
                $"The upsampler takes [channels, height, width] or [batch, channels, height, width]; got rank {input.Rank}.",
                nameof(input));

        // An unbatched [C, H, W] input runs as a batch of one and returns unbatched, as the layout declares.
        bool unbatched = input.Rank == 3;
        var batched = unbatched ? Engine.Reshape(input, new[] { 1, input.Shape[0], input.Shape[1], input.Shape[2] }) : input;
        var output = _conv.Forward(Engine.Upsample(batched, 2, 2));
        ResolveShapes([_channels, batched.Shape[2], batched.Shape[3]], [_channels, output.Shape[2], output.Shape[3]]);
        return unbatched
            ? Engine.Reshape(output, new[] { output.Shape[1], output.Shape[2], output.Shape[3] })
            : output;
    }

    /// <inheritdoc />
    public override void UpdateParameters(T learningRate) => _conv.UpdateParameters(learningRate);

    /// <inheritdoc />
    public override void SetTrainingMode(bool isTraining)
    {
        base.SetTrainingMode(isTraining);
        _conv.SetTrainingMode(isTraining);
    }

    /// <inheritdoc />
    public override void ResetState() => _conv.ResetState();
}
