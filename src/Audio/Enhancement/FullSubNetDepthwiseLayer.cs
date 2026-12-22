using AiDotNet.Attributes;
using AiDotNet.Audio.SourceSeparation;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks.Layers;

namespace AiDotNet.Audio.Enhancement;

/// <summary>A dilated convolution over time with a kernel and a bias of its own for every channel, without padding.</summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para><b>For Beginners:</b> Every channel is filtered on its own; none sees another.</para>
/// </remarks>
[TensorLayout(TensorAxis.Batch, TensorAxis.Channels, TensorAxis.Time, Direction = TensorLayoutDirection.Input)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Channels, TensorAxis.Time, Direction = TensorLayoutDirection.Output)]
[AutoParameters]
internal sealed partial class FullSubNetDepthwiseLayer<T> : LayerBase<T>, IShapeContract
{
    private readonly int _channels;
    private readonly int _kernelSize;
    private readonly int _dilation;

    [TrainableParameter(Role = PersistentTensorRole.Weights)]
    private Tensor<T> _kernel;
    [TrainableParameter(Role = PersistentTensorRole.Biases)]
    private Tensor<T> _bias;

    /// <summary>Initializes the convolution with torch's default weights.</summary>
    /// <param name="channels">Channels in and out.</param>
    /// <param name="kernelSize">Frames that it reads.</param>
    /// <param name="dilation">Distance between two of them.</param>
    public FullSubNetDepthwiseLayer([LayerState] int channels, [LayerState] int kernelSize, [LayerState] int dilation)
        : base(new[] { channels, -1 }, new[] { channels, -1 })
    {
        if (channels <= 0) throw new ArgumentOutOfRangeException(nameof(channels));
        if (kernelSize <= 0) throw new ArgumentOutOfRangeException(nameof(kernelSize));
        if (dilation <= 0) throw new ArgumentOutOfRangeException(nameof(dilation));
        _channels = channels;
        _kernelSize = kernelSize;
        _dilation = dilation;
        var random = RandomSeed.HasValue
            ? AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(RandomSeed.Value)
            : AiDotNet.Tensors.Helpers.RandomHelper.CreateSecureRandom();
        (_kernel, _bias) = FullSubNetBlockLayer<T>.FirstWeights(random, new[] { channels, 1, kernelSize });
        RegisterTrainableParameter(_kernel, PersistentTensorRole.Weights);
        RegisterTrainableParameter(_bias, PersistentTensorRole.Biases);
    }

    /// <summary>The kernel, <c>[C, 1, K]</c>, and the bias.</summary>
    internal IReadOnlyList<Tensor<T>> Weights => [_kernel, _bias];

    /// <inheritdoc />
    public override bool SupportsTraining => true;

    /// <inheritdoc />
    public IReadOnlyList<OutputAxisContract>? OutputAxesFor(int inputRank)
        => inputRank != 3 ? null :
        [
            new(TensorAxis.Batch, AxisRelation.Same(TensorAxis.Batch)),
            new(TensorAxis.Channels, AxisRelation.Same(TensorAxis.Channels)),
            new(TensorAxis.Time, AxisRelation.Window(TensorAxis.Time, (_dilation * (_kernelSize - 1)) + 1, 1, 0)),
        ];

    /// <inheritdoc />
    protected override Tensor<T> ForwardTraced(Tensor<T> input)
    {
        int span = (_dilation * (_kernelSize - 1)) + 1;
        if (input.Rank != 3 || input.Shape[1] != _channels || input.Shape[2] < span)
            throw new ArgumentException($"Expected [batch, {_channels}, time] with at least {span} frames, got [{string.Join(",", input.Shape.ToArray())}].", nameof(input));
        EnsureInitializedFromInput(input);
        var kernel = _kernel;
        if (_dilation > 1)
        {
            // The weights with zeros between them.
            var spread = Engine.TensorConcatenate(new[] { _kernel, new Tensor<T>(new[] { _channels, 1, 1 }) }, 2);
            var picks = Enumerable.Range(0, span).Select(i => i % _dilation == 0 ? i / _dilation : _kernelSize).ToArray();
            kernel = Engine.TensorIndexSelect(spread, new Tensor<int>(new[] { span }, new Vector<int>(picks)), 2);
        }

        return DemucsOperations<T>.AddPerChannel(Engine.DepthwiseConv1D(input, kernel, 1, 0), _bias);
    }

    /// <inheritdoc />
    public override void ResetState()
    {
    }

    /// <inheritdoc />
    internal override Dictionary<string, string> GetMetadata()
    {
        var culture = System.Globalization.CultureInfo.InvariantCulture;
        var metadata = base.GetMetadata();
        metadata["Channels"] = _channels.ToString(culture);
        metadata["KernelSize"] = _kernelSize.ToString(culture);
        metadata["Dilation"] = _dilation.ToString(culture);
        return metadata;
    }
}
