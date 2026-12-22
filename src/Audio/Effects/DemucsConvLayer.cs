using AiDotNet.Attributes;
using AiDotNet.Audio.SourceSeparation;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks.Layers;

namespace AiDotNet.Audio.Effects;

/// <summary>A convolution of Demucs over <c>[B, C, T]</c>, or a transposed one, with a bias and Demucs' rescaled initialization.</summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para><b>For Beginners:</b> A convolution slides a short pattern over the sound. A transposed one writes such patterns back, which
/// makes the sound longer again.</para>
/// </remarks>
[TensorLayout(TensorAxis.Batch, TensorAxis.Channels, TensorAxis.Time, Direction = TensorLayoutDirection.Input)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Channels, TensorAxis.Time, Direction = TensorLayoutDirection.Output)]
[AutoParameters]
internal sealed partial class DemucsConvLayer<T> : LayerBase<T>, IShapeContract
{
    private readonly int _inputChannels;
    private readonly int _outputChannels;
    private readonly int _kernelSize;
    private readonly int _stride;
    private readonly bool _transposed;

    // [out, in, K], or [in, out, K] when transposed.
    [TrainableParameter(Role = PersistentTensorRole.Weights)]
    private Tensor<T> _kernel;
    [TrainableParameter(Role = PersistentTensorRole.Biases)]
    private Tensor<T> _bias;

    /// <summary>Initializes the layer.</summary>
    /// <param name="inputChannels">Channels in.</param>
    /// <param name="outputChannels">Channels out.</param>
    /// <param name="kernelSize">Samples of the kernel.</param>
    /// <param name="stride">Samples between two of its positions.</param>
    /// <param name="transposed">Whether the convolution lengthens its input.</param>
    public DemucsConvLayer([LayerState] int inputChannels, [LayerState] int outputChannels, [LayerState] int kernelSize, [LayerState] int stride,
        [LayerState] bool transposed)
        : base(new[] { inputChannels, -1 }, new[] { outputChannels, -1 })
    {
        if (inputChannels <= 0) throw new ArgumentOutOfRangeException(nameof(inputChannels));
        if (outputChannels <= 0) throw new ArgumentOutOfRangeException(nameof(outputChannels));
        if (kernelSize <= 0) throw new ArgumentOutOfRangeException(nameof(kernelSize));
        if (stride <= 0) throw new ArgumentOutOfRangeException(nameof(stride));
        _inputChannels = inputChannels;
        _outputChannels = outputChannels;
        _kernelSize = kernelSize;
        _stride = stride;
        _transposed = transposed;

        var random = RandomSeed.HasValue
            ? AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(RandomSeed.Value)
            : AiDotNet.Tensors.Helpers.RandomHelper.CreateSecureRandom();
        var shape = transposed ? new[] { inputChannels, outputChannels, kernelSize } : new[] { outputChannels, inputChannels, kernelSize };
        (_kernel, _bias) = DemucsOperations<T>.Convolution(random, shape, outputChannels);
        RegisterTrainableParameter(_kernel, PersistentTensorRole.Weights);
        RegisterTrainableParameter(_bias, PersistentTensorRole.Biases);
    }

    internal Tensor<T> Kernel => _kernel;
    internal Tensor<T> Bias => _bias;

    /// <inheritdoc />
    public override bool SupportsTraining => true;

    /// <inheritdoc />
    public IReadOnlyList<OutputAxisContract>? OutputAxesFor(int inputRank)
        => inputRank != 3 || _transposed ? null :
        [
            new(TensorAxis.Batch, AxisRelation.Same(TensorAxis.Batch)),
            new(TensorAxis.Channels, AxisRelation.Fixed(_outputChannels)),
            new(TensorAxis.Time, AxisRelation.Window(TensorAxis.Time, kernel: _kernelSize, stride: _stride, padding: 0)),
        ];

    /// <inheritdoc />
    protected override Tensor<T> ForwardTraced(Tensor<T> input)
    {
        if (input.Rank != 3 || input.Shape[1] != _inputChannels)
            throw new ArgumentException($"Expected [batch, {_inputChannels}, samples], got [{string.Join(",", input.Shape.ToArray())}].", nameof(input));
        var x = _transposed
            ? Engine.TensorConvTranspose1D(input, _kernel, _stride, 0, 0)
            : Engine.Conv1D(input, _kernel, _stride, 0, 1);
        return DemucsOperations<T>.AddPerChannel(x, _bias);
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
        metadata["InputChannels"] = _inputChannels.ToString(culture);
        metadata["OutputChannels"] = _outputChannels.ToString(culture);
        metadata["KernelSize"] = _kernelSize.ToString(culture);
        metadata["Stride"] = _stride.ToString(culture);
        metadata["Transposed"] = _transposed.ToString(culture);
        return metadata;
    }
}
