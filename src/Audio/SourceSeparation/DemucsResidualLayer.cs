using AiDotNet.Attributes;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks.Layers;

namespace AiDotNet.Audio.SourceSeparation;

/// <summary>
/// One compressed residual branch of Hybrid Demucs (Defossez 2021, Sec. 3.3) over <c>[B, C, T]</c>: a dilated convolution to few
/// channels, a gated one back, and a small learned scale, added to the input.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para><b>For Beginners:</b> The branch looks at a wider stretch of the sound through a narrow opening and adds a small correction.</para>
/// </remarks>
[TensorLayout(TensorAxis.Batch, TensorAxis.Channels, TensorAxis.Time, Direction = TensorLayoutDirection.Input)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Channels, TensorAxis.Time, Direction = TensorLayoutDirection.Output)]
[AutoParameters]
internal sealed partial class DemucsResidualLayer<T> : LayerBase<T>, IShapeContract
{
    private const double InitialScale = 1e-3;

    private readonly int _channels;
    private readonly int _hidden;
    private readonly int _dilation;

    [TrainableParameter(Role = PersistentTensorRole.Weights)]
    private Tensor<T> _inKernel;
    [TrainableParameter(Role = PersistentTensorRole.Biases)]
    private Tensor<T> _inBias;
    [TrainableParameter(Role = PersistentTensorRole.Weights)]
    private Tensor<T> _inGain;
    [TrainableParameter(Role = PersistentTensorRole.Biases)]
    private Tensor<T> _inOffset;
    [TrainableParameter(Role = PersistentTensorRole.Weights)]
    private Tensor<T> _outKernel;
    [TrainableParameter(Role = PersistentTensorRole.Biases)]
    private Tensor<T> _outBias;
    [TrainableParameter(Role = PersistentTensorRole.Weights)]
    private Tensor<T> _outGain;
    [TrainableParameter(Role = PersistentTensorRole.Biases)]
    private Tensor<T> _outOffset;
    [TrainableParameter(Role = PersistentTensorRole.Weights)]
    private Tensor<T> _scale;

    /// <summary>Initializes the branch.</summary>
    /// <param name="channels">Channels in and out.</param>
    /// <param name="hidden">Channels between the convolutions.</param>
    /// <param name="dilation">Samples between two that the first convolution reads.</param>
    public DemucsResidualLayer([LayerState] int channels, [LayerState] int hidden, [LayerState] int dilation)
        : base(new[] { channels, -1 }, new[] { channels, -1 })
    {
        if (channels <= 0) throw new ArgumentOutOfRangeException(nameof(channels));
        if (hidden <= 0) throw new ArgumentOutOfRangeException(nameof(hidden));
        if (dilation <= 0) throw new ArgumentOutOfRangeException(nameof(dilation));
        _channels = channels;
        _hidden = hidden;
        _dilation = dilation;

        var random = RandomSeed.HasValue
            ? AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(RandomSeed.Value)
            : AiDotNet.Tensors.Helpers.RandomHelper.CreateSecureRandom();
        (_inKernel, _inBias) = DemucsOperations<T>.Convolution(random, new[] { hidden, channels, 3 }, hidden);
        (_outKernel, _outBias) = DemucsOperations<T>.Convolution(random, new[] { 2 * channels, hidden, 1 }, 2 * channels);
        _inGain = DemucsOperations<T>.Filled(1, hidden);
        _inOffset = new Tensor<T>(new[] { hidden });
        _outGain = DemucsOperations<T>.Filled(1, 2 * channels);
        _outOffset = new Tensor<T>(new[] { 2 * channels });
        _scale = DemucsOperations<T>.Filled(InitialScale, channels);
        foreach (var weight in new[] { _inKernel, _inGain, _outKernel, _outGain, _scale }) RegisterTrainableParameter(weight, PersistentTensorRole.Weights);
        foreach (var bias in new[] { _inBias, _inOffset, _outBias, _outOffset }) RegisterTrainableParameter(bias, PersistentTensorRole.Biases);
    }

    /// <summary>Kernel, bias, gain and offset of the first convolution, those of the second, and the scale.</summary>
    internal IReadOnlyList<Tensor<T>> Weights => [_inKernel, _inBias, _inGain, _inOffset, _outKernel, _outBias, _outGain, _outOffset, _scale];

    /// <inheritdoc />
    public override bool SupportsTraining => true;

    /// <inheritdoc />
    public IReadOnlyList<OutputAxisContract>? OutputAxesFor(int inputRank)
        => inputRank != 3 ? null :
        [
            new(TensorAxis.Batch, AxisRelation.Same(TensorAxis.Batch)),
            new(TensorAxis.Channels, AxisRelation.Same(TensorAxis.Channels)),
            new(TensorAxis.Time, AxisRelation.Same(TensorAxis.Time)),
        ];

    /// <inheritdoc />
    protected override Tensor<T> ForwardTraced(Tensor<T> input)
    {
        if (input.Rank != 3 || input.Shape[1] != _channels)
            throw new ArgumentException($"Expected [batch, {_channels}, time], got [{string.Join(",", input.Shape.ToArray())}].", nameof(input));
        var x = DemucsOperations<T>.AddPerChannel(Engine.Conv1D(input, _inKernel, 1, _dilation, _dilation), _inBias);
        x = DemucsOperations<T>.Gelu(DemucsOperations<T>.Normalize(x, _inGain, _inOffset));
        x = DemucsOperations<T>.AddPerChannel(Engine.Conv1D(x, _outKernel, 1, 0, 1), _outBias);
        x = DemucsOperations<T>.Gate(DemucsOperations<T>.Normalize(x, _outGain, _outOffset));
        return Engine.TensorAdd(input, DemucsOperations<T>.ScalePerChannel(x, _scale));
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
        metadata["Hidden"] = _hidden.ToString(culture);
        metadata["Dilation"] = _dilation.ToString(culture);
        return metadata;
    }
}
