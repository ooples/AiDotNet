using AiDotNet.Attributes;
using AiDotNet.Audio.SourceSeparation;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks.Layers;

namespace AiDotNet.Audio.Enhancement;

/// <summary>
/// A temporal convolution block of FullSubNet+'s full-band extractor (Chen et al. 2022, Sec. 2.2) over <c>[B, F, T]</c>: every
/// frame is widened, each channel is filtered over time, and the result is narrowed and added to the input.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para><b>For Beginners:</b> A stack of these blocks, each with a wider reach, follows sounds over time as an LSTM would, but faster.</para>
/// </remarks>
[TensorLayout(TensorAxis.Batch, TensorAxis.Channels, TensorAxis.Time, Direction = TensorLayoutDirection.Input)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Channels, TensorAxis.Time, Direction = TensorLayoutDirection.Output)]
[AutoParameters]
internal sealed partial class FullSubNetBlockLayer<T> : LayerBase<T>, IShapeContract
{
    private const int KernelSize = 3;
    private const double Epsilon = 1e-8;
    private const double InitialSlope = 0.25;

    private readonly int _channels;
    private readonly int _hidden;
    private readonly int _dilation;

    private readonly FullSubNetDepthwiseLayer<T> _depthwise;
    [TrainableParameter(Role = PersistentTensorRole.Weights)]
    private Tensor<T> _inKernel;
    [TrainableParameter(Role = PersistentTensorRole.Biases)]
    private Tensor<T> _inBias;
    [TrainableParameter(Role = PersistentTensorRole.Weights)]
    private Tensor<T> _inSlope;
    [TrainableParameter(Role = PersistentTensorRole.Weights)]
    private Tensor<T> _inGain;
    [TrainableParameter(Role = PersistentTensorRole.Biases)]
    private Tensor<T> _inOffset;
    [TrainableParameter(Role = PersistentTensorRole.Weights)]
    private Tensor<T> _outSlope;
    [TrainableParameter(Role = PersistentTensorRole.Weights)]
    private Tensor<T> _outGain;
    [TrainableParameter(Role = PersistentTensorRole.Biases)]
    private Tensor<T> _outOffset;
    [TrainableParameter(Role = PersistentTensorRole.Weights)]
    private Tensor<T> _outKernel;
    [TrainableParameter(Role = PersistentTensorRole.Biases)]
    private Tensor<T> _outBias;

    /// <summary>Initializes the block.</summary>
    /// <param name="channels">Channels in and out.</param>
    /// <param name="hidden">Channels between.</param>
    /// <param name="dilation">Distance between two frames that the filter reads.</param>
    public FullSubNetBlockLayer([LayerState] int channels, [LayerState] int hidden, [LayerState] int dilation)
        : base(new[] { channels, -1 }, new[] { channels, -1 })
    {
        if (channels <= 0) throw new ArgumentOutOfRangeException(nameof(channels));
        if (hidden <= 0) throw new ArgumentOutOfRangeException(nameof(hidden));
        if (dilation <= 0) throw new ArgumentOutOfRangeException(nameof(dilation));
        _channels = channels;
        _hidden = hidden;
        _dilation = dilation;
        _depthwise = new FullSubNetDepthwiseLayer<T>(hidden, KernelSize, dilation);

        var random = RandomSeed.HasValue
            ? AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(RandomSeed.Value)
            : AiDotNet.Tensors.Helpers.RandomHelper.CreateSecureRandom();
        (_inKernel, _inBias) = FirstWeights(random, new[] { hidden, channels, 1 });
        (_outKernel, _outBias) = FirstWeights(random, new[] { channels, hidden, 1 });
        _inSlope = DemucsOperations<T>.Filled(InitialSlope, 1);
        _outSlope = DemucsOperations<T>.Filled(InitialSlope, 1);
        _inGain = DemucsOperations<T>.Filled(1, hidden);
        _outGain = DemucsOperations<T>.Filled(1, hidden);
        _inOffset = new Tensor<T>(new[] { hidden });
        _outOffset = new Tensor<T>(new[] { hidden });
        foreach (var weight in new[] { _inKernel, _inSlope, _inGain, _outSlope, _outGain, _outKernel }) RegisterTrainableParameter(weight, PersistentTensorRole.Weights);
        foreach (var bias in new[] { _inBias, _inOffset, _outOffset, _outBias }) RegisterTrainableParameter(bias, PersistentTensorRole.Biases);
    }

    /// <summary>In torch's order: the first convolution, its slope and norm, the filter, its slope and norm, and the last convolution.</summary>
    internal IReadOnlyList<Tensor<T>> Weights
        => [_inKernel, _inBias, _inSlope, _inGain, _inOffset, .. _depthwise.Weights, _outSlope, _outGain, _outOffset, _outKernel, _outBias];

    /// <summary>Torch's default first weights of a convolution: uniform, up to one over the root of the inputs of an output.</summary>
    internal static (Tensor<T> Kernel, Tensor<T> Bias) FirstWeights(Random random, int[] shape)
    {
        double bound = 1.0 / Math.Sqrt(shape[1] * shape[2]);
        Tensor<T> Uniform(params int[] of)
        {
            var values = new double[of.Aggregate(1, (a, b) => a * b)];
            for (int i = 0; i < values.Length; i++) values[i] = ((2 * random.NextDouble()) - 1) * bound;
            return new Tensor<double>(values, of).Cast<T>();
        }

        return (Uniform(shape), Uniform(shape[0]));
    }

    /// <summary>The axes of a layer that keeps <c>[B, F, T]</c>.</summary>
    internal static IReadOnlyList<OutputAxisContract>? SameAxes(int inputRank)
        => inputRank != 3 ? null :
        [
            new(TensorAxis.Batch, AxisRelation.Same(TensorAxis.Batch)),
            new(TensorAxis.Channels, AxisRelation.Same(TensorAxis.Channels)),
            new(TensorAxis.Time, AxisRelation.Same(TensorAxis.Time)),
        ];

    /// <inheritdoc />
    public override bool SupportsTraining => true;

    /// <inheritdoc />
    public IReadOnlyList<OutputAxisContract>? OutputAxesFor(int inputRank) => SameAxes(inputRank);

    /// <inheritdoc />
    protected override Tensor<T> ForwardTraced(Tensor<T> input)
    {
        if (input.Rank != 3 || input.Shape[1] != _channels)
            throw new ArgumentException($"Expected [batch, {_channels}, time], got [{string.Join(",", input.Shape.ToArray())}].", nameof(input));
        EnsureInitializedFromInput(input);
        var x = DemucsOperations<T>.AddPerChannel(Engine.Conv1D(input, _inKernel, 1, 0, 1), _inBias);
        x = DemucsOperations<T>.Normalize(Sloped(x, _inSlope), _inGain, _inOffset, Epsilon);
        x = _depthwise.Forward(Engine.TensorConstantPad(x, new[] { _dilation, _dilation }, NumOps.Zero));
        x = DemucsOperations<T>.Normalize(Sloped(x, _outSlope), _outGain, _outOffset, Epsilon);
        return Engine.TensorAdd(input, DemucsOperations<T>.AddPerChannel(Engine.Conv1D(x, _outKernel, 1, 0, 1), _outBias));
    }

    // PReLU with one slope for every channel.
    private Tensor<T> Sloped(Tensor<T> x, Tensor<T> slope)
        => Engine.TensorSubtract(Engine.ReLU(x), Engine.TensorMultiply(Engine.ReLU(Engine.TensorNegate(x)),
            Engine.TensorBroadcastTo(Engine.Reshape(slope, new[] { 1, 1, 1 }), x.Shape.ToArray())));

    /// <inheritdoc />
    public override void SetTrainingMode(bool isTraining)
    {
        base.SetTrainingMode(isTraining);
        _depthwise.SetTrainingMode(isTraining);
    }

    /// <inheritdoc />
    public override void ResetState() => _depthwise.ResetState();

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
