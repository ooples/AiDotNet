using AiDotNet.Attributes;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks.Layers;

namespace AiDotNet.Audio.Enhancement;

/// <summary>
/// TF-GridNet (Wang et al. 2023, Sec. 2): the real and imaginary parts of a mixture's spectrogram <c>[B, 2, F, T]</c> to those of
/// every source, <c>[B, 2 x sources, F, T]</c>.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para><b>For Beginners:</b> Every point of the time-pitch grid becomes a small vector. A stack of blocks compares the points along
/// both directions, and a last layer writes the spectrogram of each source.</para>
/// </remarks>
[TensorLayout(TensorAxis.Batch, TensorAxis.Channels, TensorAxis.Height, TensorAxis.Width, Direction = TensorLayoutDirection.Input)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Channels, TensorAxis.Height, TensorAxis.Width, Direction = TensorLayoutDirection.Output)]
[AutoParameters]
internal sealed partial class TFGridNetNetworkLayer<T> : LayerBase<T>, IShapeContract
{
    private const int KernelSize = 3;

    private readonly int _bins;
    private readonly int _sources;
    private readonly int _channels;
    private readonly int _depth;
    private readonly int _bandUnits;
    private readonly int _frameUnits;
    private readonly int _heads;
    private readonly int _attentionDim;
    private readonly int _windowSize;
    private readonly int _windowStride;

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
    private readonly GridNetBlockLayer<T>[] _blocks;

    /// <summary>Initializes the network.</summary>
    /// <param name="bins">Frequencies.</param>
    /// <param name="sources">Sources to write.</param>
    /// <param name="channels">Width of a time-frequency unit's vector.</param>
    /// <param name="depth">Blocks.</param>
    /// <param name="bandUnits">LSTM units in each direction over the frequencies.</param>
    /// <param name="frameUnits">LSTM units in each direction over the frames.</param>
    /// <param name="heads">Attention heads.</param>
    /// <param name="attentionDim">Approximate width of a head's queries and keys.</param>
    /// <param name="windowSize">Neighboring units an LSTM reads at once.</param>
    /// <param name="windowStride">Units between two of its steps.</param>
    public TFGridNetNetworkLayer([LayerState] int bins, [LayerState] int sources, [LayerState] int channels, [LayerState] int depth,
        [LayerState] int bandUnits, [LayerState] int frameUnits, [LayerState] int heads, [LayerState] int attentionDim,
        [LayerState] int windowSize, [LayerState] int windowStride)
        : base(new[] { 2, bins, -1 }, new[] { 2 * sources, bins, -1 })
    {
        if (bins <= 0) throw new ArgumentOutOfRangeException(nameof(bins));
        if (sources <= 0) throw new ArgumentOutOfRangeException(nameof(sources));
        if (channels <= 0) throw new ArgumentOutOfRangeException(nameof(channels));
        if (depth <= 0) throw new ArgumentOutOfRangeException(nameof(depth));
        _bins = bins;
        _sources = sources;
        _channels = channels;
        _depth = depth;
        _bandUnits = bandUnits;
        _frameUnits = frameUnits;
        _heads = heads;
        _attentionDim = attentionDim;
        _windowSize = windowSize;
        _windowStride = windowStride;

        var random = RandomSeed.HasValue
            ? AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(RandomSeed.Value)
            : AiDotNet.Tensors.Helpers.RandomHelper.CreateSecureRandom();
        Tensor<T> Uniform(int fan, params int[] shape)
        {
            var values = new double[shape.Aggregate(1, (a, b) => a * b)];
            for (int i = 0; i < values.Length; i++) values[i] = ((2 * random.NextDouble()) - 1) / Math.Sqrt(fan);
            return new Tensor<double>(values, shape).Cast<T>();
        }

        // torch counts a transposed kernel's outputs as what it reads.
        int read = 2 * KernelSize * KernelSize, written = 2 * sources * KernelSize * KernelSize;
        _inKernel = Uniform(read, channels, 2, KernelSize, KernelSize);
        _inBias = Uniform(read, channels);
        _inGain = Engine.TensorAddScalar(new Tensor<T>(new[] { channels }), NumOps.One);
        _inOffset = new Tensor<T>(new[] { channels });
        _outKernel = Uniform(written, channels, 2 * sources, KernelSize, KernelSize);
        _outBias = Uniform(written, 2 * sources);
        foreach (var weight in new[] { _inKernel, _inGain, _outKernel }) RegisterTrainableParameter(weight, PersistentTensorRole.Weights);
        foreach (var bias in new[] { _inBias, _inOffset, _outBias }) RegisterTrainableParameter(bias, PersistentTensorRole.Biases);
        _blocks = Enumerable.Range(0, depth)
            .Select(_ => new GridNetBlockLayer<T>(channels, bins, bandUnits, frameUnits, heads, attentionDim, windowSize, windowStride)).ToArray();
    }

    /// <summary>Kernel, bias, gain and offset of the first convolution.</summary>
    internal IReadOnlyList<Tensor<T>> In => [_inKernel, _inBias, _inGain, _inOffset];
    /// <summary>Kernel and bias of the last one.</summary>
    internal IReadOnlyList<Tensor<T>> Out => [_outKernel, _outBias];
    internal IReadOnlyList<GridNetBlockLayer<T>> Blocks => _blocks;

    /// <inheritdoc />
    public override bool SupportsTraining => true;

    /// <inheritdoc />
    public IReadOnlyList<OutputAxisContract>? OutputAxesFor(int inputRank)
        => inputRank != 4 ? null :
        [
            new(TensorAxis.Batch, AxisRelation.Same(TensorAxis.Batch)),
            new(TensorAxis.Channels, AxisRelation.Fixed(2 * _sources)),
            new(TensorAxis.Height, AxisRelation.Same(TensorAxis.Height)),
            new(TensorAxis.Width, AxisRelation.Same(TensorAxis.Width)),
        ];

    /// <inheritdoc />
    protected override Tensor<T> ForwardTraced(Tensor<T> input)
    {
        if (input.Rank != 4 || input.Shape[1] != 2 || input.Shape[2] != _bins)
            throw new ArgumentException($"Expected [batch, 2, {_bins}, time], got [{string.Join(",", input.Shape.ToArray())}].", nameof(input));
        EnsureInitializedFromInput(input);
        int[] ones = { 1, 1 }, turned = { 0, 1, 3, 2 };
        Tensor<T> PerChannel(Tensor<T> of, Tensor<T> like)
            => Engine.TensorBroadcastTo(Engine.Reshape(of, new[] { 1, of.Length, 1, 1 }), like.Shape.ToArray());

        var x = Engine.Conv2D(Engine.TensorPermute(input, turned).Contiguous(), _inKernel, ones, ones, ones);   // [B, D, T, F]
        x = Engine.TensorAdd(x, PerChannel(_inBias, x));
        // One group: zero mean and unit variance over the whole recording.
        var shape = x.Shape.ToArray();
        var whole = new[] { 1, 2, 3 };
        x = Engine.TensorSubtract(x, Engine.TensorBroadcastTo(Engine.ReduceMean(x, whole, keepDims: true), shape));
        var deviation = Engine.TensorSqrt(Engine.TensorAddScalar(Engine.ReduceMean(Engine.TensorSquare(x), whole, keepDims: true), NumOps.FromDouble(1e-5)));
        x = Engine.TensorDivide(x, Engine.TensorBroadcastTo(deviation, shape));
        x = Engine.TensorAdd(Engine.TensorMultiply(x, PerChannel(_inGain, x)), PerChannel(_inOffset, x));

        foreach (var block in _blocks) x = block.Forward(x);
        x = Engine.ConvTranspose2D(x, _outKernel, ones, ones, new[] { 0, 0 });
        return Engine.TensorPermute(Engine.TensorAdd(x, PerChannel(_outBias, x)), turned).Contiguous();
    }

    /// <inheritdoc />
    public override void SetTrainingMode(bool isTraining)
    {
        base.SetTrainingMode(isTraining);
        foreach (var block in _blocks) block.SetTrainingMode(isTraining);
    }

    /// <inheritdoc />
    public override void ResetState()
    {
        foreach (var block in _blocks) block.ResetState();
    }

    /// <inheritdoc />
    internal override Dictionary<string, string> GetMetadata()
    {
        var culture = System.Globalization.CultureInfo.InvariantCulture;
        var metadata = base.GetMetadata();
        metadata["Bins"] = _bins.ToString(culture);
        metadata["Sources"] = _sources.ToString(culture);
        metadata["Channels"] = _channels.ToString(culture);
        metadata["Depth"] = _depth.ToString(culture);
        metadata["BandUnits"] = _bandUnits.ToString(culture);
        metadata["FrameUnits"] = _frameUnits.ToString(culture);
        metadata["Heads"] = _heads.ToString(culture);
        metadata["AttentionDim"] = _attentionDim.ToString(culture);
        metadata["WindowSize"] = _windowSize.ToString(culture);
        metadata["WindowStride"] = _windowStride.ToString(culture);
        return metadata;
    }
}
