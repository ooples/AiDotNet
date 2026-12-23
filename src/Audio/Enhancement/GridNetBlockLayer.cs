using AiDotNet.ActivationFunctions;
using AiDotNet.Attributes;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks.Layers;

namespace AiDotNet.Audio.Enhancement;

/// <summary>
/// A TF-GridNet block (Wang et al. 2023, Sec. 2.2) over <c>[B, D, T, F]</c>: a bidirectional LSTM over the frequencies of every
/// frame, one over the frames of every frequency, and self-attention between whole frames, each added to its input.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para><b>For Beginners:</b> The block reads a sound's time-pitch grid row by row, then column by column, and then compares
/// moments that are far apart.</para>
/// </remarks>
[TensorLayout(TensorAxis.Batch, TensorAxis.Channels, TensorAxis.Height, TensorAxis.Width, Direction = TensorLayoutDirection.Input)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Channels, TensorAxis.Height, TensorAxis.Width, Direction = TensorLayoutDirection.Output)]
[AutoParameters]
internal sealed partial class GridNetBlockLayer<T> : LayerBase<T>, IShapeContract
{
    private const double Epsilon = 1e-5;

    private readonly int _channels;
    private readonly int _bins;
    private readonly int _bandUnits;
    private readonly int _frameUnits;
    private readonly int _heads;
    private readonly int _attentionDim;
    private readonly int _kernelSize;
    private readonly int _stride;
    private readonly int _queryChannels;

    // Over the frequencies, then over the frames; forward and backward.
    [SubLayerInput("1, 1, _channels * _kernelSize")]
    private readonly LSTMLayer<T> _bandAhead;
    [SubLayerInput("1, 1, _channels * _kernelSize")]
    private readonly LSTMLayer<T> _bandBehind;
    [SubLayerInput("1, 1, _channels * _kernelSize")]
    private readonly LSTMLayer<T> _frameAhead;
    [SubLayerInput("1, 1, _channels * _kernelSize")]
    private readonly LSTMLayer<T> _frameBehind;

    [TrainableParameter(Role = PersistentTensorRole.Weights)]
    private Tensor<T> _bandKernel;
    [TrainableParameter(Role = PersistentTensorRole.Biases)]
    private Tensor<T> _bandBias;
    [TrainableParameter(Role = PersistentTensorRole.Weights)]
    private Tensor<T> _frameKernel;
    [TrainableParameter(Role = PersistentTensorRole.Biases)]
    private Tensor<T> _frameBias;
    // One gain and one offset per channel: the bands' norm, then the frames'.
    [TrainableParameter(Role = PersistentTensorRole.Weights)]
    private Tensor<T> _normGains;
    [TrainableParameter(Role = PersistentTensorRole.Biases)]
    private Tensor<T> _normOffsets;

    // Queries, keys and values of every head side by side, then the projection of the attended heads. Every head has its own
    // slope, and its own gain and offset per channel and frequency.
    [TrainableParameter(Role = PersistentTensorRole.Weights)]
    private Tensor<T> _projection;
    [TrainableParameter(Role = PersistentTensorRole.Biases)]
    private Tensor<T> _projectionBias;
    [TrainableParameter(Role = PersistentTensorRole.Weights)]
    private Tensor<T> _slopes;
    [TrainableParameter(Role = PersistentTensorRole.Weights)]
    private Tensor<T> _gains;
    [TrainableParameter(Role = PersistentTensorRole.Biases)]
    private Tensor<T> _offsets;
    [TrainableParameter(Role = PersistentTensorRole.Weights)]
    private Tensor<T> _outProjection;
    [TrainableParameter(Role = PersistentTensorRole.Biases)]
    private Tensor<T> _outBias;
    [TrainableParameter(Role = PersistentTensorRole.Weights)]
    private Tensor<T> _outSlope;
    [TrainableParameter(Role = PersistentTensorRole.Weights)]
    private Tensor<T> _outGain;
    [TrainableParameter(Role = PersistentTensorRole.Biases)]
    private Tensor<T> _outOffset;

    /// <summary>Initializes the block.</summary>
    /// <param name="channels">Channels of every time-frequency unit, D.</param>
    /// <param name="bins">Frequencies, F.</param>
    /// <param name="bandUnits">LSTM units in each direction over the frequencies.</param>
    /// <param name="frameUnits">LSTM units in each direction over the frames.</param>
    /// <param name="heads">Attention heads, L.</param>
    /// <param name="attentionDim">Approximate width of a head's queries and keys; a frequency gets its share, rounded up.</param>
    /// <param name="kernelSize">Neighboring units an LSTM reads at once, I.</param>
    /// <param name="stride">Units between two of its steps, J.</param>
    public GridNetBlockLayer([LayerState] int channels, [LayerState] int bins, [LayerState] int bandUnits, [LayerState] int frameUnits,
        [LayerState] int heads, [LayerState] int attentionDim, [LayerState] int kernelSize, [LayerState] int stride)
        : base(new[] { channels, -1, bins }, new[] { channels, -1, bins })
    {
        if (channels <= 0) throw new ArgumentOutOfRangeException(nameof(channels));
        if (bins <= 0) throw new ArgumentOutOfRangeException(nameof(bins));
        if (bandUnits <= 0) throw new ArgumentOutOfRangeException(nameof(bandUnits));
        if (frameUnits <= 0) throw new ArgumentOutOfRangeException(nameof(frameUnits));
        if (heads <= 0 || channels % heads != 0) throw new ArgumentException($"{heads} heads cannot share {channels} channels.", nameof(heads));
        if (attentionDim <= 0) throw new ArgumentOutOfRangeException(nameof(attentionDim));
        if (kernelSize <= 0) throw new ArgumentOutOfRangeException(nameof(kernelSize));
        if (stride <= 0 || stride > kernelSize) throw new ArgumentOutOfRangeException(nameof(stride), stride, "The stride must be between 1 and the kernel size.");
        _channels = channels;
        _bins = bins;
        _bandUnits = bandUnits;
        _frameUnits = frameUnits;
        _heads = heads;
        _attentionDim = attentionDim;
        _kernelSize = kernelSize;
        _stride = stride;
        _queryChannels = ((attentionDim - 1) / bins) + 1;

        LSTMLayer<T> Lstm(int units) => new(units, (IActivationFunction<T>?)null);
        _bandAhead = Lstm(bandUnits);
        _bandBehind = Lstm(bandUnits);
        _frameAhead = Lstm(frameUnits);
        _frameBehind = Lstm(frameUnits);

        var random = RandomSeed.HasValue
            ? AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(RandomSeed.Value)
            : AiDotNet.Tensors.Helpers.RandomHelper.CreateSecureRandom();
        Tensor<T> Uniform(int fan, params int[] shape)
        {
            var values = new double[shape.Aggregate(1, (a, b) => a * b)];
            for (int i = 0; i < values.Length; i++) values[i] = ((2 * random.NextDouble()) - 1) / Math.Sqrt(fan);
            return new Tensor<double>(values, shape).Cast<T>();
        }

        Tensor<T> Filled(double value, params int[] shape) => Engine.TensorAddScalar(new Tensor<T>(shape), NumOps.FromDouble(value));

        int all = (2 * _queryChannels * heads) + channels;
        _bandKernel = Uniform(channels * kernelSize, 2 * bandUnits, channels, kernelSize, 1);
        _bandBias = Uniform(channels * kernelSize, channels);
        _frameKernel = Uniform(channels * kernelSize, 2 * frameUnits, channels, kernelSize, 1);
        _frameBias = Uniform(channels * kernelSize, channels);
        _normGains = Filled(1, 2, channels);
        _normOffsets = new Tensor<T>(new[] { 2, channels });
        _projection = Uniform(channels, all, channels, 1, 1);
        _projectionBias = Uniform(channels, all);
        _slopes = Filled(0.25, 3 * heads);
        _gains = Filled(1, all, bins);
        _offsets = new Tensor<T>(new[] { all, bins });
        _outProjection = Uniform(channels, channels, channels, 1, 1);
        _outBias = Uniform(channels, channels);
        _outSlope = Filled(0.25, 1);
        _outGain = Filled(1, channels, bins);
        _outOffset = new Tensor<T>(new[] { channels, bins });
        foreach (var weight in new[] { _bandKernel, _frameKernel, _normGains, _projection, _slopes, _gains, _outProjection, _outSlope, _outGain })
            RegisterTrainableParameter(weight, PersistentTensorRole.Weights);
        foreach (var bias in new[] { _bandBias, _frameBias, _normOffsets, _projectionBias, _offsets, _outBias, _outOffset })
            RegisterTrainableParameter(bias, PersistentTensorRole.Biases);
    }

    /// <summary>Over the frequencies forward and backward, then over the frames.</summary>
    internal IReadOnlyList<LSTMLayer<T>> Lstms => [_bandAhead, _bandBehind, _frameAhead, _frameBehind];
    /// <summary>Kernel and bias of the frequencies' transposed convolution, then of the frames'.</summary>
    internal IReadOnlyList<Tensor<T>> Deconvolutions => [_bandKernel, _bandBias, _frameKernel, _frameBias];
    /// <summary>Gains and offsets <c>[2, D]</c>.</summary>
    internal IReadOnlyList<Tensor<T>> Norms => [_normGains, _normOffsets];
    /// <summary>Kernel, bias, slopes, gains and offsets of the queries, keys and values.</summary>
    internal IReadOnlyList<Tensor<T>> Attention => [_projection, _projectionBias, _slopes, _gains, _offsets];
    /// <summary>The same of the projection after the attention.</summary>
    internal IReadOnlyList<Tensor<T>> Out => [_outProjection, _outBias, _outSlope, _outGain, _outOffset];
    /// <summary>Channels of a head's queries, and of its keys.</summary>
    internal int QueryChannels => _queryChannels;

    /// <inheritdoc />
    public override bool SupportsTraining => true;

    /// <inheritdoc />
    public IReadOnlyList<OutputAxisContract>? OutputAxesFor(int inputRank)
        => inputRank != 4 ? null :
        [
            new(TensorAxis.Batch, AxisRelation.Same(TensorAxis.Batch)),
            new(TensorAxis.Channels, AxisRelation.Same(TensorAxis.Channels)),
            new(TensorAxis.Height, AxisRelation.Same(TensorAxis.Height)),
            new(TensorAxis.Width, AxisRelation.Same(TensorAxis.Width)),
        ];

    /// <inheritdoc />
    protected override Tensor<T> ForwardTraced(Tensor<T> input)
    {
        if (input.Rank != 4 || input.Shape[1] != _channels || input.Shape[3] != _bins)
            throw new ArgumentException($"Expected [batch, {_channels}, time, {_bins}], got [{string.Join(",", input.Shape.ToArray())}].", nameof(input));
        EnsureInitializedFromInput(input);
        int batch = input.Shape[0], frames = input.Shape[2], paddedFrames = Padded(frames), paddedBins = Padded(_bins);
        var x = paddedFrames == frames && paddedBins == _bins ? input
            : Engine.TensorConstantPad(input, new[] { 0, paddedBins - _bins, 0, paddedFrames - frames }, NumOps.Zero);

        // Rows [B * T, D, F], then columns [B * F, D, T].
        var rows = new[] { 0, 2, 1, 3 };
        var h = Engine.Reshape(Engine.TensorPermute(Normalize(x, 0), rows).Contiguous(), new[] { batch * paddedFrames, _channels, paddedBins });
        h = Engine.Reshape(Recurrent(h, _bandAhead, _bandBehind, _bandKernel, _bandBias), new[] { batch, paddedFrames, _channels, paddedBins });
        x = Engine.TensorAdd(x, Engine.TensorPermute(h, rows).Contiguous());
        h = Engine.Reshape(Engine.TensorPermute(Normalize(x, 1), new[] { 0, 3, 1, 2 }).Contiguous(), new[] { batch * paddedBins, _channels, paddedFrames });
        h = Engine.Reshape(Recurrent(h, _frameAhead, _frameBehind, _frameKernel, _frameBias), new[] { batch, paddedBins, _channels, paddedFrames });
        x = Engine.TensorAdd(x, Engine.TensorPermute(h, new[] { 0, 2, 3, 1 }).Contiguous());
        if (paddedFrames != frames || paddedBins != _bins)
            x = Engine.TensorSlice(x, new[] { 0, 0, 0, 0 }, new[] { batch, _channels, frames, _bins });
        return Engine.TensorAdd(x, Attend(x, batch, frames));
    }

    // The least length from there on that the strided windows cover.
    private int Padded(int length) => (Math.Max(0, length - _kernelSize + _stride - 1) / _stride * _stride) + _kernelSize;

    /// <summary>Zero mean and unit variance over the channels of every unit, then a gain and an offset per channel.</summary>
    private Tensor<T> Normalize(Tensor<T> x, int which)
    {
        Tensor<T> Row(Tensor<T> of) => Engine.Reshape(Engine.TensorSlice(of, new[] { which, 0 }, new[] { 1, _channels }), new[] { 1, _channels, 1, 1 });
        return Scaled(x, new[] { 1 }, Row(_normGains), Row(_normOffsets));
    }

    private Tensor<T> Scaled(Tensor<T> x, int[] axes, Tensor<T> gain, Tensor<T> offset)
    {
        var shape = x.Shape.ToArray();
        var centered = Engine.TensorSubtract(x, Engine.TensorBroadcastTo(Engine.ReduceMean(x, axes, keepDims: true), shape));
        var deviation = Engine.TensorSqrt(Engine.TensorAddScalar(
            Engine.ReduceMean(Engine.TensorSquare(centered), axes, keepDims: true), NumOps.FromDouble(Epsilon)));
        return Engine.TensorAdd(
            Engine.TensorMultiply(Engine.TensorDivide(centered, Engine.TensorBroadcastTo(deviation, shape)), Engine.TensorBroadcastTo(gain, shape)),
            Engine.TensorBroadcastTo(offset, shape));
    }

    /// <summary><c>[N, D, L]</c>: windows of neighbors through the LSTM, and back to single units with a transposed convolution.</summary>
    private Tensor<T> Recurrent(Tensor<T> x, LSTMLayer<T> ahead, LSTMLayer<T> behind, Tensor<T> kernel, Tensor<T> bias)
    {
        int count = x.Shape[0], length = x.Shape[2], steps = ((length - _kernelSize) / _stride) + 1;
        var at = new int[steps * _kernelSize];
        for (int i = 0; i < at.Length; i++) at[i] = ((i / _kernelSize) * _stride) + (i % _kernelSize);
        var windows = Engine.Reshape(Engine.TensorIndexSelect(x, new Tensor<int>(at, new[] { at.Length }), 2), new[] { count, _channels, steps, _kernelSize });
        windows = Engine.Reshape(Engine.TensorPermute(windows, new[] { 0, 2, 1, 3 }).Contiguous(), new[] { count, steps, _channels * _kernelSize });

        var time = new[] { 1 };
        var h = Engine.TensorConcatenate(new[] { ahead.Forward(windows), Engine.TensorFlip(behind.Forward(Engine.TensorFlip(windows, time)), time) }, 2);
        h = Engine.Reshape(Engine.TensorPermute(h, new[] { 0, 2, 1 }).Contiguous(), new[] { count, h.Shape[2], steps, 1 });
        h = Engine.Reshape(Engine.ConvTranspose2D(h, kernel, new[] { _stride, 1 }, new[] { 0, 0 }, new[] { 0, 0 }), new[] { count, _channels, length });
        return Engine.TensorAdd(h, Engine.TensorBroadcastTo(Engine.Reshape(bias, new[] { 1, _channels, 1 }), h.Shape.ToArray()));
    }

    private Tensor<T> Attend(Tensor<T> x, int batch, int frames)
    {
        int valueChannels = _channels / _heads;
        var all = Pointwise(x, _projection, _projectionBias);
        // A slope and statistics of its own for every head of the queries, keys and values.
        Tensor<T> Heads(int kind)
        {
            int width = kind == 2 ? valueChannels : _queryChannels, first = kind * _queryChannels * _heads;
            var parts = new Tensor<T>[_heads];
            for (int head = 0; head < _heads; head++)
            {
                int at = first + (head * width);
                var part = Activated(
                    Engine.TensorSlice(all, new[] { 0, at, 0, 0 }, new[] { batch, width, frames, _bins }),
                    Engine.TensorSlice(_slopes, new[] { (kind * _heads) + head }, new[] { 1 }),
                    Engine.TensorSlice(_gains, new[] { at, 0 }, new[] { width, _bins }),
                    Engine.TensorSlice(_offsets, new[] { at, 0 }, new[] { width, _bins }));
                parts[head] = Engine.Reshape(Engine.TensorPermute(part, new[] { 0, 2, 1, 3 }).Contiguous(), new[] { batch, 1, frames, width * _bins });
            }

            return _heads == 1 ? parts[0] : Engine.TensorConcatenate(parts, 1);
        }

        var attended = Engine.ScaledDotProductAttention(Heads(0), Heads(1), Heads(2), mask: null, scale: null, out _);   // [B, heads, T, D / heads * F]
        attended = Engine.Reshape(attended, new[] { batch, _heads, frames, valueChannels, _bins });
        attended = Engine.Reshape(Engine.TensorPermute(attended, new[] { 0, 1, 3, 2, 4 }).Contiguous(), new[] { batch, _channels, frames, _bins });
        return Activated(Pointwise(attended, _outProjection, _outBias), _outSlope, _outGain, _outOffset);
    }

    private Tensor<T> Pointwise(Tensor<T> x, Tensor<T> kernel, Tensor<T> bias)
    {
        var y = Engine.Conv2D(x, kernel, new[] { 1, 1 }, new[] { 0, 0 }, new[] { 1, 1 });
        return Engine.TensorAdd(y, Engine.TensorBroadcastTo(Engine.Reshape(bias, new[] { 1, bias.Length, 1, 1 }), y.Shape.ToArray()));
    }

    /// <summary>A PReLU, then normalization over the channels and frequencies of every frame.</summary>
    private Tensor<T> Activated(Tensor<T> x, Tensor<T> slope, Tensor<T> gain, Tensor<T> offset)
    {
        var shape = x.Shape.ToArray();
        x = Engine.TensorSubtract(Engine.ReLU(x), Engine.TensorMultiply(
            Engine.TensorBroadcastTo(Engine.Reshape(slope, new[] { 1, 1, 1, 1 }), shape), Engine.ReLU(Engine.TensorNegate(x))));
        var perBin = new[] { 1, shape[1], 1, _bins };
        return Scaled(x, new[] { 1, 3 }, Engine.Reshape(gain, perBin), Engine.Reshape(offset, perBin));
    }

    /// <inheritdoc />
    public override void SetTrainingMode(bool isTraining)
    {
        base.SetTrainingMode(isTraining);
        foreach (var layer in Lstms) layer.SetTrainingMode(isTraining);
    }

    /// <inheritdoc />
    public override void ResetState()
    {
        foreach (var layer in Lstms) layer.ResetState();
    }

    /// <inheritdoc />
    internal override Dictionary<string, string> GetMetadata()
    {
        var culture = System.Globalization.CultureInfo.InvariantCulture;
        var metadata = base.GetMetadata();
        metadata["Channels"] = _channels.ToString(culture);
        metadata["Bins"] = _bins.ToString(culture);
        metadata["BandUnits"] = _bandUnits.ToString(culture);
        metadata["FrameUnits"] = _frameUnits.ToString(culture);
        metadata["Heads"] = _heads.ToString(culture);
        metadata["AttentionDim"] = _attentionDim.ToString(culture);
        metadata["KernelSize"] = _kernelSize.ToString(culture);
        metadata["Stride"] = _stride.ToString(culture);
        return metadata;
    }
}
