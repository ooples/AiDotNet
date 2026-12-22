using AiDotNet.Attributes;
using AiDotNet.Audio.SourceSeparation;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks.Layers;

namespace AiDotNet.Audio.Effects;

/// <summary>
/// Demucs for speech enhancement (Defossez et al. 2020, Sec. 2): noisy recordings <c>[B, C, T]</c> to clean ones of the same length.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>The recording is scaled to unit deviation and resampled to a higher rate with a sinc filter. Strided convolutions
/// shorten it, LSTMs run over what is left, and transposed convolutions write the sound back, with a skip connection from
/// every encoder layer to its decoder layer.</para>
/// <para><b>For Beginners:</b> The network squeezes the sound into a short summary, follows it from start to end, and rebuilds the
/// voice from the summary without the noise.</para>
/// </remarks>
[TensorLayout(TensorAxis.Batch, TensorAxis.Channels, TensorAxis.Time, Direction = TensorLayoutDirection.Input)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Channels, TensorAxis.Time, Direction = TensorLayoutDirection.Output)]
[AutoParameters]
internal sealed partial class DemucsNoiseNetworkLayer<T> : LayerBase<T>, IShapeContract
{
    // Added to the deviation, so that near silence is not turned up.
    private const double Floor = 1e-3;
    // Zero crossings on each side of the sinc filter.
    private const int Crossings = 56;

    private readonly int _audioChannels;
    private readonly int _hidden;
    private readonly int _depth;
    private readonly int _kernelSize;
    private readonly int _stride;
    private readonly int _growth;
    private readonly int _lstmLayers;
    private readonly int _resample;

    // Two per level: the strided convolution and the 1x1 one before its gate.
    private readonly DemucsConvLayer<T>[] _encoder;
    private readonly LSTMLayer<T>[] _lstm;
    // Two per level, deepest first: the 1x1 convolution before its gate and the transposed one.
    private readonly DemucsConvLayer<T>[] _decoder;
    private readonly Tensor<T> _sinc;

    /// <summary>Initializes the network.</summary>
    /// <param name="audioChannels">Channels of the recordings.</param>
    /// <param name="hidden">Channels of the first level, H.</param>
    /// <param name="depth">Levels, L.</param>
    /// <param name="kernelSize">Kernel of the strided convolutions, K.</param>
    /// <param name="stride">Their stride, S.</param>
    /// <param name="growth">How much wider every level is than the last.</param>
    /// <param name="lstmLayers">LSTMs between the encoder and the decoder.</param>
    /// <param name="resample">Factor of the higher rate the network runs at, U: 1, 2 or 4.</param>
    public DemucsNoiseNetworkLayer([LayerState] int audioChannels, [LayerState] int hidden, [LayerState] int depth, [LayerState] int kernelSize,
        [LayerState] int stride, [LayerState] int growth, [LayerState] int lstmLayers, [LayerState] int resample)
        : base(new[] { audioChannels, -1 }, new[] { audioChannels, -1 })
    {
        if (audioChannels <= 0) throw new ArgumentOutOfRangeException(nameof(audioChannels));
        if (hidden <= 0) throw new ArgumentOutOfRangeException(nameof(hidden));
        if (depth <= 0) throw new ArgumentOutOfRangeException(nameof(depth));
        if (kernelSize <= 0) throw new ArgumentOutOfRangeException(nameof(kernelSize));
        if (stride <= 0 || stride > kernelSize) throw new ArgumentOutOfRangeException(nameof(stride), stride, "The stride must be between 1 and the kernel size.");
        if (growth <= 0) throw new ArgumentOutOfRangeException(nameof(growth));
        if (lstmLayers <= 0) throw new ArgumentOutOfRangeException(nameof(lstmLayers));
        if (resample is not (1 or 2 or 4)) throw new ArgumentOutOfRangeException(nameof(resample), resample, "The network runs at 1, 2 or 4 times the sample rate.");
        _audioChannels = audioChannels;
        _hidden = hidden;
        _depth = depth;
        _kernelSize = kernelSize;
        _stride = stride;
        _growth = growth;
        _lstmLayers = lstmLayers;
        _resample = resample;

        var widths = new int[depth];
        for (int level = 0; level < depth; level++) widths[level] = checked(level == 0 ? hidden : widths[level - 1] * growth);
        int Outer(int level) => level == 0 ? audioChannels : widths[level - 1];
        _encoder = Enumerable.Range(0, depth).SelectMany(level => new[]
        {
            new DemucsConvLayer<T>(Outer(level), widths[level], kernelSize, stride, false),
            new DemucsConvLayer<T>(widths[level], 2 * widths[level], 1, 1, false),
        }).ToArray();
        _lstm = Enumerable.Range(0, lstmLayers).Select(_ => new LSTMLayer<T>(widths[depth - 1], (IActivationFunction<T>?)null)).ToArray();
        _decoder = Enumerable.Range(0, depth).Reverse().SelectMany(level => new[]
        {
            new DemucsConvLayer<T>(widths[level], 2 * widths[level], 1, 1, false),
            new DemucsConvLayer<T>(widths[level], Outer(level), kernelSize, stride, true),
        }).ToArray();

        // The values halfway between the samples, under a Hann window.
        var sinc = new double[2 * Crossings];
        for (int i = 0; i < sinc.Length; i++)
        {
            double t = Math.PI * (i + 0.5 - Crossings);
            sinc[i] = Math.Sin(t) / t * 0.5 * (1 - Math.Cos(2 * Math.PI * ((2 * i) + 1) / (4 * Crossings)));
        }

        _sinc = new Tensor<double>(sinc, new[] { 1, 1, sinc.Length }).Cast<T>();
    }

    internal IReadOnlyList<DemucsConvLayer<T>> Encoder => _encoder;
    internal IReadOnlyList<LSTMLayer<T>> Lstm => _lstm;
    internal IReadOnlyList<DemucsConvLayer<T>> Decoder => _decoder;

    /// <summary>The least length from <paramref name="samples"/> on that the strided convolutions cover without a remainder.</summary>
    internal static int ValidLength(int samples, int depth, int kernelSize, int stride, int resample)
    {
        static long Up(long a, long b) => (a + b - 1) / b;
        long length = (long)samples * resample;
        for (int level = 0; level < depth; level++) length = Math.Max(1, length <= kernelSize ? 1 : Up(length - kernelSize, stride) + 1);
        for (int level = 0; level < depth; level++) length = ((length - 1) * stride) + kernelSize;
        return checked((int)Up(length, resample));
    }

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
        if (input.Rank != 3 || input.Shape[1] != _audioChannels || input.Shape[2] == 0)
            throw new ArgumentException($"Expected [batch, {_audioChannels}, samples], got [{string.Join(",", input.Shape.ToArray())}].", nameof(input));
        EnsureInitializedFromInput(input);
        var shape = input.Shape.ToArray();
        int samples = shape[2];

        // One level per recording, over all its channels.
        var time = new[] { 2 };
        var mono = Engine.ReduceMean(input, new[] { 1 }, keepDims: true);
        var centered = Engine.TensorSubtract(mono, Engine.TensorBroadcastTo(Engine.ReduceMean(mono, time, keepDims: true), mono.Shape.ToArray()));
        var variance = Engine.TensorMultiplyScalar(Engine.ReduceSum(Engine.TensorSquare(centered), time, keepDims: true),
            NumOps.FromDouble(1.0 / Math.Max(1, samples - 1)));
        // The tiny offset only keeps the root's gradient finite for silence.
        var level = Engine.TensorSqrt(Engine.TensorAddScalar(variance, NumOps.FromDouble(1e-20)));
        var x = Engine.TensorDivide(input, Engine.TensorBroadcastTo(Engine.TensorAddScalar(level, NumOps.FromDouble(Floor)), shape));

        int valid = ValidLength(samples, _depth, _kernelSize, _stride, _resample);
        if (valid > samples) x = Engine.TensorConstantPad(x, new[] { 0, valid - samples }, NumOps.Zero);
        for (int factor = _resample; factor > 1; factor /= 2) x = Upsample(x);

        var skips = new Tensor<T>[_depth];
        for (int i = 0; i < _depth; i++) skips[i] = x = DemucsOperations<T>.Gate(_encoder[(2 * i) + 1].Forward(Engine.ReLU(_encoder[2 * i].Forward(x))));

        var turned = new[] { 0, 2, 1 };
        x = Engine.TensorPermute(x, turned).Contiguous();
        foreach (var lstm in _lstm) x = lstm.Forward(x);
        x = Engine.TensorPermute(x, turned).Contiguous();

        for (int i = 0; i < _depth; i++)
        {
            var skip = skips[_depth - 1 - i];
            if (skip.Shape[2] > x.Shape[2]) skip = Engine.TensorSlice(skip, new[] { 0, 0, 0 }, x.Shape.ToArray());
            x = _decoder[(2 * i) + 1].Forward(DemucsOperations<T>.Gate(_decoder[2 * i].Forward(Engine.TensorAdd(x, skip))));
            if (i < _depth - 1) x = Engine.ReLU(x);
        }

        for (int factor = _resample; factor > 1; factor /= 2) x = Downsample(x);
        if (x.Shape[2] > samples) x = Engine.TensorSlice(x, new[] { 0, 0, 0 }, shape);
        return Engine.TensorMultiply(x, Engine.TensorBroadcastTo(level, shape));
    }

    /// <summary>Doubles the rate: the values halfway between the samples go after each of them.</summary>
    private Tensor<T> Upsample(Tensor<T> x)
    {
        int rows = x.Shape[0] * x.Shape[1], length = x.Shape[2];
        var flat = Engine.Reshape(x, new[] { rows, 1, length });
        var between = Engine.TensorSlice(Engine.Conv1D(flat, _sinc, 1, Crossings, 1), new[] { 0, 0, 1 }, new[] { rows, 1, length });
        var pairs = Engine.TensorPermute(Engine.TensorConcatenate(new[] { flat, between }, 1), new[] { 0, 2, 1 }).Contiguous();
        return Engine.Reshape(pairs, new[] { x.Shape[0], x.Shape[1], 2 * length });
    }

    /// <summary>Halves the rate: every other sample, averaged with what the ones between say about it.</summary>
    private Tensor<T> Downsample(Tensor<T> x)
    {
        if (x.Shape[2] % 2 != 0) x = Engine.TensorConstantPad(x, new[] { 0, 1 }, NumOps.Zero);
        int rows = x.Shape[0] * x.Shape[1], length = x.Shape[2] / 2;
        var pairs = Engine.TensorPermute(Engine.Reshape(x, new[] { rows, length, 2 }), new[] { 0, 2, 1 }).Contiguous();
        var one = new[] { rows, 1, length };
        var between = Engine.Conv1D(Engine.TensorSlice(pairs, new[] { 0, 1, 0 }, one), _sinc, 1, Crossings, 1);
        var half = Engine.TensorAdd(Engine.TensorSlice(pairs, new[] { 0, 0, 0 }, one), Engine.TensorSlice(between, new[] { 0, 0, 0 }, one));
        return Engine.Reshape(Engine.TensorMultiplyScalar(half, NumOps.FromDouble(0.5)), new[] { x.Shape[0], x.Shape[1], length });
    }

    /// <inheritdoc />
    public override void SetTrainingMode(bool isTraining)
    {
        base.SetTrainingMode(isTraining);
        foreach (var layer in _encoder.Concat(_decoder)) layer.SetTrainingMode(isTraining);
        foreach (var layer in _lstm) layer.SetTrainingMode(isTraining);
    }

    /// <inheritdoc />
    public override void ResetState()
    {
        foreach (var layer in _encoder.Concat(_decoder)) layer.ResetState();
        foreach (var layer in _lstm) layer.ResetState();
    }

    /// <inheritdoc />
    internal override Dictionary<string, string> GetMetadata()
    {
        var culture = System.Globalization.CultureInfo.InvariantCulture;
        var metadata = base.GetMetadata();
        metadata["AudioChannels"] = _audioChannels.ToString(culture);
        metadata["Hidden"] = _hidden.ToString(culture);
        metadata["Depth"] = _depth.ToString(culture);
        metadata["KernelSize"] = _kernelSize.ToString(culture);
        metadata["Stride"] = _stride.ToString(culture);
        metadata["Growth"] = _growth.ToString(culture);
        metadata["LstmLayers"] = _lstmLayers.ToString(culture);
        metadata["Resample"] = _resample.ToString(culture);
        return metadata;
    }
}
