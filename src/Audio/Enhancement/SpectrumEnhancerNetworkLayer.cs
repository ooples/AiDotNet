using AiDotNet.Attributes;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks.Layers;

namespace AiDotNet.Audio.Enhancement;

/// <summary>
/// The networks of CMGAN (Cao et al. 2022) and MP-SENet (Lu et al. 2023) over <c>[B, 2, F, T]</c>: a dilated dense encoder that
/// halves the frequencies, blocks that run along time and along frequency in turn, and two decoders.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>CMGAN reads and writes the real and imaginary parts of a compressed spectrogram: one decoder scales the magnitude and the
/// other adds a complex correction. MP-SENet reads and writes magnitude and phase: one decoder scales the magnitude and the other
/// predicts the phase.</para>
/// <para>MP-SENet runs along frequency before time. Its paper names them the other way around, but the authors' code hands the
/// data to layers that expect the sequence first, so the released weights were trained in this order. That code also lets the
/// recordings of a batch see each other; here each one is on its own, as with a batch of one there.</para>
/// </remarks>
[TensorLayout(TensorAxis.Batch, TensorAxis.Channels, TensorAxis.Height, TensorAxis.Width, Direction = TensorLayoutDirection.Input)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Channels, TensorAxis.Height, TensorAxis.Width, Direction = TensorLayoutDirection.Output)]
[AutoParameters]
internal sealed partial class SpectrumEnhancerNetworkLayer<T> : LayerBase<T>, IShapeContract
{
    private const int DenseDepth = 4;
    private const double MaxGain = 2;

    private readonly int _bins;
    private readonly int _channels;
    private readonly int _blocks;
    private readonly int _heads;
    private readonly int _kernelSize;
    private readonly int _units;
    private readonly double _dropoutRate;
    private readonly bool _phase;

    // The first convolution, the dense ones and the one that halves the frequencies.
    private readonly EnhancementConvLayer<T>[] _encoder;
    // Two per block; one of the arrays is empty.
    private readonly ShawConformerLayer<T>[] _conformers;
    private readonly GruTransformerLayer<T>[] _transformers;
    // The dense convolutions, then the ones that restore the frequencies and write the output.
    private readonly EnhancementConvLayer<T>[] _maskDecoder;
    private readonly EnhancementConvLayer<T>[] _secondDecoder;

    // CMGAN's parametric ReLU or MP-SENet's sigmoid has a slope at every frequency.
    [TrainableParameter(Role = PersistentTensorRole.Weights)]
    private Tensor<T> _slope;

    /// <summary>Initializes the network.</summary>
    /// <param name="bins">Odd number of frequencies.</param>
    /// <param name="channels">Channels of every hidden layer.</param>
    /// <param name="blocks">Blocks, each along time and along frequency.</param>
    /// <param name="heads">Attention heads.</param>
    /// <param name="kernelSize">Width of CMGAN's depthwise convolutions.</param>
    /// <param name="units">Units of MP-SENet's GRUs in each direction.</param>
    /// <param name="dropoutRate">Dropout in the blocks.</param>
    /// <param name="phase">MP-SENet's network over magnitude and phase rather than CMGAN's.</param>
    public SpectrumEnhancerNetworkLayer(
        [LayerState] int bins,
        [LayerState] int channels,
        [LayerState] int blocks,
        [LayerState] int heads,
        [LayerState] int kernelSize,
        [LayerState] int units,
        [LayerState] double dropoutRate,
        [LayerState] bool phase)
        : base(new[] { 2, bins, -1 }, new[] { 2, bins, -1 })
    {
        if (bins < 3 || bins % 2 == 0) throw new ArgumentOutOfRangeException(nameof(bins), "The network halves and restores an odd number of frequencies.");
        if (channels <= 0) throw new ArgumentOutOfRangeException(nameof(channels));
        if (blocks <= 0) throw new ArgumentOutOfRangeException(nameof(blocks));
        _bins = bins;
        _channels = channels;
        _blocks = blocks;
        _heads = heads;
        _kernelSize = kernelSize;
        _units = units;
        _dropoutRate = dropoutRate;
        _phase = phase;

        EnhancementConvLayer<T> Conv(int inputs, int outputs, int time, int frequency, int dilation = 1, int stride = 1, int padding = 0, int repeat = 1, bool activated = true)
            => new(inputs, outputs, time, frequency, dilation, stride, padding, repeat, activated);
        IEnumerable<EnhancementConvLayer<T>> Dense()
            => Enumerable.Range(0, DenseDepth).Select(i => Conv(channels * (i + 1), channels, 2, 3, dilation: 1 << i, padding: 1));
        EnhancementConvLayer<T> Double(bool activated) => Conv(channels, channels, 1, 3, padding: 1, repeat: 2, activated: activated);

        _encoder = new[] { Conv(phase ? 2 : 3, channels, 1, 1) }.Concat(Dense()).Append(Conv(channels, channels, 1, 3, stride: 2, padding: 1)).ToArray();
        _conformers = Enumerable.Range(0, phase ? 0 : 2 * blocks).Select(_ => new ShawConformerLayer<T>(channels, heads, kernelSize, dropoutRate)).ToArray();
        _transformers = Enumerable.Range(0, phase ? 2 * blocks : 0).Select(_ => new GruTransformerLayer<T>(channels, heads, units, dropoutRate)).ToArray();
        _maskDecoder = Dense().Concat(phase
            ? new[] { Double(true), Conv(channels, 1, 1, 2, activated: false) }
            : new[] { Double(false), Conv(channels, 1, 1, 2), Conv(1, 1, 1, 1, activated: false) }).ToArray();
        _secondDecoder = Dense().Concat(new[] { Double(true), Conv(channels, 2, 1, 2, activated: false) }).ToArray();
        _slope = new Tensor<double>(Enumerable.Repeat(phase ? 1.0 : -0.25, bins).ToArray(), new[] { bins }).Cast<T>();
        RegisterTrainableParameter(_slope, PersistentTensorRole.Weights);
    }

    internal int Bins => _bins;
    internal IReadOnlyList<EnhancementConvLayer<T>> Encoder => _encoder;
    internal IReadOnlyList<ShawConformerLayer<T>> Conformers => _conformers;
    internal IReadOnlyList<GruTransformerLayer<T>> Transformers => _transformers;
    internal IReadOnlyList<EnhancementConvLayer<T>> MaskDecoder => _maskDecoder;
    internal IReadOnlyList<EnhancementConvLayer<T>> SecondDecoder => _secondDecoder;
    internal Tensor<T> Slope => _slope;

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
        if (input.Rank != 4 || input.Shape[1] != 2 || input.Shape[2] != _bins)
            throw new ArgumentException($"Expected [batch, 2, {_bins}, time], got [{string.Join(",", input.Shape.ToArray())}].", nameof(input));
        EnsureInitializedFromInput(input);
        var turned = new[] { 0, 1, 3, 2 };
        var one = new[] { input.Shape[0], 1, input.Shape[3], _bins };
        var spectrum = Engine.TensorPermute(input, turned).Contiguous();   // [B, 2, T, F]
        Tensor<T> first = Engine.TensorSlice(spectrum, new[] { 0, 0, 0, 0 }, one), second = Engine.TensorSlice(spectrum, new[] { 0, 1, 0, 0 }, one);

        // CMGAN also reads the magnitude. The small number keeps its square root's slope finite in silence.
        var x = _phase ? spectrum : Engine.TensorConcatenate(new[]
        {
            Engine.TensorSqrt(Engine.TensorAddScalar(Engine.TensorAdd(Engine.TensorSquare(first), Engine.TensorSquare(second)), NumOps.FromDouble(1e-16))),
            spectrum,
        }, 1);
        x = _encoder[DenseDepth + 1].Forward(Dense(_encoder[0].Forward(x), _encoder, 1));
        x = Engine.TensorPermute(x, new[] { 0, 2, 3, 1 }).Contiguous();   // [B, T, F', C]
        for (int i = 0; i < 2 * _blocks; i++)
            x = Along(_phase ? _transformers[i] : _conformers[i], x, time: (i % 2 == 0) != _phase);
        x = Engine.TensorPermute(x, new[] { 0, 3, 1, 2 }).Contiguous();

        var mask = Decode(x, _maskDecoder);
        var slope = Engine.TensorBroadcastTo(Engine.Reshape(_slope, new[] { 1, 1, 1, _bins }), one);
        mask = _phase
            ? Engine.TensorMultiplyScalar(Engine.Sigmoid(Engine.TensorMultiply(slope, mask)), NumOps.FromDouble(MaxGain))
            : Engine.TensorSubtract(Engine.ReLU(mask), Engine.TensorMultiply(slope, Engine.ReLU(Engine.TensorNegate(mask))));
        var other = Decode(x, _secondDecoder);
        Tensor<T> real = Engine.TensorSlice(other, new[] { 0, 0, 0, 0 }, one), imaginary = Engine.TensorSlice(other, new[] { 0, 1, 0, 0 }, one);
        var parts = _phase
            ? new[] { Engine.TensorMultiply(first, mask), Engine.TensorAtan2(imaginary, real) }
            : new[] { Engine.TensorAdd(Engine.TensorMultiply(first, mask), real), Engine.TensorAdd(Engine.TensorMultiply(second, mask), imaginary) };
        return Engine.TensorPermute(Engine.TensorConcatenate(parts, 1), turned).Contiguous();
    }

    // Every convolution sees the outputs of the ones before it, newest first.
    private Tensor<T> Dense(Tensor<T> x, EnhancementConvLayer<T>[] layers, int start)
    {
        var seen = x;
        for (int i = 0; i < DenseDepth; i++)
        {
            x = layers[start + i].Forward(seen);
            if (i + 1 < DenseDepth) seen = Engine.TensorConcatenate(new[] { x, seen }, 1);
        }

        return x;
    }

    private Tensor<T> Decode(Tensor<T> x, EnhancementConvLayer<T>[] layers)
    {
        x = Dense(x, layers, 0);
        for (int i = DenseDepth; i < layers.Length; i++) x = layers[i].Forward(x);
        return x;
    }

    // x is [B, T, F', C].
    private Tensor<T> Along(LayerBase<T> layer, Tensor<T> x, bool time)
    {
        var swap = new[] { 0, 2, 1, 3 };
        if (time) x = Engine.TensorPermute(x, swap).Contiguous();
        var shape = x.Shape.ToArray();
        var rows = Engine.Reshape(x, new[] { shape[0] * shape[1], shape[2], shape[3] });
        x = Engine.Reshape(Engine.TensorAdd(rows, layer.Forward(rows)), shape);
        return time ? Engine.TensorPermute(x, swap).Contiguous() : x;
    }

    private IEnumerable<LayerBase<T>> Layers() => ((IEnumerable<LayerBase<T>>)_encoder).Concat(_conformers).Concat(_transformers).Concat(_maskDecoder).Concat(_secondDecoder);

    /// <inheritdoc />
    public override void SetTrainingMode(bool isTraining)
    {
        base.SetTrainingMode(isTraining);
        foreach (var layer in Layers()) layer.SetTrainingMode(isTraining);
    }

    /// <inheritdoc />
    public override void ResetState()
    {
        foreach (var layer in Layers()) layer.ResetState();
    }

    /// <inheritdoc />
    internal override Dictionary<string, string> GetMetadata()
    {
        var culture = System.Globalization.CultureInfo.InvariantCulture;
        var metadata = base.GetMetadata();
        metadata["Bins"] = _bins.ToString(culture);
        metadata["Channels"] = _channels.ToString(culture);
        metadata["Blocks"] = _blocks.ToString(culture);
        metadata["Heads"] = _heads.ToString(culture);
        metadata["KernelSize"] = _kernelSize.ToString(culture);
        metadata["Units"] = _units.ToString(culture);
        metadata["DropoutRate"] = _dropoutRate.ToString("R", culture);
        metadata["Phase"] = _phase.ToString();
        return metadata;
    }
}
