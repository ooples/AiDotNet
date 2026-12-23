using AiDotNet.Attributes;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks.Layers;

namespace AiDotNet.Audio.Enhancement;

/// <summary>
/// The network of FRCRN (Zhao et al. 2022) over the real and imaginary parts of a spectrogram, <c>[B, 2, F, T]</c>: two complex
/// encoder-decoders in a row whose masks add up, and the spectrogram times the sum.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>This is the model of the authors' released 16 kHz weights, which stacks two of the paper's networks. Each encoder block halves
/// the frequencies and widens the sound by one frame; each decoder block undoes both.</para>
/// </remarks>
[TensorLayout(TensorAxis.Batch, TensorAxis.Channels, TensorAxis.Height, TensorAxis.Width, Direction = TensorLayoutDirection.Input)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Channels, TensorAxis.Height, TensorAxis.Width, Direction = TensorLayoutDirection.Output)]
[AutoParameters]
internal sealed partial class FRCRNNetworkLayer<T> : LayerBase<T>, IShapeContract
{
    private const int Networks = 2;

    private readonly int _bins;
    private readonly int _channels;
    private readonly int _stages;
    private readonly int _units;

    // Everything of the first network, then of the second.
    private readonly FRCRNConvLayer<T>[] _encoders;
    private readonly FRCRNMemoryLayer<T>[] _encoderMemories;
    private readonly FRCRNAttentionLayer<T>[] _skips;
    private readonly FRCRNMemoryLayer<T>[] _bottleneck;
    private readonly FRCRNConvLayer<T>[] _decoders;
    private readonly FRCRNMemoryLayer<T>[] _decoderMemories;
    private readonly FRCRNAttentionLayer<T>[] _decoderAttentions;
    private readonly FRCRNConvLayer<T>[] _outputs;

    /// <summary>Initializes the network.</summary>
    /// <param name="bins">Frequencies.</param>
    /// <param name="channels">Complex channels of every hidden layer.</param>
    /// <param name="stages">Blocks in each encoder and decoder.</param>
    /// <param name="units">Hidden units of the memory networks.</param>
    public FRCRNNetworkLayer([LayerState] int bins, [LayerState] int channels, [LayerState] int stages, [LayerState] int units)
        : base(new[] { 2, bins, -1 }, new[] { 2, bins, -1 })
    {
        if (channels <= 0) throw new ArgumentOutOfRangeException(nameof(channels));
        if (stages < 2) throw new ArgumentOutOfRangeException(nameof(stages), "The network needs at least two stages.");
        _bins = bins;
        _channels = channels;
        _stages = stages;
        _units = units;

        // Frequencies before every encoder block; the last block has a kernel of 2 instead of 5.
        int Kernel(int stage) => stage + 1 == stages ? 2 : 5;
        var heights = new int[stages + 1];
        heights[0] = bins;
        for (int i = 0; i < stages; i++)
        {
            if (heights[i] < Kernel(i)) throw new ArgumentException($"{bins} frequencies are too few to halve {stages} times.", nameof(bins));
            heights[i + 1] = ((heights[i] - Kernel(i)) / 2) + 1;
        }

        TLayer[] Twice<TLayer>(int count, Func<int, TLayer> create)
            => Enumerable.Range(0, Networks * count).Select(i => create(i % count)).ToArray();
        _encoders = Twice(stages, i => new FRCRNConvLayer<T>(i == 0 ? 1 : channels, channels, Kernel(i), transposed: false, hidden: true));
        _encoderMemories = Twice(stages - 1, _ => new FRCRNMemoryLayer<T>(channels, units));
        _skips = Twice(stages - 1, _ => new FRCRNAttentionLayer<T>(channels));
        _bottleneck = Twice(2, _ => new FRCRNMemoryLayer<T>(channels * heights[stages], units));
        // A decoder's kernel restores the size its encoder had.
        _decoders = Twice(stages, i => new FRCRNConvLayer<T>(i == 0 ? channels : 2 * channels, i + 1 == stages ? 1 : channels,
            heights[stages - 1 - i] - (2 * (heights[stages - i] - 1)), transposed: true, hidden: true));
        _decoderMemories = Twice(stages - 1, _ => new FRCRNMemoryLayer<T>(channels, units));
        _decoderAttentions = stages == 2 ? Array.Empty<FRCRNAttentionLayer<T>>() : Twice(stages - 2, _ => new FRCRNAttentionLayer<T>(channels));
        _outputs = Twice(1, _ => new FRCRNConvLayer<T>(1, 1, 1, transposed: false, hidden: false));
    }

    internal IReadOnlyList<FRCRNConvLayer<T>> Encoders => _encoders;
    internal IReadOnlyList<FRCRNMemoryLayer<T>> EncoderMemories => _encoderMemories;
    internal IReadOnlyList<FRCRNAttentionLayer<T>> Skips => _skips;
    internal IReadOnlyList<FRCRNMemoryLayer<T>> Bottleneck => _bottleneck;
    internal IReadOnlyList<FRCRNConvLayer<T>> Decoders => _decoders;
    internal IReadOnlyList<FRCRNMemoryLayer<T>> DecoderMemories => _decoderMemories;
    internal IReadOnlyList<FRCRNAttentionLayer<T>> DecoderAttentions => _decoderAttentions;
    internal IReadOnlyList<FRCRNConvLayer<T>> Outputs => _outputs;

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
        var first = Run(input, 0);
        var mask = Engine.TensorAdd(Engine.Tanh(Run(first, 1)), Engine.Tanh(first));
        Tensor<T> real = Part(input, 0), imaginary = Part(input, 1), maskReal = Part(mask, 0), maskImaginary = Part(mask, 1);
        return Engine.TensorConcatenate(new[]
        {
            Engine.TensorSubtract(Engine.TensorMultiply(real, maskReal), Engine.TensorMultiply(imaginary, maskImaginary)),
            Engine.TensorAdd(Engine.TensorMultiply(real, maskImaginary), Engine.TensorMultiply(imaginary, maskReal)),
        }, 1);
    }

    private Tensor<T> Run(Tensor<T> x, int network)
    {
        var skips = new Tensor<T>[_stages - 1];
        for (int i = 0; i < _stages; i++)
        {
            if (i > 0) x = OverFrequency(x, _encoderMemories[(network * (_stages - 1)) + i - 1]);
            x = _encoders[(network * _stages) + i].Forward(x);
            if (i + 1 < _stages) skips[i] = _skips[(network * (_stages - 1)) + i].Forward(x);
        }

        // Over time, every channel and remaining frequency is a feature.
        int batch = x.Shape[0], height = x.Shape[2], frames = x.Shape[3];
        x = Engine.TensorPermute(Engine.Reshape(x, new[] { batch, 2 * _channels * height, frames }), new[] { 0, 2, 1 }).Contiguous();
        x = _bottleneck[(2 * network) + 1].Forward(_bottleneck[2 * network].Forward(x));
        x = Engine.Reshape(Engine.TensorPermute(x, new[] { 0, 2, 1 }).Contiguous(), new[] { batch, 2 * _channels, height, frames });

        for (int i = 0; i < _stages; i++)
        {
            x = _decoders[(network * _stages) + i].Forward(x);
            if (i + 1 == _stages) break;
            x = OverFrequency(x, _decoderMemories[(network * (_stages - 1)) + i]);
            if (i + 2 < _stages) x = _decoderAttentions[(network * (_stages - 2)) + i].Forward(x);
            var skip = skips[_stages - 2 - i];
            x = Engine.TensorConcatenate(new[] { Part(x, 0), Part(skip, 0), Part(x, 1), Part(skip, 1) }, 1);
        }

        return _outputs[network].Forward(x);
    }

    private Tensor<T> OverFrequency(Tensor<T> x, FRCRNMemoryLayer<T> layer)
    {
        var turned = Engine.TensorPermute(x, new[] { 0, 3, 2, 1 }).Contiguous();   // [B, T, F, 2C]
        var shape = turned.Shape.ToArray();
        turned = Engine.Reshape(layer.Forward(Engine.Reshape(turned, new[] { shape[0] * shape[1], shape[2], shape[3] })), shape);
        return Engine.TensorPermute(turned, new[] { 0, 3, 2, 1 }).Contiguous();
    }

    // The real or the imaginary channels.
    private Tensor<T> Part(Tensor<T> x, int part)
    {
        int channels = x.Shape[1] / 2;
        return Engine.TensorSlice(x, new[] { 0, part * channels, 0, 0 }, new[] { x.Shape[0], channels, x.Shape[2], x.Shape[3] });
    }

    private IEnumerable<LayerBase<T>> Layers()
        => ((IEnumerable<LayerBase<T>>)_encoders).Concat(_encoderMemories).Concat(_skips).Concat(_bottleneck).Concat(_decoders)
            .Concat(_decoderMemories).Concat(_decoderAttentions).Concat(_outputs);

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
        metadata["Stages"] = _stages.ToString(culture);
        metadata["Units"] = _units.ToString(culture);
        return metadata;
    }
}
