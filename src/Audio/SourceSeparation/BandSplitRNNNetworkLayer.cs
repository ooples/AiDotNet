using AiDotNet.ActivationFunctions;
using AiDotNet.Attributes;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks.Layers;

namespace AiDotNet.Audio.SourceSeparation;

/// <summary>
/// Band-split RNN (Luo and Yu 2023, Sec. II): the complex spectrogram of a mixture <c>[B, C, F, T]</c> to that of one source.
/// The channels are the real and imaginary parts of each audio channel in turn.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>Every band of frequencies is normalized and becomes one vector per frame. Pairs of residual bidirectional LSTMs run
/// over the frames of each band and over the bands of each frame, and a small network per band returns a complex mask. For
/// speech enhancement (Yu et al. 2023) a second network per band returns a spectrogram that is added to the masked one.</para>
/// <para><b>For Beginners:</b> The network looks at a sound as a stack of pitch ranges. For each range it follows how the
/// sound develops and compares it with the other ranges, then decides how much of it belongs to the wanted source.</para>
/// </remarks>
[TensorLayout(TensorAxis.Batch, TensorAxis.Channels, TensorAxis.Height, TensorAxis.Width, Direction = TensorLayoutDirection.Input)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Channels, TensorAxis.Height, TensorAxis.Width, Direction = TensorLayoutDirection.Output)]
[AutoParameters]
internal sealed partial class BandSplitRNNNetworkLayer<T> : LayerBase<T>, IShapeContract
{
    private const double NormEpsilon = 1e-5;

    private readonly int _inputChannels;
    private readonly int[] _bandWidths;
    private readonly int _channels;
    private readonly int _depth;
    private readonly int _bandUnits;
    private readonly int _frameUnits;
    private readonly int _maskHidden;
    private readonly bool _residual;
    private readonly int _bins;

    private readonly GroupNormalizationLayer<T>[] _splitNorms;
    private readonly DenseLayer<T>[] _split;
    private readonly SCNetDualPathLayer<T>[] _blocks;
    // By band: the masks, then the added spectrograms. Two dense layers per norm.
    private readonly GroupNormalizationLayer<T>[] _outputNorms;
    private readonly DenseLayer<T>[] _outputs;

    /// <summary>Initializes the network.</summary>
    /// <param name="inputChannels">Two per audio channel.</param>
    /// <param name="bandWidths">Frequencies in every band.</param>
    /// <param name="channels">Width of a band's vector.</param>
    /// <param name="depth">Pairs of LSTMs over the frames and over the bands.</param>
    /// <param name="bandUnits">Units, in each direction, of the LSTMs over the bands.</param>
    /// <param name="frameUnits">Units, in each direction, of the LSTMs over the frames.</param>
    /// <param name="maskHidden">Units of the networks that write the masks.</param>
    /// <param name="residual">Whether a second spectrogram is added to the masked one.</param>
    public BandSplitRNNNetworkLayer(
        [LayerState] int inputChannels,
        [LayerState] int[] bandWidths,
        [LayerState] int channels,
        [LayerState] int depth,
        [LayerState] int bandUnits,
        [LayerState] int frameUnits,
        [LayerState] int maskHidden,
        [LayerState] bool residual)
        : base(new[] { inputChannels, -1, -1 }, new[] { inputChannels, -1, -1 })
    {
        if (inputChannels <= 0 || inputChannels % 2 != 0) throw new ArgumentException("There are two input channels per audio channel.", nameof(inputChannels));
        if (bandWidths is null || bandWidths.Length == 0 || bandWidths.Any(w => w <= 0)) throw new ArgumentException("Every band needs a frequency.", nameof(bandWidths));
        if (channels <= 0) throw new ArgumentOutOfRangeException(nameof(channels));
        if (depth <= 0) throw new ArgumentOutOfRangeException(nameof(depth));
        if (maskHidden <= 0) throw new ArgumentOutOfRangeException(nameof(maskHidden));
        _inputChannels = inputChannels;
        _bandWidths = (int[])bandWidths.Clone();
        _channels = channels;
        _depth = depth;
        _bandUnits = bandUnits;
        _frameUnits = frameUnits;
        _maskHidden = maskHidden;
        _residual = residual;
        _bins = bandWidths.Sum();

        DenseLayer<T> Linear(int outputs) => new(outputs, new IdentityActivation<T>() as IActivationFunction<T>, biasMode: BiasMode.Always);
        int bands = bandWidths.Length, heads = bands * (residual ? 2 : 1);
        _splitNorms = bandWidths.Select(w => new GroupNormalizationLayer<T>(1, w * inputChannels, NormEpsilon)).ToArray();
        _split = bandWidths.Select(_ => Linear(channels)).ToArray();
        _blocks = Enumerable.Range(0, depth).Select(_ => new SCNetDualPathLayer<T>(channels, bandUnits, frameUnits, timeFirst: true)).ToArray();
        _outputNorms = Enumerable.Range(0, heads).Select(_ => new GroupNormalizationLayer<T>(1, channels, NormEpsilon)).ToArray();
        _outputs = Enumerable.Range(0, 2 * heads)
            .Select(i => Linear(i % 2 == 0 ? maskHidden : 2 * inputChannels * bandWidths[i / 2 % bands])).ToArray();
    }

    /// <summary>The frequencies the bands cover, which a spectrogram must have.</summary>
    internal int Bins => _bins;
    internal IReadOnlyList<int> BandWidths => _bandWidths;
    internal IReadOnlyList<GroupNormalizationLayer<T>> SplitNorms => _splitNorms;
    internal IReadOnlyList<DenseLayer<T>> Split => _split;
    internal IReadOnlyList<SCNetDualPathLayer<T>> Blocks => _blocks;
    internal IReadOnlyList<GroupNormalizationLayer<T>> OutputNorms => _outputNorms;
    internal IReadOnlyList<DenseLayer<T>> Outputs => _outputs;

    /// <inheritdoc />
    public override bool SupportsTraining => true;

    /// <inheritdoc />
    public IReadOnlyList<OutputAxisContract>? OutputAxesFor(int inputRank)
        => inputRank != 4 ? null :
        [
            new(TensorAxis.Batch, AxisRelation.Same(TensorAxis.Batch)),
            new(TensorAxis.Channels, AxisRelation.Fixed(_inputChannels)),
            new(TensorAxis.Height, AxisRelation.Same(TensorAxis.Height)),
            new(TensorAxis.Width, AxisRelation.Same(TensorAxis.Width)),
        ];

    /// <inheritdoc />
    protected override Tensor<T> ForwardTraced(Tensor<T> input)
    {
        if (input.Rank != 4 || input.Shape[1] != _inputChannels || input.Shape[2] != _bins)
            throw new ArgumentException($"Expected [batch, {_inputChannels}, {_bins}, time], got [{string.Join(",", input.Shape.ToArray())}].", nameof(input));
        EnsureInitializedFromInput(input);
        int batch = input.Shape[0], frames = input.Shape[3], bands = _bandWidths.Length;
        var mixture = Engine.TensorPermute(input, new[] { 0, 3, 2, 1 }).Contiguous();   // [B, T, F, C]

        var vectors = new Tensor<T>[bands];
        for (int b = 0, start = 0; b < bands; start += _bandWidths[b++])
        {
            int width = _bandWidths[b] * _inputChannels;
            var band = Engine.Reshape(Engine.TensorSlice(mixture, new[] { 0, 0, start, 0 }, new[] { batch, frames, _bandWidths[b], _inputChannels }),
                new[] { batch, frames, width });
            var vector = _split[b].Forward(Normalize(_splitNorms[b], Engine.TensorPermute(band, new[] { 0, 2, 1 })));
            vectors[b] = Engine.Reshape(Engine.TensorPermute(vector, new[] { 0, 2, 1 }), new[] { batch, _channels, 1, frames });
        }

        var x = Engine.TensorConcatenate(vectors, 2);   // [B, D, bands, T]
        foreach (var block in _blocks) x = block.Forward(x);

        var output = BandRoFormerNetworkLayer<T>.ComplexProduct(Engine, Spectrogram(x, 0), mixture);
        if (_residual) output = Engine.TensorAdd(output, Spectrogram(x, bands));
        return Engine.TensorPermute(output, new[] { 0, 3, 2, 1 });
    }

    /// <summary>A band <c>[B, C, T]</c> with zero mean and unit variance over its channels and frames, as <c>[B, T, C]</c>.</summary>
    private Tensor<T> Normalize(GroupNormalizationLayer<T> norm, Tensor<T> band)
    {
        int batch = band.Shape[0], channels = band.Shape[1], frames = band.Shape[2];
        var h = norm.Forward(Engine.Reshape(band, new[] { batch, channels, 1, frames }));
        return Engine.TensorPermute(Engine.Reshape(h, new[] { batch, channels, frames }), new[] { 0, 2, 1 }).Contiguous();
    }

    /// <summary>What the networks from <paramref name="first"/> on write for every band: <c>[B, T, F, C]</c>.</summary>
    private Tensor<T> Spectrogram(Tensor<T> x, int first)
    {
        int batch = x.Shape[0], frames = x.Shape[3];
        var parts = new Tensor<T>[_bandWidths.Length];
        for (int b = 0; b < parts.Length; b++)
        {
            var band = Engine.Reshape(Engine.TensorSlice(x, new[] { 0, 0, b, 0 }, new[] { batch, _channels, 1, frames }), new[] { batch, _channels, frames });
            var h = Engine.Tanh(_outputs[2 * (first + b)].Forward(Normalize(_outputNorms[first + b], band)));
            h = _outputs[(2 * (first + b)) + 1].Forward(h);
            var half = new[] { batch, frames, _bandWidths[b] * _inputChannels };
            h = Engine.TensorMultiply(Engine.TensorSlice(h, new[] { 0, 0, 0 }, half),
                Engine.Sigmoid(Engine.TensorSlice(h, new[] { 0, 0, half[2] }, half)));
            parts[b] = Engine.Reshape(h, new[] { batch, frames, _bandWidths[b], _inputChannels });
        }

        return parts.Length == 1 ? parts[0] : Engine.TensorConcatenate(parts, 2);
    }

    internal IEnumerable<LayerBase<T>> WeightedLayers()
        => ((IEnumerable<LayerBase<T>>)_splitNorms).Concat(_split).Concat(_blocks).Concat(_outputNorms).Concat(_outputs);

    /// <inheritdoc />
    public override void UpdateParameters(T learningRate)
    {
        foreach (var layer in WeightedLayers()) layer.UpdateParameters(learningRate);
    }

    /// <inheritdoc />
    public override void SetTrainingMode(bool isTraining)
    {
        base.SetTrainingMode(isTraining);
        foreach (var layer in WeightedLayers()) layer.SetTrainingMode(isTraining);
    }

    /// <inheritdoc />
    public override void ResetState()
    {
        foreach (var layer in WeightedLayers()) layer.ResetState();
    }

    /// <inheritdoc />
    internal override Dictionary<string, string> GetMetadata()
    {
        var culture = System.Globalization.CultureInfo.InvariantCulture;
        var metadata = base.GetMetadata();
        metadata["InputChannels"] = _inputChannels.ToString(culture);
        metadata["BandWidths"] = string.Join(",", _bandWidths.Select(w => w.ToString(culture)));
        metadata["Channels"] = _channels.ToString(culture);
        metadata["Depth"] = _depth.ToString(culture);
        metadata["BandUnits"] = _bandUnits.ToString(culture);
        metadata["FrameUnits"] = _frameUnits.ToString(culture);
        metadata["MaskHidden"] = _maskHidden.ToString(culture);
        metadata["Residual"] = _residual.ToString();
        return metadata;
    }

    /// <summary>The widths of bands with the given edges in Hz. A band ends below its upper edge, bands that hold
    /// no frequency are left out, and the last band takes everything above the last edge.</summary>
    /// <param name="scheme">Bandwidths in Hz and how many bands have each, from low to high.</param>
    /// <param name="sampleRate">Samples per second.</param>
    /// <param name="bins">Frequencies of the transform, from 0 Hz to half the sample rate.</param>
    internal static int[] WidthsFor((int Hertz, int Count)[] scheme, int sampleRate, int bins)
    {
        double perHertz = 2.0 * (bins - 1) / sampleRate;
        var widths = new List<int>();
        int start = 0;
        double edge = 0;
        foreach (var (hertz, count) in scheme)
            for (int i = 0; i < count; i++)
            {
                edge += hertz;
                int end = (int)Math.Min(bins, Math.Ceiling((edge * perHertz) - 1e-9));
                if (end <= start) continue;
                widths.Add(end - start);
                start = end;
            }

        if (start < bins) widths.Add(bins - start);
        return widths.ToArray();
    }
}
