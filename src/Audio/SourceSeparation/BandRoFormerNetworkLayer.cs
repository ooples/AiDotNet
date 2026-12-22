using AiDotNet.ActivationFunctions;
using AiDotNet.Attributes;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks.Layers;

namespace AiDotNet.Audio.SourceSeparation;

/// <summary>
/// The band-split RoFormer: the complex spectrogram of a mixture <c>[B, C, F, T]</c> to that of every source,
/// <c>[B, C x sources, F, T]</c>. The channels are the real and imaginary parts of each audio channel in turn.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>Every band of frequencies becomes one vector per frame. Pairs of RoFormer blocks then attend over the frames of
/// each band and over the bands of each frame, and a small network per source and band returns a complex mask. The bands
/// are the caller's: BS-RoFormer (Lu et al. 2023) splits the frequencies, and Mel-Band RoFormer (Wang et al. 2023) uses
/// overlapping mel bands, whose masks are averaged where they meet.</para>
/// <para><b>For Beginners:</b> The network looks at a song as a stack of pitch ranges. For each range it follows how the
/// sound develops and compares it with the other ranges, then decides how much of it belongs to each instrument.</para>
/// </remarks>
[TensorLayout(TensorAxis.Batch, TensorAxis.Channels, TensorAxis.Height, TensorAxis.Width, Direction = TensorLayoutDirection.Input)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Channels, TensorAxis.Height, TensorAxis.Width, Direction = TensorLayoutDirection.Output)]
[AutoParameters]
internal sealed partial class BandRoFormerNetworkLayer<T> : LayerBase<T>, IShapeContract
{
    private readonly int _inputChannels;
    private readonly int _sources;
    private readonly int[] _bandStarts;
    private readonly int[] _bandLengths;
    private readonly int _channels;
    private readonly int _depth;
    private readonly int _heads;
    private readonly int _headDim;
    private readonly int _feedForward;
    private readonly bool _rotary;
    private readonly double _dropoutRate;
    private readonly int _maskHidden;
    private readonly int _maskHiddenLayers;
    private readonly bool _normalizeEachBlock;
    private readonly int _bins;
    // Bands that do not overlap share a lane, so a lane's masks are one concatenation.
    private readonly List<int>[] _lanes;

    private readonly RMSNormalizationLayer<T>[] _splitNorms;
    private readonly DenseLayer<T>[] _split;
    // Two per pair: over the frames, then over the bands.
    private readonly RoFormerBlockLayer<T>[] _blocks;
    private readonly RMSNormalizationLayer<T>[] _norms;
    // By source, band and layer.
    private readonly DenseLayer<T>[] _masks;

    /// <summary>Initializes the network.</summary>
    /// <param name="inputChannels">Two per audio channel.</param>
    /// <param name="sources">Sources to separate.</param>
    /// <param name="bandStarts">First frequency of every band.</param>
    /// <param name="bandLengths">Frequencies in every band.</param>
    /// <param name="channels">Width of a band's vector.</param>
    /// <param name="depth">Pairs of blocks over the frames and over the bands.</param>
    /// <param name="heads">Attention heads.</param>
    /// <param name="headDim">Width of a head.</param>
    /// <param name="feedForward">Units of the blocks' feed-forward networks.</param>
    /// <param name="rotary">Whether attention uses rotary positions.</param>
    /// <param name="dropoutRate">Dropout in the blocks.</param>
    /// <param name="maskHidden">Units of the mask networks.</param>
    /// <param name="maskHiddenLayers">Hidden layers of the mask networks.</param>
    /// <param name="normalizeEachBlock">Whether every block's output is normalized, or only the last one's.</param>
    public BandRoFormerNetworkLayer(
        [LayerState] int inputChannels,
        [LayerState] int sources,
        [LayerState] int[] bandStarts,
        [LayerState] int[] bandLengths,
        [LayerState] int channels,
        [LayerState] int depth,
        [LayerState] int heads,
        [LayerState] int headDim,
        [LayerState] int feedForward,
        [LayerState] bool rotary,
        [LayerState] double dropoutRate,
        [LayerState] int maskHidden,
        [LayerState] int maskHiddenLayers,
        [LayerState] bool normalizeEachBlock)
        : base(new[] { inputChannels, -1, -1 }, new[] { inputChannels * sources, -1, -1 })
    {
        if (inputChannels <= 0 || inputChannels % 2 != 0) throw new ArgumentException("There are two input channels per audio channel.", nameof(inputChannels));
        if (sources <= 0) throw new ArgumentOutOfRangeException(nameof(sources));
        if (bandStarts is null || bandLengths is null || bandStarts.Length == 0 || bandStarts.Length != bandLengths.Length)
            throw new ArgumentException("Every band needs a start and a length.", nameof(bandStarts));
        if (channels <= 0) throw new ArgumentOutOfRangeException(nameof(channels));
        if (depth <= 0) throw new ArgumentOutOfRangeException(nameof(depth));
        if (maskHidden <= 0) throw new ArgumentOutOfRangeException(nameof(maskHidden));
        if (maskHiddenLayers < 0) throw new ArgumentOutOfRangeException(nameof(maskHiddenLayers));
        _inputChannels = inputChannels;
        _sources = sources;
        _bandStarts = (int[])bandStarts.Clone();
        _bandLengths = (int[])bandLengths.Clone();
        _channels = channels;
        _depth = depth;
        _heads = heads;
        _headDim = headDim;
        _feedForward = feedForward;
        _rotary = rotary;
        _dropoutRate = dropoutRate;
        _maskHidden = maskHidden;
        _maskHiddenLayers = maskHiddenLayers;
        _normalizeEachBlock = normalizeEachBlock;

        var lanes = new List<List<int>>();
        int covered = 0;
        for (int b = 0; b < bandStarts.Length; b++)
        {
            if (bandLengths[b] <= 0 || bandStarts[b] < 0 || bandStarts[b] > covered || (b > 0 && bandStarts[b] < bandStarts[b - 1]))
                throw new ArgumentException($"Band {b} ({bandStarts[b]}, {bandLengths[b]}) is empty, out of order or leaves frequencies out.", nameof(bandStarts));
            covered = Math.Max(covered, bandStarts[b] + bandLengths[b]);
            var lane = lanes.FirstOrDefault(l => End(l[l.Count - 1]) <= bandStarts[b]);
            if (lane is null) lanes.Add(lane = new List<int>());
            lane.Add(b);
        }

        _bins = covered;
        _lanes = lanes.ToArray();

        DenseLayer<T> Linear(int outputs) => new(outputs, new IdentityActivation<T>() as IActivationFunction<T>, biasMode: BiasMode.Always);
        int bands = bandStarts.Length;
        _splitNorms = bandLengths.Select(l => new RMSNormalizationLayer<T>(l * inputChannels, RoFormerBlockLayer<T>.NormEpsilon)).ToArray();
        _split = bandLengths.Select(_ => Linear(channels)).ToArray();
        _blocks = Enumerable.Range(0, 2 * depth)
            .Select(_ => new RoFormerBlockLayer<T>(channels, heads, headDim, feedForward, rotary, dropoutRate)).ToArray();
        _norms = Enumerable.Range(0, normalizeEachBlock ? 2 * depth : 1)
            .Select(_ => new RMSNormalizationLayer<T>(channels, RoFormerBlockLayer<T>.NormEpsilon)).ToArray();
        _masks = new DenseLayer<T>[sources * bands * (maskHiddenLayers + 1)];
        for (int i = 0; i < _masks.Length; i++)
            _masks[i] = Linear(i % (maskHiddenLayers + 1) < maskHiddenLayers ? maskHidden : 2 * inputChannels * bandLengths[i / (maskHiddenLayers + 1) % bands]);
    }

    private int End(int band) => _bandStarts[band] + _bandLengths[band];

    /// <summary>The frequencies the bands cover, which a spectrogram must have.</summary>
    internal int Bins => _bins;
    internal IReadOnlyList<RMSNormalizationLayer<T>> SplitNorms => _splitNorms;
    internal IReadOnlyList<DenseLayer<T>> Split => _split;
    internal IReadOnlyList<RoFormerBlockLayer<T>> Blocks => _blocks;
    internal IReadOnlyList<RMSNormalizationLayer<T>> Norms => _norms;
    internal IReadOnlyList<DenseLayer<T>> Masks => _masks;
    internal int LayersPerMask => _maskHiddenLayers + 1;

    /// <inheritdoc />
    public override bool SupportsTraining => true;

    /// <inheritdoc />
    public IReadOnlyList<OutputAxisContract>? OutputAxesFor(int inputRank)
        => inputRank != 4 ? null :
        [
            new(TensorAxis.Batch, AxisRelation.Same(TensorAxis.Batch)),
            new(TensorAxis.Channels, AxisRelation.Fixed(_inputChannels * _sources)),
            new(TensorAxis.Height, AxisRelation.Same(TensorAxis.Height)),
            new(TensorAxis.Width, AxisRelation.Same(TensorAxis.Width)),
        ];

    /// <inheritdoc />
    protected override Tensor<T> ForwardTraced(Tensor<T> input)
    {
        if (input.Rank != 4 || input.Shape[1] != _inputChannels || input.Shape[2] != _bins)
            throw new ArgumentException($"Expected [batch, {_inputChannels}, {_bins}, time], got [{string.Join(",", input.Shape.ToArray())}].", nameof(input));
        EnsureInitializedFromInput(input);
        int batch = input.Shape[0], frames = input.Shape[3], bands = _bandStarts.Length;
        var mixture = Engine.TensorPermute(input, new[] { 0, 3, 2, 1 }).Contiguous();   // [B, T, F, C]

        var vectors = new Tensor<T>[bands];
        for (int b = 0; b < bands; b++)
        {
            int length = _bandLengths[b];
            var band = Engine.Reshape(Engine.TensorSlice(mixture, new[] { 0, 0, _bandStarts[b], 0 }, new[] { batch, frames, length, _inputChannels }),
                new[] { batch, frames, length * _inputChannels });
            vectors[b] = Engine.Reshape(_split[b].Forward(_splitNorms[b].Forward(band)), new[] { batch, 1, frames, _channels });
        }

        var x = Engine.TensorConcatenate(vectors, 1);   // [B, bands, T, D]
        for (int i = 0; i < _blocks.Length; i++)
        {
            // Even blocks see one sequence of frames per band, odd ones one sequence of bands per frame.
            int rows = i % 2 == 0 ? bands : frames, length = i % 2 == 0 ? frames : bands;
            var h = _blocks[i].Forward(Engine.Reshape(x, new[] { batch * rows, length, _channels }));
            if (_normalizeEachBlock) h = _norms[i].Forward(h);
            x = Engine.TensorPermute(Engine.Reshape(h, new[] { batch, rows, length, _channels }), new[] { 0, 2, 1, 3 }).Contiguous();
        }

        if (!_normalizeEachBlock) x = _norms[0].Forward(x);

        // x is [B, bands, T, D] again.
        var perBand = new Tensor<T>[bands];
        for (int b = 0; b < bands; b++)
            perBand[b] = Engine.Reshape(Engine.TensorSlice(x, new[] { 0, b, 0, 0 }, new[] { batch, 1, frames, _channels }), new[] { batch, frames, _channels });
        var separated = new Tensor<T>[_sources];
        for (int s = 0; s < _sources; s++)
            separated[s] = Engine.TensorPermute(ComplexProduct(Engine, Mask(perBand, s), mixture), new[] { 0, 3, 2, 1 });
        return Engine.TensorConcatenate(separated, 1);
    }

    /// <summary>A source's complex mask <c>[B, T, F, C]</c>, averaged where bands overlap.</summary>
    private Tensor<T> Mask(Tensor<T>[] bands, int source)
    {
        int batch = bands[0].Shape[0], frames = bands[0].Shape[1], layers = _maskHiddenLayers + 1;
        Tensor<T>? sum = null;
        foreach (var lane in _lanes)
        {
            var parts = new List<Tensor<T>>();
            int position = 0;
            void Gap(int until)
            {
                if (until > position) parts.Add(new Tensor<T>(new[] { batch, frames, until - position, _inputChannels }));
            }

            foreach (int b in lane)
            {
                Gap(_bandStarts[b]);
                var h = bands[b];
                int first = ((source * bands.Length) + b) * layers;
                for (int l = 0; l < layers; l++)
                {
                    h = _masks[first + l].Forward(h);
                    if (l < layers - 1) h = Engine.Tanh(h);
                }

                var half = new[] { batch, frames, _bandLengths[b] * _inputChannels };
                h = Engine.TensorMultiply(Engine.TensorSlice(h, new[] { 0, 0, 0 }, half),
                    Engine.Sigmoid(Engine.TensorSlice(h, new[] { 0, 0, half[2] }, half)));
                parts.Add(Engine.Reshape(h, new[] { batch, frames, _bandLengths[b], _inputChannels }));
                position = End(b);
            }

            Gap(_bins);
            var joined = parts.Count == 1 ? parts[0] : Engine.TensorConcatenate(parts.ToArray(), 2);
            sum = sum is null ? joined : Engine.TensorAdd(sum, joined);
        }

        if (_lanes.Length == 1) return sum!;
        var share = new double[_bins];
        for (int f = 0; f < _bins; f++)
            share[f] = 1.0 / Enumerable.Range(0, _bandStarts.Length).Count(b => f >= _bandStarts[b] && f < End(b));
        return Engine.TensorMultiply(sum!, Engine.TensorBroadcastTo(
            new Tensor<double>(share, new[] { 1, 1, _bins, 1 }).Cast<T>(), new[] { batch, frames, _bins, _inputChannels }));
    }

    /// <summary>The complex product of the mask and the mixture.</summary>
    internal static Tensor<T> ComplexProduct(IEngine engine, Tensor<T> mask, Tensor<T> mixture)
    {
        var shape = mixture.Shape.ToArray();
        int count = mixture.Length / 2;
        Tensor<T> a = engine.Reshape(mask, new[] { count, 2 }), b = engine.Reshape(mixture, new[] { count, 2 });
        Tensor<T> Part(Tensor<T> x, int index) => engine.TensorSlice(x, new[] { 0, index }, new[] { count, 1 });
        Tensor<T> ar = Part(a, 0), ai = Part(a, 1), br = Part(b, 0), bi = Part(b, 1);
        return engine.Reshape(engine.TensorConcatenate(new[]
        {
            engine.TensorSubtract(engine.TensorMultiply(ar, br), engine.TensorMultiply(ai, bi)),
            engine.TensorAdd(engine.TensorMultiply(ar, bi), engine.TensorMultiply(ai, br)),
        }, 1), shape);
    }

    internal IEnumerable<LayerBase<T>> WeightedLayers()
        => ((IEnumerable<LayerBase<T>>)_splitNorms).Concat(_split).Concat(_blocks).Concat(_norms).Concat(_masks);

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
        string Join(int[] values) => string.Join(",", values.Select(v => v.ToString(culture)));
        var metadata = base.GetMetadata();
        metadata["InputChannels"] = _inputChannels.ToString(culture);
        metadata["Sources"] = _sources.ToString(culture);
        metadata["BandStarts"] = Join(_bandStarts);
        metadata["BandLengths"] = Join(_bandLengths);
        metadata["Channels"] = _channels.ToString(culture);
        metadata["Depth"] = _depth.ToString(culture);
        metadata["Heads"] = _heads.ToString(culture);
        metadata["HeadDim"] = _headDim.ToString(culture);
        metadata["FeedForward"] = _feedForward.ToString(culture);
        metadata["Rotary"] = _rotary.ToString();
        metadata["DropoutRate"] = _dropoutRate.ToString("R", culture);
        metadata["MaskHidden"] = _maskHidden.ToString(culture);
        metadata["MaskHiddenLayers"] = _maskHiddenLayers.ToString(culture);
        metadata["NormalizeEachBlock"] = _normalizeEachBlock.ToString();
        return metadata;
    }
}
