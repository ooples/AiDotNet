using AiDotNet.ActivationFunctions;
using AiDotNet.Attributes;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks.Layers;

namespace AiDotNet.Audio.SourceSeparation;

/// <summary>
/// Hybrid Transformer Demucs (Rouard et al. 2023, Sec. 3): recordings <c>[B, C, T]</c> to those of every source,
/// <c>[B, sources x C, T]</c>.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>One U-Net works on the samples and one on the complex spectrogram. Between their encoders and decoders, transformer layers
/// attend to each sequence and, in turn, to the other one. Both results are added as sound.</para>
/// <para><b>For Beginners:</b> The network looks at the sound as a wave and as a picture of its pitches, lets the two views compare
/// notes, and lets each write its part of every instrument.</para>
/// </remarks>
[TensorLayout(TensorAxis.Batch, TensorAxis.Channels, TensorAxis.Time, Direction = TensorLayoutDirection.Input)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Channels, TensorAxis.Time, Direction = TensorLayoutDirection.Output)]
[AutoParameters]
internal sealed partial class HTDemucsNetworkLayer<T> : LayerBase<T>, IShapeContract
{
    // The frames that cover a sample; the hop is a quarter of the transform.
    private const int Covering = 4;
    private const double EmbeddingScale = 10;
    private const double EmbeddingWeight = 0.2;
    private const double MaxPeriod = 10000;
    private const double Epsilon = 1e-5;

    private readonly int _audioChannels;
    private readonly int _sources;
    private readonly int _fft;
    private readonly int[] _widths;
    private readonly int _kernelSize;
    private readonly int _stride;
    private readonly int _compression;
    private readonly int _branches;
    private readonly bool _decoderBranches;
    private readonly int _transformerLayers;
    private readonly int _transformerChannels;
    private readonly int _heads;
    private readonly double _dropoutRate;

    private readonly HTDemucsLevelLayer<T>[] _spectralEncoder;
    private readonly HTDemucsLevelLayer<T>[] _waveEncoder;
    // Deepest first.
    private readonly HTDemucsLevelLayer<T>[] _spectralDecoder;
    private readonly HTDemucsLevelLayer<T>[] _waveDecoder;
    // One vector per frequency after the first level.
    [TrainableParameter(Role = PersistentTensorRole.Weights)]
    private Tensor<T> _embedding;
    // To the transformer's width and back, for the spectrogram and then the wave; empty if the widths agree.
    private readonly DenseLayer<T>[] _resize;
    // Of the spectrogram's sequence, then of the wave's.
    private readonly LayerNormalizationLayer<T>[] _norms;
    private readonly HTDemucsTransformerLayer<T>[] _spectralTransformer;
    private readonly HTDemucsTransformerLayer<T>[] _waveTransformer;

    /// <summary>Initializes the network.</summary>
    /// <param name="audioChannels">Channels of the recordings.</param>
    /// <param name="sources">Sources to write.</param>
    /// <param name="fft">Samples in a frame of the spectrogram; frames start every quarter of it.</param>
    /// <param name="widths">Channels of every encoder level, at most four.</param>
    /// <param name="kernelSize">Kernel of the levels.</param>
    /// <param name="stride">Stride of the levels.</param>
    /// <param name="compression">How many times fewer channels the residual branches have inside.</param>
    /// <param name="branches">Residual branches in a level.</param>
    /// <param name="decoderBranches">Whether the decoder levels have them too.</param>
    /// <param name="transformerLayers">Transformer layers of each sequence. Every second one attends to the other sequence.</param>
    /// <param name="transformerChannels">Width of the transformer.</param>
    /// <param name="heads">Attention heads.</param>
    /// <param name="dropoutRate">Dropout in the transformer.</param>
    public HTDemucsNetworkLayer([LayerState] int audioChannels, [LayerState] int sources, [LayerState] int fft, [LayerState] int[] widths,
        [LayerState] int kernelSize, [LayerState] int stride, [LayerState] int compression, [LayerState] int branches, [LayerState] bool decoderBranches,
        [LayerState] int transformerLayers, [LayerState] int transformerChannels, [LayerState] int heads, [LayerState] double dropoutRate)
        : base(new[] { audioChannels, -1 }, new[] { checked(sources * audioChannels), -1 })
    {
        if (audioChannels <= 0) throw new ArgumentOutOfRangeException(nameof(audioChannels));
        if (sources <= 0) throw new ArgumentOutOfRangeException(nameof(sources));
        if (widths is null) throw new ArgumentNullException(nameof(widths));
        if (widths.Length is 0 or > 4 || widths.Any(w => w <= 0))
            throw new ArgumentException("There must be one to four levels, each with a positive number of channels.", nameof(widths));
        if (fft < 8 || (fft & (fft - 1)) != 0) throw new ArgumentOutOfRangeException(nameof(fft), fft, "The transform's length must be a power of two from 8 on.");
        if (kernelSize <= 0) throw new ArgumentOutOfRangeException(nameof(kernelSize));
        if (stride <= 1 || stride > kernelSize) throw new ArgumentOutOfRangeException(nameof(stride), stride, "The stride must be between 2 and the kernel size.");
        if (transformerLayers < 0) throw new ArgumentOutOfRangeException(nameof(transformerLayers));
        if (transformerLayers > 0 && transformerChannels % 4 != 0)
            throw new ArgumentException($"The positions of both axes need a width that is a multiple of 4, not {transformerChannels}.", nameof(transformerChannels));
        // What a level's convolution returns, which is not always its input over the stride.
        int After(int length) => ((length + (2 * (kernelSize / 4)) - kernelSize) / stride) + 1;
        int bins = fft / 2;
        for (int level = 0; level < widths.Length; level++, bins = After(bins))
        {
            if (bins <= kernelSize)
                throw new ArgumentException($"Level {level + 1} would see {bins} frequencies, which must be more than the kernel. Use a longer transform or fewer levels.", nameof(fft));
        }

        _audioChannels = audioChannels;
        _sources = sources;
        _fft = fft;
        _widths = (int[])widths.Clone();
        _kernelSize = kernelSize;
        _stride = stride;
        _compression = compression;
        _branches = branches;
        _decoderBranches = decoderBranches;
        _transformerLayers = transformerLayers;
        _transformerChannels = transformerChannels;
        _heads = heads;
        _dropoutRate = dropoutRate;

        int depth = widths.Length;
        HTDemucsLevelLayer<T>[] Encoder(bool frequency) => Enumerable.Range(0, depth).Select(i => new HTDemucsLevelLayer<T>(
            i > 0 ? widths[i - 1] : frequency ? 2 * audioChannels : audioChannels, widths[i], kernelSize, stride, false, frequency, false, compression, branches)).ToArray();
        HTDemucsLevelLayer<T>[] Decoder(bool frequency) => Enumerable.Range(0, depth).Reverse().Select(i => new HTDemucsLevelLayer<T>(
            widths[i], i > 0 ? widths[i - 1] : sources * audioChannels * (frequency ? 2 : 1), kernelSize, stride, true, frequency, i == 0, compression,
            decoderBranches ? branches : 0)).ToArray();
        _spectralEncoder = Encoder(true);
        _waveEncoder = Encoder(false);
        _spectralDecoder = Decoder(true);
        _waveDecoder = Decoder(false);

        // A running sum of normal draws, so that neighboring frequencies start alike.
        var random = RandomSeed.HasValue
            ? AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(RandomSeed.Value)
            : AiDotNet.Tensors.Helpers.RandomHelper.CreateSecureRandom();
        int rows = After(fft / 2);
        var embedding = new double[rows * widths[0]];
        for (int c = 0; c < widths[0]; c++)
        {
            double sum = 0;
            for (int f = 0; f < rows; f++)
            {
                sum += Math.Sqrt(-2 * Math.Log(1 - random.NextDouble())) * Math.Cos(2 * Math.PI * random.NextDouble());
                embedding[(f * widths[0]) + c] = sum / Math.Sqrt(f + 1) / EmbeddingScale;
            }
        }

        _embedding = new Tensor<double>(embedding, new[] { rows, widths[0] }).Cast<T>();
        RegisterTrainableParameter(_embedding, PersistentTensorRole.Weights);

        int inner = widths[depth - 1];
        _resize = transformerLayers == 0 || transformerChannels == inner ? Array.Empty<DenseLayer<T>>()
            : new[] { transformerChannels, inner, transformerChannels, inner }
                .Select(outputs => new DenseLayer<T>(outputs, new IdentityActivation<T>() as IActivationFunction<T>, biasMode: BiasMode.Always)).ToArray();
        _norms = Enumerable.Range(0, transformerLayers == 0 ? 0 : 2).Select(_ => new LayerNormalizationLayer<T>(transformerChannels, Epsilon)).ToArray();
        HTDemucsTransformerLayer<T>[] Transformer() => Enumerable.Range(0, transformerLayers).Select(i => new HTDemucsTransformerLayer<T>(
            transformerChannels, heads, 4 * transformerChannels, dropoutRate, i % 2 == 1)).ToArray();
        _spectralTransformer = Transformer();
        _waveTransformer = Transformer();
    }

    /// <summary>The encoder and decoder of the spectrogram, then those of the wave.</summary>
    internal IReadOnlyList<HTDemucsLevelLayer<T>[]> Levels => [_spectralEncoder, _spectralDecoder, _waveEncoder, _waveDecoder];
    internal Tensor<T> Embedding => _embedding;
    internal IReadOnlyList<DenseLayer<T>> Resize => _resize;
    internal IReadOnlyList<LayerNormalizationLayer<T>> Norms => _norms;
    /// <summary>The transformer layers of the spectrogram, then those of the wave.</summary>
    internal IReadOnlyList<HTDemucsTransformerLayer<T>[]> Transformers => [_spectralTransformer, _waveTransformer];

    /// <inheritdoc />
    public override bool SupportsTraining => true;

    /// <inheritdoc />
    public IReadOnlyList<OutputAxisContract>? OutputAxesFor(int inputRank)
        => inputRank != 3 ? null :
        [
            new(TensorAxis.Batch, AxisRelation.Same(TensorAxis.Batch)),
            new(TensorAxis.Channels, AxisRelation.Fixed(_sources * _audioChannels)),
            new(TensorAxis.Time, AxisRelation.Same(TensorAxis.Time)),
        ];

    /// <inheritdoc />
    protected override Tensor<T> ForwardTraced(Tensor<T> input)
    {
        if (input.Rank != 3 || input.Shape[1] != _audioChannels || input.Shape[2] == 0)
            throw new ArgumentException($"Expected [batch, {_audioChannels}, samples], got [{string.Join(",", input.Shape.ToArray())}].", nameof(input));
        EnsureInitializedFromInput(input);
        int batch = input.Shape[0], samples = input.Shape[2], depth = _widths.Length, outputs = _sources * _audioChannels;

        var spectral = Spectrogram(input);
        var (spectralMean, spectralDeviation) = DemucsOperations<T>.Statistics(spectral);
        var (waveMean, waveDeviation) = DemucsOperations<T>.Statistics(input);
        spectral = Standardized(spectral, spectralMean, spectralDeviation);
        var wave = Engine.Reshape(Standardized(input, waveMean, waveDeviation), new[] { batch, _audioChannels, samples, 1 });

        Tensor<T>[] spectralSkips = new Tensor<T>[depth], waveSkips = new Tensor<T>[depth];
        int[] spectralLengths = new int[depth], waveLengths = new int[depth];
        for (int i = 0; i < depth; i++)
        {
            spectralLengths[i] = spectral.Shape[2];
            waveLengths[i] = wave.Shape[2];
            wave = _waveEncoder[i].Forward(wave);
            spectral = _spectralEncoder[i].Forward(spectral);
            if (i == 0)
            {
                var perFrequency = Engine.Reshape(Engine.TensorTranspose(_embedding), new[] { 1, _widths[0], spectral.Shape[2], 1 });
                spectral = Engine.TensorAdd(spectral, Engine.TensorBroadcastTo(
                    Engine.TensorMultiplyScalar(perFrequency, NumOps.FromDouble(EmbeddingScale * EmbeddingWeight)), spectral.Shape.ToArray()));
            }

            spectralSkips[i] = spectral;
            waveSkips[i] = wave;
        }

        if (_transformerLayers > 0) (spectral, wave) = Transform(spectral, wave);

        for (int i = 0; i < depth; i++)
        {
            int level = depth - 1 - i;
            spectral = Cropped(_spectralDecoder[i].Forward(Engine.TensorAdd(spectral, spectralSkips[level])), spectralLengths[level]);
            wave = Cropped(_waveDecoder[i].Forward(Engine.TensorAdd(wave, waveSkips[level])), waveLengths[level]);
        }

        var shape = new[] { batch, outputs, samples };
        return Engine.TensorAdd(
            Recording(Restored(spectral, spectralMean, spectralDeviation), batch * outputs, samples, shape),
            Restored(Engine.Reshape(wave, shape), waveMean, waveDeviation));
    }

    private Tensor<T> Standardized(Tensor<T> x, Tensor<T> mean, Tensor<T> deviation)
    {
        var shape = x.Shape.ToArray();
        return Engine.TensorDivide(Engine.TensorSubtract(x, Engine.TensorBroadcastTo(mean, shape)),
            Engine.TensorBroadcastTo(Engine.TensorAddScalar(deviation, NumOps.FromDouble(Epsilon)), shape));
    }

    private Tensor<T> Restored(Tensor<T> x, Tensor<T> mean, Tensor<T> deviation)
    {
        var shape = x.Shape.ToArray();
        return Engine.TensorAdd(Engine.TensorMultiply(x, Engine.TensorBroadcastTo(deviation, shape)), Engine.TensorBroadcastTo(mean, shape));
    }

    /// <summary>What an encoder level saw of a decoder level's output: without the padding at the start, at the old length.</summary>
    private Tensor<T> Cropped(Tensor<T> x, int length)
    {
        var shape = x._shape;
        int start = _kernelSize / 4, missing = Math.Max(0, start + length - shape[2]);
        if (missing > 0) x = Engine.TensorConstantPad(x, new[] { 0, 0, 0, missing }, NumOps.Zero);
        return Engine.TensorSlice(x, new[] { 0, 0, start, 0 }, new[] { shape[0], shape[1], length, shape[3] });
    }

    private (Tensor<T> Spectral, Tensor<T> Wave) Transform(Tensor<T> spectral, Tensor<T> wave)
    {
        int batch = spectral.Shape[0], channels = spectral.Shape[1], bins = spectral.Shape[2], frames = spectral.Shape[3], length = wave.Shape[2];
        var turned = new[] { 0, 3, 2, 1 };
        var x = Engine.Reshape(Engine.TensorPermute(spectral, turned).Contiguous(), new[] { batch, frames * bins, channels });
        var y = Engine.TensorPermute(Engine.Reshape(wave, new[] { batch, channels, length }), new[] { 0, 2, 1 }).Contiguous();
        if (_resize.Length > 0)
        {
            x = _resize[0].Forward(x);
            y = _resize[2].Forward(y);
        }

        x = Placed(_norms[0].Forward(x), PlanePositions(frames, bins, _transformerChannels));
        y = Placed(_norms[1].Forward(y), LinePositions(length, _transformerChannels));
        for (int i = 0; i < _transformerLayers; i++)
        {
            bool cross = i % 2 == 1;
            var next = cross ? _spectralTransformer[i].Forward(x, y) : _spectralTransformer[i].Forward(x);
            y = cross ? _waveTransformer[i].Forward(y, x) : _waveTransformer[i].Forward(y);
            x = next;
        }

        if (_resize.Length > 0)
        {
            x = _resize[1].Forward(x);
            y = _resize[3].Forward(y);
        }

        return (Engine.TensorPermute(Engine.Reshape(x, new[] { batch, frames, bins, channels }), turned).Contiguous(),
            Engine.Reshape(Engine.TensorPermute(y, new[] { 0, 2, 1 }).Contiguous(), new[] { batch, channels, length, 1 }));
    }

    private Tensor<T> Placed(Tensor<T> x, double[] positions)
        => Engine.TensorAdd(x, Engine.TensorBroadcastTo(new Tensor<double>(positions, new[] { 1, x.Shape[1], x.Shape[2] }).Cast<T>(), x.Shape.ToArray()));

    /// <summary>Sines and cosines of the frame in one half of the channels, of the frequency in the other.</summary>
    private static double[] PlanePositions(int frames, int bins, int channels)
    {
        int half = channels / 2;
        var positions = new double[frames * bins * channels];
        for (int k = 0; k < half; k += 2)
        {
            double rate = Math.Exp(-Math.Log(MaxPeriod) / half * k);
            for (int t = 0; t < frames; t++)
                for (int f = 0; f < bins; f++)
                {
                    int at = (((t * bins) + f) * channels) + k;
                    positions[at] = Math.Sin(t * rate);
                    positions[at + 1] = Math.Cos(t * rate);
                    positions[at + half] = Math.Sin(f * rate);
                    positions[at + half + 1] = Math.Cos(f * rate);
                }
        }

        return positions;
    }

    /// <summary>Cosines of the position in one half of the channels, sines in the other.</summary>
    private static double[] LinePositions(int length, int channels)
    {
        int half = channels / 2;
        var positions = new double[length * channels];
        for (int k = 0; k < half; k++)
        {
            double period = Math.Pow(MaxPeriod, k / (double)(half - 1));
            for (int t = 0; t < length; t++)
            {
                positions[(t * channels) + k] = Math.Cos(t / period);
                positions[(t * channels) + half + k] = Math.Sin(t / period);
            }
        }

        return positions;
    }

    /// <summary>The spectrogram <c>[B, 2C, F, frames]</c> without the highest frequency, a frame for every started hop. The real
    /// and imaginary parts of a channel are next to each other.</summary>
    private Tensor<T> Spectrogram(Tensor<T> input)
    {
        int batch = input.Shape[0], rows = batch * _audioChannels, samples = input.Shape[2], hop = _fft / Covering;
        int frames = ((samples - 1) / hop) + 1, before = hop / 2 * 3, after = before + (frames * hop) - samples;
        var signal = Engine.Reshape(input, new[] { rows, samples });

        // The ends are mirrored; a recording too short for that gets silence first.
        int around = Math.Max(before, after), length = samples;
        if (samples <= around)
        {
            int extra = around - samples + 1, right = Math.Min(after, extra), left = extra - right;
            signal = Engine.TensorConstantPad(signal, new[] { left, right }, NumOps.Zero);
            before -= left;
            length += extra;
        }

        var picks = new int[(frames + Covering - 1) * hop];
        for (int i = 0; i < picks.Length; i++)
        {
            int at = Math.Abs(i - before);
            picks[i] = at < length ? at : (2 * (length - 1)) - at;
        }

        var blocks = Engine.Reshape(Engine.TensorIndexSelect(signal, new Tensor<int>(picks, new[] { picks.Length }), 1), new[] { rows, frames + Covering - 1, hop });
        var pieces = Enumerable.Range(0, Covering).Select(k => Engine.TensorSlice(blocks, new[] { 0, k, 0 }, new[] { rows, frames, hop })).ToArray();
        var spectrum = Engine.RFFT(Windowed(Engine.TensorConcatenate(pieces, 2), 1 / Math.Sqrt(_fft)));
        var pairs = Engine.TensorSlice(Engine.Reshape(spectrum, new[] { rows, frames, (_fft / 2) + 1, 2 }), new[] { 0, 0, 0, 0 }, new[] { rows, frames, _fft / 2, 2 });
        return Engine.Reshape(Engine.TensorPermute(pairs, new[] { 0, 3, 2, 1 }).Contiguous(), new[] { batch, 2 * _audioChannels, _fft / 2, frames });
    }

    /// <summary>The recordings of spectrograms: the inverse of <see cref="Spectrogram"/>.</summary>
    private Tensor<T> Recording(Tensor<T> spectral, int rows, int samples, int[] shape)
    {
        int bins = _fft / 2, frames = spectral.Shape[3], hop = _fft / Covering;
        var pairs = Engine.TensorPermute(Engine.Reshape(spectral, new[] { rows, 2, bins, frames }), new[] { 0, 3, 2, 1 }).Contiguous();
        pairs = Engine.Reshape(Engine.TensorConstantPad(pairs, new[] { 0, 0, 0, 1 }, NumOps.Zero), new[] { rows, frames, 2 * (bins + 1) });
        // The squares of the windows over a sample always add up to 1.5.
        var signals = Windowed(Engine.IRFFT(pairs, _fft), Math.Sqrt(_fft) / 1.5);

        Tensor<T>? sum = null;
        for (int k = 0; k < Covering; k++)
        {
            var piece = Engine.TensorConstantPad(Engine.TensorSlice(signals, new[] { 0, 0, k * hop }, new[] { rows, frames, hop }),
                new[] { 0, 0, k, Covering - 1 - k }, NumOps.Zero);
            sum = sum is null ? piece : Engine.TensorAdd(sum, piece);
        }

        if (sum is null) throw new InvalidOperationException("The spectrogram has no frames.");
        return Engine.Reshape(Engine.TensorSlice(Engine.Reshape(sum, new[] { rows, (frames + Covering - 1) * hop }), new[] { 0, hop / 2 * 3 }, new[] { rows, samples }), shape);
    }

    private Tensor<T> Windowed(Tensor<T> frames, double scale)
    {
        var window = Enumerable.Range(0, _fft).Select(n => scale * 0.5 * (1 - Math.Cos(2 * Math.PI * n / _fft))).ToArray();
        return Engine.TensorMultiply(frames, Engine.TensorBroadcastTo(new Tensor<double>(window, new[] { 1, 1, _fft }).Cast<T>(), frames.Shape.ToArray()));
    }

    private IEnumerable<LayerBase<T>> Parts()
        => Levels.SelectMany(l => l).Cast<LayerBase<T>>().Concat(_resize).Concat(_norms).Concat(_spectralTransformer).Concat(_waveTransformer);

    /// <inheritdoc />
    public override void SetTrainingMode(bool isTraining)
    {
        base.SetTrainingMode(isTraining);
        foreach (var layer in Parts()) layer.SetTrainingMode(isTraining);
    }

    /// <inheritdoc />
    public override void ResetState()
    {
        foreach (var layer in Parts()) layer.ResetState();
    }

    /// <inheritdoc />
    protected override void Dispose(bool disposing)
    {
        try
        {
            if (disposing) DisposeOnceGuard.DisposeAll(Parts(), GetType().Name);
        }
        finally
        {
            base.Dispose(disposing);
        }
    }

    /// <inheritdoc />
    internal override Dictionary<string, string> GetMetadata()
    {
        var culture = System.Globalization.CultureInfo.InvariantCulture;
        var metadata = base.GetMetadata();
        metadata["AudioChannels"] = _audioChannels.ToString(culture);
        metadata["Sources"] = _sources.ToString(culture);
        metadata["Fft"] = _fft.ToString(culture);
        metadata["Widths"] = string.Join(",", _widths.Select(w => w.ToString(culture)));
        metadata["KernelSize"] = _kernelSize.ToString(culture);
        metadata["Stride"] = _stride.ToString(culture);
        metadata["Compression"] = _compression.ToString(culture);
        metadata["Branches"] = _branches.ToString(culture);
        metadata["DecoderBranches"] = _decoderBranches.ToString(culture);
        metadata["TransformerLayers"] = _transformerLayers.ToString(culture);
        metadata["TransformerChannels"] = _transformerChannels.ToString(culture);
        metadata["Heads"] = _heads.ToString(culture);
        metadata["DropoutRate"] = _dropoutRate.ToString("R", culture);
        return metadata;
    }
}
