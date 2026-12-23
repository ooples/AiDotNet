using AiDotNet.Audio.Features;
using AiDotNet.NeuralNetworks.Layers;

namespace AiDotNet.TextToSpeech.FromPapers;

/// <summary>The sizes of <see cref="ResNetSpeakerEncoder{T}"/>; the defaults are the paper's H / ASP configuration.</summary>
internal sealed record ResNetSpeakerEncoderConfiguration
{
    /// <summary>The waveform's sample rate. The paper's VoxCeleb recordings are 16 kHz.</summary>
    public int SampleRate { get; init; } = 16000;

    /// <summary>The FFT size (§2.1: 512).</summary>
    public int FftSize { get; init; } = 512;

    /// <summary>The Hamming window in samples (§2.1: 25 ms).</summary>
    public int WindowSize { get; init; } = 400;

    /// <summary>The step between frames in samples (§2.1: 10 ms).</summary>
    public int HopSize { get; init; } = 160;

    /// <summary>The mel bands (§2.1: 64).</summary>
    public int MelChannels { get; init; } = 64;

    /// <summary>The pre-emphasis coefficient (§2.1: 0.97).</summary>
    public double PreEmphasis { get; init; } = 0.97;

    /// <summary>The channels of the four residual stages; the first is also the first convolution's (Table 1).</summary>
    public int[] Channels { get; init; } = { 32, 64, 128, 256 };

    /// <summary>The two-convolution blocks of each stage (ResNet-34, He et al. 2016: 3, 4, 6, 3).</summary>
    public int[] Blocks { get; init; } = { 3, 4, 6, 3 };

    /// <summary>The width of the attention's hidden layer. The paper doesn't state it. The default, 128, is this library's own
    /// choice; with it the network has the 8.0 million parameters §2.2 gives.</summary>
    public int AttentionChannels { get; init; } = 128;

    /// <summary>The width of the embedding (Table 1: 512).</summary>
    public int EmbeddingDim { get; init; } = 512;

    /// <summary>The mel bands left after the three stages that halve them.</summary>
    internal int PooledBands => Halve(Halve(Halve(MelChannels)));

    private static int Halve(int size) => (size + 1) / 2;

    /// <summary>Checks that the sizes can work together.</summary>
    internal void Validate()
    {
        foreach (var (value, name) in new[]
                 {
                     (SampleRate, nameof(SampleRate)), (FftSize, nameof(FftSize)), (WindowSize, nameof(WindowSize)), (HopSize, nameof(HopSize)),
                     (MelChannels, nameof(MelChannels)), (AttentionChannels, nameof(AttentionChannels)), (EmbeddingDim, nameof(EmbeddingDim)),
                 })
            if (value < 1) throw new ArgumentException($"{name} must be at least 1, got {value}.");
        if (WindowSize > FftSize) throw new ArgumentException($"{nameof(WindowSize)} ({WindowSize}) must not exceed {nameof(FftSize)} ({FftSize}).");
        if (!(PreEmphasis >= 0 && PreEmphasis < 1)) throw new ArgumentException($"{nameof(PreEmphasis)} must be at least 0 and below 1.");
        if (Channels is not { Length: 4 } || Channels.Any(c => c < 1)) throw new ArgumentException($"{nameof(Channels)} needs four positive widths.");
        if (Blocks is not { Length: 4 } || Blocks.Any(b => b < 1)) throw new ArgumentException($"{nameof(Blocks)} needs four positive counts.");
    }
}

/// <summary>
/// The H / ASP speaker encoder of "Clova Baseline System for the VoxCeleb Speaker Recognition Challenge 2020" (Heo et al.,
/// arXiv:2009.14153): a waveform to one embedding per utterance.
/// </summary>
/// <remarks>
/// <para>
/// Written from the paper only. §2.1: pre-emphasis, a Hamming-window spectrogram, 64 log mel bands, each normalized to
/// zero mean and unit variance over the utterance. §2.2 and Table 1: a ResNet-34 with half the channels and no stride in its
/// first convolution, attentive statistics pooling with a weight per channel (Okabe et al. 2018: the weighted mean and
/// standard deviation), and a linear layer.
/// </para>
/// <para>
/// This library's own choices, which the paper leaves open: HTK mel bands from 0 Hz to half the sample rate over the power
/// spectrum, 1e-6 added before the logarithm, no padding at the ends of the recording, a tanh in the attention, and a
/// batch-normalized 1×1 convolution where a residual block changes shape (He et al.'s option B).
/// </para>
/// <para>Every step is an engine operation, so gradients reach the waveform. <see cref="Frozen"/> keeps the statistics of the
/// batch normalizations and empties <see cref="TrainableLayers"/>; gradients still pass through.</para>
/// </remarks>
internal sealed class ResNetSpeakerEncoder<T>
{
    private static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();

    private sealed record Block(Conv2DLayer<T> First, BatchNormalizationLayer<T> FirstNorm, Conv2DLayer<T> Second,
        BatchNormalizationLayer<T> SecondNorm, Conv2DLayer<T>? Shortcut, BatchNormalizationLayer<T>? ShortcutNorm);

    private readonly IEngine _engine;
    private readonly ResNetSpeakerEncoderConfiguration _c;
    private readonly List<LayerBase<T>> _layers = new();
    private readonly List<Block> _blocks = new();
    private readonly Conv2DLayer<T> _input;
    private readonly BatchNormalizationLayer<T> _inputNorm;
    private readonly Conv2DLayer<T> _attentionHidden;
    private readonly Conv2DLayer<T> _attentionScore;
    private readonly Conv2DLayer<T> _projection;
    private readonly Tensor<T> _cosine;
    private readonly Tensor<T> _sine;
    private readonly Tensor<T> _mel;
    private bool _frozen;
    private bool _training;

    /// <summary>Creates the encoder with random weights.</summary>
    public ResNetSpeakerEncoder(IEngine engine, ResNetSpeakerEncoderConfiguration? configuration = null)
    {
        _engine = engine;
        _c = configuration ?? new ResNetSpeakerEncoderConfiguration();
        _c.Validate();
        _input = Convolution(1, _c.Channels[0], 3, 1);
        _inputNorm = Norm(_c.Channels[0]);
        int width = _c.Channels[0];
        for (int stage = 0; stage < 4; stage++)
            for (int block = 0; block < _c.Blocks[stage]; block++)
            {
                int channels = _c.Channels[stage], stride = stage > 0 && block == 0 ? 2 : 1;
                bool reshapes = stride != 1 || width != channels;
                _blocks.Add(new Block(Convolution(width, channels, 3, stride), Norm(channels), Convolution(channels, channels, 3, 1), Norm(channels),
                    reshapes ? Convolution(width, channels, 1, stride) : null, reshapes ? Norm(channels) : null));
                width = channels;
            }
        int pooled = width * _c.PooledBands;
        _attentionHidden = Add(new Conv2DLayer<T>(pooled, _c.AttentionChannels, 1, 1, 1, 1, 0, 0));
        _attentionScore = Add(new Conv2DLayer<T>(_c.AttentionChannels, pooled, 1, 1, 1, 1, 0, 0));
        _projection = Add(new Conv2DLayer<T>(2 * pooled, _c.EmbeddingDim, 1, 1, 1, 1, 0, 0));
        (_cosine, _sine) = FourierBasis();
        _mel = MelMatrix();
        SetTrainingMode(false);
    }

    /// <summary>The width of the embedding.</summary>
    public int EmbeddingDim => _c.EmbeddingDim;

    /// <summary>The shortest waveform the encoder takes, in samples: one window.</summary>
    public int MinimumSamples => _c.WindowSize;

    /// <summary>Every layer, for saving, loading and counting parameters.</summary>
    public IReadOnlyList<LayerBase<T>> Layers => _layers;

    /// <summary>The layers an optimizer updates: none while <see cref="Frozen"/>.</summary>
    public IReadOnlyList<LayerBase<T>> TrainableLayers => _frozen ? Array.Empty<LayerBase<T>>() : _layers;

    /// <summary>Whether the encoder is fixed. A new encoder isn't.</summary>
    public bool Frozen
    {
        get => _frozen;
        set
        {
            _frozen = value;
            ApplyMode();
        }
    }

    /// <summary>Selects batch statistics (training) or the running ones; a <see cref="Frozen"/> encoder always uses the
    /// running ones.</summary>
    public void SetTrainingMode(bool training)
    {
        _training = training;
        ApplyMode();
    }

    private void ApplyMode()
    {
        foreach (var layer in _layers) layer.SetTrainingMode(_training && !_frozen);
    }

    private TLayer Add<TLayer>(TLayer layer) where TLayer : LayerBase<T>
    {
        _layers.Add(layer);
        return layer;
    }

    private Conv2DLayer<T> Convolution(int inputs, int outputs, int kernel, int stride) =>
        Add(new Conv2DLayer<T>(inputs, outputs, kernel, kernel, stride, stride, kernel / 2, kernel / 2, useBias: false));

    private BatchNormalizationLayer<T> Norm(int channels) =>
        Add(new BatchNormalizationLayer<T>(channels, 1e-5) { Layout = BatchNormDataLayout.ChannelsFirst });

    /// <summary>The embeddings <c>[batch, <see cref="EmbeddingDim"/>]</c> of waveforms <c>[batch, samples]</c> or
    /// <c>[samples]</c>.</summary>
    public Tensor<T> Forward(Tensor<T> waveform) => Embed(LogMel(waveform));

    /// <summary>The normalized log mel bands <c>[batch, mels, frames]</c> of a waveform (§2.1).</summary>
    internal Tensor<T> LogMel(Tensor<T> waveform)
    {
        if (waveform.Rank is not (1 or 2))
            throw new ArgumentException($"Expected a waveform [batch, samples] or [samples], got [{string.Join(", ", waveform.Shape)}].", nameof(waveform));
        int batch = waveform.Rank == 2 ? waveform.Shape[0] : 1, samples = waveform.Shape[waveform.Rank - 1];
        if (samples < _c.WindowSize)
            throw new ArgumentException($"The waveform has {samples} samples; the speaker encoder needs at least {_c.WindowSize}.", nameof(waveform));
        var x = _engine.Reshape(waveform, new[] { batch, samples });
        // y_t = x_t − 0.97 x_{t−1}; the first sample has no predecessor and stays.
        if (_c.PreEmphasis > 0 && samples > 1)
        {
            var later = _engine.TensorSlice(x, new[] { 0, 1 }, new[] { batch, samples - 1 });
            var earlier = _engine.TensorSlice(x, new[] { 0, 0 }, new[] { batch, samples - 1 });
            x = _engine.TensorConcatenate(new[]
            {
                _engine.TensorSlice(x, new[] { 0, 0 }, new[] { batch, 1 }),
                _engine.TensorSubtract(later, _engine.TensorMultiplyScalar(earlier, NumOps.FromDouble(_c.PreEmphasis))),
            }, 1);
        }
        int frames = 1 + (samples - _c.WindowSize) / _c.HopSize, bins = _c.FftSize / 2 + 1;
        var positions = new int[frames * _c.WindowSize];
        for (int i = 0; i < positions.Length; i++) positions[i] = i / _c.WindowSize * _c.HopSize + i % _c.WindowSize;
        var framed = _engine.Reshape(_engine.TensorIndexSelect(x, new Tensor<int>(positions, new[] { positions.Length }), 1),
            new[] { batch * frames, _c.WindowSize });
        var real = _engine.TensorMatMul(framed, _cosine);
        var imaginary = _engine.TensorMatMul(framed, _sine);
        var power = _engine.TensorAdd(_engine.TensorMultiply(real, real), _engine.TensorMultiply(imaginary, imaginary));
        var mel = _engine.TensorMatMul(_engine.Reshape(power, new[] { batch * frames, bins }), _mel);
        var log = _engine.TensorLog(_engine.TensorAddScalar(mel, NumOps.FromDouble(1e-6)));
        var bands = _engine.TensorPermute(_engine.Reshape(log, new[] { batch, frames, _c.MelChannels }), new[] { 0, 2, 1 });
        var centered = _engine.TensorSubtract(bands, Spread(MeanOverTime(bands), frames));
        var variance = MeanOverTime(_engine.TensorMultiply(centered, centered));
        var deviation = _engine.TensorSqrt(_engine.TensorAddScalar(variance, NumOps.FromDouble(1e-5)));
        return _engine.TensorDivide(centered, Spread(deviation, frames));
    }

    /// <summary>The embeddings of normalized log mel bands <c>[batch, mels, frames]</c> (§2.2, Table 1).</summary>
    internal Tensor<T> Embed(Tensor<T> bands)
    {
        int batch = bands.Shape[0];
        var x = _engine.Reshape(bands, new[] { batch, 1, bands.Shape[1], bands.Shape[2] });
        x = _engine.ReLU(_inputNorm.Forward(_input.Forward(x)));
        foreach (var block in _blocks)
        {
            var y = _engine.ReLU(block.FirstNorm.Forward(block.First.Forward(x)));
            y = block.SecondNorm.Forward(block.Second.Forward(y));
            var skip = block.Shortcut is { } shortcut && block.ShortcutNorm is { } norm ? norm.Forward(shortcut.Forward(x)) : x;
            x = _engine.ReLU(_engine.TensorAdd(y, skip));
        }
        int channels = x.Shape[1] * x.Shape[2], frames = x.Shape[3];
        var flat = _engine.Reshape(x, new[] { batch, channels, frames });
        var pooled = Pool(flat, AttentionWeights(flat));
        return _engine.Reshape(_projection.Forward(_engine.Reshape(pooled, new[] { batch, 2 * channels, 1, 1 })), new[] { batch, _c.EmbeddingDim });
    }

    // One weight per channel and frame, adding up to 1 over the frames.
    private Tensor<T> AttentionWeights(Tensor<T> x)
    {
        var column = _engine.Reshape(x, new[] { x.Shape[0], x.Shape[1], 1, x.Shape[2] });
        var scores = _attentionScore.Forward(_engine.TensorTanh(_attentionHidden.Forward(column)));
        return _engine.Softmax(_engine.Reshape(scores, new[] { x.Shape[0], x.Shape[1], x.Shape[2] }), axis: 2);
    }

    /// <summary>Attentive statistics pooling: the weighted mean and standard deviation over the frames of
    /// <paramref name="x"/> <c>[batch, channels, frames]</c>, as <c>[batch, 2 · channels]</c>.</summary>
    internal Tensor<T> Pool(Tensor<T> x, Tensor<T> weights)
    {
        int batch = x.Shape[0], channels = x.Shape[1], frames = x.Shape[2];
        var mean = _engine.ReduceSum(_engine.TensorMultiply(weights, x), new[] { 2 }, keepDims: true);
        var centered = _engine.TensorSubtract(x, Spread(mean, frames));
        var variance = _engine.ReduceSum(_engine.TensorMultiply(weights, _engine.TensorMultiply(centered, centered)), new[] { 2 }, keepDims: true);
        var deviation = _engine.TensorSqrt(_engine.TensorAddScalar(variance, NumOps.FromDouble(1e-9)));
        return _engine.Reshape(_engine.TensorConcatenate(new[] { mean, deviation }, 1), new[] { batch, 2 * channels });
    }

    private Tensor<T> MeanOverTime(Tensor<T> x) => _engine.TensorMultiplyScalar(
        _engine.ReduceSum(x, new[] { 2 }, keepDims: true), NumOps.FromDouble(1.0 / x.Shape[2]));

    private Tensor<T> Spread(Tensor<T> column, int frames) =>
        _engine.TensorBroadcastTo(column, new[] { column.Shape[0], column.Shape[1], frames });

    // The windowed discrete Fourier transform as two matrices [window, bins].
    private (Tensor<T> Cosine, Tensor<T> Sine) FourierBasis()
    {
        int bins = _c.FftSize / 2 + 1;
        var cosine = new T[_c.WindowSize * bins];
        var sine = new T[_c.WindowSize * bins];
        for (int n = 0; n < _c.WindowSize; n++)
        {
            double window = 0.54 - 0.46 * Math.Cos(2.0 * Math.PI * n / _c.WindowSize);
            for (int k = 0; k < bins; k++)
            {
                double angle = 2.0 * Math.PI * ((long)n * k % _c.FftSize) / _c.FftSize;
                cosine[n * bins + k] = NumOps.FromDouble(window * Math.Cos(angle));
                sine[n * bins + k] = NumOps.FromDouble(-window * Math.Sin(angle));
            }
        }
        return (new Tensor<T>(cosine, new[] { _c.WindowSize, bins }), new Tensor<T>(sine, new[] { _c.WindowSize, bins }));
    }

    // The mel filters as [bins, mels].
    private Tensor<T> MelMatrix()
    {
        int bins = _c.FftSize / 2 + 1;
        var filters = MelFilterbanks.Htk(_c.SampleRate, _c.FftSize, _c.MelChannels, 0.0, _c.SampleRate / 2.0);
        var values = new T[bins * _c.MelChannels];
        for (int k = 0; k < bins; k++)
            for (int m = 0; m < _c.MelChannels; m++) values[k * _c.MelChannels + m] = NumOps.FromDouble(filters[m, k]);
        return new Tensor<T>(values, new[] { bins, _c.MelChannels });
    }
}
