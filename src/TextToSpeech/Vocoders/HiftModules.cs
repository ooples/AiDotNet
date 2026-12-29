using AiDotNet.ModelLoading;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Training;

namespace AiDotNet.TextToSpeech.Vocoders;

/// <summary>The sizes of a HiFT generator (CosyVoice's <c>HiFTGenerator</c> arguments).</summary>
internal sealed record HiftConfiguration(
    int InChannels, int BaseChannels, int Harmonics, int SampleRate, double NsfAlpha, double NsfSigma, double VoicedThreshold,
    int[] UpsampleRates, int[] UpsampleKernels, int FftSize, int HopSize, int[] ResblockKernels, int[][] ResblockDilations,
    int[] SourceKernels, int[][] SourceDilations, double LeakySlope, double AudioLimit, int F0Channels,
    bool Causal = false, int ConvPreLookRight = 4)
{
    /// <summary>Waveform samples per mel frame: the upsampling rates' product times the iSTFT hop.</summary>
    public int UpsampleScale => UpsampleRates.Aggregate(1, (a, b) => a * b) * HopSize;

    /// <summary>The original <c>SineGen</c> at any rate (Chatterbox's S3Gen keeps it at 24 kHz); CosyVoice uses it only at
    /// 22.05 kHz and <c>SineGen2</c> otherwise.</summary>
    public bool OriginalSineGen { get; init; }
}

/// <summary>
/// HiFTNet's generator as CosyVoice implements it (FunAudioLLM/CosyVoice <c>cosyvoice/hifigan/generator.py</c>; Li et
/// al. 2023): a neural source filter (an F0 predictor, a harmonic sine source merged to one excitation) driving a HiFi-GAN
/// upsampler whose output is an STFT, inverted to the waveform.
/// </summary>
/// <remarks>
/// <para><b>F0</b> (<c>ConvRNNF0Predictor</c>): five weight-normalized 3-wide convolutions with ELU, a linear map to one
/// value per frame, its absolute value.</para>
/// <para><b>Source</b> (<c>SourceModuleHnNSF</c> with <c>SineGen</c>): F0 repeated to the sample rate; harmonics k = 1 … H+1
/// at phase 2π·frac(Σ k·f0/sr) (harmonics above the first get a random starting phase), amplitude α where F0 exceeds the
/// voiced threshold, plus Gaussian noise (σ where voiced, α/3 where not); a linear merge of the harmonics and tanh. No
/// gradient reaches F0 through the source.</para>
/// <para><b>Decode</b>: the source's STFT (n_fft, hop, Hann window, centred) as real and imaginary channels feeds each
/// upsampling stage through a downsampling convolution and a Snake residual block; each stage is leaky ReLU,
/// a weight-normalized transposed convolution, the source branch added, and the mean of the multi-receptive-field residual
/// blocks (the last stage first reflection-pads one frame on the left). After leaky ReLU (slope 0.01) a
/// weight-normalized convolution gives n_fft + 2 channels: the magnitude's log (exp, clipped at 100) and the phase (sin),
/// which the inverse STFT turns into audio, clamped to ±0.99.</para>
/// </remarks>
internal sealed class HiftGenerator<T>
{
    private static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();
    private readonly IEngine _constructionEngine;
    private IEngine _engine => AiDotNet.Engines.ModelEngineLease.Current?.Engine ?? _constructionEngine;
    private readonly Tensor<T> _stftBasis;   // [n_fft + 2, 1, 1, n_fft]: the windowed cosines, then the negated sines
    private readonly InverseStft<T> _istft;

    internal sealed record ResBlock(List<SnakeLayer<T>> Snakes1, List<NormedConv1DLayer<T>> Convs1, List<SnakeLayer<T>> Snakes2,
        List<NormedConv1DLayer<T>> Convs2, int Kernel, int[] Dilations);

    public HiftGenerator(IEngine engine, List<LayerBase<T>> layers, HiftConfiguration configuration, Random initialization)
    {
        _constructionEngine = engine;
        Configuration = configuration;
        var c = configuration;
        TLayer Add<TLayer>(TLayer layer) where TLayer : LayerBase<T> { layers.Add(layer); return layer; }
        // No N(0, 0.01) redraw: the reference applies init_weights (to ups, conv_post and the ResBlock convolutions) after
        // weight_norm, so it writes only the derived `weight` tensor, which weight_norm recomputes from weight_g and weight_v
        // on every forward. Those convolutions train from PyTorch's default draw (null init below: the layer's own
        // U(±1/√fan_in) weights and bias, g = ||v||), seeded from the initialization stream.
        Func<double> Kaiming(int fanIn) => () => (2 * initialization.NextDouble() - 1) / Math.Sqrt(fanIn);
        NormedConv1DLayer<T> Conv(int input, int output, int kernel, int stride, int dilation, int padding, bool weightNorm,
            Func<double>? init, bool transposed = false)
        {
            var conv = Add(new NormedConv1DLayer<T>(input, output, kernel, stride, dilation, 1, padding, transposed,
                weightNorm ? ConvolutionNormalization.Weight : ConvolutionNormalization.None, 0, true, initialization));
            if (init is not null) conv.Reinitialize(init, bias: 0.0);
            return conv;
        }

        for (int i = 0; i < 5; i++)
        {
            int input = i == 0 ? c.InChannels : c.F0Channels;
            int kernel = c.Causal && i == 0 ? 4 : 3;
            F0Convs.Add(Conv(input, c.F0Channels, kernel, 1, 1, c.Causal ? 0 : 1, true, Kaiming(input * kernel)));
        }
        F0Classifier = Conv(c.F0Channels, 1, 1, 1, 1, 0, false, Kaiming(c.F0Channels));
        SourceMerge = Conv(c.Harmonics + 1, 1, 1, 1, 1, 0, false, Kaiming(c.Harmonics + 1));

        int preKernel = c.Causal ? c.ConvPreLookRight + 1 : 7;
        ConvPre = Conv(c.InChannels, c.BaseChannels, preKernel, 1, 1, c.Causal ? 0 : 3, true, Kaiming(c.InChannels * preKernel));
        for (int i = 0; i < c.UpsampleRates.Length; i++)
        {
            int u = c.UpsampleRates[i], k = c.UpsampleKernels[i];
            Ups.Add(c.Causal
                ? Conv(c.BaseChannels >> i, c.BaseChannels >> (i + 1), k, 1, 1, 0, true, null)
                : Conv(c.BaseChannels >> i, c.BaseChannels >> (i + 1), k, u, 1, (k - u) / 2, true, null, transposed: true));
        }
        // Source downsampling: cumulative rates of [1] + reversed rates without its last, reversed again.
        var rates = new List<int> { 1 };
        rates.AddRange(Enumerable.Reverse(c.UpsampleRates).Take(c.UpsampleRates.Length - 1));   // net471: an array's .Reverse() is the in-place void one
        var cumulative = new int[rates.Count];
        for (int i = 0, p = 1; i < rates.Count; i++) cumulative[i] = p *= rates[i];
        Array.Reverse(cumulative);
        for (int i = 0; i < cumulative.Length; i++)
        {
            int u = cumulative[i], channels = c.BaseChannels >> (i + 1);
            SourceDownKernels.Add(u == 1 ? 1 : u * 2);
            SourceDowns.Add(u == 1
                ? Conv(c.FftSize + 2, channels, 1, 1, 1, 0, false, Kaiming(c.FftSize + 2))
                : Conv(c.FftSize + 2, channels, u * 2, u, 1, c.Causal ? 0 : u / 2, false, Kaiming((c.FftSize + 2) * u * 2)));
            SourceBlocks.Add(NewResBlock(channels, c.SourceKernels[i], c.SourceDilations[i]));
        }
        for (int i = 0; i < c.UpsampleRates.Length; i++)
            for (int j = 0; j < c.ResblockKernels.Length; j++)
                ResBlocks.Add(NewResBlock(c.BaseChannels >> (i + 1), c.ResblockKernels[j], c.ResblockDilations[j]));
        ConvPost = Conv(c.BaseChannels >> c.UpsampleRates.Length, c.FftSize + 2, 7, 1, 1, c.Causal ? 0 : 3, true, null);

        ResBlock NewResBlock(int channels, int kernel, int[] dilations)
        {
            var block = new ResBlock(new(), new(), new(), new(), kernel, dilations);
            foreach (int d in dilations)
            {
                block.Snakes1.Add(Add(new SnakeLayer<T>(channels)));
                block.Convs1.Add(Conv(channels, channels, kernel, 1, d, c.Causal ? 0 : (kernel * d - d) / 2, true, null));
                block.Snakes2.Add(Add(new SnakeLayer<T>(channels)));
                block.Convs2.Add(Conv(channels, channels, kernel, 1, 1, c.Causal ? 0 : (kernel - 1) / 2, true, null));
            }
            return block;
        }

        // scipy.signal.get_window("hann", n_fft, fftbins=True), the periodic window, is the STFT basis's window below.
        _istft = new InverseStft<T>(engine, c.FftSize, c.HopSize, c.FftSize);
        int bins = c.FftSize / 2 + 1;
        var basis = new double[2 * bins * c.FftSize];
        for (int k = 0; k < bins; k++)
            for (int n = 0; n < c.FftSize; n++)
            {
                double w = 0.5 - 0.5 * Math.Cos(2.0 * Math.PI * n / c.FftSize), a = 2.0 * Math.PI * k * n / c.FftSize;
                basis[k * c.FftSize + n] = w * Math.Cos(a);
                // The DC and Nyquist bins' imaginary parts are exactly zero.
                basis[(bins + k) * c.FftSize + n] = k == 0 || 2 * k == c.FftSize ? 0.0 : -w * Math.Sin(a);
            }
        _stftBasis = new Tensor<T>(ConversionsHelper.FromDoubles<T>(basis), new[] { 2 * bins, 1, 1, c.FftSize });
    }

    public HiftConfiguration Configuration { get; }
    public List<NormedConv1DLayer<T>> F0Convs { get; } = new();
    public NormedConv1DLayer<T> F0Classifier { get; }
    public NormedConv1DLayer<T> SourceMerge { get; }
    public NormedConv1DLayer<T> ConvPre { get; }
    public List<NormedConv1DLayer<T>> Ups { get; } = new();
    public List<NormedConv1DLayer<T>> SourceDowns { get; } = new();

    /// <summary>Each source-downsampling convolution's width (1, or twice its rate).</summary>
    public List<int> SourceDownKernels { get; } = new();
    public List<ResBlock> SourceBlocks { get; } = new();
    public List<ResBlock> ResBlocks { get; } = new();
    public NormedConv1DLayer<T> ConvPost { get; }

    // ELU(x) = x for x > 0, exp(x) − 1 otherwise: relu(x) − relu(1 − exp(x)).
    private Tensor<T> Elu(Tensor<T> x) =>
        _engine.TensorSubtract(_engine.ReLU(x), _engine.ReLU(_engine.TensorAddScalar(_engine.TensorNegate(_engine.TensorExp(x)), NumOps.One)));

    private Tensor<T> LeakyRelu(Tensor<T> x, double slope) =>
        _engine.TensorSubtract(_engine.ReLU(x), _engine.TensorMultiplyScalar(_engine.ReLU(_engine.TensorNegate(x)), NumOps.FromDouble(slope)));

    private Tensor<T> Pad(Tensor<T> x, int left, int right)
    {
        if (left == 0 && right == 0) return x;
        var parts = new List<Tensor<T>>(3);
        if (left > 0) parts.Add(new Tensor<T>(new[] { x.Shape[0], x.Shape[1], left }));
        parts.Add(x);
        if (right > 0) parts.Add(new Tensor<T>(new[] { x.Shape[0], x.Shape[1], right }));
        return _engine.TensorConcatenate(parts.ToArray(), 2);
    }

    // torch.nn.Upsample(mode="nearest"): every frame is repeated contiguously.  The reshape/broadcast route keeps
    // the operation on the autodiff tape, unlike copying values into a new tensor.
    private Tensor<T> NearestRepeat(Tensor<T> x, int factor)
    {
        int batch = x.Shape[0], channels = x.Shape[1], frames = x.Shape[2];
        var expanded = _engine.Reshape(x, new[] { batch, channels, frames, 1 });
        return _engine.Reshape(_engine.TensorBroadcastTo(expanded, new[] { batch, channels, frames, factor }),
            new[] { batch, channels, frames * factor });
    }

    /// <summary>The F0 per mel frame <c>[frames]</c> of a mel <c>[1, InChannels, frames]</c>.</summary>
    public Tensor<T> PredictF0(Tensor<T> mel)
    {
        var x = mel;
        for (int i = 0; i < F0Convs.Count; i++)
        {
            if (Configuration.Causal) x = i == 0 ? Pad(x, 0, 3) : Pad(x, 2, 0);
            x = Elu(F0Convs[i].Forward(x));
        }
        var f0 = _engine.TensorAbs(F0Classifier.Forward(x));                                                // [1, 1, frames]
        return _engine.Reshape(f0, new[] { f0.Shape[2] });
    }

    /// <summary>
    /// The excitation <c>[1, 1, samples]</c> of F0 per frame (<c>SourceModuleHnNSF</c> with <c>SineGen</c>):
    /// <paramref name="random"/> draws the harmonics' starting phases and the noise.
    /// </summary>
    public Tensor<T> Source(Tensor<T> f0, Random random)
    {
        var c = GetHarmonicSettings();
        int samples = f0.Length * c.UpsampleScale, harmonics = c.Harmonics + 1;
        var draws = DrawHarmonicData(random, harmonics, samples);
        var excitation = ExcitationData(_engine, "HiftExcitation", f0, new[] { 1, harmonics, samples },
            () => SourceHarmonics(f0, draws, c));
        return Merge(excitation);
    }

    private readonly record struct HarmonicSettings(int UpsampleScale, int Harmonics, int SampleRate,
        double NsfAlpha, double NsfSigma, double VoicedThreshold, bool OriginalSineGen);

    private HarmonicSettings GetHarmonicSettings()
    {
        var c = Configuration;
        return new(c.UpsampleScale, c.Harmonics, c.SampleRate, c.NsfAlpha, c.NsfSigma, c.VoicedThreshold, c.OriginalSineGen);
    }

    private static Tensor<double> DrawHarmonicData(Random random, int harmonics, int samples)
        => CompiledStepRandom<T>.DrawData<double>(new[] { harmonics - 1 + harmonics * samples }, tensor =>
        {
            var span = tensor.AsWritableSpan();
            int index = 0;
            for (int h = 1; h < harmonics; h++) span[index++] = -Math.PI + 2 * Math.PI * random.NextDouble();
            for (int h = 0; h < harmonics; h++)
                for (int s = 0; s < samples; s++)
                    span[index++] = Math.Sqrt(-2.0 * Math.Log(1.0 - random.NextDouble())) * Math.Cos(2.0 * Math.PI * random.NextDouble());
        });

    private static Tensor<T> SourceHarmonics(Tensor<T> f0, Tensor<double> draws, HarmonicSettings c)
    {
        int samples = f0.Length * c.UpsampleScale, harmonics = c.Harmonics + 1;
        var values = draws.ToArray();
        var phases = new double[harmonics];
        int index = 0;
        for (int h = 1; h < harmonics; h++) phases[h] = values[index++];
        var noise = new double[harmonics, samples];
        for (int h = 0; h < harmonics; h++)
            for (int s = 0; s < samples; s++) noise[h, s] = values[index++];
        if (c.SampleRate == 22050 || c.OriginalSineGen) return HarmonicsCore(f0, phases, noise, c);
        // SineGen2's initial phases are fractions of a cycle, preserving the original transformation and draw order.
        var fractions = new double[harmonics];
        for (int h = 1; h < harmonics; h++) fractions[h] = phases[h] / (2 * Math.PI) + 0.5;
        return HarmonicsByFramesCore(f0, fractions, noise, c);
    }

    private static Tensor<T> ExcitationData(IEngine engine, string name, Tensor<T> f0, int[] shape, Func<Tensor<T>> compute)
    {
        if (!GraphMode.IsActive) return compute();
        var scope = GraphMode.Current ?? throw new InvalidOperationException("Active graph mode requires a recording scope.");
        scope.BindEngineIfUnset(engine);
        // A forward-data edge declares current F0 ordering without inventing a derivative through the discrete source.
        return scope.RecordCrossType<T, T>(LazyNodeType.Custom, name, f0, shape, (replayEngine, output) =>
        {
            using var value = compute();
            DirectGpuTensorEngine.CopyResultInto(replayEngine, value, output);
        });
    }

    /// <summary>
    /// <c>SineGen2</c>'s harmonics <c>[1, H+1, samples]</c> (the generator's sine source at any rate but 22.05 kHz): each
    /// harmonic's per-sample increment <c>(k·f0 / sr) mod 1</c>, its first sample offset by the harmonic's initial phase
    /// (a fraction of a cycle; the fundamental's is 0), linearly resampled to the frames (<c>scale_factor = 1 / scale</c>),
    /// summed into a phase, scaled by the upsampling and linearly resampled back to the samples; then as
    /// <see cref="Harmonics"/>: the voiced samples' sines plus noise.
    /// </summary>
    public Tensor<T> HarmonicsByFrames(Tensor<T> f0, double[] initialPhases, double[,] noise)
    {
        var c = GetHarmonicSettings();
        return ExcitationData(_engine, "HiftSineGen2", f0, new[] { 1, c.Harmonics + 1, f0.Length * c.UpsampleScale },
            () => HarmonicsByFramesCore(f0, initialPhases, noise, c));
    }

    private static Tensor<T> HarmonicsByFramesCore(Tensor<T> f0, double[] initialPhases, double[,] noise, HarmonicSettings c)
    {
        int frames = f0.Length, scale = c.UpsampleScale, samples = frames * scale, harmonics = c.Harmonics + 1;
        using var frequencies = f0.Cast<double>();
        var f0Values = frequencies.ToArray();
        var sines = new double[harmonics * samples];
        // F.interpolate(mode="linear", align_corners=False) with a scale factor: source = (i + 0.5) / factor − 0.5,
        // clamped at 0, the output length ⌊length · factor⌋.
        static double[] Interpolate(double[] values, double factor)
        {
            int length = values.Length, size = (int)Math.Floor(length * factor);
            double step = 1.0 / factor;
            var result = new double[size];
            for (int i = 0; i < size; i++)
            {
                double source = Math.Max(0.0, (i + 0.5) * step - 0.5);
                int low = Math.Min((int)source, length - 1);
                int high = low < length - 1 ? low + 1 : low;
                double weight = source - low;
                result[i] = (1 - weight) * values[low] + weight * values[high];
            }
            return result;
        }
        for (int h = 0; h < harmonics; h++)
        {
            var increments = new double[samples];
            for (int s = 0; s < samples; s++)
            {
                double value = f0Values[s / scale] * (h + 1) / c.SampleRate;
                increments[s] = value - Math.Floor(value);
            }
            increments[0] += h == 0 ? 0.0 : initialPhases[h];
            var perFrame = Interpolate(increments, 1.0 / scale);
            double cumulative = 0;
            for (int i = 0; i < perFrame.Length; i++)
            {
                cumulative += perFrame[i];
                perFrame[i] = cumulative * 2 * Math.PI * scale;
            }
            var phase = Interpolate(perFrame, scale);
            for (int s = 0; s < samples; s++)
            {
                double f = f0Values[s / scale];
                bool voiced = f > c.VoicedThreshold;
                double noiseAmplitude = voiced ? c.NsfSigma : c.NsfAlpha / 3;
                double sine = s < phase.Length ? Math.Sin(phase[s]) : 0.0;
                sines[h * samples + s] = ((voiced ? c.NsfAlpha * sine : 0.0) + noiseAmplitude * noise[h, s]);
            }
        }
        using var result = new Tensor<double>(sines, new[] { 1, harmonics, samples });
        return result.Cast<T>();
    }

    /// <summary>
    /// <c>SineGen</c>'s harmonics <c>[1, H+1, samples]</c> of F0 per frame (nearest-upsampled to the samples), given each
    /// harmonic's starting phase (the fundamental's is always 0) and standard-normal noise <c>[H+1, samples]</c>: the
    /// voiced samples' sines plus noise of σ <c>NsfSigma</c>, the unvoiced samples' noise of σ <c>NsfAlpha / 3</c>. F0 is
    /// data here, as SineGen runs without gradients.
    /// </summary>
    public Tensor<T> Harmonics(Tensor<T> f0, double[] phases, double[,] noise)
    {
        var c = GetHarmonicSettings();
        return ExcitationData(_engine, "HiftSineGen", f0, new[] { 1, c.Harmonics + 1, f0.Length * c.UpsampleScale },
            () => HarmonicsCore(f0, phases, noise, c));
    }

    private static Tensor<T> HarmonicsCore(Tensor<T> f0, double[] phases, double[,] noise, HarmonicSettings c)
    {
        int frames = f0.Length, scale = c.UpsampleScale, samples = frames * scale, harmonics = c.Harmonics + 1;
        using var frequencies = f0.Cast<double>();
        var f0Values = frequencies.ToArray();
        var sines = new double[harmonics * samples];
        for (int h = 0; h < harmonics; h++)
        {
            double cumulative = 0, phase = h == 0 ? 0.0 : phases[h];
            for (int s = 0; s < samples; s++)
            {
                double f = f0Values[s / scale];
                cumulative += f * (h + 1) / c.SampleRate;
                double theta = 2 * Math.PI * (cumulative - Math.Floor(cumulative));
                bool voiced = f > c.VoicedThreshold;
                double noiseAmplitude = voiced ? c.NsfSigma : c.NsfAlpha / 3;
                sines[h * samples + s] = ((voiced ? c.NsfAlpha * Math.Sin(theta + phase) : 0.0) + noiseAmplitude * noise[h, s]);
            }
        }
        using var result = new Tensor<double>(sines, new[] { 1, harmonics, samples });
        return result.Cast<T>();
    }

    /// <summary>The merged excitation <c>[1, 1, samples]</c> of harmonics <c>[1, H+1, samples]</c>: tanh of the linear merge.</summary>
    public Tensor<T> Merge(Tensor<T> harmonics) => _engine.Tanh(SourceMerge.Forward(harmonics));

    private Tensor<T> RunResBlock(ResBlock block, Tensor<T> x, TensorArena? scratch)
    {
        for (int i = 0; i < block.Convs1.Count; i++)
        {
            // Snake, padding and both convolutions can share the same storage on the next
            // iteration. Keep the residual sum in the caller's arena, alongside its skip input.
            Tensor<T> xt;
            using (scratch?.Activate())
            {
                var first = block.Snakes1[i].Forward(x);
                if (Configuration.Causal) first = Pad(first, (block.Kernel - 1) * block.Dilations[i], 0);
                first = block.Convs1[i].Forward(first);
                var second = block.Snakes2[i].Forward(first);
                if (Configuration.Causal) second = Pad(second, block.Kernel - 1, 0);
                xt = block.Convs2[i].Forward(second);
            }
            x = _engine.TensorAdd(xt, x);
            scratch?.Reset();
        }
        return x;
    }

    /// <summary>
    /// The source's STFT (<c>torch.stft</c>, centred with reflection padding, the periodic Hann window) as
    /// <c>[1, n_fft + 2, frames]</c>: the real parts, then the imaginary parts. A fixed convolution, so the gradient reaches
    /// the source merge, which trains through it in the reference.
    /// </summary>
    internal Tensor<T> SourceStft(Tensor<T> source)
    {
        var c = Configuration;
        int pad = c.FftSize / 2;
        var padded = VocoderOps.ReflectPad(_engine, _engine.Reshape(source, new[] { 1, 1, source.Length }), pad, pad);
        var spectrum = _engine.Conv2D(_engine.Reshape(padded, new[] { 1, 1, 1, padded.Shape[2] }), _stftBasis,
            new[] { 1, c.HopSize }, new[] { 0, 0 }, new[] { 1, 1 });                                       // [1, n_fft + 2, 1, frames]
        return _engine.Reshape(spectrum, new[] { 1, spectrum.Shape[1], spectrum.Shape[3] });
    }

    /// <summary>The waveform <c>[samples]</c> of a mel <c>[1, InChannels, frames]</c> and its excitation
    /// <c>[1, 1, frames · UpsampleScale]</c> (<c>HiFTGenerator.decode</c>).</summary>
    public Tensor<T> Decode(Tensor<T> mel, Tensor<T> source)
    {
        var c = Configuration;
        // The native vocoder bypasses the sequential layer walk's scratch recycling. The
        // final upsampling stage otherwise holds all full-rate branches until prediction ends.
        bool recycle = InferenceArenaSettings.RecycleLayerScratch && TensorArena.Current is not null
            && !ConvPre.InTrainingMode && !GradientRecording.IsRecording<T>() && !GraphMode.IsActive
            && AiDotNet.NeuralNetworks.Graph.LayerForwardObserver<T>.Current is null
            && _engine.Unwrap().GetType() == typeof(CpuEngine);
        using var scratch = recycle ? TensorArena.CreateDetached() : null;
        // In the graph: the reference trains m_source.l_linear through the source's STFT and source_downs.
        var stft = SourceStft(source);
        var x = ConvPre.Forward(c.Causal ? Pad(mel, 0, c.ConvPreLookRight) : mel);
        for (int i = 0; i < Ups.Count; i++)
        {
            x = LeakyRelu(x, c.LeakySlope);
            x = c.Causal
                ? Ups[i].Forward(Pad(NearestRepeat(x, c.UpsampleRates[i]), c.UpsampleKernels[i] - 1, 0))
                : Ups[i].Forward(x);
            if (i == Ups.Count - 1)
            {
                // ReflectionPad1d((1, 0)): the second frame, then the frames.
                int channels = x.Shape[1], frames = x.Shape[2];
                var first = _engine.TensorSlice(x, new[] { 0, 0, 1 }, new[] { 1, channels, 1 });
                x = _engine.TensorConcatenate(new[] { first, x }, 2);
            }
            var sourceInput = c.Causal && SourceDownKernels[i] > 1
                ? Pad(stft, SourceDownKernels[i] / 2 - 1, 0)
                : stft;
            var si = RunResBlock(SourceBlocks[i], SourceDowns[i].Forward(sourceInput), scratch);
            x = _engine.TensorAdd(x, si);
            int kernels = c.ResblockKernels.Length;
            var sum = RunResBlock(ResBlocks[i * kernels], x, scratch);
            for (int j = 1; j < kernels; j++) sum = _engine.TensorAdd(sum, RunResBlock(ResBlocks[i * kernels + j], x, scratch));
            x = _engine.TensorMultiplyScalar(sum, NumOps.FromDouble(1.0 / kernels));
        }
        x = LeakyRelu(x, 0.01);
        if (c.Causal) x = Pad(x, 6, 0);
        x = ConvPost.Forward(x);
        int halfBins = c.FftSize / 2 + 1, outFrames = x.Shape[2];
        var logMagnitude = _engine.TensorSlice(x, new[] { 0, 0, 0 }, new[] { 1, halfBins, outFrames });
        var phaseInput = _engine.TensorSlice(x, new[] { 0, halfBins, 0 }, new[] { 1, halfBins, outFrames });
        // min(exp(m), 100) = 100 − relu(100 − exp(m)).
        var hundred = NumOps.FromDouble(100);
        var magnitude = _engine.TensorAddScalar(_engine.TensorNegate(_engine.ReLU(_engine.TensorAddScalar(_engine.TensorNegate(_engine.TensorExp(logMagnitude)), hundred))), hundred);
        var audio = _istft.Forward(magnitude, _engine.TensorSin(phaseInput));
        var limit = NumOps.FromDouble(c.AudioLimit);
        return _engine.TensorClamp(audio, NumOps.Negate(limit), limit);
    }

    /// <summary>Mel to waveform (<c>HiFTGenerator.inference</c>): F0, the excitation, then <see cref="Decode"/>.</summary>
    public Tensor<T> Forward(Tensor<T> mel, Random random)
    {
        Tensor<T> f0;
        using (new NoGradScope<T>()) f0 = PredictF0(mel);
        return Decode(mel, Source(f0, random));
    }

    /// <summary>Loads a CosyVoice <c>hift.pt</c> state dict (weight-norm parametrizations as <c>original0</c> gain and
    /// <c>original1</c> direction).</summary>
    public void LoadTorchWeights(Func<string, int[], double[]> read) => LoadTorchWeights(TorchTensorSource.From(read));

    internal void LoadTorchWeights(TorchTensorSource source)
    {
        var c = Configuration;
        // weight_norm(dim=0): the gain original0 has one value per weight row (dim 0), the direction original1 the weight.
        void WeightNorm(NormedConv1DLayer<T> conv, string name, int[] shape) =>
            conv.LoadTorchWeights(source, name + ".parametrizations.weight.original1", shape, name + ".parametrizations.weight.original0", name + ".bias");
        void Plain(NormedConv1DLayer<T> conv, string name, int[] shape) =>
            conv.LoadTorchWeights(source, name + ".weight", shape, null, name + ".bias");

        for (int i = 0; i < F0Convs.Count; i++)
        {
            int input = i == 0 ? c.InChannels : c.F0Channels;
            int kernel = c.Causal && i == 0 ? 4 : 3;
            WeightNorm(F0Convs[i], $"f0_predictor.condnet.{2 * i}", new[] { c.F0Channels, input, kernel });
        }
        F0Classifier.LoadTorchWeights(source, "f0_predictor.classifier.weight", new[] { 1, c.F0Channels }, null, "f0_predictor.classifier.bias");
        SourceMerge.LoadTorchWeights(source, "m_source.l_linear.weight", new[] { 1, c.Harmonics + 1 }, null, "m_source.l_linear.bias");
        WeightNorm(ConvPre, "conv_pre", new[] { c.BaseChannels, c.InChannels, c.Causal ? c.ConvPreLookRight + 1 : 7 });
        for (int i = 0; i < Ups.Count; i++)
        {
            int input = c.BaseChannels >> i, output = c.BaseChannels >> (i + 1);
            WeightNorm(Ups[i], $"ups.{i}", c.Causal
                ? new[] { output, input, c.UpsampleKernels[i] }
                : new[] { input, output, c.UpsampleKernels[i] });
        }
        for (int i = 0; i < SourceDowns.Count; i++)
        {
            var down = SourceDowns[i];
            int channels = c.BaseChannels >> (i + 1), kernel = SourceDownKernels[i];
            Plain(down, $"source_downs.{i}", new[] { channels, c.FftSize + 2, kernel });
            LoadResBlock(SourceBlocks[i], $"source_resblocks.{i}", channels, c.SourceKernels[i]);
        }
        for (int i = 0; i < ResBlocks.Count; i++)
        {
            int stage = i / c.ResblockKernels.Length, channels = c.BaseChannels >> (stage + 1);
            LoadResBlock(ResBlocks[i], $"resblocks.{i}", channels, c.ResblockKernels[i % c.ResblockKernels.Length]);
        }
        int last = c.BaseChannels >> c.UpsampleRates.Length;
        WeightNorm(ConvPost, "conv_post", new[] { c.FftSize + 2, last, 7 });

        void LoadResBlock(ResBlock block, string prefix, int channels, int kernel)
        {
            for (int j = 0; j < block.Convs1.Count; j++)
            {
                WeightNorm(block.Convs1[j], $"{prefix}.convs1.{j}", new[] { channels, channels, kernel });
                WeightNorm(block.Convs2[j], $"{prefix}.convs2.{j}", new[] { channels, channels, kernel });
                block.Snakes1[j].LoadAlpha(source.Read($"{prefix}.activations1.{j}.alpha", new[] { channels }));
                block.Snakes2[j].LoadAlpha(source.Read($"{prefix}.activations2.{j}.alpha", new[] { channels }));
            }
        }
    }
}
