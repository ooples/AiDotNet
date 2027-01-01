namespace AiDotNet.Audio.Features;

/// <summary>
/// The torchlibrosa / librosa log-mel spectrogram that PANNs (Kong et al. 2020, <c>qiuqiangkong/audioset_tagging_cnn</c>)
/// and the models built on its features compute: <c>Spectrogram(n_fft, hop, window='hann', center=True,
/// pad_mode='reflect', power=2)</c> then <c>LogmelFilterBank(sr, n_fft, n_mels, fmin, fmax, ref=1.0, amin=1e-10,
/// top_db=None)</c>.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// The STFT is centred and reflect-padded with the periodic Hann window (librosa <c>get_window('hann',
/// fftbins=True)</c>). The filterbank is <c>librosa.filters.mel</c>: the Slaney mel scale with Slaney (2 / bandwidth)
/// normalization (<see cref="MelFilterbanks.Slaney"/>). The log is <c>10 log10(max(x, amin))</c> with no top-dB floor.
/// </para>
/// <para>
/// The library's generic <c>MelSpectrogram</c> uses the HTK mel scale with unit-area filters and a -80 dB floor, which
/// put a PANNs model's features about 15 dB off and its bands at other frequencies.
/// </para>
/// </remarks>
internal sealed class SlaneyLogMelFrontEnd<T>
{
    private static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();
    private readonly int _nFft;
    private readonly int _hopLength;
    private readonly int _numMels;
    private readonly double _amin;
    private readonly Tensor<T> _window;
    private readonly Tensor<T> _filterbank;   // [bins, mels]

    public SlaneyLogMelFrontEnd(int sampleRate, int nFft, int hopLength, int numMels, double fMin, double fMax, double amin = 1e-10)
    {
        if (nFft <= 1) throw new ArgumentOutOfRangeException(nameof(nFft), nFft, "The FFT size must exceed 1.");
        if (hopLength <= 0) throw new ArgumentOutOfRangeException(nameof(hopLength), hopLength, "The hop length must be positive.");
        if (!(amin > 0)) throw new ArgumentOutOfRangeException(nameof(amin), amin, "amin must be positive.");
        _nFft = nFft;
        _hopLength = hopLength;
        _numMels = numMels;
        _amin = amin;
        var weights = MelFilterbanks.Slaney(sampleRate, nFft, numMels, fMin, Math.Min(fMax, sampleRate / 2.0));
        int bins = nFft / 2 + 1;
        var values = new double[numMels * bins];
        Buffer.BlockCopy(weights, 0, values, 0, values.Length * sizeof(double));
        // Kept for the front end's lifetime: built outside any caller's TensorArena.
        using var noArena = AiDotNet.Tensors.Helpers.TensorArena.Suspend();
        _window = ArenaOwnership.Owned(AiDotNetEngine.Current.TensorHannWindow<T>(nFft, periodic: true));
        _filterbank = ArenaOwnership.Owned(
            AiDotNetEngine.Current.TensorTranspose(new Tensor<double>(values, new[] { numMels, bins }).Cast<T>()));
    }

    /// <summary>The log-mel spectrogram of each row: <c>[batch, samples]</c> to <c>[batch, frames, mels]</c>, with
    /// <c>1 + samples / hop</c> frames.</summary>
    public Tensor<T> LogMel(IEngine engine, Tensor<T> waveforms)
    {
        if (waveforms is null) throw new ArgumentNullException(nameof(waveforms));
        if (waveforms.Rank != 2) throw new ArgumentException("Expected [batch, samples].", nameof(waveforms));
        int batch = waveforms.Shape[0];
        engine.STFT(waveforms, _nFft, _hopLength, _window, center: true, out var magnitude, out _);
        int bins = _nFft / 2 + 1;
        int frames = magnitude.Length / (batch * bins);
        if (!AiDotNet.Tensors.Engines.Compilation.GraphMode.IsActive && (typeof(T) == typeof(float) || typeof(T) == typeof(double)))
        {
            var framesFirstFast = new Tensor<T>(new[] { batch * frames, bins });
            if (typeof(T) == typeof(float))
            {
                var mSpan = ((Tensor<float>)(object)magnitude).Data.Span;
                var dSpan = ((Tensor<float>)(object)framesFirstFast).Data.Span;
                int batchStride = bins * frames;
                for (int b = 0; b < batch; b++)
                {
                    int bSrcBase = b * batchStride;
                    int bDstBase = b * frames * bins;
                    for (int k = 0; k < bins; k++)
                    {
                        int kSrcBase = bSrcBase + k * frames;
                        for (int f = 0; f < frames; f++)
                        {
                            float v = mSpan[kSrcBase + f];
                            dSpan[bDstBase + f * bins + k] = v * v;
                        }
                    }
                }
            }
            else
            {
                var mSpan = ((Tensor<double>)(object)magnitude).Data.Span;
                var dSpan = ((Tensor<double>)(object)framesFirstFast).Data.Span;
                int batchStride = bins * frames;
                for (int b = 0; b < batch; b++)
                {
                    int bSrcBase = b * batchStride;
                    int bDstBase = b * frames * bins;
                    for (int k = 0; k < bins; k++)
                    {
                        int kSrcBase = bSrcBase + k * frames;
                        for (int f = 0; f < frames; f++)
                        {
                            double v = mSpan[kSrcBase + f];
                            dSpan[bDstBase + f * bins + k] = v * v;
                        }
                    }
                }
            }

            var melFast = engine.TensorMatMul(framesFirstFast, _filterbank);
            double scale = 10.0 / Math.Log(10.0);
            if (typeof(T) == typeof(float))
            {
                float aminF = (float)_amin;
                var eSpan = ((Tensor<float>)(object)melFast).Data.Span;
                for (int i = 0; i < eSpan.Length; i++)
                {
                    float v = eSpan[i];
                    eSpan[i] = (float)(Math.Log(v < aminF ? aminF : v) * scale);
                }
            }
            else
            {
                var eSpan = ((Tensor<double>)(object)melFast).Data.Span;
                for (int i = 0; i < eSpan.Length; i++)
                {
                    double v = eSpan[i];
                    eSpan[i] = Math.Log(v < _amin ? _amin : v) * scale;
                }
            }
            return engine.Reshape(melFast, new[] { batch, frames, _numMels });
        }

        var power = engine.TensorMultiply(magnitude, magnitude);
        var framesFirst = engine.Reshape(engine.TensorPermute(engine.Reshape(power, new[] { batch, bins, frames }), new[] { 0, 2, 1 }),
            new[] { batch * frames, bins });
        var mel = engine.TensorMatMul(framesFirst, _filterbank);
        // power_to_db(ref=1.0, amin, top_db=None) = 10 log10(max(x, amin)).
        var floored = engine.TensorClampMin(mel, NumOps.FromDouble(_amin));
        var db = engine.TensorMultiplyScalar(engine.TensorLog(floored), NumOps.FromDouble(10.0 / Math.Log(10.0)));
        return engine.Reshape(db, new[] { batch, frames, _numMels });
    }
}
