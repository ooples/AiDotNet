using System.Collections.Generic;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.Tensors.Engines.Autodiff;

namespace AiDotNet.TextToSpeech.Vocoders;

/// <summary>
/// A pseudo-quadrature mirror filter bank (Nguyen 1994, "Near-perfect-reconstruction pseudo-QMF banks"): cosine-modulated
/// analysis filters that split a waveform into critically sampled sub-bands and synthesis filters that merge them back.
/// </summary>
/// <remarks>
/// <para>The prototype is a Kaiser-windowed sinc (Lin and Vaidyanathan 1998) with <c>taps + 1</c> coefficients; band k
/// is <c>2 h[n] cos((2k + 1) π/(2K) (n − taps/2) ± (−1)ᵏ π/4)</c> (+ for analysis, − for synthesis). Analysis
/// zero-pads by taps/2, filters and keeps every K-th sample; synthesis inserts K − 1 zeros between samples, scales by K,
/// zero-pads and filters (reference: kan-bayashi/ParallelWaveGAN <c>layers/pqmf.py</c>, whose 62 taps, cutoff 0.142 and
/// β = 9 are tuned for four bands, the 63-coefficient filters of Multi-band MelGAN, Yang et al. 2021 §3.2).</para>
/// </remarks>
internal sealed class PseudoQmf<T>
{
    private static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();
    private readonly IEngine _constructionEngine;
    private IEngine _engine => AiDotNet.Engines.ModelEngineLease.Current?.Engine ?? _constructionEngine;
    private readonly int _bands;
    private readonly int _taps;
    private readonly Tensor<T> _analysis;     // [K, 1, 1, taps + 1]
    private readonly Tensor<T> _synthesis;    // [1, K, 1, taps + 1]

    public PseudoQmf(IEngine engine, int bands = 4, int taps = 62, double cutoffRatio = 0.142, double beta = 9.0)
    {
        if (taps % 2 != 0) throw new ArgumentException("The number of taps must be even.", nameof(taps));
        if (cutoffRatio <= 0 || cutoffRatio >= 1) throw new ArgumentOutOfRangeException(nameof(cutoffRatio));
        _constructionEngine = engine;
        _bands = bands;
        _taps = taps;
        int n = taps + 1;
        var prototype = new double[n];
        double omega = Math.PI * cutoffRatio, i0Beta = BesselI0(beta);
        for (int i = 0; i < n; i++)
        {
            double t = i - 0.5 * taps;
            double sinc = i == taps / 2 ? cutoffRatio : Math.Sin(omega * t) / (Math.PI * t);
            double ratio = 2.0 * i / taps - 1.0;
            double kaiser = BesselI0(beta * Math.Sqrt(Math.Max(0.0, 1 - ratio * ratio))) / i0Beta;
            prototype[i] = sinc * kaiser;
        }
        var analysis = new double[bands * n];
        var synthesis = new double[bands * n];
        for (int k = 0; k < bands; k++)
        {
            double phase = (k % 2 == 0 ? 1 : -1) * Math.PI / 4;
            for (int i = 0; i < n; i++)
            {
                double arg = (2.0 * k + 1) * (Math.PI / (2.0 * bands)) * (i - taps / 2.0);
                analysis[k * n + i] = 2 * prototype[i] * Math.Cos(arg + phase);
                synthesis[k * n + i] = 2 * prototype[i] * Math.Cos(arg - phase);
            }
        }
        _analysis = new Tensor<T>(ConversionsHelper.FromDoubles<T>(analysis), new[] { bands, 1, 1, n });
        _synthesis = new Tensor<T>(ConversionsHelper.FromDoubles<T>(synthesis), new[] { 1, bands, 1, n });
    }

    /// <summary>The number of bands.</summary>
    public int Bands => _bands;

    // Modified Bessel function of the first kind, order 0 (the Kaiser window's normalizer).
    private static double BesselI0(double x)
    {
        double sum = 1, term = 1, half = x / 2;
        for (int k = 1; k < 200; k++)
        {
            term *= half / k * (half / k);
            sum += term;
            if (term < 1e-17 * sum) break;
        }
        return sum;
    }

    /// <summary>Sub-bands <c>[1, K, T / K]</c> of a waveform <c>[1, 1, T]</c>.</summary>
    public Tensor<T> Analysis(Tensor<T> x)
    {
        int t = x.Shape[2];
        var padded = _engine.Reshape(VocoderOps.ZeroPad(_engine, x, _taps / 2, _taps / 2), new[] { 1, 1, 1, t + _taps });
        var filtered = _engine.Conv2D(padded, _analysis, new[] { 1, 1 }, new[] { 0, 0 }, new[] { 1, 1 });        // [1, K, 1, t]
        int kept = (t - _bands) / _bands + 1;                                                   // conv1d(·, eye, stride K)
        var keptRows = new int[kept];
        for (int i = 0; i < kept; i++) keptRows[i] = i * _bands;
        var index = new Tensor<int>(keptRows, new[] { kept });
        var rows = _engine.TensorIndexSelect(_engine.TensorTranspose(_engine.Reshape(filtered, new[] { _bands, t })), index, 0);   // [kept, K]
        return _engine.Reshape(_engine.TensorTranspose(rows), new[] { 1, _bands, kept });
    }

    /// <summary>A waveform <c>[1, 1, T · K]</c> from sub-bands <c>[1, K, T]</c>.</summary>
    public Tensor<T> Synthesis(Tensor<T> bands)
    {
        int t = bands.Shape[2], length = t * _bands;
        // Zero insertion scaled by K: sample j of band k lands at j·K.
        var rows = _engine.TensorTranspose(_engine.Reshape(bands, new[] { _bands, t }));                         // [t, K]
        var zeros = new Tensor<T>(new[] { t, _bands * (_bands - 1) });
        var interleaved = _engine.TensorConcatenate(new[] { _engine.TensorMultiplyScalar(rows, NumOps.FromDouble(_bands)), zeros }, 1); // [t, K·K]
        // Row j holds band k's value at column k followed by zeros; reshape to [t, K, K] then read [K, t·K] per band.
        var spread = _engine.Reshape(interleaved, new[] { t, _bands, _bands });
        var perBand = _engine.Reshape(_engine.TensorTranspose(_engine.Reshape(spread, new[] { t * _bands, _bands })), new[] { 1, _bands, length });
        var padded = _engine.Reshape(VocoderOps.ZeroPad(_engine, perBand, _taps / 2, _taps / 2), new[] { 1, _bands, 1, length + _taps });
        var output = _engine.Conv2D(padded, _synthesis, new[] { 1, 1 }, new[] { 0, 0 }, new[] { 1, 1 });          // [1, 1, 1, length]
        return _engine.Reshape(output, new[] { 1, 1, length });
    }
}

/// <summary>
/// The multi-resolution STFT loss (Yamamoto et al. 2020, Parallel WaveGAN §2.3, Eq. 3–5): for each resolution the
/// spectral convergence <c>‖ |S| − |Ŝ| ‖_F / ‖ |S| ‖_F</c> plus the log-magnitude distance <c>mean |log|S| − log|Ŝ||</c>,
/// averaged over the resolutions.
/// </summary>
/// <remarks>Magnitudes follow the reference (<c>losses/stft_loss.py</c>): <c>torch.stft</c> centred with reflect
/// padding, a periodic Hann window of the window length centred in the FFT frame, <c>√max(re² + im², 1e-7)</c>. The
/// spectral convergence and log-magnitude terms are returned separately (their sums over resolutions divided by the
/// number of resolutions).</remarks>
internal sealed class MultiResolutionStftLoss<T>
{
    private static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();
    private readonly IEngine _constructionEngine;
    private IEngine _engine => AiDotNet.Engines.ModelEngineLease.Current?.Engine ?? _constructionEngine;
    private readonly List<(int Fft, int Hop, Tensor<T> Cos, Tensor<T> Sin)> _resolutions = new();

    public MultiResolutionStftLoss(IEngine engine, int[] fftSizes, int[] hopSizes, int[] windowSizes)
    {
        if (fftSizes.Length != hopSizes.Length || fftSizes.Length != windowSizes.Length || fftSizes.Length == 0)
            throw new ArgumentException("Every resolution needs an FFT size, a hop and a window.");
        _constructionEngine = engine;
        for (int r = 0; r < fftSizes.Length; r++)
        {
            if (fftSizes[r] < 1) throw new ArgumentOutOfRangeException(nameof(fftSizes));
            if (hopSizes[r] < 1) throw new ArgumentOutOfRangeException(nameof(hopSizes));
            if (windowSizes[r] < 1 || windowSizes[r] > fftSizes[r]) throw new ArgumentOutOfRangeException(nameof(windowSizes));
            int fft = fftSizes[r], win = windowSizes[r], bins = fft / 2 + 1, offset = (fft - win) / 2;
            var cos = new double[fft * bins];
            var sin = new double[fft * bins];
            for (int n = 0; n < win; n++)
            {
                double w = PeriodicHann.Coefficient(n, win);
                for (int k = 0; k < bins; k++)
                {
                    double a = 2 * Math.PI * (offset + n) * k / fft;
                    cos[(offset + n) * bins + k] = w * Math.Cos(a);
                    sin[(offset + n) * bins + k] = -w * Math.Sin(a);
                }
            }
            _resolutions.Add((fft, hopSizes[r], new Tensor<T>(ConversionsHelper.FromDoubles<T>(cos), new[] { fft, bins }),
                new Tensor<T>(ConversionsHelper.FromDoubles<T>(sin), new[] { fft, bins })));
        }
    }

    /// <summary>The magnitude <c>[frames, bins]</c> of a waveform <c>[samples]</c> at one resolution.</summary>
    private Tensor<T> Magnitude(Tensor<T> audio, int fft, int hop, Tensor<T> cos, Tensor<T> sin)
    {
        int length = audio.Length, pad = fft / 2, frames = 1 + length / hop;
        var rows = new int[frames * fft];
        for (int f = 0; f < frames; f++)
            for (int n = 0; n < fft; n++)
                rows[f * fft + n] = DifferentiableMel<T>.Reflect(f * hop + n - pad, length);
        var index = new Tensor<int>(rows, new[] { rows.Length });
        var framed = _engine.Reshape(_engine.TensorIndexSelect(_engine.Reshape(audio, new[] { length, 1 }), index, 0), new[] { frames, fft });
        var re = _engine.TensorMatMul(framed, cos);
        var im = _engine.TensorMatMul(framed, sin);
        // sqrt(max(p, 1e-7)) = sqrt(1e-7 + relu(p − 1e-7))
        var power = _engine.TensorAdd(_engine.TensorMultiply(re, re), _engine.TensorMultiply(im, im));
        return _engine.TensorPow(_engine.TensorAddScalar(_engine.ReLU(_engine.TensorAddScalar(power, NumOps.FromDouble(-1e-7))),
            NumOps.FromDouble(1e-7)), NumOps.FromDouble(0.5));
    }

    // Target energy is a replay-time constant for differentiation, computed in double even when T is narrow.
    // Keep each waveform's reduction separate and add those energies in batch order before the one final cast.
    internal static Tensor<T> InverseTargetNorm(IEngine engine, IReadOnlyList<Tensor<T>> targets)
    {
        var inputs = targets.ToArray();
        void Compute(IEngine replayEngine, Tensor<T> output)
        {
            using var noGrad = new NoGradScope<T>();
            using var noDoubleGrad = new NoGradScope<double>();
            Tensor<double>? energy = null;
            foreach (var target in inputs)
            {
                var wide = TensorCopyHelper.CastLogical<T, double>(target);
                var term = replayEngine.ReduceSum(replayEngine.TensorMultiply(wide, wide),
                    Enumerable.Range(0, wide.Rank).ToArray(), keepDims: false);
                energy = energy is null ? term : replayEngine.TensorAdd(energy, term);
            }
            var denominator = replayEngine.TensorMax(replayEngine.TensorSqrt(energy!), 1e-12);
            var inverse = replayEngine.TensorDivide(Tensor<double>.CreateDefault(denominator._shape, 1.0), denominator);
            AiDotNet.Tensors.Engines.DirectGpuTensorEngine.CopyResultInto(replayEngine,
                TensorCopyHelper.CastLogical<double, T>(inverse), output);
        }
        var scope = AiDotNet.Tensors.Engines.Compilation.GraphMode.Current;
        if (scope is null)
        {
            var value = new Tensor<T>(new[] { 1 });
            Compute(engine, value);
            return value;
        }
        return scope.RecordVariadic(AiDotNet.Tensors.Engines.Compilation.LazyNodeType.Custom,
            "StftInverseTargetNorm", inputs, new[] { 1 }, Compute, static (_, _, _, _, _, _) => { }, Array.Empty<object>());
    }

    /// <summary>The spectral convergence and log-magnitude losses of <paramref name="generated"/> against
    /// <paramref name="real"/> (each a set of equal-length waveforms <c>[samples]</c>, averaged over them), averaged over
    /// the resolutions.</summary>
    public (Tensor<T> SpectralConvergence, Tensor<T> LogMagnitude) Forward(IReadOnlyList<Tensor<T>> generated, IReadOnlyList<Tensor<T>> real)
    {
        Tensor<T>? sc = null, mag = null;
        double scale = 1.0 / ((double)_resolutions.Count * generated.Count);
        foreach (var (fft, hop, cos, sin) in _resolutions)
        {
            for (int i = 0; i < generated.Count; i++)
            {
                var g = Magnitude(generated[i], fft, hop, cos, sin);
                var r = _engine.StopGradient(Magnitude(real[i], fft, hop, cos, sin));
                var difference = _engine.TensorSubtract(r, g);
                var numerator = _engine.TensorPow(_engine.ReduceSum(_engine.TensorMultiply(difference, difference), new[] { 0, 1 }, keepDims: false), NumOps.FromDouble(0.5));
                var inverseNorm = InverseTargetNorm(_engine, new[] { r });
                var scTerm = _engine.TensorMultiply(numerator, _engine.Reshape(inverseNorm, numerator._shape));
                var magTerm = _engine.ReduceMean(_engine.TensorAbs(_engine.TensorSubtract(_engine.TensorLog(r), _engine.TensorLog(g))), new[] { 0, 1 }, keepDims: false);
                sc = sc is null ? scTerm : _engine.TensorAdd(sc, scTerm);
                mag = mag is null ? magTerm : _engine.TensorAdd(mag, magTerm);
            }
        }
        return (_engine.TensorMultiplyScalar(sc!, NumOps.FromDouble(scale)), _engine.TensorMultiplyScalar(mag!, NumOps.FromDouble(scale)));
    }

    /// <summary>Computes the Frobenius spectral ratio jointly over the batch, as UniAudio's sub-band loss does.</summary>
    internal (Tensor<T> SpectralConvergence, Tensor<T> LogMagnitude) ForwardJointBatch(
        IReadOnlyList<Tensor<T>> generated, IReadOnlyList<Tensor<T>> real)
    {
        if (generated.Count == 0 || generated.Count != real.Count)
            throw new ArgumentException("Matching nonempty waveform batches are required.");
        Tensor<T>? spectral = null, logarithmic = null;
        foreach (var (fft, hop, cos, sin) in _resolutions)
        {
            Tensor<T>? squaredError = null, logError = null;
            int elements = 0;
            var targets = new Tensor<T>[real.Count];
            for (int i = 0; i < generated.Count; i++)
            {
                var prediction = Magnitude(generated[i], fft, hop, cos, sin);
                var target = _engine.StopGradient(Magnitude(real[i], fft, hop, cos, sin));
                targets[i] = target;
                var difference = _engine.TensorSubtract(prediction, target);
                var term = _engine.ReduceSum(_engine.TensorMultiply(difference, difference), new[] { 0, 1 }, false);
                squaredError = squaredError is null ? term : _engine.TensorAdd(squaredError, term);
                term = _engine.ReduceSum(_engine.TensorAbs(_engine.TensorSubtract(_engine.TensorLog(prediction),
                    _engine.TensorLog(target))), new[] { 0, 1 }, false);
                logError = logError is null ? term : _engine.TensorAdd(logError, term);
                elements += target.Length;
            }
            var numerator = _engine.TensorPow(squaredError!, NumOps.FromDouble(.5));
            var inverseNorm = InverseTargetNorm(_engine, targets);
            var sc = _engine.TensorMultiply(numerator, _engine.Reshape(inverseNorm, numerator._shape));
            var log = _engine.TensorMultiplyScalar(logError!, NumOps.FromDouble(1.0 / elements));
            spectral = spectral is null ? sc : _engine.TensorAdd(spectral, sc);
            logarithmic = logarithmic is null ? log : _engine.TensorAdd(logarithmic, log);
        }
        return (_engine.TensorMultiplyScalar(spectral!, NumOps.FromDouble(1.0 / _resolutions.Count)),
            _engine.TensorMultiplyScalar(logarithmic!, NumOps.FromDouble(1.0 / _resolutions.Count)));
    }
}

/// <summary>
/// A librosa-style log-mel spectrogram (<c>librosa.stft</c> centred with reflect padding, a periodic Hann window of the
/// window length centred in the FFT frame, magnitude, Slaney mel filters, <c>log10(max(x, floor))</c>) — the input
/// features of the kan-bayashi/ParallelWaveGAN recipes (<c>logmelfilterbank</c>) that Parallel WaveGAN and Multi-band
/// MelGAN are trained on — optionally standardized per band.
/// </summary>
internal sealed class CenteredLogMel<T>
{
    private static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();
    private readonly IEngine _constructionEngine;
    private IEngine _engine => AiDotNet.Engines.ModelEngineLease.Current?.Engine ?? _constructionEngine;
    private readonly int _fft;
    private readonly int _hop;
    private readonly int _mels;
    private readonly double _floor;
    private readonly bool _naturalLog;
    private readonly double _spectrumPower;
    private readonly bool _logarithm;
    private readonly bool _constantPadding;
    private readonly bool _exactMagnitude;
    private readonly double _powerEpsilon;
    private readonly Tensor<T> _cos;
    private readonly Tensor<T> _sin;
    private readonly Tensor<T> _mel;

    internal Tensor<T> MelFilterbank => _mel;

    /// <param name="htkScale">HTK mel filters without normalization (torchaudio's <c>MelSpectrogram</c> default) instead
    /// of librosa's Slaney ones.</param>
    /// <param name="naturalLog">Natural log (Vocos's <c>safe_log</c>) instead of log10.</param>
    /// <param name="normalizedWindow">Divide the STFT by √Σw² (torchaudio <c>Spectrogram(normalized=True)</c>,
    /// DiffWave's features).</param>
    /// <param name="powerEpsilon">Added to the power before its root (APNet's references: 1e-9).</param>
    public CenteredLogMel(IEngine engine, int sampleRate, int fftSize, int hopSize, int windowSize, int melChannels, double fMin, double fMax, double floor,
        bool htkScale = false, bool naturalLog = false, bool normalizedWindow = false,
        double spectrumPower = 1.0, bool htkAreaNormalization = false, bool logarithm = true, bool constantPadding = false,
        bool exactMagnitude = false, double powerEpsilon = 1e-20)
    {
        _logarithm = logarithm;
        _powerEpsilon = powerEpsilon;
        _constantPadding = constantPadding;
        _exactMagnitude = exactMagnitude;
        if (fftSize < 1) throw new ArgumentOutOfRangeException(nameof(fftSize));
        if (hopSize < 1) throw new ArgumentOutOfRangeException(nameof(hopSize));
        // The window is centred inside one FFT frame; a longer window has no frame to sit in.
        if (windowSize < 1 || windowSize > fftSize) throw new ArgumentOutOfRangeException(nameof(windowSize));
        if (spectrumPower <= 0) throw new ArgumentOutOfRangeException(nameof(spectrumPower));
        // The window is centred inside the FFT frame, so it must fit in it; a flat-array write past the frame would
        // otherwise surface as an IndexOutOfRangeException instead of naming the bad option.
        if (fftSize < 1) throw new ArgumentOutOfRangeException(nameof(fftSize));
        if (hopSize < 1) throw new ArgumentOutOfRangeException(nameof(hopSize));
        if (windowSize < 1 || windowSize > fftSize) throw new ArgumentOutOfRangeException(nameof(windowSize));
        _spectrumPower = spectrumPower;
        _naturalLog = naturalLog;
        _constructionEngine = engine;
        _fft = fftSize;
        _hop = hopSize;
        _mels = melChannels;
        _floor = floor;
        int bins = fftSize / 2 + 1, offset = (fftSize - windowSize) / 2;
        var cos = new double[fftSize * bins];
        var sin = new double[fftSize * bins];
        double energy = 0;
        for (int n = 0; n < windowSize; n++) energy += Math.Pow(PeriodicHann.Coefficient(n, windowSize), 2);
        double scale = normalizedWindow ? 1 / Math.Sqrt(energy) : 1.0;
        for (int n = 0; n < windowSize; n++)
        {
            double w = scale * PeriodicHann.Coefficient(n, windowSize);
            for (int k = 0; k < bins; k++)
            {
                double a = 2 * Math.PI * (offset + n) * k / fftSize;
                cos[(offset + n) * bins + k] = w * Math.Cos(a);
                sin[(offset + n) * bins + k] = -w * Math.Sin(a);
            }
        }
        _cos = new Tensor<T>(ConversionsHelper.FromDoubles<T>(cos), new[] { fftSize, bins });
        _sin = new Tensor<T>(ConversionsHelper.FromDoubles<T>(sin), new[] { fftSize, bins });
        if (htkScale)
        {
            _mel = AiDotNet.TextToSpeech.EndToEnd.HaspSpeakerEncoder<T>.HtkMelFilterbank(bins, melChannels, sampleRate, fMin, fMax);
            if (htkAreaNormalization)
            {
                double lowMel = 2595 * Math.Log10(1 + fMin / 700), highMel = 2595 * Math.Log10(1 + fMax / 700);
                double Hz(int i) => 700 * (Math.Pow(10, (lowMel + i * (highMel - lowMel) / (melChannels + 1)) / 2595) - 1);
                var areas = new double[melChannels];
                for (int m = 0; m < melChannels; m++) areas[m] = 2 / (Hz(m + 2) - Hz(m));
                // Each filter (column m of the [bins, mels] bank) is scaled by its area factor, element by element in T.
                var areaRow = ConversionsHelper.FromDoubles<T>(areas);
                var factors = new T[bins * melChannels];
                for (int k = 0; k < bins; k++) areaRow.CopyTo(factors, k * melChannels);
                var melValues = _mel.AsWritableSpan();
                NumOps.Multiply(melValues, factors, melValues);
            }
            return;
        }
        var basis = new TacotronSpectrogram(sampleRate, fftSize, hopSize, windowSize, melChannels, fMin, fMax).MelBasis;
        var bank = new double[bins * melChannels];
        for (int m = 0; m < melChannels; m++)
            for (int k = 0; k < bins; k++) bank[k * melChannels + m] = basis[m, k];
        _mel = new Tensor<T>(ConversionsHelper.FromDoubles<T>(bank), new[] { bins, melChannels });
    }

    /// <summary>The log-mel <c>[1, mel, 1 + samples / hop]</c> of <paramref name="audio"/> <c>[samples]</c>, standardized
    /// by <paramref name="mean"/> and <paramref name="scale"/> (per band) when given.</summary>
    public Tensor<T> Forward(Tensor<T> audio, double[]? mean = null, double[]? scale = null)
    {
        int length = audio.Length, pad = _fft / 2, frames = 1 + length / _hop;
        var rows = new int[frames * _fft];
        for (int f = 0; f < frames; f++)
            for (int n = 0; n < _fft; n++)
                rows[f * _fft + n] = _constantPadding ? f * _hop + n : DifferentiableMel<T>.Reflect(f * _hop + n - pad, length);
        var index = new Tensor<int>(rows, new[] { rows.Length });
        if (_constantPadding) audio = _engine.TensorConcatenate(new[]
            { new Tensor<T>(new[] { pad }), _engine.Reshape(audio, new[] { length }), new Tensor<T>(new[] { pad }) }, 0);
        var framed = _engine.Reshape(_engine.TensorIndexSelect(_engine.Reshape(audio, new[] { audio.Length, 1 }), index, 0), new[] { frames, _fft });
        var re = _engine.TensorMatMul(framed, _cos);
        var im = _engine.TensorMatMul(framed, _sin);
        var squared = _engine.TensorAdd(_engine.TensorMultiply(re, re), _engine.TensorMultiply(im, im));
        // Vocos/torchaudio use abs(STFT), without an additive bias. A far-below-log-floor clamp keeps
        // sqrt's derivative finite at zero without perturbing the nonzero spectrum.
        var stable = _exactMagnitude
            ? _engine.TensorAddScalar(_engine.ReLU(_engine.TensorAddScalar(squared, NumOps.FromDouble(-1e-30))), NumOps.FromDouble(1e-30))
            : _engine.TensorAddScalar(squared, NumOps.FromDouble(_powerEpsilon));
        var magnitude = _engine.TensorPow(stable, NumOps.FromDouble(0.5 * _spectrumPower));
        var mel = _engine.TensorMatMul(magnitude, _mel);
        if (!_logarithm)
            return _engine.Reshape(_engine.TensorTranspose(mel), new[] { 1, _mels, frames });
        var floored = _engine.TensorAddScalar(_engine.ReLU(_engine.TensorAddScalar(mel, NumOps.FromDouble(-_floor))), NumOps.FromDouble(_floor));
        var logMel = _naturalLog ? _engine.TensorLog(floored)
            : _engine.TensorMultiplyScalar(_engine.TensorLog(floored), NumOps.FromDouble(1.0 / Math.Log(10.0)));       // [frames, mel]
        if (mean is not null && scale is not null)
        {
            var shiftValues = new double[_mels];
            var inverseValues = new double[_mels];
            for (int m = 0; m < _mels; m++)
            {
                shiftValues[m] = -mean[m];
                inverseValues[m] = 1.0 / scale[m];
            }
            var shift = new Tensor<T>(ConversionsHelper.FromDoubles<T>(shiftValues), new[] { 1, _mels });
            var inverse = new Tensor<T>(ConversionsHelper.FromDoubles<T>(inverseValues), new[] { 1, _mels });
            logMel = _engine.TensorMultiply(_engine.TensorAdd(logMel, _engine.TensorTile(shift, new[] { frames, 1 })),
                _engine.TensorTile(inverse, new[] { frames, 1 }));
        }
        return _engine.Reshape(_engine.TensorTranspose(logMel), new[] { 1, _mels, frames });
    }
}

/// <summary>
/// A differentiable inverse STFT with <c>torch.istft</c>'s semantics (one-sided spectrum, periodic Hann window of the
/// window length centred in the FFT frame, overlap-add normalized by the summed squared window, <c>center=True</c>
/// trimming of n_fft/2 samples at each end), or with Vocos's <c>padding="same"</c> trimming of (window − hop)/2 at each
/// end, which gives frames · hop samples.
/// </summary>
internal sealed class InverseStft<T>
{
    private static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();
    private readonly IEngine _constructionEngine;
    private IEngine _engine => AiDotNet.Engines.ModelEngineLease.Current?.Engine ?? _constructionEngine;
    private readonly int _fft;
    private readonly int _hop;
    private readonly int _windowSize;
    private double[] _window;
    private Tensor<T> _windowTensor;
    private Tensor<T>? _cos;
    private Tensor<T>? _sin;
    private readonly int? _samePad;

    public InverseStft(IEngine engine, int fftSize, int hopSize, int windowSize, bool samePadding = false)
    {
        if (fftSize < 1) throw new ArgumentOutOfRangeException(nameof(fftSize));
        if (hopSize < 1) throw new ArgumentOutOfRangeException(nameof(hopSize));
        if (windowSize < 1 || windowSize > fftSize) throw new ArgumentOutOfRangeException(nameof(windowSize));
        _samePad = samePadding ? (windowSize - hopSize) / 2 : null;
        _constructionEngine = engine;
        _fft = fftSize;
        _hop = hopSize;
        _windowSize = windowSize;
        var hann = new double[windowSize];
        for (int n = 0; n < windowSize; n++) hann[n] = PeriodicHann.Coefficient(n, windowSize);
        _window = FrameWindow(hann);
        _windowTensor = WindowTensor();
    }

    /// <summary>Loads the checkpoint's window, including its original floating-point rounding.</summary>
    internal void LoadWindow(double[] window)
    {
        if (window.Length != _windowSize) throw new ArgumentException($"Expected {_windowSize} window values, got {window.Length}.", nameof(window));
        _window = FrameWindow(window);
        _windowTensor = WindowTensor();
        _cos = _sin = null;
    }

    private double[] FrameWindow(double[] window)
    {
        var framed = new double[_fft];
        Array.Copy(window, 0, framed, (_fft - _windowSize) / 2, window.Length);
        return framed;
    }

    private Tensor<T> WindowTensor() => new(new[] { 1, _fft }, Vector<T>.Wrap(ConversionsHelper.FromDoubles<T>(_window)));

    // Preserve support for numeric types outside the FFT module's float/double implementations.
    private (Tensor<T> Cos, Tensor<T> Sin) Tables()
    {
        int bins = _fft / 2 + 1;
        var cos = new double[bins * _fft];
        var sin = new double[bins * _fft];
        for (int k = 0; k < bins; k++)
        {
            bool realOnly = k == 0 || (_fft % 2 == 0 && k == _fft / 2);
            double weight = realOnly ? 1.0 / _fft : 2.0 / _fft;
            for (int n = 0; n < _fft; n++)
            {
                double a = 2 * Math.PI * k * n / _fft;
                cos[k * _fft + n] = weight * Math.Cos(a) * _window[n];
                sin[k * _fft + n] = realOnly ? 0.0 : -weight * Math.Sin(a) * _window[n];
            }
        }
        return (new Tensor<T>(ConversionsHelper.FromDoubles<T>(cos), new[] { bins, _fft }),
            new Tensor<T>(ConversionsHelper.FromDoubles<T>(sin), new[] { bins, _fft }));
    }

    /// <summary>The normalized, overlap-added waveform of magnitude and phase [1, bins, frames].</summary>
    public Tensor<T> Forward(Tensor<T> magnitude, Tensor<T> phase)
    {
        int bins = magnitude.Shape[1], frames = magnitude.Shape[2];
        var re = _engine.TensorTranspose(_engine.Reshape(_engine.TensorMultiply(magnitude,
            _engine.TensorSin(_engine.TensorAddScalar(phase, NumOps.FromDouble(Math.PI / 2)))), new[] { bins, frames }));
        var im = _engine.TensorTranspose(_engine.Reshape(_engine.TensorMultiply(magnitude, _engine.TensorSin(phase)), new[] { bins, frames }));
        Tensor<T> framesTime;
        if (typeof(T) == typeof(float) || typeof(T) == typeof(double))
        {
            // The engine's IRFFT supplies Hermitian expansion, normalization and the backward, and it is a traced op:
            // the static Fft.IRFft reads its input on the host, which a compiled training step cannot replay.
            var packed = _engine.Reshape(_engine.TensorStack(new[] { re, im }, 2), new[] { frames, 2 * bins });
            var time = _engine.IRFFT(packed, _fft);
            framesTime = _engine.TensorMultiply(time, _engine.TensorBroadcastTo(_windowTensor, time.Shape.ToArray()));
        }
        else
        {
            if (_cos is null || _sin is null) (_cos, _sin) = Tables();
            framesTime = _engine.TensorAdd(_engine.TensorMatMul(re, _cos), _engine.TensorMatMul(im, _sin));
        }
        int length = checked((frames - 1) * _hop + _fft);
        var positions = new int[checked(frames * _fft)];
        for (int f = 0; f < frames; f++)
            for (int n = 0; n < _fft; n++) positions[f * _fft + n] = f * _hop + n;
        var indices = new Tensor<int>(positions, new[] { positions.Length });
        // Scatter the frame samples directly instead of convolving an N-by-N identity.
        var summed = _engine.TensorIndexAdd(new Tensor<T>(new[] { length }), 0, indices,
            _engine.Reshape(framesTime, new[] { indices.Length }));
        var sums = new double[length];
        for (int f = 0; f < frames; f++)
            for (int n = 0; n < _fft; n++) sums[f * _hop + n] += _window[n] * _window[n];
        int start = _samePad ?? _fft / 2, outLength = _samePad is int pad ? length - 2 * pad : (frames - 1) * _hop;
        for (int i = 0; i < length; i++)
        {
            if (i >= start && i < start + outLength && sums[i] < 1e-11)
                throw new InvalidOperationException("The window envelope vanishes inside the signal (NOLA fails for this window and hop).");
            sums[i] = sums[i] > 1e-11 ? 1.0 / sums[i] : 0.0;
        }
        var envelope = new Tensor<T>(ConversionsHelper.FromDoubles<T>(sums), new[] { length });
        var normalized = _engine.TensorMultiply(summed, envelope);
        return _engine.TensorSlice(normalized, new[] { start }, new[] { outLength });
    }
}

/// <summary>
/// The periodic Hann window of <c>torch.hann_window</c> and <c>scipy.signal.get_window("hann", n)</c>, including their
/// one-sample case, which is <c>[1]</c> rather than the formula's <c>[0]</c> (a zero window would leave every frame silent
/// and the normalised window's scale infinite).
/// </summary>
internal static class PeriodicHann
{
    public static double Coefficient(int n, int length)
        => length == 1 ? 1.0 : 0.5 - 0.5 * Math.Cos(2 * Math.PI * n / length);
}
