using AiDotNet.Diffusion.Audio;
using AiDotNet.Interfaces;
using AiDotNet.WindowFunctions;

namespace AiDotNet.Audio.Enhancement;

/// <summary>
/// Runs a recording through a network over compressed spectrograms <c>[1, 2, F, T]</c>, as CMGAN's and MP-SENet's authors do: at a
/// root mean square of one, with magnitudes raised to a power.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
internal sealed class SpectrumEnhancement<T>
{
    private readonly INumericOperations<T> _ops = MathHelper.GetNumericOperations<T>();
    private readonly ShortTimeFourierTransform<T> _stft;
    private readonly int _fft;
    private readonly int _hop;
    private readonly int _segment;
    private readonly double _exponent;
    private readonly bool _phase;
    private readonly bool _framed;
    private readonly bool _plain;

    /// <summary>Initializes the transform.</summary>
    /// <param name="fft">Samples in a frame.</param>
    /// <param name="hop">Samples between frames.</param>
    /// <param name="segment">Samples the network sees at once.</param>
    /// <param name="exponent">Power of the magnitudes.</param>
    /// <param name="phase">Magnitude and phase with a Hann window (MP-SENet) rather than real and imaginary parts with a Hamming window.</param>
    /// <param name="framed">FRCRN's frames instead: from the first sample on, with the square root of a Hann window, at the recording's own level.</param>
    /// <param name="plain">Centered frames with a Hann window at the recording's own level.</param>
    /// <param name="silentEnds">Whether silence surrounds the recording, which is mirrored at its ends otherwise.</param>
    internal SpectrumEnhancement(int fft, int hop, int segment, double exponent, bool phase, bool framed = false, bool plain = false,
        bool silentEnds = false)
    {
        if (exponent <= 0) throw new ArgumentOutOfRangeException(nameof(exponent), "Magnitudes need a positive power.");
        if (segment <= 0) throw new ArgumentOutOfRangeException(nameof(segment));
        _fft = fft;
        _hop = hop;
        _segment = Math.Max(segment, fft);
        _exponent = exponent;
        _phase = phase;
        _framed = framed;
        _plain = plain;
        _stft = new ShortTimeFourierTransform<T>(nFft: fft, hopLength: hop,
            windowFunction: framed ? new RootHann() : phase || plain ? null : new PeriodicHamming(), center: !framed,
            padMode: silentEnds ? PaddingMode.Zero : PaddingMode.Reflect);
    }

    private static IEngine Engine => AiDotNetEngine.Current;

    /// <summary>The network's input for a recording.</summary>
    internal Tensor<T> Spectrogram(Tensor<T> audio)
    {
        var x = Flat(audio);
        return Compressed(Filled(Scaled(x, Gain(x))), null, out _);
    }

    /// <summary>The noise's mean magnitude at every frequency.</summary>
    internal Tensor<T> Profile(Tensor<T> noise)
    {
        _stft.MagnitudeAndPhase(Filled(Flat(noise)), out var magnitude, out _);
        return Engine.ReduceMean(magnitude, new[] { 0 }, keepDims: false);
    }

    /// <summary>Cleans a recording.</summary>
    /// <param name="audio">The noisy samples.</param>
    /// <param name="run">The network.</param>
    /// <param name="noise">A profile to subtract half of first, or none.</param>
    /// <param name="keepPhase">Whether to use the noisy phase instead of the network's.</param>
    internal Tensor<T> Enhance(Tensor<T> audio, Func<Tensor<T>, Tensor<T>> run, Tensor<T>? noise, bool keepPhase = false)
    {
        var x = Flat(audio);
        int samples = x.Length;
        double gain = Gain(x);
        x = Filled(Scaled(x, gain));
        if (!_phase && !_framed && !_plain && samples % _hop != 0)
        {
            // CMGAN fills the last hop with the recording's start.
            var picks = Enumerable.Range(0, samples + _hop - (samples % _hop)).Select(i => i % samples).ToArray();
            x = Engine.TensorIndexSelect(x, new Tensor<int>(new[] { picks.Length }, new Vector<int>(picks)), 0);
        }

        var floor = noise is null ? null : Scaled(noise, 0.5 * gain);
        // A rest shorter than a frame joins the piece before it.
        int count = Math.Max(1, (x.Length / _segment) + (x.Length % _segment >= _fft ? 1 : 0));
        var pieces = new Tensor<T>[count];
        for (int i = 0; i < count; i++)
        {
            int start = i * _segment, length = i + 1 == count ? x.Length - start : _segment;
            var spectrum = Compressed(Engine.TensorSlice(x, new[] { start }, new[] { length }), floor, out var noisyPhase);
            var clean = run(spectrum);
            if (!clean.Shape.ToArray().SequenceEqual(spectrum.Shape.ToArray()))
                throw new InvalidOperationException($"The network returned [{string.Join(",", clean.Shape.ToArray())}] for [{string.Join(",", spectrum.Shape.ToArray())}].");
            int bins = spectrum.Shape[2], frames = spectrum.Shape[3];
            Tensor<T> Part(int index) => Engine.TensorTranspose(Engine.Reshape(
                Engine.TensorSlice(clean, new[] { 0, index, 0, 0 }, new[] { 1, 1, bins, frames }), new[] { bins, frames })).Contiguous();
            Tensor<T> first = Part(0), second = Part(1);
            var magnitude = _phase ? first : Engine.TensorSqrt(Engine.TensorAdd(Engine.TensorSquare(first), Engine.TensorSquare(second)));
            var phase = keepPhase ? noisyPhase : _phase ? second : Engine.TensorAtan2(second, first);
            magnitude = Engine.TensorPower(Engine.ReLU(magnitude), _ops.FromDouble(1 / _exponent));
            pieces[i] = Flat(_stft.InverseFromMagnitudeAndPhase(magnitude, phase, length));
        }

        var result = Engine.TensorSlice(Engine.TensorConcatenate(pieces, 0), new[] { 0 }, new[] { samples });
        return Engine.Reshape(Scaled(result, 1 / gain), audio.Shape.ToArray());
    }

    private Tensor<T> Compressed(Tensor<T> samples, Tensor<T>? floor, out Tensor<T> phase)
    {
        _stft.MagnitudeAndPhase(samples, out var magnitude, out phase);   // [T, F]
        if (floor is not null)
            magnitude = Engine.ReLU(Engine.TensorSubtract(magnitude, Engine.TensorBroadcastTo(
                Engine.Reshape(floor, new[] { 1, floor.Length }), magnitude.Shape.ToArray())));
        Tensor<T> first, second;
        if (_phase)
        {
            // The authors' small numbers settle the phase of silence.
            first = Engine.TensorPower(Engine.TensorAddScalar(Engine.TensorSquare(magnitude), _ops.FromDouble(1e-9)), _ops.FromDouble(_exponent / 2));
            second = Engine.TensorAtan2(
                Engine.TensorAddScalar(Engine.TensorMultiply(magnitude, Engine.TensorSin(phase)), _ops.FromDouble(1e-10)),
                Engine.TensorAddScalar(Engine.TensorMultiply(magnitude, Engine.TensorCos(phase)), _ops.FromDouble(1e-5)));
        }
        else
        {
            var compressed = Engine.TensorPower(magnitude, _ops.FromDouble(_exponent));
            first = Engine.TensorMultiply(compressed, Engine.TensorCos(phase));
            second = Engine.TensorMultiply(compressed, Engine.TensorSin(phase));
        }

        int frames = magnitude.Shape[0], bins = magnitude.Shape[1];
        Tensor<T> Turned(Tensor<T> x) => Engine.Reshape(Engine.TensorTranspose(x).Contiguous(), new[] { 1, 1, bins, frames });
        return Engine.TensorConcatenate(new[] { Turned(first), Turned(second) }, 1);
    }

    private static Tensor<T> Flat(Tensor<T> x)
    {
        if (x is null) throw new ArgumentNullException(nameof(x));
        if (x.Length == 0) throw new ArgumentException("The recording is empty.", nameof(x));
        return Engine.Reshape(x, new[] { x.Length });
    }

    private Tensor<T> Scaled(Tensor<T> x, double by) => Engine.TensorMultiplyScalar(x, _ops.FromDouble(by));

    // Uncentered frames end on the last sample, so silence fills the last one. Centered ones miss the end only if they are far apart.
    private Tensor<T> Filled(Tensor<T> x)
    {
        if (!_framed)
        {
            int rest = x.Length % _hop;
            return (_plain || _phase) && rest > _fft / 2 ? Engine.TensorConcatenate(new[] { x, new Tensor<T>(new[] { _hop - rest }) }, 0) : x;
        }

        int over = Math.Max(0, x.Length - _fft), missing = _fft + ((over + _hop - 1) / _hop * _hop) - x.Length;
        return missing == 0 ? x : Engine.TensorConcatenate(new[] { x, new Tensor<T>(new[] { missing }) }, 0);
    }

    // Brings the root mean square to one; silence stays as it is.
    private double Gain(Tensor<T> x)
    {
        if (_framed || _plain) return 1;
        double power = _ops.ToDouble(Engine.ReduceMean(Engine.TensorSquare(x), new[] { 0 }, keepDims: false).ToArray()[0]);
        return power > 0 ? 1 / Math.Sqrt(power) : 1;
    }

    private sealed class RootHann : IWindowFunction<T>
    {
        public Vector<T> Create(int windowSize) => new Tensor<double>(
            Enumerable.Range(0, windowSize).Select(n => Math.Sqrt(0.5 - (0.5 * Math.Cos(2 * Math.PI * n / windowSize)))).ToArray(),
            new[] { windowSize }).Cast<T>().ToVector();

        public WindowFunctionType GetWindowFunctionType() => WindowFunctionType.Hanning;
    }

    // torch.hamming_window: HammingWindow alone is the symmetric form.
    private sealed class PeriodicHamming : IWindowFunction<T>
    {
        public Vector<T> Create(int windowSize) => new(new HammingWindow<T>().Create(windowSize + 1).AsSpan().Slice(0, windowSize).ToArray());

        public WindowFunctionType GetWindowFunctionType() => WindowFunctionType.Hamming;
    }
}
