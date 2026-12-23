namespace AiDotNet.Audio.MusicAnalysis;

/// <summary>
/// The constant-Q transform Basic Pitch was trained on (<c>CQT2010v2</c> in Spotify's <c>basic_pitch/layers/nnaudio.py</c>)
/// and its log scaling (<c>NormalizedLog</c>).
/// </summary>
/// <remarks>
/// One bank of kernels covers the top octave; each lower octave reuses it on audio low-passed and halved in rate
/// (Schörkhuber and Klapuri, 2010). <see cref="Features.ConstantQTransform{T}"/> filters at the full rate instead, which
/// gives slightly different values from the ones the published weights expect. It runs in double precision because the
/// log scaling divides by the clip's range.
/// </remarks>
internal sealed class BasicPitchFrontEnd
{
    private const int LowPassLength = 256;
    private readonly int _bins;
    private readonly int _hop;
    private readonly int _octaves;
    private readonly int _frameLength;
    private readonly int _kernelCount;
    private readonly Tensor<double> _kernels;
    private readonly Tensor<double> _lowPass;
    private readonly double[] _scales;

    /// <param name="sampleRate">Samples per second.</param>
    /// <param name="hop">Samples between frames.</param>
    /// <param name="lowest">The lowest bin's frequency in Hz.</param>
    /// <param name="binsPerOctave">Bins per octave.</param>
    /// <param name="bins">Bins.</param>
    internal BasicPitchFrontEnd(int sampleRate, int hop, double lowest, int binsPerOctave, int bins)
    {
        if (sampleRate <= 0) throw new ArgumentOutOfRangeException(nameof(sampleRate));
        if (binsPerOctave <= 0) throw new ArgumentOutOfRangeException(nameof(binsPerOctave));
        if (bins <= 0) throw new ArgumentOutOfRangeException(nameof(bins), $"No bin from {lowest} Hz fits below half of {sampleRate} Hz.");
        _bins = bins;
        _hop = hop;
        _octaves = (bins + binsPerOctave - 1) / binsPerOctave;
        if (hop <= 0 || hop % (1 << (_octaves - 1)) != 0)
            throw new ArgumentException($"The hop length ({hop}) must be a multiple of {1 << (_octaves - 1)}, because the audio is halved in rate {_octaves - 1} times.", nameof(hop));

        // The kernels cover the octave that ends at the top bin.
        _kernelCount = binsPerOctave;
        double q = 1.0 / (Math.Pow(2.0, 1.0 / binsPerOctave) - 1.0);
        double top = lowest * Math.Pow(2.0, (bins - 1.0) / binsPerOctave);
        double first = top / Math.Pow(2.0, 1.0 - (1.0 / binsPerOctave));
        _frameLength = 1;
        while (_frameLength < Math.Ceiling(q * sampleRate / first)) _frameLength *= 2;
        _kernels = new Tensor<double>(Kernels(q, sampleRate, first), new[] { 2 * binsPerOctave, 1, _frameLength });
        _lowPass = new Tensor<double>(LowPass(), new[] { 1, 1, LowPassLength });

        _scales = new double[bins];
        for (int b = 0; b < bins; b++)
            _scales[b] = Math.Ceiling(q * sampleRate / (lowest * Math.Pow(2.0, (double)b / binsPerOctave)));   // the square of the scale
    }

    /// <summary>The fewest samples whose lowest octave can be padded by reflection.</summary>
    internal int MinimumSamples => ((_frameLength / 2) + 2) << (_octaves - 1);

    // Row k is the real part of kernel k and row binsPerOctave + k its imaginary part, each centered in the frame.
    private double[] Kernels(double q, int sampleRate, double first)
    {
        var values = new double[2 * _kernelCount * _frameLength];
        for (int k = 0; k < _kernelCount; k++)
        {
            double frequency = first * Math.Pow(2.0, (double)k / _kernelCount);
            int length = (int)Math.Ceiling(q * sampleRate / frequency);
            int start = (int)Math.Ceiling((_frameLength / 2.0) - (length / 2.0)) - (length % 2);
            int low = -((length + 1) / 2);
            double total = 0;
            for (int n = 0; n < length; n++) total += Hann(n, length);
            for (int n = 0; n < length; n++)
            {
                double weight = Hann(n, length) / total, phase = (low + n) * 2 * Math.PI * frequency / sampleRate;
                values[(k * _frameLength) + start + n] = weight * Math.Cos(phase);
                values[((_kernelCount + k) * _frameLength) + start + n] = weight * Math.Sin(phase);
            }
        }

        return values;
    }

    private static double Hann(int n, int length) => 0.5 - (0.5 * Math.Cos(2 * Math.PI * n / length));

    // scipy.signal.firwin2(256, [0, 0.5 / 1.001, 0.5 * 1.001, 1], [1, 1, 0, 0]) with its Hamming window.
    private static double[] LowPass()
    {
        const int Half = 256;
        const double Pass = 0.5 / 1.001, Stop = 0.5 * 1.001;
        var taps = new double[LowPassLength];
        for (int n = 0; n < LowPassLength; n++)
        {
            double sum = 1.0;
            for (int k = 1; k < Half; k++)
            {
                double x = (double)k / Half, gain = x <= Pass ? 1.0 : x >= Stop ? 0.0 : (Stop - x) / (Stop - Pass);
                if (gain > 0) sum += 2 * gain * Math.Cos(Math.PI * k / Half * (n - ((LowPassLength - 1) / 2.0)));
            }

            taps[n] = sum / (2 * Half) * (0.54 - (0.46 * Math.Cos(2 * Math.PI * n / (LowPassLength - 1))));
        }

        return taps;
    }

    /// <summary>
    /// The decibel power of each clip's transform, scaled to 0 to 1 over the clip.
    /// </summary>
    /// <param name="engine">The engine that runs the convolutions.</param>
    /// <param name="audio">Audio <c>[batch, samples]</c>.</param>
    /// <param name="samples">Samples that belong to the clips. Frames after them are left out. All by default.</param>
    /// <returns><c>[batch, frames, bins]</c>.</returns>
    internal Tensor<double> Transform(IEngine engine, Tensor<double> audio, int? samples = null)
    {
        int batch = audio.Shape[0];
        if (audio.Shape[1] < MinimumSamples)
            throw new ArgumentException($"A clip needs at least {MinimumSamples} samples, got {audio.Shape[1]}.", nameof(audio));
        var octaves = new double[_octaves][];
        var lengths = new int[_octaves];
        var x = engine.Reshape(audio, new[] { batch, 1, audio.Shape[1] });
        for (int o = 0; o < _octaves; o++)
        {
            var y = engine.Conv1D(Reflect(x), _kernels, _hop >> o, 0, 1);
            octaves[o] = y.ToArray();
            lengths[o] = y.Shape[2];
            if (o < _octaves - 1) x = engine.Conv1D(x, _lowPass, 2, (LowPassLength - 1) / 2, 1);
        }

        int frames = Math.Min(lengths.Min(), 1 + ((samples ?? audio.Shape[1]) / _hop));
        var result = new double[batch * frames * _bins];
        for (int b = 0; b < batch; b++)
        {
            double low = double.PositiveInfinity, high = double.NegativeInfinity;
            for (int f = 0; f < _bins; f++)
            {
                // Octave o holds the bins below the top one by o * binsPerOctave to (o + 1) * binsPerOctave - 1.
                int fromTop = _bins - 1 - f, o = fromTop / _kernelCount, k = _kernelCount - 1 - (fromTop % _kernelCount);
                int real = ((b * 2 * _kernelCount) + k) * lengths[o], imaginary = real + (_kernelCount * lengths[o]);
                for (int t = 0; t < frames; t++)
                {
                    double re = octaves[o][real + t], im = octaves[o][imaginary + t];
                    double decibels = 10 * Math.Log10((((re * re) + (im * im)) * _scales[f]) + 1e-10);
                    result[(((b * frames) + t) * _bins) + f] = decibels;
                    low = Math.Min(low, decibels);
                    high = Math.Max(high, decibels);
                }
            }

            double range = high - low;
            for (int i = b * frames * _bins; i < (b + 1) * frames * _bins; i++) result[i] = range > 0 ? (result[i] - low) / range : 0;
        }

        return new Tensor<double>(result, new[] { batch, frames, _bins });
    }

    // [batch, 1, samples] with half a frame reflected at both ends.
    private Tensor<double> Reflect(Tensor<double> x)
    {
        int batch = x.Shape[0], samples = x.Shape[2], pad = _frameLength / 2, padded = samples + (2 * pad);
        var source = x.ToArray();
        var values = new double[batch * padded];
        for (int b = 0; b < batch; b++)
        {
            int from = b * samples, to = b * padded;
            Array.Copy(source, from, values, to + pad, samples);
            for (int i = 1; i <= pad; i++)
            {
                values[to + pad - i] = source[from + i];
                values[to + pad + samples - 1 + i] = source[from + samples - 1 - i];
            }
        }

        return new Tensor<double>(values, new[] { batch, 1, padded });
    }
}
