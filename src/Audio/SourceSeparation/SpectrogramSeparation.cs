using AiDotNet.Diffusion.Audio;
using AiDotNet.Interfaces;

namespace AiDotNet.Audio.SourceSeparation;

/// <summary>
/// Separates recordings with a network that maps the complex spectrogram of a mixture <c>[1, C, F, T]</c> to that of every
/// source, <c>[1, C x sources, F, T]</c>: overlapping pieces, their transforms, and the recordings built from the results.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
internal sealed class SpectrogramSeparation<T>
{
    private readonly ShortTimeFourierTransform<T> _stft;
    private readonly Func<Tensor<T>, Tensor<T>> _run;
    private readonly string[] _sources;
    private readonly int _count;
    private readonly int _channels;
    private readonly int _hop;
    private readonly int _sampleRate;
    private readonly double _scale;
    private readonly int _segment;
    private readonly int _stride;
    private readonly bool _fade;
    private readonly bool _evenFrames;
    private readonly bool _waveform;

    private static IEngine Engine => AiDotNetEngine.Current;
    private static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();

    /// <summary>Initializes the separation.</summary>
    /// <param name="stft">The transform.</param>
    /// <param name="hop">Samples between frames.</param>
    /// <param name="run">The network.</param>
    /// <param name="sources">Names of the sources.</param>
    /// <param name="count">Sources the network returns.</param>
    /// <param name="channels">Audio channels.</param>
    /// <param name="sampleRate">Samples per second.</param>
    /// <param name="segmentSeconds">Length of a piece.</param>
    /// <param name="overlap">Share of a piece the next one repeats, from 0 up to 1.</param>
    /// <param name="scale">What the network's spectrograms are multiplied by.</param>
    /// <param name="fade">Whether a piece counts less toward its ends where pieces overlap, or the same throughout.</param>
    /// <param name="evenFrames">Whether pieces are padded at the end to an even number of frames.</param>
    /// <param name="waveform">Whether the network takes and returns recordings, <c>[1, C, T]</c> and <c>[1, C x sources, T]</c>, instead of spectrograms.</param>
    internal SpectrogramSeparation(ShortTimeFourierTransform<T> stft, int hop, Func<Tensor<T>, Tensor<T>> run, string[] sources, int count,
        int channels, int sampleRate, double segmentSeconds, double overlap, double scale, bool fade, bool evenFrames,
        bool waveform = false)
    {
        if (!(overlap >= 0 && overlap < 1)) throw new ArgumentOutOfRangeException(nameof(overlap), overlap, "The overlap must be at least 0 and below 1.");
        if (!(segmentSeconds > 0)) throw new ArgumentOutOfRangeException(nameof(segmentSeconds), segmentSeconds, "A piece must have a length.");
        _stft = stft;
        _hop = hop;
        _run = run;
        _sources = sources;
        _count = count;
        _channels = channels;
        _sampleRate = sampleRate;
        _scale = scale;
        _segment = Math.Max(2, (int)(segmentSeconds * sampleRate));
        _stride = Math.Max(1, (int)((1 - overlap) * _segment));
        _fade = fade;
        _evenFrames = evenFrames;
        _waveform = waveform;
    }

    /// <summary>Every source of <c>[samples]</c> or <c>[channels, samples]</c>, in the same shape.</summary>
    internal SourceSeparationResult<T> Separate(Tensor<T> audio)
    {
        var mixture = Mixture(audio);
        var separated = SeparatePieces(mixture);
        int samples = mixture.Shape[1];
        var sources = new Dictionary<string, Tensor<T>>();
        for (int s = 0; s < _count && s < _sources.Length; s++)
        {
            var source = Engine.TensorSlice(separated, new[] { s * _channels, 0 }, new[] { _channels, samples }).Contiguous();
            // A mono recording was copied to every channel, so its sources are the channels' average.
            sources[_sources[s]] = audio.Rank == 1 ? Engine.ReduceMean(source, new[] { 0 }, keepDims: false) : source;
        }

        return new SourceSeparationResult<T>
        {
            Sources = sources,
            OriginalMix = audio,
            SampleRate = _sampleRate,
            Duration = samples / (double)_sampleRate
        };
    }

    /// <summary>The recording without one source: the sum of all others.</summary>
    internal Tensor<T> Remove(Tensor<T> audio, string source)
    {
        var output = new Tensor<T>(audio.Shape.ToArray());
        foreach (var kvp in Separate(audio).Sources)
        {
            if (!string.Equals(kvp.Key, source, StringComparison.OrdinalIgnoreCase))
                output = Engine.TensorAdd(output, kvp.Value);
        }

        return output;
    }

    /// <summary>The share of the mixture's magnitude a source has, <c>[time, frequency]</c>, from 0 to 1.</summary>
    internal Tensor<T> Mask(Tensor<T> audio, string source)
    {
        int index = Array.IndexOf(_sources, source);
        if (index < 0 || index >= _count) throw new ArgumentException($"Unknown source: {source}", nameof(source));
        var mixture = Mixture(audio);
        var spectrogram = Spectrogram(mixture, out _);
        int width = 2 * _channels, bins = spectrogram.Shape[2], frames = spectrogram.Shape[3];
        var shape = new[] { width, bins, frames };
        Tensor<T> Power(Tensor<T> x) => Engine.ReduceSum(Engine.TensorSquare(Engine.Reshape(x, shape)), new[] { 0 }, keepDims: false);
        var estimate = _waveform
            ? Spectrogram(Engine.TensorSlice(SeparatePieces(mixture), new[] { index * _channels, 0 }, new[] { _channels, mixture.Shape[1] }).Contiguous(), out _)
            : Engine.TensorSlice(_run(spectrogram), new[] { 0, index * width, 0, 0 }, new[] { 1, width, bins, frames });
        var ratio = Engine.TensorDivide(Power(estimate), Engine.TensorAddScalar(Power(spectrogram), NumOps.FromDouble(1e-10)));
        return Engine.TensorTranspose(Engine.TensorClamp(Engine.TensorSqrt(ratio), NumOps.Zero, NumOps.One));
    }

    /// <summary>The network's input for a recording.</summary>
    internal Tensor<T> Spectrogram(Tensor<T> audio) => Spectrogram(Mixture(audio), out _);

    /// <summary>A recording as a batch of one: the input of a network that takes recordings.</summary>
    internal Tensor<T> Batch(Tensor<T> audio)
    {
        var mixture = Mixture(audio);
        return Engine.Reshape(mixture, new[] { 1, _channels, mixture.Shape[1] });
    }

    /// <summary>The recording with a row for each audio channel: <c>[channels, samples]</c>.</summary>
    private Tensor<T> Mixture(Tensor<T> audio)
    {
        if (audio is null) throw new ArgumentNullException(nameof(audio));
        if (audio.Length == 0) throw new ArgumentException("The recording is empty.", nameof(audio));
        if (audio.Rank == 1)
            return Engine.TensorBroadcastTo(Engine.Reshape(audio, new[] { 1, audio.Length }), new[] { _channels, audio.Length }).Contiguous();
        if (audio.Rank != 2 || audio.Shape[0] != _channels)
            throw new ArgumentException($"Expected [samples] or [{_channels}, samples], got [{string.Join(",", audio.Shape.ToArray())}].", nameof(audio));
        return audio;
    }

    private Tensor<T> SeparatePieces(Tensor<T> mixture)
    {
        int samples = mixture.Shape[1], rows = _count * _channels, half = _segment / 2;
        var output = new Tensor<T>(new[] { rows, samples });
        var total = new Tensor<T>(new[] { 1, samples });
        for (int start = 0; start < samples; start += _stride)
        {
            int length = Math.Min(_segment, samples - start);
            var piece = SeparatePiece(Engine.TensorSlice(mixture, new[] { 0, start }, new[] { _channels, length }));
            var ramp = new double[length];
            for (int i = 0; i < length; i++) ramp[i] = !_fade ? 1 : (i < half ? i + 1 : _segment - i) / (double)(_segment - half);
            var weight = new Tensor<double>(ramp, new[] { 1, length }).Cast<T>();
            var around = new[] { start, samples - start - length };
            output = Engine.TensorAdd(output, Engine.TensorConstantPad(
                Engine.TensorMultiply(piece, Engine.TensorBroadcastTo(weight, new[] { rows, length })), around, NumOps.Zero));
            total = Engine.TensorAdd(total, Engine.TensorConstantPad(weight, around, NumOps.Zero));
        }

        return Engine.TensorDivide(output, Engine.TensorBroadcastTo(total, new[] { rows, samples }));
    }

    private Tensor<T> SeparatePiece(Tensor<T> piece)
    {
        int samples = piece.Shape[1], width = 2 * _channels, rows = _count * _channels;
        if (_waveform)
        {
            var separated = _run(Batch(piece));
            if (separated.Length != rows * samples)
                throw new InvalidOperationException($"The network returned {separated.Length} samples instead of {rows} x {samples}.");
            return Engine.Reshape(separated, new[] { rows, samples });
        }

        var spectra = _run(Spectrogram(piece, out int padded));
        int bins = spectra.Shape[2], frames = spectra.Shape[3];
        if (spectra.Shape[1] != _count * width)
            throw new InvalidOperationException($"The network returned {spectra.Shape[1]} channels instead of {_count * width}.");
        var scale = NumOps.FromDouble(1 / _scale);
        var signals = new Tensor<T>[rows];
        for (int r = 0; r < rows; r++)
        {
            Tensor<T> Part(int index) => Engine.TensorMultiplyScalar(Engine.TensorTranspose(Engine.Reshape(
                Engine.TensorSlice(spectra, new[] { 0, index, 0, 0 }, new[] { 1, 1, bins, frames }), new[] { bins, frames })), scale);
            Tensor<T> real = Part(2 * r), imaginary = Part((2 * r) + 1);
            var magnitude = Engine.TensorSqrt(Engine.TensorAdd(Engine.TensorSquare(real), Engine.TensorSquare(imaginary)));
            var signal = _stft.InverseFromMagnitudeAndPhase(magnitude, Engine.TensorAtan2(imaginary, real), padded);
            signals[r] = Engine.Reshape(Engine.TensorSlice(Engine.Reshape(signal, new[] { signal.Length }), new[] { 0 }, new[] { samples }), new[] { 1, samples });
        }

        return Engine.TensorConcatenate(signals, 0);
    }

    private Tensor<T> Spectrogram(Tensor<T> mixture, out int padded)
    {
        int samples = mixture.Shape[1];
        padded = samples;
        if (_evenFrames)
        {
            padded += _hop - (samples % _hop);
            if (padded / _hop % 2 == 0) padded += _hop;
        }

        while (padded <= _stft.NFft / 2) padded += 2 * _hop;   // the centered transform reflects half a window
        var audio = padded == samples ? mixture : Engine.TensorConstantPad(mixture, new[] { 0, padded - samples }, NumOps.Zero);
        var scale = NumOps.FromDouble(_scale);
        var parts = new Tensor<T>[2 * _channels];
        for (int c = 0; c < _channels; c++)
        {
            _stft.MagnitudeAndPhase(Engine.Reshape(Engine.TensorSlice(audio, new[] { c, 0 }, new[] { 1, padded }), new[] { padded }),
                out var magnitude, out var phase);
            int frames = magnitude.Shape[0], bins = magnitude.Shape[1];
            Tensor<T> Part(Tensor<T> direction) => Engine.Reshape(Engine.TensorTranspose(Engine.TensorMultiplyScalar(
                Engine.TensorMultiply(magnitude, direction), scale)), new[] { 1, 1, bins, frames });
            parts[2 * c] = Part(Engine.TensorCos(phase));
            parts[(2 * c) + 1] = Part(Engine.TensorSin(phase));
        }

        return Engine.TensorConcatenate(parts, 1);
    }
}
