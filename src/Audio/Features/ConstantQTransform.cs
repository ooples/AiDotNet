using System;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.LossFunctions;
using AiDotNet.Models;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.Interfaces;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Audio.Features;

/// <summary>
/// Constant-Q Transform (CQT) for music analysis with logarithmic frequency resolution.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// Unlike the FFT which has linear frequency spacing, the CQT uses logarithmic spacing
/// where each frequency bin is a constant ratio (Q factor) above the previous one.
/// This matches how humans perceive pitch: octaves are equally spaced.
/// </para>
/// <para><b>For Beginners:</b> The CQT is perfect for music analysis because:
/// <list type="bullet">
/// <item>Musical notes are logarithmically spaced (each octave doubles frequency)</item>
/// <item>Low notes get wide bins, high notes get narrow bins (matches perception)</item>
/// <item>Makes chord/key detection much easier than FFT</item>
/// </list>
///
/// Usage:
/// <code>
/// var cqt = new ConstantQTransform&lt;float&gt;(
///     sampleRate: 22050,
///     fMin: 32.7, // C1
///     binsPerOctave: 12, // Semitones
///     numOctaves: 7);
///
/// var audio = ImageHelper&lt;float&gt;.LoadAudio("music.wav");
/// var cqtSpectrum = cqt.Transform(audio);
/// // cqtSpectrum has shape [time_frames, num_bins] where num_bins = 12 * 7 = 84
/// </code>
/// </para>
/// </remarks>
[ModelDomain(ModelDomain.Audio)]
[ModelCategory(ModelCategory.SignalProcessing)]
[ModelTask(ModelTask.FeatureExtraction)]
[ModelTask(ModelTask.SignalProcessing)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("An Efficient Algorithm for the Calculation of a Constant Q Transform", "https://doi.org/10.1121/1.404385", Year = 1992, Authors = "Judith C. Brown, Miller S. Puckette")]
public partial class ConstantQTransform<T> : ModelBase<T, Tensor<T>, Tensor<T>>
{
    // NumOps inherited from ModelBase
    private readonly int _sampleRate;
    private readonly double _fMin;
    private readonly int _binsPerOctave;
    private readonly int _numOctaves;
    private readonly int _hopLength;
    private readonly int _numBins;
    private readonly double[] _frequencies;
    private readonly int[] _windowLengths;
    private readonly int _frameLength;
    // Fixed analysis kernel, rebuilt from the constructor arguments: not trained, not saved.
    [Scratch]
    private readonly Tensor<double> _kernelReal;
    // Fixed analysis kernel, rebuilt from the constructor arguments: not trained, not saved.
    [Scratch]
    private readonly Tensor<double> _kernelImag;
    private readonly double[][] _compactKernelReal;
    private readonly double[][] _compactKernelImag;
    private readonly int[] _kernelOffsets;
    private readonly double _q;

    /// <summary>
    /// Gets the number of frequency bins in the CQT output.
    /// </summary>
    public int NumBins => _numBins;

    /// <summary>
    /// Gets the center frequencies for each bin.
    /// </summary>
    public double[] Frequencies => _frequencies;

    /// <summary>
    /// Gets the sample rate.
    /// </summary>
    public int SampleRate => _sampleRate;

    /// <summary>
    /// Gets the Q factor (quality factor) for this CQT.
    /// </summary>
    public double QFactor => _q;

    /// <summary>
    /// Creates a new Constant-Q Transform instance.
    /// </summary>
    /// <param name="sampleRate">Audio sample rate in Hz.</param>
    /// <param name="fMin">Minimum frequency in Hz (default: C1 = 32.7 Hz).</param>
    /// <param name="binsPerOctave">Number of bins per octave (default: 12 for semitones).</param>
    /// <param name="numOctaves">Number of octaves to cover (default: 7).</param>
    /// <param name="hopLength">Hop length between frames (default: 512).</param>
    /// <param name="windowType">Window type for analysis (default: Hann).</param>
    public ConstantQTransform(
        int sampleRate = 22050,
        double fMin = 32.70,
        int binsPerOctave = 12,
        int numOctaves = 7,
        int hopLength = 512,
        WindowType windowType = WindowType.Hann)
    {
        // NumOps already initialized via ModelBase static field
        _sampleRate = sampleRate;
        _fMin = fMin;
        _binsPerOctave = binsPerOctave;
        _numOctaves = numOctaves;
        _hopLength = hopLength;
        _numBins = binsPerOctave * numOctaves;

        // Q factor: quality factor determines the filter bandwidth
        // For equal-tempered tuning: Q = 1 / (2^(1/binsPerOctave) - 1)
        _q = 1.0 / (Math.Pow(2.0, 1.0 / binsPerOctave) - 1);

        // Calculate center frequencies for each bin
        _frequencies = new double[_numBins];
        for (int k = 0; k < _numBins; k++)
        {
            _frequencies[k] = fMin * Math.Pow(2.0, (double)k / binsPerOctave);
        }

        // Calculate window lengths for each bin
        _windowLengths = new int[_numBins];
        for (int k = 0; k < _numBins; k++)
        {
            _windowLengths[k] = (int)Math.Ceiling(_q * sampleRate / _frequencies[k]);
        }

        // Build the CQT kernel bank: every bin's kernel centred in one frame of the longest window's length.
        _frameLength = MaxWindowLength(_windowLengths);
        _compactKernelReal = new double[_numBins][];
        _compactKernelImag = new double[_numBins][];
        _kernelOffsets = new int[_numBins];
        (_kernelReal, _kernelImag) = BuildKernelBank(windowType);
    }

    private static int MaxWindowLength(int[] windowLengths)
    {
        int max = 0;
        foreach (int length in windowLengths) max = Math.Max(max, length);
        return max;
    }

    /// <summary>
    /// The kernel bank as <c>[frameLength, numBins]</c> real and imaginary matrices. Bin k's kernel (window of length
    /// N_k times the complex sinusoid at f_k, divided by N_k) sits at offset <c>frameLength/2 - N_k/2</c>, so every bin's
    /// window is centred on the same instant, the frame centre (Brown and Puckette 1992; librosa.cqt with center=True).
    /// The sinusoid's phase is measured from that centre.
    /// </summary>
    private (Tensor<double> Real, Tensor<double> Imag) BuildKernelBank(WindowType windowType)
    {
        int frameLength = _frameLength;
        var real = new double[frameLength * _numBins];
        var imag = new double[frameLength * _numBins];

        for (int k = 0; k < _numBins; k++)
        {
            int N = _windowLengths[k];
            int half = N / 2;
            int offset = frameLength / 2 - half;
            double freq = _frequencies[k];
            double[] window = CreateWindow(N, windowType);
            double normalizer = 1.0 / N;
            var binReal = new double[N];
            var binImag = new double[N];
            _kernelOffsets[k] = offset;

            for (int n = 0; n < N; n++)
            {
                double phase = 2.0 * Math.PI * freq * (n - half) / _sampleRate;
                double rVal = Math.Cos(phase) * window[n] * normalizer;
                double iVal = -Math.Sin(phase) * window[n] * normalizer;
                binReal[n] = rVal;
                binImag[n] = iVal;
                int row = (offset + n) * _numBins + k;
                real[row] = rVal;
                imag[row] = iVal;
            }

            _compactKernelReal[k] = binReal;
            _compactKernelImag[k] = binImag;
        }

        return (new Tensor<double>(real, new[] { frameLength, _numBins }), new Tensor<double>(imag, new[] { frameLength, _numBins }));
    }

    private static double[] CreateWindow(int length, WindowType windowType)
    {
        var window = new double[length];

        for (int n = 0; n < length; n++)
        {
            window[n] = windowType switch
            {
                WindowType.Hann => 0.5 * (1 - Math.Cos(2 * Math.PI * n / (length - 1))),
                WindowType.Hamming => 0.54 - 0.46 * Math.Cos(2 * Math.PI * n / (length - 1)),
                WindowType.Blackman => 0.42 - 0.5 * Math.Cos(2 * Math.PI * n / (length - 1))
                    + 0.08 * Math.Cos(4 * Math.PI * n / (length - 1)),
                WindowType.Rectangular => 1.0,
                WindowType.Povey => Math.Pow(0.5 * (1 - Math.Cos(2 * Math.PI * n / (length - 1))), 0.85),
                _ => 0.5 * (1 - Math.Cos(2 * Math.PI * n / (length - 1)))
            };
        }

        return window;
    }

    /// <summary>
    /// Computes the Constant-Q Transform of an audio signal.
    /// </summary>
    /// <param name="audio">Input audio waveform: <c>[samples]</c>, or <c>[..., samples]</c> with the time axis last
    /// (for example <c>[channels, samples]</c>).</param>
    /// <returns>CQT magnitude spectrogram with shape <c>[time_frames, num_bins]</c> (<c>[..., time_frames, num_bins]</c>
    /// for batched input).</returns>
    /// <remarks>
    /// Frame <c>t</c> is centred on sample <c>t * hopLength</c> and every bin's window is centred on that sample, with
    /// zeros outside the signal, as <c>librosa.cqt</c> (center=True) frames it: there are
    /// <c>1 + samples / hopLength</c> frames.
    /// </remarks>
    public Tensor<T> Transform(Tensor<T> audio)
    {
        var (real, imag, leading) = Analyze(audio);
        int totalFrames = real.Shape[0];
        var outShape = OutputShape(leading, totalFrames / Batch(leading));
        var rSpan = real.Data.Span;
        var iSpan = imag.Data.Span;
        int len = rSpan.Length;
        if (typeof(T) == typeof(float))
        {
            var output = new Tensor<T>(outShape);
            var oFloat = ((Tensor<float>)(object)output).Data.Span;
            for (int i = 0; i < len; i++)
            {
                double r = rSpan[i];
                double im = iSpan[i];
                oFloat[i] = (float)Math.Sqrt(r * r + im * im);
            }
            return output;
        }
        else if (typeof(T) == typeof(double))
        {
            var output = new Tensor<T>(outShape);
            var oDouble = ((Tensor<double>)(object)output).Data.Span;
            for (int i = 0; i < len; i++)
            {
                double r = rSpan[i];
                double im = iSpan[i];
                oDouble[i] = Math.Sqrt(r * r + im * im);
            }
            return output;
        }

        var magnitude = Engine.TensorSqrt(Engine.TensorAdd(Engine.TensorMultiply(real, real), Engine.TensorMultiply(imag, imag)));
        return Engine.Reshape(magnitude, outShape).Cast<T>();
    }

    /// <summary>
    /// Computes the complex CQT (with phase information).
    /// </summary>
    /// <param name="audio">Input audio waveform, time axis last (see <see cref="Transform"/>).</param>
    /// <returns>Complex CQT with shape [time_frames, num_bins, 2] (<c>[..., time_frames, num_bins, 2]</c> for batched
    /// input) where last dim is [real, imag]; the phase is measured at the frame centre.</returns>
    public Tensor<T> TransformComplex(Tensor<T> audio)
    {
        var (real, imag, leading) = Analyze(audio);
        int frames = real.Shape[0] / Batch(leading);
        var shape = OutputShape(leading, frames);
        var withComponent = new int[shape.Length + 1];
        shape.CopyTo(withComponent, 0);
        withComponent[shape.Length] = 1;
        var stacked = Engine.TensorConcatenate(new[] { Engine.Reshape(real, withComponent), Engine.Reshape(imag, withComponent) }, shape.Length);
        return stacked.Cast<T>();
    }

    private static int Batch(int[] leading)
    {
        int batch = 1;
        foreach (int d in leading) batch *= d;
        return batch;
    }

    private int[] OutputShape(int[] leading, int frames)
    {
        var shape = new int[leading.Length + 2];
        leading.CopyTo(shape, 0);
        shape[leading.Length] = frames;
        shape[leading.Length + 1] = _numBins;
        return shape;
    }

    // The real and imaginary CQT [batch * frames, bins] of audio [..., samples], and its leading (batch) dimensions.
    private (Tensor<double> Real, Tensor<double> Imag, int[] Leading) Analyze(Tensor<T> audio)
    {
        if (audio is null) throw new ArgumentNullException(nameof(audio));
        if (audio.Rank < 1) throw new ArgumentException("Audio must have at least one (time) axis.", nameof(audio));
        var inputShape = audio.Shape.ToArray();
        int numSamples = inputShape[inputShape.Length - 1];
        if (numSamples < 1) throw new ArgumentException("Audio must contain at least one sample.", nameof(audio));
        var leading = new int[inputShape.Length - 1];
        Array.Copy(inputShape, leading, leading.Length);
        int batch = Batch(leading);

        int frameLength = _frameLength;
        int pad = frameLength / 2;
        int numFrames = 1 + numSamples / _hopLength;
        int paddedLength = pad + numSamples + frameLength;
        var samples = audio.Cast<double>().AsSpan();
        var padded = new double[paddedLength];
        int totalFrames = checked(batch * numFrames);
        int numBins = _numBins;
        var realOut = new double[checked(totalFrames * numBins)];
        var imagOut = new double[realOut.Length];

        // Compute sparse dot products over each bin's non-zero window [offset_k .. offset_k + N_k)
        // directly from padded using SIMD Vector<double>. Avoids the 32 MB framed block allocation
        // and ~80% zero-multiplications of the dense [frames, frameLength] x [frameLength, numBins] matmul.
        int vecWidth = System.Numerics.Vector<double>.Count;
        for (int b = 0; b < batch; b++)
        {
            Array.Clear(padded, 0, padded.Length);
            samples.Slice(b * numSamples, numSamples).CopyTo(padded.AsSpan(pad, numSamples));
            int batchFrameBase = b * numFrames;

            for (int k = 0; k < numBins; k++)
            {
                double[] kReal = _compactKernelReal[k];
                double[] kImag = _compactKernelImag[k];
                int winLen = kReal.Length;
                int kOffset = _kernelOffsets[k];
                int simdEnd = winLen - (winLen % vecWidth);

                for (int t = 0; t < numFrames; t++)
                {
                    int sigStart = t * _hopLength + kOffset;
                    double sumR = 0.0;
                    double sumI = 0.0;
                    int n = 0;

                    if (vecWidth > 1 && simdEnd > 0)
                    {
                        var vSumR = System.Numerics.Vector<double>.Zero;
                        var vSumI = System.Numerics.Vector<double>.Zero;
                        for (; n < simdEnd; n += vecWidth)
                        {
                            var vSig = new System.Numerics.Vector<double>(padded, sigStart + n);
                            vSumR += vSig * new System.Numerics.Vector<double>(kReal, n);
                            vSumI += vSig * new System.Numerics.Vector<double>(kImag, n);
                        }
                        sumR = System.Numerics.Vector.Dot(vSumR, System.Numerics.Vector<double>.One);
                        sumI = System.Numerics.Vector.Dot(vSumI, System.Numerics.Vector<double>.One);
                    }

                    for (; n < winLen; n++)
                    {
                        double s = padded[sigStart + n];
                        sumR += s * kReal[n];
                        sumI += s * kImag[n];
                    }

                    int outIdx = (batchFrameBase + t) * numBins + k;
                    realOut[outIdx] = sumR;
                    imagOut[outIdx] = sumI;
                }
            }
        }

        var outShape = new[] { totalFrames, numBins };
        return (new Tensor<double>(realOut, outShape), new Tensor<double>(imagOut, outShape), leading);
    }

    // Upper bound on the doubles held by one block of framed windows (4M doubles = 32 MB).
    private const int MaxFrameBlockElements = 1 << 22;

    /// <summary>
    /// Computes CQT with power spectrum (magnitude squared).
    /// </summary>
    /// <param name="audio">Input audio waveform.</param>
    /// <param name="power">Power exponent (default: 2.0 for power spectrum).</param>
    /// <returns>Power CQT spectrogram.</returns>
    public Tensor<T> TransformPower(Tensor<T> audio, double power = 2.0)
    {
        var cqt = Transform(audio);

        return Engine.TensorPower(cqt, NumOps.FromDouble(power));
    }

    /// <summary>
    /// Computes CQT in decibels (log scale).
    /// </summary>
    /// <param name="audio">Input audio waveform.</param>
    /// <param name="refValue">Reference value for dB conversion.</param>
    /// <param name="minDb">Minimum dB value (floor).</param>
    /// <returns>CQT spectrogram in decibels.</returns>
    public Tensor<T> TransformDb(Tensor<T> audio, double refValue = 1.0, double minDb = -80.0)
    {
        var cqt = TransformPower(audio, 2.0);

        // db = max(10 log10(max(power, 1e-10) / ref^2), minDb); NaN propagates as Math.Max does.
        T floor = NumOps.FromDouble(1e-10);
        var floored = Engine.TensorWhere(
            Engine.TensorLessThan(cqt, floor), Tensor<T>.CreateDefault(cqt.Shape.ToArray(), floor), cqt);
        var db = Engine.TensorMultiplyScalar(
            Engine.TensorLog10(Engine.TensorDivideScalar(floored, NumOps.FromDouble(refValue * refValue))),
            NumOps.FromDouble(10.0));
        T minimum = NumOps.FromDouble(minDb);
        return Engine.TensorWhere(
            Engine.TensorLessThan(db, minimum), Tensor<T>.CreateDefault(db.Shape.ToArray(), minimum), db);
    }

    /// <summary>
    /// Gets the MIDI note number for a given bin index.
    /// </summary>
    /// <param name="binIndex">The CQT bin index.</param>
    /// <returns>The corresponding MIDI note number.</returns>
    public double GetMidiNote(int binIndex)
    {
        double frequency = _frequencies[binIndex];
        return 69 + 12 * (Math.Log(frequency / 440.0) / Math.Log(2));
    }

    /// <summary>
    /// Gets the note name for a given bin index.
    /// </summary>
    /// <param name="binIndex">The CQT bin index.</param>
    /// <returns>The note name (e.g., "C4", "A#3").</returns>
    public string GetNoteName(int binIndex)
    {
        string[] noteNames = { "C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B" };
        int midiNote = (int)Math.Round(GetMidiNote(binIndex));
        int noteIndex = midiNote % 12;
        int octave = (midiNote / 12) - 1;
        return $"{noteNames[noteIndex]}{octave}";
    }

    #region ModelBase Overrides

    /// <inheritdoc />
    public override Tensor<T> Predict(Tensor<T> input) => Transform(input);

    /// <inheritdoc />
    public override void Train(Tensor<T> input, Tensor<T> expectedOutput) { }

    /// <inheritdoc />
    public override ILossFunction<T> DefaultLossFunction => new MeanSquaredErrorLoss<T>();



    /// <inheritdoc />
    public override IFullModel<T, Tensor<T>, Tensor<T>> WithParameters(Tensors.LinearAlgebra.Vector<T> parameters)
    {
        var copy = DeepCopy();
        ((IParameterizable<T, Tensor<T>, Tensor<T>>)copy).SetParameters(parameters);
        return copy;
    }

    #endregion
}
