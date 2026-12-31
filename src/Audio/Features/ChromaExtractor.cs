using AiDotNet.Attributes;
using AiDotNet.Diffusion.Audio;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Audio.Features;

/// <summary>
/// Extracts chromagram (pitch class profile) features from audio signals.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// A chromagram represents the energy of the 12 pitch classes (C, C#, D, D#, E, F, F#, G, G#, A, A#, B)
/// regardless of octave. It's particularly useful for music analysis tasks.
/// </para>
/// <para><b>For Beginners:</b> In Western music, there are 12 notes that repeat in each octave.
/// A C note at 262 Hz and a C note at 524 Hz are both "C" - they're the same pitch class.
///
/// A chromagram collapses all octaves together, showing how much energy is in each of the 12 notes:
/// - Index 0: C (do)
/// - Index 1: C#/Db
/// - Index 2: D (re)
/// - ...and so on through B
///
/// This is useful for:
/// - Chord recognition (chords have characteristic chroma patterns)
/// - Key detection (which notes are emphasized in the music)
/// - Music similarity (songs in the same key have similar chromagrams)
/// - Cover song detection
///
/// Usage:
/// <code>
/// var chroma = new ChromaExtractor&lt;float&gt;();
/// var features = chroma.Extract(audioTensor);
/// // features.Shape = [numFrames, 12]
/// </code>
/// </para>
/// </remarks>
[ModelDomain(ModelDomain.Audio)]
[ModelCategory(ModelCategory.SignalProcessing)]
[ModelTask(ModelTask.FeatureExtraction)]
[ModelComplexity(ModelComplexity.Low)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("Chroma Feature Extraction", "https://doi.org/10.1007/978-1-4419-6266-2", Year = 2011, Authors = "Meinard Müller")]
public class ChromaExtractor<T> : AudioFeatureExtractorBase<T>
{
    private readonly ShortTimeFourierTransform<T> _stft;
    private readonly double[,] _chromaFilterbank;
    private Tensor<T>? _chromaFilterbankTensor;
    private Tensor<T>? _chromaFilterbankTransposed;
    private readonly bool _normalize;
    private readonly double _tuningFrequency;

    /// <inheritdoc/>
    public override string Name => "Chroma";

    /// <inheritdoc/>
    public override int FeatureDimension => 12;

    /// <summary>
    /// Initializes a new chroma feature extractor.
    /// </summary>
    /// <param name="options">Chroma extraction options.</param>
    public ChromaExtractor(ChromaOptions? options = null)
        : base(options)
    {
        var chromaOptions = options ?? new ChromaOptions();

        _normalize = chromaOptions.Normalize;
        _tuningFrequency = chromaOptions.TuningFrequency;

        // Create STFT processor
        _stft = new ShortTimeFourierTransform<T>(
            nFft: chromaOptions.FftSize,
            hopLength: chromaOptions.HopLength);

        // Create chroma filterbank
        _chromaFilterbank = CreateChromaFilterbank(
            chromaOptions.FftSize,
            chromaOptions.SampleRate,
            chromaOptions.TuningFrequency);
    }

    /// <inheritdoc/>
    public override Tensor<T> Extract(Tensor<T> audio)
    {
        // Features are computed from fresh values (not part of the autodiff graph).
        using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();

        // Compute STFT complex spectrum: [numFrames, numFreqs] or [batch, numFrames, numFreqs]
        var stftResult = _stft.Forward(audio);
        return ExtractSpectrogramBatch(stftResult, (_, slice) => Extract2D(slice));
    }

    private Tensor<T> Extract2D(Tensor<Complex<T>> stftResult)
    {
        int numFrames = stftResult.Shape[0];
        int numFreqs = stftResult.Shape[1];
        int usedFreqs = Math.Min(numFreqs, _chromaFilterbank.GetLength(1));

        if (numFrames == 0 || usedFreqs == 0)
        {
            return new Tensor<T>([numFrames, 12]);
        }

        // Compute power spectrum |X|^2 directly into [numFrames, usedFreqs] without 5 intermediate tensors
        Tensor<T> powerSpectrum;
        if (typeof(T) == typeof(float))
        {
            powerSpectrum = new Tensor<T>([numFrames, usedFreqs]);
            var cSpan = ((Tensor<Complex<float>>)(object)stftResult).Data.Span;
            var pSpan = ((Tensor<float>)(object)powerSpectrum).Data.Span;
            for (int f = 0; f < numFrames; f++)
            {
                int srcRow = f * numFreqs;
                int dstRow = f * usedFreqs;
                for (int k = 0; k < usedFreqs; k++)
                {
                    var c = cSpan[srcRow + k];
                    pSpan[dstRow + k] = c.Real * c.Real + c.Imaginary * c.Imaginary;
                }
            }
        }
        else if (typeof(T) == typeof(double))
        {
            powerSpectrum = new Tensor<T>([numFrames, usedFreqs]);
            var cSpan = ((Tensor<Complex<double>>)(object)stftResult).Data.Span;
            var pSpan = ((Tensor<double>)(object)powerSpectrum).Data.Span;
            for (int f = 0; f < numFrames; f++)
            {
                int srcRow = f * numFreqs;
                int dstRow = f * usedFreqs;
                for (int k = 0; k < usedFreqs; k++)
                {
                    var c = cSpan[srcRow + k];
                    pSpan[dstRow + k] = c.Real * c.Real + c.Imaginary * c.Imaginary;
                }
            }
        }
        else
        {
            var real = Engine.TensorReal(stftResult);
            var imag = Engine.TensorImag(stftResult);
            var fullPower = Engine.TensorAdd(Engine.TensorSquare(real), Engine.TensorSquare(imag));
            powerSpectrum = usedFreqs == numFreqs
                ? fullPower
                : Engine.TensorSlice(fullPower, [0, 0], [numFrames, usedFreqs]);
        }

        // Apply cached transposed chroma filterbank: chroma[frame, p] = sum_f power[frame, f] * fbT[f, p]
        var filterbankT = usedFreqs == _chromaFilterbank.GetLength(1)
            ? ChromaFilterbankTransposedTensor()
            : Engine.TensorSlice(ChromaFilterbankTransposedTensor(), [0, 0], [usedFreqs, 12]);
        var chroma = Engine.TensorMatMul(powerSpectrum, filterbankT);

        // Normalize in-place if requested (frames whose L2 norm is not above 1e-10 are left as is)
        if (_normalize)
        {
            if (typeof(T) == typeof(float))
            {
                var cSpan = ((Tensor<float>)(object)chroma).Data.Span;
                for (int f = 0; f < numFrames; f++)
                {
                    int row = f * 12;
                    float sumSq = 0f;
                    for (int p = 0; p < 12; p++)
                    {
                        float v = cSpan[row + p];
                        sumSq += v * v;
                    }
                    float norm = (float)Math.Sqrt(sumSq);
                    if (norm > 1e-10f)
                    {
                        float inv = 1f / norm;
                        for (int p = 0; p < 12; p++)
                        {
                            cSpan[row + p] *= inv;
                        }
                    }
                }
            }
            else if (typeof(T) == typeof(double))
            {
                var cSpan = ((Tensor<double>)(object)chroma).Data.Span;
                for (int f = 0; f < numFrames; f++)
                {
                    int row = f * 12;
                    double sumSq = 0.0;
                    for (int p = 0; p < 12; p++)
                    {
                        double v = cSpan[row + p];
                        sumSq += v * v;
                    }
                    double norm = Math.Sqrt(sumSq);
                    if (norm > 1e-10)
                    {
                        double inv = 1.0 / norm;
                        for (int p = 0; p < 12; p++)
                        {
                            cSpan[row + p] *= inv;
                        }
                    }
                }
            }
            else
            {
                var norm = Engine.TensorSqrt(Engine.ReduceSum(Engine.TensorSquare(chroma), [1], keepDims: true));
                var divisor = Engine.TensorWhere(
                    Engine.TensorGreaterThan(norm, NumOps.FromDouble(1e-10)),
                    norm,
                    Tensor<T>.CreateDefault([numFrames, 1], NumOps.One));
                chroma = Engine.TensorDivide(chroma, Engine.TensorBroadcastTo(divisor, [numFrames, 12]));
            }
        }

        return chroma;
    }

    /// <summary>
    /// The fixed chroma filterbank (built once in the constructor) converted to <typeparamref name="T"/>
    /// once, in bulk.
    /// </summary>
    private Tensor<T> ChromaFilterbankTransposedTensor()
    {
        if (_chromaFilterbankTransposed is null)
        {
            int rows = _chromaFilterbank.GetLength(0), cols = _chromaFilterbank.GetLength(1);
            var transposed = new double[cols * rows];
            for (int r = 0; r < rows; r++)
            {
                for (int c = 0; c < cols; c++)
                {
                    transposed[c * rows + r] = _chromaFilterbank[r, c];
                }
            }
            _chromaFilterbankTransposed = new Tensor<double>(transposed, [cols, rows]).Cast<T>();
        }
        return _chromaFilterbankTransposed;
    }

    private Tensor<T> ChromaFilterbankTensor()
    {
        if (_chromaFilterbankTensor is null)
        {
            int rows = _chromaFilterbank.GetLength(0), cols = _chromaFilterbank.GetLength(1);
            var values = new double[rows * cols];
            Buffer.BlockCopy(_chromaFilterbank, 0, values, 0, values.Length * sizeof(double));
            _chromaFilterbankTensor = new Tensor<double>(values, [rows, cols]).Cast<T>();
        }
        return _chromaFilterbankTensor;
    }

    /// <summary>
    /// librosa <c>filters.chroma(sr, n_fft, n_chroma=12, ctroct=5.0, octwidth=2, norm=2, base_c=True)</c>, with
    /// <paramref name="tuningFrequency"/> as the A4 reference: <c>[12, fftSize / 2 + 1]</c>, row 0 = C.
    /// </summary>
    /// <remarks>
    /// Every bin k (DC included, placed 1.5 octaves below bin 1) is mapped to a fractional chroma position
    /// <c>12 log2(f_k / (A4 / 16))</c>. Its weight for pitch class c is a Gaussian in the circular semitone distance
    /// with a standard deviation of half the bin's chroma width (at least one semitone); each bin's 12 weights are
    /// L2-normalised and then multiplied by a Gaussian octave window centred 5 octaves above A0 (880 Hz) with a
    /// 2-octave standard deviation. The whole spectrum contributes: the previous hard band ended near 185 Hz
    /// (A4 · 2^(-4.75 + 7/2)), so A4 and every pitch above F#3 were classified from window leakage alone.
    /// </remarks>
    private static double[,] CreateChromaFilterbank(int fftSize, int sampleRate, double tuningFrequency)
    {
        const int nChroma = 12;
        const double centerOctave = 5.0, octaveWidth = 2.0;
        int numFreqs = fftSize / 2 + 1;

        // frqbins over the full n_fft columns (librosa builds them before keeping the first 1 + n_fft / 2).
        var frqbins = new double[fftSize];
        double a0 = tuningFrequency / 16.0;
        for (int k = 1; k < fftSize; k++)
        {
            double hz = (double)k * sampleRate / fftSize;
            frqbins[k] = nChroma * MathHelper.Log2(hz / a0);
        }
        frqbins[0] = fftSize > 1 ? frqbins[1] - 1.5 * nChroma : 0.0;

        var filterbank = new double[nChroma, numFreqs];
        var column = new double[nChroma];
        int half = (int)Math.Round(nChroma / 2.0);
        for (int k = 0; k < numFreqs; k++)
        {
            double binWidth = k + 1 < fftSize ? Math.Max(frqbins[k + 1] - frqbins[k], 1.0) : 1.0;
            double norm = 0;
            for (int c = 0; c < nChroma; c++)
            {
                // D = (frqbins - c + n2 + 10 n) mod n - n2: circular distance to class c (A-based), in semitones.
                double d = frqbins[k] - c + half + 10 * nChroma;
                d = d - nChroma * Math.Floor(d / nChroma) - half;
                double z = 2 * d / binWidth;
                column[c] = Math.Exp(-0.5 * z * z);
                norm += column[c] * column[c];
            }

            norm = Math.Sqrt(norm);
            double octave = (frqbins[k] / nChroma - centerOctave) / octaveWidth;
            double octaveWeight = Math.Exp(-0.5 * octave * octave);
            for (int c = 0; c < nChroma; c++)
            {
                // base_c: roll by -3 so row 0 is C (class c is c semitones above A, so C = A + 3).
                int row = ((c - 3) % nChroma + nChroma) % nChroma;
                filterbank[row, k] = (norm > 0 ? column[c] / norm : column[c]) * octaveWeight;
            }
        }

        return filterbank;
    }

    /// <summary>
    /// Gets the pitch class name for an index (0-11).
    /// </summary>
    /// <param name="index">The pitch class index.</param>
    /// <returns>The pitch class name (C, C#, D, etc.).</returns>
    public static string GetPitchClassName(int index)
    {
        return (index % 12) switch
        {
            0 => "C",
            1 => "C#",
            2 => "D",
            3 => "D#",
            4 => "E",
            5 => "F",
            6 => "F#",
            7 => "G",
            8 => "G#",
            9 => "A",
            10 => "A#",
            11 => "B",
            _ => "?"
        };
    }

    /// <summary>
    /// Gets the dominant pitch class for a chroma vector.
    /// </summary>
    /// <param name="chromaFrame">A chroma vector of length 12.</param>
    /// <returns>The index of the dominant pitch class (0-11).</returns>
    public int GetDominantPitchClass(T[] chromaFrame)
    {
        if (chromaFrame.Length != 12)
            throw new ArgumentException("Chroma frame must have exactly 12 elements.", nameof(chromaFrame));

        // First index holding the strict maximum (a leading NaN wins, later NaNs never do)
        return AudioEngineOps.FirstArgMaxSequential(Engine, new Tensor<T>(chromaFrame, [12]));
    }
}
