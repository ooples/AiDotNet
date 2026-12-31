using AiDotNet.Interfaces;
using AiDotNet.LinearAlgebra;
using AiDotNet.Tensors.Engines;
using AiDotNet.WindowFunctions;
using AiDotNet.Attributes;
using AiDotNet.Enums;

namespace AiDotNet.Diffusion.Audio;

/// <summary>
/// Short-Time Fourier Transform (STFT) for analyzing audio signals over time.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// The STFT breaks a signal into short overlapping segments and computes the
/// Fourier transform of each segment. This reveals how the frequency content
/// of a signal changes over time.
/// </para>
/// <para>
/// <b>For Beginners:</b> Audio signals like music or speech change over time.
/// While a regular FFT tells you which frequencies are in the entire signal,
/// it doesn't tell you WHEN those frequencies occur.
///
/// The STFT solves this by:
/// 1. Cutting the audio into small overlapping pieces (frames)
/// 2. Applying a window function to each frame (reduces edge artifacts)
/// 3. Computing FFT on each windowed frame
/// 4. Stacking the results to form a spectrogram (time vs. frequency)
///
/// Usage:
/// ```csharp
/// var stft = new ShortTimeFourierTransform&lt;float&gt;(nFft: 2048, hopLength: 512);
/// var audioSignal = Tensor&lt;float&gt;.CreateRandom(44100);   // one second at 44.1 kHz
/// var spectrogram = stft.Forward(audioSignal);
/// // spectrogram.Shape = [numFrames, nFft/2 + 1] (complex values)
///
/// // To reconstruct audio from spectrogram:
/// var reconstructed = stft.Inverse(spectrogram);
/// ```
/// </para>
/// </remarks>
[ComponentType(ComponentType.Encoder)]
[PipelineStage(PipelineStage.Preprocessing)]
public partial class ShortTimeFourierTransform<T>
{
    /// <summary>
    /// Provides numeric operations for the specific type T.
    /// </summary>
    private static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();

    /// <summary>
    /// FFT size (number of frequency bins).
    /// </summary>
    private readonly int _nFft;

    /// <summary>
    /// Number of samples between successive frames.
    /// </summary>
    private readonly int _hopLength;

    /// <summary>
    /// Length of the window (defaults to nFft).
    /// </summary>
    private readonly int _windowLength;

    /// <summary>
    /// Window function coefficients.
    /// </summary>
    private readonly T[] _window;

    /// <summary>
    /// Whether to center the signal by padding.
    /// </summary>
    private readonly bool _center;

    /// <summary>
    /// Padding mode when centering.
    /// </summary>
    private readonly PaddingMode _padMode;

    /// <summary>
    /// FFT implementation (fallback for non-GPU operations).
    /// </summary>
    private readonly FastFourierTransform<T> _fft;

    /// <summary>
    /// IEngine for GPU-accelerated FFT operations.
    /// </summary>
    private IEngine Engine => AiDotNetEngine.Current;

    /// <summary>
    /// Window function as a tensor (for IEngine operations).
    /// </summary>
    [AiDotNet.Attributes.Buffer]
    private readonly Tensor<T> _windowTensor;

    [AiDotNet.Attributes.Buffer]
    private Tensor<T>? _dftReal;
    [AiDotNet.Attributes.Buffer]
    private Tensor<T>? _dftImag;

    private int[]? _fftBitRev;
    private double[]? _fftTwiddleCos;
    private double[]? _fftTwiddleSin;
    private double[]? _windowDouble;

    private (int[] BitRev, double[] TwCos, double[] TwSin, double[] WinD) GetRadix2Tables()
    {
        if (_fftBitRev is { } cachedBitRev &&
            _fftTwiddleCos is { } cachedCos &&
            _fftTwiddleSin is { } cachedSin &&
            _windowDouble is { } cachedWin)
        {
            CopyWindowTensorToDoubles(cachedWin);
            return (cachedBitRev, cachedCos, cachedSin, cachedWin);
        }

        int n = _nFft;
        int logN = 0;
        for (int t = n; t > 1; t >>= 1) logN++;

        var bitRev = new int[n];
        for (int i = 0; i < n; i++)
        {
            int rev = 0;
            int x = i;
            for (int b = 0; b < logN; b++)
            {
                rev = (rev << 1) | (x & 1);
                x >>= 1;
            }
            bitRev[i] = rev;
        }

        int half = n >> 1;
        var cos = new double[half];
        var sin = new double[half];
        double angleStep = -2.0 * Math.PI / n;
        for (int k = 0; k < half; k++)
        {
            double angle = angleStep * k;
            cos[k] = Math.Cos(angle);
            sin[k] = Math.Sin(angle);
        }

        var winD = new double[_windowTensor.Length];
        CopyWindowTensorToDoubles(winD);

        _windowDouble = winD;
        _fftTwiddleCos = cos;
        _fftTwiddleSin = sin;
        _fftBitRev = bitRev;
        return (bitRev, cos, sin, winD);
    }

    private void CopyWindowTensorToDoubles(double[] dst)
    {
        var current = ConversionsHelper.ToDoubles<T>(_windowTensor.Data.Span);
        Array.Copy(current, dst, Math.Min(current.Length, dst.Length));
    }

    private void Radix2FftInPlace(double[] re, double[] im, int[] bitRev, double[] twCos, double[] twSin)
    {
        int n = _nFft;

        for (int i = 0; i < n; i++)
        {
            int j = bitRev[i];
            if (i < j)
            {
                double tr = re[i]; re[i] = re[j]; re[j] = tr;
                double ti = im[i]; im[i] = im[j]; im[j] = ti;
            }
        }

        for (int size = 2; size <= n; size <<= 1)
        {
            int halfSize = size >> 1;
            int step = n / size;
            for (int start = 0; start < n; start += size)
            {
                int twIdx = 0;
                for (int k = 0; k < halfSize; k++)
                {
                    int even = start + k;
                    int odd = even + halfSize;
                    double wr = twCos[twIdx];
                    double wi = twSin[twIdx];
                    twIdx += step;

                    double or = re[odd];
                    double oi = im[odd];
                    double tr = wr * or - wi * oi;
                    double ti = wr * oi + wi * or;

                    double er = re[even];
                    double ei = im[even];
                    re[even] = er + tr;
                    im[even] = ei + ti;
                    re[odd] = er - tr;
                    im[odd] = ei - ti;
                }
            }
        }
    }

    private (Tensor<T> Real, Tensor<T> Imag) GetDftBasis()
    {
        if (_dftReal is not null && _dftImag is not null)
            return (_dftReal, _dftImag);

        using (AiDotNet.Tensors.Engines.Compilation.GraphMode.SuspendRecording())
        {
            int numFreqs = _nFft / 2 + 1;
            var realArr = new double[_nFft * numFreqs];
            var imagArr = new double[_nFft * numFreqs];
            for (int j = 0; j < _nFft; j++)
            {
                int offset = j * numFreqs;
                for (int k = 0; k < numFreqs; k++)
                {
                    double a = 2.0 * Math.PI * j * k / _nFft;
                    realArr[offset + k] = Math.Cos(a);
                    imagArr[offset + k] = -Math.Sin(a);
                }
            }
            var real = new Tensor<double>(realArr, new[] { _nFft, numFreqs }).Cast<T>();
            var imag = new Tensor<double>(imagArr, new[] { _nFft, numFreqs }).Cast<T>();
            _dftReal = real;
            _dftImag = imag;
            return (real, imag);
        }
    }

    /// <summary>
    /// Gets the FFT size.
    /// </summary>
    public int NFft => _nFft;

    /// <summary>
    /// Gets the hop length.
    /// </summary>
    public int HopLength => _hopLength;

    /// <summary>
    /// Gets the number of frequency bins (nFft / 2 + 1).
    /// </summary>
    public int NumFrequencyBins => _nFft / 2 + 1;

    /// <summary>
    /// Gets the window tensor for GPU operations.
    /// </summary>
    public Tensor<T>? WindowTensor => _windowTensor;

    /// <summary>
    /// Initializes a new STFT processor.
    /// </summary>
    /// <param name="nFft">FFT size (default: 2048). Arbitrary positive lengths are supported.</param>
    /// <param name="hopLength">Hop length between frames (default: nFft/4).</param>
    /// <param name="windowLength">Window length (default: nFft).</param>
    /// <param name="windowFunction">Window function to use (default: HanningWindow - industry standard for audio).</param>
    /// <param name="center">Whether to pad signal so frames are centered (default: true).</param>
    /// <param name="padMode">Padding mode when centering (default: Reflect).</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b>
    /// - nFft: Determines frequency resolution. Larger = more frequency detail but less time detail
    /// - hopLength: How much to slide between frames. Smaller = more overlap = smoother output
    ///   Common: hopLength = nFft/4 gives 75% overlap
    /// - windowFunction: Reduces spectral leakage. Hann (default) is the industry standard for audio.
    ///   Other options: HammingWindow, BlackmanWindow, KaiserWindow, etc.
    /// </para>
    /// <para>
    /// <b>GPU Acceleration:</b> This class automatically uses GPU-accelerated FFT operations
    /// when available through AiDotNetEngine.Current.
    /// </para>
    /// </remarks>
    public ShortTimeFourierTransform(
        int nFft = 2048,
        int? hopLength = null,
        int? windowLength = null,
        IWindowFunction<T>? windowFunction = null,
        bool center = true,
        PaddingMode padMode = PaddingMode.Reflect)
    {
        if (nFft <= 0)
            throw new ArgumentOutOfRangeException(nameof(nFft), "FFT size must be positive.");

        _nFft = nFft;
        // Floor at 1 so nFft in {1, 2, 3} (which integer-divide to 0)
        // doesn't trip the "Hop length must be positive" guard below for
        // otherwise valid small inputs.
        _hopLength = hopLength ?? Math.Max(1, nFft / 4);
        _windowLength = windowLength ?? nFft;
        _center = center;
        _padMode = padMode;
        _fft = new FastFourierTransform<T>();

        if (_hopLength <= 0)
            throw new ArgumentOutOfRangeException(nameof(hopLength), "Hop length must be positive.");
        if (_windowLength <= 0 || _windowLength > nFft)
            throw new ArgumentOutOfRangeException(nameof(windowLength), "Window length must be positive and <= nFft.");

        // Create window function outside any caller TensorArena or gradient tape so persistent window
        // buffers outlive step-arena resets.
        using var noArena = AiDotNet.Tensors.Helpers.TensorArena.Suspend();
        using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        // The default is the PERIODIC Hann window, 0.5 (1 - cos(2 pi n / N)), the spectral-analysis window of
        // librosa, torch.stft (torch.hann_window) and scipy.signal.stft: the symmetric window of length N + 1 with
        // its last sample dropped. HanningWindow alone is the symmetric (N - 1 denominator) filter-design form.
        if (windowFunction is null)
        {
            _window = _windowLength == 1
                ? new[] { NumOps.One }
                : new HanningWindow<T>().Create(_windowLength + 1).AsSpan().Slice(0, _windowLength).ToArray();
        }
        else
        {
            _window = windowFunction.Create(_windowLength).AsSpan().Slice(0, _windowLength).ToArray();
        }

        // Pad window to nFft if shorter
        if (_windowLength < nFft)
        {
            var paddedWindow = new T[nFft];
            int padStart = (nFft - _windowLength) / 2;
            Array.Copy(_window, 0, paddedWindow, padStart, _windowLength);
            _window = paddedWindow;
        }

        // Create window tensor for IEngine operations
        _windowTensor = new Tensor<T>(_window, new[] { _window.Length });
    }

    /// <summary>
    /// Computes the Short-Time Fourier Transform of a signal.
    /// </summary>
    /// <param name="signal">Input signal as a tensor [length] or [batch, length].</param>
    /// <returns>Complex spectrogram tensor [numFrames, numFreqs] or [batch, numFrames, numFreqs].</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This method takes your audio waveform and produces a spectrogram
    /// showing which frequencies are present at each point in time.
    /// </para>
    /// </remarks>
    public Tensor<Complex<T>> Forward(Tensor<T> signal)
    {
        if (signal == null)
            throw new ArgumentNullException(nameof(signal));

        // Handle batched input
        if (signal.Shape.Length == 2)
        {
            return ForwardBatched(signal);
        }

        // Process 1D signal directly
        return ForwardSingle(signal.Data.ToArray());
    }

    /// <summary>
    /// The window as a tensor; rebuilt from the window array when the cached tensor is unset.
    /// </summary>
    private Tensor<T> WindowTensorOrDefault() => _windowTensor ?? new Tensor<T>(_window, new[] { _window.Length });

    /// <summary>
    /// Computes STFT for a single signal.
    /// </summary>
    private Tensor<Complex<T>> ForwardSingle(T[] signal)
    {
        // Center the signal by padding
        T[] paddedSignal;
        if (_center)
        {
            int padLength = _nFft / 2;
            paddedSignal = PadSignal(signal, padLength, padLength, _padMode);
        }
        else
        {
            paddedSignal = signal;
        }

        // Calculate number of frames
        int numFrames = 1 + (paddedSignal.Length - _nFft) / _hopLength;
        int numFreqs = _nFft / 2 + 1;

        var output = new Tensor<Complex<T>>(new[] { numFrames, numFreqs });

        // Gather every frame's samples (positions past the end of the signal read zero) and window them
        int framedLength = (numFrames - 1) * _hopLength + _nFft;
        if (framedLength > paddedSignal.Length)
        {
            var extended = new T[framedLength];
            Array.Copy(paddedSignal, extended, paddedSignal.Length);
            paddedSignal = extended;
        }

        // Fast path for power-of-2 FFT sizes: avoids allocating [numFrames, nFft] gather/broadcast/window tensors
        // and per-frame Engine.FFT allocations.
        if (_nFft >= 2 && (_nFft & (_nFft - 1)) == 0 && (typeof(T) == typeof(float) || typeof(T) == typeof(double)))
        {
            var (bitRev, twCos, twSin, winD) = GetRadix2Tables();
            var re = new double[_nFft];
            var im = new double[_nFft];

            if (typeof(T) == typeof(float))
            {
                var paddedFloat = (float[])(object)paddedSignal;
                var outComplex = ((Tensor<Complex<float>>)(object)output).Data.Span;
                for (int frame = 0; frame < numFrames; frame++)
                {
                    int frameStart = frame * _hopLength;
                    for (int i = 0; i < _nFft; i++)
                    {
                        re[i] = paddedFloat[frameStart + i] * winD[i];
                        im[i] = 0.0;
                    }

                    Radix2FftInPlace(re, im, bitRev, twCos, twSin);

                    int outOffset = frame * numFreqs;
                    for (int k = 0; k < numFreqs; k++)
                    {
                        outComplex[outOffset + k] = new Complex<float>((float)re[k], (float)im[k]);
                    }
                }
            }
            else
            {
                var paddedDouble = (double[])(object)paddedSignal;
                var outComplex = ((Tensor<Complex<double>>)(object)output).Data.Span;
                for (int frame = 0; frame < numFrames; frame++)
                {
                    int frameStart = frame * _hopLength;
                    for (int i = 0; i < _nFft; i++)
                    {
                        re[i] = paddedDouble[frameStart + i] * winD[i];
                        im[i] = 0.0;
                    }

                    Radix2FftInPlace(re, im, bitRev, twCos, twSin);

                    int outOffset = frame * numFreqs;
                    for (int k = 0; k < numFreqs; k++)
                    {
                        outComplex[outOffset + k] = new Complex<double>(re[k], im[k]);
                    }
                }
            }

            return output;
        }

        var positions = new int[numFrames * _nFft];
        for (int frame = 0; frame < numFrames; frame++)
        {
            for (int i = 0; i < _nFft; i++)
            {
                positions[frame * _nFft + i] = frame * _hopLength + i;
            }
        }

        var engine = Engine;
        var frameShape = new[] { numFrames, _nFft };
        var samples = engine.Reshape(
            engine.TensorIndexSelect(new Tensor<T>(paddedSignal, new[] { paddedSignal.Length }), new Tensor<int>(new[] { positions.Length }, new Vector<int>(positions)), 0),
            frameShape);
        var windowed = engine.TensorMultiply(
            samples, engine.TensorBroadcastTo(engine.Reshape(WindowTensorOrDefault(), new[] { 1, _nFft }), frameShape)).ToVector();

        for (int frame = 0; frame < numFrames; frame++)
        {
            // Compute FFT of the windowed frame and keep the positive frequencies
            var spectrum = _fft.Forward(windowed.GetSubVector(frame * _nFft, _nFft));
            spectrum.AsSpan().Slice(0, numFreqs).CopyTo(output.Data.Span.Slice(frame * numFreqs, numFreqs));
        }

        return output;
    }

    /// <summary>
    /// Computes STFT for a batch of signals.
    /// </summary>
    private Tensor<Complex<T>> ForwardBatched(Tensor<T> signals)
    {
        int batchSize = signals.Shape[0];
        int signalLength = signals.Shape[1];

        // Calculate output dimensions
        int padLength = _center ? _nFft / 2 : 0;
        int paddedLength = signalLength + 2 * padLength;
        int numFrames = 1 + (paddedLength - _nFft) / _hopLength;
        int numFreqs = _nFft / 2 + 1;

        var output = new Tensor<Complex<T>>(new[] { batchSize, numFrames, numFreqs });

        for (int b = 0; b < batchSize; b++)
        {
            // Extract single signal
            var singleSignal = new T[signalLength];
            for (int i = 0; i < signalLength; i++)
            {
                singleSignal[i] = signals.Data.Span[b * signalLength + i];
            }

            // Compute STFT
            var singleOutput = ForwardSingle(singleSignal);

            // Copy to batched output
            int offset = b * numFrames * numFreqs;
            singleOutput.Data.Span.CopyTo(output.Data.Span.Slice(offset, numFrames * numFreqs));
        }

        return output;
    }

    /// <summary>
    /// Computes the Inverse Short-Time Fourier Transform (overlap-add reconstruction).
    /// </summary>
    /// <param name="spectrogram">Complex spectrogram [numFrames, numFreqs] or [batch, numFrames, numFreqs].</param>
    /// <param name="length">Expected output length (optional, otherwise computed from spectrogram).</param>
    /// <returns>Reconstructed signal tensor.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This method takes a spectrogram and converts it back to an audio waveform.
    /// It uses the "overlap-add" method, where each frame is inverse-FFT'd and the overlapping
    /// portions are added together.
    ///
    /// Note: Perfect reconstruction requires the same STFT parameters used for analysis.
    /// </para>
    /// </remarks>
    public Tensor<T> Inverse(Tensor<Complex<T>> spectrogram, int? length = null)
    {
        if (spectrogram == null)
            throw new ArgumentNullException(nameof(spectrogram));

        // Handle batched input
        if (spectrogram.Shape.Length == 3)
        {
            return InverseBatched(spectrogram, length);
        }

        return InverseSingle(spectrogram, length);
    }

    /// <summary>
    /// Computes ISTFT for a single spectrogram.
    /// </summary>
    private Tensor<T> InverseSingle(Tensor<Complex<T>> spectrogram, int? targetLength)
    {
        int numFrames = spectrogram.Shape[0];
        int numFreqs = spectrogram.Shape[1];

        // Calculate output length
        int outputLength = _nFft + (numFrames - 1) * _hopLength;
        if (_center)
        {
            outputLength -= _nFft; // Remove center padding
        }

        outputLength = targetLength ?? outputLength;
        int bufferLength = outputLength + _nFft; // Extra padding for overlap-add

        // Inverse FFT of every frame, the negative frequencies rebuilt by Hermitian symmetry
        var timeFrames = new T[numFrames * _nFft];
        var spectrogramSpan = spectrogram.Data.Span;
        for (int frame = 0; frame < numFrames; frame++)
        {
            var spectrum = new Complex<T>[_nFft];
            spectrogramSpan.Slice(frame * numFreqs, numFreqs).CopyTo(spectrum);
            for (int f = 1; f < _nFft / 2; f++)
            {
                spectrum[_nFft - f] = spectrum[f].Conjugate();
            }

            var timeDomain = _fft.Inverse(new Vector<Complex<T>>(spectrum));
            timeDomain.AsSpan().Slice(0, _nFft).CopyTo(timeFrames.AsSpan(frame * _nFft, _nFft));
        }

        // Overlap-add positions of every frame sample that lands inside the buffer
        int centerShift = _center ? _nFft / 2 : 0;
        var targets = new List<int>(numFrames * _nFft);
        var sources = new List<int>(numFrames * _nFft);
        for (int frame = 0; frame < numFrames; frame++)
        {
            int startSample = frame * _hopLength - centerShift;
            for (int i = 0; i < _nFft; i++)
            {
                int idx = startSample + i;
                if (idx >= 0 && idx < bufferLength)
                {
                    targets.Add(idx);
                    sources.Add(frame * _nFft + i);
                }
            }
        }

        var engine = Engine;
        var frameShape = new[] { numFrames, _nFft };
        var window = engine.TensorBroadcastTo(engine.Reshape(WindowTensorOrDefault(), new[] { 1, _nFft }), frameShape);
        var windowedFrames = engine.Reshape(
            engine.TensorMultiply(new Tensor<T>(timeFrames, frameShape), window), new[] { numFrames * _nFft });
        var squaredWindow = engine.Reshape(engine.TensorSquare(window), new[] { numFrames * _nFft });

        var targetIndex = new Tensor<int>(new[] { targets.Count }, new Vector<int>(targets.ToArray()));
        var sourceIndex = new Tensor<int>(new[] { sources.Count }, new Vector<int>(sources.ToArray()));
        var output = engine.TensorIndexAdd(
            new Tensor<T>(new[] { bufferLength }), 0, targetIndex, engine.TensorIndexSelect(windowedFrames, sourceIndex, 0));
        var windowSum = engine.TensorIndexAdd(
            new Tensor<T>(new[] { bufferLength }), 0, targetIndex, engine.TensorIndexSelect(squaredWindow, sourceIndex, 0));

        // Normalize by window sum
        var denom = engine.TensorAddScalar(engine.TensorNarrow(windowSum, 0, 0, outputLength), NumOps.FromDouble(1e-8));
        return engine.TensorDivide(engine.TensorNarrow(output, 0, 0, outputLength), denom).Contiguous();
    }

    /// <summary>
    /// Computes ISTFT for a batch of spectrograms.
    /// </summary>
    private Tensor<T> InverseBatched(Tensor<Complex<T>> spectrograms, int? targetLength)
    {
        int batchSize = spectrograms.Shape[0];
        int numFrames = spectrograms.Shape[1];
        int numFreqs = spectrograms.Shape[2];

        // Compute output length
        int outputLength = _nFft + (numFrames - 1) * _hopLength;
        if (_center)
        {
            outputLength -= _nFft;
        }
        outputLength = targetLength ?? outputLength;

        var output = TensorAllocator.Rent<T>(new[] { batchSize, outputLength });

        for (int b = 0; b < batchSize; b++)
        {
            // Extract single spectrogram
            var singleSpec = new Tensor<Complex<T>>(new[] { numFrames, numFreqs });
            int offset = b * numFrames * numFreqs;
            spectrograms.Data.Span.Slice(offset, numFrames * numFreqs).CopyTo(singleSpec.Data.Span);

            // Compute ISTFT
            var singleOutput = InverseSingle(singleSpec, outputLength);

            // Copy to batched output
            int outOffset = b * outputLength;
            singleOutput.Data.Span.CopyTo(output.Data.Span.Slice(outOffset, outputLength));
        }

        return output;
    }

    /// <summary>
    /// Computes the magnitude spectrogram.
    /// </summary>
    /// <param name="signal">Input signal.</param>
    /// <returns>Magnitude spectrogram [numFrames, numFreqs].</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> The magnitude spectrogram shows how loud each frequency is
    /// at each time, discarding phase information. This is often used for visualization
    /// and audio processing where phase isn't needed.
    /// </para>
    /// <para>
    /// <b>GPU Acceleration:</b> When GPU is available, this method uses hardware-accelerated
    /// STFT operations through IEngine for significantly faster processing.
    /// </para>
    /// </remarks>
    public Tensor<T> Magnitude(Tensor<T> signal)
    {
        ComputeMagnitudeAndPhase(signal, out var magnitude, out _, out _);
        return magnitude;
    }

    /// <summary>
    /// Computes the power spectrogram (magnitude squared).
    /// </summary>
    /// <param name="signal">Input signal.</param>
    /// <returns>Power spectrogram [numFrames, numFreqs].</returns>
    /// <remarks>
    /// <para>
    /// <b>GPU Acceleration:</b> When GPU is available, this method uses hardware-accelerated
    /// STFT operations through IEngine for significantly faster processing.
    /// </para>
    /// </remarks>
    public Tensor<T> Power(Tensor<T> signal)
    {
        ComputeMagnitudeAndPhase(signal, out _, out _, out var power);
        return power;
    }

    /// <summary>
    /// Computes magnitude and phase spectrograms simultaneously.
    /// </summary>
    /// <param name="signal">Input signal.</param>
    /// <param name="magnitude">Output magnitude spectrogram.</param>
    /// <param name="phase">Output phase spectrogram in radians.</param>
    /// <remarks>
    /// <para>
    /// <b>GPU Acceleration:</b> This method uses IEngine.STFT directly for optimal
    /// GPU utilization, returning both magnitude and phase in a single pass.
    /// </para>
    /// </remarks>
    public void MagnitudeAndPhase(Tensor<T> signal, out Tensor<T> magnitude, out Tensor<T> phase)
    {
        ComputeMagnitudeAndPhase(signal, out magnitude, out phase, out _);
    }

    private void ComputeMagnitudeAndPhase(Tensor<T> signal, out Tensor<T> magnitude, out Tensor<T> phase, out Tensor<T> power)
    {
        // Try GPU-accelerated path first
        if (_windowTensor != null && Engine.SupportsGpu)
        {
            try
            {
                Engine.STFT(signal, _nFft, _hopLength, _windowTensor, _center, out var gpuMagnitude, out var gpuPhase);
                if (gpuMagnitude.Shape.Length > 0 && gpuMagnitude.Shape[^1] == NumFrequencyBins)
                {
                    magnitude = gpuMagnitude;
                    phase = gpuPhase;
                    power = Engine.TensorSquare(gpuMagnitude);
                    return;
                }
            }
            catch
            {
                // Fall back to engine tensor DFT
            }
        }

        if (signal.Rank >= 2)
        {
            int batchSize = signal.Shape[0];
            int sigLen = signal.Length / batchSize;
            var flat = Engine.Reshape(signal, new[] { batchSize, sigLen });
            var mags = new Tensor<T>[batchSize];
            var phases = new Tensor<T>[batchSize];
            var powers = new Tensor<T>[batchSize];
            for (int b = 0; b < batchSize; b++)
            {
                var row = Engine.Reshape(Engine.TensorSlice(flat, new[] { b, 0 }, new[] { 1, sigLen }), new[] { sigLen });
                ComputeMagnitudeAndPhase(row, out mags[b], out phases[b], out powers[b]);
            }
            magnitude = Engine.TensorStack(mags, 0);
            phase = Engine.TensorStack(phases, 0);
            power = Engine.TensorStack(powers, 0);
            return;
        }

        int length = signal.Length;
        int pad = _center ? _nFft / 2 : 0;
        int paddedLength = length + 2 * pad;
        int numFrames = 1 + (paddedLength - _nFft) / _hopLength;

        if (numFrames <= 0)
        {
            var complex = Forward(signal);
            magnitude = ComputeMagnitude(complex);
            phase = ExtractPhase(complex);
            power = Engine.TensorSquare(magnitude);
            return;
        }

        var indices = new int[numFrames * _nFft];
        bool needsZeroSlot = false;
        int idx = 0;
        for (int f = 0; f < numFrames; f++)
        {
            for (int i = 0; i < _nFft; i++)
            {
                int pos = f * _hopLength + i;
                int sourceIdx = pos - pad;
                if (sourceIdx < 0)
                {
                    sourceIdx = _padMode switch
                    {
                        // True reflection, x[pad - pos] (numpy 'reflect'), without repeating x[0].
                        PaddingMode.Reflect => ReflectIndex(sourceIdx, length),
                        PaddingMode.Replicate => 0,
                        _ => -1
                    };
                }
                else if (sourceIdx >= length)
                {
                    sourceIdx = _padMode switch
                    {
                        PaddingMode.Reflect => ReflectIndex(sourceIdx, length),
                        PaddingMode.Replicate => Math.Max(0, length - 1),
                        _ => -1
                    };
                }

                if (sourceIdx < 0 || sourceIdx >= length)
                {
                    indices[idx++] = length;
                    needsZeroSlot = true;
                }
                else
                {
                    indices[idx++] = sourceIdx;
                }
            }
        }

        var flatSignal = Engine.Reshape(signal, new[] { length });
        if (needsZeroSlot)
        {
            Tensor<T> zeroSlot;
            using (AiDotNet.Tensors.Engines.Compilation.GraphMode.SuspendRecording())
            {
                zeroSlot = new Tensor<T>(new[] { 1 });
            }
            flatSignal = Engine.TensorConcatenate(new[] { flatSignal, zeroSlot }, 0);
        }

        Tensor<int> indexTensor;
        using (AiDotNet.Tensors.Engines.Compilation.GraphMode.SuspendRecording())
        {
            indexTensor = new Tensor<int>(indices, new[] { indices.Length });
        }

        var framed = Engine.Reshape(
            Engine.TensorIndexSelect(flatSignal, indexTensor, 0),
            new[] { numFrames, _nFft });

        var window = Engine.Reshape(WindowTensorOrDefault(), new[] { 1, _nFft });
        var windowed = Engine.TensorMultiply(framed, window);

        var (dftReal, dftImag) = GetDftBasis();
        var real = Engine.TensorMatMul(windowed, dftReal);
        var imag = Engine.TensorMatMul(windowed, dftImag);

        var rawPower = Engine.TensorAdd(Engine.TensorSquare(real), Engine.TensorSquare(imag));
        magnitude = Engine.TensorSqrt(rawPower);
        power = Engine.TensorSquare(magnitude);
        phase = Engine.TensorAtan2(imag, real);
    }

    /// <summary>
    /// Computes magnitude from complex spectrogram.
    /// </summary>
    private static Tensor<T> ComputeMagnitude(Tensor<Complex<T>> complex)
    {
        var magnitude = new Tensor<T>(complex._shape);

        for (int i = 0; i < complex.Data.Length; i++)
        {
            magnitude.Data.Span[i] = complex.Data.Span[i].Magnitude;
        }

        return magnitude;
    }

    /// <summary>
    /// Extracts phase from complex spectrogram.
    /// </summary>
    /// <param name="complex">Complex spectrogram.</param>
    /// <returns>Phase tensor in radians.</returns>
    public static Tensor<T> ExtractPhase(Tensor<Complex<T>> complex)
    {
        var phase = new Tensor<T>(complex._shape);

        for (int i = 0; i < complex.Data.Length; i++)
        {
            phase.Data.Span[i] = complex.Data.Span[i].Phase;
        }

        return phase;
    }

    /// <summary>
    /// Creates complex spectrogram from magnitude and phase.
    /// </summary>
    /// <param name="magnitude">Magnitude tensor.</param>
    /// <param name="phase">Phase tensor in radians.</param>
    /// <returns>Complex spectrogram.</returns>
    public static Tensor<Complex<T>> PolarToComplex(Tensor<T> magnitude, Tensor<T> phase)
    {
        if (!magnitude._shape.SequenceEqual(phase._shape))
            throw new ArgumentException("Magnitude and phase must have the same shape.");

        var complex = new Tensor<Complex<T>>(magnitude._shape);

        for (int i = 0; i < magnitude.Data.Length; i++)
        {
            complex.Data.Span[i] = Complex<T>.FromPolarCoordinates(magnitude.Data.Span[i], phase.Data.Span[i]);
        }

        return complex;
    }

    /// <summary>
    /// Reconstructs audio signal from magnitude and phase spectrograms.
    /// </summary>
    /// <param name="magnitude">Magnitude spectrogram.</param>
    /// <param name="phase">Phase spectrogram in radians.</param>
    /// <param name="length">Expected output length (optional).</param>
    /// <returns>Reconstructed audio signal.</returns>
    /// <remarks>
    /// <para>
    /// <b>GPU Acceleration:</b> This method uses IEngine.ISTFT for hardware-accelerated
    /// audio reconstruction when GPU is available.
    /// </para>
    /// </remarks>
    public Tensor<T> InverseFromMagnitudeAndPhase(Tensor<T> magnitude, Tensor<T> phase, int? length = null)
    {
        // Try GPU-accelerated path first
        if (_windowTensor != null && Engine.SupportsGpu)
        {
            try
            {
                return Engine.ISTFT(magnitude, phase, _nFft, _hopLength, _windowTensor, _center, length);
            }
            catch
            {
                // Fall back to CPU implementation on any error
            }
        }

        // CPU fallback - convert to complex and use standard Inverse
        var complex = PolarToComplex(magnitude, phase);
        return Inverse(complex, length);
    }

    /// <summary>
    /// Pads a signal according to the specified mode.
    /// </summary>
    private static T[] PadSignal(T[] signal, int padBefore, int padAfter, PaddingMode mode)
    {
        int newLength = signal.Length + padBefore + padAfter;
        var padded = new T[newLength];

        // Copy original signal
        Array.Copy(signal, 0, padded, padBefore, signal.Length);

        // Pad before
        for (int i = 0; i < padBefore; i++)
        {
            int sourceIdx = mode switch
            {
                // x[padBefore - i]: x[P], ..., x[1] ahead of x[0], numpy.pad(mode='reflect') and librosa/torch.stft's
                // reflect padding. padBefore - 1 - i repeated the edge sample (numpy's 'symmetric' mode).
                PaddingMode.Reflect => ReflectIndex(padBefore - i, signal.Length),
                PaddingMode.Replicate => 0,
                PaddingMode.Zero => -1,
                _ => -1
            };

            padded[i] = sourceIdx >= 0 && sourceIdx < signal.Length
                ? signal[sourceIdx]
                : NumOps.Zero;
        }

        // Pad after
        for (int i = 0; i < padAfter; i++)
        {
            int sourceIdx = mode switch
            {
                PaddingMode.Reflect => ReflectIndex(signal.Length + i, signal.Length),
                PaddingMode.Replicate => signal.Length - 1,
                PaddingMode.Zero => -1,
                _ => -1
            };

            padded[padBefore + signal.Length + i] = sourceIdx >= 0 && sourceIdx < signal.Length
                ? signal[sourceIdx]
                : NumOps.Zero;
        }

        return padded;
    }

    /// <summary>
    /// Calculates the number of frames for a given signal length.
    /// </summary>
    /// <param name="signalLength">Length of the input signal.</param>
    /// <returns>Number of STFT frames.</returns>
    public int CalculateNumFrames(int signalLength)
    {
        int padLength = _center ? _nFft / 2 : 0;
        int paddedLength = signalLength + 2 * padLength;
        return 1 + (paddedLength - _nFft) / _hopLength;
    }

    /// <summary>
    /// Calculates signal length from number of frames.
    /// </summary>
    /// <param name="numFrames">Number of STFT frames.</param>
    /// <returns>Approximate signal length.</returns>
    public int CalculateSignalLength(int numFrames)
    {
        int length = _nFft + (numFrames - 1) * _hopLength;
        if (_center)
        {
            length -= _nFft;
        }
        return length;
    }

    /// <summary>
    /// Computes the reflected index for padding, handling short signals safely.
    /// </summary>
    /// <param name="idx">The virtual index (can be negative or >= length).</param>
    /// <param name="length">The length of the original signal.</param>
    /// <returns>A valid index within [0, length-1], or -1 if length &lt;= 1.</returns>
    private static int ReflectIndex(int idx, int length)
    {
        if (length <= 1)
        {
            // For signals of length 0 or 1, reflection is not meaningful
            return length == 1 ? 0 : -1;
        }

        // Normalize idx to handle arbitrary offsets
        // Reflection period is 2*(length-1)
        int period = 2 * (length - 1);
        idx = idx % period;
        if (idx < 0)
        {
            idx += period;
        }

        // Map to the reflected range [0, length-1]
        if (idx >= length)
        {
            idx = period - idx;
        }

        return idx;
    }
}

/// <summary>
/// Padding mode for STFT centering.
/// </summary>
public enum PaddingMode
{
    /// <summary>
    /// Reflect padding (numpy.pad mode='reflect', librosa and torch.stft): abcde -> dcb|abcde|dcb. The edge sample is
    /// not repeated.
    /// </summary>
    Reflect,

    /// <summary>
    /// Replicate padding: abcde -> aaaaa|abcde|eeeee
    /// </summary>
    Replicate,

    /// <summary>
    /// Zero padding: abcde -> 00000|abcde|00000
    /// </summary>
    Zero
}
