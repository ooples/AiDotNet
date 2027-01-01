namespace AiDotNet.Audio.Features;

/// <summary>
/// torchaudio's MFCCs with <c>log_mels=True</c>, which NVIDIA NeMo's <c>AudioToMFCCPreprocessor</c> uses: a periodic Hann window
/// centered in the FFT, the power spectrum through unnormalized HTK mel filters, <c>log(x + 1e-6)</c> and an orthonormal DCT.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
internal sealed class TorchMfccFrontEnd<T>
{
    private const double LogGuard = 1e-6;

    private static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();
    private readonly int _fftSize;
    private readonly int _hopLength;
    private readonly int _coefficients;
    private readonly Tensor<T> _window;
    private readonly Tensor<T> _filterbank;   // [bins, mels]
    private readonly Tensor<T> _cosines;      // [mels, coefficients]

    /// <summary>Initializes the front end.</summary>
    /// <param name="sampleRate">Samples per second.</param>
    /// <param name="fftSize">FFT size.</param>
    /// <param name="windowLength">Window in samples, at most <paramref name="fftSize"/>.</param>
    /// <param name="hopLength">Samples between frames.</param>
    /// <param name="numMels">Mel bands.</param>
    /// <param name="coefficients">Coefficients kept, at most <paramref name="numMels"/>.</param>
    public TorchMfccFrontEnd(int sampleRate, int fftSize, int windowLength, int hopLength, int numMels, int coefficients)
    {
        if (fftSize <= 1) throw new ArgumentOutOfRangeException(nameof(fftSize), fftSize, "The FFT size must exceed 1.");
        if (windowLength <= 0 || windowLength > fftSize)
            throw new ArgumentOutOfRangeException(nameof(windowLength), windowLength, "The window must fit in the FFT.");
        if (hopLength <= 0) throw new ArgumentOutOfRangeException(nameof(hopLength), hopLength, "The hop length must be positive.");
        if (coefficients <= 0 || coefficients > numMels)
            throw new ArgumentOutOfRangeException(nameof(coefficients), coefficients, "There can be as many coefficients as mel bands.");
        _fftSize = fftSize;
        _hopLength = hopLength;
        _coefficients = coefficients;

        var weights = MelFilterbanks.Htk(sampleRate, fftSize, numMels, 0, Math.Floor(sampleRate / 2.0));
        int bins = (fftSize / 2) + 1;
        var filters = new double[bins * numMels];
        for (int k = 0; k < bins; k++)
            for (int m = 0; m < numMels; m++) filters[(k * numMels) + m] = weights[m, k];
        var window = new double[fftSize];
        for (int i = 0; i < windowLength; i++)
            window[((fftSize - windowLength) / 2) + i] = 0.5 - (0.5 * Math.Cos(2.0 * Math.PI * i / windowLength));
        var cosines = new double[numMels * coefficients];
        for (int m = 0; m < numMels; m++)
            for (int c = 0; c < coefficients; c++)
                cosines[(m * coefficients) + c] = Math.Sqrt((c == 0 ? 1.0 : 2.0) / numMels) * Math.Cos(Math.PI / numMels * (m + 0.5) * c);

        // Kept for the front end's lifetime: built outside any caller's TensorArena.
        using var noArena = AiDotNet.Tensors.Helpers.TensorArena.Suspend();
        _window = ArenaOwnership.Owned(new Tensor<double>(window, new[] { fftSize }).Cast<T>());
        _filterbank = ArenaOwnership.Owned(new Tensor<double>(filters, new[] { bins, numMels }).Cast<T>());
        _cosines = ArenaOwnership.Owned(new Tensor<double>(cosines, new[] { numMels, coefficients }).Cast<T>());
    }

    /// <summary>
    /// The features of one recording, <c>[1, coefficients, 1 + samples / hop]</c>. Silence fills up one that is too short to be mirrored at its ends.
    /// </summary>
    public Tensor<T> Extract(IEngine engine, Tensor<T> audio)
    {
        if (audio is null) throw new ArgumentNullException(nameof(audio));
        if (audio.Length == 0) throw new ArgumentException("The recording is empty.", nameof(audio));
        var x = engine.Reshape(audio, new[] { 1, audio.Length });
        int least = (_fftSize / 2) + 1;
        if (audio.Length < least) x = engine.TensorConstantPad(x, new[] { 0, least - audio.Length }, NumOps.Zero);

        engine.STFT(x, _fftSize, _hopLength, _window, center: true, out var magnitude, out _);
        int bins = (_fftSize / 2) + 1, frames = magnitude.Length / bins;
        if (!AiDotNet.Tensors.Engines.Compilation.GraphMode.IsActive && (typeof(T) == typeof(float) || typeof(T) == typeof(double)))
        {
            var powerFast = new Tensor<T>(new[] { frames, bins });
            if (typeof(T) == typeof(float))
            {
                var mSpan = ((Tensor<float>)(object)magnitude).Data.Span;
                var pSpan = ((Tensor<float>)(object)powerFast).Data.Span;
                for (int b = 0; b < bins; b++)
                {
                    int srcRow = b * frames;
                    for (int f = 0; f < frames; f++)
                    {
                        float v = mSpan[srcRow + f];
                        pSpan[f * bins + b] = v * v;
                    }
                }
            }
            else
            {
                var mSpan = ((Tensor<double>)(object)magnitude).Data.Span;
                var pSpan = ((Tensor<double>)(object)powerFast).Data.Span;
                for (int b = 0; b < bins; b++)
                {
                    int srcRow = b * frames;
                    for (int f = 0; f < frames; f++)
                    {
                        double v = mSpan[srcRow + f];
                        pSpan[f * bins + b] = v * v;
                    }
                }
            }

            var melFast = engine.TensorMatMul(powerFast, _filterbank);
            if (typeof(T) == typeof(float))
            {
                const float logGuardF = (float)LogGuard;
                var melSpan = ((Tensor<float>)(object)melFast).Data.Span;
                for (int i = 0; i < melSpan.Length; i++)
                    melSpan[i] = (float)Math.Log(melSpan[i] + logGuardF);
            }
            else
            {
                var melSpan = ((Tensor<double>)(object)melFast).Data.Span;
                for (int i = 0; i < melSpan.Length; i++)
                    melSpan[i] = Math.Log(melSpan[i] + LogGuard);
            }

            var mfccFast = engine.TensorMatMul(melFast, _cosines);
            var outFast = new Tensor<T>(new[] { 1, _coefficients, frames });
            if (typeof(T) == typeof(float))
            {
                var sSpan = ((Tensor<float>)(object)mfccFast).Data.Span;
                var dSpan = ((Tensor<float>)(object)outFast).Data.Span;
                for (int c = 0; c < _coefficients; c++)
                {
                    int dstRow = c * frames;
                    for (int f = 0; f < frames; f++)
                        dSpan[dstRow + f] = sSpan[f * _coefficients + c];
                }
            }
            else
            {
                var sSpan = ((Tensor<double>)(object)mfccFast).Data.Span;
                var dSpan = ((Tensor<double>)(object)outFast).Data.Span;
                for (int c = 0; c < _coefficients; c++)
                {
                    int dstRow = c * frames;
                    for (int f = 0; f < frames; f++)
                        dSpan[dstRow + f] = sSpan[f * _coefficients + c];
                }
            }
            return outFast;
        }

        var power = engine.TensorTranspose(engine.Reshape(engine.TensorMultiply(magnitude, magnitude), new[] { bins, frames }));
        var mel = engine.TensorLog(engine.TensorAddScalar(engine.TensorMatMul(power, _filterbank), NumOps.FromDouble(LogGuard)));
        return engine.Reshape(engine.TensorTranspose(engine.TensorMatMul(mel, _cosines)), new[] { 1, _coefficients, frames });
    }
}
