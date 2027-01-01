namespace AiDotNet.Audio.Features;

/// <summary>
/// NVIDIA NeMo's log-mel features (<c>FilterbankFeatures</c> as its speaker and speech models configure it): 0.97
/// pre-emphasis, a symmetric Hann window centered in the FFT, the power spectrum through librosa's Slaney filterbank,
/// <c>log(x + 2^-24)</c>, and each band scaled to zero mean and unit variance over the recording.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
internal sealed class NeMoLogMelFrontEnd<T>
{
    private const double PreEmphasis = 0.97;
    private const double LogGuard = 1.0 / (1 << 24);
    private const double DeviationGuard = 1e-5;

    private static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();
    private readonly int _fftSize;
    private readonly int _hopLength;
    private readonly int _numMels;
    private readonly Tensor<T> _window;
    private readonly Tensor<T> _filterbank;   // [bins, mels]

    /// <summary>Initializes the front end.</summary>
    /// <param name="sampleRate">Samples per second.</param>
    /// <param name="fftSize">FFT size.</param>
    /// <param name="windowLength">Window in samples, at most <paramref name="fftSize"/>.</param>
    /// <param name="hopLength">Samples between frames.</param>
    /// <param name="numMels">Mel bands.</param>
    public NeMoLogMelFrontEnd(int sampleRate, int fftSize, int windowLength, int hopLength, int numMels)
    {
        if (fftSize <= 1) throw new ArgumentOutOfRangeException(nameof(fftSize), fftSize, "The FFT size must exceed 1.");
        if (windowLength <= 1 || windowLength > fftSize)
            throw new ArgumentOutOfRangeException(nameof(windowLength), windowLength, "The window must fit in the FFT.");
        if (hopLength <= 0) throw new ArgumentOutOfRangeException(nameof(hopLength), hopLength, "The hop length must be positive.");
        _fftSize = fftSize;
        _hopLength = hopLength;
        _numMels = numMels;

        var weights = MelFilterbanks.Slaney(sampleRate, fftSize, numMels, 0, sampleRate / 2.0);
        int bins = (fftSize / 2) + 1;
        var filters = new double[bins * numMels];
        for (int k = 0; k < bins; k++)
            for (int m = 0; m < numMels; m++) filters[(k * numMels) + m] = weights[m, k];
        var window = new double[fftSize];
        int left = (fftSize - windowLength) / 2;
        for (int i = 0; i < windowLength; i++)
            window[left + i] = 0.5 - (0.5 * Math.Cos(2.0 * Math.PI * i / (windowLength - 1)));

        // Kept for the front end's lifetime: built outside any caller's TensorArena.
        using var noArena = AiDotNet.Tensors.Helpers.TensorArena.Suspend();
        _window = ArenaOwnership.Owned(new Tensor<double>(window, new[] { fftSize }).Cast<T>());
        _filterbank = ArenaOwnership.Owned(new Tensor<double>(filters, new[] { bins, numMels }).Cast<T>());
    }

    /// <summary>The features of <c>[samples]</c> or <c>[batch, samples]</c>, each recording on its own: <c>[batch, mels, 1 + samples / hop]</c>.</summary>
    public Tensor<T> Extract(IEngine engine, Tensor<T> audio)
    {
        if (audio is null) throw new ArgumentNullException(nameof(audio));
        if (audio.Rank == 2 && audio.Shape[0] > 1)
        {
            return engine.TensorConcatenate(Enumerable.Range(0, audio.Shape[0]).Select(row => Extract(
                engine, engine.TensorSlice(audio, new[] { row, 0 }, new[] { 1, audio.Shape[1] }))).ToArray(), 0);
        }

        int samples = audio.Length;
        if (samples <= _fftSize / 2)
            throw new ArgumentException($"The recording needs more than {_fftSize / 2} samples, got {samples}.", nameof(audio));

        if (!AiDotNet.Tensors.Engines.Compilation.GraphMode.IsActive && (typeof(T) == typeof(float) || typeof(T) == typeof(double)))
        {
            var xFast = new Tensor<T>(new[] { 1, samples });
            if (typeof(T) == typeof(float))
            {
                var src = ((Tensor<float>)(object)audio).Data.Span;
                var dst = ((Tensor<float>)(object)xFast).Data.Span;
                const float preEmphF = (float)PreEmphasis;
                dst[0] = src[0];
                for (int i = 1; i < samples; i++)
                    dst[i] = src[i] - preEmphF * src[i - 1];
            }
            else
            {
                var src = ((Tensor<double>)(object)audio).Data.Span;
                var dst = ((Tensor<double>)(object)xFast).Data.Span;
                dst[0] = src[0];
                for (int i = 1; i < samples; i++)
                    dst[i] = src[i] - PreEmphasis * src[i - 1];
            }

            engine.STFT(xFast, _fftSize, _hopLength, _window, center: true, out var magFast, out _);
            int binsFast = (_fftSize / 2) + 1, framesFast = magFast.Length / binsFast;
            var powerFast = new Tensor<T>(new[] { framesFast, binsFast });
            if (typeof(T) == typeof(float))
            {
                var mSpan = ((Tensor<float>)(object)magFast).Data.Span;
                var pSpan = ((Tensor<float>)(object)powerFast).Data.Span;
                for (int b = 0; b < binsFast; b++)
                {
                    int srcRow = b * framesFast;
                    for (int f = 0; f < framesFast; f++)
                    {
                        float v = mSpan[srcRow + f];
                        pSpan[f * binsFast + b] = v * v;
                    }
                }
            }
            else
            {
                var mSpan = ((Tensor<double>)(object)magFast).Data.Span;
                var pSpan = ((Tensor<double>)(object)powerFast).Data.Span;
                for (int b = 0; b < binsFast; b++)
                {
                    int srcRow = b * framesFast;
                    for (int f = 0; f < framesFast; f++)
                    {
                        double v = mSpan[srcRow + f];
                        pSpan[f * binsFast + b] = v * v;
                    }
                }
            }

            var melFast = engine.TensorMatMul(powerFast, _filterbank);
            var outFast = new Tensor<T>(new[] { 1, _numMels, framesFast });
            double invDenom = 1.0 / Math.Max(1, framesFast - 1);
            if (typeof(T) == typeof(float))
            {
                var melSpan = ((Tensor<float>)(object)melFast).Data.Span;
                var oSpan = ((Tensor<float>)(object)outFast).Data.Span;
                const float logGuardF = (float)LogGuard;
                const float devGuardF = (float)DeviationGuard;
                for (int i = 0; i < melSpan.Length; i++)
                    melSpan[i] = (float)Math.Log(melSpan[i] + logGuardF);
                for (int m = 0; m < _numMels; m++)
                {
                    double sum = 0.0;
                    for (int f = 0; f < framesFast; f++)
                        sum += melSpan[f * _numMels + m];
                    float mean = (float)(sum / framesFast);
                    double varSum = 0.0;
                    for (int f = 0; f < framesFast; f++)
                    {
                        float d = melSpan[f * _numMels + m] - mean;
                        varSum += (double)d * d;
                    }
                    float invStd = 1.0f / ((float)Math.Sqrt(varSum * invDenom) + devGuardF);
                    int dstRow = m * framesFast;
                    for (int f = 0; f < framesFast; f++)
                        oSpan[dstRow + f] = (melSpan[f * _numMels + m] - mean) * invStd;
                }
            }
            else
            {
                var melSpan = ((Tensor<double>)(object)melFast).Data.Span;
                var oSpan = ((Tensor<double>)(object)outFast).Data.Span;
                for (int i = 0; i < melSpan.Length; i++)
                    melSpan[i] = Math.Log(melSpan[i] + LogGuard);
                for (int m = 0; m < _numMels; m++)
                {
                    double sum = 0.0;
                    for (int f = 0; f < framesFast; f++)
                        sum += melSpan[f * _numMels + m];
                    double mean = sum / framesFast;
                    double varSum = 0.0;
                    for (int f = 0; f < framesFast; f++)
                    {
                        double d = melSpan[f * _numMels + m] - mean;
                        varSum += d * d;
                    }
                    double invStd = 1.0 / (Math.Sqrt(varSum * invDenom) + DeviationGuard);
                    int dstRow = m * framesFast;
                    for (int f = 0; f < framesFast; f++)
                        oSpan[dstRow + f] = (melSpan[f * _numMels + m] - mean) * invStd;
                }
            }
            return outFast;
        }

        var x = engine.Reshape(audio, new[] { 1, samples });
        var first = engine.TensorSlice(x, new[] { 0, 0 }, new[] { 1, 1 });
        var emphasized = engine.TensorSubtract(
            engine.TensorSlice(x, new[] { 0, 1 }, new[] { 1, samples - 1 }),
            engine.TensorMultiplyScalar(engine.TensorSlice(x, new[] { 0, 0 }, new[] { 1, samples - 1 }), NumOps.FromDouble(PreEmphasis)));
        x = engine.TensorConcatenate(new[] { first, emphasized }, 1);

        engine.STFT(x, _fftSize, _hopLength, _window, center: true, out var magnitude, out _);
        int bins = (_fftSize / 2) + 1, frames = magnitude.Length / bins;
        var power = engine.TensorTranspose(engine.Reshape(engine.TensorMultiply(magnitude, magnitude), new[] { bins, frames }));
        var mel = engine.TensorLog(engine.TensorAddScalar(engine.TensorMatMul(power, _filterbank), NumOps.FromDouble(LogGuard)));

        var all = new[] { frames, _numMels };
        var centered = engine.TensorSubtract(mel, engine.TensorBroadcastTo(engine.ReduceMean(mel, new[] { 0 }, keepDims: true), all));
        // torch.std divides by frames - 1; a lone frame is all zeros after centering.
        var variance = engine.TensorMultiplyScalar(
            engine.ReduceSum(engine.TensorMultiply(centered, centered), new[] { 0 }, keepDims: true),
            NumOps.FromDouble(1.0 / Math.Max(1, frames - 1)));
        var deviation = engine.TensorAddScalar(engine.TensorSqrt(variance), NumOps.FromDouble(DeviationGuard));
        var scaled = engine.TensorDivide(centered, engine.TensorBroadcastTo(deviation, all));
        return engine.Reshape(engine.TensorTranspose(scaled), new[] { 1, _numMels, frames });
    }
}
