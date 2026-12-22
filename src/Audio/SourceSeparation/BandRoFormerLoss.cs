using AiDotNet.LossFunctions;

namespace AiDotNet.Audio.SourceSeparation;

/// <summary>
/// The band-split RoFormers' loss (Lu et al. 2023): the mean absolute error of the separated recordings plus that of their
/// complex spectrograms at several window lengths.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>Predictions and targets are complex spectrograms <c>[B, 2 x rows, F, T]</c>. The inverse transform is linear, so
/// the recordings' error is the inverse transform of the spectrograms' difference.</para>
/// <para><b>For Beginners:</b> The model is graded on how the separated sound itself differs from the real one, and on how
/// its pitches differ when looked at both closely in time and closely in frequency.</para>
/// </remarks>
internal sealed class BandRoFormerLoss<T> : LossFunctionBase<T>
{
    private readonly int _fft;
    private readonly int _hop;
    private readonly int[] _windows;
    private readonly int _resolutionHop;
    private readonly Lazy<Tensor<T>> _synthesis;
    private readonly Lazy<Tensor<T>>[] _analyses;

    /// <summary>Initializes the loss.</summary>
    /// <param name="fft">Length of the spectrograms' transform.</param>
    /// <param name="hop">Samples between the spectrograms' frames.</param>
    /// <param name="windows">Window lengths the recordings are compared at.</param>
    /// <param name="resolutionHop">Samples between those windows.</param>
    internal BandRoFormerLoss(int fft, int hop, int[] windows, int resolutionHop)
    {
        if (fft <= 1) throw new ArgumentOutOfRangeException(nameof(fft));
        if (hop <= 0 || hop > fft) throw new ArgumentOutOfRangeException(nameof(hop));
        if (windows is null || windows.Any(w => w <= 1)) throw new ArgumentException("Every window needs more than one sample.", nameof(windows));
        if (resolutionHop <= 0) throw new ArgumentOutOfRangeException(nameof(resolutionHop));
        _fft = fft;
        _hop = hop;
        _windows = (int[])windows.Clone();
        _resolutionHop = resolutionHop;
        _synthesis = new Lazy<Tensor<T>>(() => Synthesis(fft));
        _analyses = _windows.Select(w => new Lazy<Tensor<T>>(() => Analysis(w, Math.Max(w, fft)))).ToArray();
    }

    /// <inheritdoc />
    /// <remarks>Vectors do not say how many frames they hold, so there are no recordings to compare: this is the mean absolute
    /// error of the spectrograms alone.</remarks>
    public override T CalculateLoss(Vector<T> predicted, Vector<T> actual)
    {
        ValidateVectorLengths(predicted, actual);
        using var _ = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        var shape = new[] { predicted.Length };
        return Mean(Engine.TensorAbs(Engine.TensorSubtract(new Tensor<T>(shape, predicted), new Tensor<T>(shape, actual)))).ToArray()[0];
    }

    /// <inheritdoc />
    public override Tensor<T> ComputeTapeLoss(Tensor<T> predicted, Tensor<T> target)
    {
        if (predicted is null) throw new ArgumentNullException(nameof(predicted));
        if (target is null) throw new ArgumentNullException(nameof(target));
        int bins = (_fft / 2) + 1;
        if (predicted.Rank < 3 || predicted.Length == 0 || predicted.Length != target.Length || predicted.Shape[predicted.Rank - 2] != bins
            || predicted.Length / predicted.Shape[predicted.Rank - 1] % (2 * bins) != 0)
            throw new ArgumentException($"Expected predictions and targets [batch, 2 x rows, {bins}, time], got [{string.Join(",", predicted.Shape.ToArray())}] and [{string.Join(",", target.Shape.ToArray())}].", nameof(target));
        int frames = predicted.Shape[predicted.Rank - 1], rows = predicted.Length / (2 * bins * frames);
        var error = Engine.TensorSubtract(predicted, Engine.Reshape(target, predicted.Shape.ToArray()));
        // One frame has no samples between frames, so it has no recording: only its spectrum can be compared.
        if (frames == 1) return Mean(Engine.TensorAbs(error));

        var signal = Recording(Engine.Reshape(error, new[] { rows, 2 * bins, frames }));
        var loss = Mean(Engine.TensorAbs(signal));
        for (int i = 0; i < _windows.Length; i++)
        {
            int window = _windows[i], samples = signal.Shape[2];
            // The transform is centered and mirrors the ends. The window sits in the middle of a transform that is longer.
            int around = window / 2;
            var padded = samples > around ? Mirror(signal, around) : Engine.TensorConstantPad(signal, new[] { around, around }, NumOps.Zero);
            var spectrum = Engine.Conv1D(padded, _analyses[i].Value, _resolutionHop, 0, 1);
            int count = spectrum.Shape[1] / 2;
            Tensor<T> Part(int start) => Engine.TensorSquare(Engine.TensorSlice(spectrum, new[] { 0, start, 0 }, new[] { rows, count, spectrum.Shape[2] }));
            // The floor keeps the gradient finite where a frequency is matched exactly.
            var magnitude = Engine.TensorSqrt(Engine.TensorAddScalar(Engine.TensorAdd(Part(0), Part(count)), NumOps.FromDouble(1e-16)));
            loss = Engine.TensorAdd(loss, Mean(magnitude));
        }

        return loss;
    }

    private Tensor<T> Mean(Tensor<T> x) => Engine.ReduceMean(Engine.Reshape(x, new[] { x.Length }), new[] { 0 }, keepDims: false);

    /// <summary>The inverse transform of <c>[rows, 2 x bins, frames]</c> with the real and imaginary parts of a row next to
    /// each other: <c>[rows, 1, hop x (frames - 1)]</c>.</summary>
    private Tensor<T> Recording(Tensor<T> spectra)
    {
        int frames = spectra.Shape[2], samples = _hop * (frames - 1);
        var all = Engine.TensorConvTranspose1D(spectra, _synthesis.Value, _hop, 0, 0);
        var window = Hann(_fft);
        var envelope = new double[samples];
        for (int t = 0; t < frames; t++)
            for (int n = 0; n < _fft; n++)
            {
                int at = (t * _hop) + n - (_fft / 2);
                if (at >= 0 && at < samples) envelope[at] += window[n] * window[n];
            }

        for (int n = 0; n < samples; n++) envelope[n] = 1 / Math.Max(envelope[n], 1e-11);
        var shape = new[] { spectra.Shape[0], 1, samples };
        return Engine.TensorMultiply(Engine.TensorSlice(all, new[] { 0, 0, _fft / 2 }, shape),
            Engine.TensorBroadcastTo(new Tensor<double>(envelope, new[] { 1, 1, samples }).Cast<T>(), shape));
    }

    private Tensor<T> Mirror(Tensor<T> x, int around)
    {
        int samples = x.Shape[2];
        var picks = new int[samples + (2 * around)];
        for (int i = 0; i < picks.Length; i++)
        {
            int at = Math.Abs(i - around);
            picks[i] = at < samples ? at : (2 * (samples - 1)) - at;
        }

        return Engine.TensorIndexSelect(x, new Tensor<int>(new[] { picks.Length }, new Vector<int>(picks)), 2);
    }

    private static double[] Hann(int length)
        => Enumerable.Range(0, length).Select(n => 0.5 - (0.5 * Math.Cos(2 * Math.PI * n / length))).ToArray();

    /// <summary>What each real and imaginary part adds to a windowed frame: <c>[2 x bins, 1, length]</c>.</summary>
    private static Tensor<T> Synthesis(int length)
    {
        int bins = (length / 2) + 1;
        var window = Hann(length);
        var kernel = new double[2 * bins * length];
        for (int k = 0; k < bins; k++)
        {
            double weight = (k == 0 || 2 * k == length ? 1.0 : 2.0) / length;
            for (int n = 0; n < length; n++)
            {
                double angle = 2 * Math.PI * ((long)k * n % length) / length;
                kernel[(k * length) + n] = weight * window[n] * Math.Cos(angle);
                kernel[((bins + k) * length) + n] = -weight * window[n] * Math.Sin(angle);
            }
        }

        return new Tensor<double>(kernel, new[] { 2 * bins, 1, length }).Cast<T>();
    }

    /// <summary>A windowed transform as a convolution, <c>[2 x bins, 1, window]</c>. Magnitudes do not depend on where in
    /// the transform the window sits.</summary>
    private static Tensor<T> Analysis(int window, int length)
    {
        int bins = (length / 2) + 1;
        var hann = Hann(window);
        var kernel = new double[2 * bins * window];
        for (int k = 0; k < bins; k++)
            for (int n = 0; n < window; n++)
            {
                double angle = 2 * Math.PI * ((long)k * n % length) / length;
                kernel[(k * window) + n] = hann[n] * Math.Cos(angle);
                kernel[((bins + k) * window) + n] = -hann[n] * Math.Sin(angle);
            }

        return new Tensor<double>(kernel, new[] { 2 * bins, 1, window }).Cast<T>();
    }
}
