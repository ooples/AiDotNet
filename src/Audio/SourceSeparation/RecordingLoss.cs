using AiDotNet.LossFunctions;

namespace AiDotNet.Audio.SourceSeparation;

/// <summary>A loss that rebuilds recordings from complex spectrograms <c>[B, 2 x rows, F, T]</c>, the real and imaginary parts
/// of a row next to each other, to compare them as sound.</summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
internal abstract class RecordingLoss<T> : LossFunctionBase<T>
{
    private readonly int _fft;
    private readonly int _hop;
    private readonly int _window;
    // The mean of the cosine window: 0.5 for Hann, 0.54 for Hamming.
    private readonly double _edge;
    // The first frame starts at the first sample and the window is a square root; otherwise frames are centered.
    private readonly bool _framed;
    private readonly Lazy<Tensor<T>> _synthesis;

    /// <summary>Initializes the loss.</summary>
    /// <param name="fft">Length of the spectrograms' transform.</param>
    /// <param name="hop">Samples between the spectrograms' frames.</param>
    /// <param name="window">Samples in the spectrograms' Hann window.</param>
    protected RecordingLoss(int fft, int hop, int window, bool hamming = false, bool framed = false)
    {
        if (fft <= 1) throw new ArgumentOutOfRangeException(nameof(fft));
        if (hop <= 0 || hop > fft) throw new ArgumentOutOfRangeException(nameof(hop));
        if (window <= 1 || window > fft) throw new ArgumentOutOfRangeException(nameof(window));
        _fft = fft;
        _hop = hop;
        _window = window;
        _edge = hamming ? 0.54 : 0.5;
        _framed = framed;
        _synthesis = new Lazy<Tensor<T>>(() => Synthesis(Window(window, fft, _edge, framed), fft));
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

    /// <summary>Checks a pair of spectrograms and returns them as <c>[rows, 2 x bins, frames]</c>.</summary>
    protected (Tensor<T> Predicted, Tensor<T> Target) Rows(Tensor<T> predicted, Tensor<T> target)
    {
        if (predicted is null) throw new ArgumentNullException(nameof(predicted));
        if (target is null) throw new ArgumentNullException(nameof(target));
        int bins = (_fft / 2) + 1;
        if (predicted.Rank < 3 || predicted.Length == 0 || predicted.Length != target.Length || predicted.Shape[predicted.Rank - 2] != bins
            || predicted.Length / predicted.Shape[predicted.Rank - 1] % (2 * bins) != 0)
            throw new ArgumentException($"Expected predictions and targets [batch, 2 x rows, {bins}, time], got [{string.Join(",", predicted.Shape.ToArray())}] and [{string.Join(",", target.Shape.ToArray())}].", nameof(target));
        int frames = predicted.Shape[predicted.Rank - 1];
        var rows = new[] { predicted.Length / (2 * bins * frames), 2 * bins, frames };
        return (Engine.Reshape(predicted, rows), Engine.Reshape(target, rows));
    }

    protected Tensor<T> Recording(Tensor<T> spectra)
    {
        int frames = spectra.Shape[2], before = _framed ? 0 : _fft / 2, samples = (_hop * (frames - 1)) + (_framed ? _fft : 0);
        var all = Engine.TensorConvTranspose1D(spectra, _synthesis.Value, _hop, 0, 0);
        var window = Window(_window, _fft, _edge, _framed);
        var envelope = new double[samples];
        for (int t = 0; t < frames; t++)
            for (int n = 0; n < _fft; n++)
            {
                int at = (t * _hop) + n - before;
                if (at >= 0 && at < samples) envelope[at] += window[n] * window[n];
            }

        for (int n = 0; n < samples; n++) envelope[n] = 1 / (_framed ? envelope[n] + 1e-8 : Math.Max(envelope[n], 1e-11));
        var shape = new[] { spectra.Shape[0], 1, samples };
        return Engine.TensorMultiply(Engine.TensorSlice(all, new[] { 0, 0, before }, shape),
            Engine.TensorBroadcastTo(new Tensor<double>(envelope, new[] { 1, 1, samples }).Cast<T>(), shape));
    }

    /// <summary>The real and imaginary parts of the centered transform of <c>[rows, 1, samples]</c>, which mirrors the ends:
    /// two tensors <c>[rows, bins, frames]</c>. A window sits in the middle of a transform that is longer.</summary>
    protected (Tensor<T> Real, Tensor<T> Imaginary) Transform(Tensor<T> signal, Tensor<T> analysis, int hop)
    {
        int rows = signal.Shape[0], around = analysis.Shape[2] / 2;
        var padded = signal.Shape[2] > around ? Mirror(signal, around) : Engine.TensorConstantPad(signal, new[] { around, around }, NumOps.Zero);
        var spectrum = Engine.Conv1D(padded, analysis, hop, 0, 1);
        var half = new[] { rows, spectrum.Shape[1] / 2, spectrum.Shape[2] };
        return (Engine.TensorSlice(spectrum, new[] { 0, 0, 0 }, half), Engine.TensorSlice(spectrum, new[] { 0, half[1], 0 }, half));
    }

    /// <summary>Squared magnitudes, with a floor that keeps the gradient of their roots finite where they vanish.</summary>
    protected Tensor<T> Power(Tensor<T> real, Tensor<T> imaginary, double floor)
        => Engine.TensorAddScalar(Engine.TensorAdd(Engine.TensorSquare(real), Engine.TensorSquare(imaginary)), NumOps.FromDouble(floor));

    protected Tensor<T> Mean(Tensor<T> x) => Engine.ReduceMean(Engine.Reshape(x, new[] { x.Length }), new[] { 0 }, keepDims: false);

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

    private static double[] Cosine(int length, double edge)
        => Enumerable.Range(0, length).Select(n => edge - ((1 - edge) * Math.Cos(2 * Math.PI * n / length))).ToArray();

    /// <summary>A Hann window in the middle of <paramref name="length"/> samples.</summary>
    private static double[] Window(int window, int length, double edge, bool root)
    {
        var padded = new double[length];
        (root ? Cosine(window, edge).Select(Math.Sqrt).ToArray() : Cosine(window, edge)).CopyTo(padded, (length - window) / 2);
        return padded;
    }

    /// <summary>What each real and imaginary part adds to a windowed frame: <c>[2 x bins, 1, length]</c>.</summary>
    private static Tensor<T> Synthesis(double[] window, int length)
    {
        int bins = (length / 2) + 1;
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
    protected static Tensor<T> Analysis(int window, int length)
    {
        int bins = (length / 2) + 1;
        var hann = Cosine(window, 0.5);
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
