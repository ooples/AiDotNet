using AiDotNet.Audio.SourceSeparation;

namespace AiDotNet.Audio.Enhancement;

/// <summary>
/// MP-SENet's loss without its discriminator (Lu et al. 2023, Sec. III-C, with the weights of the authors' code): errors of the
/// compressed magnitude, the phase and its slopes over frequency and time, the complex spectrogram, the recording, and the
/// spectrogram against that of the recording it makes.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
internal sealed class MPSENetLoss<T> : RecordingLoss<T>
{
    private readonly int _hop;
    private readonly double _exponent;
    private readonly Lazy<Tensor<T>> _analysis;

    internal MPSENetLoss(int fft, int hop, double exponent) : base(fft, hop, fft)
    {
        _hop = hop;
        _exponent = exponent;
        _analysis = new Lazy<Tensor<T>>(() => Analysis(fft, fft));
    }

    /// <inheritdoc />
    public override Tensor<T> ComputeTapeLoss(Tensor<T> predicted, Tensor<T> target)
    {
        var (p, t) = Rows(predicted, target);
        int rows = p.Shape[0], bins = p.Shape[1] / 2, frames = p.Shape[2];
        var half = new[] { rows, bins, frames };
        Tensor<T> Part(Tensor<T> x, int start) => Engine.TensorSlice(x, new[] { 0, start, 0 }, half);
        Tensor<T> magnitude = Part(p, 0), phase = Part(p, bins), cleanMagnitude = Part(t, 0), cleanPhase = Part(t, bins);

        var error = Engine.TensorSubtract(cleanPhase, phase);
        Tensor<T> Slope(int axis)
        {
            var size = (int[])half.Clone();
            size[axis]--;
            var next = new int[3];
            next[axis] = 1;
            return Unwrapped(Engine.TensorSubtract(Engine.TensorSlice(error, next, size), Engine.TensorSlice(error, new int[3], size)));
        }

        var phases = Engine.TensorAdd(Unwrapped(error), Slope(1));
        if (frames > 1) phases = Engine.TensorAdd(phases, Slope(2));
        Tensor<T> spectrum = Complex(magnitude, phase), clean = Complex(cleanMagnitude, cleanPhase);
        // The authors double both complex terms; the mean here is over the real and imaginary parts, as theirs is.
        var loss = Engine.TensorAdd(Weighted(Squared(magnitude, cleanMagnitude), 0.9),
            Engine.TensorAdd(Weighted(phases, 0.3), Weighted(Squared(spectrum, clean), 0.2)));
        if (frames == 1) return loss;   // one frame has no recording

        var recording = Recording(Complex(Expanded(magnitude), phase));
        loss = Engine.TensorAdd(loss, Weighted(Mean(Engine.TensorAbs(Engine.TensorSubtract(
            Recording(Complex(Expanded(cleanMagnitude), cleanPhase)), recording))), 0.2));

        // The spectrogram of that recording. Its phase is atan2(im + 1e-10, re + 1e-5), so these ratios are the cosine and sine.
        var (real, imaginary) = Transform(recording, _analysis.Value, _hop);
        var compressed = Engine.TensorPower(Power(real, imaginary, 1e-9), NumOps.FromDouble(_exponent / 2));
        real = Engine.TensorAddScalar(real, NumOps.FromDouble(1e-5));
        imaginary = Engine.TensorAddScalar(imaginary, NumOps.FromDouble(1e-10));
        var scale = Engine.TensorDivide(compressed, Engine.TensorSqrt(Power(real, imaginary, 1e-30)));
        var again = Engine.TensorConcatenate(new[] { Engine.TensorMultiply(real, scale), Engine.TensorMultiply(imaginary, scale) }, 1);
        return Engine.TensorAdd(loss, Weighted(Squared(spectrum, again), 0.2));
    }

    private Tensor<T> Weighted(Tensor<T> x, double weight) => Engine.TensorMultiplyScalar(x, NumOps.FromDouble(weight));

    private Tensor<T> Squared(Tensor<T> a, Tensor<T> b) => Mean(Engine.TensorSquare(Engine.TensorSubtract(a, b)));

    // A decoder's magnitude is never negative; a caller's may be, and has no fractional power.
    private Tensor<T> Expanded(Tensor<T> magnitude) => Engine.TensorPower(Engine.TensorAbs(magnitude), NumOps.FromDouble(1 / _exponent));

    private Tensor<T> Complex(Tensor<T> magnitude, Tensor<T> phase) => Engine.TensorConcatenate(new[]
    {
        Engine.TensorMultiply(magnitude, Engine.TensorCos(phase)), Engine.TensorMultiply(magnitude, Engine.TensorSin(phase)),
    }, 1);

    // The mean distance to the nearest whole number of turns.
    private Tensor<T> Unwrapped(Tensor<T> angle)
    {
        Tensor<T> turns;
        using (new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>())
            turns = Weighted(Engine.TensorRound(Weighted(angle, 1 / (2 * Math.PI))), 2 * Math.PI);
        return Mean(Engine.TensorAbs(Engine.TensorSubtract(angle, turns)));
    }
}
