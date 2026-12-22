using AiDotNet.Audio.SourceSeparation;

namespace AiDotNet.Audio.Enhancement;

/// <summary>
/// CMGAN's loss without its discriminator (Cao et al. 2022, Eqs. 3 to 6, with the weights of the authors' code): squared errors of the
/// compressed spectrogram's parts and magnitude, and the absolute error of the recording.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
internal sealed class CMGANLoss<T> : RecordingLoss<T>
{
    private readonly double _exponent;

    internal CMGANLoss(int fft, int hop, double exponent) : base(fft, hop, fft, hamming: true) => _exponent = exponent;

    /// <inheritdoc />
    public override Tensor<T> ComputeTapeLoss(Tensor<T> predicted, Tensor<T> target)
    {
        var (p, t) = Rows(predicted, target);
        var half = new[] { p.Shape[0], p.Shape[1] / 2, p.Shape[2] };
        Tensor<T> Magnitude(Tensor<T> x) => Engine.TensorSqrt(Power(
            Engine.TensorSlice(x, new[] { 0, 0, 0 }, half), Engine.TensorSlice(x, new[] { 0, half[1], 0 }, half), 1e-16));
        Tensor<T> enhanced = Magnitude(p), clean = Magnitude(t);
        // The mean over both parts is half the sum of their means.
        var loss = Engine.TensorAdd(
            Engine.TensorMultiplyScalar(Mean(Engine.TensorSquare(Engine.TensorSubtract(p, t))), NumOps.FromDouble(0.2)),
            Engine.TensorMultiplyScalar(Mean(Engine.TensorSquare(Engine.TensorSubtract(enhanced, clean))), NumOps.FromDouble(0.9)));
        if (p.Shape[2] == 1) return loss;   // one frame has no recording

        Tensor<T> Expanded(Tensor<T> x, Tensor<T> magnitude)
        {
            var gain = Engine.TensorPower(magnitude, NumOps.FromDouble((1 / _exponent) - 1));
            return Recording(Engine.TensorMultiply(x, Engine.TensorConcatenate(new[] { gain, gain }, 1)));
        }

        return Engine.TensorAdd(loss, Engine.TensorMultiplyScalar(
            Mean(Engine.TensorAbs(Engine.TensorSubtract(Expanded(p, enhanced), Expanded(t, clean)))), NumOps.FromDouble(0.2)));
    }
}
