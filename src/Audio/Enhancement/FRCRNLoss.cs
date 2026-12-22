using AiDotNet.Audio.SourceSeparation;

namespace AiDotNet.Audio.Enhancement;

/// <summary>
/// FRCRN's loss (Zhao et al. 2022, Eqs. 6 to 8): the negative scale-invariant signal-to-noise ratio of the recording plus the
/// squared errors of the complex mask.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>The masks are spectrograms over the noisy one, which training adds to the predictions, <c>[B, 4, F, T]</c>. Without it,
/// <c>[B, 2, F, T]</c>, only the recordings are compared.</remarks>
internal sealed class FRCRNLoss<T> : RecordingLoss<T>
{
    private const double Epsilon = 1e-8;

    internal FRCRNLoss(int fft, int hop) : base(fft, hop, fft, framed: true)
    {
    }

    /// <inheritdoc />
    public override Tensor<T> ComputeTapeLoss(Tensor<T> predicted, Tensor<T> target)
    {
        if (predicted is null) throw new ArgumentNullException(nameof(predicted));
        Tensor<T>? noisy = null;
        if (predicted.Rank == 4 && predicted.Shape[1] == 4)
        {
            var two = new[] { predicted.Shape[0], 2, predicted.Shape[2], predicted.Shape[3] };
            noisy = Engine.TensorSlice(predicted, new[] { 0, 2, 0, 0 }, two);
            predicted = Engine.TensorSlice(predicted, new[] { 0, 0, 0, 0 }, two);
        }

        var (p, t) = Rows(predicted, target);
        var loss = Engine.TensorNegate(Ratio(Recording(p), Recording(t)));
        if (noisy is null) return loss;

        var x = Engine.Reshape(noisy, p.Shape.ToArray());
        int bins = x.Shape[1] / 2;
        var half = new[] { x.Shape[0], bins, x.Shape[2] };
        Tensor<T> Part(Tensor<T> of, int part) => Engine.TensorSlice(of, new[] { 0, part * bins, 0 }, half);
        Tensor<T> xr = Part(x, 0), xi = Part(x, 1), power = Power(xr, xi, Epsilon);
        Tensor<T> Mask(Tensor<T> s)
        {
            Tensor<T> sr = Part(s, 0), si = Part(s, 1);
            return Engine.TensorConcatenate(new[]
            {
                Engine.TensorDivide(Engine.TensorAdd(Engine.TensorMultiply(sr, xr), Engine.TensorMultiply(si, xi)), power),
                Engine.TensorDivide(Engine.TensorSubtract(Engine.TensorMultiply(si, xr), Engine.TensorMultiply(sr, xi)), power),
            }, 1);
        }

        // The authors replace a clean mask beyond 2 with 1, and beyond -2 with -1. The mean over both parts is half their sum.
        var clean = Mask(t);
        clean = Engine.TensorWhere(Engine.TensorGreaterThan(clean, NumOps.FromDouble(2)), Constant(clean, 1), clean);
        clean = Engine.TensorWhere(Engine.TensorLessThan(clean, NumOps.FromDouble(-2)), Constant(clean, -1), clean);
        return Engine.TensorAdd(loss, Engine.TensorMultiplyScalar(
            Mean(Engine.TensorSquare(Engine.TensorSubtract(clean, Mask(p)))), NumOps.FromDouble(4.0 * bins)));
    }

    private Tensor<T> Constant(Tensor<T> like, double value)
        => Engine.TensorAddScalar(new Tensor<T>(like.Shape.ToArray()), NumOps.FromDouble(value));

    private Tensor<T> Ratio(Tensor<T> estimate, Tensor<T> clean)
    {
        Tensor<T> Sum(Tensor<T> x) => Engine.ReduceSum(x, new[] { 1, 2 }, keepDims: true);
        var scale = Engine.TensorDivide(Sum(Engine.TensorMultiply(estimate, clean)),
            Engine.TensorAddScalar(Sum(Engine.TensorSquare(clean)), NumOps.FromDouble(Epsilon)));
        var speech = Engine.TensorMultiply(Engine.TensorBroadcastTo(scale, clean.Shape.ToArray()), clean);
        var ratio = Engine.TensorDivide(Sum(Engine.TensorSquare(speech)),
            Engine.TensorAddScalar(Sum(Engine.TensorSquare(Engine.TensorSubtract(estimate, speech))), NumOps.FromDouble(Epsilon)));
        return Mean(Engine.TensorMultiplyScalar(Engine.TensorLog(Engine.TensorAddScalar(ratio, NumOps.FromDouble(Epsilon))), NumOps.FromDouble(10 / Math.Log(10))));
    }
}
