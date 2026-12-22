using AiDotNet.Audio.SourceSeparation;

namespace AiDotNet.Audio.Enhancement;

/// <summary>
/// Spiking-FullSubNet's loss (Hao et al. 2024, Sec. III): the mean absolute errors of the recording's spectrum and of its
/// magnitudes, plus a little for a low signal-to-noise ratio. The model adds the cost of its spikes.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
internal sealed class SpikingFullSubNetLoss<T> : RecordingLoss<T>
{
    // The authors' settings: the transform, and what a ratio below 100 dB costs per decibel.
    private const int Window = 2048;
    private const int WindowHop = 512;
    private const double RatioWeight = 0.001;
    private const double BestRatio = 100;
    private const double Floor = 1e-12;

    private readonly Lazy<Tensor<T>> _analysis = new(() => Analysis(Window, Window));

    /// <summary>Initializes the loss.</summary>
    /// <param name="fft">Length of the spectrograms' transform.</param>
    /// <param name="hop">Samples between the spectrograms' frames.</param>
    internal SpikingFullSubNetLoss(int fft, int hop) : base(fft, hop, fft)
    {
    }

    /// <inheritdoc />
    public override Tensor<T> ComputeTapeLoss(Tensor<T> predicted, Tensor<T> target)
    {
        var (p, t) = Rows(predicted, target);
        // One frame has no samples between frames, so it has no recording: only its spectrum can be compared.
        return p.Shape[2] == 1 ? Mean(Engine.TensorAbs(Engine.TensorSubtract(p, t))) : Compare(Recording(p), Recording(t));
    }

    /// <summary>The loss of recordings <c>[rows, 1, samples]</c>.</summary>
    internal Tensor<T> Compare(Tensor<T> enhanced, Tensor<T> clean)
    {
        var (er, ei) = Transform(enhanced, _analysis.Value, WindowHop);
        var (cr, ci) = Transform(clean, _analysis.Value, WindowHop);
        Tensor<T> Error(Tensor<T> a, Tensor<T> b) => Mean(Engine.TensorAbs(Engine.TensorSubtract(a, b)));
        var loss = Engine.TensorAdd(Engine.TensorAdd(Error(er, cr), Error(ei, ci)),
            Error(Engine.TensorSqrt(Power(er, ei, 1e-16)), Engine.TensorSqrt(Power(cr, ci, 1e-16))));
        return Engine.TensorAdd(loss, Engine.TensorMultiplyScalar(
            Engine.TensorAddScalar(Engine.TensorNegate(Ratio(enhanced, clean)), NumOps.FromDouble(BestRatio)), NumOps.FromDouble(RatioWeight)));
    }

    /// <summary>The mean scale-invariant signal-to-noise ratio in decibels.</summary>
    private Tensor<T> Ratio(Tensor<T> estimate, Tensor<T> clean)
    {
        var axis = new[] { 2 };
        Tensor<T> Centered(Tensor<T> x) => Engine.TensorSubtract(x, Engine.TensorBroadcastTo(Engine.ReduceMean(x, axis, keepDims: true), x.Shape.ToArray()));
        Tensor<T> Sum(Tensor<T> x) => Engine.TensorAddScalar(Engine.ReduceSum(x, axis, keepDims: true), NumOps.FromDouble(Floor));
        Tensor<T> e = Centered(estimate), c = Centered(clean);
        var scale = Engine.TensorDivide(Engine.ReduceSum(Engine.TensorMultiply(e, c), axis, keepDims: true), Sum(Engine.TensorSquare(c)));
        var speech = Engine.TensorMultiply(Engine.TensorBroadcastTo(scale, c.Shape.ToArray()), c);
        var ratio = Engine.TensorDivide(Sum(Engine.TensorSquare(speech)), Sum(Engine.TensorSquare(Engine.TensorSubtract(e, speech))));
        return Mean(Engine.TensorMultiplyScalar(Engine.TensorLog(ratio), NumOps.FromDouble(10 / Math.Log(10))));
    }
}
