using AiDotNet.Audio.SourceSeparation;

namespace AiDotNet.Audio.Effects;

/// <summary>
/// The Demucs denoiser's loss (Defossez et al. 2020, Sec. 2.2): the mean absolute error of the samples, plus the spectral
/// convergence and the mean absolute error of the log magnitudes at three resolutions. The last axis holds the samples.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
internal sealed class DemucsNoiseLoss<T> : RecordingLoss<T>
{
    // Transform, hop and window.
    private static readonly (int Fft, int Hop, int Window)[] Resolutions = { (512, 50, 240), (1024, 120, 600), (2048, 240, 1200) };

    private readonly Tensor<T>[] _analyses;

    internal DemucsNoiseLoss() : base(2048, 240, 1200)
        => _analyses = Resolutions.Select(r => Analysis(r.Window, r.Fft)).ToArray();

    /// <inheritdoc />
    public override T CalculateLoss(Vector<T> predicted, Vector<T> actual)
    {
        ValidateVectorLengths(predicted, actual);
        using var _ = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        var shape = new[] { predicted.Length };
        return ComputeTapeLoss(new Tensor<T>(shape, predicted), new Tensor<T>(shape, actual)).ToArray()[0];
    }

    /// <inheritdoc />
    public override Tensor<T> ComputeTapeLoss(Tensor<T> predicted, Tensor<T> target)
    {
        if (predicted is null) throw new ArgumentNullException(nameof(predicted));
        if (target is null) throw new ArgumentNullException(nameof(target));
        if (predicted.Length == 0 || predicted.Length != target.Length)
            throw new ArgumentException($"Expected as many target samples as predicted ones, got {target.Length} and {predicted.Length}.", nameof(target));
        int samples = predicted.Shape[predicted.Rank - 1];
        var rows = new[] { predicted.Length / samples, 1, samples };
        Tensor<T> p = Engine.Reshape(predicted, rows), t = Engine.Reshape(target, rows);
        var loss = Mean(Engine.TensorAbs(Engine.TensorSubtract(p, t)));
        for (int i = 0; i < Resolutions.Length; i++)
        {
            var (_, hop, _) = Resolutions[i];
            Tensor<T> Magnitudes(Tensor<T> x)
            {
                var (real, imaginary) = Transform(x, _analyses[i], hop);
                return Engine.TensorSqrt(Engine.TensorMax(Power(real, imaginary, 0), NumOps.FromDouble(1e-7)));
            }

            Tensor<T> Norm(Tensor<T> x) => Engine.TensorSqrt(Engine.TensorAddScalar(Sum(Engine.TensorSquare(x)), NumOps.FromDouble(1e-20)));
            Tensor<T> a = Magnitudes(p), b = Magnitudes(t);
            var convergence = Engine.TensorDivide(Norm(Engine.TensorSubtract(b, a)), Norm(b));
            loss = Engine.TensorAdd(loss, Engine.TensorAdd(convergence, Mean(Engine.TensorAbs(Engine.TensorSubtract(Engine.TensorLog(b), Engine.TensorLog(a))))));
        }

        return loss;
    }

    private Tensor<T> Sum(Tensor<T> x) => Engine.ReduceSum(Engine.Reshape(x, new[] { x.Length }), new[] { 0 }, keepDims: false);
}
