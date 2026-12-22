using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.LossFunctions;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.TimeSeries;

namespace AiDotNet.Finance.Forecasting;

/// <summary>
/// The training loss of TimeBridge (Liu et al. 2024): (1 - weight) times the mean absolute error of the forecast plus
/// weight times the mean absolute error of its Fourier coefficients over the forecast steps.
/// </summary>
/// <typeparam name="T">The numeric type.</typeparam>
/// <remarks>
/// The coefficients are those of a real Fourier transform without normalization (steps / 2 + 1 per series), as in the
/// official code. Forecasts are [batch, steps, features], or without the feature axis when there is one.
/// </remarks>
[LossCategory(LossCategory.Regression)]
[LossTask(LossTask.Regression)]
[LossProperty(IsNonNegative = true, ZeroForIdentical = true, IsSymmetric = true, IsRobustToOutliers = true, ExpectedOutput = OutputType.Continuous)]
internal sealed class TimeFrequencyLoss<T> : LossFunctionBase<T>
{
    // Keeps the magnitude differentiable at zero; its root is taken off again, so equal series have no loss.
    private const double MagnitudeEpsilon = 1e-12;

    private readonly int _steps;
    private readonly int _features;
    private readonly double _frequencyWeight;

    public TimeFrequencyLoss(int steps, int features, double frequencyWeight)
    {
        if (steps < 1) throw new ArgumentOutOfRangeException(nameof(steps));
        if (features < 1) throw new ArgumentOutOfRangeException(nameof(features));
        if (!(frequencyWeight >= 0 && frequencyWeight <= 1)) throw new ArgumentOutOfRangeException(nameof(frequencyWeight));
        _steps = steps;
        _features = features;
        _frequencyWeight = frequencyWeight;
    }

    /// <inheritdoc/>
    public override T CalculateLoss(Vector<T> predicted, Vector<T> actual)
    {
        using var noGrad = new NoGradScope<T>();
        return ComputeTapeLoss(
            new Tensor<T>(new[] { predicted.Length }, predicted), new Tensor<T>(new[] { actual.Length }, actual)).ToVector()[0];
    }

    /// <inheritdoc/>
    public override Tensor<T> ComputeTapeLoss(Tensor<T> predicted, Tensor<T> target)
    {
        int window = _steps * _features;
        if (predicted.Length == 0 || predicted.Length != target.Length || predicted.Length % window != 0)
            throw new ArgumentException(
                $"The loss compares whole forecasts of {_steps} steps and {_features} features, but got "
                + $"[{string.Join(", ", predicted._shape)}] and [{string.Join(", ", target._shape)}].", nameof(predicted));

        int batch = predicted.Length / window;
        var shape = new[] { batch, _steps, _features };
        var error = Engine.TensorSubtract(
            Engine.Reshape(predicted.Contiguous(), shape), Engine.Reshape(target.Contiguous(), shape));
        var time = Engine.TensorMultiplyScalar(
            Engine.ReduceMean(Engine.TensorAbs(error), new[] { 0, 1, 2 }, keepDims: false), NumOps.FromDouble(1 - _frequencyWeight));
        if (_frequencyWeight <= 0) return time;

        // The transform is linear, so the difference of the coefficients is the transform of the error.
        var perSeries = Engine.Reshape(
            Engine.TensorPermute(error, new[] { 0, 2, 1 }).Contiguous(), new[] { batch * _features, _steps });
        var (cosines, sines) = FourierBasis();
        var real = Engine.TensorMatMul(perSeries, cosines);
        var imaginary = Engine.TensorMatMul(perSeries, sines);
        var squared = Engine.TensorAdd(Engine.TensorMultiply(real, real), Engine.TensorMultiply(imaginary, imaginary));
        var magnitude = Engine.TensorAddScalar(
            Engine.TensorSqrt(Engine.TensorAddScalar(squared, NumOps.FromDouble(MagnitudeEpsilon))),
            NumOps.FromDouble(-Math.Sqrt(MagnitudeEpsilon)));
        var frequency = Engine.TensorMultiplyScalar(
            Engine.ReduceMean(magnitude, new[] { 0, 1 }, keepDims: false), NumOps.FromDouble(_frequencyWeight));
        return Engine.TensorAdd(time, frequency);
    }

    // [steps, steps / 2 + 1] cosines and sines of the real transform.
    private (Tensor<T> Cosines, Tensor<T> Sines) FourierBasis()
    {
        int frequencies = _steps / 2 + 1;
        var cosines = new double[_steps * frequencies];
        var sines = new double[_steps * frequencies];
        for (int t = 0; t < _steps; t++)
            for (int k = 0; k < frequencies; k++)
            {
                double angle = 2 * Math.PI * ((long)t * k % _steps) / _steps;
                cosines[t * frequencies + k] = Math.Cos(angle);
                sines[t * frequencies + k] = -Math.Sin(angle);
            }

        var shape = new[] { _steps, frequencies };
        return (new Tensor<T>(shape, ArimaEstimation.ToVector<T>(cosines)), new Tensor<T>(shape, ArimaEstimation.ToVector<T>(sines)));
    }
}
