using System;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.Engines.Gpu;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Helpers;

namespace AiDotNet.LossFunctions;

/// <summary>
/// Implements the Quantile loss function for quantile regression.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> Quantile loss helps predict specific percentiles of data rather than just the average.
///
/// For example:
/// - With quantile=0.5, it predicts the median value (50th percentile)
/// - With quantile=0.9, it predicts the 90th percentile
/// - With quantile=0.1, it predicts the 10th percentile
///
/// This is useful when you care more about certain parts of the distribution, such as:
/// - Predicting worst-case scenarios (high quantiles)
/// - Ensuring predictions don't fall below a certain threshold (low quantiles)
/// - Creating prediction intervals (by predicting multiple quantiles)
///
/// The loss function applies different penalties for overestimation versus underestimation,
/// which forces the model to learn the specific quantile rather than just the average.
/// </para>
/// </remarks>
[LossCategory(LossCategory.Regression)]
[LossTask(LossTask.Regression)]
[LossTask(LossTask.TimeSeriesForecasting)]
[LossProperty(IsNonNegative = true, ZeroForIdentical = false, IsRobustToOutliers = true, ExpectedOutput = OutputType.Continuous)]
[ElementwiseMeanLoss]
public class QuantileLoss<T> : LossFunctionBase<T>
{
    /// <summary>
    /// The quantile value to estimate (between 0 and 1).
    /// </summary>
    private readonly T _quantile;

    /// <summary>
    /// Initializes a new instance of the QuantileLoss class.
    /// </summary>
    /// <param name="quantile">The quantile value between 0 and 1 to estimate. Default is 0.5 (median).</param>
    public QuantileLoss(double quantile = 0.5)
    {
        if (quantile < 0 || quantile > 1)
        {
            throw new ArgumentOutOfRangeException(nameof(quantile), "Quantile must be between 0 and 1.");
        }

        _quantile = NumOps.FromDouble(quantile);
    }

    /// <summary>
    /// Calculates the Quantile loss between predicted and actual values.
    /// </summary>
    /// <param name="predicted">The predicted values from the model.</param>
    /// <param name="actual">The actual (target) values.</param>
    /// <returns>The Quantile loss value.</returns>
    public override T CalculateLoss(Vector<T> predicted, Vector<T> actual)
    {
        ValidateVectorLengths(predicted, actual);

        if (predicted.Length > 0 && CanUseDirectCpu())
        {
            return ComputeMeanDirectCpu(predicted.AsSpan(), actual.AsSpan(), NumOps.ToDouble(_quantile));
        }

        var diff = Engine.TensorSubtract(actual.AsTensor(), predicted.AsTensor());

        // If actual > predicted (underestimation), penalty is quantile * diff
        var under = Engine.TensorMultiplyScalar(diff, _quantile);

        // If actual <= predicted (overestimation), penalty is (1-quantile) * |diff|
        var over = Engine.TensorMultiplyScalar(Engine.TensorNegate(diff), NumOps.Subtract(NumOps.One, _quantile));

        T sum = Engine.TensorSum(Engine.TensorWhere(Engine.TensorGreaterThan(diff, NumOps.Zero), under, over));

        return NumOps.Divide(sum, NumOps.FromDouble(predicted.Length));
    }

    /// <summary>
    /// Calculates both Quantile loss and gradient on GPU in a single efficient pass.
    /// </summary>
    /// <param name="predicted">The predicted GPU tensor from the model.</param>
    /// <param name="actual">The actual (target) GPU tensor.</param>
    /// <returns>A tuple containing the loss value and gradient tensor.</returns>
    public override (T Loss, Tensor<T> Gradient) CalculateLossAndGradientGpu(Tensor<T> predicted, Tensor<T> actual)
    {
        var engine = AiDotNetEngine.Current as DirectGpuTensorEngine;
        var backend = engine?.GetBackend();

        if (backend is null || GpuTensorHelper.NarrowsToSinglePrecision<T>())
        {
            return base.CalculateLossAndGradientGpu(predicted, actual);
        }

        int size = predicted.Length;
        float quantile = Convert.ToSingle(NumOps.ToDouble(_quantile));

        // Compute loss on GPU
        float lossValue = backend.QuantileLoss(predicted.Buffer, actual.Buffer, size, quantile);

        // Allocate gradient buffer and compute gradient on GPU
        var gradientBuffer = backend.AllocateBuffer(size);
        backend.QuantileBackward(predicted.Buffer, actual.Buffer, gradientBuffer, size, quantile);

        // Create gradient tensor
        var gradientTensor = GpuTensorHelper.UploadToGpu<T>(backend, gradientBuffer, predicted._shape, GpuTensorRole.Gradient);

        return (NumOps.FromDouble(lossValue), gradientTensor);
    }

    /// <inheritdoc />
    public override Tensor<T> ComputeTapeLoss(Tensor<T> predicted, Tensor<T> target)
    {
        if (CanUseDirectCpu()
            && predicted.Length > 0
            && predicted.Length == target.Length
            && predicted is not SparseTensor<T>
            && target is not SparseTensor<T>
            && predicted.IsContiguous
            && target.IsContiguous
            && !predicted.HasPendingGpuData
            && !target.HasPendingGpuData
            && predicted._shape.AsSpan().SequenceEqual(target._shape.AsSpan()))
        {
            T val = ComputeMeanDirectCpu(predicted.AsSpan(), target.AsSpan(), NumOps.ToDouble(_quantile));
            var scalar = TensorAllocator.Rent<T>(Array.Empty<int>());
            MemoryMarshal.GetReference(scalar.AsWritableSpan()) = val;
            return scalar;
        }

        // Quantile = mean(max(q*(t-p), (q-1)*(t-p)))
        var diff = Engine.TensorSubtract(target, predicted);
        var qDiff = Engine.TensorMultiplyScalar(diff, _quantile);
        var qm1 = NumOps.Subtract(_quantile, NumOps.One);
        var qm1Diff = Engine.TensorMultiplyScalar(diff, qm1);
        var result = Engine.TensorMax(qDiff, qm1Diff);
        var allAxes = Enumerable.Range(0, result.Shape.Length).ToArray();
        return Engine.ReduceMean(result, allAxes, keepDims: false);
    }

    private bool CanUseDirectCpu()
    {
        return Engine.GetType() == typeof(CpuEngine)
            && !GraphMode.IsActive
            && GradientTape<T>.Current is null
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float));
    }

    private static T ComputeMeanDirectCpu(ReadOnlySpan<T> pSpan, ReadOnlySpan<T> ySpan, double quantile)
    {
        int n = pSpan.Length;
        double oneMinusQ = 1.0 - quantile;
        double sum = 0.0;
        if (typeof(T) == typeof(double))
        {
            ref double pRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(pSpan));
            ref double yRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(ySpan));
            for (int i = 0; i < n; i++)
            {
                double d = Unsafe.Add(ref yRef, i) - Unsafe.Add(ref pRef, i);
                sum += d > 0.0 ? quantile * d : oneMinusQ * (-d);
            }

            double res = sum / n;
            return Unsafe.As<double, T>(ref res);
        }
        else
        {
            ref float pRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(pSpan));
            ref float yRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(ySpan));
            for (int i = 0; i < n; i++)
            {
                double d = (double)Unsafe.Add(ref yRef, i) - Unsafe.Add(ref pRef, i);
                sum += d > 0.0 ? quantile * d : oneMinusQ * (-d);
            }

            float res = (float)(sum / n);
            return Unsafe.As<float, T>(ref res);
        }
    }
}
