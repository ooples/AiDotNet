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
/// Implements the Elastic Net Loss function, which combines Mean Squared Error with L1 and L2 regularization.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> Elastic Net Loss combines the Mean Squared Error (which measures prediction accuracy) 
/// with two types of regularization (which prevent overfitting):
/// 
/// - L1 regularization (also called Lasso): Helps select only the most important features by pushing some weights to zero
/// - L2 regularization (also called Ridge): Prevents any single weight from becoming too large
/// 
/// The formula is: MSE + a * [l1Ratio * |weights|_1 + (1-l1Ratio) * 0.5 * |weights|_2²]
/// Where:
/// - MSE is the Mean Squared Error
/// - |weights|_1 is the L1 norm (sum of absolute values)
/// - |weights|_2² is the squared L2 norm (sum of squared values)
/// - a is the regularization strength
/// - l1Ratio controls the mix between L1 and L2 regularization
/// 
/// The l1Ratio parameter (between 0 and 1) controls the balance:
/// - When l1Ratio = 1: Only L1 regularization is used (Lasso)
/// - When l1Ratio = 0: Only L2 regularization is used (Ridge)
/// - Values in between: A mix of both (Elastic Net)
/// 
/// This loss function is particularly useful when:
/// - You have many correlated features
/// - You want to perform feature selection (L1 component)
/// - You still want the stability of L2 regularization
/// - You want to balance between model simplicity and prediction accuracy
/// </para>
/// </remarks>
[LossCategory(LossCategory.Regularization)]
[LossCategory(LossCategory.Regression)]
[LossTask(LossTask.Regression)]
[LossProperty(IsNonNegative = true, ZeroForIdentical = false, ExpectedOutput = OutputType.Continuous)]
public class ElasticNetLoss<T> : LossFunctionBase<T>
{
    /// <summary>
    /// The mixing parameter between L1 and L2 regularization.
    /// </summary>
    private readonly T _l1Ratio;

    /// <summary>
    /// The regularization strength parameter.
    /// </summary>
    private readonly T _alpha;

    /// <summary>
    /// Initializes a new instance of the ElasticNetLoss class.
    /// </summary>
    /// <param name="l1Ratio">The mixing parameter between L1 and L2 regularization (0 to 1). Default is 0.5.</param>
    /// <param name="alpha">The regularization strength parameter. Default is 0.01.</param>
    public ElasticNetLoss(double l1Ratio = 0.5, double alpha = 0.01)
    {
        if (l1Ratio < 0 || l1Ratio > 1)
        {
            throw new ArgumentOutOfRangeException(nameof(l1Ratio), "L1 ratio must be between 0 and 1.");
        }

        _l1Ratio = NumOps.FromDouble(l1Ratio);
        _alpha = NumOps.FromDouble(alpha);
    }

    /// <summary>
    /// Calculates the Elastic Net Loss between predicted and actual values.
    /// </summary>
    /// <param name="predicted">The predicted values vector.</param>
    /// <param name="actual">The actual (ground truth) values vector.</param>
    /// <returns>The elastic net loss value.</returns>
    public override T CalculateLoss(Vector<T> predicted, Vector<T> actual)
    {
        ValidateVectorLengths(predicted, actual);

        if (predicted.Length > 0 && CanUseDirectCpu())
        {
            return ComputeDirectCpu(predicted.AsSpan(), actual.AsSpan(), NumOps.ToDouble(_alpha), NumOps.ToDouble(_l1Ratio));
        }

        // Calculate the Mean Squared Error component
        T mseLoss = StatisticsHelper<T>.CalculateMeanSquaredError(predicted, actual);

        // Calculate L1 and L2 regularization terms
        // L1 = Σ|pᵢ|, L2 = Σpᵢ²
        T l1Regularization = Engine.Sum(Engine.Abs(predicted));
        T l2Regularization = Engine.DotProduct(predicted, predicted);

        // Scale the regularization terms
        T l1Term = NumOps.Multiply(
            NumOps.Multiply(_alpha, _l1Ratio),
            l1Regularization
        );

        T l2Term = NumOps.Multiply(
            NumOps.Multiply(
                NumOps.Multiply(_alpha, NumOps.Subtract(NumOps.One, _l1Ratio)),
                NumOps.FromDouble(0.5)
            ),
            l2Regularization
        );

        // Combine all terms
        return NumOps.Add(NumOps.Add(mseLoss, l1Term), l2Term);
    }

    /// <summary>
    /// Returns the sign of a value: -1 for negative, 1 for positive, 0 for zero.
    /// </summary>
    /// <param name="value">The value to determine the sign of.</param>
    /// <returns>The sign of the value.</returns>
    private T SignOf(T value)
    {
        if (NumOps.GreaterThan(value, NumOps.Zero))
        {
            return NumOps.One;
        }
        else if (NumOps.LessThan(value, NumOps.Zero))
        {
            return NumOps.Negate(NumOps.One);
        }
        else
        {
            return NumOps.Zero;
        }
    }

    /// <summary>
    /// Calculates both Elastic Net loss and gradient on GPU in a single efficient pass.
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
        float l1Ratio = Convert.ToSingle(NumOps.ToDouble(_l1Ratio));
        float alpha = Convert.ToSingle(NumOps.ToDouble(_alpha));
        // Calculate l1Weight and l2Weight from l1Ratio and alpha
        float l1Weight = alpha * l1Ratio;
        float l2Weight = alpha * (1 - l1Ratio);

        // Compute loss on GPU
        float lossValue = backend.ElasticNetLoss(predicted.Buffer, actual.Buffer, size, l1Weight, l2Weight);

        // Allocate gradient buffer and compute gradient on GPU
        var gradientBuffer = backend.AllocateBuffer(size);
        backend.ElasticNetBackward(predicted.Buffer, actual.Buffer, gradientBuffer, size, l1Weight, l2Weight);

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
            T val = ComputeDirectCpu(predicted.AsSpan(), target.AsSpan(), NumOps.ToDouble(_alpha), NumOps.ToDouble(_l1Ratio));
            var scalar = TensorAllocator.Rent<T>(Array.Empty<int>());
            MemoryMarshal.GetReference(scalar.AsWritableSpan()) = val;
            return scalar;
        }

        // Keep the tape expression identical to CalculateLoss:
        //   mean((prediction - target)^2)
        //   + alpha*l1Ratio*sum(abs(prediction))
        //   + 0.5*alpha*(1-l1Ratio)*sum(prediction^2).
        // The previous implementation differentiated a different objective (a convex blend of MAE
        // and MSE on the residual, with alpha ignored), so its analytical gradient could not match
        // the public scalar loss even in principle.
        var diff = Engine.TensorSubtract(predicted, target);
        var allAxes = Enumerable.Range(0, diff.Shape.Length).ToArray();
        var mse = Engine.ReduceMean(Engine.TensorMultiply(diff, diff), allAxes, keepDims: false);

        var predictionL1 = Engine.ReduceSum(Engine.TensorAbs(predicted), allAxes, keepDims: false);
        var predictionL2Squared = Engine.ReduceSum(
            Engine.TensorMultiply(predicted, predicted), allAxes, keepDims: false);

        var l1Weight = NumOps.Multiply(_alpha, _l1Ratio);
        var l2Weight = NumOps.Multiply(
            NumOps.Multiply(_alpha, NumOps.Subtract(NumOps.One, _l1Ratio)),
            NumOps.FromDouble(0.5));
        var l1Term = Engine.TensorMultiplyScalar(predictionL1, l1Weight);
        var l2Term = Engine.TensorMultiplyScalar(predictionL2Squared, l2Weight);
        return Engine.TensorAdd(Engine.TensorAdd(mse, l1Term), l2Term);
    }

    private bool CanUseDirectCpu()
    {
        return Engine.GetType() == typeof(CpuEngine)
            && !GraphMode.IsActive
            && GradientTape<T>.Current is null
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float));
    }

    private static T ComputeDirectCpu(ReadOnlySpan<T> pSpan, ReadOnlySpan<T> ySpan, double alpha, double l1Ratio)
    {
        int n = pSpan.Length;
        double mseSum = 0.0;
        double l1Sum = 0.0;
        double l2Sum = 0.0;
        double l1Weight = alpha * l1Ratio;
        double l2Weight = 0.5 * alpha * (1.0 - l1Ratio);
        if (typeof(T) == typeof(double))
        {
            ref double pRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(pSpan));
            ref double yRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(ySpan));
            for (int i = 0; i < n; i++)
            {
                double p = Unsafe.Add(ref pRef, i);
                double d = p - Unsafe.Add(ref yRef, i);
                mseSum += d * d;
                l1Sum += Math.Abs(p);
                l2Sum += p * p;
            }

            double res = (mseSum / n) + l1Weight * l1Sum + l2Weight * l2Sum;
            return Unsafe.As<double, T>(ref res);
        }
        else
        {
            ref float pRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(pSpan));
            ref float yRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(ySpan));
            for (int i = 0; i < n; i++)
            {
                double p = Unsafe.Add(ref pRef, i);
                double d = p - Unsafe.Add(ref yRef, i);
                mseSum += d * d;
                l1Sum += Math.Abs(p);
                l2Sum += p * p;
            }

            float res = (float)((mseSum / n) + l1Weight * l1Sum + l2Weight * l2Sum);
            return Unsafe.As<float, T>(ref res);
        }
    }
}
