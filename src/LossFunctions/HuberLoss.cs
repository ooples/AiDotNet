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
/// Implements the Huber loss function, which combines properties of both MSE and MAE.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> Huber loss combines the best properties of Mean Squared Error and Mean Absolute Error.
/// 
/// The formula is:
/// - For errors smaller than delta: 0.5 * error²
/// - For errors larger than delta: delta * (|error| - 0.5 * delta)
/// 
/// Where "error" is the difference between predicted and actual values.
/// 
/// Key properties:
/// - For small errors, it behaves like MSE (quadratic/squared behavior)
/// - For large errors, it behaves like MAE (linear behavior)
/// - Less sensitive to outliers than MSE, but still provides smooth gradients
/// - The delta parameter controls the transition point between quadratic and linear regions
/// 
/// Huber loss is ideal for regression problems where:
/// - You want to balance between MSE and MAE
/// - Your data might contain outliers
/// - You need stable gradients for learning
/// 
/// The delta parameter lets you control the definition of an "outlier" - errors larger than delta
/// are treated as outliers and handled using the more robust linear function.
/// </para>
/// </remarks>
[LossCategory(LossCategory.Regression)]
[LossTask(LossTask.Regression)]
[LossProperty(IsNonNegative = true, ZeroForIdentical = true, IsSymmetric = true, IsRobustToOutliers = true, ExpectedOutput = OutputType.Continuous)]
[ElementwiseMeanLoss]
public class HuberLoss<T> : LossFunctionBase<T>
{
    /// <summary>
    /// The threshold parameter that determines the transition between quadratic and linear loss.
    /// </summary>
    private readonly T _delta;

    /// <summary>The error at which the loss turns from quadratic to linear.</summary>
    internal T Delta => _delta;

    /// <summary>
    /// Initializes a new instance of the HuberLoss class with the specified delta.
    /// </summary>
    /// <param name="delta">The threshold parameter that controls the transition point. Default is 1.0.</param>
    public HuberLoss(double delta = 1.0)
    {
        _delta = NumOps.FromDouble(delta);
    }

    /// <summary>
    /// Calculates the Huber loss between predicted and actual values.
    /// </summary>
    /// <param name="predicted">The predicted values from the model.</param>
    /// <param name="actual">The actual (target) values.</param>
    /// <returns>The Huber loss value.</returns>
    public override T CalculateLoss(Vector<T> predicted, Vector<T> actual)
    {
        ValidateVectorLengths(predicted, actual);

        if (predicted.Length > 0 && CanUseDirectCpu())
        {
            return ComputeMeanDirectCpu(predicted.AsSpan(), actual.AsSpan(), NumOps.ToDouble(_delta));
        }

        T half = NumOps.FromDouble(0.5);
        var diff = Engine.TensorAbs(Engine.TensorSubtract(predicted.AsTensor(), actual.AsTensor()));

        // |error| <= delta: 0.5 * error²
        var quadratic = Engine.TensorMultiplyScalar(Engine.TensorMultiply(diff, diff), half);

        // |error| > delta: delta * (|error| - 0.5 * delta)
        var linear = Engine.TensorSubtractScalar(
            Engine.TensorMultiplyScalar(diff, _delta),
            NumOps.Multiply(half, NumOps.Multiply(_delta, _delta)));

        T sum = Engine.TensorSum(Engine.TensorWhere(Engine.TensorGreaterThan(diff, _delta), linear, quadratic));

        return NumOps.Divide(sum, NumOps.FromDouble(predicted.Length));
    }

    /// <summary>
    /// Calculates the loss and its gradient on the current engine and leaves the gradient on the GPU.
    /// </summary>
    /// <param name="predicted">The predicted GPU tensor from the model.</param>
    /// <param name="actual">The actual (target) GPU tensor.</param>
    /// <returns>A tuple containing the loss value and gradient tensor.</returns>
    /// <remarks>
    /// Uses this class's own loss definition. The backends' kernel of the same name differs from it in scale or formula.
    /// </remarks>
    public override (T Loss, Tensor<T> Gradient) CalculateLossAndGradientGpu(Tensor<T> predicted, Tensor<T> actual) =>
        base.CalculateLossAndGradientGpu(predicted, actual);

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
            T val = ComputeMeanDirectCpu(predicted.AsSpan(), target.AsSpan(), NumOps.ToDouble(_delta));
            var scalar = TensorAllocator.Rent<T>(Array.Empty<int>());
            MemoryMarshal.GetReference(scalar.AsWritableSpan()) = val;
            return scalar;
        }

        // Huber: |d| <= delta ? 0.5*d² : delta*(|d| - 0.5*delta)
        var diff = Engine.TensorSubtract(predicted, target);
        var absDiff = Engine.TensorAbs(diff);
        var squared = Engine.TensorMultiply(diff, diff);
        var quadratic = Engine.TensorMultiplyScalar(squared, NumOps.FromDouble(0.5));
        double deltaVal = NumOps.ToDouble(_delta);
        var shifted = Engine.TensorSubtractScalar(absDiff, NumOps.FromDouble(deltaVal * 0.5));
        var linear = Engine.TensorMultiplyScalar(shifted, _delta);
        var mask = Engine.TensorLessThan(absDiff, _delta);
        var result = Engine.TensorWhere(mask, quadratic, linear);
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

    private static T ComputeMeanDirectCpu(ReadOnlySpan<T> pSpan, ReadOnlySpan<T> ySpan, double delta)
    {
        int n = pSpan.Length;
        double halfDelta = 0.5 * delta;
        double sum = 0.0;
        if (typeof(T) == typeof(double))
        {
            ref double pRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(pSpan));
            ref double yRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(ySpan));
            int i = 0;
            if (System.Numerics.Vector.IsHardwareAccelerated && n >= System.Numerics.Vector<double>.Count)
            {
                int vecSize = System.Numerics.Vector<double>.Count;
                int limit = n - vecSize;
                var vSum = System.Numerics.Vector<double>.Zero;
                var vDelta = new System.Numerics.Vector<double>(delta);
                var vHalf = new System.Numerics.Vector<double>(0.5);
                var vHalfDelta = new System.Numerics.Vector<double>(halfDelta);
                for (; i <= limit; i += vecSize)
                {
                    var vp = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(
                        ref Unsafe.As<double, byte>(ref Unsafe.Add(ref pRef, i)));
                    var vy = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(
                        ref Unsafe.As<double, byte>(ref Unsafe.Add(ref yRef, i)));
                    var va = System.Numerics.Vector.Abs(vp - vy);
                    var vQuad = vHalf * va * va;
                    var vLin = vDelta * (va - vHalfDelta);
                    vSum += System.Numerics.Vector.ConditionalSelect(
                        System.Numerics.Vector.LessThanOrEqual(va, vDelta), vQuad, vLin);
                }

                sum = System.Numerics.Vector.Dot(vSum, System.Numerics.Vector<double>.One);
            }

            for (; i < n; i++)
            {
                double a = Math.Abs(Unsafe.Add(ref pRef, i) - Unsafe.Add(ref yRef, i));
                sum += a <= delta ? 0.5 * a * a : delta * (a - halfDelta);
            }

            double res = sum / n;
            return Unsafe.As<double, T>(ref res);
        }
        else
        {
            ref float pRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(pSpan));
            ref float yRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(ySpan));
            int i = 0;
            if (System.Numerics.Vector.IsHardwareAccelerated && n >= System.Numerics.Vector<float>.Count)
            {
                int vecSize = System.Numerics.Vector<float>.Count;
                int limit = n - vecSize;
                var vSumLo = System.Numerics.Vector<double>.Zero;
                var vSumHi = System.Numerics.Vector<double>.Zero;
                var vDelta = new System.Numerics.Vector<double>(delta);
                var vHalf = new System.Numerics.Vector<double>(0.5);
                var vHalfDelta = new System.Numerics.Vector<double>(halfDelta);
                for (; i <= limit; i += vecSize)
                {
                    var vp = Unsafe.ReadUnaligned<System.Numerics.Vector<float>>(
                        ref Unsafe.As<float, byte>(ref Unsafe.Add(ref pRef, i)));
                    var vy = Unsafe.ReadUnaligned<System.Numerics.Vector<float>>(
                        ref Unsafe.As<float, byte>(ref Unsafe.Add(ref yRef, i)));
                    System.Numerics.Vector.Widen(vp, out var vpLo, out var vpHi);
                    System.Numerics.Vector.Widen(vy, out var vyLo, out var vyHi);

                    var vaLo = System.Numerics.Vector.Abs(vpLo - vyLo);
                    var vQuadLo = vHalf * vaLo * vaLo;
                    var vLinLo = vDelta * (vaLo - vHalfDelta);
                    vSumLo += System.Numerics.Vector.ConditionalSelect(
                        System.Numerics.Vector.LessThanOrEqual(vaLo, vDelta), vQuadLo, vLinLo);

                    var vaHi = System.Numerics.Vector.Abs(vpHi - vyHi);
                    var vQuadHi = vHalf * vaHi * vaHi;
                    var vLinHi = vDelta * (vaHi - vHalfDelta);
                    vSumHi += System.Numerics.Vector.ConditionalSelect(
                        System.Numerics.Vector.LessThanOrEqual(vaHi, vDelta), vQuadHi, vLinHi);
                }

                sum = System.Numerics.Vector.Dot(vSumLo + vSumHi, System.Numerics.Vector<double>.One);
            }

            for (; i < n; i++)
            {
                double a = Math.Abs((double)Unsafe.Add(ref pRef, i) - Unsafe.Add(ref yRef, i));
                sum += a <= delta ? 0.5 * a * a : delta * (a - halfDelta);
            }

            float res = (float)(sum / n);
            return Unsafe.As<float, T>(ref res);
        }
    }
}
