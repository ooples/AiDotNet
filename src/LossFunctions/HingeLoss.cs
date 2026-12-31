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
/// Implements the Hinge loss function commonly used in support vector machines.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> Hinge loss is used for binary classification problems, particularly in support vector machines (SVMs).
/// It measures how well your model separates different classes.
/// 
/// The formula is: max(0, 1 - y * f(x)), where:
/// - y is the true label (usually -1 or 1)
/// - f(x) is the model's prediction
/// 
/// Key properties of hinge loss:
/// - It penalizes predictions that are incorrect or not confident enough
/// - It's zero when the prediction is correct and confident (y*f(x) = 1)
/// - It increases linearly when the prediction is incorrect or not confident enough
/// - It encourages the model to find a decision boundary with a large margin between classes
/// 
/// This loss function is ideal for binary classification tasks where you want to maximize
/// the margin between different classes, which often improves generalization to new data.
/// </para>
/// </remarks>
[LossCategory(LossCategory.Classification)]
[LossTask(LossTask.BinaryClassification)]
[LossProperty(IsNonNegative = true, ZeroForIdentical = false, TestInputFormat = LossTestInputFormat.SignedLabels, ExpectedOutput = OutputType.Logits)]
[ElementwiseMeanLoss]
public class HingeLoss<T> : LossFunctionBase<T>
{
    /// <summary>
    /// Calculates the Hinge loss between predicted and actual values.
    /// </summary>
    /// <param name="predicted">The predicted values from the model.</param>
    /// <param name="actual">The actual (target) values, typically -1 or 1.</param>
    /// <returns>The average Hinge loss across all samples.</returns>
    public override T CalculateLoss(Vector<T> predicted, Vector<T> actual)
    {
        ValidateVectorLengths(predicted, actual);

        if (predicted.Length > 0 && CanUseDirectCpu())
        {
            return ComputeMeanDirectCpu(predicted.AsSpan(), actual.AsSpan());
        }

        // Hinge loss: max(0, 1 - y*f(x))
        var margin = Engine.ScalarMinusTensor(NumOps.One, Engine.TensorMultiply(actual.AsTensor(), predicted.AsTensor()));
        T sum = Engine.TensorSum(Engine.TensorMax(margin, NumOps.Zero));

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
            T val = ComputeMeanDirectCpu(predicted.AsSpan(), target.AsSpan());
            var scalar = TensorAllocator.Rent<T>(Array.Empty<int>());
            MemoryMarshal.GetReference(scalar.AsWritableSpan()) = val;
            return scalar;
        }

        // Hinge = mean(max(0, 1 - target * predicted))
        var product = Engine.TensorMultiply(target, predicted);
        var margin = Engine.ScalarMinusTensor(NumOps.One, product);
        var hinged = Engine.ReLU(margin);
        var allAxes = Enumerable.Range(0, hinged.Shape.Length).ToArray();
        return Engine.ReduceMean(hinged, allAxes, keepDims: false);
    }

    private bool CanUseDirectCpu()
    {
        return Engine.GetType() == typeof(CpuEngine)
            && !GraphMode.IsActive
            && GradientTape<T>.Current is null
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float));
    }

    private static T ComputeMeanDirectCpu(ReadOnlySpan<T> pSpan, ReadOnlySpan<T> ySpan)
    {
        int n = pSpan.Length;
        double sum = 0.0;
        if (typeof(T) == typeof(double))
        {
            ref double pRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(pSpan));
            ref double yRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(ySpan));
            int i = 0;
            int width = System.Numerics.Vector<double>.Count;
            if (System.Numerics.Vector.IsHardwareAccelerated && n >= width)
            {
                var vSum = System.Numerics.Vector<double>.Zero;
                var vZero = System.Numerics.Vector<double>.Zero;
                var vOne = System.Numerics.Vector<double>.One;
                int limit = n - width;
                for (; i <= limit; i += width)
                {
                    var vP = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(
                        ref Unsafe.As<double, byte>(ref Unsafe.Add(ref pRef, i)));
                    var vY = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(
                        ref Unsafe.As<double, byte>(ref Unsafe.Add(ref yRef, i)));
                    var vH = vOne - vY * vP;
                    vSum += System.Numerics.Vector.Max(vZero, vH);
                }

                for (int k = 0; k < width; k++)
                {
                    sum += vSum[k];
                }
            }

            for (; i < n; i++)
            {
                double h = 1.0 - Unsafe.Add(ref yRef, i) * Unsafe.Add(ref pRef, i);
                if (h > 0.0)
                {
                    sum += h;
                }
            }

            double res = sum / n;
            return Unsafe.As<double, T>(ref res);
        }
        else
        {
            ref float pRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(pSpan));
            ref float yRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(ySpan));
            int i = 0;
            int width = System.Numerics.Vector<float>.Count;
            if (System.Numerics.Vector.IsHardwareAccelerated && n >= width)
            {
                var vSum = System.Numerics.Vector<float>.Zero;
                var vZero = System.Numerics.Vector<float>.Zero;
                var vOne = System.Numerics.Vector<float>.One;
                int limit = n - width;
                for (; i <= limit; i += width)
                {
                    var vP = Unsafe.ReadUnaligned<System.Numerics.Vector<float>>(
                        ref Unsafe.As<float, byte>(ref Unsafe.Add(ref pRef, i)));
                    var vY = Unsafe.ReadUnaligned<System.Numerics.Vector<float>>(
                        ref Unsafe.As<float, byte>(ref Unsafe.Add(ref yRef, i)));
                    var vH = vOne - vY * vP;
                    vSum += System.Numerics.Vector.Max(vZero, vH);
                }

                for (int k = 0; k < width; k++)
                {
                    sum += vSum[k];
                }
            }

            for (; i < n; i++)
            {
                double h = 1.0 - (double)Unsafe.Add(ref yRef, i) * Unsafe.Add(ref pRef, i);
                if (h > 0.0)
                {
                    sum += h;
                }
            }

            float res = (float)(sum / n);
            return Unsafe.As<float, T>(ref res);
        }
    }
}
