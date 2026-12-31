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
/// Implements the Cross Entropy loss function for multi-class classification problems.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> Cross-Entropy loss measures how different two probability distributions are.
/// It's commonly used for classification problems where the model outputs probabilities.
/// 
/// The formula is: -?(actual_i * log(predicted_i))
/// 
/// Key properties:
/// - Lower values indicate that the predicted distribution is closer to the actual distribution
/// - It encourages the model to be confident about correct predictions
/// - It heavily penalizes confident but incorrect predictions
/// - It's particularly suited for training classifiers
/// 
/// This loss function is often used in conjunction with the softmax activation function
/// in the output layer for multi-class classification problems.
/// </para>
/// </remarks>
[LossCategory(LossCategory.Classification)]
[LossTask(LossTask.MultiClass)]
[LossProperty(IsNonNegative = true, ZeroForIdentical = false, RequiresProbabilityInputs = true, TestInputFormat = LossTestInputFormat.ProbabilityDistribution, ExpectedOutput = OutputType.Probabilities)]
public class CrossEntropyLoss<T> : LossFunctionBase<T>
{
    /// <summary>
    /// Initializes a new instance of the CrossEntropyLoss class.
    /// </summary>
    public CrossEntropyLoss()
    {
    }

    /// <summary>
    /// Calculates the Cross-Entropy loss between predicted and actual probability distributions.
    /// </summary>
    /// <param name="predicted">The predicted probability distribution.</param>
    /// <param name="actual">The actual (target) probability distribution.</param>
    /// <returns>The Cross-Entropy loss value.</returns>
    public override T CalculateLoss(Vector<T> predicted, Vector<T> actual)
    {
        ValidateVectorLengths(predicted, actual);

        if (predicted.Length > 0 && CanUseDirectCpu())
        {
            return ComputeMeanDirectCpu(predicted.AsSpan(), actual.AsSpan());
        }

        // -Σ(actual_i * log(predicted_i)) / n
        T sum = Engine.TensorSum(Engine.TensorMultiply(actual.AsTensor(), LogProbability(predicted.AsTensor())));

        return NumOps.Negate(NumOps.Divide(sum, NumOps.FromDouble(predicted.Length)));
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
        target = EnsureTargetMatchesPredicted(predicted, target);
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

        var product = Engine.TensorMultiply(target, LogProbability(predicted));
        var allAxes = Enumerable.Range(0, product.Shape.Length).ToArray();
        var mean = Engine.ReduceMean(product, allAxes, keepDims: false);
        return Engine.TensorNegate(mean);
    }

    // log(min(p + eps, 1)): the offset keeps log(0) finite and leaves its gradient, so a class with probability 0 is still
    // pushed up, as in PyTorch's binary_cross_entropy, while the upper bound keeps the log of 1 from becoming positive.
    private Tensor<T> LogProbability(Tensor<T> probability)
        => Engine.TensorLog(Engine.TensorClampMax(
            Engine.TensorAddScalar(Engine.TensorClampMin(probability, NumOps.Zero),
                NumOps.FromDouble(NumericalStabilityHelper.SmallEpsilon)),
            NumOps.One));

    private static double LogProbability(double probability)
        => Math.Log(Math.Min(Math.Max(probability, 0.0) + NumericalStabilityHelper.SmallEpsilon, 1.0));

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
            if (System.Numerics.Vector.IsHardwareAccelerated && n >= System.Numerics.Vector<double>.Count)
            {
                int vecSize = System.Numerics.Vector<double>.Count;
                int limit = n - vecSize;
                var vZero = System.Numerics.Vector<double>.Zero;
                for (; i <= limit; i += vecSize)
                {
                    var vy = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(
                        ref Unsafe.As<double, byte>(ref Unsafe.Add(ref yRef, i)));
                    var vp = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(
                        ref Unsafe.As<double, byte>(ref Unsafe.Add(ref pRef, i)));
                    if (System.Numerics.Vector.EqualsAll(vy, vZero)
                        && System.Numerics.Vector.EqualsAll(vp, vp))
                    {
                        continue;
                    }

                    int end = i + vecSize;
                    for (int j = i; j < end; j++)
                    {
                        double y = Unsafe.Add(ref yRef, j);
                        double p = Unsafe.Add(ref pRef, j);
                        if (y == 0.0 && !double.IsNaN(p)) continue;
                        sum += y * LogProbability(p);
                    }
                }
            }

            for (; i < n; i++)
            {
                double y = Unsafe.Add(ref yRef, i);
                double p = Unsafe.Add(ref pRef, i);
                if (y == 0.0 && !double.IsNaN(p)) continue;
                sum += y * LogProbability(p);
            }

            double res = -(sum / n);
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
                var vZero = System.Numerics.Vector<float>.Zero;
                for (; i <= limit; i += vecSize)
                {
                    var vy = Unsafe.ReadUnaligned<System.Numerics.Vector<float>>(
                        ref Unsafe.As<float, byte>(ref Unsafe.Add(ref yRef, i)));
                    var vp = Unsafe.ReadUnaligned<System.Numerics.Vector<float>>(
                        ref Unsafe.As<float, byte>(ref Unsafe.Add(ref pRef, i)));
                    if (System.Numerics.Vector.EqualsAll(vy, vZero)
                        && System.Numerics.Vector.EqualsAll(vp, vp))
                    {
                        continue;
                    }

                    int end = i + vecSize;
                    for (int j = i; j < end; j++)
                    {
                        float y = Unsafe.Add(ref yRef, j);
                        float p = Unsafe.Add(ref pRef, j);
                        if (y == 0f && !float.IsNaN(p)) continue;
                        sum += y * LogProbability(p);
                    }
                }
            }

            for (; i < n; i++)
            {
                float y = Unsafe.Add(ref yRef, i);
                float p = Unsafe.Add(ref pRef, i);
                if (y == 0f && !float.IsNaN(p)) continue;
                sum += y * LogProbability(p);
            }

            float res = (float)(-(sum / n));
            return Unsafe.As<float, T>(ref res);
        }
    }
}
