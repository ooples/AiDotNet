

using System;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.Helpers;

namespace AiDotNet.LossFunctions;

/// <summary>
/// Implements the Dice loss function, commonly used for image segmentation tasks.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> Dice loss measures the overlap between predicted and actual segments in an image.
/// It's based on the Dice coefficient (also known as F1 score), which is a statistical measure of similarity.
/// 
/// The formula is: DiceLoss = 1 - (2 * intersection) / (sum of predicted + sum of actual)
/// 
/// Where:
/// - intersection is the sum of element-wise multiplication of predicted and actual values
/// - A value of 0 means perfect overlap (ideal predictions)
/// - A value of 1 means no overlap at all (worst predictions)
/// 
/// Key properties:
/// - It's ideal for problems where the positive class (what you're trying to detect) is rare
/// - Handles imbalanced data better than cross-entropy in many cases
/// - Focuses on maximizing the overlap between predictions and ground truth
/// - Commonly used in medical image segmentation, satellite imagery, and other segmentation tasks
/// 
/// Unlike cross-entropy, which treats each pixel independently, Dice loss considers the global
/// relationship between predicted and actual masks, which often leads to better segmentation results.
/// </para>
/// </remarks>
[LossCategory(LossCategory.Segmentation)]
[LossTask(LossTask.SemanticSegmentation)]
[LossTask(LossTask.InstanceSegmentation)]
[LossProperty(IsNonNegative = true, ZeroForIdentical = false, HandlesImbalancedData = true, RequiresProbabilityInputs = true, TestInputFormat = LossTestInputFormat.SegmentationMask, ExpectedOutput = OutputType.Probabilities)]
public class DiceLoss<T> : LossFunctionBase<T>
{
    /// <summary>
    /// Initializes a new instance of the DiceLoss class.
    /// </summary>
    public DiceLoss()
    {
    }

    /// <summary>
    /// Calculates the Dice loss between predicted and actual values.
    /// </summary>
    /// <param name="predicted">The predicted values (typically probabilities between 0 and 1).</param>
    /// <param name="actual">The actual (target) values (typically 0 or 1).</param>
    /// <returns>The Dice loss value.</returns>
    public override T CalculateLoss(Vector<T> predicted, Vector<T> actual)
    {
        ValidateVectorLengths(predicted, actual);

        T intersection = Engine.DotProduct(predicted, actual);

        T sumPredicted = Engine.Sum(predicted);
        T sumActual = Engine.Sum(actual);

        // Use NumericalStabilityHelper.SafeDiv to prevent division by zero.
        T denominator = NumOps.Add(sumPredicted, sumActual);
        T diceCoefficient = NumericalStabilityHelper.SafeDiv(
            NumOps.Multiply(NumOps.FromDouble(2), intersection),
            denominator,
            NumericalStabilityHelper.SmallEpsilon
        );

        return NumOps.Subtract(NumOps.One, diceCoefficient);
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
            T val = ComputeDiceLossDirectCpu(predicted.AsSpan(), target.AsSpan());
            var scalar = TensorAllocator.Rent<T>(Array.Empty<int>());
            MemoryMarshal.GetReference(scalar.AsWritableSpan()) = val;
            return scalar;
        }

        // Dice = 1 - (2 * intersection) / (|pred| + |target|). Add only the same tiny
        // denominator guard used by CalculateLoss: Laplace +1 smoothing changes the public loss
        // (including no-overlap and fitness scores), while epsilon keeps the empty-mask backward
        // path finite without a material change for non-empty masks.
        var intersection = Engine.TensorMultiply(predicted, target);
        var allAxes = Enumerable.Range(0, intersection.Shape.Length).ToArray();
        var interSum = Engine.ReduceSum(intersection, allAxes, keepDims: false);
        var predSum = Engine.ReduceSum(predicted, allAxes, keepDims: false);
        var targSum = Engine.ReduceSum(target, allAxes, keepDims: false);
        var twoInter = Engine.TensorMultiplyScalar(interSum, NumOps.FromDouble(2.0));
        var numerator = twoInter;
        var denominator = Engine.TensorAddScalar(
            Engine.TensorAdd(predSum, targSum),
            NumOps.FromDouble(NumericalStabilityHelper.SmallEpsilon));

        // Rank-0 [] like every other ComputeTapeLoss (CompositeLoss sums terms and requires matching shapes). Dice used
        // to reshape to [1] because a rank-0 divide's BACKWARD received a [1] seed gradient and threw "Tensor shapes must
        // match. Got [1] and []"; AiDotNet.Tensors #1287 (0.137+) seeds the backward with the loss's own shape, so the
        // workaround now only made Dice disagree with the focal term in the SAM composite.
        var dice = Engine.TensorDivide(numerator, denominator);
        return Engine.ScalarMinusTensor(NumOps.One, dice);
    }

    private bool CanUseDirectCpu()
    {
        return Engine.GetType() == typeof(CpuEngine)
            && !GraphMode.IsActive
            && GradientTape<T>.Current is null
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float));
    }

    private static T ComputeDiceLossDirectCpu(ReadOnlySpan<T> pSpan, ReadOnlySpan<T> tSpan)
    {
        int n = pSpan.Length;
        double interSum = 0.0;
        double predSum = 0.0;
        double targSum = 0.0;
        if (typeof(T) == typeof(double))
        {
            ref double pRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(pSpan));
            ref double tRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(tSpan));
            for (int i = 0; i < n; i++)
            {
                double p = Unsafe.Add(ref pRef, i);
                double t = Unsafe.Add(ref tRef, i);
                interSum += p * t;
                predSum += p;
                targSum += t;
            }

            double denom = predSum + targSum + NumericalStabilityHelper.SmallEpsilon;
            double res = 1.0 - (2.0 * interSum) / denom;
            return Unsafe.As<double, T>(ref res);
        }
        else
        {
            ref float pRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(pSpan));
            ref float tRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(tSpan));
            for (int i = 0; i < n; i++)
            {
                double p = Unsafe.Add(ref pRef, i);
                double t = Unsafe.Add(ref tRef, i);
                interSum += p * t;
                predSum += p;
                targSum += t;
            }

            double denom = predSum + targSum + (double)(float)NumericalStabilityHelper.SmallEpsilon;
            float res = (float)(1.0 - (2.0 * interSum) / denom);
            return Unsafe.As<float, T>(ref res);
        }
    }
}
