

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
/// Implements the Jaccard loss function, commonly used for measuring dissimilarity between sets.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> Jaccard loss measures how dissimilar two sets are. It's calculated as 1 minus 
/// the size of the intersection divided by the size of the union.
/// 
/// The formula is: 1 - |A n B| / |A ? B|
/// Where:
/// - A n B is the intersection of sets A and B (elements in both)
/// - A ? B is the union of sets A and B (elements in either)
/// 
/// For continuous values (like probabilities), the intersection is the sum of the minimum values,
/// and the union is the sum of the maximum values at each position.
/// 
/// Key properties:
/// - A value of 0 means perfect overlap (identical sets)
/// - A value of 1 means no overlap at all
/// - It's symmetric: Jaccard(A,B) = Jaccard(B,A)
/// - It's a proper distance metric, suitable for measuring dissimilarity
/// 
/// Jaccard loss is particularly useful for:
/// - Image segmentation tasks
/// - Set similarity problems
/// - Binary classification problems
/// - Tasks where the positive class is rare (imbalanced data)
/// 
/// It's often a better choice than pixel-wise losses (like MSE) for segmentation tasks 
/// because it directly optimizes for the overlap of segments.
/// </para>
/// </remarks>
[LossCategory(LossCategory.Segmentation)]
[LossTask(LossTask.SemanticSegmentation)]
[LossProperty(IsNonNegative = true, ZeroForIdentical = false, HandlesImbalancedData = true, RequiresProbabilityInputs = true, TestInputFormat = LossTestInputFormat.SegmentationMask, ExpectedOutput = OutputType.Probabilities)]
public class JaccardLoss<T> : LossFunctionBase<T>
{
    /// <summary>
    /// Initializes a new instance of the JaccardLoss class.
    /// </summary>
    public JaccardLoss()
    {
    }

    /// <summary>
    /// Calculates the Jaccard loss between predicted and actual values.
    /// </summary>
    /// <param name="predicted">The predicted values vector.</param>
    /// <param name="actual">The actual (ground truth) values vector.</param>
    /// <returns>The Jaccard loss value.</returns>
    public override T CalculateLoss(Vector<T> predicted, Vector<T> actual)
    {
        ValidateVectorLengths(predicted, actual);

        // Soft IoU (differentiable): intersection = Σ(p*a), union = Σp + Σa - Σ(p*a)
        // This is the standard formulation used by PyTorch and matches the derivative.
        T intersection = Engine.DotProduct(predicted, actual);
        T sumPredicted = Engine.Sum(predicted);
        T sumActual = Engine.Sum(actual);

        T union = NumOps.Subtract(NumOps.Add(sumPredicted, sumActual), intersection);

        // Jaccard loss = 1 - IoU
        return NumOps.Subtract(NumOps.One, NumericalStabilityHelper.SafeDiv(intersection, union, NumericalStabilityHelper.SmallEpsilon));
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
            T val = ComputeJaccardLossDirectCpu(predicted.AsSpan(), target.AsSpan());
            var scalar = TensorAllocator.Rent<T>(Array.Empty<int>());
            MemoryMarshal.GetReference(scalar.AsWritableSpan()) = val;
            return scalar;
        }

        // Match CalculateLoss exactly: soft IoU without additive smoothing. The former +1 in both
        // numerator and denominator defined a different objective, so ComputeGradient returned the
        // derivative of smoothed IoU while finite differences measured the unsmoothed value path.
        var intersection = Engine.TensorMultiply(predicted, target);
        var allAxes = Enumerable.Range(0, intersection.Shape.Length).ToArray();
        var interSum = Engine.ReduceSum(intersection, allAxes, keepDims: false);
        var predSum = Engine.ReduceSum(predicted, allAxes, keepDims: false);
        var targSum = Engine.ReduceSum(target, allAxes, keepDims: false);
        var union = Engine.TensorSubtract(Engine.TensorAdd(predSum, targSum), interSum);
        var safeUnion = Engine.TensorClampMin(
            union,
            NumOps.FromDouble(NumericalStabilityHelper.SmallEpsilon));
        var iou = Engine.TensorDivide(interSum, safeUnion);
        return Engine.ScalarMinusTensor(NumOps.One, iou);
    }

    private bool CanUseDirectCpu()
    {
        return Engine.GetType() == typeof(CpuEngine)
            && !GraphMode.IsActive
            && GradientTape<T>.Current is null
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float));
    }

    private static T ComputeJaccardLossDirectCpu(ReadOnlySpan<T> pSpan, ReadOnlySpan<T> tSpan)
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

            double eps = NumericalStabilityHelper.SmallEpsilon;
            double union = (predSum + targSum) - interSum;
            double safeUnion = union < eps ? eps : union;
            double res = 1.0 - (interSum / safeUnion);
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

            double eps = (double)(float)NumericalStabilityHelper.SmallEpsilon;
            double union = (predSum + targSum) - interSum;
            double safeUnion = union < eps ? eps : union;
            float res = (float)(1.0 - (interSum / safeUnion));
            return Unsafe.As<float, T>(ref res);
        }
    }
}
