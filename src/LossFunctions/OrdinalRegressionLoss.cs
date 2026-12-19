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
/// Implements the Ordinal Regression Loss function for predicting ordered categories.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> Ordinal Regression is used when predicting categories that have a meaningful order.
/// Examples include:
/// - Ratings (poor, fair, good, excellent)
/// - Education levels (elementary, middle, high school, college)
/// - Severity levels (mild, moderate, severe)
/// 
/// Unlike regular classification, ordinal regression takes into account that being off by one category
/// is better than being off by multiple categories. For example, predicting "good" when the actual 
/// rating is "fair" is a smaller error than predicting "excellent".
/// 
/// The ordinal regression loss uses a series of binary classifiers, one for each threshold between
/// adjacent categories. For example, with categories [1,2,3,4,5], there are four classifiers:
/// - Is the rating > 1?
/// - Is the rating > 2?
/// - Is the rating > 3?
/// - Is the rating > 4?
/// 
/// This approach preserves the ordering information in the categories during training.
/// </para>
/// </remarks>
[LossCategory(LossCategory.Classification)]
[LossTask(LossTask.MultiClass)]
[LossProperty(IsNonNegative = true, ZeroForIdentical = true, ExpectedOutput = OutputType.Probabilities)]
public class OrdinalRegressionLoss<T> : LossFunctionBase<T>
{
    /// <summary>
    /// The number of classes or categories in the ordinal scale.
    /// </summary>
    private readonly int _numClasses;

    /// <summary>
    /// Small value to prevent numerical instability.
    /// </summary>
    private readonly T _epsilon;

    /// <summary>
    /// Initializes a new instance of the OrdinalRegressionLoss class.
    /// </summary>
    /// <param name="numClasses">The number of classes or categories in the ordinal scale.</param>
    public OrdinalRegressionLoss(int numClasses)
    {
        if (numClasses < 2)
        {
            throw new ArgumentException("Number of classes must be at least 2 for ordinal regression.");
        }

        _numClasses = numClasses;
        _epsilon = NumOps.FromDouble(1e-15);
    }

    /// <summary>
    /// Calculates the Ordinal Regression Loss between predicted and actual values.
    /// </summary>
    /// <param name="predicted">The predicted values vector.</param>
    /// <param name="actual">The actual (ground truth) values vector, typically integers representing ordinal categories.</param>
    /// <returns>The ordinal regression loss value.</returns>
    public override T CalculateLoss(Vector<T> predicted, Vector<T> actual)
    {
        ValidateVectorLengths(predicted, actual);

        if (predicted.Length > 0 && CanUseDirectCpu())
        {
            return ComputeOrdinalLogisticDirectCpu(predicted.AsSpan(), actual.AsSpan(), _numClasses - 1);
        }

        // One row per sample, one column per threshold j = 0..numClasses-2.
        int n = predicted.Length;
        int thresholdCount = _numClasses - 1;
        var gridShape = new[] { n, thresholdCount };
        var thresholds = Engine.TensorBroadcastTo(Engine.TensorArange<T>(0, thresholdCount, 1), gridShape);
        var actualGrid = Engine.TensorBroadcastTo(Engine.Reshape(actual.AsTensor(), new[] { n, 1 }), gridShape);
        var predictedGrid = Engine.TensorBroadcastTo(Engine.Reshape(predicted.AsTensor(), new[] { n, 1 }), gridShape);

        // Binary indicator: 1 if actual > j, 0 otherwise
        var indicator = Engine.TensorGreaterThan(actualGrid, thresholds);

        // Binary logistic loss for each threshold: log(1 + exp(-indicator * predicted))
        var expTerm = Engine.TensorExp(Engine.TensorNegate(Engine.TensorMultiply(indicator, predictedGrid)));
        var logTerm = Engine.TensorLog(Engine.TensorAddScalar(expTerm, NumOps.One));
        T loss = Engine.TensorSum(logTerm);

        return loss;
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
            T val = ComputeBceDirectCpu(predicted.AsSpan(), target.AsSpan());
            var scalar = TensorAllocator.Rent<T>(Array.Empty<int>());
            MemoryMarshal.GetReference(scalar.AsWritableSpan()) = val;
            return scalar;
        }

        // Ordinal regression: sum of BCE over cumulative thresholds
        var clamped = Engine.TensorClamp(predicted, NumOps.FromDouble(1e-7), NumOps.FromDouble(1.0 - 1e-7));
        var logP = Engine.TensorLog(clamped);
        var oneMinusP = Engine.ScalarMinusTensor(NumOps.One, clamped);
        var logOneMinusP = Engine.TensorLog(oneMinusP);
        var oneMinusT = Engine.ScalarMinusTensor(NumOps.One, target);
        var term1 = Engine.TensorMultiply(target, logP);
        var term2 = Engine.TensorMultiply(oneMinusT, logOneMinusP);
        var sum = Engine.TensorAdd(term1, term2);
        var allAxes = Enumerable.Range(0, sum.Shape.Length).ToArray();
        var mean = Engine.ReduceMean(sum, allAxes, keepDims: false);
        return Engine.TensorNegate(mean);
    }

    private bool CanUseDirectCpu()
    {
        return Engine.GetType() == typeof(CpuEngine)
            && !GraphMode.IsActive
            && GradientTape<T>.Current is null
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float));
    }

    private static T ComputeOrdinalLogisticDirectCpu(ReadOnlySpan<T> pSpan, ReadOnlySpan<T> ySpan, int thresholdCount)
    {
        int n = pSpan.Length;
        double log2 = Math.Log(2.0);
        double total = 0.0;
        if (typeof(T) == typeof(double))
        {
            ref double pRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(pSpan));
            ref double yRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(ySpan));
            for (int i = 0; i < n; i++)
            {
                double y = Unsafe.Add(ref yRef, i);
                int c = y > 0.0 ? (y > thresholdCount ? thresholdCount : (int)Math.Ceiling(y)) : 0;
                double pos = c > 0 ? c * Math.Log(1.0 + Math.Exp(-Unsafe.Add(ref pRef, i))) : 0.0;
                total += pos + (thresholdCount - c) * log2;
            }

            return Unsafe.As<double, T>(ref total);
        }
        else
        {
            ref float pRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(pSpan));
            ref float yRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(ySpan));
            for (int i = 0; i < n; i++)
            {
                double y = Unsafe.Add(ref yRef, i);
                int c = y > 0.0 ? (y > thresholdCount ? thresholdCount : (int)Math.Ceiling(y)) : 0;
                double pos = c > 0 ? c * Math.Log(1.0 + Math.Exp(-(double)Unsafe.Add(ref pRef, i))) : 0.0;
                total += pos + (thresholdCount - c) * log2;
            }

            float res = (float)total;
            return Unsafe.As<float, T>(ref res);
        }
    }

    private static T ComputeBceDirectCpu(ReadOnlySpan<T> pSpan, ReadOnlySpan<T> tSpan)
    {
        int n = pSpan.Length;
        const double eps = 1e-7;
        const double oneMinusEps = 1.0 - 1e-7;
        double sum = 0.0;
        if (typeof(T) == typeof(double))
        {
            ref double pRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(pSpan));
            ref double tRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(tSpan));
            for (int i = 0; i < n; i++)
            {
                double p = Unsafe.Add(ref pRef, i);
                double pc = p < eps ? eps : (p > oneMinusEps ? oneMinusEps : p);
                double t = Unsafe.Add(ref tRef, i);
                sum += t * Math.Log(pc) + (1.0 - t) * Math.Log(1.0 - pc);
            }

            double res = -(sum / n);
            return Unsafe.As<double, T>(ref res);
        }
        else
        {
            const float epsF = 1e-7f;
            const float oneMinusEpsF = 1.0f - 1e-7f;
            ref float pRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(pSpan));
            ref float tRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(tSpan));
            for (int i = 0; i < n; i++)
            {
                float p = Unsafe.Add(ref pRef, i);
                float pc = p < epsF ? epsF : (p > oneMinusEpsF ? oneMinusEpsF : p);
                double t = Unsafe.Add(ref tRef, i);
                sum += t * Math.Log(pc) + (1.0 - t) * Math.Log(1.0f - pc);
            }

            float res = (float)(-(sum / n));
            return Unsafe.As<float, T>(ref res);
        }
    }
}
