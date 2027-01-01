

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
/// Implements the Kullback-Leibler Divergence, a measure of how one probability distribution differs from another.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> Kullback-Leibler (KL) Divergence measures how one probability distribution differs from another.
/// It's often interpreted as the "information loss" when using one distribution to approximate another.
/// 
/// The formula is: KL(P||Q) = sum(P(i) * log(P(i)/Q(i))
/// Where:
/// - P is the true distribution
/// - Q is the approximating distribution
/// 
/// Key properties:
/// - It's always non-negative (zero only when the distributions are identical)
/// - It's not symmetric: KL(P||Q) ? KL(Q||P)
/// - It's not a true distance metric due to this asymmetry
/// 
/// KL divergence is commonly used in:
/// - Variational Autoencoders (VAEs)
/// - Reinforcement learning algorithms
/// - Information theory applications
/// - Distribution approximation tasks
/// 
/// When training models, KL divergence helps push the predicted distribution (Q) to match the target distribution (P).
/// </para>
/// </remarks>
[LossCategory(LossCategory.Regularization)]
[LossCategory(LossCategory.Generation)]
[LossTask(LossTask.ImageGeneration)]
[LossTask(LossTask.TextGeneration)]
// KL is only non-negative / monotonic in error when both P and Q are normalized probability
// distributions, so the generated tests must feed ProbabilityDistribution vectors (the Continuous
// default is unnormalized and makes sum(P·log(P/Q)) negative). And the unconstrained derivative
// -P/Q is -1 at the identity (not zero), so ZeroDerivativeForIdentical is false.
[LossProperty(IsNonNegative = true, ZeroForIdentical = true, ZeroDerivativeForIdentical = false, RequiresProbabilityInputs = true, TestInputFormat = LossTestInputFormat.ProbabilityDistribution, ExpectedOutput = OutputType.Probabilities)]
public class KullbackLeiblerDivergence<T> : LossFunctionBase<T>
{
    /// <summary>
    /// Initializes a new instance of the KullbackLeiblerDivergence class.
    /// </summary>
    public KullbackLeiblerDivergence()
    {
    }

    /// <summary>
    /// Calculates the Kullback-Leibler Divergence between predicted and actual probability distributions.
    /// </summary>
    /// <param name="predicted">The predicted probability distribution.</param>
    /// <param name="actual">The actual (target) probability distribution.</param>
    /// <returns>The KL divergence value.</returns>
    public override T CalculateLoss(Vector<T> predicted, Vector<T> actual)
    {
        ValidateVectorLengths(predicted, actual);

        if (predicted.Length > 0 && CanUseDirectCpu())
        {
            return CalculateLossDirectCpu(predicted.AsSpan(), actual.AsSpan());
        }

        // KL(P||Q) = sum(P(i) * log(P(i)/Q(i))
        var p = actual.AsTensor();
        var ratio = SafeDivideTensor(p, predicted.AsTensor(), NumericalStabilityHelper.SmallEpsilon);
        T sum = Engine.TensorSum(Engine.TensorMultiply(p, SafeLogTensor(ratio, NumericalStabilityHelper.SmallEpsilon)));

        return sum;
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
            return ComputeTapeLossDirectCpu(predicted.AsSpan(), target.AsSpan());
        }

        // KL = sum(target * log(target / predicted))
        var eps = NumOps.FromDouble(1e-7);
        var safePred = Engine.TensorAddScalar(predicted, eps);
        var safeTarget = Engine.TensorAddScalar(target, eps);
        var ratio = Engine.TensorDivide(safeTarget, safePred);
        var logRatio = Engine.TensorLog(ratio);
        var product = Engine.TensorMultiply(safeTarget, logRatio);
        var allAxes = Enumerable.Range(0, product.Shape.Length).ToArray();
        return Engine.ReduceSum(product, allAxes, keepDims: false);
    }

    private bool CanUseDirectCpu()
    {
        return Engine.GetType() == typeof(CpuEngine)
            && !GraphMode.IsActive
            && GradientTape<T>.Current is null
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float));
    }

    private static T CalculateLossDirectCpu(ReadOnlySpan<T> qSpan, ReadOnlySpan<T> pSpan)
    {
        int n = pSpan.Length;
        double eps = NumericalStabilityHelper.SmallEpsilon;
        double sum = 0.0;
        if (typeof(T) == typeof(double))
        {
            ref double qRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(qSpan));
            ref double pRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(pSpan));
            for (int i = 0; i < n; i++)
            {
                double p = Unsafe.Add(ref pRef, i);
                if (p == 0.0) continue;
                double q = Unsafe.Add(ref qRef, i);
                double safeQ = Math.Abs(q) < eps ? (q < 0.0 ? -eps : eps) : q;
                double ratio = p / safeQ;
                sum += p * Math.Log(ratio > eps ? ratio : eps);
            }

            return Unsafe.As<double, T>(ref sum);
        }
        else
        {
            ref float qRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(qSpan));
            ref float pRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(pSpan));
            for (int i = 0; i < n; i++)
            {
                double p = Unsafe.Add(ref pRef, i);
                if (p == 0.0) continue;
                double q = Unsafe.Add(ref qRef, i);
                double safeQ = Math.Abs(q) < eps ? (q < 0.0 ? -eps : eps) : q;
                double ratio = p / safeQ;
                sum += p * Math.Log(ratio > eps ? ratio : eps);
            }

            float res = (float)sum;
            return Unsafe.As<float, T>(ref res);
        }
    }

    private static Tensor<T> ComputeTapeLossDirectCpu(ReadOnlySpan<T> qSpan, ReadOnlySpan<T> pSpan)
    {
        int n = pSpan.Length;
        const double eps = 1e-7;
        double sum = 0.0;
        if (typeof(T) == typeof(double))
        {
            ref double qRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(qSpan));
            ref double pRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(pSpan));
            for (int i = 0; i < n; i++)
            {
                double sp = Unsafe.Add(ref pRef, i) + eps;
                double sq = Unsafe.Add(ref qRef, i) + eps;
                sum += sp * Math.Log(sp / sq);
            }

            var scalar = TensorAllocator.Rent<T>(Array.Empty<int>());
            Unsafe.As<T, double>(ref MemoryMarshal.GetReference(scalar.AsWritableSpan())) = sum;
            return scalar;
        }
        else
        {
            ref float qRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(qSpan));
            ref float pRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(pSpan));
            for (int i = 0; i < n; i++)
            {
                double sp = Unsafe.Add(ref pRef, i) + eps;
                double sq = Unsafe.Add(ref qRef, i) + eps;
                sum += sp * Math.Log(sp / sq);
            }

            var scalar = TensorAllocator.Rent<T>(Array.Empty<int>());
            Unsafe.As<T, float>(ref MemoryMarshal.GetReference(scalar.AsWritableSpan())) = (float)sum;
            return scalar;
        }
    }
}
