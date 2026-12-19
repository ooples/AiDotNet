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
/// Scale-invariant depth loss function for depth estimation training.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> This loss function is specifically designed for training depth estimation models.
/// It handles the inherent scale ambiguity in monocular depth estimation by focusing on the
/// relative depth relationships between pixels rather than absolute depth values.
/// </para>
/// <para>
/// <b>Technical Details:</b>
/// The loss is computed as: (1/n) * Σ(d²) - (λ/n²) * (Σd)²
/// where d = log(pred) - log(actual), and λ controls the scale-invariance penalty.
/// </para>
/// <para>
/// <b>Reference:</b> Eigen et al., "Depth Map Prediction from a Single Image using a Multi-Scale Deep Network"
/// </para>
/// </remarks>
[LossCategory(LossCategory.Regression)]
[LossTask(LossTask.DepthEstimation)]
[LossProperty(IsNonNegative = true, ZeroForIdentical = true, ExpectedOutput = OutputType.Continuous)]
public class ScaleInvariantDepthLoss<T> : LossFunctionBase<T>
{
    private readonly double _lambda;

    /// <summary>
    /// Initializes a new instance of the ScaleInvariantDepthLoss class.
    /// </summary>
    /// <param name="lambda">The scale-invariance weight (default: 0.5). Higher values increase scale invariance.</param>
    public ScaleInvariantDepthLoss(double lambda = 0.5)
    {
        _lambda = lambda;
    }

    /// <inheritdoc/>
    public override T CalculateLoss(Vector<T> predicted, Vector<T> actual)
    {
        ValidateVectorLengths(predicted, actual);

        // The reported loss is the trained loss: one implementation, one log guard (log|x + 1e-7|). The two used to
        // guard differently (log(x + 1e-8) here), so for zero or negative predictions they disagreed by orders of
        // magnitude.
        var loss = ComputeTapeLoss(predicted.AsTensor(), actual.AsTensor());
        return loss.Length == 0 ? NumOps.Zero : loss.GetFlat(0);
    }

    /// <inheritdoc />
    public override Tensor<T> ComputeTapeLoss(Tensor<T> predicted, Tensor<T> target)
    {
        // Untracked plain-CPU evaluation (CalculateLoss, metrics): one fused pass over both spans with the same guard,
        // log|x + 1e-7|, as the engine expression below. Recording, graph capture and other engines take that expression.
        if (Engine.GetType() == typeof(CpuEngine)
            && !GraphMode.IsActive
            && GradientTape<T>.Current is null
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float))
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
            if (TryComputeDirectCpu(predicted.AsSpan(), target.AsSpan(), _lambda, out T value))
            {
                var scalar = TensorAllocator.Rent<T>(Array.Empty<int>());
                MemoryMarshal.GetReference(scalar.AsWritableSpan()) = value;
                return scalar;
            }
        }

        // Scale-invariant: mean(d²) - lambda/n² * sum(d)²  where d = log(pred) - log(target)
        var safePred = Engine.TensorAbs(Engine.TensorAddScalar(predicted, NumOps.FromDouble(1e-7)));
        var safeTarget = Engine.TensorAbs(Engine.TensorAddScalar(target, NumOps.FromDouble(1e-7)));
        var logPred = Engine.TensorLog(safePred);
        var logTarget = Engine.TensorLog(safeTarget);
        var d = Engine.TensorSubtract(logPred, logTarget);
        var dSquared = Engine.TensorMultiply(d, d);
        var allAxes = Enumerable.Range(0, d.Shape.Length).ToArray();
        double n = d.Length > 0 ? d.Length : 1.0;
        var meanDSq = Engine.ReduceMean(dSquared, allAxes, keepDims: false);
        // Σd is computed as mean(d)·n rather than ReduceSum(d): for a full reduction (all axes,
        // keepDims=false) ReduceMean and ReduceSum can return DIFFERENT ranks (scalar [] vs [1]),
        // and subtracting the two mismatched-rank terms threw "Tensor shapes must match. Got [1] and []".
        // Deriving both terms from ReduceMean keeps them the same rank. Mathematically identical:
        // (λ/n²)·(Σd)² = (λ/n²)·(n·mean(d))² and mean(d²) is unchanged.
        var meanD = Engine.ReduceMean(d, allAxes, keepDims: false);
        var sumD = Engine.TensorMultiplyScalar(meanD, NumOps.FromDouble(n));
        var sumDSq = Engine.TensorMultiply(sumD, sumD);
        var scaledSumDSq = Engine.TensorMultiplyScalar(sumDSq, NumOps.FromDouble(_lambda / (n * n)));
        return Engine.TensorSubtract(meanDSq, scaledSumDSq);
    }

    // mean(d^2) - lambda * mean(d)^2 with d = log|p + 1e-7| - log|y + 1e-7|, accumulated in double; the same value
    // as the engine expression's mean(d^2) - lambda/n^2 * (n * mean(d))^2. A guarded value that is zero or NaN is left
    // to the engine path (false), whose vectorized log maps zero to a finite value rather than -infinity.
    private static bool TryComputeDirectCpu(ReadOnlySpan<T> predicted, ReadOnlySpan<T> target, double lambda, out T value)
    {
        value = default!;
        const double Guard = 1e-7;
        const float GuardF = 1e-7f;
        int n = predicted.Length;
        double sumD = 0.0, sumDSq = 0.0;
        if (typeof(T) == typeof(double))
        {
            ref double p = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(predicted));
            ref double y = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(target));
            for (int i = 0; i < n; i++)
            {
                double a = Math.Abs(Unsafe.Add(ref p, i) + Guard), b = Math.Abs(Unsafe.Add(ref y, i) + Guard);
                if (!(a > 0) || !(b > 0)) return false;
                double d = Math.Log(a) - Math.Log(b);
                sumD += d;
                sumDSq += d * d;
            }
        }
        else
        {
            ref float p = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(predicted));
            ref float y = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(target));
            for (int i = 0; i < n; i++)
            {
                // The guard is added in float, as the engine's float AddScalar does, then the log is taken in double.
                float a = Math.Abs(Unsafe.Add(ref p, i) + GuardF), b = Math.Abs(Unsafe.Add(ref y, i) + GuardF);
                if (!(a > 0) || !(b > 0)) return false;
                double d = Math.Log(a) - Math.Log(b);
                sumD += d;
                sumDSq += d * d;
            }
        }

        double meanD = sumD / n;
        double result = sumDSq / n - lambda * meanD * meanD;
        if (typeof(T) == typeof(float))
        {
            float single = (float)result;
            value = Unsafe.As<float, T>(ref single);
        }
        else
        {
            value = Unsafe.As<double, T>(ref result);
        }

        return true;
    }
}
