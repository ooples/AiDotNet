using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.KnowledgeDistillation.Privileged;

/// <summary>Shared engine-op building blocks of the privileged-distillation components.</summary>
/// <typeparam name="T">The numeric type.</typeparam>
internal static class PrivilegedDistillationOps<T>
{
    private static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();

    private static IEngine Engine => AiDotNetEngine.Current;

    private static bool CanUseDirectCpuReal()
        => AiDotNetEngine.Current.GetType() == typeof(CpuEngine)
            && !GraphMode.IsActive
            && GradientTape<T>.Current is null
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float));

    /// <summary>
    /// <c>(value - pivot) * invT</c>, falling back to <c>value * invT - pivot * invT</c> when the unscaled
    /// difference overflows but both operands are finite (logits <c>[-1e308, 1e308]</c>), matching the engine
    /// path, which scales before centering.
    /// </summary>
    private static double CenterThenScale(double value, double pivot, double invT)
    {
        double diff = value - pivot;
        if (double.IsInfinity(diff) && !double.IsInfinity(value) && !double.IsInfinity(pivot))
        {
            return value * invT - pivot * invT;
        }

        return diff * invT;
    }

    private static bool IsDense(Tensor<T> tensor)
        => tensor is not SparseTensor<T> && tensor.IsContiguous && !tensor.HasPendingGpuData;

    /// <summary>Views a tensor as <c>[rows, width]</c>, checking its size; <paramref name="width"/> 0 keeps the last axis.</summary>
    public static Tensor<T> As2D(Tensor<T> tensor, int width, string name)
    {
        if (tensor is null) throw new ArgumentNullException(name);
        if (tensor.Rank == 0)
            throw new ArgumentException("A scalar tensor is not a batch of rows.", name);
        int cols = width > 0 ? width : (tensor.Rank <= 1 ? tensor.Length : tensor.Shape[tensor.Rank - 1]);
        if (cols <= 0 || tensor.Length == 0 || tensor.Length % cols != 0)
            throw new ArgumentException(
                $"A tensor of shape [{string.Join(",", tensor.Shape.ToArray())}] is not a batch of rows of width {cols}.", name);
        if (tensor.Rank == 2 && tensor.Shape[1] == cols)
            return tensor;
        if (tensor.Rank != 1 && tensor.Shape[tensor.Rank - 1] != cols)
            throw new ArgumentException(
                $"A tensor of shape [{string.Join(",", tensor.Shape.ToArray())}] does not end in an axis of width {cols}.", name);
        return Engine.Reshape(tensor, new[] { tensor.Length / cols, cols });
    }

    /// <summary>
    /// Checks that <paramref name="targets"/> has exactly the <c>[rows, outputs]</c> shape of <paramref name="logits"/>,
    /// so no target is broadcast across rows or outputs.
    /// </summary>
    public static void RequireMatchingRows(Tensor<T> logits, Tensor<T> targets)
    {
        if (logits is null) throw new ArgumentNullException(nameof(logits));
        if (targets is null) throw new ArgumentNullException(nameof(targets));
        if (logits.Rank != 2)
            throw new ArgumentException(
                $"Logits must be [rows, outputs]; got [{string.Join(",", logits.Shape.ToArray())}].", nameof(logits));
        if (targets.Rank != 2 || targets.Shape[0] != logits.Shape[0] || targets.Shape[1] != logits.Shape[1])
            throw new ArgumentException(
                $"Targets [{string.Join(",", targets.Shape.ToArray())}] must match the logits [{string.Join(",", logits.Shape.ToArray())}] exactly.",
                nameof(targets));
    }

    /// <summary>Checks that a per-sample tensor holds exactly one value per row: shape <c>[rows]</c>.</summary>
    public static void RequirePerRow(Tensor<T> perRow, int rows, string name)
    {
        if (perRow is null) throw new ArgumentNullException(name);
        if (perRow.Rank != 1 || perRow.Shape[0] != rows)
            throw new ArgumentException(
                $"Expected one value per row, shape [{rows}]; got [{string.Join(",", perRow.Shape.ToArray())}].", name);
    }

    /// <summary>Per-row cross-entropy <c>-sum_c targets * log_softmax(logits)</c>, <c>[rows]</c>.</summary>
    public static Tensor<T> SoftmaxCrossEntropyPerRow(Tensor<T> logits, Tensor<T> targets)
    {
        RequireMatchingRows(logits, targets);
        int rows = logits.Shape[0];
        int cols = logits.Shape[1];
        if (rows > 0 && cols > 0 && CanUseDirectCpuReal() && IsDense(logits) && IsDense(targets))
        {
            var result = new Tensor<T>(new[] { rows });
            if (typeof(T) == typeof(double))
            {
                ref double lRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(logits.AsSpan()));
                ref double tRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(targets.AsSpan()));
                ref double rRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                for (int r = 0; r < rows; r++)
                {
                    int off = r * cols;
                    double max = Unsafe.Add(ref lRef, off);
                    for (int c = 1; c < cols; c++)
                    {
                        double v = Unsafe.Add(ref lRef, off + c);
                        if (v > max) max = v;
                    }

                    double sumExp = 0.0;
                    for (int c = 0; c < cols; c++)
                    {
                        sumExp += Math.Exp(Unsafe.Add(ref lRef, off + c) - max);
                    }

                    // (logit - max) - log(sumExp): adding the log correction to max first rounds it away
                    // for large common offsets (logits [1e20, 1e20] would lose log 2).
                    double logDenominator = Math.Log(sumExp);
                    double acc = 0.0;
                    for (int c = 0; c < cols; c++)
                    {
                        acc += Unsafe.Add(ref tRef, off + c) * ((Unsafe.Add(ref lRef, off + c) - max) - logDenominator);
                    }

                    Unsafe.Add(ref rRef, r) = -acc;
                }
            }
            else
            {
                ref float lRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(logits.AsSpan()));
                ref float tRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(targets.AsSpan()));
                ref float rRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                for (int r = 0; r < rows; r++)
                {
                    int off = r * cols;
                    double max = Unsafe.Add(ref lRef, off);
                    for (int c = 1; c < cols; c++)
                    {
                        double v = Unsafe.Add(ref lRef, off + c);
                        if (v > max) max = v;
                    }

                    double sumExp = 0.0;
                    for (int c = 0; c < cols; c++)
                    {
                        sumExp += Math.Exp(Unsafe.Add(ref lRef, off + c) - max);
                    }

                    // (logit - max) - log(sumExp): adding the log correction to max first rounds it away
                    // for large common offsets (logits [1e20, 1e20] would lose log 2).
                    double logDenominator = Math.Log(sumExp);
                    double acc = 0.0;
                    for (int c = 0; c < cols; c++)
                    {
                        acc += Unsafe.Add(ref tRef, off + c) * ((Unsafe.Add(ref lRef, off + c) - max) - logDenominator);
                    }

                    Unsafe.Add(ref rRef, r) = (float)(-acc);
                }
            }

            return result;
        }

        var logProbs = Engine.TensorLogSoftmax(logits, 1);
        return Engine.TensorNegate(Engine.ReduceSum(Engine.TensorMultiply(targets, logProbs), new[] { 1 }, keepDims: false));
    }

    /// <summary>
    /// Per-row <c>KL(softmax(p / t) || softmax(q / t))</c>, <c>[rows]</c>; gradients flow only through <paramref name="q"/>
    /// when <paramref name="p"/> is a constant.
    /// </summary>
    public static Tensor<T> KlPerRow(Tensor<T> p, Tensor<T> q, double temperature)
    {
        if (p.Rank == 2 && q.Rank == 2
            && p.Shape[0] == q.Shape[0] && p.Shape[1] == q.Shape[1]
            && p.Shape[0] > 0 && p.Shape[1] > 0
            && !double.IsNaN(temperature) && !double.IsInfinity(temperature) && temperature != 0.0
            && CanUseDirectCpuReal() && IsDense(p) && IsDense(q))
        {
            int rows = p.Shape[0];
            int cols = p.Shape[1];
            double invT = 1.0 / temperature;
            var result = new Tensor<T>(new[] { rows });
            if (typeof(T) == typeof(double))
            {
                    ref double pRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(p.AsSpan()));
                    ref double qRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(q.AsSpan()));
                    ref double rRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                    for (int r = 0; r < rows; r++)
                    {
                        int off = r * cols;
                        double maxP = Unsafe.Add(ref pRef, off);
                        double maxQ = Unsafe.Add(ref qRef, off);
                        for (int c = 1; c < cols; c++)
                        {
                            double vp = Unsafe.Add(ref pRef, off + c);
                            double vq = Unsafe.Add(ref qRef, off + c);
                            if (vp > maxP) maxP = vp;
                            if (vq > maxQ) maxQ = vq;
                        }

                        if (invT < 0.0)
                        {
                            maxP = Unsafe.Add(ref pRef, off);
                            maxQ = Unsafe.Add(ref qRef, off);
                            for (int c = 1; c < cols; c++)
                            {
                                double vp = Unsafe.Add(ref pRef, off + c);
                                double vq = Unsafe.Add(ref qRef, off + c);
                                if (vp < maxP) maxP = vp;
                                if (vq < maxQ) maxQ = vq;
                            }
                        }

                        double sumExpP = 0.0;
                        double sumExpQ = 0.0;
                        double weightedDiff = 0.0;
                        for (int c = 0; c < cols; c++)
                        {
                            double dp = CenterThenScale(Unsafe.Add(ref pRef, off + c), maxP, invT);
                            double dq = CenterThenScale(Unsafe.Add(ref qRef, off + c), maxQ, invT);
                            double ep = Math.Exp(dp);
                            sumExpP += ep;
                            sumExpQ += Math.Exp(dq);
                            weightedDiff += ep * (dp - dq);
                        }

                        double logRatio = Math.Log(sumExpQ / sumExpP);
                        Unsafe.Add(ref rRef, r) = weightedDiff / sumExpP + logRatio;
                    }
                }
                else
                {
                    ref float pRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(p.AsSpan()));
                    ref float qRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(q.AsSpan()));
                    ref float rRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                    for (int r = 0; r < rows; r++)
                    {
                        int off = r * cols;
                        double maxP = Unsafe.Add(ref pRef, off);
                        double maxQ = Unsafe.Add(ref qRef, off);
                        for (int c = 1; c < cols; c++)
                        {
                            double vp = Unsafe.Add(ref pRef, off + c);
                            double vq = Unsafe.Add(ref qRef, off + c);
                            if (vp > maxP) maxP = vp;
                            if (vq > maxQ) maxQ = vq;
                        }

                        if (invT < 0.0)
                        {
                            maxP = Unsafe.Add(ref pRef, off);
                            maxQ = Unsafe.Add(ref qRef, off);
                            for (int c = 1; c < cols; c++)
                            {
                                double vp = Unsafe.Add(ref pRef, off + c);
                                double vq = Unsafe.Add(ref qRef, off + c);
                                if (vp < maxP) maxP = vp;
                                if (vq < maxQ) maxQ = vq;
                            }
                        }

                        double sumExpP = 0.0;
                        double sumExpQ = 0.0;
                        double weightedDiff = 0.0;
                        for (int c = 0; c < cols; c++)
                        {
                            double dp = CenterThenScale(Unsafe.Add(ref pRef, off + c), maxP, invT);
                            double dq = CenterThenScale(Unsafe.Add(ref qRef, off + c), maxQ, invT);
                            double ep = Math.Exp(dp);
                            sumExpP += ep;
                            sumExpQ += Math.Exp(dq);
                            weightedDiff += ep * (dp - dq);
                        }

                        double logRatio = Math.Log(sumExpQ / sumExpP);
                        Unsafe.Add(ref rRef, r) = (float)(weightedDiff / sumExpP + logRatio);
                    }
                }

            return result;
        }

        T invTScalar = NumOps.FromDouble(1.0 / temperature);
        var logPTensor = Engine.TensorLogSoftmax(Engine.TensorMultiplyScalar(p, invTScalar), 1);
        var logQTensor = Engine.TensorLogSoftmax(Engine.TensorMultiplyScalar(q, invTScalar), 1);
        var perClass = Engine.TensorMultiply(Engine.TensorExp(logPTensor), Engine.TensorSubtract(logPTensor, logQTensor));
        return Engine.ReduceSum(perClass, new[] { 1 }, keepDims: false);
    }

    /// <summary>Mean of a <c>[rows]</c> tensor as a one-element tensor.</summary>
    public static Tensor<T> Mean(Tensor<T> perRow)
    {
        if (perRow.Rank == 1 && CanUseDirectCpuReal() && IsDense(perRow))
        {
            int len = perRow.Length;
            double sum = 0.0;
            if (len > 0)
            {
                if (typeof(T) == typeof(double))
                {
                    ref double sRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(perRow.AsSpan()));
                    for (int i = 0; i < len; i++) sum += Unsafe.Add(ref sRef, i);
                }
                else
                {
                    ref float sRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(perRow.AsSpan()));
                    for (int i = 0; i < len; i++) sum += Unsafe.Add(ref sRef, i);
                }
            }

            double mean = sum / Math.Max(1, len);
            var result = new Tensor<T>(Array.Empty<int>());
            if (typeof(T) == typeof(double))
            {
                Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan())) = mean;
            }
            else
            {
                Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan())) = (float)mean;
            }

            return result;
        }

        return Engine.TensorMultiplyScalar(
            Engine.ReduceSum(perRow, new[] { 0 }, keepDims: false),
            NumOps.FromDouble(1.0 / Math.Max(1, perRow.Length)));
    }
}
