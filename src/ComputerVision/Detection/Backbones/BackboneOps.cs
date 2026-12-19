using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using AiDotNet.Tensors;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.Helpers;

namespace AiDotNet.ComputerVision.Detection.Backbones;

/// <summary>
/// Shared tensor primitives reused by the detection backbones. Every op here must go through the
/// engine so the gradient tape records it; the ResNet stem's max pool, which used to live here as
/// an element loop, is now <see cref="AiDotNet.ComputerVision.CvTensorOps{T}.MaxPoolPadded"/>.
/// </summary>
internal static class BackboneOps<T>
{
    /// <summary>
    /// Element-wise residual addition (a + b in-place into a fresh tensor of a's shape).
    /// Validates BOTH length and rank-by-rank shape so a same-element-count but
    /// different-rank mismatch (e.g. [1,16,8,8] vs [16,8,1,8]) is caught instead
    /// of silently producing semantically-wrong activations.
    /// </summary>
    public static Tensor<T> AddResidual(Tensor<T> a, Tensor<T> b)
    {
        if (a.Length != b.Length || a._shape.Length != b._shape.Length)
            throw new InvalidOperationException(
                $"BackboneOps.AddResidual shape mismatch: [{string.Join(",", a._shape)}] vs [{string.Join(",", b._shape)}].");
        for (int axis = 0; axis < a._shape.Length; axis++)
        {
            if (a._shape[axis] != b._shape[axis])
                throw new InvalidOperationException(
                    $"BackboneOps.AddResidual shape mismatch at axis {axis}: " +
                    $"[{string.Join(",", a._shape)}] vs [{string.Join(",", b._shape)}].");
        }
        var engine = AiDotNetEngine.Current;
        if (engine.GetType() == typeof(CpuEngine)
            && !GraphMode.IsActive
            && GradientTape<T>.Current is null
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float))
            && a is not SparseTensor<T>
            && b is not SparseTensor<T>
            && a.IsContiguous
            && b.IsContiguous
            && !a.HasPendingGpuData
            && !b.HasPendingGpuData)
        {
            var dst = TensorAllocator.Rent<T>(a._shape);
            AddDirectCpu(a.AsSpan(), b.AsSpan(), dst.AsWritableSpan());
            return dst;
        }

        // Engine add, not an element loop: a residual skip that drops to scalars severs the gradient
        // for every layer before it, which in a deep backbone is nearly all of them.
        return engine.TensorAdd(a, b);
    }

    private static void AddDirectCpu(ReadOnlySpan<T> aSpan, ReadOnlySpan<T> bSpan, Span<T> dstSpan)
    {
        int len = aSpan.Length;
        if (len == 0) return;

        if (typeof(T) == typeof(double))
        {
            ref double aRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(aSpan));
            ref double bRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(bSpan));
            ref double dRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dstSpan));
            int i = 0;
            int limit = len - 3;
            for (; i < limit; i += 4)
            {
                Unsafe.Add(ref dRef, i) = Unsafe.Add(ref aRef, i) + Unsafe.Add(ref bRef, i);
                Unsafe.Add(ref dRef, i + 1) = Unsafe.Add(ref aRef, i + 1) + Unsafe.Add(ref bRef, i + 1);
                Unsafe.Add(ref dRef, i + 2) = Unsafe.Add(ref aRef, i + 2) + Unsafe.Add(ref bRef, i + 2);
                Unsafe.Add(ref dRef, i + 3) = Unsafe.Add(ref aRef, i + 3) + Unsafe.Add(ref bRef, i + 3);
            }

            for (; i < len; i++) Unsafe.Add(ref dRef, i) = Unsafe.Add(ref aRef, i) + Unsafe.Add(ref bRef, i);
        }
        else
        {
            ref float aRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(aSpan));
            ref float bRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(bSpan));
            ref float dRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dstSpan));
            int i = 0;
            int limit = len - 3;
            for (; i < limit; i += 4)
            {
                Unsafe.Add(ref dRef, i) = Unsafe.Add(ref aRef, i) + Unsafe.Add(ref bRef, i);
                Unsafe.Add(ref dRef, i + 1) = Unsafe.Add(ref aRef, i + 1) + Unsafe.Add(ref bRef, i + 1);
                Unsafe.Add(ref dRef, i + 2) = Unsafe.Add(ref aRef, i + 2) + Unsafe.Add(ref bRef, i + 2);
                Unsafe.Add(ref dRef, i + 3) = Unsafe.Add(ref aRef, i + 3) + Unsafe.Add(ref bRef, i + 3);
            }

            for (; i < len; i++) Unsafe.Add(ref dRef, i) = Unsafe.Add(ref aRef, i) + Unsafe.Add(ref bRef, i);
        }
    }

    // ApplyReLU / ApplySiLU / ApplySwish removed — backbones (ResNet, CSPDarknet,
    // EfficientNet, SwinTransformer) now accept a configurable IActivationFunction<T>?
    // ctor parameter that resolves to the paper-correct default when null.
}
