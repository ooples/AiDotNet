using System;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using AiDotNet.LinearAlgebra;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Helpers;

/// <summary>
/// Tape-tracked element-wise tensor operations that wrap engine ops which
/// otherwise bypass the autodiff graph.
/// </summary>
/// <remarks>
/// <para>
/// <see cref="IEngine.TensorMultiplyScalar{T}(Tensor{T}, T)"/> and
/// <see cref="IEngine.TensorAddScalar{T}(Tensor{T}, T)"/> are *not* recorded on the
/// autodiff tape — using them inside a layer's <c>Forward</c> path leaves the
/// downstream trainable parameters with zero gradients under tape-based training
/// (the LayerTestBase TapeGradient assertion specifically names this as a common
/// cause). The wrappers here construct a constant tensor of the operand's shape
/// and route the operation through <see cref="IEngine.TensorMultiply{T}"/> /
/// <see cref="IEngine.TensorAdd{T}"/>, both of which are tape-connected; the
/// constant tensor itself is not a trainable leaf, so backward only propagates
/// gradients through the original tensor as the math demands.
/// </para>
/// <para>
/// Cost: one fresh constant tensor allocation per call. For hot inner loops with
/// fixed scalar+shape pairs, lift the tensor with <see cref="LinearAlgebra.Tensor{T}.CreateDefault"/>
/// outside the loop and use <see cref="IEngine.TensorMultiply{T}"/> /
/// <see cref="IEngine.TensorAdd{T}"/> directly. For one-off element-wise scalar
/// ops in <c>Forward</c>, these wrappers are the simplest correct replacement.
/// </para>
/// </remarks>
public static class TensorTapeOps
{
    /// <summary>
    /// Tape-tracked replacement for <see cref="IEngine.TensorMultiplyScalar{T}"/>:
    /// returns <c>tensor * scalar</c> with the autodiff tape recording the op.
    /// </summary>
    public static Tensor<T> TapeMultiplyScalar<T>(IEngine engine, Tensor<T> tensor, T scalar)
    {
        if (engine is null) throw new ArgumentNullException(nameof(engine));
        if (tensor is null) throw new ArgumentNullException(nameof(tensor));

        if (!GraphMode.IsActive && GradientTape<T>.Current is null)
        {
            if (CanUseDirectCpu(engine, tensor))
            {
                return MultiplyScalarDirectCpu(tensor, scalar);
            }

            return engine.TensorMultiplyScalar(tensor, scalar);
        }

        var scalarTensor = Tensor<T>.CreateDefault(tensor._shape, scalar);
        return engine.TensorMultiply(tensor, scalarTensor);
    }

    /// <summary>
    /// Tape-tracked replacement for <see cref="IEngine.TensorAddScalar{T}"/>:
    /// returns <c>tensor + scalar</c> with the autodiff tape recording the op.
    /// </summary>
    public static Tensor<T> TapeAddScalar<T>(IEngine engine, Tensor<T> tensor, T scalar)
    {
        if (engine is null) throw new ArgumentNullException(nameof(engine));
        if (tensor is null) throw new ArgumentNullException(nameof(tensor));

        if (!GraphMode.IsActive && GradientTape<T>.Current is null)
        {
            if (CanUseDirectCpu(engine, tensor))
            {
                return AddScalarDirectCpu(tensor, scalar);
            }

            return engine.TensorAddScalar(tensor, scalar);
        }

        var scalarTensor = Tensor<T>.CreateDefault(tensor._shape, scalar);
        return engine.TensorAdd(tensor, scalarTensor);
    }

    private static bool CanUseDirectCpu<T>(IEngine engine, Tensor<T> tensor)
    {
        return engine.GetType() == typeof(CpuEngine)
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)
#if NET5_0_OR_GREATER
                || typeof(T) == typeof(Half)
#endif
                )
            && tensor is not SparseTensor<T>
            && tensor.IsContiguous
            && !tensor.HasPendingGpuData;
    }

    private static Tensor<T> MultiplyScalarDirectCpu<T>(Tensor<T> tensor, T scalar)
    {
        var dst = TensorAllocator.Rent<T>(tensor._shape);
        var srcSpan = tensor.AsSpan();
        var dstSpan = dst.AsWritableSpan();
        int len = srcSpan.Length;
        if (len == 0) return dst;

        if (typeof(T) == typeof(double))
        {
            double s = Unsafe.As<T, double>(ref scalar);
            ref double srcRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(srcSpan));
            ref double dstRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dstSpan));
            int i = 0;
            int limit = len - 3;
            for (; i < limit; i += 4)
            {
                Unsafe.Add(ref dstRef, i) = Unsafe.Add(ref srcRef, i) * s;
                Unsafe.Add(ref dstRef, i + 1) = Unsafe.Add(ref srcRef, i + 1) * s;
                Unsafe.Add(ref dstRef, i + 2) = Unsafe.Add(ref srcRef, i + 2) * s;
                Unsafe.Add(ref dstRef, i + 3) = Unsafe.Add(ref srcRef, i + 3) * s;
            }

            for (; i < len; i++) Unsafe.Add(ref dstRef, i) = Unsafe.Add(ref srcRef, i) * s;
        }
        else if (typeof(T) == typeof(float))
        {
            float s = Unsafe.As<T, float>(ref scalar);
            ref float srcRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(srcSpan));
            ref float dstRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dstSpan));
            int i = 0;
            int limit = len - 3;
            for (; i < limit; i += 4)
            {
                Unsafe.Add(ref dstRef, i) = Unsafe.Add(ref srcRef, i) * s;
                Unsafe.Add(ref dstRef, i + 1) = Unsafe.Add(ref srcRef, i + 1) * s;
                Unsafe.Add(ref dstRef, i + 2) = Unsafe.Add(ref srcRef, i + 2) * s;
                Unsafe.Add(ref dstRef, i + 3) = Unsafe.Add(ref srcRef, i + 3) * s;
            }

            for (; i < len; i++) Unsafe.Add(ref dstRef, i) = Unsafe.Add(ref srcRef, i) * s;
        }
#if NET5_0_OR_GREATER
        else
        {
            float s = (float)Unsafe.As<T, Half>(ref scalar);
            ref Half srcRef = ref Unsafe.As<T, Half>(ref MemoryMarshal.GetReference(srcSpan));
            ref Half dstRef = ref Unsafe.As<T, Half>(ref MemoryMarshal.GetReference(dstSpan));
            for (int i = 0; i < len; i++)
            {
                Unsafe.Add(ref dstRef, i) = (Half)((float)Unsafe.Add(ref srcRef, i) * s);
            }
        }
#endif

        return dst;
    }

    private static Tensor<T> AddScalarDirectCpu<T>(Tensor<T> tensor, T scalar)
    {
        var dst = TensorAllocator.Rent<T>(tensor._shape);
        var srcSpan = tensor.AsSpan();
        var dstSpan = dst.AsWritableSpan();
        int len = srcSpan.Length;
        if (len == 0) return dst;

        if (typeof(T) == typeof(double))
        {
            double s = Unsafe.As<T, double>(ref scalar);
            ref double srcRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(srcSpan));
            ref double dstRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dstSpan));
            int i = 0;
            int limit = len - 3;
            for (; i < limit; i += 4)
            {
                Unsafe.Add(ref dstRef, i) = Unsafe.Add(ref srcRef, i) + s;
                Unsafe.Add(ref dstRef, i + 1) = Unsafe.Add(ref srcRef, i + 1) + s;
                Unsafe.Add(ref dstRef, i + 2) = Unsafe.Add(ref srcRef, i + 2) + s;
                Unsafe.Add(ref dstRef, i + 3) = Unsafe.Add(ref srcRef, i + 3) + s;
            }

            for (; i < len; i++) Unsafe.Add(ref dstRef, i) = Unsafe.Add(ref srcRef, i) + s;
        }
        else if (typeof(T) == typeof(float))
        {
            float s = Unsafe.As<T, float>(ref scalar);
            ref float srcRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(srcSpan));
            ref float dstRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dstSpan));
            int i = 0;
            int limit = len - 3;
            for (; i < limit; i += 4)
            {
                Unsafe.Add(ref dstRef, i) = Unsafe.Add(ref srcRef, i) + s;
                Unsafe.Add(ref dstRef, i + 1) = Unsafe.Add(ref srcRef, i + 1) + s;
                Unsafe.Add(ref dstRef, i + 2) = Unsafe.Add(ref srcRef, i + 2) + s;
                Unsafe.Add(ref dstRef, i + 3) = Unsafe.Add(ref srcRef, i + 3) + s;
            }

            for (; i < len; i++) Unsafe.Add(ref dstRef, i) = Unsafe.Add(ref srcRef, i) + s;
        }
#if NET5_0_OR_GREATER
        else
        {
            float s = (float)Unsafe.As<T, Half>(ref scalar);
            ref Half srcRef = ref Unsafe.As<T, Half>(ref MemoryMarshal.GetReference(srcSpan));
            ref Half dstRef = ref Unsafe.As<T, Half>(ref MemoryMarshal.GetReference(dstSpan));
            for (int i = 0; i < len; i++)
            {
                Unsafe.Add(ref dstRef, i) = (Half)((float)Unsafe.Add(ref srcRef, i) + s);
            }
        }
#endif

        return dst;
    }
}
