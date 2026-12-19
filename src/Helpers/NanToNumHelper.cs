using System;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Helpers;

/// <summary>
/// Dtype-safe wrapper around <see cref="IEngine.TensorNanToNum{T}"/> for non-<see cref="IConvertible"/>
/// element types (such as <see cref="Half"/>) on published <c>AiDotNet.Tensors 0.151.2</c>.
/// </summary>
internal static class NanToNumHelper
{
    public static Tensor<T> Apply<T>(
        IEngine engine,
        Tensor<T> tensor,
        double? nan = null,
        double? posinf = null,
        double? neginf = null)
    {
        if (engine is null) throw new ArgumentNullException(nameof(engine));
        if (tensor is null) throw new ArgumentNullException(nameof(tensor));

        if (CanUseDirectCpu(engine, tensor))
        {
            return ApplyDirectCpu(tensor, nan, posinf, neginf);
        }

        if (typeof(IConvertible).IsAssignableFrom(typeof(T)))
        {
            return engine.TensorNanToNum(tensor, nan, posinf, neginf);
        }

        var ops = MathHelper.GetNumericOperations<T>();
        T nanValue = ops.FromDouble(nan ?? 0.0);
        T posInfValue = posinf.HasValue ? ops.FromDouble(posinf.Value) : ops.MaxValue;
        T negInfValue = neginf.HasValue ? ops.FromDouble(neginf.Value) : ops.MinValue;

        Tensor<T> posFill;
        Tensor<T> negFill;
        Tensor<T> nanFill;
        using (new NoGradScope<T>())
        using (GraphMode.SuspendRecording())
        {
            posFill = Tensor<T>.CreateDefault(tensor._shape, posInfValue);
            negFill = Tensor<T>.CreateDefault(tensor._shape, negInfValue);
            nanFill = Tensor<T>.CreateDefault(tensor._shape, nanValue);
        }

        var nonNanMask = engine.TensorEquals(tensor, tensor);
        var zeros = engine.TensorZerosLike(tensor);
        var finiteProbe = engine.TensorWhere(nonNanMask, tensor, zeros);
        var withoutPosInf = engine.TensorWhere(engine.TensorGreaterThan(finiteProbe, ops.MaxValue), posFill, tensor);
        var withoutInf = engine.TensorWhere(engine.TensorLessThan(finiteProbe, ops.MinValue), negFill, withoutPosInf);
        return engine.TensorWhere(nonNanMask, withoutInf, nanFill);
    }

    public static void ApplyInPlace<T>(
        IEngine engine,
        Tensor<T> tensor,
        double? nan = null,
        double? posinf = null,
        double? neginf = null)
    {
        if (engine is null) throw new ArgumentNullException(nameof(engine));
        if (tensor is null) throw new ArgumentNullException(nameof(tensor));

        if (CanUseDirectCpu(engine, tensor))
        {
            ApplyInPlaceDirectCpu(tensor, nan, posinf, neginf);
            return;
        }

        if (typeof(IConvertible).IsAssignableFrom(typeof(T)))
        {
            engine.TensorNanToNumInPlace(tensor, nan, posinf, neginf);
            return;
        }

        var sanitized = Apply(engine, tensor, nan, posinf, neginf);
        engine.TensorCopyInPlace(tensor, sanitized);
    }

    private static bool CanUseDirectCpu<T>(IEngine engine, Tensor<T> tensor)
    {
        return engine.GetType() == typeof(CpuEngine)
            && !GraphMode.IsActive
            && GradientTape<T>.Current is null
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)
#if NET5_0_OR_GREATER
                || typeof(T) == typeof(Half)
#endif
                )
            && tensor is not SparseTensor<T>
            && tensor.IsContiguous
            && !tensor.HasPendingGpuData;
    }

    private static Tensor<T> ApplyDirectCpu<T>(Tensor<T> tensor, double? nan, double? posinf, double? neginf)
    {
        var dst = TensorAllocator.Rent<T>(tensor._shape);
        var srcSpan = tensor.AsSpan();
        var dstSpan = dst.AsWritableSpan();
        int len = srcSpan.Length;
        if (len == 0) return dst;

        if (typeof(T) == typeof(double))
        {
            double nanVal = nan ?? 0.0;
            double posVal = posinf ?? (double)float.MaxValue;
            double negVal = neginf ?? (double)float.MinValue;
            SanitizeDoubles(
                ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(srcSpan)),
                ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dstSpan)),
                len, nanVal, posVal, negVal);
        }
        else if (typeof(T) == typeof(float))
        {
            float nanVal = (float)(nan ?? 0.0);
            float posVal = posinf.HasValue ? (float)posinf.Value : float.MaxValue;
            float negVal = neginf.HasValue ? (float)neginf.Value : float.MinValue;
            SanitizeFloats(
                ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(srcSpan)),
                ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dstSpan)),
                len, nanVal, posVal, negVal);
        }
#if NET5_0_OR_GREATER
        else
        {
            Half nanVal = (Half)(nan ?? 0.0);
            Half posVal = posinf.HasValue ? (Half)posinf.Value : Half.MaxValue;
            Half negVal = neginf.HasValue ? (Half)neginf.Value : Half.MinValue;
            SanitizeHalfs(
                ref Unsafe.As<T, Half>(ref MemoryMarshal.GetReference(srcSpan)),
                ref Unsafe.As<T, Half>(ref MemoryMarshal.GetReference(dstSpan)),
                len, nanVal, posVal, negVal);
        }
#endif

        return dst;
    }

    private static void ApplyInPlaceDirectCpu<T>(Tensor<T> tensor, double? nan, double? posinf, double? neginf)
    {
        var span = tensor.AsWritableSpan();
        int len = span.Length;
        if (len == 0) return;

        if (typeof(T) == typeof(double))
        {
            ref double ptr = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(span));
            SanitizeDoubles(ref ptr, ref ptr, len, nan ?? 0.0, posinf ?? (double)float.MaxValue, neginf ?? (double)float.MinValue);
        }
        else if (typeof(T) == typeof(float))
        {
            ref float ptr = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(span));
            SanitizeFloats(
                ref ptr, ref ptr, len,
                (float)(nan ?? 0.0),
                posinf.HasValue ? (float)posinf.Value : float.MaxValue,
                neginf.HasValue ? (float)neginf.Value : float.MinValue);
        }
#if NET5_0_OR_GREATER
        else
        {
            ref Half ptr = ref Unsafe.As<T, Half>(ref MemoryMarshal.GetReference(span));
            SanitizeHalfs(
                ref ptr, ref ptr, len,
                (Half)(nan ?? 0.0),
                posinf.HasValue ? (Half)posinf.Value : Half.MaxValue,
                neginf.HasValue ? (Half)neginf.Value : Half.MinValue);
        }
#endif

        // The writes above go through the raw span, which does not record a mutation; advance the
        // version so autodiff and cached views see that the tensor's data changed.
        tensor.IncrementVersion();
    }

    private static void SanitizeDoubles(ref double src, ref double dst, int len, double nanVal, double posVal, double negVal)
    {
        for (int i = 0; i < len; i++)
        {
            double v = Unsafe.Add(ref src, i);
            if (double.IsNaN(v)) v = nanVal;
            else if (double.IsPositiveInfinity(v)) v = posVal;
            else if (double.IsNegativeInfinity(v)) v = negVal;
            Unsafe.Add(ref dst, i) = v;
        }
    }

    private static void SanitizeFloats(ref float src, ref float dst, int len, float nanVal, float posVal, float negVal)
    {
        for (int i = 0; i < len; i++)
        {
            float v = Unsafe.Add(ref src, i);
            if (float.IsNaN(v)) v = nanVal;
            else if (float.IsPositiveInfinity(v)) v = posVal;
            else if (float.IsNegativeInfinity(v)) v = negVal;
            Unsafe.Add(ref dst, i) = v;
        }
    }

#if NET5_0_OR_GREATER
    private static void SanitizeHalfs(ref Half src, ref Half dst, int len, Half nanVal, Half posVal, Half negVal)
    {
        for (int i = 0; i < len; i++)
        {
            Half v = Unsafe.Add(ref src, i);
            if (Half.IsNaN(v)) v = nanVal;
            else if (Half.IsPositiveInfinity(v)) v = posVal;
            else if (Half.IsNegativeInfinity(v)) v = negVal;
            Unsafe.Add(ref dst, i) = v;
        }
    }
#endif
}
