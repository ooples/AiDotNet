using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.Helpers;

namespace AiDotNet.Helpers;

/// <summary>
/// Helper class for tensor copy operations.
/// </summary>
/// <remarks>
/// <para>
/// TensorCopyHelper provides utility methods for copying data between tensors,
/// particularly for copying individual samples from one tensor to another.
/// </para>
/// <para><b>For Beginners:</b> When working with batched data in tensors,
/// you often need to copy individual samples between tensors. This helper
/// provides optimized methods for this common operation.
/// </para>
/// </remarks>
public static class TensorCopyHelper
{
    /// <summary>
    /// Copies a single sample from one tensor to another.
    /// </summary>
    /// <typeparam name="T">The numeric type of the tensor elements.</typeparam>
    /// <param name="source">The source tensor to copy from.</param>
    /// <param name="dest">The destination tensor to copy to.</param>
    /// <param name="sourceIndex">The index of the sample in the source tensor (first dimension).</param>
    /// <param name="destIndex">The index where to place the sample in the destination tensor (first dimension).</param>
    /// <remarks>
    /// <para>
    /// This method copies all elements for a single sample from the source tensor to the
    /// destination tensor. For a tensor of shape [N, H, W, C], this copies all H*W*C elements
    /// for sample at sourceIndex to destIndex.
    /// </para>
    /// <para><b>For Beginners:</b> Think of a tensor as a multi-dimensional array where
    /// the first dimension represents individual samples. This method copies one complete
    /// sample (all its data across other dimensions) from one position to another.
    /// </para>
    /// </remarks>
    /// <summary>
    /// Allocates a new empty tensor with the same per-sample shape as <paramref name="source"/>,
    /// but with the batch dimension (axis 0) replaced by <paramref name="batchSize"/>.
    /// </summary>
    /// <typeparam name="T">The numeric type of the tensor elements.</typeparam>
    /// <param name="source">A reference tensor whose shape (excluding the batch axis) will be copied.</param>
    /// <param name="batchSize">The size of the new batch dimension.</param>
    /// <returns>A new zero-initialized tensor of shape [batchSize, source.Shape[1], …].</returns>
    /// <remarks>
    /// <para>
    /// This is the standard pre-allocation step before <see cref="CopySample{T}"/> is used in a loop
    /// to populate the batch from the source. Centralizing the allocation here avoids 30+ data
    /// loaders depending on <c>Tensor&lt;T&gt;._shape</c> internals directly and keeps the
    /// "build a batch then copy into it" pattern consistent across the codebase.
    /// </para>
    /// <para><b>For Beginners:</b> If <c>source</c> has shape [N, H, W, C] (a batch of images),
    /// this gives you back an empty tensor of shape [batchSize, H, W, C] ready to be filled in.
    /// </para>
    /// </remarks>
    /// <exception cref="ArgumentNullException">Thrown when <paramref name="source"/> is null.</exception>
    /// <exception cref="ArgumentException">Thrown when <paramref name="source"/> has rank 0.</exception>
    /// <exception cref="ArgumentOutOfRangeException">Thrown when <paramref name="batchSize"/> is negative.</exception>
    public static Tensor<T> CreateEmptyBatchLike<T>(Tensor<T> source, int batchSize)
    {
        if (source is null)
            throw new ArgumentNullException(nameof(source));
        if (source.Shape.Length == 0)
            throw new ArgumentException("Source tensor must have at least one dimension (the batch axis).", nameof(source));
        if (batchSize < 0)
            throw new ArgumentOutOfRangeException(nameof(batchSize), batchSize, "Batch size must be non-negative.");

        var newShape = (int[])source._shape.Clone();
        newShape[0] = batchSize;
        var result = TensorAllocator.Rent<T>(newShape);
        if (result.Length > 0)
        {
            result.AsWritableSpan().Clear();
        }

        return result;
    }

    public static void CopySample<T>(Tensor<T> source, Tensor<T> dest, int sourceIndex, int destIndex)
    {
        // Validate tensor compatibility
        if (source.Shape.Length != dest.Shape.Length)
        {
            throw new ArgumentException(
                $"Source and destination tensors must have the same rank. " +
                $"Source has rank {source.Shape.Length}, destination has rank {dest.Shape.Length}.");
        }

        // Validate shapes match for all dimensions except the first (sample dimension)
        for (int d = 1; d < source.Shape.Length; d++)
        {
            if (source.Shape[d] != dest.Shape[d])
            {
                throw new ArgumentException(
                    $"Source and destination tensors must have matching shapes except for the first dimension. " +
                    $"Source shape: [{string.Join(", ", source._shape)}], " +
                    $"Destination shape: [{string.Join(", ", dest._shape)}].");
            }
        }

        // Validate indices are within bounds
        if (sourceIndex < 0 || sourceIndex >= source.Shape[0])
        {
            throw new ArgumentOutOfRangeException(nameof(sourceIndex),
                $"Source index {sourceIndex} is out of range. Valid range: 0 to {source.Shape[0] - 1}.");
        }

        if (destIndex < 0 || destIndex >= dest.Shape[0])
        {
            throw new ArgumentOutOfRangeException(nameof(destIndex),
                $"Destination index {destIndex} is out of range. Valid range: 0 to {dest.Shape[0] - 1}.");
        }

        // For 1D tensors, just copy the single element
        if (source.Shape.Length == 1)
        {
            dest[destIndex] = source[sourceIndex];
            return;
        }

        // Trailing shapes were validated above, so the sample is one bulk slice copy along dim 0. GetSlice is a
        // view over the source's whole storage, which SetSlice would copy from its start, so the sample's own
        // elements are taken first (ToArray reads a view logically).
        // Two contiguous host tensors: the sample is one run of elements in each, so copy it directly. The slice view,
        // its ToArray copy and the wrapping tensor below were three allocations per sample, a whole batch's worth of
        // arrays every training step.
        if (source.IsContiguous && dest.IsContiguous && !source.HasPendingGpuData && !dest.HasPendingGpuData)
        {
            int sampleSize = source.Length / source.Shape[0];
            using var sourceKeep = new AiDotNet.Tensors.LinearAlgebra.KeepAliveScope(source);
            using var destKeep = new AiDotNet.Tensors.LinearAlgebra.KeepAliveScope(dest);
            source.AsSpanUnmarked().Slice(sourceIndex * sampleSize, sampleSize)
                .CopyTo(dest.AsWritableSpanUnmarked().Slice(destIndex * sampleSize, sampleSize));
            return;
        }

        var sample = source.GetSlice(sourceIndex);
        dest.SetSlice(destIndex, new Tensor<T>(sample.ToArray(), sample._shape));
    }

    /// <summary>
    /// Converts <paramref name="source"/> to <typeparamref name="TOut"/> element by element in LOGICAL order.
    /// </summary>
    /// <remarks>
    /// AiDotNet.Tensors' <c>Tensor.Cast</c> reads the backing storage from index 0, ignoring a view's storage offset
    /// and strides and not realizing a pending lazy result: a narrowed, sliced or permuted view converts the wrong
    /// elements while every shape check still passes. <c>ToArray</c> realizes the tensor and walks the view in
    /// logical order, so the cast runs on a fresh row-major copy.
    /// </remarks>
    internal static Tensor<TOut> CastLogical<T, TOut>(Tensor<T> source)
    {
        if (source is null) throw new ArgumentNullException(nameof(source));

        if (AiDotNetEngine.Current.GetType() == typeof(CpuEngine)
            && !GraphMode.IsActive
            && GradientTape<T>.Current is null
            && GradientTape<TOut>.Current is null
            && source is not SparseTensor<T>
            && source.IsContiguous
            && !source.HasPendingGpuData)
        {
            var direct = TryCastLogicalDirectCpu<T, TOut>(source);
            if (direct is not null)
            {
                return direct;
            }
        }

        return new Tensor<T>(source.ToArray(), source.Shape.ToArray()).Cast<TOut>();
    }

    private static Tensor<TOut>? TryCastLogicalDirectCpu<T, TOut>(Tensor<T> source)
    {
        if (typeof(T) == typeof(TOut))
        {
            var dst = TensorAllocator.Rent<TOut>(source._shape);
            var srcSpan = source.AsSpan();
            if (srcSpan.Length > 0)
            {
                ref byte srcBytes = ref Unsafe.As<T, byte>(ref MemoryMarshal.GetReference(srcSpan));
                ref byte dstBytes = ref Unsafe.As<TOut, byte>(ref MemoryMarshal.GetReference(dst.AsWritableSpan()));
                Unsafe.CopyBlockUnaligned(ref dstBytes, ref srcBytes, checked((uint)(srcSpan.Length * Unsafe.SizeOf<T>())));
            }

            return dst;
        }

        if (typeof(T) == typeof(double) && typeof(TOut) == typeof(float))
        {
            var dst = TensorAllocator.Rent<TOut>(source._shape);
            var srcSpan = source.AsSpan();
            int len = srcSpan.Length;
            ref double srcRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(srcSpan));
            ref float dstRef = ref Unsafe.As<TOut, float>(ref MemoryMarshal.GetReference(dst.AsWritableSpan()));
            int i = 0;
            int limit = len - 3;
            for (; i < limit; i += 4)
            {
                Unsafe.Add(ref dstRef, i) = (float)Unsafe.Add(ref srcRef, i);
                Unsafe.Add(ref dstRef, i + 1) = (float)Unsafe.Add(ref srcRef, i + 1);
                Unsafe.Add(ref dstRef, i + 2) = (float)Unsafe.Add(ref srcRef, i + 2);
                Unsafe.Add(ref dstRef, i + 3) = (float)Unsafe.Add(ref srcRef, i + 3);
            }

            for (; i < len; i++) Unsafe.Add(ref dstRef, i) = (float)Unsafe.Add(ref srcRef, i);
            return dst;
        }

        if (typeof(T) == typeof(float) && typeof(TOut) == typeof(double))
        {
            var dst = TensorAllocator.Rent<TOut>(source._shape);
            var srcSpan = source.AsSpan();
            int len = srcSpan.Length;
            ref float srcRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(srcSpan));
            ref double dstRef = ref Unsafe.As<TOut, double>(ref MemoryMarshal.GetReference(dst.AsWritableSpan()));
            int i = 0;
            int limit = len - 3;
            for (; i < limit; i += 4)
            {
                Unsafe.Add(ref dstRef, i) = Unsafe.Add(ref srcRef, i);
                Unsafe.Add(ref dstRef, i + 1) = Unsafe.Add(ref srcRef, i + 1);
                Unsafe.Add(ref dstRef, i + 2) = Unsafe.Add(ref srcRef, i + 2);
                Unsafe.Add(ref dstRef, i + 3) = Unsafe.Add(ref srcRef, i + 3);
            }

            for (; i < len; i++) Unsafe.Add(ref dstRef, i) = Unsafe.Add(ref srcRef, i);
            return dst;
        }

#if NET5_0_OR_GREATER
        if (typeof(T) == typeof(float) && typeof(TOut) == typeof(Half))
        {
            var dst = TensorAllocator.Rent<TOut>(source._shape);
            var srcSpan = source.AsSpan();
            int len = srcSpan.Length;
            ref float srcRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(srcSpan));
            ref Half dstRef = ref Unsafe.As<TOut, Half>(ref MemoryMarshal.GetReference(dst.AsWritableSpan()));
            for (int i = 0; i < len; i++) Unsafe.Add(ref dstRef, i) = (Half)Unsafe.Add(ref srcRef, i);
            return dst;
        }

        if (typeof(T) == typeof(Half) && typeof(TOut) == typeof(float))
        {
            var dst = TensorAllocator.Rent<TOut>(source._shape);
            var srcSpan = source.AsSpan();
            int len = srcSpan.Length;
            ref Half srcRef = ref Unsafe.As<T, Half>(ref MemoryMarshal.GetReference(srcSpan));
            ref float dstRef = ref Unsafe.As<TOut, float>(ref MemoryMarshal.GetReference(dst.AsWritableSpan()));
            for (int i = 0; i < len; i++) Unsafe.Add(ref dstRef, i) = (float)Unsafe.Add(ref srcRef, i);
            return dst;
        }

        if (typeof(T) == typeof(double) && typeof(TOut) == typeof(Half))
        {
            var dst = TensorAllocator.Rent<TOut>(source._shape);
            var srcSpan = source.AsSpan();
            int len = srcSpan.Length;
            ref double srcRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(srcSpan));
            ref Half dstRef = ref Unsafe.As<TOut, Half>(ref MemoryMarshal.GetReference(dst.AsWritableSpan()));
            for (int i = 0; i < len; i++) Unsafe.Add(ref dstRef, i) = (Half)Unsafe.Add(ref srcRef, i);
            return dst;
        }

        if (typeof(T) == typeof(Half) && typeof(TOut) == typeof(double))
        {
            var dst = TensorAllocator.Rent<TOut>(source._shape);
            var srcSpan = source.AsSpan();
            int len = srcSpan.Length;
            ref Half srcRef = ref Unsafe.As<T, Half>(ref MemoryMarshal.GetReference(srcSpan));
            ref double dstRef = ref Unsafe.As<TOut, double>(ref MemoryMarshal.GetReference(dst.AsWritableSpan()));
            for (int i = 0; i < len; i++) Unsafe.Add(ref dstRef, i) = (double)Unsafe.Add(ref srcRef, i);
            return dst;
        }
#endif

        return null;
    }
}
