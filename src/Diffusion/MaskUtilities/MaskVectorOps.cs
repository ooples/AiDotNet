using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Diffusion.MaskUtilities;

/// <summary>
/// Whole-vector helpers shared by the mask utilities.
/// </summary>
internal static class MaskVectorOps
{
    private static bool IsDirectCpu<T>()
        => AiDotNetEngine.Current.GetType() == typeof(CpuEngine)
            && !GraphMode.IsActive
            && GradientTape<T>.Current is null;

    private static bool IsDirectTensor<T>(Tensor<T> tensor)
        => tensor is not SparseTensor<T> && tensor.IsContiguous && !tensor.HasPendingGpuData;

    /// <summary>
    /// Returns the first <paramref name="length"/> elements of <paramref name="values"/>, padded with
    /// <paramref name="fill"/> when the vector is shorter.
    /// </summary>
    internal static Vector<T> Fit<T>(Vector<T> values, int length, T fill)
    {
        if (values.Length == length)
            return values;
        if (IsDirectCpu<T>())
        {
            var result = new Vector<T>(length);
            var dst = result.AsWritableSpan();
            int copy = Math.Min(values.Length, length);
            if (copy > 0)
                values.AsSpan().Slice(0, copy).CopyTo(dst.Slice(0, copy));
            if (copy < length)
                dst.Slice(copy, length - copy).Fill(fill);
            return result;
        }
        if (values.Length > length)
            return values.GetSubVector(0, length);
        return Vector<T>.Concatenate(values, DiffusionVectorOps.Full(length - values.Length, fill));
    }

    /// <summary>
    /// Correlates an [height, width] (or [length]) mask with a square odd-sized kernel, replicating the border
    /// pixels (the clamped-index neighbourhood the mask filters use), and returns a tensor of the mask's shape.
    /// </summary>
    internal static Tensor<T> ReplicateFilter2D<T>(Tensor<T> mask, Tensor<T> kernel)
    {
        int[] shape = mask._shape;
        int height = shape[0];
        int width = shape.Length > 1 ? shape[1] : 1;
        int size = kernel._shape[0];
        int half = size / 2;

        // The mask must hold exactly height x width values (a [1, 1, 2] mask does not): anything else takes
        // the engine path, whose reshape rejects it.
        if (IsDirectCpu<T>() && IsDirectTensor(mask) && IsDirectTensor(kernel)
            && (long)height * width == mask.Length
            && size > 0 && kernel.Length >= size * size
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            var outShape = (int[])shape.Clone();
            var result = new Tensor<T>(outShape);
            if (height == 0 || width == 0)
                return result;

            int yStart = Math.Min(height, half);
            int yEnd = Math.Max(yStart, height - half);
            int xStart = Math.Min(width, half);
            int xEnd = Math.Max(xStart, width - half);

            if (typeof(T) == typeof(double))
            {
                ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(mask.AsSpan()));
                ref double ker = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(kernel.AsSpan()));
                ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                for (int y = 0; y < height; y++)
                {
                    int dstRow = y * width;
                    bool yInterior = y >= yStart && y < yEnd;
                    for (int x = 0; x < width; x++)
                    {
                        double sum = 0.0;
                        if (yInterior && x >= xStart && x < xEnd)
                        {
                            int srcBase = (y - half) * width + (x - half);
                            for (int ky = 0; ky < size; ky++)
                            {
                                int sRow = srcBase + ky * width;
                                int kRow = ky * size;
                                for (int kx = 0; kx < size; kx++)
                                    sum += Unsafe.Add(ref src, sRow + kx) * Unsafe.Add(ref ker, kRow + kx);
                            }
                        }
                        else
                        {
                            for (int ky = 0; ky < size; ky++)
                            {
                                int sy = y + ky - half;
                                if (sy < 0) sy = 0;
                                else if (sy >= height) sy = height - 1;
                                int sRow = sy * width;
                                int kRow = ky * size;
                                for (int kx = 0; kx < size; kx++)
                                {
                                    int sx = x + kx - half;
                                    if (sx < 0) sx = 0;
                                    else if (sx >= width) sx = width - 1;
                                    sum += Unsafe.Add(ref src, sRow + sx) * Unsafe.Add(ref ker, kRow + kx);
                                }
                            }
                        }
                        Unsafe.Add(ref dst, dstRow + x) = sum;
                    }
                }
                return result;
            }
            else
            {
                ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(mask.AsSpan()));
                ref float ker = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(kernel.AsSpan()));
                ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                for (int y = 0; y < height; y++)
                {
                    int dstRow = y * width;
                    bool yInterior = y >= yStart && y < yEnd;
                    for (int x = 0; x < width; x++)
                    {
                        float sum = 0.0f;
                        if (yInterior && x >= xStart && x < xEnd)
                        {
                            int srcBase = (y - half) * width + (x - half);
                            for (int ky = 0; ky < size; ky++)
                            {
                                int sRow = srcBase + ky * width;
                                int kRow = ky * size;
                                for (int kx = 0; kx < size; kx++)
                                    sum += Unsafe.Add(ref src, sRow + kx) * Unsafe.Add(ref ker, kRow + kx);
                            }
                        }
                        else
                        {
                            for (int ky = 0; ky < size; ky++)
                            {
                                int sy = y + ky - half;
                                if (sy < 0) sy = 0;
                                else if (sy >= height) sy = height - 1;
                                int sRow = sy * width;
                                int kRow = ky * size;
                                for (int kx = 0; kx < size; kx++)
                                {
                                    int sx = x + kx - half;
                                    if (sx < 0) sx = 0;
                                    else if (sx >= width) sx = width - 1;
                                    sum += Unsafe.Add(ref src, sRow + sx) * Unsafe.Add(ref ker, kRow + kx);
                                }
                            }
                        }
                        Unsafe.Add(ref dst, dstRow + x) = sum;
                    }
                }
                return result;
            }
        }

        var engine = AiDotNetEngine.Current;
        var image = engine.Reshape(mask, new[] { 1, 1, height, width });
        var padded = engine.PadNd(image, new[] { half, half, half, half }, PadMode.Replicate, MathHelper.GetNumericOperations<T>().Zero);
        var filtered = engine.Conv2D(padded, engine.Reshape(kernel, new[] { 1, 1, size, size }), 1, 0, 1);
        return engine.Reshape(filtered, shape);
    }

    /// <summary>
    /// Maximum over each size x size neighbourhood of an [height, width] mask, replicating the border pixels.
    /// </summary>
    internal static Tensor<T> ReplicateMaxFilter2D<T>(Tensor<T> mask, int size)
    {
        int[] shape = mask._shape;
        int height = shape[0];
        int width = shape.Length > 1 ? shape[1] : 1;
        int half = size / 2;

        if (IsDirectCpu<T>() && IsDirectTensor(mask) && size > 0
            && (long)height * width == mask.Length
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            var result = new Tensor<T>((int[])shape.Clone());
            if (height == 0 || width == 0)
                return result;

            int yStart = Math.Min(height, half);
            int yEnd = Math.Max(yStart, height - half);
            int xStart = Math.Min(width, half);
            int xEnd = Math.Max(xStart, width - half);

            if (typeof(T) == typeof(double))
            {
                ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(mask.AsSpan()));
                ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                for (int y = 0; y < height; y++)
                {
                    int dstRow = y * width;
                    bool yInterior = y >= yStart && y < yEnd;
                    for (int x = 0; x < width; x++)
                    {
                        // Seeded with the window's first cell, then replaced only on strictly greater: the engine
                        // MaxPool2D rule, so a NaN in the first cell propagates exactly as it does there.
                        double best;
                        if (yInterior && x >= xStart && x < xEnd)
                        {
                            int srcBase = (y - half) * width + (x - half);
                            best = Unsafe.Add(ref src, srcBase);
                            for (int ky = 0; ky < size; ky++)
                            {
                                int sRow = srcBase + ky * width;
                                for (int kx = 0; kx < size; kx++)
                                {
                                    double v = Unsafe.Add(ref src, sRow + kx);
                                    if (v > best) best = v;
                                }
                            }
                        }
                        else
                        {
                            int fy = Math.Min(Math.Max(y - half, 0), height - 1);
                            int fx = Math.Min(Math.Max(x - half, 0), width - 1);
                            best = Unsafe.Add(ref src, fy * width + fx);
                            for (int ky = 0; ky < size; ky++)
                            {
                                int sy = y + ky - half;
                                if (sy < 0) sy = 0;
                                else if (sy >= height) sy = height - 1;
                                int sRow = sy * width;
                                for (int kx = 0; kx < size; kx++)
                                {
                                    int sx = x + kx - half;
                                    if (sx < 0) sx = 0;
                                    else if (sx >= width) sx = width - 1;
                                    double v = Unsafe.Add(ref src, sRow + sx);
                                    if (v > best) best = v;
                                }
                            }
                        }
                        Unsafe.Add(ref dst, dstRow + x) = best;
                    }
                }
                return result;
            }
            else
            {
                ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(mask.AsSpan()));
                ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                for (int y = 0; y < height; y++)
                {
                    int dstRow = y * width;
                    bool yInterior = y >= yStart && y < yEnd;
                    for (int x = 0; x < width; x++)
                    {
                        // Seeded with the window's first cell, then replaced only on strictly greater: the engine
                        // MaxPool2D rule, so a NaN in the first cell propagates exactly as it does there.
                        float best;
                        if (yInterior && x >= xStart && x < xEnd)
                        {
                            int srcBase = (y - half) * width + (x - half);
                            best = Unsafe.Add(ref src, srcBase);
                            for (int ky = 0; ky < size; ky++)
                            {
                                int sRow = srcBase + ky * width;
                                for (int kx = 0; kx < size; kx++)
                                {
                                    float v = Unsafe.Add(ref src, sRow + kx);
                                    if (v > best) best = v;
                                }
                            }
                        }
                        else
                        {
                            int fy = Math.Min(Math.Max(y - half, 0), height - 1);
                            int fx = Math.Min(Math.Max(x - half, 0), width - 1);
                            best = Unsafe.Add(ref src, fy * width + fx);
                            for (int ky = 0; ky < size; ky++)
                            {
                                int sy = y + ky - half;
                                if (sy < 0) sy = 0;
                                else if (sy >= height) sy = height - 1;
                                int sRow = sy * width;
                                for (int kx = 0; kx < size; kx++)
                                {
                                    int sx = x + kx - half;
                                    if (sx < 0) sx = 0;
                                    else if (sx >= width) sx = width - 1;
                                    float v = Unsafe.Add(ref src, sRow + sx);
                                    if (v > best) best = v;
                                }
                            }
                        }
                        Unsafe.Add(ref dst, dstRow + x) = best;
                    }
                }
                return result;
            }
        }

        var engine = AiDotNetEngine.Current;
        var image = engine.Reshape(mask, new[] { 1, 1, height, width });
        var padded = engine.PadNd(image, new[] { half, half, half, half }, PadMode.Replicate, MathHelper.GetNumericOperations<T>().Zero);
        return engine.Reshape(engine.MaxPool2D(padded, size, 1, 0), shape);
    }

    /// <summary>
    /// A [height, width] tensor that is one inside rows [top, bottom) and columns [left, right) (clipped to the
    /// canvas) and zero elsewhere.
    /// </summary>
    internal static Tensor<T> Rectangle<T>(int height, int width, int top, int left, int bottom, int right)
    {
        if (IsDirectCpu<T>() && height >= 0 && width >= 0)
        {
            var result = new Tensor<T>(new[] { height, width });
            int r0 = Math.Max(0, top);
            int r1 = Math.Min(height, bottom);
            int c0 = Math.Max(0, left);
            int c1 = Math.Min(width, right);
            if (r1 > r0 && c1 > c0)
            {
                T one = MathHelper.GetNumericOperations<T>().One;
                var span = result.AsWritableSpan();
                int run = c1 - c0;
                for (int r = r0; r < r1; r++)
                    span.Slice(r * width + c0, run).Fill(one);
            }
            return result;
        }

        return AiDotNetEngine.Current.TensorOuter(Indicator<T>(height, top, bottom), Indicator<T>(width, left, right));
    }

    /// <summary>
    /// A [height, width] tensor that is one where (y - centerY)^2 + (x - centerX)^2 &lt;= radiusSquared.
    /// </summary>
    internal static Tensor<T> Disk<T>(int height, int width, int centerY, int centerX, int radiusSquared)
    {
        if (IsDirectCpu<T>() && height >= 0 && width >= 0
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            var result = new Tensor<T>(new[] { height, width });
            if (height == 0 || width == 0 || radiusSquared < 0)
                return result;

            long rSq = radiusSquared;
            if (typeof(T) == typeof(double))
            {
                ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                for (int y = 0; y < height; y++)
                {
                    long dy = (long)y - centerY;
                    long rem = rSq - dy * dy;
                    if (rem < 0) continue;
                    int dxMax = (int)Math.Sqrt((double)rem);
                    while ((long)(dxMax + 1) * (dxMax + 1) <= rem) dxMax++;
                    while ((long)dxMax * dxMax > rem) dxMax--;
                    int x0 = (int)Math.Max(0L, (long)centerX - dxMax);
                    int x1 = (int)Math.Min(width, (long)centerX + dxMax + 1L);
                    int row = y * width;
                    for (int x = x0; x < x1; x++)
                        Unsafe.Add(ref dst, row + x) = 1.0;
                }
                return result;
            }
            else
            {
                ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                for (int y = 0; y < height; y++)
                {
                    long dy = (long)y - centerY;
                    long rem = rSq - dy * dy;
                    if (rem < 0) continue;
                    int dxMax = (int)Math.Sqrt((double)rem);
                    while ((long)(dxMax + 1) * (dxMax + 1) <= rem) dxMax++;
                    while ((long)dxMax * dxMax > rem) dxMax--;
                    int x0 = (int)Math.Max(0L, (long)centerX - dxMax);
                    int x1 = (int)Math.Min(width, (long)centerX + dxMax + 1L);
                    int row = y * width;
                    for (int x = x0; x < x1; x++)
                        Unsafe.Add(ref dst, row + x) = 1.0f;
                }
                return result;
            }
        }

        var engine = AiDotNetEngine.Current;
        var shape = new[] { height, width };
        // Coordinates are geometry, independent of the mask storage type. Half squares overflow above 255.
        var dyT = engine.TensorSquare(engine.TensorArange<double>(-(double)centerY, (double)height - centerY, 1));
        var dxT = engine.TensorSquare(engine.TensorArange<double>(-(double)centerX, (double)width - centerX, 1));
        var distanceSq = engine.TensorAdd(
            engine.TensorBroadcastTo(engine.Reshape(dyT, new[] { height, 1 }), shape),
            engine.TensorBroadcastTo(engine.Reshape(dxT, new[] { 1, width }), shape));
        var limit = Tensor<double>.CreateDefault(shape, radiusSquared);
        return engine.TensorLessEqual(distanceSq, limit).Cast<T>();
    }

    /// <summary>
    /// Sets the rectangle [top, bottom) x [left, right) of <paramref name="mask"/> to one, touching only the
    /// rectangle clipped to the mask (nothing when the clipped rectangle is empty).
    /// </summary>
    internal static Tensor<T> UnionRectangle<T>(Tensor<T> mask, int top, int left, int bottom, int right)
    {
        int height = mask.Shape[0], width = mask.Shape[1];
        int r0 = Math.Max(0, top), r1 = Math.Min(height, bottom);
        int c0 = Math.Max(0, left), c1 = Math.Min(width, right);
        if (r1 <= r0 || c1 <= c0)
            return mask;

        if (IsDirectCpu<T>() && IsDirectTensor(mask) && mask.Rank == 2)
        {
            var result = new Tensor<T>(new[] { height, width });
            var dst = result.AsWritableSpan();
            mask.AsSpan().CopyTo(dst);
            T one = MathHelper.GetNumericOperations<T>().One;
            int run = c1 - c0;
            for (int r = r0; r < r1; r++)
                dst.Slice(r * width + c0, run).Fill(one);
            return result;
        }

        var ones = Tensor<T>.CreateDefault(new[] { r1 - r0, c1 - c0 }, MathHelper.GetNumericOperations<T>().One);
        return AiDotNetEngine.Current.TensorSetSlice(mask, ones, new[] { r0, c0 });
    }

    /// <summary>
    /// Sets the disk (y - centerY)^2 + (x - centerX)^2 &lt;= radius^2 of <paramref name="mask"/> to one, computing
    /// distances only over the disk's bounding square clipped to the mask (nothing when it lies outside).
    /// </summary>
    internal static Tensor<T> UnionDisk<T>(Tensor<T> mask, int centerY, int centerX, int radius)
    {
        int height = mask.Shape[0], width = mask.Shape[1];
        long r0 = Math.Max(0L, (long)centerY - radius), r1 = Math.Min(height, (long)centerY + radius + 1);
        long c0 = Math.Max(0L, (long)centerX - radius), c1 = Math.Min(width, (long)centerX + radius + 1);
        if (r1 <= r0 || c1 <= c0)
            return mask;

        if (IsDirectCpu<T>() && IsDirectTensor(mask) && mask.Rank == 2
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            var result = new Tensor<T>(new[] { height, width });
            var dstSpan = result.AsWritableSpan();
            mask.AsSpan().CopyTo(dstSpan);
            long rSq = radius * radius;
            if (typeof(T) == typeof(double))
            {
                ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dstSpan));
                for (int y = (int)r0; y < (int)r1; y++)
                {
                    long dy = (long)y - centerY;
                    long rem = rSq - dy * dy;
                    int row = y * width;
                    for (int x = (int)c0; x < (int)c1; x++)
                    {
                        long dx = (long)x - centerX;
                        double dVal = dx * dx <= rem ? 1.0 : 0.0;
                        ref double cell = ref Unsafe.Add(ref dst, row + x);
                        if (dVal > cell) cell = dVal;
                    }
                }
                return result;
            }
            else
            {
                ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dstSpan));
                for (int y = (int)r0; y < (int)r1; y++)
                {
                    long dy = (long)y - centerY;
                    long rem = rSq - dy * dy;
                    int row = y * width;
                    for (int x = (int)c0; x < (int)c1; x++)
                    {
                        long dx = (long)x - centerX;
                        float dVal = dx * dx <= rem ? 1.0f : 0.0f;
                        ref float cell = ref Unsafe.Add(ref dst, row + x);
                        if (dVal > cell) cell = dVal;
                    }
                }
                return result;
            }
        }

        var engine = AiDotNetEngine.Current;
        int rows = (int)(r1 - r0), cols = (int)(c1 - c0);
        var start = new[] { (int)r0, (int)c0 };
        var window = engine.TensorSlice(mask, start, new[] { rows, cols });
        var disk = Disk<T>(rows, cols, (int)(centerY - r0), (int)(centerX - c0), radius * radius);
        return engine.TensorSetSlice(mask, engine.TensorMax(window, disk), start);
    }

    private static Tensor<T> Indicator<T>(int length, int start, int end)
    {
        int from = Math.Max(0, Math.Min(start, length));
        int to = Math.Max(from, Math.Min(end, length));
        var ones = DiffusionVectorOps.Ones<T>(to - from);
        return Vector<T>.Concatenate(new Vector<T>(from), ones, new Vector<T>(length - to)).AsTensor();
    }

    /// <summary>
    /// Linear blend (1 - m) * a + m * b over whole vectors.
    /// </summary>
    internal static Vector<T> Lerp<T>(Vector<T> a, Vector<T> b, Vector<T> weight)
    {
        int n = weight.Length;
        if (IsDirectCpu<T>() && a.Length == n && b.Length == n
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            var result = new Vector<T>(n);
            if (n == 0) return result;
            if (typeof(T) == typeof(double))
            {
                ref double pa = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(a.AsSpan()));
                ref double pb = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(b.AsSpan()));
                ref double pw = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(weight.AsSpan()));
                ref double pd = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                for (int i = 0; i < n; i++)
                {
                    double w = Unsafe.Add(ref pw, i);
                    Unsafe.Add(ref pd, i) = (1.0 - w) * Unsafe.Add(ref pa, i) + w * Unsafe.Add(ref pb, i);
                }
                return result;
            }
            else
            {
                ref float pa = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(a.AsSpan()));
                ref float pb = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(b.AsSpan()));
                ref float pw = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(weight.AsSpan()));
                ref float pd = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                for (int i = 0; i < n; i++)
                {
                    float w = Unsafe.Add(ref pw, i);
                    Unsafe.Add(ref pd, i) = (1.0f - w) * Unsafe.Add(ref pa, i) + w * Unsafe.Add(ref pb, i);
                }
                return result;
            }
        }

        var engine = AiDotNetEngine.Current;
        var oneMinusWeight = engine.Subtract(DiffusionVectorOps.Ones<T>(weight.Length), weight);
        return engine.Add(engine.Multiply(oneMinusWeight, a), engine.Multiply(weight, b));
    }
}
