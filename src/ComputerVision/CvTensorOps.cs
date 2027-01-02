using System.Buffers;
using System.IO;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.Interfaces;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.ComputerVision;

/// <summary>
/// Tape-visible tensor operations shared by the computer-vision detection and OCR models.
/// </summary>
/// <remarks>
/// <para>
/// These models were written with hand-rolled scalar loops: each helper read elements out one at a
/// time and wrote a freshly allocated tensor. Arithmetically fine, but every such loop severs the
/// autodiff tape, so any trainable layer upstream of it silently received no gradient.
/// </para>
/// <para>
/// Every operation here is composed from engine primitives that record themselves on the tape, and
/// each reproduces the EXACT semantics of the loop it replaces - including the non-standard ones.
/// <see cref="ResizeBilinearAsymmetric"/> uses the asymmetric source mapping
/// <c>src = dst * in / out</c>, not the half-pixel convention of a generic interpolate, and
/// <see cref="MaxPool2x2Ceil"/> keeps the partial edge window rather than dropping it. Swapping in a
/// convenient engine op with a different convention would have shifted every feature map.
/// </para>
/// <para>
/// Resampling and padding are expressed as index selection with precomputed integer indices. A
/// selection is an exact copy, so a remap built from it matches the scalar loop bit for bit, and its
/// backward pass is a scatter-add, which is the correct gradient of a gather.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type of the tensors.</typeparam>
internal static class CvTensorOps<T>
{
    private static IEngine Engine => AiDotNetEngine.Current;

    private static INumericOperations<T> NumOps => MathHelper.GetNumericOperations<T>();

    private static bool IsDirectCpu()
        => AiDotNetEngine.Current.GetType() == typeof(CpuEngine)
            && !GraphMode.IsActive
            && GradientTape<T>.Current is null;

    private static bool IsDirectTensor(Tensor<T> tensor)
        => tensor is not SparseTensor<T> && tensor.IsContiguous && !tensor.HasPendingGpuData;

    /// <summary>
    /// Nearest-neighbour resize of an NCHW tensor using <c>src = min(dst * in / out, in - 1)</c>
    /// on each spatial axis (integer division). This is the convention the neck and head
    /// <c>ResizeToMatch</c> helpers used.
    /// </summary>
    public static Tensor<T> ResizeNearest(Tensor<T> x, int targetH, int targetW)
    {
        int srcH = x.Shape[2];
        int srcW = x.Shape[3];
        if (srcH == targetH && srcW == targetW)
        {
            return x;
        }

        // The engine's nearest rule is floor(dst * in / out), the same index; its kernel copies from per-axis tables
        // where two gathers materialized an intermediate and scattered back through two index tensors.
        return Engine.Interpolate(x, new[] { targetH, targetW }, InterpolateMode.Nearest);
    }

    /// <summary>
    /// Nearest-neighbour 2x upsample (each source pixel becomes a 2x2 block).
    /// </summary>
    public static Tensor<T> Upsample2xNearest(Tensor<T> x)
        => ResizeNearest(x, x.Shape[2] * 2, x.Shape[3] * 2);

    /// <summary>
    /// Bilinear resize of an NCHW tensor with the ASYMMETRIC source mapping
    /// <c>src = dst * in / out</c> (no half-pixel offset), clamping the upper neighbour to the last
    /// row or column. Separable: interpolate along width, then along height, which evaluates
    /// <c>wy0*(wx0*v00 + wx1*v01) + wy1*(wx0*v10 + wx1*v11)</c> in the same order as the loop it
    /// replaces.
    /// </summary>
    public static Tensor<T> ResizeBilinearAsymmetric(Tensor<T> x, int targetH, int targetW)
    {
        int srcH = x.Shape[2];
        int srcW = x.Shape[3];

        if (IsDirectCpu() && IsDirectTensor(x) && x.Rank == 4 && srcH > 0 && srcW > 0
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            int n = x.Shape[0];
            int c = x.Shape[1];
            int nc = n * c;
            var result = new Tensor<T>(new[] { n, c, targetH, targetW });
            if (nc == 0 || targetH == 0 || targetW == 0)
                return result;

            var ixBuf = ArrayPool<int>.Shared.Rent((targetW + targetH) * 2);
            var wBuf = ArrayPool<double>.Shared.Rent((targetW + targetH) * 2);
            try
            {
                int x1Off = targetW;
                int y0Off = targetW * 2;
                int y1Off = targetW * 2 + targetH;
                double invDstW = 1.0 / targetW;
                double invDstH = 1.0 / targetH;

                for (int i = 0; i < targetW; i++)
                {
                    long scaled = (long)i * srcW;
                    int i0 = (int)(scaled / targetW);
                    ixBuf[i] = i0;
                    ixBuf[x1Off + i] = Math.Min(i0 + 1, srcW - 1);
                    double wHi = (scaled - ((long)i0 * targetW)) * invDstW;
                    wBuf[i] = 1.0 - wHi;
                    wBuf[x1Off + i] = wHi;
                }

                for (int i = 0; i < targetH; i++)
                {
                    long scaled = (long)i * srcH;
                    int i0 = (int)(scaled / targetH);
                    ixBuf[y0Off + i] = i0;
                    ixBuf[y1Off + i] = Math.Min(i0 + 1, srcH - 1);
                    double wHi = (scaled - ((long)i0 * targetH)) * invDstH;
                    wBuf[y0Off + i] = 1.0 - wHi;
                    wBuf[y1Off + i] = wHi;
                }

                int srcPlane = srcH * srcW;
                int dstPlane = targetH * targetW;
                if (typeof(T) == typeof(double))
                {
                    ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(x.AsSpan()));
                    ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                    for (int p = 0; p < nc; p++)
                    {
                        int sp = p * srcPlane;
                        int dp = p * dstPlane;
                        for (int dy = 0; dy < targetH; dy++)
                        {
                            int r0 = sp + ixBuf[y0Off + dy] * srcW;
                            int r1 = sp + ixBuf[y1Off + dy] * srcW;
                            double wy0v = wBuf[y0Off + dy];
                            double wy1v = wBuf[y1Off + dy];
                            int dr = dp + dy * targetW;
                            for (int dx = 0; dx < targetW; dx++)
                            {
                                int c0 = ixBuf[dx];
                                int c1 = ixBuf[x1Off + dx];
                                double wx0v = wBuf[dx];
                                double wx1v = wBuf[x1Off + dx];
                                double topV = wx0v * Unsafe.Add(ref src, r0 + c0) + wx1v * Unsafe.Add(ref src, r0 + c1);
                                double botV = wx0v * Unsafe.Add(ref src, r1 + c0) + wx1v * Unsafe.Add(ref src, r1 + c1);
                                Unsafe.Add(ref dst, dr + dx) = wy0v * topV + wy1v * botV;
                            }
                        }
                    }
                }
                else
                {
                    ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(x.AsSpan()));
                    ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                    for (int p = 0; p < nc; p++)
                    {
                        int sp = p * srcPlane;
                        int dp = p * dstPlane;
                        for (int dy = 0; dy < targetH; dy++)
                        {
                            int r0 = sp + ixBuf[y0Off + dy] * srcW;
                            int r1 = sp + ixBuf[y1Off + dy] * srcW;
                            float wy0v = (float)wBuf[y0Off + dy];
                            float wy1v = (float)wBuf[y1Off + dy];
                            int dr = dp + dy * targetW;
                            for (int dx = 0; dx < targetW; dx++)
                            {
                                int c0 = ixBuf[dx];
                                int c1 = ixBuf[x1Off + dx];
                                float wx0v = (float)wBuf[dx];
                                float wx1v = (float)wBuf[x1Off + dx];
                                float topV = wx0v * Unsafe.Add(ref src, r0 + c0) + wx1v * Unsafe.Add(ref src, r0 + c1);
                                float botV = wx0v * Unsafe.Add(ref src, r1 + c0) + wx1v * Unsafe.Add(ref src, r1 + c1);
                                Unsafe.Add(ref dst, dr + dx) = wy0v * topV + wy1v * botV;
                            }
                        }
                    }
                }
            }
            finally
            {
                ArrayPool<int>.Shared.Return(ixBuf);
                ArrayPool<double>.Shared.Return(wBuf);
            }

            return result;
        }

        return Interpolate(x, BilinearTaps(srcW, targetW), BilinearTaps(srcH, targetH));
    }

    /// <summary>
    /// Bilinear resize of an NCHW tensor with half-pixel centres, <c>src = (dst + 0.5) * in / out - 0.5</c>, clamped to
    /// the image and without antialiasing: OpenCV's <c>INTER_LINEAR</c> and PyTorch's
    /// <c>interpolate(mode="bilinear", align_corners=False)</c>.
    /// </summary>
    public static Tensor<T> ResizeBilinearHalfPixel(Tensor<T> x, int targetH, int targetW)
    {
        int srcH = x.Shape[2];
        int srcW = x.Shape[3];
        if (srcH == targetH && srcW == targetW)
            return x;

        if (IsDirectCpu() && IsDirectTensor(x) && x.Rank == 4 && srcH > 0 && srcW > 0
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            int n = x.Shape[0];
            int c = x.Shape[1];
            int nc = n * c;
            var result = new Tensor<T>(new[] { n, c, targetH, targetW });
            if (nc == 0 || targetH == 0 || targetW == 0)
                return result;

            var ixBuf = ArrayPool<int>.Shared.Rent((targetW + targetH) * 2);
            var wBuf = ArrayPool<double>.Shared.Rent((targetW + targetH) * 2);
            try
            {
                int x1Off = targetW;
                int y0Off = targetW * 2;
                int y1Off = targetW * 2 + targetH;

                long denomW = 2L * targetW;
                double invDenomW = 1.0 / denomW;
                for (int i = 0; i < targetW; i++)
                {
                    long num = ((2L * i + 1) * srcW) - targetW;
                    if (num <= 0)
                    {
                        ixBuf[i] = 0;
                        ixBuf[x1Off + i] = 0;
                        wBuf[i] = 1.0;
                        wBuf[x1Off + i] = 0.0;
                    }
                    else
                    {
                        long i0 = num / denomW;
                        if (i0 >= srcW - 1)
                        {
                            ixBuf[i] = srcW - 1;
                            ixBuf[x1Off + i] = srcW - 1;
                            wBuf[i] = 1.0;
                            wBuf[x1Off + i] = 0.0;
                        }
                        else
                        {
                            ixBuf[i] = (int)i0;
                            ixBuf[x1Off + i] = (int)i0 + 1;
                            double wHi = (num - (i0 * denomW)) * invDenomW;
                            wBuf[i] = 1.0 - wHi;
                            wBuf[x1Off + i] = wHi;
                        }
                    }
                }

                long denomH = 2L * targetH;
                double invDenomH = 1.0 / denomH;
                for (int i = 0; i < targetH; i++)
                {
                    long num = ((2L * i + 1) * srcH) - targetH;
                    if (num <= 0)
                    {
                        ixBuf[y0Off + i] = 0;
                        ixBuf[y1Off + i] = 0;
                        wBuf[y0Off + i] = 1.0;
                        wBuf[y1Off + i] = 0.0;
                    }
                    else
                    {
                        long i0 = num / denomH;
                        if (i0 >= srcH - 1)
                        {
                            ixBuf[y0Off + i] = srcH - 1;
                            ixBuf[y1Off + i] = srcH - 1;
                            wBuf[y0Off + i] = 1.0;
                            wBuf[y1Off + i] = 0.0;
                        }
                        else
                        {
                            ixBuf[y0Off + i] = (int)i0;
                            ixBuf[y1Off + i] = (int)i0 + 1;
                            double wHi = (num - (i0 * denomH)) * invDenomH;
                            wBuf[y0Off + i] = 1.0 - wHi;
                            wBuf[y1Off + i] = wHi;
                        }
                    }
                }

                int srcPlane = srcH * srcW;
                int dstPlane = targetH * targetW;
                if (typeof(T) == typeof(double))
                {
                    ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(x.AsSpan()));
                    ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                    for (int p = 0; p < nc; p++)
                    {
                        int sp = p * srcPlane;
                        int dp = p * dstPlane;
                        for (int dy = 0; dy < targetH; dy++)
                        {
                            int r0 = sp + ixBuf[y0Off + dy] * srcW;
                            int r1 = sp + ixBuf[y1Off + dy] * srcW;
                            double wy0v = wBuf[y0Off + dy];
                            double wy1v = wBuf[y1Off + dy];
                            int dr = dp + dy * targetW;
                            for (int dx = 0; dx < targetW; dx++)
                            {
                                int c0 = ixBuf[dx];
                                int c1 = ixBuf[x1Off + dx];
                                double wx0v = wBuf[dx];
                                double wx1v = wBuf[x1Off + dx];
                                double topV = wx0v * Unsafe.Add(ref src, r0 + c0) + wx1v * Unsafe.Add(ref src, r0 + c1);
                                double botV = wx0v * Unsafe.Add(ref src, r1 + c0) + wx1v * Unsafe.Add(ref src, r1 + c1);
                                Unsafe.Add(ref dst, dr + dx) = wy0v * topV + wy1v * botV;
                            }
                        }
                    }
                }
                else
                {
                    ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(x.AsSpan()));
                    ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                    for (int p = 0; p < nc; p++)
                    {
                        int sp = p * srcPlane;
                        int dp = p * dstPlane;
                        for (int dy = 0; dy < targetH; dy++)
                        {
                            int r0 = sp + ixBuf[y0Off + dy] * srcW;
                            int r1 = sp + ixBuf[y1Off + dy] * srcW;
                            float wy0v = (float)wBuf[y0Off + dy];
                            float wy1v = (float)wBuf[y1Off + dy];
                            int dr = dp + dy * targetW;
                            for (int dx = 0; dx < targetW; dx++)
                            {
                                int c0 = ixBuf[dx];
                                int c1 = ixBuf[x1Off + dx];
                                float wx0v = (float)wBuf[dx];
                                float wx1v = (float)wBuf[x1Off + dx];
                                float topV = wx0v * Unsafe.Add(ref src, r0 + c0) + wx1v * Unsafe.Add(ref src, r0 + c1);
                                float botV = wx0v * Unsafe.Add(ref src, r1 + c0) + wx1v * Unsafe.Add(ref src, r1 + c1);
                                Unsafe.Add(ref dst, dr + dx) = wy0v * topV + wy1v * botV;
                            }
                        }
                    }
                }
            }
            finally
            {
                ArrayPool<int>.Shared.Return(ixBuf);
                ArrayPool<double>.Shared.Return(wBuf);
            }

            return result;
        }

        return Interpolate(x, HalfPixelTaps(srcW, targetW), HalfPixelTaps(srcH, targetH));
    }

    /// <summary>
    /// Resizes images as OpenCV's <c>cv2.resize(INTER_LINEAR)</c> resizes the 8-bit images detectors are published with:
    /// in 11-bit fixed point, so every result is a whole pixel value. An image that holds anything else than whole values
    /// from 0 to 255 has no 8-bit form and is interpolated exactly by <see cref="ResizeBilinearHalfPixel"/>.
    /// </summary>
    public static Tensor<T> ResizePixels(Tensor<T> image, int targetH, int targetW)
    {
        int srcH = image.Shape[2], srcW = image.Shape[3];
        if (srcH == targetH && srcW == targetW) return image;

        var values = image.Contiguous().Cast<double>().ToArray();
        var pixels = new int[values.Length];
        for (int i = 0; i < values.Length; i++)
        {
            double value = values[i];
            if (!(value >= 0 && value <= 255) || value != Math.Floor(value)) return ResizeBilinearHalfPixel(image, targetH, targetW);
            pixels[i] = (int)value;
        }

        int planes = image.Shape[0] * image.Shape[1];
        var result = new double[planes * targetH * targetW];
        // OpenCV averages whole 2x2 blocks when both sides halve exactly.
        bool halves = srcH == 2 * targetH && srcW == 2 * targetW;
        var (left, right, leftWeight, rightWeight) = FixedPointTaps(srcW, targetW, zeroAtEdges: true);
        var (upper, lower, upperWeight, lowerWeight) = FixedPointTaps(srcH, targetH, zeroAtEdges: false);
        System.Threading.Tasks.Parallel.For(0, planes, plane =>
        {
            int source = plane * srcH * srcW, destination = plane * targetH * targetW;
            for (int y = 0; y < targetH; y++)
            {
                int row0 = source + ((halves ? 2 * y : upper[y]) * srcW), row1 = source + ((halves ? (2 * y) + 1 : lower[y]) * srcW);
                for (int x = 0; x < targetW; x++)
                {
                    int value;
                    if (halves)
                    {
                        int column = 2 * x;
                        value = (pixels[row0 + column] + pixels[row0 + column + 1] + pixels[row1 + column] + pixels[row1 + column + 1] + 2) >> 2;
                    }
                    else
                    {
                        int top = (pixels[row0 + left[x]] * leftWeight[x]) + (pixels[row0 + right[x]] * rightWeight[x]);
                        int bottom = (pixels[row1 + left[x]] * leftWeight[x]) + (pixels[row1 + right[x]] * rightWeight[x]);
                        value = (((upperWeight[y] * (top >> 4)) >> 16) + ((lowerWeight[y] * (bottom >> 4)) >> 16) + 2) >> 2;
                    }
                    result[destination + (y * targetW) + x] = value;
                }
            }
        });
        return new Tensor<double>(result, new[] { image.Shape[0], image.Shape[1], targetH, targetW }).Cast<T>();
    }

    /// <summary>Subtracts each channel's mean from an NCHW image and divides by its standard deviation.</summary>
    public static Tensor<T> NormalizeChannels(Tensor<T> image, double[] mean, double[] std)
    {
        if (IsDirectCpu() && IsDirectTensor(image) && image.Rank == 4
            && image.Shape[1] == mean.Length && image.Shape[1] == std.Length
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            int n = image.Shape[0];
            int c = image.Shape[1];
            int plane = image.Shape[2] * image.Shape[3];
            var result = new Tensor<T>(image.Shape.ToArray());
            if (n == 0 || c == 0 || plane == 0)
                return result;

            if (typeof(T) == typeof(double))
            {
                ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(image.AsSpan()));
                ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                for (int b = 0; b < n; b++)
                {
                    int bOff = b * c * plane;
                    for (int ch = 0; ch < c; ch++)
                    {
                        double m = mean[ch];
                        double s = std[ch];
                        double invS = 1.0 / s;
                        int off = bOff + ch * plane;
                        if (double.IsInfinity(invS))
                        {
                            for (int i = 0; i < plane; i++)
                            {
                                Unsafe.Add(ref dst, off + i) = (Unsafe.Add(ref src, off + i) - m) / s;
                            }
                        }
                        else
                        {
                            for (int i = 0; i < plane; i++)
                            {
                                Unsafe.Add(ref dst, off + i) = (Unsafe.Add(ref src, off + i) - m) * invS;
                            }
                        }
                    }
                }
            }
            else
            {
                ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(image.AsSpan()));
                ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                for (int b = 0; b < n; b++)
                {
                    int bOff = b * c * plane;
                    for (int ch = 0; ch < c; ch++)
                    {
                        float m = (float)mean[ch];
                        float invS = (float)(1.0 / std[ch]);
                        int off = bOff + ch * plane;
                        for (int i = 0; i < plane; i++)
                        {
                            Unsafe.Add(ref dst, off + i) = (Unsafe.Add(ref src, off + i) - m) * invS;
                        }
                    }
                }
            }

            return result;
        }

        Tensor<T> PerChannel(double[] values)
            => Engine.TensorBroadcastTo(new Tensor<double>(values, new[] { 1, values.Length, 1, 1 }).Cast<T>(), image.Shape.ToArray());
        return Engine.TensorDivide(Engine.TensorSubtract(image, PerChannel(mean)), PerChannel(std));
    }

    /// <summary>
    /// Resizes images as Pillow's <c>resize(BILINEAR)</c> resizes 8-bit ones: across the rows and then down the columns, in 22-bit
    /// fixed point, averaging over the source pixels when it shrinks. An image that holds anything else than whole values from 0
    /// to 255 has no 8-bit form and is resized with the same weights in <typeparamref name="T"/>.
    /// </summary>
    public static Tensor<T> ResizePillow(Tensor<T> image, int targetH, int targetW)
    {
        int srcH = image.Shape[2], srcW = image.Shape[3];
        if (srcH == targetH && srcW == targetW) return image;
        var values = image.Contiguous().Cast<double>().ToArray();
        var pixels = new int[values.Length];
        for (int i = 0; i < values.Length; i++)
        {
            double value = values[i];
            if (!(value >= 0 && value <= 255) || value != Math.Floor(value))
                return Segmentation.SpatialResampling.ResizeAntialias(Engine, image, targetH, targetW);
            pixels[i] = (int)value;
        }

        int planes = image.Shape[0] * image.Shape[1];
        var columns = PillowTaps(srcW, targetW);
        var rows = PillowTaps(srcH, targetH);
        var result = new double[planes * targetH * targetW];
        System.Threading.Tasks.Parallel.For(0, planes, plane =>
        {
            var wide = new int[srcH * targetW];
            for (int y = 0; y < srcH; y++)
                for (int x = 0; x < targetW; x++)
                    wide[(y * targetW) + x] = PillowSum(pixels, (plane * srcH * srcW) + (y * srcW), 1, columns[x]);
            for (int y = 0; y < targetH; y++)
                for (int x = 0; x < targetW; x++)
                    result[(((plane * targetH) + y) * targetW) + x] = PillowSum(wide, x, targetW, rows[y]);
        });
        return new Tensor<double>(result, new[] { image.Shape[0], image.Shape[1], targetH, targetW }).Cast<T>();
    }

    private const int PillowBits = 22;

    private static int PillowSum(int[] source, int start, int step, (int First, int[] Weights) taps)
    {
        long sum = 1L << (PillowBits - 1);
        for (int k = 0; k < taps.Weights.Length; k++) sum += (long)source[start + ((taps.First + k) * step)] * taps.Weights[k];
        return (int)Math.Min(Math.Max(sum >> PillowBits, 0), 255);
    }

    private static (int First, int[] Weights)[] PillowTaps(int src, int dst)
    {
        // An axis that keeps its size is copied: its one weight is exactly 1.
        var weights = Segmentation.SpatialResampling.BilinearAntialias(src, dst);
        return Enumerable.Range(0, dst).Select(o =>
        {
            int first = 0, last = src - 1;
            while (first < last && weights[o, first] == 0) first++;
            while (last > first && weights[o, last] == 0) last--;
            return (first, Enumerable.Range(first, last - first + 1).Select(i => (int)(0.5 + (weights[o, i] * (1 << PillowBits)))).ToArray());
        }).ToArray();
    }

    /// <summary>
    /// OpenCV's bilinear source pixels and their weights in 1/2048, computed in single precision as it does. Across a row
    /// it moves all the weight to the edge pixel; down a column it repeats the edge row instead.
    /// </summary>
    private static (int[] Lo, int[] Hi, int[] WeightLo, int[] WeightHi) FixedPointTaps(int src, int dst, bool zeroAtEdges)
    {
        const float One = 2048f;
        var lo = new int[dst];
        var hi = new int[dst];
        var weightLo = new int[dst];
        var weightHi = new int[dst];
        double scale = 1.0 / ((double)dst / src);
        for (int i = 0; i < dst; i++)
        {
            float position = (float)(((i + 0.5) * scale) - 0.5);
            int first = (int)Math.Floor(position);
            float fraction = (float)(position - first);
            if (zeroAtEdges && (first < 0 || first >= src - 1)) fraction = 0f;
            lo[i] = Math.Min(Math.Max(first, 0), src - 1);
            hi[i] = Math.Min(Math.Max(first + 1, 0), src - 1);
            weightLo[i] = (int)Math.Round((float)((float)(1f - fraction) * One));
            weightHi[i] = (int)Math.Round((float)(fraction * One));
        }
        return (lo, hi, weightLo, weightHi);
    }

    /// <summary>Surrounds an NCHW tensor with a constant border.</summary>
    public static Tensor<T> PadConstant(Tensor<T> x, int top, int bottom, int left, int right, double value)
    {
        int n = x.Shape[0], c = x.Shape[1];
        if (left > 0 || right > 0)
        {
            var parts = new List<Tensor<T>>(3);
            if (left > 0) parts.Add(Fill(new[] { n, c, x.Shape[2], left }, value));
            parts.Add(x);
            if (right > 0) parts.Add(Fill(new[] { n, c, x.Shape[2], right }, value));
            x = Engine.TensorConcatenate(parts.ToArray(), axis: 3);
        }
        if (top > 0 || bottom > 0)
        {
            var parts = new List<Tensor<T>>(3);
            if (top > 0) parts.Add(Fill(new[] { n, c, top, x.Shape[3] }, value));
            parts.Add(x);
            if (bottom > 0) parts.Add(Fill(new[] { n, c, bottom, x.Shape[3] }, value));
            x = Engine.TensorConcatenate(parts.ToArray(), axis: 2);
        }
        return x;
    }

    private static Tensor<T> Interpolate(Tensor<T> x,
        (int[] Lo, int[] Hi, Tensor<T> WeightLo, Tensor<T> WeightHi) alongWidth,
        (int[] Lo, int[] Hi, Tensor<T> WeightLo, Tensor<T> WeightHi) alongHeight)
    {
        var (x0, x1, wx0, wx1) = alongWidth;
        var (y0, y1, wy0, wy1) = alongHeight;

        // Along width: [N, C, srcH, targetW].
        var left = Select(x, x0, 3);
        var right = Select(x, x1, 3);
        var alongW = Engine.TensorAdd(
            Engine.TensorMultiply(left, Broadcast(wx0, Dims(left), 3)),
            Engine.TensorMultiply(right, Broadcast(wx1, Dims(right), 3)));

        // Along height: [N, C, targetH, targetW].
        var top = Select(alongW, y0, 2);
        var bottom = Select(alongW, y1, 2);
        return Engine.TensorAdd(
            Engine.TensorMultiply(Broadcast(wy0, Dims(top), 2), top),
            Engine.TensorMultiply(Broadcast(wy1, Dims(bottom), 2), bottom));
    }

    /// <summary>
    /// 2x2, stride-2 max pooling in CEIL mode: an odd-sized input keeps its partial last window,
    /// whose maximum is taken over the in-bounds cells only.
    /// </summary>
    /// <remarks>
    /// Implemented by replicating the last row and column when the extent is odd, then pooling in
    /// floor mode. A replicated cell duplicates a value already inside the same window, so it can
    /// never change that window's maximum - which is exactly "max over the in-bounds cells".
    /// Like the engine's pool, the maximum starts at the window's first cell and only a strictly greater cell
    /// replaces it, so a NaN first cell propagates, a later NaN never wins, and an all -inf window stays -inf.
    /// </remarks>
    public static Tensor<T> MaxPool2x2Ceil(Tensor<T> x)
    {
        int h = x.Shape[2];
        int w = x.Shape[3];
        if (IsDirectCpu() && IsDirectTensor(x) && x.Rank == 4 && h > 0 && w > 0
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            int n = x.Shape[0];
            int c = x.Shape[1];
            int outH = (h + 1) >> 1;
            int outW = (w + 1) >> 1;
            var result = new Tensor<T>(new[] { n, c, outH, outW });
            int nc = n * c;
            if (nc == 0)
                return result;
            int srcPlane = h * w;
            int dstPlane = outH * outW;
            int fullH = h >> 1;
            int fullW = w >> 1;
            if (typeof(T) == typeof(double))
            {
                ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(x.AsSpan()));
                ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                for (int p = 0; p < nc; p++)
                {
                    int sp = p * srcPlane;
                    int dp = p * dstPlane;
                    for (int oh = 0; oh < outH; oh++)
                    {
                        int r0 = sp + (oh << 1) * w;
                        int r1 = oh < fullH ? r0 + w : r0;
                        int dr = dp + oh * outW;
                        for (int ow = 0; ow < fullW; ow++)
                        {
                            int c0 = ow << 1;
                            double v0 = Unsafe.Add(ref src, r0 + c0);
                            double v1 = Unsafe.Add(ref src, r0 + c0 + 1);
                            double v2 = Unsafe.Add(ref src, r1 + c0);
                            double v3 = Unsafe.Add(ref src, r1 + c0 + 1);
                            double m = v0;
                            if (v1 > m) m = v1;
                            if (v2 > m) m = v2;
                            if (v3 > m) m = v3;
                            Unsafe.Add(ref dst, dr + ow) = m;
                        }

                        if ((w & 1) != 0)
                        {
                            int c0 = fullW << 1;
                            double v0 = Unsafe.Add(ref src, r0 + c0);
                            double v2 = Unsafe.Add(ref src, r1 + c0);
                            double m = v0;
                            if (v2 > m) m = v2;
                            Unsafe.Add(ref dst, dr + fullW) = m;
                        }
                    }
                }
            }
            else
            {
                ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(x.AsSpan()));
                ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                for (int p = 0; p < nc; p++)
                {
                    int sp = p * srcPlane;
                    int dp = p * dstPlane;
                    for (int oh = 0; oh < outH; oh++)
                    {
                        int r0 = sp + (oh << 1) * w;
                        int r1 = oh < fullH ? r0 + w : r0;
                        int dr = dp + oh * outW;
                        for (int ow = 0; ow < fullW; ow++)
                        {
                            int c0 = ow << 1;
                            float v0 = Unsafe.Add(ref src, r0 + c0);
                            float v1 = Unsafe.Add(ref src, r0 + c0 + 1);
                            float v2 = Unsafe.Add(ref src, r1 + c0);
                            float v3 = Unsafe.Add(ref src, r1 + c0 + 1);
                            float m = v0;
                            if (v1 > m) m = v1;
                            if (v2 > m) m = v2;
                            if (v3 > m) m = v3;
                            Unsafe.Add(ref dst, dr + ow) = m;
                        }

                        if ((w & 1) != 0)
                        {
                            int c0 = fullW << 1;
                            float v0 = Unsafe.Add(ref src, r0 + c0);
                            float v2 = Unsafe.Add(ref src, r1 + c0);
                            float m = v0;
                            if (v2 > m) m = v2;
                            Unsafe.Add(ref dst, dr + fullW) = m;
                        }
                    }
                }
            }

            return result;
        }

        var padded = x;
        if (h % 2 == 1)
        {
            padded = Select(padded, ClampedRange(0, h + 1, h), 2);
        }

        if (w % 2 == 1)
        {
            padded = Select(padded, ClampedRange(0, w + 1, w), 3);
        }

        return Engine.MaxPool2DWithIndices(padded, new[] { 2, 2 }, new[] { 2, 2 }, out _);
    }

    /// <summary>
    /// Max pooling with window and stride both equal to <c>(kernelH, kernelW)</c>, in FLOOR mode:
    /// trailing rows or columns that do not fill a whole window are dropped.
    /// </summary>
    public static Tensor<T> MaxPoolFloor(Tensor<T> x, int kernelH, int kernelW)
        => Engine.MaxPool2DWithIndices(x, new[] { kernelH, kernelW }, new[] { kernelH, kernelW }, out _);

    /// <summary>
    /// Stride-1 "same" max pooling with a square window of odd size <paramref name="kernelSize"/>:
    /// the output has the input's spatial size and each window's maximum is taken over the cells that
    /// fall inside the image (out-of-bounds positions are ignored, not treated as zero).
    /// </summary>
    public static Tensor<T> MaxPoolSame(Tensor<T> x, int kernelSize)
        => MaxPoolPadded(x, kernelSize, 1, kernelSize / 2);

    /// <summary>
    /// Max pooling with a square window, a stride and symmetric padding, where padded positions are
    /// ignored rather than treated as zero - PyTorch's <c>nn.MaxPool2d(kernel, stride, padding)</c>
    /// in floor mode.
    /// </summary>
    public static Tensor<T> MaxPoolPadded(Tensor<T> x, int kernelSize, int stride, int padding)
    {
        if (padding < 0 || padding >= kernelSize)
        {
            throw new ArgumentOutOfRangeException(nameof(padding), padding,
                $"Padding must lie in [0, kernelSize) = [0, {kernelSize}).");
        }

        // The engine pool skips padded positions (PyTorch's -inf padding) and records the padded backward.
        return Engine.MaxPool2D(x, kernelSize, stride, padding);
    }

    /// <summary>
    /// Normalises each channel of an NCHW tensor with the statistics of the CURRENT batch
    /// (biased variance, no affine parameters): <c>(x - mean_c) / sqrt(var_c + eps)</c>.
    /// </summary>
    public static Tensor<T> BatchStatisticsNorm(Tensor<T> x, double epsilon)
    {
        if (IsDirectCpu() && IsDirectTensor(x) && x.Rank == 4
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            int n = x.Shape[0];
            int c = x.Shape[1];
            int h = x.Shape[2];
            int w = x.Shape[3];
            int hw = h * w;
            int count = n * hw;
            var result = new Tensor<T>(new[] { n, c, h, w });
            if (c == 0 || count == 0)
                return result;

            var stats = ArrayPool<double>.Shared.Rent(c * 2);
            try
            {
                Array.Clear(stats, 0, c * 2);
                double invCount = 1.0 / count;
                if (typeof(T) == typeof(double))
                {
                    ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(x.AsSpan()));
                    ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                    int idx = 0;
                    for (int bi = 0; bi < n; bi++)
                    {
                        for (int ch = 0; ch < c; ch++)
                        {
                            double s = stats[ch];
                            int end = idx + hw;
                            for (; idx < end; idx++)
                                s += Unsafe.Add(ref src, idx);
                            stats[ch] = s;
                        }
                    }

                    for (int ch = 0; ch < c; ch++)
                        stats[ch] *= invCount;

                    idx = 0;
                    for (int bi = 0; bi < n; bi++)
                    {
                        for (int ch = 0; ch < c; ch++)
                        {
                            double m = stats[ch];
                            double vs = stats[c + ch];
                            int end = idx + hw;
                            for (; idx < end; idx++)
                            {
                                double d = Unsafe.Add(ref src, idx) - m;
                                vs += d * d;
                            }

                            stats[c + ch] = vs;
                        }
                    }

                    for (int ch = 0; ch < c; ch++)
                        stats[c + ch] = 1.0 / Math.Sqrt(stats[c + ch] * invCount + epsilon);

                    idx = 0;
                    for (int bi = 0; bi < n; bi++)
                    {
                        for (int ch = 0; ch < c; ch++)
                        {
                            double m = stats[ch];
                            double invS = stats[c + ch];
                            int end = idx + hw;
                            for (; idx < end; idx++)
                                Unsafe.Add(ref dst, idx) = (Unsafe.Add(ref src, idx) - m) * invS;
                        }
                    }
                }
                else
                {
                    ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(x.AsSpan()));
                    ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                    int idx = 0;
                    for (int bi = 0; bi < n; bi++)
                    {
                        for (int ch = 0; ch < c; ch++)
                        {
                            double s = stats[ch];
                            int end = idx + hw;
                            for (; idx < end; idx++)
                                s += Unsafe.Add(ref src, idx);
                            stats[ch] = s;
                        }
                    }

                    for (int ch = 0; ch < c; ch++)
                        stats[ch] *= invCount;

                    idx = 0;
                    for (int bi = 0; bi < n; bi++)
                    {
                        for (int ch = 0; ch < c; ch++)
                        {
                            double m = stats[ch];
                            double vs = stats[c + ch];
                            int end = idx + hw;
                            for (; idx < end; idx++)
                            {
                                double d = Unsafe.Add(ref src, idx) - m;
                                vs += d * d;
                            }

                            stats[c + ch] = vs;
                        }
                    }

                    for (int ch = 0; ch < c; ch++)
                        stats[c + ch] = 1.0 / Math.Sqrt(stats[c + ch] * invCount + epsilon);

                    idx = 0;
                    for (int bi = 0; bi < n; bi++)
                    {
                        for (int ch = 0; ch < c; ch++)
                        {
                            // The variance pass centred on the double mean, so the output does too; only
                            // the normalized value is rounded to float.
                            double m = stats[ch];
                            double invS = stats[c + ch];
                            int end = idx + hw;
                            for (; idx < end; idx++)
                                Unsafe.Add(ref dst, idx) = (float)((Unsafe.Add(ref src, idx) - m) * invS);
                        }
                    }
                }
            }
            finally
            {
                ArrayPool<double>.Shared.Return(stats);
            }

            return result;
        }

        var axes = new[] { 0, 2, 3 };
        var mean = Engine.ReduceMean(x, axes, true);
        var centered = Engine.TensorSubtract(x, Engine.TensorBroadcastTo(mean, Dims(x)));
        var variance = Engine.ReduceMean(Engine.TensorMultiply(centered, centered), axes, true);
        var std = Engine.TensorSqrt(Engine.TensorAddScalar(variance, NumOps.FromDouble(epsilon)));
        return Engine.TensorDivide(centered, Engine.TensorBroadcastTo(std, Dims(x)));
    }

    /// <summary>
    /// Concatenates NCHW tensors along the channel axis.
    /// </summary>
    public static Tensor<T> ConcatChannels(Tensor<T> first, Tensor<T> second)
        => Engine.TensorConcatenate(new[] { first, second }, 1);

    /// <summary>Fills a parameter tensor with draws from U(-<paramref name="bound"/>, <paramref name="bound"/>), in storage order.</summary>
    internal static void FillUniform(Tensor<T> tensor, Random random, double bound)
    {
        var values = new double[tensor.Length];
        for (int i = 0; i < values.Length; i++) values[i] = ((random.NextDouble() * 2) - 1) * bound;
        AiDotNet.Helpers.ConversionsHelper.FromDoubles<T>(values, tensor.AsWritableSpan());
    }

    /// <summary>
    /// Flattens the spatial axes of an NCHW tensor into a token sequence <c>[N, H*W, C]</c>, in
    /// row-major spatial order.
    /// </summary>
    public static Tensor<T> FlattenSpatial(Tensor<T> x)
    {
        int n = x.Shape[0], c = x.Shape[1], h = x.Shape[2], w = x.Shape[3];
        return Engine.Reshape(Engine.TensorPermute(x, new[] { 0, 2, 3, 1 }), new[] { n, h * w, c });
    }

    /// <summary>
    /// Inverse of <see cref="FlattenSpatial"/>: <c>[N, H*W, C]</c> back to <c>[N, C, H, W]</c>.
    /// </summary>
    public static Tensor<T> UnflattenSpatial(Tensor<T> tokens, int height, int width)
    {
        int n = tokens.Shape[0], c = tokens.Shape[2];
        return Engine.TensorPermute(Engine.Reshape(tokens, new[] { n, height, width, c }), new[] { 0, 3, 1, 2 });
    }

    /// <summary>
    /// Layer normalisation over the last axis with learnable scale and shift:
    /// <c>gamma * (x - mean) / sqrt(var + eps) + beta</c>, biased variance.
    /// </summary>
    public static Tensor<T> LayerNormLastAxis(Tensor<T> x, Tensor<T> gamma, Tensor<T> beta, double epsilon)
        => Engine.LayerNorm(x, gamma, beta, epsilon, out _, out _);

    /// <summary>
    /// Multi-head scaled dot-product attention over <c>[N, L, D]</c> sequences. Heads are the
    /// contiguous <c>D / numHeads</c> slices of the model dimension, softmax runs over the keys,
    /// and the heads are concatenated back in order. No projections: the caller applies those.
    /// </summary>
    /// <param name="query">Queries <c>[N, Lq, D]</c>.</param>
    /// <param name="key">Keys <c>[N, Lk, D]</c>.</param>
    /// <param name="value">Values <c>[N, Lk, D]</c>.</param>
    /// <param name="numHeads">Number of heads; must divide <c>D</c>.</param>
    /// <param name="scale">Score scale, normally <c>1 / sqrt(D / numHeads)</c>.</param>
    /// <param name="causal">When true, query <c>i</c> attends only to keys <c>j &lt;= i</c>.</param>
    /// <param name="scoreBias">Optional additive bias on the scaled scores, broadcastable to
    /// <c>[N, H, Lq, Lk]</c> - for example <see cref="RelativePositionBias"/>.</param>
    /// <param name="weightTransform">Applied to the attention weights after the softmax, such as dropout.</param>
    /// <returns>The attended values <c>[N, Lq, D]</c>.</returns>
    public static Tensor<T> MultiHeadAttention(
        Tensor<T> query, Tensor<T> key, Tensor<T> value, int numHeads, double scale, bool causal = false,
        Tensor<T>? scoreBias = null, Func<Tensor<T>, Tensor<T>>? weightTransform = null)
    {
        int n = query.Shape[0], lq = query.Shape[1], d = query.Shape[2], lk = key.Shape[1];
        int headDim = d / numHeads;

        var q = SplitHeads(query, numHeads, headDim);
        var k = SplitHeads(key, numHeads, headDim);
        var v = SplitHeads(value, numHeads, headDim);

        var scores = Engine.TensorMultiplyScalar(
            Engine.TensorMatMul(q, Engine.TensorPermute(k, new[] { 0, 1, 3, 2 })), NumOps.FromDouble(scale));

        if (scoreBias is not null)
        {
            scores = Engine.TensorAdd(scores, Engine.TensorBroadcastTo(scoreBias, Dims(scores)));
        }

        if (causal)
        {
            scores = Engine.TensorAdd(scores, Engine.TensorBroadcastTo(CausalMask(lq, lk), Dims(scores)));
        }

        var weights = Engine.Softmax(scores, -1);
        if (weightTransform is not null) weights = weightTransform(weights);
        var attended = Engine.TensorMatMul(weights, v); // [N, H, Lq, hd]
        return Engine.Reshape(Engine.TensorPermute(attended, new[] { 0, 2, 1, 3 }), new[] { n, lq, d });
    }

    /// <summary>
    /// The additive causal mask <c>[1, 1, Lq, Lk]</c>: a large negative score where key <c>j &gt; i</c> for query
    /// <c>i</c>, else zero. The large negative gives a blocked key an attention weight that underflows to exactly
    /// zero after the softmax, matching a loop that skips <c>j &gt; i</c>.
    /// </summary>
    /// <remarks>
    /// The upper triangle above the diagonal is selected by integer position (<c>triu</c> with diagonal 1), never by
    /// comparing index ramps held in <typeparamref name="T"/>: half precision cannot hold every index above 2048, so
    /// such a comparison unblocks future keys in long sequences.
    /// </remarks>
    internal static Tensor<T> CausalMask(int lq, int lk)
    {
        if (IsDirectCpu() && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            var result = new Tensor<T>(new[] { 1, 1, lq, lk });
            if (lq == 0 || lk == 0)
                return result;
            if (typeof(T) == typeof(double))
            {
                ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                for (int i = 0; i < lq; i++)
                {
                    int row = i * lk;
                    for (int j = i + 1; j < lk; j++)
                        Unsafe.Add(ref dst, row + j) = -1e30;
                }
            }
            else
            {
                ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                for (int i = 0; i < lq; i++)
                {
                    int row = i * lk;
                    for (int j = i + 1; j < lk; j++)
                        Unsafe.Add(ref dst, row + j) = -1e30f;
                }
            }

            return result;
        }

        return Engine.Reshape(Engine.TensorTriu(Fill(new[] { lq, lk }, NumOps.FromDouble(-1e30)), 1), new[] { 1, 1, lq, lk });
    }

    private static Tensor<T> SplitHeads(Tensor<T> x, int numHeads, int headDim)
    {
        int n = x.Shape[0], l = x.Shape[1];
        return Engine.TensorPermute(Engine.Reshape(x, new[] { n, l, numHeads, headDim }), new[] { 0, 2, 1, 3 });
    }

    /// <summary>
    /// Pads a <c>[rows, width]</c> tensor with zero rows to exactly <paramref name="count"/> rows.
    /// </summary>
    /// <remarks>
    /// A two-stage detector's per-RoI heads have one row per proposal, and how many proposals survive NMS depends on
    /// the scores. Padding them to the proposal cap gives the raw prediction a layout fixed by the input size alone.
    /// </remarks>
    /// <exception cref="InvalidOperationException">Thrown when <paramref name="rows"/> already has more rows.</exception>
    public static Tensor<T> PadRows(Tensor<T> rows, int count)
    {
        int present = rows.Shape[0];
        if (present > count)
            throw new InvalidOperationException($"{present} rows exceed the fixed count of {count}.");
        if (present == count)
            return rows;

        // Padding an already padded tensor keeps its prediction count: its own padding rows are not predictions.
        int predictions = PredictionRows(rows);
        var padded = Engine.TensorConstantPad(rows, new[] { 0, 0, 0, count - present }, NumOps.Zero);
        PaddedPredictionRows.Remove(padded);
        PaddedPredictionRows.Add(padded, new System.Runtime.CompilerServices.StrongBox<int>(predictions));
        return padded;
    }

    /// <summary>
    /// The rows of each <see cref="PadRows"/> result that are predictions rather than padding, keyed by the padded
    /// tensor so the raw training step can tell them apart without every head having to report it.
    /// </summary>
    private static readonly System.Runtime.CompilerServices.ConditionalWeakTable<Tensor<T>, System.Runtime.CompilerServices.StrongBox<int>>
        PaddedPredictionRows = new();

    /// <summary>The leading rows of <paramref name="output"/> that are predictions: all of them unless <see cref="PadRows"/> padded it.</summary>
    internal static int PredictionRows(Tensor<T> output)
    {
        if (output.Rank == 0) return 1;
        return PaddedPredictionRows.TryGetValue(output, out var present) ? present.Value : output.Shape[0];
    }

    /// <summary>
    /// Mean squared error over the <paramref name="predictionCount"/> positions of a
    /// <c>ConcatenateTrainableOutputs</c> result that are predictions. Every other position already equals the
    /// target, so it adds nothing to the sum, and it must add nothing to the count either: dividing by the padded
    /// layout made a two-stage detector's loss rise whenever training let more proposals survive NMS, although
    /// every prediction's error fell.
    /// </summary>
    /// <remarks>
    /// Half cannot hold the sum before the division: 40 000 squared errors of 4 sum to 160 000, past Half's 65504,
    /// although the mean is 4 (see <see cref="Mean"/>). Nor can it hold <c>1 / count</c> once the count passes a few
    /// thousand: the reciprocal falls into the subnormals, where it rounds by up to half its value, and to zero past
    /// 2^25. For Half the count is split into a power of two <c>2^s</c> (the largest not above it) and the factor
    /// <c>2^s / count</c> in <c>(1/2, 1]</c>. Each difference is scaled by half of the power of two before it is
    /// squared, which is exact, so the sum is <c>sum (p - t)^2 / 2^s</c> -- between the mean and twice it, never past
    /// Half's range when the mean is not -- and the factor, which Half holds to 11 bits, finishes the division. The
    /// gradient, <c>2 (p - t) / count</c>, is then the wide types' wherever Half can represent it: no reciprocal of
    /// the count is ever rounded on the way. That 16-bit sum still rounds at every step, so the value is then
    /// corrected to the mean summed in float and divided in double, by adding a constant the gradient does not see.
    /// </remarks>
    internal static Tensor<T> MeanSquaredErrorOverPredictions(Tensor<T> predicted, Tensor<T> target, int predictionCount)
    {
        var difference = Engine.TensorSubtract(predicted, target);
        var squared = Engine.TensorMultiply(difference, difference);
        int count = Math.Max(1, predictionCount > 0 && predictionCount <= squared.Length ? predictionCount : squared.Length);

        if (typeof(T) != typeof(Half))
        {
            return Engine.TensorMultiplyScalar(Engine.ReduceSum(squared, null), NumOps.FromDouble(1.0 / count));
        }

        // count = 2^shift * (count / 2^shift), with the second factor in [1, 2).
        int shift = 0;
        while ((count >> (shift + 1)) > 0) shift++;
        int lowShift = shift / 2;
        var scaledLow = Engine.TensorMultiplyScalar(difference, NumOps.FromDouble(Math.Pow(2.0, -lowShift)));
        var scaledHigh = Engine.TensorMultiplyScalar(difference, NumOps.FromDouble(Math.Pow(2.0, lowShift - shift)));
        var mean = Engine.TensorMultiplyScalar(
            Engine.ReduceSum(Engine.TensorMultiply(scaledLow, scaledHigh), null),
            NumOps.FromDouble(Math.Pow(2.0, shift) / count));
        double correction;
        using (new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>())
        {
            double accurate = Engine.TensorSum(squared.Cast<float>()) / (double)count;
            correction = accurate - NumOps.ToDouble(mean.Contiguous().GetFlat(0));
        }

        return correction == 0.0 ? mean : Engine.TensorAddScalar(mean, NumOps.FromDouble(correction));
    }

    /// <summary>
    /// Concatenates every head's raw output into one tensor. When all outputs share a leading
    /// (per-image) dimension N, each is flattened to <c>[N, -1]</c> and the result is
    /// <c>[N, total]</c>; when they do not - a two-stage detector's per-RoI heads beside its per-image
    /// RPN maps - everything is flattened into <c>[1, total]</c>. A single output is returned unchanged.
    /// </summary>
    public static Tensor<T> ConcatenateOutputs(IReadOnlyList<Tensor<T>> outputs)
    {
        if (outputs.Count == 0)
        {
            return new Tensor<T>(new[] { 1, 0 });
        }

        if (outputs.Count == 1)
        {
            return outputs[0];
        }

        bool sharedLeading = true;
        for (int i = 1; i < outputs.Count && sharedLeading; i++)
        {
            sharedLeading = outputs[i].Shape[0] == outputs[0].Shape[0] && outputs[i].Shape[0] > 0;
        }

        var flat = new Tensor<T>[outputs.Count];
        for (int i = 0; i < outputs.Count; i++)
        {
            int leading = sharedLeading ? outputs[i].Shape[0] : 1;
            flat[i] = Engine.Reshape(outputs[i], new[] { leading, outputs[i].Length / leading });
        }

        return Engine.TensorConcatenate(flat, 1);
    }

    /// <summary>
    /// <see cref="ConcatenateOutputs"/> of a forward pass that handles one image, run on each image of
    /// <paramref name="input"/> in turn: row <c>b</c> of the result is exactly the single-image prediction of image
    /// <c>b</c>.
    /// </summary>
    /// <remarks>
    /// A two-stage detector's RoI head classifies one image's proposals per pass. Running it on a batch used to pool
    /// and classify only image 0's RoIs and return a single row, so every later image's detections were lost
    /// (#2988). A batch of one is passed straight through.
    /// </remarks>
    internal static Tensor<T> ConcatenateOutputsPerImage(Tensor<T> input, Func<Tensor<T>, IReadOnlyList<Tensor<T>>> forward)
    {
        if (input is null) throw new ArgumentNullException(nameof(input));
        if (forward is null) throw new ArgumentNullException(nameof(forward));
        int batch = input.Shape[0];
        if (input.Shape.Length != 4 || batch <= 1)
            return ConcatenateOutputs(forward(input));

        var imageShape = input.Shape.ToArray();
        imageShape[0] = 1;
        var rows = new Tensor<T>[batch];
        for (int b = 0; b < batch; b++)
        {
            var start = new int[imageShape.Length];
            start[0] = b;
            var image = Engine.TensorSlice(input, start, imageShape);
            var row = ConcatenateOutputs(forward(image));
            rows[b] = Engine.Reshape(row, new[] { 1, row.Length });
        }

        return Engine.TensorConcatenate(rows, 0);
    }

    /// <summary>
    /// <see cref="ConcatenateTrainableOutputs(IReadOnlyList{Tensor{T}}, IReadOnlyCollection{int}, Tensor{T}?, out int)"/>
    /// of a forward pass that handles one image, run on each image in turn, so a raw training step sees exactly the
    /// <c>[batch, perImage]</c> layout <see cref="ConcatenateOutputsPerImage"/> gives <c>Predict</c>.
    /// </summary>
    /// <remarks>
    /// Running a one-image forward on the whole batch trained image 0's RoI heads beside every image's RPN maps, a
    /// <c>[1, C + batch * R]</c> layout no <c>Predict</c> output has. Each image keeps its own data-output masking and
    /// padding exclusion; <paramref name="predictionCount"/> sums the images' prediction positions. A batch of one is
    /// passed straight through.
    /// </remarks>
    internal static Tensor<T> ConcatenateTrainableOutputsPerImage(Tensor<T> input,
        Func<Tensor<T>, IReadOnlyList<Tensor<T>>> forward, IReadOnlyCollection<int> dataOutputs, Tensor<T>? target,
        out int predictionCount)
    {
        if (input is null) throw new ArgumentNullException(nameof(input));
        if (forward is null) throw new ArgumentNullException(nameof(forward));
        int batch = input.Shape[0];
        if (input.Shape.Length != 4 || batch <= 1)
            return ConcatenateTrainableOutputs(forward(input), dataOutputs, target, out predictionCount);

        // A target in Predict's layout has one row per image; any other target leaves the masked positions at zero.
        bool rowTargets = target is not null && target.Rank == 2 && target.Shape[0] == batch;
        var imageShape = input.Shape.ToArray();
        imageShape[0] = 1;
        var rows = new Tensor<T>[batch];
        predictionCount = 0;
        for (int b = 0; b < batch; b++)
        {
            var start = new int[imageShape.Length];
            start[0] = b;
            var outputs = forward(Engine.TensorSlice(input, start, imageShape));

            Tensor<T>? imageTarget = null;
            if (rowTargets && target is not null)
            {
                var targetRow = Engine.TensorSlice(target, new[] { b, 0 }, new[] { 1, target.Shape[1] });
                var layout = ConcatenateOutputs(outputs).Shape.ToArray();
                if (targetRow.Length == layout.Aggregate(1, (a, d) => a * d))
                    imageTarget = Engine.Reshape(targetRow, layout);
            }

            var row = ConcatenateTrainableOutputs(outputs, dataOutputs, imageTarget, out int imagePredictions);
            predictionCount += imagePredictions;
            rows[b] = Engine.Reshape(row, new[] { 1, row.Length });
        }

        return Engine.TensorConcatenate(rows, 0);
    }

    /// <summary>
    /// <see cref="ConcatenateOutputs"/> for a raw regression step, with the outputs listed in
    /// <paramref name="dataOutputs"/> taken out of the loss. Those outputs are data the step cannot change,
    /// such as the boxes a two-stage detector's head received, so their positions carry the target's own
    /// values: their squared error is zero and they no longer dominate the loss. When
    /// <paramref name="target"/> is null or shaped differently, those positions are zero.
    /// </summary>
    public static Tensor<T> ConcatenateTrainableOutputs(IReadOnlyList<Tensor<T>> outputs, IReadOnlyCollection<int> dataOutputs,
        Tensor<T>? target)
        => ConcatenateTrainableOutputs(outputs, dataOutputs, target, out _);

    /// <summary>
    /// The same, also taking out the padding rows <see cref="PadRows"/> appended, and reporting how many positions
    /// are predictions.
    /// </summary>
    /// <param name="outputs">The forward outputs.</param>
    /// <param name="dataOutputs">The outputs that are data rather than predictions.</param>
    /// <param name="target">The step's target; the positions taken out carry its values.</param>
    /// <param name="predictionCount">
    /// The positions that are predictions - neither a data output nor a padding row - and so the denominator of the
    /// step's mean squared error (<see cref="MeanSquaredErrorOverPredictions"/>).
    /// </param>
    public static Tensor<T> ConcatenateTrainableOutputs(IReadOnlyList<Tensor<T>> outputs, IReadOnlyCollection<int> dataOutputs,
        Tensor<T>? target, out int predictionCount)
    {
        var prediction = ConcatenateOutputs(outputs);

        // Count first: the masks below are only needed when some position is not a prediction.
        var predictedPerOutput = new int[outputs.Count];
        predictionCount = 0;
        for (int i = 0; i < outputs.Count; i++)
        {
            if (dataOutputs.Contains(i))
            {
                predictedPerOutput[i] = -1;
                continue;
            }

            // Row-major: a head's first PredictionRows rows are its predictions, the rest PadRows' zero padding.
            int rows = outputs[i].Rank > 0 ? outputs[i].Shape[0] : 1;
            int perRow = rows == 0 ? 0 : outputs[i].Length / rows;
            predictedPerOutput[i] = Math.Min(rows, PredictionRows(outputs[i])) * perRow;
            predictionCount += predictedPerOutput[i];
        }

        if (predictionCount == prediction.Length)
        {
            return prediction;
        }

        var ops = MathHelper.GetNumericOperations<T>();
        var keep = new Tensor<T>[outputs.Count];
        var drop = new Tensor<T>[outputs.Count];
        for (int i = 0; i < outputs.Count; i++)
        {
            keep[i] = new Tensor<T>(outputs[i].Shape.ToArray());
            drop[i] = new Tensor<T>(outputs[i].Shape.ToArray());
            int predicted = predictedPerOutput[i];
            if (predicted < 0)
            {
                drop[i].Fill(ops.One);
                continue;
            }

            keep[i].AsWritableSpan().Slice(0, predicted).Fill(ops.One);
            drop[i].AsWritableSpan().Slice(predicted).Fill(ops.One);
        }

        var kept = Engine.TensorMultiply(prediction, ConcatenateOutputs(keep));
        if (target is null || !target.Shape.ToArray().SequenceEqual(prediction.Shape.ToArray()))
        {
            return kept;
        }

        return Engine.TensorAdd(kept, Engine.TensorMultiply(target, ConcatenateOutputs(drop)));
    }

    /// <summary>
    /// Builds a Swin relative-position bias <c>[1, H, L, L]</c> from a learnable table
    /// <c>[R, H]</c> and an index map <c>index[i, j]</c> into its rows. The lookup is a gather, so the
    /// table receives gradients.
    /// </summary>
    public static Tensor<T> RelativePositionBias(Tensor<T> table, int[,] index)
    {
        int lq = index.GetLength(0), lk = index.GetLength(1), heads = table.Shape[1];
        var flat = new int[lq * lk];
        for (int i = 0; i < lq; i++)
        {
            for (int j = 0; j < lk; j++)
            {
                flat[(i * lk) + j] = index[i, j];
            }
        }

        var gathered = Select(table, flat, 0);                                     // [L*L, H]
        return Engine.Reshape(Engine.TensorPermute(gathered, new[] { 1, 0 }), new[] { 1, heads, lq, lk });
    }

    /// <summary>
    /// Rolls a <c>[N, H, W, C]</c> map by <paramref name="shift"/> along both spatial axes with
    /// wrap-around: <c>out[i, j] = x[(i - shift) mod H, (j - shift) mod W]</c> (Swin's cyclic shift).
    /// </summary>
    public static Tensor<T> CyclicShift(Tensor<T> x, int shift)
        => Engine.TensorRoll(x, new[] { shift, shift }, new[] { 1, 2 });

    /// <summary>
    /// Partitions a <c>[N, H, W, C]</c> map into non-overlapping <paramref name="windowSize"/>
    /// squares, zero-padding the bottom and right edges up to a multiple of the window size.
    /// Returns <c>[N * nH * nW, windowSize^2, C]</c> with windows in row-major order per image and
    /// tokens in row-major order per window.
    /// </summary>
    public static (Tensor<T> Windows, int WindowsH, int WindowsW) WindowPartition(Tensor<T> x, int windowSize)
    {
        int n = x.Shape[0], h = x.Shape[1], w = x.Shape[2], c = x.Shape[3];
        int padH = (windowSize - (h % windowSize)) % windowSize;
        int padW = (windowSize - (w % windowSize)) % windowSize;

        var padded = ZeroPadBottomRight(x, padH, padW);

        int wh = (h + padH) / windowSize, ww = (w + padW) / windowSize;
        var blocks = Engine.Reshape(padded, new[] { n, wh, windowSize, ww, windowSize, c });
        var ordered = Engine.TensorPermute(blocks, new[] { 0, 1, 3, 2, 4, 5 });   // [N, wh, ww, ws, ws, C]
        return (Engine.Reshape(ordered, new[] { n * wh * ww, windowSize * windowSize, c }), wh, ww);
    }

    /// <summary>
    /// Inverse of <see cref="WindowPartition"/>: reassembles windows into a <c>[N, H, W, C]</c> map
    /// and drops the padding.
    /// </summary>
    public static Tensor<T> WindowReverse(
        Tensor<T> windows, int windowsH, int windowsW, int batch, int height, int width, int windowSize)
    {
        int c = windows.Shape[2];
        var blocks = Engine.Reshape(windows, new[] { batch, windowsH, windowsW, windowSize, windowSize, c });
        var ordered = Engine.TensorPermute(blocks, new[] { 0, 1, 3, 2, 4, 5 });   // [N, wh, ws, ww, ws, C]
        var full = Engine.Reshape(ordered, new[] { batch, windowsH * windowSize, windowsW * windowSize, c });
        if (full.Shape[1] == height && full.Shape[2] == width)
        {
            return full;
        }

        return Engine.TensorSlice(full, new[] { 0, 0, 0, 0 }, new[] { batch, height, width, c });
    }

    /// <summary>
    /// Applies a row-wise layer (a linear map, typically) independently to every position of a
    /// <c>[..., features]</c> tensor by folding the leading axes into one batch axis and unfolding the
    /// result. Replaces the copy-one-row, forward, copy-back loops, which were slow and severed the tape.
    /// </summary>
    public static Tensor<T> Tokenwise(Tensor<T> x, Func<Tensor<T>, Tensor<T>> rowwise)
    {
        int rank = x.Shape.Length;
        if (rank <= 2)
        {
            return rowwise(x);
        }

        int rows = 1;
        for (int d = 0; d < rank - 1; d++)
        {
            rows *= x.Shape[d];
        }

        var result = rowwise(Engine.Reshape(x, new[] { rows, x.Shape[rank - 1] }));
        var outShape = new int[rank];
        for (int d = 0; d < rank - 1; d++)
        {
            outShape[d] = x.Shape[d];
        }

        outShape[rank - 1] = result.Shape[1];
        return Engine.Reshape(result, outShape);
    }

    /// <summary>
    /// Swin patch merging on a <c>[N, H, W, C]</c> map: zero-pads odd sides to even, then
    /// concatenates each 2x2 quad's tokens along channels in Swin's order x0 = (r0,c0), x1 = (r1,c0),
    /// x2 = (r0,c1), x3 = (r1,c1) (Liu et al. 2021; transformers <c>SwinPatchMerging</c>), giving
    /// <c>[N, (H/2)*(W/2), 4C]</c> with quads in row-major order. The channel order is what a reference
    /// checkpoint's merge LayerNorm and reduction weights are laid out for.
    /// </summary>
    public static Tensor<T> PatchMerge2x2(Tensor<T> x)
    {
        int n = x.Shape[0], h = x.Shape[1], w = x.Shape[2], c = x.Shape[3];
        var padded = ZeroPadBottomRight(x, h & 1, w & 1);
        int newH = (h + (h & 1)) / 2, newW = (w + (w & 1)) / 2;
        var quads = Engine.Reshape(padded, new[] { n, newH, 2, newW, 2, c });
        var ordered = Engine.TensorPermute(quads, new[] { 0, 1, 3, 4, 2, 5 });    // [N, newH, newW, col, row, C]
        return Engine.Reshape(ordered, new[] { n, newH * newW, 4 * c });
    }

    /// <summary>
    /// Zero-pads a <c>[N, H, W, C]</c> map with <paramref name="padH"/> rows at the bottom and
    /// <paramref name="padW"/> columns at the right, by concatenating constant zero blocks (which the
    /// tape treats as constants, so the gradient passes straight through to the original cells).
    /// </summary>
    public static Tensor<T> ZeroPadBottomRight(Tensor<T> x, int padH, int padW)
    {
        int n = x.Shape[0], h = x.Shape[1], w = x.Shape[2], c = x.Shape[3];
        if (padH == 0 && padW == 0)
            return x;

        if (IsDirectCpu() && IsDirectTensor(x) && x.Rank == 4)
        {
            int newH = h + padH;
            int newW = w + padW;
            var result = new Tensor<T>(new[] { n, newH, newW, c });
            if (n == 0 || h == 0 || w == 0 || c == 0)
                return result;
            var src = x.AsSpan();
            var dst = result.AsWritableSpan();
            int rowElems = w * c;
            int dstRowStride = newW * c;
            int srcImgStride = h * rowElems;
            int dstImgStride = newH * dstRowStride;
            for (int bi = 0; bi < n; bi++)
            {
                int sb = bi * srcImgStride;
                int db = bi * dstImgStride;
                if (padW == 0)
                {
                    src.Slice(sb, srcImgStride).CopyTo(dst.Slice(db, srcImgStride));
                }
                else
                {
                    for (int row = 0; row < h; row++)
                        src.Slice(sb + row * rowElems, rowElems).CopyTo(dst.Slice(db + row * dstRowStride, rowElems));
                }
            }

            return result;
        }

        var padded = x;
        if (padH > 0)
        {
            padded = Engine.TensorConcatenate(new[] { padded, new Tensor<T>(new[] { n, padH, w, c }) }, 1);
        }

        if (padW > 0)
        {
            padded = Engine.TensorConcatenate(new[] { padded, new Tensor<T>(new[] { n, h + padH, padW, c }) }, 2);
        }

        return padded;
    }

    /// <summary>
    /// RoIAlign: pools each region of interest into an <c>outputSize x outputSize</c> grid by averaging
    /// <c>samplingRatio^2</c> bilinear samples per bin, over an NCHW feature map - torchvision's <c>roi_align</c>
    /// with <c>aligned = false</c>, as its <c>MultiScaleRoIAlign</c> runs it for Faster, Mask and Cascade R-CNN.
    /// </summary>
    /// <remarks>
    /// <para>
    /// The boxes are constants: as in torchvision, the gradient flows into the features, not the box coordinates.
    /// A RoI is at least one feature cell on each side, a sample outside <c>[-1, size]</c> contributes zero but still
    /// counts in its bin's average, and coordinates in <c>(-1, 0]</c> clamp to the first cell.
    /// </para>
    /// <para>
    /// The engine kernel builds each RoI's bilinear taps once and gathers them per channel. This used to be composed
    /// from GridSample, a batched product and two permutes, which the tape held as four RoI-sized intermediates (about
    /// 850 MB over five FasterRCNN training steps), and it averaged only the in-bounds samples, unlike torchvision.
    /// </para>
    /// </remarks>
    /// <param name="features">Feature map <c>[N, C, H, W]</c>.</param>
    /// <param name="boxes">Per-RoI <c>(x1, y1, x2, y2)</c> in image coordinates, length <c>4 * R</c>.</param>
    /// <param name="batchIndices">Per-RoI image index into <paramref name="features"/>, length <c>R</c>.</param>
    /// <param name="spatialScale">Image-to-feature-map scale.</param>
    /// <param name="outputSize">Pooled grid side.</param>
    /// <param name="samplingRatio">Samples per bin side; 0 or less picks <c>ceil(roi size / outputSize)</c> per RoI.</param>
    /// <param name="aligned">Whether the samples move by half a cell onto the cells' centres (<c>aligned=True</c>).</param>
    /// <returns>Pooled features <c>[R, C, outputSize, outputSize]</c>.</returns>
    public static Tensor<T> RoIAlign(
        Tensor<T> features, double[] boxes, int[] batchIndices, double spatialScale, int outputSize, int samplingRatio,
        bool aligned = false)
    {
        int rois = batchIndices.Length;
        if (rois == 0)
        {
            return new Tensor<T>(new[] { 0, features.Shape[1], outputSize, outputSize });
        }

        return Engine.RoIAlign(features, RoIRows(boxes, batchIndices), outputSize, outputSize, (float)spatialScale,
            samplingRatio, aligned);
    }

    /// <summary>
    /// RoIAlign exactly as torchvision's <c>roi_align</c> (and mmcv's <c>RoIAlign</c>) computes it, on the tape over the
    /// features: with <paramref name="aligned"/> the box is shifted by half a pixel and its size is not clamped to 1; each
    /// bin averages <c>samplingRatio²</c> bilinear samples over ALL samples (a sample beyond [-1, size] contributes zero but
    /// still counts); and a sample in [-1, 0] reads the edge, as does one at or past size - 1. The engine kernel computes
    /// exactly that; this entry point only fixes the sampling ratio and exposes the alignment.
    /// </summary>
    /// <param name="features">Feature map <c>[N, C, H, W]</c>.</param>
    /// <param name="boxes">Per-RoI <c>(x1, y1, x2, y2)</c> in image coordinates, length <c>4 * R</c>.</param>
    /// <param name="batchIndices">Per-RoI image index into <paramref name="features"/>, length <c>R</c>.</param>
    /// <param name="spatialScale">Image-to-feature-map scale.</param>
    /// <param name="outputSize">Pooled grid side.</param>
    /// <param name="samplingRatio">Samples per bin side (positive).</param>
    /// <param name="aligned">Whether to shift the box by half a pixel (torchvision's <c>aligned=True</c>).</param>
    /// <returns>Pooled features <c>[R, C, outputSize, outputSize]</c>.</returns>
    public static Tensor<T> RoIAlignExact(
        Tensor<T> features, double[] boxes, int[] batchIndices, double spatialScale, int outputSize, int samplingRatio, bool aligned)
    {
        if (samplingRatio <= 0) throw new ArgumentOutOfRangeException(nameof(samplingRatio));
        int rois = batchIndices.Length;
        int channels = features.Shape[1];
        if (rois == 0) return new Tensor<T>(new[] { 0, channels, outputSize, outputSize });

        int batch = features.Shape[0];
        int height = features.Shape[2];
        int width = features.Shape[3];
        int totalBins = rois * outputSize * outputSize;
        int samplesPerBin = samplingRatio * samplingRatio;
        int tapsPerBin = 4 * samplesPerBin;
        var tapIndices = new int[totalBins * tapsPerBin];
        var tapWeightsDouble = new double[totalBins * tapsPerBin];
        bool useFloatCoords = typeof(T) == typeof(float);
        double invSamples = 1.0 / samplesPerBin;

        for (int r = 0; r < rois; r++)
        {
            int imgIndex = batchIndices[r];
            if (imgIndex < 0 || imgIndex >= batch)
                throw new ArgumentOutOfRangeException(nameof(batchIndices), $"RoI batch index {imgIndex} is outside [0, {batch}).");
            int imgOffset = imgIndex * height * width;

            double roiStartW, roiStartH, roiEndW, roiEndH, binSizeH, binSizeW;
            if (useFloatCoords)
            {
                float fScale = (float)spatialScale;
                float fOffset = aligned ? 0.5f : 0.0f;
                float fx1 = ((float)boxes[4 * r] * fScale) - fOffset;
                float fy1 = ((float)boxes[(4 * r) + 1] * fScale) - fOffset;
                float fx2 = ((float)boxes[(4 * r) + 2] * fScale) - fOffset;
                float fy2 = ((float)boxes[(4 * r) + 3] * fScale) - fOffset;
                float fRoiW = aligned ? fx2 - fx1 : Math.Max(fx2 - fx1, 1.0f);
                float fRoiH = aligned ? fy2 - fy1 : Math.Max(fy2 - fy1, 1.0f);
                roiStartW = fx1;
                roiStartH = fy1;
                roiEndW = fx2;
                roiEndH = fy2;
                binSizeW = fRoiW / outputSize;
                binSizeH = fRoiH / outputSize;
            }
            else
            {
                double dOffset = aligned ? 0.5 : 0.0;
                roiStartW = (boxes[4 * r] * spatialScale) - dOffset;
                roiStartH = (boxes[(4 * r) + 1] * spatialScale) - dOffset;
                roiEndW = (boxes[(4 * r) + 2] * spatialScale) - dOffset;
                roiEndH = (boxes[(4 * r) + 3] * spatialScale) - dOffset;
                double roiW = aligned ? roiEndW - roiStartW : Math.Max(roiEndW - roiStartW, 1.0);
                double roiH = aligned ? roiEndH - roiStartH : Math.Max(roiEndH - roiStartH, 1.0);
                binSizeW = roiW / outputSize;
                binSizeH = roiH / outputSize;
            }

            for (int ph = 0; ph < outputSize; ph++)
            {
                for (int pw = 0; pw < outputSize; pw++)
                {
                    int binWrite = (((r * outputSize) + ph) * outputSize + pw) * tapsPerBin;
                    for (int iy = 0; iy < samplingRatio; iy++)
                    {
                        double y = useFloatCoords
                            ? (float)roiStartH + (ph * (float)binSizeH) + ((iy + 0.5f) * (float)binSizeH / samplingRatio)
                            : roiStartH + (ph * binSizeH) + ((iy + 0.5) * binSizeH / samplingRatio);
                        for (int ix = 0; ix < samplingRatio; ix++)
                        {
                            double x = useFloatCoords
                                ? (float)roiStartW + (pw * (float)binSizeW) + ((ix + 0.5f) * (float)binSizeW / samplingRatio)
                                : roiStartW + (pw * binSizeW) + ((ix + 0.5) * binSizeW / samplingRatio);

                            int tapBase = binWrite + (((iy * samplingRatio) + ix) * 4);
                            if (height <= 0 || width <= 0 || y < -1.0 || y > height || x < -1.0 || x > width)
                            {
                                continue;
                            }

                            if (y <= 0.0) y = 0.0;
                            if (x <= 0.0) x = 0.0;

                            int yLow = (int)Math.Floor(y);
                            int xLow = (int)Math.Floor(x);
                            int yHigh;
                            if (yLow >= height - 1)
                            {
                                yHigh = yLow = height - 1;
                                y = yLow;
                            }
                            else
                            {
                                yHigh = yLow + 1;
                            }

                            int xHigh;
                            if (xLow >= width - 1)
                            {
                                xHigh = xLow = width - 1;
                                x = xLow;
                            }
                            else
                            {
                                xHigh = xLow + 1;
                            }

                            double ly = useFloatCoords ? (float)y - yLow : y - yLow;
                            double lx = useFloatCoords ? (float)x - xLow : x - xLow;
                            double hy = useFloatCoords ? 1.0f - (float)ly : 1.0 - ly;
                            double hx = useFloatCoords ? 1.0f - (float)lx : 1.0 - lx;

                            tapIndices[tapBase] = imgOffset + (yLow * width) + xLow;
                            tapIndices[tapBase + 1] = imgOffset + (yLow * width) + xHigh;
                            tapIndices[tapBase + 2] = imgOffset + (yHigh * width) + xLow;
                            tapIndices[tapBase + 3] = imgOffset + (yHigh * width) + xHigh;

                            tapWeightsDouble[tapBase] = (hy * hx) * invSamples;
                            tapWeightsDouble[tapBase + 1] = (hy * lx) * invSamples;
                            tapWeightsDouble[tapBase + 2] = (ly * hx) * invSamples;
                            tapWeightsDouble[tapBase + 3] = (ly * lx) * invSamples;
                        }
                    }
                }
            }
        }

        Tensor<int> indexTensor;
        Tensor<T> weightTensor;
        using (AiDotNet.Tensors.Engines.Compilation.GraphMode.SuspendRecording())
        {
            indexTensor = new Tensor<int>(new[] { tapIndices.Length }, new Vector<int>(tapIndices));
            weightTensor = new Tensor<double>(new[] { 1, totalBins, tapsPerBin }, new Vector<double>(tapWeightsDouble)).Cast<T>();
        }

        var flatFeatures = Engine.Reshape(
            Engine.TensorPermute(features, new[] { 1, 0, 2, 3 }),
            new[] { channels, batch * height * width });
        var gathered = Engine.Reshape(
            Engine.TensorGather(flatFeatures, indexTensor, axis: 1),
            new[] { channels, totalBins, tapsPerBin });
        var weighted = Engine.TensorMultiply(
            gathered,
            Engine.TensorBroadcastTo(weightTensor, new[] { channels, totalBins, tapsPerBin }));
        var pooled = Engine.ReduceSum(weighted, new[] { 2 }, keepDims: false);
        return Engine.TensorPermute(
            Engine.Reshape(pooled, new[] { channels, rois, outputSize, outputSize }),
            new[] { 1, 0, 2, 3 });
    }

    // The engine's RoI rows: (batch index, x1, y1, x2, y2) per RoI, the box coordinates multiplied by boxScale.
    private static Tensor<T> RoIRows(double[] boxes, int[] batchIndices, double boxScale = 1.0)
    {
        int rois = batchIndices.Length;
        var rows = new double[rois * 5];
        for (int r = 0; r < rois; r++)
        {
            rows[5 * r] = batchIndices[r];
            for (int k = 0; k < 4; k++)
            {
                rows[(5 * r) + 1 + k] = boxes[(4 * r) + k] * boxScale;
            }
        }

        return new Tensor<double>(new[] { rois, 5 }, new Vector<double>(rows)).Cast<T>();
    }

    /// <summary>
    /// RoIAlign: pools each region of interest into an <c>outputSize x outputSize</c> grid by averaging
    /// <c>samplingRatio^2</c> bilinear samples per bin, over an NCHW feature map - torchvision's <c>roi_align</c>
    /// with <c>aligned = false</c>, as its <c>MultiScaleRoIAlign</c> runs it for Faster, Mask and Cascade R-CNN.
    /// </summary>
    /// <remarks>
    /// <para>
    /// The boxes are constants: as in torchvision, the gradient flows into the features, not the box coordinates.
    /// A RoI is at least one feature cell on each side, a sample outside <c>[-1, size]</c> contributes zero but still
    /// counts in its bin's average, and coordinates in <c>(-1, 0]</c> clamp to the first cell.
    /// </para>
    /// <para>
    /// The engine kernel builds each RoI's bilinear taps once and gathers them per channel. This used to be composed
    /// from GridSample, a batched product and two permutes, which the tape held as four RoI-sized intermediates (about
    /// 850 MB over five FasterRCNN training steps), and it averaged only the in-bounds samples, unlike torchvision.
    /// </para>
    /// </remarks>
    /// <param name="features">Feature map <c>[N, C, H, W]</c>.</param>
    /// <param name="boxes">Per-RoI <c>(x1, y1, x2, y2)</c> in image coordinates, length <c>4 * R</c>.</param>
    /// <param name="batchIndices">Per-RoI image index into <paramref name="features"/>, length <c>R</c>.</param>
    /// <param name="spatialScale">Image-to-feature-map scale.</param>
    /// <param name="outputSize">Pooled grid side.</param>
    /// <param name="samplingRatio">Samples per bin side; 0 or less picks <c>ceil(roi size / outputSize)</c> per RoI.</param>
    /// <param name="aligned">Whether the samples move by half a cell onto the cells' centres (<c>aligned=True</c>).</param>
    /// <returns>Pooled features <c>[R, C, outputSize, outputSize]</c>.</returns>
    public static Tensor<T> RoIAlign(
        Tensor<T> features, Tensor<T> boxes, int[] batchIndices, double spatialScale, int outputSize, int samplingRatio,
        bool aligned = false)
    {
        int rois = batchIndices.Length;
        if (rois == 0)
        {
            return new Tensor<T>(new[] { 0, features.Shape[1], outputSize, outputSize });
        }

        // The engine's rows are (batch index, x1, y1, x2, y2): the first 4 * R box values, row-major.
        var flatBoxes = Engine.Reshape(boxes, new[] { boxes.Length });
        var boxRows = Engine.Reshape(Engine.TensorSlice(flatBoxes, new[] { 0 }, new[] { 4 * rois }), new[] { rois, 4 });
        int maxIndex = 0;
        foreach (int index in batchIndices)
        {
            maxIndex = Math.Max(maxIndex, index);
        }

        var indexColumn = Engine.Reshape(IndicesAsValues(batchIndices, maxIndex + 1), new[] { rois, 1 });
        var boxTensor = Engine.Concat(new[] { indexColumn, boxRows }, 1);
        return Engine.RoIAlign(features, boxTensor, outputSize, outputSize, (float)spatialScale, samplingRatio, aligned);
    }

    /// <summary>
    /// Gathers slices of <paramref name="x"/> along <paramref name="axis"/> at the given indices.
    /// </summary>
    public static Tensor<T> Select(Tensor<T> x, int[] indices, int axis)
        => Engine.TensorGather(x, new Tensor<int>(new[] { indices.Length }, new Vector<int>(indices)), axis);

    /// <summary>Indices <c>start .. end-1</c> clamped into <c>[0, extent-1]</c>.</summary>
    private static int[] ClampedRange(int start, int end, int extent)
    {
        var result = new int[end - start];
        for (int i = 0; i < result.Length; i++)
        {
            result[i] = Math.Min(Math.Max(start + i, 0), extent - 1);
        }

        return result;
    }

    private static (int[] Lo, int[] Hi, Tensor<T> WeightLo, Tensor<T> WeightHi) BilinearTaps(int src, int dst)
    {
        // The source position i * src / dst splits exactly, in integers, into the tap lo = floor(i * src / dst) and
        // the remainder r = i * src - lo * dst, so frac = r / dst. Only that final division happens in T: forming
        // the position itself in T (a ramp scaled by src / dst) loses whole pixels in half precision.
        var lo = new int[dst];
        var hi = new int[dst];
        var remainder = new int[dst];
        for (int i = 0; i < dst; i++)
        {
            long scaled = (long)i * src;
            int i0 = (int)(scaled / dst);
            lo[i] = i0;
            hi[i] = Math.Min(i0 + 1, src - 1);
            remainder[i] = (int)(scaled - ((long)i0 * dst));
        }

        var wHi = Engine.TensorDivideScalar(IndicesAsValues(remainder, dst), NumOps.FromDouble(dst));
        var wLo = Engine.ScalarMinusTensor(NumOps.One, wHi);
        return (lo, hi, wLo, wHi);
    }

    private static (int[] Lo, int[] Hi, Tensor<T> WeightLo, Tensor<T> WeightHi) HalfPixelTaps(int src, int dst)
    {
        // (i + 0.5) * src / dst - 0.5 = ((2i + 1) * src - dst) / (2 * dst), split exactly in integers as above.
        var lo = new int[dst];
        var hi = new int[dst];
        var remainder = new int[dst];
        long denominator = 2L * dst;
        for (int i = 0; i < dst; i++)
        {
            long numerator = ((2L * i + 1) * src) - dst;
            if (numerator <= 0) continue; // before the first centre: the first pixel
            long i0 = numerator / denominator;
            if (i0 >= src - 1)
            {
                lo[i] = hi[i] = src - 1; // past the last centre: the last pixel
                continue;
            }
            lo[i] = (int)i0;
            hi[i] = (int)i0 + 1;
            remainder[i] = (int)(numerator - (i0 * denominator));
        }

        var wHi = Engine.TensorDivideScalar(IndicesAsValues(remainder, 2 * dst), NumOps.FromDouble(denominator));
        var wLo = Engine.ScalarMinusTensor(NumOps.One, wHi);
        return (lo, hi, wLo, wHi);
    }

    /// <summary>
    /// Expands a per-position weight vector along <paramref name="axis"/> to the full target shape.
    /// </summary>
    private static Tensor<T> Broadcast(Tensor<T> weights, int[] dims, int axis)
    {
        var viewShape = new int[dims.Length];
        for (int d = 0; d < dims.Length; d++)
        {
            viewShape[d] = d == axis ? weights.Length : 1;
        }

        return Engine.TensorBroadcastTo(Engine.Reshape(weights, viewShape), dims);
    }

    /// <summary>
    /// The integers in <paramref name="indices"/> as values of type <typeparamref name="T"/>: a gather
    /// from the ramp <c>0 .. count-1</c>, so every value is exact. Each index must lie in <c>[0, count)</c>.
    /// </summary>
    public static Tensor<T> IndicesAsValues(int[] indices, int count)
        => IndicesAsValues(new Tensor<int>(new[] { indices.Length }, new Vector<int>(indices)), count);

    /// <inheritdoc cref="IndicesAsValues(int[], int)"/>
    public static Tensor<T> IndicesAsValues(Tensor<int> indices, int count)
        => Engine.TensorGather(Engine.TensorArange<T>(0, Math.Max(count, 1), 1), indices, 0);

    /// <summary>
    /// The mean of every element of <paramref name="values"/> (zero when empty), with each element divided by
    /// <c>sqrt(n)</c> before the sum and the sum divided by <c>sqrt(n)</c> again.
    /// </summary>
    /// <remarks>
    /// Summing first overflows half precision once the total passes 65504 (for example 40 000 box losses near 2), and
    /// dividing every element by <c>n</c> first drops small terms into subnormals. The square-root split keeps both
    /// the terms and the partial sums in range for wide types; Half sums in float instead.
    /// </remarks>
    public static T Mean(Tensor<T> values)
    {
        if (values.Length == 0)
        {
            return NumOps.Zero;
        }

        if (IsDirectCpu() && IsDirectTensor(values)
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            int n = values.Length;
            if (typeof(T) == typeof(double))
            {
                double invRoot = 1.0 / Math.Sqrt(n);
                ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(values.AsSpan()));
                double sum = 0.0;
                for (int i = 0; i < n; i++)
                    sum += Unsafe.Add(ref src, i) * invRoot;
                double res = sum * invRoot;
                return Unsafe.As<double, T>(ref res);
            }
            else
            {
                float invRoot = (float)(1.0 / Math.Sqrt(n));
                ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(values.AsSpan()));
                float sum = 0.0f;
                for (int i = 0; i < n; i++)
                    sum += Unsafe.Add(ref src, i) * invRoot;
                float res = sum * invRoot;
                return Unsafe.As<float, T>(ref res);
            }
        }

        if (typeof(T) == typeof(Half))
        {
            // The split alone is not enough in 16 bits: 16384 values of 1024 scale to 8 each, and their sum of 131072
            // is still past Half's 65504 although the mean is 1024. Sum in float and divide in double, rounding the
            // mean to T once.
            return NumOps.FromDouble(Engine.TensorSum(values.Cast<float>()) / (double)values.Length);
        }

        var root = NumOps.FromDouble(Math.Sqrt(values.Length));
        return NumOps.Divide(Engine.TensorSum(Engine.TensorDivideScalar(values, root)), root);
    }

    /// <summary>A new tensor of the given shape with every element set to <paramref name="value"/>.</summary>
    public static Tensor<T> Fill(int[] shape, T value)
    {
        var result = new Tensor<T>(shape);
        Engine.TensorFill(result, value);
        return result;
    }

    /// <summary>A new tensor of the given shape with every element set to <paramref name="value"/>.</summary>
    public static Tensor<T> Fill(int[] shape, double value) => Fill(shape, NumOps.FromDouble(value));

    /// <summary>
    /// Copies <paramref name="input"/> into a new ONNX Runtime <c>float</c> tensor of the same shape, converting
    /// the whole buffer in one bulk call.
    /// </summary>
    /// <remarks>
    /// Reads the logical, row-major values: a strided view (the models batch their input with a reshape that
    /// accepts one) is made contiguous first. The read goes through the read-only span, so a shared copy-on-write
    /// input is not privatized just to be read, as the writable <c>Data</c> accessor would.
    /// </remarks>
    public static Microsoft.ML.OnnxRuntime.Tensors.DenseTensor<float> ToOnnxFloat(Tensor<T> input)
    {
        var source = input.IsContiguous ? input : input.Contiguous();
        var data = new float[source.Length];
        NumOps.ToFloatSpan(source.AsSpan(), data);
        return new Microsoft.ML.OnnxRuntime.Tensors.DenseTensor<float>(data, source.Shape.ToArray());
    }

    /// <summary>
    /// Copies an ONNX Runtime <c>float</c> output into a new tensor of <typeparamref name="T"/> with the same
    /// dimensions, converting the whole buffer in one bulk call.
    /// </summary>
    public static Tensor<T> FromOnnxFloat(Microsoft.ML.OnnxRuntime.Tensors.Tensor<float> output)
    {
        var dense = output.ToDenseTensor();
        var data = new T[dense.Length];
        NumOps.FromFloatSpan(dense.Buffer.Span, data);
        return new Tensor<T>(dense.Dimensions.ToArray(), new Vector<T>(data));
    }

    /// <summary>A rank-2 <c>[rows.Count, columns]</c> tensor from per-row value arrays (no arithmetic).</summary>
    public static Tensor<T> FromRows(IReadOnlyList<T[]> rows, int columns)
        => new Tensor<T>(new[] { rows.Count, columns }, new Vector<T>(rows.SelectMany(r => r).ToArray()));

    /// <summary>Converts a tensor's logical elements to a <c>double[]</c> in one bulk cast.</summary>
    public static double[] ToDoubles(Tensor<T> tensor)
    {
        var source = tensor.IsContiguous ? tensor : tensor.Contiguous();
        return source.Cast<double>().AsSpan().ToArray();
    }

    /// <summary>Creates a tensor of <typeparamref name="T"/> from a <c>double[]</c> in one bulk cast.</summary>
    public static Tensor<T> FromDoubles(double[] values, int[] shape)
        => new Tensor<double>(shape, new Vector<double>(values)).Cast<T>();

    /// <summary>Writes a tensor's elements as <c>double</c> values to a <see cref="BinaryWriter"/> using a bulk conversion.</summary>
    public static void WriteTensorDoubles(BinaryWriter writer, Tensor<T> tensor)
    {
        var source = tensor.IsContiguous ? tensor : tensor.Contiguous();
        var doubles = ConversionsHelper.ToDoubles<T>(source.AsSpan());
        for (int i = 0; i < doubles.Length; i++)
        {
            writer.Write(doubles[i]);
        }
    }

    /// <summary>Reads <c>tensor.Length</c> <c>double</c> values from a <see cref="BinaryReader"/> into <paramref name="tensor"/> using a bulk conversion.</summary>
    public static void ReadTensorDoubles(BinaryReader reader, Tensor<T> tensor)
    {
        int len = tensor.Length;
        var doubles = new double[len];
        for (int i = 0; i < len; i++)
        {
            doubles[i] = reader.ReadDouble();
        }

        if (tensor.IsContiguous)
        {
            ConversionsHelper.FromDoubles<T>(doubles, tensor.AsWritableSpan());
            tensor.MarkModified();
        }
        else
        {
            tensor.CopyFromArray(ConversionsHelper.FromDoubles<T>(doubles));
        }
    }

    private static int[] Dims(Tensor<T> t)
    {
        var dims = new int[t.Shape.Length];
        for (int i = 0; i < dims.Length; i++)
        {
            dims[i] = t.Shape[i];
        }

        return dims;
    }
}
