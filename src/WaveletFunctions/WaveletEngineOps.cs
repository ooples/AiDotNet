using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.WaveletFunctions;

/// <summary>
/// Whole-array filter-bank primitives shared by the wavelet implementations, expressed as engine operations.
/// </summary>
/// <typeparam name="T">The numeric type of the signal and filter values.</typeparam>
/// <remarks>
/// <para>
/// Every primitive reproduces one of the scalar loops the wavelets used before: zero-padded linear convolution,
/// "same"-length centred convolution, periodic (circular) correlation with a stride, zero-insertion upsampling and
/// decimation. They only differ from those loops in the order the products are summed.
/// </para>
/// </remarks>
internal static class WaveletEngineOps<T>
{
    private static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();

    private static IEngine Engine => AiDotNetEngine.Current;

    private static bool IsDirectCpu()
        => AiDotNetEngine.Current.GetType() == typeof(CpuEngine)
            && !GraphMode.IsActive
            && GradientTape<T>.Current is null;

    private static bool IsDirectTensor(Tensor<T> tensor)
        => tensor is not SparseTensor<T> && tensor.IsContiguous && !tensor.HasPendingGpuData;

    /// <summary>
    /// Full linear convolution with zero padding: <c>result[i] = sum_j input[i - j] * kernel[j]</c>,
    /// length <c>input.Length + kernel.Length - 1</c>.
    /// </summary>
    internal static Vector<T> FullConvolve(Vector<T> input, Vector<T> kernel)
    {
        int resultLength = input.Length + kernel.Length - 1;
        if (input.Length == 0 || kernel.Length == 0)
        {
            var zeros = new Vector<T>(Math.Max(resultLength, 0));
            zeros.Fill(NumOps.Zero);
            return zeros;
        }

        if (IsDirectCpu() && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            var result = new Vector<T>(resultLength);
            ConvolveDirect(input.AsSpan(), kernel.AsSpan(), result.AsWritableSpan(), 0);
            return result;
        }

        return FullConvolveTensor(Tensor<T>.FromVector(input), Tensor<T>.FromVector(kernel)).ToVector();
    }

    /// <summary>
    /// Full linear convolution of two rank-1 tensors (see <see cref="FullConvolve(Vector{T}, Vector{T})"/>).
    /// </summary>
    internal static Tensor<T> FullConvolveTensor(Tensor<T> input, Tensor<T> kernel)
    {
        int n = input.Length;
        int k = kernel.Length;
        if (IsDirectCpu() && IsDirectTensor(input) && IsDirectTensor(kernel) && n > 0 && k > 0
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            var result = new Tensor<T>(new[] { n + k - 1 });
            ConvolveDirect(input.AsSpan(), kernel.AsSpan(), result.AsWritableSpan(), 0);
            return result;
        }

        // Convolution is cross-correlation with the reversed kernel over the input zero-padded by k - 1.
        var flipped = Engine.TensorFlip(kernel, new[] { 0 });
        var output = Engine.Conv1D(input.Reshape(1, 1, n), flipped.Reshape(1, 1, k), 1, k - 1, 1);
        return output.Reshape(n + k - 1);
    }

    /// <summary>
    /// Centred "same"-length convolution with zero padding:
    /// <c>result[i] = sum_j input[i - j + filter.Length / 2] * filter[j]</c>, length <c>input.Length</c>.
    /// </summary>
    internal static Vector<T> CenteredConvolve(Vector<T> input, Vector<T> filter)
    {
        if (input.Length == 0)
        {
            return new Vector<T>(0);
        }

        if (filter.Length == 0)
        {
            var zeros = new Vector<T>(input.Length);
            zeros.Fill(NumOps.Zero);
            return zeros;
        }

        if (IsDirectCpu() && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            var result = new Vector<T>(input.Length);
            ConvolveDirect(input.AsSpan(), filter.AsSpan(), result.AsWritableSpan(), filter.Length / 2);
            return result;
        }

        return FullConvolve(input, filter).GetSubVector(filter.Length / 2, input.Length);
    }

    /// <summary>
    /// Reverses a vector: <c>result[i] = input[input.Length - 1 - i]</c>.
    /// </summary>
    internal static Vector<T> Reverse(Vector<T> input)
    {
        if (input.Length == 0)
        {
            return new Vector<T>(0);
        }

        if (IsDirectCpu())
        {
            int n = input.Length;
            var result = new Vector<T>(n);
            var src = input.AsSpan();
            var dst = result.AsWritableSpan();
            for (int i = 0; i < n; i++)
            {
                dst[i] = src[n - 1 - i];
            }

            return result;
        }

        return Engine.TensorFlip(Tensor<T>.FromVector(input), new[] { 0 }).ToVector();
    }

    /// <summary>
    /// Keeps every <paramref name="factor"/>-th sample starting at 0, <paramref name="count"/> samples in total.
    /// </summary>
    internal static Vector<T> Decimate(Vector<T> input, int factor, int count)
    {
        if (count <= 0)
        {
            return new Vector<T>(0);
        }

        if (IsDirectCpu() && factor >= 0 && (count - 1) * (long)factor < input.Length)
        {
            var result = new Vector<T>(count);
            var src = input.AsSpan();
            var dst = result.AsWritableSpan();
            for (int i = 0; i < count; i++)
            {
                dst[i] = src[i * factor];
            }

            return result;
        }

        return Engine.StridedGather(input, 0, factor, count);
    }

    /// <summary>
    /// Inserts <c>factor - 1</c> zeros after every sample: <c>result[i * factor] = input[i]</c>, length
    /// <c>input.Length * factor</c>.
    /// </summary>
    internal static Vector<T> Upsample(Vector<T> input, int factor)
    {
        var result = new Vector<T>(input.Length * factor);
        if (IsDirectCpu() && factor > 0 && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            var src = input.AsSpan();
            var dst = result.AsWritableSpan();
            for (int i = 0; i < src.Length; i++)
            {
                dst[i * factor] = src[i];
            }

            return result;
        }

        result.Fill(NumOps.Zero);
        if (input.Length > 0)
        {
            Engine.StridedScatter(result, input, 0, factor);
        }

        return result;
    }

    /// <summary>
    /// Periodic correlation with a stride:
    /// <c>result[i] = sum_j filter[j] * input[(stride * i + dilation * j + shift) mod input.Length]</c> for
    /// <c>i &lt; count</c>.
    /// </summary>
    internal static Vector<T> PeriodicCorrelate(
        Vector<T> input, Vector<T> filter, int stride, int count, int shift = 0, int dilation = 1)
    {
        if (count <= 0)
        {
            return new Vector<T>(0);
        }

        if (filter.Length == 0)
        {
            var zeros = new Vector<T>(count);
            zeros.Fill(NumOps.Zero);
            return zeros;
        }

        int n = input.Length;
        int length = filter.Length;
        if (IsDirectCpu() && n > 0 && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            var result = new Vector<T>(count);
            int startIdx = ((shift % n) + n) % n;
            if (typeof(T) == typeof(double))
            {
                ref double x = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(input.AsSpan()));
                ref double f = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(filter.AsSpan()));
                ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                if (dilation == 1)
                {
                    for (int i = 0; i < count; i++)
                    {
                        int baseIdx = (startIdx + (int)(((long)stride * i) % n)) % n;
                        if (baseIdx < 0) baseIdx += n;
                        double acc = 0.0;
                        int idx = baseIdx;
                        for (int j = 0; j < length; j++)
                        {
                            acc += Unsafe.Add(ref f, j) * Unsafe.Add(ref x, idx);
                            idx++;
                            if (idx == n) idx = 0;
                        }

                        Unsafe.Add(ref dst, i) = acc;
                    }
                }
                else
                {
                    int dilMod = ((dilation % n) + n) % n;
                    for (int i = 0; i < count; i++)
                    {
                        int idx = (startIdx + (int)(((long)stride * i) % n)) % n;
                        if (idx < 0) idx += n;
                        double acc = 0.0;
                        for (int j = 0; j < length; j++)
                        {
                            acc += Unsafe.Add(ref f, j) * Unsafe.Add(ref x, idx);
                            idx += dilMod;
                            if (idx >= n) idx -= n;
                        }

                        Unsafe.Add(ref dst, i) = acc;
                    }
                }
            }
            else
            {
                ref float x = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(input.AsSpan()));
                ref float f = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(filter.AsSpan()));
                ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                int dilMod = ((dilation % n) + n) % n;
                for (int i = 0; i < count; i++)
                {
                    int idx = (startIdx + (int)(((long)stride * i) % n)) % n;
                    if (idx < 0) idx += n;
                    float acc = 0.0f;
                    for (int j = 0; j < length; j++)
                    {
                        acc += Unsafe.Add(ref f, j) * Unsafe.Add(ref x, idx);
                        idx += dilMod;
                        if (idx >= n) idx -= n;
                    }

                    Unsafe.Add(ref dst, i) = acc;
                }
            }

            return result;
        }

        int extendedLength = stride * (count - 1) + dilation * (length - 1) + 1;

        // Rotate so the window of output 0 starts at index 0, then wrap the signal periodically far enough
        // for the last window.
        var signal = Tensor<T>.FromVector(input);
        int start = ((shift % n) + n) % n;
        if (start != 0)
        {
            signal = Engine.TensorRoll(signal, new[] { -start }, new[] { 0 });
        }

        int copies = (extendedLength + n - 1) / n;
        if (copies > 1)
        {
            signal = Engine.TensorTile(signal, new[] { copies });
        }

        var extended = Engine.TensorSlice(signal, new[] { 0 }, new[] { extendedLength });
        var output = Engine.Conv1D(
            extended.Reshape(1, 1, extendedLength),
            Tensor<T>.FromVector(filter).Reshape(1, 1, length),
            stride,
            0,
            dilation);
        return output.Reshape(count).ToVector();
    }

    /// <summary>
    /// Periodic two-channel synthesis, the adjoint of the periodic analysis
    /// <c>a[i] = sum_j h[j] x[(2i + j) mod n]</c>, <c>d[i] = sum_j g[j] x[(2i + j) mod n]</c>:
    /// <c>x[m] = sum_j h[j] up(a)[(m - j) mod n] + g[j] up(d)[(m - j) mod n]</c>, where <c>up</c> inserts a zero
    /// after every coefficient and <c>n = 2 * a.Length</c>. For orthonormal filters this inverts the analysis.
    /// </summary>
    internal static Vector<T> PeriodicSynthesis(Vector<T> approximation, Vector<T> detail, Vector<T> low, Vector<T> high)
    {
        int outputLength = approximation.Length * 2;
        if (outputLength == 0)
        {
            return new Vector<T>(0);
        }

        if (IsDirectCpu() && detail.Length == approximation.Length
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            int halfLen = approximation.Length;
            int lowLen = low.Length;
            int highLen = high.Length;
            var result = new Vector<T>(outputLength);
            if (typeof(T) == typeof(double))
            {
                ref double a = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(approximation.AsSpan()));
                ref double d = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(detail.AsSpan()));
                ref double h = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(low.AsSpan()));
                ref double g = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(high.AsSpan()));
                ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                for (int m = 0; m < outputLength; m++)
                {
                    int parity = m & 1;
                    int startHalf = m >> 1;
                    double acc = 0.0;
                    int aIdx = startHalf;
                    for (int j = parity; j < lowLen; j += 2)
                    {
                        acc += Unsafe.Add(ref h, j) * Unsafe.Add(ref a, aIdx);
                        if (--aIdx < 0) aIdx = halfLen - 1;
                    }

                    int dIdx = startHalf;
                    for (int j = parity; j < highLen; j += 2)
                    {
                        acc += Unsafe.Add(ref g, j) * Unsafe.Add(ref d, dIdx);
                        if (--dIdx < 0) dIdx = halfLen - 1;
                    }

                    Unsafe.Add(ref dst, m) = acc;
                }
            }
            else
            {
                ref float a = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(approximation.AsSpan()));
                ref float d = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(detail.AsSpan()));
                ref float h = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(low.AsSpan()));
                ref float g = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(high.AsSpan()));
                ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                for (int m = 0; m < outputLength; m++)
                {
                    int parity = m & 1;
                    int startHalf = m >> 1;
                    float acc = 0.0f;
                    int aIdx = startHalf;
                    for (int j = parity; j < lowLen; j += 2)
                    {
                        acc += Unsafe.Add(ref h, j) * Unsafe.Add(ref a, aIdx);
                        if (--aIdx < 0) aIdx = halfLen - 1;
                    }

                    int dIdx = startHalf;
                    for (int j = parity; j < highLen; j += 2)
                    {
                        acc += Unsafe.Add(ref g, j) * Unsafe.Add(ref d, dIdx);
                        if (--dIdx < 0) dIdx = halfLen - 1;
                    }

                    Unsafe.Add(ref dst, m) = acc;
                }
            }

            return result;
        }

        // sum_j f[j] u[(m - j) mod n] is a periodic correlation with the reversed filter whose window starts
        // L - 1 samples before m.
        var lowBranch = PeriodicCorrelate(Upsample(approximation, 2), Reverse(low), 1, outputLength, -(low.Length - 1));
        var highBranch = PeriodicCorrelate(Upsample(detail, 2), Reverse(high), 1, outputLength, -(high.Length - 1));
        return Engine.Add(lowBranch, highBranch);
    }

    /// <summary>
    /// The sign pattern <c>(-1)^i</c> for <c>i = 0 .. length - 1</c> (starting with +1).
    /// </summary>
    internal static Vector<T> AlternatingSigns(int length)
    {
        if (length <= 0)
        {
            return new Vector<T>(0);
        }

        if (IsDirectCpu() && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            var result = new Vector<T>(length);
            if (typeof(T) == typeof(double))
            {
                ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                for (int i = 0; i < length; i++)
                {
                    Unsafe.Add(ref dst, i) = (i & 1) == 0 ? 1.0 : -1.0;
                }
            }
            else
            {
                ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                for (int i = 0; i < length; i++)
                {
                    Unsafe.Add(ref dst, i) = (i & 1) == 0 ? 1.0f : -1.0f;
                }
            }

            return result;
        }

        // (-1)^i = 1 - 2 * (i mod 2)
        var index = Engine.TensorArange<T>(0, length, 1);
        var parity = Engine.TensorRemainder(index, Engine.TensorFullLike(index, NumOps.FromDouble(2)));
        return Engine.ScalarMinusTensor(NumOps.One, Engine.TensorMultiplyScalar(parity, NumOps.FromDouble(2))).ToVector();
    }

    /// <summary>
    /// Quadrature-mirror filter of <paramref name="filter"/>: <c>result[i] = (-1)^i * filter[L - 1 - i]</c>.
    /// </summary>
    internal static Vector<T> QuadratureMirror(Vector<T> filter)
    {
        if (filter.Length == 0)
        {
            return new Vector<T>(0);
        }

        if (IsDirectCpu() && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            int n = filter.Length;
            var result = new Vector<T>(n);
            if (typeof(T) == typeof(double))
            {
                ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(filter.AsSpan()));
                ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                for (int i = 0; i < n; i++)
                {
                    double v = Unsafe.Add(ref src, n - 1 - i);
                    Unsafe.Add(ref dst, i) = (i & 1) == 0 ? v : -v;
                }
            }
            else
            {
                ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(filter.AsSpan()));
                ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                for (int i = 0; i < n; i++)
                {
                    float v = Unsafe.Add(ref src, n - 1 - i);
                    Unsafe.Add(ref dst, i) = (i & 1) == 0 ? v : -v;
                }
            }

            return result;
        }

        return Engine.Multiply(AlternatingSigns(filter.Length), Reverse(filter));
    }

    /// <summary>
    /// The sample positions <c>i - size / 2</c> (integer division) for <c>i = 0 .. size - 1</c>.
    /// </summary>
    internal static Tensor<T> CenteredGrid(int size)
    {
        if (size <= 0)
        {
            return new Tensor<T>(new[] { 0 });
        }

        int half = size / 2;
        if (IsDirectCpu() && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            var result = new Tensor<T>(new[] { size });
            if (typeof(T) == typeof(double))
            {
                ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                for (int i = 0; i < size; i++)
                {
                    Unsafe.Add(ref dst, i) = i - half;
                }
            }
            else
            {
                ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                for (int i = 0; i < size; i++)
                {
                    Unsafe.Add(ref dst, i) = i - half;
                }
            }

            return result;
        }

        return Engine.TensorArange<T>(-half, size - half, 1);
    }

    /// <summary>
    /// The first <paramref name="length"/> entries of <paramref name="input"/> as a tensor (the whole vector when
    /// it already has that length).
    /// </summary>
    internal static Tensor<T> Prefix(Vector<T> input, int length)
    {
        return Tensor<T>.FromVector(input.Length == length ? input : input.GetSubVector(0, length));
    }

    /// <summary>
    /// Pointwise analysis used by the sampled continuous wavelets: <c>a[i] = w[i] * x[i]</c> and
    /// <c>d[i] = w'[i] * x[i]</c>.
    /// </summary>
    internal static (Vector<T> approximation, Vector<T> detail) PointwiseDecompose(
        Vector<T> input, Tensor<T> waveletValue, Tensor<T> derivativeValue)
    {
        int n = input.Length;
        if (IsDirectCpu() && IsDirectTensor(waveletValue) && IsDirectTensor(derivativeValue)
            && waveletValue.Length == n && derivativeValue.Length == n
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            var approx = new Vector<T>(n);
            var det = new Vector<T>(n);
            if (n > 0)
            {
                if (typeof(T) == typeof(double))
                {
                    ref double x = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(input.AsSpan()));
                    ref double w = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(waveletValue.AsSpan()));
                    ref double dw = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(derivativeValue.AsSpan()));
                    ref double da = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(approx.AsWritableSpan()));
                    ref double dd = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(det.AsWritableSpan()));
                    for (int i = 0; i < n; i++)
                    {
                        double xi = Unsafe.Add(ref x, i);
                        Unsafe.Add(ref da, i) = Unsafe.Add(ref w, i) * xi;
                        Unsafe.Add(ref dd, i) = Unsafe.Add(ref dw, i) * xi;
                    }
                }
                else
                {
                    ref float x = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(input.AsSpan()));
                    ref float w = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(waveletValue.AsSpan()));
                    ref float dw = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(derivativeValue.AsSpan()));
                    ref float da = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(approx.AsWritableSpan()));
                    ref float dd = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(det.AsWritableSpan()));
                    for (int i = 0; i < n; i++)
                    {
                        float xi = Unsafe.Add(ref x, i);
                        Unsafe.Add(ref da, i) = Unsafe.Add(ref w, i) * xi;
                        Unsafe.Add(ref dd, i) = Unsafe.Add(ref dw, i) * xi;
                    }
                }
            }

            return (approx, det);
        }

        var signal = Tensor<T>.FromVector(input);
        var approximation = Engine.TensorMultiply(waveletValue, signal).ToVector();
        var detail = Engine.TensorMultiply(derivativeValue, signal).ToVector();
        return (approximation, detail);
    }

    /// <summary>
    /// Least-squares inverse of <see cref="PointwiseDecompose"/>: <c>(a * w + d * w') / (w^2 + w'^2)</c>, or
    /// <c>a + d</c> where <c>|w^2 + w'^2| &lt;= 1e-10</c>.
    /// </summary>
    internal static Vector<T> PointwiseReconstruct(
        Vector<T> approximation, Vector<T> detail, Tensor<T> waveletValue, Tensor<T> derivativeValue)
    {
        int size = approximation.Length;
        if (IsDirectCpu() && IsDirectTensor(waveletValue) && IsDirectTensor(derivativeValue)
            && detail.Length >= size && waveletValue.Length == size && derivativeValue.Length == size
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            var result = new Vector<T>(size);
            if (size > 0)
            {
                if (typeof(T) == typeof(double))
                {
                    ref double a = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(approximation.AsSpan()));
                    ref double detRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(detail.AsSpan()));
                    ref double w = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(waveletValue.AsSpan()));
                    ref double dw = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(derivativeValue.AsSpan()));
                    ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                    for (int i = 0; i < size; i++)
                    {
                        double ai = Unsafe.Add(ref a, i);
                        double di = Unsafe.Add(ref detRef, i);
                        double wi = Unsafe.Add(ref w, i);
                        double dwi = Unsafe.Add(ref dw, i);
                        double denom = wi * wi + dwi * dwi;
                        Unsafe.Add(ref dst, i) = Math.Abs(denom) > 1e-10 ? (ai * wi + di * dwi) / denom : ai + di;
                    }
                }
                else
                {
                    const float eps = 1e-10f;
                    ref float a = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(approximation.AsSpan()));
                    ref float detRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(detail.AsSpan()));
                    ref float w = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(waveletValue.AsSpan()));
                    ref float dw = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(derivativeValue.AsSpan()));
                    ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                    for (int i = 0; i < size; i++)
                    {
                        float ai = Unsafe.Add(ref a, i);
                        float di = Unsafe.Add(ref detRef, i);
                        float wi = Unsafe.Add(ref w, i);
                        float dwi = Unsafe.Add(ref dw, i);
                        float denom = wi * wi + dwi * dwi;
                        Unsafe.Add(ref dst, i) = Math.Abs(denom) > eps ? (ai * wi + di * dwi) / denom : ai + di;
                    }
                }
            }

            return result;
        }

        var aTensor = Tensor<T>.FromVector(approximation);
        var d = Prefix(detail, size);
        var denominator = Engine.TensorAdd(Engine.TensorSquare(waveletValue), Engine.TensorSquare(derivativeValue));
        var numerator = Engine.TensorAdd(Engine.TensorMultiply(aTensor, waveletValue), Engine.TensorMultiply(d, derivativeValue));
        var usable = Engine.TensorGreaterThan(Engine.TensorAbs(denominator), NumOps.FromDouble(1e-10));

        // Unusable denominators divide by one instead: decimal throws on 0 / 0 before the fallback is selected.
        var safeDenominator = Engine.TensorWhere(usable, denominator, Engine.TensorOnesLike(denominator));
        return Engine.TensorWhere(usable, Engine.TensorDivide(numerator, safeDenominator), Engine.TensorAdd(aTensor, d)).ToVector();
    }

    /// <summary>
    /// Element-wise sum of the first <c>min(a.Length, b.Length)</c> entries of two vectors.
    /// </summary>
    internal static Vector<T> AddTruncated(Vector<T> a, Vector<T> b)
    {
        int length = Math.Min(a.Length, b.Length);
        if (length == 0)
        {
            return new Vector<T>(0);
        }

        if (IsDirectCpu() && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            var result = new Vector<T>(length);
            if (typeof(T) == typeof(double))
            {
                ref double ra = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(a.AsSpan()));
                ref double rb = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(b.AsSpan()));
                ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                for (int i = 0; i < length; i++)
                {
                    Unsafe.Add(ref dst, i) = Unsafe.Add(ref ra, i) + Unsafe.Add(ref rb, i);
                }
            }
            else
            {
                ref float ra = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(a.AsSpan()));
                ref float rb = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(b.AsSpan()));
                ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                for (int i = 0; i < length; i++)
                {
                    Unsafe.Add(ref dst, i) = Unsafe.Add(ref ra, i) + Unsafe.Add(ref rb, i);
                }
            }

            return result;
        }

        var left = a.Length == length ? a : a.GetSubVector(0, length);
        var right = b.Length == length ? b : b.GetSubVector(0, length);
        return Engine.Add(left, right);
    }

    private static void ConvolveDirect(ReadOnlySpan<T> input, ReadOnlySpan<T> kernel, Span<T> output, int offset)
    {
        int n = input.Length;
        int k = kernel.Length;
        int outLen = output.Length;
        if (typeof(T) == typeof(double))
        {
            ref double x = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(input));
            ref double h = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(kernel));
            ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(output));
            for (int i = 0; i < outLen; i++)
            {
                int center = i + offset;
                int jMin = center - n + 1;
                if (jMin < 0) jMin = 0;
                int jMax = center;
                if (jMax >= k) jMax = k - 1;
                double acc = 0.0;
                for (int j = jMin; j <= jMax; j++)
                {
                    acc += Unsafe.Add(ref x, center - j) * Unsafe.Add(ref h, j);
                }

                Unsafe.Add(ref dst, i) = acc;
            }
        }
        else
        {
            ref float x = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(input));
            ref float h = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(kernel));
            ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(output));
            for (int i = 0; i < outLen; i++)
            {
                int center = i + offset;
                int jMin = center - n + 1;
                if (jMin < 0) jMin = 0;
                int jMax = center;
                if (jMax >= k) jMax = k - 1;
                float acc = 0.0f;
                for (int j = jMin; j <= jMax; j++)
                {
                    acc += Unsafe.Add(ref x, center - j) * Unsafe.Add(ref h, j);
                }

                Unsafe.Add(ref dst, i) = acc;
            }
        }
    }
}

/// <summary>
/// Complex-valued counterparts of <see cref="WaveletEngineOps{T}"/>, computed on the real and imaginary planes.
/// </summary>
/// <typeparam name="T">The numeric type of the real and imaginary parts.</typeparam>
internal static class ComplexWaveletEngineOps<T>
{
    private static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();

    private static IEngine Engine => AiDotNetEngine.Current;

    private static bool IsDirectCpu()
        => AiDotNetEngine.Current.GetType() == typeof(CpuEngine)
            && !GraphMode.IsActive
            && GradientTape<Complex<T>>.Current is null
            && GradientTape<T>.Current is null;

    /// <summary>
    /// Full linear convolution of complex vectors: <c>result[i] = sum_j input[i - j] * kernel[j]</c>.
    /// </summary>
    internal static Vector<Complex<T>> FullConvolve(Vector<Complex<T>> input, Vector<Complex<T>> kernel)
    {
        int n = input.Length;
        int k = kernel.Length;
        int resultLength = n + k - 1;
        if (n == 0 || k == 0)
        {
            return Zeros(Math.Max(resultLength, 0));
        }

        if (IsDirectCpu() && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            var result = new Vector<Complex<T>>(resultLength);
            ConvolveComplexDirect(input.AsSpan(), kernel.AsSpan(), result.AsWritableSpan(), 0);
            return result;
        }

        var x = Tensor<Complex<T>>.FromVector(input);
        var h = Engine.TensorFlip(Tensor<Complex<T>>.FromVector(kernel), new[] { 0 });
        var xr = Engine.TensorReal(x);
        var xi = Engine.TensorImag(x);
        var hr = Engine.TensorReal(h);
        var hi = Engine.TensorImag(h);

        // (xr + i xi) * (hr + i hi) = (xr hr - xi hi) + i (xr hi + xi hr): one two-channel convolution whose
        // output channel 0 is the real plane and channel 1 the imaginary plane.
        var signal = Engine.TensorStack(new[] { xr, xi }, 0).Reshape(1, 2, n);
        var realKernel = Engine.TensorStack(new[] { hr, Engine.TensorNegate(hi) }, 0);
        var imagKernel = Engine.TensorStack(new[] { hi, hr }, 0);
        var kernels = Engine.TensorStack(new[] { realKernel, imagKernel }, 0);
        var output = Engine.Conv1D(signal, kernels, 1, k - 1, 1).Reshape(2, resultLength);

        var real = Engine.TensorSlice(output, new[] { 0, 0 }, new[] { 1, resultLength }).Reshape(resultLength);
        var imag = Engine.TensorSlice(output, new[] { 1, 0 }, new[] { 1, resultLength }).Reshape(resultLength);
        return Engine.TensorComplex(real, imag).ToVector();
    }

    /// <summary>
    /// Centred "same"-length complex convolution with zero padding:
    /// <c>result[i] = sum_j input[i - j + kernel.Length / 2] * kernel[j]</c>, length <c>input.Length</c>.
    /// </summary>
    internal static Vector<Complex<T>> CenteredConvolve(Vector<Complex<T>> input, Vector<Complex<T>> kernel)
    {
        if (input.Length == 0)
        {
            return new Vector<Complex<T>>(0);
        }

        if (kernel.Length == 0)
        {
            return Zeros(input.Length);
        }

        if (IsDirectCpu() && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            var result = new Vector<Complex<T>>(input.Length);
            ConvolveComplexDirect(input.AsSpan(), kernel.AsSpan(), result.AsWritableSpan(), kernel.Length / 2);
            return result;
        }

        return FullConvolve(input, kernel).GetSubVector(kernel.Length / 2, input.Length);
    }

    /// <summary>
    /// Reverses a complex vector.
    /// </summary>
    internal static Vector<Complex<T>> Reverse(Vector<Complex<T>> input)
    {
        if (input.Length == 0)
        {
            return new Vector<Complex<T>>(0);
        }

        if (IsDirectCpu())
        {
            int n = input.Length;
            var result = new Vector<Complex<T>>(n);
            var src = input.AsSpan();
            var dst = result.AsWritableSpan();
            for (int i = 0; i < n; i++)
            {
                dst[i] = src[n - 1 - i];
            }

            return result;
        }

        return Engine.TensorFlip(Tensor<Complex<T>>.FromVector(input), new[] { 0 }).ToVector();
    }

    /// <summary>
    /// Keeps every <paramref name="factor"/>-th sample starting at 0, <paramref name="count"/> samples in total.
    /// </summary>
    internal static Vector<Complex<T>> Decimate(Vector<Complex<T>> input, int factor, int count)
    {
        if (count <= 0)
        {
            return new Vector<Complex<T>>(0);
        }

        if (IsDirectCpu() && factor >= 0 && (count - 1) * (long)factor < input.Length)
        {
            var result = new Vector<Complex<T>>(count);
            var src = input.AsSpan();
            var dst = result.AsWritableSpan();
            for (int i = 0; i < count; i++)
            {
                dst[i] = src[i * factor];
            }

            return result;
        }

        return Engine.StridedGather(input, 0, factor, count);
    }

    /// <summary>
    /// Inserts <c>factor - 1</c> zeros after every sample.
    /// </summary>
    internal static Vector<Complex<T>> Upsample(Vector<Complex<T>> input, int factor)
    {
        var result = Zeros(input.Length * factor);
        if (input.Length > 0)
        {
            if (IsDirectCpu() && factor > 0)
            {
                var src = input.AsSpan();
                var dst = result.AsWritableSpan();
                for (int i = 0; i < src.Length; i++)
                {
                    dst[i * factor] = src[i];
                }

                return result;
            }

            Engine.StridedScatter(result, input, 0, factor);
        }

        return result;
    }

    /// <summary>
    /// Element-wise sum of the first <c>min(a.Length, b.Length)</c> entries of two complex vectors.
    /// </summary>
    internal static Vector<Complex<T>> AddTruncated(Vector<Complex<T>> a, Vector<Complex<T>> b)
    {
        int length = Math.Min(a.Length, b.Length);
        if (length == 0)
        {
            return new Vector<Complex<T>>(0);
        }

        if (IsDirectCpu() && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            var result = new Vector<Complex<T>>(length);
            if (typeof(T) == typeof(double))
            {
                ref Complex<double> ra = ref Unsafe.As<Complex<T>, Complex<double>>(ref MemoryMarshal.GetReference(a.AsSpan()));
                ref Complex<double> rb = ref Unsafe.As<Complex<T>, Complex<double>>(ref MemoryMarshal.GetReference(b.AsSpan()));
                ref Complex<double> dst = ref Unsafe.As<Complex<T>, Complex<double>>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                for (int i = 0; i < length; i++)
                {
                    Complex<double> ca = Unsafe.Add(ref ra, i);
                    Complex<double> cb = Unsafe.Add(ref rb, i);
                    Unsafe.Add(ref dst, i) = new Complex<double>(ca.Real + cb.Real, ca.Imaginary + cb.Imaginary);
                }
            }
            else
            {
                ref Complex<float> ra = ref Unsafe.As<Complex<T>, Complex<float>>(ref MemoryMarshal.GetReference(a.AsSpan()));
                ref Complex<float> rb = ref Unsafe.As<Complex<T>, Complex<float>>(ref MemoryMarshal.GetReference(b.AsSpan()));
                ref Complex<float> dst = ref Unsafe.As<Complex<T>, Complex<float>>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                for (int i = 0; i < length; i++)
                {
                    Complex<float> ca = Unsafe.Add(ref ra, i);
                    Complex<float> cb = Unsafe.Add(ref rb, i);
                    Unsafe.Add(ref dst, i) = new Complex<float>(ca.Real + cb.Real, ca.Imaginary + cb.Imaginary);
                }
            }

            return result;
        }

        var left = Tensor<Complex<T>>.FromVector(a.Length == length ? a : a.GetSubVector(0, length));
        var right = Tensor<Complex<T>>.FromVector(b.Length == length ? b : b.GetSubVector(0, length));
        var real = Engine.TensorAdd(Engine.TensorReal(left), Engine.TensorReal(right));
        var imag = Engine.TensorAdd(Engine.TensorImag(left), Engine.TensorImag(right));
        return Engine.TensorComplex(real, imag).ToVector();
    }

    /// <summary>
    /// Concatenates the non-empty parts into one vector (pure data movement).
    /// </summary>
    internal static Vector<Complex<T>> Concat(params Vector<Complex<T>>[] parts)
    {
        var nonEmpty = new List<Vector<Complex<T>>>();
        foreach (var part in parts)
        {
            if (part.Length > 0)
            {
                nonEmpty.Add(part);
            }
        }

        return nonEmpty.Count == 0 ? new Vector<Complex<T>>(0) : Vector<Complex<T>>.Concatenate(nonEmpty);
    }

    /// <summary>
    /// The first <paramref name="count"/> entries of <paramref name="input"/> (empty when <paramref name="count"/>
    /// is not positive).
    /// </summary>
    internal static Vector<Complex<T>> Head(Vector<Complex<T>> input, int count)
    {
        return Slice(input, 0, count);
    }

    /// <summary>
    /// <paramref name="count"/> entries of <paramref name="input"/> starting at <paramref name="start"/> (empty
    /// when <paramref name="count"/> is not positive).
    /// </summary>
    internal static Vector<Complex<T>> Slice(Vector<Complex<T>> input, int start, int count)
    {
        if (count <= 0)
        {
            return new Vector<Complex<T>>(0);
        }

        return start == 0 && count == input.Length ? input : input.GetSubVector(start, count);
    }

    /// <summary>
    /// A complex vector of zeros.
    /// </summary>
    internal static Vector<Complex<T>> Zeros(int length)
    {
        var zeros = new Vector<Complex<T>>(length);
        zeros.Fill(new Complex<T>(NumOps.Zero, NumOps.Zero));
        return zeros;
    }

    private static void ConvolveComplexDirect(
        ReadOnlySpan<Complex<T>> input, ReadOnlySpan<Complex<T>> kernel, Span<Complex<T>> output, int offset)
    {
        int n = input.Length;
        int k = kernel.Length;
        int outLen = output.Length;
        if (typeof(T) == typeof(double))
        {
            ref Complex<double> x = ref Unsafe.As<Complex<T>, Complex<double>>(ref MemoryMarshal.GetReference(input));
            ref Complex<double> h = ref Unsafe.As<Complex<T>, Complex<double>>(ref MemoryMarshal.GetReference(kernel));
            ref Complex<double> dst = ref Unsafe.As<Complex<T>, Complex<double>>(ref MemoryMarshal.GetReference(output));
            for (int i = 0; i < outLen; i++)
            {
                int center = i + offset;
                int jMin = center - n + 1;
                if (jMin < 0) jMin = 0;
                int jMax = center;
                if (jMax >= k) jMax = k - 1;
                double accR = 0.0;
                double accI = 0.0;
                for (int j = jMin; j <= jMax; j++)
                {
                    Complex<double> xv = Unsafe.Add(ref x, center - j);
                    Complex<double> hv = Unsafe.Add(ref h, j);
                    accR += xv.Real * hv.Real - xv.Imaginary * hv.Imaginary;
                    accI += xv.Real * hv.Imaginary + xv.Imaginary * hv.Real;
                }

                Unsafe.Add(ref dst, i) = new Complex<double>(accR, accI);
            }
        }
        else
        {
            ref Complex<float> x = ref Unsafe.As<Complex<T>, Complex<float>>(ref MemoryMarshal.GetReference(input));
            ref Complex<float> h = ref Unsafe.As<Complex<T>, Complex<float>>(ref MemoryMarshal.GetReference(kernel));
            ref Complex<float> dst = ref Unsafe.As<Complex<T>, Complex<float>>(ref MemoryMarshal.GetReference(output));
            for (int i = 0; i < outLen; i++)
            {
                int center = i + offset;
                int jMin = center - n + 1;
                if (jMin < 0) jMin = 0;
                int jMax = center;
                if (jMax >= k) jMax = k - 1;
                float accR = 0.0f;
                float accI = 0.0f;
                for (int j = jMin; j <= jMax; j++)
                {
                    Complex<float> xv = Unsafe.Add(ref x, center - j);
                    Complex<float> hv = Unsafe.Add(ref h, j);
                    accR += xv.Real * hv.Real - xv.Imaginary * hv.Imaginary;
                    accI += xv.Real * hv.Imaginary + xv.Imaginary * hv.Real;
                }

                Unsafe.Add(ref dst, i) = new Complex<float>(accR, accI);
            }
        }
    }
}
