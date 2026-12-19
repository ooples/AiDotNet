using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Helpers;

/// <summary>
/// Whole-tensor reductions whose intermediate sums stay finite in narrow numeric types such as Half.
/// </summary>
/// <remarks>
/// In Half every value above 65504 is infinite, so a plain sum overflows long before the mean it feeds does:
/// 400 pixels of value 200, or 131072 values of 0.5, already sum past the limit. These reductions accumulate
/// in double and convert only the final result to T.
/// </remarks>
internal static class OverflowSafeReductions
{
    /// <summary>
    /// The mean of all entries of <paramref name="values"/>, computed so the intermediate sum cannot overflow T.
    /// </summary>
    /// <typeparam name="T">The numeric type.</typeparam>
    /// <param name="values">A non-empty tensor.</param>
    /// <returns>The mean in T; zero when every entry is zero.</returns>
    public static T Mean<T>(Tensor<T> values)
    {
        if (values is null)
        {
            throw new ArgumentNullException(nameof(values));
        }

        if (values.Length == 0)
        {
            throw new ArgumentException("Cannot compute the mean of an empty tensor.", nameof(values));
        }

        // The mean is accumulated and divided in double. Scaling by the largest magnitude and
        // dividing across blocks in T kept the sum finite, but the normalized entries and their mean were held
        // in T: in Half an entry below 2^-25 of the largest magnitude (and a mean below 2^-24) rounds to zero,
        // so many small entries next to one large one were lost from the mean.
        var engine = AiDotNetEngine.Current;
        var ops = MathHelper.GetNumericOperations<T>();
        if (engine.GetType() == typeof(CpuEngine)
            && !GraphMode.IsActive
            && GradientTape<T>.Current is null
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)
#if NET5_0_OR_GREATER
                || typeof(T) == typeof(Half)
#endif
                )
            && values is not SparseTensor<T>
            && values.IsContiguous
            && !values.HasPendingGpuData)
        {
            return MeanDirectCpu(values);
        }

        return ops.FromDouble(engine.TensorMean(values.Contiguous().Cast<double>()));
    }

    // A double sum of finite entries can still overflow (two entries of double.MaxValue) even though the mean
    // is representable. Recompute with every entry divided by the largest magnitude so the partial sums stay
    // bounded by the entry count. A nonfinite entry means the plain result is already the right answer.
    private static double ScaledMeanDouble(ref double src, int length, double plainMean)
    {
        double maxAbs = 0.0;
        for (int i = 0; i < length; i++)
        {
            double v = Unsafe.Add(ref src, i);
            if (double.IsNaN(v) || double.IsInfinity(v))
            {
                return plainMean;
            }

            double a = Math.Abs(v);
            if (a > maxAbs) maxAbs = a;
        }

        if (maxAbs == 0.0)
        {
            return plainMean;
        }

        double scaledSum = 0.0;
        for (int i = 0; i < length; i++)
        {
            scaledSum += Unsafe.Add(ref src, i) / maxAbs;
        }

        return scaledSum / length * maxAbs;
    }

    private static T MeanDirectCpu<T>(Tensor<T> values)
    {
        var span = values.AsSpan();
        int length = span.Length;
        double sum = 0.0;

        if (typeof(T) == typeof(double))
        {
            ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(span));
            double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
            int i = 0;
            int limit = length - 3;
            for (; i < limit; i += 4)
            {
                s0 += Unsafe.Add(ref src, i);
                s1 += Unsafe.Add(ref src, i + 1);
                s2 += Unsafe.Add(ref src, i + 2);
                s3 += Unsafe.Add(ref src, i + 3);
            }

            sum = (s0 + s1) + (s2 + s3);
            for (; i < length; i++)
            {
                sum += Unsafe.Add(ref src, i);
            }

            double mean = sum / length;
            if (double.IsInfinity(sum) || double.IsNaN(sum))
            {
                mean = ScaledMeanDouble(ref src, length, mean);
            }

            return Unsafe.As<double, T>(ref mean);
        }

        if (typeof(T) == typeof(float))
        {
            ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(span));
            double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
            int i = 0;
            int limit = length - 3;
            for (; i < limit; i += 4)
            {
                s0 += Unsafe.Add(ref src, i);
                s1 += Unsafe.Add(ref src, i + 1);
                s2 += Unsafe.Add(ref src, i + 2);
                s3 += Unsafe.Add(ref src, i + 3);
            }

            sum = (s0 + s1) + (s2 + s3);
            for (; i < length; i++)
            {
                sum += Unsafe.Add(ref src, i);
            }

            float mean = (float)(sum / length);
            return Unsafe.As<float, T>(ref mean);
        }

#if NET5_0_OR_GREATER
        ref Half halfSrc = ref Unsafe.As<T, Half>(ref MemoryMarshal.GetReference(span));
        for (int i = 0; i < length; i++)
        {
            sum += (double)Unsafe.Add(ref halfSrc, i);
        }

        Half halfMean = (Half)(sum / length);
        return Unsafe.As<Half, T>(ref halfMean);
#else
        throw new NotSupportedException($"Unsupported direct CPU type {typeof(T).Name}.");
#endif
    }
}
