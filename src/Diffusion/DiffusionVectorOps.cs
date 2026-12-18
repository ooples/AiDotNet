using System.Buffers;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Diffusion;

/// <summary>
/// Whole-vector helpers shared by the diffusion alignment, guidance and distillation components.
/// </summary>
internal static class DiffusionVectorOps
{
    private const double NegLog10000 = -9.2103403719761827;

    private static bool IsDirectCpu<T>()
        => AiDotNetEngine.Current.GetType() == typeof(CpuEngine)
            && !GraphMode.IsActive
            && GradientTape<T>.Current is null;

    private static bool IsDirectTensor<T>(Tensor<T> tensor)
        => tensor is not SparseTensor<T> && tensor.IsContiguous && !tensor.HasPendingGpuData;

    /// <summary>
    /// Returns the first <paramref name="length"/> elements of <paramref name="values"/>, padded with zeros when the
    /// vector is shorter.
    /// </summary>
    internal static Vector<T> Fit<T>(Vector<T> values, int length)
    {
        if (values.Length == length)
            return values;
        var result = new Vector<T>(length);
        int copy = Math.Min(values.Length, length);
        if (copy > 0)
            values.AsSpan().Slice(0, copy).CopyTo(result.AsWritableSpan().Slice(0, copy));
        return result;
    }

    /// <summary>
    /// Vector of <paramref name="length"/> elements all equal to <paramref name="value"/>.
    /// </summary>
    internal static Vector<T> Full<T>(int length, T value)
    {
        var result = new Vector<T>(length);
        result.Fill(value);
        return result;
    }

    /// <summary>
    /// Vector of <paramref name="length"/> ones.
    /// </summary>
    internal static Vector<T> Ones<T>(int length) => Full(length, MathHelper.GetNumericOperations<T>().One);

    /// <summary>
    /// The per-sample reduction axes of a batched tensor: every axis but the first (all axes for a rank-1 tensor).
    /// </summary>
    internal static int[] SampleAxes(int rank)
    {
        if (rank <= 1)
            return new[] { 0 };
        var axes = new int[rank - 1];
        for (int a = 1; a < rank; a++)
            axes[a - 1] = a;
        return axes;
    }

    /// <summary>
    /// Population standard deviation over <paramref name="axes"/> (kept as size-1 dimensions).
    /// </summary>
    internal static Tensor<T> Std<T>(Tensor<T> values, int[] axes)
    {
        if (IsDirectCpu<T>() && IsDirectTensor(values) && axes.Length > 0
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            int rank = values.Rank;
            int firstAxis = rank - axes.Length;
            bool isTrailing = firstAxis >= 0;
            for (int i = 0; i < axes.Length && isTrailing; i++)
            {
                if (axes[i] != firstAxis + i)
                    isTrailing = false;
            }

            if (isTrailing)
            {
                var outShape = new int[rank];
                int outer = 1;
                int inner = 1;
                for (int d = 0; d < rank; d++)
                {
                    if (d < firstAxis)
                    {
                        outShape[d] = values.Shape[d];
                        outer *= values.Shape[d];
                    }
                    else
                    {
                        outShape[d] = 1;
                        inner *= values.Shape[d];
                    }
                }

                if (inner > 0)
                {
                    var result = new Tensor<T>(outShape);
                    if (outer == 0)
                        return result;

                    if (typeof(T) == typeof(double))
                    {
                        ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(values.AsSpan()));
                        ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                        double inv = 1.0 / inner;
                        for (int o = 0; o < outer; o++)
                        {
                            int off = o * inner;
                            double sum = 0.0;
                            for (int i = 0; i < inner; i++)
                                sum += Unsafe.Add(ref src, off + i);
                            double mean = sum * inv;
                            double varSum = 0.0;
                            for (int i = 0; i < inner; i++)
                            {
                                double d = Unsafe.Add(ref src, off + i) - mean;
                                varSum += d * d;
                            }

                            Unsafe.Add(ref dst, o) = Math.Sqrt(varSum * inv);
                        }

                        return result;
                    }
                    else
                    {
                        ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(values.AsSpan()));
                        ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                        float inv = 1.0f / inner;
                        for (int o = 0; o < outer; o++)
                        {
                            int off = o * inner;
                            float sum = 0.0f;
                            for (int i = 0; i < inner; i++)
                                sum += Unsafe.Add(ref src, off + i);
                            float mean = sum * inv;
                            float varSum = 0.0f;
                            for (int i = 0; i < inner; i++)
                            {
                                float d = Unsafe.Add(ref src, off + i) - mean;
                                varSum += d * d;
                            }

                            Unsafe.Add(ref dst, o) = (float)Math.Sqrt(varSum * inv);
                        }

                        return result;
                    }
                }
            }
        }

        var engine = AiDotNetEngine.Current;
        var meanT = engine.ReduceMean(values, axes, true);
        var centered = engine.TensorSubtract(values, engine.TensorBroadcastTo(meanT, values._shape));
        return engine.TensorSqrt(engine.ReduceMean(engine.TensorSquare(centered), axes, true));
    }

    /// <summary>
    /// weight * (a - b) over the first <paramref name="length"/> elements, each operand zero-padded or truncated.
    /// </summary>
    internal static Vector<T> ScaledDifference<T>(Vector<T> a, Vector<T> b, int length, T weight)
    {
        if (IsDirectCpu<T>() && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            var result = new Vector<T>(length);
            if (length == 0)
                return result;
            int na = Math.Min(a.Length, length);
            int nb = Math.Min(b.Length, length);
            int both = Math.Min(na, nb);
            if (typeof(T) == typeof(double))
            {
                double w = Unsafe.As<T, double>(ref weight);
                ref double ra = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(a.AsSpan()));
                ref double rb = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(b.AsSpan()));
                ref double rd = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                for (int i = 0; i < both; i++)
                    Unsafe.Add(ref rd, i) = (Unsafe.Add(ref ra, i) - Unsafe.Add(ref rb, i)) * w;
                for (int i = both; i < na; i++)
                    Unsafe.Add(ref rd, i) = Unsafe.Add(ref ra, i) * w;
                for (int i = both; i < nb; i++)
                    Unsafe.Add(ref rd, i) = -Unsafe.Add(ref rb, i) * w;
                return result;
            }
            else
            {
                float w = Unsafe.As<T, float>(ref weight);
                ref float ra = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(a.AsSpan()));
                ref float rb = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(b.AsSpan()));
                ref float rd = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                for (int i = 0; i < both; i++)
                    Unsafe.Add(ref rd, i) = (Unsafe.Add(ref ra, i) - Unsafe.Add(ref rb, i)) * w;
                for (int i = both; i < na; i++)
                    Unsafe.Add(ref rd, i) = Unsafe.Add(ref ra, i) * w;
                for (int i = both; i < nb; i++)
                    Unsafe.Add(ref rd, i) = -Unsafe.Add(ref rb, i) * w;
                return result;
            }
        }

        var engine = AiDotNetEngine.Current;
        return engine.Multiply(engine.Subtract(Fit(a, length), Fit(b, length)), weight);
    }

    /// <summary>
    /// Sum of the pseudo-Huber terms sqrt((a - b)^2 + c^2) - c over the common prefix of the two vectors.
    /// </summary>
    internal static T PseudoHuberSum<T>(Vector<T> a, Vector<T> b, T c)
    {
        if (IsDirectCpu<T>() && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            int len = Math.Min(a.Length, b.Length);
            if (typeof(T) == typeof(double))
            {
                double cv = Unsafe.As<T, double>(ref c);
                double c2 = cv * cv;
                double sum = 0.0;
                if (len > 0)
                {
                    ref double ra = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(a.AsSpan()));
                    ref double rb = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(b.AsSpan()));
                    for (int i = 0; i < len; i++)
                    {
                        double d = Unsafe.Add(ref ra, i) - Unsafe.Add(ref rb, i);
                        sum += Math.Sqrt(d * d + c2);
                    }
                }

                double res = sum - cv * len;
                return Unsafe.As<double, T>(ref res);
            }
            else
            {
                float cv = Unsafe.As<T, float>(ref c);
                float c2 = cv * cv;
                float sum = 0.0f;
                if (len > 0)
                {
                    ref float ra = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(a.AsSpan()));
                    ref float rb = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(b.AsSpan()));
                    for (int i = 0; i < len; i++)
                    {
                        float d = Unsafe.Add(ref ra, i) - Unsafe.Add(ref rb, i);
                        sum += (float)Math.Sqrt(d * d + c2);
                    }
                }

                float res = sum - cv * len;
                return Unsafe.As<float, T>(ref res);
            }
        }

        var engine = AiDotNetEngine.Current;
        var ops = MathHelper.GetNumericOperations<T>();
        int length = Math.Min(a.Length, b.Length);
        var diff = engine.Subtract(Fit(a, length), Fit(b, length));
        var root = engine.Sqrt(engine.Add(engine.Multiply(diff, diff), Full(length, ops.Multiply(c, c))));
        return ops.Subtract(engine.Sum(root), ops.Multiply(c, ops.FromDouble(length)));
    }

    /// <summary>
    /// Sum of squared differences over the common prefix of the two vectors.
    /// </summary>
    internal static T SquaredDistance<T>(Vector<T> a, Vector<T> b)
    {
        if (IsDirectCpu<T>() && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            int len = Math.Min(a.Length, b.Length);
            if (typeof(T) == typeof(double))
            {
                double sum = 0.0;
                if (len > 0)
                {
                    ref double ra = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(a.AsSpan()));
                    ref double rb = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(b.AsSpan()));
                    for (int i = 0; i < len; i++)
                    {
                        double d = Unsafe.Add(ref ra, i) - Unsafe.Add(ref rb, i);
                        sum += d * d;
                    }
                }

                return Unsafe.As<double, T>(ref sum);
            }
            else
            {
                float sum = 0.0f;
                if (len > 0)
                {
                    ref float ra = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(a.AsSpan()));
                    ref float rb = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(b.AsSpan()));
                    for (int i = 0; i < len; i++)
                    {
                        float d = Unsafe.Add(ref ra, i) - Unsafe.Add(ref rb, i);
                        sum += d * d;
                    }
                }

                return Unsafe.As<float, T>(ref sum);
            }
        }

        var engine = AiDotNetEngine.Current;
        int length = Math.Min(a.Length, b.Length);
        var diff = engine.Subtract(Fit(a, length), Fit(b, length));
        return engine.DotProduct(diff, diff);
    }

    /// <summary>
    /// Euclidean norm of <paramref name="values"/>.
    /// </summary>
    /// <remarks>
    /// Half squares overflow above 255 and the engine accumulates Half in Half, so Half is reduced in double (the
    /// wide accumulation the converted loops used) and returned as T.
    /// </remarks>
    internal static T Norm<T>(Vector<T> values)
    {
        var engine = AiDotNetEngine.Current;
#if NET5_0_OR_GREATER
        if (typeof(T) == typeof(Half))
            return MathHelper.GetNumericOperations<T>().FromDouble(engine.Norm(values.AsTensor().Cast<double>().ToVector()));
#endif
        return engine.Norm(values);
    }

    /// <summary>
    /// sum((reference - estimate)^2) / sum(reference^2) over two tensors of equal length, or 0 when the reference has
    /// no energy.
    /// </summary>
    /// <remarks>
    /// Half squares overflow above 255 (an ordinary STFT magnitude), so Half is reduced in double and returned as T.
    /// </remarks>
    /// <summary>
    /// The L2 norm of <paramref name="values"/> reduced and returned in double, for a caller whose norm or a
    /// quantity derived from it would overflow T (a Half norm above 65504).
    /// </summary>
    internal static double NormInDouble<T>(Vector<T> values)
    {
        if (IsDirectCpu<T>() && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            int n = values.Length;
            if (n == 0)
                return 0.0;
            double sum = 0.0;
            if (typeof(T) == typeof(double))
            {
                ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(values.AsSpan()));
                for (int i = 0; i < n; i++)
                {
                    double v = Unsafe.Add(ref src, i);
                    sum += v * v;
                }
            }
            else
            {
                ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(values.AsSpan()));
                for (int i = 0; i < n; i++)
                {
                    double v = Unsafe.Add(ref src, i);
                    sum += v * v;
                }
            }

            return Math.Sqrt(sum);
        }

        return AiDotNetEngine.Current.Norm(TensorCopyHelper.CastLogical<T, double>(values.AsTensor()).ToVector());
    }

    internal static T RelativeSquaredError<T>(Tensor<T> reference, Tensor<T> estimate)
    {
        if (IsDirectCpu<T>() && IsDirectTensor(reference) && IsDirectTensor(estimate)
            && reference.Length == estimate.Length
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            int n = reference.Length;
            if (typeof(T) == typeof(double))
            {
                double err = 0.0;
                double eng = 0.0;
                if (n > 0)
                {
                    ref double rr = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(reference.AsSpan()));
                    ref double re = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(estimate.AsSpan()));
                    for (int i = 0; i < n; i++)
                    {
                        double r = Unsafe.Add(ref rr, i);
                        double d = r - Unsafe.Add(ref re, i);
                        err += d * d;
                        eng += r * r;
                    }
                }

                double res = eng > 0.0 ? err / eng : 0.0;
                return Unsafe.As<double, T>(ref res);
            }
            else
            {
                float err = 0.0f;
                float eng = 0.0f;
                if (n > 0)
                {
                    ref float rr = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(reference.AsSpan()));
                    ref float re = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(estimate.AsSpan()));
                    for (int i = 0; i < n; i++)
                    {
                        float r = Unsafe.Add(ref rr, i);
                        float d = r - Unsafe.Add(ref re, i);
                        err += d * d;
                        eng += r * r;
                    }
                }

                float res = eng > 0.0f ? err / eng : 0.0f;
                return Unsafe.As<float, T>(ref res);
            }
        }

        var ops = MathHelper.GetNumericOperations<T>();
#if NET5_0_OR_GREATER
        if (typeof(T) == typeof(Half))
            return ops.FromDouble(RelativeSquaredError(reference.Cast<double>(), estimate.Cast<double>()));
#endif
        var engine = AiDotNetEngine.Current;
        T error = engine.TensorSum(engine.TensorSquare(engine.TensorSubtract(reference, estimate)));
        T energy = engine.TensorSum(engine.TensorSquare(reference));
        return ops.GreaterThan(energy, ops.Zero) ? ops.Divide(error, energy) : ops.Zero;
    }

    /// <summary>
    /// Sinusoidal timestep embedding (Vaswani 2017 / DDPM) of <paramref name="size"/> elements:
    /// [sin(t f_0), ..., sin(t f_(h-1)), cos(t f_0), ..., cos(t f_(h-1))] with h = size / 2 and
    /// f_j = exp(-ln(10000) j / max(1, h - 1)), followed by one zero when the size is odd.
    /// </summary>
    /// <remarks>
    /// The angles are geometry and are computed in double: in Half, t f_j for an ordinary timestep is only known to a
    /// fraction of a radian, which scrambles the sines.
    /// </remarks>
    internal static Tensor<T> SinusoidalTimestepEmbedding<T>(int timestep, int size)
    {
        if (IsDirectCpu<T>() && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            var result = new Tensor<T>(new[] { size });
            int h = size / 2;
            if (h == 0)
                return result;
            double scale = NegLog10000 / Math.Max(1, h - 1);
            double ts = timestep;
            if (typeof(T) == typeof(double))
            {
                ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                for (int idx = 0; idx < h; idx++)
                {
                    double angle = Math.Exp(idx * scale) * ts;
                    Unsafe.Add(ref dst, idx) = Math.Sin(angle);
                    Unsafe.Add(ref dst, h + idx) = Math.Cos(angle);
                }
            }
            else
            {
                ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                for (int idx = 0; idx < h; idx++)
                {
                    double angle = Math.Exp(idx * scale) * ts;
                    Unsafe.Add(ref dst, idx) = (float)Math.Sin(angle);
                    Unsafe.Add(ref dst, h + idx) = (float)Math.Cos(angle);
                }
            }

            return result;
        }

        var engine = AiDotNetEngine.Current;
        int half = size / 2;
        var j = engine.TensorArange<double>(0, half, 1);
        var freq = engine.TensorExp(engine.TensorMultiplyScalar(j, -Math.Log(10000.0) / Math.Max(1, half - 1)));
        var arg = engine.TensorMultiplyScalar(freq, (double)timestep);
        var parts = size == 2 * half
            ? new[] { engine.TensorSin(arg), engine.TensorCos(arg) }
            : new[] { engine.TensorSin(arg), engine.TensorCos(arg), new Tensor<double>(new[] { 1 }) };
        return engine.TensorConcatenate(parts, 0).Cast<T>();
    }

    /// <summary>
    /// Interleaved sinusoidal position table [count, size]: channel 2k of position p holds
    /// sin(p 10000^(-2k / size)) and channel 2k + 1 the cosine of the same angle.
    /// </summary>
    /// <remarks>
    /// The angles are geometry and are computed in double: Half cannot represent positions above 2048, nor the
    /// angles to a useful fraction of a radian.
    /// </remarks>
    internal static Tensor<T> InterleavedPositionEmbedding<T>(int count, int size)
    {
        if (IsDirectCpu<T>() && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            var result = new Tensor<T>(new[] { count, size });
            if (count == 0 || size == 0)
                return result;
            int numPairs = (size + 1) / 2;
            var freqs = ArrayPool<double>.Shared.Rent(numPairs);
            try
            {
                double scale = NegLog10000 / size;
                for (int k = 0; k < numPairs; k++)
                    freqs[k] = Math.Exp((2 * k) * scale);

                if (typeof(T) == typeof(double))
                {
                    ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                    for (int p = 0; p < count; p++)
                    {
                        int row = p * size;
                        double pd = p;
                        for (int k = 0; k < numPairs; k++)
                        {
                            double angle = pd * freqs[k];
                            int col = 2 * k;
                            Unsafe.Add(ref dst, row + col) = Math.Sin(angle);
                            if (col + 1 < size)
                                Unsafe.Add(ref dst, row + col + 1) = Math.Cos(angle);
                        }
                    }
                }
                else
                {
                    ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                    for (int p = 0; p < count; p++)
                    {
                        int row = p * size;
                        double pd = p;
                        for (int k = 0; k < numPairs; k++)
                        {
                            double angle = pd * freqs[k];
                            int col = 2 * k;
                            Unsafe.Add(ref dst, row + col) = (float)Math.Sin(angle);
                            if (col + 1 < size)
                                Unsafe.Add(ref dst, row + col + 1) = (float)Math.Cos(angle);
                        }
                    }
                }
            }
            finally
            {
                ArrayPool<double>.Shared.Return(freqs);
            }

            return result;
        }

        var engine = AiDotNetEngine.Current;
        int pairs = (size + 1) / 2;
        var positions = engine.Reshape(engine.TensorArange<double>(0, count, 1), new[] { count, 1 });
        var freq = engine.TensorExp(engine.TensorMultiplyScalar(engine.TensorArange<double>(0, 2 * pairs, 2),
            -Math.Log(10000.0) / size));
        var angles = engine.TensorMultiply(
            engine.TensorBroadcastTo(positions, new[] { count, pairs }),
            engine.TensorBroadcastTo(engine.Reshape(freq, new[] { 1, pairs }), new[] { count, pairs }));
        var pairShape = new[] { count, pairs, 1 };
        var interleaved = engine.Reshape(engine.TensorConcatenate(new[]
        {
            engine.Reshape(engine.TensorSin(angles), pairShape),
            engine.Reshape(engine.TensorCos(angles), pairShape),
        }, 2), new[] { count, 2 * pairs });
        return engine.TensorNarrow(interleaved, 1, 0, size).Contiguous().Cast<T>();
    }
}
