using System.Buffers;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.FederatedLearning.Unlearning;

/// <summary>
/// Whole-tensor helpers shared by the federated unlearners.
/// </summary>
internal static class UnlearningEngineOps
{
    private static bool IsDirectCpu<T>()
        => AiDotNetEngine.Current.GetType() == typeof(CpuEngine)
            && !GraphMode.IsActive
            && GradientTape<T>.Current is null;

    private static bool IsDirectTensor<T>(Tensor<T> tensor)
        => tensor is not SparseTensor<T> && tensor.IsContiguous && !tensor.HasPendingGpuData;

    /// <summary>
    /// A new <c>[length]</c> tensor holding the first entries of <paramref name="source"/> (read flat,
    /// at most <c>Shape[0]</c> of them), zero padded when the source is shorter.
    /// </summary>
    internal static Tensor<T> FitLength<T>(Tensor<T> source, int length)
    {
        var fitted = new Tensor<T>(new[] { Math.Max(0, length) });
        int sourceRows = source.Shape.Length > 0 ? source.Shape[0] : 0;
        int available = Math.Max(0, Math.Min(length, Math.Min(sourceRows, source.Length)));
        if (available > 0)
        {
            source.AsSpan().Slice(0, available).CopyTo(fitted.AsWritableSpan());
        }

        return fitted;
    }

    /// <summary>
    /// Sum of <c>FitLength(update, length)</c> over <paramref name="updates"/>.
    /// </summary>
    internal static Tensor<T> SumFitted<T>(IEnumerable<Tensor<T>> updates, int length)
    {
        int outLen = Math.Max(0, length);
        if (IsDirectCpu<T>() && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            var result = new Tensor<T>(new[] { outLen });
            if (outLen == 0)
            {
                return result;
            }

            if (typeof(T) == typeof(double))
            {
                ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                foreach (var update in updates)
                {
                    int srcRows = update.Shape.Length > 0 ? update.Shape[0] : 0;
                    int avail = Math.Max(0, Math.Min(outLen, Math.Min(srcRows, update.Length)));
                    if (avail > 0)
                    {
                        ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(update.AsSpan()));
                        for (int i = 0; i < avail; i++)
                        {
                            Unsafe.Add(ref dst, i) += Unsafe.Add(ref src, i);
                        }
                    }
                }
            }
            else
            {
                ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                foreach (var update in updates)
                {
                    int srcRows = update.Shape.Length > 0 ? update.Shape[0] : 0;
                    int avail = Math.Max(0, Math.Min(outLen, Math.Min(srcRows, update.Length)));
                    if (avail > 0)
                    {
                        ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(update.AsSpan()));
                        for (int i = 0; i < avail; i++)
                        {
                            Unsafe.Add(ref dst, i) += Unsafe.Add(ref src, i);
                        }
                    }
                }
            }

            return result;
        }

        var engine = AiDotNetEngine.Current;
        var sum = new Tensor<T>(new[] { outLen });
        foreach (var update in updates)
        {
            sum = engine.TensorAdd(sum, FitLength(update, length));
        }

        return sum;
    }

    /// <summary>Sum fitted updates without narrowing intermediate contributions.</summary>
    internal static Tensor<double> SumFittedWide<T>(IEnumerable<Tensor<T>> updates, int length)
    {
        int outLen = Math.Max(0, length);
        if (IsDirectCpu<T>() && GradientTape<double>.Current is null
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            var result = new Tensor<double>(new[] { outLen });
            if (outLen == 0)
            {
                return result;
            }

            ref double dst = ref MemoryMarshal.GetReference(result.AsWritableSpan());
            if (typeof(T) == typeof(double))
            {
                foreach (var update in updates)
                {
                    int srcRows = update.Shape.Length > 0 ? update.Shape[0] : 0;
                    int avail = Math.Max(0, Math.Min(outLen, Math.Min(srcRows, update.Length)));
                    if (avail > 0)
                    {
                        ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(update.AsSpan()));
                        for (int i = 0; i < avail; i++)
                        {
                            Unsafe.Add(ref dst, i) += Unsafe.Add(ref src, i);
                        }
                    }
                }
            }
            else
            {
                foreach (var update in updates)
                {
                    int srcRows = update.Shape.Length > 0 ? update.Shape[0] : 0;
                    int avail = Math.Max(0, Math.Min(outLen, Math.Min(srcRows, update.Length)));
                    if (avail > 0)
                    {
                        ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(update.AsSpan()));
                        for (int i = 0; i < avail; i++)
                        {
                            Unsafe.Add(ref dst, i) += Unsafe.Add(ref src, i);
                        }
                    }
                }
            }

            return result;
        }

        var engine = AiDotNetEngine.Current;
        var sum = new Tensor<double>(new[] { outLen });
        foreach (var update in updates)
            sum = engine.TensorAdd(sum, FitLength(update, length).Cast<double>());
        return sum;
    }

    /// <summary>Mean fitted updates, converting only the completed mean.</summary>
    internal static Tensor<T> MeanFitted<T>(IReadOnlyCollection<Tensor<T>> updates, int length)
    {
        int outLen = Math.Max(0, length);
        if (IsDirectCpu<T>() && GradientTape<double>.Current is null
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            var result = new Tensor<T>(new[] { outLen });
            int count = updates.Count;
            if (outLen == 0 || count == 0)
            {
                return result;
            }

            double inv = 1.0 / count;
            if (typeof(T) == typeof(double))
            {
                ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                foreach (var update in updates)
                {
                    int srcRows = update.Shape.Length > 0 ? update.Shape[0] : 0;
                    int avail = Math.Max(0, Math.Min(outLen, Math.Min(srcRows, update.Length)));
                    if (avail > 0)
                    {
                        ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(update.AsSpan()));
                        for (int i = 0; i < avail; i++)
                        {
                            Unsafe.Add(ref dst, i) += Unsafe.Add(ref src, i);
                        }
                    }
                }

                for (int i = 0; i < outLen; i++)
                {
                    Unsafe.Add(ref dst, i) *= inv;
                }
            }
            else
            {
                double[] acc = ArrayPool<double>.Shared.Rent(outLen);
                try
                {
                    Array.Clear(acc, 0, outLen);
                    foreach (var update in updates)
                    {
                        int srcRows = update.Shape.Length > 0 ? update.Shape[0] : 0;
                        int avail = Math.Max(0, Math.Min(outLen, Math.Min(srcRows, update.Length)));
                        if (avail > 0)
                        {
                            ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(update.AsSpan()));
                            for (int i = 0; i < avail; i++)
                            {
                                acc[i] += Unsafe.Add(ref src, i);
                            }
                        }
                    }

                    ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                    for (int i = 0; i < outLen; i++)
                    {
                        Unsafe.Add(ref dst, i) = (float)(acc[i] * inv);
                    }
                }
                finally
                {
                    ArrayPool<double>.Shared.Return(acc);
                }
            }

            return result;
        }

        var sum = SumFittedWide(updates, length);
        return (updates.Count > 0 ? AiDotNetEngine.Current.TensorDivideScalar(sum, (double)updates.Count) : sum).Cast<T>();
    }

    /// <summary>
    /// Euclidean distance between the first <c>min(a.Shape[0], b.Shape[0])</c> entries of the two tensors.
    /// </summary>
    internal static double L2Distance<T>(Tensor<T> a, Tensor<T> b)
    {
        int size = Math.Min(a.Shape[0], b.Shape[0]);
        if (size <= 0)
        {
            return 0.0;
        }

        if (IsDirectCpu<T>() && GradientTape<double>.Current is null
            && IsDirectTensor(a) && IsDirectTensor(b)
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            int availA = Math.Min(size, a.Length);
            int availB = Math.Min(size, b.Length);
            int common = Math.Min(availA, availB);
            double sumSq = 0.0;
            if (typeof(T) == typeof(double))
            {
                ref double ra = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(a.AsSpan()));
                ref double rb = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(b.AsSpan()));
                for (int i = 0; i < common; i++)
                {
                    double d = Unsafe.Add(ref ra, i) - Unsafe.Add(ref rb, i);
                    sumSq += d * d;
                }

                for (int i = common; i < availA; i++)
                {
                    double d = Unsafe.Add(ref ra, i);
                    sumSq += d * d;
                }

                for (int i = common; i < availB; i++)
                {
                    double d = Unsafe.Add(ref rb, i);
                    sumSq += d * d;
                }
            }
            else
            {
                ref float ra = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(a.AsSpan()));
                ref float rb = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(b.AsSpan()));
                for (int i = 0; i < common; i++)
                {
                    double d = (double)Unsafe.Add(ref ra, i) - Unsafe.Add(ref rb, i);
                    sumSq += d * d;
                }

                for (int i = common; i < availA; i++)
                {
                    double d = Unsafe.Add(ref ra, i);
                    sumSq += d * d;
                }

                for (int i = common; i < availB; i++)
                {
                    double d = Unsafe.Add(ref rb, i);
                    sumSq += d * d;
                }
            }

            return Math.Sqrt(sumSq);
        }

        var engine = AiDotNetEngine.Current;
        var diff = engine.TensorSubtract(FitLength(a, size).Cast<double>(), FitLength(b, size).Cast<double>());
        return Math.Sqrt(Dot(diff, diff));
    }

    /// <summary>
    /// sum_i a_i b_i, reduced in double. The certificate metrics are doubles, and in T the products and
    /// long sums overflow or saturate (Half: 65504, and integer spacing 2 above 2048).
    /// </summary>
    internal static double Dot<T>(Tensor<T> a, Tensor<T> b)
    {
        if (IsDirectCpu<T>() && GradientTape<double>.Current is null
            && IsDirectTensor(a) && IsDirectTensor(b) && a.Length == b.Length
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            int n = a.Length;
            if (n == 0)
            {
                return 0.0;
            }

            double sum = 0.0;
            if (typeof(T) == typeof(double))
            {
                ref double ra = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(a.AsSpan()));
                ref double rb = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(b.AsSpan()));
                for (int i = 0; i < n; i++)
                {
                    sum += Unsafe.Add(ref ra, i) * Unsafe.Add(ref rb, i);
                }
            }
            else
            {
                ref float ra = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(a.AsSpan()));
                ref float rb = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(b.AsSpan()));
                for (int i = 0; i < n; i++)
                {
                    sum += (double)Unsafe.Add(ref ra, i) * Unsafe.Add(ref rb, i);
                }
            }

            return sum;
        }

        var engine = AiDotNetEngine.Current;
        return engine.TensorSum(engine.TensorMultiply(a.Cast<double>(), b.Cast<double>()));
    }

    /// <summary>sum_i a_i, reduced in double (see <see cref="Dot{T}"/>).</summary>
    internal static double Sum<T>(Tensor<T> a)
    {
        if (IsDirectCpu<T>() && GradientTape<double>.Current is null
            && IsDirectTensor(a)
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            int n = a.Length;
            if (n == 0)
            {
                return 0.0;
            }

            double sum = 0.0;
            if (typeof(T) == typeof(double))
            {
                ref double ra = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(a.AsSpan()));
                for (int i = 0; i < n; i++)
                {
                    sum += Unsafe.Add(ref ra, i);
                }
            }
            else
            {
                ref float ra = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(a.AsSpan()));
                for (int i = 0; i < n; i++)
                {
                    sum += Unsafe.Add(ref ra, i);
                }
            }

            return sum;
        }

        return AiDotNetEngine.Current.TensorSum(a.Cast<double>());
    }

    /// <summary>Random bytes one standard normal consumes: two 53-bit uniforms, each read from two 32-bit words.</summary>
    internal const int RandomBytesPerNormal = 16;

    /// <summary>Samples <see cref="SecureStandardNormals{T}"/> draws and transforms at a time.</summary>
    internal const int NormalsPerChunk = 65536;

    /// <summary>
    /// The random bytes <paramref name="samples"/> standard normals consume, as a long: for more than 134 million
    /// samples the count is past <see cref="int.MaxValue"/>, and an int product wraps to a negative size.
    /// </summary>
    internal static long RandomBytesFor(long samples)
    {
        if (samples < 0) throw new ArgumentOutOfRangeException(nameof(samples));
        return checked(samples * RandomBytesPerNormal);
    }

    /// <summary>
    /// <paramref name="count"/> standard normal samples drawn from the operating system's cryptographic generator.
    /// Each sample consumes 16 fresh random bytes, so the noise cannot be reproduced from a small seed: an engine
    /// normal op seeded with one <c>Random.Next()</c> draw has at most 2^31 possible noise vectors, which an observer
    /// of the noised model can enumerate. The samples are drawn <see cref="NormalsPerChunk"/> at a time, so the
    /// memory used beyond the result does not grow with <paramref name="count"/>.
    /// </summary>
    internal static Tensor<T> SecureStandardNormals<T>(int count)
    {
        using (var generator = System.Security.Cryptography.RandomNumberGenerator.Create())
        {
            return StandardNormals<T>(count, bytes => generator.GetBytes(bytes), NormalsPerChunk);
        }
    }

    /// <summary>
    /// <paramref name="count"/> standard normals from the bytes <paramref name="fillRandomBytes"/> supplies, at most
    /// <paramref name="samplesPerChunk"/> samples at a time: each chunk asks for exactly the bytes its samples
    /// consume and is transformed by <see cref="StandardNormalsFromBytes{T}"/>, so the working memory is that of one
    /// chunk whatever the count.
    /// </summary>
    internal static Tensor<T> StandardNormals<T>(int count, Action<byte[]> fillRandomBytes, int samplesPerChunk)
    {
        if (count < 0) throw new ArgumentOutOfRangeException(nameof(count));
        if (fillRandomBytes is null) throw new ArgumentNullException(nameof(fillRandomBytes));
        if (samplesPerChunk < 1) throw new ArgumentOutOfRangeException(nameof(samplesPerChunk));
        if (count == 0) return new Tensor<T>(new[] { 0 });

        var result = new T[count];
        var bytes = new byte[checked((int)RandomBytesFor(Math.Min(count, samplesPerChunk)))];
        int done = 0;
        while (done < count)
        {
            int take = Math.Min(samplesPerChunk, count - done);
            long needed = RandomBytesFor(take);
            if (bytes.Length != needed)
            {
                // The last chunk is shorter: the source is asked for no more bytes than are used.
                bytes = new byte[checked((int)needed)];
            }

            fillRandomBytes(bytes);
            Array.Copy(StandardNormalsFromBytes<T>(bytes, take).ToArray(), 0, result, done, take);
            done += take;
        }

        return new Tensor<T>(result, new[] { count });
    }

    /// <summary>
    /// Box-Muller standard normals from random bytes: sample i is sqrt(-2 ln u1_i) cos(2 pi u2_i). The bytes are read
    /// as 4 * <paramref name="count"/> little-endian 32-bit words; with c = count and w = k + 2^31 for a word read as the signed k,
    /// n1_i = w_i * 2^21 + floor(w_(c + i) / 2^11) and n2_i = w_(2c + i) * 2^21 + floor(w_(3c + i) / 2^11) are uniform
    /// 53-bit integers, u1 = (n1 + 1) / 2^53 lies in (0, 1] (the logarithm never sees 0) and u2 = n2 / 2^53 in [0, 1).
    /// The arithmetic runs in double, where every step up to the uniforms is exact, and is rounded to T once.
    /// </summary>
    /// <remarks>
    /// The smallest u1 is 2^-53, so |z| reaches sqrt(106 ln 2) = 8.57, the range of a double-precision uniform. A
    /// 32-bit uniform stops at 6.76: it cannot produce the 1.4e-11 of the normal's mass beyond that, a truncated tail
    /// that noise calibrated as Gaussian must not have.
    /// </remarks>
    internal static Tensor<T> StandardNormalsFromBytes<T>(byte[] bytes, int count)
    {
        if (bytes is null) throw new ArgumentNullException(nameof(bytes));
        if (count < 0) throw new ArgumentOutOfRangeException(nameof(count));
        if (bytes.Length < RandomBytesFor(count)) throw new ArgumentException($"Each sample needs {RandomBytesPerNormal} bytes.", nameof(bytes));
        if (count == 0) return new Tensor<T>(new[] { 0 });

        if (IsDirectCpu<T>() && GradientTape<double>.Current is null
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            int totalWords = checked(4 * count);
            _ = checked(totalWords * 4);
            var result = new Tensor<T>(new[] { count });
            const double twoToMinus53 = 1.0 / 9007199254740992.0;
            const double twoPi = 2.0 * Math.PI;
            int off1 = count;
            int off2 = count * 2;
            int off3 = count * 3;
            ref byte bRef = ref MemoryMarshal.GetReference(bytes.AsSpan());
            if (typeof(T) == typeof(double))
            {
                ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                for (int i = 0; i < count; i++)
                {
                    double w0 = Unsafe.ReadUnaligned<int>(ref Unsafe.Add(ref bRef, i * 4)) + 2147483648.0;
                    double w1 = Unsafe.ReadUnaligned<int>(ref Unsafe.Add(ref bRef, (off1 + i) * 4)) + 2147483648.0;
                    double w2 = Unsafe.ReadUnaligned<int>(ref Unsafe.Add(ref bRef, (off2 + i) * 4)) + 2147483648.0;
                    double w3 = Unsafe.ReadUnaligned<int>(ref Unsafe.Add(ref bRef, (off3 + i) * 4)) + 2147483648.0;
                    double n1 = w0 * 2097152.0 + Math.Floor(w1 * (1.0 / 2048.0));
                    double n2 = w2 * 2097152.0 + Math.Floor(w3 * (1.0 / 2048.0));
                    double uni1 = (n1 + 1.0) * twoToMinus53;
                    double uni2 = n2 * twoToMinus53;
                    Unsafe.Add(ref dst, i) = Math.Sqrt(Math.Log(uni1) * -2.0) * Math.Cos(uni2 * twoPi);
                }
            }
            else
            {
                ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                for (int i = 0; i < count; i++)
                {
                    double w0 = Unsafe.ReadUnaligned<int>(ref Unsafe.Add(ref bRef, i * 4)) + 2147483648.0;
                    double w1 = Unsafe.ReadUnaligned<int>(ref Unsafe.Add(ref bRef, (off1 + i) * 4)) + 2147483648.0;
                    double w2 = Unsafe.ReadUnaligned<int>(ref Unsafe.Add(ref bRef, (off2 + i) * 4)) + 2147483648.0;
                    double w3 = Unsafe.ReadUnaligned<int>(ref Unsafe.Add(ref bRef, (off3 + i) * 4)) + 2147483648.0;
                    double n1 = w0 * 2097152.0 + Math.Floor(w1 * (1.0 / 2048.0));
                    double n2 = w2 * 2097152.0 + Math.Floor(w3 * (1.0 / 2048.0));
                    double uni1 = (n1 + 1.0) * twoToMinus53;
                    double uni2 = n2 * twoToMinus53;
                    Unsafe.Add(ref dst, i) = (float)(Math.Sqrt(Math.Log(uni1) * -2.0) * Math.Cos(uni2 * twoPi));
                }
            }

            return result;
        }

        var engine = AiDotNetEngine.Current;
        var words = new int[checked(4 * count)];
        Buffer.BlockCopy(bytes, 0, words, 0, checked(words.Length * 4));
        // A word read as a signed k is the unsigned word k + 2^31 with its top bit flipped: uniform over [0, 2^32).
        var unsigned = engine.TensorAddScalar(new Tensor<int>(words, new[] { words.Length }).Cast<double>(), 2147483648.0);

        Tensor<double> Integer53(int highAt, int lowAt)
        {
            var high = engine.TensorSlice(unsigned, new[] { highAt }, new[] { count });
            var low = engine.TensorSlice(unsigned, new[] { lowAt }, new[] { count });
            return engine.TensorAdd(engine.TensorMultiplyScalar(high, 2097152.0), engine.TensorFloor(engine.TensorMultiplyScalar(low, 1.0 / 2048.0)));
        }

        const double TwoToMinus53 = 1.0 / 9007199254740992.0;
        var u1 = engine.TensorMultiplyScalar(engine.TensorAddScalar(Integer53(0, count), 1.0), TwoToMinus53);
        var u2 = engine.TensorMultiplyScalar(Integer53(2 * count, 3 * count), TwoToMinus53);
        var radius = engine.TensorSqrt(engine.TensorMultiplyScalar(engine.TensorLog(u1), -2.0));
        var angle = engine.TensorCos(engine.TensorMultiplyScalar(u2, 2.0 * Math.PI));
        return engine.TensorMultiply(radius, angle).Cast<T>();
    }

    /// <summary>
    /// Per-parameter influence of a client from its update history: |mean| * (1 + std) over the rounds, scaled to
    /// [0, 1] by the largest score (left as is when that is not positive or any score is NaN). The variance is the
    /// two-pass mean of squared deviations: E[x^2] - E[x]^2 cancels catastrophically in float and Half when the
    /// updates are large next to their spread.
    /// </summary>
    internal static Tensor<T> InfluenceScores<T>(IReadOnlyList<Tensor<T>> updates, int modelSize)
    {
        int outLen = Math.Max(0, modelSize);
        if (IsDirectCpu<T>() && GradientTape<double>.Current is null
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            var result = new Tensor<T>(new[] { outLen });
            int roundCount = updates.Count;
            if (outLen == 0 || roundCount == 0)
            {
                return result;
            }

            double rounds = roundCount;
            double invRounds = 1.0 / rounds;
            double[] mean = ArrayPool<double>.Shared.Rent(outLen);
            double[] sqDev = ArrayPool<double>.Shared.Rent(outLen);
            try
            {
                Array.Clear(mean, 0, outLen);
                Array.Clear(sqDev, 0, outLen);
                bool isDouble = typeof(T) == typeof(double);
                for (int r = 0; r < roundCount; r++)
                {
                    var update = updates[r];
                    int srcRows = update.Shape.Length > 0 ? update.Shape[0] : 0;
                    int avail = Math.Max(0, Math.Min(outLen, Math.Min(srcRows, update.Length)));
                    if (avail > 0)
                    {
                        if (isDouble)
                        {
                            ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(update.AsSpan()));
                            for (int i = 0; i < avail; i++)
                            {
                                mean[i] += Unsafe.Add(ref src, i);
                            }
                        }
                        else
                        {
                            ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(update.AsSpan()));
                            for (int i = 0; i < avail; i++)
                            {
                                mean[i] += Unsafe.Add(ref src, i);
                            }
                        }
                    }
                }

                for (int i = 0; i < outLen; i++)
                {
                    mean[i] *= invRounds;
                }

                for (int r = 0; r < roundCount; r++)
                {
                    var update = updates[r];
                    int srcRows = update.Shape.Length > 0 ? update.Shape[0] : 0;
                    int avail = Math.Max(0, Math.Min(outLen, Math.Min(srcRows, update.Length)));
                    if (avail > 0)
                    {
                        if (isDouble)
                        {
                            ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(update.AsSpan()));
                            for (int i = 0; i < avail; i++)
                            {
                                double d = Unsafe.Add(ref src, i) - mean[i];
                                sqDev[i] += d * d;
                            }
                        }
                        else
                        {
                            ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(update.AsSpan()));
                            for (int i = 0; i < avail; i++)
                            {
                                double d = Unsafe.Add(ref src, i) - mean[i];
                                sqDev[i] += d * d;
                            }
                        }
                    }

                    for (int i = avail; i < outLen; i++)
                    {
                        double d = -mean[i];
                        sqDev[i] += d * d;
                    }
                }

                double maxInf = double.NegativeInfinity;
                double sumInf = 0.0;
                for (int i = 0; i < outLen; i++)
                {
                    double val = Math.Abs(mean[i]) * (Math.Sqrt(sqDev[i] * invRounds) + 1.0);
                    sqDev[i] = val;
                    sumInf += val;
                    if (val > maxInf)
                    {
                        maxInf = val;
                    }
                }

                double scale = (!double.IsNaN(sumInf) && maxInf > 0.0) ? (1.0 / maxInf) : 1.0;
                if (isDouble)
                {
                    ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                    if (scale == 1.0)
                    {
                        for (int i = 0; i < outLen; i++)
                        {
                            Unsafe.Add(ref dst, i) = sqDev[i];
                        }
                    }
                    else
                    {
                        for (int i = 0; i < outLen; i++)
                        {
                            Unsafe.Add(ref dst, i) = sqDev[i] * scale;
                        }
                    }
                }
                else
                {
                    ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                    if (scale == 1.0)
                    {
                        for (int i = 0; i < outLen; i++)
                        {
                            Unsafe.Add(ref dst, i) = (float)sqDev[i];
                        }
                    }
                    else
                    {
                        for (int i = 0; i < outLen; i++)
                        {
                            Unsafe.Add(ref dst, i) = (float)(sqDev[i] * scale);
                        }
                    }
                }
            }
            finally
            {
                ArrayPool<double>.Shared.Return(mean);
                ArrayPool<double>.Shared.Return(sqDev);
            }

            return result;
        }

        var engine = AiDotNetEngine.Current;
        var influence = new Tensor<double>(new[] { outLen });
        if (updates.Count > 0)
        {
            double rounds = updates.Count;
            var mean = engine.TensorDivideScalar(SumFittedWide(updates, modelSize), rounds);
            var squaredDeviation = new Tensor<double>(new[] { Math.Max(0, modelSize) });
            foreach (var update in updates)
            {
                squaredDeviation = engine.TensorAdd(squaredDeviation, engine.TensorSquare(engine.TensorSubtract(FitLength(update, modelSize).Cast<double>(), mean)));
            }

            var std = engine.TensorSqrt(engine.TensorDivideScalar(squaredDeviation, rounds));
            influence = engine.TensorMultiply(engine.TensorAbs(mean), engine.TensorAddScalar(std, 1.0));
        }

        // A NaN score leaves the scores unnormalized, as the Math.Max fold did.
        if (modelSize > 0 && !double.IsNaN(Sum(influence)))
        {
            double maxInfluence = engine.ReduceMax(influence, new[] { 0 }, false).GetFlat(0);
            if (maxInfluence > 0)
            {
                influence = engine.TensorDivideScalar(influence, maxInfluence);
            }
        }

        return influence.Cast<T>();
    }
}
