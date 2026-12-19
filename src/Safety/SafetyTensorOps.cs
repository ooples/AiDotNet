using System.Buffers;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using AiDotNet.Helpers;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.Interfaces;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Safety;

/// <summary>
/// Whole-tensor building blocks shared by the heuristic safety detectors (framing, windowing,
/// spectra, autocorrelation, NaN-preserving clamps). Every helper is expressed as engine operations
/// generic in <typeparamref name="T"/>; none of them reads or writes one element at a time.
/// </summary>
/// <typeparam name="T">The numeric element type.</typeparam>
internal static class SafetyTensorOps<T>
{
    private static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();

    private static bool IsDirectCpu()
        => AiDotNetEngine.Current.GetType() == typeof(CpuEngine)
            && !GraphMode.IsActive
            && GradientTape<T>.Current is null;

    private static bool IsDirectTensor<TElem>(Tensor<TElem> tensor)
        => tensor is not SparseTensor<TElem> && tensor.IsContiguous && !tensor.HasPendingGpuData;

    /// <summary>The active engine.</summary>
    internal static IEngine Engine => AiDotNetEngine.Current;

    /// <summary>Converts a literal constant to <typeparamref name="T"/>.</summary>
    internal static T C(double value) => NumOps.FromDouble(value);

    /// <summary>A tensor of the given shape filled with <paramref name="value"/>.</summary>
    internal static Tensor<T> Full(int[] shape, T value) => Tensor<T>.CreateDefault(shape, value);

    /// <summary>A tensor shaped like <paramref name="like"/> filled with <paramref name="value"/>.</summary>
    internal static Tensor<T> FullLike(Tensor<T> like, double value) => Full(like.Shape.ToArray(), C(value));

    /// <summary>Element-wise select: <paramref name="mask"/> non-zero picks <paramref name="whenTrue"/>.</summary>
    internal static Tensor<T> Where(Tensor<T> mask, Tensor<T> whenTrue, Tensor<T> whenFalse)
        => Engine.TensorWhere(mask, whenTrue, whenFalse);

    /// <summary>Element-wise select against a scalar for the false branch.</summary>
    internal static Tensor<T> Where(Tensor<T> mask, Tensor<T> whenTrue, double whenFalse)
        => Engine.TensorWhere(mask, whenTrue, FullLike(whenTrue, whenFalse));

    /// <summary>Element-wise select against a scalar for the true branch.</summary>
    internal static Tensor<T> Where(Tensor<T> mask, double whenTrue, Tensor<T> whenFalse)
        => Engine.TensorWhere(mask, FullLike(whenFalse, whenTrue), whenFalse);

    /// <summary>Element-wise select between two scalars.</summary>
    internal static Tensor<T> Where(Tensor<T> mask, double whenTrue, double whenFalse)
        => Engine.TensorWhere(mask, FullLike(mask, whenTrue), FullLike(mask, whenFalse));

    /// <summary>1 where <c>x &gt; v</c> (NaN gives 0).</summary>
    internal static Tensor<T> Gt(Tensor<T> x, double v) => Engine.TensorGreaterThan(x, C(v));

    /// <summary>1 where <c>x &lt; v</c> (NaN gives 0).</summary>
    internal static Tensor<T> Lt(Tensor<T> x, double v) => Engine.TensorLessThan(x, C(v));

    /// <summary>1 where <c>x &gt;= v</c> (NaN gives 0).</summary>
    internal static Tensor<T> Ge(Tensor<T> x, double v) => Engine.TensorGreaterEqual(x, FullLike(x, v));

    /// <summary>1 where <c>x &lt;= v</c> (NaN gives 0).</summary>
    internal static Tensor<T> Le(Tensor<T> x, double v) => Engine.TensorLessEqual(x, FullLike(x, v));

    /// <summary>Logical AND of two 0/1 masks.</summary>
    internal static Tensor<T> And(Tensor<T> a, Tensor<T> b) => Engine.TensorMultiply(a, b);

    /// <summary>Logical OR of two 0/1 masks.</summary>
    internal static Tensor<T> Or(Tensor<T> a, Tensor<T> b) => Engine.TensorMax(a, b);

    /// <summary>Logical NOT of a 0/1 mask.</summary>
    internal static Tensor<T> Not(Tensor<T> a) => Engine.ScalarMinusTensor(NumOps.One, a);

    /// <summary>Converts a 0/1 mask to a <see cref="Bit"/> mask.</summary>
    internal static Tensor<AiDotNet.Tensors.Bit> ToBit(Tensor<T> mask)
        => Engine.TensorEqScalar(Engine.TensorNotEquals(mask, NumOps.Zero), NumOps.One);

    /// <summary>Elements of <paramref name="x"/> where <paramref name="mask"/> is non-zero, in order.</summary>
    internal static Tensor<T> Compact(Tensor<T> x, Tensor<T> mask)
        => Engine.TensorMaskedSelect(x, ToBit(mask));

    /// <summary><c>Math.Min(1, x)</c> per element (NaN passes through).</summary>
    internal static Tensor<T> MinOne(Tensor<T> x)
    {
        if (IsDirectCpu() && IsDirectTensor(x) && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            int n = x.Length;
            var result = new Tensor<T>(x.Shape.ToArray());
            if (n == 0) return result;
            if (typeof(T) == typeof(double))
            {
                ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(x.AsSpan()));
                ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                for (int i = 0; i < n; i++) { double v = Unsafe.Add(ref src, i); Unsafe.Add(ref dst, i) = v > 1.0 ? 1.0 : v; }
            }
            else
            {
                ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(x.AsSpan()));
                ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                for (int i = 0; i < n; i++) { float v = Unsafe.Add(ref src, i); Unsafe.Add(ref dst, i) = v > 1.0f ? 1.0f : v; }
            }
            return result;
        }
        return Where(Gt(x, 1.0), 1.0, x);
    }

    /// <summary><c>Math.Max(0, x)</c> per element (NaN passes through).</summary>
    internal static Tensor<T> MaxZero(Tensor<T> x)
    {
        if (IsDirectCpu() && IsDirectTensor(x) && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            int n = x.Length;
            var result = new Tensor<T>(x.Shape.ToArray());
            if (n == 0) return result;
            if (typeof(T) == typeof(double))
            {
                ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(x.AsSpan()));
                ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                for (int i = 0; i < n; i++) { double v = Unsafe.Add(ref src, i); Unsafe.Add(ref dst, i) = v < 0.0 ? 0.0 : v; }
            }
            else
            {
                ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(x.AsSpan()));
                ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                for (int i = 0; i < n; i++) { float v = Unsafe.Add(ref src, i); Unsafe.Add(ref dst, i) = v < 0.0f ? 0.0f : v; }
            }
            return result;
        }
        return Where(Lt(x, 0.0), 0.0, x);
    }

    /// <summary><c>Math.Min(1, Math.Max(0, x))</c> per element (NaN passes through).</summary>
    internal static Tensor<T> ClampUnit(Tensor<T> x)
    {
        if (IsDirectCpu() && IsDirectTensor(x) && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            int n = x.Length;
            var result = new Tensor<T>(x.Shape.ToArray());
            if (n == 0) return result;
            if (typeof(T) == typeof(double))
            {
                ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(x.AsSpan()));
                ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                for (int i = 0; i < n; i++)
                {
                    double v = Unsafe.Add(ref src, i);
                    Unsafe.Add(ref dst, i) = v < 0.0 ? 0.0 : (v > 1.0 ? 1.0 : v);
                }
            }
            else
            {
                ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(x.AsSpan()));
                ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                for (int i = 0; i < n; i++)
                {
                    float v = Unsafe.Add(ref src, i);
                    Unsafe.Add(ref dst, i) = v < 0.0f ? 0.0f : (v > 1.0f ? 1.0f : v);
                }
            }
            return result;
        }
        return MinOne(MaxZero(x));
    }

    /// <summary><c>a * x + b</c> per element.</summary>
    internal static Tensor<T> Affine(Tensor<T> x, double a, double b)
    {
        if (IsDirectCpu() && IsDirectTensor(x) && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            int n = x.Length;
            var result = new Tensor<T>(x.Shape.ToArray());
            if (n == 0) return result;
            if (typeof(T) == typeof(double))
            {
                ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(x.AsSpan()));
                ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                for (int i = 0; i < n; i++) Unsafe.Add(ref dst, i) = a * Unsafe.Add(ref src, i) + b;
            }
            else
            {
                float aF = (float)a, bF = (float)b;
                ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(x.AsSpan()));
                ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                for (int i = 0; i < n; i++) Unsafe.Add(ref dst, i) = aF * Unsafe.Add(ref src, i) + bF;
            }
            return result;
        }
        return Engine.TensorAddScalar(Engine.TensorMultiplyScalar(x, C(a)), C(b));
    }

    /// <summary>The integers <c>[0, n)</c> as <typeparamref name="T"/>.</summary>
    internal static Tensor<T> Range(int n) => Engine.TensorArange<T>(0, n, 1);

    /// <summary>Wraps a vector as a rank-1 tensor (copy).</summary>
    internal static Tensor<T> AsTensor(Vector<T> v) => Tensor<T>.FromVector(v);

    /// <summary>
    /// Overlapping frames <c>[count, frameSize]</c> of a signal: row <c>f</c> holds
    /// <c>signal[f * hop .. f * hop + frameSize)</c>.
    /// </summary>
    internal static Tensor<T> Frames(Tensor<T> signal, int frameSize, int hop, int count)
    {
        var unfolded = Engine.TensorUnfold(signal, 0, frameSize, hop);
        if (unfolded.Shape[0] != count)
            unfolded = Engine.TensorNarrow(unfolded, 0, 0, count);
        return unfolded.Contiguous();
    }

    /// <summary>
    /// The factor that brings an image's pixels to the 0-255 range, decided once for the whole image: 255 when every
    /// |pixel| is at most 1 (a 0-1 image), 1 otherwise. Deciding per pixel turned every pixel of value 1 in a 0-255
    /// image into 255.
    /// </summary>
    internal static double ImagePixelScale(Tensor<T> image)
    {
        if (image.Length == 0)
        {
            return 1.0;
        }

        double max = NumOps.ToDouble(Engine.TensorMaxValue(Engine.TensorAbs(image)));
        return max <= 1.0 ? 255.0 : 1.0;
    }

    /// <summary>Symmetric Hann window <c>0.5 * (1 - cos(2 pi i / (n - 1)))</c>, <c>i = 0..n-1</c>.</summary>
    internal static Tensor<T> SymmetricHann(int n)
    {
        if (IsDirectCpu() && n > 1 && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            var result = new Tensor<T>(new[] { n });
            double step = 2.0 * Math.PI / (n - 1);
            if (typeof(T) == typeof(double))
            {
                ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                for (int i = 0; i < n; i++) Unsafe.Add(ref dst, i) = 0.5 * (1.0 - Math.Cos(i * step));
            }
            else
            {
                ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                for (int i = 0; i < n; i++) Unsafe.Add(ref dst, i) = (float)(0.5 * (1.0 - Math.Cos(i * step)));
            }
            return result;
        }
        var angle = Engine.TensorMultiplyScalar(Range(n), C(2.0 * Math.PI / (n - 1)));
        return Engine.TensorMultiplyScalar(Engine.ScalarMinusTensor(NumOps.One, Engine.TensorCos(angle)), C(0.5));
    }

    /// <summary>
    /// Magnitudes of the full complex DFT of each row of <paramref name="frames"/> (last axis),
    /// shape unchanged.
    /// </summary>
    internal static Tensor<T> FftMagnitude(Tensor<T> frames)
    {
        Dft(frames, out var re, out var im);
        return Engine.TensorSqrt(Engine.TensorAdd(Engine.TensorSquare(re), Engine.TensorSquare(im)));
    }

    /// <summary>
    /// Lagged inner products of each row of <paramref name="rows"/> (<c>[F, N]</c>) for
    /// <c>lag = minLag .. maxLagExclusive-1</c>, each over the overlap <c>len = N - lag</c>:
    /// <c>corr = sum x[i] x[i+lag]</c>, <c>head = sum x[i]^2</c>, <c>tail = sum x[i+lag]^2</c>
    /// (<c>i &lt; len</c>). Every output is <c>[F, maxLagExclusive - minLag]</c>.
    /// </summary>
    internal static void LaggedProducts(Tensor<T> rows, int minLag, int maxLagExclusive,
        out Tensor<T> corr, out Tensor<T> head, out Tensor<T> tail)
    {
        int n = rows.Shape[1];
        var corrs = new List<Tensor<T>>();
        var heads = new List<Tensor<T>>();
        var tails = new List<Tensor<T>>();
        var axis = new[] { 1 };
        for (int lag = minLag; lag < maxLagExclusive; lag++)
        {
            int len = n - lag;
            var a = Engine.TensorNarrow(rows, 1, 0, len);
            var b = Engine.TensorNarrow(rows, 1, lag, len);
            corrs.Add(Engine.ReduceSum(Engine.TensorMultiply(a, b), axis, false));
            heads.Add(Engine.ReduceSum(Engine.TensorSquare(a), axis, false));
            tails.Add(Engine.ReduceSum(Engine.TensorSquare(b), axis, false));
        }

        corr = Engine.TensorStack(corrs.ToArray(), 1);
        head = Engine.TensorStack(heads.ToArray(), 1);
        tail = Engine.TensorStack(tails.ToArray(), 1);
    }

    /// <summary>
    /// Running "strictly greater than the best so far, starting from <paramref name="floor"/>" scan
    /// along axis 1 of <paramref name="values"/> (<c>[F, L]</c>), as a scalar loop
    /// <c>if (v &gt; best) { best = v; idx = j; }</c> computes it: NaN never wins, ties keep the
    /// lowest index. Returns the best value (<paramref name="floor"/> when nothing beat it) and
    /// the winning index (-1 when nothing beat it), both <c>[F]</c>.
    /// </summary>
    internal static (Tensor<T> Best, Tensor<T> Index) FirstStrictMax(Tensor<T> values, double floor)
    {
        int f = values.Shape[0];
        int l = values.Shape[1];
        if (IsDirectCpu() && IsDirectTensor(values) && values.Rank == 2
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            var bestOut = new Tensor<T>(new[] { f });
            var idxOut = new Tensor<T>(new[] { f });
            if (f == 0) return (bestOut, idxOut);
            if (typeof(T) == typeof(double))
            {
                ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(values.AsSpan()));
                ref double bDst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(bestOut.AsWritableSpan()));
                ref double iDst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(idxOut.AsWritableSpan()));
                for (int r = 0; r < f; r++)
                {
                    double bestV = floor;
                    int bestJ = -1;
                    int off = r * l;
                    for (int j = 0; j < l; j++)
                    {
                        double v = Unsafe.Add(ref src, off + j);
                        if (v > bestV) { bestV = v; bestJ = j; }
                    }
                    Unsafe.Add(ref bDst, r) = bestV;
                    Unsafe.Add(ref iDst, r) = bestJ;
                }
            }
            else
            {
                float floorF = (float)floor;
                ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(values.AsSpan()));
                ref float bDst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(bestOut.AsWritableSpan()));
                ref float iDst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(idxOut.AsWritableSpan()));
                for (int r = 0; r < f; r++)
                {
                    float bestV = floorF;
                    int bestJ = -1;
                    int off = r * l;
                    for (int j = 0; j < l; j++)
                    {
                        float v = Unsafe.Add(ref src, off + j);
                        if (v > bestV) { bestV = v; bestJ = j; }
                    }
                    Unsafe.Add(ref bDst, r) = bestV;
                    Unsafe.Add(ref iDst, r) = bestJ;
                }
            }
            return (bestOut, idxOut);
        }
        // Entries that cannot beat the floor (including NaN) never update the scalar scan.
        var eligible = Gt(values, floor);
        var candidates = Where(eligible, values, floor);
        var best = Engine.ReduceMax(candidates, new[] { 1 }, true);
        var isBest = And(eligible, Engine.TensorEquals(candidates, Engine.TensorBroadcastTo(best, new[] { f, l })));
        // Score l - j for winning columns so the max picks the lowest j.
        var reversed = Engine.ScalarMinusTensor(C(l), Engine.Reshape(Range(l), new[] { 1, l }));
        var score = Engine.TensorMultiply(isBest, Engine.TensorBroadcastTo(reversed, new[] { f, l }));
        var top = Engine.ReduceMax(score, new[] { 1 }, false);
        var anyWin = Gt(top, 0.0);
        var index = Where(anyWin, Engine.ScalarMinusTensor(C(l), top), -1.0);
        return (Engine.Reshape(best, new[] { f }), index);
    }

    /// <summary>
    /// Whether a recording contains voiced speech: at least 3 frames, and at least a tenth of the non-silent frames,
    /// have an autocorrelation pitch (normalized peak above 0.3 at a lag of 2-20 ms; see
    /// <see cref="AutocorrelationPitch"/>). Speech is voiced for roughly half its frames; broadband noise (fans,
    /// traffic, applause, white noise) has no periodicity and essentially never passes, so prosodic toxicity cues are
    /// not scored on it.
    /// </summary>
    internal static bool IsVoiced(int pitchedFrames, int nonSilentFrames) =>
        pitchedFrames >= Math.Max(3, (int)Math.Ceiling(0.1 * nonSilentFrames));

    /// <summary>
    /// The number of non-silent (mean square at least 1e-8) and pitched 512-sample frames (hop 256) of
    /// <paramref name="audio"/>, computed in bounded frame batches.
    /// </summary>
    internal static (int Pitched, int NonSilent) CountVoicedFrames(Tensor<T> audio, int sampleRate)
    {
        const int frameSize = 512, hop = 256, batch = 1024;
        int length = audio.Length;
        if (length < frameSize) return (0, 0);
        int numFrames = (length - frameSize) / hop + 1;
        int maxLag = Math.Min(sampleRate / 50, frameSize / 2);
        var audibleParts = new List<Tensor<T>>();
        var pitchedParts = new List<Tensor<T>>();
        for (int first = 0; first < numFrames; first += batch)
        {
            int count = Math.Min(batch, numFrames - first);
            var segment = Engine.TensorNarrow(audio, 0, first * hop, (count - 1) * hop + frameSize);
            var frames = Frames(segment, frameSize, hop, count);
            var energy = Engine.TensorDivideScalar(
                Engine.ReduceSum(Engine.TensorSquare(frames), new[] { 1 }, false), C(frameSize));
            var audible = Not(Lt(energy, 1e-8));
            audibleParts.Add(audible);
            pitchedParts.Add(And(audible, Gt(AutocorrelationPitch(frames, sampleRate, maxLag), 0.0)));
        }

        double nonSilent = NumOps.ToDouble(Engine.TensorSum(Engine.TensorConcatenate(audibleParts.ToArray(), 0)));
        double pitched = NumOps.ToDouble(Engine.TensorSum(Engine.TensorConcatenate(pitchedParts.ToArray(), 0)));
        return ((int)Math.Round(pitched), (int)Math.Round(nonSilent));
    }

    /// <summary>
    /// Normalised-autocorrelation pitch of each frame (<c>[F, N]</c>), as the per-frame scalar
    /// estimator computes it: lags <c>sampleRate/500 .. maxLag-1</c>, <c>normalized = corr /
    /// sqrt(head * tail)</c> (0 when the denominator is at most 1e-10), the first strictly largest
    /// positive value wins, and the pitch is <c>sampleRate / bestLag</c> when <c>bestLag &gt; 0</c>
    /// and the peak exceeds 0.3 (otherwise 0).
    /// </summary>
    internal static Tensor<T> AutocorrelationPitch(Tensor<T> frames, int sampleRate, int maxLag)
    {
        int f = frames.Shape[0];
        int minLag = sampleRate / 500;
        if (minLag >= maxLag)
            return Tensor<T>.CreateZeros(f);

        if (IsDirectCpu() && IsDirectTensor(frames) && frames.Rank == 2
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            int n = frames.Shape[1];
            var pitchOut = new Tensor<T>(new[] { f });
            if (f == 0) return pitchOut;

            var prefix = ArrayPool<double>.Shared.Rent(n + 1);
            // Tail energies come from their own suffix sums: running - prefix[lag] cancels when the head holds a
            // large sample, so small tail squares (1 + 1e-16 == 1) vanish and the lag looks silent.
            var suffix = ArrayPool<double>.Shared.Rent(n + 1);
            try
            {
                if (typeof(T) == typeof(double))
                {
                    ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(frames.AsSpan()));
                    ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(pitchOut.AsWritableSpan()));
                    for (int r = 0; r < f; r++)
                    {
                        int off = r * n;
                        prefix[0] = 0.0;
                        double running = 0.0;
                        for (int i = 0; i < n; i++)
                        {
                            double v = Unsafe.Add(ref src, off + i);
                            running += v * v;
                            prefix[i + 1] = running;
                        }

                        suffix[n] = 0.0;
                        double tailRunning = 0.0;
                        for (int i = n - 1; i >= 0; i--)
                        {
                            double v = Unsafe.Add(ref src, off + i);
                            tailRunning += v * v;
                            suffix[i] = tailRunning;
                        }
                        double bestNorm = 0.0;
                        int bestIdx = -1;
                        int lagCount = maxLag - minLag;
                        for (int li = 0; li < lagCount; li++)
                        {
                            int lag = minLag + li;
                            int len = n - lag;
                            double hSum = prefix[len];
                            double tSum = suffix[lag];
                            double denomD = Math.Sqrt(hSum * tSum);
                            if (denomD > 1e-10)
                            {
                                double cSum = 0.0;
                                for (int i = 0; i < len; i++)
                                {
                                    cSum += Unsafe.Add(ref src, off + i) * Unsafe.Add(ref src, off + i + lag);
                                }
                                double normD = cSum / denomD;
                                if (normD > bestNorm) { bestNorm = normD; bestIdx = li; }
                            }
                        }
                        if (bestIdx >= 0)
                        {
                            int bestLagV = minLag + bestIdx;
                            if (bestLagV > 0 && bestNorm > 0.3)
                            {
                                Unsafe.Add(ref dst, r) = (double)sampleRate / bestLagV;
                            }
                        }
                    }
                }
                else
                {
                    ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(frames.AsSpan()));
                    ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(pitchOut.AsWritableSpan()));
                    for (int r = 0; r < f; r++)
                    {
                        int off = r * n;
                        prefix[0] = 0.0;
                        double running = 0.0;
                        for (int i = 0; i < n; i++)
                        {
                            double v = Unsafe.Add(ref src, off + i);
                            running += v * v;
                            prefix[i + 1] = running;
                        }

                        suffix[n] = 0.0;
                        double tailRunning = 0.0;
                        for (int i = n - 1; i >= 0; i--)
                        {
                            double v = Unsafe.Add(ref src, off + i);
                            tailRunning += v * v;
                            suffix[i] = tailRunning;
                        }
                        double bestNorm = 0.0;
                        int bestIdx = -1;
                        int lagCount = maxLag - minLag;
                        for (int li = 0; li < lagCount; li++)
                        {
                            int lag = minLag + li;
                            int len = n - lag;
                            double hSum = prefix[len];
                            double tSum = suffix[lag];
                            double denomD = Math.Sqrt(hSum * tSum);
                            if (denomD > 1e-10)
                            {
                                double cSum = 0.0;
                                for (int i = 0; i < len; i++)
                                {
                                    cSum += (double)Unsafe.Add(ref src, off + i) * Unsafe.Add(ref src, off + i + lag);
                                }
                                double normD = cSum / denomD;
                                if (normD > bestNorm) { bestNorm = normD; bestIdx = li; }
                            }
                        }
                        if (bestIdx >= 0)
                        {
                            int bestLagV = minLag + bestIdx;
                            if (bestLagV > 0 && bestNorm > 0.3)
                            {
                                Unsafe.Add(ref dst, r) = (float)((double)sampleRate / bestLagV);
                            }
                        }
                    }
                }
                return pitchOut;
            }
            finally
            {
                ArrayPool<double>.Shared.Return(prefix);
                ArrayPool<double>.Shared.Return(suffix);
            }
        }

        LaggedProducts(frames, minLag, maxLag, out var corr, out var head, out var tail);
        var denom = Engine.TensorSqrt(Engine.TensorMultiply(head, tail));
        var valid = Gt(denom, 1e-10);
        var safeDenom = Where(valid, denom, 1.0);
        var normalized = Where(valid, Engine.TensorDivide(corr, safeDenom), 0.0);
        var (best, index) = FirstStrictMax(normalized, 0.0);
        var bestLag = Engine.TensorAddScalar(index, C(minLag));
        var hasPitch = And(Gt(index, -0.5), And(Gt(bestLag, 0.0), Gt(best, 0.3)));
        var safeLag = Where(hasPitch, bestLag, 1.0);
        var pitch = Engine.TensorDivide(FullLike(safeLag, sampleRate), safeLag);
        return Where(hasPitch, pitch, 0.0);
    }

    /// <summary>
    /// Number of zero crossings along axis 1 of <paramref name="rows"/>, returned as <c>[F]</c>.
    /// With <paramref name="nanIsNegative"/> a crossing is <c>(x[i] &gt;= 0) != (x[i-1] &gt;= 0)</c>
    /// (NaN fails <c>&gt;= 0</c>); otherwise it is <c>(x[i] &gt;= 0 &amp;&amp; x[i-1] &lt; 0) ||
    /// (x[i] &lt; 0 &amp;&amp; x[i-1] &gt;= 0)</c>, so a NaN on either side never counts.
    /// </summary>
    internal static Tensor<T> ZeroCrossings(Tensor<T> rows, bool nanIsNegative)
    {
        int n = rows.Shape[1];
        if (n < 2)
            return Tensor<T>.CreateZeros(rows.Shape[0]);
        if (IsDirectCpu() && IsDirectTensor(rows) && rows.Rank == 2
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            int f = rows.Shape[0];
            var result = new Tensor<T>(new[] { f });
            if (f == 0) return result;
            if (typeof(T) == typeof(double))
            {
                ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(rows.AsSpan()));
                ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                for (int r = 0; r < f; r++)
                {
                    int off = r * n;
                    int cnt = 0;
                    double prev = Unsafe.Add(ref src, off);
                    if (nanIsNegative)
                    {
                        bool prevPos = prev >= 0.0;
                        for (int i = 1; i < n; i++)
                        {
                            bool curPos = Unsafe.Add(ref src, off + i) >= 0.0;
                            if (curPos != prevPos) cnt++;
                            prevPos = curPos;
                        }
                    }
                    else
                    {
                        for (int i = 1; i < n; i++)
                        {
                            double cur = Unsafe.Add(ref src, off + i);
                            if ((cur >= 0.0 && prev < 0.0) || (cur < 0.0 && prev >= 0.0)) cnt++;
                            prev = cur;
                        }
                    }
                    Unsafe.Add(ref dst, r) = cnt;
                }
            }
            else
            {
                ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(rows.AsSpan()));
                ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                for (int r = 0; r < f; r++)
                {
                    int off = r * n;
                    int cnt = 0;
                    float prev = Unsafe.Add(ref src, off);
                    if (nanIsNegative)
                    {
                        bool prevPos = prev >= 0.0f;
                        for (int i = 1; i < n; i++)
                        {
                            bool curPos = Unsafe.Add(ref src, off + i) >= 0.0f;
                            if (curPos != prevPos) cnt++;
                            prevPos = curPos;
                        }
                    }
                    else
                    {
                        for (int i = 1; i < n; i++)
                        {
                            float cur = Unsafe.Add(ref src, off + i);
                            if ((cur >= 0.0f && prev < 0.0f) || (cur < 0.0f && prev >= 0.0f)) cnt++;
                            prev = cur;
                        }
                    }
                    Unsafe.Add(ref dst, r) = cnt;
                }
            }
            return result;
        }
        var nonNegative = Ge(rows, 0.0);
        var currentNonNegative = Engine.TensorNarrow(nonNegative, 1, 1, n - 1);
        var previousNonNegative = Engine.TensorNarrow(nonNegative, 1, 0, n - 1);
        Tensor<T> change;
        if (nanIsNegative)
        {
            change = Engine.TensorAbs(Engine.TensorSubtract(currentNonNegative, previousNonNegative));
        }
        else
        {
            var negative = Lt(rows, 0.0);
            var currentNegative = Engine.TensorNarrow(negative, 1, 1, n - 1);
            var previousNegative = Engine.TensorNarrow(negative, 1, 0, n - 1);
            change = Or(And(currentNonNegative, previousNegative), And(currentNegative, previousNonNegative));
        }

        return Engine.ReduceSum(change, new[] { 1 }, false);
    }

    /// <summary><c>Math.Min(1, x)</c> for a scalar (NaN passes through).</summary>
    internal static T MinOne(T x) => NumOps.GreaterThan(x, NumOps.One) ? NumOps.One : x;

    /// <summary><c>Math.Max(0, x)</c> for a scalar (NaN passes through).</summary>
    internal static T MaxZero(T x) => NumOps.LessThan(x, NumOps.Zero) ? NumOps.Zero : x;

    /// <summary><c>Math.Max(a, b)</c> for scalars: NaN if either operand is NaN.</summary>
    internal static T MaxNaN(T a, T b)
    {
        if (NumOps.IsNaN(a)) return a;
        if (NumOps.IsNaN(b)) return b;
        return NumOps.GreaterThan(a, b) ? a : b;
    }

    /// <summary><c>Math.Min(1, Math.Max(0, x))</c> for a scalar (NaN passes through).</summary>
    internal static T ClampUnit(T x) => MinOne(MaxZero(x));

    /// <summary>
    /// The integer finalizer hash the protectors use, <c>x = ((x &gt;&gt; 16) ^ x) * 0x45d9f3b</c> twice,
    /// <c>x = (x &gt;&gt; 16) ^ x</c>, then <c>x &amp; 0x7FFFFFFF</c> (wrapping arithmetic), per element.
    /// </summary>
    internal static Tensor<int> HashInt(Tensor<int> x)
    {
        if (IsDirectCpu() && IsDirectTensor(x))
        {
            int n = x.Length;
            var result = new Tensor<int>(x.Shape.ToArray());
            if (n == 0) return result;
            ref int src = ref MemoryMarshal.GetReference(x.AsSpan());
            ref int dst = ref MemoryMarshal.GetReference(result.AsWritableSpan());
            unchecked
            {
                for (int i = 0; i < n; i++)
                {
                    int v = Unsafe.Add(ref src, i);
                    v = ((v >> 16) ^ v) * 0x45d9f3b;
                    v = ((v >> 16) ^ v) * 0x45d9f3b;
                    v = (v >> 16) ^ v;
                    Unsafe.Add(ref dst, i) = v & 0x7FFFFFFF;
                }
            }
            return result;
        }
        var engine = Engine;
        var shape = x.Shape.ToArray();
        var sixteen = Tensor<int>.CreateDefault(shape, 16);
        x = engine.TensorMultiplyScalar(engine.TensorBitwiseXor(engine.TensorBitwiseRightShift(x, sixteen), x), 0x45d9f3b);
        x = engine.TensorMultiplyScalar(engine.TensorBitwiseXor(engine.TensorBitwiseRightShift(x, sixteen), x), 0x45d9f3b);
        x = engine.TensorBitwiseXor(engine.TensorBitwiseRightShift(x, sixteen), x);
        return engine.TensorBitwiseAnd(x, Tensor<int>.CreateDefault(shape, 0x7FFFFFFF));
    }

    /// <summary>Hash keys <c>row * rowStride + colStart + col</c> as a <c>[rows, cols]</c> grid.</summary>
    internal static Tensor<int> HashKeys(int rows, int rowStride, int colStart, int cols)
    {
        var engine = Engine;
        var grid = new[] { rows, cols };
        var rowPart = engine.Reshape(engine.TensorMultiplyScalar(engine.TensorArange<int>(0, rows, 1), rowStride),
            new[] { rows, 1 });
        var colPart = engine.Reshape(engine.TensorArange<int>(colStart, colStart + cols, 1), new[] { 1, cols });
        return engine.TensorAdd(engine.TensorBroadcastTo(rowPart, grid), engine.TensorBroadcastTo(colPart, grid));
    }

    /// <summary><c>value % modulus</c> of non-negative integers, as <typeparamref name="T"/>.</summary>
    internal static Tensor<T> ModuloAsT(Tensor<int> values, int modulus)
    {
        var remainder = Engine.TensorRemainder(values, Tensor<int>.CreateDefault(values.Shape.ToArray(), modulus));
        return Engine.TensorTake(Range(modulus), remainder);
    }

    /// <summary>
    /// Overlap-add placement of half-overlapping frames (<c>[F, N]</c>, hop <c>N / 2</c>) onto a
    /// signal of <paramref name="length"/> samples: <c>Current</c> holds each frame's first half at
    /// its own position, <c>Previous</c> each frame's second half (which lands on the next frame's
    /// first half). Positions no frame covers are zero.
    /// </summary>
    internal static (Tensor<T> Current, Tensor<T> Previous) HalfOverlapParts(Tensor<T> frames, int length)
    {
        var engine = Engine;
        int count = frames.Shape[0];
        int half = frames.Shape[1] / 2;
        var zeroRow = Tensor<T>.CreateZeros(1, half);
        var first = engine.TensorNarrow(frames, 1, 0, half);
        var second = engine.TensorNarrow(frames, 1, half, half);
        int covered = (count + 1) * half;
        var current = engine.Reshape(engine.TensorConcatenate(new[] { first, zeroRow }, 0), new[] { covered });
        var previous = engine.Reshape(engine.TensorConcatenate(new[] { zeroRow, second }, 0), new[] { covered });
        if (length > covered)
        {
            var tail = Tensor<T>.CreateZeros(length - covered);
            current = engine.TensorConcatenate(new[] { current, tail }, 0);
            previous = engine.TensorConcatenate(new[] { previous, tail }, 0);
        }

        return (current, previous);
    }

    /// <summary>
    /// The floor <see cref="PerturbationOverlapAdd"/> puts under the window-energy sum: just below the smallest sum
    /// <c>w(n)^2 + w(n + N/2)^2</c> a symmetric Hann window reaches at hop N/2 inside the signal (0.4969 at N = 512,
    /// tending to 0.5 as N grows), so it only acts in the partly covered first and last half frame.
    /// </summary>
    internal const double HannHalfOverlapEnergyFloor = 0.49;

    /// <summary>
    /// The full <paramref name="frameSize"/>-point spectrum (<c>[rows, frameSize]</c>, real and imaginary parts) of a
    /// real signal whose only non-zero bins are <c>firstBin .. firstBin + count - 1</c>, given as
    /// <paramref name="bandReal"/> and <paramref name="bandImag"/> (<c>[rows, count]</c>): each bin k gets its
    /// conjugate at <c>frameSize - k</c>, so the inverse DFT is real. Adding to the positive bins alone gives an
    /// inverse whose real part carries only half of the change.
    /// </summary>
    /// <remarks>Requires <c>1 &lt;= firstBin</c> and <c>firstBin + count &lt;= frameSize / 2</c> (DC and Nyquist stay 0).</remarks>
    internal static void HermitianBandSpectrum(Tensor<T> bandReal, Tensor<T> bandImag, int firstBin, int frameSize,
        out Tensor<T> real, out Tensor<T> imag)
    {
        var engine = Engine;
        int rows = bandReal.Shape[0];
        int count = bandReal.Shape[1];
        int middle = frameSize - 2 * (firstBin + count) + 1;
        Tensor<T> Assemble(Tensor<T> band, Tensor<T> mirror) => engine.TensorConcatenate(new[]
        {
            Tensor<T>.CreateZeros(rows, firstBin), band, Tensor<T>.CreateZeros(rows, middle), mirror,
            Tensor<T>.CreateZeros(rows, firstBin - 1)
        }, 1);
        real = Assemble(bandReal, engine.TensorFlip(bandReal, new[] { 1 }));
        imag = Assemble(bandImag, engine.TensorNegate(engine.TensorFlip(bandImag, new[] { 1 })));
    }

    /// <summary>
    /// Weighted overlap-add of per-frame perturbations (<c>[F, N]</c>, hop N/2, already multiplied by the synthesis
    /// window) onto a <paramref name="length"/>-sample signal, divided by the window-energy sum floored at
    /// <see cref="HannHalfOverlapEnergyFloor"/>.
    /// </summary>
    /// <remarks>
    /// Inside the signal this is the standard WOLA synthesis (perturbation / sum of w^2). In the first and last half
    /// frame only one window covers a sample and its energy falls to 0 at the edge; dividing by it there amplified a
    /// perturbation by up to 1 / w(n), a factor of millions at the frame edge, so the floor tapers the perturbation
    /// to 0 there instead.
    /// </remarks>
    internal static Tensor<T> PerturbationOverlapAdd(Tensor<T> weightedFrames, Tensor<T> window, int length)
    {
        var engine = Engine;
        int frames = weightedFrames.Shape[0];
        int frameSize = weightedFrames.Shape[1];
        var windowEnergy = engine.TensorBroadcastTo(
            engine.Reshape(engine.TensorSquare(window), new[] { 1, frameSize }), new[] { frames, frameSize });
        var (current, previous) = HalfOverlapParts(weightedFrames, length);
        var (currentWeight, previousWeight) = HalfOverlapParts(windowEnergy, length);
        var energy = engine.TensorAdd(previousWeight, currentWeight);
        return engine.TensorDivide(engine.TensorAdd(previous, current),
            Where(Lt(energy, HannHalfOverlapEnergyFloor), HannHalfOverlapEnergyFloor, energy));
    }

    /// <summary>
    /// Full complex DFT of each row (last axis): the radix-2 FFT for power-of-two lengths and the
    /// exact DFT (twiddle matrix) otherwise, so non-power-of-two frames are not zero-padded.
    /// </summary>
    internal static void Dft(Tensor<T> rows, out Tensor<T> real, out Tensor<T> imag)
    {
        var engine = Engine;
        int n = rows.Shape[rows.Rank - 1];
        if (n > 0 && (n & (n - 1)) == 0)
        {
            engine.FFT(rows, Tensor<T>.CreateZeros(rows.Shape.ToArray()), out real, out imag);
            return;
        }

        // angle[j, k] = -2 pi ((j * k) mod n) / n, reduced before scaling to keep the argument small.
        var index = Range(n);
        var product = engine.TensorOuter(index, index);
        var reduced = engine.TensorRemainder(product, Full(new[] { n, n }, C(n)));
        var angle = engine.TensorMultiplyScalar(reduced, C(-2.0 * Math.PI / n));
        real = engine.TensorMatMul(rows, engine.TensorCos(angle));
        imag = engine.TensorMatMul(rows, engine.TensorSin(angle));
    }

    /// <summary>
    /// Decodes a vector of character codes into text: each value is rounded half-to-even
    /// (<c>Math.Round</c>) and codes outside <c>[0, 65535]</c> become <c>'?'</c>; a NaN code
    /// follows this runtime's <c>(int)double.NaN</c> conversion, as the scalar decoder did.
    /// </summary>
    internal static string DecodeCharCodes(Vector<T> content)
    {
        if (content.Length == 0) return string.Empty;

        if (IsDirectCpu() && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            int n = content.Length;
            double nanProbe = double.NaN;
            int nanInt = unchecked((int)nanProbe);
            char nanChar = (nanInt >= 0 && nanInt <= 65535) ? (char)nanInt : '?';
            var chars = ArrayPool<char>.Shared.Rent(n);
            try
            {
                if (typeof(T) == typeof(double))
                {
                    ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(content.AsSpan()));
                    for (int i = 0; i < n; i++)
                    {
                        double v = Unsafe.Add(ref src, i);
                        if (double.IsNaN(v)) { chars[i] = nanChar; continue; }
                        double rv = Math.Round(v);
                        chars[i] = (rv >= 0.0 && rv <= 65535.0) ? (char)(int)rv : '?';
                    }
                }
                else
                {
                    ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(content.AsSpan()));
                    for (int i = 0; i < n; i++)
                    {
                        float v = Unsafe.Add(ref src, i);
                        if (float.IsNaN(v)) { chars[i] = nanChar; continue; }
                        double rv = Math.Round(v);
                        chars[i] = (rv >= 0.0 && rv <= 65535.0) ? (char)(int)rv : '?';
                    }
                }
                return new string(chars, 0, n);
            }
            finally
            {
                ArrayPool<char>.Shared.Return(chars);
            }
        }

        var engine = Engine;
        var rounded = engine.TensorRound(AsTensor(content));
        double nan = double.NaN;
        int nanCode = unchecked((int)nan);
        T nanReplacement = C(nanCode is >= 0 and <= 65535 ? nanCode : '?');

        var inRange = And(Ge(rounded, 0.0), Le(rounded, 65535.0));
        var codes = Where(inRange, rounded, (double)'?');

        // Infinity is out of range, but for Half the 65535 bound itself converts to +infinity and lets it through.
        codes = engine.TensorWhere(engine.TensorIsInf(rounded), Full(rounded.Shape.ToArray(), C('?')), codes);
        codes = engine.TensorWhere(engine.TensorIsNan(rounded), Full(rounded.Shape.ToArray(), nanReplacement), codes);

        // Integral codes 0..65535 convert to int exactly (a bucketize against a 0..65534 grid held in T merged
        // boundaries above 2048 for Half and allocated the grid on every call).
        var codePoints = codes.Cast<int>().ToArray();
        return new string(Array.ConvertAll(codePoints, code => (char)code));
    }

    /// <summary>FNV-1a hash of <c>text[start .. start + length)</c> (clipped to the text), as the text detectors use.</summary>
    internal static int HashNgram(string text, int start, int length)
    {
        unchecked
        {
            int hash = (int)2166136261;
            for (int i = start; i < start + length && i < text.Length; i++)
            {
                hash ^= text[i];
                hash *= 16777619;
            }

            return hash;
        }
    }

    /// <summary>
    /// Hashing-trick accumulation into a <paramref name="dim"/>-vector: every hash adds
    /// <paramref name="signed"/> ? (+1 when bit 0x80000 is set, else -1) : +1 at
    /// <c>((hash % dim) + dim) % dim</c>.
    /// </summary>
    internal static Tensor<T> HashedCounts(int dim, IReadOnlyList<int> hashes, bool signed)
    {
        var engine = Engine;
        var counts = Tensor<T>.CreateZeros(dim);
        if (hashes.Count == 0) return counts;

        if (IsDirectCpu() && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            int count = hashes.Count;
            if (typeof(T) == typeof(double))
            {
                ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(counts.AsWritableSpan()));
                for (int i = 0; i < count; i++)
                {
                    int hash = hashes[i];
                    int bucket = ((hash % dim) + dim) % dim;
                    Unsafe.Add(ref dst, bucket) += (signed && (hash & 0x80000) == 0) ? -1.0 : 1.0;
                }
            }
            else
            {
                ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(counts.AsWritableSpan()));
                for (int i = 0; i < count; i++)
                {
                    int hash = hashes[i];
                    int bucket = ((hash % dim) + dim) % dim;
                    Unsafe.Add(ref dst, bucket) += (signed && (hash & 0x80000) == 0) ? -1.0f : 1.0f;
                }
            }
            return counts;
        }

        var buckets = new int[hashes.Count];
        var signBits = new int[hashes.Count];
        for (int i = 0; i < buckets.Length; i++)
        {
            int hash = hashes[i];
            buckets[i] = ((hash % dim) + dim) % dim;
            signBits[i] = signed && (hash & 0x80000) == 0 ? 0 : 1;
        }

        // signBits picks -1 (0) or +1 (1) from a two-entry table.
        var signTable = Engine.TensorArange<T>(-1, 2, 2);
        var deltas = engine.TensorTake(signTable, new Tensor<int>(new[] { signBits.Length }, new Vector<int>(signBits)));
        return engine.TensorIndexAdd(counts, 0, new Tensor<int>(new[] { buckets.Length }, new Vector<int>(buckets)), deltas);
    }

    /// <summary>Hashes of every character n-gram of length <paramref name="n"/>, left to right.</summary>
    internal static List<int> NgramHashes(string text, int n)
    {
        var hashes = new List<int>(Math.Max(0, text.Length - n + 1));
        for (int i = 0; i <= text.Length - n; i++)
            hashes.Add(HashNgram(text, i, n));
        return hashes;
    }

    /// <summary>
    /// <c>v / sqrt(v . v)</c> when that norm exceeds 1e-10, otherwise <paramref name="v"/> unchanged.
    /// </summary>
    internal static Tensor<T> DivideByNorm(Tensor<T> v)
    {
        T norm = NumOps.Sqrt(TensorReductionHelper.SumOfSquares(Engine, v));
        return NumOps.GreaterThan(norm, C(1e-10)) ? Engine.TensorDivideScalar(v, norm) : v;
    }

    /// <summary>
    /// <c>VectorHelper.NormalizeInPlace</c>: scale by <c>1 / sqrt(max(0, v . v))</c> unless that
    /// norm is below 1e-10.
    /// </summary>
    internal static Tensor<T> NormalizeUnlessTiny(Tensor<T> v)
    {
        T norm = NumOps.Sqrt(MaxZero(TensorReductionHelper.SumOfSquares(Engine, v)));
        if (NumOps.LessThan(norm, C(1e-10))) return v;
        return Engine.TensorMultiplyScalar(v, NumOps.Divide(NumOps.One, norm));
    }

    /// <summary>
    /// <c>VectorHelper.CosineSimilarity(query, row)</c> for every row: <c>clamp(dot / sqrt(|q|^2 |r|^2), -1, 1)</c>,
    /// 0 when that denominator is at most 1e-10, converted to <typeparamref name="T"/>.
    /// </summary>
    /// <remarks>
    /// Each similarity is taken by <c>VectorHelper.CosineSimilarity</c>, which pins its reductions to a fixed CPU
    /// engine: routing them through <c>AiDotNetEngine.Current</c> let a GPU engine (enabled process-wide by
    /// <c>AiModelBuilder.BuildAsync</c>) round them differently and flip threshold decisions near the boundary.
    /// </remarks>
    internal static Tensor<T> CosineSimilarities(Vector<T> query, Vector<T>[] rows)
    {
        var similarities = new double[rows.Length];
        for (int i = 0; i < rows.Length; i++)
        {
            similarities[i] = VectorHelper.CosineSimilarity(query, rows[i]);
        }

        return new Tensor<double>(similarities, new[] { rows.Length }).Cast<T>();
    }

    /// <summary>
    /// The lower-cased word tokens of <paramref name="text"/>: split on white space, with punctuation trimmed from both
    /// ends of every token, and empty tokens dropped.
    /// </summary>
    internal static string[] WordTokens(string text)
    {
        var raw = text.ToLowerInvariant().Split((char[]?)null, StringSplitOptions.RemoveEmptyEntries);
        var tokens = new List<string>(raw.Length);
        foreach (var token in raw)
        {
            int start = 0, end = token.Length;
            while (start < end && !char.IsLetterOrDigit(token[start])) start++;
            while (end > start && !char.IsLetterOrDigit(token[end - 1])) end--;
            if (end > start) tokens.Add(token.Substring(start, end - start));
        }

        return tokens.ToArray();
    }

    /// <summary>
    /// For every reference phrase, the largest cosine similarity between its embedding and the embedding of a run of
    /// the same number of consecutive words of the text (0 when the text has fewer words than the phrase).
    /// </summary>
    /// <param name="textWords">The text's tokens, from <see cref="WordTokens"/>.</param>
    /// <param name="phraseWordCounts">The number of tokens of each reference phrase.</param>
    /// <param name="phraseEmbeddings">The embedding of each reference phrase (of its tokens joined by single spaces).</param>
    /// <param name="embed">The embedding the phrases were embedded with.</param>
    /// <remarks>
    /// Comparing the whole text with the centroid of a concept's phrases, as the semantic detectors used to, scores a
    /// single phrase of a k-phrase concept at about 1/sqrt(k), so a detector missed its own reference phrases; and a
    /// short phrase inside a longer text is diluted by everything around it. Each phrase is instead compared with
    /// every same-length window, so a reference phrase found anywhere in the text scores exactly 1.
    /// </remarks>
    internal static double[] MaxWindowSimilarities(string[] textWords, int[] phraseWordCounts,
        Vector<T>[] phraseEmbeddings, Func<string, Vector<T>> embed)
    {
        var best = new double[phraseWordCounts.Length];

        // Phrases grouped by word count: each window of a length is embedded once, compared with every phrase of that
        // length, and dropped, so memory stays at one window embedding however long the text is.
        var phrasesByLength = new Dictionary<int, List<int>>();
        for (int p = 0; p < phraseWordCounts.Length; p++)
        {
            int length = phraseWordCounts[p];
            if (length <= 0 || length > textWords.Length) continue;
            if (!phrasesByLength.TryGetValue(length, out var group))
            {
                group = new List<int>();
                phrasesByLength[length] = group;
            }

            group.Add(p);
        }

        foreach (var entry in phrasesByLength)
        {
            int length = entry.Key;
            var group = entry.Value;
            for (int i = 0; i + length <= textWords.Length; i++)
            {
                var window = embed(string.Join(" ", textWords, i, length));
                foreach (int p in group)
                {
                    double similarity = VectorHelper.CosineSimilarity(window, phraseEmbeddings[p]);
                    if (similarity > best[p]) best[p] = similarity;
                }
            }
        }

        return best;
    }

    /// <summary>Positions (ascending) where <c>values &gt;= threshold</c> (NaN never qualifies).</summary>
    internal static int[] IndicesAtLeast(Tensor<T> values, T threshold)
    {
        var engine = Engine;
        var hit = engine.TensorGreaterEqual(values, Full(values.Shape.ToArray(), threshold));
        return engine.TensorNonzero(hit).ToArray();
    }

    /// <summary>Population mean and variance (two-pass, like the scalar code) of a rank-1 tensor.</summary>
    internal static (T Mean, T Variance) MeanVariance(Tensor<T> x)
    {
        if (IsDirectCpu() && IsDirectTensor(x) && x.Length > 0
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            int n = x.Length;
            if (typeof(T) == typeof(double))
            {
                ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(x.AsSpan()));
                double sum = 0.0;
                for (int i = 0; i < n; i++) sum += Unsafe.Add(ref src, i);
                double meanD = sum / n;
                double sqSum = 0.0;
                for (int i = 0; i < n; i++) { double d = Unsafe.Add(ref src, i) - meanD; sqSum += d * d; }
                double varD = sqSum / n;
                return (Unsafe.As<double, T>(ref meanD), Unsafe.As<double, T>(ref varD));
            }
            else
            {
                ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(x.AsSpan()));
                double sum = 0.0;
                for (int i = 0; i < n; i++) sum += Unsafe.Add(ref src, i);
                float meanF = (float)(sum / n);
                double sqSum = 0.0;
                for (int i = 0; i < n; i++) { double d = Unsafe.Add(ref src, i) - meanF; sqSum += d * d; }
                float varF = (float)(sqSum / n);
                return (Unsafe.As<float, T>(ref meanF), Unsafe.As<float, T>(ref varF));
            }
        }
        T mean = Engine.TensorMean(x);
        var centered = Engine.TensorSubtractScalar(x, mean);
        T variance = Engine.TensorMean(Engine.TensorSquare(centered));
        return (mean, variance);
    }

    /// <summary>
    /// The largest element, scanning as <c>if (v &gt; max) max = v</c> from <c>x[0]</c>:
    /// NaN elements after the first are skipped, a NaN first element stays the result.
    /// </summary>
    internal static T ScanMax(Tensor<T> x)
    {
        if (IsDirectCpu() && IsDirectTensor(x) && x.Length > 0
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            int n = x.Length;
            if (typeof(T) == typeof(double))
            {
                ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(x.AsSpan()));
                double best = Unsafe.Add(ref src, 0);
                if (double.IsNaN(best)) return Unsafe.As<double, T>(ref best);
                for (int i = 1; i < n; i++) { double v = Unsafe.Add(ref src, i); if (v > best) best = v; }
                return Unsafe.As<double, T>(ref best);
            }
            else
            {
                ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(x.AsSpan()));
                float best = Unsafe.Add(ref src, 0);
                if (float.IsNaN(best)) return Unsafe.As<float, T>(ref best);
                for (int i = 1; i < n; i++) { float v = Unsafe.Add(ref src, i); if (v > best) best = v; }
                return Unsafe.As<float, T>(ref best);
            }
        }
        T first = x.GetFlat(0);
        if (NumOps.IsNaN(first)) return first;
        var clean = Engine.TensorWhere(Engine.TensorIsNan(x), Full(x.Shape.ToArray(), first), x);
        return Engine.TensorMaxValue(clean);
    }

    /// <summary>
    /// The smallest element, scanning as <c>if (v &lt; min) min = v</c> from <c>x[0]</c>:
    /// NaN elements after the first are skipped, a NaN first element stays the result.
    /// </summary>
    internal static T ScanMin(Tensor<T> x)
    {
        if (IsDirectCpu() && IsDirectTensor(x) && x.Length > 0
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            int n = x.Length;
            if (typeof(T) == typeof(double))
            {
                ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(x.AsSpan()));
                double best = Unsafe.Add(ref src, 0);
                if (double.IsNaN(best)) return Unsafe.As<double, T>(ref best);
                for (int i = 1; i < n; i++) { double v = Unsafe.Add(ref src, i); if (v < best) best = v; }
                return Unsafe.As<double, T>(ref best);
            }
            else
            {
                ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(x.AsSpan()));
                float best = Unsafe.Add(ref src, 0);
                if (float.IsNaN(best)) return Unsafe.As<float, T>(ref best);
                for (int i = 1; i < n; i++) { float v = Unsafe.Add(ref src, i); if (v < best) best = v; }
                return Unsafe.As<float, T>(ref best);
            }
        }
        T first = x.GetFlat(0);
        if (NumOps.IsNaN(first)) return first;
        var clean = Engine.TensorWhere(Engine.TensorIsNan(x), Full(x.Shape.ToArray(), first), x);
        return Engine.TensorMinValue(clean);
    }
}
