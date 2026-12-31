using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Compilation;

namespace AiDotNet.Helpers;

/// <summary>
/// Provides helper methods for creating and manipulating vectors used in AI and machine learning operations.
/// </summary>
/// <remarks>
/// <b>For Beginners:</b> In AI and machine learning, a vector is simply a list of numbers arranged in a specific order.
/// Think of it as a one-dimensional array or a single column/row of data. Vectors are used to represent:
/// - Features of a single data point (like height, weight, age of a person)
/// - Target values we want to predict
/// - Weights in a trained model
/// - Intermediate calculations during model training
///
/// This helper class provides convenient methods to work with vectors in your AI applications.
/// </remarks>
public static class VectorHelper
{
    /// <summary>
    /// Creates a new vector with the specified size.
    /// </summary>
    /// <typeparam name="T">The numeric type of the vector elements (e.g., double, float).</typeparam>
    /// <param name="size">The number of elements in the vector.</param>
    /// <returns>A new vector initialized with default values.</returns>
    public static Vector<T> CreateVector<T>(int size)
    {
        return new Vector<T>(size);
    }

    /// <summary>
    /// Computes the L2 (Euclidean) norm of a vector using hardware-accelerated operations.
    /// </summary>
    /// <typeparam name="T">The numeric type of the vector elements.</typeparam>
    /// <param name="vector">The input vector.</param>
    /// <returns>The L2 norm (square root of sum of squares).</returns>
    public static T L2Norm<T>(Vector<T> vector)
    {
        if (UseDirectCpuLoops<T>())
        {
            if (typeof(T) == typeof(double))
            {
                var span = vector.AsSpan();
                double norm = Math.Sqrt(Math.Max(0.0, DotProductDouble(span, span)));
                return Unsafe.As<double, T>(ref norm);
            }

            if (typeof(T) == typeof(float))
            {
                var span = vector.AsSpan();
                float norm = (float)Math.Sqrt(Math.Max(0.0f, DotProductFloat(span, span)));
                return Unsafe.As<float, T>(ref norm);
            }
        }

        var numOps = MathHelper.GetNumericOperations<T>();
        return numOps.FromDouble(Math.Sqrt(
            Math.Max(0, numOps.ToDouble(AiDotNetEngine.Current.DotProduct(vector, vector)))));
    }

    /// <summary>
    /// Returns a new unit-length vector in the same direction as the input.
    /// If the input vector has near-zero norm, a clone of the original is returned.
    /// </summary>
    /// <typeparam name="T">The numeric type of the vector elements.</typeparam>
    /// <param name="vector">The input vector to normalize.</param>
    /// <param name="epsilon">Minimum norm threshold below which the vector is not normalized. Default: 1e-10.</param>
    /// <returns>A new normalized vector, or a clone if the norm is below epsilon.</returns>
    public static Vector<T> Normalize<T>(Vector<T> vector, double epsilon = 1e-10)
    {
        if (UseDirectCpuLoops<T>())
        {
            if (typeof(T) == typeof(double))
            {
                var span = vector.AsSpan();
                double normD = Math.Sqrt(Math.Max(0.0, DotProductDouble(span, span)));
                if (normD < epsilon)
                {
                    return vector.Clone();
                }

                var result = new Vector<T>(span.Length);
                ScaleCopyDouble(span, result.AsWritableSpan(), 1.0 / normD);
                return result;
            }

            if (typeof(T) == typeof(float))
            {
                var span = vector.AsSpan();
                double normF = Math.Sqrt(Math.Max(0.0, DotProductFloat(span, span)));
                if (normF < epsilon)
                {
                    return vector.Clone();
                }

                var result = new Vector<T>(span.Length);
                ScaleCopyFloat(span, result.AsWritableSpan(), (float)(1.0 / normF));
                return result;
            }
        }

        var numOps = MathHelper.GetNumericOperations<T>();
        double norm = Math.Sqrt(Math.Max(0,
            numOps.ToDouble(AiDotNetEngine.Current.DotProduct(vector, vector))));

        if (norm < epsilon)
        {
            return vector.Clone();
        }

        return AiDotNetEngine.Current.Multiply(vector, numOps.FromDouble(1.0 / norm));
    }

    /// <summary>
    /// Normalizes a vector in place, modifying the original vector to have unit length.
    /// If the norm is below epsilon, the vector is left unchanged.
    /// </summary>
    /// <typeparam name="T">The numeric type of the vector elements.</typeparam>
    /// <param name="vector">The vector to normalize in place.</param>
    /// <param name="epsilon">Minimum norm threshold. Default: 1e-10.</param>
    public static void NormalizeInPlace<T>(Vector<T> vector, double epsilon = 1e-10)
    {
        if (UseDirectCpuLoops<T>())
        {
            if (typeof(T) == typeof(double))
            {
                var span = vector.AsWritableSpan();
                double normD = Math.Sqrt(Math.Max(0.0, DotProductDouble<T>(span, span)));
                if (normD < epsilon) return;
                ScaleInPlaceDouble(span, 1.0 / normD);
                return;
            }

            if (typeof(T) == typeof(float))
            {
                var span = vector.AsWritableSpan();
                double normF = Math.Sqrt(Math.Max(0.0, DotProductFloat<T>(span, span)));
                if (normF < epsilon) return;
                ScaleInPlaceFloat(span, (float)(1.0 / normF));
                return;
            }
        }

        var numOps = MathHelper.GetNumericOperations<T>();
        double norm = Math.Sqrt(Math.Max(0,
            numOps.ToDouble(AiDotNetEngine.Current.DotProduct(vector, vector))));

        if (norm < epsilon) return;

        var normalized = AiDotNetEngine.Current.Multiply(vector, numOps.FromDouble(1.0 / norm));
        normalized.AsSpan().CopyTo(vector.AsWritableSpan());
    }

    /// <summary>
    /// Stable CPU engine used for similarity reductions so the result does not
    /// depend on whichever engine is globally active. See
    /// <see cref="CosineSimilarity{T}"/> for why this matters.
    /// </summary>
    private static readonly AiDotNet.Tensors.Engines.CpuEngine _cosineEngine =
        new AiDotNet.Tensors.Engines.CpuEngine();

    /// <summary>
    /// Computes the cosine similarity between two vectors, returning a value in [-1, 1].
    /// </summary>
    /// <typeparam name="T">The numeric type of the vector elements.</typeparam>
    /// <param name="a">First vector.</param>
    /// <param name="b">Second vector.</param>
    /// <param name="epsilon">Minimum denominator threshold. Default: 1e-10.</param>
    /// <returns>Cosine similarity in [-1, 1]. Returns 0 if either vector has near-zero norm.</returns>
    /// <remarks>
    /// The dot products run on a fixed CPU engine, NOT <c>AiDotNetEngine.Current</c>.
    /// Routing through the mutable global engine made the result depend on whichever
    /// engine happened to be active: <c>AiModelBuilder.BuildAsync</c> auto-enables the
    /// Direct GPU engine, and the GPU's differently-rounded floating-point reduction
    /// changed cosine similarities process-wide. That non-determinism flipped
    /// borderline threshold comparisons in safety detectors — e.g.
    /// <c>SemanticJailbreakDetector</c> (and the ensemble it feeds) stopped flagging
    /// jailbreak strings after ANY build, process-wide, including freshly created
    /// pipelines. A similarity primitive must be deterministic regardless of global
    /// engine state. Pinning to the CPU engine (rather than a naive scalar loop)
    /// preserves the exact accelerated-reduction values callers were validated
    /// against, so only the source of non-determinism is removed.
    /// </remarks>
    public static double CosineSimilarity<T>(Vector<T> a, Vector<T> b, double epsilon = 1e-10)
    {
        if (a is null) throw new ArgumentNullException(nameof(a));
        if (b is null) throw new ArgumentNullException(nameof(b));
        if (a.Length != b.Length)
            throw new ArgumentException(
                $"Vectors must have equal length for cosine similarity; got {a.Length} and {b.Length}.");

        var numOps = MathHelper.GetNumericOperations<T>();

        double dot = numOps.ToDouble(_cosineEngine.DotProduct(a, b));
        double normA = numOps.ToDouble(_cosineEngine.DotProduct(a, a));
        double normB = numOps.ToDouble(_cosineEngine.DotProduct(b, b));

        double denom = Math.Sqrt(normA * normB);
        return denom > epsilon ? Math.Max(-1.0, Math.Min(1.0, dot / denom)) : 0;
    }

    /// <summary>
    /// Computes the dot product of two vectors using hardware-accelerated operations.
    /// </summary>
    /// <typeparam name="T">The numeric type of the vector elements.</typeparam>
    /// <param name="a">First vector.</param>
    /// <param name="b">Second vector.</param>
    /// <returns>The dot product as type T.</returns>
    public static T DotProduct<T>(Vector<T> a, Vector<T> b)
    {
        if (a is null) throw new ArgumentNullException(nameof(a));
        if (b is null) throw new ArgumentNullException(nameof(b));
        if (a.Length == b.Length && UseDirectCpuLoops<T>())
        {
            if (typeof(T) == typeof(double))
            {
                double dot = DotProductDouble(a.AsSpan(), b.AsSpan());
                return Unsafe.As<double, T>(ref dot);
            }

            if (typeof(T) == typeof(float))
            {
                float dot = DotProductFloat(a.AsSpan(), b.AsSpan());
                return Unsafe.As<float, T>(ref dot);
            }
        }

        return AiDotNetEngine.Current.DotProduct(a, b);
    }

    /// <summary>
    /// Computes the Euclidean distance between two vectors using hardware-accelerated operations.
    /// </summary>
    /// <typeparam name="T">The numeric type of the vector elements.</typeparam>
    /// <param name="a">First vector.</param>
    /// <param name="b">Second vector.</param>
    /// <returns>The Euclidean distance as type T.</returns>
    public static T EuclideanDistance<T>(Vector<T> a, Vector<T> b)
    {
        // Direct sum-of-squares loop — every site this helper is called from
        // (clustering distance computations, K-means EM, kNN feature
        // selection, RAG vector similarity) iterates over many small
        // vectors per call. Routing those through engine.Subtract +
        // engine.DotProduct dispatches to GPU when the global engine has
        // been switched to a GPU backend (via AiDotNetEngine
        // .AutoDetectAndConfigureGpu, which AiModelBuilder calls during
        // BuildAsync) — for small d the per-call dispatch overhead and
        // tiny-buffer round-trip cost dominate the math, and GPU-path
        // numerics surfaced as the all-same-cluster regression in
        // issue #1224 Cluster B (KMeans through AiModelBuilder produced
        // ARI=0). Computing the dot product inline keeps the math on
        // CPU FP64 regardless of engine state, which is what every
        // distance-metric call in this codebase actually wants.
        if (a is null) throw new ArgumentNullException(nameof(a));
        if (b is null) throw new ArgumentNullException(nameof(b));
        if (a.Length != b.Length)
            throw new ArgumentException($"Vectors must have the same length. Got {a.Length} and {b.Length}.", nameof(b));

        if (typeof(T) == typeof(double))
        {
            double dist = EuclideanDouble(a.AsSpan(), b.AsSpan());
            return Unsafe.As<double, T>(ref dist);
        }

        if (typeof(T) == typeof(float))
        {
            float dist = (float)EuclideanFloat(a.AsSpan(), b.AsSpan());
            return Unsafe.As<float, T>(ref dist);
        }

        var numOps = MathHelper.GetNumericOperations<T>();
        var diff = _cosineEngine.Subtract(a, b);
        return numOps.Sqrt(_cosineEngine.DotProduct(diff, diff));
    }

    /// <summary>
    /// Computes the Manhattan (L1) distance between two vectors using hardware-accelerated operations.
    /// </summary>
    /// <typeparam name="T">The numeric type of the vector elements.</typeparam>
    /// <param name="a">First vector.</param>
    /// <param name="b">Second vector.</param>
    /// <returns>The Manhattan distance as type T.</returns>
    public static T ManhattanDistance<T>(Vector<T> a, Vector<T> b)
    {
        if (a is null) throw new ArgumentNullException(nameof(a));
        if (b is null) throw new ArgumentNullException(nameof(b));
        if (a.Length == b.Length && UseDirectCpuLoops<T>())
        {
            if (typeof(T) == typeof(double))
            {
                double dist = ManhattanDouble(a.AsSpan(), b.AsSpan());
                return Unsafe.As<double, T>(ref dist);
            }

            if (typeof(T) == typeof(float))
            {
                float dist = (float)ManhattanFloat(a.AsSpan(), b.AsSpan());
                return Unsafe.As<float, T>(ref dist);
            }
        }

        var engine = AiDotNetEngine.Current;
        var diff = engine.Subtract(a, b);
        var absDiff = engine.Abs(diff);
        return engine.Sum(absDiff);
    }

    /// <summary>
    /// Whether the direct float/double loops may stand in for the configured engine: only the exact CPU engine
    /// (a GPU engine derived from it keeps its own dispatch), outside graph capture and with no tape recording.
    /// </summary>
    private static bool UseDirectCpuLoops<T>()
        => AiDotNetEngine.Current.GetType() == typeof(CpuEngine) && !GraphMode.IsActive && GradientTape<T>.Current is null;

    private static double DotProductDouble<T>(ReadOnlySpan<T> a, ReadOnlySpan<T> b)
    {
        int n = a.Length;
        ref double ra = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(a));
        ref double rb = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(b));
        int i = 0;
        double sum = 0.0;
        int vecLen = System.Numerics.Vector<double>.Count;
        if (System.Numerics.Vector.IsHardwareAccelerated && n >= vecLen)
        {
            var acc0 = System.Numerics.Vector<double>.Zero;
            var acc1 = System.Numerics.Vector<double>.Zero;
            int step2 = vecLen * 2;
            int limit2 = n - step2 + 1;
            for (; i < limit2; i += step2)
            {
                var va0 = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref ra, i)));
                var vb0 = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref rb, i)));
                var va1 = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref ra, i + vecLen)));
                var vb1 = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref rb, i + vecLen)));
                acc0 += va0 * vb0;
                acc1 += va1 * vb1;
            }

            acc0 += acc1;
            int limit = n - vecLen + 1;
            for (; i < limit; i += vecLen)
            {
                var va = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref ra, i)));
                var vb = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref rb, i)));
                acc0 += va * vb;
            }

            sum = System.Numerics.Vector.Dot(acc0, System.Numerics.Vector<double>.One);
        }

        for (; i < n; i++)
        {
            sum += Unsafe.Add(ref ra, i) * Unsafe.Add(ref rb, i);
        }

        return sum;
    }

    private static float DotProductFloat<T>(ReadOnlySpan<T> a, ReadOnlySpan<T> b)
    {
        int n = a.Length;
        ref float ra = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(a));
        ref float rb = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(b));
        int i = 0;
        float sum = 0.0f;
        int vecLen = System.Numerics.Vector<float>.Count;
        if (System.Numerics.Vector.IsHardwareAccelerated && n >= vecLen)
        {
            var acc0 = System.Numerics.Vector<float>.Zero;
            var acc1 = System.Numerics.Vector<float>.Zero;
            int step2 = vecLen * 2;
            int limit2 = n - step2 + 1;
            for (; i < limit2; i += step2)
            {
                var va0 = Unsafe.ReadUnaligned<System.Numerics.Vector<float>>(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref ra, i)));
                var vb0 = Unsafe.ReadUnaligned<System.Numerics.Vector<float>>(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref rb, i)));
                var va1 = Unsafe.ReadUnaligned<System.Numerics.Vector<float>>(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref ra, i + vecLen)));
                var vb1 = Unsafe.ReadUnaligned<System.Numerics.Vector<float>>(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref rb, i + vecLen)));
                acc0 += va0 * vb0;
                acc1 += va1 * vb1;
            }

            acc0 += acc1;
            int limit = n - vecLen + 1;
            for (; i < limit; i += vecLen)
            {
                var va = Unsafe.ReadUnaligned<System.Numerics.Vector<float>>(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref ra, i)));
                var vb = Unsafe.ReadUnaligned<System.Numerics.Vector<float>>(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref rb, i)));
                acc0 += va * vb;
            }

            sum = System.Numerics.Vector.Dot(acc0, System.Numerics.Vector<float>.One);
        }

        for (; i < n; i++)
        {
            sum += Unsafe.Add(ref ra, i) * Unsafe.Add(ref rb, i);
        }

        return sum;
    }

    private static void ScaleCopyDouble<T>(ReadOnlySpan<T> src, Span<T> dst, double scale)
    {
        int n = src.Length;
        ref double rs = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(src));
        ref double rd = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dst));
        int i = 0;
        int vecLen = System.Numerics.Vector<double>.Count;
        if (System.Numerics.Vector.IsHardwareAccelerated && n >= vecLen)
        {
            var vScale = new System.Numerics.Vector<double>(scale);
            int limit = n - vecLen + 1;
            for (; i < limit; i += vecLen)
            {
                var vs = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref rs, i)));
                Unsafe.WriteUnaligned(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref rd, i)), vs * vScale);
            }
        }

        for (; i < n; i++)
        {
            Unsafe.Add(ref rd, i) = Unsafe.Add(ref rs, i) * scale;
        }
    }

    private static void ScaleCopyFloat<T>(ReadOnlySpan<T> src, Span<T> dst, float scale)
    {
        int n = src.Length;
        ref float rs = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(src));
        ref float rd = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dst));
        int i = 0;
        int vecLen = System.Numerics.Vector<float>.Count;
        if (System.Numerics.Vector.IsHardwareAccelerated && n >= vecLen)
        {
            var vScale = new System.Numerics.Vector<float>(scale);
            int limit = n - vecLen + 1;
            for (; i < limit; i += vecLen)
            {
                var vs = Unsafe.ReadUnaligned<System.Numerics.Vector<float>>(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref rs, i)));
                Unsafe.WriteUnaligned(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref rd, i)), vs * vScale);
            }
        }

        for (; i < n; i++)
        {
            Unsafe.Add(ref rd, i) = Unsafe.Add(ref rs, i) * scale;
        }
    }

    private static void ScaleInPlaceDouble<T>(Span<T> span, double scale)
    {
        int n = span.Length;
        ref double r = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(span));
        int i = 0;
        int vecLen = System.Numerics.Vector<double>.Count;
        if (System.Numerics.Vector.IsHardwareAccelerated && n >= vecLen)
        {
            var vScale = new System.Numerics.Vector<double>(scale);
            int limit = n - vecLen + 1;
            for (; i < limit; i += vecLen)
            {
                ref byte p = ref Unsafe.As<double, byte>(ref Unsafe.Add(ref r, i));
                Unsafe.WriteUnaligned(ref p, Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref p) * vScale);
            }
        }

        for (; i < n; i++)
        {
            Unsafe.Add(ref r, i) *= scale;
        }
    }

    private static void ScaleInPlaceFloat<T>(Span<T> span, float scale)
    {
        int n = span.Length;
        ref float r = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(span));
        int i = 0;
        int vecLen = System.Numerics.Vector<float>.Count;
        if (System.Numerics.Vector.IsHardwareAccelerated && n >= vecLen)
        {
            var vScale = new System.Numerics.Vector<float>(scale);
            int limit = n - vecLen + 1;
            for (; i < limit; i += vecLen)
            {
                ref byte p = ref Unsafe.As<float, byte>(ref Unsafe.Add(ref r, i));
                Unsafe.WriteUnaligned(ref p, Unsafe.ReadUnaligned<System.Numerics.Vector<float>>(ref p) * vScale);
            }
        }

        for (; i < n; i++)
        {
            Unsafe.Add(ref r, i) *= scale;
        }
    }

    private static double EuclideanDouble<T>(ReadOnlySpan<T> a, ReadOnlySpan<T> b)
    {
        int n = a.Length;
        ref double ra = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(a));
        ref double rb = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(b));
        int i = 0;
        double sum = 0.0;
        int vecLen = System.Numerics.Vector<double>.Count;
        if (System.Numerics.Vector.IsHardwareAccelerated && n >= vecLen)
        {
            var acc0 = System.Numerics.Vector<double>.Zero;
            var acc1 = System.Numerics.Vector<double>.Zero;
            int step2 = vecLen * 2;
            int limit2 = n - step2 + 1;
            for (; i < limit2; i += step2)
            {
                var d0 = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref ra, i)))
                       - Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref rb, i)));
                var d1 = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref ra, i + vecLen)))
                       - Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref rb, i + vecLen)));
                acc0 += d0 * d0;
                acc1 += d1 * d1;
            }

            acc0 += acc1;
            int limit = n - vecLen + 1;
            for (; i < limit; i += vecLen)
            {
                var d = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref ra, i)))
                      - Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref rb, i)));
                acc0 += d * d;
            }

            sum = System.Numerics.Vector.Dot(acc0, System.Numerics.Vector<double>.One);
        }

        for (; i < n; i++)
        {
            double d = Unsafe.Add(ref ra, i) - Unsafe.Add(ref rb, i);
            sum += d * d;
        }

        return Math.Sqrt(sum);
    }

    private static double EuclideanFloat<T>(ReadOnlySpan<T> a, ReadOnlySpan<T> b)
    {
        int n = a.Length;
        ref float ra = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(a));
        ref float rb = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(b));
        double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
        int i = 0;
        int limit = n - 3;
        for (; i < limit; i += 4)
        {
            double d0 = (double)Unsafe.Add(ref ra, i) - Unsafe.Add(ref rb, i);
            double d1 = (double)Unsafe.Add(ref ra, i + 1) - Unsafe.Add(ref rb, i + 1);
            double d2 = (double)Unsafe.Add(ref ra, i + 2) - Unsafe.Add(ref rb, i + 2);
            double d3 = (double)Unsafe.Add(ref ra, i + 3) - Unsafe.Add(ref rb, i + 3);
            s0 += d0 * d0;
            s1 += d1 * d1;
            s2 += d2 * d2;
            s3 += d3 * d3;
        }

        for (; i < n; i++)
        {
            double d = (double)Unsafe.Add(ref ra, i) - Unsafe.Add(ref rb, i);
            s0 += d * d;
        }

        return Math.Sqrt((s0 + s1) + (s2 + s3));
    }

    private static double ManhattanDouble<T>(ReadOnlySpan<T> a, ReadOnlySpan<T> b)
    {
        int n = a.Length;
        ref double ra = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(a));
        ref double rb = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(b));
        int i = 0;
        double sum = 0.0;
        int vecLen = System.Numerics.Vector<double>.Count;
        if (System.Numerics.Vector.IsHardwareAccelerated && n >= vecLen)
        {
            var acc0 = System.Numerics.Vector<double>.Zero;
            var acc1 = System.Numerics.Vector<double>.Zero;
            int step2 = vecLen * 2;
            int limit2 = n - step2 + 1;
            for (; i < limit2; i += step2)
            {
                var d0 = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref ra, i)))
                       - Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref rb, i)));
                var d1 = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref ra, i + vecLen)))
                       - Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref rb, i + vecLen)));
                acc0 += System.Numerics.Vector.Abs(d0);
                acc1 += System.Numerics.Vector.Abs(d1);
            }

            acc0 += acc1;
            int limit = n - vecLen + 1;
            for (; i < limit; i += vecLen)
            {
                var d = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref ra, i)))
                      - Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref rb, i)));
                acc0 += System.Numerics.Vector.Abs(d);
            }

            sum = System.Numerics.Vector.Dot(acc0, System.Numerics.Vector<double>.One);
        }

        for (; i < n; i++)
        {
            sum += Math.Abs(Unsafe.Add(ref ra, i) - Unsafe.Add(ref rb, i));
        }

        return sum;
    }

    private static double ManhattanFloat<T>(ReadOnlySpan<T> a, ReadOnlySpan<T> b)
    {
        int n = a.Length;
        ref float ra = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(a));
        ref float rb = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(b));
        double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
        int i = 0;
        int limit = n - 3;
        for (; i < limit; i += 4)
        {
            s0 += Math.Abs((double)Unsafe.Add(ref ra, i) - Unsafe.Add(ref rb, i));
            s1 += Math.Abs((double)Unsafe.Add(ref ra, i + 1) - Unsafe.Add(ref rb, i + 1));
            s2 += Math.Abs((double)Unsafe.Add(ref ra, i + 2) - Unsafe.Add(ref rb, i + 2));
            s3 += Math.Abs((double)Unsafe.Add(ref ra, i + 3) - Unsafe.Add(ref rb, i + 3));
        }

        for (; i < n; i++)
        {
            s0 += Math.Abs((double)Unsafe.Add(ref ra, i) - Unsafe.Add(ref rb, i));
        }

        return (s0 + s1) + (s2 + s3);
    }
}
