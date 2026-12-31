using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;

namespace AiDotNet.Clustering.DistanceMetrics;

/// <summary>
/// Computes Cosine distance between vectors.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// Cosine distance measures the angle between two vectors, ignoring their magnitudes.
/// It's derived from cosine similarity: distance = 1 - similarity.
/// </para>
/// <para>
/// Formula: d(a, b) = 1 - (a · b) / (||a|| × ||b||)
/// where a · b is the dot product and ||x|| is the L2 norm.
/// </para>
/// <para><b>For Beginners:</b> Cosine distance measures how different the "direction"
/// of two vectors is, ignoring how long they are.
///
/// Example: Vectors [1, 0] and [0, 1] are perpendicular (90°), so their cosine
/// similarity is 0 and distance is 1. Vectors [1, 2] and [2, 4] point in the
/// same direction, so their distance is 0.
///
/// Best for:
/// - Text documents (TF-IDF vectors)
/// - Any data where magnitude doesn't matter, only direction
/// - Sparse high-dimensional data
/// </para>
/// </remarks>
[ComponentType(ComponentType.Evaluator)]
[PipelineStage(PipelineStage.Evaluation)]
public class CosineDistance<T> : DistanceMetricBase<T>
{
    private const double CosineEpsilon = 1e-10;

    /// <inheritdoc />
    public override string Name => "Cosine";

    /// <inheritdoc />
    public override T Compute(Vector<T> a, Vector<T> b)
    {
        if (a.Length != b.Length)
        {
            throw new ArgumentException(
                $"Vectors must have the same length. Got {a.Length} and {b.Length}.");
        }

        if (typeof(T) == typeof(double))
        {
            double dist = 1.0 - ComputeSimilarityDouble(a.AsSpan(), b.AsSpan());
            return Unsafe.As<double, T>(ref dist);
        }

        if (typeof(T) == typeof(float))
        {
            float dist = (float)(1.0 - ComputeSimilarityFloat(a.AsSpan(), b.AsSpan()));
            return Unsafe.As<float, T>(ref dist);
        }

        // Distance = 1 - similarity
        double similarity = VectorHelper.CosineSimilarity(a, b);
        return NumOps.FromDouble(1.0 - similarity);
    }

    /// <summary>
    /// Computes cosine similarity (1 - distance).
    /// </summary>
    /// <param name="a">The first vector.</param>
    /// <param name="b">The second vector.</param>
    /// <returns>The cosine similarity in range [-1, 1].</returns>
    public T ComputeSimilarity(Vector<T> a, Vector<T> b)
    {
        if (a.Length != b.Length)
        {
            throw new ArgumentException(
                $"Vectors must have the same length. Got {a.Length} and {b.Length}.");
        }

        if (typeof(T) == typeof(double))
        {
            double sim = ComputeSimilarityDouble(a.AsSpan(), b.AsSpan());
            return Unsafe.As<double, T>(ref sim);
        }

        if (typeof(T) == typeof(float))
        {
            float sim = (float)ComputeSimilarityFloat(a.AsSpan(), b.AsSpan());
            return Unsafe.As<float, T>(ref sim);
        }

        T distance = Compute(a, b);
        return NumOps.Subtract(NumOps.One, distance);
    }

    internal static double ComputeSimilarityDouble(ReadOnlySpan<T> a, ReadOnlySpan<T> b)
    {
        int n = a.Length;
        if (n == 0) return 0.0;

        ref double ra = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(a));
        ref double rb = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(b));
        int i = 0;
        double dot = 0.0, normA = 0.0, normB = 0.0;

        int width = System.Numerics.Vector<double>.Count;
        if (System.Numerics.Vector.IsHardwareAccelerated && n >= width)
        {
            var vDot = System.Numerics.Vector<double>.Zero;
            var vNormA = System.Numerics.Vector<double>.Zero;
            var vNormB = System.Numerics.Vector<double>.Zero;
            int limit = n - width;
            for (; i <= limit; i += width)
            {
                var va = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref ra, i)));
                var vb = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref rb, i)));
                vDot += va * vb;
                vNormA += va * va;
                vNormB += vb * vb;
            }
            for (int j = 0; j < width; j++)
            {
                dot += vDot[j];
                normA += vNormA[j];
                normB += vNormB[j];
            }
        }

        for (; i < n; i++)
        {
            double xa = Unsafe.Add(ref ra, i);
            double xb = Unsafe.Add(ref rb, i);
            dot += xa * xb;
            normA += xa * xa;
            normB += xb * xb;
        }

        double denom = Math.Sqrt(normA * normB);
        return denom > CosineEpsilon ? Math.Max(-1.0, Math.Min(1.0, dot / denom)) : 0.0;
    }

    internal static double ComputeSimilarityFloat(ReadOnlySpan<T> a, ReadOnlySpan<T> b)
    {
        int n = a.Length;
        if (n == 0) return 0.0;

        ref float ra = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(a));
        ref float rb = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(b));
        int i = 0;
        double dot = 0.0, normA = 0.0, normB = 0.0;

        int width = System.Numerics.Vector<float>.Count;
        if (System.Numerics.Vector.IsHardwareAccelerated && n >= width)
        {
            var vDot = System.Numerics.Vector<float>.Zero;
            var vNormA = System.Numerics.Vector<float>.Zero;
            var vNormB = System.Numerics.Vector<float>.Zero;
            int limit = n - width;
            for (; i <= limit; i += width)
            {
                var va = Unsafe.ReadUnaligned<System.Numerics.Vector<float>>(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref ra, i)));
                var vb = Unsafe.ReadUnaligned<System.Numerics.Vector<float>>(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref rb, i)));
                vDot += va * vb;
                vNormA += va * va;
                vNormB += vb * vb;
            }
            for (int j = 0; j < width; j++)
            {
                dot += vDot[j];
                normA += vNormA[j];
                normB += vNormB[j];
            }
        }

        for (; i < n; i++)
        {
            double xa = Unsafe.Add(ref ra, i);
            double xb = Unsafe.Add(ref rb, i);
            dot += xa * xb;
            normA += xa * xa;
            normB += xb * xb;
        }

        double denom = Math.Sqrt(normA * normB);
        return denom > CosineEpsilon ? Math.Max(-1.0, Math.Min(1.0, dot / denom)) : 0.0;
    }
}
