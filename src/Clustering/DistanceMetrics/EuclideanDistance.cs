using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using AiDotNet.Attributes;
using AiDotNet.Clustering.Base;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Compilation;

namespace AiDotNet.Clustering.DistanceMetrics;

/// <summary>
/// Computes Euclidean (L2) distance between vectors.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// Euclidean distance is the straight-line distance between two points in Euclidean space.
/// It is the most commonly used distance metric for clustering.
/// </para>
/// <para>
/// Formula: d(a, b) = sqrt(sum((a[i] - b[i])^2))
/// </para>
/// <para><b>For Beginners:</b> Euclidean distance is what you'd measure with a ruler
/// in a straight line between two points. It's the "as the crow flies" distance.
///
/// Example: The distance between points (0, 0) and (3, 4) is 5
/// (using the Pythagorean theorem: sqrt(3² + 4²) = sqrt(9 + 16) = sqrt(25) = 5)
/// </para>
/// </remarks>
[ComponentType(ComponentType.Evaluator)]
[PipelineStage(PipelineStage.Evaluation)]
public class EuclideanDistance<T> : DistanceMetricBase<T>
{
    /// <inheritdoc />
    public override string Name => "Euclidean";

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
            double dist = Math.Sqrt(ComputeSquaredDouble(a.AsSpan(), b.AsSpan()));
            return Unsafe.As<double, T>(ref dist);
        }

        if (typeof(T) == typeof(float))
        {
            float dist = (float)Math.Sqrt(ComputeSquaredFloat(a.AsSpan(), b.AsSpan()));
            return Unsafe.As<float, T>(ref dist);
        }

        return VectorHelper.EuclideanDistance(a, b);
    }

    /// <summary>
    /// Computes the squared Euclidean distance (avoids square root for efficiency).
    /// </summary>
    /// <param name="a">The first vector.</param>
    /// <param name="b">The second vector.</param>
    /// <returns>The squared Euclidean distance.</returns>
    /// <remarks>
    /// <para>
    /// Use this when you only need to compare distances, as it avoids the expensive
    /// square root operation. The relative ordering is preserved.
    /// </para>
    /// </remarks>
    public T ComputeSquared(Vector<T> a, Vector<T> b)
    {
        if (a.Length != b.Length)
        {
            throw new ArgumentException(
                $"Vectors must have the same length. Got {a.Length} and {b.Length}.");
        }

        if (Engine.GetType() == typeof(CpuEngine) && !GraphMode.IsActive && GradientTape<T>.Current is null)
        {
            if (typeof(T) == typeof(double))
            {
                double sq = ComputeSquaredDouble(a.AsSpan(), b.AsSpan());
                return Unsafe.As<double, T>(ref sq);
            }

            if (typeof(T) == typeof(float))
            {
                float sq = (float)ComputeSquaredFloat(a.AsSpan(), b.AsSpan());
                return Unsafe.As<float, T>(ref sq);
            }
        }

        var diff = Engine.Subtract(a, b);
        return Engine.DotProduct(diff, diff);
    }

    internal static double ComputeSquaredDouble(ReadOnlySpan<T> a, ReadOnlySpan<T> b)
    {
        int n = a.Length;
        if (n == 0) return 0.0;

        ref double ra = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(a));
        ref double rb = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(b));
        int i = 0;
        double sum = 0.0;

        int width = System.Numerics.Vector<double>.Count;
        if (System.Numerics.Vector.IsHardwareAccelerated && n >= width)
        {
            var vSum = System.Numerics.Vector<double>.Zero;
            int limit = n - width;
            for (; i <= limit; i += width)
            {
                var va = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref ra, i)));
                var vb = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref rb, i)));
                var vd = va - vb;
                vSum += vd * vd;
            }
            for (int j = 0; j < width; j++)
            {
                sum += vSum[j];
            }
        }

        for (; i < n; i++)
        {
            double d = Unsafe.Add(ref ra, i) - Unsafe.Add(ref rb, i);
            sum += d * d;
        }

        return sum;
    }

    internal static double ComputeSquaredFloat(ReadOnlySpan<T> a, ReadOnlySpan<T> b)
    {
        int n = a.Length;
        if (n == 0) return 0.0;

        ref float ra = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(a));
        ref float rb = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(b));
        int i = 0;
        double sum = 0.0;

        int width = System.Numerics.Vector<float>.Count;
        if (System.Numerics.Vector.IsHardwareAccelerated && n >= width)
        {
            var vSum = System.Numerics.Vector<float>.Zero;
            int limit = n - width;
            for (; i <= limit; i += width)
            {
                var va = Unsafe.ReadUnaligned<System.Numerics.Vector<float>>(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref ra, i)));
                var vb = Unsafe.ReadUnaligned<System.Numerics.Vector<float>>(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref rb, i)));
                var vd = va - vb;
                vSum += vd * vd;
            }
            for (int j = 0; j < width; j++)
            {
                sum += vSum[j];
            }
        }

        for (; i < n; i++)
        {
            double d = (double)Unsafe.Add(ref ra, i) - Unsafe.Add(ref rb, i);
            sum += d * d;
        }

        return sum;
    }

    /// <inheritdoc />
    protected override Tensor<T> ComputeRowPairs(Tensor<T> a, Tensor<T> b) => ClusteringTensorOps.RowEuclidean(a, b);
}
