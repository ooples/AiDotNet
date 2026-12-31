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
/// Computes Manhattan (L1) distance between vectors.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// Manhattan distance, also called taxicab or city-block distance, is the sum of
/// absolute differences along each dimension. It's named after the grid-like
/// street layout of Manhattan.
/// </para>
/// <para>
/// Formula: d(a, b) = sum(|a[i] - b[i]|)
/// </para>
/// <para><b>For Beginners:</b> Manhattan distance is like walking along city blocks.
/// You can only move horizontally or vertically, not diagonally.
///
/// Example: The distance between points (0, 0) and (3, 4) is 7
/// (|3-0| + |4-0| = 3 + 4 = 7)
///
/// Good for:
/// - High-dimensional data where Euclidean distance loses meaning
/// - When features have different scales
/// - Sparse data
/// </para>
/// </remarks>
[ComponentType(ComponentType.Evaluator)]
[PipelineStage(PipelineStage.Evaluation)]
public class ManhattanDistance<T> : DistanceMetricBase<T>
{
    /// <inheritdoc />
    public override string Name => "Manhattan";

    /// <inheritdoc />
    public override T Compute(Vector<T> a, Vector<T> b)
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
                double dist = ComputeDouble(a.AsSpan(), b.AsSpan());
                return Unsafe.As<double, T>(ref dist);
            }

            if (typeof(T) == typeof(float))
            {
                float dist = (float)ComputeFloat(a.AsSpan(), b.AsSpan());
                return Unsafe.As<float, T>(ref dist);
            }
        }

        return VectorHelper.ManhattanDistance(a, b);
    }

    internal static double ComputeDouble(ReadOnlySpan<T> a, ReadOnlySpan<T> b)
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
                vSum += System.Numerics.Vector.Abs(va - vb);
            }
            for (int j = 0; j < width; j++)
            {
                sum += vSum[j];
            }
        }

        for (; i < n; i++)
        {
            sum += Math.Abs(Unsafe.Add(ref ra, i) - Unsafe.Add(ref rb, i));
        }

        return sum;
    }

    internal static double ComputeFloat(ReadOnlySpan<T> a, ReadOnlySpan<T> b)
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
                vSum += System.Numerics.Vector.Abs(va - vb);
            }
            for (int j = 0; j < width; j++)
            {
                sum += vSum[j];
            }
        }

        for (; i < n; i++)
        {
            sum += Math.Abs((double)Unsafe.Add(ref ra, i) - Unsafe.Add(ref rb, i));
        }

        return sum;
    }

    /// <inheritdoc />
    protected override Tensor<T> ComputeRowPairs(Tensor<T> a, Tensor<T> b) => ClusteringTensorOps.RowManhattan(a, b);
}
