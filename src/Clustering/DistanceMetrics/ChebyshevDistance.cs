using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using AiDotNet.Attributes;
using AiDotNet.Clustering.Base;
using AiDotNet.Enums;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Compilation;

namespace AiDotNet.Clustering.DistanceMetrics;

/// <summary>
/// Computes Chebyshev (L∞) distance between vectors.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// Chebyshev distance, also called maximum metric or L-infinity distance, is the
/// maximum absolute difference along any dimension. It's the limit of Minkowski
/// distance as p approaches infinity.
/// </para>
/// <para>
/// Formula: d(a, b) = max(|a[i] - b[i]|)
/// </para>
/// <para><b>For Beginners:</b> Chebyshev distance is the largest difference between
/// any pair of corresponding elements. It's like a "worst case" distance.
///
/// Example: The distance between points (0, 0) and (3, 4) is 4
/// (max(|3-0|, |4-0|) = max(3, 4) = 4)
///
/// Named after Pafnuty Chebyshev, it's useful when:
/// - You care about the maximum deviation in any single feature
/// - Movement is possible in all directions at once (like a king in chess)
/// - You need a robust metric that isn't sensitive to many small differences
/// </para>
/// </remarks>
[ComponentType(ComponentType.Evaluator)]
[PipelineStage(PipelineStage.Evaluation)]
public class ChebyshevDistance<T> : DistanceMetricBase<T>
{
    /// <inheritdoc />
    public override string Name => "Chebyshev";

    /// <inheritdoc />
    public override T Compute(Vector<T> a, Vector<T> b)
    {
        if (a.Length != b.Length)
        {
            throw new ArgumentException(
                $"Vectors must have the same length. Got {a.Length} and {b.Length}.");
        }

        if (a.Length == 0)
        {
            return NumOps.Zero;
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
                float dist = ComputeFloat(a.AsSpan(), b.AsSpan());
                return Unsafe.As<float, T>(ref dist);
            }
        }

        return Engine.TensorMaxValue(Engine.Abs(Engine.Subtract(a, b)).AsTensor());
    }

    internal static double ComputeDouble(ReadOnlySpan<T> a, ReadOnlySpan<T> b)
    {
        int n = a.Length;
        if (n == 0) return 0.0;

        ref double ra = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(a));
        ref double rb = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(b));
        int i = 0;
        double maxVal = 0.0;

        int width = System.Numerics.Vector<double>.Count;
        if (System.Numerics.Vector.IsHardwareAccelerated && n >= width)
        {
            var vMax = System.Numerics.Vector<double>.Zero;
            var ordered = new System.Numerics.Vector<long>(-1);
            int limit = n - width;
            for (; i <= limit; i += width)
            {
                var va = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref ra, i)));
                var vb = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref rb, i)));
                var diff = System.Numerics.Vector.Abs(va - vb);
                vMax = System.Numerics.Vector.Max(vMax, diff);
                ordered &= System.Numerics.Vector.Equals(diff, diff);
            }

            // Vector.Max may drop a NaN lane, and a distance to a NaN coordinate is NaN.
            if (!System.Numerics.Vector.EqualsAll(ordered, new System.Numerics.Vector<long>(-1)))
                return double.NaN;

            for (int j = 0; j < width; j++)
            {
                double lane = vMax[j];
                if (lane > maxVal) maxVal = lane;
            }
        }

        for (; i < n; i++)
        {
            double diff = Math.Abs(Unsafe.Add(ref ra, i) - Unsafe.Add(ref rb, i));
            if (double.IsNaN(diff)) return diff;
            if (diff > maxVal) maxVal = diff;
        }

        return maxVal;
    }

    internal static float ComputeFloat(ReadOnlySpan<T> a, ReadOnlySpan<T> b)
    {
        int n = a.Length;
        if (n == 0) return 0.0f;

        ref float ra = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(a));
        ref float rb = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(b));
        int i = 0;
        float maxVal = 0.0f;

        int width = System.Numerics.Vector<float>.Count;
        if (System.Numerics.Vector.IsHardwareAccelerated && n >= width)
        {
            var vMax = System.Numerics.Vector<float>.Zero;
            var ordered = new System.Numerics.Vector<int>(-1);
            int limit = n - width;
            for (; i <= limit; i += width)
            {
                var va = Unsafe.ReadUnaligned<System.Numerics.Vector<float>>(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref ra, i)));
                var vb = Unsafe.ReadUnaligned<System.Numerics.Vector<float>>(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref rb, i)));
                var diff = System.Numerics.Vector.Abs(va - vb);
                vMax = System.Numerics.Vector.Max(vMax, diff);
                ordered &= System.Numerics.Vector.Equals(diff, diff);
            }

            // Vector.Max may drop a NaN lane, and a distance to a NaN coordinate is NaN.
            if (!System.Numerics.Vector.EqualsAll(ordered, new System.Numerics.Vector<int>(-1)))
                return float.NaN;

            for (int j = 0; j < width; j++)
            {
                float lane = vMax[j];
                if (lane > maxVal) maxVal = lane;
            }
        }

        for (; i < n; i++)
        {
            float diff = Math.Abs(Unsafe.Add(ref ra, i) - Unsafe.Add(ref rb, i));
            if (float.IsNaN(diff)) return diff;
            if (diff > maxVal) maxVal = diff;
        }

        return maxVal;
    }

    /// <inheritdoc />
    protected override Tensor<T> ComputeRowPairs(Tensor<T> a, Tensor<T> b) => ClusteringTensorOps.RowChebyshev(a, b);
}
