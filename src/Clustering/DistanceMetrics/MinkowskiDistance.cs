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
/// Computes Minkowski (Lp) distance between vectors.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// Minkowski distance is a generalization of both Euclidean (p=2) and Manhattan (p=1)
/// distances. Different values of p produce different distance behaviors.
/// </para>
/// <para>
/// Formula: d(a, b) = (sum(|a[i] - b[i]|^p))^(1/p)
/// </para>
/// <para><b>For Beginners:</b> Minkowski distance is a "tunable" distance metric.
/// By changing the parameter p, you get different behaviors:
///
/// - p = 1: Manhattan distance (city block)
/// - p = 2: Euclidean distance (straight line)
/// - p → ∞: Chebyshev distance (maximum difference)
///
/// Higher p values emphasize larger differences more. Lower p values treat
/// all differences more equally.
/// </para>
/// </remarks>
[ComponentType(ComponentType.Evaluator)]
[PipelineStage(PipelineStage.Evaluation)]
public class MinkowskiDistance<T> : DistanceMetricBase<T>
{
    private readonly double _p;

    /// <summary>
    /// Initializes a new instance with the specified p value.
    /// </summary>
    /// <param name="p">The order of the Minkowski distance (must be >= 1).</param>
    /// <exception cref="ArgumentException">Thrown if p is less than 1.</exception>
    public MinkowskiDistance(double p = 2.0)
    {
        if (p < 1.0)
        {
            throw new ArgumentException("Minkowski p parameter must be >= 1.", nameof(p));
        }
        _p = p;
    }

    /// <summary>
    /// Gets the p parameter (order) of this Minkowski distance.
    /// </summary>
    public double P => _p;

    /// <inheritdoc />
    public override string Name => $"Minkowski (p={_p:F2})";

    /// <inheritdoc />
    public override T Compute(Vector<T> a, Vector<T> b)
    {
        if (a.Length != b.Length)
        {
            throw new ArgumentException(
                $"Vectors must have the same length. Got {a.Length} and {b.Length}.");
        }

        // Special case: p = 1 is Manhattan
        if (Math.Abs(_p - 1.0) < 1e-10)
        {
            if (CanUseDirectCpu())
            {
                if (typeof(T) == typeof(double))
                {
                    double dist = ManhattanDistance<T>.ComputeDouble(a.AsSpan(), b.AsSpan());
                    return Unsafe.As<double, T>(ref dist);
                }

                if (typeof(T) == typeof(float))
                {
                    float dist = (float)ManhattanDistance<T>.ComputeFloat(a.AsSpan(), b.AsSpan());
                    return Unsafe.As<float, T>(ref dist);
                }
            }
            return ComputeManhattan(a, b);
        }

        // Special case: p = 2 is Euclidean
        if (Math.Abs(_p - 2.0) < 1e-10)
        {
            if (CanUseDirectCpu())
            {
                if (typeof(T) == typeof(double))
                {
                    double dist = Math.Sqrt(EuclideanDistance<T>.ComputeSquaredDouble(a.AsSpan(), b.AsSpan()));
                    return Unsafe.As<double, T>(ref dist);
                }

                if (typeof(T) == typeof(float))
                {
                    float dist = (float)Math.Sqrt(EuclideanDistance<T>.ComputeSquaredFloat(a.AsSpan(), b.AsSpan()));
                    return Unsafe.As<float, T>(ref dist);
                }
            }
            return ComputeEuclidean(a, b);
        }

        // General case
        if (CanUseDirectCpu())
        {
            if (typeof(T) == typeof(double))
            {
                double dist = ComputeGeneralDouble(a.AsSpan(), b.AsSpan(), _p);
                return Unsafe.As<double, T>(ref dist);
            }

            if (typeof(T) == typeof(float))
            {
                float dist = (float)ComputeGeneralFloat(a.AsSpan(), b.AsSpan(), _p);
                return Unsafe.As<float, T>(ref dist);
            }
        }

        var powered = Engine.Power(Engine.Abs(Engine.Subtract(a, b)), NumOps.FromDouble(_p));
        return Pow(Engine.Sum(powered), 1.0 / _p);
    }

    /// <inheritdoc />
    protected override Tensor<T> ComputeRowPairs(Tensor<T> a, Tensor<T> b)
    {
        if (Math.Abs(_p - 1.0) < 1e-10)
        {
            return ClusteringTensorOps.RowManhattan(a, b);
        }

        if (Math.Abs(_p - 2.0) < 1e-10)
        {
            return ClusteringTensorOps.RowEuclidean(a, b);
        }

        var powered = Engine.TensorPower(Engine.TensorAbs(Engine.TensorSubtract(a, b)), NumOps.FromDouble(_p));
        return Engine.TensorPower(Engine.ReduceSum(powered, new[] { 1 }, false), NumOps.FromDouble(1.0 / _p));
    }

    private bool CanUseDirectCpu()
    {
        return Engine.GetType() == typeof(CpuEngine)
            && !GraphMode.IsActive
            && GradientTape<T>.Current is null;
    }

    private static double ComputeGeneralDouble(ReadOnlySpan<T> a, ReadOnlySpan<T> b, double p)
    {
        int n = a.Length;
        if (n == 0) return 0.0;

        ref double ra = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(a));
        ref double rb = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(b));
        double sum = 0.0;
        for (int i = 0; i < n; i++)
        {
            double diff = Math.Abs(Unsafe.Add(ref ra, i) - Unsafe.Add(ref rb, i));
            sum += Math.Pow(diff, p);
        }
        return Math.Pow(sum, 1.0 / p);
    }

    private static double ComputeGeneralFloat(ReadOnlySpan<T> a, ReadOnlySpan<T> b, double p)
    {
        int n = a.Length;
        if (n == 0) return 0.0;

        ref float ra = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(a));
        ref float rb = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(b));
        double sum = 0.0;
        for (int i = 0; i < n; i++)
        {
            double diff = Math.Abs((double)Unsafe.Add(ref ra, i) - Unsafe.Add(ref rb, i));
            sum += Math.Pow(diff, p);
        }
        return Math.Pow(sum, 1.0 / p);
    }

    private T ComputeManhattan(Vector<T> a, Vector<T> b)
    {
        return VectorHelper.ManhattanDistance(a, b);
    }

    private T ComputeEuclidean(Vector<T> a, Vector<T> b)
    {
        return VectorHelper.EuclideanDistance(a, b);
    }
}
