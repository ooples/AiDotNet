using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Helpers;

/// <summary>
/// Finite / non-finite element masks that work for every numeric type the library supports.
/// </summary>
/// <remarks>
/// The engine's <c>TensorIsFinite</c> converts each element through <c>IConvertible</c>, which <c>Half</c> does
/// not implement, so it throws <c>InvalidCastException</c> on a <c>Tensor&lt;Half&gt;</c>. These masks use only NaN and magnitude comparisons, which every type supports.
/// </remarks>
internal static class TensorFiniteness
{
    /// <summary>
    /// 1 where the element is finite (neither NaN nor an infinity), 0 otherwise.
    /// Uses only GraphMode-recorded comparison and selection ops so it works for every numeric type (including Half)
    /// and inside compiled training traces.
    /// </summary>
    public static Tensor<T> FiniteMask<T>(IEngine engine, Tensor<T> values)
    {
        if (engine is null)
        {
            throw new ArgumentNullException(nameof(engine));
        }

        if (values is null)
        {
            throw new ArgumentNullException(nameof(values));
        }

        if (engine.GetType() == typeof(CpuEngine) && !GraphMode.IsActive && values is not SparseTensor<T> && values.IsContiguous && !values.HasPendingGpuData)
        {
            if (typeof(T) == typeof(double))
            {
                return BuildMaskDouble(values, markFinite: true);
            }

            if (typeof(T) == typeof(float))
            {
                return BuildMaskFloat(values, markFinite: true);
            }
        }

        var ops = MathHelper.GetNumericOperations<T>();
        var zeros = engine.TensorZerosLike(values);
        var nonNan = engine.TensorEquals(values, values);
        var withinRange = engine.TensorWhere(
            engine.TensorGreaterThan(engine.TensorAbs(values), ops.MaxValue),
            zeros,
            engine.TensorOnesLike(values));
        return engine.TensorWhere(nonNan, withinRange, zeros);
    }

    /// <summary>
    /// 1 where the element is finite, 0 otherwise, using <see cref="AiDotNetEngine.Current"/>.
    /// </summary>
    public static Tensor<T> FiniteMask<T>(Tensor<T> values) => FiniteMask(AiDotNetEngine.Current, values);

    /// <summary>
    /// 1 where the element is NaN or an infinity, 0 where it is finite.
    /// </summary>
    public static Tensor<T> NonFiniteMask<T>(IEngine engine, Tensor<T> values)
    {
        if (engine is null)
        {
            throw new ArgumentNullException(nameof(engine));
        }

        if (values is null)
        {
            throw new ArgumentNullException(nameof(values));
        }

        if (engine.GetType() == typeof(CpuEngine) && !GraphMode.IsActive && values is not SparseTensor<T> && values.IsContiguous && !values.HasPendingGpuData)
        {
            if (typeof(T) == typeof(double))
            {
                return BuildMaskDouble(values, markFinite: false);
            }

            if (typeof(T) == typeof(float))
            {
                return BuildMaskFloat(values, markFinite: false);
            }
        }

        var ops = MathHelper.GetNumericOperations<T>();
        var nonNan = engine.TensorEquals(values, values);
        var infinite = engine.TensorGreaterThan(engine.TensorAbs(values), ops.MaxValue);
        return engine.TensorWhere(nonNan, infinite, engine.TensorOnesLike(values));
    }

    /// <summary>
    /// 1 where the element is NaN or an infinity, 0 where it is finite.
    /// </summary>
    public static Tensor<T> NonFiniteMask<T>(Tensor<T> values) => NonFiniteMask(AiDotNetEngine.Current, values);

    private static Tensor<T> BuildMaskDouble<T>(Tensor<T> values, bool markFinite)
    {
        var result = new Tensor<T>((int[])values._shape.Clone());
        int n = values.Length;
        if (n == 0)
        {
            return result;
        }

        ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(values.AsSpan()));
        ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
        if (markFinite)
        {
            for (int i = 0; i < n; i++)
            {
                double v = Unsafe.Add(ref src, i);
                if (!double.IsNaN(v) && !double.IsInfinity(v))
                {
                    Unsafe.Add(ref dst, i) = 1.0;
                }
            }
        }
        else
        {
            for (int i = 0; i < n; i++)
            {
                double v = Unsafe.Add(ref src, i);
                if (double.IsNaN(v) || double.IsInfinity(v))
                {
                    Unsafe.Add(ref dst, i) = 1.0;
                }
            }
        }

        return result;
    }

    private static Tensor<T> BuildMaskFloat<T>(Tensor<T> values, bool markFinite)
    {
        var result = new Tensor<T>((int[])values._shape.Clone());
        int n = values.Length;
        if (n == 0)
        {
            return result;
        }

        ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(values.AsSpan()));
        ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
        if (markFinite)
        {
            for (int i = 0; i < n; i++)
            {
                float v = Unsafe.Add(ref src, i);
                if (!float.IsNaN(v) && !float.IsInfinity(v))
                {
                    Unsafe.Add(ref dst, i) = 1.0f;
                }
            }
        }
        else
        {
            for (int i = 0; i < n; i++)
            {
                float v = Unsafe.Add(ref src, i);
                if (float.IsNaN(v) || float.IsInfinity(v))
                {
                    Unsafe.Add(ref dst, i) = 1.0f;
                }
            }
        }

        return result;
    }
}
