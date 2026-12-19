using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Data.Graph;

/// <summary>
/// Builds and reads the dense graph tensors shared by the graph loaders (edge index, node feature rows,
/// one-hot labels, adjacency) with bulk casts and engine ops instead of per-element tensor writes.
/// </summary>
internal static class GraphTensorHelper
{
    private static bool CanUseDirectCpu<T>()
        => AiDotNetEngine.Current.GetType() == typeof(CpuEngine)
            && !GraphMode.IsActive
            && GradientTape<T>.Current is null;

    private static bool IsDense<T>(Tensor<T> tensor)
        => tensor is not SparseTensor<T> && tensor.IsContiguous && !tensor.HasPendingGpuData;

    /// <summary>
    /// Builds a <c>[numEdges, 2]</c> COO edge index tensor from (source, target) pairs with one bulk cast.
    /// </summary>
    internal static Tensor<T> EdgeIndex<T>(IReadOnlyList<(int Source, int Target)> edges)
    {
        int count = edges.Count;
        if (CanUseDirectCpu<T>() && (typeof(T) == typeof(double) || typeof(T) == typeof(float) || typeof(T) == typeof(int)))
        {
            var result = new Tensor<T>(new[] { count, 2 });
            if (count == 0) return result;
            if (typeof(T) == typeof(double))
            {
                ref double dRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                for (int i = 0; i < count; i++)
                {
                    var e = edges[i];
                    Unsafe.Add(ref dRef, 2 * i) = e.Source;
                    Unsafe.Add(ref dRef, 2 * i + 1) = e.Target;
                }
            }
            else if (typeof(T) == typeof(float))
            {
                ref float dRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                for (int i = 0; i < count; i++)
                {
                    var e = edges[i];
                    Unsafe.Add(ref dRef, 2 * i) = e.Source;
                    Unsafe.Add(ref dRef, 2 * i + 1) = e.Target;
                }
            }
            else
            {
                ref int dRef = ref Unsafe.As<T, int>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                for (int i = 0; i < count; i++)
                {
                    var e = edges[i];
                    Unsafe.Add(ref dRef, 2 * i) = e.Source;
                    Unsafe.Add(ref dRef, 2 * i + 1) = e.Target;
                }
            }

            return result;
        }

        var flat = new int[count * 2];
        for (int i = 0; i < count; i++)
        {
            flat[2 * i] = edges[i].Source;
            flat[2 * i + 1] = edges[i].Target;
        }

        return new Tensor<int>(flat, new[] { count, 2 }).Cast<T>();
    }

    /// <summary>
    /// Reads a <c>[numEdges, 2]</c> edge index tensor as row-major integers
    /// (<c>result[2 * e]</c> = source, <c>result[2 * e + 1]</c> = target), rounding each value to the nearest
    /// integer exactly like <c>INumericOperations&lt;T&gt;.ToInt32</c>.
    /// </summary>
    internal static int[] EdgeIndexToInt32<T>(Tensor<T> edgeIndex)
    {
        int len = edgeIndex.Length;
        if (len == 0) return Array.Empty<int>();
        if (CanUseDirectCpu<T>() && IsDense(edgeIndex)
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float) || typeof(T) == typeof(int)))
        {
            var result = new int[len];
            if (typeof(T) == typeof(double))
            {
                ref double sRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(edgeIndex.AsSpan()));
                for (int i = 0; i < len; i++)
                {
                    result[i] = (int)Math.Round(Unsafe.Add(ref sRef, i));
                }
            }
            else if (typeof(T) == typeof(float))
            {
                ref float sRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(edgeIndex.AsSpan()));
                for (int i = 0; i < len; i++)
                {
                    result[i] = (int)Math.Round(Unsafe.Add(ref sRef, i));
                }
            }
            else
            {
                ref int sRef = ref Unsafe.As<T, int>(ref MemoryMarshal.GetReference(edgeIndex.AsSpan()));
                for (int i = 0; i < len; i++)
                {
                    result[i] = Unsafe.Add(ref sRef, i);
                }
            }

            return result;
        }

        return AiDotNetEngine.Current.TensorRound(edgeIndex).Cast<int>().AsSpan().ToArray();
    }

    /// <summary>
    /// One-hot encodes <paramref name="classIndices"/> into a <c>[count, depth]</c> tensor with the engine.
    /// Every index must lie in <c>[0, depth)</c>.
    /// </summary>
    internal static Tensor<T> OneHot<T>(int[] classIndices, int depth)
    {
        for (int i = 0; i < classIndices.Length; i++)
        {
            if ((uint)classIndices[i] >= (uint)depth)
                throw new ArgumentOutOfRangeException(
                    nameof(classIndices), $"Class index {classIndices[i]} at position {i} is outside [0, {depth}).");
        }

        if (classIndices.Length == 0) return new Tensor<T>(new[] { 0, depth });
        if (depth > 0 && CanUseDirectCpu<T>() && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            return OneHotDirectCpu<T>(classIndices, classIndices.Length, classIndices.Length, depth);
        }

        return AiDotNetEngine.Current.TensorOneHot<T>(
            new Tensor<int>(classIndices, new[] { classIndices.Length }), depth);
    }

    /// <summary>
    /// One-hot encodes the first <paramref name="classIndices"/>.Length rows of a <c>[rowCount, depth]</c>
    /// tensor; the remaining rows stay zero.
    /// </summary>
    internal static Tensor<T> OneHotPadded<T>(int[] classIndices, int rowCount, int depth)
    {
        if (rowCount > 0 && depth > 0 && CanUseDirectCpu<T>() && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            int count = Math.Min(classIndices.Length, rowCount);
            for (int i = 0; i < count; i++)
            {
                if ((uint)classIndices[i] >= (uint)depth)
                    throw new ArgumentOutOfRangeException(
                        nameof(classIndices), $"Class index {classIndices[i]} at position {i} is outside [0, {depth}).");
            }

            return OneHotDirectCpu<T>(classIndices, count, rowCount, depth);
        }

        if (classIndices.Length >= rowCount)
            return OneHot<T>(classIndices.Length == rowCount ? classIndices : classIndices.Take(rowCount).ToArray(), depth);

        if (classIndices.Length == 0) return new Tensor<T>(new[] { rowCount, depth });

        var encoded = OneHot<T>(classIndices, depth);
        var padding = new Tensor<T>(new[] { rowCount - classIndices.Length, depth });
        return AiDotNetEngine.Current.TensorConcatenate(new[] { encoded, padding }, 0);
    }

    private static Tensor<T> OneHotDirectCpu<T>(int[] classIndices, int count, int rowCount, int depth)
    {
        var result = new Tensor<T>(new[] { rowCount, depth });
        if (count == 0) return result;
        if (typeof(T) == typeof(double))
        {
            ref double dRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
            for (int i = 0; i < count; i++)
            {
                Unsafe.Add(ref dRef, i * depth + classIndices[i]) = 1.0;
            }
        }
        else
        {
            ref float dRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
            for (int i = 0; i < count; i++)
            {
                Unsafe.Add(ref dRef, i * depth + classIndices[i]) = 1.0f;
            }
        }

        return result;
    }

    /// <summary>
    /// Sets <c>tensor[i0[k], i1[k], ...] = value</c> for every k with one engine index-put.
    /// </summary>
    internal static Tensor<T> IndexPut<T>(Tensor<T> tensor, int[][] indices, T value)
    {
        int count = indices.Length == 0 ? 0 : indices[0].Length;
        if (count == 0) return tensor;

        if (CanUseDirectCpu<T>() && IsDense(tensor) && indices.Length == tensor.Rank && tensor.Rank > 0)
        {
            int rank = tensor.Rank;
            var shape = tensor._shape;
            bool valid = true;
            for (int axis = 0; axis < rank; axis++)
            {
                if (indices[axis] is null || indices[axis].Length != count)
                {
                    valid = false;
                    break;
                }
            }

            if (valid)
            {
                var strides = new int[rank];
                int stride = 1;
                for (int axis = rank - 1; axis >= 0; axis--)
                {
                    strides[axis] = stride;
                    stride *= shape[axis];
                }

                for (int axis = 0; axis < rank && valid; axis++)
                {
                    int dim = shape[axis];
                    var axisIdx = indices[axis];
                    for (int k = 0; k < count; k++)
                    {
                        if ((uint)axisIdx[k] >= (uint)dim)
                        {
                            valid = false;
                            break;
                        }
                    }
                }

                if (valid)
                {
                    var result = new Tensor<T>((int[])shape.Clone());
                    var dst = result.AsWritableSpan();
                    tensor.AsSpan().CopyTo(dst);
                    ref T dRef = ref MemoryMarshal.GetReference(dst);
                    for (int k = 0; k < count; k++)
                    {
                        int flat = 0;
                        for (int axis = 0; axis < rank; axis++)
                        {
                            flat += indices[axis][k] * strides[axis];
                        }

                        Unsafe.Add(ref dRef, flat) = value;
                    }

                    return result;
                }
            }
        }

        var indexTensors = new Tensor<int>[indices.Length];
        for (int axis = 0; axis < indices.Length; axis++)
            indexTensors[axis] = new Tensor<int>(indices[axis], new[] { count });

        var values = new Tensor<T>(new[] { count });
        values.Fill(value);
        return AiDotNetEngine.Current.TensorIndexPut(tensor, indexTensors, values);
    }
}
