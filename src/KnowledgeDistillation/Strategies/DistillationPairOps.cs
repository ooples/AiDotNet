using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.KnowledgeDistillation.Strategies;

/// <summary>Direct pair differences with bounded row and feature working buffers.</summary>
internal static class DistillationPairOps
{
    internal const int RowBlockSize = 32;
    internal const int FeatureBlockSize = 256;
    private static IEngine Engine => AiDotNetEngine.Current;

    private static bool CanUseDirectCpu()
        => AiDotNetEngine.Current.GetType() == typeof(CpuEngine)
            && !GraphMode.IsActive
            && GradientTape<double>.Current is null;

    private static bool IsDense(Tensor<double> tensor)
        => tensor is not SparseTensor<double> && tensor.IsContiguous && !tensor.HasPendingGpuData;

    // Callers pass at most RowBlockSize rows from either side. Accumulate feature chunks in double.
    internal static Tensor<double> DistanceBlock(Tensor<double> a, Tensor<double> b, bool manhattan = false)
    {
        int n = a.Shape[0], m = b.Shape[0], dimensions = a.Shape[1];
        if (CanUseDirectCpu() && IsDense(a) && IsDense(b)
            && a.Rank == 2 && b.Rank == 2 && b.Shape[1] == dimensions
            && n > 0 && m > 0 && dimensions > 0)
        {
            var result = new Tensor<double>(new[] { n, m });
            ref double aRef = ref MemoryMarshal.GetReference(a.AsSpan());
            ref double bRef = ref MemoryMarshal.GetReference(b.AsSpan());
            ref double rRef = ref MemoryMarshal.GetReference(result.AsWritableSpan());
            if (manhattan)
            {
                for (int i = 0; i < n; i++)
                {
                    ref double aRow = ref Unsafe.Add(ref aRef, i * dimensions);
                    int outRow = i * m;
                    for (int j = 0; j < m; j++)
                    {
                        ref double bRow = ref Unsafe.Add(ref bRef, j * dimensions);
                        double acc = 0.0;
                        for (int f = 0; f < dimensions; f++)
                        {
                            acc += Math.Abs(Unsafe.Add(ref aRow, f) - Unsafe.Add(ref bRow, f));
                        }

                        Unsafe.Add(ref rRef, outRow + j) = acc;
                    }
                }
            }
            else
            {
                for (int i = 0; i < n; i++)
                {
                    ref double aRow = ref Unsafe.Add(ref aRef, i * dimensions);
                    int outRow = i * m;
                    for (int j = 0; j < m; j++)
                    {
                        ref double bRow = ref Unsafe.Add(ref bRef, j * dimensions);
                        double acc = 0.0;
                        for (int f = 0; f < dimensions; f++)
                        {
                            double d = Unsafe.Add(ref aRow, f) - Unsafe.Add(ref bRow, f);
                            acc += d * d;
                        }

                        Unsafe.Add(ref rRef, outRow + j) = acc;
                    }
                }
            }

            return result;
        }

        var sum = new Tensor<double>([n, m]);
        for (int f = 0; f < dimensions; f += FeatureBlockSize)
        {
            int width = Math.Min(FeatureBlockSize, dimensions - f);
            var left = Engine.TensorNarrow(a, 1, f, width);
            var right = Engine.TensorNarrow(b, 1, f, width);
            var difference = Engine.TensorSubtract(
                Engine.TensorBroadcastTo(Engine.Reshape(left, [n, 1, width]), [n, m, width]),
                Engine.TensorBroadcastTo(Engine.Reshape(right, [1, m, width]), [n, m, width]));
            var terms = manhattan ? Engine.TensorAbs(difference) : Engine.TensorMultiply(difference, difference);
            sum = Engine.TensorAdd(sum, Engine.ReduceSum(terms, [2], keepDims: false));
        }
        return sum;
    }

    internal static Tensor<double> WeightedDifferences(Tensor<double> a, Tensor<double> b, Tensor<double> weights, bool manhattan)
    {
        int n = a.Shape[0], m = b.Shape[0], dimensions = a.Shape[1];
        if (CanUseDirectCpu() && IsDense(a) && IsDense(b) && IsDense(weights)
            && a.Rank == 2 && b.Rank == 2 && weights.Rank == 2
            && b.Shape[1] == dimensions && weights.Shape[0] == n && weights.Shape[1] == m
            && n > 0 && m > 0 && dimensions > 0)
        {
            var result = new Tensor<double>(new[] { n, dimensions });
            ref double aRef = ref MemoryMarshal.GetReference(a.AsSpan());
            ref double bRef = ref MemoryMarshal.GetReference(b.AsSpan());
            ref double wRef = ref MemoryMarshal.GetReference(weights.AsSpan());
            ref double rRef = ref MemoryMarshal.GetReference(result.AsWritableSpan());

            if (manhattan)
            {
                for (int i = 0; i < n; i++)
                {
                    ref double aRow = ref Unsafe.Add(ref aRef, i * dimensions);
                    ref double rRow = ref Unsafe.Add(ref rRef, i * dimensions);
                    int wRow = i * m;
                    for (int j = 0; j < m; j++)
                    {
                        // No zero-weight shortcut: the engine path multiplies every difference by its weight,
                        // so an infinite difference (or sign) times a zero weight must still yield NaN.
                        double wij = Unsafe.Add(ref wRef, wRow + j);
                        ref double bRow = ref Unsafe.Add(ref bRef, j * dimensions);
                        for (int f = 0; f < dimensions; f++)
                        {
                            double d = Unsafe.Add(ref aRow, f) - Unsafe.Add(ref bRow, f);
                            double sign = d > 0.0 ? 1.0 : (d < 0.0 ? -1.0 : (d == 0.0 ? 0.0 : double.NaN));
                            Unsafe.Add(ref rRow, f) += sign * wij;
                        }
                    }
                }
            }
            else
            {
                for (int i = 0; i < n; i++)
                {
                    ref double aRow = ref Unsafe.Add(ref aRef, i * dimensions);
                    ref double rRow = ref Unsafe.Add(ref rRef, i * dimensions);
                    int wRow = i * m;
                    for (int j = 0; j < m; j++)
                    {
                        // No zero-weight shortcut: the engine path multiplies every difference by its weight,
                        // so an infinite difference (or sign) times a zero weight must still yield NaN.
                        double wij = Unsafe.Add(ref wRef, wRow + j);
                        ref double bRow = ref Unsafe.Add(ref bRef, j * dimensions);
                        for (int f = 0; f < dimensions; f++)
                        {
                            Unsafe.Add(ref rRow, f) += (Unsafe.Add(ref aRow, f) - Unsafe.Add(ref bRow, f)) * wij;
                        }
                    }
                }
            }

            return result;
        }

        var blocks = new List<Tensor<double>>();
        for (int f = 0; f < dimensions; f += FeatureBlockSize)
        {
            int width = Math.Min(FeatureBlockSize, dimensions - f);
            var left = Engine.TensorNarrow(a, 1, f, width);
            var right = Engine.TensorNarrow(b, 1, f, width);
            var difference = Engine.TensorSubtract(
                Engine.TensorBroadcastTo(Engine.Reshape(left, [n, 1, width]), [n, m, width]),
                Engine.TensorBroadcastTo(Engine.Reshape(right, [1, m, width]), [n, m, width]));
            if (manhattan) difference = Engine.TensorSign(difference);
            var terms = Engine.TensorMultiply(difference,
                Engine.TensorBroadcastTo(Engine.Reshape(weights, [n, m, 1]), [n, m, width]));
            blocks.Add(Engine.ReduceSum(terms, [1], keepDims: false));
        }
        return Engine.TensorConcatenate(blocks.ToArray(), 1);
    }
}
