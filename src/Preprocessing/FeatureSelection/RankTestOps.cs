using System;
using System.Buffers;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Preprocessing.FeatureSelection;

/// <summary>
/// Rank helpers for the nonparametric feature-selection tests, as whole-tensor engine ops generic in
/// <typeparamref name="T"/>.
/// </summary>
internal static class RankTestOps
{
    private static bool CanUseDirectCpuReal<T>(IEngine engine)
        => engine.GetType() == typeof(CpuEngine)
            && !GraphMode.IsActive
            && GradientTape<T>.Current is null
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float));

    private static bool IsDense<T>(Tensor<T> tensor)
        => tensor is not SparseTensor<T> && tensor.IsContiguous && !tensor.HasPendingGpuData;

    /// <summary>
    /// Average ranks (1-based; tied values share the mean of their positions, scipy <c>rankdata(method="average")</c>)
    /// of every column of an [n, m] tensor, as [n, m]. <paramref name="tieTerm"/> receives, per column, the tie
    /// term <c>sum over tie groups of (t^3 - t)</c> used by the tie corrections of the Kruskal-Wallis and
    /// Mann-Whitney tests (scipy <c>tiecorrect</c>), as [m]. The tie term is a count that reaches n^3 - n (past
    /// Half's 65504 at n = 41 and past float's exact integers at n = 257), so it is formed from the integer tie-group
    /// sizes in double, where it is exact.
    /// </summary>
    public static Tensor<T> AverageRanksWithTies<T>(Tensor<T> x, out Tensor<double> tieTerm)
    {
        var engine = AiDotNetEngine.Current;
        int n = x.Shape[0];
        int m = x.Shape[1];
        if (m == 0)
        {
            tieTerm = new Tensor<double>(new[] { 0 });
            return new Tensor<T>(new[] { n, 0 });
        }

        if (n > 0 && CanUseDirectCpuReal<T>(engine) && IsDense(x))
        {
            var result = new Tensor<T>(new[] { n, m });
            var tiesOut = new Tensor<double>(new[] { m });
            double[] vals = ArrayPool<double>.Shared.Rent(n);
            int[] idx = ArrayPool<int>.Shared.Rent(n);
            bool hasNan = false;
            try
            {
                ref double tieRef = ref MemoryMarshal.GetReference(tiesOut.AsWritableSpan());
                if (typeof(T) == typeof(double))
                {
                    ref double sRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(x.AsSpan()));
                    ref double dRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                    for (int j = 0; j < m; j++)
                    {
                        for (int i = 0; i < n; i++)
                        {
                            double v = Unsafe.Add(ref sRef, i * m + j);
                            if (double.IsNaN(v))
                            {
                                hasNan = true;
                                break;
                            }

                            vals[i] = v;
                            idx[i] = i;
                        }

                        if (hasNan)
                        {
                            break;
                        }

                        Array.Sort(vals, idx, 0, n);
                        double tieSum = 0.0;
                        int start = 0;
                        while (start < n)
                        {
                            double v = vals[start];
                            int end = start + 1;
                            while (end < n && vals[end] == v)
                            {
                                end++;
                            }

                            int t = end - start;
                            if (t > 1)
                            {
                                double td = t;
                                tieSum += td * (td * td - 1.0);
                            }

                            double avgRank = (start + end + 1) * 0.5;
                            for (int k = start; k < end; k++)
                            {
                                Unsafe.Add(ref dRef, idx[k] * m + j) = avgRank;
                            }

                            start = end;
                        }

                        Unsafe.Add(ref tieRef, j) = tieSum;
                    }
                }
                else
                {
                    ref float sRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(x.AsSpan()));
                    ref float dRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                    for (int j = 0; j < m; j++)
                    {
                        for (int i = 0; i < n; i++)
                        {
                            float vf = Unsafe.Add(ref sRef, i * m + j);
                            if (float.IsNaN(vf))
                            {
                                hasNan = true;
                                break;
                            }

                            vals[i] = vf;
                            idx[i] = i;
                        }

                        if (hasNan)
                        {
                            break;
                        }

                        Array.Sort(vals, idx, 0, n);
                        double tieSum = 0.0;
                        int start = 0;
                        while (start < n)
                        {
                            double v = vals[start];
                            int end = start + 1;
                            while (end < n && vals[end] == v)
                            {
                                end++;
                            }

                            int t = end - start;
                            if (t > 1)
                            {
                                double td = t;
                                tieSum += td * (td * td - 1.0);
                            }

                            float avgRank = (float)((start + end + 1) * 0.5);
                            for (int k = start; k < end; k++)
                            {
                                Unsafe.Add(ref dRef, idx[k] * m + j) = avgRank;
                            }

                            start = end;
                        }

                        Unsafe.Add(ref tieRef, j) = tieSum;
                    }
                }
            }
            finally
            {
                ArrayPool<double>.Shared.Return(vals);
                ArrayPool<int>.Shared.Return(idx);
            }

            if (!hasNan)
            {
                tieTerm = tiesOut;
                return result;
            }
        }

        var columns = new Tensor<double>[m];
        var ties = new Tensor<double>[m];
        for (int j = 0; j < m; j++)
        {
            var column = engine.Reshape(engine.TensorSliceAxis(x, 1, j), new[] { n });
            var sorted = engine.TensorSort(column, 0, false).Values;
            var below = engine.TensorSearchSorted(sorted, column, false);
            var atMost = engine.TensorSearchSorted(sorted, column, true);
            columns[j] = engine.Reshape(engine.TensorAdd(below, atMost).Cast<double>(), new[] { n, 1 });

            // Each value's tie group has t = atMost - below members; summing t^2 - 1 over the values gives
            // sum over groups of t (t^2 - 1) = t^3 - t
            var groupSize = engine.TensorSubtract(atMost, below).Cast<double>();
            ties[j] = engine.ReduceSum(engine.Reshape(
                engine.TensorMultiply(groupSize, groupSize), new[] { 1, n }), new[] { 1 }, false);
        }

        // (below + atMost + 1) / 2 = mean of the 1-based positions below + 1 .. atMost, formed in double: the sum
        // below + atMost reaches 2n - 1, past Half's 65504 from n = 32753, though every rank itself fits
        tieTerm = engine.TensorSubtractScalar(engine.TensorConcatenate(ties, 0), (double)n);
        var sum = engine.TensorConcatenate(columns, 1);
        return engine.TensorDivideScalar(engine.TensorAddScalar(sum, 1.0), 2.0).Cast<T>();
    }
}
