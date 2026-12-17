using System;
using System.Buffers;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using AiDotNet.CausalDiscovery;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Augmentation.Tabular;

/// <summary>
/// Engine-op building blocks shared by the tabular resamplers (Tomek links, NearMiss, random undersampling).
/// </summary>
/// <typeparam name="T">The numeric type of the data.</typeparam>
internal static class TabularResamplingHelper<T>
{
    private static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();

    private static bool IsDirectCpu()
        => AiDotNetEngine.Current.GetType() == typeof(CpuEngine)
            && !GraphMode.IsActive
            && GradientTape<T>.Current is null;

    private static bool IsDirectTensor(Tensor<T> tensor)
        => tensor is not SparseTensor<T> && tensor.IsContiguous && !tensor.HasPendingGpuData;

    /// <summary>
    /// Row indices whose label equals <paramref name="label"/>, in ascending order.
    /// </summary>
    public static int[] IndicesOfLabel(Vector<T> labels, T label)
    {
        var engine = AiDotNetEngine.Current;
        if (labels.Length == 0)
        {
            return Array.Empty<int>();
        }

        if (IsDirectCpu() && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            int n = labels.Length;
            int count = 0;
            if (typeof(T) == typeof(double))
            {
                double target = Unsafe.As<T, double>(ref label);
                ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(labels.AsSpan()));
                for (int i = 0; i < n; i++)
                {
                    if (Unsafe.Add(ref src, i) == target) count++;
                }

                if (count == 0) return Array.Empty<int>();
                var res = new int[count];
                ref int dst = ref MemoryMarshal.GetReference(res.AsSpan());
                int k = 0;
                for (int i = 0; i < n; i++)
                {
                    if (Unsafe.Add(ref src, i) == target) Unsafe.Add(ref dst, k++) = i;
                }

                return res;
            }
            else
            {
                float target = Unsafe.As<T, float>(ref label);
                ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(labels.AsSpan()));
                for (int i = 0; i < n; i++)
                {
                    if (Unsafe.Add(ref src, i) == target) count++;
                }

                if (count == 0) return Array.Empty<int>();
                var res = new int[count];
                ref int dst = ref MemoryMarshal.GetReference(res.AsSpan());
                int k = 0;
                for (int i = 0; i < n; i++)
                {
                    if (Unsafe.Add(ref src, i) == target) Unsafe.Add(ref dst, k++) = i;
                }

                return res;
            }
        }

        return engine.TensorNonzero(engine.TensorEquals(labels.AsTensor(), label)).ToArray();
    }

    /// <summary>
    /// The distinct labels other than <paramref name="excluded"/>, in ascending order (the order np.unique gives).
    /// </summary>
    public static T[] OtherLabels(Vector<T> labels, T excluded)
    {
        if (labels.Length == 0)
        {
            return Array.Empty<T>();
        }

        var engine = AiDotNetEngine.Current;
        var distinct = engine.TensorUnique(labels.AsTensor(), sorted: true);
        int[] keep = engine.TensorNonzero(engine.TensorNotEquals(distinct, excluded)).ToArray();
        return engine.TensorIndexSelect(distinct, new Tensor<int>(keep, new[] { keep.Length }), 0).ToArray();
    }

    /// <summary>
    /// The mean of the <paramref name="k"/> smallest (or largest) entries of <paramref name="values"/>.
    /// </summary>
    public static T MeanOfExtremes(Tensor<T> values, int k, bool largest)
    {
        var engine = AiDotNetEngine.Current;
        var (extremes, _) = engine.TopK(values, k, 0, largest);
        return engine.TensorMean(extremes);
    }

    /// <summary>
    /// Euclidean distances from <paramref name="point"/> (length d) to every row of <paramref name="points"/> [n, d].
    /// </summary>
    /// <remarks>
    /// Each row's differences are divided by that row's largest |difference| m before squaring, and the result is
    /// m * sqrt(sum((diff / m)^2)) (the hypot scaling). The squares then lie in [0, 1] and their sum in [1, d], so
    /// a Half distance above 256 stays finite instead of overflowing past 65504, and near rows keep their
    /// precision because every row is scaled by its own m.
    /// </remarks>
    public static Tensor<T> DistancesTo(Tensor<T> points, Tensor<T> point)
    {
        if (IsDirectCpu() && IsDirectTensor(points) && IsDirectTensor(point)
            && points.Rank == 2 && point.Rank == 1 && points.Shape[1] == point.Shape[0]
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            int nRows = points.Shape[0];
            int dim = points.Shape[1];
            var result = new Tensor<T>(new[] { nRows });
            if (nRows > 0)
            {
                if (typeof(T) == typeof(double))
                {
                    ref double ptsRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(points.AsSpan()));
                    ref double ptRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(point.AsSpan()));
                    ref double dstRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                    for (int r = 0; r < nRows; r++)
                    {
                        Unsafe.Add(ref dstRef, r) = HypotDistanceDouble(ref Unsafe.Add(ref ptsRef, r * dim), ref ptRef, dim);
                    }
                }
                else
                {
                    ref float ptsRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(points.AsSpan()));
                    ref float ptRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(point.AsSpan()));
                    ref float dstRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                    for (int r = 0; r < nRows; r++)
                    {
                        Unsafe.Add(ref dstRef, r) = HypotDistanceFloat(ref Unsafe.Add(ref ptsRef, r * dim), ref ptRef, dim);
                    }
                }
            }

            return result;
        }

        var engine = AiDotNetEngine.Current;
        int n = points.Shape[0];
        int d = points.Shape[1];
        var broadcast = engine.TensorBroadcastTo(engine.Reshape(point, new[] { 1, d }), new[] { n, d });
        var diff = engine.TensorSubtract(points, broadcast);

        var rowScale = engine.ReduceMax(engine.TensorAbs(diff), new[] { 1 }, keepDims: false);
        var zeros = new Tensor<T>(new[] { n });
        var positive = engine.TensorGreaterThan(rowScale, NumOps.Zero);
        var safeScale = engine.TensorWhere(positive, rowScale, engine.TensorAddScalar(zeros, NumOps.One));
        var scaled = engine.TensorDivide(
            diff, engine.TensorBroadcastTo(engine.Reshape(safeScale, new[] { n, 1 }), new[] { n, d }));
        var squared = engine.ReduceSum(engine.TensorMultiply(scaled, scaled), new[] { 1 }, keepDims: false);
        return engine.TensorMultiply(rowScale, engine.TensorSqrt(squared));
    }

    /// <summary>
    /// The rows of <paramref name="data"/> at <paramref name="indices"/> as a [count, d] tensor.
    /// </summary>
    public static Tensor<T> Rows(Matrix<T> data, int[] indices)
    {
        if (IsDirectCpu())
        {
            int count = indices.Length;
            int rows = data.Rows;
            int cols = data.Columns;
            bool inRange = true;
            for (int i = 0; i < count; i++)
            {
                int idx = indices[i];
                if ((uint)idx >= (uint)rows) { inRange = false; break; }
            }

            if (inRange)
            {
                var result = new Tensor<T>(new[] { count, cols });
                if (count > 0 && cols > 0)
                {
                    var src = data.AsSpan();
                    var dst = result.AsWritableSpan();
                    for (int i = 0; i < count; i++)
                    {
                        src.Slice(indices[i] * cols, cols).CopyTo(dst.Slice(i * cols, cols));
                    }
                }

                return result;
            }
        }

        var source = Tensor<T>.FromMatrix(data);
        return AiDotNetEngine.Current.TensorIndexSelect(source, new Tensor<int>((int[])indices.Clone(), new[] { indices.Length }), 0);
    }

    /// <summary>
    /// The nearest other row of every row (Euclidean; the lowest index wins ties), or -1 when there is no other row.
    /// </summary>
    public static int[] NearestNeighbors(Matrix<T> data)
    {
        var engine = AiDotNetEngine.Current;
        int rows = data.Rows;
        var neighbors = new int[rows];
        if (rows < 2)
        {
            for (int i = 0; i < rows; i++)
            {
                neighbors[i] = -1;
            }

            return neighbors;
        }

        if (IsDirectCpu() && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            int cols = data.Columns;
            if (cols == 0)
            {
                neighbors[0] = 1;
                return neighbors;
            }

            bool hasNan = false;
            if (typeof(T) == typeof(double))
            {
                ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(data.AsSpan()));
                double[] bestDist = ArrayPool<double>.Shared.Rent(rows);
                try
                {
                    for (int i = 0; i < rows; i++)
                    {
                        bestDist[i] = double.PositiveInfinity;
                        neighbors[i] = i == 0 ? 1 : 0;
                    }

                    for (int i = 0; i < rows && !hasNan; i++)
                    {
                        ref double rowI = ref Unsafe.Add(ref src, i * cols);
                        for (int j = i + 1; j < rows; j++)
                        {
                            double d = HypotDistanceDouble(ref rowI, ref Unsafe.Add(ref src, j * cols), cols);
                            if (double.IsNaN(d)) { hasNan = true; break; }
                            if (d < bestDist[i]) { bestDist[i] = d; neighbors[i] = j; }
                            if (d < bestDist[j]) { bestDist[j] = d; neighbors[j] = i; }
                        }
                    }

                    if (!hasNan) return neighbors;
                }
                finally
                {
                    ArrayPool<double>.Shared.Return(bestDist);
                }
            }
            else
            {
                ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(data.AsSpan()));
                float[] bestDist = ArrayPool<float>.Shared.Rent(rows);
                try
                {
                    for (int i = 0; i < rows; i++)
                    {
                        bestDist[i] = float.PositiveInfinity;
                        neighbors[i] = i == 0 ? 1 : 0;
                    }

                    for (int i = 0; i < rows && !hasNan; i++)
                    {
                        ref float rowI = ref Unsafe.Add(ref src, i * cols);
                        for (int j = i + 1; j < rows; j++)
                        {
                            float d = HypotDistanceFloat(ref rowI, ref Unsafe.Add(ref src, j * cols), cols);
                            if (float.IsNaN(d)) { hasNan = true; break; }
                            if (d < bestDist[i]) { bestDist[i] = d; neighbors[i] = j; }
                            if (d < bestDist[j]) { bestDist[j] = d; neighbors[j] = i; }
                        }
                    }

                    if (!hasNan) return neighbors;
                }
                finally
                {
                    ArrayPool<float>.Shared.Return(bestDist);
                }
            }
        }

        // The row itself is removed from the candidates rather than masked with the largest value of T: an
        // infinite distance (a difference past Half's range) or a tie at that value let the row pick itself.
        var points = Tensor<T>.FromMatrix(data);
        var candidates = new int[rows - 1];
        for (int i = 0; i < rows; i++)
        {
            for (int j = 0, c = 0; j < rows; j++)
            {
                if (j != i)
                {
                    candidates[c++] = j;
                }
            }

            var distances = DistancesTo(points, data.GetRow(i).AsTensor());
            var others = engine.TensorIndexSelect(distances, new Tensor<int>((int[])candidates.Clone(), new[] { rows - 1 }), 0);
            neighbors[i] = candidates[engine.TensorArgMin(others, 0).Data.Span[0]];
        }

        return neighbors;
    }

    /// <summary>
    /// Indices that sort <paramref name="keys"/>, equal keys in ascending index order (a stable sort).
    /// </summary>
    public static int[] StableOrder(Tensor<T> keys, bool descending)
    {
        return CausalTensorHelpers.StableArgsort(keys, descending);
    }

    /// <summary>
    /// The rows and labels at <paramref name="indices"/>, in that order.
    /// </summary>
    public static (Matrix<T> Data, Vector<T> Labels) Select(Matrix<T> data, Vector<T> labels, int[] indices)
    {
        if (IsDirectCpu())
        {
            int count = indices.Length;
            int rows = data.Rows;
            int cols = data.Columns;
            int lblLen = labels.Length;
            bool inRange = true;
            for (int i = 0; i < count; i++)
            {
                int idx = indices[i];
                if ((uint)idx >= (uint)rows || (uint)idx >= (uint)lblLen) { inRange = false; break; }
            }

            if (inRange)
            {
                var outData = new Matrix<T>(count, cols);
                var outLabels = new Vector<T>(count);
                if (count > 0)
                {
                    var srcData = data.AsSpan();
                    var dstData = outData.AsWritableSpan();
                    var srcLbl = labels.AsSpan();
                    var dstLbl = outLabels.AsWritableSpan();
                    for (int i = 0; i < count; i++)
                    {
                        int idx = indices[i];
                        if (cols > 0)
                        {
                            srcData.Slice(idx * cols, cols).CopyTo(dstData.Slice(i * cols, cols));
                        }

                        dstLbl[i] = srcLbl[idx];
                    }
                }

                return (outData, outLabels);
            }
        }

        var engine = AiDotNetEngine.Current;
        var index = new Tensor<int>((int[])indices.Clone(), new[] { indices.Length });
        var selectedData = engine.TensorIndexSelect(Tensor<T>.FromMatrix(data), index, 0).ToMatrix();
        var selectedLabels = engine.TensorIndexSelect(labels.AsTensor(), index, 0).ToVector();
        return (selectedData, selectedLabels);
    }

    private static double HypotDistanceDouble(ref double a, ref double b, int dim)
    {
        double scale = 0.0;
        for (int c = 0; c < dim; c++)
        {
            double ad = Math.Abs(Unsafe.Add(ref a, c) - Unsafe.Add(ref b, c));
            if (double.IsNaN(ad) || ad > scale) scale = ad;
        }

        if (!(scale > 0.0)) return scale;
        if (double.IsInfinity(scale)) return scale;
        double inv = 1.0 / scale;
        double sum = 0.0;
        for (int c = 0; c < dim; c++)
        {
            double q = (Unsafe.Add(ref a, c) - Unsafe.Add(ref b, c)) * inv;
            sum += q * q;
        }

        return scale * Math.Sqrt(sum);
    }

    private static float HypotDistanceFloat(ref float a, ref float b, int dim)
    {
        float scale = 0.0f;
        for (int c = 0; c < dim; c++)
        {
            float ad = Math.Abs(Unsafe.Add(ref a, c) - Unsafe.Add(ref b, c));
            if (float.IsNaN(ad) || ad > scale) scale = ad;
        }

        if (!(scale > 0.0f)) return scale;
        if (float.IsInfinity(scale)) return scale;
        float inv = 1.0f / scale;
        float sum = 0.0f;
        for (int c = 0; c < dim; c++)
        {
            float q = (Unsafe.Add(ref a, c) - Unsafe.Add(ref b, c)) * inv;
            sum += q * q;
        }

        return scale * (float)Math.Sqrt(sum);
    }
}
