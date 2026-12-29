using System;
using System.Buffers;
using System.Collections.Generic;
using System.Linq;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using AiDotNet.AnomalyDetection;
using AiDotNet.Helpers;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Preprocessing.DimensionalityReduction;

/// <summary>
/// Whole-array building blocks shared by the dimensionality-reduction transformers: centering, covariance,
/// distances, neighbour selection and the symmetric eigen solve, all generic in <typeparamref name="T"/>.
/// </summary>
/// <remarks>
/// Every member works on <see cref="Tensor{T}"/> through <see cref="AiDotNetEngine.Current"/>, so the transformers
/// never stage numeric data in <c>double</c> buffers. The engine sort is not documented as stable, so every ordering
/// goes through <see cref="AnomalyTensorOps.StableSortRows{T}"/>, which keeps equal keys in increasing index order
/// (the same tie order as LINQ <c>OrderBy</c>/<c>OrderByDescending</c>).
/// </remarks>
internal static class DimensionalityReductionOps
{
    private static IEngine Engine => AiDotNetEngine.Current;

    private static bool CanUseDirectCpu<T>()
        => AiDotNetEngine.Current.GetType() == typeof(CpuEngine)
            && !GraphMode.IsActive
            && GradientTape<T>.Current is null;

    private static bool CanUseDirectCpuReal<T>()
        => CanUseDirectCpu<T>() && (typeof(T) == typeof(double) || typeof(T) == typeof(float));

    private static bool IsDense<T>(Tensor<T> tensor)
        => tensor is not SparseTensor<T> && tensor.IsContiguous && !tensor.HasPendingGpuData;

    /// <summary>The smallest positive normal Half, 2^-14.</summary>
    private const double HalfSmallestNormal = 6.103515625e-05;

    /// <summary>
    /// <paramref name="epsilon"/> as a T, raised to the smallest positive normal Half when T is Half. Half cannot hold
    /// 1e-10 (it rounds to 0), which turns "below epsilon" guards off and "+ epsilon" floors back into divisions by
    /// zero; float, double and decimal keep <paramref name="epsilon"/> unchanged.
    /// </summary>
    internal static T Tolerance<T>(double epsilon) =>
        MathHelper.GetNumericOperations<T>().FromDouble(
            typeof(T) == typeof(Half) ? Math.Max(epsilon, HalfSmallestNormal) : epsilon);

    /// <summary>Wraps an index list as a rank-1 index tensor.</summary>
    internal static Tensor<int> IndexTensor(int[] indices) => new Tensor<int>(indices, new[] { indices.Length });

    /// <summary>The indices <c>0 .. count - 1</c> as a rank-1 index tensor.</summary>
    internal static Tensor<int> Range(int count)
    {
        var arr = new int[count];
        for (int i = 0; i < count; i++) arr[i] = i;
        return new Tensor<int>(arr, new[] { count });
    }

    /// <summary>A rank-1 tensor of <paramref name="length"/> copies of <paramref name="value"/>.</summary>
    internal static Tensor<T> Full<T>(int length, T value) => Tensor<T>.CreateDefault(new[] { length }, value);

    /// <summary>A tensor of the given shape filled with <paramref name="value"/>.</summary>
    internal static Tensor<T> Full<T>(int[] shape, T value) => Tensor<T>.CreateDefault(shape, value);

    /// <summary>A 0-d-like single element tensor (shape [1]) holding <paramref name="value"/>.</summary>
    internal static Tensor<T> Scalar<T>(T value) => Tensor<T>.CreateDefault(new[] { 1 }, value);

    /// <summary>Column means of a [n, p] tensor as a [p] tensor.</summary>
    internal static Tensor<T> ColumnMeans<T>(Tensor<T> x) => Engine.ReduceMean(x, new[] { 0 }, false);

    /// <summary>Column sums of a [n, p] tensor as a [p] tensor.</summary>
    internal static Tensor<T> ColumnSums<T>(Tensor<T> x) => Engine.ReduceSum(x, new[] { 0 }, false);

    /// <summary>Row sums of a [n, p] tensor as a [n] tensor.</summary>
    internal static Tensor<T> RowSums<T>(Tensor<T> x) => Engine.ReduceSum(x, new[] { 1 }, false);

    /// <summary>Reshapes a [p] tensor to a [1, p] row so it broadcasts over the rows of a matrix.</summary>
    internal static Tensor<T> AsRow<T>(Tensor<T> v) => Engine.Reshape(v, new[] { 1, v.Length });

    /// <summary>Reshapes a [n] tensor to a [n, 1] column so it broadcasts over the columns of a matrix.</summary>
    internal static Tensor<T> AsColumn<T>(Tensor<T> v) => Engine.Reshape(v, new[] { v.Length, 1 });

    /// <summary>x - row for every row of x (row is [p]).</summary>
    internal static Tensor<T> SubtractRow<T>(Tensor<T> x, Tensor<T> row) => Engine.TensorSubtract(x, AsRow(row));

    /// <summary>x + row for every row of x (row is [p]).</summary>
    internal static Tensor<T> AddRow<T>(Tensor<T> x, Tensor<T> row) => Engine.TensorAdd(x, AsRow(row));

    /// <summary>Scales column j of x by scale[j].</summary>
    internal static Tensor<T> ScaleColumns<T>(Tensor<T> x, Tensor<T> scale) => Engine.TensorMultiply(x, AsRow(scale));

    /// <summary>Scales row i of x by scale[i].</summary>
    internal static Tensor<T> ScaleRows<T>(Tensor<T> x, Tensor<T> scale) => Engine.TensorMultiply(x, AsColumn(scale));

    /// <summary>a^T b.</summary>
    internal static Tensor<T> TransposeMatMul<T>(Tensor<T> a, Tensor<T> b) => Engine.TensorMatMul(Engine.TensorTranspose(a), b);

    /// <summary>a b^T.</summary>
    internal static Tensor<T> MatMulTranspose<T>(Tensor<T> a, Tensor<T> b) => Engine.TensorMatMul(a, Engine.TensorTranspose(b));

    /// <summary>(a + a^T) / 2, removing the rounding asymmetry a blocked matmul can leave in a Gram matrix.</summary>
    internal static Tensor<T> Symmetrize<T>(Tensor<T> a)
    {
        if (CanUseDirectCpuReal<T>() && IsDense(a) && a.Rank == 2 && a.Shape[0] == a.Shape[1])
        {
            int n = a.Shape[0];
            var outArr = new T[checked(n * n)];
            if (typeof(T) == typeof(double))
            {
                ref double sRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(a.AsSpan()));
                ref double dRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(outArr.AsSpan()));
                for (int i = 0; i < n; i++)
                {
                    int rowOff = i * n;
                    Unsafe.Add(ref dRef, rowOff + i) = Unsafe.Add(ref sRef, rowOff + i);
                    for (int j = i + 1; j < n; j++)
                    {
                        double v = (Unsafe.Add(ref sRef, rowOff + j) + Unsafe.Add(ref sRef, j * n + i)) * 0.5;
                        Unsafe.Add(ref dRef, rowOff + j) = v;
                        Unsafe.Add(ref dRef, j * n + i) = v;
                    }
                }
            }
            else
            {
                ref float sRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(a.AsSpan()));
                ref float dRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(outArr.AsSpan()));
                for (int i = 0; i < n; i++)
                {
                    int rowOff = i * n;
                    Unsafe.Add(ref dRef, rowOff + i) = Unsafe.Add(ref sRef, rowOff + i);
                    for (int j = i + 1; j < n; j++)
                    {
                        float v = (Unsafe.Add(ref sRef, rowOff + j) + Unsafe.Add(ref sRef, j * n + i)) * 0.5f;
                        Unsafe.Add(ref dRef, rowOff + j) = v;
                        Unsafe.Add(ref dRef, j * n + i) = v;
                    }
                }
            }

            return new Tensor<T>(outArr, new[] { n, n });
        }

        var numOps = MathHelper.GetNumericOperations<T>();
        return Engine.TensorMultiplyScalar(Engine.TensorAdd(a, Engine.TensorTranspose(a)), numOps.FromDouble(0.5));
    }

    /// <summary>The [n, n] identity.</summary>
    internal static Tensor<T> Identity<T>(int n) => Engine.TensorEye<T>(n);

    /// <summary>
    /// Eigen-decomposition of a symmetric matrix. Eigenvalues are ordered by value (descending or ascending, ties in
    /// index order) and the eigenvectors are the matching columns, each signed like scikit-learn's svd_flip so its
    /// largest-magnitude entry is positive (see <see cref="AlignColumnSigns{T}"/>).
    /// </summary>
    internal static (Tensor<T> Values, Tensor<T> Vectors) SymmetricEigen<T>(Tensor<T> a, bool descending)
    {
        BuildCancellation.ThrowIfRequested();
        var engine = Engine;
        var (values, vectors) = LinalgDispatch<T>.Eigh(Symmetrize(a));
        var order = AnomalyTensorOps.StableOrder(values, descending);
        return (engine.TensorIndexSelect(values, order, 0), AlignColumnSigns(engine.TensorIndexSelect(vectors, order, 1)));
    }

    /// <summary>
    /// Signs every column so that its largest-magnitude entry (the first among equal magnitudes) is positive, as
    /// scikit-learn's svd_flip does for PCA, TruncatedSVD, IncrementalPCA and KernelPCA and
    /// _deterministic_vector_sign_flip does for spectral embeddings.
    /// </summary>
    internal static Tensor<T> AlignColumnSigns<T>(Tensor<T> columns)
    {
        if (CanUseDirectCpuReal<T>() && IsDense(columns) && columns.Rank == 2 && columns.Shape[0] > 0 && columns.Shape[1] > 0)
        {
            int m = columns.Shape[0];
            int n = columns.Shape[1];
            var outArr = new T[checked(m * n)];
            if (typeof(T) == typeof(double))
            {
                ref double sRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(columns.AsSpan()));
                ref double dRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(outArr.AsSpan()));
                double[] maxAbs = ArrayPool<double>.Shared.Rent(n);
                bool[] neg = ArrayPool<bool>.Shared.Rent(n);
                try
                {
                    for (int j = 0; j < n; j++)
                    {
                        double v = Unsafe.Add(ref sRef, j);
                        if (double.IsNaN(v)) goto Fallback;
                        maxAbs[j] = Math.Abs(v);
                        neg[j] = v < 0.0;
                    }

                    for (int i = 1; i < m; i++)
                    {
                        int rowOff = i * n;
                        for (int j = 0; j < n; j++)
                        {
                            double v = Unsafe.Add(ref sRef, rowOff + j);
                            if (double.IsNaN(v)) goto Fallback;
                            double av = Math.Abs(v);
                            if (av > maxAbs[j])
                            {
                                maxAbs[j] = av;
                                neg[j] = v < 0.0;
                            }
                        }
                    }

                    for (int i = 0; i < m; i++)
                    {
                        int rowOff = i * n;
                        for (int j = 0; j < n; j++)
                        {
                            double v = Unsafe.Add(ref sRef, rowOff + j);
                            Unsafe.Add(ref dRef, rowOff + j) = neg[j] ? -v : v;
                        }
                    }

                    return new Tensor<T>(outArr, new[] { m, n });
                }
                finally
                {
                    ArrayPool<double>.Shared.Return(maxAbs);
                    ArrayPool<bool>.Shared.Return(neg);
                }
            }
            else
            {
                ref float sRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(columns.AsSpan()));
                ref float dRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(outArr.AsSpan()));
                float[] maxAbs = ArrayPool<float>.Shared.Rent(n);
                bool[] neg = ArrayPool<bool>.Shared.Rent(n);
                try
                {
                    for (int j = 0; j < n; j++)
                    {
                        float v = Unsafe.Add(ref sRef, j);
                        if (float.IsNaN(v)) goto Fallback;
                        maxAbs[j] = Math.Abs(v);
                        neg[j] = v < 0f;
                    }

                    for (int i = 1; i < m; i++)
                    {
                        int rowOff = i * n;
                        for (int j = 0; j < n; j++)
                        {
                            float v = Unsafe.Add(ref sRef, rowOff + j);
                            if (float.IsNaN(v)) goto Fallback;
                            float av = Math.Abs(v);
                            if (av > maxAbs[j])
                            {
                                maxAbs[j] = av;
                                neg[j] = v < 0f;
                            }
                        }
                    }

                    for (int i = 0; i < m; i++)
                    {
                        int rowOff = i * n;
                        for (int j = 0; j < n; j++)
                        {
                            float v = Unsafe.Add(ref sRef, rowOff + j);
                            Unsafe.Add(ref dRef, rowOff + j) = neg[j] ? -v : v;
                        }
                    }

                    return new Tensor<T>(outArr, new[] { m, n });
                }
                finally
                {
                    ArrayPool<float>.Shared.Return(maxAbs);
                    ArrayPool<bool>.Shared.Return(neg);
                }
            }
        }

    Fallback:
        var engine = Engine;
        return engine.TensorTranspose(AnomalyTensorOps.WithLargestComponentPositive(engine.TensorTranspose(columns)));
    }

    /// <summary>
    /// Euclidean distances between the rows of a [n, p] and b [m, p] (direct differences, no Gram expansion).
    /// </summary>
    internal static Tensor<T> EuclideanDistances<T>(Tensor<T> a, Tensor<T> b)
    {
        var engine = Engine;
        var numOps = MathHelper.GetNumericOperations<T>();
        double largest = Math.Max(
            a.Length == 0 ? 0.0 : numOps.ToDouble(engine.TensorMaxValue(engine.TensorAbs(a))),
            b.Length == 0 ? 0.0 : numOps.ToDouble(engine.TensorMaxValue(engine.TensorAbs(b))));
        if (largest <= 0 || double.IsNaN(largest) || double.IsInfinity(largest))
        {
            return engine.TensorCDist(a, b, 2.0);
        }

        T scale = numOps.FromDouble(Math.Pow(2.0, Math.Ceiling(Math.Log(largest, 2.0))));
        var distances = engine.TensorCDist(engine.TensorDivideScalar(a, scale), engine.TensorDivideScalar(b, scale), 2.0);
        return engine.TensorMultiplyScalar(distances, scale);
    }

    /// <summary>Squared Euclidean distances between the rows of a and b.</summary>
    internal static Tensor<T> SquaredDistances<T>(Tensor<T> a, Tensor<T> b) => Engine.TensorSquare(Engine.TensorCDist(a, b, 2.0));

    /// <summary>
    /// For every row i of a square distance matrix, the indices of the <paramref name="k"/> smallest entries
    /// excluding the diagonal, nearest first, ties in index order (LINQ <c>Where(j != i).OrderBy(d).Take(k)</c>).
    /// </summary>
    internal static Tensor<int> NearestNeighbors<T>(Tensor<T> distances, int k)
    {
        int n = distances.Shape[0];
        int take = Math.Min(k, n - 1);
        if (CanUseDirectCpuReal<T>() && IsDense(distances) && distances.Rank == 2 && distances.Shape[1] == n && take > 0)
        {
            var outArr = new int[checked(n * take)];
            if (take > NearestNeighborsInsertionLimit)
            {
                // Insertion into the sorted top-take list shifts up to take entries per candidate, O(n^2 * take)
                // over the matrix (k = n - 1 on 2,000 ascending points is over a billion shifts); sort each row.
                if (NearestNeighborsBySort(distances, n, take, outArr))
                    return new Tensor<int>(outArr, new[] { n, take });
                goto Fallback;
            }

            if (typeof(T) == typeof(double))
            {
                double[] bestVals = ArrayPool<double>.Shared.Rent(take);
                int[] bestIdx = ArrayPool<int>.Shared.Rent(take);
                try
                {
                    ref double sRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(distances.AsSpan()));
                    ref int oRef = ref MemoryMarshal.GetReference(outArr.AsSpan());
                    for (int i = 0; i < n; i++)
                    {
                        int rowOff = i * n;
                        int count = 0;
                        for (int j = 0; j < n; j++)
                        {
                            if (j == i) continue;
                            double d = Unsafe.Add(ref sRef, rowOff + j);
                            if (double.IsNaN(d)) goto Fallback;
                            if (count < take)
                            {
                                int pos = count;
                                while (pos > 0 && bestVals[pos - 1] > d)
                                {
                                    bestVals[pos] = bestVals[pos - 1];
                                    bestIdx[pos] = bestIdx[pos - 1];
                                    pos--;
                                }

                                bestVals[pos] = d;
                                bestIdx[pos] = j;
                                count++;
                            }
                            else if (d < bestVals[take - 1])
                            {
                                int pos = take - 1;
                                while (pos > 0 && bestVals[pos - 1] > d)
                                {
                                    bestVals[pos] = bestVals[pos - 1];
                                    bestIdx[pos] = bestIdx[pos - 1];
                                    pos--;
                                }

                                bestVals[pos] = d;
                                bestIdx[pos] = j;
                            }
                        }

                        int dstOff = i * take;
                        for (int t = 0; t < take; t++) Unsafe.Add(ref oRef, dstOff + t) = bestIdx[t];
                    }

                    return new Tensor<int>(outArr, new[] { n, take });
                }
                finally
                {
                    ArrayPool<double>.Shared.Return(bestVals);
                    ArrayPool<int>.Shared.Return(bestIdx);
                }
            }
            else
            {
                float[] bestVals = ArrayPool<float>.Shared.Rent(take);
                int[] bestIdx = ArrayPool<int>.Shared.Rent(take);
                try
                {
                    ref float sRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(distances.AsSpan()));
                    ref int oRef = ref MemoryMarshal.GetReference(outArr.AsSpan());
                    for (int i = 0; i < n; i++)
                    {
                        int rowOff = i * n;
                        int count = 0;
                        for (int j = 0; j < n; j++)
                        {
                            if (j == i) continue;
                            float d = Unsafe.Add(ref sRef, rowOff + j);
                            if (float.IsNaN(d)) goto Fallback;
                            if (count < take)
                            {
                                int pos = count;
                                while (pos > 0 && bestVals[pos - 1] > d)
                                {
                                    bestVals[pos] = bestVals[pos - 1];
                                    bestIdx[pos] = bestIdx[pos - 1];
                                    pos--;
                                }

                                bestVals[pos] = d;
                                bestIdx[pos] = j;
                                count++;
                            }
                            else if (d < bestVals[take - 1])
                            {
                                int pos = take - 1;
                                while (pos > 0 && bestVals[pos - 1] > d)
                                {
                                    bestVals[pos] = bestVals[pos - 1];
                                    bestIdx[pos] = bestIdx[pos - 1];
                                    pos--;
                                }

                                bestVals[pos] = d;
                                bestIdx[pos] = j;
                            }
                        }

                        int dstOff = i * take;
                        for (int t = 0; t < take; t++) Unsafe.Add(ref oRef, dstOff + t) = bestIdx[t];
                    }

                    return new Tensor<int>(outArr, new[] { n, take });
                }
                finally
                {
                    ArrayPool<float>.Shared.Return(bestVals);
                    ArrayPool<int>.Shared.Return(bestIdx);
                }
            }
        }

    Fallback:
        var engine = Engine;
        var numOps = MathHelper.GetNumericOperations<T>();
        var masked = distances.Clone();
        engine.TensorFillDiagonalInPlace(masked, numOps.FromDouble(double.PositiveInfinity));
        var order = AnomalyTensorOps.StableSortRows(masked, descending: false).Order;
        return take == n ? order : engine.TensorNarrow(order, 1, 0, take).Contiguous();
    }

    /// <summary>Above this many neighbours <see cref="NearestNeighbors{T}"/> sorts each row instead of inserting.</summary>
    private const int NearestNeighborsInsertionLimit = 32;

    /// <summary>
    /// The sorted form of <see cref="NearestNeighbors{T}"/> for float or double: each row's off-diagonal entries
    /// are sorted by (distance, index) and the first <paramref name="take"/> indices written to
    /// <paramref name="outArr"/>. Float distances widen to double exactly, so order and ties are unchanged.
    /// Returns false on a NaN distance so the caller takes the engine path.
    /// </summary>
    private static bool NearestNeighborsBySort<T>(Tensor<T> distances, int n, int take, int[] outArr)
    {
        int cand = n - 1;
        double[] keys = ArrayPool<double>.Shared.Rent(cand);
        int[] idx = ArrayPool<int>.Shared.Rent(cand);
        try
        {
            ref T sRef = ref MemoryMarshal.GetReference(distances.AsSpan());
            for (int i = 0; i < n; i++)
            {
                int rowOff = i * n;
                int c = 0;
                for (int j = 0; j < n; j++)
                {
                    if (j == i) continue;
                    ref T cell = ref Unsafe.Add(ref sRef, rowOff + j);
                    double d = typeof(T) == typeof(double) ? Unsafe.As<T, double>(ref cell) : Unsafe.As<T, float>(ref cell);
                    if (double.IsNaN(d)) return false;
                    keys[c] = d;
                    idx[c] = j;
                    c++;
                }

                Array.Sort(keys, idx, 0, cand);

                // Array.Sort is not stable: restore index order inside every run of equal distances that reaches
                // into the first take positions.
                int start = 0;
                while (start < take)
                {
                    int end = start + 1;
                    while (end < cand && keys[end] == keys[start]) end++;
                    if (end - start > 1) Array.Sort(idx, start, end - start);
                    start = end;
                }

                Array.Copy(idx, 0, outArr, i * take, take);
            }

            return true;
        }
        finally
        {
            ArrayPool<double>.Shared.Return(keys);
            ArrayPool<int>.Shared.Return(idx);
        }
    }

    /// <summary>Gathers source[i, indices[i, j]] for a [n, k] index matrix: row i takes its own columns.</summary>
    internal static Tensor<T> TakeRows<T>(Tensor<T> source, Tensor<int> indices) => Engine.TensorTakeAlongDim(source, indices, 1);

    /// <summary>
    /// Scatters a [n, k] value matrix into a dense [n, n] matrix at (i, indices[i, j]); other entries are
    /// <paramref name="fill"/>.
    /// </summary>
    internal static Tensor<T> ScatterRows<T>(Tensor<int> indices, Tensor<T> values, int n, T fill)
    {
        if (CanUseDirectCpu<T>() && IsDense(indices) && IsDense(values)
            && indices.Rank == 2 && values.Rank == 2
            && indices.Shape[0] == values.Shape[0] && indices.Shape[1] == values.Shape[1])
        {
            int rows = indices.Shape[0];
            int k = indices.Shape[1];
            var outArr = new T[checked(rows * n)];
            outArr.AsSpan().Fill(fill);
            var iSpan = indices.AsSpan();
            var vSpan = values.AsSpan();
            for (int i = 0; i < rows; i++)
            {
                int inOff = i * k;
                int outOff = i * n;
                for (int j = 0; j < k; j++)
                {
                    int col = iSpan[inOff + j];
                    if ((uint)col >= (uint)n) goto Fallback;
                    outArr[outOff + col] = vSpan[inOff + j];
                }
            }

            return new Tensor<T>(outArr, new[] { rows, n });
        }

    Fallback:
        var dense = Full(new[] { indices.Shape[0], n }, fill);
        return Engine.TensorScatter(dense, indices, values, 1);
    }

    /// <summary>Selects the given rows of a matrix.</summary>
    internal static Tensor<T> SelectRows<T>(Tensor<T> x, Tensor<int> rows) => Engine.TensorIndexSelect(x, rows, 0);

    /// <summary>Selects the given columns of a matrix.</summary>
    internal static Tensor<T> SelectColumns<T>(Tensor<T> x, Tensor<int> columns) => Engine.TensorIndexSelect(x, columns, 1);

    /// <summary>The first <paramref name="count"/> columns of a matrix.</summary>
    internal static Tensor<T> FirstColumns<T>(Tensor<T> x, int count) => Engine.TensorNarrow(x, 1, 0, count);

    /// <summary>The first <paramref name="count"/> rows of a matrix.</summary>
    internal static Tensor<T> FirstRows<T>(Tensor<T> x, int count) => Engine.TensorNarrow(x, 0, 0, count);

    /// <summary>Row-major [rows, columns] uniform [0, 1) draws consuming <paramref name="random"/> like a nested NextDouble loop.</summary>
    internal static Tensor<T> Uniform<T>(Random random, int rows, int columns)
    {
        if (CanUseDirectCpuReal<T>() && rows >= 0 && columns >= 0)
        {
            int total = checked(rows * columns);
            var outArr = new T[total];
            if (typeof(T) == typeof(double))
            {
                ref double dRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(outArr.AsSpan()));
                for (int i = 0; i < total; i++) Unsafe.Add(ref dRef, i) = random.NextDouble();
            }
            else
            {
                ref float dRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(outArr.AsSpan()));
                for (int i = 0; i < total; i++) Unsafe.Add(ref dRef, i) = (float)random.NextDouble();
            }

            return new Tensor<T>(outArr, new[] { rows, columns });
        }

        return Tensor<T>.FromMatrix(Matrix<T>.CreateRandom(random, rows, columns));
    }

    /// <summary>
    /// The start vectors of a deflated power iteration drawn like the original scalar code: <paramref name="count"/>
    /// rows of <paramref name="length"/> values NextDouble() - <paramref name="offset"/>, consuming
    /// <paramref name="random"/> in that order.
    /// </summary>
    internal static Tensor<T> PowerIterationStarts<T>(Random random, int count, int length, double offset)
    {
        if (CanUseDirectCpuReal<T>() && count >= 0 && length >= 0)
        {
            int total = checked(count * length);
            var outArr = new T[total];
            if (typeof(T) == typeof(double))
            {
                ref double dRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(outArr.AsSpan()));
                for (int i = 0; i < total; i++) Unsafe.Add(ref dRef, i) = random.NextDouble() - offset;
            }
            else
            {
                ref float dRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(outArr.AsSpan()));
                float off = (float)offset;
                for (int i = 0; i < total; i++) Unsafe.Add(ref dRef, i) = (float)random.NextDouble() - off;
            }

            return new Tensor<T>(outArr, new[] { count, length });
        }

        return Engine.TensorSubtractScalar(Uniform<T>(random, count, length), MathHelper.GetNumericOperations<T>().FromDouble(offset));
    }

    /// <summary>
    /// Power iteration start vectors where component k drew from its own generator seeded with
    /// <paramref name="seed"/> + k.
    /// </summary>
    internal static Tensor<T> SeededPowerIterationStarts<T>(int seed, int count, int length, double offset)
    {
        if (CanUseDirectCpuReal<T>() && count >= 0 && length >= 0)
        {
            var outArr = new T[checked(count * length)];
            if (typeof(T) == typeof(double))
            {
                ref double dRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(outArr.AsSpan()));
                for (int k = 0; k < count; k++)
                {
                    var rng = RandomHelper.CreateSeededRandom(seed + k);
                    int off = k * length;
                    for (int i = 0; i < length; i++) Unsafe.Add(ref dRef, off + i) = rng.NextDouble() - offset;
                }
            }
            else
            {
                ref float dRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(outArr.AsSpan()));
                float offF = (float)offset;
                for (int k = 0; k < count; k++)
                {
                    var rng = RandomHelper.CreateSeededRandom(seed + k);
                    int off = k * length;
                    for (int i = 0; i < length; i++) Unsafe.Add(ref dRef, off + i) = (float)rng.NextDouble() - offF;
                }
            }

            return new Tensor<T>(outArr, new[] { count, length });
        }

        var rows = new Tensor<T>[count];
        for (int k = 0; k < count; k++)
            rows[k] = PowerIterationStarts<T>(RandomHelper.CreateSeededRandom(seed + k), 1, length, offset);
        return Engine.TensorConcatenate(rows, 0);
    }

    /// <summary>
    /// Gives the first starts.Shape[0] eigenvector columns of <paramref name="vectors"/> the sign power iteration
    /// converges to from the matching start row (non-negative dot product), later columns are unchanged.
    /// </summary>
    internal static Tensor<T> MatchStartSigns<T>(Tensor<T> vectors, Tensor<T> starts)
    {
        int count = Math.Min(starts.Shape[0], vectors.Shape[1]);
        if (CanUseDirectCpuReal<T>() && IsDense(vectors) && IsDense(starts)
            && vectors.Rank == 2 && starts.Rank == 2 && starts.Shape[1] == vectors.Shape[0])
        {
            int m = vectors.Shape[0];
            int n = vectors.Shape[1];
            var outArr = new T[checked(m * n)];
            bool[] flip = ArrayPool<bool>.Shared.Rent(count);
            try
            {
                if (typeof(T) == typeof(double))
                {
                    ref double vRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(vectors.AsSpan()));
                    ref double sRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(starts.AsSpan()));
                    ref double dRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(outArr.AsSpan()));
                    for (int j = 0; j < count; j++)
                    {
                        double dot = 0.0;
                        int sOff = j * m;
                        for (int i = 0; i < m; i++) dot += Unsafe.Add(ref vRef, i * n + j) * Unsafe.Add(ref sRef, sOff + i);
                        flip[j] = dot < 0.0;
                    }

                    for (int i = 0; i < m; i++)
                    {
                        int rowOff = i * n;
                        for (int j = 0; j < count; j++)
                        {
                            double v = Unsafe.Add(ref vRef, rowOff + j);
                            Unsafe.Add(ref dRef, rowOff + j) = flip[j] ? -v : v;
                        }

                        for (int j = count; j < n; j++)
                        {
                            Unsafe.Add(ref dRef, rowOff + j) = Unsafe.Add(ref vRef, rowOff + j);
                        }
                    }
                }
                else
                {
                    ref float vRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(vectors.AsSpan()));
                    ref float sRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(starts.AsSpan()));
                    ref float dRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(outArr.AsSpan()));
                    for (int j = 0; j < count; j++)
                    {
                        float dot = 0f;
                        int sOff = j * m;
                        for (int i = 0; i < m; i++) dot += Unsafe.Add(ref vRef, i * n + j) * Unsafe.Add(ref sRef, sOff + i);
                        flip[j] = dot < 0f;
                    }

                    for (int i = 0; i < m; i++)
                    {
                        int rowOff = i * n;
                        for (int j = 0; j < count; j++)
                        {
                            float v = Unsafe.Add(ref vRef, rowOff + j);
                            Unsafe.Add(ref dRef, rowOff + j) = flip[j] ? -v : v;
                        }

                        for (int j = count; j < n; j++)
                        {
                            Unsafe.Add(ref dRef, rowOff + j) = Unsafe.Add(ref vRef, rowOff + j);
                        }
                    }
                }

                return new Tensor<T>(outArr, new[] { m, n });
            }
            finally
            {
                ArrayPool<bool>.Shared.Return(flip);
            }
        }

        var engine = Engine;
        var numOps = MathHelper.GetNumericOperations<T>();
        var lead = FirstColumns(vectors, count);
        var dots = engine.ReduceSum(
            engine.TensorMultiply(lead, engine.TensorTranspose(FirstRows(starts, count))), new[] { 0 }, true);
        var negative = engine.TensorLessThan(dots, numOps.Zero);
        var sign = engine.TensorAddScalar(engine.TensorMultiplyScalar(negative, numOps.FromDouble(-2.0)), numOps.One);
        lead = engine.TensorMultiply(lead, sign);
        return count == vectors.Shape[1]
            ? lead
            : engine.TensorConcatenate(new[] { lead, engine.TensorNarrow(vectors, 1, count, vectors.Shape[1] - count) }, 1);
    }

    /// <summary>
    /// Row-major [rows, columns] standard normal draws consuming <paramref name="random"/> exactly like a nested
    /// loop of <c>RandomExtensions.NextGaussian</c>: two NextDouble values per entry (u1 then u2),
    /// z = sqrt(-2 ln max(u1, double.Epsilon)) sin(2 pi u2).
    /// </summary>
    internal static Tensor<T> StandardNormal<T>(Random random, int rows, int columns)
    {
        if (CanUseDirectCpuReal<T>() && rows >= 0 && columns >= 0)
        {
            int total = checked(rows * columns);
            var outArr = new T[total];
            const double twoPi = 2.0 * Math.PI;
            if (typeof(T) == typeof(double))
            {
                ref double dRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(outArr.AsSpan()));
                for (int i = 0; i < total; i++)
                {
                    double u1 = random.NextDouble();
                    double u2 = random.NextDouble();
                    if (u1 < double.Epsilon) u1 = double.Epsilon;
                    Unsafe.Add(ref dRef, i) = Math.Sqrt(Math.Log(u1) * -2.0) * Math.Sin(u2 * twoPi);
                }
            }
            else
            {
                ref float dRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(outArr.AsSpan()));
                const float epsF = (float)double.Epsilon;
                const float twoPiF = (float)twoPi;
                for (int i = 0; i < total; i++)
                {
                    float u1 = (float)random.NextDouble();
                    float u2 = (float)random.NextDouble();
                    if (u1 < epsF) u1 = epsF;
                    float radius = (float)Math.Sqrt((float)Math.Log(u1) * -2f);
                    float angle = (float)Math.Sin(u2 * twoPiF);
                    Unsafe.Add(ref dRef, i) = radius * angle;
                }
            }

            return new Tensor<T>(outArr, new[] { rows, columns });
        }

        var engine = Engine;
        var numOps = MathHelper.GetNumericOperations<T>();
        var draws = engine.Reshape(Uniform<T>(random, rows * columns, 2), new[] { rows * columns, 2 });
        var u1T = engine.TensorClampMin(engine.TensorSliceAxis(draws, 1, 0), Tolerance<T>(double.Epsilon));
        var u2T = engine.TensorSliceAxis(draws, 1, 1);
        var radiusT = engine.TensorSqrt(engine.TensorMultiplyScalar(engine.TensorLog(u1T), numOps.FromDouble(-2.0)));
        var angleT = engine.TensorSin(engine.TensorMultiplyScalar(u2T, numOps.FromDouble(2.0 * Math.PI)));
        return engine.Reshape(engine.TensorMultiply(radiusT, angleT), new[] { rows, columns });
    }

    /// <summary>Solves a x = b for a square a and a [n] or [n, m] right-hand side by LU with partial pivoting.</summary>
    internal static Tensor<T> Solve<T>(Tensor<T> a, Tensor<T> b)
    {
        if (b.Rank == 1)
            return Engine.Reshape(LinalgDispatch<T>.SolveEx(a, Engine.Reshape(b, new[] { b.Shape[0], 1 })).Result, new[] { b.Shape[0] });
        return LinalgDispatch<T>.SolveEx(a, b).Result;
    }

    /// <summary>The inverse of a square matrix by LU with partial pivoting.</summary>
    internal static Tensor<T> Inverse<T>(Tensor<T> a) => Solve(a, Identity<T>(a.Shape[0]));

    /// <summary>A loop-level constant (step size, weight) as T; one conversion per iteration, not per element.</summary>
    internal static T Constant<T>(double value) => MathHelper.GetNumericOperations<T>().FromDouble(value);

    /// <summary>Euclidean (Frobenius) norm of a tensor.</summary>
    internal static T Norm<T>(Tensor<T> x)
    {
        if (CanUseDirectCpuReal<T>() && IsDense(x))
        {
            int n = x.Length;
            if (typeof(T) == typeof(double))
            {
                ref double sRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(x.AsSpan()));
                double sum = 0.0;
                for (int i = 0; i < n; i++)
                {
                    double v = Unsafe.Add(ref sRef, i);
                    sum += v * v;
                }

                double norm = Math.Sqrt(sum);
                return Unsafe.As<double, T>(ref norm);
            }
            else
            {
                ref float sRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(x.AsSpan()));
                float sum = 0f;
                for (int i = 0; i < n; i++)
                {
                    float v = Unsafe.Add(ref sRef, i);
                    sum += v * v;
                }

                float norm = (float)Math.Sqrt(sum);
                return Unsafe.As<float, T>(ref norm);
            }
        }

        return MathHelper.GetNumericOperations<T>().Sqrt(Engine.TensorSum(Engine.TensorSquare(x)));
    }

    /// <summary>Index of the first largest entry of a rank-1 tensor.</summary>
    internal static int FirstArgMax<T>(Tensor<T> values) => AnomalyTensorOps.FirstArgMax(values);

    /// <summary>Index of the first smallest entry of a rank-1 tensor.</summary>
    internal static int FirstArgMin<T>(Tensor<T> values) => AnomalyTensorOps.FirstArgMin(values);

    /// <summary>Returns a copy of a rank-1 0/1 mask with position <paramref name="index"/> set to 1.</summary>
    internal static Tensor<T> MarkIndex<T>(Tensor<T> mask, int index)
    {
        if (CanUseDirectCpu<T>() && IsDense(mask) && mask.Rank == 1 && (uint)index < (uint)mask.Length)
        {
            var outArr = new T[mask.Length];
            mask.AsSpan().CopyTo(outArr);
            outArr[index] = MathHelper.GetNumericOperations<T>().One;
            return new Tensor<T>(outArr, new[] { mask.Length });
        }

        var numOps = MathHelper.GetNumericOperations<T>();
        return Engine.TensorScatter(mask, IndexTensor(new[] { index }), Scalar(numOps.One), 0);
    }

    /// <summary>|a - b| &lt; tolerance: the scalar convergence test of an iterative fit (one call per iteration).</summary>
    internal static bool ChangeBelow<T>(T a, T b, T tolerance)
    {
        var numOps = MathHelper.GetNumericOperations<T>();
        return numOps.LessThan(numOps.Abs(numOps.Subtract(a, b)), tolerance);
    }

    /// <summary>value &lt; threshold for a scalar reduction result.</summary>
    internal static bool Below<T>(T value, T threshold) => MathHelper.GetNumericOperations<T>().LessThan(value, threshold);

    /// <summary>value &gt; threshold for a scalar reduction result.</summary>
    internal static bool Above<T>(T value, T threshold) => MathHelper.GetNumericOperations<T>().GreaterThan(value, threshold);

    /// <summary>
    /// Double centering of a squared-distance matrix: B = -1/2 (D2 - row means - column means + grand mean).
    /// </summary>
    internal static Tensor<T> DoubleCenter<T>(Tensor<T> squaredDistances)
    {
        if (CanUseDirectCpuReal<T>() && IsDense(squaredDistances) && squaredDistances.Rank == 2
            && squaredDistances.Shape[0] > 0 && squaredDistances.Shape[1] > 0)
        {
            int rows = squaredDistances.Shape[0];
            int cols = squaredDistances.Shape[1];
            var outArr = new T[checked(rows * cols)];
            if (typeof(T) == typeof(double))
            {
                double[] rMeans = ArrayPool<double>.Shared.Rent(rows);
                double[] cMeans = ArrayPool<double>.Shared.Rent(cols);
                try
                {
                    ref double sRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(squaredDistances.AsSpan()));
                    ref double dRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(outArr.AsSpan()));
                    Array.Clear(cMeans, 0, cols);
                    double grand = 0.0;
                    for (int i = 0; i < rows; i++)
                    {
                        int rowOff = i * cols;
                        double rs = 0.0;
                        for (int j = 0; j < cols; j++)
                        {
                            double v = Unsafe.Add(ref sRef, rowOff + j);
                            rs += v;
                            cMeans[j] += v;
                        }

                        double rm = rs / cols;
                        rMeans[i] = rm;
                        grand += rm;
                    }

                    grand /= rows;
                    for (int j = 0; j < cols; j++) cMeans[j] /= rows;

                    for (int i = 0; i < rows; i++)
                    {
                        int rowOff = i * cols;
                        double shift = grand - rMeans[i];
                        for (int j = 0; j < cols; j++)
                        {
                            Unsafe.Add(ref dRef, rowOff + j) = (Unsafe.Add(ref sRef, rowOff + j) + shift - cMeans[j]) * -0.5;
                        }
                    }

                    return new Tensor<T>(outArr, new[] { rows, cols });
                }
                finally
                {
                    ArrayPool<double>.Shared.Return(rMeans);
                    ArrayPool<double>.Shared.Return(cMeans);
                }
            }
            else
            {
                float[] rMeans = ArrayPool<float>.Shared.Rent(rows);
                float[] cMeans = ArrayPool<float>.Shared.Rent(cols);
                try
                {
                    ref float sRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(squaredDistances.AsSpan()));
                    ref float dRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(outArr.AsSpan()));
                    Array.Clear(cMeans, 0, cols);
                    float grand = 0f;
                    for (int i = 0; i < rows; i++)
                    {
                        int rowOff = i * cols;
                        float rs = 0f;
                        for (int j = 0; j < cols; j++)
                        {
                            float v = Unsafe.Add(ref sRef, rowOff + j);
                            rs += v;
                            cMeans[j] += v;
                        }

                        float rm = rs / cols;
                        rMeans[i] = rm;
                        grand += rm;
                    }

                    grand /= rows;
                    for (int j = 0; j < cols; j++) cMeans[j] /= rows;

                    for (int i = 0; i < rows; i++)
                    {
                        int rowOff = i * cols;
                        float shift = grand - rMeans[i];
                        for (int j = 0; j < cols; j++)
                        {
                            Unsafe.Add(ref dRef, rowOff + j) = (Unsafe.Add(ref sRef, rowOff + j) + shift - cMeans[j]) * -0.5f;
                        }
                    }

                    return new Tensor<T>(outArr, new[] { rows, cols });
                }
                finally
                {
                    ArrayPool<float>.Shared.Return(rMeans);
                    ArrayPool<float>.Shared.Return(cMeans);
                }
            }
        }

        var engine = Engine;
        var numOps = MathHelper.GetNumericOperations<T>();
        var rowMeans = engine.ReduceMean(squaredDistances, new[] { 1 }, true);
        var columnMeans = engine.ReduceMean(squaredDistances, new[] { 0 }, true);
        var grandMean = engine.TensorMean(rowMeans);
        var centered = engine.TensorAddScalar(
            engine.TensorSubtract(engine.TensorSubtract(squaredDistances, rowMeans), columnMeans), grandMean);
        return engine.TensorMultiplyScalar(centered, numOps.FromDouble(-0.5));
    }

    /// <summary>
    /// Classical (Torgerson) MDS of a distance matrix: the leading <paramref name="components"/> eigenvectors of the
    /// double-centred squared distances, each scaled by sqrt(max(eigenvalue, 0)).
    /// </summary>
    internal static Tensor<T> ClassicalMds<T>(Tensor<T> distances, int components, Tensor<T>? powerIterationStarts = null)
    {
        var engine = Engine;
        var numOps = MathHelper.GetNumericOperations<T>();
        int k = Math.Min(components, distances.Shape[0]);
        var b = DoubleCenter(engine.TensorSquare(distances));
        var (values, vectors) = SymmetricEigen(b, descending: true);
        if (powerIterationStarts is not null)
            vectors = MatchStartSigns(vectors, powerIterationStarts);
        var scale = engine.TensorSqrt(engine.TensorClampMin(engine.TensorNarrow(values, 0, 0, k), numOps.Zero));
        return ScaleColumns(FirstColumns(vectors, k), scale);
    }

    /// <summary>
    /// Modified Gram-Schmidt on the columns of a [m, n] matrix: each column in turn is normalised (left as is when
    /// its norm is at most <paramref name="tolerance"/>) and its projection removed from every later column.
    /// </summary>
    internal static Tensor<T> OrthonormalizeColumns<T>(Tensor<T> a, double tolerance = 1e-10)
    {
        if (CanUseDirectCpuReal<T>() && IsDense(a) && a.Rank == 2 && a.Shape[0] > 0 && a.Shape[1] > 0)
        {
            int m = a.Shape[0];
            int nCols = a.Shape[1];
            var outArr = new T[checked(m * nCols)];
            if (typeof(T) == typeof(double))
            {
                // Work column-major in pooled [nCols, m] for contiguous inner loops.
                double[] q = ArrayPool<double>.Shared.Rent(nCols * m);
                try
                {
                    ref double sRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(a.AsSpan()));
                    ref double dRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(outArr.AsSpan()));
                    for (int i = 0; i < m; i++)
                    {
                        int rOff = i * nCols;
                        for (int j = 0; j < nCols; j++) q[j * m + i] = Unsafe.Add(ref sRef, rOff + j);
                    }

                    for (int j = 0; j < nCols; j++)
                    {
                        int jOff = j * m;
                        double sumSq = 0.0;
                        for (int i = 0; i < m; i++)
                        {
                            double v = q[jOff + i];
                            sumSq += v * v;
                        }

                        double norm = Math.Sqrt(sumSq);
                        if (norm > tolerance)
                        {
                            double inv = 1.0 / norm;
                            for (int i = 0; i < m; i++) q[jOff + i] *= inv;
                        }

                        for (int k = j + 1; k < nCols; k++)
                        {
                            int kOff = k * m;
                            double dot = 0.0;
                            for (int i = 0; i < m; i++) dot += q[jOff + i] * q[kOff + i];
                            for (int i = 0; i < m; i++) q[kOff + i] -= q[jOff + i] * dot;
                        }
                    }

                    for (int i = 0; i < m; i++)
                    {
                        int rOff = i * nCols;
                        for (int j = 0; j < nCols; j++) Unsafe.Add(ref dRef, rOff + j) = q[j * m + i];
                    }

                    return new Tensor<T>(outArr, new[] { m, nCols });
                }
                finally
                {
                    ArrayPool<double>.Shared.Return(q);
                }
            }
            else
            {
                float[] q = ArrayPool<float>.Shared.Rent(nCols * m);
                try
                {
                    ref float sRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(a.AsSpan()));
                    ref float dRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(outArr.AsSpan()));
                    float tolF = (float)tolerance;
                    for (int i = 0; i < m; i++)
                    {
                        int rOff = i * nCols;
                        for (int j = 0; j < nCols; j++) q[j * m + i] = Unsafe.Add(ref sRef, rOff + j);
                    }

                    for (int j = 0; j < nCols; j++)
                    {
                        int jOff = j * m;
                        float sumSq = 0f;
                        for (int i = 0; i < m; i++)
                        {
                            float v = q[jOff + i];
                            sumSq += v * v;
                        }

                        float norm = (float)Math.Sqrt(sumSq);
                        if (norm > tolF)
                        {
                            float inv = 1f / norm;
                            for (int i = 0; i < m; i++) q[jOff + i] *= inv;
                        }

                        for (int k = j + 1; k < nCols; k++)
                        {
                            int kOff = k * m;
                            float dot = 0f;
                            for (int i = 0; i < m; i++) dot += q[jOff + i] * q[kOff + i];
                            for (int i = 0; i < m; i++) q[kOff + i] -= q[jOff + i] * dot;
                        }
                    }

                    for (int i = 0; i < m; i++)
                    {
                        int rOff = i * nCols;
                        for (int j = 0; j < nCols; j++) Unsafe.Add(ref dRef, rOff + j) = q[j * m + i];
                    }

                    return new Tensor<T>(outArr, new[] { m, nCols });
                }
                finally
                {
                    ArrayPool<float>.Shared.Return(q);
                }
            }
        }

        var engine = Engine;
        T tol = Tolerance<T>(tolerance);
        int n = a.Shape[1];
        var columns = new Tensor<T>[n];
        var remaining = a;
        for (int j = 0; j < n; j++)
        {
            var column = engine.TensorNarrow(remaining, 1, 0, 1);
            var norm = engine.TensorSqrt(engine.ReduceSum(engine.TensorSquare(column), new[] { 0 }, true));
            var divisor = engine.TensorWhere(engine.TensorGreaterThan(norm, tol), norm, engine.TensorOnesLike(norm));
            column = engine.TensorDivide(column, divisor);
            columns[j] = column;

            if (j + 1 < n)
            {
                var rest = engine.TensorNarrow(remaining, 1, 1, n - j - 1);
                remaining = engine.TensorSubtract(rest, engine.TensorMatMul(column, TransposeMatMul(column, rest)));
            }
        }

        return engine.TensorConcatenate(columns, 1);
    }

    /// <summary>Soft thresholding sign(x) max(|x| - lambda, 0), with lambda broadcast against x.</summary>
    internal static Tensor<T> SoftThreshold<T>(Tensor<T> x, Tensor<T> lambda)
    {
        if (CanUseDirectCpuReal<T>() && IsDense(x) && IsDense(lambda) && lambda.Length == 1)
        {
            return SoftThresholdScalarDirect(x, lambda.AsSpan()[0]);
        }

        var engine = Engine;
        var numOps = MathHelper.GetNumericOperations<T>();
        var shrunk = engine.TensorClampMin(engine.TensorSubtract(engine.TensorAbs(x), lambda), numOps.Zero);
        return engine.TensorMultiply(engine.TensorSign(x), shrunk);
    }

    /// <summary>Soft thresholding by a scalar lambda.</summary>
    internal static Tensor<T> SoftThreshold<T>(Tensor<T> x, T lambda)
    {
        if (CanUseDirectCpuReal<T>() && IsDense(x))
        {
            return SoftThresholdScalarDirect(x, lambda);
        }

        return SoftThreshold(x, Scalar(lambda));
    }

    private static Tensor<T> SoftThresholdScalarDirect<T>(Tensor<T> x, T lambda)
    {
        int n = x.Length;
        var outArr = new T[n];
        if (typeof(T) == typeof(double))
        {
            ref double sRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(x.AsSpan()));
            ref double dRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(outArr.AsSpan()));
            double lam = Unsafe.As<T, double>(ref lambda);
            for (int i = 0; i < n; i++)
            {
                double v = Unsafe.Add(ref sRef, i);
                double shrunk = Math.Abs(v) - lam;
                Unsafe.Add(ref dRef, i) = shrunk > 0.0 ? (v > 0.0 ? shrunk : -shrunk) : 0.0;
            }
        }
        else
        {
            ref float sRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(x.AsSpan()));
            ref float dRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(outArr.AsSpan()));
            float lam = Unsafe.As<T, float>(ref lambda);
            for (int i = 0; i < n; i++)
            {
                float v = Unsafe.Add(ref sRef, i);
                float shrunk = Math.Abs(v) - lam;
                Unsafe.Add(ref dRef, i) = shrunk > 0f ? (v > 0f ? shrunk : -shrunk) : 0f;
            }
        }

        return new Tensor<T>(outArr, x._shape);
    }

    /// <summary>Divides every row by its Euclidean norm, leaving rows whose norm is at most <paramref name="tolerance"/> unchanged.</summary>
    internal static Tensor<T> NormalizeRows<T>(Tensor<T> x, double tolerance = 1e-10)
    {
        if (CanUseDirectCpuReal<T>() && IsDense(x) && x.Rank == 2 && x.Shape[0] > 0 && x.Shape[1] > 0)
        {
            int m = x.Shape[0];
            int n = x.Shape[1];
            var outArr = new T[checked(m * n)];
            if (typeof(T) == typeof(double))
            {
                ref double sRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(x.AsSpan()));
                ref double dRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(outArr.AsSpan()));
                for (int i = 0; i < m; i++)
                {
                    int rowOff = i * n;
                    double ss = 0.0;
                    for (int j = 0; j < n; j++)
                    {
                        double v = Unsafe.Add(ref sRef, rowOff + j);
                        ss += v * v;
                    }

                    double norm = Math.Sqrt(ss);
                    double inv = norm > tolerance ? 1.0 / norm : 1.0;
                    for (int j = 0; j < n; j++) Unsafe.Add(ref dRef, rowOff + j) = Unsafe.Add(ref sRef, rowOff + j) * inv;
                }
            }
            else
            {
                ref float sRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(x.AsSpan()));
                ref float dRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(outArr.AsSpan()));
                float tolF = (float)tolerance;
                for (int i = 0; i < m; i++)
                {
                    int rowOff = i * n;
                    float ss = 0f;
                    for (int j = 0; j < n; j++)
                    {
                        float v = Unsafe.Add(ref sRef, rowOff + j);
                        ss += v * v;
                    }

                    float norm = (float)Math.Sqrt(ss);
                    float inv = norm > tolF ? 1f / norm : 1f;
                    for (int j = 0; j < n; j++) Unsafe.Add(ref dRef, rowOff + j) = Unsafe.Add(ref sRef, rowOff + j) * inv;
                }
            }

            return new Tensor<T>(outArr, new[] { m, n });
        }

        var engine = Engine;
        var normT = engine.TensorSqrt(engine.ReduceSum(engine.TensorSquare(x), new[] { 1 }, true));
        var divisor = engine.TensorWhere(
            engine.TensorGreaterThan(normT, Tolerance<T>(tolerance)), normT, engine.TensorOnesLike(normT));
        return engine.TensorDivide(x, divisor);
    }

    /// <summary>Divides every column by its Euclidean norm, leaving columns whose norm is at most <paramref name="tolerance"/> unchanged.</summary>
    internal static Tensor<T> NormalizeColumns<T>(Tensor<T> x, double tolerance = 1e-10)
    {
        if (CanUseDirectCpuReal<T>() && IsDense(x) && x.Rank == 2 && x.Shape[0] > 0 && x.Shape[1] > 0)
        {
            int m = x.Shape[0];
            int n = x.Shape[1];
            var outArr = new T[checked(m * n)];
            if (typeof(T) == typeof(double))
            {
                double[] ss = ArrayPool<double>.Shared.Rent(n);
                try
                {
                    ref double sRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(x.AsSpan()));
                    ref double dRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(outArr.AsSpan()));
                    Array.Clear(ss, 0, n);
                    for (int i = 0; i < m; i++)
                    {
                        int rowOff = i * n;
                        for (int j = 0; j < n; j++)
                        {
                            double v = Unsafe.Add(ref sRef, rowOff + j);
                            ss[j] += v * v;
                        }
                    }

                    for (int j = 0; j < n; j++)
                    {
                        double norm = Math.Sqrt(ss[j]);
                        ss[j] = norm > tolerance ? 1.0 / norm : 1.0;
                    }

                    for (int i = 0; i < m; i++)
                    {
                        int rowOff = i * n;
                        for (int j = 0; j < n; j++) Unsafe.Add(ref dRef, rowOff + j) = Unsafe.Add(ref sRef, rowOff + j) * ss[j];
                    }

                    return new Tensor<T>(outArr, new[] { m, n });
                }
                finally
                {
                    ArrayPool<double>.Shared.Return(ss);
                }
            }
            else
            {
                float[] ss = ArrayPool<float>.Shared.Rent(n);
                try
                {
                    ref float sRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(x.AsSpan()));
                    ref float dRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(outArr.AsSpan()));
                    float tolF = (float)tolerance;
                    Array.Clear(ss, 0, n);
                    for (int i = 0; i < m; i++)
                    {
                        int rowOff = i * n;
                        for (int j = 0; j < n; j++)
                        {
                            float v = Unsafe.Add(ref sRef, rowOff + j);
                            ss[j] += v * v;
                        }
                    }

                    for (int j = 0; j < n; j++)
                    {
                        float norm = (float)Math.Sqrt(ss[j]);
                        ss[j] = norm > tolF ? 1f / norm : 1f;
                    }

                    for (int i = 0; i < m; i++)
                    {
                        int rowOff = i * n;
                        for (int j = 0; j < n; j++) Unsafe.Add(ref dRef, rowOff + j) = Unsafe.Add(ref sRef, rowOff + j) * ss[j];
                    }

                    return new Tensor<T>(outArr, new[] { m, n });
                }
                finally
                {
                    ArrayPool<float>.Shared.Return(ss);
                }
            }
        }

        var engine = Engine;
        var normT = engine.TensorSqrt(engine.ReduceSum(engine.TensorSquare(x), new[] { 0 }, true));
        var divisor = engine.TensorWhere(
            engine.TensorGreaterThan(normT, Tolerance<T>(tolerance)), normT, engine.TensorOnesLike(normT));
        return engine.TensorDivide(x, divisor);
    }

    /// <summary>Largest absolute entry of a - b.</summary>
    internal static T MaxAbsDifference<T>(Tensor<T> a, Tensor<T> b)
    {
        if (CanUseDirectCpuReal<T>() && IsDense(a) && IsDense(b) && a.Length == b.Length && a.Length > 0)
        {
            int n = a.Length;
            if (typeof(T) == typeof(double))
            {
                ref double aRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(a.AsSpan()));
                ref double bRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(b.AsSpan()));
                double max = Math.Abs(aRef - bRef);
                if (double.IsNaN(max)) goto Fallback;
                for (int i = 1; i < n; i++)
                {
                    double d = Math.Abs(Unsafe.Add(ref aRef, i) - Unsafe.Add(ref bRef, i));
                    if (double.IsNaN(d)) goto Fallback;
                    if (d > max) max = d;
                }

                return Unsafe.As<double, T>(ref max);
            }
            else
            {
                ref float aRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(a.AsSpan()));
                ref float bRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(b.AsSpan()));
                float max = Math.Abs(aRef - bRef);
                if (float.IsNaN(max)) goto Fallback;
                for (int i = 1; i < n; i++)
                {
                    float d = Math.Abs(Unsafe.Add(ref aRef, i) - Unsafe.Add(ref bRef, i));
                    if (float.IsNaN(d)) goto Fallback;
                    if (d > max) max = d;
                }

                return Unsafe.As<float, T>(ref max);
            }
        }

    Fallback:
        return Engine.TensorMaxValue(Engine.TensorAbs(Engine.TensorSubtract(a, b)));
    }

    /// <summary>Replaces row <paramref name="row"/> of a [m, n] matrix with a [1, n] or [n] tensor (returns a new matrix).</summary>
    internal static Tensor<T> WithRow<T>(Tensor<T> matrix, int row, Tensor<T> values)
    {
        if (CanUseDirectCpu<T>() && IsDense(matrix) && IsDense(values)
            && matrix.Rank == 2 && (uint)row < (uint)matrix.Shape[0] && values.Length == matrix.Shape[1])
        {
            int mRows = matrix.Shape[0];
            int nCols = matrix.Shape[1];
            var outArr = new T[checked(mRows * nCols)];
            matrix.AsSpan().CopyTo(outArr);
            values.AsSpan().CopyTo(outArr.AsSpan(row * nCols, nCols));
            return new Tensor<T>(outArr, new[] { mRows, nCols });
        }

        var engine = Engine;
        int m = matrix.Shape[0];
        var parts = new List<Tensor<T>>(3);
        if (row > 0) parts.Add(engine.TensorNarrow(matrix, 0, 0, row));
        parts.Add(engine.Reshape(values, new[] { 1, matrix.Shape[1] }));
        if (row + 1 < m) parts.Add(engine.TensorNarrow(matrix, 0, row + 1, m - row - 1));
        return parts.Count == 1 ? parts[0] : engine.TensorConcatenate(parts.ToArray(), 0);
    }

    /// <summary>Replaces column <paramref name="column"/> of a [m, n] matrix with a [m, 1] or [m] tensor (returns a new matrix).</summary>
    internal static Tensor<T> WithColumn<T>(Tensor<T> matrix, int column, Tensor<T> values)
    {
        if (CanUseDirectCpu<T>() && IsDense(matrix) && IsDense(values)
            && matrix.Rank == 2 && (uint)column < (uint)matrix.Shape[1] && values.Length == matrix.Shape[0])
        {
            int mRows = matrix.Shape[0];
            int nCols = matrix.Shape[1];
            var outArr = new T[checked(mRows * nCols)];
            matrix.AsSpan().CopyTo(outArr);
            var vSpan = values.AsSpan();
            for (int i = 0; i < mRows; i++) outArr[i * nCols + column] = vSpan[i];
            return new Tensor<T>(outArr, new[] { mRows, nCols });
        }

        var engine = Engine;
        int n = matrix.Shape[1];
        var parts = new List<Tensor<T>>(3);
        if (column > 0) parts.Add(engine.TensorNarrow(matrix, 1, 0, column));
        parts.Add(engine.Reshape(values, new[] { matrix.Shape[0], 1 }));
        if (column + 1 < n) parts.Add(engine.TensorNarrow(matrix, 1, column + 1, n - column - 1));
        return parts.Count == 1 ? parts[0] : engine.TensorConcatenate(parts.ToArray(), 1);
    }

    /// <summary>
    /// Moore-Penrose pseudo-inverse of a [k, p] matrix with k &lt;= p: A^T (A A^T)^+.
    /// </summary>
    internal static Tensor<T> PseudoInverse<T>(Tensor<T> a)
    {
        var engine = Engine;
        var numOps = MathHelper.GetNumericOperations<T>();
        bool wide = a.Shape[0] <= a.Shape[1];
        var gram = wide ? MatMulTranspose(a, a) : TransposeMatMul(a, a);
        var (values, vectors) = SymmetricEigen(gram, descending: true);
        T cutoff = numOps.Multiply(engine.TensorMaxValue(engine.TensorAbs(values)), Tolerance<T>(1e-10));
        var inverted = engine.TensorWhere(
            engine.TensorGreaterThan(values, cutoff), engine.TensorReciprocal(values), engine.TensorZerosLike(values));
        var gramPinv = MatMulTranspose(ScaleColumns(vectors, inverted), vectors);
        return wide ? TransposeMatMul(a, gramPinv) : MatMulTranspose(gramPinv, a);
    }

    /// <summary>
    /// Neighbourhood offsets for locally linear methods: result[i, j, :] = x[neighbors[i, j]] - x[i], shape [n, k, p].
    /// </summary>
    internal static Tensor<T> NeighborhoodDifferences<T>(Tensor<T> x, Tensor<int> neighbors)
    {
        int n = neighbors.Shape[0];
        int k = neighbors.Shape[1];
        int p = x.Shape[1];
        if (CanUseDirectCpuReal<T>() && IsDense(x) && IsDense(neighbors)
            && x.Rank == 2 && neighbors.Rank == 2 && x.Shape[0] >= n)
        {
            int xRows = x.Shape[0];
            var outArr = new T[checked(n * k * p)];
            ref int nbRef = ref MemoryMarshal.GetReference(neighbors.AsSpan());
            if (typeof(T) == typeof(double))
            {
                ref double xRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(x.AsSpan()));
                ref double dRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(outArr.AsSpan()));
                for (int i = 0; i < n; i++)
                {
                    int xiOff = i * p;
                    int nbOff = i * k;
                    for (int j = 0; j < k; j++)
                    {
                        int nb = Unsafe.Add(ref nbRef, nbOff + j);
                        if ((uint)nb >= (uint)xRows) goto Fallback;
                        int xNbOff = nb * p;
                        int dstOff = (nbOff + j) * p;
                        for (int c = 0; c < p; c++)
                        {
                            Unsafe.Add(ref dRef, dstOff + c) = Unsafe.Add(ref xRef, xNbOff + c) - Unsafe.Add(ref xRef, xiOff + c);
                        }
                    }
                }
            }
            else
            {
                ref float xRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(x.AsSpan()));
                ref float dRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(outArr.AsSpan()));
                for (int i = 0; i < n; i++)
                {
                    int xiOff = i * p;
                    int nbOff = i * k;
                    for (int j = 0; j < k; j++)
                    {
                        int nb = Unsafe.Add(ref nbRef, nbOff + j);
                        if ((uint)nb >= (uint)xRows) goto Fallback;
                        int xNbOff = nb * p;
                        int dstOff = (nbOff + j) * p;
                        for (int c = 0; c < p; c++)
                        {
                            Unsafe.Add(ref dRef, dstOff + c) = Unsafe.Add(ref xRef, xNbOff + c) - Unsafe.Add(ref xRef, xiOff + c);
                        }
                    }
                }
            }

            return new Tensor<T>(outArr, new[] { n, k, p });
        }

    Fallback:
        var engine = Engine;
        var gathered = engine.Reshape(engine.TensorIndexSelect(x, engine.Reshape(neighbors, new[] { n * k }), 0), new[] { n, k, p });
        return engine.TensorSubtract(gathered, engine.Reshape(x, new[] { n, 1, p }));
    }

    /// <summary>Gathers the neighbourhood rows x[neighbors[i, j]] into an [n, k, p] tensor.</summary>
    internal static Tensor<T> NeighborhoodRows<T>(Tensor<T> x, Tensor<int> neighbors)
    {
        int n = neighbors.Shape[0];
        int k = neighbors.Shape[1];
        int p = x.Shape[1];
        if (CanUseDirectCpu<T>() && IsDense(x) && IsDense(neighbors) && x.Rank == 2 && neighbors.Rank == 2)
        {
            int xRows = x.Shape[0];
            var outArr = new T[checked(n * k * p)];
            var xSpan = x.AsSpan();
            var nbSpan = neighbors.AsSpan();
            var dSpan = outArr.AsSpan();
            for (int i = 0; i < n * k; i++)
            {
                int nb = nbSpan[i];
                if ((uint)nb >= (uint)xRows) goto Fallback;
                xSpan.Slice(nb * p, p).CopyTo(dSpan.Slice(i * p, p));
            }

            return new Tensor<T>(outArr, new[] { n, k, p });
        }

    Fallback:
        var engine = Engine;
        return engine.Reshape(engine.TensorIndexSelect(x, engine.Reshape(neighbors, new[] { n * k }), 0), new[] { n, k, p });
    }

    /// <summary>Batched a b^T over the leading axis: [n, r, c] x [n, s, c] -> [n, r, s].</summary>
    internal static Tensor<T> BatchMatMulTranspose<T>(Tensor<T> a, Tensor<T> b) =>
        Engine.TensorBatchMatMul(a, Engine.TensorSwapAxes(b, 1, 2));

    /// <summary>Batched a^T b over the leading axis: [n, r, c] x [n, r, s] -> [n, c, s].</summary>
    internal static Tensor<T> BatchTransposeMatMul<T>(Tensor<T> a, Tensor<T> b) =>
        Engine.TensorBatchMatMul(Engine.TensorSwapAxes(a, 1, 2), b);

    /// <summary>
    /// Solves a[i] x[i] = b[i] for every i of a batch of square systems ([n, k, k] with [n, k] or [n, k, m]) by LU with
    /// partial pivoting.
    /// </summary>
    internal static Tensor<T> SolveEach<T>(Tensor<T> a, Tensor<T> b)
    {
        if (b.Rank == 2)
        {
            var column = Engine.Reshape(b, new[] { b.Shape[0], b.Shape[1], 1 });
            return Engine.Reshape(LinalgDispatch<T>.SolveEx(a, column).Result, b.Shape.ToArray());
        }

        return LinalgDispatch<T>.SolveEx(a, b).Result;
    }

    /// <summary>
    /// Symmetric eigen-decomposition of every matrix in an [n, k, k] batch, eigenvalues in the requested order with
    /// ties in index order. Returns ([n, k] values, [n, k, k] vectors as columns).
    /// </summary>
    internal static (Tensor<T> Values, Tensor<T> Vectors) SymmetricEigenEach<T>(Tensor<T> a, bool descending)
    {
        BuildCancellation.ThrowIfRequested();
        var engine = Engine;
        var (values, vectors) = LinalgDispatch<T>.Eigh(engine.TensorMultiplyScalar(
            engine.TensorAdd(a, engine.TensorSwapAxes(a, 1, 2)), MathHelper.GetNumericOperations<T>().FromDouble(0.5)));
        var (sortedValues, order) = AnomalyTensorOps.StableSortRows(values, descending);
        int m = a.Shape[0];
        int k = a.Shape[1];
        var columnOrder = engine.TensorTile(engine.Reshape(order, new[] { m, 1, k }), new[] { 1, k, 1 });
        var sortedVectors = engine.TensorTakeAlongDim(vectors, columnOrder, 2);

        var rows = engine.Reshape(engine.TensorSwapAxes(sortedVectors, 1, 2), new[] { m * k, k });
        var flipped = engine.Reshape(AnomalyTensorOps.WithLargestComponentPositive(rows), new[] { m, k, k });
        return (sortedValues, engine.TensorSwapAxes(flipped, 1, 2));
    }

    /// <summary>Per-matrix trace of an [n, k, k] batch.</summary>
    internal static Tensor<T> BatchTrace<T>(Tensor<T> a)
    {
        int k = a.Shape[1];
        if (CanUseDirectCpuReal<T>() && IsDense(a) && a.Rank == 3 && a.Shape[2] == k)
        {
            int n = a.Shape[0];
            var outArr = new T[n];
            int stride = k * k;
            int diagStep = k + 1;
            if (typeof(T) == typeof(double))
            {
                ref double sRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(a.AsSpan()));
                ref double dRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(outArr.AsSpan()));
                for (int i = 0; i < n; i++)
                {
                    int off = i * stride;
                    double sum = 0.0;
                    for (int d = 0; d < k; d++) sum += Unsafe.Add(ref sRef, off + d * diagStep);
                    Unsafe.Add(ref dRef, i) = sum;
                }
            }
            else
            {
                ref float sRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(a.AsSpan()));
                ref float dRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(outArr.AsSpan()));
                for (int i = 0; i < n; i++)
                {
                    int off = i * stride;
                    float sum = 0f;
                    for (int d = 0; d < k; d++) sum += Unsafe.Add(ref sRef, off + d * diagStep);
                    Unsafe.Add(ref dRef, i) = sum;
                }
            }

            return new Tensor<T>(outArr, new[] { n });
        }

        var identity = Engine.Reshape(Identity<T>(k), new[] { 1, k, k });
        return Engine.ReduceSum(Engine.TensorMultiply(a, identity), new[] { 1, 2 }, false);
    }

    /// <summary>
    /// Accumulates per-sample [k, k] blocks into a dense [n, n] matrix: result[nb[i, a], nb[i, b]] += blocks[i, a, b]
    /// (repeated targets add up).
    /// </summary>
    internal static Tensor<T> ScatterAddBlocks<T>(Tensor<int> neighbors, Tensor<T> blocks, int n)
    {
        int m = neighbors.Shape[0];
        int k = neighbors.Shape[1];
        if (CanUseDirectCpuReal<T>() && IsDense(neighbors) && IsDense(blocks)
            && neighbors.Rank == 2 && blocks.Rank == 3
            && blocks.Shape[0] == m && blocks.Shape[1] == k && blocks.Shape[2] == k)
        {
            var outArr = new T[checked(n * n)];
            ref int nbRef = ref MemoryMarshal.GetReference(neighbors.AsSpan());
            if (typeof(T) == typeof(double))
            {
                ref double bRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(blocks.AsSpan()));
                ref double dRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(outArr.AsSpan()));
                for (int i = 0; i < m; i++)
                {
                    int nbOff = i * k;
                    int blkOff = i * k * k;
                    for (int a = 0; a < k; a++)
                    {
                        int ra = Unsafe.Add(ref nbRef, nbOff + a);
                        if ((uint)ra >= (uint)n) goto Fallback;
                        int dstRow = ra * n;
                        int bRow = blkOff + a * k;
                        for (int b = 0; b < k; b++)
                        {
                            int cb = Unsafe.Add(ref nbRef, nbOff + b);
                            if ((uint)cb >= (uint)n) goto Fallback;
                            Unsafe.Add(ref dRef, dstRow + cb) += Unsafe.Add(ref bRef, bRow + b);
                        }
                    }
                }
            }
            else
            {
                ref float bRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(blocks.AsSpan()));
                ref float dRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(outArr.AsSpan()));
                for (int i = 0; i < m; i++)
                {
                    int nbOff = i * k;
                    int blkOff = i * k * k;
                    for (int a = 0; a < k; a++)
                    {
                        int ra = Unsafe.Add(ref nbRef, nbOff + a);
                        if ((uint)ra >= (uint)n) goto Fallback;
                        int dstRow = ra * n;
                        int bRow = blkOff + a * k;
                        for (int b = 0; b < k; b++)
                        {
                            int cb = Unsafe.Add(ref nbRef, nbOff + b);
                            if ((uint)cb >= (uint)n) goto Fallback;
                            Unsafe.Add(ref dRef, dstRow + cb) += Unsafe.Add(ref bRef, bRow + b);
                        }
                    }
                }
            }

            return new Tensor<T>(outArr, new[] { n, n });
        }

    Fallback:
        var engine = Engine;
        var rows = engine.TensorMultiplyScalar(engine.Reshape(neighbors, new[] { m, k, 1 }), n);
        var flat = engine.TensorAdd(rows, engine.Reshape(neighbors, new[] { m, 1, k }));
        var accumulated = engine.TensorIndexAdd(
            new Tensor<T>(new[] { n * n }), 0, engine.Reshape(flat, new[] { m * k * k }), engine.Reshape(blocks, new[] { m * k * k }));
        return engine.Reshape(accumulated, new[] { n, n });
    }

    /// <summary>
    /// Modified Gram-Schmidt on the columns of every [k, c] matrix of an [n, k, c] batch, returning the first
    /// min(k, c) orthonormal columns as [n, k, min(k, c)].
    /// </summary>
    internal static Tensor<T> OrthonormalizeColumnsEach<T>(Tensor<T> a, bool unitFallback, double tolerance = 1e-10)
    {
        int k = a.Shape[1];
        int cTotal = a.Shape[2];
        int count = Math.Min(k, cTotal);
        if (count == 0) return new Tensor<T>(new[] { a.Shape[0], k, 0 });

        if (CanUseDirectCpuReal<T>() && IsDense(a) && a.Rank == 3)
        {
            int nBatch = a.Shape[0];
            var outArr = new T[checked(nBatch * k * count)];
            if (typeof(T) == typeof(double))
            {
                double[] q = ArrayPool<double>.Shared.Rent(count * k);
                double[] vBuf = ArrayPool<double>.Shared.Rent(k);
                try
                {
                    ref double sRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(a.AsSpan()));
                    ref double dRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(outArr.AsSpan()));
                    int inStride = k * cTotal;
                    int outStride = k * count;
                    for (int b = 0; b < nBatch; b++)
                    {
                        int inOff = b * inStride;
                        int outOff = b * outStride;
                        for (int j = 0; j < count; j++)
                        {
                            for (int i = 0; i < k; i++) vBuf[i] = Unsafe.Add(ref sRef, inOff + i * cTotal + j);
                            for (int c = 0; c < j; c++)
                            {
                                int cOff = c * k;
                                double dot = 0.0;
                                for (int i = 0; i < k; i++) dot += q[cOff + i] * vBuf[i];
                                for (int i = 0; i < k; i++) vBuf[i] -= q[cOff + i] * dot;
                            }

                            double ss = 0.0;
                            for (int i = 0; i < k; i++) ss += vBuf[i] * vBuf[i];
                            double norm = Math.Sqrt(ss);
                            int jOff = j * k;
                            if (norm > tolerance)
                            {
                                double inv = 1.0 / norm;
                                for (int i = 0; i < k; i++) q[jOff + i] = vBuf[i] * inv;
                            }
                            else if (unitFallback)
                            {
                                if (j == 0)
                                {
                                    for (int i = 0; i < k; i++) q[jOff + i] = i == 0 ? 1.0 : 0.0;
                                }
                                else
                                {
                                    int bestCol = 0;
                                    double bestDiag = double.NegativeInfinity;
                                    for (int col = 0; col < k; col++)
                                    {
                                        double sumSq = 0.0;
                                        for (int c = 0; c < j; c++)
                                        {
                                            double qc = q[c * k + col];
                                            sumSq += qc * qc;
                                        }

                                        double diag = 1.0 - sumSq;
                                        if (diag > bestDiag)
                                        {
                                            bestDiag = diag;
                                            bestCol = col;
                                        }
                                    }

                                    double rSq = 0.0;
                                    for (int i = 0; i < k; i++)
                                    {
                                        double val = i == bestCol ? 1.0 : 0.0;
                                        for (int c = 0; c < j; c++) val -= q[c * k + i] * q[c * k + bestCol];
                                        vBuf[i] = val;
                                        rSq += val * val;
                                    }

                                    double inv = 1.0 / Math.Sqrt(rSq);
                                    for (int i = 0; i < k; i++) q[jOff + i] = vBuf[i] * inv;
                                }
                            }
                            else
                            {
                                for (int i = 0; i < k; i++) q[jOff + i] = vBuf[i];
                            }
                        }

                        for (int i = 0; i < k; i++)
                        {
                            int rOff = outOff + i * count;
                            for (int j = 0; j < count; j++) Unsafe.Add(ref dRef, rOff + j) = q[j * k + i];
                        }
                    }

                    return new Tensor<T>(outArr, new[] { nBatch, k, count });
                }
                finally
                {
                    ArrayPool<double>.Shared.Return(q);
                    ArrayPool<double>.Shared.Return(vBuf);
                }
            }
        }

        var engine = Engine;
        var tol = Tolerance<T>(tolerance);
        T zero = MathHelper.GetNumericOperations<T>().Zero;
        var basis = engine.Reshape(Identity<T>(k), new[] { 1, k, k });
        var columns = new Tensor<T>[count];
        for (int j = 0; j < count; j++)
        {
            var v = engine.TensorNarrow(a, 2, j, 1);
            for (int c = 0; c < j; c++)
            {
                var projection = engine.ReduceSum(engine.TensorMultiply(columns[c], v), new[] { 1 }, true);
                v = engine.TensorSubtract(v, engine.TensorMultiply(columns[c], projection));
            }

            var norm = engine.TensorSqrt(engine.ReduceSum(engine.TensorSquare(v), new[] { 1 }, true));
            var keep = engine.TensorGreaterThan(norm, tol);
            var drop = engine.TensorSubtract(engine.TensorOnesLike(keep), keep);
            var unit = engine.TensorDivide(v, engine.TensorAdd(norm, drop));
            var fallback = v;
            if (unitFallback)
            {
                bool anyDropped = Above(engine.TensorSum(drop), zero);
                fallback = anyDropped && j > 0
                    ? OrthogonalCompletion(columns, j, basis)
                    : engine.TensorNarrow(basis, 2, j, 1);
            }

            columns[j] = engine.TensorAdd(engine.TensorMultiply(unit, keep), engine.TensorMultiply(fallback, drop));
        }

        return engine.TensorConcatenate(columns, 2);
    }

    /// <summary>
    /// For every matrix of the batch, a unit vector orthogonal to the first <paramref name="count"/> orthonormal
    /// columns ([n, k, 1] each, count &lt; k): the unit vector e_i with the largest residual after projecting those
    /// columns out, normalised.
    /// </summary>
    private static Tensor<T> OrthogonalCompletion<T>(Tensor<T>[] columns, int count, Tensor<T> basis)
    {
        var engine = Engine;
        int k = basis.Shape[1];
        var previous = count == 1 ? columns[0] : engine.TensorConcatenate(columns.Take(count).ToArray(), 2);
        int n = previous.Shape[0];

        var residual = engine.TensorSubtract(basis, BatchMatMulTranspose(previous, previous));
        var diagonal = engine.ReduceSum(engine.TensorMultiply(residual, basis), new[] { 2 }, false);
        var pick = engine.TensorNarrow(AnomalyTensorOps.StableSortRows(diagonal, descending: true).Order, 1, 0, 1);
        var index = engine.TensorTile(engine.Reshape(pick, new[] { n, 1, 1 }), new[] { 1, k, 1 });
        var column = engine.TensorTakeAlongDim(residual, index, 2);
        var norm = engine.TensorSqrt(engine.ReduceSum(engine.TensorSquare(column), new[] { 1 }, true));
        return engine.TensorDivide(column, norm);
    }
}
