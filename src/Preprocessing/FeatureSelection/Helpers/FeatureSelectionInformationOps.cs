using System;
using System.Buffers;
using System.Collections.Generic;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Preprocessing.FeatureSelection.Helpers;

/// <summary>
/// Whole-array engine helpers for the information-theoretic feature selectors: equal-width and rank
/// discretization, contingency tables built with one bincount, and entropy / mutual information over them.
/// </summary>
internal static class FeatureSelectionInformationOps
{
    private const double Ln2 = 0.69314718055994530941723212145818;

    private static bool CanUseDirectCpu<T>()
        => AiDotNetEngine.Current.GetType() == typeof(CpuEngine)
            && !GraphMode.IsActive
            && GradientTape<T>.Current is null;

    private static bool CanUseDirectCpuReal<T>()
        => CanUseDirectCpu<T>() && (typeof(T) == typeof(double) || typeof(T) == typeof(float));

    private static bool IsDense<T>(Tensor<T> tensor)
        => tensor is not SparseTensor<T> && tensor.IsContiguous && !tensor.HasPendingGpuData;

    /// <summary>
    /// Equal-width bin index of every entry of a 2-D tensor ([n, p]), per column:
    /// <c>min(floor((x - min) / (max - min + 1e-10) * bins), bins - 1)</c>.
    /// </summary>
    public static Tensor<int> EqualWidthBins<T>(Tensor<T> x, int bins)
    {
        if (CanUseDirectCpuReal<T>() && IsDense(x) && x.Rank == 2 && x.Shape[0] > 0 && x.Shape[1] > 0 && bins > 0)
        {
            var direct = EqualWidthBinsDirect(x, bins, mode: 0);
            if (direct is not null) return direct;
        }

        var engine = AiDotNetEngine.Current;
        var ops = MathHelper.GetNumericOperations<T>();
        int p = x.Shape[1];
        var min = engine.Reshape(PreprocessingTensorOps.ColumnMin(x), new[] { 1, p });
        var max = engine.Reshape(PreprocessingTensorOps.ColumnMax(x), new[] { 1, p });
        var range = engine.TensorAddScalar(engine.TensorSubtract(max, min), ops.FromDouble(1e-10));
        var scaled = engine.TensorMultiplyScalar(engine.TensorDivide(engine.TensorSubtract(x, min), range), ops.FromDouble(bins));
        // Temporary lower limit of 0: the GPU engine gave bin -1 for doubles, as if the column minimum were rounded up.
        // Remove it once AiDotNet.Tensors reduces doubles exactly on the GPU.
        return engine.TensorMax(engine.TensorMin(engine.TensorFloor(scaled), ops.FromDouble(bins - 1)), ops.Zero).Cast<int>();
    }

    /// <summary>
    /// Equal-width bin index of every entry of a 2-D tensor ([n, p]), per column, over the exact range:
    /// <c>min(floor((x - min) / (max - min) * bins), bins - 1)</c>, and bin 0 for a column whose range is not above 1e-10.
    /// </summary>
    public static Tensor<int> EqualWidthBinsExactRange<T>(Tensor<T> x, int bins)
    {
        if (CanUseDirectCpuReal<T>() && IsDense(x) && x.Rank == 2 && x.Shape[0] > 0 && x.Shape[1] > 0 && bins > 0)
        {
            var direct = EqualWidthBinsDirect(x, bins, mode: 1);
            if (direct is not null) return direct;
        }

        var engine = AiDotNetEngine.Current;
        var ops = MathHelper.GetNumericOperations<T>();
        int n = x.Shape[0];
        int p = x.Shape[1];
        var min = engine.Reshape(PreprocessingTensorOps.ColumnMin(x), new[] { 1, p });
        var max = engine.Reshape(PreprocessingTensorOps.ColumnMax(x), new[] { 1, p });
        var range = engine.TensorSubtract(max, min);
        var spread = engine.TensorBroadcastTo(engine.TensorGreaterThan(range, ops.FromDouble(1e-10)), new[] { n, p });
        var safeRange = engine.TensorWhere(engine.TensorGreaterThan(range, ops.FromDouble(1e-10)), range, PreprocessingTensorOps.Filled(new[] { 1, p }, ops.One));
        var scaled = engine.TensorMultiplyScalar(engine.TensorDivide(engine.TensorSubtract(x, min), safeRange), ops.FromDouble(bins));
        // Temporary lower limit of 0: the GPU engine gave bin -1 for doubles, as if the column minimum were rounded up.
        // Remove it once AiDotNet.Tensors reduces doubles exactly on the GPU.
        var binned = engine.TensorMax(engine.TensorMin(engine.TensorFloor(scaled), ops.FromDouble(bins - 1)), ops.Zero);
        return engine.TensorMultiply(binned, spread).Cast<int>();
    }

    /// <summary>
    /// Equal-width bin index of every entry of a 2-D tensor ([n, p]), per column, with a padded bin width:
    /// <c>min(floor((x - min) / ((max - min) / bins + 1e-10)), bins - 1)</c>.
    /// </summary>
    public static Tensor<int> EqualWidthBinsPaddedWidth<T>(Tensor<T> x, int bins)
    {
        if (CanUseDirectCpuReal<T>() && IsDense(x) && x.Rank == 2 && x.Shape[0] > 0 && x.Shape[1] > 0 && bins > 0)
        {
            var direct = EqualWidthBinsDirect(x, bins, mode: 2);
            if (direct is not null) return direct;
        }

        var engine = AiDotNetEngine.Current;
        var ops = MathHelper.GetNumericOperations<T>();
        int p = x.Shape[1];
        var min = engine.Reshape(PreprocessingTensorOps.ColumnMin(x), new[] { 1, p });
        var max = engine.Reshape(PreprocessingTensorOps.ColumnMax(x), new[] { 1, p });
        var width = engine.TensorAddScalar(
            engine.TensorDivideScalar(engine.TensorSubtract(max, min), ops.FromDouble(bins)), ops.FromDouble(1e-10));
        var scaled = engine.TensorDivide(engine.TensorSubtract(x, min), width);
        // Temporary lower limit of 0: the GPU engine gave bin -1 for doubles, as if the column minimum were rounded up.
        // Remove it once AiDotNet.Tensors reduces doubles exactly on the GPU.
        return engine.TensorMax(engine.TensorMin(engine.TensorFloor(scaled), ops.FromDouble(bins - 1)), ops.Zero).Cast<int>();
    }

    /// <summary>Returns null when any entry is NaN or infinite so the caller uses the engine path's nonfinite policy.</summary>
    private static Tensor<int>? EqualWidthBinsDirect<T>(Tensor<T> x, int bins, int mode)
    {
        int n = x.Shape[0];
        int p = x.Shape[1];
        int maxBin = bins - 1;
        var outArr = new int[checked(n * p)];

        if (typeof(T) == typeof(double))
        {
            double[] mins = ArrayPool<double>.Shared.Rent(p);
            double[] maxs = ArrayPool<double>.Shared.Rent(p);
            try
            {
                ref double xRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(x.AsSpan()));
                ref int oRef = ref MemoryMarshal.GetReference(outArr.AsSpan());
                for (int j = 0; j < p; j++)
                {
                    double v = Unsafe.Add(ref xRef, j);
                    if (double.IsNaN(v) || double.IsInfinity(v)) return null;
                    mins[j] = v;
                    maxs[j] = v;
                }

                for (int i = 1; i < n; i++)
                {
                    int rowOff = i * p;
                    for (int j = 0; j < p; j++)
                    {
                        double v = Unsafe.Add(ref xRef, rowOff + j);
                        if (double.IsNaN(v) || double.IsInfinity(v)) return null;
                        if (v < mins[j]) mins[j] = v;
                        if (v > maxs[j]) maxs[j] = v;
                    }
                }

                double binsD = bins;
                double maxBinD = maxBin;
                if (mode == 0)
                {
                    for (int j = 0; j < p; j++) maxs[j] = (maxs[j] - mins[j]) + 1e-10;
                    for (int i = 0; i < n; i++)
                    {
                        int rowOff = i * p;
                        for (int j = 0; j < p; j++)
                        {
                            double scaled = ((Unsafe.Add(ref xRef, rowOff + j) - mins[j]) / maxs[j]) * binsD;
                            double fl = Math.Floor(scaled);
                            Unsafe.Add(ref oRef, rowOff + j) = (int)(fl < maxBinD ? fl : maxBinD);
                        }
                    }
                }
                else if (mode == 1)
                {
                    for (int j = 0; j < p; j++)
                    {
                        double r = maxs[j] - mins[j];
                        maxs[j] = r > 1e-10 ? r : 0.0;
                    }

                    for (int i = 0; i < n; i++)
                    {
                        int rowOff = i * p;
                        for (int j = 0; j < p; j++)
                        {
                            double r = maxs[j];
                            if (r == 0.0)
                            {
                                Unsafe.Add(ref oRef, rowOff + j) = 0;
                            }
                            else
                            {
                                double scaled = ((Unsafe.Add(ref xRef, rowOff + j) - mins[j]) / r) * binsD;
                                double fl = Math.Floor(scaled);
                                Unsafe.Add(ref oRef, rowOff + j) = (int)(fl < maxBinD ? fl : maxBinD);
                            }
                        }
                    }
                }
                else
                {
                    for (int j = 0; j < p; j++) maxs[j] = (maxs[j] - mins[j]) / binsD + 1e-10;
                    for (int i = 0; i < n; i++)
                    {
                        int rowOff = i * p;
                        for (int j = 0; j < p; j++)
                        {
                            double scaled = (Unsafe.Add(ref xRef, rowOff + j) - mins[j]) / maxs[j];
                            double fl = Math.Floor(scaled);
                            Unsafe.Add(ref oRef, rowOff + j) = (int)(fl < maxBinD ? fl : maxBinD);
                        }
                    }
                }
            }
            finally
            {
                ArrayPool<double>.Shared.Return(mins);
                ArrayPool<double>.Shared.Return(maxs);
            }
        }
        else
        {
            float[] mins = ArrayPool<float>.Shared.Rent(p);
            float[] maxs = ArrayPool<float>.Shared.Rent(p);
            try
            {
                ref float xRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(x.AsSpan()));
                ref int oRef = ref MemoryMarshal.GetReference(outArr.AsSpan());
                for (int j = 0; j < p; j++)
                {
                    float v = Unsafe.Add(ref xRef, j);
                    if (float.IsNaN(v) || float.IsInfinity(v)) return null;
                    mins[j] = v;
                    maxs[j] = v;
                }

                for (int i = 1; i < n; i++)
                {
                    int rowOff = i * p;
                    for (int j = 0; j < p; j++)
                    {
                        float v = Unsafe.Add(ref xRef, rowOff + j);
                        if (float.IsNaN(v) || float.IsInfinity(v)) return null;
                        if (v < mins[j]) mins[j] = v;
                        if (v > maxs[j]) maxs[j] = v;
                    }
                }

                float binsF = bins;
                float maxBinF = maxBin;
                const float eps = 1e-10f;
                if (mode == 0)
                {
                    for (int j = 0; j < p; j++) maxs[j] = (maxs[j] - mins[j]) + eps;
                    for (int i = 0; i < n; i++)
                    {
                        int rowOff = i * p;
                        for (int j = 0; j < p; j++)
                        {
                            float scaled = ((Unsafe.Add(ref xRef, rowOff + j) - mins[j]) / maxs[j]) * binsF;
                            float fl = (float)Math.Floor(scaled);
                            Unsafe.Add(ref oRef, rowOff + j) = (int)(fl < maxBinF ? fl : maxBinF);
                        }
                    }
                }
                else if (mode == 1)
                {
                    for (int j = 0; j < p; j++)
                    {
                        float r = maxs[j] - mins[j];
                        maxs[j] = r > eps ? r : 0f;
                    }

                    for (int i = 0; i < n; i++)
                    {
                        int rowOff = i * p;
                        for (int j = 0; j < p; j++)
                        {
                            float r = maxs[j];
                            if (r == 0f)
                            {
                                Unsafe.Add(ref oRef, rowOff + j) = 0;
                            }
                            else
                            {
                                float scaled = ((Unsafe.Add(ref xRef, rowOff + j) - mins[j]) / r) * binsF;
                                float fl = (float)Math.Floor(scaled);
                                Unsafe.Add(ref oRef, rowOff + j) = (int)(fl < maxBinF ? fl : maxBinF);
                            }
                        }
                    }
                }
                else
                {
                    for (int j = 0; j < p; j++) maxs[j] = (maxs[j] - mins[j]) / binsF + eps;
                    for (int i = 0; i < n; i++)
                    {
                        int rowOff = i * p;
                        for (int j = 0; j < p; j++)
                        {
                            float scaled = (Unsafe.Add(ref xRef, rowOff + j) - mins[j]) / maxs[j];
                            float fl = (float)Math.Floor(scaled);
                            Unsafe.Add(ref oRef, rowOff + j) = (int)(fl < maxBinF ? fl : maxBinF);
                        }
                    }
                }
            }
            finally
            {
                ArrayPool<float>.Shared.Return(mins);
                ArrayPool<float>.Shared.Return(maxs);
            }
        }

        return new Tensor<int>(outArr, new[] { n, p });
    }

    /// <summary>
    /// Mutual information in bits between every column of <paramref name="a"/> ([n, p], values in 0..aCard-1)
    /// and the discrete variable <paramref name="b"/> ([n] or [n, 1], values in 0..bCard-1), clamped at 0. Returns [p].
    /// </summary>
    public static Tensor<T> MutualInformationBits<T>(Tensor<int> a, int aCard, Tensor<int> b, int bCard)
    {
        if (CanUseDirectCpuReal<T>() && IsDense(a) && IsDense(b)
            && a.Rank == 2 && b.Length == a.Shape[0] && aCard > 0 && bCard > 0)
        {
            int nRows = a.Shape[0];
            int pCols = a.Shape[1];
            int cells = checked(aCard * bCard);
            var outArr = new T[pCols];
            if (nRows == 0 || pCols == 0)
                return new Tensor<T>(outArr, new[] { pCols });

            int totalCells = checked(pCols * cells);
            int[] counts = ArrayPool<int>.Shared.Rent(totalCells);
            int[] pb = ArrayPool<int>.Shared.Rent(bCard);
            int[] pa = ArrayPool<int>.Shared.Rent(aCard);
            try
            {
                Array.Clear(counts, 0, totalCells);
                Array.Clear(pb, 0, bCard);
                ref int aRef = ref MemoryMarshal.GetReference(a.AsSpan());
                ref int bRef = ref MemoryMarshal.GetReference(b.AsSpan());

                for (int i = 0; i < nRows; i++)
                {
                    int bv = Unsafe.Add(ref bRef, i);
                    if ((uint)bv >= (uint)bCard) goto Fallback;
                    pb[bv]++;
                    int rowOff = i * pCols;
                    for (int j = 0; j < pCols; j++)
                    {
                        int av = Unsafe.Add(ref aRef, rowOff + j);
                        if ((uint)av >= (uint)aCard) goto Fallback;
                        counts[j * cells + av * bCard + bv]++;
                    }
                }

                double invN = 1.0 / nRows;
                if (typeof(T) == typeof(double))
                {
                    ref double oRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(outArr.AsSpan()));
                    for (int j = 0; j < pCols; j++)
                    {
                        int baseOff = j * cells;
                        for (int av = 0; av < aCard; av++)
                        {
                            int s = 0;
                            int aOff = baseOff + av * bCard;
                            for (int bv = 0; bv < bCard; bv++) s += counts[aOff + bv];
                            pa[av] = s;
                        }

                        double mi = 0.0;
                        for (int av = 0; av < aCard; av++)
                        {
                            int ca = pa[av];
                            if (ca == 0) continue;
                            double paProb = ca * invN;
                            int aOff = baseOff + av * bCard;
                            for (int bv = 0; bv < bCard; bv++)
                            {
                                int cab = counts[aOff + bv];
                                if (cab > 0)
                                {
                                    double pab = cab * invN;
                                    double expected = paProb * (pb[bv] * invN);
                                    mi += pab * Math.Log(pab / expected);
                                }
                            }
                        }

                        double bits = mi / Ln2;
                        Unsafe.Add(ref oRef, j) = bits > 0.0 ? bits : 0.0;
                    }
                }
                else
                {
                    ref float oRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(outArr.AsSpan()));
                    float ln2F = (float)Ln2;
                    for (int j = 0; j < pCols; j++)
                    {
                        int baseOff = j * cells;
                        for (int av = 0; av < aCard; av++)
                        {
                            int s = 0;
                            int aOff = baseOff + av * bCard;
                            for (int bv = 0; bv < bCard; bv++) s += counts[aOff + bv];
                            pa[av] = s;
                        }

                        float mi = 0f;
                        for (int av = 0; av < aCard; av++)
                        {
                            int ca = pa[av];
                            if (ca == 0) continue;
                            float paProb = ca / (float)nRows;
                            int aOff = baseOff + av * bCard;
                            for (int bv = 0; bv < bCard; bv++)
                            {
                                int cab = counts[aOff + bv];
                                if (cab > 0)
                                {
                                    float pab = cab / (float)nRows;
                                    float expected = paProb * (pb[bv] / (float)nRows);
                                    mi += pab * (float)Math.Log(pab / expected);
                                }
                            }
                        }

                        float bits = mi / ln2F;
                        Unsafe.Add(ref oRef, j) = bits > 0f ? bits : 0f;
                    }
                }

                return new Tensor<T>(outArr, new[] { pCols });
            }
            finally
            {
                ArrayPool<int>.Shared.Return(counts);
                ArrayPool<int>.Shared.Return(pb);
                ArrayPool<int>.Shared.Return(pa);
            }
        }

    Fallback:
        var engine = AiDotNetEngine.Current;
        int n = a.Shape[0];
        var nats = MutualInformation(JointCounts<T>(a, aCard, b, bCard), n);
        return engine.TensorMax(ToBits(nats), MathHelper.GetNumericOperations<T>().Zero);
    }

    /// <summary>Equal-width bin index of every entry of a 1-D tensor ([n] to [n, 1]), see <see cref="EqualWidthBins{T}(Tensor{T}, int)"/>.</summary>
    public static Tensor<int> EqualWidthBins<T>(Vector<T> values, int bins) =>
        EqualWidthBins(AiDotNetEngine.Current.Reshape(Tensor<T>.FromVector(values), new[] { values.Length, 1 }), bins);

    /// <summary>
    /// Equal-frequency (rank) bin index of every entry of a 1-D tensor: the entry of ascending rank r (ties in index
    /// order) goes to bin <c>min(r * bins / n, bins - 1)</c>. Returns [n].
    /// </summary>
    public static Tensor<int> RankBins<T>(Tensor<T> values, int bins)
    {
        int n = values.Length;
        var order = PreprocessingTensorOps.StableOrder(values, descending: false);
        if (CanUseDirectCpu<T>() && n > 0 && bins > 0)
        {
            var result = new int[n];
            int maxBin = bins - 1;
            for (int r = 0; r < n; r++)
            {
                int bin = (int)((long)r * bins / n);
                result[order[r]] = bin < maxBin ? bin : maxBin;
            }

            return new Tensor<int>(result, new[] { n });
        }

        var ranks = AiDotNetEngine.Current.TensorArgsort(new Tensor<int>(order, new[] { n }), 0, false);
        var binOfRank = new int[n];
        for (int r = 0; r < n; r++)
            binOfRank[r] = Math.Min((int)((long)r * bins / n), bins - 1);
        return AiDotNetEngine.Current.TensorIndexSelect(new Tensor<int>(binOfRank, new[] { n }), ranks, 0);
    }

    /// <summary>
    /// Contingency tables of every column of <paramref name="a"/> ([n, p], values in 0..aCard-1) against the single
    /// discrete variable <paramref name="b"/> ([n] or [n, 1], values in 0..bCard-1), from one bincount.
    /// Returns the counts as [p, aCard, bCard].
    /// </summary>
    public static Tensor<T> JointCounts<T>(Tensor<int> a, int aCard, Tensor<int> b, int bCard)
    {
        int n = a.Shape[0];
        int p = a.Shape[1];
        int cells = checked(aCard * bCard);
        if (n == 0 || p == 0)
            return new Tensor<T>(new[] { p, aCard, bCard });

        if (CanUseDirectCpuReal<T>() && IsDense(a) && IsDense(b)
            && a.Rank == 2 && b.Length == n && aCard > 0 && bCard > 0)
        {
            int totalCells = checked(p * cells);
            // Count in integers (exact up to int.MaxValue observations per cell, like the engine's TensorBinCount),
            // then convert once: float accumulation stops growing at 2^24.
            var countArr = new int[totalCells];
            ref int aRef = ref MemoryMarshal.GetReference(a.AsSpan());
            ref int bRef = ref MemoryMarshal.GetReference(b.AsSpan());
            ref int cRef = ref MemoryMarshal.GetReference(countArr.AsSpan());
            for (int i = 0; i < n; i++)
            {
                int bv = Unsafe.Add(ref bRef, i);
                if ((uint)bv >= (uint)bCard) goto Fallback;
                int rowOff = i * p;
                for (int j = 0; j < p; j++)
                {
                    int av = Unsafe.Add(ref aRef, rowOff + j);
                    if ((uint)av >= (uint)aCard) goto Fallback;
                    Unsafe.Add(ref cRef, j * cells + av * bCard + bv)++;
                }
            }

            var outArr = new T[totalCells];
            if (typeof(T) == typeof(double))
            {
                ref double oRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(outArr.AsSpan()));
                for (int c = 0; c < totalCells; c++) Unsafe.Add(ref oRef, c) = countArr[c];
            }
            else
            {
                ref float oRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(outArr.AsSpan()));
                for (int c = 0; c < totalCells; c++) Unsafe.Add(ref oRef, c) = countArr[c];
            }

            return new Tensor<T>(outArr, new[] { p, aCard, bCard });
        }

    Fallback:
        var engine = AiDotNetEngine.Current;
        var bColumn = engine.TensorBroadcastTo(engine.Reshape(b, new[] { n, 1 }), new[] { n, p });
        var offsets = new int[p];
        for (int j = 0; j < p; j++)
            offsets[j] = j * cells;
        var columnOffsets = engine.TensorBroadcastTo(new Tensor<int>(offsets, new[] { 1, p }), new[] { n, p });
        var keys = engine.TensorAdd(engine.TensorAdd(engine.TensorMultiplyScalar(a, bCard), bColumn), columnOffsets);
        var counts = engine.TensorBinCount(engine.Reshape(keys, new[] { n * p }), p * cells);
        return engine.Reshape(counts, new[] { p, aCard, bCard }).Cast<T>();
    }

    /// <summary>
    /// The joint discrete variable of two binned columns, <c>a * bCard + b</c> (cardinality aCard * bCard).
    /// <paramref name="a"/> is [n, 1] and <paramref name="b"/> is [n, q]; the result is [n, q].
    /// </summary>
    public static Tensor<int> Combine(Tensor<int> a, Tensor<int> b, int bCard)
    {
        if (CanUseDirectCpu<int>() && IsDense(a) && IsDense(b) && b.Rank == 2 && a.Length == b.Shape[0])
        {
            int nRows = b.Shape[0];
            int qCols = b.Shape[1];
            var outArr = new int[checked(nRows * qCols)];
            ref int aRef = ref MemoryMarshal.GetReference(a.AsSpan());
            ref int bRef = ref MemoryMarshal.GetReference(b.AsSpan());
            ref int oRef = ref MemoryMarshal.GetReference(outArr.AsSpan());
            for (int i = 0; i < nRows; i++)
            {
                int aScaled = Unsafe.Add(ref aRef, i) * bCard;
                int rowOff = i * qCols;
                for (int j = 0; j < qCols; j++)
                {
                    Unsafe.Add(ref oRef, rowOff + j) = aScaled + Unsafe.Add(ref bRef, rowOff + j);
                }
            }

            return new Tensor<int>(outArr, new[] { nRows, qCols });
        }

        var engine = AiDotNetEngine.Current;
        int n = b.Shape[0];
        int q = b.Shape[1];
        return engine.TensorAdd(
            engine.TensorMultiplyScalar(engine.TensorBroadcastTo(engine.Reshape(a, new[] { n, 1 }), new[] { n, q }), bCard), b);
    }

    /// <summary>
    /// Mutual information (natural log) of each [aCard, bCard] contingency table in <paramref name="counts"/>
    /// ([p, aCard, bCard]) over <paramref name="n"/> samples:
    /// <c>sum p(a,b) log(p(a,b) / (p(a) p(b)))</c> over the non-empty cells. Returns [p].
    /// </summary>
    public static Tensor<T> MutualInformation<T>(Tensor<T> counts, int n)
    {
        if (CanUseDirectCpuReal<T>() && IsDense(counts) && counts.Rank == 3 && n > 0)
        {
            int p = counts.Shape[0];
            int aCard = counts.Shape[1];
            int bCard = counts.Shape[2];
            var outArr = new T[p];
            if (p == 0 || aCard == 0 || bCard == 0)
                return new Tensor<T>(outArr, new[] { p });

            int cells = aCard * bCard;
            if (typeof(T) == typeof(double))
            {
                double[] pa = ArrayPool<double>.Shared.Rent(aCard);
                double[] pb = ArrayPool<double>.Shared.Rent(bCard);
                try
                {
                    ref double cRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(counts.AsSpan()));
                    ref double oRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(outArr.AsSpan()));
                    double invN = 1.0 / n;
                    for (int j = 0; j < p; j++)
                    {
                        int baseOff = j * cells;
                        Array.Clear(pa, 0, aCard);
                        Array.Clear(pb, 0, bCard);
                        for (int av = 0; av < aCard; av++)
                        {
                            int aOff = baseOff + av * bCard;
                            double rowSum = 0.0;
                            for (int bv = 0; bv < bCard; bv++)
                            {
                                double v = Unsafe.Add(ref cRef, aOff + bv) * invN;
                                rowSum += v;
                                pb[bv] += v;
                            }

                            pa[av] = rowSum;
                        }

                        double mi = 0.0;
                        for (int av = 0; av < aCard; av++)
                        {
                            int aOff = baseOff + av * bCard;
                            double paVal = pa[av];
                            for (int bv = 0; bv < bCard; bv++)
                            {
                                double pab = Unsafe.Add(ref cRef, aOff + bv) * invN;
                                if (pab > 0.0)
                                {
                                    double expVal = paVal * pb[bv];
                                    if (expVal > 0.0)
                                    {
                                        mi += pab * Math.Log(pab / expVal);
                                    }
                                }
                            }
                        }

                        Unsafe.Add(ref oRef, j) = mi;
                    }
                }
                finally
                {
                    ArrayPool<double>.Shared.Return(pa);
                    ArrayPool<double>.Shared.Return(pb);
                }
            }
            else
            {
                float[] pa = ArrayPool<float>.Shared.Rent(aCard);
                float[] pb = ArrayPool<float>.Shared.Rent(bCard);
                try
                {
                    ref float cRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(counts.AsSpan()));
                    ref float oRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(outArr.AsSpan()));
                    float nf = n;
                    for (int j = 0; j < p; j++)
                    {
                        int baseOff = j * cells;
                        Array.Clear(pa, 0, aCard);
                        Array.Clear(pb, 0, bCard);
                        for (int av = 0; av < aCard; av++)
                        {
                            int aOff = baseOff + av * bCard;
                            float rowSum = 0f;
                            for (int bv = 0; bv < bCard; bv++)
                            {
                                float v = Unsafe.Add(ref cRef, aOff + bv) / nf;
                                rowSum += v;
                                pb[bv] += v;
                            }

                            pa[av] = rowSum;
                        }

                        float mi = 0f;
                        for (int av = 0; av < aCard; av++)
                        {
                            int aOff = baseOff + av * bCard;
                            float paVal = pa[av];
                            for (int bv = 0; bv < bCard; bv++)
                            {
                                float pab = Unsafe.Add(ref cRef, aOff + bv) / nf;
                                if (pab > 0f)
                                {
                                    float expVal = paVal * pb[bv];
                                    if (expVal > 0f)
                                    {
                                        mi += pab * (float)Math.Log(pab / expVal);
                                    }
                                }
                            }
                        }

                        Unsafe.Add(ref oRef, j) = mi;
                    }
                }
                finally
                {
                    ArrayPool<float>.Shared.Return(pa);
                    ArrayPool<float>.Shared.Return(pb);
                }
            }

            return new Tensor<T>(outArr, new[] { p });
        }

        var engine = AiDotNetEngine.Current;
        var ops = MathHelper.GetNumericOperations<T>();
        var pabT = engine.TensorDivideScalar(counts, ops.FromDouble(n));
        var paT = engine.ReduceSum(pabT, new[] { 2 }, true);
        var pbT = engine.ReduceSum(pabT, new[] { 1 }, true);
        var shape = counts.Shape.ToArray();
        var expected = engine.TensorMultiply(engine.TensorBroadcastTo(paT, shape), engine.TensorBroadcastTo(pbT, shape));
        return SumNonEmpty(pabT, engine.TensorLog(SafeRatio(pabT, expected)));
    }

    /// <summary>
    /// Conditional entropy H(B | A) (natural log) of each [aCard, bCard] contingency table in
    /// <paramref name="counts"/> ([p, aCard, bCard]): <c>-sum p(a) sum p(b|a) log p(b|a)</c>. Returns [p].
    /// </summary>
    public static Tensor<T> ConditionalEntropy<T>(Tensor<T> counts, int n)
    {
        if (CanUseDirectCpuReal<T>() && IsDense(counts) && counts.Rank == 3 && n > 0)
        {
            int p = counts.Shape[0];
            int aCard = counts.Shape[1];
            int bCard = counts.Shape[2];
            var outArr = new T[p];
            int cells = aCard * bCard;
            if (typeof(T) == typeof(double))
            {
                ref double cRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(counts.AsSpan()));
                ref double oRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(outArr.AsSpan()));
                double invN = 1.0 / n;
                for (int j = 0; j < p; j++)
                {
                    int baseOff = j * cells;
                    double sum = 0.0;
                    for (int av = 0; av < aCard; av++)
                    {
                        int aOff = baseOff + av * bCard;
                        double aCount = 0.0;
                        for (int bv = 0; bv < bCard; bv++) aCount += Unsafe.Add(ref cRef, aOff + bv);
                        if (!(aCount > 0.0)) continue;
                        double paVal = aCount * invN;
                        for (int bv = 0; bv < bCard; bv++)
                        {
                            double c = Unsafe.Add(ref cRef, aOff + bv);
                            if (c > 0.0)
                            {
                                double pba = c / aCount;
                                sum += (paVal * pba) * Math.Log(pba);
                            }
                        }
                    }

                    Unsafe.Add(ref oRef, j) = -sum;
                }
            }
            else
            {
                ref float cRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(counts.AsSpan()));
                ref float oRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(outArr.AsSpan()));
                float nf = n;
                for (int j = 0; j < p; j++)
                {
                    int baseOff = j * cells;
                    float sum = 0f;
                    for (int av = 0; av < aCard; av++)
                    {
                        int aOff = baseOff + av * bCard;
                        float aCount = 0f;
                        for (int bv = 0; bv < bCard; bv++) aCount += Unsafe.Add(ref cRef, aOff + bv);
                        if (!(aCount > 0f)) continue;
                        float paVal = aCount / nf;
                        for (int bv = 0; bv < bCard; bv++)
                        {
                            float c = Unsafe.Add(ref cRef, aOff + bv);
                            if (c > 0f)
                            {
                                float pba = c / aCount;
                                sum += (paVal * pba) * (float)Math.Log(pba);
                            }
                        }
                    }

                    Unsafe.Add(ref oRef, j) = -sum;
                }
            }

            return new Tensor<T>(outArr, new[] { p });
        }

        var engine = AiDotNetEngine.Current;
        var ops = MathHelper.GetNumericOperations<T>();
        var aCounts = engine.ReduceSum(counts, new[] { 2 }, true);
        var pbaT = SafeRatio(counts, aCounts);
        var paT = engine.TensorDivideScalar(aCounts, ops.FromDouble(n));
        var weighted = engine.TensorMultiply(engine.TensorBroadcastTo(paT, counts.Shape.ToArray()), pbaT);
        return engine.TensorNegate(SumNonEmpty(weighted, engine.TensorLog(pbaT), counts));
    }

    /// <summary>
    /// Entropy (natural log) of each discrete distribution held as counts along the last axis of a [p, k] tensor
    /// over <paramref name="n"/> samples: <c>-sum p log p</c> over the non-empty cells. Returns [p].
    /// </summary>
    public static Tensor<T> Entropy<T>(Tensor<T> counts, int n)
    {
        if (CanUseDirectCpuReal<T>() && IsDense(counts) && counts.Rank == 2 && n > 0)
        {
            int p = counts.Shape[0];
            int k = counts.Shape[1];
            var outArr = new T[p];
            if (typeof(T) == typeof(double))
            {
                ref double cRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(counts.AsSpan()));
                ref double oRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(outArr.AsSpan()));
                double invN = 1.0 / n;
                for (int i = 0; i < p; i++)
                {
                    int rowOff = i * k;
                    double sum = 0.0;
                    for (int j = 0; j < k; j++)
                    {
                        double c = Unsafe.Add(ref cRef, rowOff + j);
                        if (c > 0.0)
                        {
                            double prob = c * invN;
                            sum += prob * Math.Log(prob);
                        }
                    }

                    Unsafe.Add(ref oRef, i) = -sum;
                }
            }
            else
            {
                ref float cRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(counts.AsSpan()));
                ref float oRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(outArr.AsSpan()));
                float nf = n;
                for (int i = 0; i < p; i++)
                {
                    int rowOff = i * k;
                    float sum = 0f;
                    for (int j = 0; j < k; j++)
                    {
                        float c = Unsafe.Add(ref cRef, rowOff + j);
                        if (c > 0f)
                        {
                            float prob = c / nf;
                            sum += prob * (float)Math.Log(prob);
                        }
                    }

                    Unsafe.Add(ref oRef, i) = -sum;
                }
            }

            return new Tensor<T>(outArr, new[] { p });
        }

        var engine = AiDotNetEngine.Current;
        var ops = MathHelper.GetNumericOperations<T>();
        var probabilities = engine.TensorDivideScalar(counts, ops.FromDouble(n));
        var safe = engine.TensorWhere(
            engine.TensorGreaterThan(counts, ops.Zero), probabilities, PreprocessingTensorOps.Filled(counts.Shape.ToArray(), ops.One));
        var terms = engine.TensorMultiply(probabilities, engine.TensorLog(safe));
        return engine.TensorNegate(engine.ReduceSum(terms, new[] { counts.Rank - 1 }, false));
    }

    /// <summary>
    /// |Pearson correlation| of every column of <paramref name="x"/> ([n, p]) with the target column
    /// <paramref name="y"/> ([n, 1]), as [p]; <paramref name="fallback"/> where either sum of squared deviations
    /// is not above 1e-10.
    /// </summary>
    public static Tensor<T> AbsCorrelationWithTarget<T>(Tensor<T> x, Tensor<T> y, T fallback)
    {
        if (CanUseDirectCpuReal<T>() && IsDense(x) && IsDense(y)
            && x.Rank == 2 && x.Shape[0] > 0 && x.Shape[1] > 0 && y.Length == x.Shape[0])
        {
            int n = x.Shape[0];
            int pCols = x.Shape[1];
            var outArr = new T[pCols];
            if (typeof(T) == typeof(double))
            {
                ref double xRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(x.AsSpan()));
                ref double yRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(y.AsSpan()));
                ref double oRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(outArr.AsSpan()));
                double fb = Unsafe.As<T, double>(ref fallback);
                double yMean = 0.0;
                for (int i = 0; i < n; i++) yMean += Unsafe.Add(ref yRef, i);
                yMean /= n;
                double syy = 0.0;
                for (int i = 0; i < n; i++)
                {
                    double dy = Unsafe.Add(ref yRef, i) - yMean;
                    syy += dy * dy;
                }

                if (!(syy > 1e-10))
                {
                    for (int j = 0; j < pCols; j++) Unsafe.Add(ref oRef, j) = fb;
                    return new Tensor<T>(outArr, new[] { pCols });
                }

                double[] xMeans = ArrayPool<double>.Shared.Rent(pCols);
                double[] sxx = ArrayPool<double>.Shared.Rent(pCols);
                double[] sxy = ArrayPool<double>.Shared.Rent(pCols);
                try
                {
                    Array.Clear(xMeans, 0, pCols);
                    Array.Clear(sxx, 0, pCols);
                    Array.Clear(sxy, 0, pCols);
                    for (int i = 0; i < n; i++)
                    {
                        int rowOff = i * pCols;
                        for (int j = 0; j < pCols; j++) xMeans[j] += Unsafe.Add(ref xRef, rowOff + j);
                    }

                    for (int j = 0; j < pCols; j++) xMeans[j] /= n;
                    for (int i = 0; i < n; i++)
                    {
                        int rowOff = i * pCols;
                        double dy = Unsafe.Add(ref yRef, i) - yMean;
                        for (int j = 0; j < pCols; j++)
                        {
                            double dx = Unsafe.Add(ref xRef, rowOff + j) - xMeans[j];
                            sxx[j] += dx * dx;
                            sxy[j] += dx * dy;
                        }
                    }

                    for (int j = 0; j < pCols; j++)
                    {
                        Unsafe.Add(ref oRef, j) = sxx[j] > 1e-10
                            ? Math.Abs(sxy[j] / Math.Sqrt(sxx[j] * syy))
                            : fb;
                    }
                }
                finally
                {
                    ArrayPool<double>.Shared.Return(xMeans);
                    ArrayPool<double>.Shared.Return(sxx);
                    ArrayPool<double>.Shared.Return(sxy);
                }
            }
            else
            {
                ref float xRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(x.AsSpan()));
                ref float yRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(y.AsSpan()));
                ref float oRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(outArr.AsSpan()));
                float fb = Unsafe.As<T, float>(ref fallback);
                const float eps = 1e-10f;
                float yMean = 0f;
                for (int i = 0; i < n; i++) yMean += Unsafe.Add(ref yRef, i);
                yMean /= n;
                float syy = 0f;
                for (int i = 0; i < n; i++)
                {
                    float dy = Unsafe.Add(ref yRef, i) - yMean;
                    syy += dy * dy;
                }

                if (!(syy > eps))
                {
                    for (int j = 0; j < pCols; j++) Unsafe.Add(ref oRef, j) = fb;
                    return new Tensor<T>(outArr, new[] { pCols });
                }

                float[] xMeans = ArrayPool<float>.Shared.Rent(pCols);
                float[] sxx = ArrayPool<float>.Shared.Rent(pCols);
                float[] sxy = ArrayPool<float>.Shared.Rent(pCols);
                try
                {
                    Array.Clear(xMeans, 0, pCols);
                    Array.Clear(sxx, 0, pCols);
                    Array.Clear(sxy, 0, pCols);
                    for (int i = 0; i < n; i++)
                    {
                        int rowOff = i * pCols;
                        for (int j = 0; j < pCols; j++) xMeans[j] += Unsafe.Add(ref xRef, rowOff + j);
                    }

                    for (int j = 0; j < pCols; j++) xMeans[j] /= n;
                    for (int i = 0; i < n; i++)
                    {
                        int rowOff = i * pCols;
                        float dy = Unsafe.Add(ref yRef, i) - yMean;
                        for (int j = 0; j < pCols; j++)
                        {
                            float dx = Unsafe.Add(ref xRef, rowOff + j) - xMeans[j];
                            sxx[j] += dx * dx;
                            sxy[j] += dx * dy;
                        }
                    }

                    for (int j = 0; j < pCols; j++)
                    {
                        Unsafe.Add(ref oRef, j) = sxx[j] > eps
                            ? Math.Abs(sxy[j] / (float)Math.Sqrt(sxx[j] * syy))
                            : fb;
                    }
                }
                finally
                {
                    ArrayPool<float>.Shared.Return(xMeans);
                    ArrayPool<float>.Shared.Return(sxx);
                    ArrayPool<float>.Shared.Return(sxy);
                }
            }

            return new Tensor<T>(outArr, new[] { pCols });
        }

        var engine = AiDotNetEngine.Current;
        var ops = MathHelper.GetNumericOperations<T>();
        int p = x.Shape[1];
        var xc = engine.TensorSubtract(x, engine.ReduceMean(x, new[] { 0 }, true));
        var yc = engine.TensorSubtract(y, engine.ReduceMean(y, new[] { 0 }, true));
        var sxyT = engine.Reshape(engine.TensorMatMul(engine.TensorTranspose(xc), yc), new[] { p });
        var sxxT = engine.ReduceSum(engine.TensorSquare(xc), new[] { 0 }, false);
        T syyT = engine.TensorSum(engine.TensorSquare(yc));
        var fallbackScores = PreprocessingTensorOps.Filled(new[] { p }, fallback);
        if (!ops.GreaterThan(syyT, ops.FromDouble(1e-10)))
            return fallbackScores;

        var defined = engine.TensorGreaterThan(sxxT, ops.FromDouble(1e-10));
        var safeSxx = engine.TensorWhere(defined, sxxT, PreprocessingTensorOps.Filled(new[] { p }, ops.One));
        var correlation = engine.TensorAbs(engine.TensorDivide(sxyT, engine.TensorSqrt(engine.TensorMultiplyScalar(safeSxx, syyT))));
        return engine.TensorWhere(defined, correlation, fallbackScores);
    }

    /// <summary>
    /// The class index (position among the sorted distinct values) of every entry of a label tensor, and the
    /// number of distinct classes.
    /// </summary>
    public static Tensor<int> ClassIndices<T>(Tensor<T> labels, out int classCount)
    {
        if (CanUseDirectCpuReal<T>() && IsDense(labels))
        {
            int n = labels.Length;
            var outArr = new int[n];
            if (n == 0)
            {
                classCount = 0;
                return new Tensor<int>(outArr, new[] { 0 });
            }

            if (typeof(T) == typeof(double))
            {
                var set = new SortedSet<double>();
                ref double sRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(labels.AsSpan()));
                for (int i = 0; i < n; i++)
                {
                    double v = Unsafe.Add(ref sRef, i);
                    if (double.IsNaN(v)) goto Fallback;
                    set.Add(v);
                }

                var map = new Dictionary<double, int>(set.Count);
                int idx = 0;
                foreach (double v in set) map[v] = idx++;
                for (int i = 0; i < n; i++) outArr[i] = map[Unsafe.Add(ref sRef, i)];
                classCount = set.Count;
                return new Tensor<int>(outArr, new[] { n });
            }
            else
            {
                var set = new SortedSet<float>();
                ref float sRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(labels.AsSpan()));
                for (int i = 0; i < n; i++)
                {
                    float v = Unsafe.Add(ref sRef, i);
                    if (float.IsNaN(v)) goto Fallback;
                    set.Add(v);
                }

                var map = new Dictionary<float, int>(set.Count);
                int idx = 0;
                foreach (float v in set) map[v] = idx++;
                for (int i = 0; i < n; i++) outArr[i] = map[Unsafe.Add(ref sRef, i)];
                classCount = set.Count;
                return new Tensor<int>(outArr, new[] { n });
            }
        }

    Fallback:
        var engine = AiDotNetEngine.Current;
        var flat = labels.Rank == 1 ? labels : engine.Reshape(labels, new[] { labels.Length });
        var classes = engine.TensorUnique(flat, true);
        classCount = classes.Length;
        return engine.TensorSearchSorted(classes, flat, false);
    }

    /// <summary>
    /// Two-sided p-value of the t-test of a correlation coefficient (scipy.stats.pearsonr):
    /// <c>p = I_{1 - r^2}(dof / 2, 1 / 2)</c>, evaluated in double via <see cref="FilterStatisticTensorOps.RegularizedIncompleteBeta{T}"/>
    /// with <c>1 - r^2 = (1 - |r|)(1 + |r|)</c> so neither small nor near-unit correlations suffer cancellation.
    /// NaN when dof &lt; 1.
    /// </summary>
    public static Tensor<T> CorrelationPValue<T>(Tensor<T> r, int dof)
    {
        var engine = AiDotNetEngine.Current;
        var ops = MathHelper.GetNumericOperations<T>();
        var shape = r.Shape.ToArray();
        if (dof < 1)
            return PreprocessingTensorOps.Filled(shape, ops.FromDouble(double.NaN));

        var wideR = r.Cast<double>();
        var absR = engine.TensorMin(engine.TensorAbs(wideR), 1.0);
        var oneMinusX = engine.TensorSquare(absR);
        var x = engine.TensorMultiply(engine.ScalarMinusTensor(1.0, absR), engine.TensorAddScalar(absR, 1.0));
        var p = FilterStatisticTensorOps.RegularizedIncompleteBeta(
            PreprocessingTensorOps.Filled(shape, dof * 0.5),
            PreprocessingTensorOps.Filled(shape, 0.5),
            x,
            oneMinusX);
        return engine.TensorMax(engine.TensorMin(p, 1.0), 0.0).Cast<T>();
    }

    /// <summary>Converts a natural-log information value to bits.</summary>
    public static Tensor<T> ToBits<T>(Tensor<T> nats)
    {
        if (CanUseDirectCpuReal<T>() && IsDense(nats))
        {
            int n = nats.Length;
            var outArr = new T[n];
            if (typeof(T) == typeof(double))
            {
                ref double sRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(nats.AsSpan()));
                ref double dRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(outArr.AsSpan()));
                for (int i = 0; i < n; i++) Unsafe.Add(ref dRef, i) = Unsafe.Add(ref sRef, i) / Ln2;
            }
            else
            {
                ref float sRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(nats.AsSpan()));
                ref float dRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(outArr.AsSpan()));
                float ln2F = (float)Ln2;
                for (int i = 0; i < n; i++) Unsafe.Add(ref dRef, i) = Unsafe.Add(ref sRef, i) / ln2F;
            }

            return new Tensor<T>(outArr, nats._shape);
        }

        return AiDotNetEngine.Current.TensorDivideScalar(nats, MathHelper.GetNumericOperations<T>().FromDouble(Math.Log(2)));
    }

    /// <summary><c>numerator / denominator</c> where the denominator is positive, 1 elsewhere (so its log is 0).</summary>
    private static Tensor<T> SafeRatio<T>(Tensor<T> numerator, Tensor<T> denominator)
    {
        var engine = AiDotNetEngine.Current;
        var ops = MathHelper.GetNumericOperations<T>();
        var shape = numerator.Shape.ToArray();
        var den = engine.TensorBroadcastTo(denominator, shape);
        var positive = engine.TensorGreaterThan(den, ops.Zero);
        var safeDen = engine.TensorWhere(positive, den, PreprocessingTensorOps.Filled(shape, ops.One));
        var ratio = engine.TensorDivide(numerator, safeDen);
        var nonEmpty = engine.TensorGreaterThan(numerator, ops.Zero);
        return engine.TensorWhere(nonEmpty, ratio, PreprocessingTensorOps.Filled(shape, ops.One));
    }

    /// <summary>Sums <c>weight * logTerm</c> over the last two axes of [p, a, b], skipping the empty cells.</summary>
    private static Tensor<T> SumNonEmpty<T>(Tensor<T> weight, Tensor<T> logTerm, Tensor<T>? cells = null)
    {
        var engine = AiDotNetEngine.Current;
        var ops = MathHelper.GetNumericOperations<T>();
        var nonEmpty = engine.TensorGreaterThan(cells ?? weight, ops.Zero);
        var terms = engine.TensorMultiply(nonEmpty, engine.TensorMultiply(weight, logTerm));
        return engine.ReduceSum(terms, new[] { 1, 2 }, false);
    }
}
