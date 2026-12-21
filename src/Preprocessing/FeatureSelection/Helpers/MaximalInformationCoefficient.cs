using System.Buffers;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Preprocessing.FeatureSelection.Helpers;

/// <summary>
/// The maximal information coefficient (MIC) of Reshef et al. 2011 ("Detecting Novel Associations in Large Data
/// Sets", Science 334), computed with the ApproxMaxMI heuristic of the paper's supplement (SOM, Algorithms 2-5)
/// exactly as minepy/libmine implements it (<c>mine_compute_score</c> with <c>EST_MIC_APPROX</c>, then
/// <c>mine_mic</c>).
/// </summary>
/// <remarks>
/// <para>
/// For a sample of size n the grid budget is <c>B = max(n^alpha, 4)</c> when <c>0 &lt; alpha &lt;= 1</c> and
/// <c>B = min(alpha, n)</c> when <c>alpha &gt;= 4</c>. For every y-axis size <c>y = 2 .. floor(B/2)</c> the y axis is
/// equipartitioned, the x axis is split into at most <c>c * (m + 1)</c> superclumps (<c>m = floor(B/y) - 1</c>) and
/// the dynamic program OptimizeXAxis finds, for every x-axis size <c>2 .. m + 1</c>, the x partition with the largest
/// mutual information. Each value is normalized by <c>log(min(x, q))</c>; the same is done with the axes swapped and
/// MIC is the largest normalized value.
/// </para>
/// <para>
/// The partition maps are integer label data; the entropies and the dynamic program run as whole-array engine
/// operations in T over the cumulative histogram of the grid.
/// </para>
/// </remarks>
internal static class MaximalInformationCoefficient
{
    /// <summary>The paper's default exponent of the grid budget <c>B(n) = n^alpha</c>.</summary>
    public const double DefaultAlpha = 0.6;

    /// <summary>The paper's default clump factor (at most <c>c * x</c> superclumps on the x axis).</summary>
    public const double DefaultClumps = 15;

    /// <summary>Checks the MINE parameters the way <c>mine_check_parameter</c> does.</summary>
    public static void Validate(double alpha, double c, string alphaName, string cName)
    {
        if (!((alpha > 0.0 && alpha <= 1.0) || alpha >= 4.0))
            throw new ArgumentOutOfRangeException(alphaName, "alpha must be in (0, 1] or at least 4.");
        if (!(c > 0.0))
            throw new ArgumentOutOfRangeException(cName, "c must be greater than 0.");
    }

    /// <summary>
    /// MIC between every column of <paramref name="x"/> ([n, p]) and <paramref name="y"/> ([n]); returns [p].
    /// </summary>
    public static Tensor<T> Scores<T>(Tensor<T> x, Tensor<T> y, double alpha, double c)
    {
        var engine = AiDotNetEngine.Current;
        int n = x.Shape[0];
        int p = x.Shape[1];
        if (p == 0)
            return new Tensor<T>(new[] { 0 });

        if (engine.GetType() == typeof(CpuEngine)
            && !GraphMode.IsActive
            && GradientTape<T>.Current is null
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            return ScoresCpuFast<T>(x, y, n, p, alpha, c);
        }

        var yColumn = engine.Reshape(y, new[] { n });
        var yOrder = PreprocessingTensorOps.StableOrder(yColumn, descending: false);
        var yGroups = TieGroups(yColumn, yOrder);

        var columns = new Tensor<T>[p];
        for (int j = 0; j < p; j++)
        {
            var xColumn = engine.Reshape(engine.TensorSlice(x, new[] { 0, j }, new[] { n, 1 }), new[] { n });
            var xOrder = PreprocessingTensorOps.StableOrder(xColumn, descending: false);
            columns[j] = Mic<T>(n, xOrder, TieGroups(xColumn, xOrder), yOrder, yGroups, alpha, c);
        }

        return engine.TensorMax(engine.TensorConcatenate(columns, 0), MathHelper.GetNumericOperations<T>().Zero);
    }

    /// <summary>
    /// For the values in ascending order (<paramref name="order"/>), the index of the first sorted value equal to
    /// each one, so tied values share a label.
    /// </summary>
    private static int[] TieGroups<T>(Tensor<T> values, int[] order)
    {
        var engine = AiDotNetEngine.Current;
        if (order.Length == 0)
            return Array.Empty<int>();

        var sorted = engine.TensorIndexSelect(values, new Tensor<int>((int[])order.Clone(), new[] { order.Length }), 0);
        return engine.TensorSearchSorted(sorted, sorted, false).ToArray();
    }

    /// <summary>MIC of one variable pair given the sort orders and tie labels of both axes; returns a [1] tensor.</summary>
    private static Tensor<T> Mic<T>(int n, int[] xOrder, int[] xGroups, int[] yOrder, int[] yGroups, double alpha, double c)
    {
        var engine = AiDotNetEngine.Current;
        double budget = alpha > 0.0 && alpha <= 1.0 ? Math.Max(Math.Pow(n, alpha), 4) : Math.Min(alpha, n);
        int rows = Math.Max((int)Math.Floor(budget / 2.0), 2) - 1;

        // The partition entropies are computed from the counts in double: in Half the sample total and the
        // cumulative counts are +infinity past 65504 and the entropy terms NaN. MIC lies in [0, 1], so only the
        // final score is converted to T.
        var scores = new List<Tensor<double>>();
        var temp = new int[n];
        for (int i = 0; i < rows; i++)
        {
            int columnsMax = (int)Math.Floor(budget / (i + 2)) - 1;
            int clumps = Math.Max((int)(c * (columnsMax + 1)), 1);

            // x vs. y: equipartition y into i + 2 rows, superclumps on x
            var q = EquipartitionYAxis(yGroups, n, i + 2, out int qCount);
            var qByX = new int[n];
            for (int k = 0; k < n; k++)
                temp[yOrder[k]] = q[k];
            for (int k = 0; k < n; k++)
                qByX[k] = temp[xOrder[k]];
            var pMap = GetSuperclumpsPartition(xGroups, n, clumps, qByX, out int pCount);
            scores.Add(OptimizeXAxis<double>(n, qByX, qCount, pMap, pCount, columnsMax + 1));

            // y vs. x: equipartition x into i + 2 rows, superclumps on y
            q = EquipartitionYAxis(xGroups, n, i + 2, out qCount);
            var qByY = new int[n];
            for (int k = 0; k < n; k++)
                temp[xOrder[k]] = q[k];
            for (int k = 0; k < n; k++)
                qByY[k] = temp[yOrder[k]];
            pMap = GetSuperclumpsPartition(yGroups, n, clumps, qByY, out pCount);
            scores.Add(OptimizeXAxis<double>(n, qByY, qCount, pMap, pCount, columnsMax + 1));
        }

        var nonEmpty = scores.Where(s => s.Length > 0).ToArray();
        if (nonEmpty.Length == 0)
            return new Tensor<T>(new[] { 1 });

        return engine.ReduceMax(engine.TensorConcatenate(nonEmpty, 0), new[] { 0 }, true).Cast<T>();
    }

    /// <summary>
    /// SOM Algorithm 3 (libmine <c>EquipartitionYAxis</c>): splits the sorted points into at most
    /// <paramref name="y"/> rows of about equal size without separating tied values. <paramref name="groups"/>
    /// holds equal labels for tied values, in sorted order.
    /// </summary>
    internal static int[] EquipartitionYAxis(int[] groups, int n, int y, out int q)
    {
        var map = new int[n];
        double rowSize = (double)n / y;
        int i = 0;
        int h = 0;
        int current = 0;
        while (i < n)
        {
            int s = 1;
            for (int j = i + 1; j < n && groups[j] == groups[i]; j++)
                s++;

            double withRun = Math.Abs((double)h + s - rowSize);
            double without = Math.Abs((double)h - rowSize);
            if (h != 0 && withRun >= without)
            {
                current++;
                h = 0;
                rowSize = (double)(n - i) / (y - current);
            }

            for (int j = 0; j < s; j++)
                map[i + j] = current;
            i += s;
            h += s;
        }

        q = current + 1;
        return map;
    }

    /// <summary>
    /// libmine <c>GetClumpsPartition</c>: consecutive points (in x order) with the same row form a clump, and a run
    /// of tied x values that spans several rows forms a clump of its own.
    /// </summary>
    private static int[] GetClumpsPartition(int[] xGroups, int n, int[] qMap, out int p)
    {
        var tilde = (int[])qMap.Clone();
        int label = -1;
        int i = 0;
        while (i < n)
        {
            int s = 1;
            bool mixed = false;
            for (int j = i + 1; j < n && xGroups[j] == xGroups[i]; j++)
            {
                if (tilde[i] != tilde[j])
                    mixed = true;
                s++;
            }

            if (s > 1 && mixed)
            {
                for (int j = 0; j < s; j++)
                    tilde[i + j] = label;
                label--;
            }

            i += s;
        }

        var map = new int[n];
        int clump = 0;
        for (int j = 1; j < n; j++)
        {
            if (tilde[j] != tilde[j - 1])
                clump++;
            map[j] = clump;
        }

        p = clump + 1;
        return map;
    }

    /// <summary>
    /// SOM Algorithm 5 (libmine <c>GetSuperclumpsPartition</c>): the clumps, merged into at most
    /// <paramref name="maxClumps"/> superclumps by equipartitioning the clump labels when there are too many.
    /// </summary>
    private static int[] GetSuperclumpsPartition(int[] xGroups, int n, int maxClumps, int[] qMap, out int p)
    {
        var map = GetClumpsPartition(xGroups, n, qMap, out p);
        if (p > maxClumps)
            map = EquipartitionYAxis(map, n, maxClumps, out p);
        return map;
    }

    /// <summary>
    /// SOM Algorithm 2 (libmine <c>OptimizeXAxis</c>): for every x-axis size l = 2 .. <paramref name="maxColumns"/>
    /// the largest mutual information over the x partitions built from the <paramref name="p"/> superclumps, with
    /// the rows fixed to the <paramref name="q"/>-row partition <paramref name="qMap"/>, normalized by
    /// <c>log(min(l, q))</c>. Returns [maxColumns - 1].
    /// </summary>
    private static Tensor<T> OptimizeXAxis<T>(int n, int[] qMap, int q, int[] pMap, int p, int maxColumns)
    {
        var engine = AiDotNetEngine.Current;
        var ops = MathHelper.GetNumericOperations<T>();
        int width = Math.Max(maxColumns - 1, 0);
        if (width == 0 || p == 1 || q == 1)
            return new Tensor<T>(new[] { width }); // libmine scores 0 (or 0/0, which mine_mic ignores)

        T one = ops.One;
        T minusOne = ops.Negate(one);

        // Cumulative histogram along the superclumps: cumhist[r, t] = #{points in row r and clumps 0 .. t}. The counts
        // are summed as integers and converted once: a running sum in T stops growing past 2048 in Half.
        var histogram = new int[q * p];
        for (int k = 0; k < n; k++)
            histogram[qMap[k] * p + pMap[k]]++;
        var cumulativeCounts = new int[p];
        for (int r = 0; r < q; r++)
        {
            int running = 0;
            for (int t = 0; t < p; t++)
            {
                running += histogram[r * p + t];
                histogram[r * p + t] = running;
                cumulativeCounts[t] += running;
            }
        }

        var cumhist = new Tensor<int>(histogram, new[] { q, p }).Cast<T>(); // [q, p]
        var cumulative = new Tensor<int>(cumulativeCounts, new[] { p }).Cast<T>(); // c_1 .. c_p, [p]

        // Pairs (s, t) are indexed [s - 1, t - 1]
        var cS = engine.TensorBroadcastTo(engine.Reshape(cumulative, new[] { p, 1 }), new[] { p, p });
        var cT = engine.TensorBroadcastTo(engine.Reshape(cumulative, new[] { 1, p }), new[] { p, p });
        var cTMinusS = engine.TensorSubtract(cT, cS);

        // H(Q), and the partition entropies of SOM Algorithm 2 (libmine hp3, hp3q and hp2q)
        var rowTotals = engine.TensorSlice(cumhist, new[] { 0, p - 1 }, new[] { q, 1 });
        T hq = engine.TensorSum(EntropyTerms(rowTotals, PreprocessingTensorOps.Filled(new[] { q, 1 }, ops.FromDouble(n))));
        var hp3 = engine.TensorAdd(EntropyTerms(cS, cT), EntropyTerms(cTMinusS, cT));

        // hp3q and hp2q sum over the q rows; like libmine, accumulate one row's [p, p] table at a time instead of
        // materializing [q, p, p] tables (about 112 B^2 elements per feature at the first row partition)
        var hp3q = new Tensor<T>(new[] { p, p });
        var hp2q = new Tensor<T>(new[] { p, p });
        for (int r = 0; r < q; r++)
        {
            var row = engine.TensorSlice(cumhist, new[] { r, 0 }, new[] { 1, p });
            var aS = engine.TensorBroadcastTo(engine.Reshape(row, new[] { p, 1 }), new[] { p, p });
            var aT = engine.TensorBroadcastTo(engine.Reshape(row, new[] { 1, p }), new[] { p, p });
            var between = engine.TensorSubtract(aT, aS);
            hp3q = engine.TensorAdd(hp3q, engine.TensorAdd(EntropyTerms(aS, cT), EntropyTerms(between, cT)));
            hp2q = engine.TensorAdd(hp2q, EntropyTerms(between, cTMinusS));
        }

        // Every partition score lies within [-2 log n, log n]; invalid (s, t) pairs drop below that range
        T exclusion = ops.FromDouble(4 * Math.Log(Math.Max(n, 2)) + 4);
        var ones = PreprocessingTensorOps.Filled(new[] { p, p }, one);

        // Partitions into two columns: I[t][2] = H(Q) + max_{1 <= s <= t} (hp3(s, t) - hp3q(s, t))
        var level = MaskedColumnMax(engine.TensorSubtract(hp3, hp3q), engine.TensorTriu(ones, 0), minusOne, exclusion);
        level = engine.TensorAddScalar(level, hq);
        var atLastClump = new List<Tensor<T>> { engine.TensorSlice(level, new[] { p - 1 }, new[] { 1 }) };

        // I[t][l] = H(Q) + max_{l-1 <= s <= t} (c_s / c_t (I[s][l-1] - H(Q)) - (c_t - c_s) / c_t hp2q(s, t))
        var ratio = engine.TensorDivide(cS, cT);
        var weighted = engine.TensorMultiply(engine.TensorDivide(engine.TensorSubtract(cT, cS), cT), hp2q);
        T minusHq = ops.Negate(hq);
        int lastLevel = Math.Min(maxColumns, p);
        for (int l = 3; l <= lastLevel; l++)
        {
            int first = l - 2; // row of s = l - 1
            int count = p - first;
            var previous = engine.TensorBroadcastTo(
                engine.Reshape(engine.TensorSlice(level, new[] { first }, new[] { count }), new[] { count, 1 }), new[] { count, p });
            var candidates = engine.TensorSubtract(
                engine.TensorMultiply(
                    engine.TensorSlice(ratio, new[] { first, 0 }, new[] { count, p }),
                    engine.TensorAddScalar(previous, minusHq)),
                engine.TensorSlice(weighted, new[] { first, 0 }, new[] { count, p }));
            var valid = engine.TensorTriu(engine.TensorSlice(ones, new[] { first, 0 }, new[] { count, p }), first);
            level = engine.TensorAddScalar(MaskedColumnMax(candidates, valid, minusOne, exclusion), hq);
            atLastClump.Add(engine.TensorSlice(level, new[] { p - 1 }, new[] { 1 }));
        }

        // SOM Algorithm 2, line 19: sizes beyond the number of superclumps keep I[p][p]
        var best = atLastClump[atLastClump.Count - 1];
        while (atLastClump.Count < width)
            atLastClump.Add(best);

        // score[l - 2] = I[p][l] / min(log l, log q)
        var sizes = engine.TensorAddScalar(engine.TensorCumSum(PreprocessingTensorOps.Filled(new[] { width }, one), 0), one);
        var normalizer = engine.TensorMin(engine.TensorLog(sizes), ops.FromDouble(Math.Log(q)));
        return engine.TensorDivide(engine.TensorConcatenate(atLastClump.ToArray(), 0), normalizer);
    }

    /// <summary>
    /// Column-wise maximum of <paramref name="values"/> over the entries where <paramref name="mask"/> is 1 (every
    /// masked entry is pushed <paramref name="exclusion"/> below its value).
    /// </summary>
    private static Tensor<T> MaskedColumnMax<T>(Tensor<T> values, Tensor<T> mask, T minusOne, T exclusion)
    {
        var engine = AiDotNetEngine.Current;
        var penalty = engine.TensorMultiplyScalar(engine.TensorAddScalar(mask, minusOne), exclusion);
        return engine.ReduceMax(engine.TensorAdd(values, penalty), new[] { 0 }, false);
    }

    /// <summary>
    /// The entropy terms <c>-(a / total) log(a / total)</c> of non-negative integer counts, 0 where a is 0 (and
    /// finite, unused values where the inputs are not valid counts).
    /// </summary>
    private static Tensor<T> EntropyTerms<T>(Tensor<T> counts, Tensor<T> total)
    {
        var engine = AiDotNetEngine.Current;
        T one = MathHelper.GetNumericOperations<T>().One;
        var safeTotal = engine.TensorMax(total, one);
        var logRatio = engine.TensorSubtract(engine.TensorLog(engine.TensorMax(counts, one)), engine.TensorLog(safeTotal));
        return engine.TensorNegate(engine.TensorMultiply(engine.TensorDivide(counts, safeTotal), logRatio));
    }

    private static Tensor<T> ScoresCpuFast<T>(Tensor<T> x, Tensor<T> y, int n, int p, double alpha, double c)
    {
        var result = new Tensor<T>(new[] { p });
        if (n == 0)
            return result;

        bool isDouble = typeof(T) == typeof(double);
        double budget = alpha > 0.0 && alpha <= 1.0 ? Math.Max(Math.Pow(n, alpha), 4.0) : Math.Min(alpha, n);
        int rows = Math.Max((int)Math.Floor(budget / 2.0), 2) - 1;

        double[] logTable = ArrayPool<double>.Shared.Rent(n + 1);
        double[] colVals = ArrayPool<double>.Shared.Rent(n);
        int[] yOrder = ArrayPool<int>.Shared.Rent(n);
        int[] yGroups = ArrayPool<int>.Shared.Rent(n);
        int[] xOrder = ArrayPool<int>.Shared.Rent(n);
        int[] xGroups = ArrayPool<int>.Shared.Rent(n);
        int[] temp = ArrayPool<int>.Shared.Rent(n);
        int[] qMap = ArrayPool<int>.Shared.Rent(n);
        int[] qMapped = ArrayPool<int>.Shared.Rent(n);
        int[] tilde = ArrayPool<int>.Shared.Rent(n);
        int[] pMap = ArrayPool<int>.Shared.Rent(n);
        int[] pMap2 = ArrayPool<int>.Shared.Rent(n);
        try
        {
            logTable[0] = 0.0;
            for (int k = 1; k <= n; k++)
                logTable[k] = Math.Log(k);

            if (isDouble)
            {
                ReadOnlySpan<double> ys = Unsafe.As<Tensor<double>>(y).AsSpan();
                for (int i = 0; i < n; i++) { colVals[i] = ys[i]; yOrder[i] = i; }
            }
            else
            {
                ReadOnlySpan<float> ys = Unsafe.As<Tensor<float>>(y).AsSpan();
                for (int i = 0; i < n; i++) { colVals[i] = ys[i]; yOrder[i] = i; }
            }
            SortAndBuildTieGroups(colVals, yOrder, yGroups, n);

            ReadOnlySpan<double> xSpanD = isDouble ? Unsafe.As<Tensor<double>>(x).AsSpan() : default;
            ReadOnlySpan<float> xSpanF = !isDouble ? Unsafe.As<Tensor<float>>(x).AsSpan() : default;
            ref double xRefD = ref (isDouble ? ref MemoryMarshal.GetReference(xSpanD) : ref Unsafe.NullRef<double>());
            ref float xRefF = ref (!isDouble ? ref MemoryMarshal.GetReference(xSpanF) : ref Unsafe.NullRef<float>());

            Span<double> dstD = isDouble ? Unsafe.As<Tensor<double>>(result).AsWritableSpan() : default;
            Span<float> dstF = !isDouble ? Unsafe.As<Tensor<float>>(result).AsWritableSpan() : default;

            for (int j = 0; j < p; j++)
            {
                for (int i = 0; i < n; i++)
                {
                    colVals[i] = isDouble ? Unsafe.Add(ref xRefD, i * p + j) : Unsafe.Add(ref xRefF, i * p + j);
                    xOrder[i] = i;
                }
                SortAndBuildTieGroups(colVals, xOrder, xGroups, n);

                double bestMic = 0.0;
                for (int ri = 0; ri < rows; ri++)
                {
                    int yParts = ri + 2;
                    int columnsMax = (int)Math.Floor(budget / yParts) - 1;
                    if (columnsMax < 1) continue;
                    int clumps = Math.Max((int)(c * (columnsMax + 1)), 1);

                    // x vs y
                    int qCount = EquipartitionYAxisFast(yGroups, n, yParts, qMap);
                    for (int k = 0; k < n; k++) temp[yOrder[k]] = qMap[k];
                    for (int k = 0; k < n; k++) qMapped[k] = temp[xOrder[k]];
                    int pCount = GetSuperclumpsPartitionFast(xGroups, n, clumps, qMapped, tilde, pMap, pMap2, out int[] activePMap);
                    double s1 = OptimizeXAxisMaxFast(n, qMapped, qCount, activePMap, pCount, columnsMax + 1, logTable);
                    if (s1 > bestMic) bestMic = s1;

                    // y vs x
                    qCount = EquipartitionYAxisFast(xGroups, n, yParts, qMap);
                    for (int k = 0; k < n; k++) temp[xOrder[k]] = qMap[k];
                    for (int k = 0; k < n; k++) qMapped[k] = temp[yOrder[k]];
                    pCount = GetSuperclumpsPartitionFast(yGroups, n, clumps, qMapped, tilde, pMap, pMap2, out activePMap);
                    double s2 = OptimizeXAxisMaxFast(n, qMapped, qCount, activePMap, pCount, columnsMax + 1, logTable);
                    if (s2 > bestMic) bestMic = s2;
                }

                if (isDouble) dstD[j] = bestMic;
                else dstF[j] = (float)bestMic;
            }
        }
        finally
        {
            ArrayPool<double>.Shared.Return(logTable);
            ArrayPool<double>.Shared.Return(colVals);
            ArrayPool<int>.Shared.Return(yOrder);
            ArrayPool<int>.Shared.Return(yGroups);
            ArrayPool<int>.Shared.Return(xOrder);
            ArrayPool<int>.Shared.Return(xGroups);
            ArrayPool<int>.Shared.Return(temp);
            ArrayPool<int>.Shared.Return(qMap);
            ArrayPool<int>.Shared.Return(qMapped);
            ArrayPool<int>.Shared.Return(tilde);
            ArrayPool<int>.Shared.Return(pMap);
            ArrayPool<int>.Shared.Return(pMap2);
        }

        return result;
    }

    private static void SortAndBuildTieGroups(double[] vals, int[] order, int[] groups, int n)
    {
        Array.Sort(order, 0, n, Comparer<int>.Create((a, b) =>
        {
            int cmp = vals[a].CompareTo(vals[b]);
            return cmp != 0 ? cmp : a.CompareTo(b);
        }));
        groups[0] = 0;
        double prev = vals[order[0]];
        for (int i = 1; i < n; i++)
        {
            double cur = vals[order[i]];
            groups[i] = cur == prev ? groups[i - 1] : i;
            prev = cur;
        }
    }

    private static int EquipartitionYAxisFast(int[] groups, int n, int y, int[] map)
    {
        double rowSize = (double)n / y;
        int i = 0;
        int h = 0;
        int current = 0;
        while (i < n)
        {
            int s = 1;
            int g0 = groups[i];
            for (int j = i + 1; j < n && groups[j] == g0; j++)
                s++;

            double withRun = Math.Abs((double)h + s - rowSize);
            double without = Math.Abs((double)h - rowSize);
            if (h != 0 && withRun >= without)
            {
                current++;
                h = 0;
                rowSize = (double)(n - i) / (y - current);
            }

            for (int j = 0; j < s; j++)
                map[i + j] = current;
            i += s;
            h += s;
        }

        return current + 1;
    }

    private static int GetSuperclumpsPartitionFast(
        int[] xGroups, int n, int maxClumps, int[] qMap,
        int[] tilde, int[] pMap, int[] pMap2, out int[] activeMap)
    {
        Array.Copy(qMap, 0, tilde, 0, n);
        int label = -1;
        int i = 0;
        while (i < n)
        {
            int s = 1;
            bool mixed = false;
            int gx = xGroups[i];
            int ti = tilde[i];
            for (int j = i + 1; j < n && xGroups[j] == gx; j++)
            {
                if (ti != tilde[j]) mixed = true;
                s++;
            }
            if (s > 1 && mixed)
            {
                for (int j = 0; j < s; j++) tilde[i + j] = label;
                label--;
            }
            i += s;
        }

        int clump = 0;
        pMap[0] = 0;
        for (int j = 1; j < n; j++)
        {
            if (tilde[j] != tilde[j - 1]) clump++;
            pMap[j] = clump;
        }

        int pCount = clump + 1;
        if (pCount > maxClumps)
        {
            pCount = EquipartitionYAxisFast(pMap, n, maxClumps, pMap2);
            activeMap = pMap2;
        }
        else
        {
            activeMap = pMap;
        }
        return pCount;
    }

    private static double OptimizeXAxisMaxFast(
        int n, int[] qMap, int q, int[] pMap, int p, int maxColumns, double[] logTable)
    {
        int width = maxColumns - 1;
        if (width <= 0 || p <= 1 || q <= 1)
            return 0.0;

        int qp = q * p;
        int pp = p * p;
        int[] cumhist = ArrayPool<int>.Shared.Rent(qp);
        int[] cum = ArrayPool<int>.Shared.Rent(p);
        double[] hp2q = ArrayPool<double>.Shared.Rent(pp);
        double[] level = ArrayPool<double>.Shared.Rent(p);
        double[] nextLevel = ArrayPool<double>.Shared.Rent(p);
        try
        {
            Array.Clear(cumhist, 0, qp);
            Array.Clear(cum, 0, p);
            for (int k = 0; k < n; k++)
                cumhist[qMap[k] * p + pMap[k]]++;

            for (int r = 0; r < q; r++)
            {
                int rowOff = r * p;
                int running = 0;
                for (int t = 0; t < p; t++)
                {
                    running += cumhist[rowOff + t];
                    cumhist[rowOff + t] = running;
                    cum[t] += running;
                }
            }

            double logN = logTable[n];
            double invN = 1.0 / n;
            double hq = 0.0;
            for (int r = 0; r < q; r++)
            {
                int rt = cumhist[r * p + (p - 1)];
                if (rt > 0) hq -= (rt * invN) * (logTable[rt] - logN);
            }

            // Compute level 2 and hp2q[s, t] for s <= t in one pass
            for (int t = 0; t < p; t++)
            {
                int cT = cum[t];
                double invCT = cT > 0 ? 1.0 / cT : 1.0;
                double logCT = cT > 0 ? logTable[cT] : 0.0;
                double bestT = double.NegativeInfinity;

                for (int s = 0; s <= t; s++)
                {
                    int cS = cum[s];
                    int cDiff = cT - cS;
                    double hp3 = 0.0;
                    if (cS > 0) hp3 -= (cS * invCT) * (logTable[cS] - logCT);
                    if (cDiff > 0) hp3 -= (cDiff * invCT) * (logTable[cDiff] - logCT);

                    double invCDiff = cDiff > 0 ? 1.0 / cDiff : 1.0;
                    double logCDiff = cDiff > 0 ? logTable[cDiff] : 0.0;

                    double hp3qVal = 0.0;
                    double hp2qVal = 0.0;
                    for (int r = 0; r < q; r++)
                    {
                        int rowOff = r * p;
                        int aS = cumhist[rowOff + s];
                        int aT = cumhist[rowOff + t];
                        int diff = aT - aS;
                        if (aS > 0) hp3qVal -= (aS * invCT) * (logTable[aS] - logCT);
                        if (diff > 0)
                        {
                            double logDiff = logTable[diff];
                            hp3qVal -= (diff * invCT) * (logDiff - logCT);
                            hp2qVal -= (diff * invCDiff) * (logDiff - logCDiff);
                        }
                    }

                    hp2q[s * p + t] = hp2qVal;
                    double val = hp3 - hp3qVal;
                    if (val > bestT) bestT = val;
                }

                level[t] = hq + bestT;
            }

            double logQ = logTable[q];
            double bestNorm = level[p - 1] / (logTable[2] < logQ ? logTable[2] : logQ);
            double lastVal = level[p - 1];

            int lastLevel = Math.Min(maxColumns, p);
            for (int l = 3; l <= lastLevel; l++)
            {
                int first = l - 2;
                for (int t = first; t < p; t++)
                {
                    int cT = cum[t];
                    double invCT = 1.0 / cT;
                    double bestT = double.NegativeInfinity;
                    for (int s = first; s <= t; s++)
                    {
                        int cS = cum[s];
                        double cand = (cS * invCT) * (level[s] - hq) - ((cT - cS) * invCT) * hp2q[s * p + t];
                        if (cand > bestT) bestT = cand;
                    }
                    nextLevel[t] = hq + bestT;
                }

                for (int t = first; t < p; t++) level[t] = nextLevel[t];
                lastVal = level[p - 1];
                double normDen = logTable[l] < logQ ? logTable[l] : logQ;
                double sc = lastVal / normDen;
                if (sc > bestNorm) bestNorm = sc;
            }

            for (int l = lastLevel + 1; l <= maxColumns; l++)
            {
                double normDen = logTable[l] < logQ ? logTable[l] : logQ;
                double sc = lastVal / normDen;
                if (sc > bestNorm) bestNorm = sc;
            }

            return bestNorm;
        }
        finally
        {
            ArrayPool<int>.Shared.Return(cumhist);
            ArrayPool<int>.Shared.Return(cum);
            ArrayPool<double>.Shared.Return(hp2q);
            ArrayPool<double>.Shared.Return(level);
            ArrayPool<double>.Shared.Return(nextLevel);
        }
    }
}
