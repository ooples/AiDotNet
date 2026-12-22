using System.Buffers;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using AiDotNet.Helpers;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Enums;
using AiDotNet.Attributes;
using AiDotNet.Preprocessing.FeatureSelection.Helpers;

namespace AiDotNet.Preprocessing.FeatureSelection.MultiObjective;

/// <summary>
/// SPEA-II Multi-objective Feature Selection.
/// </summary>
/// <remarks>
/// <para>
/// Uses the Strength Pareto Evolutionary Algorithm II (SPEA-II) which maintains
/// an archive of non-dominated solutions and uses fine-grained fitness assignment.
/// </para>
/// <para><b>For Beginners:</b> SPEA-II keeps track of the best solutions found
/// so far in an "archive." It measures how good a solution is by counting how
/// many other solutions it dominates (is better than in all objectives).
/// </para>
/// </remarks>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class SPEAIISelector<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, ISupervisedFeatureSelector<T>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;
    private readonly int _populationSize;
    private readonly int _archiveSize;
    private readonly int _nGenerations;

    private Vector<T>? _featureImportances;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    /// <inheritdoc />
    public int NFeaturesToSelect => _nFeaturesToSelect;
    public Vector<T>? FeatureImportances => _featureImportances;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public SPEAIISelector(
        int nFeaturesToSelect = 10,
        int populationSize = 50,
        int archiveSize = 25,
        int nGenerations = 100,
        int[]? columnIndices = null)
        : base(columnIndices)
    {
        if (nFeaturesToSelect < 1)
            throw new ArgumentException("Number of features must be at least 1.", nameof(nFeaturesToSelect));

        _nFeaturesToSelect = nFeaturesToSelect;
        _populationSize = populationSize;
        _archiveSize = archiveSize;
        _nGenerations = nGenerations;
    }

    /// <inheritdoc />
    protected override void FitCore(Matrix<T> data)
    {
        throw new InvalidOperationException(
            "SPEAIISelector requires target values. Use Fit(Matrix<T> data, Vector<T> target) instead.");
    }

    /// <inheritdoc />
    public void Fit(Matrix<T> data, Vector<T> target)
    {
        if (data.Rows != target.Length)
            throw new ArgumentException("Target length must match rows in data.");

        _nInputFeatures = data.Columns;
        int p = data.Columns;

        if (data.Rows > 0 && p > 0
            && Engine.GetType() == typeof(CpuEngine)
            && !GraphMode.IsActive
            && GradientTape<T>.Current is null
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            FitCpuFast(data, target, p);
            return;
        }

        var engine = Engine;

        var rand = RandomHelper.CreateSecureRandom();
        var scores = PopulationSearchOps.AbsTargetCorrelations(data, target, NumOps.Zero);

        // Initialize population; the archive starts empty
        var population = ParetoOps.RandomSubsets<T>(rand, _populationSize, p, _nFeaturesToSelect);
        Tensor<T>? archive = null;

        // SPEA2 main loop (Zitzler, Laumanns and Thiele 2001)
        for (int gen = 0; gen < _nGenerations; gen++)
        {
            var combined = archive is null ? population : engine.TensorConcatenate(new[] { population, archive }, 0);
            var (accuracy, featureCount) = EvaluateObjectives(combined, scores);

            // Fitness assignment and environmental selection into the next archive
            var fitness = ComputeFitness(accuracy, featureCount, out var distances);
            var members = EnvironmentalSelection(fitness, distances, _archiveSize);
            var memberIndex = new Tensor<int>(members, new[] { members.Length });
            archive = engine.TensorIndexSelect(combined, memberIndex, 0);
            var archiveFitness = engine.TensorIndexSelect(fitness, memberIndex, 0);

            // Mating selection on the new archive (binary tournament on its fitness) and variation
            var children = new Tensor<T>[_populationSize];
            for (int c = 0; c < _populationSize; c++)
            {
                int p1 = TournamentSelect(archiveFitness, rand);
                int p2 = TournamentSelect(archiveFitness, rand);
                var child = ParetoOps.EnsureNonEmpty(
                    ParetoOps.UniformCrossover(
                        PopulationSearchOps.Row(archive, p1), PopulationSearchOps.Row(archive, p2),
                        PopulationSearchOps.Uniform<T>(rand, p)),
                    rand);
                child = ParetoOps.EnsureNonEmpty(ParetoOps.BitFlip(child, PopulationSearchOps.Uniform<T>(rand, p), 0.05), rand);
                children[c] = engine.Reshape(child, new[] { 1, p });
            }

            population = engine.TensorConcatenate(children, 0);
        }

        if (archive is null)
            archive = population;

        // Track feature importance from archive
        var (archiveAccuracy, archiveCount) = EvaluateObjectives(archive, scores);
        var importances = engine.Reshape(
            engine.TensorMatMul(
                engine.TensorTranspose(archive), engine.Reshape(archiveAccuracy, new[] { archive.Shape[0], 1 })),
            new[] { p });
        _featureImportances = importances.ToVector();

        // Select best solution from archive: accuracy - 0.1 * features / p
        var tradeOff = engine.TensorSubtract(archiveAccuracy, engine.TensorMultiplyScalar(archiveCount, NumOps.FromDouble(0.1 / p)));
        var best = PopulationSearchOps.Row(archive, PopulationSearchOps.ArgMax(tradeOff));

        _selectedIndices = PreprocessingTensorOps.MaskPositions(best)
            .Take(_nFeaturesToSelect)
            .ToArray();

        IsFitted = true;
    }

    /// <summary>
    /// The two objectives of every row of a 0/1 mask [m, p]: the mean absolute target correlation of the selected
    /// features (to maximize) and the number of selected features (to minimize); an empty row scores (0, p).
    /// </summary>
    internal static (Tensor<T> Accuracy, Tensor<T> FeatureCount) EvaluateObjectives(Tensor<T> masks, Tensor<T> scores)
    {
        var engine = AiDotNetEngine.Current;
        var ops = MathHelper.GetNumericOperations<T>();
        int m = masks.Shape[0];
        // counted in int: a 0/1 sum in T stops counting at 2048 for Half
        var count = engine.ReduceSum(masks.Cast<int>(), new[] { 1 }, false).Cast<T>();
        var emptyCount = PreprocessingTensorOps.Filled(new[] { m }, ops.FromDouble(masks.Shape[1]));
        return (PopulationSearchOps.SubsetFitness(masks, scores, 0, ops.Zero, ops.Zero),
                engine.TensorWhere(engine.TensorGreaterThan(count, ops.Zero), count, emptyCount));
    }

    /// <summary>
    /// SPEA2 fitness F(i) = R(i) + D(i): the strength S(j) is the number of solutions j dominates, the raw
    /// fitness R(i) sums S(j) over the solutions j that dominate i, and the density D(i) = 1 / (sigma_i^k + 2)
    /// with sigma_i^k the objective-space distance to the k-th nearest neighbour, k = floor(sqrt(m)).
    /// <paramref name="distances"/> is the pairwise distance matrix [m, m] of the objective vectors.
    /// </summary>
    internal static Tensor<T> ComputeFitness(Tensor<T> accuracy, Tensor<T> featureCount, out Tensor<T> distances)
    {
        var engine = AiDotNetEngine.Current;
        var ops = MathHelper.GetNumericOperations<T>();
        int m = accuracy.Length;

        var dominance = ParetoOps.Dominance(accuracy, featureCount);
        var strength = engine.ReduceSum(dominance, new[] { 1 }, true); // [m, 1]
        var raw = engine.Reshape(engine.TensorMatMul(engine.TensorTranspose(dominance), strength), new[] { m });

        var objectives = engine.TensorConcatenate(
            new[] { engine.Reshape(accuracy, new[] { m, 1 }), engine.Reshape(featureCount, new[] { m, 1 }) }, 1);
        // measured on the objectives divided by the largest feature count (at least 1) and scaled back: the
        // distance expansion squares the counts, which passes 65504 in Half once a count passes 256
        var scale = engine.TensorMax(ParetoOps.Max(featureCount), ops.One);
        distances = engine.TensorMultiply(
            FeatureSelectionTensorOps.PairwiseDistances(
                engine.TensorDivide(objectives, engine.TensorBroadcastTo(scale, new[] { m, 2 }))),
            engine.TensorBroadcastTo(scale, new[] { m, m }));

        // Row-sorted distances start with the zero distance to the solution itself, so column k is the k-th nearest
        int k = Math.Min((int)Math.Sqrt(m), m - 1);
        var sorted = engine.TensorSort(distances, 1, false).Item1;
        var kth = engine.Reshape(engine.TensorSlice(sorted, new[] { 0, k }, new[] { m, 1 }), new[] { m });
        var density = engine.TensorDivide(
            PreprocessingTensorOps.Filled(new[] { m }, ops.One), engine.TensorAddScalar(kth, ops.FromDouble(2)));
        return engine.TensorAdd(raw, density);
    }

    /// <summary>
    /// SPEA2 environmental selection: every nondominated solution (F &lt; 1) enters the archive. When they are
    /// fewer than <paramref name="archiveSize"/>, the best dominated ones by fitness fill it; when they are more,
    /// the archive truncation operator removes, one at a time, the solution whose sorted distances to the other
    /// remaining ones are lexicographically smallest.
    /// </summary>
    internal static int[] EnvironmentalSelection(Tensor<T> fitness, Tensor<T> distances, int archiveSize)
    {
        var engine = AiDotNetEngine.Current;
        var ops = MathHelper.GetNumericOperations<T>();
        var nondominated = PreprocessingTensorOps.MaskPositions(engine.TensorLessThan(fitness, ops.One));
        if (nondominated.Length <= archiveSize)
        {
            // Nondominated solutions have F < 1 <= F of every dominated one, so they lead the fitness order
            return PreprocessingTensorOps.StableOrder(fitness, descending: false)
                .Take(Math.Min(archiveSize, fitness.Length))
                .ToArray();
        }

        var members = new List<int>(nondominated);
        while (members.Count > archiveSize)
        {
            var index = new Tensor<int>(members.ToArray(), new[] { members.Count });
            var among = engine.TensorIndexSelect(engine.TensorIndexSelect(distances, index, 0), index, 1);
            members.RemoveAt(LexicographicMinimumRow(engine.TensorSort(among, 1, false).Item1));
        }

        return members.ToArray();
    }

    /// <summary>The first row of a row-sorted distance matrix [L, L] that is lexicographically smallest.</summary>
    private static int LexicographicMinimumRow(Tensor<T> sortedRows)
    {
        var engine = AiDotNetEngine.Current;
        var ops = MathHelper.GetNumericOperations<T>();
        int count = sortedRows.Shape[0];
        var candidates = PreprocessingTensorOps.Filled(new[] { count }, ops.One);
        var excluded = PreprocessingTensorOps.Filled(new[] { count }, ops.MaxValue);
        for (int c = 1; c < count && PreprocessingTensorOps.CountNonZero(candidates) > 1; c++)
        {
            var column = engine.Reshape(engine.TensorSlice(sortedRows, new[] { 0, c }, new[] { count, 1 }), new[] { count });
            var masked = engine.TensorWhere(engine.TensorGreaterThan(candidates, ops.Zero), column, excluded);
            var smallest = engine.TensorBroadcastTo(ParetoOps.Min(masked), new[] { count });
            candidates = engine.TensorMultiply(candidates, engine.TensorEquals(masked, smallest));
        }

        return PreprocessingTensorOps.MaskPositions(candidates)[0];
    }

    /// <summary>Binary tournament with replacement: the solution with the smaller fitness wins (the second on ties).</summary>
    private static int TournamentSelect(Tensor<T> fitness, Random rand)
    {
        int a = rand.Next(fitness.Length);
        int b = rand.Next(fitness.Length);
        return PopulationSearchOps.Greater(PopulationSearchOps.At(fitness, b), PopulationSearchOps.At(fitness, a)) ? a : b;
    }

    /// <inheritdoc />
    public Matrix<T> FitTransform(Matrix<T> data, Vector<T> target)
    {
        Fit(data, target);
        return Transform(data);
    }

    /// <inheritdoc />
    protected override Matrix<T> TransformCore(Matrix<T> data)
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("SPEAIISelector has not been fitted.");

        if (Engine.GetType() == typeof(CpuEngine)
            && !GraphMode.IsActive
            && GradientTape<T>.Current is null
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            return SelectColumnsCpuFast(data, _selectedIndices);
        }

        return PreprocessingTensorOps.SelectColumns(data, _selectedIndices);
    }

    private void FitCpuFast(Matrix<T> data, Vector<T> target, int p)
    {
        int n = data.Rows;
        int pop = _populationSize;
        int archCap = _archiveSize;
        int maxComb = pop + archCap;
        var rand = RandomHelper.CreateSecureRandom();

        double[] scores = ArrayPool<double>.Shared.Rent(p);
        byte[] population = ArrayPool<byte>.Shared.Rent(pop * p);
        byte[] archive = ArrayPool<byte>.Shared.Rent(Math.Max(archCap, pop) * p);
        byte[] combined = ArrayPool<byte>.Shared.Rent(maxComb * p);
        double[] acc = ArrayPool<double>.Shared.Rent(maxComb);
        double[] featCnt = ArrayPool<double>.Shared.Rent(maxComb);
        int[] strength = ArrayPool<int>.Shared.Rent(maxComb);
        double[] fitness = ArrayPool<double>.Shared.Rent(maxComb);
        double[] archiveFitness = ArrayPool<double>.Shared.Rent(Math.Max(archCap, pop));
        double[] distMat = ArrayPool<double>.Shared.Rent(maxComb * maxComb);
        double[] rowSortBuf = ArrayPool<double>.Shared.Rent(maxComb);
        int[] orderBuf = ArrayPool<int>.Shared.Rent(maxComb);
        int[] membersBuf = ArrayPool<int>.Shared.Rent(maxComb);
        double[] subSorted = ArrayPool<double>.Shared.Rent(maxComb * maxComb);
        bool[] candMask = ArrayPool<bool>.Shared.Rent(maxComb);
        double[] importances = ArrayPool<double>.Shared.Rent(p);
        try
        {
            ComputeAbsTargetCorrelationsCpuFast(data, target, n, p, scores);

            Array.Clear(population, 0, pop * p);
            int maxK = Math.Min(_nFeaturesToSelect, p);
            for (int i = 0; i < pop; i++)
            {
                int k = rand.Next(1, maxK + 1);
                int rowOff = i * p;
                int chosen = 0;
                while (chosen < k)
                {
                    int idx = rand.Next(p);
                    if (population[rowOff + idx] == 0)
                    {
                        population[rowOff + idx] = 1;
                        chosen++;
                    }
                }
            }

            int archLen = 0;
            for (int gen = 0; gen < _nGenerations; gen++)
            {
                int combLen = pop + archLen;
                Buffer.BlockCopy(population, 0, combined, 0, pop * p);
                if (archLen > 0)
                    Buffer.BlockCopy(archive, 0, combined, pop * p, archLen * p);

                EvaluateObjectivesCpuFast(combined, combLen, p, scores, acc, featCnt);
                ComputeFitnessCpuFast(acc, featCnt, combLen, strength, fitness, distMat, rowSortBuf);

                int nextArchLen = EnvironmentalSelectionCpuFast(
                    fitness, distMat, combLen, archCap, orderBuf, membersBuf, subSorted, candMask);
                for (int i = 0; i < nextArchLen; i++)
                {
                    int srcIdx = membersBuf[i];
                    Buffer.BlockCopy(combined, srcIdx * p, archive, i * p, p);
                    archiveFitness[i] = fitness[srcIdx];
                }
                archLen = nextArchLen;

                for (int c = 0; c < pop; c++)
                {
                    int p1 = TournamentSelectCpuFast(archiveFitness, archLen, rand);
                    int p2 = TournamentSelectCpuFast(archiveFitness, archLen, rand);
                    int cOff = c * p;
                    int p1Off = p1 * p;
                    int p2Off = p2 * p;

                    int ones = 0;
                    for (int j = 0; j < p; j++)
                    {
                        byte v = rand.NextDouble() < 0.5 ? archive[p1Off + j] : archive[p2Off + j];
                        population[cOff + j] = v;
                        ones += v;
                    }
                    if (ones == 0)
                        population[cOff + rand.Next(p)] = 1;

                    ones = 0;
                    for (int j = 0; j < p; j++)
                    {
                        if (rand.NextDouble() < 0.05)
                            population[cOff + j] = (byte)(1 - population[cOff + j]);
                        ones += population[cOff + j];
                    }
                    if (ones == 0)
                        population[cOff + rand.Next(p)] = 1;
                }
            }

            if (archLen == 0)
            {
                Buffer.BlockCopy(population, 0, archive, 0, pop * p);
                archLen = pop;
            }

            EvaluateObjectivesCpuFast(archive, archLen, p, scores, acc, featCnt);

            Array.Clear(importances, 0, p);
            for (int i = 0; i < archLen; i++)
            {
                double ai = acc[i];
                int rowOff = i * p;
                for (int j = 0; j < p; j++)
                    if (archive[rowOff + j] != 0) importances[j] += ai;
            }

            var impVec = new Vector<T>(p);
            var impSpan = impVec.AsWritableSpan();
            if (typeof(T) == typeof(double))
            {
                ref double iRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(impSpan));
                for (int j = 0; j < p; j++)
                    Unsafe.Add(ref iRef, j) = importances[j];
            }
            else
            {
                ref float iRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(impSpan));
                for (int j = 0; j < p; j++)
                    Unsafe.Add(ref iRef, j) = (float)importances[j];
            }
            _featureImportances = impVec;

            double penaltyScale = 0.1 / p;
            int bestIdx = 0;
            double bestTrade = acc[0] - featCnt[0] * penaltyScale;
            for (int i = 1; i < archLen; i++)
            {
                double tr = acc[i] - featCnt[i] * penaltyScale;
                if (tr > bestTrade)
                {
                    bestTrade = tr;
                    bestIdx = i;
                }
            }

            int bestOff = bestIdx * p;
            int selCount = 0;
            for (int j = 0; j < p && selCount < _nFeaturesToSelect; j++)
                if (archive[bestOff + j] != 0) selCount++;

            var selected = new int[selCount];
            int pos = 0;
            for (int j = 0; j < p && pos < selCount; j++)
                if (archive[bestOff + j] != 0) selected[pos++] = j;
            _selectedIndices = selected;
            IsFitted = true;
        }
        finally
        {
            ArrayPool<double>.Shared.Return(scores);
            ArrayPool<byte>.Shared.Return(population);
            ArrayPool<byte>.Shared.Return(archive);
            ArrayPool<byte>.Shared.Return(combined);
            ArrayPool<double>.Shared.Return(acc);
            ArrayPool<double>.Shared.Return(featCnt);
            ArrayPool<int>.Shared.Return(strength);
            ArrayPool<double>.Shared.Return(fitness);
            ArrayPool<double>.Shared.Return(archiveFitness);
            ArrayPool<double>.Shared.Return(distMat);
            ArrayPool<double>.Shared.Return(rowSortBuf);
            ArrayPool<int>.Shared.Return(orderBuf);
            ArrayPool<int>.Shared.Return(membersBuf);
            ArrayPool<double>.Shared.Return(subSorted);
            ArrayPool<bool>.Shared.Return(candMask);
            ArrayPool<double>.Shared.Return(importances);
        }
    }

    private static void EvaluateObjectivesCpuFast(
        byte[] masks, int m, int p, double[] scores, double[] acc, double[] featCnt)
    {
        for (int i = 0; i < m; i++)
        {
            int rowOff = i * p;
            int cnt = 0;
            double sum = 0.0;
            for (int j = 0; j < p; j++)
            {
                if (masks[rowOff + j] != 0)
                {
                    cnt++;
                    sum += scores[j];
                }
            }
            acc[i] = cnt > 0 ? sum / cnt : 0.0;
            featCnt[i] = cnt > 0 ? cnt : p;
        }
    }

    private static void ComputeFitnessCpuFast(
        double[] acc, double[] featCnt, int m, int[] strength, double[] fitness, double[] distMat, double[] rowSortBuf)
    {
        Array.Clear(strength, 0, m);
        for (int i = 0; i < m; i++)
        {
            double ai = acc[i];
            double fi = featCnt[i];
            int s = 0;
            for (int j = 0; j < m; j++)
            {
                if (i != j && ai >= acc[j] && fi <= featCnt[j] && (ai > acc[j] || fi < featCnt[j]))
                    s++;
            }
            strength[i] = s;
        }

        for (int i = 0; i < m; i++)
        {
            double ai = acc[i];
            double fi = featCnt[i];
            double raw = 0.0;
            for (int j = 0; j < m; j++)
            {
                if (i != j && acc[j] >= ai && featCnt[j] <= fi && (acc[j] > ai || featCnt[j] < fi))
                    raw += strength[j];
            }
            fitness[i] = raw;
        }

        for (int i = 0; i < m; i++)
        {
            distMat[i * m + i] = 0.0;
            double ai = acc[i];
            double fi = featCnt[i];
            for (int j = i + 1; j < m; j++)
            {
                double da = ai - acc[j];
                double df = fi - featCnt[j];
                double d = Math.Sqrt(da * da + df * df);
                distMat[i * m + j] = d;
                distMat[j * m + i] = d;
            }
        }

        int k = Math.Min((int)Math.Sqrt(m), m - 1);
        for (int i = 0; i < m; i++)
        {
            Array.Copy(distMat, i * m, rowSortBuf, 0, m);
            Array.Sort(rowSortBuf, 0, m);
            fitness[i] += 1.0 / (rowSortBuf[k] + 2.0);
        }
    }

    private static int EnvironmentalSelectionCpuFast(
        double[] fitness, double[] distMat, int m, int archiveSize,
        int[] orderBuf, int[] membersBuf, double[] subSorted, bool[] candMask)
    {
        int ndCount = 0;
        for (int i = 0; i < m; i++)
            if (fitness[i] < 1.0) membersBuf[ndCount++] = i;

        if (ndCount <= archiveSize)
        {
            for (int i = 0; i < m; i++) orderBuf[i] = i;
            Array.Sort(orderBuf, 0, m, Comparer<int>.Create((a, b) =>
            {
                int cmp = fitness[a].CompareTo(fitness[b]);
                return cmp != 0 ? cmp : a.CompareTo(b);
            }));
            int take = Math.Min(archiveSize, m);
            Array.Copy(orderBuf, 0, membersBuf, 0, take);
            return take;
        }

        int curCount = ndCount;
        while (curCount > archiveSize)
        {
            for (int r = 0; r < curCount; r++)
            {
                int srcR = membersBuf[r];
                int dstOff = r * curCount;
                for (int c = 0; c < curCount; c++)
                    subSorted[dstOff + c] = distMat[srcR * m + membersBuf[c]];
                Array.Sort(subSorted, dstOff, curCount);
                candMask[r] = true;
            }

            int remaining = curCount;
            for (int c = 1; c < curCount && remaining > 1; c++)
            {
                double minVal = double.PositiveInfinity;
                for (int r = 0; r < curCount; r++)
                {
                    if (candMask[r])
                    {
                        double v = subSorted[r * curCount + c];
                        if (v < minVal) minVal = v;
                    }
                }
                remaining = 0;
                for (int r = 0; r < curCount; r++)
                {
                    if (candMask[r])
                    {
                        if (subSorted[r * curCount + c] == minVal) remaining++;
                        else candMask[r] = false;
                    }
                }
            }

            int removeAt = 0;
            for (int r = 0; r < curCount; r++)
            {
                if (candMask[r]) { removeAt = r; break; }
            }

            for (int r = removeAt + 1; r < curCount; r++)
                membersBuf[r - 1] = membersBuf[r];
            curCount--;
        }

        return curCount;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static int TournamentSelectCpuFast(double[] fitness, int len, Random rand)
    {
        int a = rand.Next(len);
        int b = rand.Next(len);
        return fitness[b] > fitness[a] ? a : b;
    }

    private static void ComputeAbsTargetCorrelationsCpuFast(
        Matrix<T> data, Vector<T> target, int n, int p, double[] scores)
    {
        var dataSpan = data.AsSpan();
        var targetSpan = target.AsSpan();

        if (typeof(T) == typeof(double))
        {
            ref double dRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dataSpan));
            ref double tRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(targetSpan));
            double yMean = 0.0;
            for (int r = 0; r < n; r++)
                yMean += Unsafe.Add(ref tRef, r);
            yMean /= n;
            double yVar = 0.0, yMaxAbs = 0.0;
            for (int r = 0; r < n; r++)
            {
                double dy = Unsafe.Add(ref tRef, r) - yMean;
                yVar += dy * dy;
                double ady = Math.Abs(dy);
                if (ady > yMaxAbs) yMaxAbs = ady;
            }

            if (!(yVar > 1e-10) || !(yMaxAbs > 0.0))
            {
                Array.Clear(scores, 0, p);
                return;
            }

            double syyScaled = 0.0;
            for (int r = 0; r < n; r++)
            {
                double ys = (Unsafe.Add(ref tRef, r) - yMean) / yMaxAbs;
                syyScaled += ys * ys;
            }
            double yNorm = Math.Sqrt(syyScaled);
            if (!(yNorm > 0.0))
            {
                Array.Clear(scores, 0, p);
                return;
            }

            for (int j = 0; j < p; j++)
            {
                double xMean = 0.0;
                for (int r = 0; r < n; r++)
                    xMean += Unsafe.Add(ref dRef, r * p + j);
                xMean /= n;

                double xVar = 0.0, xMaxAbs = 0.0;
                for (int r = 0; r < n; r++)
                {
                    double dx = Unsafe.Add(ref dRef, r * p + j) - xMean;
                    xVar += dx * dx;
                    double adx = Math.Abs(dx);
                    if (adx > xMaxAbs) xMaxAbs = adx;
                }

                if (!(xVar > 1e-10) || !(xMaxAbs > 0.0))
                {
                    scores[j] = 0.0;
                    continue;
                }

                double sxxScaled = 0.0, sxyScaled = 0.0;
                for (int r = 0; r < n; r++)
                {
                    double xs = (Unsafe.Add(ref dRef, r * p + j) - xMean) / xMaxAbs;
                    double ys = (Unsafe.Add(ref tRef, r) - yMean) / yMaxAbs;
                    sxxScaled += xs * xs;
                    sxyScaled += xs * ys;
                }

                double denom = Math.Sqrt(sxxScaled) * yNorm;
                scores[j] = denom > 0.0 ? Math.Abs(sxyScaled / denom) : 0.0;
            }
        }
        else
        {
            ref float dRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dataSpan));
            ref float tRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(targetSpan));
            double yMean = 0.0;
            for (int r = 0; r < n; r++)
                yMean += Unsafe.Add(ref tRef, r);
            yMean /= n;
            double yVar = 0.0, yMaxAbs = 0.0;
            for (int r = 0; r < n; r++)
            {
                double dy = Unsafe.Add(ref tRef, r) - yMean;
                yVar += dy * dy;
                double ady = Math.Abs(dy);
                if (ady > yMaxAbs) yMaxAbs = ady;
            }

            if (!(yVar > 1e-10) || !(yMaxAbs > 0.0))
            {
                Array.Clear(scores, 0, p);
                return;
            }

            double syyScaled = 0.0;
            for (int r = 0; r < n; r++)
            {
                double ys = (Unsafe.Add(ref tRef, r) - yMean) / yMaxAbs;
                syyScaled += ys * ys;
            }
            double yNorm = Math.Sqrt(syyScaled);
            if (!(yNorm > 0.0))
            {
                Array.Clear(scores, 0, p);
                return;
            }

            for (int j = 0; j < p; j++)
            {
                double xMean = 0.0;
                for (int r = 0; r < n; r++)
                    xMean += Unsafe.Add(ref dRef, r * p + j);
                xMean /= n;

                double xVar = 0.0, xMaxAbs = 0.0;
                for (int r = 0; r < n; r++)
                {
                    double dx = Unsafe.Add(ref dRef, r * p + j) - xMean;
                    xVar += dx * dx;
                    double adx = Math.Abs(dx);
                    if (adx > xMaxAbs) xMaxAbs = adx;
                }

                if (!(xVar > 1e-10) || !(xMaxAbs > 0.0))
                {
                    scores[j] = 0.0;
                    continue;
                }

                double sxxScaled = 0.0, sxyScaled = 0.0;
                for (int r = 0; r < n; r++)
                {
                    double xs = (Unsafe.Add(ref dRef, r * p + j) - xMean) / xMaxAbs;
                    double ys = (Unsafe.Add(ref tRef, r) - yMean) / yMaxAbs;
                    sxxScaled += xs * xs;
                    sxyScaled += xs * ys;
                }

                double denom = Math.Sqrt(sxxScaled) * yNorm;
                scores[j] = denom > 0.0 ? Math.Abs(sxyScaled / denom) : 0.0;
            }
        }
    }

    private static Matrix<T> SelectColumnsCpuFast(Matrix<T> data, int[] selectedIndices)
    {
        int n = data.Rows;
        int p = data.Columns;
        int k = selectedIndices.Length;
        var result = new Matrix<T>(n, k);
        if (k == 0)
            return result;

        int[] indices = ArrayPool<int>.Shared.Rent(k);
        try
        {
            for (int c = 0; c < k; c++)
            {
                int column = selectedIndices[c];
                if ((uint)column >= (uint)p)
                    throw new ArgumentOutOfRangeException(nameof(selectedIndices));
                indices[c] = column;
            }

            if (n == 0)
                return result;

            var srcSpan = data.AsSpan();
            var dstSpan = result.AsWritableSpan();
            ref T srcRef = ref MemoryMarshal.GetReference(srcSpan);
            ref T dstRef = ref MemoryMarshal.GetReference(dstSpan);

            for (int r = 0; r < n; r++)
            {
                int srcRow = r * p;
                int dstRow = r * k;
                for (int c = 0; c < k; c++)
                    Unsafe.Add(ref dstRef, dstRow + c) = Unsafe.Add(ref srcRef, srcRow + indices[c]);
            }

            return result;
        }
        finally
        {
            ArrayPool<int>.Shared.Return(indices);
        }
    }

    /// <inheritdoc />
    protected override Matrix<T> InverseTransformCore(Matrix<T> data)
    {
        throw new NotSupportedException("SPEAIISelector does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("SPEAIISelector has not been fitted.");

        var mask = new bool[_nInputFeatures];
        foreach (int idx in _selectedIndices)
            mask[idx] = true;

        return mask;
    }

    /// <inheritdoc />
    public override string[] GetFeatureNamesOut(string[]? inputFeatureNames = null)
    {
        if (_selectedIndices is null) return [];

        if (inputFeatureNames is null)
            return _selectedIndices.Select(i => $"Feature{i}").ToArray();

        return _selectedIndices
            .Where(i => i < inputFeatureNames.Length)
            .Select(i => inputFeatureNames[i])
            .ToArray();
    }
}
