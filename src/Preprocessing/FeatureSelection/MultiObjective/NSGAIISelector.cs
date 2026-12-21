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
/// NSGA-II Multi-objective Feature Selection.
/// </summary>
/// <remarks>
/// <para>
/// Uses the Non-dominated Sorting Genetic Algorithm II (NSGA-II) to optimize
/// multiple objectives simultaneously: maximizing prediction accuracy while
/// minimizing the number of selected features.
/// </para>
/// <para><b>For Beginners:</b> Sometimes we want both good accuracy AND few
/// features. NSGA-II finds multiple solutions that trade off between these goals.
/// Some solutions have high accuracy but many features; others have fewer
/// features but slightly lower accuracy. You can then choose the best trade-off.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type for calculations.</typeparam>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class NSGAIISelector<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, ISupervisedFeatureSelector<T>
{
    private readonly int _maxFeatures;
    private readonly int _populationSize;
    private readonly int _nGenerations;
    private readonly double _crossoverRate;
    private readonly double _mutationRate;

    private Vector<T>? _featureImportances;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    public int MaxFeatures => _maxFeatures;
    public int PopulationSize => _populationSize;
    public Vector<T>? FeatureImportances => _featureImportances;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public NSGAIISelector(
        int maxFeatures = 20,
        int populationSize = 50,
        int nGenerations = 100,
        double crossoverRate = 0.9,
        double mutationRate = 0.1,
        int[]? columnIndices = null)
        : base(columnIndices)
    {
        if (maxFeatures < 1)
            throw new ArgumentException("Max features must be at least 1.", nameof(maxFeatures));

        _maxFeatures = maxFeatures;
        _populationSize = populationSize;
        _nGenerations = nGenerations;
        _crossoverRate = crossoverRate;
        _mutationRate = mutationRate;
    }

    /// <inheritdoc />
    protected override void FitCore(Matrix<T> data)
    {
        throw new InvalidOperationException(
            "NSGAIISelector requires target values. Use Fit(Matrix<T> data, Vector<T> target) instead.");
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

        // Initialize population
        var population = ParetoOps.RandomSubsets<T>(rand, _populationSize, p, _maxFeatures);

        // NSGA-II main loop (Deb et al. 2002)
        for (int gen = 0; gen < _nGenerations; gen++)
        {
            // Evaluate objectives, non-dominated sorting and crowding distance of the parents
            var (accuracy, featureCount) = EvaluateObjectives(population, scores);
            var fronts = ParetoOps.Fronts(ParetoOps.Dominance(accuracy, featureCount), out var rank);
            var crowding = ParetoOps.CrowdingDistance(fronts, accuracy, featureCount);

            // Create offspring by crowded binary tournament, one-point crossover and bit-flip mutation
            var offspring = new Tensor<T>[_populationSize];
            for (int i = 0; i < _populationSize; i += 2)
            {
                int parent1 = TournamentSelect(rank, crowding, rand);
                int parent2 = TournamentSelect(rank, crowding, rand);
                var (child1, child2) = Crossover(
                    PopulationSearchOps.Row(population, parent1), PopulationSearchOps.Row(population, parent2), p, rand);

                offspring[i] = engine.Reshape(Mutate(child1, p, rand), new[] { 1, p });
                var mutated2 = Mutate(child2, p, rand);
                if (i + 1 < _populationSize)
                    offspring[i + 1] = engine.Reshape(mutated2, new[] { 1, p });
            }

            // Combine parent and offspring, then keep the best fronts and the least crowded of the last one
            var combined = engine.TensorConcatenate(new[] { population, engine.TensorConcatenate(offspring, 0) }, 0);
            var (combinedAccuracy, combinedCount) = EvaluateObjectives(combined, scores);
            var combinedFronts = ParetoOps.Fronts(ParetoOps.Dominance(combinedAccuracy, combinedCount), out _);
            var combinedCrowding = ParetoOps.CrowdingDistance(combinedFronts, combinedAccuracy, combinedCount);
            var survivors = SelectSurvivors(combinedFronts, combinedCrowding, _populationSize);
            population = engine.TensorIndexSelect(combined, new Tensor<int>(survivors, new[] { survivors.Length }), 0);
        }

        // Select best solution (knee point)
        var (finalAccuracy, finalCount) = EvaluateObjectives(population, scores);
        int bestIdx = FindKneePoint(finalAccuracy, finalCount);
        var bestSolution = PopulationSearchOps.Row(population, bestIdx);

        // Feature importance: the accuracy of every final solution that selects the feature
        var importances = engine.Reshape(
            engine.TensorMatMul(
                engine.TensorTranspose(population), engine.Reshape(finalAccuracy, new[] { population.Shape[0], 1 })),
            new[] { p });
        _featureImportances = importances.ToVector();

        _selectedIndices = PreprocessingTensorOps.MaskPositions(bestSolution);

        // Limit to max features
        if (_selectedIndices.Length > _maxFeatures)
            _selectedIndices = FeatureSelectionTensorOps.TopKWhere(importances, bestSolution, _maxFeatures);

        IsFitted = true;
    }

    /// <summary>
    /// The two objectives of every row of a 0/1 mask [m, p]: the mean absolute target correlation of the selected
    /// features (to maximize; 0 for an empty row) and the number of selected features (to minimize).
    /// </summary>
    internal static (Tensor<T> Accuracy, Tensor<T> FeatureCount) EvaluateObjectives(Tensor<T> masks, Tensor<T> scores)
    {
        // counted in int: a 0/1 sum in T stops counting at 2048 for Half
        T zero = MathHelper.GetNumericOperations<T>().Zero;
        return (PopulationSearchOps.SubsetFitness(masks, scores, 0, zero, zero),
            AiDotNetEngine.Current.ReduceSum(masks.Cast<int>(), new[] { 1 }, false).Cast<T>());
    }

    /// <summary>
    /// Crowded binary tournament: of two uniformly drawn solutions the one in the better front wins, and within a
    /// front the one with the larger crowding distance.
    /// </summary>
    private static int TournamentSelect(Tensor<T> rank, Tensor<T> crowding, Random rand)
    {
        int a = rand.Next(rank.Length);
        int b = rand.Next(rank.Length);

        var rankA = PopulationSearchOps.At(rank, a);
        var rankB = PopulationSearchOps.At(rank, b);
        if (PopulationSearchOps.Greater(rankB, rankA)) return a;
        if (PopulationSearchOps.Greater(rankA, rankB)) return b;
        return PopulationSearchOps.Greater(PopulationSearchOps.At(crowding, a), PopulationSearchOps.At(crowding, b)) ? a : b;
    }

    private (Tensor<T>, Tensor<T>) Crossover(Tensor<T> parent1, Tensor<T> parent2, int p, Random rand)
    {
        if (rand.NextDouble() < _crossoverRate)
        {
            int point = rand.Next(1, p);
            return (ParetoOps.OnePointCrossover(parent1, parent2, point), ParetoOps.OnePointCrossover(parent2, parent1, point));
        }

        return (parent1, parent2);
    }

    private Tensor<T> Mutate(Tensor<T> individual, int p, Random rand) =>
        ParetoOps.EnsureNonEmpty(ParetoOps.BitFlip(individual, PopulationSearchOps.Uniform<T>(rand, p), _mutationRate), rand);

    /// <summary>
    /// NSGA-II environmental selection: whole fronts are taken in order while they fit in <paramref name="size"/>,
    /// and the remaining places go to the solutions of the next front with the largest crowding distance.
    /// </summary>
    internal static int[] SelectSurvivors(IReadOnlyList<int[]> fronts, Tensor<T> crowding, int size)
    {
        var selected = new List<int>(size);
        int frontIdx = 0;
        while (frontIdx < fronts.Count && selected.Count + fronts[frontIdx].Length <= size)
        {
            selected.AddRange(fronts[frontIdx]);
            frontIdx++;
        }

        if (selected.Count < size && frontIdx < fronts.Count)
        {
            var front = fronts[frontIdx];
            var frontCrowding = AiDotNetEngine.Current.TensorIndexSelect(
                crowding, new Tensor<int>((int[])front.Clone(), new[] { front.Length }), 0);
            var order = PreprocessingTensorOps.StableOrder(frontCrowding, descending: true);
            // The free places are fixed before the loop: re-reading selected.Count shrank the bound with every add
            int remaining = size - selected.Count;
            for (int r = 0; r < remaining && r < order.Length; r++)
                selected.Add(front[order[r]]);
        }

        return selected.ToArray();
    }

    /// <summary>
    /// The knee point: the solution closest to the ideal (1, 1) of (accuracy / best accuracy,
    /// fewest features / features), first on ties.
    /// </summary>
    private int FindKneePoint(Tensor<T> accuracy, Tensor<T> featureCount)
    {
        var engine = Engine;
        int m = accuracy.Length;
        var zeros = new Tensor<T>(new[] { m });
        var maxAcc = engine.TensorBroadcastTo(ParetoOps.Max(accuracy), new[] { m });
        var minFeat = engine.TensorBroadcastTo(ParetoOps.Min(featureCount), new[] { m });
        var ones = PreprocessingTensorOps.Filled(new[] { m }, NumOps.One);

        var accPositive = engine.TensorGreaterThan(maxAcc, NumOps.Zero);
        var normAcc = engine.TensorWhere(accPositive, engine.TensorDivide(accuracy, engine.TensorWhere(accPositive, maxAcc, ones)), zeros);
        var featPositive = engine.TensorGreaterThan(minFeat, NumOps.Zero);
        var safeCount = engine.TensorWhere(engine.TensorGreaterThan(featureCount, NumOps.Zero), featureCount, ones);
        var normFeat = engine.TensorWhere(featPositive, engine.TensorDivide(minFeat, safeCount), zeros);

        var dist = engine.TensorSqrt(engine.TensorAdd(
            engine.TensorSquare(PreprocessingTensorOps.OneMinus(normAcc)),
            engine.TensorSquare(PreprocessingTensorOps.OneMinus(normFeat))));
        return PopulationSearchOps.ArgMin(dist);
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
            throw new InvalidOperationException("NSGAIISelector has not been fitted.");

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
        int combSize = pop * 2;
        var rand = RandomHelper.CreateSecureRandom();

        double[] scores = ArrayPool<double>.Shared.Rent(p);
        byte[] population = ArrayPool<byte>.Shared.Rent(pop * p);
        byte[] combined = ArrayPool<byte>.Shared.Rent(combSize * p);
        double[] acc = ArrayPool<double>.Shared.Rent(combSize);
        int[] featCnt = ArrayPool<int>.Shared.Rent(combSize);
        int[] rank = ArrayPool<int>.Shared.Rent(combSize);
        double[] crowding = ArrayPool<double>.Shared.Rent(combSize);
        int[] domCount = ArrayPool<int>.Shared.Rent(combSize);
        int[] frontBuf = ArrayPool<int>.Shared.Rent(combSize);
        int[] frontOffsets = ArrayPool<int>.Shared.Rent(combSize + 1);
        int[] sortOrder = ArrayPool<int>.Shared.Rent(combSize);
        int[] survivors = ArrayPool<int>.Shared.Rent(pop);
        double[] importances = ArrayPool<double>.Shared.Rent(p);
        try
        {
            ComputeAbsTargetCorrelationsCpuFast(data, target, n, p, scores);

            // Initialize random subsets (at least 1, at most min(_maxFeatures, p) features)
            Array.Clear(population, 0, pop * p);
            int maxK = Math.Min(_maxFeatures, p);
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

            for (int gen = 0; gen < _nGenerations; gen++)
            {
                EvaluateObjectivesCpuFast(population, pop, p, scores, acc, featCnt);
                int nFronts = ComputeFrontsCpuFast(acc, featCnt, pop, rank, domCount, frontBuf, frontOffsets);
                ComputeCrowdingCpuFast(frontBuf, frontOffsets, nFronts, acc, featCnt, pop, crowding, sortOrder);

                // Copy parents to first half of combined
                Buffer.BlockCopy(population, 0, combined, 0, pop * p);

                // Generate offspring in second half of combined
                for (int i = 0; i < pop; i += 2)
                {
                    int p1 = TournamentSelectCpuFast(rank, crowding, pop, rand);
                    int p2 = TournamentSelectCpuFast(rank, crowding, pop, rand);

                    int c1Off = (pop + i) * p;
                    int p1Off = p1 * p;
                    int p2Off = p2 * p;

                    if (p > 1 && rand.NextDouble() < _crossoverRate)
                    {
                        int point = rand.Next(1, p);
                        for (int j = 0; j < point; j++)
                        {
                            combined[c1Off + j] = population[p1Off + j];
                            if (i + 1 < pop) combined[(pop + i + 1) * p + j] = population[p2Off + j];
                        }
                        for (int j = point; j < p; j++)
                        {
                            combined[c1Off + j] = population[p2Off + j];
                            if (i + 1 < pop) combined[(pop + i + 1) * p + j] = population[p1Off + j];
                        }
                    }
                    else
                    {
                        Buffer.BlockCopy(population, p1Off, combined, c1Off, p);
                        if (i + 1 < pop)
                            Buffer.BlockCopy(population, p2Off, combined, (pop + i + 1) * p, p);
                    }

                    MutateInPlaceCpuFast(combined, c1Off, p, _mutationRate, rand);
                    if (i + 1 < pop)
                        MutateInPlaceCpuFast(combined, (pop + i + 1) * p, p, _mutationRate, rand);
                }

                EvaluateObjectivesCpuFast(combined, combSize, p, scores, acc, featCnt);
                int cFronts = ComputeFrontsCpuFast(acc, featCnt, combSize, rank, domCount, frontBuf, frontOffsets);
                ComputeCrowdingCpuFast(frontBuf, frontOffsets, cFronts, acc, featCnt, combSize, crowding, sortOrder);

                int sCount = 0;
                for (int f = 0; f < cFronts && sCount < pop; f++)
                {
                    int fStart = frontOffsets[f];
                    int fLen = frontOffsets[f + 1] - fStart;
                    if (sCount + fLen <= pop)
                    {
                        for (int k = 0; k < fLen; k++)
                            survivors[sCount++] = frontBuf[fStart + k];
                    }
                    else
                    {
                        for (int k = 0; k < fLen; k++)
                            sortOrder[k] = frontBuf[fStart + k];
                        Array.Sort(sortOrder, 0, fLen, Comparer<int>.Create((a, b) =>
                        {
                            int cmp = crowding[b].CompareTo(crowding[a]);
                            return cmp != 0 ? cmp : a.CompareTo(b);
                        }));
                        int rem = pop - sCount;
                        for (int k = 0; k < rem && k < fLen; k++)
                            survivors[sCount++] = sortOrder[k];
                    }
                }

                for (int i = 0; i < pop; i++)
                    Buffer.BlockCopy(combined, survivors[i] * p, population, i * p, p);
            }

            EvaluateObjectivesCpuFast(population, pop, p, scores, acc, featCnt);

            // Knee point
            double maxAcc = acc[0];
            int minFeat = featCnt[0];
            for (int i = 1; i < pop; i++)
            {
                if (acc[i] > maxAcc) maxAcc = acc[i];
                if (featCnt[i] < minFeat) minFeat = featCnt[i];
            }

            int bestIdx = 0;
            double bestDist = double.PositiveInfinity;
            for (int i = 0; i < pop; i++)
            {
                double normAcc = maxAcc > 0.0 ? acc[i] / maxAcc : 0.0;
                double normFeat = minFeat > 0 ? (double)minFeat / (featCnt[i] > 0 ? featCnt[i] : 1) : 0.0;
                double da = 1.0 - normAcc;
                double df = 1.0 - normFeat;
                double dist = Math.Sqrt(da * da + df * df);
                if (dist < bestDist)
                {
                    bestDist = dist;
                    bestIdx = i;
                }
            }

            Array.Clear(importances, 0, p);
            for (int i = 0; i < pop; i++)
            {
                double ai = acc[i];
                int rowOff = i * p;
                for (int j = 0; j < p; j++)
                {
                    if (population[rowOff + j] != 0)
                        importances[j] += ai;
                }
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

            int bestOff = bestIdx * p;
            int selCount = 0;
            for (int j = 0; j < p; j++)
                if (population[bestOff + j] != 0) selCount++;

            if (selCount <= _maxFeatures)
            {
                var selected = new int[selCount];
                int pos = 0;
                for (int j = 0; j < p; j++)
                    if (population[bestOff + j] != 0) selected[pos++] = j;
                _selectedIndices = selected;
            }
            else
            {
                int[] cand = new int[selCount];
                int pos = 0;
                for (int j = 0; j < p; j++)
                    if (population[bestOff + j] != 0) cand[pos++] = j;
                Array.Sort(cand, (a, b) =>
                {
                    int cmp = importances[b].CompareTo(importances[a]);
                    return cmp != 0 ? cmp : a.CompareTo(b);
                });
                var selected = new int[_maxFeatures];
                Array.Copy(cand, selected, _maxFeatures);
                Array.Sort(selected);
                _selectedIndices = selected;
            }

            IsFitted = true;
        }
        finally
        {
            ArrayPool<double>.Shared.Return(scores);
            ArrayPool<byte>.Shared.Return(population);
            ArrayPool<byte>.Shared.Return(combined);
            ArrayPool<double>.Shared.Return(acc);
            ArrayPool<int>.Shared.Return(featCnt);
            ArrayPool<int>.Shared.Return(rank);
            ArrayPool<double>.Shared.Return(crowding);
            ArrayPool<int>.Shared.Return(domCount);
            ArrayPool<int>.Shared.Return(frontBuf);
            ArrayPool<int>.Shared.Return(frontOffsets);
            ArrayPool<int>.Shared.Return(sortOrder);
            ArrayPool<int>.Shared.Return(survivors);
            ArrayPool<double>.Shared.Return(importances);
        }
    }

    private static void EvaluateObjectivesCpuFast(
        byte[] masks, int m, int p, double[] scores, double[] acc, int[] featCnt)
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
            featCnt[i] = cnt;
            acc[i] = cnt > 0 ? sum / cnt : 0.0;
        }
    }

    private static int ComputeFrontsCpuFast(
        double[] acc, int[] featCnt, int m, int[] rank, int[] domCount, int[] frontBuf, int[] frontOffsets)
    {
        Array.Clear(domCount, 0, m);
        for (int i = 0; i < m; i++) rank[i] = -1;

        for (int i = 0; i < m; i++)
        {
            double ai = acc[i];
            int fi = featCnt[i];
            for (int j = 0; j < m; j++)
            {
                if (i == j) continue;
                if (ai >= acc[j] && fi <= featCnt[j] && (ai > acc[j] || fi < featCnt[j]))
                    domCount[j]++;
            }
        }

        int nFronts = 0;
        int written = 0;
        frontOffsets[0] = 0;
        int assigned = 0;
        int currentRank = 0;

        while (assigned < m)
        {
            int fStart = written;
            for (int i = 0; i < m; i++)
            {
                if (rank[i] < 0 && domCount[i] == 0)
                {
                    rank[i] = currentRank;
                    frontBuf[written++] = i;
                    assigned++;
                }
            }

            if (written == fStart)
            {
                for (int i = 0; i < m; i++)
                {
                    if (rank[i] < 0)
                    {
                        rank[i] = currentRank;
                        frontBuf[written++] = i;
                        assigned++;
                    }
                }
            }
            else
            {
                for (int k = fStart; k < written; k++)
                {
                    int i = frontBuf[k];
                    double ai = acc[i];
                    int fi = featCnt[i];
                    for (int j = 0; j < m; j++)
                    {
                        if (rank[j] < 0 && ai >= acc[j] && fi <= featCnt[j] && (ai > acc[j] || fi < featCnt[j]))
                            domCount[j]--;
                    }
                }
            }

            nFronts++;
            frontOffsets[nFronts] = written;
            currentRank++;
        }

        return nFronts;
    }

    private static void ComputeCrowdingCpuFast(
        int[] frontBuf, int[] frontOffsets, int nFronts, double[] acc, int[] featCnt, int m,
        double[] crowding, int[] sortOrder)
    {
        Array.Clear(crowding, 0, m);
        for (int f = 0; f < nFronts; f++)
        {
            int start = frontOffsets[f];
            int len = frontOffsets[f + 1] - start;
            if (len <= 2)
            {
                for (int k = 0; k < len; k++)
                    crowding[frontBuf[start + k]] = double.PositiveInfinity;
                continue;
            }

            for (int k = 0; k < len; k++) sortOrder[k] = frontBuf[start + k];
            Array.Sort(sortOrder, 0, len, Comparer<int>.Create((a, b) => acc[a].CompareTo(acc[b])));
            crowding[sortOrder[0]] = double.PositiveInfinity;
            crowding[sortOrder[len - 1]] = double.PositiveInfinity;
            double accSpan = acc[sortOrder[len - 1]] - acc[sortOrder[0]];
            if (accSpan > 0.0)
            {
                double invSpan = 1.0 / accSpan;
                for (int k = 1; k < len - 1; k++)
                    crowding[sortOrder[k]] += (acc[sortOrder[k + 1]] - acc[sortOrder[k - 1]]) * invSpan;
            }

            Array.Sort(sortOrder, 0, len, Comparer<int>.Create((a, b) => featCnt[a].CompareTo(featCnt[b])));
            crowding[sortOrder[0]] = double.PositiveInfinity;
            crowding[sortOrder[len - 1]] = double.PositiveInfinity;
            double featSpan = featCnt[sortOrder[len - 1]] - featCnt[sortOrder[0]];
            if (featSpan > 0.0)
            {
                double invSpan = 1.0 / featSpan;
                for (int k = 1; k < len - 1; k++)
                    crowding[sortOrder[k]] += (featCnt[sortOrder[k + 1]] - featCnt[sortOrder[k - 1]]) * invSpan;
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static int TournamentSelectCpuFast(int[] rank, double[] crowding, int pop, Random rand)
    {
        int a = rand.Next(pop);
        int b = rand.Next(pop);
        if (rank[a] < rank[b]) return a;
        if (rank[b] < rank[a]) return b;
        return crowding[a] > crowding[b] ? a : b;
    }

    private static void MutateInPlaceCpuFast(byte[] buf, int rowOff, int p, double mutationRate, Random rand)
    {
        int count = 0;
        for (int j = 0; j < p; j++)
        {
            if (rand.NextDouble() < mutationRate)
                buf[rowOff + j] = (byte)(1 - buf[rowOff + j]);
            count += buf[rowOff + j];
        }
        if (count == 0)
            buf[rowOff + rand.Next(p)] = 1;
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
        throw new NotSupportedException("NSGAIISelector does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("NSGAIISelector has not been fitted.");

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
