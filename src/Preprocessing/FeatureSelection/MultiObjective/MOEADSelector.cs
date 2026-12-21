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
/// MOEA/D Multi-objective Feature Selection using decomposition.
/// </summary>
/// <remarks>
/// <para>
/// Uses the MOEA/D (Multi-Objective Evolutionary Algorithm based on Decomposition)
/// to optimize accuracy and feature count simultaneously by decomposing the
/// multi-objective problem into scalar subproblems.
/// </para>
/// <para><b>For Beginners:</b> MOEA/D breaks down the hard problem of optimizing
/// multiple goals at once into many simpler single-goal problems. Each simple
/// problem focuses on a different trade-off between accuracy and feature count.
/// </para>
/// </remarks>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class MOEADSelector<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, ISupervisedFeatureSelector<T>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;
    private readonly int _populationSize;
    private readonly int _nGenerations;
    private readonly int _neighborhoodSize;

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

    public MOEADSelector(
        int nFeaturesToSelect = 10,
        int populationSize = 50,
        int nGenerations = 100,
        int neighborhoodSize = 5,
        int[]? columnIndices = null)
        : base(columnIndices)
    {
        if (nFeaturesToSelect < 1)
            throw new ArgumentException("Number of features must be at least 1.", nameof(nFeaturesToSelect));
        if (populationSize < 2)
            throw new ArgumentException("Population size must be at least 2 to spread the weight vectors.", nameof(populationSize));
        if (neighborhoodSize < 1)
            throw new ArgumentException("Neighborhood size must be at least 1.", nameof(neighborhoodSize));

        _nFeaturesToSelect = nFeaturesToSelect;
        _populationSize = populationSize;
        _nGenerations = nGenerations;
        _neighborhoodSize = neighborhoodSize;
    }

    /// <inheritdoc />
    protected override void FitCore(Matrix<T> data)
    {
        throw new InvalidOperationException(
            "MOEADSelector requires target values. Use Fit(Matrix<T> data, Vector<T> target) instead.");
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

        // Evenly spread weight vectors (i / (N - 1), 1 - i / (N - 1))
        var weights = WeightVectors(_populationSize);

        // Compute neighborhoods: the T weight vectors closest to each one (itself included)
        var neighborhoods = ComputeNeighborhoods(weights, Math.Min(_neighborhoodSize, _populationSize));

        // Initialize population
        var population = ParetoOps.RandomSubsets<T>(rand, _populationSize, p, _nFeaturesToSelect);
        var (accuracy, featureCount) = EvaluateObjectives(population, scores);

        // Reference point
        var zAcc = ParetoOps.Max(accuracy);
        var zFeat = ParetoOps.Min(featureCount);

        // MOEA/D main loop (Zhang and Li 2007)
        for (int gen = 0; gen < _nGenerations; gen++)
        {
            for (int i = 0; i < _populationSize; i++)
            {
                // Select parents from neighborhood
                var neighbors = neighborhoods[i];
                int p1 = neighbors[rand.Next(neighbors.Length)];
                int p2 = neighbors[rand.Next(neighbors.Length)];

                // Crossover and mutation
                var child = ParetoOps.EnsureNonEmpty(
                    ParetoOps.OnePointCrossover(
                        PopulationSearchOps.Row(population, p1), PopulationSearchOps.Row(population, p2), rand.Next(1, p)),
                    rand);
                child = ParetoOps.EnsureNonEmpty(ParetoOps.BitFlip(child, PopulationSearchOps.Uniform<T>(rand, p), 0.1), rand);
                var (childAcc, childFeat) = EvaluateObjectives(engine.Reshape(child, new[] { 1, p }), scores);

                // Update reference point
                zAcc = engine.TensorMax(zAcc, childAcc);
                zFeat = engine.TensorMin(zFeat, childFeat);

                // Update neighbors whose Tchebycheff value the child improves
                var index = new Tensor<int>((int[])neighbors.Clone(), new[] { neighbors.Length });
                var neighborWeights = engine.TensorIndexSelect(weights, index, 0);
                var childScalar = Tchebycheff(
                    engine.TensorBroadcastTo(childAcc, new[] { neighbors.Length }),
                    engine.TensorBroadcastTo(childFeat, new[] { neighbors.Length }),
                    neighborWeights, zAcc, zFeat);
                var currentScalar = Tchebycheff(
                    engine.TensorIndexSelect(accuracy, index, 0), engine.TensorIndexSelect(featureCount, index, 0),
                    neighborWeights, zAcc, zFeat);
                var improved = PreprocessingTensorOps.MaskPositions(engine.TensorLessThan(childScalar, currentScalar));
                if (improved.Length == 0)
                    continue;

                var replaced = new int[improved.Length];
                for (int r = 0; r < improved.Length; r++)
                    replaced[r] = neighbors[improved[r]];

                population = PopulationSearchOps.ScatterRows(
                    population, replaced,
                    engine.TensorBroadcastTo(engine.Reshape(child, new[] { 1, p }), new[] { replaced.Length, p }));
                accuracy = PopulationSearchOps.ScatterAt(
                    accuracy, replaced, engine.TensorBroadcastTo(childAcc, new[] { replaced.Length }));
                featureCount = PopulationSearchOps.ScatterAt(
                    featureCount, replaced, engine.TensorBroadcastTo(childFeat, new[] { replaced.Length }));
            }
        }

        // Track feature importance
        var importances = engine.Reshape(
            engine.TensorMatMul(engine.TensorTranspose(population), engine.Reshape(accuracy, new[] { _populationSize, 1 })),
            new[] { p });
        _featureImportances = importances.ToVector();

        // Select best solution: the smallest Tchebycheff value under the middle weight vector
        var middle = engine.TensorBroadcastTo(
            PopulationSearchOps.Rows(weights, new[] { _populationSize / 2 }), new[] { _populationSize, 2 });
        int bestIdx = PopulationSearchOps.ArgMin(Tchebycheff(accuracy, featureCount, middle, zAcc, zFeat));
        _selectedIndices = CompleteSelection(
            PopulationSearchOps.Row(population, bestIdx), scores, Math.Min(_nFeaturesToSelect, p));

        IsFitted = true;
    }

    /// <summary>
    /// The features of the 0/1 solution <paramref name="best"/> [p], cut to the first <paramref name="count"/> or,
    /// when it holds fewer, completed with the unselected features of highest <paramref name="scores"/> (ties to
    /// the lower index), in ascending index order. The selector keeps a fixed number of columns, and neither the
    /// initial subsets (1 to k features) nor crossover and bit-flip mutation keep a solution at k features.
    /// </summary>
    internal static int[] CompleteSelection(Tensor<T> best, Tensor<T> scores, int count)
    {
        var chosen = PreprocessingTensorOps.MaskPositions(best);
        if (chosen.Length >= count)
            return chosen.Take(count).ToArray();

        var taken = new HashSet<int>(chosen);
        var completed = chosen
            .Concat(PreprocessingTensorOps.StableOrder(scores, descending: true).Where(j => !taken.Contains(j)))
            .Take(count)
            .ToArray();
        Array.Sort(completed);
        return completed;
    }

    /// <summary>The weight vectors [N, 2] with rows (i / (N - 1), 1 - i / (N - 1)).</summary>
    internal static Tensor<T> WeightVectors(int count)
    {
        var engine = AiDotNetEngine.Current;
        // i / (N - 1) formed in double and rounded to T once: in Half the positions past 2048 are not exact (2999
        // rounds to 3000), which pushed the last weight past 1 and its complement below 0
        var first = engine.TensorDivideScalar(engine.TensorArange<double>(0, count, 1), count - 1.0).Cast<T>();
        return engine.TensorConcatenate(
            new[]
            {
                engine.Reshape(first, new[] { count, 1 }),
                engine.Reshape(PreprocessingTensorOps.OneMinus(first), new[] { count, 1 }),
            },
            1);
    }

    /// <summary>For each weight vector, the indices of the <paramref name="size"/> closest ones (stable order).</summary>
    private static int[][] ComputeNeighborhoods(Tensor<T> weights, int size)
    {
        int count = weights.Shape[0];
        var distances = FeatureSelectionTensorOps.PairwiseDistances(weights);
        var neighborhoods = new int[count][];
        for (int i = 0; i < count; i++)
        {
            neighborhoods[i] = PreprocessingTensorOps.StableOrder(PopulationSearchOps.Row(distances, i), descending: false)
                .Take(size)
                .ToArray();
        }

        return neighborhoods;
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
    /// The Tchebycheff scalarization max(w1 |z_acc - acc|, w2 |features - z_feat|) of each solution with the
    /// weight vector of the same row of <paramref name="weights"/> [m, 2].
    /// </summary>
    internal static Tensor<T> Tchebycheff(
        Tensor<T> accuracy, Tensor<T> featureCount, Tensor<T> weights, Tensor<T> zAcc, Tensor<T> zFeat)
    {
        var engine = AiDotNetEngine.Current;
        int m = accuracy.Length;
        var shape = new[] { m };
        var w1 = engine.Reshape(engine.TensorSlice(weights, new[] { 0, 0 }, new[] { m, 1 }), shape);
        var w2 = engine.Reshape(engine.TensorSlice(weights, new[] { 0, 1 }, new[] { m, 1 }), shape);
        var d1 = engine.TensorMultiply(w1, engine.TensorAbs(engine.TensorSubtract(engine.TensorBroadcastTo(zAcc, shape), accuracy)));
        var d2 = engine.TensorMultiply(w2, engine.TensorAbs(engine.TensorSubtract(featureCount, engine.TensorBroadcastTo(zFeat, shape))));
        return engine.TensorMax(d1, d2);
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
            throw new InvalidOperationException("MOEADSelector has not been fitted.");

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
        int tSize = Math.Min(_neighborhoodSize, pop);
        var rand = RandomHelper.CreateSecureRandom();

        double[] scores = ArrayPool<double>.Shared.Rent(p);
        double[] w1 = ArrayPool<double>.Shared.Rent(pop);
        double[] w2 = ArrayPool<double>.Shared.Rent(pop);
        int[] neighborhoods = ArrayPool<int>.Shared.Rent(pop * tSize);
        int[] orderBuf = ArrayPool<int>.Shared.Rent(pop);
        double[] distBuf = ArrayPool<double>.Shared.Rent(pop);
        byte[] population = ArrayPool<byte>.Shared.Rent(pop * p);
        byte[] child = ArrayPool<byte>.Shared.Rent(p);
        double[] acc = ArrayPool<double>.Shared.Rent(pop);
        double[] featCnt = ArrayPool<double>.Shared.Rent(pop);
        double[] importances = ArrayPool<double>.Shared.Rent(p);
        try
        {
            ComputeAbsTargetCorrelationsCpuFast(data, target, n, p, scores);

            double denom = pop - 1.0;
            for (int i = 0; i < pop; i++)
            {
                double wi = i / denom;
                w1[i] = wi;
                w2[i] = 1.0 - wi;
            }

            for (int i = 0; i < pop; i++)
            {
                for (int j = 0; j < pop; j++)
                {
                    double d1 = w1[i] - w1[j];
                    double d2 = w2[i] - w2[j];
                    distBuf[j] = d1 * d1 + d2 * d2;
                    orderBuf[j] = j;
                }
                Array.Sort(orderBuf, 0, pop, Comparer<int>.Create((a, b) =>
                {
                    int cmp = distBuf[a].CompareTo(distBuf[b]);
                    return cmp != 0 ? cmp : a.CompareTo(b);
                }));
                Array.Copy(orderBuf, 0, neighborhoods, i * tSize, tSize);
            }

            Array.Clear(population, 0, pop * p);
            int maxK = Math.Min(_nFeaturesToSelect, p);
            double zAcc = double.NegativeInfinity;
            double zFeat = double.PositiveInfinity;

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
                double sum = 0.0;
                for (int j = 0; j < p; j++)
                    if (population[rowOff + j] != 0) sum += scores[j];
                double ai = sum / k;
                acc[i] = ai;
                featCnt[i] = k;
                if (ai > zAcc) zAcc = ai;
                if (k < zFeat) zFeat = k;
            }

            for (int gen = 0; gen < _nGenerations; gen++)
            {
                for (int i = 0; i < pop; i++)
                {
                    int nOff = i * tSize;
                    int p1 = neighborhoods[nOff + rand.Next(tSize)];
                    int p2 = neighborhoods[nOff + rand.Next(tSize)];
                    int p1Off = p1 * p;
                    int p2Off = p2 * p;

                    int point = p > 1 ? rand.Next(1, p) : 0;
                    int ones = 0;
                    for (int j = 0; j < point; j++) { byte v = population[p1Off + j]; child[j] = v; ones += v; }
                    for (int j = point; j < p; j++) { byte v = population[p2Off + j]; child[j] = v; ones += v; }
                    if (ones == 0) child[rand.Next(p)] = 1;

                    ones = 0;
                    double cSum = 0.0;
                    for (int j = 0; j < p; j++)
                    {
                        if (rand.NextDouble() < 0.1) child[j] = (byte)(1 - child[j]);
                        if (child[j] != 0) { ones++; cSum += scores[j]; }
                    }
                    if (ones == 0)
                    {
                        int rIdx = rand.Next(p);
                        child[rIdx] = 1;
                        ones = 1;
                        cSum = scores[rIdx];
                    }

                    double childAcc = cSum / ones;
                    double childFeat = ones;
                    if (childAcc > zAcc) zAcc = childAcc;
                    if (childFeat < zFeat) zFeat = childFeat;

                    for (int ni = 0; ni < tSize; ni++)
                    {
                        int nb = neighborhoods[nOff + ni];
                        double nw1 = w1[nb];
                        double nw2 = w2[nb];
                        double cVal = Math.Max(nw1 * Math.Abs(zAcc - childAcc), nw2 * Math.Abs(childFeat - zFeat));
                        double curVal = Math.Max(nw1 * Math.Abs(zAcc - acc[nb]), nw2 * Math.Abs(featCnt[nb] - zFeat));
                        if (cVal < curVal)
                        {
                            Buffer.BlockCopy(child, 0, population, nb * p, p);
                            acc[nb] = childAcc;
                            featCnt[nb] = childFeat;
                        }
                    }
                }
            }

            Array.Clear(importances, 0, p);
            for (int i = 0; i < pop; i++)
            {
                double ai = acc[i];
                int rowOff = i * p;
                for (int j = 0; j < p; j++)
                    if (population[rowOff + j] != 0) importances[j] += ai;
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

            int mid = pop / 2;
            double mw1 = w1[mid];
            double mw2 = w2[mid];
            int bestIdx = 0;
            double bestTch = double.PositiveInfinity;
            for (int i = 0; i < pop; i++)
            {
                double val = Math.Max(mw1 * Math.Abs(zAcc - acc[i]), mw2 * Math.Abs(featCnt[i] - zFeat));
                if (val < bestTch)
                {
                    bestTch = val;
                    bestIdx = i;
                }
            }

            int count = Math.Min(_nFeaturesToSelect, p);
            int bestOff = bestIdx * p;
            var chosenList = new int[count];
            int pos = 0;
            for (int j = 0; j < p && pos < count; j++)
                if (population[bestOff + j] != 0) chosenList[pos++] = j;

            if (pos < count)
            {
                int[] scoreOrder = new int[p];
                for (int j = 0; j < p; j++) scoreOrder[j] = j;
                Array.Sort(scoreOrder, (a, b) =>
                {
                    int cmp = scores[b].CompareTo(scores[a]);
                    return cmp != 0 ? cmp : a.CompareTo(b);
                });
                for (int i = 0; i < p && pos < count; i++)
                {
                    int j = scoreOrder[i];
                    if (population[bestOff + j] == 0)
                        chosenList[pos++] = j;
                }
                Array.Sort(chosenList);
            }

            _selectedIndices = chosenList;
            IsFitted = true;
        }
        finally
        {
            ArrayPool<double>.Shared.Return(scores);
            ArrayPool<double>.Shared.Return(w1);
            ArrayPool<double>.Shared.Return(w2);
            ArrayPool<int>.Shared.Return(neighborhoods);
            ArrayPool<int>.Shared.Return(orderBuf);
            ArrayPool<double>.Shared.Return(distBuf);
            ArrayPool<byte>.Shared.Return(population);
            ArrayPool<byte>.Shared.Return(child);
            ArrayPool<double>.Shared.Return(acc);
            ArrayPool<double>.Shared.Return(featCnt);
            ArrayPool<double>.Shared.Return(importances);
        }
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
        throw new NotSupportedException("MOEADSelector does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("MOEADSelector has not been fitted.");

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
