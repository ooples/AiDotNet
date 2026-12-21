using System.Buffers;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using AiDotNet.Helpers;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Enums;
using AiDotNet.Attributes;
using AiDotNet.Preprocessing.FeatureSelection.Helpers;

namespace AiDotNet.Preprocessing.FeatureSelection.Metaheuristic;

/// <summary>
/// Artificial Bee Colony for feature selection.
/// </summary>
/// <remarks>
/// <para>
/// Artificial Bee Colony is inspired by the foraging behavior of honey bees.
/// Employed bees exploit known food sources, onlookers choose sources based on
/// quality, and scouts search for new sources when old ones are exhausted.
/// </para>
/// <para><b>For Beginners:</b> Bees work together to find the best flowers.
/// Some bees (employed) keep working on known flowers, others (onlookers) watch
/// and join the bees with the best finds, and scout bees explore randomly for
/// new flowers. This balance of exploitation and exploration helps find optimal
/// feature subsets.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type for calculations.</typeparam>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class ArtificialBeeColony<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, ISupervisedFeatureSelector<T>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;
    private readonly int _colonySize;
    private readonly int _maxIterations;
    private readonly int _limit;
    private readonly int? _randomState;

    private Vector<T>? _featureScores;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    /// <inheritdoc />
    public int NFeaturesToSelect => _nFeaturesToSelect;
    public int ColonySize => _colonySize;
    public int MaxIterations => _maxIterations;
    public Vector<T>? FeatureScores => _featureScores;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public ArtificialBeeColony(
        int nFeaturesToSelect = 10,
        int colonySize = 30,
        int maxIterations = 100,
        int limit = 20,
        int? randomState = null,
        int[]? columnIndices = null)
        : base(columnIndices)
    {
        if (nFeaturesToSelect < 1)
            throw new ArgumentException("Number of features must be at least 1.", nameof(nFeaturesToSelect));
        if (colonySize < 4)
            throw new ArgumentException(
                "Colony size must be at least 4 so there are at least two food sources to pair.", nameof(colonySize));
        if (maxIterations < 1)
            throw new ArgumentException("Max iterations must be at least 1.", nameof(maxIterations));

        _nFeaturesToSelect = nFeaturesToSelect;
        _colonySize = colonySize;
        _maxIterations = maxIterations;
        _limit = limit;
        _randomState = randomState;
    }

    /// <inheritdoc />
    protected override void FitCore(Matrix<T> data)
    {
        throw new InvalidOperationException(
            "ArtificialBeeColony requires target values. Use Fit(Matrix<T> data, Vector<T> target) instead.");
    }

    /// <inheritdoc />
    public void Fit(Matrix<T> data, Vector<T> target)
    {
        if (data.Rows != target.Length)
            throw new ArgumentException("Target length must match rows in data.");

        _nInputFeatures = data.Columns;
        int p = data.Columns;
        int nFood = _colonySize / 2;
        int targetCount = Math.Min(_nFeaturesToSelect, p);

        if (data.Rows > 0 && p > 0
            && Engine.GetType() == typeof(CpuEngine)
            && !GraphMode.IsActive
            && GradientTape<T>.Current is null
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            FitCpuFast(data, target, p, nFood, targetCount);
            return;
        }

        var random = _randomState.HasValue
            ? RandomHelper.CreateSeededRandom(_randomState.Value)
            : RandomHelper.CreateSecureRandom();

        var correlations = PopulationSearchOps.AbsTargetCorrelations(data, target, NumOps.Zero);

        // Initialize food sources
        var foodSources = PopulationSearchOps.Uniform<T>(random, nFood, p);
        var fitness = PopulationSearchOps.ThresholdFitness(foodSources, correlations, targetCount, 0.1);
        var trials = new int[nFood];

        // Memorize the best source
        int bestIdx = PopulationSearchOps.ArgMax(fitness);
        var bestFitness = PopulationSearchOps.At(fitness, bestIdx);
        var bestSolution = PopulationSearchOps.Row(foodSources, bestIdx);

        // Main loop (Karaboga 2005; one cycle = employed, onlooker and scout phases)
        for (int iter = 0; iter < _maxIterations; iter++)
        {
            // Employed bees phase: each bee tries a neighbour of its own source
            for (int i = 0; i < nFood; i++)
                ExploitSource(i, ref foodSources, ref fitness, trials, correlations, targetCount, random);

            // Onlooker bees phase: each onlooker picks a source by roulette on the ABC fitness and exploits it
            var probabilities = SelectionProbabilities(fitness);
            var cumulative = Engine.TensorCumSum(probabilities, 0);
            for (int t = 0; t < nFood; t++)
            {
                int selected = RouletteIndex(cumulative, PopulationSearchOps.Uniform<T>(random, 1));
                ExploitSource(selected, ref foodSources, ref fitness, trials, correlations, targetCount, random);
            }

            // Memorize the best source
            int cycleBest = PopulationSearchOps.ArgMax(fitness);
            var cycleBestFitness = PopulationSearchOps.At(fitness, cycleBest);
            if (PopulationSearchOps.Greater(cycleBestFitness, bestFitness))
            {
                bestFitness = cycleBestFitness;
                bestSolution = PopulationSearchOps.Row(foodSources, cycleBest);
            }

            // Scout bee phase: the most exhausted source is abandoned once its trial count reaches the limit
            int exhausted = 0;
            for (int i = 1; i < nFood; i++)
            {
                if (trials[i] > trials[exhausted])
                    exhausted = i;
            }

            if (trials[exhausted] >= _limit)
            {
                ScoutPhase(
                    ref foodSources, ref fitness, trials, exhausted, PopulationSearchOps.Uniform<T>(random, 1, p),
                    scout => PopulationSearchOps.ThresholdFitness(scout, correlations, targetCount, 0.1),
                    ref bestSolution, ref bestFitness);
            }
        }

        _featureScores = bestSolution.ToVector();

        int numToSelect = Math.Min(_nFeaturesToSelect, p);
        _selectedIndices = PreprocessingTensorOps.TopKIndicesSorted(bestSolution, numToSelect);

        IsFitted = true;
    }

    /// <summary>
    /// The scout phase: the exhausted source is replaced by the <paramref name="scout"/> [1, p], its trial count is
    /// reset, and the scout becomes the retained best when it beats <paramref name="bestFitness"/> (a scout found in
    /// the last cycle is otherwise never compared with the best).
    /// </summary>
    internal static void ScoutPhase(
        ref Tensor<T> foodSources, ref Tensor<T> fitness, int[] trials, int exhausted, Tensor<T> scout,
        Func<Tensor<T>, Tensor<T>> evaluate, ref Tensor<T> bestSolution, ref Tensor<T> bestFitness)
    {
        var scoutFitness = evaluate(scout);
        foodSources = PopulationSearchOps.ScatterRows(foodSources, new[] { exhausted }, scout);
        fitness = PopulationSearchOps.ReplaceAt(fitness, exhausted, scoutFitness);
        trials[exhausted] = 0;
        if (PopulationSearchOps.Greater(scoutFitness, bestFitness))
        {
            bestFitness = scoutFitness;
            bestSolution = PopulationSearchOps.Row(foodSources, exhausted);
        }
    }

    /// <summary>
    /// One neighbourhood search on source <paramref name="i"/>: a random dimension j and a random partner k != i,
    /// then v = x_i with v_j = x_ij + phi (x_ij - x_kj), phi ~ U[-1, 1], clamped to [0, 1]. Greedy selection keeps
    /// the better of v and x_i and counts a failed trial otherwise.
    /// </summary>
    private void ExploitSource(
        int i, ref Tensor<T> foodSources, ref Tensor<T> fitness, int[] trials, Tensor<T> correlations, int targetCount,
        Random random)
    {
        int nFood = foodSources.Shape[0];
        int p = foodSources.Shape[1];
        int dimension = random.Next(p);
        int partner = random.Next(nFood);
        while (partner == i)
            partner = random.Next(nFood);
        var phi = PopulationSearchOps.Affine(PopulationSearchOps.Uniform<T>(random, 1), 2, -1);

        var candidate = NeighbourCandidate(foodSources, i, partner, dimension, phi);
        var candidateFitness = PopulationSearchOps.ThresholdFitness(
            Engine.Reshape(candidate, new[] { 1, p }), correlations, targetCount, 0.1);
        if (PopulationSearchOps.Greater(candidateFitness, PopulationSearchOps.At(fitness, i)))
        {
            foodSources = PopulationSearchOps.ReplaceRow(foodSources, i, candidate);
            fitness = PopulationSearchOps.ReplaceAt(fitness, i, candidateFitness);
            trials[i] = 0;
        }
        else
        {
            trials[i]++;
        }
    }

    /// <summary>
    /// Karaboga's candidate v = x_i, except v_j = clamp(x_ij + phi (x_ij - x_kj), 0, 1); <paramref name="phi"/> is
    /// a [1] tensor.
    /// </summary>
    internal static Tensor<T> NeighbourCandidate(Tensor<T> foodSources, int i, int partner, int dimension, Tensor<T> phi)
    {
        var engine = AiDotNetEngine.Current;
        int p = foodSources.Shape[1];
        var source = PopulationSearchOps.Row(foodSources, i);
        var moved = PopulationSearchOps.Clamp01(engine.TensorAdd(
            source,
            PopulationSearchOps.Scale(engine.TensorSubtract(source, PopulationSearchOps.Row(foodSources, partner)), phi)));
        return engine.TensorWhere(FeatureSelectionTensorOps.OneHot<T>(dimension, p), moved, source);
    }

    /// <summary>
    /// Roulette probabilities p_i = fit_i / sum(fit). The selector maximizes its subset score F, so the cost Karaboga
    /// minimizes is f = -F, and fit = 1 / (1 + f) for f &gt;= 0 and 1 + |f| for f &lt; 0.
    /// </summary>
    internal static Tensor<T> SelectionProbabilities(Tensor<T> score)
    {
        var engine = AiDotNetEngine.Current;
        var ops = MathHelper.GetNumericOperations<T>();
        int m = score.Shape[0];
        var cost = engine.TensorNegate(score);
        var negativeCost = engine.TensorLessThan(cost, ops.Zero);
        var ones = PreprocessingTensorOps.Filled(new[] { m }, ops.One);
        var fit = engine.TensorWhere(
            negativeCost,
            engine.TensorAdd(ones, engine.TensorAbs(cost)),
            engine.TensorDivide(ones, engine.TensorAddScalar(cost, ops.One)));
        return engine.TensorDivideScalar(fit, engine.TensorSum(fit));
    }

    /// <summary>
    /// The first index i whose cumulative probability reaches the uniform draw <paramref name="u"/> [1] (the last
    /// index when rounding leaves the total below the draw).
    /// </summary>
    internal static int RouletteIndex(Tensor<T> cumulative, Tensor<T> u)
    {
        var engine = AiDotNetEngine.Current;
        int m = cumulative.Shape[0];
        int below = engine.TensorCountNonzero(engine.TensorLessThan(cumulative, engine.TensorBroadcastTo(u, new[] { m })));
        return Math.Min(below, m - 1);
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
            throw new InvalidOperationException("ArtificialBeeColony has not been fitted.");

        if (Engine.GetType() == typeof(CpuEngine)
            && !GraphMode.IsActive
            && GradientTape<T>.Current is null
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            return SelectColumnsCpuFast(data, _selectedIndices);
        }

        return PreprocessingTensorOps.SelectColumns(data, _selectedIndices);
    }

    private void FitCpuFast(Matrix<T> data, Vector<T> target, int p, int nFood, int targetCount)
    {
        int n = data.Rows;
        var random = _randomState.HasValue
            ? RandomHelper.CreateSeededRandom(_randomState.Value)
            : RandomHelper.CreateSecureRandom();

        double[] correlations = ArrayPool<double>.Shared.Rent(p);
        double[] foodSources = ArrayPool<double>.Shared.Rent(nFood * p);
        double[] fitness = ArrayPool<double>.Shared.Rent(nFood);
        double[] cumulative = ArrayPool<double>.Shared.Rent(nFood);
        double[] bestSolution = ArrayPool<double>.Shared.Rent(p);
        int[] trials = ArrayPool<int>.Shared.Rent(nFood);
        try
        {
            ComputeAbsTargetCorrelationsCpuFast(data, target, n, p, correlations);

            int total = nFood * p;
            for (int i = 0; i < total; i++)
                foodSources[i] = random.NextDouble();

            Array.Clear(trials, 0, nFood);

            int bestIdx = 0;
            for (int i = 0; i < nFood; i++)
            {
                double f = EvaluateThresholdFitness(foodSources, i * p, p, correlations, targetCount, 0.1);
                fitness[i] = f;
                if (f > fitness[bestIdx]) bestIdx = i;
            }

            double bestFitness = fitness[bestIdx];
            Array.Copy(foodSources, bestIdx * p, bestSolution, 0, p);

            for (int iter = 0; iter < _maxIterations; iter++)
            {
                // Employed bees phase
                for (int i = 0; i < nFood; i++)
                    ExploitSourceCpuFast(i, foodSources, fitness, trials, correlations, nFood, p, targetCount, random);

                // Onlooker bees phase
                double fitSum = 0.0;
                for (int i = 0; i < nFood; i++)
                {
                    double cost = -fitness[i];
                    double abcFit = cost < 0.0 ? 1.0 + Math.Abs(cost) : 1.0 / (1.0 + cost);
                    cumulative[i] = abcFit;
                    fitSum += abcFit;
                }

                double invFitSum = fitSum > 0.0 ? 1.0 / fitSum : 0.0;
                double running = 0.0;
                for (int i = 0; i < nFood; i++)
                {
                    running += cumulative[i] * invFitSum;
                    cumulative[i] = running;
                }

                for (int t = 0; t < nFood; t++)
                {
                    double u = random.NextDouble();
                    int below = 0;
                    for (int k = 0; k < nFood; k++)
                    {
                        if (cumulative[k] < u)
                            below++;
                    }
                    int selected = Math.Min(below, nFood - 1);
                    ExploitSourceCpuFast(selected, foodSources, fitness, trials, correlations, nFood, p, targetCount, random);
                }

                // Memorize best source
                int cycleBest = 0;
                for (int i = 1; i < nFood; i++)
                {
                    if (fitness[i] > fitness[cycleBest])
                        cycleBest = i;
                }

                if (fitness[cycleBest] > bestFitness)
                {
                    bestFitness = fitness[cycleBest];
                    Array.Copy(foodSources, cycleBest * p, bestSolution, 0, p);
                }

                // Scout bee phase
                int exhausted = 0;
                for (int i = 1; i < nFood; i++)
                {
                    if (trials[i] > trials[exhausted])
                        exhausted = i;
                }

                if (trials[exhausted] >= _limit)
                {
                    int exOff = exhausted * p;
                    for (int j = 0; j < p; j++)
                        foodSources[exOff + j] = random.NextDouble();

                    double scoutFit = EvaluateThresholdFitness(foodSources, exOff, p, correlations, targetCount, 0.1);
                    fitness[exhausted] = scoutFit;
                    trials[exhausted] = 0;
                    if (scoutFit > bestFitness)
                    {
                        bestFitness = scoutFit;
                        Array.Copy(foodSources, exOff, bestSolution, 0, p);
                    }
                }
            }

            var scoreVec = new Vector<T>(p);
            var scoreSpan = scoreVec.AsWritableSpan();
            if (typeof(T) == typeof(double))
            {
                ref double sRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(scoreSpan));
                for (int j = 0; j < p; j++)
                    Unsafe.Add(ref sRef, j) = bestSolution[j];
            }
            else
            {
                ref float sRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(scoreSpan));
                for (int j = 0; j < p; j++)
                    Unsafe.Add(ref sRef, j) = (float)bestSolution[j];
            }
            _featureScores = scoreVec;

            int numToSelect = Math.Min(_nFeaturesToSelect, p);
            int[] order = new int[p];
            for (int j = 0; j < p; j++)
                order[j] = j;
            Array.Sort(order, (a, b) =>
            {
                int cmp = bestSolution[b].CompareTo(bestSolution[a]);
                return cmp != 0 ? cmp : a.CompareTo(b);
            });

            var selectedIdx = new int[numToSelect];
            Array.Copy(order, selectedIdx, numToSelect);
            Array.Sort(selectedIdx);
            _selectedIndices = selectedIdx;
            IsFitted = true;
        }
        finally
        {
            ArrayPool<double>.Shared.Return(correlations);
            ArrayPool<double>.Shared.Return(foodSources);
            ArrayPool<double>.Shared.Return(fitness);
            ArrayPool<double>.Shared.Return(cumulative);
            ArrayPool<double>.Shared.Return(bestSolution);
            ArrayPool<int>.Shared.Return(trials);
        }
    }

    private static void ExploitSourceCpuFast(
        int i, double[] foodSources, double[] fitness, int[] trials, double[] correlations,
        int nFood, int p, int targetCount, Random random)
    {
        int dimension = random.Next(p);
        int partner = random.Next(nFood);
        while (partner == i)
            partner = random.Next(nFood);
        double phi = 2.0 * random.NextDouble() - 1.0;

        int rowI = i * p;
        double oldVal = foodSources[rowI + dimension];
        double partnerVal = foodSources[partner * p + dimension];
        double moved = oldVal + phi * (oldVal - partnerVal);
        if (moved < 0.0) moved = 0.0;
        else if (moved > 1.0) moved = 1.0;

        foodSources[rowI + dimension] = moved;
        double candFit = EvaluateThresholdFitness(foodSources, rowI, p, correlations, targetCount, 0.1);
        if (candFit > fitness[i])
        {
            fitness[i] = candFit;
            trials[i] = 0;
        }
        else
        {
            foodSources[rowI + dimension] = oldVal;
            trials[i]++;
        }
    }

    private static double EvaluateThresholdFitness(
        double[] foodSources, int rowOff, int p, double[] correlations, int targetCount, double penalty)
    {
        int count = 0;
        double sum = 0.0;
        for (int j = 0; j < p; j++)
        {
            if (foodSources[rowOff + j] > 0.5)
            {
                count++;
                sum += correlations[j];
            }
        }

        if (count == 0)
            return 0.0;

        return sum / count - Math.Abs(count - targetCount) * penalty;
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
        throw new NotSupportedException("ArtificialBeeColony does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("ArtificialBeeColony has not been fitted.");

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
