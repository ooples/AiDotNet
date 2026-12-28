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

namespace AiDotNet.Preprocessing.FeatureSelection.Wrapper;

/// <summary>
/// Genetic Algorithm for feature selection.
/// </summary>
/// <remarks>
/// <para>
/// Genetic Algorithms (GA) evolve a population of candidate feature subsets using
/// biological-inspired operators: selection, crossover, and mutation. Better solutions
/// are more likely to survive and produce offspring, gradually improving the population.
/// </para>
/// <para><b>For Beginners:</b> Think of it as natural selection for features. Each
/// individual is a binary string (1=include feature, 0=exclude). The fittest individuals
/// (best feature subsets) "breed" to create new solutions. Over generations, the
/// population evolves toward better feature combinations.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type for calculations.</typeparam>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class GeneticAlgorithmFS<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, ISupervisedFeatureSelector<T>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;
    private readonly int _populationSize;
    private readonly int _nGenerations;
    private readonly double _crossoverRate;
    private readonly double _mutationRate;
    private readonly int _eliteSize;
    private readonly Func<Matrix<T>, Vector<T>, int[], T>? _scorer;
    private readonly int? _randomState;

    private Vector<T>? _featureScores;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    /// <inheritdoc />
    public int NFeaturesToSelect => _nFeaturesToSelect;
    public double CrossoverRate => _crossoverRate;
    public double MutationRate => _mutationRate;
    public Vector<T>? FeatureScores => _featureScores;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public GeneticAlgorithmFS(
        int nFeaturesToSelect = 10,
        int populationSize = 50,
        int nGenerations = 100,
        double crossoverRate = 0.8,
        double mutationRate = 0.1,
        int eliteSize = 2,
        Func<Matrix<T>, Vector<T>, int[], T>? scorer = null,
        int? randomState = null,
        int[]? columnIndices = null)
        : base(columnIndices)
    {
        if (nFeaturesToSelect < 1)
            throw new ArgumentException("Number of features must be at least 1.", nameof(nFeaturesToSelect));

        _nFeaturesToSelect = nFeaturesToSelect;
        _populationSize = populationSize;
        _nGenerations = nGenerations;
        _crossoverRate = crossoverRate;
        _mutationRate = mutationRate;
        _eliteSize = eliteSize;
        _scorer = scorer;
        _randomState = randomState;
    }

    /// <inheritdoc />
    protected override void FitCore(Matrix<T> data)
    {
        throw new InvalidOperationException(
            "GeneticAlgorithmFS requires target values. Use Fit(Matrix<T> data, Vector<T> target) instead.");
    }

    /// <inheritdoc />
    public void Fit(Matrix<T> data, Vector<T> target)
    {
        if (data.Rows != target.Length)
            throw new ArgumentException("Target length must match rows in data.");

        int p = data.Columns;

        if (_scorer is null
            && data.Rows > 0 && p > 0
            && Engine.GetType() == typeof(CpuEngine)
            && !GraphMode.IsActive
            && GradientTape<T>.Current is null
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            FitCpuFast(data, target, p);
            return;
        }

        var random = _randomState.HasValue
            ? RandomHelper.CreateSeededRandom(_randomState.Value)
            : RandomHelper.CreateSecureRandom();

        var scorer = _scorer ?? DefaultScorer;
        int numToSelect = Math.Min(_nFeaturesToSelect, p);

        // Initialize population with random binary chromosomes
        var population = new bool[_populationSize][];
        var fitness = new T[_populationSize];

        for (int i = 0; i < _populationSize; i++)
        {
            BuildCancellation.ThrowIfRequested();
            population[i] = new bool[p];
            // Initialize with approximately _nFeaturesToSelect features
            var indices = Enumerable.Range(0, p)
                .OrderBy(_ => random.Next())
                .Take(numToSelect)
                .ToList();
            foreach (int idx in indices)
                population[i][idx] = true;

            fitness[i] = EvaluateChromosome(data, target, population[i], scorer);
        }

        // Evolution loop
        for (int gen = 0; gen < _nGenerations; gen++)
        {
            BuildCancellation.ThrowIfRequested();
            // Sort by fitness (descending)
            var sortedIndices = PreprocessingTensorOps.StableOrder(
                new Tensor<T>(fitness, new[] { _populationSize }), descending: true);

            var newPopulation = new bool[_populationSize][];
            var newFitness = new T[_populationSize];

            // Elitism: copy best individuals
            for (int i = 0; i < _eliteSize && i < _populationSize; i++)
            {
                newPopulation[i] = (bool[])population[sortedIndices[i]].Clone();
                newFitness[i] = fitness[sortedIndices[i]];
            }

            // Fill rest of population with offspring
            for (int i = _eliteSize; i < _populationSize; i++)
            {
                BuildCancellation.ThrowIfRequested();
                // Tournament selection for parents
                int parent1 = TournamentSelection(fitness, random);
                int parent2 = TournamentSelection(fitness, random);

                bool[] offspring;
                if (random.NextDouble() < _crossoverRate)
                    offspring = Crossover(population[parent1], population[parent2], random);
                else
                    offspring = (bool[])population[parent1].Clone();

                // Mutation
                Mutate(offspring, random);

                // Ensure at least one feature is selected
                if (!offspring.Any(x => x))
                    offspring[random.Next(p)] = true;

                newPopulation[i] = offspring;
                newFitness[i] = EvaluateChromosome(data, target, offspring, scorer);
            }

            population = newPopulation;
            fitness = newFitness;
        }

        // Find best solution (the first best)
        var fitnessTensor = new Tensor<T>(fitness, new[] { _populationSize });
        int bestIdx = PreprocessingTensorOps.FirstArgMax(fitnessTensor);

        // Compute feature frequency scores: the summed fitness of the chromosomes that select each feature
        var featureScores = WrapperScoringOps.ScoreSums(
            population.Select(WrapperScoringOps.Positions).ToList(), fitnessTensor, p);
        BuildCancellation.ThrowIfRequested();
        _nInputFeatures = p;
        _featureScores = featureScores.ToVector();

        // Select from best chromosome, respecting _nFeaturesToSelect
        var bestChrom = population[bestIdx];
        var selectedFromBest = new List<int>();
        for (int j = 0; j < p; j++)
        {
            if (bestChrom[j])
                selectedFromBest.Add(j);
        }

        // If too many, take top by feature score
        if (selectedFromBest.Count > numToSelect)
        {
            var candidates = selectedFromBest.ToArray();
            _selectedIndices = PreprocessingTensorOps.TopKIndicesSorted(
                WrapperScoringOps.Gather(featureScores, candidates), numToSelect)
                .Select(position => candidates[position])
                .OrderBy(x => x)
                .ToArray();
        }
        else
        {
            _selectedIndices = [.. selectedFromBest.OrderBy(x => x)];
        }

        IsFitted = true;
    }

    private int TournamentSelection(T[] fitness, Random random, int tournamentSize = 3)
    {
        int best = random.Next(_populationSize);
        for (int i = 1; i < tournamentSize; i++)
        {
            int competitor = random.Next(_populationSize);
            if (WrapperScoringOps.IsAbove(fitness[competitor], fitness[best]))
                best = competitor;
        }
        return best;
    }

    private bool[] Crossover(bool[] parent1, bool[] parent2, Random random)
    {
        int p = parent1.Length;
        var offspring = new bool[p];

        // Two-point crossover
        int point1 = random.Next(p);
        int point2 = random.Next(p);
        if (point1 > point2)
            (point1, point2) = (point2, point1);

        for (int j = 0; j < p; j++)
        {
            if (j >= point1 && j <= point2)
                offspring[j] = parent2[j];
            else
                offspring[j] = parent1[j];
        }

        return offspring;
    }

    private void Mutate(bool[] chromosome, Random random)
    {
        for (int j = 0; j < chromosome.Length; j++)
        {
            if (random.NextDouble() < _mutationRate)
                chromosome[j] = !chromosome[j];
        }
    }

    private T EvaluateChromosome(Matrix<T> data, Vector<T> target, bool[] chromosome,
        Func<Matrix<T>, Vector<T>, int[], T> scorer)
    {
        var selected = new List<int>();
        for (int j = 0; j < chromosome.Length; j++)
        {
            if (chromosome[j])
                selected.Add(j);
        }

        if (selected.Count == 0)
            return NumOps.FromDouble(double.NegativeInfinity);

        return scorer(data, target, [.. selected]);
    }

    private T DefaultScorer(Matrix<T> data, Vector<T> target, int[] featureIndices)
    {
        if (featureIndices.Length == 0)
            return NumOps.FromDouble(double.NegativeInfinity);

        // Correlation-based score: mean |Pearson r| with the target
        return WrapperScoringOps.MeanAbsTargetCorrelation(data, target, featureIndices);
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
            throw new InvalidOperationException("GeneticAlgorithmFS has not been fitted.");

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
        int numToSelect = Math.Min(_nFeaturesToSelect, p);
        var random = _randomState.HasValue
            ? RandomHelper.CreateSeededRandom(_randomState.Value)
            : RandomHelper.CreateSecureRandom();

        double[] corr = ArrayPool<double>.Shared.Rent(p);
        byte[] population = ArrayPool<byte>.Shared.Rent(pop * p);
        byte[] nextPopulation = ArrayPool<byte>.Shared.Rent(pop * p);
        double[] fitness = ArrayPool<double>.Shared.Rent(pop);
        double[] nextFitness = ArrayPool<double>.Shared.Rent(pop);
        int[] popOrder = ArrayPool<int>.Shared.Rent(pop);
        int[] randKeys = ArrayPool<int>.Shared.Rent(p);
        int[] featIdx = ArrayPool<int>.Shared.Rent(p);
        double[] featureScores = ArrayPool<double>.Shared.Rent(p);
        try
        {
            ComputeAbsTargetCorrelationsCpuFast(data, target, n, p, corr);

            for (int i = 0; i < pop; i++)
            {
                BuildCancellation.ThrowIfRequested();
                int rowOff = i * p;
                Array.Clear(population, rowOff, p);
                for (int j = 0; j < p; j++) { randKeys[j] = random.Next(); featIdx[j] = j; }
                Array.Sort(featIdx, 0, p, Comparer<int>.Create((a, b) =>
                {
                    int cmp = randKeys[a].CompareTo(randKeys[b]);
                    return cmp != 0 ? cmp : a.CompareTo(b);
                }));
                double sum = 0.0;
                for (int k = 0; k < numToSelect; k++)
                {
                    int idx = featIdx[k];
                    population[rowOff + idx] = 1;
                    sum += corr[idx];
                }
                fitness[i] = numToSelect > 0 ? sum / numToSelect : double.NegativeInfinity;
            }

            int eliteCount = Math.Min(_eliteSize, pop);
            for (int gen = 0; gen < _nGenerations; gen++)
            {
                BuildCancellation.ThrowIfRequested();
                for (int i = 0; i < pop; i++) popOrder[i] = i;
                Array.Sort(popOrder, 0, pop, Comparer<int>.Create((a, b) =>
                {
                    int cmp = fitness[b].CompareTo(fitness[a]);
                    return cmp != 0 ? cmp : a.CompareTo(b);
                }));

                for (int i = 0; i < eliteCount; i++)
                {
                    int src = popOrder[i];
                    Buffer.BlockCopy(population, src * p, nextPopulation, i * p, p);
                    nextFitness[i] = fitness[src];
                }

                for (int i = eliteCount; i < pop; i++)
                {
                    BuildCancellation.ThrowIfRequested();
                    int p1 = TournamentSelectionCpuFast(fitness, pop, random);
                    int p2 = TournamentSelectionCpuFast(fitness, pop, random);
                    int dstOff = i * p;
                    int p1Off = p1 * p;

                    if (random.NextDouble() < _crossoverRate)
                    {
                        int pt1 = random.Next(p);
                        int pt2 = random.Next(p);
                        if (pt1 > pt2) (pt1, pt2) = (pt2, pt1);
                        int p2Off = p2 * p;
                        for (int j = 0; j < p; j++)
                            nextPopulation[dstOff + j] = (j >= pt1 && j <= pt2) ? population[p2Off + j] : population[p1Off + j];
                    }
                    else
                    {
                        Buffer.BlockCopy(population, p1Off, nextPopulation, dstOff, p);
                    }

                    int ones = 0;
                    double sum = 0.0;
                    for (int j = 0; j < p; j++)
                    {
                        if (random.NextDouble() < _mutationRate)
                            nextPopulation[dstOff + j] = (byte)(1 - nextPopulation[dstOff + j]);
                        if (nextPopulation[dstOff + j] != 0)
                        {
                            ones++;
                            sum += corr[j];
                        }
                    }

                    if (ones == 0)
                    {
                        int rIdx = random.Next(p);
                        nextPopulation[dstOff + rIdx] = 1;
                        ones = 1;
                        sum = corr[rIdx];
                    }

                    nextFitness[i] = sum / ones;
                }

                Buffer.BlockCopy(nextPopulation, 0, population, 0, pop * p);
                Array.Copy(nextFitness, fitness, pop);
            }

            int bestIdx = 0;
            for (int i = 1; i < pop; i++)
                if (fitness[i] > fitness[bestIdx]) bestIdx = i;

            Array.Clear(featureScores, 0, p);
            for (int i = 0; i < pop; i++)
            {
                BuildCancellation.ThrowIfRequested();
                double fi = fitness[i];
                int rowOff = i * p;
                for (int j = 0; j < p; j++)
                    if (population[rowOff + j] != 0) featureScores[j] += fi;
            }

            var scoreVec = new Vector<T>(p);
            var scoreSpan = scoreVec.AsWritableSpan();
            if (typeof(T) == typeof(double))
            {
                ref double sRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(scoreSpan));
                for (int j = 0; j < p; j++)
                    Unsafe.Add(ref sRef, j) = featureScores[j];
            }
            else
            {
                ref float sRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(scoreSpan));
                for (int j = 0; j < p; j++)
                    Unsafe.Add(ref sRef, j) = (float)featureScores[j];
            }
            BuildCancellation.ThrowIfRequested();
            _nInputFeatures = p;
            _featureScores = scoreVec;

            int bestOff = bestIdx * p;
            int selCount = 0;
            for (int j = 0; j < p; j++)
                if (population[bestOff + j] != 0) selCount++;

            if (selCount > numToSelect)
            {
                int[] cand = new int[selCount];
                int pos = 0;
                for (int j = 0; j < p; j++)
                    if (population[bestOff + j] != 0) cand[pos++] = j;
                Array.Sort(cand, (a, b) =>
                {
                    int cmp = featureScores[b].CompareTo(featureScores[a]);
                    return cmp != 0 ? cmp : a.CompareTo(b);
                });
                var selected = new int[numToSelect];
                Array.Copy(cand, selected, numToSelect);
                Array.Sort(selected);
                _selectedIndices = selected;
            }
            else
            {
                var selected = new int[selCount];
                int pos = 0;
                for (int j = 0; j < p; j++)
                    if (population[bestOff + j] != 0) selected[pos++] = j;
                _selectedIndices = selected;
            }

            IsFitted = true;
        }
        finally
        {
            ArrayPool<double>.Shared.Return(corr);
            ArrayPool<byte>.Shared.Return(population);
            ArrayPool<byte>.Shared.Return(nextPopulation);
            ArrayPool<double>.Shared.Return(fitness);
            ArrayPool<double>.Shared.Return(nextFitness);
            ArrayPool<int>.Shared.Return(popOrder);
            ArrayPool<int>.Shared.Return(randKeys);
            ArrayPool<int>.Shared.Return(featIdx);
            ArrayPool<double>.Shared.Return(featureScores);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static int TournamentSelectionCpuFast(double[] fitness, int pop, Random random)
    {
        int best = random.Next(pop);
        int c1 = random.Next(pop);
        if (fitness[c1] > fitness[best]) best = c1;
        int c2 = random.Next(pop);
        if (fitness[c2] > fitness[best]) best = c2;
        return best;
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
            for (int r = 0; r < n; r++) yMean += Unsafe.Add(ref tRef, r);
            yMean /= n;
            double yVar = 0.0, yMaxAbs = 0.0;
            for (int r = 0; r < n; r++)
            {
                double dy = Unsafe.Add(ref tRef, r) - yMean;
                yVar += dy * dy;
                double ady = Math.Abs(dy);
                if (ady > yMaxAbs) yMaxAbs = ady;
            }
            double yNormRaw = Math.Sqrt(yVar);
            if (!(yNormRaw > 0.0) || !(yMaxAbs > 0.0)) { Array.Clear(scores, 0, p); return; }
            double syyScaled = 0.0;
            for (int r = 0; r < n; r++)
            {
                double ys = (Unsafe.Add(ref tRef, r) - yMean) / yMaxAbs;
                syyScaled += ys * ys;
            }
            double yNormScaled = Math.Sqrt(syyScaled);
            if (!(yNormScaled > 0.0)) { Array.Clear(scores, 0, p); return; }

            for (int j = 0; j < p; j++)
            {
                double xMean = 0.0;
                for (int r = 0; r < n; r++) xMean += Unsafe.Add(ref dRef, r * p + j);
                xMean /= n;
                double xVar = 0.0, xMaxAbs = 0.0;
                for (int r = 0; r < n; r++)
                {
                    double dx = Unsafe.Add(ref dRef, r * p + j) - xMean;
                    xVar += dx * dx;
                    double adx = Math.Abs(dx);
                    if (adx > xMaxAbs) xMaxAbs = adx;
                }
                double xNormRaw = Math.Sqrt(xVar);
                if (!(xNormRaw * yNormRaw > 1e-10) || !(xMaxAbs > 0.0)) { scores[j] = 0.0; continue; }
                double sxxScaled = 0.0, sxyScaled = 0.0;
                for (int r = 0; r < n; r++)
                {
                    double xs = (Unsafe.Add(ref dRef, r * p + j) - xMean) / xMaxAbs;
                    double ys = (Unsafe.Add(ref tRef, r) - yMean) / yMaxAbs;
                    sxxScaled += xs * xs;
                    sxyScaled += xs * ys;
                }
                double denom = Math.Sqrt(sxxScaled) * yNormScaled;
                scores[j] = denom > 0.0 ? Math.Abs(sxyScaled / denom) : 0.0;
            }
        }
        else
        {
            ref float dRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dataSpan));
            ref float tRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(targetSpan));
            double yMean = 0.0;
            for (int r = 0; r < n; r++) yMean += Unsafe.Add(ref tRef, r);
            yMean /= n;
            double yVar = 0.0, yMaxAbs = 0.0;
            for (int r = 0; r < n; r++)
            {
                double dy = Unsafe.Add(ref tRef, r) - yMean;
                yVar += dy * dy;
                double ady = Math.Abs(dy);
                if (ady > yMaxAbs) yMaxAbs = ady;
            }
            double yNormRaw = Math.Sqrt(yVar);
            if (!(yNormRaw > 0.0) || !(yMaxAbs > 0.0)) { Array.Clear(scores, 0, p); return; }
            double syyScaled = 0.0;
            for (int r = 0; r < n; r++)
            {
                double ys = (Unsafe.Add(ref tRef, r) - yMean) / yMaxAbs;
                syyScaled += ys * ys;
            }
            double yNormScaled = Math.Sqrt(syyScaled);
            if (!(yNormScaled > 0.0)) { Array.Clear(scores, 0, p); return; }

            for (int j = 0; j < p; j++)
            {
                double xMean = 0.0;
                for (int r = 0; r < n; r++) xMean += Unsafe.Add(ref dRef, r * p + j);
                xMean /= n;
                double xVar = 0.0, xMaxAbs = 0.0;
                for (int r = 0; r < n; r++)
                {
                    double dx = Unsafe.Add(ref dRef, r * p + j) - xMean;
                    xVar += dx * dx;
                    double adx = Math.Abs(dx);
                    if (adx > xMaxAbs) xMaxAbs = adx;
                }
                double xNormRaw = Math.Sqrt(xVar);
                if (!(xNormRaw * yNormRaw > 1e-10) || !(xMaxAbs > 0.0)) { scores[j] = 0.0; continue; }
                double sxxScaled = 0.0, sxyScaled = 0.0;
                for (int r = 0; r < n; r++)
                {
                    double xs = (Unsafe.Add(ref dRef, r * p + j) - xMean) / xMaxAbs;
                    double ys = (Unsafe.Add(ref tRef, r) - yMean) / yMaxAbs;
                    sxxScaled += xs * xs;
                    sxyScaled += xs * ys;
                }
                double denom = Math.Sqrt(sxxScaled) * yNormScaled;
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
        throw new NotSupportedException("GeneticAlgorithmFS does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("GeneticAlgorithmFS has not been fitted.");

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
