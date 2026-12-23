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
/// Differential Evolution for feature selection.
/// </summary>
/// <remarks>
/// <para>
/// Differential Evolution (DE) is an evolutionary optimization algorithm that uses
/// mutation based on the difference between population members. For feature selection,
/// real-valued vectors are converted to binary feature masks using thresholding.
/// </para>
/// <para><b>For Beginners:</b> DE evolves a population of candidate solutions. To create
/// new solutions, it takes differences between existing ones and adds them to others.
/// This creates mutations that explore the search space efficiently. For feature selection,
/// these continuous values are converted to yes/no decisions about each feature.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type for calculations.</typeparam>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class DifferentialEvolutionFS<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, ISupervisedFeatureSelector<T>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;
    private readonly int _populationSize;
    private readonly int _nGenerations;
    private readonly double _mutationFactor; // F
    private readonly double _crossoverRate; // CR
    private readonly Func<Matrix<T>, Vector<T>, int[], T>? _scorer;
    private readonly int? _randomState;

    private Vector<T>? _featureScores;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    /// <inheritdoc />
    public int NFeaturesToSelect => _nFeaturesToSelect;
    public double MutationFactor => _mutationFactor;
    public double CrossoverRate => _crossoverRate;
    public Vector<T>? FeatureScores => _featureScores;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public DifferentialEvolutionFS(
        int nFeaturesToSelect = 10,
        int populationSize = 50,
        int nGenerations = 100,
        double mutationFactor = 0.8,
        double crossoverRate = 0.7,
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
        _mutationFactor = mutationFactor;
        _crossoverRate = crossoverRate;
        _scorer = scorer;
        _randomState = randomState;
    }

    /// <inheritdoc />
    protected override void FitCore(Matrix<T> data)
    {
        throw new InvalidOperationException(
            "DifferentialEvolutionFS requires target values. Use Fit(Matrix<T> data, Vector<T> target) instead.");
    }

    /// <inheritdoc />
    public void Fit(Matrix<T> data, Vector<T> target)
    {
        if (data.Rows != target.Length)
            throw new ArgumentException("Target length must match rows in data.");

        _nInputFeatures = data.Columns;
        int p = data.Columns;

        if (Engine.GetType() == typeof(CpuEngine) && !GraphMode.IsActive && GradientTape<T>.Current is null
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)) && _scorer is null && data.Rows > 0 && p > 0)
        {
            FitCpuFast(data, target, data.Rows, p);
            return;
        }

        var random = _randomState.HasValue
            ? RandomHelper.CreateSeededRandom(_randomState.Value)
            : RandomHelper.CreateSecureRandom();

        var scorer = _scorer ?? DefaultScorer;

        // Initialize population with random real-valued vectors in [0, 1), drawn from the selector's generator
        // in master's order
        var population = new Tensor<T>[_populationSize];
        var fitness = new T[_populationSize];

        for (int i = 0; i < _populationSize; i++)
        {
            population[i] = WrapperScoringOps.Draws<T>(random, p);
            fitness[i] = EvaluateVector(data, target, population[i], p, scorer);
        }

        int bestIdx = PreprocessingTensorOps.FirstArgMax(new Tensor<T>(fitness, new[] { _populationSize }));
        T bestFitness = fitness[bestIdx];
        T mutationFactor = NumOps.FromDouble(_mutationFactor);
        T zero = NumOps.Zero;
        T one = NumOps.One;

        // DE evolution
        for (int gen = 0; gen < _nGenerations; gen++)
        {
            for (int i = 0; i < _populationSize; i++)
            {
                // Select three random individuals different from i
                var candidates = Enumerable.Range(0, _populationSize)
                    .Where(x => x != i)
                    .OrderBy(_ => random.Next())
                    .Take(3)
                    .ToArray();

                int r1 = candidates[0];
                int r2 = candidates[1];
                int r3 = candidates[2];

                // Mutation: v = r1 + F * (r2 - r3), clipped to [0, 1]
                var mutant = Engine.TensorClamp(Engine.TensorAdd(population[r1],
                    Engine.TensorMultiplyScalar(Engine.TensorSubtract(population[r2], population[r3]), mutationFactor)), zero, one);

                // Crossover: each dimension comes from the mutant with probability CR, and dimension jRand always does
                int jRand = random.Next(p); // Ensure at least one dimension from mutant
                var fromMutant = new List<int>();
                for (int j = 0; j < p; j++)
                {
                    if (random.NextDouble() < _crossoverRate || j == jRand)
                        fromMutant.Add(j);
                }

                var trial = Engine.TensorWhere(WrapperScoringOps.Membership<T>(fromMutant.ToArray(), p), mutant, population[i]);

                // Selection
                T trialFitness = EvaluateVector(data, target, trial, p, scorer);
                if (WrapperScoringOps.IsAtLeast(trialFitness, fitness[i]))
                {
                    population[i] = trial;
                    fitness[i] = trialFitness;

                    if (WrapperScoringOps.IsAbove(trialFitness, bestFitness))
                    {
                        bestFitness = trialFitness;
                        bestIdx = i;
                    }
                }
            }
        }

        // Extract best solution
        var best = population[bestIdx];
        _featureScores = best.ToVector();

        // Convert to binary selection
        int numToSelect = Math.Min(_nFeaturesToSelect, p);
        _selectedIndices = PreprocessingTensorOps.TopKIndicesSorted(best, numToSelect);

        IsFitted = true;
    }

    private void FitCpuFast(Matrix<T> data, Vector<T> target, int n, int p)
    {
        bool isDouble = typeof(T) == typeof(double);
        var random = _randomState.HasValue
            ? RandomHelper.CreateSeededRandom(_randomState.Value)
            : RandomHelper.CreateSecureRandom();

        int popSize = _populationSize;
        int numToSelect = Math.Min(_nFeaturesToSelect, p);

        var absCorr = ArrayPool<double>.Shared.Rent(p);
        var pop = ArrayPool<double>.Shared.Rent(popSize * p);
        var fitness = ArrayPool<double>.Shared.Rent(popSize);
        var trial = ArrayPool<double>.Shared.Rent(p);
        var candIdx = ArrayPool<int>.Shared.Rent(Math.Max(popSize - 1, 1));
        var candKeys = ArrayPool<int>.Shared.Rent(Math.Max(popSize - 1, 1));
        var idxBuf = ArrayPool<int>.Shared.Rent(p);
        try
        {
            var dataSpan = data.AsSpan();
            var targetSpan = target.AsSpan();
            double invN = 1.0 / n;

            if (isDouble)
            {
                ref double ySpan = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(targetSpan));
                double yMean = 0.0;
                for (int i = 0; i < n; i++) yMean += Unsafe.Add(ref ySpan, i);
                yMean *= invN;
                double syy = 0.0;
                for (int i = 0; i < n; i++) { double dy = Unsafe.Add(ref ySpan, i) - yMean; syy += dy * dy; }
                ref double dSpan = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dataSpan));
                for (int j = 0; j < p; j++)
                {
                    double xMean = 0.0;
                    for (int i = 0; i < n; i++) xMean += Unsafe.Add(ref dSpan, i * p + j);
                    xMean *= invN;
                    double sxx = 0.0, sxy = 0.0;
                    for (int i = 0; i < n; i++)
                    {
                        double dx = Unsafe.Add(ref dSpan, i * p + j) - xMean;
                        double dy = Unsafe.Add(ref ySpan, i) - yMean;
                        sxx += dx * dx;
                        sxy += dx * dy;
                    }
                    absCorr[j] = (sxx > 1e-10 && syy > 1e-10) ? Math.Abs(sxy / Math.Sqrt(sxx * syy)) : 0.0;
                }
            }
            else
            {
                ref float ySpan = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(targetSpan));
                double yMean = 0.0;
                for (int i = 0; i < n; i++) yMean += Unsafe.Add(ref ySpan, i);
                yMean *= invN;
                double syy = 0.0;
                for (int i = 0; i < n; i++) { double dy = Unsafe.Add(ref ySpan, i) - yMean; syy += dy * dy; }
                ref float dSpan = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dataSpan));
                for (int j = 0; j < p; j++)
                {
                    double xMean = 0.0;
                    for (int i = 0; i < n; i++) xMean += Unsafe.Add(ref dSpan, i * p + j);
                    xMean *= invN;
                    double sxx = 0.0, sxy = 0.0;
                    for (int i = 0; i < n; i++)
                    {
                        double dx = Unsafe.Add(ref dSpan, i * p + j) - xMean;
                        double dy = Unsafe.Add(ref ySpan, i) - yMean;
                        sxx += dx * dx;
                        sxy += dx * dy;
                    }
                    absCorr[j] = (sxx > 1e-10 && syy > 1e-10) ? Math.Abs(sxy / Math.Sqrt(sxx * syy)) : 0.0;
                }
            }

            // Initialize population in exact RNG order
            for (int i = 0; i < popSize; i++)
            {
                int off = i * p;
                if (isDouble)
                {
                    for (int j = 0; j < p; j++) pop[off + j] = random.NextDouble();
                }
                else
                {
                    for (int j = 0; j < p; j++) pop[off + j] = (float)random.NextDouble();
                }
                fitness[i] = EvaluateVectorCpu(pop, off, p, numToSelect, absCorr, idxBuf);
            }

            int bestIdx = 0;
            double bestFitness = fitness[0];
            for (int i = 1; i < popSize; i++)
            {
                if (fitness[i] > bestFitness)
                {
                    bestFitness = fitness[i];
                    bestIdx = i;
                }
            }

            double fFactor = isDouble ? _mutationFactor : (float)_mutationFactor;
            double cr = _crossoverRate;
            int candCount = popSize - 1;

            for (int gen = 0; gen < _nGenerations; gen++)
            {
                for (int i = 0; i < popSize; i++)
                {
                    // Exact match to Enumerable.Range(0, popSize).Where(x => x != i).OrderBy(_ => random.Next()).Take(3)
                    int pos = 0;
                    for (int x = 0; x < popSize; x++)
                    {
                        if (x == i) continue;
                        candIdx[pos] = x;
                        candKeys[pos] = random.Next();
                        pos++;
                    }
                    // Find 3 smallest (candKeys, original order)
                    for (int s = 0; s < 3; s++)
                    {
                        int minP = s;
                        for (int c = s + 1; c < candCount; c++)
                        {
                            if (candKeys[c] < candKeys[minP] || (candKeys[c] == candKeys[minP] && candIdx[c] < candIdx[minP]))
                                minP = c;
                        }
                        if (minP != s)
                        {
                            int tk = candKeys[s]; candKeys[s] = candKeys[minP]; candKeys[minP] = tk;
                            int ti = candIdx[s]; candIdx[s] = candIdx[minP]; candIdx[minP] = ti;
                        }
                    }

                    int off1 = candIdx[0] * p;
                    int off2 = candIdx[1] * p;
                    int off3 = candIdx[2] * p;
                    int offI = i * p;

                    int jRand = random.Next(p);
                    for (int j = 0; j < p; j++)
                    {
                        bool useMutant = random.NextDouble() < cr || j == jRand;
                        if (useMutant)
                        {
                            double val = pop[off1 + j] + fFactor * (pop[off2 + j] - pop[off3 + j]);
                            if (val < 0.0) val = 0.0;
                            else if (val > 1.0) val = 1.0;
                            trial[j] = isDouble ? val : (float)val;
                        }
                        else
                        {
                            trial[j] = pop[offI + j];
                        }
                    }

                    double trialFit = EvaluateVectorCpu(trial, 0, p, numToSelect, absCorr, idxBuf);
                    if (trialFit >= fitness[i])
                    {
                        Array.Copy(trial, 0, pop, offI, p);
                        fitness[i] = trialFit;
                        if (trialFit > bestFitness)
                        {
                            bestFitness = trialFit;
                            bestIdx = i;
                        }
                    }
                }
            }

            int bestOff = bestIdx * p;
            var scoreVec = new Vector<T>(p);
            var svSpan = scoreVec.AsWritableSpan();
            if (isDouble)
            {
                ref double svD = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(svSpan));
                for (int j = 0; j < p; j++) Unsafe.Add(ref svD, j) = pop[bestOff + j];
            }
            else
            {
                ref float svF = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(svSpan));
                for (int j = 0; j < p; j++) Unsafe.Add(ref svF, j) = (float)pop[bestOff + j];
            }
            _featureScores = scoreVec;

            for (int j = 0; j < p; j++) idxBuf[j] = j;
            Array.Sort(idxBuf, 0, p, Comparer<int>.Create((a, b) =>
            {
                int cmp = pop[bestOff + b].CompareTo(pop[bestOff + a]);
                return cmp != 0 ? cmp : a.CompareTo(b);
            }));
            var selected = new int[numToSelect];
            Array.Copy(idxBuf, 0, selected, 0, numToSelect);
            Array.Sort(selected);
            _selectedIndices = selected;
            IsFitted = true;
        }
        finally
        {
            ArrayPool<double>.Shared.Return(absCorr);
            ArrayPool<double>.Shared.Return(pop);
            ArrayPool<double>.Shared.Return(fitness);
            ArrayPool<double>.Shared.Return(trial);
            ArrayPool<int>.Shared.Return(candIdx);
            ArrayPool<int>.Shared.Return(candKeys);
            ArrayPool<int>.Shared.Return(idxBuf);
        }
    }

    private static double EvaluateVectorCpu(double[] vec, int offset, int p, int numToSelect, double[] absCorr, int[] idxBuf)
    {
        double sum = 0.0;
        int count = 0;
        for (int j = 0; j < p; j++)
        {
            if (vec[offset + j] > 0.5)
            {
                sum += absCorr[j];
                count++;
            }
        }
        if (count > 0)
            return sum / count;

        for (int j = 0; j < p; j++) idxBuf[j] = j;
        for (int s = 0; s < numToSelect; s++)
        {
            int bestP = s;
            int bestI = idxBuf[s];
            double bestV = vec[offset + bestI];
            for (int j = s + 1; j < p; j++)
            {
                int ci = idxBuf[j];
                double cv = vec[offset + ci];
                if (cv > bestV || (cv == bestV && ci < bestI))
                {
                    bestP = j;
                    bestI = ci;
                    bestV = cv;
                }
            }
            if (bestP != s)
            {
                idxBuf[bestP] = idxBuf[s];
                idxBuf[s] = bestI;
            }
            sum += absCorr[bestI];
        }
        return numToSelect > 0 ? sum / numToSelect : double.NegativeInfinity;
    }

    private T EvaluateVector(Matrix<T> data, Vector<T> target, Tensor<T> vector,
        int p, Func<Matrix<T>, Vector<T>, int[], T> scorer)
    {
        // Select features with value > 0.5 (or top k if fewer)
        var selected = PreprocessingTensorOps.MaskPositions(Engine.TensorGreaterThan(vector, NumOps.FromDouble(0.5)));

        // If too few, add the highest scoring ones (by decreasing value, the lowest index first among ties)
        if (selected.Length == 0)
        {
            selected = PreprocessingTensorOps.StableOrder(vector, descending: true)
                .Take(Math.Min(_nFeaturesToSelect, p))
                .ToArray();
        }

        return scorer(data, target, selected);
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
            throw new InvalidOperationException("DifferentialEvolutionFS has not been fitted.");

        if (Engine.GetType() == typeof(CpuEngine) && !GraphMode.IsActive && GradientTape<T>.Current is null
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            int n = data.Rows;
            int p = data.Columns;
            int k = _selectedIndices.Length;
            foreach (int index in _selectedIndices)
            {
                if ((uint)index >= (uint)p)
                    throw new ArgumentOutOfRangeException(
                        nameof(data), "A selected column is outside the input matrix.");
            }
            var result = new Matrix<T>(n, k);
            var src = data.AsSpan();
            var dst = result.AsWritableSpan();
            for (int i = 0; i < n; i++)
            {
                int sRow = i * p;
                int dRow = i * k;
                for (int j = 0; j < k; j++)
                    dst[dRow + j] = src[sRow + _selectedIndices[j]];
            }
            return result;
        }

        return PreprocessingTensorOps.SelectColumns(data, _selectedIndices);
    }

    /// <inheritdoc />
    protected override Matrix<T> InverseTransformCore(Matrix<T> data)
    {
        throw new NotSupportedException("DifferentialEvolutionFS does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("DifferentialEvolutionFS has not been fitted.");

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
