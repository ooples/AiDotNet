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

namespace AiDotNet.Preprocessing.FeatureSelection.Genetic;

/// <summary>
/// Differential Evolution based Feature Selection.
/// </summary>
/// <remarks>
/// <para>
/// Uses differential evolution algorithm to optimize feature subsets by combining
/// differences between population members to explore the solution space.
/// </para>
/// <para><b>For Beginners:</b> Differential evolution creates new solutions by taking
/// the difference between existing solutions and adding it to another. This helps
/// explore feature combinations more efficiently than random mutation.
/// </para>
/// </remarks>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class DifferentialEvolutionSelector<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, ISupervisedFeatureSelector<T>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;
    private readonly int _populationSize;
    private readonly int _nGenerations;
    private readonly double _mutationFactor;
    private readonly double _crossoverRate;
    private readonly int? _randomState;

    private Vector<T>? _featureImportances;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    /// <inheritdoc />
    public int NFeaturesToSelect => _nFeaturesToSelect;
    public int PopulationSize => _populationSize;
    public int NGenerations => _nGenerations;
    public Vector<T>? FeatureImportances => _featureImportances;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public DifferentialEvolutionSelector(
        int nFeaturesToSelect = 10,
        int populationSize = 50,
        int nGenerations = 100,
        double mutationFactor = 0.8,
        double crossoverRate = 0.7,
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
        _randomState = randomState;
    }

    /// <inheritdoc />
    protected override void FitCore(Matrix<T> data)
    {
        throw new InvalidOperationException(
            "DifferentialEvolutionSelector requires target values. Use Fit(Matrix<T> data, Vector<T> target) instead.");
    }

    /// <inheritdoc />
    public void Fit(Matrix<T> data, Vector<T> target)
    {
        if (data.Rows != target.Length)
            throw new ArgumentException("Target length must match rows in data.");

        _nInputFeatures = data.Columns;
        int p = data.Columns;

        if (Engine.GetType() == typeof(CpuEngine) && !GraphMode.IsActive && GradientTape<T>.Current is null
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)) && data.Rows > 0 && p > 0)
        {
            FitCpuFast(data, target, data.Rows, p);
            return;
        }

        var rand = _randomState.HasValue
            ? RandomHelper.CreateSeededRandom(_randomState.Value)
            : RandomHelper.CreateSecureRandom();

        // a subset's fitness is the mean absolute correlation of its features with the target
        var correlation = FeatureScoringTensorOps.AbsoluteCorrelation(
            FilterStatisticTensorOps.AsTensor(data), FilterStatisticTensorOps.AsTensor(target));
        int numToSelect = Math.Min(_nFeaturesToSelect, p);

        // Initialize population: random keys in [0, 1), the subset is the numToSelect largest keys
        var draws = new double[_populationSize * p];
        for (int k = 0; k < draws.Length; k++)
            draws[k] = rand.NextDouble();
        var initial = new Tensor<double>(draws, new[] { _populationSize, p }).Cast<T>();
        var population = new Tensor<T>[_populationSize];
        var fitness = new Tensor<T>[_populationSize];
        for (int i = 0; i < _populationSize; i++)
        {
            population[i] = Engine.Reshape(FeatureScoringTensorOps.Rows(initial, new[] { i }), new[] { p });
            fitness[i] = Fitness(population[i], correlation, numToSelect);
        }

        // the importances (each generation's fitness-weighted feature counts, summed over the generations) are summed
        // in double whatever T is, and normalised there: a running sum in Half stops taking a contribution c once it
        // passes 2048 c, which capped the frequently kept features and skewed their normalised ratios
        var importances = new Tensor<double>(new[] { p });
        T mutationFactor = NumOps.FromDouble(_mutationFactor);
        T zero = NumOps.Zero;
        T one = NumOps.One;

        // DE iterations
        for (int gen = 0; gen < _nGenerations; gen++)
        {
            var generation = new Tensor<double>(new[] { p });
            for (int i = 0; i < _populationSize; i++)
            {
                // Select three random distinct individuals
                int a, b, c;
                do { a = rand.Next(_populationSize); } while (a == i);
                do { b = rand.Next(_populationSize); } while (b == i || b == a);
                do { c = rand.Next(_populationSize); } while (c == i || c == a || c == b);

                // Mutation and crossover: a coordinate crosses over with probability crossoverRate, and jRand always
                int jRand = rand.Next(p);
                var crossOver = new int[p];
                for (int j = 0; j < p; j++)
                    crossOver[j] = rand.NextDouble() < _crossoverRate || j == jRand ? 1 : 0;
                var mutant = Engine.TensorClamp(Engine.TensorAdd(population[a], Engine.TensorMultiplyScalar(
                    Engine.TensorSubtract(population[b], population[c]), mutationFactor)), zero, one);
                var trial = Engine.TensorWhere(new Tensor<int>(crossOver, new[] { p }).Cast<T>(), mutant, population[i]);

                // Selection
                var trialFitness = Fitness(trial, correlation, numToSelect);
                if (Engine.TensorGreaterThan(trialFitness, fitness[i]).Cast<int>().ToArray()[0] == 1)
                {
                    population[i] = trial;
                    fitness[i] = trialFitness;
                }

                // Track feature importance
                generation = Engine.TensorAdd(generation, Engine.TensorMultiply(
                    FeatureScoringTensorOps.TopKMask(population[i], numToSelect), Engine.TensorBroadcastTo(fitness[i], new[] { p }))
                    .Cast<double>());
            }

            importances = Engine.TensorAdd(importances, generation);
        }

        // Find best solution (the first with the highest fitness)
        int bestIdx = FilterStatisticTensorOps.FirstArgMax(Engine.TensorConcatenate(fitness, 0));
        _selectedIndices = PreprocessingTensorOps.TopKIndicesSorted(population[bestIdx], numToSelect);

        // Normalize by the largest value when it is positive
        double largest = Engine.TensorMaxValue(importances);
        if (largest > 0)
            importances = Engine.TensorDivideScalar(importances, largest);

        _featureImportances = importances.Cast<T>().ToVector();
        IsFitted = true;
    }

    private void FitCpuFast(Matrix<T> data, Vector<T> target, int n, int p)
    {
        var rand = _randomState.HasValue
            ? RandomHelper.CreateSeededRandom(_randomState.Value)
            : RandomHelper.CreateSecureRandom();

        int numToSelect = Math.Min(_nFeaturesToSelect, p);
        int popSize = _populationSize;

        var corr = ArrayPool<double>.Shared.Rent(p);
        var pop = ArrayPool<double>.Shared.Rent(popSize * p);
        var fitness = ArrayPool<double>.Shared.Rent(popSize);
        var popTopK = ArrayPool<int>.Shared.Rent(popSize * numToSelect);
        var trial = ArrayPool<double>.Shared.Rent(p);
        var trialTopK = ArrayPool<int>.Shared.Rent(numToSelect);
        var idxBuf = ArrayPool<int>.Shared.Rent(p);
        var generation = ArrayPool<double>.Shared.Rent(p);
        var importances = ArrayPool<double>.Shared.Rent(p);
        try
        {
            bool isDouble = typeof(T) == typeof(double);
            var dataSpan = data.AsSpan();
            var targetSpan = target.AsSpan();
            double invN = 1.0 / n;

            // Compute absolute Pearson correlation of each feature with target
            if (isDouble)
            {
                ref double ySpan = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(targetSpan));
                double yMin = ySpan, yMax = ySpan, yMean = 0.0;
                for (int i = 0; i < n; i++)
                {
                    double v = Unsafe.Add(ref ySpan, i);
                    if (v < yMin) yMin = v;
                    if (v > yMax) yMax = v;
                    yMean += v;
                }
                if (yMax == yMin)
                {
                    Array.Clear(corr, 0, p);
                }
                else
                {
                    yMean *= invN;
                    double yMaxAbs = 0.0;
                    for (int i = 0; i < n; i++)
                    {
                        double ady = Math.Abs(Unsafe.Add(ref ySpan, i) - yMean);
                        if (ady > yMaxAbs) yMaxAbs = ady;
                    }
                    double yNorm = 0.0;
                    if (yMaxAbs > 0.0)
                    {
                        double syyScaled = 0.0;
                        for (int i = 0; i < n; i++)
                        {
                            double ys = (Unsafe.Add(ref ySpan, i) - yMean) / yMaxAbs;
                            syyScaled += ys * ys;
                        }
                        yNorm = Math.Sqrt(syyScaled);
                    }
                    if (!(yMaxAbs > 0.0) || !(yNorm > 0.0))
                    {
                        Array.Clear(corr, 0, p);
                    }
                    else
                    {
                        ref double dSpan = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dataSpan));
                        for (int j = 0; j < p; j++)
                        {
                            double x0 = Unsafe.Add(ref dSpan, j);
                            double xMin = x0, xMax = x0, xMean = 0.0;
                            for (int i = 0; i < n; i++)
                            {
                                double v = Unsafe.Add(ref dSpan, i * p + j);
                                if (v < xMin) xMin = v;
                                if (v > xMax) xMax = v;
                                xMean += v;
                            }
                            if (xMax == xMin) { corr[j] = 0.0; continue; }
                            xMean *= invN;
                            double xMaxAbs = 0.0;
                            for (int i = 0; i < n; i++)
                            {
                                double adx = Math.Abs(Unsafe.Add(ref dSpan, i * p + j) - xMean);
                                if (adx > xMaxAbs) xMaxAbs = adx;
                            }
                            if (!(xMaxAbs > 0.0)) { corr[j] = 0.0; continue; }
                            double sxxScaled = 0.0, sxyScaled = 0.0;
                            for (int i = 0; i < n; i++)
                            {
                                double xs = (Unsafe.Add(ref dSpan, i * p + j) - xMean) / xMaxAbs;
                                double ys = (Unsafe.Add(ref ySpan, i) - yMean) / yMaxAbs;
                                sxxScaled += xs * xs;
                                sxyScaled += xs * ys;
                            }
                            double denom = Math.Sqrt(sxxScaled) * yNorm;
                            corr[j] = denom > 0.0 ? Math.Abs(sxyScaled / denom) : 0.0;
                        }
                    }
                }
            }
            else
            {
                ref float ySpan = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(targetSpan));
                float yMin = ySpan, yMax = ySpan;
                double yMean = 0.0;
                for (int i = 0; i < n; i++)
                {
                    float v = Unsafe.Add(ref ySpan, i);
                    if (v < yMin) yMin = v;
                    if (v > yMax) yMax = v;
                    yMean += v;
                }
                if (yMax == yMin)
                {
                    Array.Clear(corr, 0, p);
                }
                else
                {
                    yMean *= invN;
                    double yMaxAbs = 0.0;
                    for (int i = 0; i < n; i++)
                    {
                        double ady = Math.Abs(Unsafe.Add(ref ySpan, i) - yMean);
                        if (ady > yMaxAbs) yMaxAbs = ady;
                    }
                    double yNorm = 0.0;
                    if (yMaxAbs > 0.0)
                    {
                        double syyScaled = 0.0;
                        for (int i = 0; i < n; i++)
                        {
                            double ys = (Unsafe.Add(ref ySpan, i) - yMean) / yMaxAbs;
                            syyScaled += ys * ys;
                        }
                        yNorm = Math.Sqrt(syyScaled);
                    }
                    if (!(yMaxAbs > 0.0) || !(yNorm > 0.0))
                    {
                        Array.Clear(corr, 0, p);
                    }
                    else
                    {
                        ref float dSpan = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dataSpan));
                        for (int j = 0; j < p; j++)
                        {
                            float x0 = Unsafe.Add(ref dSpan, j);
                            float xMin = x0, xMax = x0;
                            double xMean = 0.0;
                            for (int i = 0; i < n; i++)
                            {
                                float v = Unsafe.Add(ref dSpan, i * p + j);
                                if (v < xMin) xMin = v;
                                if (v > xMax) xMax = v;
                                xMean += v;
                            }
                            if (xMax == xMin) { corr[j] = 0.0; continue; }
                            xMean *= invN;
                            double xMaxAbs = 0.0;
                            for (int i = 0; i < n; i++)
                            {
                                double adx = Math.Abs(Unsafe.Add(ref dSpan, i * p + j) - xMean);
                                if (adx > xMaxAbs) xMaxAbs = adx;
                            }
                            if (!(xMaxAbs > 0.0)) { corr[j] = 0.0; continue; }
                            double sxxScaled = 0.0, sxyScaled = 0.0;
                            for (int i = 0; i < n; i++)
                            {
                                double xs = (Unsafe.Add(ref dSpan, i * p + j) - xMean) / xMaxAbs;
                                double ys = (Unsafe.Add(ref ySpan, i) - yMean) / yMaxAbs;
                                sxxScaled += xs * xs;
                                sxyScaled += xs * ys;
                            }
                            double denom = Math.Sqrt(sxxScaled) * yNorm;
                            corr[j] = denom > 0.0 ? Math.Abs(sxyScaled / denom) : 0.0;
                        }
                    }
                }
            }

            // Initialize population in exact RNG order
            int totalDraws = popSize * p;
            if (isDouble)
            {
                for (int k = 0; k < totalDraws; k++)
                    pop[k] = rand.NextDouble();
            }
            else
            {
                for (int k = 0; k < totalDraws; k++)
                    pop[k] = (float)rand.NextDouble();
            }

            for (int i = 0; i < popSize; i++)
            {
                fitness[i] = EvaluateKeysCpu(pop, i * p, p, corr, numToSelect, idxBuf, popTopK, i * numToSelect);
            }

            Array.Clear(importances, 0, p);
            double fFactor = isDouble ? _mutationFactor : (float)_mutationFactor;
            double cr = _crossoverRate;

            for (int gen = 0; gen < _nGenerations; gen++)
            {
                Array.Clear(generation, 0, p);
                for (int i = 0; i < popSize; i++)
                {
                    int a, b, c;
                    do { a = rand.Next(popSize); } while (a == i);
                    do { b = rand.Next(popSize); } while (b == i || b == a);
                    do { c = rand.Next(popSize); } while (c == i || c == a || c == b);

                    int jRand = rand.Next(p);
                    int offI = i * p;
                    int offA = a * p;
                    int offB = b * p;
                    int offC = c * p;

                    for (int j = 0; j < p; j++)
                    {
                        bool cross = rand.NextDouble() < cr || j == jRand;
                        if (cross)
                        {
                            double val = pop[offA + j] + fFactor * (pop[offB + j] - pop[offC + j]);
                            if (val < 0.0) val = 0.0;
                            else if (val > 1.0) val = 1.0;
                            trial[j] = isDouble ? val : (float)val;
                        }
                        else
                        {
                            trial[j] = pop[offI + j];
                        }
                    }

                    double trialFit = EvaluateKeysCpu(trial, 0, p, corr, numToSelect, idxBuf, trialTopK, 0);
                    int topOff = i * numToSelect;
                    if (trialFit > fitness[i])
                    {
                        Array.Copy(trial, 0, pop, offI, p);
                        fitness[i] = trialFit;
                        Array.Copy(trialTopK, 0, popTopK, topOff, numToSelect);
                    }

                    double fitI = fitness[i];
                    for (int t = 0; t < numToSelect; t++)
                        generation[popTopK[topOff + t]] += fitI;
                }

                for (int j = 0; j < p; j++)
                    importances[j] += generation[j];
            }

            int bestIdx = 0;
            double bestFit = fitness[0];
            for (int i = 1; i < popSize; i++)
            {
                if (fitness[i] > bestFit)
                {
                    bestFit = fitness[i];
                    bestIdx = i;
                }
            }

            var selected = new int[numToSelect];
            Array.Copy(popTopK, bestIdx * numToSelect, selected, 0, numToSelect);
            Array.Sort(selected);
            _selectedIndices = selected;

            double largest = 0.0;
            for (int j = 0; j < p; j++)
            {
                if (importances[j] > largest) largest = importances[j];
            }
            if (largest > 0.0)
            {
                for (int j = 0; j < p; j++)
                    importances[j] /= largest;
            }

            var impVec = new Vector<T>(p);
            var ivSpan = impVec.AsWritableSpan();
            if (isDouble)
            {
                ref double ivD = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(ivSpan));
                for (int j = 0; j < p; j++)
                    Unsafe.Add(ref ivD, j) = importances[j];
            }
            else
            {
                ref float ivF = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(ivSpan));
                for (int j = 0; j < p; j++)
                    Unsafe.Add(ref ivF, j) = (float)importances[j];
            }
            _featureImportances = impVec;
            IsFitted = true;
        }
        finally
        {
            ArrayPool<double>.Shared.Return(corr);
            ArrayPool<double>.Shared.Return(pop);
            ArrayPool<double>.Shared.Return(fitness);
            ArrayPool<int>.Shared.Return(popTopK);
            ArrayPool<double>.Shared.Return(trial);
            ArrayPool<int>.Shared.Return(trialTopK);
            ArrayPool<int>.Shared.Return(idxBuf);
            ArrayPool<double>.Shared.Return(generation);
            ArrayPool<double>.Shared.Return(importances);
        }
    }

    private static double EvaluateKeysCpu(
        double[] keys,
        int keysOffset,
        int p,
        double[] corr,
        int numToSelect,
        int[] idxBuf,
        int[] outTopK,
        int outOffset)
    {
        for (int j = 0; j < p; j++)
            idxBuf[j] = j;

        // Partial selection of top numToSelect keys (descending key, ascending index on ties)
        for (int s = 0; s < numToSelect; s++)
        {
            int bestPos = s;
            int bestIdx = idxBuf[s];
            double bestVal = keys[keysOffset + bestIdx];
            for (int j = s + 1; j < p; j++)
            {
                int candIdx = idxBuf[j];
                double candVal = keys[keysOffset + candIdx];
                if (candVal > bestVal || (candVal == bestVal && candIdx < bestIdx))
                {
                    bestPos = j;
                    bestIdx = candIdx;
                    bestVal = candVal;
                }
            }
            if (bestPos != s)
            {
                idxBuf[bestPos] = idxBuf[s];
                idxBuf[s] = bestIdx;
            }
            outTopK[outOffset + s] = bestIdx;
        }

        // Sort top-k indices ascending to match MeanOverMask summation order
        Array.Sort(outTopK, outOffset, numToSelect);
        double sum = 0.0;
        for (int s = 0; s < numToSelect; s++)
            sum += corr[outTopK[outOffset + s]];
        return sum / numToSelect;
    }

    // fitness ([1]) of the subset made of the numToSelect largest keys
    private static Tensor<T> Fitness(Tensor<T> keys, Tensor<T> correlation, int numToSelect)
    {
        int p = keys.Length;
        var mask = AiDotNetEngine.Current.Reshape(FeatureScoringTensorOps.TopKMask(keys, numToSelect), new[] { 1, p });
        return FeatureScoringTensorOps.MeanOverMask(mask, correlation);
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
            throw new InvalidOperationException("DifferentialEvolutionSelector has not been fitted.");

        if (Engine.GetType() == typeof(CpuEngine) && !GraphMode.IsActive && GradientTape<T>.Current is null
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            int n = data.Rows;
            int p = data.Columns;
            int k = _selectedIndices.Length;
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

        return FilterStatisticTensorOps.SelectColumns(data, _selectedIndices);
    }

    /// <inheritdoc />
    protected override Matrix<T> InverseTransformCore(Matrix<T> data)
    {
        throw new NotSupportedException("DifferentialEvolutionSelector does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("DifferentialEvolutionSelector has not been fitted.");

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
