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
/// Ant Colony Optimization (ACO) for feature selection.
/// </summary>
/// <remarks>
/// <para>
/// ACO is inspired by how ants find shortest paths using pheromone trails.
/// Each ant constructs a feature subset, and pheromone levels are updated
/// based on the quality of the solutions found.
/// </para>
/// <para><b>For Beginners:</b> Imagine ants leaving scent trails as they explore.
/// Better paths get more scent, attracting more ants. Similarly, good feature
/// combinations get stronger "pheromone" signals, guiding the search toward
/// optimal feature subsets.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type for calculations.</typeparam>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class AntColonyOptimization<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, ISupervisedFeatureSelector<T>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;
    private readonly int _nAnts;
    private readonly int _nIterations;
    private readonly double _alpha; // Pheromone importance
    private readonly double _beta;  // Heuristic importance
    private readonly double _rho;   // Evaporation rate
    private readonly int? _randomState;

    private Vector<T>? _pheromones;
    private Vector<T>? _featureScores;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    /// <inheritdoc />
    public int NFeaturesToSelect => _nFeaturesToSelect;
    public int NAnts => _nAnts;
    public int NIterations => _nIterations;
    public Vector<T>? Pheromones => _pheromones;
    public Vector<T>? FeatureScores => _featureScores;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public AntColonyOptimization(
        int nFeaturesToSelect = 10,
        int nAnts = 20,
        int nIterations = 50,
        double alpha = 1.0,
        double beta = 2.0,
        double rho = 0.1,
        int? randomState = null,
        int[]? columnIndices = null)
        : base(columnIndices)
    {
        if (nFeaturesToSelect < 1)
            throw new ArgumentException("Number of features must be at least 1.", nameof(nFeaturesToSelect));
        if (nAnts < 1)
            throw new ArgumentException("Number of ants must be at least 1.", nameof(nAnts));
        if (nIterations < 1)
            throw new ArgumentException("Number of iterations must be at least 1.", nameof(nIterations));

        _nFeaturesToSelect = nFeaturesToSelect;
        _nAnts = nAnts;
        _nIterations = nIterations;
        _alpha = alpha;
        _beta = beta;
        _rho = rho;
        _randomState = randomState;
    }

    /// <inheritdoc />
    protected override void FitCore(Matrix<T> data)
    {
        throw new InvalidOperationException(
            "AntColonyOptimization requires target values. Use Fit(Matrix<T> data, Vector<T> target) instead.");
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

        var random = _randomState.HasValue
            ? RandomHelper.CreateSeededRandom(_randomState.Value)
            : RandomHelper.CreateSecureRandom();

        // Initialize pheromone trails
        var pheromones = PreprocessingTensorOps.Filled(new[] { p }, NumOps.One);

        // Compute heuristic information (correlation-based)
        var heuristic = PopulationSearchOps.AbsTargetCorrelations(data, target, NumOps.FromDouble(0.01));
        _featureScores = heuristic.ToVector();

        int[]? bestSubset = null;
        Tensor<T>? bestFitness = null;
        T alpha = NumOps.FromDouble(_alpha);
        T beta = NumOps.FromDouble(_beta);
        T retention = NumOps.FromDouble(1 - _rho);
        T minimumPheromone = NumOps.FromDouble(0.01);
        var desirability = engine.TensorPower(heuristic, beta);

        for (int iter = 0; iter < _nIterations; iter++)
        {
            // Each ant constructs a solution with the transition weights tau^alpha * eta^beta of this iteration
            var weights = TransitionWeights(pheromones, desirability, alpha);
            var antSubsets = new int[_nAnts][];
            var masks = new Tensor<T>[_nAnts];
            for (int ant = 0; ant < _nAnts; ant++)
            {
                antSubsets[ant] = ConstructSolution(weights, random);
                masks[ant] = engine.Reshape(PopulationSearchOps.IndexMask<T>(antSubsets[ant], p), new[] { 1, p });
            }

            // Fitness: mean heuristic value of the chosen features
            var antMasks = engine.TensorConcatenate(masks, 0);
            var antFitness = PopulationSearchOps.SubsetFitness(antMasks, heuristic, 0, NumOps.Zero, NumOps.Zero);

            int iterBest = PopulationSearchOps.ArgMax(antFitness);
            var iterBestFitness = PopulationSearchOps.At(antFitness, iterBest);
            if (bestFitness is null || PopulationSearchOps.Greater(iterBestFitness, bestFitness))
            {
                bestFitness = iterBestFitness;
                bestSubset = (int[])antSubsets[iterBest].Clone();
            }

            // Evaporation, deposit of each ant's fitness on its features, and the minimum pheromone level
            var deposit = engine.Reshape(
                engine.TensorMatMul(engine.TensorTranspose(antMasks), engine.Reshape(antFitness, new[] { _nAnts, 1 })),
                new[] { p });
            pheromones = engine.TensorMax(
                engine.TensorAdd(engine.TensorMultiplyScalar(pheromones, retention), deposit), minimumPheromone);
        }

        _pheromones = pheromones.ToVector();

        // Use best found subset
        if (bestSubset is not null)
        {
            _selectedIndices = bestSubset.OrderBy(x => x).ToArray();
        }
        else
        {
            _selectedIndices = Enumerable.Range(0, Math.Min(_nFeaturesToSelect, p)).ToArray();
        }

        IsFitted = true;
    }

    /// <summary>
    /// The roulette weights tau^alpha * eta^beta of every feature, with tau divided by its largest value first.
    /// The roulette depends only on the ratios, and in Half the pheromone of 20 ants at rho = 0.1 settles near
    /// 200, so the weight total over a few hundred features passed 65504 and every draw landed on the last one.
    /// </summary>
    internal static Tensor<T> TransitionWeights(Tensor<T> pheromones, Tensor<T> desirability, T alpha)
    {
        var engine = AiDotNetEngine.Current;
        var largest = engine.TensorBroadcastTo(engine.ReduceMax(pheromones, new[] { 0 }, true), new[] { pheromones.Length });
        return engine.TensorMultiply(engine.TensorPower(engine.TensorDivide(pheromones, largest), alpha), desirability);
    }

    /// <summary>
    /// One ant's tour: features are added one at a time by roulette over the unselected features, with probability
    /// proportional to <paramref name="weights"/>; when every remaining weight is zero the feature is drawn
    /// uniformly.
    /// </summary>
    private int[] ConstructSolution(Tensor<T> weights, Random random)
    {
        var engine = Engine;
        int p = weights.Length;
        int numToSelect = Math.Min(_nFeaturesToSelect, p);
        var selected = new int[numToSelect];
        var available = PreprocessingTensorOps.Filled(new[] { p }, NumOps.One);
        var zero = new Tensor<T>(new[] { 1 });

        for (int step = 0; step < numToSelect; step++)
        {
            var masked = engine.TensorMultiply(weights, available);
            var total = engine.ReduceSum(masked, new[] { 0 }, true);
            var availablePositions = PreprocessingTensorOps.MaskPositions(available);

            int chosen;
            if (PopulationSearchOps.Greater(total, zero))
            {
                // r = u * total; the feature is the first available one whose cumulative weight reaches r
                var r = engine.TensorMultiply(PopulationSearchOps.Uniform<T>(random, 1), total);
                var cumulative = engine.TensorCumSum(masked, 0);
                var below = engine.TensorMultiply(
                    engine.TensorLessThan(cumulative, engine.TensorBroadcastTo(r, new[] { p })), available);
                int rank = Math.Min(engine.TensorCountNonzero(below), availablePositions.Length - 1);
                chosen = availablePositions[rank];
            }
            else
            {
                chosen = availablePositions[random.Next(availablePositions.Length)];
            }

            selected[step] = chosen;
            available = engine.TensorSubtract(available, FeatureSelectionTensorOps.OneHot<T>(chosen, p));
        }

        return selected;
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
            throw new InvalidOperationException("AntColonyOptimization has not been fitted.");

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
        int numToSelect = Math.Min(_nFeaturesToSelect, p);
        var random = _randomState.HasValue
            ? RandomHelper.CreateSeededRandom(_randomState.Value)
            : RandomHelper.CreateSecureRandom();

        double[] heuristic = ArrayPool<double>.Shared.Rent(p);
        double[] pheromones = ArrayPool<double>.Shared.Rent(p);
        double[] desirability = ArrayPool<double>.Shared.Rent(p);
        double[] weights = ArrayPool<double>.Shared.Rent(p);
        double[] deposit = ArrayPool<double>.Shared.Rent(p);
        bool[] available = ArrayPool<bool>.Shared.Rent(p);
        int[] availPos = ArrayPool<int>.Shared.Rent(p);
        int[] antSubsets = ArrayPool<int>.Shared.Rent(_nAnts * numToSelect);
        int[] bestSubset = new int[numToSelect];
        try
        {
            ComputeAbsTargetCorrelationsCpuFast(data, target, n, p, heuristic, 0.01);

            var scoreVec = new Vector<T>(p);
            var scoreSpan = scoreVec.AsWritableSpan();
            if (typeof(T) == typeof(double))
            {
                ref double sRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(scoreSpan));
                for (int j = 0; j < p; j++)
                    Unsafe.Add(ref sRef, j) = heuristic[j];
            }
            else
            {
                ref float sRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(scoreSpan));
                for (int j = 0; j < p; j++)
                    Unsafe.Add(ref sRef, j) = (float)heuristic[j];
            }
            _featureScores = scoreVec;

            for (int j = 0; j < p; j++)
            {
                pheromones[j] = 1.0;
                desirability[j] = Math.Pow(heuristic[j], _beta);
            }

            double retention = 1.0 - _rho;
            const double MinPheromone = 0.01;
            bool hasBest = false;
            double bestFitness = double.NegativeInfinity;

            for (int iter = 0; iter < _nIterations; iter++)
            {
                double maxPher = pheromones[0];
                for (int j = 1; j < p; j++)
                    if (pheromones[j] > maxPher) maxPher = pheromones[j];
                double invMaxPher = 1.0 / maxPher;
                for (int j = 0; j < p; j++)
                    weights[j] = Math.Pow(pheromones[j] * invMaxPher, _alpha) * desirability[j];

                Array.Clear(deposit, 0, p);
                int iterBest = 0;
                double iterBestFitness = double.NegativeInfinity;

                for (int ant = 0; ant < _nAnts; ant++)
                {
                    for (int j = 0; j < p; j++) available[j] = true;
                    int subOff = ant * numToSelect;
                    double sumHeur = 0.0;

                    for (int step = 0; step < numToSelect; step++)
                    {
                        double total = 0.0;
                        int availCount = 0;
                        for (int j = 0; j < p; j++)
                        {
                            if (available[j])
                            {
                                total += weights[j];
                                availPos[availCount++] = j;
                            }
                        }

                        int chosen;
                        if (total > 0.0)
                        {
                            double r = random.NextDouble() * total;
                            double cum = 0.0;
                            int rank = 0;
                            for (int a = 0; a < availCount; a++)
                            {
                                cum += weights[availPos[a]];
                                if (cum < r)
                                    rank++;
                            }
                            if (rank >= availCount) rank = availCount - 1;
                            chosen = availPos[rank];
                        }
                        else
                        {
                            chosen = availPos[random.Next(availCount)];
                        }

                        antSubsets[subOff + step] = chosen;
                        available[chosen] = false;
                        sumHeur += heuristic[chosen];
                    }

                    double antFit = numToSelect > 0 ? sumHeur / numToSelect : 0.0;
                    if (ant == 0 || antFit > iterBestFitness)
                    {
                        iterBestFitness = antFit;
                        iterBest = ant;
                    }

                    for (int step = 0; step < numToSelect; step++)
                        deposit[antSubsets[subOff + step]] += antFit;
                }

                if (!hasBest || iterBestFitness > bestFitness)
                {
                    hasBest = true;
                    bestFitness = iterBestFitness;
                    Array.Copy(antSubsets, iterBest * numToSelect, bestSubset, 0, numToSelect);
                }

                for (int j = 0; j < p; j++)
                {
                    double nextP = pheromones[j] * retention + deposit[j];
                    pheromones[j] = nextP > MinPheromone ? nextP : MinPheromone;
                }
            }

            var pherVec = new Vector<T>(p);
            var pherSpan = pherVec.AsWritableSpan();
            if (typeof(T) == typeof(double))
            {
                ref double pRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(pherSpan));
                for (int j = 0; j < p; j++)
                    Unsafe.Add(ref pRef, j) = pheromones[j];
            }
            else
            {
                ref float pRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(pherSpan));
                for (int j = 0; j < p; j++)
                    Unsafe.Add(ref pRef, j) = (float)pheromones[j];
            }
            _pheromones = pherVec;

            if (hasBest)
            {
                Array.Sort(bestSubset);
                _selectedIndices = bestSubset;
            }
            else
            {
                var fallback = new int[numToSelect];
                for (int j = 0; j < numToSelect; j++) fallback[j] = j;
                _selectedIndices = fallback;
            }

            IsFitted = true;
        }
        finally
        {
            ArrayPool<double>.Shared.Return(heuristic);
            ArrayPool<double>.Shared.Return(pheromones);
            ArrayPool<double>.Shared.Return(desirability);
            ArrayPool<double>.Shared.Return(weights);
            ArrayPool<double>.Shared.Return(deposit);
            ArrayPool<bool>.Shared.Return(available);
            ArrayPool<int>.Shared.Return(availPos);
            ArrayPool<int>.Shared.Return(antSubsets);
        }
    }

    private static void ComputeAbsTargetCorrelationsCpuFast(
        Matrix<T> data, Vector<T> target, int n, int p, double[] scores, double floor)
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
            if (!(yVar > 1e-10) || !(yMaxAbs > 0.0)) { for (int j = 0; j < p; j++) scores[j] = floor; return; }
            double syyScaled = 0.0;
            for (int r = 0; r < n; r++)
            {
                double ys = (Unsafe.Add(ref tRef, r) - yMean) / yMaxAbs;
                syyScaled += ys * ys;
            }
            double yNorm = Math.Sqrt(syyScaled);
            if (!(yNorm > 0.0)) { for (int j = 0; j < p; j++) scores[j] = floor; return; }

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
                if (!(xVar > 1e-10) || !(xMaxAbs > 0.0)) { scores[j] = floor; continue; }
                double sxxScaled = 0.0, sxyScaled = 0.0;
                for (int r = 0; r < n; r++)
                {
                    double xs = (Unsafe.Add(ref dRef, r * p + j) - xMean) / xMaxAbs;
                    double ys = (Unsafe.Add(ref tRef, r) - yMean) / yMaxAbs;
                    sxxScaled += xs * xs;
                    sxyScaled += xs * ys;
                }
                double denom = Math.Sqrt(sxxScaled) * yNorm;
                scores[j] = denom > 0.0 ? Math.Abs(sxyScaled / denom) : floor;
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
            if (!(yVar > 1e-10) || !(yMaxAbs > 0.0)) { for (int j = 0; j < p; j++) scores[j] = floor; return; }
            double syyScaled = 0.0;
            for (int r = 0; r < n; r++)
            {
                double ys = (Unsafe.Add(ref tRef, r) - yMean) / yMaxAbs;
                syyScaled += ys * ys;
            }
            double yNorm = Math.Sqrt(syyScaled);
            if (!(yNorm > 0.0)) { for (int j = 0; j < p; j++) scores[j] = floor; return; }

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
                if (!(xVar > 1e-10) || !(xMaxAbs > 0.0)) { scores[j] = floor; continue; }
                double sxxScaled = 0.0, sxyScaled = 0.0;
                for (int r = 0; r < n; r++)
                {
                    double xs = (Unsafe.Add(ref dRef, r * p + j) - xMean) / xMaxAbs;
                    double ys = (Unsafe.Add(ref tRef, r) - yMean) / yMaxAbs;
                    sxxScaled += xs * xs;
                    sxyScaled += xs * ys;
                }
                double denom = Math.Sqrt(sxxScaled) * yNorm;
                scores[j] = denom > 0.0 ? Math.Abs(sxyScaled / denom) : floor;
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
        throw new NotSupportedException("AntColonyOptimization does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("AntColonyOptimization has not been fitted.");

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
