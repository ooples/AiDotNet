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
/// Ant Colony Optimization based Feature Selection.
/// </summary>
/// <remarks>
/// <para>
/// Uses ant colony optimization where artificial ants construct solutions by
/// probabilistically selecting features based on pheromone trails.
/// </para>
/// <para><b>For Beginners:</b> Like ants finding food, virtual ants explore
/// feature combinations. Good combinations get "pheromone" deposited, making
/// those features more likely to be selected in future. Over time, pheromones
/// guide ants to good feature subsets.
/// </para>
/// </remarks>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class AntColonySelector<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, ISupervisedFeatureSelector<T>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;
    private readonly int _nAnts;
    private readonly int _nIterations;
    private readonly double _evaporationRate;
    private readonly double _alpha;
    private readonly double _beta;
    private readonly int? _randomState;

    private Vector<T>? _pheromones;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    /// <inheritdoc />
    public int NFeaturesToSelect => _nFeaturesToSelect;
    public int NAnts => _nAnts;
    public int NIterations => _nIterations;
    public Vector<T>? Pheromones => _pheromones;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public AntColonySelector(
        int nFeaturesToSelect = 10,
        int nAnts = 20,
        int nIterations = 100,
        double evaporationRate = 0.1,
        double alpha = 1.0,
        double beta = 2.0,
        int? randomState = null,
        int[]? columnIndices = null)
        : base(columnIndices)
    {
        if (nFeaturesToSelect < 1)
            throw new ArgumentException("Number of features must be at least 1.", nameof(nFeaturesToSelect));

        _nFeaturesToSelect = nFeaturesToSelect;
        _nAnts = nAnts;
        _nIterations = nIterations;
        _evaporationRate = evaporationRate;
        _alpha = alpha;
        _beta = beta;
        _randomState = randomState;
    }

    /// <inheritdoc />
    protected override void FitCore(Matrix<T> data)
    {
        throw new InvalidOperationException(
            "AntColonySelector requires target values. Use Fit(Matrix<T> data, Vector<T> target) instead.");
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

        var rand = _randomState.HasValue
            ? RandomHelper.CreateSeededRandom(_randomState.Value)
            : RandomHelper.CreateSecureRandom();

        // a subset's fitness is the mean absolute correlation of its features with the target
        var correlation = FeatureScoringTensorOps.AbsoluteCorrelation(
            FilterStatisticTensorOps.AsTensor(data), FilterStatisticTensorOps.AsTensor(target));
        int numToSelect = Math.Min(_nFeaturesToSelect, p);

        // heuristic information (feature quality) and its weight heuristic^beta
        T exponentAlpha = NumOps.FromDouble(_alpha);
        var heuristicWeight = Engine.TensorPow(Engine.TensorAddScalar(correlation, NumOps.FromDouble(0.01)), NumOps.FromDouble(_beta));

        // Initialize pheromones
        var pheromones = FilterStatisticTensorOps.FilledLike(correlation, NumOps.One);
        var bestSolution = new Tensor<T>(new[] { p });
        var bestFitness = new Tensor<T>(new[] { NumOps.MinValue }, new[] { 1 });
        T keep = NumOps.FromDouble(1 - _evaporationRate);

        // ACO iterations
        for (int iter = 0; iter < _nIterations; iter++)
        {
            // Each ant constructs a solution
            var weights = Engine.TensorMultiply(Engine.TensorPow(pheromones, exponentAlpha), heuristicWeight);
            var solutions = new Tensor<T>[_nAnts];
            for (int ant = 0; ant < _nAnts; ant++)
                solutions[ant] = ConstructSolution(rand, weights, numToSelect, p);
            var masks = Engine.TensorStack(solutions, 0);
            var fitness = FeatureScoringTensorOps.MeanOverMask(masks, correlation);

            // the first ant with this iteration's best fitness replaces the best solution when it improves on it
            int leader = FilterStatisticTensorOps.FirstArgMax(fitness);
            var leaderFitness = FeatureScoringTensorOps.Entries(fitness, new[] { leader });
            if (Engine.TensorGreaterThan(leaderFitness, bestFitness).Cast<int>().ToArray()[0] == 1)
            {
                bestFitness = leaderFitness;
                bestSolution = solutions[leader];
            }

            // Evaporate pheromones, deposit each ant's fitness on its features, then reinforce the best solution
            pheromones = Engine.TensorMultiplyScalar(pheromones, keep);
            pheromones = Engine.TensorAdd(pheromones, Engine.Reshape(
                Engine.TensorMatMul(Engine.TensorTranspose(masks), Engine.Reshape(fitness, new[] { _nAnts, 1 })), new[] { p }));
            pheromones = Engine.TensorAdd(pheromones, Engine.TensorMultiply(bestSolution, Engine.TensorBroadcastTo(bestFitness, new[] { p })));
        }

        _selectedIndices = FilterStatisticTensorOps.MaskPositions(bestSolution);

        // Normalize by the largest value when it is positive
        var largest = PreprocessingTensorOps.ColumnMax(Engine.Reshape(pheromones, new[] { p, 1 }));
        if (Engine.TensorGreaterThan(largest, NumOps.Zero).Cast<int>().ToArray()[0] == 1)
            pheromones = Engine.TensorDivide(pheromones, Engine.TensorBroadcastTo(largest, new[] { p }));

        _pheromones = pheromones.ToVector();
        IsFitted = true;
    }

    // One ant: numToSelect roulette-wheel picks without replacement, each with probability proportional to the
    // weight pheromone^alpha * heuristic^beta among the features still available (one uniform draw per pick).
    private Tensor<T> ConstructSolution(Random rand, Tensor<T> weights, int numToSelect, int p)
    {
        var draws = new double[numToSelect];
        for (int k = 0; k < numToSelect; k++)
            draws[k] = rand.NextDouble();
        var uniforms = new Tensor<double>(draws, new[] { numToSelect }).Cast<T>().ToArray();

        T one = NumOps.One;
        T zero = NumOps.Zero;
        var available = FilterStatisticTensorOps.FilledLike(weights, one);
        foreach (T u in uniforms)
        {
            var candidates = Engine.TensorMultiply(weights, available);
            var cumulative = Engine.TensorCumSum(candidates, 0);
            var threshold = Engine.TensorMultiplyScalar(Engine.ReduceSum(candidates, new[] { 0 }, true), u);
            var reached = Engine.TensorMultiply(
                PreprocessingTensorOps.OneMinus(Engine.TensorLessThan(cumulative, Engine.TensorBroadcastTo(threshold, new[] { p }))),
                available);

            // the first available feature whose cumulative weight reaches the draw, else the first available one
            var pick = FilterStatisticTensorOps.MaskPositions(reached);
            int selected = pick.Length > 0 ? pick[0] : FilterStatisticTensorOps.MaskPositions(available)[0];
            available = Engine.TensorSubtract(available, FeatureScoringTensorOps.ScatterToFeatures(
                FilterStatisticTensorOps.Filled(new[] { 1 }, one), new[] { selected }, p, zero));
        }

        return PreprocessingTensorOps.OneMinus(available);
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
            throw new InvalidOperationException("AntColonySelector has not been fitted.");

        if (Engine.GetType() == typeof(CpuEngine)
            && !GraphMode.IsActive
            && GradientTape<T>.Current is null
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            return SelectColumnsCpuFast(data, _selectedIndices);
        }

        return FilterStatisticTensorOps.SelectColumns(data, _selectedIndices);
    }

    private void FitCpuFast(Matrix<T> data, Vector<T> target, int p)
    {
        int n = data.Rows;
        int numToSelect = Math.Min(_nFeaturesToSelect, p);
        var rand = _randomState.HasValue
            ? RandomHelper.CreateSeededRandom(_randomState.Value)
            : RandomHelper.CreateSecureRandom();

        double[] corr = ArrayPool<double>.Shared.Rent(p);
        double[] heurWeight = ArrayPool<double>.Shared.Rent(p);
        double[] pheromones = ArrayPool<double>.Shared.Rent(p);
        double[] weights = ArrayPool<double>.Shared.Rent(p);
        double[] deposit = ArrayPool<double>.Shared.Rent(p);
        double[] draws = ArrayPool<double>.Shared.Rent(numToSelect);
        byte[] avail = ArrayPool<byte>.Shared.Rent(p);
        byte[] antMasks = ArrayPool<byte>.Shared.Rent(_nAnts * p);
        byte[] bestSol = ArrayPool<byte>.Shared.Rent(p);
        try
        {
            ComputeAbsTargetCorrelationsCpuFast(data, target, n, p, corr);
            for (int j = 0; j < p; j++)
            {
                heurWeight[j] = Math.Pow(corr[j] + 0.01, _beta);
                pheromones[j] = 1.0;
            }
            Array.Clear(bestSol, 0, p);
            double bestFitness = double.MinValue;
            double keep = 1.0 - _evaporationRate;

            for (int iter = 0; iter < _nIterations; iter++)
            {
                for (int j = 0; j < p; j++)
                    weights[j] = Math.Pow(pheromones[j], _alpha) * heurWeight[j];
                Array.Clear(deposit, 0, p);

                int leader = 0;
                double leaderFit = double.NegativeInfinity;

                for (int ant = 0; ant < _nAnts; ant++)
                {
                    for (int k = 0; k < numToSelect; k++)
                        draws[k] = rand.NextDouble();

                    for (int j = 0; j < p; j++) avail[j] = 1;
                    for (int k = 0; k < numToSelect; k++)
                    {
                        double total = 0.0;
                        int firstAvail = -1;
                        for (int j = 0; j < p; j++)
                        {
                            if (avail[j] != 0)
                            {
                                if (firstAvail < 0) firstAvail = j;
                                total += weights[j];
                            }
                        }

                        double threshold = total * draws[k];
                        double cum = 0.0;
                        int chosen = firstAvail;
                        for (int j = 0; j < p; j++)
                        {
                            if (avail[j] != 0)
                            {
                                cum += weights[j];
                                if (!(cum < threshold))
                                {
                                    chosen = j;
                                    break;
                                }
                            }
                        }
                        avail[chosen] = 0;
                    }

                    int rowOff = ant * p;
                    double sumCorr = 0.0;
                    for (int j = 0; j < p; j++)
                    {
                        byte m = (byte)(1 - avail[j]);
                        antMasks[rowOff + j] = m;
                        if (m != 0) sumCorr += corr[j];
                    }

                    double fit = numToSelect > 0 ? sumCorr / numToSelect : 0.0;
                    for (int j = 0; j < p; j++)
                        if (antMasks[rowOff + j] != 0) deposit[j] += fit;

                    if (ant == 0 || fit > leaderFit)
                    {
                        leaderFit = fit;
                        leader = ant;
                    }
                }

                if (leaderFit > bestFitness)
                {
                    bestFitness = leaderFit;
                    Buffer.BlockCopy(antMasks, leader * p, bestSol, 0, p);
                }

                for (int j = 0; j < p; j++)
                {
                    double nextP = pheromones[j] * keep + deposit[j];
                    if (bestSol[j] != 0) nextP += bestFitness;
                    pheromones[j] = nextP;
                }
            }

            int selCount = 0;
            for (int j = 0; j < p; j++) if (bestSol[j] != 0) selCount++;
            var selected = new int[selCount];
            int pos = 0;
            for (int j = 0; j < p; j++) if (bestSol[j] != 0) selected[pos++] = j;
            _selectedIndices = selected;

            double largest = 0.0;
            for (int j = 0; j < p; j++) if (pheromones[j] > largest) largest = pheromones[j];
            double invLargest = largest > 0.0 ? 1.0 / largest : 1.0;

            var pherVec = new Vector<T>(p);
            var pherSpan = pherVec.AsWritableSpan();
            if (typeof(T) == typeof(double))
            {
                ref double pRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(pherSpan));
                for (int j = 0; j < p; j++) Unsafe.Add(ref pRef, j) = pheromones[j] * invLargest;
            }
            else
            {
                ref float pRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(pherSpan));
                for (int j = 0; j < p; j++) Unsafe.Add(ref pRef, j) = (float)(pheromones[j] * invLargest);
            }
            _pheromones = pherVec;
            IsFitted = true;
        }
        finally
        {
            ArrayPool<double>.Shared.Return(corr);
            ArrayPool<double>.Shared.Return(heurWeight);
            ArrayPool<double>.Shared.Return(pheromones);
            ArrayPool<double>.Shared.Return(weights);
            ArrayPool<double>.Shared.Return(deposit);
            ArrayPool<double>.Shared.Return(draws);
            ArrayPool<byte>.Shared.Return(avail);
            ArrayPool<byte>.Shared.Return(antMasks);
            ArrayPool<byte>.Shared.Return(bestSol);
        }
    }

    private static void ComputeAbsTargetCorrelationsCpuFast(
        Matrix<T> data, Vector<T> target, int n, int p, double[] scores)
    {
        if (n == 0 || p == 0)
        {
            Array.Clear(scores, 0, p);
            return;
        }

        var dataSpan = data.AsSpan();
        var targetSpan = target.AsSpan();

        if (typeof(T) == typeof(double))
        {
            ref double dRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dataSpan));
            ref double tRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(targetSpan));
            double yMin = tRef, yMax = tRef, yMean = 0.0;
            for (int r = 0; r < n; r++)
            {
                double v = Unsafe.Add(ref tRef, r);
                if (v < yMin) yMin = v;
                if (v > yMax) yMax = v;
                yMean += v;
            }
            if (yMax == yMin) { Array.Clear(scores, 0, p); return; }
            yMean /= n;
            double yMaxAbs = 0.0;
            for (int r = 0; r < n; r++)
            {
                double ady = Math.Abs(Unsafe.Add(ref tRef, r) - yMean);
                if (ady > yMaxAbs) yMaxAbs = ady;
            }
            if (!(yMaxAbs > 0.0)) { Array.Clear(scores, 0, p); return; }
            double syyScaled = 0.0;
            for (int r = 0; r < n; r++)
            {
                double ys = (Unsafe.Add(ref tRef, r) - yMean) / yMaxAbs;
                syyScaled += ys * ys;
            }
            double yNorm = Math.Sqrt(syyScaled);
            if (!(yNorm > 0.0)) { Array.Clear(scores, 0, p); return; }

            for (int j = 0; j < p; j++)
            {
                double x0 = Unsafe.Add(ref dRef, j);
                double xMin = x0, xMax = x0, xMean = 0.0;
                for (int r = 0; r < n; r++)
                {
                    double v = Unsafe.Add(ref dRef, r * p + j);
                    if (v < xMin) xMin = v;
                    if (v > xMax) xMax = v;
                    xMean += v;
                }
                if (xMax == xMin) { scores[j] = 0.0; continue; }
                xMean /= n;
                double xMaxAbs = 0.0;
                for (int r = 0; r < n; r++)
                {
                    double adx = Math.Abs(Unsafe.Add(ref dRef, r * p + j) - xMean);
                    if (adx > xMaxAbs) xMaxAbs = adx;
                }
                if (!(xMaxAbs > 0.0)) { scores[j] = 0.0; continue; }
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
            float yMin = tRef, yMax = tRef;
            double yMean = 0.0;
            for (int r = 0; r < n; r++)
            {
                float v = Unsafe.Add(ref tRef, r);
                if (v < yMin) yMin = v;
                if (v > yMax) yMax = v;
                yMean += v;
            }
            if (yMax == yMin) { Array.Clear(scores, 0, p); return; }
            yMean /= n;
            double yMaxAbs = 0.0;
            for (int r = 0; r < n; r++)
            {
                double ady = Math.Abs(Unsafe.Add(ref tRef, r) - yMean);
                if (ady > yMaxAbs) yMaxAbs = ady;
            }
            if (!(yMaxAbs > 0.0)) { Array.Clear(scores, 0, p); return; }
            double syyScaled = 0.0;
            for (int r = 0; r < n; r++)
            {
                double ys = (Unsafe.Add(ref tRef, r) - yMean) / yMaxAbs;
                syyScaled += ys * ys;
            }
            double yNorm = Math.Sqrt(syyScaled);
            if (!(yNorm > 0.0)) { Array.Clear(scores, 0, p); return; }

            for (int j = 0; j < p; j++)
            {
                float x0 = Unsafe.Add(ref dRef, j);
                float xMin = x0, xMax = x0;
                double xMean = 0.0;
                for (int r = 0; r < n; r++)
                {
                    float v = Unsafe.Add(ref dRef, r * p + j);
                    if (v < xMin) xMin = v;
                    if (v > xMax) xMax = v;
                    xMean += v;
                }
                if (xMax == xMin) { scores[j] = 0.0; continue; }
                xMean /= n;
                double xMaxAbs = 0.0;
                for (int r = 0; r < n; r++)
                {
                    double adx = Math.Abs(Unsafe.Add(ref dRef, r * p + j) - xMean);
                    if (adx > xMaxAbs) xMaxAbs = adx;
                }
                if (!(xMaxAbs > 0.0)) { scores[j] = 0.0; continue; }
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
        throw new NotSupportedException("AntColonySelector does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("AntColonySelector has not been fitted.");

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
