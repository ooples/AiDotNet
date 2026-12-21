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
/// Ant Colony Optimization for feature selection.
/// </summary>
/// <remarks>
/// <para>
/// Ant Colony Optimization (ACO) is a swarm intelligence algorithm inspired by how ants
/// find optimal paths using pheromone trails. In feature selection, ants construct feature
/// subsets, and pheromone is deposited on good feature combinations.
/// </para>
/// <para><b>For Beginners:</b> Imagine ants searching for food. When an ant finds a good path,
/// it leaves a scent (pheromone) that attracts other ants. Over time, better paths get
/// stronger scents. Here, "paths" are feature subsets, and "food quality" is model performance.
/// Features that are part of good subsets accumulate more pheromone and are more likely to be selected.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type for calculations.</typeparam>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class AntColonyFS<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, ISupervisedFeatureSelector<T>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;
    private readonly int _nAnts;
    private readonly int _nIterations;
    private readonly double _alpha; // Pheromone importance
    private readonly double _beta; // Heuristic importance
    private readonly double _evaporationRate;
    private readonly Func<Matrix<T>, Vector<T>, int[], T>? _scorer;
    private readonly int? _randomState;

    private Vector<T>? _featureScores;
    private Vector<T>? _pheromones;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    /// <inheritdoc />
    public int NFeaturesToSelect => _nFeaturesToSelect;
    public Vector<T>? FeatureScores => _featureScores;
    public Vector<T>? Pheromones => _pheromones;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public AntColonyFS(
        int nFeaturesToSelect = 10,
        int nAnts = 30,
        int nIterations = 50,
        double alpha = 1.0,
        double beta = 2.0,
        double evaporationRate = 0.1,
        Func<Matrix<T>, Vector<T>, int[], T>? scorer = null,
        int? randomState = null,
        int[]? columnIndices = null)
        : base(columnIndices)
    {
        if (nFeaturesToSelect < 1)
            throw new ArgumentException("Number of features must be at least 1.", nameof(nFeaturesToSelect));

        _nFeaturesToSelect = nFeaturesToSelect;
        _nAnts = nAnts;
        _nIterations = nIterations;
        _alpha = alpha;
        _beta = beta;
        _evaporationRate = evaporationRate;
        _scorer = scorer;
        _randomState = randomState;
    }

    /// <inheritdoc />
    protected override void FitCore(Matrix<T> data)
    {
        throw new InvalidOperationException(
            "AntColonyFS requires target values. Use Fit(Matrix<T> data, Vector<T> target) instead.");
    }

    /// <inheritdoc />
    public void Fit(Matrix<T> data, Vector<T> target)
    {
        if (data.Rows != target.Length)
            throw new ArgumentException("Target length must match rows in data.");

        _nInputFeatures = data.Columns;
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

        // Compute initial heuristic (correlation-based)
        var heuristic = ComputeHeuristic(data, target, p);

        // Initialize pheromones
        var pheromones = PreprocessingTensorOps.Filled(new[] { p }, NumOps.One);

        int[] bestSolution = Enumerable.Range(0, Math.Min(_nFeaturesToSelect, p)).ToArray();
        T bestFitness = NumOps.FromDouble(double.NegativeInfinity);
        T zero = NumOps.Zero;
        T minimumDeposit = NumOps.FromDouble(0.01);
        T keep = NumOps.FromDouble(1 - _evaporationRate);
        T alpha = NumOps.FromDouble(_alpha);
        T beta = NumOps.FromDouble(_beta);
        T two = NumOps.FromDouble(2);
        T minimumElite = NumOps.FromDouble(0.02);

        // ACO iterations
        for (int iter = 0; iter < _nIterations; iter++)
        {
            var antSolutions = new List<int[]>();
            var deposits = new T[_nAnts];

            // Each ant constructs a solution (tau^alpha eta^beta is fixed while the ants build)
            var weights = Engine.TensorMultiply(
                Engine.TensorPower(pheromones, alpha),
                Engine.TensorPower(heuristic, beta));
            for (int ant = 0; ant < _nAnts; ant++)
            {
                var solution = ConstructSolution(p, weights, random);
                antSolutions.Add(solution);
                T fitness = scorer(data, target, solution);
                deposits[ant] = WrapperScoringOps.IsAbove(fitness, zero) ? fitness : minimumDeposit;

                if (WrapperScoringOps.IsAbove(fitness, bestFitness))
                {
                    bestFitness = fitness;
                    bestSolution = (int[])solution.Clone();
                }
            }

            // Update pheromones: evaporation, then each ant deposits its fitness (at least 0.01) on its features
            pheromones = Engine.TensorMultiplyScalar(pheromones, keep);
            var depositRow = Engine.Reshape(new Tensor<T>(deposits, new[] { _nAnts }), new[] { 1, _nAnts });
            pheromones = Engine.TensorAdd(pheromones, Engine.Reshape(
                Engine.TensorMatMul(depositRow, WrapperScoringOps.MembershipRows<T>(antSolutions, p)), new[] { p }));

            // Elitist strategy: extra deposit for best solution (2 x its fitness, 0.02 when that is not positive)
            var bestMembership = WrapperScoringOps.Membership<T>(bestSolution, p);
            var eliteDeposit = WrapperScoringOps.IsAbove(bestFitness, zero)
                ? Engine.TensorMultiplyScalar(Engine.TensorMultiplyScalar(bestMembership, bestFitness), two)
                : Engine.TensorMultiplyScalar(bestMembership, minimumElite);
            pheromones = Engine.TensorAdd(pheromones, eliteDeposit);
        }

        _pheromones = pheromones.ToVector();
        _featureScores = pheromones.ToVector();
        _selectedIndices = bestSolution.OrderBy(x => x).ToArray();

        IsFitted = true;
    }

    private int[] ConstructSolution(int p, Tensor<T> weights, Random random)
    {
        var selected = new HashSet<int>();
        int numToSelect = Math.Min(_nFeaturesToSelect, p);
        var available = PreprocessingTensorOps.Filled(new[] { p }, NumOps.One);
        T limit = PreprocessingTensorOps.Tolerance<T>(1e-10);

        while (selected.Count < numToSelect)
        {
            // Compute selection probabilities tau^alpha eta^beta of the features not yet selected
            var probabilities = Engine.TensorMultiply(weights, available);
            T sum = Engine.TensorSum(probabilities);

            int chosen;
            if (WrapperScoringOps.IsBelow(sum, limit))
            {
                // Random selection if all probabilities are zero
                var remaining = Enumerable.Range(0, p).Where(j => !selected.Contains(j)).ToList();
                if (remaining.Count == 0)
                    break;
                chosen = remaining[random.Next(remaining.Count)];
            }
            else
            {
                // Roulette wheel selection: the first unselected feature whose cumulative probability reaches the
                // threshold (none when rounding leaves the total just short; the ant then draws again)
                T threshold = WrapperScoringOps.Multiply(WrapperScoringOps.Scalar<T>(random.NextDouble()), sum);
                var reached = Engine.TensorMultiply(
                    PreprocessingTensorOps.AtLeast(Engine.TensorCumSum(probabilities, 0), threshold), available);
                var positions = PreprocessingTensorOps.MaskPositions(reached);
                if (positions.Length == 0)
                    continue;
                chosen = positions[0];
            }

            selected.Add(chosen);
            available = Engine.TensorSubtract(available, WrapperScoringOps.Membership<T>(new[] { chosen }, p));
        }

        return selected.ToArray();
    }

    private Tensor<T> ComputeHeuristic(Matrix<T> data, Vector<T> target, int p)
    {
        // |Pearson r| with the target plus a small value to avoid zero
        var correlations = WrapperScoringOps.AbsTargetCorrelations(data, target, Enumerable.Range(0, p).ToArray());
        return Engine.TensorAddScalar(correlations, NumOps.FromDouble(0.01));
    }

    private T DefaultScorer(Matrix<T> data, Vector<T> target, int[] featureIndices)
    {
        if (featureIndices.Length == 0)
            return NumOps.FromDouble(double.NegativeInfinity);

        // Simple correlation-based score: mean |Pearson r| with the target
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
            throw new InvalidOperationException("AntColonyFS has not been fitted.");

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

        double[] corr = ArrayPool<double>.Shared.Rent(p);
        double[] heurPow = ArrayPool<double>.Shared.Rent(p);
        double[] pheromones = ArrayPool<double>.Shared.Rent(p);
        double[] weights = ArrayPool<double>.Shared.Rent(p);
        double[] deposit = ArrayPool<double>.Shared.Rent(p);
        bool[] available = ArrayPool<bool>.Shared.Rent(p);
        int[] antSol = ArrayPool<int>.Shared.Rent(numToSelect);
        int[] availPos = ArrayPool<int>.Shared.Rent(p);
        int[] bestSolution = new int[numToSelect];
        try
        {
            ComputeAbsTargetCorrelationsCpuFast(data, target, n, p, corr);
            for (int j = 0; j < p; j++)
            {
                pheromones[j] = 1.0;
                heurPow[j] = Math.Pow(corr[j] + 0.01, _beta);
            }
            for (int j = 0; j < numToSelect; j++) bestSolution[j] = j;

            double bestFitness = double.NegativeInfinity;
            double keep = 1.0 - _evaporationRate;

            for (int iter = 0; iter < _nIterations; iter++)
            {
                for (int j = 0; j < p; j++)
                    weights[j] = Math.Pow(pheromones[j], _alpha) * heurPow[j];
                Array.Clear(deposit, 0, p);

                for (int ant = 0; ant < _nAnts; ant++)
                {
                    for (int j = 0; j < p; j++) available[j] = true;
                    int selCount = 0;
                    double sumCorr = 0.0;

                    while (selCount < numToSelect)
                    {
                        double sumW = 0.0;
                        int availCount = 0;
                        for (int j = 0; j < p; j++)
                        {
                            if (available[j])
                            {
                                sumW += weights[j];
                                availPos[availCount++] = j;
                            }
                        }

                        int chosen = -1;
                        if (sumW < 1e-10)
                        {
                            if (availCount == 0) break;
                            chosen = availPos[random.Next(availCount)];
                        }
                        else
                        {
                            double threshold = random.NextDouble() * sumW;
                            double cum = 0.0;
                            for (int a = 0; a < availCount; a++)
                            {
                                int idx = availPos[a];
                                cum += weights[idx];
                                if (cum >= threshold)
                                {
                                    chosen = idx;
                                    break;
                                }
                            }
                            if (chosen < 0) continue;
                        }

                        available[chosen] = false;
                        antSol[selCount++] = chosen;
                        sumCorr += corr[chosen];
                    }

                    double antFit = selCount > 0 ? sumCorr / selCount : double.NegativeInfinity;
                    double antDep = antFit > 0.0 ? antFit : 0.01;
                    for (int s = 0; s < selCount; s++)
                        deposit[antSol[s]] += antDep;

                    if (antFit > bestFitness)
                    {
                        bestFitness = antFit;
                        Array.Copy(antSol, bestSolution, selCount);
                    }
                }

                for (int j = 0; j < p; j++)
                    pheromones[j] = pheromones[j] * keep + deposit[j];

                double eliteDep = bestFitness > 0.0 ? bestFitness * 2.0 : 0.02;
                for (int s = 0; s < numToSelect; s++)
                    pheromones[bestSolution[s]] += eliteDep;
            }

            var pherVec = new Vector<T>(p);
            var scoreVec = new Vector<T>(p);
            var pherSpan = pherVec.AsWritableSpan();
            var scoreSpan = scoreVec.AsWritableSpan();
            if (typeof(T) == typeof(double))
            {
                ref double pRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(pherSpan));
                ref double sRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(scoreSpan));
                for (int j = 0; j < p; j++)
                {
                    double v = pheromones[j];
                    Unsafe.Add(ref pRef, j) = v;
                    Unsafe.Add(ref sRef, j) = v;
                }
            }
            else
            {
                ref float pRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(pherSpan));
                ref float sRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(scoreSpan));
                for (int j = 0; j < p; j++)
                {
                    float v = (float)pheromones[j];
                    Unsafe.Add(ref pRef, j) = v;
                    Unsafe.Add(ref sRef, j) = v;
                }
            }
            _pheromones = pherVec;
            _featureScores = scoreVec;
            Array.Sort(bestSolution);
            _selectedIndices = bestSolution;
            IsFitted = true;
        }
        finally
        {
            ArrayPool<double>.Shared.Return(corr);
            ArrayPool<double>.Shared.Return(heurPow);
            ArrayPool<double>.Shared.Return(pheromones);
            ArrayPool<double>.Shared.Return(weights);
            ArrayPool<double>.Shared.Return(deposit);
            ArrayPool<bool>.Shared.Return(available);
            ArrayPool<int>.Shared.Return(antSol);
            ArrayPool<int>.Shared.Return(availPos);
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
        int n = data.Rows, p = data.Columns, k = selectedIndices.Length;
        var result = new Matrix<T>(n, k);
        if (k == 0) return result;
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
            if (n == 0) return result;
            ref T srcRef = ref MemoryMarshal.GetReference(data.AsSpan());
            ref T dstRef = ref MemoryMarshal.GetReference(result.AsWritableSpan());
            for (int r = 0; r < n; r++)
            {
                int srcRow = r * p, dstRow = r * k;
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
        throw new NotSupportedException("AntColonyFS does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("AntColonyFS has not been fitted.");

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
