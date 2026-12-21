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
/// Salp Swarm Algorithm (SSA) for feature selection.
/// </summary>
/// <remarks>
/// <para>
/// The Salp Swarm Algorithm is inspired by the swarming behavior of salps in oceans.
/// Salps form a chain where the leader follows the food source and followers follow
/// the salp ahead of them.
/// </para>
/// <para><b>For Beginners:</b> Salps are sea creatures that form chains. The first
/// salp (leader) moves toward the best food, while others follow in line. This
/// creates a balance between exploring new areas and exploiting known good spots,
/// which helps find the best feature combinations.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type for calculations.</typeparam>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class SalpSwarm<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, ISupervisedFeatureSelector<T>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;
    private readonly int _populationSize;
    private readonly int _nIterations;
    private readonly int? _randomState;

    private Vector<T>? _featureScores;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    /// <inheritdoc />
    public int NFeaturesToSelect => _nFeaturesToSelect;
    public int PopulationSize => _populationSize;
    public int NIterations => _nIterations;
    public Vector<T>? FeatureScores => _featureScores;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public SalpSwarm(
        int nFeaturesToSelect = 10,
        int populationSize = 30,
        int nIterations = 100,
        int? randomState = null,
        int[]? columnIndices = null)
        : base(columnIndices)
    {
        if (nFeaturesToSelect < 1)
            throw new ArgumentException("Number of features must be at least 1.", nameof(nFeaturesToSelect));
        if (populationSize < 2)
            throw new ArgumentException("Population size must be at least 2.", nameof(populationSize));

        _nFeaturesToSelect = nFeaturesToSelect;
        _populationSize = populationSize;
        _nIterations = nIterations;
        _randomState = randomState;
    }

    /// <inheritdoc />
    protected override void FitCore(Matrix<T> data)
    {
        throw new InvalidOperationException(
            "SalpSwarm requires target values. Use Fit(Matrix<T> data, Vector<T> target) instead.");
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

        var random = _randomState.HasValue
            ? RandomHelper.CreateSeededRandom(_randomState.Value)
            : RandomHelper.CreateSecureRandom();

        var scores = PopulationSearchOps.AbsTargetCorrelations(data, target, NumOps.Zero);
        _featureScores = scores.ToVector();

        // Initialize salp positions
        var positions = PopulationSearchOps.Uniform<T>(random, _populationSize, p);
        var fitness = PopulationSearchOps.ThresholdFitness(positions, scores, _nFeaturesToSelect, 0.1);

        // The food source is the best solution found so far
        int bestIdx = PopulationSearchOps.ArgMax(fitness);
        var foodFitness = PopulationSearchOps.At(fitness, bestIdx);
        var foodPosition = PopulationSearchOps.Row(positions, bestIdx);
        int nLeaders = _populationSize / 2;

        // Main loop (Mirjalili et al. 2017): the chain moves against the food found up to the previous iteration
        for (int iter = 0; iter < _nIterations; iter++)
        {
            double c1 = LeaderCoefficient(iter, _nIterations);

            // Per leader and dimension: c2 then c3, in the order of the scalar draws
            var draws = nLeaders > 0 ? PopulationSearchOps.Uniform<T>(random, nLeaders, p, 2) : null;
            positions = MoveChain(positions, foodPosition, draws, c1);
            fitness = PopulationSearchOps.ThresholdFitness(positions, scores, _nFeaturesToSelect, 0.1);

            int iterBest = PopulationSearchOps.ArgMax(fitness);
            var iterBestFitness = PopulationSearchOps.At(fitness, iterBest);
            if (PopulationSearchOps.Greater(iterBestFitness, foodFitness))
            {
                foodFitness = iterBestFitness;
                foodPosition = PopulationSearchOps.Row(positions, iterBest);
            }
        }

        // Extract selected features from food position
        _selectedIndices = PreprocessingTensorOps.TopKIndicesSorted(
            Engine.TensorMultiply(foodPosition, scores), _nFeaturesToSelect);

        IsFitted = true;
    }

    /// <summary>
    /// c1 = 2 exp(-(4 l / L)^2) of Mirjalili et al. (2017, eq. 3.2) for the 1-based iteration l =
    /// <paramref name="iter"/> + 1 of <paramref name="iterations"/>.
    /// </summary>
    internal static double LeaderCoefficient(int iter, int iterations) =>
        2 * Math.Exp(-Math.Pow(4.0 * (iter + 1) / iterations, 2));

    /// <summary>
    /// One move of the salp chain. The first <c>draws.Shape[0]</c> salps lead: x_j = F_j + c1 c2 when c3 &lt; 0.5
    /// and F_j - c1 c2 otherwise (bounds [0, 1]); every follower i moves to (x_i + x_{i-1}) / 2 using the salp ahead
    /// as already moved. Positions are clamped to [0, 1]. <paramref name="draws"/> is [leaders, p, 2] (c2, c3).
    /// </summary>
    internal static Tensor<T> MoveChain(Tensor<T> positions, Tensor<T> food, Tensor<T>? draws, double c1)
    {
        var engine = AiDotNetEngine.Current;
        var ops = MathHelper.GetNumericOperations<T>();
        int m = positions.Shape[0];
        int p = positions.Shape[1];
        int nLeaders = draws?.Shape[0] ?? 0;

        if (draws is not null && nLeaders > 0)
        {
            var leaderShape = new[] { nLeaders, p };
            var c2 = engine.Reshape(engine.TensorSlice(draws, new[] { 0, 0, 0 }, new[] { nLeaders, p, 1 }), leaderShape);
            var c3 = engine.Reshape(engine.TensorSlice(draws, new[] { 0, 0, 1 }, new[] { nLeaders, p, 1 }), leaderShape);
            var step = engine.TensorMultiplyScalar(c2, ops.FromDouble(c1));
            var sign = engine.TensorWhere(
                engine.TensorLessThan(c3, ops.FromDouble(0.5)),
                PreprocessingTensorOps.Filled(leaderShape, ops.One),
                PreprocessingTensorOps.Filled(leaderShape, ops.FromDouble(-1)));
            var foodRows = engine.TensorBroadcastTo(engine.Reshape(food, new[] { 1, p }), leaderShape);
            var leaders = PopulationSearchOps.Clamp01(engine.TensorAdd(foodRows, engine.TensorMultiply(sign, step)));
            positions = nLeaders == m
                ? leaders
                : engine.TensorConcatenate(
                    new[] { leaders, engine.TensorSlice(positions, new[] { nLeaders, 0 }, new[] { m - nLeaders, p }) }, 0);
        }

        // Followers: Newton's law of motion with v0 = 0 reduces to the midpoint of each salp and the one ahead
        T half = ops.FromDouble(0.5);
        var ahead = nLeaders > 0 ? PopulationSearchOps.Row(positions, nLeaders - 1) : null;
        var rows = new List<Tensor<T>>(m);
        for (int i = 0; i < m; i++)
        {
            var row = PopulationSearchOps.Row(positions, i);
            if (i >= nLeaders && ahead is not null)
                row = PopulationSearchOps.Clamp01(engine.TensorMultiplyScalar(engine.TensorAdd(row, ahead), half));
            rows.Add(engine.Reshape(row, new[] { 1, p }));
            ahead = row;
        }

        return engine.TensorConcatenate(rows.ToArray(), 0);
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
            throw new InvalidOperationException("SalpSwarm has not been fitted.");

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
        int m = _populationSize;
        var random = _randomState.HasValue
            ? RandomHelper.CreateSeededRandom(_randomState.Value)
            : RandomHelper.CreateSecureRandom();

        double[] scores = ArrayPool<double>.Shared.Rent(p);
        double[] positions = ArrayPool<double>.Shared.Rent(m * p);
        double[] fitness = ArrayPool<double>.Shared.Rent(m);
        double[] foodPos = ArrayPool<double>.Shared.Rent(p);
        double[] weighted = ArrayPool<double>.Shared.Rent(p);
        try
        {
            ComputeAbsTargetCorrelationsCpuFast(data, target, n, p, scores);
            var scoreVec = new Vector<T>(p);
            var scoreSpan = scoreVec.AsWritableSpan();
            if (typeof(T) == typeof(double))
            {
                ref double sRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(scoreSpan));
                for (int j = 0; j < p; j++) Unsafe.Add(ref sRef, j) = scores[j];
            }
            else
            {
                ref float sRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(scoreSpan));
                for (int j = 0; j < p; j++) Unsafe.Add(ref sRef, j) = (float)scores[j];
            }
            _featureScores = scoreVec;

            int total = m * p;
            for (int i = 0; i < total; i++)
                positions[i] = random.NextDouble();

            int bestIdx = 0;
            for (int i = 0; i < m; i++)
            {
                double f = EvaluateThresholdFitness(positions, i * p, p, scores, _nFeaturesToSelect, 0.1);
                fitness[i] = f;
                if (f > fitness[bestIdx]) bestIdx = i;
            }

            double foodFitness = fitness[bestIdx];
            Array.Copy(positions, bestIdx * p, foodPos, 0, p);
            int nLeaders = m / 2;

            for (int iter = 0; iter < _nIterations; iter++)
            {
                double c1 = LeaderCoefficient(iter, _nIterations);

                for (int i = 0; i < nLeaders; i++)
                {
                    int rowOff = i * p;
                    for (int j = 0; j < p; j++)
                    {
                        double c2 = random.NextDouble();
                        double c3 = random.NextDouble();
                        double step = c2 * c1;
                        double next = c3 < 0.5 ? foodPos[j] + step : foodPos[j] - step;
                        positions[rowOff + j] = next < 0.0 ? 0.0 : (next > 1.0 ? 1.0 : next);
                    }
                }

                for (int i = nLeaders; i < m; i++)
                {
                    if (i == 0) continue;
                    int rowOff = i * p;
                    int prevOff = (i - 1) * p;
                    for (int j = 0; j < p; j++)
                    {
                        double next = (positions[rowOff + j] + positions[prevOff + j]) * 0.5;
                        positions[rowOff + j] = next < 0.0 ? 0.0 : (next > 1.0 ? 1.0 : next);
                    }
                }

                int iterBest = 0;
                for (int i = 0; i < m; i++)
                {
                    double f = EvaluateThresholdFitness(positions, i * p, p, scores, _nFeaturesToSelect, 0.1);
                    fitness[i] = f;
                    if (f > fitness[iterBest]) iterBest = i;
                }

                if (fitness[iterBest] > foodFitness)
                {
                    foodFitness = fitness[iterBest];
                    Array.Copy(positions, iterBest * p, foodPos, 0, p);
                }
            }

            for (int j = 0; j < p; j++)
                weighted[j] = foodPos[j] * scores[j];

            int numToSelect = Math.Min(_nFeaturesToSelect, p);
            int[] order = new int[p];
            for (int j = 0; j < p; j++) order[j] = j;
            Array.Sort(order, (a, b) =>
            {
                int cmp = weighted[b].CompareTo(weighted[a]);
                return cmp != 0 ? cmp : a.CompareTo(b);
            });
            var selected = new int[numToSelect];
            Array.Copy(order, selected, numToSelect);
            Array.Sort(selected);
            _selectedIndices = selected;
            IsFitted = true;
        }
        finally
        {
            ArrayPool<double>.Shared.Return(scores);
            ArrayPool<double>.Shared.Return(positions);
            ArrayPool<double>.Shared.Return(fitness);
            ArrayPool<double>.Shared.Return(foodPos);
            ArrayPool<double>.Shared.Return(weighted);
        }
    }

    private static double EvaluateThresholdFitness(
        double[] row, int rowOff, int p, double[] scores, int targetCount, double penalty)
    {
        int count = 0;
        double sum = 0.0;
        for (int j = 0; j < p; j++)
        {
            if (row[rowOff + j] > 0.5)
            {
                count++;
                sum += scores[j];
            }
        }
        return count == 0 ? 0.0 : sum / count - Math.Abs(count - targetCount) * penalty;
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
        throw new NotSupportedException("SalpSwarm does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("SalpSwarm has not been fitted.");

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
