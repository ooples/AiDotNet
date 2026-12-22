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
/// Whale Optimization Algorithm (WOA) for feature selection.
/// </summary>
/// <remarks>
/// <para>
/// WOA mimics the bubble-net hunting strategy of humpback whales. It uses
/// encircling prey, bubble-net attacking, and random search phases.
/// </para>
/// <para><b>For Beginners:</b> Humpback whales hunt by swimming in spirals,
/// creating a "net" of bubbles around fish. This algorithm mimics that spiral
/// approach to find good solutions. It balances exploring new areas (random
/// search) with refining promising ones (spiral update).
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type for calculations.</typeparam>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class WhaleOptimization<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, ISupervisedFeatureSelector<T>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;
    private readonly int _populationSize;
    private readonly int _maxIterations;
    private readonly double _spiralConstant;
    private readonly int? _randomState;

    private Vector<T>? _featureScores;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    /// <inheritdoc />
    public int NFeaturesToSelect => _nFeaturesToSelect;
    public int PopulationSize => _populationSize;
    public int MaxIterations => _maxIterations;
    public double SpiralConstant => _spiralConstant;
    public Vector<T>? FeatureScores => _featureScores;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public WhaleOptimization(
        int nFeaturesToSelect = 10,
        int populationSize = 30,
        int maxIterations = 50,
        double spiralConstant = 1.0,
        int? randomState = null,
        int[]? columnIndices = null)
        : base(columnIndices)
    {
        if (nFeaturesToSelect < 1)
            throw new ArgumentException("Number of features must be at least 1.", nameof(nFeaturesToSelect));
        if (populationSize < 2)
            throw new ArgumentException("Population size must be at least 2.", nameof(populationSize));
        if (maxIterations < 1)
            throw new ArgumentException("Max iterations must be at least 1.", nameof(maxIterations));

        _nFeaturesToSelect = nFeaturesToSelect;
        _populationSize = populationSize;
        _maxIterations = maxIterations;
        _spiralConstant = spiralConstant;
        _randomState = randomState;
    }

    /// <inheritdoc />
    protected override void FitCore(Matrix<T> data)
    {
        throw new InvalidOperationException(
            "WhaleOptimization requires target values. Use Fit(Matrix<T> data, Vector<T> target) instead.");
    }

    /// <inheritdoc />
    public void Fit(Matrix<T> data, Vector<T> target)
    {
        if (data.Rows != target.Length)
            throw new ArgumentException("Target length must match rows in data.");

        _nInputFeatures = data.Columns;
        int p = data.Columns;
        int targetCount = Math.Min(_nFeaturesToSelect, p);

        if (data.Rows > 0 && p > 0
            && Engine.GetType() == typeof(CpuEngine)
            && !GraphMode.IsActive
            && GradientTape<T>.Current is null
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            FitCpuFast(data, target, p, targetCount);
            return;
        }

        var random = _randomState.HasValue
            ? RandomHelper.CreateSeededRandom(_randomState.Value)
            : RandomHelper.CreateSecureRandom();

        var correlations = PopulationSearchOps.AbsTargetCorrelations(data, target, NumOps.Zero);

        // Initialize population
        var positions = PopulationSearchOps.Uniform<T>(random, _populationSize, p);
        var fitness = PopulationSearchOps.ThresholdFitness(positions, correlations, targetCount, 0.1);

        // The leader is the best solution found so far
        int bestIdx = PopulationSearchOps.ArgMax(fitness);
        var bestFitness = PopulationSearchOps.At(fitness, bestIdx);
        var bestPos = PopulationSearchOps.Row(positions, bestIdx);

        var randomWhales = new int[p];

        // Main loop (Mirjalili and Lewis 2016)
        for (int iter = 0; iter < _maxIterations; iter++)
        {
            // a falls linearly from 2 to 0, a2 from -1 to -2; the leader stays fixed while the pod moves
            double a = 2 - iter * 2.0 / _maxIterations;
            double a2 = -1 - (double)iter / _maxIterations;
            for (int i = 0; i < _populationSize; i++)
            {
                // r (for A), r2 (for C), the spiral draw and the strategy draw
                var draws = PopulationSearchOps.Uniform<T>(random, 4);
                Tensor<T>? randomWhale = null;
                if (Explores(draws, a))
                {
                    for (int j = 0; j < p; j++)
                        randomWhales[j] = random.Next(_populationSize);
                    randomWhale = PopulationSearchOps.GatherPerColumn(positions, randomWhales);
                }

                var moved = Move(PopulationSearchOps.Row(positions, i), bestPos, randomWhale, draws, a, a2, _spiralConstant);
                positions = PopulationSearchOps.ReplaceRow(positions, i, moved);
            }

            fitness = PopulationSearchOps.ThresholdFitness(positions, correlations, targetCount, 0.1);
            int iterBest = PopulationSearchOps.ArgMax(fitness);
            var iterBestFitness = PopulationSearchOps.At(fitness, iterBest);
            if (PopulationSearchOps.Greater(iterBestFitness, bestFitness))
            {
                bestFitness = iterBestFitness;
                bestPos = PopulationSearchOps.Row(positions, iterBest);
            }
        }

        _featureScores = bestPos.ToVector();

        int numToSelect = Math.Min(_nFeaturesToSelect, p);
        _selectedIndices = PreprocessingTensorOps.TopKIndicesSorted(bestPos, numToSelect);

        IsFitted = true;
    }

    /// <summary>
    /// True when a whale searches for prey around a random whale: the strategy draw is below 0.5 and |A| &gt;= 1, with
    /// A = 2 a r - a. <paramref name="draws"/> is (r, r2, spiral draw, strategy draw).
    /// </summary>
    internal static bool Explores(Tensor<T> draws, double a)
    {
        var engine = AiDotNetEngine.Current;
        var ops = MathHelper.GetNumericOperations<T>();
        var strategy = PopulationSearchOps.At(draws, 3);
        var coefficientA = PopulationSearchOps.Affine(PopulationSearchOps.At(draws, 0), 2 * a, -a);
        return PopulationSearchOps.Any(engine.TensorLessThan(strategy, ops.FromDouble(0.5)))
            && !PopulationSearchOps.Any(engine.TensorLessThan(engine.TensorAbs(coefficientA), ops.One));
    }

    /// <summary>
    /// One whale move. With A = 2 a r - a, C = 2 r2 and l = (a2 - 1) u + 1: when the strategy draw is below 0.5,
    /// X = L - A |C L - X| where L is the leader (|A| &lt; 1, encircling) or <paramref name="randomWhale"/> (search for
    /// prey); otherwise the bubble-net spiral X = |X* - X| e^(b l) cos(2 pi l) + X*. The result is clamped to [0, 1].
    /// </summary>
    internal static Tensor<T> Move(
        Tensor<T> position, Tensor<T> leader, Tensor<T>? randomWhale, Tensor<T> draws, double a, double a2, double b)
    {
        var engine = AiDotNetEngine.Current;
        var ops = MathHelper.GetNumericOperations<T>();
        var strategy = PopulationSearchOps.At(draws, 3);
        Tensor<T> moved;
        if (PopulationSearchOps.Any(engine.TensorLessThan(strategy, ops.FromDouble(0.5))))
        {
            var coefficientA = PopulationSearchOps.Affine(PopulationSearchOps.At(draws, 0), 2 * a, -a);
            var coefficientC = engine.TensorMultiplyScalar(PopulationSearchOps.At(draws, 1), ops.FromDouble(2));
            var reference = randomWhale ?? leader;
            var distance = engine.TensorAbs(engine.TensorSubtract(PopulationSearchOps.Scale(reference, coefficientC), position));
            moved = engine.TensorSubtract(reference, PopulationSearchOps.Scale(distance, coefficientA));
        }
        else
        {
            var l = PopulationSearchOps.Affine(PopulationSearchOps.At(draws, 2), a2 - 1, 1);
            var spiral = engine.TensorMultiply(
                engine.TensorExp(engine.TensorMultiplyScalar(l, ops.FromDouble(b))),
                engine.TensorCos(engine.TensorMultiplyScalar(l, ops.FromDouble(2 * Math.PI))));
            var distance = engine.TensorAbs(engine.TensorSubtract(leader, position));
            moved = engine.TensorAdd(PopulationSearchOps.Scale(distance, spiral), leader);
        }

        return PopulationSearchOps.Clamp01(moved);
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
            throw new InvalidOperationException("WhaleOptimization has not been fitted.");

        if (Engine.GetType() == typeof(CpuEngine)
            && !GraphMode.IsActive
            && GradientTape<T>.Current is null
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            return SelectColumnsCpuFast(data, _selectedIndices);
        }

        return PreprocessingTensorOps.SelectColumns(data, _selectedIndices);
    }

    private void FitCpuFast(Matrix<T> data, Vector<T> target, int p, int targetCount)
    {
        int n = data.Rows;
        int pop = _populationSize;
        var random = _randomState.HasValue
            ? RandomHelper.CreateSeededRandom(_randomState.Value)
            : RandomHelper.CreateSecureRandom();

        double[] correlations = ArrayPool<double>.Shared.Rent(p);
        double[] positions = ArrayPool<double>.Shared.Rent(pop * p);
        double[] fitness = ArrayPool<double>.Shared.Rent(pop);
        double[] bestPos = ArrayPool<double>.Shared.Rent(p);
        double[] refBuf = ArrayPool<double>.Shared.Rent(p);
        try
        {
            ComputeAbsTargetCorrelationsCpuFast(data, target, n, p, correlations);

            int total = pop * p;
            for (int i = 0; i < total; i++)
                positions[i] = random.NextDouble();

            int bestIdx = 0;
            for (int i = 0; i < pop; i++)
            {
                double f = EvaluateThresholdFitness(positions, i * p, p, correlations, targetCount, 0.1);
                fitness[i] = f;
                if (f > fitness[bestIdx]) bestIdx = i;
            }

            double bestFitness = fitness[bestIdx];
            Array.Copy(positions, bestIdx * p, bestPos, 0, p);
            const double TwoPi = 2.0 * Math.PI;

            for (int iter = 0; iter < _maxIterations; iter++)
            {
                double a = 2.0 - iter * 2.0 / _maxIterations;
                double a2 = -1.0 - (double)iter / _maxIterations;

                for (int i = 0; i < pop; i++)
                {
                    double d0 = random.NextDouble();
                    double d1 = random.NextDouble();
                    double d2 = random.NextDouble();
                    double d3 = random.NextDouble();

                    int rowOff = i * p;
                    if (d3 < 0.5)
                    {
                        double coeffA = 2.0 * a * d0 - a;
                        double coeffC = 2.0 * d1;
                        bool explores = Math.Abs(coeffA) >= 1.0;
                        if (explores)
                        {
                            for (int j = 0; j < p; j++)
                                refBuf[j] = positions[random.Next(pop) * p + j];
                        }

                        double[] reference = explores ? refBuf : bestPos;
                        for (int j = 0; j < p; j++)
                        {
                            double rj = reference[j];
                            double moved = rj - coeffA * Math.Abs(coeffC * rj - positions[rowOff + j]);
                            positions[rowOff + j] = moved < 0.0 ? 0.0 : (moved > 1.0 ? 1.0 : moved);
                        }
                    }
                    else
                    {
                        double l = (a2 - 1.0) * d2 + 1.0;
                        double spiral = Math.Exp(_spiralConstant * l) * Math.Cos(TwoPi * l);
                        for (int j = 0; j < p; j++)
                        {
                            double bj = bestPos[j];
                            double moved = Math.Abs(bj - positions[rowOff + j]) * spiral + bj;
                            positions[rowOff + j] = moved < 0.0 ? 0.0 : (moved > 1.0 ? 1.0 : moved);
                        }
                    }
                }

                int iterBest = 0;
                for (int i = 0; i < pop; i++)
                {
                    double f = EvaluateThresholdFitness(positions, i * p, p, correlations, targetCount, 0.1);
                    fitness[i] = f;
                    if (f > fitness[iterBest]) iterBest = i;
                }

                if (fitness[iterBest] > bestFitness)
                {
                    bestFitness = fitness[iterBest];
                    Array.Copy(positions, iterBest * p, bestPos, 0, p);
                }
            }

            var scoreVec = new Vector<T>(p);
            var scoreSpan = scoreVec.AsWritableSpan();
            if (typeof(T) == typeof(double))
            {
                ref double sRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(scoreSpan));
                for (int j = 0; j < p; j++)
                    Unsafe.Add(ref sRef, j) = bestPos[j];
            }
            else
            {
                ref float sRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(scoreSpan));
                for (int j = 0; j < p; j++)
                    Unsafe.Add(ref sRef, j) = (float)bestPos[j];
            }
            _featureScores = scoreVec;

            int numToSelect = Math.Min(_nFeaturesToSelect, p);
            int[] order = new int[p];
            for (int j = 0; j < p; j++) order[j] = j;
            Array.Sort(order, (a, b) =>
            {
                int cmp = bestPos[b].CompareTo(bestPos[a]);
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
            ArrayPool<double>.Shared.Return(correlations);
            ArrayPool<double>.Shared.Return(positions);
            ArrayPool<double>.Shared.Return(fitness);
            ArrayPool<double>.Shared.Return(bestPos);
            ArrayPool<double>.Shared.Return(refBuf);
        }
    }

    private static double EvaluateThresholdFitness(
        double[] row, int rowOff, int p, double[] correlations, int targetCount, double penalty)
    {
        int count = 0;
        double sum = 0.0;
        for (int j = 0; j < p; j++)
        {
            if (row[rowOff + j] > 0.5)
            {
                count++;
                sum += correlations[j];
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
        throw new NotSupportedException("WhaleOptimization does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("WhaleOptimization has not been fitted.");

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
