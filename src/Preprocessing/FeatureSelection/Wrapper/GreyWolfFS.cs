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
/// Grey Wolf Optimizer for feature selection.
/// </summary>
/// <remarks>
/// <para>
/// Inspired by grey wolf pack hunting behavior with alpha, beta, delta leaders.
/// Wolves encircle prey (optimal solution) guided by the three best solutions.
/// </para>
/// <para><b>For Beginners:</b> Like wolves hunting together, this algorithm
/// uses the three best current solutions (alpha, beta, delta) to guide the
/// pack toward better feature combinations.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type for calculations.</typeparam>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class GreyWolfFS<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, ISupervisedFeatureSelector<T>, IFixedCountFeatureSelector<T>
{
    private readonly int _populationSize;
    private readonly int _nIterations;
    private readonly int _nFeaturesToSelect;
    private readonly int? _randomState;
    private readonly Func<Matrix<T>, Vector<T>, bool[], T>? _fitnessFunc;

    private Vector<T>? _featureImportances;
    private int[]? _selectedIndices;
    private int _nInputFeatures;
    private T _bestFitness = MathHelper.GetNumericOperations<T>().Zero;

    /// <inheritdoc />
    public int NFeaturesToSelect => _nFeaturesToSelect;
    public Vector<T>? FeatureImportances => _featureImportances;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    public T BestFitness => _bestFitness;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public GreyWolfFS(
        int nFeaturesToSelect = 10,
        int populationSize = 30,
        int nIterations = 100,
        Func<Matrix<T>, Vector<T>, bool[], T>? fitnessFunc = null,
        int? randomState = null,
        int[]? columnIndices = null)
        : base(columnIndices)
    {
        if (nFeaturesToSelect < 1)
            throw new ArgumentException("Number of features must be at least 1.", nameof(nFeaturesToSelect));
        if (populationSize < 4)
            throw new ArgumentException("Population size must be at least 4.", nameof(populationSize));

        _nFeaturesToSelect = nFeaturesToSelect;
        _populationSize = populationSize;
        _nIterations = nIterations;
        _fitnessFunc = fitnessFunc;
        _randomState = randomState;
    }

    /// <inheritdoc />
    protected override void FitCore(Matrix<T> data)
    {
        throw new InvalidOperationException(
            "GreyWolfFS requires target values. Use Fit(Matrix<T> data, Vector<T> target) instead.");
    }

    /// <inheritdoc />
    public void Fit(Matrix<T> data, Vector<T> target)
    {
        if (data.Rows != target.Length)
            throw new ArgumentException("Target length must match rows in data.");

        _nInputFeatures = data.Columns;
        int p = data.Columns;

        if (_fitnessFunc is null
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

        // Initialize wolves (population): positions uniform on [0, 1), drawn from the selector's generator in
        // master's order
        var wolves = new List<(Tensor<T> Position, T Fitness)>();
        for (int i = 0; i < _populationSize; i++)
        {
            var position = WrapperScoringOps.Draws<T>(random, p);
            var solution = PositionToSolution(position);
            T fitness = EvaluateFitness(data, target, solution);
            wolves.Add((position, fitness));
        }

        var importances = PreprocessingTensorOps.Filled(new[] { p }, NumOps.Zero);

        // Sort to get alpha, beta, delta
        wolves = SortByFitness(wolves);
        var alpha = wolves[0];
        var beta = wolves[1];
        var delta = wolves[2];
        _bestFitness = alpha.Fitness;
        T zero = NumOps.Zero;
        T one = NumOps.One;
        T third = NumOps.FromDouble(1.0 / 3);
        T two = NumOps.FromDouble(2);

        // Main GWO loop
        for (int iter = 0; iter < _nIterations; iter++)
        {
            double a = 2 - iter * (2.0 / _nIterations);  // Linearly decreasing from 2 to 0
            T twoA = WrapperScoringOps.Scalar<T>(2 * a);
            T minusA = WrapperScoringOps.Scalar<T>(-a);

            for (int i = 3; i < _populationSize; i++)
            {
                var wolf = wolves[i];

                // Each leader L pulls the wolf to L - A |C L - x| with A = 2 a r1 - a and C = 2 r2 (r1, r2 uniform on
                // [0, 1)); the new position is the mean of the three pulls, clamped to [0, 1]. The draws keep master's
                // order: per dimension, (r1, r2) for alpha, beta, then delta
                var draws = WrapperScoringOps.Draws<T>(random, 6 * p);
                var x1 = LeaderPull(alpha.Position, wolf.Position, twoA, minusA, two, draws, 0);
                var x2 = LeaderPull(beta.Position, wolf.Position, twoA, minusA, two, draws, 1);
                var x3 = LeaderPull(delta.Position, wolf.Position, twoA, minusA, two, draws, 2);
                var newPosition = Engine.TensorClamp(
                    Engine.TensorMultiplyScalar(Engine.TensorAdd(Engine.TensorAdd(x1, x2), x3), third), zero, one);

                var newSolution = PositionToSolution(newPosition);
                T newFitness = EvaluateFitness(data, target, newSolution);

                // Update feature importances
                importances = Engine.TensorAdd(importances, WrapperScoringOps.ScoreSums(
                    new[] { WrapperScoringOps.Positions(newSolution) }, WrapperScoringOps.FromList(new[] { newFitness }), p));

                wolves[i] = (newPosition, newFitness);
            }

            // Update alpha, beta, delta
            wolves = SortByFitness(wolves);
            if (WrapperScoringOps.IsAbove(wolves[0].Fitness, alpha.Fitness))
            {
                alpha = wolves[0];
                _bestFitness = alpha.Fitness;
            }
            if (WrapperScoringOps.IsAbove(wolves[1].Fitness, beta.Fitness))
                beta = wolves[1];
            if (WrapperScoringOps.IsAbove(wolves[2].Fitness, delta.Fitness))
                delta = wolves[2];
        }

        _featureImportances = importances.ToVector();

        // Select from best (alpha) solution
        var selectedList = WrapperScoringOps.Positions(PositionToSolution(alpha.Position));

        if (selectedList.Length > _nFeaturesToSelect)
        {
            selectedList = PreprocessingTensorOps.TopKIndicesSorted(
                WrapperScoringOps.Gather(importances, selectedList), _nFeaturesToSelect)
                .Select(position => selectedList[position])
                .ToArray();
        }
        else if (selectedList.Length == 0)
        {
            selectedList = PreprocessingTensorOps.TopKIndicesSorted(importances, Math.Min(_nFeaturesToSelect, p));
        }

        _selectedIndices = selectedList.OrderBy(x => x).ToArray();
        IsFitted = true;
    }

    private List<(Tensor<T> Position, T Fitness)> SortByFitness(List<(Tensor<T> Position, T Fitness)> wolves)
    {
        // By decreasing fitness, the earlier wolf first among ties
        var order = PreprocessingTensorOps.StableOrder(
            WrapperScoringOps.FromList(wolves.Select(w => w.Fitness).ToList()), descending: true);
        return order.Select(i => wolves[i]).ToList();
    }

    /// <summary>
    /// <c>L - A |C L - x|</c> with <c>A = 2 a r1 - a</c> and <c>C = 2 r2</c>, where (r1, r2) are the draws at
    /// <c>6 j + 2 leaderIndex</c> and <c>6 j + 2 leaderIndex + 1</c> of the [6 p] <paramref name="draws"/>.
    /// </summary>
    private Tensor<T> LeaderPull(Tensor<T> leader, Tensor<T> position, T twoA, T minusA, T two, Tensor<T> draws, int leaderIndex)
    {
        var coefficientA = WrapperScoringOps.Affine(WrapperScoringOps.Strided(draws, 6, 2 * leaderIndex), twoA, minusA);
        var coefficientC = Engine.TensorMultiplyScalar(WrapperScoringOps.Strided(draws, 6, 2 * leaderIndex + 1), two);
        var distance = Engine.TensorAbs(Engine.TensorSubtract(Engine.TensorMultiply(coefficientC, leader), position));
        return Engine.TensorSubtract(leader, Engine.TensorMultiply(coefficientA, distance));
    }

    private bool[] PositionToSolution(Tensor<T> position)
    {
        int length = position.Length;
        var solution = new bool[length];
        var above = new HashSet<int>(PreprocessingTensorOps.MaskPositions(
            Engine.TensorGreaterThan(position, NumOps.FromDouble(0.5))));

        // Ensure roughly nFeaturesToSelect features: by decreasing value, take those above 0.5 and at least the
        // requested number, at most nFeaturesToSelect + 3
        int count = 0;
        foreach (int idx in PreprocessingTensorOps.StableOrder(position, descending: true))
        {
            if (above.Contains(idx) || count < Math.Min(_nFeaturesToSelect, length))
            {
                solution[idx] = true;
                count++;
            }
            if (count >= _nFeaturesToSelect + 3) break;
        }

        return solution;
    }

    private T EvaluateFitness(Matrix<T> data, Vector<T> target, bool[] mask)
    {
        if (_fitnessFunc is not null)
            return _fitnessFunc(data, target, mask);

        var selected = WrapperScoringOps.Positions(mask);
        int nSelected = selected.Length;
        if (nSelected == 0) return NumOps.FromDouble(double.NegativeInfinity);

        // Mean |Pearson r| with the target, penalized for selecting more than the requested number of features
        double penalty = nSelected > _nFeaturesToSelect ? 0.1 * (nSelected - _nFeaturesToSelect) : 0;
        return NumOps.Subtract(WrapperScoringOps.MeanAbsTargetCorrelation(data, target, selected), NumOps.FromDouble(penalty));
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
            throw new InvalidOperationException("GreyWolfFS has not been fitted.");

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
        var random = _randomState.HasValue
            ? RandomHelper.CreateSeededRandom(_randomState.Value)
            : RandomHelper.CreateSecureRandom();

        double[] corr = ArrayPool<double>.Shared.Rent(p);
        double[] positions = ArrayPool<double>.Shared.Rent(pop * p);
        double[] sortedPositions = ArrayPool<double>.Shared.Rent(pop * p);
        double[] fitness = ArrayPool<double>.Shared.Rent(pop);
        double[] sortedFitness = ArrayPool<double>.Shared.Rent(pop);
        double[] alphaPos = ArrayPool<double>.Shared.Rent(p);
        double[] betaPos = ArrayPool<double>.Shared.Rent(p);
        double[] deltaPos = ArrayPool<double>.Shared.Rent(p);
        double[] importances = ArrayPool<double>.Shared.Rent(p);
        byte[] solBuf = ArrayPool<byte>.Shared.Rent(p);
        int[] featOrder = ArrayPool<int>.Shared.Rent(p);
        int[] popOrder = ArrayPool<int>.Shared.Rent(pop);
        try
        {
            ComputeAbsTargetCorrelationsCpuFast(data, target, n, p, corr);
            Array.Clear(importances, 0, p);

            for (int i = 0; i < pop; i++)
            {
                int rowOff = i * p;
                for (int j = 0; j < p; j++)
                    positions[rowOff + j] = random.NextDouble();
                PositionToSolutionCpuFast(positions, rowOff, p, _nFeaturesToSelect, featOrder, solBuf);
                fitness[i] = EvaluateFitnessCpuFast(solBuf, p, corr, _nFeaturesToSelect);
            }

            SortWolvesCpuFast(positions, sortedPositions, fitness, sortedFitness, pop, p, popOrder);
            double alphaFit = fitness[0];
            double betaFit = fitness[1];
            double deltaFit = fitness[2];
            Array.Copy(positions, 0, alphaPos, 0, p);
            Array.Copy(positions, p, betaPos, 0, p);
            Array.Copy(positions, 2 * p, deltaPos, 0, p);

            const double Third = 1.0 / 3.0;
            for (int iter = 0; iter < _nIterations; iter++)
            {
                double a = 2.0 - iter * (2.0 / _nIterations);
                double twoA = 2.0 * a;

                for (int i = 3; i < pop; i++)
                {
                    int rowOff = i * p;
                    for (int j = 0; j < p; j++)
                    {
                        double x = positions[rowOff + j];
                        double r1a = random.NextDouble();
                        double r2a = random.NextDouble();
                        double r1b = random.NextDouble();
                        double r2b = random.NextDouble();
                        double r1d = random.NextDouble();
                        double r2d = random.NextDouble();

                        double x1 = alphaPos[j] - (twoA * r1a - a) * Math.Abs(2.0 * r2a * alphaPos[j] - x);
                        double x2 = betaPos[j] - (twoA * r1b - a) * Math.Abs(2.0 * r2b * betaPos[j] - x);
                        double x3 = deltaPos[j] - (twoA * r1d - a) * Math.Abs(2.0 * r2d * deltaPos[j] - x);
                        double np = (x1 + x2 + x3) * Third;
                        positions[rowOff + j] = np < 0.0 ? 0.0 : (np > 1.0 ? 1.0 : np);
                    }

                    PositionToSolutionCpuFast(positions, rowOff, p, _nFeaturesToSelect, featOrder, solBuf);
                    double newFit = EvaluateFitnessCpuFast(solBuf, p, corr, _nFeaturesToSelect);
                    for (int j = 0; j < p; j++)
                        if (solBuf[j] != 0) importances[j] += newFit;
                    fitness[i] = newFit;
                }

                SortWolvesCpuFast(positions, sortedPositions, fitness, sortedFitness, pop, p, popOrder);
                if (fitness[0] > alphaFit)
                {
                    alphaFit = fitness[0];
                    Array.Copy(positions, 0, alphaPos, 0, p);
                }
                if (fitness[1] > betaFit)
                {
                    betaFit = fitness[1];
                    Array.Copy(positions, p, betaPos, 0, p);
                }
                if (fitness[2] > deltaFit)
                {
                    deltaFit = fitness[2];
                    Array.Copy(positions, 2 * p, deltaPos, 0, p);
                }
            }

            _bestFitness = NumOps.FromDouble(alphaFit);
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

            PositionToSolutionCpuFast(alphaPos, 0, p, _nFeaturesToSelect, featOrder, solBuf);
            int selCount = 0;
            for (int j = 0; j < p; j++)
                if (solBuf[j] != 0) selCount++;

            if (selCount > _nFeaturesToSelect)
            {
                int[] cand = new int[selCount];
                int pos = 0;
                for (int j = 0; j < p; j++)
                    if (solBuf[j] != 0) cand[pos++] = j;
                Array.Sort(cand, (a, b) =>
                {
                    int cmp = importances[b].CompareTo(importances[a]);
                    return cmp != 0 ? cmp : a.CompareTo(b);
                });
                var selected = new int[_nFeaturesToSelect];
                Array.Copy(cand, selected, _nFeaturesToSelect);
                Array.Sort(selected);
                _selectedIndices = selected;
            }
            else if (selCount == 0)
            {
                int numToSelect = Math.Min(_nFeaturesToSelect, p);
                int[] cand = new int[p];
                for (int j = 0; j < p; j++) cand[j] = j;
                Array.Sort(cand, (a, b) =>
                {
                    int cmp = importances[b].CompareTo(importances[a]);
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
                    if (solBuf[j] != 0) selected[pos++] = j;
                _selectedIndices = selected;
            }

            IsFitted = true;
        }
        finally
        {
            ArrayPool<double>.Shared.Return(corr);
            ArrayPool<double>.Shared.Return(positions);
            ArrayPool<double>.Shared.Return(sortedPositions);
            ArrayPool<double>.Shared.Return(fitness);
            ArrayPool<double>.Shared.Return(sortedFitness);
            ArrayPool<double>.Shared.Return(alphaPos);
            ArrayPool<double>.Shared.Return(betaPos);
            ArrayPool<double>.Shared.Return(deltaPos);
            ArrayPool<double>.Shared.Return(importances);
            ArrayPool<byte>.Shared.Return(solBuf);
            ArrayPool<int>.Shared.Return(featOrder);
            ArrayPool<int>.Shared.Return(popOrder);
        }
    }

    private static void SortWolvesCpuFast(
        double[] positions, double[] sortedPositions, double[] fitness, double[] sortedFitness,
        int pop, int p, int[] popOrder)
    {
        for (int i = 0; i < pop; i++) popOrder[i] = i;
        Array.Sort(popOrder, 0, pop, Comparer<int>.Create((a, b) =>
        {
            int cmp = fitness[b].CompareTo(fitness[a]);
            return cmp != 0 ? cmp : a.CompareTo(b);
        }));
        for (int i = 0; i < pop; i++)
        {
            int src = popOrder[i];
            Array.Copy(positions, src * p, sortedPositions, i * p, p);
            sortedFitness[i] = fitness[src];
        }
        Array.Copy(sortedPositions, positions, pop * p);
        Array.Copy(sortedFitness, fitness, pop);
    }

    private static void PositionToSolutionCpuFast(
        double[] positions, int rowOff, int p, int nFeaturesToSelect, int[] featOrder, byte[] solBuf)
    {
        Array.Clear(solBuf, 0, p);
        for (int j = 0; j < p; j++) featOrder[j] = j;
        Array.Sort(featOrder, 0, p, Comparer<int>.Create((a, b) =>
        {
            int cmp = positions[rowOff + b].CompareTo(positions[rowOff + a]);
            return cmp != 0 ? cmp : a.CompareTo(b);
        }));
        int minTake = Math.Min(nFeaturesToSelect, p);
        int maxTake = nFeaturesToSelect + 3;
        int count = 0;
        for (int i = 0; i < p; i++)
        {
            int idx = featOrder[i];
            if (positions[rowOff + idx] > 0.5 || count < minTake)
            {
                solBuf[idx] = 1;
                count++;
            }
            if (count >= maxTake) break;
        }
    }

    private static double EvaluateFitnessCpuFast(
        byte[] solBuf, int p, double[] corr, int nFeaturesToSelect)
    {
        int cnt = 0;
        double sum = 0.0;
        for (int j = 0; j < p; j++)
        {
            if (solBuf[j] != 0)
            {
                cnt++;
                sum += corr[j];
            }
        }
        if (cnt == 0) return double.NegativeInfinity;
        double penalty = cnt > nFeaturesToSelect ? 0.1 * (cnt - nFeaturesToSelect) : 0.0;
        return sum / cnt - penalty;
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
        throw new NotSupportedException("GreyWolfFS does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("GreyWolfFS has not been fitted.");

        var mask = new bool[_nInputFeatures];
        foreach (int idx in _selectedIndices)
            mask[idx] = true;

        return mask;
    }

    /// <inheritdoc />
    public override string[] GetFeatureNamesOut(string[]? inputFeatureNames = null)
    {
        if (_selectedIndices is null) return Array.Empty<string>();

        if (inputFeatureNames is null)
            return _selectedIndices.Select(i => $"Feature{i}").ToArray();

        return _selectedIndices
            .Where(i => i < inputFeatureNames.Length)
            .Select(i => inputFeatureNames[i])
            .ToArray();
    }
}
