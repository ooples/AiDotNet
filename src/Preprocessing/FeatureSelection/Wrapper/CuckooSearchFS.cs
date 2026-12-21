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
/// Cuckoo Search algorithm for feature selection optimization.
/// </summary>
/// <remarks>
/// <para>
/// Inspired by the brood parasitism of cuckoo birds. Uses Levy flights
/// for exploration and replaces worst nests to evolve better solutions.
/// </para>
/// <para><b>For Beginners:</b> Like cuckoos laying eggs in other birds' nests,
/// this algorithm places new solutions and keeps the best ones. Levy flights
/// (long occasional jumps) help escape local optima.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type for calculations.</typeparam>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class CuckooSearchFS<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, ISupervisedFeatureSelector<T>, IFixedCountFeatureSelector<T>
{
    private readonly int _populationSize;
    private readonly int _nIterations;
    private readonly double _discoveryProbability;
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

    public CuckooSearchFS(
        int nFeaturesToSelect = 10,
        int populationSize = 25,
        int nIterations = 100,
        double discoveryProbability = 0.25,
        Func<Matrix<T>, Vector<T>, bool[], T>? fitnessFunc = null,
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
        _discoveryProbability = discoveryProbability;
        _fitnessFunc = fitnessFunc;
        _randomState = randomState;
    }

    /// <inheritdoc />
    protected override void FitCore(Matrix<T> data)
    {
        throw new InvalidOperationException(
            "CuckooSearchFS requires target values. Use Fit(Matrix<T> data, Vector<T> target) instead.");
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

        // Initialize nests (population)
        var nests = new List<(bool[] Solution, T Fitness)>();
        for (int i = 0; i < _populationSize; i++)
        {
            var solution = new bool[p];
            int nSelected = random.Next(1, Math.Min(_nFeaturesToSelect + 3, p));
            var indices = Enumerable.Range(0, p).OrderBy(_ => random.Next()).Take(nSelected).ToList();
            foreach (int idx in indices)
                solution[idx] = true;

            T fitness = EvaluateFitness(data, target, solution);
            nests.Add((solution, fitness));
        }

        var importances = PreprocessingTensorOps.Filled(new[] { p }, NumOps.Zero);
        int bestNest = PreprocessingTensorOps.FirstArgMax(Fitnesses(nests));
        _bestFitness = nests[bestNest].Fitness;
        var bestSolution = nests[bestNest].Solution;

        // Main Cuckoo Search loop
        for (int iter = 0; iter < _nIterations; iter++)
        {
            // Generate new solutions via Levy flights
            for (int i = 0; i < _populationSize; i++)
            {
                var newSolution = LevyFlight(nests[i].Solution, bestSolution, p, random);

                // Ensure at least one feature
                if (!newSolution.Any(b => b))
                    newSolution[random.Next(p)] = true;

                T newFitness = EvaluateFitness(data, target, newSolution);

                // Update feature importances
                importances = Engine.TensorAdd(importances, WrapperScoringOps.ScoreSums(
                    new[] { WrapperScoringOps.Positions(newSolution) }, WrapperScoringOps.FromList(new[] { newFitness }), p));

                // Replace if better
                if (WrapperScoringOps.IsAbove(newFitness, nests[i].Fitness))
                {
                    nests[i] = (newSolution, newFitness);
                    if (WrapperScoringOps.IsAbove(newFitness, _bestFitness))
                    {
                        _bestFitness = newFitness;
                        bestSolution = (bool[])newSolution.Clone();
                    }
                }
            }

            // Abandon worst nests (discovery)
            // By increasing fitness, the earlier nest first among ties
            var sorted = PreprocessingTensorOps.StableOrder(Fitnesses(nests), descending: false)
                .Select(k => nests[k]).ToList();
            int nToAbandon = (int)(_populationSize * _discoveryProbability);

            for (int i = 0; i < nToAbandon; i++)
            {
                var newSolution = new bool[p];
                int nSelected = random.Next(1, Math.Min(_nFeaturesToSelect + 3, p));
                var indices = Enumerable.Range(0, p).OrderBy(_ => random.Next()).Take(nSelected).ToList();
                foreach (int idx in indices)
                    newSolution[idx] = true;

                T newFitness = EvaluateFitness(data, target, newSolution);
                sorted[i] = (newSolution, newFitness);
            }

            nests = sorted;
        }

        // Select from best solution
        var selectedList = new List<int>();
        for (int j = 0; j < p; j++)
            if (bestSolution[j])
                selectedList.Add(j);

        if (selectedList.Count > _nFeaturesToSelect)
        {
            // By decreasing accumulated importance, the lower index first among ties
            var candidates = selectedList.ToArray();
            selectedList = PreprocessingTensorOps.TopKIndicesSorted(
                WrapperScoringOps.Gather(importances, candidates), _nFeaturesToSelect)
                .Select(position => candidates[position])
                .ToList();
        }

        _featureImportances = importances.ToVector();
        _selectedIndices = selectedList.OrderBy(x => x).ToArray();
        IsFitted = true;
    }

    private static Tensor<T> Fitnesses(List<(bool[] Solution, T Fitness)> members) =>
        WrapperScoringOps.FromList(members.Select(m => m.Fitness).ToList());

    private bool[] LevyFlight(bool[] current, bool[] best, int p, Random random)
    {
        var result = new bool[p];

        for (int j = 0; j < p; j++)
        {
            // Levy flight: occasional large jumps
            double levy = LevyDistribution(random);
            double step = levy * (best[j] ? 1 : -1) * 0.1;

            // Probabilistic update
            double prob = 1.0 / (1.0 + Math.Exp(-step));
            if (random.NextDouble() < prob)
                result[j] = current[j];
            else
                result[j] = !current[j];

            // Bias toward best solution
            if (random.NextDouble() < 0.3)
                result[j] = best[j];
        }

        return result;
    }

    private double LevyDistribution(Random random)
    {
        // Mantegna's algorithm for Levy stable distribution
        double sigma = Math.Pow(
            (SpecialFunctions.Gamma(1.5) * Math.Sin(Math.PI * 0.5 / 2)) /
            (SpecialFunctions.Gamma(0.75) * 0.5 * Math.Pow(2, 0.25)),
            2);

        double u = GaussianRandom(random) * sigma;
        double v = Math.Abs(GaussianRandom(random));

        return u / Math.Pow(v, 0.5);
    }

    private double GaussianRandom(Random random)
    {
        double u1 = 1.0 - random.NextDouble();
        double u2 = 1.0 - random.NextDouble();
        return Math.Sqrt(-2.0 * Math.Log(u1)) * Math.Sin(2.0 * Math.PI * u2);
    }

    private static class SpecialFunctions
    {
        public static double Gamma(double x)
        {
            // Lanczos approximation
            double[] g = { 76.18009172947146, -86.50532032941677, 24.01409824083091,
                          -1.231739572450155, 0.1208650973866179e-2, -0.5395239384953e-5 };

            double y = x;
            double tmp = x + 5.5;
            tmp -= (x + 0.5) * Math.Log(tmp);
            double ser = 1.000000000190015;
            for (int j = 0; j < 6; j++)
                ser += g[j] / ++y;

            return Math.Exp(-tmp + Math.Log(2.5066282746310005 * ser / x));
        }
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
            throw new InvalidOperationException("CuckooSearchFS has not been fitted.");

        if (Engine.GetType() == typeof(CpuEngine)
            && !GraphMode.IsActive
            && GradientTape<T>.Current is null
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            return SelectColumnsCpuFast(data, _selectedIndices);
        }

        return PreprocessingTensorOps.SelectColumns(data, _selectedIndices);
    }

    private static readonly double CachedLevySigma = Math.Pow(
        (SpecialFunctions.Gamma(1.5) * Math.Sin(Math.PI * 0.5 / 2)) /
        (SpecialFunctions.Gamma(0.75) * 0.5 * Math.Pow(2, 0.25)),
        2);

    private void FitCpuFast(Matrix<T> data, Vector<T> target, int p)
    {
        int n = data.Rows;
        int pop = _populationSize;
        var random = _randomState.HasValue
            ? RandomHelper.CreateSeededRandom(_randomState.Value)
            : RandomHelper.CreateSecureRandom();

        double[] corr = ArrayPool<double>.Shared.Rent(p);
        byte[] nests = ArrayPool<byte>.Shared.Rent(pop * p);
        byte[] sortedNests = ArrayPool<byte>.Shared.Rent(pop * p);
        double[] fitness = ArrayPool<double>.Shared.Rent(pop);
        double[] sortedFitness = ArrayPool<double>.Shared.Rent(pop);
        byte[] bestSolution = ArrayPool<byte>.Shared.Rent(p);
        byte[] newSol = ArrayPool<byte>.Shared.Rent(p);
        double[] importances = ArrayPool<double>.Shared.Rent(p);
        int[] randKeys = ArrayPool<int>.Shared.Rent(p);
        int[] featIdx = ArrayPool<int>.Shared.Rent(p);
        int[] popOrder = ArrayPool<int>.Shared.Rent(pop);
        try
        {
            ComputeAbsTargetCorrelationsCpuFast(data, target, n, p, corr);
            Array.Clear(importances, 0, p);

            int maxInitSel = Math.Min(_nFeaturesToSelect + 3, p);
            int bestNest = 0;
            for (int i = 0; i < pop; i++)
            {
                int rowOff = i * p;
                Array.Clear(nests, rowOff, p);
                int nSelected = random.Next(1, maxInitSel);
                for (int j = 0; j < p; j++) { randKeys[j] = random.Next(); featIdx[j] = j; }
                Array.Sort(featIdx, 0, p, Comparer<int>.Create((a, b) =>
                {
                    int cmp = randKeys[a].CompareTo(randKeys[b]);
                    return cmp != 0 ? cmp : a.CompareTo(b);
                }));
                for (int k = 0; k < nSelected; k++)
                    nests[rowOff + featIdx[k]] = 1;

                double f = EvaluateFitnessCpuFast(nests, rowOff, p, corr, _nFeaturesToSelect);
                fitness[i] = f;
                if (f > fitness[bestNest]) bestNest = i;
            }

            double bestFitness = fitness[bestNest];
            Buffer.BlockCopy(nests, bestNest * p, bestSolution, 0, p);
            int nToAbandon = (int)(pop * _discoveryProbability);
            double sigma = CachedLevySigma;
            const double TwoPi = 2.0 * Math.PI;

            for (int iter = 0; iter < _nIterations; iter++)
            {
                for (int i = 0; i < pop; i++)
                {
                    int rowOff = i * p;
                    int ones = 0;
                    for (int j = 0; j < p; j++)
                    {
                        double u1 = 1.0 - random.NextDouble();
                        double u2 = 1.0 - random.NextDouble();
                        double u = Math.Sqrt(-2.0 * Math.Log(u1)) * Math.Sin(TwoPi * u2) * sigma;
                        double v1 = 1.0 - random.NextDouble();
                        double v2 = 1.0 - random.NextDouble();
                        double v = Math.Abs(Math.Sqrt(-2.0 * Math.Log(v1)) * Math.Sin(TwoPi * v2));
                        double levy = u / Math.Pow(v, 0.5);
                        double step = levy * (bestSolution[j] != 0 ? 1.0 : -1.0) * 0.1;
                        double prob = 1.0 / (1.0 + Math.Exp(-step));
                        byte bit = random.NextDouble() < prob ? nests[rowOff + j] : (byte)(1 - nests[rowOff + j]);
                        if (random.NextDouble() < 0.3)
                            bit = bestSolution[j];
                        newSol[j] = bit;
                        ones += bit;
                    }

                    if (ones == 0)
                        newSol[random.Next(p)] = 1;

                    double newFit = EvaluateFitnessCpuFast(newSol, 0, p, corr, _nFeaturesToSelect);
                    for (int j = 0; j < p; j++)
                        if (newSol[j] != 0) importances[j] += newFit;

                    if (newFit > fitness[i])
                    {
                        Buffer.BlockCopy(newSol, 0, nests, rowOff, p);
                        fitness[i] = newFit;
                        if (newFit > bestFitness)
                        {
                            bestFitness = newFit;
                            Buffer.BlockCopy(newSol, 0, bestSolution, 0, p);
                        }
                    }
                }

                for (int i = 0; i < pop; i++) popOrder[i] = i;
                Array.Sort(popOrder, 0, pop, Comparer<int>.Create((a, b) =>
                {
                    int cmp = fitness[a].CompareTo(fitness[b]);
                    return cmp != 0 ? cmp : a.CompareTo(b);
                }));

                for (int i = 0; i < pop; i++)
                {
                    int src = popOrder[i];
                    Buffer.BlockCopy(nests, src * p, sortedNests, i * p, p);
                    sortedFitness[i] = fitness[src];
                }

                for (int i = 0; i < nToAbandon; i++)
                {
                    int rowOff = i * p;
                    Array.Clear(sortedNests, rowOff, p);
                    int nSelected = random.Next(1, maxInitSel);
                    for (int j = 0; j < p; j++) { randKeys[j] = random.Next(); featIdx[j] = j; }
                    Array.Sort(featIdx, 0, p, Comparer<int>.Create((a, b) =>
                    {
                        int cmp = randKeys[a].CompareTo(randKeys[b]);
                        return cmp != 0 ? cmp : a.CompareTo(b);
                    }));
                    for (int k = 0; k < nSelected; k++)
                        sortedNests[rowOff + featIdx[k]] = 1;
                    sortedFitness[i] = EvaluateFitnessCpuFast(sortedNests, rowOff, p, corr, _nFeaturesToSelect);
                }

                Buffer.BlockCopy(sortedNests, 0, nests, 0, pop * p);
                Array.Copy(sortedFitness, fitness, pop);
            }

            _bestFitness = NumOps.FromDouble(bestFitness);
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

            int selCount = 0;
            for (int j = 0; j < p; j++)
                if (bestSolution[j] != 0) selCount++;

            if (selCount > _nFeaturesToSelect)
            {
                int[] cand = new int[selCount];
                int pos = 0;
                for (int j = 0; j < p; j++)
                    if (bestSolution[j] != 0) cand[pos++] = j;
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
            else
            {
                var selected = new int[selCount];
                int pos = 0;
                for (int j = 0; j < p; j++)
                    if (bestSolution[j] != 0) selected[pos++] = j;
                _selectedIndices = selected;
            }

            IsFitted = true;
        }
        finally
        {
            ArrayPool<double>.Shared.Return(corr);
            ArrayPool<byte>.Shared.Return(nests);
            ArrayPool<byte>.Shared.Return(sortedNests);
            ArrayPool<double>.Shared.Return(fitness);
            ArrayPool<double>.Shared.Return(sortedFitness);
            ArrayPool<byte>.Shared.Return(bestSolution);
            ArrayPool<byte>.Shared.Return(newSol);
            ArrayPool<double>.Shared.Return(importances);
            ArrayPool<int>.Shared.Return(randKeys);
            ArrayPool<int>.Shared.Return(featIdx);
            ArrayPool<int>.Shared.Return(popOrder);
        }
    }

    private static double EvaluateFitnessCpuFast(
        byte[] mask, int rowOff, int p, double[] corr, int nFeaturesToSelect)
    {
        int cnt = 0;
        double sum = 0.0;
        for (int j = 0; j < p; j++)
        {
            if (mask[rowOff + j] != 0)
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
        throw new NotSupportedException("CuckooSearchFS does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("CuckooSearchFS has not been fitted.");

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
