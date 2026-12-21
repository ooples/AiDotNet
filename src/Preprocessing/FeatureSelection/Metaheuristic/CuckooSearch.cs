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
/// Cuckoo Search for feature selection.
/// </summary>
/// <remarks>
/// <para>
/// Cuckoo Search is inspired by the brood parasitism of cuckoo birds. Cuckoos
/// lay eggs in other birds' nests; if discovered, the host bird may abandon
/// the nest. This translates to solution replacement and exploration.
/// </para>
/// <para><b>For Beginners:</b> Cuckoos lay eggs in other birds' nests. If the
/// host bird finds the foreign egg, it throws it out and rebuilds. In optimization,
/// poor solutions are "discovered" and replaced with new random ones, while good
/// solutions survive and improve through Lévy flights (big random jumps).
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type for calculations.</typeparam>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class CuckooSearch<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, ISupervisedFeatureSelector<T>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;
    private readonly int _populationSize;
    private readonly int _maxIterations;
    private readonly double _discoveryRate;
    private readonly int? _randomState;

    private Vector<T>? _featureScores;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    /// <inheritdoc />
    public int NFeaturesToSelect => _nFeaturesToSelect;
    public int PopulationSize => _populationSize;
    public int MaxIterations => _maxIterations;
    public double DiscoveryRate => _discoveryRate;
    public Vector<T>? FeatureScores => _featureScores;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public CuckooSearch(
        int nFeaturesToSelect = 10,
        int populationSize = 25,
        int maxIterations = 50,
        double discoveryRate = 0.25,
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
        if (discoveryRate < 0 || discoveryRate > 1)
            throw new ArgumentException("Discovery rate must be between 0 and 1.", nameof(discoveryRate));

        _nFeaturesToSelect = nFeaturesToSelect;
        _populationSize = populationSize;
        _maxIterations = maxIterations;
        _discoveryRate = discoveryRate;
        _randomState = randomState;
    }

    /// <inheritdoc />
    protected override void FitCore(Matrix<T> data)
    {
        throw new InvalidOperationException(
            "CuckooSearch requires target values. Use Fit(Matrix<T> data, Vector<T> target) instead.");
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

        var engine = Engine;

        var random = _randomState.HasValue
            ? RandomHelper.CreateSeededRandom(_randomState.Value)
            : RandomHelper.CreateSecureRandom();

        var correlations = PopulationSearchOps.AbsTargetCorrelations(data, target, NumOps.Zero);

        // Initialize nests
        var nests = PopulationSearchOps.Uniform<T>(random, _populationSize, p);
        var fitness = PopulationSearchOps.ThresholdFitness(nests, correlations, targetCount, 0.1);

        // Find best nest
        int bestIdx = PopulationSearchOps.ArgMax(fitness);
        var bestFitness = PopulationSearchOps.At(fitness, bestIdx);
        var bestNest = PopulationSearchOps.Row(nests, bestIdx);

        int nAbandon = (int)(_populationSize * _discoveryRate);

        // Main loop
        for (int iter = 0; iter < _maxIterations; iter++)
        {
            // Get a cuckoo by Levy flights: per dimension two Box-Muller normals u, v from four uniforms, drawn in
            // the order of the scalar draws, and the step u * sigma / |v|^(1/beta)
            int cuckooIdx = random.Next(_populationSize);
            var draws = PopulationSearchOps.Uniform<double>(random, p, 4);
            var cuckoo = PopulationSearchOps.Row(nests, cuckooIdx);
            var step = LevyStep(draws, cuckoo, bestNest);
            var newSolution = PopulationSearchOps.Clamp01(engine.TensorAdd(cuckoo, step));
            var newFitness = PopulationSearchOps.ThresholdFitness(
                engine.Reshape(newSolution, new[] { 1, p }), correlations, targetCount, 0.1);

            // Replace a random nest if better
            int randomNest = random.Next(_populationSize);
            if (PopulationSearchOps.Greater(newFitness, PopulationSearchOps.At(fitness, randomNest)))
            {
                nests = PopulationSearchOps.ReplaceRow(nests, randomNest, newSolution);
                fitness = PopulationSearchOps.ReplaceAt(fitness, randomNest, newFitness);

                if (PopulationSearchOps.Greater(newFitness, bestFitness))
                {
                    bestFitness = newFitness;
                    bestNest = newSolution;
                }
            }

            // Abandon the worst nests (discovery) and build new ones at random
            if (nAbandon > 0)
            {
                var worstIndices = PreprocessingTensorOps.StableOrder(fitness, descending: false)
                    .Take(nAbandon)
                    .ToArray();
                var freshNests = PopulationSearchOps.Uniform<T>(random, nAbandon, p);
                var freshFitness = PopulationSearchOps.ThresholdFitness(freshNests, correlations, targetCount, 0.1);
                nests = PopulationSearchOps.ScatterRows(nests, worstIndices, freshNests);
                fitness = PopulationSearchOps.ScatterAt(fitness, worstIndices, freshFitness);

                // The first fresh nest that beats the best becomes the best, as with one comparison per nest
                int freshBest = PopulationSearchOps.ArgMax(freshFitness);
                var freshBestFitness = PopulationSearchOps.At(freshFitness, freshBest);
                if (PopulationSearchOps.Greater(freshBestFitness, bestFitness))
                {
                    bestFitness = freshBestFitness;
                    bestNest = PopulationSearchOps.Row(freshNests, freshBest);
                }
            }
        }

        _featureScores = bestNest.ToVector();

        int numToSelect = Math.Min(_nFeaturesToSelect, p);
        _selectedIndices = PreprocessingTensorOps.TopKIndicesSorted(bestNest, numToSelect);

        IsFitted = true;
    }

    private const double LevyBeta = 1.5;

    /// <summary>Mantegna's sigma for the Levy exponent beta = 1.5.</summary>
    private static readonly double MantegnaSigma = Math.Pow(
        Math.Exp(LogGamma(1 + LevyBeta)) * Math.Sin(Math.PI * LevyBeta / 2) /
        (Math.Exp(LogGamma((1 + LevyBeta) / 2)) * LevyBeta * Math.Pow(2, (LevyBeta - 1) / 2)),
        1 / LevyBeta);

    /// <summary>
    /// The Levy step 0.01 u sigma / |v|^(1/beta) (cuckoo - best) per dimension, with u and v the Box-Muller normals
    /// of columns 0-1 and 2-3 of <paramref name="draws"/> [p, 4]. The normals and the Levy factor are formed in
    /// double, as master does: in Half a draw within 2^-12 of 1 rounds to 1, so ln(u1) = 0 gave v = 0 and an
    /// infinite factor, and a dimension where the cuckoo sits on the best nest then stepped inf * 0 = NaN. A zero
    /// difference always steps 0.
    /// </summary>
    internal static Tensor<T> LevyStep(Tensor<double> draws, Tensor<T> cuckoo, Tensor<T> best)
    {
        var engine = AiDotNetEngine.Current;
        var ops = MathHelper.GetNumericOperations<T>();
        var u = engine.TensorMultiplyScalar(CuckooSearch<double>.GaussianFromUniforms(draws, 0), MantegnaSigma);
        var v = CuckooSearch<double>.GaussianFromUniforms(draws, 2);
        var levy = engine.TensorMultiplyScalar(
            engine.TensorDivide(u, engine.TensorPower(engine.TensorAbs(v), 1 / LevyBeta)), 0.01).Cast<T>();
        var difference = engine.TensorSubtract(cuckoo, best);
        return engine.TensorWhere(
            engine.TensorEquals(difference, ops.Zero), new Tensor<T>(new[] { cuckoo.Length }), engine.TensorMultiply(levy, difference));
    }

    /// <summary>
    /// Box-Muller normals sqrt(-2 ln(u1 + 1e-10)) cos(2 pi u2) from columns <paramref name="column"/> and
    /// <paramref name="column"/> + 1 of a [p, k] uniform tensor.
    /// </summary>
    internal static Tensor<T> GaussianFromUniforms(Tensor<T> draws, int column)
    {
        var engine = AiDotNetEngine.Current;
        var ops = MathHelper.GetNumericOperations<T>();
        int p = draws.Shape[0];
        var u1 = engine.Reshape(engine.TensorSlice(draws, new[] { 0, column }, new[] { p, 1 }), new[] { p });
        var u2 = engine.Reshape(engine.TensorSlice(draws, new[] { 0, column + 1 }, new[] { p, 1 }), new[] { p });
        var radius = engine.TensorSqrt(engine.TensorMultiplyScalar(
            engine.TensorLog(engine.TensorAddScalar(u1, PopulationSearchOps.Tiny<T>(1e-10))), ops.FromDouble(-2)));
        return engine.TensorMultiply(radius, engine.TensorCos(engine.TensorMultiplyScalar(u2, ops.FromDouble(2 * Math.PI))));
    }

    private static double LogGamma(double x)
    {
        double[] coef = { 76.18009172947146, -86.50532032941677,
                          24.01409824083091, -1.231739572450155,
                          0.1208650973866179e-2, -0.5395239384953e-5 };
        double y = x;
        double tmp = x + 5.5;
        tmp -= (x + 0.5) * Math.Log(tmp);
        double ser = 1.000000000190015;
        for (int j = 0; j < 6; j++)
            ser += coef[j] / ++y;
        return -tmp + Math.Log(2.5066282746310005 * ser / x);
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
            throw new InvalidOperationException("CuckooSearch has not been fitted.");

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
        double[] nests = ArrayPool<double>.Shared.Rent(pop * p);
        double[] fitness = ArrayPool<double>.Shared.Rent(pop);
        double[] bestNest = ArrayPool<double>.Shared.Rent(p);
        double[] newSol = ArrayPool<double>.Shared.Rent(p);
        int[] order = ArrayPool<int>.Shared.Rent(pop);
        try
        {
            ComputeAbsTargetCorrelationsCpuFast(data, target, n, p, correlations);

            int total = pop * p;
            for (int i = 0; i < total; i++)
                nests[i] = random.NextDouble();

            int bestIdx = 0;
            for (int i = 0; i < pop; i++)
            {
                double f = EvaluateThresholdFitness(nests, i * p, p, correlations, targetCount, 0.1);
                fitness[i] = f;
                if (f > fitness[bestIdx]) bestIdx = i;
            }

            double bestFitness = fitness[bestIdx];
            Array.Copy(nests, bestIdx * p, bestNest, 0, p);

            int nAbandon = (int)(pop * _discoveryRate);
            double invBeta = 1.0 / LevyBeta;
            const double TwoPi = 2.0 * Math.PI;

            for (int iter = 0; iter < _maxIterations; iter++)
            {
                int cuckooIdx = random.Next(pop);
                int cuckooOff = cuckooIdx * p;
                for (int j = 0; j < p; j++)
                {
                    double u1 = random.NextDouble();
                    double u2 = random.NextDouble();
                    double v1 = random.NextDouble();
                    double v2 = random.NextDouble();

                    double u = Math.Sqrt(-2.0 * Math.Log(u1 + 1e-10)) * Math.Cos(TwoPi * u2) * MantegnaSigma;
                    double v = Math.Sqrt(-2.0 * Math.Log(v1 + 1e-10)) * Math.Cos(TwoPi * v2);
                    double cVal = nests[cuckooOff + j];
                    double diff = cVal - bestNest[j];
                    double step = diff == 0.0 ? 0.0 : (0.01 * u / Math.Pow(Math.Abs(v), invBeta)) * diff;
                    double ns = cVal + step;
                    newSol[j] = ns < 0.0 ? 0.0 : (ns > 1.0 ? 1.0 : ns);
                }

                double newFit = EvaluateThresholdFitness(newSol, 0, p, correlations, targetCount, 0.1);
                int randomNest = random.Next(pop);
                if (newFit > fitness[randomNest])
                {
                    Array.Copy(newSol, 0, nests, randomNest * p, p);
                    fitness[randomNest] = newFit;
                    if (newFit > bestFitness)
                    {
                        bestFitness = newFit;
                        Array.Copy(newSol, 0, bestNest, 0, p);
                    }
                }

                if (nAbandon > 0)
                {
                    for (int i = 0; i < pop; i++) order[i] = i;
                    Array.Sort(order, 0, pop, Comparer<int>.Create((a, b) =>
                    {
                        int cmp = fitness[a].CompareTo(fitness[b]);
                        return cmp != 0 ? cmp : a.CompareTo(b);
                    }));

                    int freshBestIdx = -1;
                    double freshBestFit = double.NegativeInfinity;
                    for (int a = 0; a < nAbandon; a++)
                    {
                        int targetIdx = order[a];
                        int rowOff = targetIdx * p;
                        for (int j = 0; j < p; j++)
                            nests[rowOff + j] = random.NextDouble();

                        double f = EvaluateThresholdFitness(nests, rowOff, p, correlations, targetCount, 0.1);
                        fitness[targetIdx] = f;
                        if (freshBestIdx < 0 || f > freshBestFit)
                        {
                            freshBestFit = f;
                            freshBestIdx = targetIdx;
                        }
                    }

                    if (freshBestIdx >= 0 && freshBestFit > bestFitness)
                    {
                        bestFitness = freshBestFit;
                        Array.Copy(nests, freshBestIdx * p, bestNest, 0, p);
                    }
                }
            }

            var scoreVec = new Vector<T>(p);
            var scoreSpan = scoreVec.AsWritableSpan();
            if (typeof(T) == typeof(double))
            {
                ref double sRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(scoreSpan));
                for (int j = 0; j < p; j++)
                    Unsafe.Add(ref sRef, j) = bestNest[j];
            }
            else
            {
                ref float sRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(scoreSpan));
                for (int j = 0; j < p; j++)
                    Unsafe.Add(ref sRef, j) = (float)bestNest[j];
            }
            _featureScores = scoreVec;

            int numToSelect = Math.Min(_nFeaturesToSelect, p);
            int[] featOrder = new int[p];
            for (int j = 0; j < p; j++) featOrder[j] = j;
            Array.Sort(featOrder, (a, b) =>
            {
                int cmp = bestNest[b].CompareTo(bestNest[a]);
                return cmp != 0 ? cmp : a.CompareTo(b);
            });

            var selected = new int[numToSelect];
            Array.Copy(featOrder, selected, numToSelect);
            Array.Sort(selected);
            _selectedIndices = selected;
            IsFitted = true;
        }
        finally
        {
            ArrayPool<double>.Shared.Return(correlations);
            ArrayPool<double>.Shared.Return(nests);
            ArrayPool<double>.Shared.Return(fitness);
            ArrayPool<double>.Shared.Return(bestNest);
            ArrayPool<double>.Shared.Return(newSol);
            ArrayPool<int>.Shared.Return(order);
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
            if (!(yVar > 1e-10) || !(yMaxAbs > 0.0)) { Array.Clear(scores, 0, p); return; }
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
                if (!(xVar > 1e-10) || !(xMaxAbs > 0.0)) { scores[j] = 0.0; continue; }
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
            if (!(yVar > 1e-10) || !(yMaxAbs > 0.0)) { Array.Clear(scores, 0, p); return; }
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
                if (!(xVar > 1e-10) || !(xMaxAbs > 0.0)) { scores[j] = 0.0; continue; }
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
        throw new NotSupportedException("CuckooSearch does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("CuckooSearch has not been fitted.");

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
