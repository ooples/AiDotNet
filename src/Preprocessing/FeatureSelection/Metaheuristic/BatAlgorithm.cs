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
/// Bat Algorithm for feature selection.
/// </summary>
/// <remarks>
/// <para>
/// The Bat Algorithm mimics the echolocation behavior of bats. Bats adjust their
/// pulse frequency and loudness as they approach prey, which translates to
/// exploration-exploitation balance in optimization.
/// </para>
/// <para><b>For Beginners:</b> Bats use sound pulses to find food. When far from
/// prey, they use loud, low-frequency sounds. As they get closer, they use
/// quieter, higher-frequency sounds. This algorithm mimics that behavior -
/// exploring broadly at first, then focusing on promising areas.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type for calculations.</typeparam>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class BatAlgorithm<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, ISupervisedFeatureSelector<T>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;
    private readonly int _populationSize;
    private readonly int _maxIterations;
    private readonly double _frequencyMin;
    private readonly double _frequencyMax;
    private readonly int? _randomState;

    private Vector<T>? _featureScores;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    /// <inheritdoc />
    public int NFeaturesToSelect => _nFeaturesToSelect;
    public int PopulationSize => _populationSize;
    public int MaxIterations => _maxIterations;
    public Vector<T>? FeatureScores => _featureScores;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public BatAlgorithm(
        int nFeaturesToSelect = 10,
        int populationSize = 30,
        int maxIterations = 50,
        double frequencyMin = 0.0,
        double frequencyMax = 2.0,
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
        _frequencyMin = frequencyMin;
        _frequencyMax = frequencyMax;
        _randomState = randomState;
    }

    /// <inheritdoc />
    protected override void FitCore(Matrix<T> data)
    {
        throw new InvalidOperationException(
            "BatAlgorithm requires target values. Use Fit(Matrix<T> data, Vector<T> target) instead.");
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
        Func<Tensor<T>, Tensor<T>> evaluate = rows => PopulationSearchOps.ThresholdFitness(rows, correlations, targetCount, 0.1);

        // Initialize bats: per bat its position, then its loudness A0 in [0, 2) and pulse rate r0 in [0, 1)
        var init = PopulationSearchOps.Uniform<T>(random, _populationSize, p + 2);
        var swarm = new BatSwarm(
            engine.TensorSlice(init, new[] { 0, 0 }, new[] { _populationSize, p }),
            engine.TensorMultiplyScalar(
                engine.Reshape(engine.TensorSlice(init, new[] { 0, p }, new[] { _populationSize, 1 }), new[] { _populationSize }),
                NumOps.FromDouble(2)),
            engine.Reshape(engine.TensorSlice(init, new[] { 0, p + 1 }, new[] { _populationSize, 1 }), new[] { _populationSize }),
            evaluate);

        // r_i^t = r_i^0 (1 - exp(-gamma t)) for t = 1, 2, ... (t counts the iterations done, so r never starts at 0)
        var pulseFactors = PulseRateFactors(_maxIterations, Gamma);

        for (int iter = 0; iter < _maxIterations; iter++)
        {
            var pulseFactor = PopulationSearchOps.At(pulseFactors, iter);
            for (int i = 0; i < _populationSize; i++)
            {
                var frequencyDraw = PopulationSearchOps.Uniform<T>(random, 1);
                var pulseDraw = PopulationSearchOps.Uniform<T>(random, 1);
                Tensor<T>? walk = PopulationSearchOps.Greater(pulseDraw, PopulationSearchOps.At(swarm.PulseRate, i))
                    ? PopulationSearchOps.Affine(PopulationSearchOps.Uniform<T>(random, p), 2, -1)
                    : null;
                var acceptDraw = PopulationSearchOps.Uniform<T>(random, 1);
                swarm.Fly(i, frequencyDraw, walk, acceptDraw, _frequencyMin, _frequencyMax, pulseFactor);
            }
        }

        _featureScores = swarm.Best.ToVector();

        int numToSelect = Math.Min(_nFeaturesToSelect, p);
        _selectedIndices = PreprocessingTensorOps.TopKIndicesSorted(swarm.Best, numToSelect);

        IsFitted = true;
    }

    /// <summary>Loudness decay alpha of Yang (2010).</summary>
    internal const double Alpha = 0.9;

    /// <summary>Pulse-rate growth gamma of Yang (2010).</summary>
    internal const double Gamma = 0.9;

    /// <summary>The pulse-rate factors 1 - exp(-gamma t) for t = 1 .. <paramref name="iterations"/>.</summary>
    internal static Tensor<T> PulseRateFactors(int iterations, double gamma)
    {
        var engine = AiDotNetEngine.Current;
        var ops = MathHelper.GetNumericOperations<T>();
        var t = engine.TensorArange<T>(1, iterations + 1, 1);
        return PreprocessingTensorOps.OneMinus(engine.TensorExp(engine.TensorMultiplyScalar(t, ops.FromDouble(-gamma))));
    }

    /// <summary>
    /// The bat population of Yang (2010): positions, velocities, fitness, loudness A_i, pulse rates r_i (and their
    /// initial values r_i^0), and the best solution x*.
    /// </summary>
    internal sealed class BatSwarm
    {
        private readonly Func<Tensor<T>, Tensor<T>> _evaluate;

        public BatSwarm(Tensor<T> positions, Tensor<T> loudness, Tensor<T> initialPulseRate, Func<Tensor<T>, Tensor<T>> evaluate)
        {
            _evaluate = evaluate;
            Positions = positions;
            Velocities = new Tensor<T>(positions.Shape.ToArray());
            Fitness = evaluate(positions);
            Loudness = loudness;
            InitialPulseRate = initialPulseRate;
            PulseRate = initialPulseRate;
            int best = PopulationSearchOps.ArgMax(Fitness);
            Best = PopulationSearchOps.Row(positions, best);
            BestFitness = PopulationSearchOps.At(Fitness, best);
        }

        public Tensor<T> Positions { get; private set; }

        public Tensor<T> Velocities { get; private set; }

        public Tensor<T> Fitness { get; private set; }

        public Tensor<T> Loudness { get; private set; }

        public Tensor<T> InitialPulseRate { get; }

        public Tensor<T> PulseRate { get; private set; }

        public Tensor<T> Best { get; private set; }

        public Tensor<T> BestFitness { get; private set; }

        /// <summary>
        /// One move of bat <paramref name="i"/>: f_i = fmin + (fmax - fmin) beta, v_i += (x_i - x*) f_i, candidate
        /// x_i + v_i; or, when <paramref name="walk"/> (epsilon in [-1, 1]^d) is given because the pulse draw
        /// exceeded r_i, the local solution x* + epsilon * mean(A). Candidates are clamped to [0, 1]. The candidate
        /// replaces x_i only when it is better and the acceptance draw is below A_i; then A_i = alpha A_i and
        /// r_i = r_i^0 (1 - exp(-gamma t)). A rejected candidate leaves x_i, A_i and r_i as they were. x* tracks the
        /// best candidate seen.
        /// </summary>
        public void Fly(
            int i, Tensor<T> frequencyDraw, Tensor<T>? walk, Tensor<T> acceptDraw, double frequencyMin, double frequencyMax,
            Tensor<T> pulseFactor)
        {
            var engine = AiDotNetEngine.Current;
            var ops = MathHelper.GetNumericOperations<T>();
            int p = Positions.Shape[1];

            var frequency = PopulationSearchOps.Affine(frequencyDraw, frequencyMax - frequencyMin, frequencyMin);
            var position = PopulationSearchOps.Row(Positions, i);
            var velocity = engine.TensorAdd(
                PopulationSearchOps.Row(Velocities, i),
                PopulationSearchOps.Scale(engine.TensorSubtract(position, Best), frequency));
            Velocities = PopulationSearchOps.ReplaceRow(Velocities, i, velocity);

            var candidate = walk is null
                ? engine.TensorAdd(position, velocity)
                : engine.TensorAdd(Best, engine.TensorMultiplyScalar(walk, engine.TensorMean(Loudness)));
            candidate = PopulationSearchOps.Clamp01(candidate);
            var candidateFitness = _evaluate(engine.Reshape(candidate, new[] { 1, p }));

            if (PopulationSearchOps.Greater(PopulationSearchOps.At(Loudness, i), acceptDraw)
                && PopulationSearchOps.Greater(candidateFitness, PopulationSearchOps.At(Fitness, i)))
            {
                Positions = PopulationSearchOps.ReplaceRow(Positions, i, candidate);
                Fitness = PopulationSearchOps.ReplaceAt(Fitness, i, candidateFitness);
                Loudness = PopulationSearchOps.ReplaceAt(
                    Loudness, i, engine.TensorMultiplyScalar(PopulationSearchOps.At(Loudness, i), ops.FromDouble(Alpha)));
                PulseRate = PopulationSearchOps.ReplaceAt(
                    PulseRate, i, engine.TensorMultiply(PopulationSearchOps.At(InitialPulseRate, i), pulseFactor));
            }

            if (PopulationSearchOps.Greater(candidateFitness, BestFitness))
            {
                Best = candidate;
                BestFitness = candidateFitness;
            }
        }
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
            throw new InvalidOperationException("BatAlgorithm has not been fitted.");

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
        double[] velocities = ArrayPool<double>.Shared.Rent(pop * p);
        double[] fitness = ArrayPool<double>.Shared.Rent(pop);
        double[] loudness = ArrayPool<double>.Shared.Rent(pop);
        double[] initPulseRate = ArrayPool<double>.Shared.Rent(pop);
        double[] pulseRate = ArrayPool<double>.Shared.Rent(pop);
        double[] best = ArrayPool<double>.Shared.Rent(p);
        double[] candidate = ArrayPool<double>.Shared.Rent(p);
        double[] walk = ArrayPool<double>.Shared.Rent(p);
        try
        {
            ComputeAbsTargetCorrelationsCpuFast(data, target, n, p, correlations);
            Array.Clear(velocities, 0, pop * p);

            for (int i = 0; i < pop; i++)
            {
                int rowOff = i * p;
                for (int j = 0; j < p; j++)
                    positions[rowOff + j] = random.NextDouble();
                loudness[i] = 2.0 * random.NextDouble();
                double r0 = random.NextDouble();
                initPulseRate[i] = r0;
                pulseRate[i] = r0;
            }

            int bestIdx = 0;
            for (int i = 0; i < pop; i++)
            {
                double f = EvaluateThresholdFitness(positions, i * p, p, correlations, targetCount, 0.1);
                fitness[i] = f;
                if (f > fitness[bestIdx]) bestIdx = i;
            }

            double bestFitness = fitness[bestIdx];
            Array.Copy(positions, bestIdx * p, best, 0, p);

            double freqRange = _frequencyMax - _frequencyMin;
            for (int iter = 0; iter < _maxIterations; iter++)
            {
                double pulseFactor = 1.0 - Math.Exp(-Gamma * (iter + 1));
                for (int i = 0; i < pop; i++)
                {
                    double freqDraw = random.NextDouble();
                    double pulseDraw = random.NextDouble();
                    bool hasWalk = pulseDraw > pulseRate[i];
                    if (hasWalk)
                    {
                        for (int j = 0; j < p; j++)
                            walk[j] = 2.0 * random.NextDouble() - 1.0;
                    }
                    double acceptDraw = random.NextDouble();

                    double freq = _frequencyMin + freqRange * freqDraw;
                    int rowOff = i * p;
                    for (int j = 0; j < p; j++)
                        velocities[rowOff + j] += (positions[rowOff + j] - best[j]) * freq;

                    if (hasWalk)
                    {
                        double meanA = 0.0;
                        for (int k = 0; k < pop; k++)
                            meanA += loudness[k];
                        meanA /= pop;
                        for (int j = 0; j < p; j++)
                        {
                            double c = best[j] + walk[j] * meanA;
                            candidate[j] = c < 0.0 ? 0.0 : (c > 1.0 ? 1.0 : c);
                        }
                    }
                    else
                    {
                        for (int j = 0; j < p; j++)
                        {
                            double c = positions[rowOff + j] + velocities[rowOff + j];
                            candidate[j] = c < 0.0 ? 0.0 : (c > 1.0 ? 1.0 : c);
                        }
                    }

                    double candFit = EvaluateThresholdFitness(candidate, 0, p, correlations, targetCount, 0.1);
                    if (loudness[i] > acceptDraw && candFit > fitness[i])
                    {
                        Array.Copy(candidate, 0, positions, rowOff, p);
                        fitness[i] = candFit;
                        loudness[i] *= Alpha;
                        pulseRate[i] = initPulseRate[i] * pulseFactor;
                    }

                    if (candFit > bestFitness)
                    {
                        Array.Copy(candidate, 0, best, 0, p);
                        bestFitness = candFit;
                    }
                }
            }

            var scoreVec = new Vector<T>(p);
            var scoreSpan = scoreVec.AsWritableSpan();
            if (typeof(T) == typeof(double))
            {
                ref double sRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(scoreSpan));
                for (int j = 0; j < p; j++)
                    Unsafe.Add(ref sRef, j) = best[j];
            }
            else
            {
                ref float sRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(scoreSpan));
                for (int j = 0; j < p; j++)
                    Unsafe.Add(ref sRef, j) = (float)best[j];
            }
            _featureScores = scoreVec;

            int numToSelect = Math.Min(_nFeaturesToSelect, p);
            int[] order = new int[p];
            for (int j = 0; j < p; j++)
                order[j] = j;
            Array.Sort(order, (a, b) =>
            {
                int cmp = best[b].CompareTo(best[a]);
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
            ArrayPool<double>.Shared.Return(velocities);
            ArrayPool<double>.Shared.Return(fitness);
            ArrayPool<double>.Shared.Return(loudness);
            ArrayPool<double>.Shared.Return(initPulseRate);
            ArrayPool<double>.Shared.Return(pulseRate);
            ArrayPool<double>.Shared.Return(best);
            ArrayPool<double>.Shared.Return(candidate);
            ArrayPool<double>.Shared.Return(walk);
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
        throw new NotSupportedException("BatAlgorithm does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("BatAlgorithm has not been fitted.");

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
