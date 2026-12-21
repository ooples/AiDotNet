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
/// Particle Swarm Optimization for feature selection.
/// </summary>
/// <remarks>
/// <para>
/// Particle Swarm Optimization (PSO) simulates a swarm of particles moving through
/// the search space. Each particle represents a candidate feature subset and moves
/// based on its own best position and the swarm's best position.
/// </para>
/// <para><b>For Beginners:</b> Imagine a flock of birds searching for food. Each bird
/// remembers where it found the best food, and the flock shares information about
/// the best location found by any bird. They balance exploring new areas with
/// returning to known good spots. Here, "food" is the best feature subset.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type for calculations.</typeparam>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class ParticleSwarmFS<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, ISupervisedFeatureSelector<T>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;
    private readonly int _nParticles;
    private readonly int _nIterations;
    private readonly double _w; // Inertia weight
    private readonly double _c1; // Cognitive coefficient
    private readonly double _c2; // Social coefficient
    private readonly Func<Matrix<T>, Vector<T>, int[], T>? _scorer;
    private readonly int? _randomState;

    private Vector<T>? _featureScores;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    /// <inheritdoc />
    public int NFeaturesToSelect => _nFeaturesToSelect;
    public double InertiaWeight => _w;
    public double CognitiveCoefficient => _c1;
    public double SocialCoefficient => _c2;
    public Vector<T>? FeatureScores => _featureScores;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public ParticleSwarmFS(
        int nFeaturesToSelect = 10,
        int nParticles = 30,
        int nIterations = 100,
        double inertiaWeight = 0.7,
        double cognitiveCoefficient = 1.5,
        double socialCoefficient = 1.5,
        Func<Matrix<T>, Vector<T>, int[], T>? scorer = null,
        int? randomState = null,
        int[]? columnIndices = null)
        : base(columnIndices)
    {
        if (nFeaturesToSelect < 1)
            throw new ArgumentException("Number of features must be at least 1.", nameof(nFeaturesToSelect));

        _nFeaturesToSelect = nFeaturesToSelect;
        _nParticles = nParticles;
        _nIterations = nIterations;
        _w = inertiaWeight;
        _c1 = cognitiveCoefficient;
        _c2 = socialCoefficient;
        _scorer = scorer;
        _randomState = randomState;
    }

    /// <inheritdoc />
    protected override void FitCore(Matrix<T> data)
    {
        throw new InvalidOperationException(
            "ParticleSwarmFS requires target values. Use Fit(Matrix<T> data, Vector<T> target) instead.");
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

        // Initialize particles: positions uniform on [0, 1), velocities uniform on [-0.05, 0.05), drawn from the
        // selector's generator in master's order
        var positions = new Tensor<T>[_nParticles];
        var velocities = new Tensor<T>[_nParticles];
        var pBest = new Tensor<T>[_nParticles]; // Personal best positions
        var pBestFitness = new T[_nParticles];
        var gBest = PreprocessingTensorOps.Filled(new[] { p }, NumOps.Zero); // Global best position
        T gBestFitness = NumOps.FromDouble(double.NegativeInfinity);
        T inertia = NumOps.FromDouble(_w);
        T cognitive = NumOps.FromDouble(_c1);
        T social = NumOps.FromDouble(_c2);
        T zero = NumOps.Zero;
        T one = NumOps.One;
        T minusOne = NumOps.FromDouble(-1);
        T velocityScale = NumOps.FromDouble(0.1);
        T velocityOffset = NumOps.FromDouble(-0.05);

        // Initialize
        for (int i = 0; i < _nParticles; i++)
        {
            // Per dimension: the position draw, then the velocity draw (master's order)
            var draws = WrapperScoringOps.Draws<T>(random, 2 * p);
            positions[i] = WrapperScoringOps.Strided(draws, 2, 0);
            velocities[i] = WrapperScoringOps.Affine(WrapperScoringOps.Strided(draws, 2, 1), velocityScale, velocityOffset);
            pBest[i] = positions[i];

            pBestFitness[i] = EvaluatePosition(data, target, positions[i], scorer);

            if (WrapperScoringOps.IsAbove(pBestFitness[i], gBestFitness))
            {
                gBestFitness = pBestFitness[i];
                gBest = positions[i];
            }
        }

        // PSO main loop
        for (int iter = 0; iter < _nIterations; iter++)
        {
            for (int i = 0; i < _nParticles; i++)
            {
                // Update velocity: w v + c1 r1 (pBest - x) + c2 r2 (gBest - x), clamped to [-1, 1]
                // Per dimension: r1, then r2 (master's order)
                var draws = WrapperScoringOps.Draws<T>(random, 2 * p);
                var r1 = WrapperScoringOps.Strided(draws, 2, 0);
                var r2 = WrapperScoringOps.Strided(draws, 2, 1);
                var velocity = Engine.TensorAdd(Engine.TensorMultiplyScalar(velocities[i], inertia), Engine.TensorAdd(
                    Engine.TensorMultiplyScalar(Engine.TensorMultiply(r1, Engine.TensorSubtract(pBest[i], positions[i])), cognitive),
                    Engine.TensorMultiplyScalar(Engine.TensorMultiply(r2, Engine.TensorSubtract(gBest, positions[i])), social)));
                velocities[i] = Engine.TensorClamp(velocity, minusOne, one);

                // Update position, clamped to [0, 1]
                positions[i] = Engine.TensorClamp(Engine.TensorAdd(positions[i], velocities[i]), zero, one);

                // Evaluate new position
                T fitness = EvaluatePosition(data, target, positions[i], scorer);

                // Update personal best
                if (WrapperScoringOps.IsAbove(fitness, pBestFitness[i]))
                {
                    pBestFitness[i] = fitness;
                    pBest[i] = positions[i];

                    // Update global best
                    if (WrapperScoringOps.IsAbove(fitness, gBestFitness))
                    {
                        gBestFitness = fitness;
                        gBest = positions[i];
                    }
                }
            }
        }

        // Extract selected features from global best
        _featureScores = gBest.ToVector();
        int numToSelect = Math.Min(_nFeaturesToSelect, p);
        _selectedIndices = PreprocessingTensorOps.TopKIndicesSorted(gBest, numToSelect);

        IsFitted = true;
    }

    private T EvaluatePosition(Matrix<T> data, Vector<T> target, Tensor<T> position,
        Func<Matrix<T>, Vector<T>, int[], T> scorer)
    {
        // Convert continuous position to binary selection (threshold = 0.5)
        var selected = PreprocessingTensorOps.MaskPositions(Engine.TensorGreaterThan(position, NumOps.FromDouble(0.5)));

        // If no features selected, take top by position value
        if (selected.Length == 0)
            selected = new[] { PreprocessingTensorOps.FirstArgMax(position) };

        return scorer(data, target, selected);
    }

    private T DefaultScorer(Matrix<T> data, Vector<T> target, int[] featureIndices)
    {
        if (featureIndices.Length == 0)
            return NumOps.FromDouble(double.NegativeInfinity);

        // Correlation-based score: mean |Pearson r| with the target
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
            throw new InvalidOperationException("ParticleSwarmFS has not been fitted.");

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
        int nPart = _nParticles;
        var random = _randomState.HasValue
            ? RandomHelper.CreateSeededRandom(_randomState.Value)
            : RandomHelper.CreateSecureRandom();

        double[] corr = ArrayPool<double>.Shared.Rent(p);
        double[] positions = ArrayPool<double>.Shared.Rent(nPart * p);
        double[] velocities = ArrayPool<double>.Shared.Rent(nPart * p);
        double[] pBest = ArrayPool<double>.Shared.Rent(nPart * p);
        double[] pBestFit = ArrayPool<double>.Shared.Rent(nPart);
        double[] gBest = ArrayPool<double>.Shared.Rent(p);
        try
        {
            ComputeAbsTargetCorrelationsCpuFast(data, target, n, p, corr);
            Array.Clear(gBest, 0, p);
            double gBestFit = double.NegativeInfinity;

            for (int i = 0; i < nPart; i++)
            {
                int rowOff = i * p;
                for (int j = 0; j < p; j++)
                {
                    double pos = random.NextDouble();
                    double vel = random.NextDouble() * 0.1 - 0.05;
                    positions[rowOff + j] = pos;
                    velocities[rowOff + j] = vel;
                    pBest[rowOff + j] = pos;
                }

                double fit = EvaluatePositionCpuFast(positions, rowOff, p, corr);
                pBestFit[i] = fit;
                if (fit > gBestFit)
                {
                    gBestFit = fit;
                    Array.Copy(positions, rowOff, gBest, 0, p);
                }
            }

            for (int iter = 0; iter < _nIterations; iter++)
            {
                for (int i = 0; i < nPart; i++)
                {
                    int rowOff = i * p;
                    for (int j = 0; j < p; j++)
                    {
                        double r1 = random.NextDouble();
                        double r2 = random.NextDouble();
                        int idx = rowOff + j;
                        double pos = positions[idx];
                        double vel = velocities[idx] * _w
                            + (r1 * (pBest[idx] - pos)) * _c1
                            + (r2 * (gBest[j] - pos)) * _c2;
                        if (vel < -1.0) vel = -1.0;
                        else if (vel > 1.0) vel = 1.0;
                        velocities[idx] = vel;
                        double nextPos = pos + vel;
                        positions[idx] = nextPos < 0.0 ? 0.0 : (nextPos > 1.0 ? 1.0 : nextPos);
                    }

                    double fit = EvaluatePositionCpuFast(positions, rowOff, p, corr);
                    if (fit > pBestFit[i])
                    {
                        pBestFit[i] = fit;
                        Array.Copy(positions, rowOff, pBest, rowOff, p);
                        if (fit > gBestFit)
                        {
                            gBestFit = fit;
                            Array.Copy(positions, rowOff, gBest, 0, p);
                        }
                    }
                }
            }

            var scoreVec = new Vector<T>(p);
            var scoreSpan = scoreVec.AsWritableSpan();
            if (typeof(T) == typeof(double))
            {
                ref double sRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(scoreSpan));
                for (int j = 0; j < p; j++)
                    Unsafe.Add(ref sRef, j) = gBest[j];
            }
            else
            {
                ref float sRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(scoreSpan));
                for (int j = 0; j < p; j++)
                    Unsafe.Add(ref sRef, j) = (float)gBest[j];
            }
            _featureScores = scoreVec;

            int numToSelect = Math.Min(_nFeaturesToSelect, p);
            int[] order = new int[p];
            for (int j = 0; j < p; j++) order[j] = j;
            Array.Sort(order, (a, b) =>
            {
                int cmp = gBest[b].CompareTo(gBest[a]);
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
            ArrayPool<double>.Shared.Return(corr);
            ArrayPool<double>.Shared.Return(positions);
            ArrayPool<double>.Shared.Return(velocities);
            ArrayPool<double>.Shared.Return(pBest);
            ArrayPool<double>.Shared.Return(pBestFit);
            ArrayPool<double>.Shared.Return(gBest);
        }
    }

    private static double EvaluatePositionCpuFast(double[] positions, int rowOff, int p, double[] corr)
    {
        int cnt = 0;
        double sum = 0.0;
        int bestIdx = 0;
        double bestVal = positions[rowOff];
        for (int j = 0; j < p; j++)
        {
            double v = positions[rowOff + j];
            if (v > bestVal) { bestVal = v; bestIdx = j; }
            if (v > 0.5)
            {
                cnt++;
                sum += corr[j];
            }
        }
        return cnt > 0 ? sum / cnt : corr[bestIdx];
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
        throw new NotSupportedException("ParticleSwarmFS does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("ParticleSwarmFS has not been fitted.");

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
