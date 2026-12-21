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
/// Particle Swarm Optimization based Feature Selection.
/// </summary>
/// <remarks>
/// <para>
/// Uses particle swarm optimization to find optimal feature subsets where particles
/// represent feature combinations moving through the solution space.
/// </para>
/// <para><b>For Beginners:</b> Imagine a swarm of birds searching for food. Each bird
/// (particle) explores feature combinations, remembers its best finds, and learns from
/// the swarm's best discoveries. Over time, they converge on good feature subsets.
/// </para>
/// </remarks>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class ParticleSwarmSelector<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, ISupervisedFeatureSelector<T>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;
    private readonly int _swarmSize;
    private readonly int _nIterations;
    private readonly double _inertia;
    private readonly double _cognitive;
    private readonly double _social;
    private readonly int? _randomState;

    private Vector<T>? _featureImportances;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    /// <inheritdoc />
    public int NFeaturesToSelect => _nFeaturesToSelect;
    public int SwarmSize => _swarmSize;
    public int NIterations => _nIterations;
    public Vector<T>? FeatureImportances => _featureImportances;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public ParticleSwarmSelector(
        int nFeaturesToSelect = 10,
        int swarmSize = 30,
        int nIterations = 100,
        double inertia = 0.7,
        double cognitive = 1.5,
        double social = 1.5,
        int? randomState = null,
        int[]? columnIndices = null)
        : base(columnIndices)
    {
        if (nFeaturesToSelect < 1)
            throw new ArgumentException("Number of features must be at least 1.", nameof(nFeaturesToSelect));

        _nFeaturesToSelect = nFeaturesToSelect;
        _swarmSize = swarmSize;
        _nIterations = nIterations;
        _inertia = inertia;
        _cognitive = cognitive;
        _social = social;
        _randomState = randomState;
    }

    /// <inheritdoc />
    protected override void FitCore(Matrix<T> data)
    {
        throw new InvalidOperationException(
            "ParticleSwarmSelector requires target values. Use Fit(Matrix<T> data, Vector<T> target) instead.");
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

        // Initialize particles (positions as probabilities): per particle and feature, a position then a velocity draw
        var positionDraws = new double[_swarmSize * p];
        var velocityDraws = new double[_swarmSize * p];
        for (int k = 0; k < positionDraws.Length; k++)
        {
            positionDraws[k] = rand.NextDouble();
            velocityDraws[k] = rand.NextDouble();
        }

        var shape = new[] { _swarmSize, p };
        var positions = new Tensor<double>(positionDraws, shape).Cast<T>();
        var velocities = Engine.TensorMultiplyScalar(
            Engine.TensorSubtractScalar(new Tensor<double>(velocityDraws, shape).Cast<T>(), NumOps.FromDouble(0.5)), NumOps.FromDouble(0.1));
        var personalBest = positions;
        var personalBestFitness = FilterStatisticTensorOps.Filled(new[] { _swarmSize }, NumOps.MinValue);
        var globalBest = new Tensor<T>(new[] { p });
        var globalBestFitness = new Tensor<T>(new[] { NumOps.MinValue }, new[] { 1 });
        // the importances (each iteration's fitness-weighted feature counts, summed over the iterations) are summed
        // in double whatever T is, and normalised there: a running sum in Half stops taking a contribution c once it
        // passes 2048 c, which capped the frequently kept features and skewed their normalised ratios
        var importances = new Tensor<double>(new[] { p });
        T inertia = NumOps.FromDouble(_inertia);
        T cognitive = NumOps.FromDouble(_cognitive);
        T social = NumOps.FromDouble(_social);
        T minusOne = NumOps.FromDouble(-1);
        T zero = NumOps.Zero;
        T one = NumOps.One;
        var r1Draws = new double[_swarmSize * p];
        var r2Draws = new double[_swarmSize * p];

        // PSO iterations
        for (int iter = 0; iter < _nIterations; iter++)
        {
            // each particle's subset is its numToSelect largest positions
            var particleMasks = new Tensor<T>[_swarmSize];
            for (int i = 0; i < _swarmSize; i++)
                particleMasks[i] = FeatureScoringTensorOps.TopKMask(
                    Engine.Reshape(FeatureScoringTensorOps.Rows(positions, new[] { i }), new[] { p }), numToSelect);
            var masks = Engine.TensorStack(particleMasks, 0);
            var fitness = FeatureScoringTensorOps.MeanOverMask(masks, correlation);

            // Update personal bests
            var improved = Engine.TensorGreaterThan(fitness, personalBestFitness);
            personalBestFitness = Engine.TensorWhere(improved, fitness, personalBestFitness);
            personalBest = Engine.TensorWhere(FilterStatisticTensorOps.ColumnBroadcast(improved, p), positions, personalBest);

            // Update global best: the first particle with the best fitness, when it improves on the global best
            int leader = FilterStatisticTensorOps.FirstArgMax(fitness);
            var leaderFitness = FeatureScoringTensorOps.Entries(fitness, new[] { leader });
            if (Engine.TensorGreaterThan(leaderFitness, globalBestFitness).Cast<int>().ToArray()[0] == 1)
            {
                globalBestFitness = leaderFitness;
                globalBest = Engine.Reshape(FeatureScoringTensorOps.Rows(positions, new[] { leader }), new[] { p });
            }

            // Track feature importance
            importances = Engine.TensorAdd(importances, Engine.Reshape(
                Engine.TensorMatMul(Engine.TensorTranspose(masks), Engine.Reshape(fitness, new[] { _swarmSize, 1 })), new[] { p })
                .Cast<double>());

            // Update velocities and positions (per particle and feature, r1 is drawn before r2)
            for (int k = 0; k < r1Draws.Length; k++)
            {
                r1Draws[k] = rand.NextDouble();
                r2Draws[k] = rand.NextDouble();
            }

            var r1 = new Tensor<double>((double[])r1Draws.Clone(), shape).Cast<T>();
            var r2 = new Tensor<double>((double[])r2Draws.Clone(), shape).Cast<T>();
            var toPersonal = Engine.TensorMultiply(Engine.TensorMultiplyScalar(r1, cognitive), Engine.TensorSubtract(personalBest, positions));
            var toGlobal = Engine.TensorMultiply(Engine.TensorMultiplyScalar(r2, social),
                Engine.TensorSubtract(FilterStatisticTensorOps.RowBroadcast(globalBest, _swarmSize), positions));
            velocities = Engine.TensorClamp(
                Engine.TensorAdd(Engine.TensorAdd(Engine.TensorMultiplyScalar(velocities, inertia), toPersonal), toGlobal), minusOne, one);
            positions = Engine.TensorClamp(Engine.TensorAdd(positions, velocities), zero, one);
        }

        // Normalize by the largest value when it is positive
        double largest = Engine.TensorMaxValue(importances);
        if (largest > 0)
            importances = Engine.TensorDivideScalar(importances, largest);

        _featureImportances = importances.Cast<T>().ToVector();
        _selectedIndices = PreprocessingTensorOps.TopKIndicesSorted(globalBest, numToSelect);
        IsFitted = true;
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
            throw new InvalidOperationException("ParticleSwarmSelector has not been fitted.");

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
        int swarm = _swarmSize;
        int numToSelect = Math.Min(_nFeaturesToSelect, p);
        var rand = _randomState.HasValue
            ? RandomHelper.CreateSeededRandom(_randomState.Value)
            : RandomHelper.CreateSecureRandom();

        double[] corr = ArrayPool<double>.Shared.Rent(p);
        double[] positions = ArrayPool<double>.Shared.Rent(swarm * p);
        double[] velocities = ArrayPool<double>.Shared.Rent(swarm * p);
        double[] personalBest = ArrayPool<double>.Shared.Rent(swarm * p);
        double[] personalBestFit = ArrayPool<double>.Shared.Rent(swarm);
        double[] globalBest = ArrayPool<double>.Shared.Rent(p);
        double[] fitness = ArrayPool<double>.Shared.Rent(swarm);
        double[] importances = ArrayPool<double>.Shared.Rent(p);
        int[] featOrder = ArrayPool<int>.Shared.Rent(p);
        try
        {
            ComputeAbsTargetCorrelationsCpuFast(data, target, n, p, corr);
            Array.Clear(importances, 0, p);
            Array.Clear(globalBest, 0, p);

            int total = swarm * p;
            for (int k = 0; k < total; k++)
            {
                double pk = rand.NextDouble();
                double vk = (rand.NextDouble() - 0.5) * 0.1;
                positions[k] = pk;
                personalBest[k] = pk;
                velocities[k] = vk;
            }

            for (int i = 0; i < swarm; i++)
                personalBestFit[i] = double.MinValue;
            double globalBestFit = double.MinValue;

            for (int iter = 0; iter < _nIterations; iter++)
            {
                int leader = 0;
                for (int i = 0; i < swarm; i++)
                {
                    int rowOff = i * p;
                    for (int j = 0; j < p; j++) featOrder[j] = j;
                    Array.Sort(featOrder, 0, p, Comparer<int>.Create((a, b) =>
                    {
                        int cmp = positions[rowOff + b].CompareTo(positions[rowOff + a]);
                        return cmp != 0 ? cmp : a.CompareTo(b);
                    }));
                    Array.Sort(featOrder, 0, numToSelect);

                    double sum = 0.0;
                    for (int k = 0; k < numToSelect; k++)
                        sum += corr[featOrder[k]];
                    double fi = numToSelect > 0 ? sum / numToSelect : 0.0;
                    fitness[i] = fi;

                    for (int k = 0; k < numToSelect; k++)
                        importances[featOrder[k]] += fi;

                    if (fi > personalBestFit[i])
                    {
                        personalBestFit[i] = fi;
                        Array.Copy(positions, rowOff, personalBest, rowOff, p);
                    }
                    if (fi > fitness[leader])
                        leader = i;
                }

                if (fitness[leader] > globalBestFit)
                {
                    globalBestFit = fitness[leader];
                    Array.Copy(positions, leader * p, globalBest, 0, p);
                }

                for (int i = 0; i < swarm; i++)
                {
                    int rowOff = i * p;
                    for (int j = 0; j < p; j++)
                    {
                        double r1 = rand.NextDouble();
                        double r2 = rand.NextDouble();
                        int idx = rowOff + j;
                        double pos = positions[idx];
                        double vel = _inertia * velocities[idx]
                            + _cognitive * r1 * (personalBest[idx] - pos)
                            + _social * r2 * (globalBest[j] - pos);
                        if (vel < -1.0) vel = -1.0;
                        else if (vel > 1.0) vel = 1.0;
                        velocities[idx] = vel;
                        double nextPos = pos + vel;
                        positions[idx] = nextPos < 0.0 ? 0.0 : (nextPos > 1.0 ? 1.0 : nextPos);
                    }
                }
            }

            double largest = 0.0;
            for (int j = 0; j < p; j++)
                if (importances[j] > largest) largest = importances[j];
            double invLargest = largest > 0.0 ? 1.0 / largest : 1.0;

            var impVec = new Vector<T>(p);
            var impSpan = impVec.AsWritableSpan();
            if (typeof(T) == typeof(double))
            {
                ref double iRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(impSpan));
                for (int j = 0; j < p; j++)
                    Unsafe.Add(ref iRef, j) = importances[j] * invLargest;
            }
            else
            {
                ref float iRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(impSpan));
                for (int j = 0; j < p; j++)
                    Unsafe.Add(ref iRef, j) = (float)(importances[j] * invLargest);
            }
            _featureImportances = impVec;

            for (int j = 0; j < p; j++) featOrder[j] = j;
            Array.Sort(featOrder, 0, p, Comparer<int>.Create((a, b) =>
            {
                int cmp = globalBest[b].CompareTo(globalBest[a]);
                return cmp != 0 ? cmp : a.CompareTo(b);
            }));
            var selected = new int[numToSelect];
            Array.Copy(featOrder, selected, numToSelect);
            Array.Sort(selected);
            _selectedIndices = selected;
            IsFitted = true;
        }
        finally
        {
            ArrayPool<double>.Shared.Return(corr);
            ArrayPool<double>.Shared.Return(positions);
            ArrayPool<double>.Shared.Return(velocities);
            ArrayPool<double>.Shared.Return(personalBest);
            ArrayPool<double>.Shared.Return(personalBestFit);
            ArrayPool<double>.Shared.Return(globalBest);
            ArrayPool<double>.Shared.Return(fitness);
            ArrayPool<double>.Shared.Return(importances);
            ArrayPool<int>.Shared.Return(featOrder);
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
        throw new NotSupportedException("ParticleSwarmSelector does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("ParticleSwarmSelector has not been fitted.");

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
