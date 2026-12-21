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
/// Bat Algorithm for feature selection optimization.
/// </summary>
/// <remarks>
/// <para>
/// Uses the Bat Algorithm metaheuristic inspired by the echolocation behavior of bats.
/// Bats emit pulses and adjust their frequency, loudness, and pulse rate to hunt prey.
/// </para>
/// <para><b>For Beginners:</b> Bats use echolocation to find food. In this algorithm,
/// each bat represents a feature subset. Bats fly toward better solutions (prey)
/// by adjusting their "frequency" (search behavior) and "loudness" (exploration vs
/// exploitation balance).
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type for calculations.</typeparam>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class BatAlgorithmFS<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, ISupervisedFeatureSelector<T>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;
    private readonly int _populationSize;
    private readonly int _maxIterations;
    private readonly double _fMin;  // Minimum frequency
    private readonly double _fMax;  // Maximum frequency
    private readonly double _loudness;  // Initial loudness
    private readonly double _pulseRate;  // Initial pulse rate
    private readonly int? _randomState;
    private readonly Func<Matrix<T>, Vector<T>, int[], T>? _fitnessFunction;

    private Vector<T>? _featureImportances;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    /// <inheritdoc />
    public int NFeaturesToSelect => _nFeaturesToSelect;
    public Vector<T>? FeatureImportances => _featureImportances;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public BatAlgorithmFS(
        int nFeaturesToSelect = 10,
        int populationSize = 30,
        int maxIterations = 50,
        double fMin = 0.0,
        double fMax = 2.0,
        double loudness = 0.5,
        double pulseRate = 0.5,
        Func<Matrix<T>, Vector<T>, int[], T>? fitnessFunction = null,
        int? randomState = null,
        int[]? columnIndices = null)
        : base(columnIndices)
    {
        if (nFeaturesToSelect < 1)
            throw new ArgumentException("Number of features must be at least 1.", nameof(nFeaturesToSelect));
        if (populationSize < 5)
            throw new ArgumentException("Population size must be at least 5.", nameof(populationSize));

        _nFeaturesToSelect = nFeaturesToSelect;
        _populationSize = populationSize;
        _maxIterations = maxIterations;
        _fMin = fMin;
        _fMax = fMax;
        _loudness = loudness;
        _pulseRate = pulseRate;
        _fitnessFunction = fitnessFunction;
        _randomState = randomState;
    }

    /// <inheritdoc />
    protected override void FitCore(Matrix<T> data)
    {
        throw new InvalidOperationException(
            "BatAlgorithmFS requires target values. Use Fit(Matrix<T> data, Vector<T> target) instead.");
    }

    /// <inheritdoc />
    public void Fit(Matrix<T> data, Vector<T> target)
    {
        if (data.Rows != target.Length)
            throw new ArgumentException("Target length must match rows in data.");

        _nInputFeatures = data.Columns;
        int p = data.Columns;

        if (_fitnessFunction is null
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

        // Initialize bats: positions uniform on [0, 1), drawn from the selector's generator in master's order;
        // zero velocities
        var positions = new Tensor<T>[_populationSize];
        var velocities = new Tensor<T>[_populationSize];
        var fitness = new T[_populationSize];
        var loudness = new T[_populationSize];
        var pulseRate = new T[_populationSize];
        T initialLoudness = NumOps.FromDouble(_loudness);
        T initialPulseRate = NumOps.FromDouble(_pulseRate);

        for (int i = 0; i < _populationSize; i++)
        {
            positions[i] = WrapperScoringOps.Draws<T>(random, p);
            velocities[i] = PreprocessingTensorOps.Filled(new[] { p }, NumOps.Zero);
            fitness[i] = EvaluateSolution(positions[i], data, target);
            loudness[i] = initialLoudness;
            pulseRate[i] = initialPulseRate;
        }

        // Find best bat (the first best)
        int bestIdx = PreprocessingTensorOps.FirstArgMax(new Tensor<T>(fitness, new[] { _populationSize }));
        var bestPosition = positions[bestIdx];
        T bestFitness = fitness[bestIdx];
        T zero = NumOps.Zero;
        T one = NumOps.One;
        T step = NumOps.FromDouble(0.01);
        T loudnessDecay = NumOps.FromDouble(0.9);
        T two = NumOps.FromDouble(2);
        T minusOne = NumOps.FromDouble(-1);

        // Optimization loop
        for (int iter = 0; iter < _maxIterations; iter++)
        {
            T increasedPulseRate = WrapperScoringOps.Scalar<T>(_pulseRate * (1 - Math.Exp(-0.9 * iter)));
            for (int i = 0; i < _populationSize; i++)
            {
                // Generate new frequency
                T freq = WrapperScoringOps.Scalar<T>(_fMin + (_fMax - _fMin) * random.NextDouble());

                // Update velocity and position
                velocities[i] = Engine.TensorAdd(velocities[i],
                    Engine.TensorMultiplyScalar(Engine.TensorSubtract(positions[i], bestPosition), freq));
                var moved = Engine.TensorAdd(positions[i], velocities[i]);

                // Local search around the best bat in the dimensions whose draw exceeds the pulse rate:
                // best + 0.01 u loudness with u uniform on [-1, 1)
                // (master's draw order: per dimension the pulse draw, then the walk draw only when it fires)
                var local = new List<int>();
                var walkDraws = new double[p];
                for (int j = 0; j < p; j++)
                {
                    if (WrapperScoringOps.IsAbove(WrapperScoringOps.Scalar<T>(random.NextDouble()), pulseRate[i]))
                    {
                        local.Add(j);
                        walkDraws[j] = random.NextDouble();
                    }
                }

                if (local.Count > 0)
                {
                    var walk = Engine.TensorAdd(bestPosition, Engine.TensorMultiplyScalar(
                        WrapperScoringOps.Affine(WrapperScoringOps.FromDraws<T>(walkDraws), two, minusOne),
                        WrapperScoringOps.Multiply(step, loudness[i])));
                    moved = Engine.TensorWhere(WrapperScoringOps.Membership<T>(local.ToArray(), p), walk, moved);
                }

                positions[i] = Engine.TensorClamp(moved, zero, one);

                // Evaluate new solution
                T newFitness = EvaluateSolution(positions[i], data, target);

                // Accept if improved and random condition
                if (WrapperScoringOps.IsAbove(newFitness, fitness[i])
                    && WrapperScoringOps.IsBelow(WrapperScoringOps.Scalar<T>(random.NextDouble()), loudness[i]))
                {
                    fitness[i] = newFitness;
                    loudness[i] = WrapperScoringOps.Multiply(loudness[i], loudnessDecay);  // Decrease loudness
                    pulseRate[i] = increasedPulseRate;  // Increase pulse rate
                }

                // Update best
                if (WrapperScoringOps.IsAbove(fitness[i], bestFitness))
                {
                    bestFitness = fitness[i];
                    bestPosition = positions[i];
                }
            }
        }

        // Calculate feature importances from best solution
        _featureImportances = bestPosition.ToVector();

        // Select top features
        int nToSelect = Math.Min(_nFeaturesToSelect, p);
        _selectedIndices = PreprocessingTensorOps.TopKIndicesSorted(bestPosition, nToSelect);

        IsFitted = true;
    }

    private T EvaluateSolution(Tensor<T> position, Matrix<T> data, Vector<T> target)
    {
        var selectedFeatures = PreprocessingTensorOps.MaskPositions(Engine.TensorGreaterThan(position, NumOps.FromDouble(0.5)));

        if (selectedFeatures.Length == 0)
            return NumOps.Zero;

        if (_fitnessFunction is not null)
            return _fitnessFunction(data, target, selectedFeatures);

        return DefaultFitness(data, target, selectedFeatures);
    }

    private T DefaultFitness(Matrix<T> data, Vector<T> target, int[] features)
    {
        // Correlation-based fitness: mean |Pearson r| with the target, minus 0.01 per selected feature
        return NumOps.Subtract(WrapperScoringOps.MeanAbsTargetCorrelation(data, target, features),
            NumOps.FromDouble(0.01 * features.Length));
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
            throw new InvalidOperationException("BatAlgorithmFS has not been fitted.");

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
        double[] velocities = ArrayPool<double>.Shared.Rent(pop * p);
        double[] fitness = ArrayPool<double>.Shared.Rent(pop);
        double[] loudness = ArrayPool<double>.Shared.Rent(pop);
        double[] pulseRate = ArrayPool<double>.Shared.Rent(pop);
        double[] bestPosition = ArrayPool<double>.Shared.Rent(p);
        try
        {
            ComputeAbsTargetCorrelationsCpuFast(data, target, n, p, corr);
            Array.Clear(velocities, 0, pop * p);

            int bestIdx = 0;
            for (int i = 0; i < pop; i++)
            {
                int rowOff = i * p;
                for (int j = 0; j < p; j++)
                    positions[rowOff + j] = random.NextDouble();
                double f = EvaluateSolutionCpuFast(positions, rowOff, p, corr);
                fitness[i] = f;
                loudness[i] = _loudness;
                pulseRate[i] = _pulseRate;
                if (f > fitness[bestIdx]) bestIdx = i;
            }

            double bestFitness = fitness[bestIdx];
            Array.Copy(positions, bestIdx * p, bestPosition, 0, p);

            double fRange = _fMax - _fMin;
            for (int iter = 0; iter < _maxIterations; iter++)
            {
                double increasedPulseRate = _pulseRate * (1.0 - Math.Exp(-0.9 * iter));
                for (int i = 0; i < pop; i++)
                {
                    double freq = _fMin + fRange * random.NextDouble();
                    int rowOff = i * p;
                    double stepLoud = 0.01 * loudness[i];
                    double pr = pulseRate[i];

                    for (int j = 0; j < p; j++)
                    {
                        double pj = positions[rowOff + j];
                        double vj = velocities[rowOff + j] + (pj - bestPosition[j]) * freq;
                        velocities[rowOff + j] = vj;
                        double moved = pj + vj;
                        if (random.NextDouble() > pr)
                        {
                            double w = random.NextDouble();
                            moved = bestPosition[j] + (2.0 * w - 1.0) * stepLoud;
                        }
                        positions[rowOff + j] = moved < 0.0 ? 0.0 : (moved > 1.0 ? 1.0 : moved);
                    }

                    double newFit = EvaluateSolutionCpuFast(positions, rowOff, p, corr);
                    if (newFit > fitness[i] && random.NextDouble() < loudness[i])
                    {
                        fitness[i] = newFit;
                        loudness[i] *= 0.9;
                        pulseRate[i] = increasedPulseRate;
                    }

                    if (fitness[i] > bestFitness)
                    {
                        bestFitness = fitness[i];
                        Array.Copy(positions, rowOff, bestPosition, 0, p);
                    }
                }
            }

            var impVec = new Vector<T>(p);
            var impSpan = impVec.AsWritableSpan();
            if (typeof(T) == typeof(double))
            {
                ref double iRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(impSpan));
                for (int j = 0; j < p; j++)
                    Unsafe.Add(ref iRef, j) = bestPosition[j];
            }
            else
            {
                ref float iRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(impSpan));
                for (int j = 0; j < p; j++)
                    Unsafe.Add(ref iRef, j) = (float)bestPosition[j];
            }
            _featureImportances = impVec;

            int nToSelect = Math.Min(_nFeaturesToSelect, p);
            int[] order = new int[p];
            for (int j = 0; j < p; j++) order[j] = j;
            Array.Sort(order, (a, b) =>
            {
                int cmp = bestPosition[b].CompareTo(bestPosition[a]);
                return cmp != 0 ? cmp : a.CompareTo(b);
            });
            var selected = new int[nToSelect];
            Array.Copy(order, selected, nToSelect);
            Array.Sort(selected);
            _selectedIndices = selected;
            IsFitted = true;
        }
        finally
        {
            ArrayPool<double>.Shared.Return(corr);
            ArrayPool<double>.Shared.Return(positions);
            ArrayPool<double>.Shared.Return(velocities);
            ArrayPool<double>.Shared.Return(fitness);
            ArrayPool<double>.Shared.Return(loudness);
            ArrayPool<double>.Shared.Return(pulseRate);
            ArrayPool<double>.Shared.Return(bestPosition);
        }
    }

    private static double EvaluateSolutionCpuFast(double[] positions, int rowOff, int p, double[] corr)
    {
        int cnt = 0;
        double sum = 0.0;
        for (int j = 0; j < p; j++)
        {
            if (positions[rowOff + j] > 0.5)
            {
                cnt++;
                sum += corr[j];
            }
        }
        return cnt == 0 ? 0.0 : sum / cnt - 0.01 * cnt;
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
        throw new NotSupportedException("BatAlgorithmFS does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("BatAlgorithmFS has not been fitted.");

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
