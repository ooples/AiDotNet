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
/// Firefly Algorithm for feature selection optimization.
/// </summary>
/// <remarks>
/// <para>
/// Uses the Firefly Algorithm (FA) metaheuristic inspired by the flashing behavior
/// of fireflies. Brighter fireflies (better solutions) attract others, with
/// attraction decreasing with distance.
/// </para>
/// <para><b>For Beginners:</b> Imagine fireflies in a field at night. Brighter
/// fireflies attract dimmer ones. In feature selection, "brightness" is how good
/// a feature subset is, and fireflies move toward better solutions while also
/// randomly exploring new combinations.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type for calculations.</typeparam>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class FireflyFS<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, ISupervisedFeatureSelector<T>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;
    private readonly int _populationSize;
    private readonly int _maxIterations;
    private readonly double _alpha;  // Randomness parameter
    private readonly double _beta0;  // Attractiveness at r=0
    private readonly double _gamma;  // Light absorption coefficient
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

    public FireflyFS(
        int nFeaturesToSelect = 10,
        int populationSize = 30,
        int maxIterations = 50,
        double alpha = 0.5,
        double beta0 = 1.0,
        double gamma = 1.0,
        Func<Matrix<T>, Vector<T>, int[], T>? fitnessFunction = null,
        int? randomState = null,
        int[]? columnIndices = null)
        : base(columnIndices)
    {
        if (nFeaturesToSelect < 1)
            throw new ArgumentException("Number of features must be at least 1.", nameof(nFeaturesToSelect));
        if (populationSize < 5)
            throw new ArgumentException("Population size must be at least 5.", nameof(populationSize));
        if (maxIterations < 1)
            throw new ArgumentException("Max iterations must be at least 1.", nameof(maxIterations));

        _nFeaturesToSelect = nFeaturesToSelect;
        _populationSize = populationSize;
        _maxIterations = maxIterations;
        _alpha = alpha;
        _beta0 = beta0;
        _gamma = gamma;
        _fitnessFunction = fitnessFunction;
        _randomState = randomState;
    }

    /// <inheritdoc />
    protected override void FitCore(Matrix<T> data)
    {
        throw new InvalidOperationException(
            "FireflyFS requires target values. Use Fit(Matrix<T> data, Vector<T> target) instead.");
    }

    /// <inheritdoc />
    public void Fit(Matrix<T> data, Vector<T> target)
    {
        if (data.Rows != target.Length)
            throw new ArgumentException("Target length must match rows in data.");

        _nInputFeatures = data.Columns;
        int p = data.Columns;

        if (Engine.GetType() == typeof(CpuEngine) && !GraphMode.IsActive && GradientTape<T>.Current is null
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)) && _fitnessFunction is null && data.Rows > 0 && p > 0)
        {
            FitCpuFast(data, target, data.Rows, p);
            return;
        }

        var random = _randomState.HasValue
            ? RandomHelper.CreateSeededRandom(_randomState.Value)
            : RandomHelper.CreateSecureRandom();

        // Initialize fireflies: positions uniform on [0, 1), drawn from the selector's generator in master's
        // order
        var fireflies = new Tensor<T>[_populationSize];
        var brightness = new T[_populationSize];

        for (int i = 0; i < _populationSize; i++)
        {
            fireflies[i] = WrapperScoringOps.Draws<T>(random, p);
            brightness[i] = EvaluateSolution(fireflies[i], data, target);
        }

        T beta0 = NumOps.FromDouble(_beta0);
        T noiseScale = NumOps.FromDouble(_alpha);
        T noiseOffset = NumOps.FromDouble(-0.5 * _alpha);
        T negativeGamma = NumOps.FromDouble(-_gamma);
        T zero = NumOps.Zero;
        T one = NumOps.One;

        // Optimization loop
        for (int iter = 0; iter < _maxIterations; iter++)
        {
            for (int i = 0; i < _populationSize; i++)
            {
                for (int j = 0; j < _populationSize; j++)
                {
                    if (WrapperScoringOps.IsAbove(brightness[j], brightness[i]))
                    {
                        // Attractiveness beta0 exp(-gamma r^2) with r the distance between the fireflies
                        var difference = Engine.TensorSubtract(fireflies[j], fireflies[i]);
                        T squaredDistance = PreprocessingTensorOps.SumOfSquares(difference);
                        T beta = WrapperScoringOps.Multiply(beta0,
                            WrapperScoringOps.Exp(WrapperScoringOps.Multiply(negativeGamma, squaredDistance)));

                        // Move firefly i toward j, plus a random step alpha u with u uniform on [-0.5, 0.5)
                        var noise = WrapperScoringOps.Affine(WrapperScoringOps.Draws<T>(random, p), noiseScale, noiseOffset);
                        fireflies[i] = Engine.TensorClamp(Engine.TensorAdd(fireflies[i],
                            Engine.TensorAdd(Engine.TensorMultiplyScalar(difference, beta), noise)), zero, one);

                        brightness[i] = EvaluateSolution(fireflies[i], data, target);
                    }
                }
            }
        }

        // Find best firefly (the first best)
        int bestIdx = PreprocessingTensorOps.FirstArgMax(new Tensor<T>(brightness, new[] { _populationSize }));

        // Calculate feature importances from best solution
        _featureImportances = fireflies[bestIdx].ToVector();

        // Select top features
        int nToSelect = Math.Min(_nFeaturesToSelect, p);
        _selectedIndices = PreprocessingTensorOps.TopKIndicesSorted(fireflies[bestIdx], nToSelect);

        IsFitted = true;
    }

    private void FitCpuFast(Matrix<T> data, Vector<T> target, int n, int p)
    {
        bool isDouble = typeof(T) == typeof(double);
        var random = _randomState.HasValue
            ? RandomHelper.CreateSeededRandom(_randomState.Value)
            : RandomHelper.CreateSecureRandom();

        int popSize = _populationSize;
        var absCorr = ArrayPool<double>.Shared.Rent(p);
        var fireflies = ArrayPool<double>.Shared.Rent(popSize * p);
        var brightness = ArrayPool<double>.Shared.Rent(popSize);
        var idxBuf = ArrayPool<int>.Shared.Rent(p);
        try
        {
            var dataSpan = data.AsSpan();
            var targetSpan = target.AsSpan();
            double invN = 1.0 / n;

            // Precompute |Pearson r| of every feature with target ONCE (overflow-safe via max-magnitude scaling)
            var yScaled = ArrayPool<double>.Shared.Rent(n);
            try
            {
                double yMean = 0.0;
                double yMaxAbs = 0.0;
                if (isDouble)
                {
                    ref double ySpan = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(targetSpan));
                    for (int i = 0; i < n; i++) yMean += Unsafe.Add(ref ySpan, i);
                    yMean *= invN;
                    for (int i = 0; i < n; i++)
                    {
                        double dy = Unsafe.Add(ref ySpan, i) - yMean;
                        yScaled[i] = dy;
                        double a = Math.Abs(dy);
                        if (a > yMaxAbs) yMaxAbs = a;
                    }
                }
                else
                {
                    ref float ySpan = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(targetSpan));
                    for (int i = 0; i < n; i++) yMean += Unsafe.Add(ref ySpan, i);
                    yMean *= invN;
                    for (int i = 0; i < n; i++)
                    {
                        double dy = Unsafe.Add(ref ySpan, i) - yMean;
                        yScaled[i] = dy;
                        double a = Math.Abs(dy);
                        if (a > yMaxAbs) yMaxAbs = a;
                    }
                }

                double syyScaled = 0.0;
                bool yValid = false;
                if (yMaxAbs > 0.0)
                {
                    for (int i = 0; i < n; i++)
                    {
                        double sy = yScaled[i] / yMaxAbs;
                        yScaled[i] = sy;
                        syyScaled += sy * sy;
                    }
                    yValid = (yMaxAbs * yMaxAbs * syyScaled) > 1e-10;
                }
                double yNormScaled = Math.Sqrt(syyScaled);

                if (!yValid)
                {
                    Array.Clear(absCorr, 0, p);
                }
                else if (isDouble)
                {
                    ref double dSpan = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dataSpan));
                    for (int j = 0; j < p; j++)
                    {
                        double xMean = 0.0;
                        double xMin = double.PositiveInfinity;
                        double xMax = double.NegativeInfinity;
                        for (int i = 0; i < n; i++)
                        {
                            double v = Unsafe.Add(ref dSpan, i * p + j);
                            xMean += v;
                            if (v < xMin) xMin = v;
                            if (v > xMax) xMax = v;
                        }
                        xMean *= invN;
                        double xMaxAbs = Math.Max(Math.Abs(xMax - xMean), Math.Abs(xMin - xMean));
                        if (xMaxAbs == 0.0)
                        {
                            absCorr[j] = 0.0;
                            continue;
                        }
                        double sxxScaled = 0.0, sxyScaled = 0.0;
                        for (int i = 0; i < n; i++)
                        {
                            double dx = (Unsafe.Add(ref dSpan, i * p + j) - xMean) / xMaxAbs;
                            sxxScaled += dx * dx;
                            sxyScaled += dx * yScaled[i];
                        }
                        absCorr[j] = (xMaxAbs * xMaxAbs * sxxScaled) > 1e-10
                            ? Math.Abs(sxyScaled / (Math.Sqrt(sxxScaled) * yNormScaled))
                            : 0.0;
                    }
                }
                else
                {
                    ref float dSpan = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dataSpan));
                    for (int j = 0; j < p; j++)
                    {
                        double xMean = 0.0;
                        double xMin = double.PositiveInfinity;
                        double xMax = double.NegativeInfinity;
                        for (int i = 0; i < n; i++)
                        {
                            double v = Unsafe.Add(ref dSpan, i * p + j);
                            xMean += v;
                            if (v < xMin) xMin = v;
                            if (v > xMax) xMax = v;
                        }
                        xMean *= invN;
                        double xMaxAbs = Math.Max(Math.Abs(xMax - xMean), Math.Abs(xMin - xMean));
                        if (xMaxAbs == 0.0)
                        {
                            absCorr[j] = 0.0;
                            continue;
                        }
                        double sxxScaled = 0.0, sxyScaled = 0.0;
                        for (int i = 0; i < n; i++)
                        {
                            double dx = (Unsafe.Add(ref dSpan, i * p + j) - xMean) / xMaxAbs;
                            sxxScaled += dx * dx;
                            sxyScaled += dx * yScaled[i];
                        }
                        absCorr[j] = (xMaxAbs * xMaxAbs * sxxScaled) > 1e-10
                            ? Math.Abs(sxyScaled / (Math.Sqrt(sxxScaled) * yNormScaled))
                            : 0.0;
                    }
                }
            }
            finally
            {
                ArrayPool<double>.Shared.Return(yScaled);
            }

            // Initialize fireflies in exact RNG order
            for (int i = 0; i < popSize; i++)
            {
                int off = i * p;
                if (isDouble)
                {
                    for (int d = 0; d < p; d++)
                        fireflies[off + d] = random.NextDouble();
                }
                else
                {
                    for (int d = 0; d < p; d++)
                        fireflies[off + d] = (float)random.NextDouble();
                }
                brightness[i] = EvaluateDefaultCpu(fireflies, off, p, absCorr);
            }

            double beta0 = isDouble ? _beta0 : (float)_beta0;
            double noiseScale = isDouble ? _alpha : (float)_alpha;
            double noiseOffset = isDouble ? -0.5 * _alpha : (float)(-0.5 * _alpha);
            double negGamma = isDouble ? -_gamma : (float)(-_gamma);

            for (int iter = 0; iter < _maxIterations; iter++)
            {
                for (int i = 0; i < popSize; i++)
                {
                    int offI = i * p;
                    for (int j = 0; j < popSize; j++)
                    {
                        if (brightness[j] > brightness[i])
                        {
                            int offJ = j * p;
                            double sqDist = 0.0;
                            for (int d = 0; d < p; d++)
                            {
                                double diff = fireflies[offJ + d] - fireflies[offI + d];
                                sqDist += diff * diff;
                            }
                            double beta = beta0 * Math.Exp(negGamma * sqDist);
                            if (!isDouble) beta = (float)beta;

                            for (int d = 0; d < p; d++)
                            {
                                double draw = isDouble ? random.NextDouble() : (float)random.NextDouble();
                                double noise = draw * noiseScale + noiseOffset;
                                double diff = fireflies[offJ + d] - fireflies[offI + d];
                                double val = fireflies[offI + d] + (diff * beta + noise);
                                if (val < 0.0) val = 0.0;
                                else if (val > 1.0) val = 1.0;
                                fireflies[offI + d] = isDouble ? val : (float)val;
                            }

                            brightness[i] = EvaluateDefaultCpu(fireflies, offI, p, absCorr);
                        }
                    }
                }
            }

            int bestIdx = 0;
            double bestVal = brightness[0];
            for (int i = 1; i < popSize; i++)
            {
                if (brightness[i] > bestVal)
                {
                    bestVal = brightness[i];
                    bestIdx = i;
                }
            }

            int bestOff = bestIdx * p;
            var impVec = new Vector<T>(p);
            var ivSpan = impVec.AsWritableSpan();
            if (isDouble)
            {
                ref double ivD = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(ivSpan));
                for (int d = 0; d < p; d++) Unsafe.Add(ref ivD, d) = fireflies[bestOff + d];
            }
            else
            {
                ref float ivF = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(ivSpan));
                for (int d = 0; d < p; d++) Unsafe.Add(ref ivF, d) = (float)fireflies[bestOff + d];
            }
            _featureImportances = impVec;

            int nToSelect = Math.Min(_nFeaturesToSelect, p);
            for (int d = 0; d < p; d++) idxBuf[d] = d;
            Array.Sort(idxBuf, 0, p, Comparer<int>.Create((a, b) =>
            {
                int cmp = fireflies[bestOff + b].CompareTo(fireflies[bestOff + a]);
                return cmp != 0 ? cmp : a.CompareTo(b);
            }));
            var selected = new int[nToSelect];
            Array.Copy(idxBuf, 0, selected, 0, nToSelect);
            Array.Sort(selected);
            _selectedIndices = selected;
            IsFitted = true;
        }
        finally
        {
            ArrayPool<double>.Shared.Return(absCorr);
            ArrayPool<double>.Shared.Return(fireflies);
            ArrayPool<double>.Shared.Return(brightness);
            ArrayPool<int>.Shared.Return(idxBuf);
        }
    }

    private static double EvaluateDefaultCpu(double[] fireflies, int offset, int p, double[] absCorr)
    {
        double sum = 0.0;
        int count = 0;
        for (int d = 0; d < p; d++)
        {
            if (fireflies[offset + d] > 0.5)
            {
                sum += absCorr[d];
                count++;
            }
        }
        if (count == 0)
            return 0.0;
        return sum / count - 0.01 * count;
    }

    private T EvaluateSolution(Tensor<T> position, Matrix<T> data, Vector<T> target)
    {
        // Convert continuous position to binary selection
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
            throw new InvalidOperationException("FireflyFS has not been fitted.");

        if (Engine.GetType() == typeof(CpuEngine) && !GraphMode.IsActive && GradientTape<T>.Current is null
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            int n = data.Rows;
            int p = data.Columns;
            int k = _selectedIndices.Length;
            foreach (int index in _selectedIndices)
            {
                if ((uint)index >= (uint)p)
                    throw new ArgumentOutOfRangeException(
                        nameof(data), "A selected column is outside the input matrix.");
            }
            var result = new Matrix<T>(n, k);
            var src = data.AsSpan();
            var dst = result.AsWritableSpan();
            for (int i = 0; i < n; i++)
            {
                int sRow = i * p;
                int dRow = i * k;
                for (int j = 0; j < k; j++)
                    dst[dRow + j] = src[sRow + _selectedIndices[j]];
            }
            return result;
        }

        return PreprocessingTensorOps.SelectColumns(data, _selectedIndices);
    }

    /// <inheritdoc />
    protected override Matrix<T> InverseTransformCore(Matrix<T> data)
    {
        throw new NotSupportedException("FireflyFS does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("FireflyFS has not been fitted.");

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
