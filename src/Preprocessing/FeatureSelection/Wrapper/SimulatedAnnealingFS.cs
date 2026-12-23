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
/// Simulated Annealing for feature selection.
/// </summary>
/// <remarks>
/// <para>
/// Simulated Annealing (SA) is inspired by the annealing process in metallurgy.
/// It explores the search space by accepting worse solutions with decreasing probability
/// as the "temperature" cools, helping escape local optima.
/// </para>
/// <para><b>For Beginners:</b> Like heating metal and slowly cooling it to remove defects,
/// SA starts "hot" (accepting almost any change) and gradually cools (becoming pickier).
/// Early on, it accepts worse solutions to explore widely. Later, it focuses on refining
/// the best solutions found. This helps avoid getting stuck in suboptimal solutions.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type for calculations.</typeparam>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class SimulatedAnnealingFS<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, ISupervisedFeatureSelector<T>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;
    private readonly int _nIterations;
    private readonly double _initialTemperature;
    private readonly double _coolingRate;
    private readonly Func<Matrix<T>, Vector<T>, int[], double>? _scorer;
    private readonly int? _randomState;

    private double[]? _featureScores;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    /// <inheritdoc />
    public int NFeaturesToSelect => _nFeaturesToSelect;
    public double InitialTemperature => _initialTemperature;
    public double CoolingRate => _coolingRate;
    public double[]? FeatureScores => _featureScores;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public SimulatedAnnealingFS(
        int nFeaturesToSelect = 10,
        int nIterations = 1000,
        double initialTemperature = 1.0,
        double coolingRate = 0.995,
        Func<Matrix<T>, Vector<T>, int[], double>? scorer = null,
        int? randomState = null,
        int[]? columnIndices = null)
        : base(columnIndices)
    {
        if (nFeaturesToSelect < 1)
            throw new ArgumentException("Number of features must be at least 1.", nameof(nFeaturesToSelect));
        if (initialTemperature <= 0)
            throw new ArgumentException("Initial temperature must be positive.", nameof(initialTemperature));
        if (coolingRate <= 0 || coolingRate >= 1)
            throw new ArgumentException("Cooling rate must be between 0 and 1.", nameof(coolingRate));

        _nFeaturesToSelect = nFeaturesToSelect;
        _nIterations = nIterations;
        _initialTemperature = initialTemperature;
        _coolingRate = coolingRate;
        _scorer = scorer;
        _randomState = randomState;
    }

    /// <inheritdoc />
    protected override void FitCore(Matrix<T> data)
    {
        throw new InvalidOperationException(
            "SimulatedAnnealingFS requires target values. Use Fit(Matrix<T> data, Vector<T> target) instead.");
    }

    /// <inheritdoc />
    public void Fit(Matrix<T> data, Vector<T> target)
    {
        if (data.Rows != target.Length)
            throw new ArgumentException("Target length must match rows in data.");

        _nInputFeatures = data.Columns;
        int p = data.Columns;

        if (Engine.GetType() == typeof(CpuEngine) && !GraphMode.IsActive && GradientTape<T>.Current is null
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)) && _scorer is null && data.Rows > 0 && p > 0)
        {
            FitCpuFast(data, target, data.Rows, p);
            return;
        }

        var random = _randomState.HasValue
            ? RandomHelper.CreateSeededRandom(_randomState.Value)
            : RandomHelper.CreateSecureRandom();

        var scorer = _scorer ?? DefaultScorer;
        int numToSelect = Math.Min(_nFeaturesToSelect, p);

        // Initialize with random solution
        var current = new bool[p];
        var indices = Enumerable.Range(0, p)
            .OrderBy(_ => random.Next())
            .Take(numToSelect)
            .ToList();
        foreach (int idx in indices)
            current[idx] = true;

        double currentFitness = EvaluateSolution(data, target, current, scorer);

        // Track best solution
        var best = (bool[])current.Clone();
        double bestFitness = currentFitness;

        // Track feature selection frequency for scores
        _featureScores = new double[p];

        double temperature = _initialTemperature;

        for (int iter = 0; iter < _nIterations; iter++)
        {
            // Generate neighbor by flipping one or two bits
            var neighbor = (bool[])current.Clone();

            int numFlips = random.NextDouble() < 0.7 ? 1 : 2;
            for (int f = 0; f < numFlips; f++)
            {
                int flipIdx = random.Next(p);
                neighbor[flipIdx] = !neighbor[flipIdx];
            }

            // Ensure at least one feature is selected
            if (!neighbor.Any(x => x))
            {
                neighbor[random.Next(p)] = true;
            }

            double neighborFitness = EvaluateSolution(data, target, neighbor, scorer);

            // Decide whether to accept neighbor
            double delta = neighborFitness - currentFitness;
            bool accept = delta > 0 || random.NextDouble() < Math.Exp(delta / temperature);

            if (accept)
            {
                current = neighbor;
                currentFitness = neighborFitness;

                if (currentFitness > bestFitness)
                {
                    best = (bool[])current.Clone();
                    bestFitness = currentFitness;
                }
            }

            // Update feature scores based on current solution
            for (int j = 0; j < p; j++)
            {
                if (current[j])
                    _featureScores[j] += currentFitness;
            }

            // Cool down
            temperature *= _coolingRate;
        }

        // Extract selected features from best solution
        var selected = new List<int>();
        for (int j = 0; j < p; j++)
        {
            if (best[j])
                selected.Add(j);
        }

        // If too many features, take top by score
        if (selected.Count > numToSelect)
        {
            _selectedIndices = selected
                .OrderByDescending(j => _featureScores[j])
                .Take(numToSelect)
                .OrderBy(x => x)
                .ToArray();
        }
        else
        {
            _selectedIndices = [.. selected.OrderBy(x => x)];
        }

        IsFitted = true;
    }

    private void FitCpuFast(Matrix<T> data, Vector<T> target, int n, int p)
    {
        bool isDouble = typeof(T) == typeof(double);
        var random = _randomState.HasValue
            ? RandomHelper.CreateSeededRandom(_randomState.Value)
            : RandomHelper.CreateSecureRandom();

        int numToSelect = Math.Min(_nFeaturesToSelect, p);
        double invN = 1.0 / n;

        var absCorr = ArrayPool<double>.Shared.Rent(p);
        var current = ArrayPool<bool>.Shared.Rent(p);
        var neighbor = ArrayPool<bool>.Shared.Rent(p);
        var best = ArrayPool<bool>.Shared.Rent(p);
        var randKeys = ArrayPool<int>.Shared.Rent(p);
        var idxBuf = ArrayPool<int>.Shared.Rent(p);
        try
        {
            var dataSpan = data.AsSpan();
            var targetSpan = target.AsSpan();

            if (isDouble)
            {
                ref double ySpan = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(targetSpan));
                double yMean = 0.0;
                for (int i = 0; i < n; i++) yMean += Unsafe.Add(ref ySpan, i);
                yMean *= invN;
                double syy = 0.0;
                for (int i = 0; i < n; i++) { double dy = Unsafe.Add(ref ySpan, i) - yMean; syy += dy * dy; }
                ref double dSpan = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dataSpan));
                for (int j = 0; j < p; j++)
                {
                    double xMean = 0.0;
                    for (int i = 0; i < n; i++) xMean += Unsafe.Add(ref dSpan, i * p + j);
                    xMean *= invN;
                    double sxx = 0.0, sxy = 0.0;
                    for (int i = 0; i < n; i++)
                    {
                        double dx = Unsafe.Add(ref dSpan, i * p + j) - xMean;
                        double dy = Unsafe.Add(ref ySpan, i) - yMean;
                        sxx += dx * dx;
                        sxy += dx * dy;
                    }
                    absCorr[j] = (sxx > 1e-10 && syy > 1e-10) ? Math.Abs(sxy / Math.Sqrt(sxx * syy)) : 0.0;
                }
            }
            else
            {
                ref float ySpan = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(targetSpan));
                double yMean = 0.0;
                for (int i = 0; i < n; i++) yMean += Unsafe.Add(ref ySpan, i);
                yMean *= invN;
                double syy = 0.0;
                for (int i = 0; i < n; i++) { double dy = Unsafe.Add(ref ySpan, i) - yMean; syy += dy * dy; }
                ref float dSpan = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dataSpan));
                for (int j = 0; j < p; j++)
                {
                    double xMean = 0.0;
                    for (int i = 0; i < n; i++) xMean += Unsafe.Add(ref dSpan, i * p + j);
                    xMean *= invN;
                    double sxx = 0.0, sxy = 0.0;
                    for (int i = 0; i < n; i++)
                    {
                        double dx = Unsafe.Add(ref dSpan, i * p + j) - xMean;
                        double dy = Unsafe.Add(ref ySpan, i) - yMean;
                        sxx += dx * dx;
                        sxy += dx * dy;
                    }
                    absCorr[j] = (sxx > 1e-10 && syy > 1e-10) ? Math.Abs(sxy / Math.Sqrt(sxx * syy)) : 0.0;
                }
            }

            // Initialize with exact same RNG order as Enumerable.Range(0, p).OrderBy(_ => random.Next()).Take(numToSelect)
            Array.Clear(current, 0, p);
            for (int j = 0; j < p; j++)
            {
                idxBuf[j] = j;
                randKeys[j] = random.Next();
            }
            Array.Sort(idxBuf, 0, p, Comparer<int>.Create((a, b) =>
            {
                int cmp = randKeys[a].CompareTo(randKeys[b]);
                return cmp != 0 ? cmp : a.CompareTo(b);
            }));

            double curSum = 0.0;
            int curCount = numToSelect;
            for (int s = 0; s < numToSelect; s++)
            {
                int idx = idxBuf[s];
                current[idx] = true;
                curSum += absCorr[idx];
            }

            double currentFitness = curCount > 0 ? curSum / curCount : double.NegativeInfinity;
            Array.Copy(current, 0, best, 0, p);
            double bestFitness = currentFitness;

            var featScores = new double[p];
            _featureScores = featScores;
            double temperature = _initialTemperature;

            for (int iter = 0; iter < _nIterations; iter++)
            {
                Array.Copy(current, 0, neighbor, 0, p);
                double nSum = curSum;
                int nCount = curCount;

                int numFlips = random.NextDouble() < 0.7 ? 1 : 2;
                int firstFlipIdx = -1;
                bool sameIndexTwice = false;
                for (int f = 0; f < numFlips; f++)
                {
                    int flipIdx = random.Next(p);
                    if (f == 0) firstFlipIdx = flipIdx;
                    else sameIndexTwice = flipIdx == firstFlipIdx;
                    if (neighbor[flipIdx])
                    {
                        neighbor[flipIdx] = false;
                        nSum -= absCorr[flipIdx];
                        nCount--;
                    }
                    else
                    {
                        neighbor[flipIdx] = true;
                        nSum += absCorr[flipIdx];
                        nCount++;
                    }
                }

                if (sameIndexTwice)
                {
                    nSum = curSum;
                    nCount = curCount;
                }

                if (nCount == 0)
                {
                    int addIdx = random.Next(p);
                    neighbor[addIdx] = true;
                    nSum = absCorr[addIdx];
                    nCount = 1;
                }

                double neighborFitness = nSum / nCount;
                double delta = neighborFitness - currentFitness;
                bool accept = delta > 0.0 || random.NextDouble() < Math.Exp(delta / temperature);

                if (accept)
                {
                    Array.Copy(neighbor, 0, current, 0, p);
                    curSum = nSum;
                    curCount = nCount;
                    currentFitness = neighborFitness;

                    if (currentFitness > bestFitness)
                    {
                        Array.Copy(current, 0, best, 0, p);
                        bestFitness = currentFitness;
                    }
                }

                for (int j = 0; j < p; j++)
                {
                    if (current[j])
                        featScores[j] += currentFitness;
                }

                temperature *= _coolingRate;
            }

            int selCount = 0;
            for (int j = 0; j < p; j++)
                if (best[j]) idxBuf[selCount++] = j;

            if (selCount > numToSelect)
            {
                Array.Sort(idxBuf, 0, selCount, Comparer<int>.Create((a, b) =>
                {
                    int cmp = featScores[b].CompareTo(featScores[a]);
                    return cmp != 0 ? cmp : a.CompareTo(b);
                }));
                var selected = new int[numToSelect];
                Array.Copy(idxBuf, 0, selected, 0, numToSelect);
                Array.Sort(selected);
                _selectedIndices = selected;
            }
            else
            {
                var selected = new int[selCount];
                Array.Copy(idxBuf, 0, selected, 0, selCount);
                _selectedIndices = selected;
            }
            IsFitted = true;
        }
        finally
        {
            ArrayPool<double>.Shared.Return(absCorr);
            ArrayPool<bool>.Shared.Return(current);
            ArrayPool<bool>.Shared.Return(neighbor);
            ArrayPool<bool>.Shared.Return(best);
            ArrayPool<int>.Shared.Return(randKeys);
            ArrayPool<int>.Shared.Return(idxBuf);
        }
    }

    private double EvaluateSolution(Matrix<T> data, Vector<T> target, bool[] solution,
        Func<Matrix<T>, Vector<T>, int[], double> scorer)
    {
        var selected = new List<int>();
        for (int j = 0; j < solution.Length; j++)
        {
            if (solution[j])
                selected.Add(j);
        }

        if (selected.Count == 0)
            return double.NegativeInfinity;

        return scorer(data, target, [.. selected]);
    }

    private double DefaultScorer(Matrix<T> data, Vector<T> target, int[] featureIndices)
    {
        if (featureIndices.Length == 0)
            return double.NegativeInfinity;

        int n = data.Rows;
        double totalCorr = 0;

        double yMean = 0;
        for (int i = 0; i < n; i++)
            yMean += NumOps.ToDouble(target[i]);
        yMean /= n;

        foreach (int j in featureIndices)
        {
            double xMean = 0;
            for (int i = 0; i < n; i++)
                xMean += NumOps.ToDouble(data[i, j]);
            xMean /= n;

            double sxy = 0, sxx = 0, syy = 0;
            for (int i = 0; i < n; i++)
            {
                double xDiff = NumOps.ToDouble(data[i, j]) - xMean;
                double yDiff = NumOps.ToDouble(target[i]) - yMean;
                sxy += xDiff * yDiff;
                sxx += xDiff * xDiff;
                syy += yDiff * yDiff;
            }

            double corr = (sxx > 1e-10 && syy > 1e-10) ? sxy / Math.Sqrt(sxx * syy) : 0;
            totalCorr += Math.Abs(corr);
        }

        return totalCorr / featureIndices.Length;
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
            throw new InvalidOperationException("SimulatedAnnealingFS has not been fitted.");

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

        int numRows = data.Rows;
        int numCols = _selectedIndices.Length;
        var resultArr = new T[numRows, numCols];

        for (int i = 0; i < numRows; i++)
            for (int j = 0; j < numCols; j++)
                resultArr[i, j] = data[i, _selectedIndices[j]];

        return new Matrix<T>(resultArr);
    }

    /// <inheritdoc />
    protected override Matrix<T> InverseTransformCore(Matrix<T> data)
    {
        throw new NotSupportedException("SimulatedAnnealingFS does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("SimulatedAnnealingFS has not been fitted.");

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
