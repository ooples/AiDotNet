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
/// Whale Optimization Algorithm for feature selection.
/// </summary>
/// <remarks>
/// <para>
/// Inspired by humpback whale bubble-net feeding. Uses shrinking encircling
/// and spiral updating to hunt prey (optimal solution).
/// </para>
/// <para><b>For Beginners:</b> Whales hunt by creating bubble nets around fish.
/// This algorithm mimics this with shrinking circles and spirals to converge
/// on good feature combinations.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type for calculations.</typeparam>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class WhaleOptimizationFS<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, ISupervisedFeatureSelector<T>, IFixedCountFeatureSelector<T>
{
    private readonly int _populationSize;
    private readonly int _nIterations;
    private readonly int _nFeaturesToSelect;
    private readonly int? _randomState;
    private readonly Func<Matrix<T>, Vector<T>, bool[], double>? _fitnessFunc;

    private double[]? _featureImportances;
    private int[]? _selectedIndices;
    private int _nInputFeatures;
    private double _bestFitness;

    /// <inheritdoc />
    public int NFeaturesToSelect => _nFeaturesToSelect;
    public double[]? FeatureImportances => _featureImportances;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    public double BestFitness => _bestFitness;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public WhaleOptimizationFS(
        int nFeaturesToSelect = 10,
        int populationSize = 30,
        int nIterations = 100,
        Func<Matrix<T>, Vector<T>, bool[], double>? fitnessFunc = null,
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
        _fitnessFunc = fitnessFunc;
        _randomState = randomState;
    }

    /// <inheritdoc />
    protected override void FitCore(Matrix<T> data)
    {
        throw new InvalidOperationException(
            "WhaleOptimizationFS requires target values. Use Fit(Matrix<T> data, Vector<T> target) instead.");
    }

    /// <inheritdoc />
    public void Fit(Matrix<T> data, Vector<T> target)
    {
        if (data.Rows != target.Length)
            throw new ArgumentException("Target length must match rows in data.");

        _nInputFeatures = data.Columns;
        int p = data.Columns;

        if (Engine.GetType() == typeof(CpuEngine) && !GraphMode.IsActive && GradientTape<T>.Current is null
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)) && _fitnessFunc is null && data.Rows > 0 && p > 0)
        {
            FitCpuFast(data, target, data.Rows, p);
            return;
        }

        var random = _randomState.HasValue
            ? RandomHelper.CreateSeededRandom(_randomState.Value)
            : RandomHelper.CreateSecureRandom();

        // Initialize whales
        var whales = new List<(double[] Position, double Fitness)>();
        for (int i = 0; i < _populationSize; i++)
        {
            var position = new double[p];
            for (int j = 0; j < p; j++)
                position[j] = random.NextDouble();

            var solution = PositionToSolution(position);
            double fitness = EvaluateFitness(data, target, solution);
            whales.Add((position, fitness));
        }

        _featureImportances = new double[p];

        // Find best whale
        var bestWhale = whales.OrderByDescending(w => w.Fitness).First();
        _bestFitness = bestWhale.Fitness;

        // Main WOA loop
        for (int iter = 0; iter < _nIterations; iter++)
        {
            double a = 2 - iter * (2.0 / _nIterations);
            double a2 = -1 - iter * (1.0 / _nIterations);

            for (int i = 0; i < _populationSize; i++)
            {
                var whale = whales[i];
                var newPosition = new double[p];

                double r = random.NextDouble();
                double l = (a2 - 1) * random.NextDouble() + 1;
                double prob = random.NextDouble();

                for (int j = 0; j < p; j++)
                {
                    double A = 2 * a * random.NextDouble() - a;
                    double C = 2 * random.NextDouble();

                    if (prob < 0.5)
                    {
                        if (Math.Abs(A) < 1)
                        {
                            // Shrinking encircling
                            double D = Math.Abs(C * bestWhale.Position[j] - whale.Position[j]);
                            newPosition[j] = bestWhale.Position[j] - A * D;
                        }
                        else
                        {
                            // Random search
                            int randIdx = random.Next(_populationSize);
                            var randWhale = whales[randIdx];
                            double D = Math.Abs(C * randWhale.Position[j] - whale.Position[j]);
                            newPosition[j] = randWhale.Position[j] - A * D;
                        }
                    }
                    else
                    {
                        // Spiral update
                        double D = Math.Abs(bestWhale.Position[j] - whale.Position[j]);
                        double b = 1;  // Spiral shape constant
                        newPosition[j] = D * Math.Exp(b * l) * Math.Cos(2 * Math.PI * l) + bestWhale.Position[j];
                    }

                    // Clamp to [0, 1]
                    newPosition[j] = Math.Max(0, Math.Min(1, newPosition[j]));
                }

                var newSolution = PositionToSolution(newPosition);
                double newFitness = EvaluateFitness(data, target, newSolution);

                for (int j = 0; j < p; j++)
                    if (newSolution[j])
                        _featureImportances[j] += newFitness;

                whales[i] = (newPosition, newFitness);

                if (newFitness > _bestFitness)
                {
                    _bestFitness = newFitness;
                    bestWhale = whales[i];
                }
            }
        }

        var bestSolution = PositionToSolution(bestWhale.Position);
        var selectedList = new List<int>();
        for (int j = 0; j < p; j++)
            if (bestSolution[j])
                selectedList.Add(j);

        if (selectedList.Count > _nFeaturesToSelect)
        {
            selectedList = selectedList
                .OrderByDescending(j => _featureImportances[j])
                .Take(_nFeaturesToSelect)
                .ToList();
        }
        else if (selectedList.Count == 0)
        {
            selectedList = _featureImportances
                .Select((imp, idx) => (imp, idx))
                .OrderByDescending(x => x.imp)
                .Take(_nFeaturesToSelect)
                .Select(x => x.idx)
                .ToList();
        }

        _selectedIndices = selectedList.OrderBy(x => x).ToArray();
        IsFitted = true;
    }

    private void FitCpuFast(Matrix<T> data, Vector<T> target, int n, int p)
    {
        bool isDouble = typeof(T) == typeof(double);
        var random = _randomState.HasValue
            ? RandomHelper.CreateSeededRandom(_randomState.Value)
            : RandomHelper.CreateSecureRandom();

        int popSize = _populationSize;
        int minSel = Math.Min(_nFeaturesToSelect, p);
        int maxSel = _nFeaturesToSelect + 3;

        var absCorr = ArrayPool<double>.Shared.Rent(p);
        var positions = ArrayPool<double>.Shared.Rent(popSize * p);
        var fitnesses = ArrayPool<double>.Shared.Rent(popSize);
        var bestPos = ArrayPool<double>.Shared.Rent(p);
        var newPos = ArrayPool<double>.Shared.Rent(p);
        var solMask = ArrayPool<bool>.Shared.Rent(p);
        var idxBuf = ArrayPool<int>.Shared.Rent(p);
        try
        {
            var dataSpan = data.AsSpan();
            var targetSpan = target.AsSpan();
            double invN = 1.0 / n;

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

            int bestIdx = 0;
            double bestFit = double.NegativeInfinity;
            for (int i = 0; i < popSize; i++)
            {
                int off = i * p;
                for (int j = 0; j < p; j++)
                    positions[off + j] = random.NextDouble();
                double fit = EvaluateWhaleCpu(positions, off, p, minSel, maxSel, absCorr, solMask, idxBuf);
                fitnesses[i] = fit;
                if (fit > bestFit)
                {
                    bestFit = fit;
                    bestIdx = i;
                }
            }

            _featureImportances = new double[p];
            _bestFitness = bestFit;
            Array.Copy(positions, bestIdx * p, bestPos, 0, p);

            for (int iter = 0; iter < _nIterations; iter++)
            {
                double a = 2.0 - iter * (2.0 / _nIterations);
                double a2 = -1.0 - iter * (1.0 / _nIterations);

                for (int i = 0; i < popSize; i++)
                {
                    int offI = i * p;
                    _ = random.NextDouble();
                    double l = (a2 - 1.0) * random.NextDouble() + 1.0;
                    double prob = random.NextDouble();
                    double spiralFactor = prob >= 0.5 ? Math.Exp(l) * Math.Cos(2.0 * Math.PI * l) : 0.0;

                    for (int j = 0; j < p; j++)
                    {
                        double aCoef = 2.0 * a * random.NextDouble() - a;
                        double cCoef = 2.0 * random.NextDouble();
                        double val;
                        if (prob < 0.5)
                        {
                            if (Math.Abs(aCoef) < 1.0)
                            {
                                double d = Math.Abs(cCoef * bestPos[j] - positions[offI + j]);
                                val = bestPos[j] - aCoef * d;
                            }
                            else
                            {
                                int randIdx = random.Next(popSize);
                                double rVal = positions[randIdx * p + j];
                                double d = Math.Abs(cCoef * rVal - positions[offI + j]);
                                val = rVal - aCoef * d;
                            }
                        }
                        else
                        {
                            double d = Math.Abs(bestPos[j] - positions[offI + j]);
                            val = d * spiralFactor + bestPos[j];
                        }

                        if (val < 0.0) val = 0.0;
                        else if (val > 1.0) val = 1.0;
                        newPos[j] = val;
                    }

                    double newFit = EvaluateWhaleCpu(newPos, 0, p, minSel, maxSel, absCorr, solMask, idxBuf);
                    for (int j = 0; j < p; j++)
                    {
                        if (solMask[j])
                            _featureImportances[j] += newFit;
                    }

                    Array.Copy(newPos, 0, positions, offI, p);
                    fitnesses[i] = newFit;

                    if (newFit > _bestFitness)
                    {
                        _bestFitness = newFit;
                        Array.Copy(newPos, 0, bestPos, 0, p);
                    }
                }
            }

            FillSolutionMaskCpu(bestPos, 0, p, minSel, maxSel, solMask, idxBuf);
            int selCount = 0;
            for (int j = 0; j < p; j++)
                if (solMask[j]) idxBuf[selCount++] = j;

            int[] finalSelected;
            if (selCount > _nFeaturesToSelect)
            {
                var imps = _featureImportances;
                Array.Sort(idxBuf, 0, selCount, Comparer<int>.Create((x1, x2) =>
                {
                    int cmp = imps[x2].CompareTo(imps[x1]);
                    return cmp != 0 ? cmp : x1.CompareTo(x2);
                }));
                finalSelected = new int[_nFeaturesToSelect];
                Array.Copy(idxBuf, 0, finalSelected, 0, _nFeaturesToSelect);
                Array.Sort(finalSelected);
            }
            else if (selCount == 0)
            {
                var imps = _featureImportances;
                for (int j = 0; j < p; j++) idxBuf[j] = j;
                Array.Sort(idxBuf, 0, p, Comparer<int>.Create((x1, x2) =>
                {
                    int cmp = imps[x2].CompareTo(imps[x1]);
                    return cmp != 0 ? cmp : x1.CompareTo(x2);
                }));
                finalSelected = new int[minSel];
                Array.Copy(idxBuf, 0, finalSelected, 0, minSel);
                Array.Sort(finalSelected);
            }
            else
            {
                finalSelected = new int[selCount];
                Array.Copy(idxBuf, 0, finalSelected, 0, selCount);
            }

            _selectedIndices = finalSelected;
            IsFitted = true;
        }
        finally
        {
            ArrayPool<double>.Shared.Return(absCorr);
            ArrayPool<double>.Shared.Return(positions);
            ArrayPool<double>.Shared.Return(fitnesses);
            ArrayPool<double>.Shared.Return(bestPos);
            ArrayPool<double>.Shared.Return(newPos);
            ArrayPool<bool>.Shared.Return(solMask);
            ArrayPool<int>.Shared.Return(idxBuf);
        }
    }

    private void FillSolutionMaskCpu(double[] pos, int offset, int p, int minSel, int maxSel, bool[] solMask, int[] idxBuf)
    {
        Array.Clear(solMask, 0, p);
        for (int j = 0; j < p; j++) idxBuf[j] = j;
        Array.Sort(idxBuf, 0, p, Comparer<int>.Create((a, b) =>
        {
            int cmp = pos[offset + b].CompareTo(pos[offset + a]);
            return cmp != 0 ? cmp : a.CompareTo(b);
        }));
        int count = 0;
        for (int r = 0; r < p; r++)
        {
            int idx = idxBuf[r];
            if (pos[offset + idx] > 0.5 || count < minSel)
            {
                solMask[idx] = true;
                count++;
            }
            if (count >= maxSel) break;
        }
    }

    private double EvaluateWhaleCpu(double[] pos, int offset, int p, int minSel, int maxSel, double[] absCorr, bool[] solMask, int[] idxBuf)
    {
        FillSolutionMaskCpu(pos, offset, p, minSel, maxSel, solMask, idxBuf);
        double totalCorr = 0.0;
        int nSel = 0;
        for (int j = 0; j < p; j++)
        {
            if (solMask[j])
            {
                totalCorr += absCorr[j];
                nSel++;
            }
        }
        if (nSel == 0) return double.NegativeInfinity;
        double penalty = nSel > _nFeaturesToSelect ? 0.1 * (nSel - _nFeaturesToSelect) : 0.0;
        return totalCorr / nSel - penalty;
    }

    private bool[] PositionToSolution(double[] position)
    {
        var solution = new bool[position.Length];
        var sorted = position.Select((p, i) => (p, i)).OrderByDescending(x => x.p).ToList();

        int count = 0;
        foreach (var (prob, idx) in sorted)
        {
            if (prob > 0.5 || count < Math.Min(_nFeaturesToSelect, position.Length))
            {
                solution[idx] = true;
                count++;
            }
            if (count >= _nFeaturesToSelect + 3) break;
        }

        return solution;
    }

    private double EvaluateFitness(Matrix<T> data, Vector<T> target, bool[] mask)
    {
        if (_fitnessFunc is not null)
            return _fitnessFunc(data, target, mask);

        int n = data.Rows;
        int nSelected = mask.Count(b => b);
        if (nSelected == 0) return double.NegativeInfinity;

        double totalCorr = 0;
        for (int j = 0; j < mask.Length; j++)
        {
            if (!mask[j]) continue;

            double xMean = 0, yMean = 0;
            for (int i = 0; i < n; i++)
            {
                xMean += NumOps.ToDouble(data[i, j]);
                yMean += NumOps.ToDouble(target[i]);
            }
            xMean /= n;
            yMean /= n;

            double ssXY = 0, ssXX = 0, ssYY = 0;
            for (int i = 0; i < n; i++)
            {
                double dx = NumOps.ToDouble(data[i, j]) - xMean;
                double dy = NumOps.ToDouble(target[i]) - yMean;
                ssXY += dx * dy;
                ssXX += dx * dx;
                ssYY += dy * dy;
            }

            if (ssXX > 1e-10 && ssYY > 1e-10)
                totalCorr += Math.Abs(ssXY / Math.Sqrt(ssXX * ssYY));
        }

        double penalty = nSelected > _nFeaturesToSelect ? 0.1 * (nSelected - _nFeaturesToSelect) : 0;
        return totalCorr / nSelected - penalty;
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
            throw new InvalidOperationException("WhaleOptimizationFS has not been fitted.");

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
        throw new NotSupportedException("WhaleOptimizationFS does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("WhaleOptimizationFS has not been fitted.");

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
