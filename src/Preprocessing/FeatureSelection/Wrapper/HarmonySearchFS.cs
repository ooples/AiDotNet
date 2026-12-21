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
/// Harmony Search algorithm for feature selection optimization.
/// </summary>
/// <remarks>
/// <para>
/// Inspired by musical improvisation, Harmony Search maintains a "harmony
/// memory" of good solutions and creates new ones by combining and modifying
/// existing harmonies.
/// </para>
/// <para><b>For Beginners:</b> Like musicians improvising together, this
/// algorithm creates new feature combinations by blending elements from
/// known good combinations, with occasional random exploration.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type for calculations.</typeparam>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class HarmonySearchFS<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, ISupervisedFeatureSelector<T>, IFixedCountFeatureSelector<T>
{
    private readonly int _harmonyMemorySize;
    private readonly int _nIterations;
    private readonly double _harmonyMemoryConsideringRate;
    private readonly double _pitchAdjustingRate;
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

    public HarmonySearchFS(
        int nFeaturesToSelect = 10,
        int harmonyMemorySize = 20,
        int nIterations = 100,
        double harmonyMemoryConsideringRate = 0.9,
        double pitchAdjustingRate = 0.3,
        Func<Matrix<T>, Vector<T>, bool[], T>? fitnessFunc = null,
        int? randomState = null,
        int[]? columnIndices = null)
        : base(columnIndices)
    {
        if (nFeaturesToSelect < 1)
            throw new ArgumentException("Number of features must be at least 1.", nameof(nFeaturesToSelect));
        if (harmonyMemorySize < 2)
            throw new ArgumentException("Harmony memory size must be at least 2.", nameof(harmonyMemorySize));

        _nFeaturesToSelect = nFeaturesToSelect;
        _harmonyMemorySize = harmonyMemorySize;
        _nIterations = nIterations;
        _harmonyMemoryConsideringRate = harmonyMemoryConsideringRate;
        _pitchAdjustingRate = pitchAdjustingRate;
        _fitnessFunc = fitnessFunc;
        _randomState = randomState;
    }

    /// <inheritdoc />
    protected override void FitCore(Matrix<T> data)
    {
        throw new InvalidOperationException(
            "HarmonySearchFS requires target values. Use Fit(Matrix<T> data, Vector<T> target) instead.");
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

        // Initialize harmony memory
        var harmonyMemory = new List<(bool[] Harmony, T Fitness)>();
        for (int i = 0; i < _harmonyMemorySize; i++)
        {
            var harmony = new bool[p];
            int nSelected = random.Next(1, Math.Min(_nFeaturesToSelect + 3, p));
            var indices = Enumerable.Range(0, p).OrderBy(_ => random.Next()).Take(nSelected).ToList();
            foreach (int idx in indices)
                harmony[idx] = true;

            T fitness = EvaluateFitness(data, target, harmony);
            harmonyMemory.Add((harmony, fitness));
        }

        var importances = PreprocessingTensorOps.Filled(new[] { p }, NumOps.Zero);
        _bestFitness = harmonyMemory[PreprocessingTensorOps.FirstArgMax(Fitnesses(harmonyMemory))].Fitness;

        // Main optimization loop
        for (int iter = 0; iter < _nIterations; iter++)
        {
            // Create new harmony
            var newHarmony = new bool[p];

            for (int j = 0; j < p; j++)
            {
                if (random.NextDouble() < _harmonyMemoryConsideringRate)
                {
                    // Select from harmony memory
                    int memoryIdx = random.Next(_harmonyMemorySize);
                    newHarmony[j] = harmonyMemory[memoryIdx].Harmony[j];

                    // Pitch adjustment
                    if (random.NextDouble() < _pitchAdjustingRate)
                        newHarmony[j] = !newHarmony[j];
                }
                else
                {
                    // Random selection
                    newHarmony[j] = random.NextDouble() < 0.5;
                }
            }

            // Ensure at least one feature selected
            if (!newHarmony.Any(b => b))
                newHarmony[random.Next(p)] = true;

            // Limit to approximately nFeaturesToSelect
            int currentCount = newHarmony.Count(b => b);
            while (currentCount > _nFeaturesToSelect + 2)
            {
                var selectedIdx = Enumerable.Range(0, p).Where(i => newHarmony[i]).ToList();
                int toRemove = selectedIdx[random.Next(selectedIdx.Count)];
                newHarmony[toRemove] = false;
                currentCount--;
            }

            T newFitness = EvaluateFitness(data, target, newHarmony);

            // Update feature importances
            importances = Engine.TensorAdd(importances, WrapperScoringOps.ScoreSums(
                new[] { WrapperScoringOps.Positions(newHarmony) }, WrapperScoringOps.FromList(new[] { newFitness }), p));

            // Update harmony memory
            // The first worst harmony
            int worstIdx = PreprocessingTensorOps.StableOrder(Fitnesses(harmonyMemory), descending: false)[0];
            T worstFitness = harmonyMemory[worstIdx].Fitness;

            if (WrapperScoringOps.IsAbove(newFitness, worstFitness))
            {
                harmonyMemory[worstIdx] = (newHarmony, newFitness);
                if (WrapperScoringOps.IsAbove(newFitness, _bestFitness))
                    _bestFitness = newFitness;
            }
        }

        // Select best harmony
        var bestHarmony = harmonyMemory[PreprocessingTensorOps.FirstArgMax(Fitnesses(harmonyMemory))].Harmony;
        var selectedList = new List<int>();
        for (int j = 0; j < p; j++)
            if (bestHarmony[j])
                selectedList.Add(j);

        // Limit to nFeaturesToSelect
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

    private static Tensor<T> Fitnesses(List<(bool[] Harmony, T Fitness)> members) =>
        WrapperScoringOps.FromList(members.Select(m => m.Fitness).ToList());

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
            throw new InvalidOperationException("HarmonySearchFS has not been fitted.");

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
        int hms = _harmonyMemorySize;
        var random = _randomState.HasValue
            ? RandomHelper.CreateSeededRandom(_randomState.Value)
            : RandomHelper.CreateSecureRandom();

        double[] corr = ArrayPool<double>.Shared.Rent(p);
        byte[] memory = ArrayPool<byte>.Shared.Rent(hms * p);
        double[] fitness = ArrayPool<double>.Shared.Rent(hms);
        byte[] newHarmony = ArrayPool<byte>.Shared.Rent(p);
        double[] importances = ArrayPool<double>.Shared.Rent(p);
        int[] randKeys = ArrayPool<int>.Shared.Rent(p);
        int[] featIdx = ArrayPool<int>.Shared.Rent(p);
        int[] selectedBuf = ArrayPool<int>.Shared.Rent(p);
        try
        {
            ComputeAbsTargetCorrelationsCpuFast(data, target, n, p, corr);
            Array.Clear(importances, 0, p);

            int maxInitSel = Math.Min(_nFeaturesToSelect + 3, p);
            int bestIdx = 0;
            for (int i = 0; i < hms; i++)
            {
                int rowOff = i * p;
                Array.Clear(memory, rowOff, p);
                int nSelected = random.Next(1, maxInitSel);
                for (int j = 0; j < p; j++) { randKeys[j] = random.Next(); featIdx[j] = j; }
                Array.Sort(featIdx, 0, p, Comparer<int>.Create((a, b) =>
                {
                    int cmp = randKeys[a].CompareTo(randKeys[b]);
                    return cmp != 0 ? cmp : a.CompareTo(b);
                }));
                for (int k = 0; k < nSelected; k++)
                    memory[rowOff + featIdx[k]] = 1;

                double f = EvaluateFitnessCpuFast(memory, rowOff, p, corr, _nFeaturesToSelect);
                fitness[i] = f;
                if (f > fitness[bestIdx]) bestIdx = i;
            }

            double bestFitness = fitness[bestIdx];
            int limitCount = _nFeaturesToSelect + 2;

            for (int iter = 0; iter < _nIterations; iter++)
            {
                int currentCount = 0;
                for (int j = 0; j < p; j++)
                {
                    byte bit;
                    if (random.NextDouble() < _harmonyMemoryConsideringRate)
                    {
                        int memIdx = random.Next(hms);
                        bit = memory[memIdx * p + j];
                        if (random.NextDouble() < _pitchAdjustingRate)
                            bit = (byte)(1 - bit);
                    }
                    else
                    {
                        bit = random.NextDouble() < 0.5 ? (byte)1 : (byte)0;
                    }
                    newHarmony[j] = bit;
                    currentCount += bit;
                }

                if (currentCount == 0)
                {
                    newHarmony[random.Next(p)] = 1;
                    currentCount = 1;
                }

                while (currentCount > limitCount)
                {
                    int sCount = 0;
                    for (int j = 0; j < p; j++)
                        if (newHarmony[j] != 0) selectedBuf[sCount++] = j;
                    int toRemove = selectedBuf[random.Next(sCount)];
                    newHarmony[toRemove] = 0;
                    currentCount--;
                }

                double newFit = EvaluateFitnessCpuFast(newHarmony, 0, p, corr, _nFeaturesToSelect);
                for (int j = 0; j < p; j++)
                    if (newHarmony[j] != 0) importances[j] += newFit;

                int worstIdx = 0;
                for (int i = 1; i < hms; i++)
                    if (fitness[i] < fitness[worstIdx]) worstIdx = i;

                if (newFit > fitness[worstIdx])
                {
                    Buffer.BlockCopy(newHarmony, 0, memory, worstIdx * p, p);
                    fitness[worstIdx] = newFit;
                    if (newFit > bestFitness)
                        bestFitness = newFit;
                }
            }

            _bestFitness = NumOps.FromDouble(bestFitness);
            int finalBest = 0;
            for (int i = 1; i < hms; i++)
                if (fitness[i] > fitness[finalBest]) finalBest = i;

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

            int bestOff = finalBest * p;
            int selCount = 0;
            for (int j = 0; j < p; j++)
                if (memory[bestOff + j] != 0) selCount++;

            if (selCount > _nFeaturesToSelect)
            {
                int[] cand = new int[selCount];
                int pos = 0;
                for (int j = 0; j < p; j++)
                    if (memory[bestOff + j] != 0) cand[pos++] = j;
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
                    if (memory[bestOff + j] != 0) selected[pos++] = j;
                _selectedIndices = selected;
            }

            IsFitted = true;
        }
        finally
        {
            ArrayPool<double>.Shared.Return(corr);
            ArrayPool<byte>.Shared.Return(memory);
            ArrayPool<double>.Shared.Return(fitness);
            ArrayPool<byte>.Shared.Return(newHarmony);
            ArrayPool<double>.Shared.Return(importances);
            ArrayPool<int>.Shared.Return(randKeys);
            ArrayPool<int>.Shared.Return(featIdx);
            ArrayPool<int>.Shared.Return(selectedBuf);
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
        throw new NotSupportedException("HarmonySearchFS does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("HarmonySearchFS has not been fitted.");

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
