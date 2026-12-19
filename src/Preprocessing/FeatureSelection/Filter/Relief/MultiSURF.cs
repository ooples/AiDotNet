using System.Buffers;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using AiDotNet.Preprocessing.FeatureSelection.Helpers;
using AiDotNet.Helpers;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Enums;
using AiDotNet.Attributes;

namespace AiDotNet.Preprocessing.FeatureSelection.Filter.Relief;

/// <summary>
/// MultiSURF algorithm with adaptive distance thresholds per instance.
/// </summary>
/// <remarks>
/// <para>
/// MultiSURF improves SURF by using instance-specific distance thresholds
/// based on the local density around each instance. This adapts to varying
/// data densities across the feature space.
/// </para>
/// <para><b>For Beginners:</b> While SURF uses one global distance threshold,
/// MultiSURF calculates a custom threshold for each sample based on how
/// spread out its neighbors are. This works better for datasets with
/// varying density regions.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type for calculations.</typeparam>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class MultiSURF<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, ISupervisedFeatureSelector<T>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;

    private Vector<T>? _featureWeights;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    /// <inheritdoc />
    public int NFeaturesToSelect => _nFeaturesToSelect;
    public Vector<T>? FeatureWeights => _featureWeights;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public MultiSURF(int nFeaturesToSelect = 10, int[]? columnIndices = null)
        : base(columnIndices)
    {
        if (nFeaturesToSelect < 1)
            throw new ArgumentException("Number of features must be at least 1.", nameof(nFeaturesToSelect));

        _nFeaturesToSelect = nFeaturesToSelect;
    }

    /// <inheritdoc />
    protected override void FitCore(Matrix<T> data)
    {
        throw new InvalidOperationException(
            "MultiSURF requires target values. Use Fit(Matrix<T> data, Vector<T> target) instead.");
    }

    /// <inheritdoc />
    public void Fit(Matrix<T> data, Vector<T> target)
    {
        if (data.Rows != target.Length)
            throw new ArgumentException("Target length must match rows in data.");

        _nInputFeatures = data.Columns;
        int n = data.Rows;
        int p = data.Columns;

        var engine = Engine;
        if (n > 1 && p > 0 &&
            engine.GetType() == typeof(CpuEngine) &&
            !GraphMode.IsActive &&
            GradientTape<T>.Current is null &&
            (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            FitFastCpu(data, target, n, p);
            IsFitted = true;
            return;
        }

        // Features scaled to [0, 1] by their range; a constant feature never differs between instances
        var scaled = FeatureScoringTensorOps.RangeScaled(FilterStatisticTensorOps.AsTensor(data));
        var classOneHot = StatisticalTestHelper.ClassOneHot(target, out _);
        T otherCount = NumOps.FromDouble(Math.Max(n - 1, 1));

        // One block of instances at a time (see RowBlocks); an instance is not its own neighbour
        var weights = new Tensor<T>(new[] { p });
        foreach (var block in FeatureScoringTensorOps.RowBlocks(Enumerable.Range(0, n).ToArray(), n))
        {
            var rows = FeatureScoringTensorOps.Rows(scaled, block);
            var distances = engine.TensorCDist(rows, scaled, 2.0);
            var others = PreprocessingTensorOps.OneMinus(FeatureScoringTensorOps.SelfMask<T>(block, n));

            // Per-instance threshold: mean - 0.5 * std of its distances to the others (closer than average); every
            // term is divided by n - 1 before the row sum, which overflows Half for a few thousand instances
            var meanDist = engine.ReduceSum(
                engine.TensorDivideScalar(engine.TensorMultiply(distances, others), otherCount), new[] { 1 }, false);
            var deviation = engine.TensorMultiply(
                engine.TensorSubtract(distances, FilterStatisticTensorOps.ColumnBroadcast(meanDist, n)), others);
            var stdDist = engine.TensorSqrt(engine.ReduceSum(
                engine.TensorDivideScalar(engine.TensorSquare(deviation), otherCount), new[] { 1 }, false));
            var threshold = engine.TensorSubtract(meanDist, engine.TensorMultiplyScalar(stdDist, NumOps.FromDouble(0.5)));

            // Near neighbours (within the threshold), split into hits (same class) and misses
            var near = engine.TensorMultiply(PreprocessingTensorOps.OneMinus(engine.TensorGreaterThan(
                distances, FilterStatisticTensorOps.ColumnBroadcast(threshold, n))), others);
            var sameClass = engine.TensorMatMul(
                FeatureScoringTensorOps.Rows(classOneHot, block), engine.TensorTranspose(classOneHot));
            var hits = engine.TensorMultiply(near, sameClass);
            var misses = engine.TensorMultiply(near, PreprocessingTensorOps.OneMinus(sameClass));

            // W -= diff(hit) / (n * #hits), W += diff(miss) / (n * #misses)
            weights = engine.TensorAdd(weights, FeatureScoringTensorOps.PairWeightedDifference(
                rows, scaled, FeatureScoringTensorOps.NearNeighbourPairWeight(hits, misses, n)));
        }

        _featureWeights = weights.ToVector();

        _selectedIndices = PreprocessingTensorOps.TopKIndicesSorted(weights, Math.Min(_nFeaturesToSelect, p));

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
            throw new InvalidOperationException("MultiSURF has not been fitted.");

        if (data.Rows > 0 && _selectedIndices.Length > 0 &&
            Engine.GetType() == typeof(CpuEngine) &&
            !GraphMode.IsActive &&
            GradientTape<T>.Current is null &&
            (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            return SelectColumnsFastCpu(data, _selectedIndices);
        }

        return FilterStatisticTensorOps.SelectColumns(data, _selectedIndices);
    }

    private void FitFastCpu(Matrix<T> data, Vector<T> target, int n, int p)
    {
        double tol = NumOps.ToDouble(PreprocessingTensorOps.Tolerance<T>(1e-10));
        double[] xNorm = ArrayPool<double>.Shared.Rent(n * p);
        double[] yRaw = ArrayPool<double>.Shared.Rent(n);
        double[] weights = ArrayPool<double>.Shared.Rent(p);
        double[]? fullDist = n <= 1024 ? ArrayPool<double>.Shared.Rent(n * n) : null;
        double[]? rowDist = fullDist is null ? ArrayPool<double>.Shared.Rent(n) : null;

        try
        {
            var dataSpan = data.AsSpan();
            if (typeof(T) == typeof(double))
            {
                ref double dRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dataSpan));
                for (int f = 0; f < p; f++)
                {
                    double minVal = Unsafe.Add(ref dRef, f);
                    double maxVal = minVal;
                    for (int i = 1; i < n; i++)
                    {
                        double v = Unsafe.Add(ref dRef, i * p + f);
                        if (v < minVal) minVal = v;
                        if (v > maxVal) maxVal = v;
                    }
                    double range = maxVal - minVal;
                    if (range > tol)
                    {
                        double invRange = 1.0 / range;
                        for (int i = 0; i < n; i++)
                            xNorm[i * p + f] = (Unsafe.Add(ref dRef, i * p + f) - minVal) * invRange;
                    }
                    else
                    {
                        for (int i = 0; i < n; i++)
                            xNorm[i * p + f] = 0.0;
                    }
                }
            }
            else
            {
                ref float dRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dataSpan));
                for (int f = 0; f < p; f++)
                {
                    double minVal = Unsafe.Add(ref dRef, f);
                    double maxVal = minVal;
                    for (int i = 1; i < n; i++)
                    {
                        double v = Unsafe.Add(ref dRef, i * p + f);
                        if (v < minVal) minVal = v;
                        if (v > maxVal) maxVal = v;
                    }
                    double range = maxVal - minVal;
                    if (range > tol)
                    {
                        double invRange = 1.0 / range;
                        for (int i = 0; i < n; i++)
                            xNorm[i * p + f] = (Unsafe.Add(ref dRef, i * p + f) - minVal) * invRange;
                    }
                    else
                    {
                        for (int i = 0; i < n; i++)
                            xNorm[i * p + f] = 0.0;
                    }
                }
            }

            var ySpan = target.AsSpan();
            if (typeof(T) == typeof(double))
            {
                ref double yRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(ySpan));
                for (int i = 0; i < n; i++) yRaw[i] = Unsafe.Add(ref yRef, i);
            }
            else
            {
                ref float yRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(ySpan));
                for (int i = 0; i < n; i++) yRaw[i] = Unsafe.Add(ref yRef, i);
            }

            if (fullDist is not null)
            {
                for (int i = 0; i < n; i++)
                {
                    int iOff = i * p;
                    fullDist[i * n + i] = 0.0;
                    for (int j = i + 1; j < n; j++)
                    {
                        int jOff = j * p;
                        double dSq = 0.0;
                        for (int f = 0; f < p; f++)
                        {
                            double diff = xNorm[iOff + f] - xNorm[jOff + f];
                            dSq += diff * diff;
                        }
                        double d = Math.Sqrt(dSq);
                        fullDist[i * n + j] = d;
                        fullDist[j * n + i] = d;
                    }
                }
            }

            double invOther = 1.0 / Math.Max(n - 1, 1);
            Array.Clear(weights, 0, p);

            for (int i = 0; i < n; i++)
            {
                int iOff = i * p;
                double yi = yRaw[i];
                double sumD = 0.0;

                if (fullDist is not null)
                {
                    int rowOff = i * n;
                    for (int j = 0; j < n; j++)
                    {
                        if (j != i) sumD += fullDist[rowOff + j];
                    }
                    double meanDist = sumD * invOther;
                    double sqSum = 0.0;
                    for (int j = 0; j < n; j++)
                    {
                        if (j != i)
                        {
                            double dev = fullDist[rowOff + j] - meanDist;
                            sqSum += dev * dev;
                        }
                    }
                    double threshold = meanDist - 0.5 * Math.Sqrt(sqSum * invOther);

                    int hitCount = 0;
                    int missCount = 0;
                    for (int j = 0; j < n; j++)
                    {
                        if (j == i) continue;
                        if (fullDist[rowOff + j] <= threshold)
                        {
                            if (yRaw[j] == yi) hitCount++;
                            else missCount++;
                        }
                    }

                    if (hitCount == 0 && missCount == 0) continue;
                    double hitScale = hitCount > 0 ? -1.0 / ((double)n * hitCount) : 0.0;
                    double missScale = missCount > 0 ? 1.0 / ((double)n * missCount) : 0.0;

                    for (int j = 0; j < n; j++)
                    {
                        if (j == i) continue;
                        if (fullDist[rowOff + j] <= threshold)
                        {
                            double w = yRaw[j] == yi ? hitScale : missScale;
                            int jOff = j * p;
                            for (int f = 0; f < p; f++)
                                weights[f] += w * Math.Abs(xNorm[iOff + f] - xNorm[jOff + f]);
                        }
                    }
                }
                else if (rowDist is not null)
                {
                    for (int j = 0; j < n; j++)
                    {
                        if (j == i)
                        {
                            rowDist[j] = double.PositiveInfinity;
                            continue;
                        }
                        int jOff = j * p;
                        double dSq = 0.0;
                        for (int f = 0; f < p; f++)
                        {
                            double diff = xNorm[iOff + f] - xNorm[jOff + f];
                            dSq += diff * diff;
                        }
                        double d = Math.Sqrt(dSq);
                        rowDist[j] = d;
                        sumD += d;
                    }
                    double meanDist = sumD * invOther;
                    double sqSum = 0.0;
                    for (int j = 0; j < n; j++)
                    {
                        if (j != i)
                        {
                            double dev = rowDist[j] - meanDist;
                            sqSum += dev * dev;
                        }
                    }
                    double threshold = meanDist - 0.5 * Math.Sqrt(sqSum * invOther);

                    int hitCount = 0;
                    int missCount = 0;
                    for (int j = 0; j < n; j++)
                    {
                        if (j == i) continue;
                        if (rowDist[j] <= threshold)
                        {
                            if (yRaw[j] == yi) hitCount++;
                            else missCount++;
                        }
                    }

                    if (hitCount == 0 && missCount == 0) continue;
                    double hitScale = hitCount > 0 ? -1.0 / ((double)n * hitCount) : 0.0;
                    double missScale = missCount > 0 ? 1.0 / ((double)n * missCount) : 0.0;

                    for (int j = 0; j < n; j++)
                    {
                        if (j == i) continue;
                        if (rowDist[j] <= threshold)
                        {
                            double w = yRaw[j] == yi ? hitScale : missScale;
                            int jOff = j * p;
                            for (int f = 0; f < p; f++)
                                weights[f] += w * Math.Abs(xNorm[iOff + f] - xNorm[jOff + f]);
                        }
                    }
                }
            }

            var wVec = new Vector<T>(p);
            var wSpan = wVec.AsWritableSpan();
            if (typeof(T) == typeof(double))
            {
                ref double wRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(wSpan));
                for (int f = 0; f < p; f++) Unsafe.Add(ref wRef, f) = weights[f];
            }
            else
            {
                ref float wRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(wSpan));
                for (int f = 0; f < p; f++) Unsafe.Add(ref wRef, f) = (float)weights[f];
            }

            _featureWeights = wVec;
            _selectedIndices = SelectTopKIndicesSorted(weights, p, Math.Min(_nFeaturesToSelect, p));
        }
        finally
        {
            ArrayPool<double>.Shared.Return(xNorm);
            ArrayPool<double>.Shared.Return(yRaw);
            ArrayPool<double>.Shared.Return(weights);
            if (fullDist is not null) ArrayPool<double>.Shared.Return(fullDist);
            if (rowDist is not null) ArrayPool<double>.Shared.Return(rowDist);
        }
    }

    private static int[] SelectTopKIndicesSorted(double[] scores, int p, int k)
    {
        int[] order = ArrayPool<int>.Shared.Rent(p);
        try
        {
            for (int i = 0; i < p; i++) order[i] = i;
            Array.Sort(order, 0, p, Comparer<int>.Create((a, b) =>
            {
                int cmp = scores[b].CompareTo(scores[a]);
                return cmp != 0 ? cmp : a.CompareTo(b);
            }));
            var selected = new int[k];
            Array.Copy(order, 0, selected, 0, k);
            Array.Sort(selected);
            return selected;
        }
        finally
        {
            ArrayPool<int>.Shared.Return(order);
        }
    }

    private static Matrix<T> SelectColumnsFastCpu(Matrix<T> data, int[] selectedIndices)
    {
        int rows = data.Rows;
        int srcCols = data.Columns;
        int dstCols = selectedIndices.Length;
        var result = new Matrix<T>(rows, dstCols);
        var srcSpan = data.AsSpan();
        var dstSpan = result.AsWritableSpan();

        if (typeof(T) == typeof(double))
        {
            ref double sRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(srcSpan));
            ref double dRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dstSpan));
            for (int r = 0; r < rows; r++)
            {
                int sOff = r * srcCols;
                int dOff = r * dstCols;
                for (int c = 0; c < dstCols; c++)
                    Unsafe.Add(ref dRef, dOff + c) = Unsafe.Add(ref sRef, sOff + selectedIndices[c]);
            }
        }
        else
        {
            ref float sRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(srcSpan));
            ref float dRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dstSpan));
            for (int r = 0; r < rows; r++)
            {
                int sOff = r * srcCols;
                int dOff = r * dstCols;
                for (int c = 0; c < dstCols; c++)
                    Unsafe.Add(ref dRef, dOff + c) = Unsafe.Add(ref sRef, sOff + selectedIndices[c]);
            }
        }

        return result;
    }

    /// <inheritdoc />
    protected override Matrix<T> InverseTransformCore(Matrix<T> data)
    {
        throw new NotSupportedException("MultiSURF does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("MultiSURF has not been fitted.");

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
