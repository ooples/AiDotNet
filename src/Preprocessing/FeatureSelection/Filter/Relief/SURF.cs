using System.Buffers;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using AiDotNet.Helpers;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Enums;
using AiDotNet.Attributes;

namespace AiDotNet.Preprocessing.FeatureSelection.Filter.Relief;

/// <summary>
/// Spatially Uniform ReliefF (SURF) for feature selection.
/// </summary>
/// <remarks>
/// <para>
/// SURF is a variant of ReliefF that uses distance thresholds instead of k
/// nearest neighbors. It considers all instances within a threshold distance,
/// making it more robust and parameter-free for the neighbor count.
/// </para>
/// <para><b>For Beginners:</b> Unlike ReliefF which looks at exactly k neighbors,
/// SURF looks at all neighbors within a certain distance. This is more natural
/// because it considers the actual distribution of your data - areas with more
/// data points contribute more comparisons.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type for calculations.</typeparam>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class SURF<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, ISupervisedFeatureSelector<T>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;
    private readonly double _distanceThreshold;

    private Vector<T>? _featureWeights;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    /// <inheritdoc />
    public int NFeaturesToSelect => _nFeaturesToSelect;
    public double DistanceThreshold => _distanceThreshold;
    public Vector<T>? FeatureWeights => _featureWeights;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public SURF(
        int nFeaturesToSelect = 10,
        double distanceThreshold = 0.5,
        int[]? columnIndices = null)
        : base(columnIndices)
    {
        if (nFeaturesToSelect < 1)
            throw new ArgumentException("Number of features must be at least 1.", nameof(nFeaturesToSelect));
        if (distanceThreshold <= 0)
            throw new ArgumentException("Distance threshold must be positive.", nameof(distanceThreshold));

        _nFeaturesToSelect = nFeaturesToSelect;
        _distanceThreshold = distanceThreshold;
    }

    /// <inheritdoc />
    protected override void FitCore(Matrix<T> data)
    {
        throw new InvalidOperationException(
            "SURF requires target values. Use Fit(Matrix<T> data, Vector<T> target) instead.");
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

        // Features scaled to [0, 1] by their range (a constant feature never differs) and integer class labels
        var scaled = FeatureScoringTensorOps.RangeScaled(FilterStatisticTensorOps.AsTensor(data));
        var classIndex = FilterStatisticTensorOps.ClassIndex(target, out int classCount);
        var classOneHot = FilterStatisticTensorOps.ClassOneHot<T>(classIndex, classCount);

        // Threshold: the mean pairwise distance among the first (up to) 100 instances, times the threshold factor
        var head = FeatureScoringTensorOps.Rows(scaled, Enumerable.Range(0, Math.Min(100, n)).ToArray());
        T threshold = NumOps.Multiply(MeanPairDistance(head), NumOps.FromDouble(_distanceThreshold));

        // Neighbours within the threshold, split into hits (same class) and misses; an instance is not its own.
        // W -= diff(hit) / (n * #hits), W += diff(miss) / (n * #misses), one block of instances at a time.
        var weights = new Tensor<T>(new[] { p });
        foreach (var block in FeatureScoringTensorOps.RowBlocks(Enumerable.Range(0, n).ToArray(), n))
        {
            var rows = FeatureScoringTensorOps.Rows(scaled, block);
            var others = PreprocessingTensorOps.OneMinus(FeatureScoringTensorOps.SelfMask<T>(block, n));
            var near = engine.TensorMultiply(PreprocessingTensorOps.OneMinus(
                engine.TensorGreaterThan(engine.TensorCDist(rows, scaled, 2.0), threshold)), others);
            var sameClass = engine.TensorMatMul(
                FeatureScoringTensorOps.Rows(classOneHot, block), engine.TensorTranspose(classOneHot));
            var hits = engine.TensorMultiply(near, sameClass);
            var misses = engine.TensorMultiply(near, PreprocessingTensorOps.OneMinus(sameClass));
            weights = engine.TensorAdd(weights, FeatureScoringTensorOps.PairWeightedDifference(
                rows, scaled, FeatureScoringTensorOps.NearNeighbourPairWeight(hits, misses, n)));
        }

        _featureWeights = weights.ToVector();

        // Select top features
        _selectedIndices = PreprocessingTensorOps.TopKIndicesSorted(weights, Math.Min(_nFeaturesToSelect, p));

        IsFitted = true;
    }

    /// <summary>
    /// The mean Euclidean distance between the distinct pairs of the rows of <paramref name="rows"/> ([s, p]), or 1
    /// for fewer than two rows. Each row's distance sum is divided by <c>s (s - 1)</c> before the rows are added: the
    /// sum of all s (s - 1) distances overflows Half once the mean distance passes about 6.6 (some 264 range-scaled
    /// features at s = 100), which made the threshold infinite and every pair a neighbour.
    /// </summary>
    internal static T MeanPairDistance(Tensor<T> rows)
    {
        var engine = AiDotNetEngine.Current;
        var ops = MathHelper.GetNumericOperations<T>();
        int s = rows.Shape[0];
        if (s < 2)
            return ops.One;

        return engine.TensorSum(engine.TensorDivideScalar(
            engine.ReduceSum(engine.TensorCDist(rows, rows, 2.0), new[] { 1 }, false), ops.FromDouble((double)s * (s - 1))));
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
            throw new InvalidOperationException("SURF has not been fitted.");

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
        int[] classLabels = ArrayPool<int>.Shared.Rent(n);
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
                for (int i = 0; i < n; i++)
                    classLabels[i] = (int)Math.Round(Unsafe.Add(ref yRef, i));
            }
            else
            {
                ref float yRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(ySpan));
                for (int i = 0; i < n; i++)
                    classLabels[i] = (int)Math.Round(Unsafe.Add(ref yRef, i));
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

            int s = Math.Min(100, n);
            double meanPairDist;
            if (s < 2)
            {
                meanPairDist = 1.0;
            }
            else
            {
                double sumPair = 0.0;
                if (fullDist is not null)
                {
                    for (int i = 0; i < s; i++)
                    {
                        int rowOff = i * n;
                        for (int j = i + 1; j < s; j++)
                            sumPair += fullDist[rowOff + j];
                    }
                }
                else
                {
                    for (int i = 0; i < s; i++)
                    {
                        int iOff = i * p;
                        for (int j = i + 1; j < s; j++)
                        {
                            int jOff = j * p;
                            double dSq = 0.0;
                            for (int f = 0; f < p; f++)
                            {
                                double diff = xNorm[iOff + f] - xNorm[jOff + f];
                                dSq += diff * diff;
                            }
                            sumPair += Math.Sqrt(dSq);
                        }
                    }
                }
                meanPairDist = (2.0 * sumPair) / ((double)s * (s - 1));
            }

            double threshold = meanPairDist * _distanceThreshold;
            Array.Clear(weights, 0, p);

            for (int i = 0; i < n; i++)
            {
                int iOff = i * p;
                int ci = classLabels[i];
                int hitCount = 0;
                int missCount = 0;

                if (fullDist is not null)
                {
                    int rowOff = i * n;
                    for (int j = 0; j < n; j++)
                    {
                        if (j == i) continue;
                        if (fullDist[rowOff + j] <= threshold)
                        {
                            if (classLabels[j] == ci) hitCount++;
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
                            double w = classLabels[j] == ci ? hitScale : missScale;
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
                        if (d <= threshold)
                        {
                            if (classLabels[j] == ci) hitCount++;
                            else missCount++;
                        }
                    }

                    if (hitCount == 0 && missCount == 0) continue;
                    double hitScale = hitCount > 0 ? -1.0 / ((double)n * hitCount) : 0.0;
                    double missScale = missCount > 0 ? 1.0 / ((double)n * missCount) : 0.0;

                    for (int j = 0; j < n; j++)
                    {
                        if (rowDist[j] <= threshold)
                        {
                            double w = classLabels[j] == ci ? hitScale : missScale;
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
            ArrayPool<int>.Shared.Return(classLabels);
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
        throw new NotSupportedException("SURF does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("SURF has not been fitted.");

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
