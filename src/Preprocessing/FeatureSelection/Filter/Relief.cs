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

namespace AiDotNet.Preprocessing.FeatureSelection.Filter;

/// <summary>
/// Relief algorithm for feature selection based on instance-based learning.
/// </summary>
/// <remarks>
/// <para>
/// Relief estimates feature quality by sampling instances and computing the
/// difference between distances to nearest hits (same class) and nearest misses
/// (different class). Features that differentiate classes get higher weights.
/// </para>
/// <para><b>For Beginners:</b> Relief works by looking at individual examples.
/// For each example, it finds the nearest example from the same class (hit) and
/// the nearest from a different class (miss). Good features should have similar
/// values for hits and different values for misses. This intuitive approach
/// works well for detecting local feature relevance.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type for calculations.</typeparam>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class Relief<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, ISupervisedFeatureSelector<T>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;
    private readonly int _nIterations;
    private readonly int? _randomState;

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

    public Relief(
        int nFeaturesToSelect = 10,
        int nIterations = 100,
        int? randomState = null,
        int[]? columnIndices = null)
        : base(columnIndices)
    {
        if (nFeaturesToSelect < 1)
            throw new ArgumentException("Number of features must be at least 1.", nameof(nFeaturesToSelect));
        if (nIterations < 1)
            throw new ArgumentException("Number of iterations must be at least 1.", nameof(nIterations));

        _nFeaturesToSelect = nFeaturesToSelect;
        _nIterations = nIterations;
        _randomState = randomState;
    }

    /// <inheritdoc />
    protected override void FitCore(Matrix<T> data)
    {
        throw new InvalidOperationException(
            "Relief requires target values. Use Fit(Matrix<T> data, Vector<T> target) instead.");
    }

    /// <inheritdoc />
    public void Fit(Matrix<T> data, Vector<T> target)
    {
        if (data.Rows != target.Length)
            throw new ArgumentException("Target length must match rows in data.");

        _nInputFeatures = data.Columns;
        int n = data.Rows;
        int p = data.Columns;

        if (n > 1 && p > 0 &&
            Engine.GetType() == typeof(CpuEngine) &&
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
        var labels = FilterStatisticTensorOps.ClassIndex(target, out int classCount);
        var classOneHot = FilterStatisticTensorOps.ClassOneHot<T>(labels, classCount);

        var rand = _randomState.HasValue
            ? RandomHelper.CreateSeededRandom(_randomState.Value)
            : RandomHelper.CreateSecureRandom();

        int iterations = Math.Min(_nIterations, n);

        // Sample the instances (with replacement), in the same random order as before
        var sampled = Enumerable.Range(0, iterations).Select(_ => rand.Next(n)).ToArray();

        // W += (|x - miss| - |x - hit|) / iterations under the Manhattan distance, for the instances that have both;
        // the instance itself is no neighbour
        var weights = FeatureScoringTensorOps.ReliefWeights(scaled, classOneHot, sampled, 1.0, iterations);
        _featureWeights = weights.ToVector();

        // Select top features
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
            throw new InvalidOperationException("Relief has not been fitted.");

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
        int[] labels = ArrayPool<int>.Shared.Rent(n);
        double[] weights = ArrayPool<double>.Shared.Rent(p);

        try
        {
            var dataSpan = data.AsSpan();
            bool isDouble = typeof(T) == typeof(double);
            if (isDouble)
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
                    double scale = 1.0;
                    double range = maxVal - minVal;
                    if (double.IsInfinity(range))
                    {
                        scale = 0.5;
                        minVal *= scale;
                        maxVal *= scale;
                        range = maxVal - minVal;
                    }
                    if (range > tol)
                    {
                        for (int i = 0; i < n; i++)
                            xNorm[i * p + f] = (Unsafe.Add(ref dRef, i * p + f) * scale - minVal) / range;
                    }
                    else
                    {
                        for (int i = 0; i < n; i++) xNorm[i * p + f] = 0.0;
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
                    double scale = 1.0;
                    double range = maxVal - minVal;
                    if (double.IsInfinity(range))
                    {
                        scale = 0.5;
                        minVal *= scale;
                        maxVal *= scale;
                        range = maxVal - minVal;
                    }
                    if (range > tol)
                    {
                        for (int i = 0; i < n; i++)
                            xNorm[i * p + f] = (Unsafe.Add(ref dRef, i * p + f) * scale - minVal) / range;
                    }
                    else
                    {
                        for (int i = 0; i < n; i++) xNorm[i * p + f] = 0.0;
                    }
                }
            }

            var ySpan = target.AsSpan();
            if (isDouble)
            {
                ref double yRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(ySpan));
                for (int i = 0; i < n; i++) labels[i] = (int)Math.Round(Unsafe.Add(ref yRef, i));
            }
            else
            {
                ref float yRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(ySpan));
                for (int i = 0; i < n; i++) labels[i] = (int)Math.Round(Unsafe.Add(ref yRef, i));
            }

            var rand = _randomState.HasValue
                ? RandomHelper.CreateSeededRandom(_randomState.Value)
                : RandomHelper.CreateSecureRandom();

            int iterations = Math.Min(_nIterations, n);
            double invIter = 1.0 / iterations;
            Array.Clear(weights, 0, p);

            for (int iter = 0; iter < iterations; iter++)
            {
                int idx = rand.Next(n);
                int idxOff = idx * p;
                int cls = labels[idx];
                int bestHit = -1;
                double bestHitDist = double.PositiveInfinity;
                int bestMiss = -1;
                double bestMissDist = double.PositiveInfinity;

                for (int j = 0; j < n; j++)
                {
                    if (j == idx) continue;
                    int jOff = j * p;
                    double l1 = 0.0;
                    for (int f = 0; f < p; f++)
                        l1 += Math.Abs(xNorm[idxOff + f] - xNorm[jOff + f]);

                    if (labels[j] == cls)
                    {
                        if (l1 < bestHitDist)
                        {
                            bestHitDist = l1;
                            bestHit = j;
                        }
                    }
                    else
                    {
                        if (l1 < bestMissDist)
                        {
                            bestMissDist = l1;
                            bestMiss = j;
                        }
                    }
                }

                if (bestHit >= 0 && bestMiss >= 0)
                {
                    int hitOff = bestHit * p;
                    int missOff = bestMiss * p;
                    for (int f = 0; f < p; f++)
                    {
                        double xf = xNorm[idxOff + f];
                        weights[f] += (Math.Abs(xf - xNorm[missOff + f]) - Math.Abs(xf - xNorm[hitOff + f])) * invIter;
                    }
                }
            }

            var wVec = new Vector<T>(p);
            var wSpan = wVec.AsWritableSpan();
            if (isDouble)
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
            ArrayPool<int>.Shared.Return(labels);
            ArrayPool<double>.Shared.Return(weights);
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
        for (int c = 0; c < dstCols; c++)
        {
            if ((uint)selectedIndices[c] >= (uint)srcCols)
                throw new ArgumentOutOfRangeException(nameof(data),
                    $"Selected column index {selectedIndices[c]} is out of range for input with {srcCols} columns.");
        }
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
        throw new NotSupportedException("Relief does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("Relief has not been fitted.");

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
