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

namespace AiDotNet.Preprocessing.FeatureSelection.Distance;

/// <summary>
/// Chebyshev Distance based Feature Selection.
/// </summary>
/// <remarks>
/// <para>
/// Selects features that maximize class separation based on Chebyshev (L-infinity)
/// distance between class centroids.
/// </para>
/// <para><b>For Beginners:</b> Chebyshev distance is the maximum difference in any
/// single dimension. It's useful when you care about the worst-case difference
/// between classes. Features with large maximum separations are preferred.
/// </para>
/// </remarks>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class ChebyshevDistanceSelector<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, ISupervisedFeatureSelector<T>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;

    private Vector<T>? _distanceScores;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    /// <inheritdoc />
    public int NFeaturesToSelect => _nFeaturesToSelect;
    public Vector<T>? DistanceScores => _distanceScores;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public ChebyshevDistanceSelector(
        int nFeaturesToSelect = 10,
        int[]? columnIndices = null)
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
            "ChebyshevDistanceSelector requires target values. Use Fit(Matrix<T> data, Vector<T> target) instead.");
    }

    /// <inheritdoc />
    public void Fit(Matrix<T> data, Vector<T> target)
    {
        if (data.Rows != target.Length)
            throw new ArgumentException("Target length must match rows in data.");

        _nInputFeatures = data.Columns;
        int n = data.Rows;
        int p = data.Columns;

        if (n > 0 && p > 0 &&
            Engine.GetType() == typeof(CpuEngine) &&
            !GraphMode.IsActive &&
            GradientTape<T>.Current is null &&
            (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            FitDirectCpu(data, target, n, p);
            return;
        }

        var engine = Engine;
        var X = Tensor<T>.FromMatrix(data);
        PreprocessingTensorOps.ClassLabels(target, out var classes, out var classIndex);
        int k = classes.Length;

        // Compute min and max of every feature for each class
        var classMin = new Tensor<T>[k];
        var classMax = new Tensor<T>[k];
        for (int c = 0; c < k; c++)
        {
            var rows = FeatureScoringTensorOps.Rows(X, FeatureScoringTensorOps.GroupMembers(classIndex, c));
            classMin[c] = PreprocessingTensorOps.ColumnMin(rows);
            classMax[c] = PreprocessingTensorOps.ColumnMax(rows);
        }

        // Maximum separation between class ranges
        T zero = NumOps.Zero;
        var maxSeparation = new Tensor<T>(new[] { p });
        for (int ci = 0; ci < k; ci++)
        {
            for (int cj = ci + 1; cj < k; cj++)
            {
                // Gap between ranges
                var gap = engine.TensorMax(engine.TensorMax(
                    engine.TensorSubtract(classMin[ci], classMax[cj]),
                    engine.TensorSubtract(classMin[cj], classMax[ci])), zero);

                // Or use maximum absolute difference
                var maxDiff = engine.TensorMax(
                    engine.TensorAbs(engine.TensorSubtract(classMax[ci], classMin[cj])),
                    engine.TensorAbs(engine.TensorSubtract(classMax[cj], classMin[ci])));

                maxSeparation = engine.TensorMax(maxSeparation,
                    engine.TensorWhere(engine.TensorGreaterThan(gap, zero), gap, maxDiff));
            }
        }

        _distanceScores = maxSeparation.ToVector();

        int numToSelect = Math.Min(_nFeaturesToSelect, p);
        _selectedIndices = PreprocessingTensorOps.TopKIndicesSorted(maxSeparation, numToSelect);

        IsFitted = true;
    }

    private void FitDirectCpu(Matrix<T> data, Vector<T> target, int n, int p)
    {
        bool isDouble = typeof(T) == typeof(double);
        var dataSpan = data.AsSpan();
        var targetSpan = target.AsSpan();
        ref double dData = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dataSpan));
        ref float fData = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dataSpan));
        ref double dTarget = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(targetSpan));
        ref float fTarget = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(targetSpan));

        int[] rawLabels = ArrayPool<int>.Shared.Rent(n);
        int[] uniqueBuf = ArrayPool<int>.Shared.Rent(n);
        double[] maxSep = ArrayPool<double>.Shared.Rent(p);

        try
        {
            Array.Clear(maxSep, 0, p);
            for (int i = 0; i < n; i++)
            {
                double tv = isDouble ? Unsafe.Add(ref dTarget, i) : Unsafe.Add(ref fTarget, i);
                int lbl = (int)Math.Round(tv);
                rawLabels[i] = lbl;
                uniqueBuf[i] = lbl;
            }
            Array.Sort(uniqueBuf, 0, n);
            int k = 0;
            for (int i = 0; i < n; i++)
            {
                if (i == 0 || uniqueBuf[i] != uniqueBuf[i - 1])
                    uniqueBuf[k++] = uniqueBuf[i];
            }

            if (k >= 2)
            {
                double[] classMin = ArrayPool<double>.Shared.Rent(k * p);
                double[] classMax = ArrayPool<double>.Shared.Rent(k * p);
                try
                {
                    for (int idx = 0; idx < k * p; idx++)
                    {
                        classMin[idx] = double.PositiveInfinity;
                        classMax[idx] = double.NegativeInfinity;
                    }

                    for (int i = 0; i < n; i++)
                    {
                        int cOff = Array.BinarySearch(uniqueBuf, 0, k, rawLabels[i]) * p;
                        int rowOff = i * p;
                        if (isDouble)
                        {
                            for (int j = 0; j < p; j++)
                            {
                                double v = Unsafe.Add(ref dData, rowOff + j);
                                if (v < classMin[cOff + j]) classMin[cOff + j] = v;
                                if (v > classMax[cOff + j]) classMax[cOff + j] = v;
                            }
                        }
                        else
                        {
                            for (int j = 0; j < p; j++)
                            {
                                double v = Unsafe.Add(ref fData, rowOff + j);
                                if (v < classMin[cOff + j]) classMin[cOff + j] = v;
                                if (v > classMax[cOff + j]) classMax[cOff + j] = v;
                            }
                        }
                    }

                    for (int ci = 0; ci < k; ci++)
                    {
                        int off1 = ci * p;
                        for (int cj = ci + 1; cj < k; cj++)
                        {
                            int off2 = cj * p;
                            for (int j = 0; j < p; j++)
                            {
                                double min1 = classMin[off1 + j];
                                double max1 = classMax[off1 + j];
                                double min2 = classMin[off2 + j];
                                double max2 = classMax[off2 + j];

                                double g1 = min1 - max2;
                                double g2 = min2 - max1;
                                double gap = g1 > g2 ? g1 : g2;
                                if (gap < 0.0) gap = 0.0;

                                double cand;
                                if (gap > 0.0)
                                {
                                    cand = gap;
                                }
                                else
                                {
                                    double d1 = Math.Abs(max1 - min2);
                                    double d2 = Math.Abs(max2 - min1);
                                    cand = d1 > d2 ? d1 : d2;
                                }
                                if (cand > maxSep[j]) maxSep[j] = cand;
                            }
                        }
                    }
                }
                finally
                {
                    ArrayPool<double>.Shared.Return(classMin);
                    ArrayPool<double>.Shared.Return(classMax);
                }
            }

            var scoreVec = new Vector<T>(p);
            var scoreSpan = scoreVec.AsWritableSpan();
            if (isDouble)
            {
                ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(scoreSpan));
                for (int j = 0; j < p; j++)
                    Unsafe.Add(ref dst, j) = maxSep[j];
            }
            else
            {
                ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(scoreSpan));
                for (int j = 0; j < p; j++)
                    Unsafe.Add(ref dst, j) = (float)maxSep[j];
            }
            _distanceScores = scoreVec;

            int numToSelect = Math.Min(_nFeaturesToSelect, p);
            int[] order = ArrayPool<int>.Shared.Rent(p);
            try
            {
                for (int j = 0; j < p; j++) order[j] = j;
                Array.Sort(order, 0, p, Comparer<int>.Create((aIdx, bIdx) =>
                {
                    int cmp = maxSep[bIdx].CompareTo(maxSep[aIdx]);
                    return cmp != 0 ? cmp : aIdx.CompareTo(bIdx);
                }));
                var selected = new int[numToSelect];
                Array.Copy(order, 0, selected, 0, numToSelect);
                Array.Sort(selected);
                _selectedIndices = selected;
            }
            finally
            {
                ArrayPool<int>.Shared.Return(order);
            }

            IsFitted = true;
        }
        finally
        {
            ArrayPool<int>.Shared.Return(rawLabels);
            ArrayPool<int>.Shared.Return(uniqueBuf);
            ArrayPool<double>.Shared.Return(maxSep);
        }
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
            throw new InvalidOperationException("ChebyshevDistanceSelector has not been fitted.");

        if (Engine.GetType() == typeof(CpuEngine) &&
            !GraphMode.IsActive &&
            GradientTape<T>.Current is null &&
            (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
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
            var srcSpan = data.AsSpan();
            var dstSpan = result.AsWritableSpan();
            if (typeof(T) == typeof(double))
            {
                ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(srcSpan));
                ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dstSpan));
                for (int i = 0; i < n; i++)
                {
                    int sRow = i * p;
                    int dRow = i * k;
                    for (int c = 0; c < k; c++)
                        Unsafe.Add(ref dst, dRow + c) = Unsafe.Add(ref src, sRow + _selectedIndices[c]);
                }
            }
            else
            {
                ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(srcSpan));
                ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dstSpan));
                for (int i = 0; i < n; i++)
                {
                    int sRow = i * p;
                    int dRow = i * k;
                    for (int c = 0; c < k; c++)
                        Unsafe.Add(ref dst, dRow + c) = Unsafe.Add(ref src, sRow + _selectedIndices[c]);
                }
            }
            return result;
        }

        return PreprocessingTensorOps.SelectColumns(data, _selectedIndices);
    }

    /// <inheritdoc />
    protected override Matrix<T> InverseTransformCore(Matrix<T> data)
    {
        throw new NotSupportedException("ChebyshevDistanceSelector does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("ChebyshevDistanceSelector has not been fitted.");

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
