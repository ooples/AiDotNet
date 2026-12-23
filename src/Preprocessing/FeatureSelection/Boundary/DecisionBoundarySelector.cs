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

namespace AiDotNet.Preprocessing.FeatureSelection.Boundary;

/// <summary>
/// Decision Boundary based Feature Selection.
/// </summary>
/// <remarks>
/// <para>
/// Selects features based on how clearly they separate classes at the decision
/// boundary, focusing on features that create clean class separations.
/// </para>
/// <para><b>For Beginners:</b> A decision boundary is where the classifier switches
/// from predicting one class to another. Features that create clear, simple boundaries
/// are easier for classifiers to use effectively.
/// </para>
/// </remarks>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class DecisionBoundarySelector<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, ISupervisedFeatureSelector<T>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;

    private Vector<T>? _boundaryClarityScores;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    /// <inheritdoc />
    public int NFeaturesToSelect => _nFeaturesToSelect;
    public Vector<T>? BoundaryClarityScores => _boundaryClarityScores;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public DecisionBoundarySelector(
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
            "DecisionBoundarySelector requires target values. Use Fit(Matrix<T> data, Vector<T> target) instead.");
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
        // Counts and class sums are taken in double: a 0/1 mask summed in a narrow T (Half stops at 2048) saturates
        var X = Tensor<T>.FromMatrix(data).Cast<double>();
        PreprocessingTensorOps.ClassLabels(target, out var classes, out var classIndex);
        int k = classes.Length;
        var membership = engine.TensorTranspose(PreprocessingTensorOps.ClassOneHot<double>(classIndex, k)); // [k, n]
        var classCounts = engine.ReduceSum(membership, new[] { 1 }, false);                             // [k]
        var classMeans = engine.TensorDivide(
            engine.TensorMatMul(membership, X), engine.Reshape(classCounts, new[] { k, 1 }));            // [k, p]

        // For each pair of classes, threshold every feature at the midpoint of the class means and
        // measure the accuracy of that boundary.
        var totalClarity = new Tensor<double>(new[] { p });
        int pairs = 0;
        double half = 0.5;
        for (int ci = 0; ci < k; ci++)
        {
            for (int cj = ci + 1; cj < k; cj++)
            {
                var mean1 = PreprocessingTensorOps.RowVector(classMeans, ci);
                var mean2 = PreprocessingTensorOps.RowVector(classMeans, cj);
                var threshold = engine.TensorMultiplyScalar(engine.TensorAdd(mean1, mean2), half);
                var below = engine.TensorLessThan(X, engine.TensorBroadcastTo(engine.Reshape(threshold, new[] { 1, p }), new[] { n, p }));

                var below1 = engine.Reshape(engine.TensorMatMul(PreprocessingTensorOps.Row(membership, ci), below), new[] { p });
                var below2 = engine.Reshape(engine.TensorMatMul(PreprocessingTensorOps.Row(membership, cj), below), new[] { p });
                var count1 = engine.TensorSlice(classCounts, new[] { ci }, new[] { 1 });
                var count2 = engine.TensorSlice(classCounts, new[] { cj }, new[] { 1 });

                // class 1 below / class 2 at-or-above when mean1 < mean2, the reverse otherwise
                var correctLow = engine.TensorAdd(below1, engine.TensorSubtract(count2, below2));
                var correctHigh = engine.TensorAdd(engine.TensorSubtract(count1, below1), below2);
                var correct = engine.TensorWhere(engine.TensorLessThan(mean1, mean2), correctLow, correctHigh);

                // Clarity score = accuracy at boundary
                totalClarity = engine.TensorAdd(totalClarity, engine.TensorDivide(correct, engine.TensorAdd(count1, count2)));
                pairs++;
            }
        }

        var scores = pairs > 0
            ? engine.TensorDivideScalar(totalClarity, (double)pairs)
            : PreprocessingTensorOps.Filled(new[] { p }, 0.5);
        _boundaryClarityScores = scores.Cast<T>().ToVector();

        int numToSelect = Math.Min(_nFeaturesToSelect, p);
        _selectedIndices = PreprocessingTensorOps.TopKIndicesSorted(scores, numToSelect);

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
        int[] classIndex = ArrayPool<int>.Shared.Rent(n);
        double[] scores = ArrayPool<double>.Shared.Rent(p);

        try
        {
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

            if (k < 2)
            {
                for (int j = 0; j < p; j++) scores[j] = 0.5;
            }
            else
            {
                Array.Clear(scores, 0, p);
                int[] counts = ArrayPool<int>.Shared.Rent(k);
                double[] classMeans = ArrayPool<double>.Shared.Rent(k * p);
                int[] classOffsets = ArrayPool<int>.Shared.Rent(k + 1);
                int[] classCursor = ArrayPool<int>.Shared.Rent(k);
                int[] groupedRows = ArrayPool<int>.Shared.Rent(n);
                try
                {
                    Array.Clear(counts, 0, k);
                    Array.Clear(classMeans, 0, k * p);

                    for (int i = 0; i < n; i++)
                    {
                        int c = Array.BinarySearch(uniqueBuf, 0, k, rawLabels[i]);
                        classIndex[i] = c;
                        counts[c]++;
                        int rowOff = i * p;
                        int cOff = c * p;
                        if (isDouble)
                        {
                            for (int j = 0; j < p; j++)
                                classMeans[cOff + j] += Unsafe.Add(ref dData, rowOff + j);
                        }
                        else
                        {
                            for (int j = 0; j < p; j++)
                                classMeans[cOff + j] += Unsafe.Add(ref fData, rowOff + j);
                        }
                    }

                    classOffsets[0] = 0;
                    for (int c = 0; c < k; c++)
                    {
                        classCursor[c] = classOffsets[c];
                        classOffsets[c + 1] = classOffsets[c] + counts[c];
                        if (counts[c] > 0)
                        {
                            double invC = 1.0 / counts[c];
                            int cOff = c * p;
                            for (int j = 0; j < p; j++)
                                classMeans[cOff + j] *= invC;
                        }
                    }

                    for (int i = 0; i < n; i++)
                    {
                        int c = classIndex[i];
                        groupedRows[classCursor[c]++] = i;
                    }

                    int pairs = 0;
                    for (int ci = 0; ci < k; ci++)
                    {
                        int c1Start = classOffsets[ci];
                        int c1End = classOffsets[ci + 1];
                        int count1 = counts[ci];
                        int off1 = ci * p;

                        for (int cj = ci + 1; cj < k; cj++)
                        {
                            int c2Start = classOffsets[cj];
                            int c2End = classOffsets[cj + 1];
                            int count2 = counts[cj];
                            int off2 = cj * p;
                            double invTotal = 1.0 / (count1 + count2);

                            for (int j = 0; j < p; j++)
                            {
                                double m1 = classMeans[off1 + j];
                                double m2 = classMeans[off2 + j];
                                double threshold = 0.5 * (m1 + m2);

                                int below1 = 0;
                                if (isDouble)
                                {
                                    for (int idx = c1Start; idx < c1End; idx++)
                                    {
                                        if (Unsafe.Add(ref dData, groupedRows[idx] * p + j) < threshold)
                                            below1++;
                                    }
                                }
                                else
                                {
                                    for (int idx = c1Start; idx < c1End; idx++)
                                    {
                                        if (Unsafe.Add(ref fData, groupedRows[idx] * p + j) < threshold)
                                            below1++;
                                    }
                                }

                                int below2 = 0;
                                if (isDouble)
                                {
                                    for (int idx = c2Start; idx < c2End; idx++)
                                    {
                                        if (Unsafe.Add(ref dData, groupedRows[idx] * p + j) < threshold)
                                            below2++;
                                    }
                                }
                                else
                                {
                                    for (int idx = c2Start; idx < c2End; idx++)
                                    {
                                        if (Unsafe.Add(ref fData, groupedRows[idx] * p + j) < threshold)
                                            below2++;
                                    }
                                }

                                int correct = m1 < m2
                                    ? (below1 + (count2 - below2))
                                    : ((count1 - below1) + below2);
                                scores[j] += correct * invTotal;
                            }
                            pairs++;
                        }
                    }

                    if (pairs > 0)
                    {
                        double invPairs = 1.0 / pairs;
                        for (int j = 0; j < p; j++)
                            scores[j] *= invPairs;
                    }
                }
                finally
                {
                    ArrayPool<int>.Shared.Return(counts);
                    ArrayPool<double>.Shared.Return(classMeans);
                    ArrayPool<int>.Shared.Return(classOffsets);
                    ArrayPool<int>.Shared.Return(classCursor);
                    ArrayPool<int>.Shared.Return(groupedRows);
                }
            }

            var scoreVec = new Vector<T>(p);
            var scoreSpan = scoreVec.AsWritableSpan();
            if (isDouble)
            {
                ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(scoreSpan));
                for (int j = 0; j < p; j++)
                    Unsafe.Add(ref dst, j) = scores[j];
            }
            else
            {
                ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(scoreSpan));
                for (int j = 0; j < p; j++)
                    Unsafe.Add(ref dst, j) = (float)scores[j];
            }
            _boundaryClarityScores = scoreVec;

            int numToSelect = Math.Min(_nFeaturesToSelect, p);
            int[] order = ArrayPool<int>.Shared.Rent(p);
            try
            {
                for (int j = 0; j < p; j++) order[j] = j;
                Array.Sort(order, 0, p, Comparer<int>.Create((aIdx, bIdx) =>
                {
                    int cmp = scores[bIdx].CompareTo(scores[aIdx]);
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
            ArrayPool<int>.Shared.Return(classIndex);
            ArrayPool<double>.Shared.Return(scores);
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
            throw new InvalidOperationException("DecisionBoundarySelector has not been fitted.");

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
        throw new NotSupportedException("DecisionBoundarySelector does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("DecisionBoundarySelector has not been fitted.");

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
