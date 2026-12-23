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

namespace AiDotNet.Preprocessing.FeatureSelection.Classification;

/// <summary>
/// Gini Impurity based Feature Selection.
/// </summary>
/// <remarks>
/// <para>
/// Selects features based on their ability to reduce Gini impurity when used
/// for splitting data, similar to decision tree feature importance.
/// </para>
/// <para><b>For Beginners:</b> Gini impurity measures how mixed up the classes are.
/// A pure group (all same class) has impurity 0. This selector keeps features that
/// best reduce impurity when used to split the data - the same criterion decision
/// trees use.
/// </para>
/// </remarks>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class GiniImpuritySelector<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, ISupervisedFeatureSelector<T>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;
    private readonly int _nSplits;

    private Vector<T>? _giniReductions;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    /// <inheritdoc />
    public int NFeaturesToSelect => _nFeaturesToSelect;
    public Vector<T>? GiniReductions => _giniReductions;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public GiniImpuritySelector(
        int nFeaturesToSelect = 10,
        int nSplits = 10,
        int[]? columnIndices = null)
        : base(columnIndices)
    {
        if (nFeaturesToSelect < 1)
            throw new ArgumentException("Number of features must be at least 1.", nameof(nFeaturesToSelect));

        _nFeaturesToSelect = nFeaturesToSelect;
        _nSplits = nSplits;
    }

    /// <inheritdoc />
    protected override void FitCore(Matrix<T> data)
    {
        throw new InvalidOperationException(
            "GiniImpuritySelector requires target values. Use Fit(Matrix<T> data, Vector<T> target) instead.");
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
        var membership = engine.TensorTranspose(PreprocessingTensorOps.ClassOneHot<T>(classIndex, classes.Length)); // [k, n]
        // Class counts are kept in double: summed in a narrow T (Half stops counting at 2048) they saturate
        var membershipCounts = membership.Cast<double>();
        var classTotals = engine.ReduceSum(membershipCounts, new[] { 1 }, true);                                 // [k, 1]
        double count = n;
        double parentGini = 1.0 - TensorReductionHelper.SumOfSquares(engine, engine.TensorDivideScalar(classTotals, count));

        // Candidate thresholds min + s * (max - min) / (nSplits + 1) for s = 1..nSplits, one row per split
        var minVal = PreprocessingTensorOps.ColumnMin(X);
        var step = engine.TensorDivideScalar(
            engine.TensorSubtract(PreprocessingTensorOps.ColumnMax(X), minVal), NumOps.FromDouble(_nSplits + 1));
        var splitNumbers = new int[_nSplits];
        for (int s = 0; s < _nSplits; s++)
            splitNumbers[s] = s + 1;
        var thresholds = engine.TensorAdd(
            engine.Reshape(minVal, new[] { 1, p }),
            engine.TensorOuter(new Tensor<int>(splitNumbers, new[] { _nSplits }).Cast<T>(), step)); // [nSplits, p]

        var parent = PreprocessingTensorOps.Filled(new[] { p }, parentGini);
        var bestReduction = new Tensor<double>(new[] { p });
        for (int s = 0; s < _nSplits; s++)
        {
            // Split data: left is x <= threshold
            var threshold = engine.TensorBroadcastTo(PreprocessingTensorOps.Row(thresholds, s), new[] { n, p });
            var left = PreprocessingTensorOps.Not(engine.TensorGreaterThan(X, threshold)).Cast<double>();
            var leftCounts = engine.TensorMatMul(membershipCounts, left);                                // [k, p]
            var rightCounts = engine.TensorSubtract(classTotals, leftCounts);
            var leftN = engine.ReduceSum(leftCounts, new[] { 0 }, false);                           // [p]
            var rightN = engine.ReduceSum(rightCounts, new[] { 0 }, false);

            // Child Gini values: 1 - sum_c (count_c / size)^2
            var leftGini = PreprocessingTensorOps.OneMinus(
                engine.ReduceSum(engine.TensorSquare(engine.TensorDivide(leftCounts, leftN)), new[] { 0 }, false));
            var rightGini = PreprocessingTensorOps.OneMinus(
                engine.ReduceSum(engine.TensorSquare(engine.TensorDivide(rightCounts, rightN)), new[] { 0 }, false));

            var weightedChildGini = engine.TensorDivideScalar(
                engine.TensorAdd(engine.TensorMultiply(leftN, leftGini), engine.TensorMultiply(rightN, rightGini)), count);
            var reduction = engine.TensorSubtract(parent, weightedChildGini);

            // Splits with an empty side are skipped
            var valid = engine.TensorMultiply(engine.TensorGreaterThan(leftN, 0.0), engine.TensorGreaterThan(rightN, 0.0));
            bestReduction = engine.TensorMax(bestReduction, engine.TensorWhere(valid, reduction, bestReduction));
        }

        _giniReductions = bestReduction.Cast<T>().ToVector();

        int numToSelect = Math.Min(_nFeaturesToSelect, p);
        _selectedIndices = PreprocessingTensorOps.TopKIndicesSorted(bestReduction, numToSelect);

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
        double[] bestRed = ArrayPool<double>.Shared.Rent(p);

        try
        {
            for (int i = 0; i < n; i++)
            {
                double v = isDouble ? Unsafe.Add(ref dTarget, i) : Unsafe.Add(ref fTarget, i);
                int lbl = (int)Math.Round(v);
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

            int nSplits = _nSplits;
            int nBuckets = nSplits + 1;
            int[] classTotals = ArrayPool<int>.Shared.Rent(k);
            int[] bucketCounts = ArrayPool<int>.Shared.Rent(nBuckets * k);
            int[] leftCounts = ArrayPool<int>.Shared.Rent(k);
            double[] thresholds = ArrayPool<double>.Shared.Rent(Math.Max(1, nSplits));
            try
            {
                Array.Clear(classTotals, 0, k);
                for (int i = 0; i < n; i++)
                {
                    int c = Array.BinarySearch(uniqueBuf, 0, k, rawLabels[i]);
                    classIndex[i] = c;
                    classTotals[c]++;
                }

                double invN = 1.0 / n;
                double sumSq = 0.0;
                for (int c = 0; c < k; c++)
                {
                    double pr = classTotals[c] * invN;
                    sumSq += pr * pr;
                }
                double parentGini = 1.0 - sumSq;

                for (int j = 0; j < p; j++)
                {
                    double cMin = isDouble ? Unsafe.Add(ref dData, j) : Unsafe.Add(ref fData, j);
                    double cMax = cMin;
                    for (int i = 1; i < n; i++)
                    {
                        double v = isDouble ? Unsafe.Add(ref dData, i * p + j) : Unsafe.Add(ref fData, i * p + j);
                        if (v < cMin) cMin = v;
                        if (v > cMax) cMax = v;
                    }

                    double best = 0.0;
                    if (nSplits > 0)
                    {
                        double step = (cMax - cMin) / (nSplits + 1);
                        for (int s = 0; s < nSplits; s++)
                            thresholds[s] = isDouble
                                ? cMin + (s + 1) * step
                                : (float)cMin + (s + 1) * (float)step;

                        Array.Clear(bucketCounts, 0, nBuckets * k);
                        if (step > 0.0)
                        {
                            double invStep = 1.0 / step;
                            for (int i = 0; i < n; i++)
                            {
                                double v = isDouble ? Unsafe.Add(ref dData, i * p + j) : Unsafe.Add(ref fData, i * p + j);
                                int b = (int)((v - cMin) * invStep) - 1;
                                if (b < 0) b = 0;
                                else if (b > nSplits) b = nSplits;
                                // Exact boundary adjustment matching v <= thresholds[s]
                                while (b > 0 && v <= thresholds[b - 1]) b--;
                                while (b < nSplits && v > thresholds[b]) b++;
                                bucketCounts[b * k + classIndex[i]]++;
                            }
                        }
                        else
                        {
                            // All values equal cMin == thresholds[0] -> all go to bucket 0
                            for (int c = 0; c < k; c++)
                                bucketCounts[c] = classTotals[c];
                        }

                        Array.Clear(leftCounts, 0, k);
                        int leftN = 0;
                        for (int s = 0; s < nSplits; s++)
                        {
                            int bOff = s * k;
                            for (int c = 0; c < k; c++)
                            {
                                int cnt = bucketCounts[bOff + c];
                                leftCounts[c] += cnt;
                                leftN += cnt;
                            }
                            int rightN = n - leftN;
                            if (leftN > 0 && rightN > 0)
                            {
                                double invL = 1.0 / leftN;
                                double invR = 1.0 / rightN;
                                double lSq = 0.0;
                                double rSq = 0.0;
                                for (int c = 0; c < k; c++)
                                {
                                    double lp = leftCounts[c] * invL;
                                    double rp = (classTotals[c] - leftCounts[c]) * invR;
                                    lSq += lp * lp;
                                    rSq += rp * rp;
                                }
                                double leftGini = 1.0 - lSq;
                                double rightGini = 1.0 - rSq;
                                double weightedChildGini = (leftN * leftGini + rightN * rightGini) * invN;
                                double red = parentGini - weightedChildGini;
                                if (red > best) best = red;
                            }
                        }
                    }

                    bestRed[j] = best;
                }
            }
            finally
            {
                ArrayPool<int>.Shared.Return(classTotals);
                ArrayPool<int>.Shared.Return(bucketCounts);
                ArrayPool<int>.Shared.Return(leftCounts);
                ArrayPool<double>.Shared.Return(thresholds);
            }

            var scoreVec = new Vector<T>(p);
            var scoreSpan = scoreVec.AsWritableSpan();
            if (isDouble)
            {
                ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(scoreSpan));
                for (int j = 0; j < p; j++)
                    Unsafe.Add(ref dst, j) = bestRed[j];
            }
            else
            {
                ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(scoreSpan));
                for (int j = 0; j < p; j++)
                    Unsafe.Add(ref dst, j) = (float)bestRed[j];
            }
            _giniReductions = scoreVec;

            int numToSelect = Math.Min(_nFeaturesToSelect, p);
            int[] order = ArrayPool<int>.Shared.Rent(p);
            try
            {
                for (int j = 0; j < p; j++) order[j] = j;
                Array.Sort(order, 0, p, Comparer<int>.Create((aIdx, bIdx) =>
                {
                    int cmp = bestRed[bIdx].CompareTo(bestRed[aIdx]);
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
            ArrayPool<double>.Shared.Return(bestRed);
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
            throw new InvalidOperationException("GiniImpuritySelector has not been fitted.");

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
        throw new NotSupportedException("GiniImpuritySelector does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("GiniImpuritySelector has not been fitted.");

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
