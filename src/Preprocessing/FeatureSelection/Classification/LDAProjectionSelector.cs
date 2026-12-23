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
/// Linear Discriminant Analysis Projection based Feature Selection.
/// </summary>
/// <remarks>
/// <para>
/// Selects features based on their contribution to class separation using
/// the ratio of between-class to within-class variance.
/// </para>
/// <para><b>For Beginners:</b> LDA finds directions that best separate classes.
/// This selector measures how much each feature contributes to these separating
/// directions, keeping features that help distinguish between groups.
/// </para>
/// </remarks>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class LDAProjectionSelector<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, ISupervisedFeatureSelector<T>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;

    private Vector<T>? _ldaScores;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    /// <inheritdoc />
    public int NFeaturesToSelect => _nFeaturesToSelect;
    public Vector<T>? LDAScores => _ldaScores;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public LDAProjectionSelector(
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
            "LDAProjectionSelector requires target values. Use Fit(Matrix<T> data, Vector<T> target) instead.");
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
        var membership = PreprocessingTensorOps.ClassOneHot<double>(classIndex, k);                 // [n, k]
        var classCounts = engine.ReduceSum(membership, new[] { 0 }, false);                     // [k]

        // Global mean and class means
        var globalMean = engine.ReduceMean(X, new[] { 0 }, true);                               // [1, p]
        var classMeans = engine.TensorDivide(
            engine.TensorMatMul(engine.TensorTranspose(membership), X), engine.Reshape(classCounts, new[] { k, 1 })); // [k, p]

        // LDA criterion per feature (Sb / Sw ratio approximation)
        var withinClassVar = engine.ReduceSum(
            engine.TensorSquare(engine.TensorSubtract(X, engine.TensorMatMul(membership, classMeans))), new[] { 0 }, false);
        var betweenClassVar = engine.Reshape(
            engine.TensorMatMul(
                engine.Reshape(classCounts, new[] { 1, k }),
                engine.TensorSquare(engine.TensorSubtract(classMeans, globalMean))),
            new[] { p });

        var scores = engine.TensorWhere(
            engine.TensorGreaterThan(withinClassVar, 1e-10),
            engine.TensorDivide(betweenClassVar, withinClassVar),
            new Tensor<double>(new[] { p }));
        _ldaScores = scores.Cast<T>().ToVector();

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
        double[] globalMean = ArrayPool<double>.Shared.Rent(p);
        double[] withinVar = ArrayPool<double>.Shared.Rent(p);
        double[] scores = ArrayPool<double>.Shared.Rent(p);

        try
        {
            Array.Clear(globalMean, 0, p);
            Array.Clear(withinVar, 0, p);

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

            int[] classCounts = ArrayPool<int>.Shared.Rent(k);
            double[] classMeans = ArrayPool<double>.Shared.Rent(k * p);
            try
            {
                Array.Clear(classCounts, 0, k);
                Array.Clear(classMeans, 0, k * p);

                for (int i = 0; i < n; i++)
                {
                    int c = Array.BinarySearch(uniqueBuf, 0, k, rawLabels[i]);
                    classIndex[i] = c;
                    classCounts[c]++;
                    int rowOff = i * p;
                    int cOff = c * p;
                    if (isDouble)
                    {
                        for (int j = 0; j < p; j++)
                        {
                            double v = Unsafe.Add(ref dData, rowOff + j);
                            classMeans[cOff + j] += v;
                            globalMean[j] += v;
                        }
                    }
                    else
                    {
                        for (int j = 0; j < p; j++)
                        {
                            double v = Unsafe.Add(ref fData, rowOff + j);
                            classMeans[cOff + j] += v;
                            globalMean[j] += v;
                        }
                    }
                }

                double invN = 1.0 / n;
                for (int j = 0; j < p; j++)
                    globalMean[j] *= invN;

                for (int c = 0; c < k; c++)
                {
                    if (classCounts[c] > 0)
                    {
                        double invC = 1.0 / classCounts[c];
                        int cOff = c * p;
                        for (int j = 0; j < p; j++)
                            classMeans[cOff + j] *= invC;
                    }
                }

                for (int i = 0; i < n; i++)
                {
                    int rowOff = i * p;
                    int cOff = classIndex[i] * p;
                    if (isDouble)
                    {
                        for (int j = 0; j < p; j++)
                        {
                            double diff = Unsafe.Add(ref dData, rowOff + j) - classMeans[cOff + j];
                            withinVar[j] += diff * diff;
                        }
                    }
                    else
                    {
                        for (int j = 0; j < p; j++)
                        {
                            double diff = Unsafe.Add(ref fData, rowOff + j) - classMeans[cOff + j];
                            withinVar[j] += diff * diff;
                        }
                    }
                }

                for (int j = 0; j < p; j++)
                {
                    double gm = globalMean[j];
                    double sb = 0.0;
                    for (int c = 0; c < k; c++)
                    {
                        double dm = classMeans[c * p + j] - gm;
                        sb += classCounts[c] * dm * dm;
                    }
                    scores[j] = withinVar[j] > 1e-10 ? sb / withinVar[j] : 0.0;
                }
            }
            finally
            {
                ArrayPool<int>.Shared.Return(classCounts);
                ArrayPool<double>.Shared.Return(classMeans);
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
            _ldaScores = scoreVec;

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
            ArrayPool<double>.Shared.Return(globalMean);
            ArrayPool<double>.Shared.Return(withinVar);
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
            throw new InvalidOperationException("LDAProjectionSelector has not been fitted.");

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
        throw new NotSupportedException("LDAProjectionSelector does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("LDAProjectionSelector has not been fitted.");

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
