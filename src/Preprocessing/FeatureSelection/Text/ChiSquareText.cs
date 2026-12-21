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

namespace AiDotNet.Preprocessing.FeatureSelection.Text;

/// <summary>
/// Chi-Square test for text classification feature selection.
/// </summary>
/// <remarks>
/// <para>
/// Applies chi-square test to measure the association between terms and
/// document classes. Terms with high chi-square values are more discriminative.
/// </para>
/// <para><b>For Beginners:</b> This test finds words that appear significantly
/// more often in one class than expected by chance. These discriminative words
/// are the best features for text classification.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type for calculations.</typeparam>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class ChiSquareText<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, ISupervisedFeatureSelector<T>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;
    private readonly bool _binarize;

    private Vector<T>? _chiSquareScores;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    /// <inheritdoc />
    public int NFeaturesToSelect => _nFeaturesToSelect;
    public Vector<T>? ChiSquareScores => _chiSquareScores;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public ChiSquareText(
        int nFeaturesToSelect = 100,
        bool binarize = true,
        int[]? columnIndices = null)
        : base(columnIndices)
    {
        if (nFeaturesToSelect < 1)
            throw new ArgumentException("Number of features must be at least 1.", nameof(nFeaturesToSelect));

        _nFeaturesToSelect = nFeaturesToSelect;
        _binarize = binarize;
    }

    /// <inheritdoc />
    protected override void FitCore(Matrix<T> data)
    {
        throw new InvalidOperationException(
            "ChiSquareText requires target values. Use Fit(Matrix<T> data, Vector<T> target) instead.");
    }

    /// <inheritdoc />
    public void Fit(Matrix<T> data, Vector<T> target)
    {
        if (data.Rows != target.Length)
            throw new ArgumentException("Target length must match rows in data.");

        _nInputFeatures = data.Columns;
        int n = data.Rows;
        int p = data.Columns;

        if (Engine.GetType() == typeof(CpuEngine) && !GraphMode.IsActive && GradientTape<T>.Current is null
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)) && n > 0 && p > 0)
        {
            FitCpuFast(data, target, n, p);
            return;
        }

        // Get unique classes and each document's class
        var labels = Tensor<T>.FromVector(target);
        var classList = PreprocessingTensorOps.SortedUnique(labels);
        int nClasses = classList.Length;
        var classIndex = PreprocessingTensorOps.LookupSorted(classList, labels, out _);
        var membership = Engine.TensorOneHot<T>(classIndex, nClasses);

        // Term presence and the one-vs-rest 2x2 contingency counts of every (class, term):
        // a = present & class, b = present & other, c = absent & class, d = absent & other
        var present = Engine.TensorGreaterThan(Tensor<T>.FromMatrix(data), NumOps.FromDouble(_binarize ? 0 : 0.5));
        var shape = new[] { nClasses, p };
        T total = NumOps.FromDouble(n);
        var a = Engine.TensorMatMul(Engine.TensorTranspose(membership), present);
        // (document counts summed as int: a 0/1 sum in T stops counting at 2048 for Half)
        var termCount = Engine.TensorBroadcastTo(Engine.ReduceSum(present.Cast<int>(), new[] { 0 }, true).Cast<T>(), shape);
        var classCount = Engine.TensorBroadcastTo(Engine.Reshape(
            Engine.ReduceSum(membership.Cast<int>(), new[] { 0 }, false).Cast<T>(), new[] { nClasses, 1 }), shape);
        var absentCount = Engine.TensorAddScalar(Engine.TensorNegate(termCount), total);
        var otherCount = Engine.TensorAddScalar(Engine.TensorNegate(classCount), total);
        var b = Engine.TensorSubtract(termCount, a);
        var c = Engine.TensorSubtract(classCount, a);
        var d = Engine.TensorSubtract(otherCount, b);

        // chi2(t, c) = sum over the four cells of (observed - expected)^2 / expected (cells with expected > 0)
        var chiSq = Engine.TensorAdd(
            Engine.TensorAdd(CellTerm(a, termCount, classCount, total), CellTerm(b, termCount, otherCount, total)),
            Engine.TensorAdd(CellTerm(c, absentCount, classCount, total), CellTerm(d, absentCount, otherCount, total)));

        // chi2_avg(t) = sum_c P(c) chi2(t, c) (Yang and Pedersen, 1997)
        var prior = Engine.TensorDivideScalar(classCount, total);
        var scores = Engine.ReduceSum(Engine.TensorMultiply(prior, chiSq), new[] { 0 }, false);
        _chiSquareScores = scores.ToVector();

        _selectedIndices = PreprocessingTensorOps.TopKIndicesSorted(scores, Math.Min(_nFeaturesToSelect, p));

        IsFitted = true;
    }

    private void FitCpuFast(Matrix<T> data, Vector<T> target, int n, int p)
    {
        bool isDouble = typeof(T) == typeof(double);
        var targetSpan = target.AsSpan();
        var dataSpan = data.AsSpan();

        var classIndex = ArrayPool<int>.Shared.Rent(n);
        try
        {
            var uniqueList = new List<double>();
            var classMap = new Dictionary<double, int>();
            if (isDouble)
            {
                ref double ySpan = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(targetSpan));
                for (int i = 0; i < n; i++)
                {
                    double v = Unsafe.Add(ref ySpan, i);
                    if (!classMap.ContainsKey(v))
                    {
                        classMap[v] = uniqueList.Count;
                        uniqueList.Add(v);
                    }
                }
            }
            else
            {
                ref float ySpan = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(targetSpan));
                for (int i = 0; i < n; i++)
                {
                    double v = Unsafe.Add(ref ySpan, i);
                    if (!classMap.ContainsKey(v))
                    {
                        classMap[v] = uniqueList.Count;
                        uniqueList.Add(v);
                    }
                }
            }

            uniqueList.Sort();
            int nClasses = uniqueList.Count;
            classMap.Clear();
            for (int c = 0; c < nClasses; c++)
                classMap[uniqueList[c]] = c;

            var classCounts = ArrayPool<int>.Shared.Rent(nClasses);
            var termCounts = ArrayPool<int>.Shared.Rent(p);
            var aCounts = ArrayPool<int>.Shared.Rent(nClasses * p);
            var scores = ArrayPool<double>.Shared.Rent(p);
            var idxBuf = ArrayPool<int>.Shared.Rent(p);
            try
            {
                Array.Clear(classCounts, 0, nClasses);
                Array.Clear(termCounts, 0, p);
                Array.Clear(aCounts, 0, nClasses * p);
                Array.Clear(scores, 0, p);

                if (isDouble)
                {
                    ref double ySpan = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(targetSpan));
                    for (int i = 0; i < n; i++)
                    {
                        int c = classMap[Unsafe.Add(ref ySpan, i)];
                        classIndex[i] = c;
                        classCounts[c]++;
                    }
                }
                else
                {
                    ref float ySpan = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(targetSpan));
                    for (int i = 0; i < n; i++)
                    {
                        int c = classMap[Unsafe.Add(ref ySpan, i)];
                        classIndex[i] = c;
                        classCounts[c]++;
                    }
                }

                double threshold = _binarize ? 0.0 : 0.5;
                if (isDouble)
                {
                    ref double dSpan = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dataSpan));
                    for (int i = 0; i < n; i++)
                    {
                        int cOff = classIndex[i] * p;
                        int dOff = i * p;
                        for (int j = 0; j < p; j++)
                        {
                            if (Unsafe.Add(ref dSpan, dOff + j) > threshold)
                            {
                                termCounts[j]++;
                                aCounts[cOff + j]++;
                            }
                        }
                    }
                }
                else
                {
                    ref float dSpan = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dataSpan));
                    float thresholdF = (float)threshold;
                    for (int i = 0; i < n; i++)
                    {
                        int cOff = classIndex[i] * p;
                        int dOff = i * p;
                        for (int j = 0; j < p; j++)
                        {
                            if (Unsafe.Add(ref dSpan, dOff + j) > thresholdF)
                            {
                                termCounts[j]++;
                                aCounts[cOff + j]++;
                            }
                        }
                    }
                }

                double invN = 1.0 / n;
                for (int c = 0; c < nClasses; c++)
                {
                    double cc = classCounts[c];
                    double other = n - cc;
                    double prior = cc * invN;
                    double otherFrac = other * invN;
                    int cOff = c * p;

                    for (int j = 0; j < p; j++)
                    {
                        double tc = termCounts[j];
                        double abs = n - tc;
                        double a = aCounts[cOff + j];
                        double b = tc - a;
                        double cv = cc - a;
                        double d = other - b;

                        double chi2 = 0.0;
                        double expA = tc * prior;
                        if (expA > 0.0) { double diff = a - expA; chi2 += diff * (diff / expA); }
                        double expB = tc * otherFrac;
                        if (expB > 0.0) { double diff = b - expB; chi2 += diff * (diff / expB); }
                        double expC = abs * prior;
                        if (expC > 0.0) { double diff = cv - expC; chi2 += diff * (diff / expC); }
                        double expD = abs * otherFrac;
                        if (expD > 0.0) { double diff = d - expD; chi2 += diff * (diff / expD); }

                        scores[j] += prior * chi2;
                    }
                }

                var scoreVec = new Vector<T>(p);
                var svSpan = scoreVec.AsWritableSpan();
                if (isDouble)
                {
                    ref double svD = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(svSpan));
                    for (int j = 0; j < p; j++) Unsafe.Add(ref svD, j) = scores[j];
                }
                else
                {
                    ref float svF = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(svSpan));
                    for (int j = 0; j < p; j++) Unsafe.Add(ref svF, j) = (float)scores[j];
                }
                _chiSquareScores = scoreVec;

                int k = Math.Min(_nFeaturesToSelect, p);
                for (int j = 0; j < p; j++) idxBuf[j] = j;
                Array.Sort(idxBuf, 0, p, Comparer<int>.Create((x1, x2) =>
                {
                    int cmp = scores[x2].CompareTo(scores[x1]);
                    return cmp != 0 ? cmp : x1.CompareTo(x2);
                }));
                var selected = new int[k];
                Array.Copy(idxBuf, 0, selected, 0, k);
                Array.Sort(selected);
                _selectedIndices = selected;
                IsFitted = true;
            }
            finally
            {
                ArrayPool<int>.Shared.Return(classCounts);
                ArrayPool<int>.Shared.Return(termCounts);
                ArrayPool<int>.Shared.Return(aCounts);
                ArrayPool<double>.Shared.Return(scores);
                ArrayPool<int>.Shared.Return(idxBuf);
            }
        }
        finally
        {
            ArrayPool<int>.Shared.Return(classIndex);
        }
    }

    /// <summary>
    /// <c>(observed - expected)^2 / expected</c> with <c>expected = rowTotal * columnTotal / n</c>, 0 where the
    /// expected count is not positive.
    /// </summary>
    private Tensor<T> CellTerm(Tensor<T> observed, Tensor<T> rowTotal, Tensor<T> columnTotal, T n)
    {
        // rowTotal (columnTotal / n) and difference (difference / expected): the products rowTotal columnTotal and
        // difference^2 reach n^2, past Half's 65504 from about 256 documents, while every factor here stays below n
        var expected = Engine.TensorMultiply(rowTotal, Engine.TensorDivideScalar(columnTotal, n));
        var positive = Engine.TensorGreaterThan(expected, NumOps.Zero);
        var safeExpected = Engine.TensorWhere(positive, expected, PreprocessingTensorOps.Filled(expected.Shape.ToArray(), NumOps.One));
        var difference = Engine.TensorSubtract(observed, expected);
        return SelectorTensorOps.ZeroUnless(positive, Engine.TensorMultiply(difference, Engine.TensorDivide(difference, safeExpected)));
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
            throw new InvalidOperationException("ChiSquareText has not been fitted.");

        if (Engine.GetType() == typeof(CpuEngine) && !GraphMode.IsActive && GradientTape<T>.Current is null
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            int n = data.Rows;
            int p = data.Columns;
            int k = _selectedIndices.Length;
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

        return PreprocessingTensorOps.SelectColumns(data, _selectedIndices);
    }

    /// <inheritdoc />
    protected override Matrix<T> InverseTransformCore(Matrix<T> data)
    {
        throw new NotSupportedException("ChiSquareText does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("ChiSquareText has not been fitted.");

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
