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

namespace AiDotNet.Preprocessing.FeatureSelection.Statistical;

/// <summary>
/// Hotelling's T² based Feature Selection.
/// </summary>
/// <remarks>
/// <para>
/// Selects features based on Hotelling's T² statistic, the multivariate
/// generalization of the t-test for comparing two group means.
/// </para>
/// <para><b>For Beginners:</b> While a t-test compares means of one variable,
/// Hotelling's T² compares mean vectors of multiple variables simultaneously.
/// It accounts for correlations between features when testing if two groups differ.
/// Features contributing most to group separation are selected.
/// </para>
/// </remarks>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class HotellingT2Selector<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, ISupervisedFeatureSelector<T>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;

    private Vector<T>? _t2Contributions;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    /// <inheritdoc />
    public int NFeaturesToSelect => _nFeaturesToSelect;
    public Vector<T>? T2Contributions => _t2Contributions;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public HotellingT2Selector(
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
            "HotellingT2Selector requires binary target values. Use Fit(Matrix<T> data, Vector<T> target) instead.");
    }

    /// <inheritdoc />
    public void Fit(Matrix<T> data, Vector<T> target)
    {
        if (data.Rows != target.Length)
            throw new ArgumentException("Target length must match rows in data.");

        _nInputFeatures = data.Columns;
        int n = data.Rows;
        int p = data.Columns;

        if ((typeof(T) == typeof(double) || typeof(T) == typeof(float)) &&
            Engine.GetType() == typeof(CpuEngine) &&
            !GraphMode.IsActive &&
            GradientTape<T>.Current is null &&
            n > 0 &&
            p > 0)
        {
            FitCpuDirect(data, target, n, p);
            IsFitted = true;
            return;
        }

        PreprocessingTensorOps.ClassLabels(target, out var classes, out _);
        if (classes.Length != 2)
            throw new ArgumentException("Hotelling's T² requires exactly 2 classes.");

        // Univariate T^2 = n1 n2 / (n1 + n2) (mean1 - mean2)^2 / pooledVar, which is the two-class ANOVA F
        // (scikit-learn f_classif); a feature with no pooled variance but distinct class means scores +inf.
        var scores = SelectorTensorOps.FClassif(Tensor<T>.FromMatrix(data), target, out _);
        _t2Contributions = scores.ToVector();
        _selectedIndices = PreprocessingTensorOps.TopKIndicesSorted(scores, Math.Min(_nFeaturesToSelect, p));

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
            throw new InvalidOperationException("HotellingT2Selector has not been fitted.");

        if (Engine.GetType() == typeof(CpuEngine) && !GraphMode.IsActive && GradientTape<T>.Current is null)
            return SelectColumnsDirect(data, _selectedIndices);

        return PreprocessingTensorOps.SelectColumns(data, _selectedIndices);
    }

    private void FitCpuDirect(Matrix<T> data, Vector<T> target, int n, int p)
    {
        var clsIdx = ArrayPool<byte>.Shared.Rent(n);
        var sum0 = ArrayPool<double>.Shared.Rent(p);
        var sum1 = ArrayPool<double>.Shared.Rent(p);
        var ssw = ArrayPool<double>.Shared.Rent(p);
        var scores = ArrayPool<double>.Shared.Rent(p);

        try
        {
            var targetSpan = target.AsSpan();
            int c0 = 0;
            int c1 = 0;
            int distinctCount = 0;
            int n0 = 0;
            int n1 = 0;

            if (typeof(T) == typeof(double))
            {
                ref double yRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(targetSpan));
                for (int i = 0; i < n; i++)
                {
                    int lbl = (int)Math.Round(Unsafe.Add(ref yRef, i));
                    if (distinctCount == 0)
                    {
                        c0 = lbl;
                        distinctCount = 1;
                        clsIdx[i] = 0;
                        n0++;
                    }
                    else if (lbl == c0)
                    {
                        clsIdx[i] = 0;
                        n0++;
                    }
                    else if (distinctCount == 1)
                    {
                        c1 = lbl;
                        distinctCount = 2;
                        clsIdx[i] = 1;
                        n1++;
                    }
                    else if (lbl == c1)
                    {
                        clsIdx[i] = 1;
                        n1++;
                    }
                    else
                    {
                        distinctCount = 3;
                        break;
                    }
                }
            }
            else
            {
                ref float yRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(targetSpan));
                for (int i = 0; i < n; i++)
                {
                    int lbl = (int)Math.Round(Unsafe.Add(ref yRef, i));
                    if (distinctCount == 0)
                    {
                        c0 = lbl;
                        distinctCount = 1;
                        clsIdx[i] = 0;
                        n0++;
                    }
                    else if (lbl == c0)
                    {
                        clsIdx[i] = 0;
                        n0++;
                    }
                    else if (distinctCount == 1)
                    {
                        c1 = lbl;
                        distinctCount = 2;
                        clsIdx[i] = 1;
                        n1++;
                    }
                    else if (lbl == c1)
                    {
                        clsIdx[i] = 1;
                        n1++;
                    }
                    else
                    {
                        distinctCount = 3;
                        break;
                    }
                }
            }

            if (distinctCount != 2)
                throw new ArgumentException("Hotelling's T² requires exactly 2 classes.");

            int dfWithin = n - 2;
            if (dfWithin <= 0)
            {
                Array.Clear(scores, 0, p);
            }
            else
            {
                Array.Clear(sum0, 0, p);
                Array.Clear(sum1, 0, p);
                Array.Clear(ssw, 0, p);

                var dataSpan = data.AsSpan();
                if (typeof(T) == typeof(double))
                {
                    ref double xRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dataSpan));
                    for (int i = 0; i < n; i++)
                    {
                        int rowBase = i * p;
                        double[] dst = clsIdx[i] == 0 ? sum0 : sum1;
                        for (int j = 0; j < p; j++)
                            dst[j] += Unsafe.Add(ref xRef, rowBase + j);
                    }

                    double inv0 = 1.0 / n0;
                    double inv1 = 1.0 / n1;
                    for (int j = 0; j < p; j++)
                    {
                        sum0[j] *= inv0;
                        sum1[j] *= inv1;
                    }

                    for (int i = 0; i < n; i++)
                    {
                        int rowBase = i * p;
                        double[] mean = clsIdx[i] == 0 ? sum0 : sum1;
                        for (int j = 0; j < p; j++)
                        {
                            double d = Unsafe.Add(ref xRef, rowBase + j) - mean[j];
                            ssw[j] += d * d;
                        }
                    }
                }
                else
                {
                    ref float xRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dataSpan));
                    for (int i = 0; i < n; i++)
                    {
                        int rowBase = i * p;
                        double[] dst = clsIdx[i] == 0 ? sum0 : sum1;
                        for (int j = 0; j < p; j++)
                            dst[j] += Unsafe.Add(ref xRef, rowBase + j);
                    }

                    double inv0 = 1.0 / n0;
                    double inv1 = 1.0 / n1;
                    for (int j = 0; j < p; j++)
                    {
                        sum0[j] *= inv0;
                        sum1[j] *= inv1;
                    }

                    for (int i = 0; i < n; i++)
                    {
                        int rowBase = i * p;
                        double[] mean = clsIdx[i] == 0 ? sum0 : sum1;
                        for (int j = 0; j < p; j++)
                        {
                            double d = Unsafe.Add(ref xRef, rowBase + j) - mean[j];
                            ssw[j] += d * d;
                        }
                    }
                }

                double factorBetween = ((double)n0 * n1) / n;
                double invDfW = 1.0 / dfWithin;
                for (int j = 0; j < p; j++)
                {
                    double diff = sum0[j] - sum1[j];
                    double msb = factorBetween * diff * diff;
                    double msw = ssw[j] * invDfW;
                    if (msw > 1e-10)
                        scores[j] = msb / msw;
                    else if (msb > 1e-10)
                        scores[j] = double.PositiveInfinity;
                    else
                        scores[j] = 0.0;
                }
            }

            var scoreVec = new Vector<T>(p);
            var scoreSpan = scoreVec.AsWritableSpan();
            if (typeof(T) == typeof(double))
            {
                ref double outRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(scoreSpan));
                for (int j = 0; j < p; j++)
                    Unsafe.Add(ref outRef, j) = scores[j];
            }
            else
            {
                ref float outRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(scoreSpan));
                for (int j = 0; j < p; j++)
                {
                    float s = (float)scores[j];
                    scores[j] = s;
                    Unsafe.Add(ref outRef, j) = s;
                }
            }

            _t2Contributions = scoreVec;
            _selectedIndices = TopKIndicesSortedDirect(scores, p, Math.Min(_nFeaturesToSelect, p));
        }
        finally
        {
            ArrayPool<byte>.Shared.Return(clsIdx);
            ArrayPool<double>.Shared.Return(sum0);
            ArrayPool<double>.Shared.Return(sum1);
            ArrayPool<double>.Shared.Return(ssw);
            ArrayPool<double>.Shared.Return(scores);
        }
    }

    private static int[] TopKIndicesSortedDirect(double[] scores, int p, int k)
    {
        if (k <= 0 || p <= 0)
            return Array.Empty<int>();
        if (k >= p)
        {
            var all = new int[p];
            for (int i = 0; i < p; i++)
                all[i] = i;
            return all;
        }

        var heapVal = ArrayPool<double>.Shared.Rent(k);
        var heapIdx = ArrayPool<int>.Shared.Rent(k);
        try
        {
            for (int i = 0; i < k; i++)
            {
                double v = scores[i];
                int pos = i;
                while (pos > 0)
                {
                    int parent = (pos - 1) >> 1;
                    double pv = heapVal[parent];
                    int pi = heapIdx[parent];
                    if (pv < v || (pv == v && pi > i))
                        break;
                    heapVal[pos] = pv;
                    heapIdx[pos] = pi;
                    pos = parent;
                }
                heapVal[pos] = v;
                heapIdx[pos] = i;
            }

            for (int i = k; i < p; i++)
            {
                double v = scores[i];
                double rootV = heapVal[0];
                int rootI = heapIdx[0];
                if (v > rootV || (v == rootV && i < rootI))
                {
                    int pos = 0;
                    while (true)
                    {
                        int left = (pos << 1) + 1;
                        if (left >= k)
                            break;
                        int smallest = left;
                        int right = left + 1;
                        if (right < k && (heapVal[right] < heapVal[left] || (heapVal[right] == heapVal[left] && heapIdx[right] > heapIdx[left])))
                            smallest = right;
                        double sv = heapVal[smallest];
                        int si = heapIdx[smallest];
                        if (v < sv || (v == sv && i > si))
                            break;
                        heapVal[pos] = sv;
                        heapIdx[pos] = si;
                        pos = smallest;
                    }
                    heapVal[pos] = v;
                    heapIdx[pos] = i;
                }
            }

            var result = new int[k];
            Array.Copy(heapIdx, 0, result, 0, k);
            Array.Sort(result);
            return result;
        }
        finally
        {
            ArrayPool<double>.Shared.Return(heapVal);
            ArrayPool<int>.Shared.Return(heapIdx);
        }
    }

    private static Matrix<T> SelectColumnsDirect(Matrix<T> data, int[] columns)
    {
        int rows = data.Rows;
        int srcCols = data.Columns;
        int dstCols = columns.Length;
        var result = new Matrix<T>(rows, dstCols);
        if (rows == 0 || dstCols == 0)
            return result;

        for (int j = 0; j < dstCols; j++)
        {
            if ((uint)columns[j] >= (uint)srcCols)
                throw new ArgumentOutOfRangeException(nameof(columns), $"Column index {columns[j]} is out of range [0, {srcCols}).");
        }

        var srcSpan = data.AsSpan();
        var dstSpan = result.AsWritableSpan();
        for (int i = 0; i < rows; i++)
        {
            int srcRow = i * srcCols;
            int dstRow = i * dstCols;
            for (int j = 0; j < dstCols; j++)
                dstSpan[dstRow + j] = srcSpan[srcRow + columns[j]];
        }
        return result;
    }

    /// <inheritdoc />
    protected override Matrix<T> InverseTransformCore(Matrix<T> data)
    {
        throw new NotSupportedException("HotellingT2Selector does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("HotellingT2Selector has not been fitted.");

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
