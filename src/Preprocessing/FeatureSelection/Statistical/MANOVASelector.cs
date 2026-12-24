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
/// MANOVA (Multivariate ANOVA) based Feature Selection.
/// </summary>
/// <remarks>
/// <para>
/// Selects features based on multivariate analysis of variance, which considers
/// multiple dependent variables simultaneously when testing group differences.
/// </para>
/// <para><b>For Beginners:</b> MANOVA extends ANOVA to multiple response variables.
/// Instead of testing each feature independently, it considers correlations between
/// features when assessing group differences. This can detect patterns that
/// univariate tests miss.
/// </para>
/// </remarks>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class MANOVASelector<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, ISupervisedFeatureSelector<T>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;

    private Vector<T>? _wilksLambda;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    /// <inheritdoc />
    public int NFeaturesToSelect => _nFeaturesToSelect;
    public Vector<T>? WilksLambda => _wilksLambda;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public MANOVASelector(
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
            "MANOVASelector requires target values. Use Fit(Matrix<T> data, Vector<T> target) instead.");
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

        PreprocessingTensorOps.ClassLabels(target, out var classes, out var classIndex);
        int k = classes.Length;

        // Univariate Wilks' Lambda = SS_within / SS_total per feature (1 for a constant feature)
        var between = SelectorTensorOps.ClassScatter(
            Tensor<T>.FromMatrix(data), new Tensor<int>(classIndex, new[] { n }), k, out var within);
        var total = Engine.TensorAdd(between, within);
        var usable = Engine.TensorGreaterThan(total, PreprocessingTensorOps.Tolerance<T>(1e-10));
        var scores = Engine.TensorWhere(usable,
            Engine.TensorDivide(within, Engine.TensorWhere(usable, total, PreprocessingTensorOps.Filled(new[] { p }, NumOps.One))),
            PreprocessingTensorOps.Filled(new[] { p }, NumOps.One));
        _wilksLambda = scores.ToVector();

        // Lower Wilks' Lambda = better discrimination
        _selectedIndices = PreprocessingTensorOps.BottomKIndicesSorted(scores, Math.Min(_nFeaturesToSelect, p));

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
            throw new InvalidOperationException("MANOVASelector has not been fitted.");

        if (Engine.GetType() == typeof(CpuEngine) && !GraphMode.IsActive && GradientTape<T>.Current is null)
            return SelectColumnsDirect(data, _selectedIndices);

        return PreprocessingTensorOps.SelectColumns(data, _selectedIndices);
    }

    private void FitCpuDirect(Matrix<T> data, Vector<T> target, int n, int p)
    {
        var classIndex = ArrayPool<int>.Shared.Rent(n);
        var grandMeans = ArrayPool<double>.Shared.Rent(p);
        var ssw = ArrayPool<double>.Shared.Rent(p);
        var scores = ArrayPool<double>.Shared.Rent(p);

        try
        {
            var targetSpan = target.AsSpan();
            int k = 0;
            var labelMap = new Dictionary<int, int>();

            if (typeof(T) == typeof(double))
            {
                ref double yRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(targetSpan));
                for (int i = 0; i < n; i++)
                {
                    int lbl = (int)Math.Round(Unsafe.Add(ref yRef, i));
                    if (!labelMap.TryGetValue(lbl, out int cid))
                    {
                        cid = k++;
                        labelMap[lbl] = cid;
                    }
                    classIndex[i] = cid;
                }
            }
            else
            {
                ref float yRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(targetSpan));
                for (int i = 0; i < n; i++)
                {
                    int lbl = (int)Math.Round(Unsafe.Add(ref yRef, i));
                    if (!labelMap.TryGetValue(lbl, out int cid))
                    {
                        cid = k++;
                        labelMap[lbl] = cid;
                    }
                    classIndex[i] = cid;
                }
            }

            var classCounts = ArrayPool<int>.Shared.Rent(k);
            var classMeans = ArrayPool<double>.Shared.Rent(k * p);
            try
            {
                Array.Clear(classCounts, 0, k);
                Array.Clear(classMeans, 0, k * p);
                Array.Clear(grandMeans, 0, p);
                Array.Clear(ssw, 0, p);

                var dataSpan = data.AsSpan();
                if (typeof(T) == typeof(double))
                {
                    ref double xRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dataSpan));
                    for (int i = 0; i < n; i++)
                    {
                        int cid = classIndex[i];
                        classCounts[cid]++;
                        int rowBase = i * p;
                        int clsBase = cid * p;
                        for (int j = 0; j < p; j++)
                        {
                            double v = Unsafe.Add(ref xRef, rowBase + j);
                            classMeans[clsBase + j] += v;
                            grandMeans[j] += v;
                        }
                    }

                    double invN = 1.0 / n;
                    for (int j = 0; j < p; j++)
                        grandMeans[j] *= invN;
                    for (int c = 0; c < k; c++)
                    {
                        double invC = 1.0 / classCounts[c];
                        int clsBase = c * p;
                        for (int j = 0; j < p; j++)
                            classMeans[clsBase + j] *= invC;
                    }

                    for (int i = 0; i < n; i++)
                    {
                        int rowBase = i * p;
                        int clsBase = classIndex[i] * p;
                        for (int j = 0; j < p; j++)
                        {
                            double d = Unsafe.Add(ref xRef, rowBase + j) - classMeans[clsBase + j];
                            ssw[j] += d * d;
                        }
                    }
                }
                else
                {
                    ref float xRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dataSpan));
                    for (int i = 0; i < n; i++)
                    {
                        int cid = classIndex[i];
                        classCounts[cid]++;
                        int rowBase = i * p;
                        int clsBase = cid * p;
                        for (int j = 0; j < p; j++)
                        {
                            double v = Unsafe.Add(ref xRef, rowBase + j);
                            classMeans[clsBase + j] += v;
                            grandMeans[j] += v;
                        }
                    }

                    double invN = 1.0 / n;
                    for (int j = 0; j < p; j++)
                        grandMeans[j] *= invN;
                    for (int c = 0; c < k; c++)
                    {
                        double invC = 1.0 / classCounts[c];
                        int clsBase = c * p;
                        for (int j = 0; j < p; j++)
                            classMeans[clsBase + j] *= invC;
                    }

                    for (int i = 0; i < n; i++)
                    {
                        int rowBase = i * p;
                        int clsBase = classIndex[i] * p;
                        for (int j = 0; j < p; j++)
                        {
                            double d = Unsafe.Add(ref xRef, rowBase + j) - classMeans[clsBase + j];
                            ssw[j] += d * d;
                        }
                    }
                }

                for (int j = 0; j < p; j++)
                {
                    double gm = grandMeans[j];
                    double ssb = 0.0;
                    for (int c = 0; c < k; c++)
                    {
                        double d = classMeans[c * p + j] - gm;
                        ssb += classCounts[c] * d * d;
                    }
                    double tot = ssb + ssw[j];
                    scores[j] = tot > 1e-10 ? ssw[j] / tot : 1.0;
                }
            }
            finally
            {
                ArrayPool<int>.Shared.Return(classCounts);
                ArrayPool<double>.Shared.Return(classMeans);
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

            _wilksLambda = scoreVec;
            _selectedIndices = BottomKIndicesSortedDirect(scores, p, Math.Min(_nFeaturesToSelect, p));
        }
        finally
        {
            ArrayPool<int>.Shared.Return(classIndex);
            ArrayPool<double>.Shared.Return(grandMeans);
            ArrayPool<double>.Shared.Return(ssw);
            ArrayPool<double>.Shared.Return(scores);
        }
    }

    private static int[] BottomKIndicesSortedDirect(double[] scores, int p, int k)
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
                    if (pv > v || (pv == v && pi > i))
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
                if (v < rootV || (v == rootV && i < rootI))
                {
                    int pos = 0;
                    while (true)
                    {
                        int left = (pos << 1) + 1;
                        if (left >= k)
                            break;
                        int worst = left;
                        int right = left + 1;
                        if (right < k && (heapVal[right] > heapVal[left] || (heapVal[right] == heapVal[left] && heapIdx[right] > heapIdx[left])))
                            worst = right;
                        double wv = heapVal[worst];
                        int wi = heapIdx[worst];
                        if (v > wv || (v == wv && i > wi))
                            break;
                        heapVal[pos] = wv;
                        heapIdx[pos] = wi;
                        pos = worst;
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
        throw new NotSupportedException("MANOVASelector does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("MANOVASelector has not been fitted.");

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
