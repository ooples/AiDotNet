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
/// Two-Sample T-Test based Feature Selection.
/// </summary>
/// <remarks>
/// <para>
/// Selects features based on their t-statistic from two-sample t-tests between
/// classes, identifying features with significantly different means.
/// </para>
/// <para><b>For Beginners:</b> The t-test checks if two groups have different
/// average values. This selector finds features where classes have significantly
/// different means, which helps in classification tasks.
/// </para>
/// </remarks>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class TTestSelector<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, ISupervisedFeatureSelector<T>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;

    private Vector<T>? _tStatistics;
    private Vector<T>? _pValues;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    /// <inheritdoc />
    public int NFeaturesToSelect => _nFeaturesToSelect;
    public Vector<T>? TStatistics => _tStatistics;
    public Vector<T>? PValues => _pValues;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public TTestSelector(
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
            "TTestSelector requires target values. Use Fit(Matrix<T> data, Vector<T> target) instead.");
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

        PreprocessingTensorOps.ClassLabels(target, out var classes, out var classIndex);
        var zeros = PreprocessingTensorOps.Filled(new[] { p }, NumOps.Zero);
        var ones = PreprocessingTensorOps.Filled(new[] { p }, NumOps.One);
        if (classes.Length < 2)
        {
            // Can't do t-test with less than 2 classes
            _tStatistics = zeros.ToVector();
            _pValues = ones.ToVector();
            _selectedIndices = Enumerable.Range(0, Math.Min(_nFeaturesToSelect, p)).ToArray();
            IsFitted = true;
            return;
        }

        int k = classes.Length;
        var sizes = new int[k];
        foreach (int c in classIndex)
            sizes[c]++;

        // Class means and within-class sums of squares, [k, p]
        var x = Tensor<T>.FromMatrix(data);
        var index = new Tensor<int>(classIndex, new[] { n });
        var membership = Engine.TensorOneHot<T>(index, k);
        var means = SelectorTensorOps.GroupMeans(membership, x, out _);
        var squares = Engine.TensorMatMul(Engine.TensorTranspose(membership),
            Engine.TensorSquare(Engine.TensorSubtract(x, Engine.TensorIndexSelect(means, index, 0))));

        T eps = PreprocessingTensorOps.Tolerance<T>(1e-10);
        var best = zeros;
        var bestP = ones;

        // For each feature, Welch's t-test between every pair of classes; keep the largest |t| (first pair on ties)
        for (int c1 = 0; c1 < k; c1++)
        {
            for (int c2 = c1 + 1; c2 < k; c2++)
            {
                int n1 = sizes[c1];
                int n2 = sizes[c2];
                if (n1 < 2 || n2 < 2)
                    continue;

                // var_c / n_c with the sample variance var_c = SS_c / (n_c - 1)
                // (divided by n_c - 1 and then by n_c: the product (n_c - 1) n_c overflows int past 46341
                // samples and Half past 256)
                var a = Engine.TensorDivideScalar(Engine.TensorDivideScalar(PreprocessingTensorOps.RowVector(squares, c1),
                    PreprocessingTensorOps.CountAsScalar<T>(n1 - 1)), PreprocessingTensorOps.CountAsScalar<T>(n1));
                var b = Engine.TensorDivideScalar(Engine.TensorDivideScalar(PreprocessingTensorOps.RowVector(squares, c2),
                    PreprocessingTensorOps.CountAsScalar<T>(n2 - 1)), PreprocessingTensorOps.CountAsScalar<T>(n2));
                var seSquared = Engine.TensorAdd(a, b);
                var usable = PreprocessingTensorOps.AtLeast(Engine.TensorSqrt(seSquared), eps);
                var safeSeSquared = Engine.TensorWhere(usable, seSquared, ones);
                var t = SelectorTensorOps.ZeroUnless(usable, Engine.TensorDivide(Engine.TensorSubtract(
                    PreprocessingTensorOps.RowVector(means, c1), PreprocessingTensorOps.RowVector(means, c2)),
                    Engine.TensorSqrt(safeSeSquared)));

                // Two-sided p-value from Student's t with the Welch-Satterthwaite degrees of freedom
                // (scipy.stats.ttest_ind(equal_var=False)): p = I_{df / (df + t^2)}(df / 2, 1 / 2)
                var df = Engine.TensorDivide(Engine.TensorMultiply(safeSeSquared, safeSeSquared), Engine.TensorAdd(
                    Engine.TensorDivideScalar(Engine.TensorMultiply(a, a), PreprocessingTensorOps.CountAsScalar<T>(n1 - 1)),
                    Engine.TensorDivideScalar(Engine.TensorMultiply(b, b), PreprocessingTensorOps.CountAsScalar<T>(n2 - 1))));
                df = Engine.TensorWhere(usable, df, ones);
                var pValue = Engine.TensorWhere(usable, FilterStatisticTensorOps.StudentTTwoSided(t, df), ones);

                var better = Engine.TensorGreaterThan(Engine.TensorAbs(t), Engine.TensorAbs(best));
                best = Engine.TensorWhere(better, t, best);
                bestP = Engine.TensorWhere(better, pValue, bestP);
            }
        }

        var scores = Engine.TensorAbs(best);
        _tStatistics = scores.ToVector();
        _pValues = bestP.ToVector();
        _selectedIndices = PreprocessingTensorOps.TopKIndicesSorted(scores, Math.Min(_nFeaturesToSelect, p));

        IsFitted = true;
    }

    private void FitCpuFast(Matrix<T> data, Vector<T> target, int n, int p)
    {
        bool isDouble = typeof(T) == typeof(double);
        double eps = NumOps.ToDouble(PreprocessingTensorOps.Tolerance<T>(1e-10));
        var targetSpan = target.AsSpan();
        var classIndex = ArrayPool<int>.Shared.Rent(n);
        try
        {
            var uniqueList = new List<int>();
            var classMap = new Dictionary<int, int>();
            if (isDouble)
            {
                ref double ySpan = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(targetSpan));
                for (int i = 0; i < n; i++)
                {
                    int v = (int)Math.Round(Unsafe.Add(ref ySpan, i));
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
                    int v = (int)Math.Round((double)Unsafe.Add(ref ySpan, i));
                    if (!classMap.ContainsKey(v))
                    {
                        classMap[v] = uniqueList.Count;
                        uniqueList.Add(v);
                    }
                }
            }

            int k = uniqueList.Count;
            if (k < 2)
            {
                var zVec = new Vector<T>(p);
                var oVec = new Vector<T>(p);
                var ovSpan = oVec.AsWritableSpan();
                if (isDouble)
                {
                    ref double oRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(ovSpan));
                    for (int j = 0; j < p; j++) Unsafe.Add(ref oRef, j) = 1.0;
                }
                else
                {
                    ref float oRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(ovSpan));
                    for (int j = 0; j < p; j++) Unsafe.Add(ref oRef, j) = 1.0f;
                }
                _tStatistics = zVec;
                _pValues = oVec;
                int sel = Math.Min(_nFeaturesToSelect, p);
                var indices = new int[sel];
                for (int j = 0; j < sel; j++) indices[j] = j;
                _selectedIndices = indices;
                IsFitted = true;
                return;
            }

            // Sort classes ascending so pair order matches PreprocessingTensorOps.ClassLabels
            uniqueList.Sort();
            classMap.Clear();
            for (int c = 0; c < k; c++)
                classMap[uniqueList[c]] = c;

            var sizes = ArrayPool<int>.Shared.Rent(k);
            var means = ArrayPool<double>.Shared.Rent(k * p);
            var squares = ArrayPool<double>.Shared.Rent(k * p);
            var bestT = ArrayPool<double>.Shared.Rent(p);
            var bestAbsT = ArrayPool<double>.Shared.Rent(p);
            var bestDf = ArrayPool<double>.Shared.Rent(p);
            var hasBest = ArrayPool<bool>.Shared.Rent(p);
            var idxBuf = ArrayPool<int>.Shared.Rent(p);
            try
            {
                Array.Clear(sizes, 0, k);
                Array.Clear(means, 0, k * p);
                Array.Clear(squares, 0, k * p);
                Array.Clear(bestT, 0, p);
                Array.Clear(bestAbsT, 0, p);
                Array.Clear(hasBest, 0, p);
                for (int j = 0; j < p; j++) bestDf[j] = 1.0;

                if (isDouble)
                {
                    ref double ySpan = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(targetSpan));
                    for (int i = 0; i < n; i++)
                    {
                        int c = classMap[(int)Math.Round(Unsafe.Add(ref ySpan, i))];
                        classIndex[i] = c;
                        sizes[c]++;
                    }
                }
                else
                {
                    ref float ySpan = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(targetSpan));
                    for (int i = 0; i < n; i++)
                    {
                        int c = classMap[(int)Math.Round((double)Unsafe.Add(ref ySpan, i))];
                        classIndex[i] = c;
                        sizes[c]++;
                    }
                }

                var dataSpan = data.AsSpan();
                if (isDouble)
                {
                    ref double dSpan = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dataSpan));
                    for (int i = 0; i < n; i++)
                    {
                        int mRow = classIndex[i] * p;
                        int dRow = i * p;
                        for (int j = 0; j < p; j++)
                            means[mRow + j] += Unsafe.Add(ref dSpan, dRow + j);
                    }
                    for (int c = 0; c < k; c++)
                    {
                        if (sizes[c] > 0)
                        {
                            double inv = 1.0 / sizes[c];
                            int mRow = c * p;
                            for (int j = 0; j < p; j++)
                                means[mRow + j] *= inv;
                        }
                    }
                    for (int i = 0; i < n; i++)
                    {
                        int cRow = classIndex[i] * p;
                        int dRow = i * p;
                        for (int j = 0; j < p; j++)
                        {
                            double diff = Unsafe.Add(ref dSpan, dRow + j) - means[cRow + j];
                            squares[cRow + j] += diff * diff;
                        }
                    }
                }
                else
                {
                    ref float dSpan = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dataSpan));
                    for (int i = 0; i < n; i++)
                    {
                        int mRow = classIndex[i] * p;
                        int dRow = i * p;
                        for (int j = 0; j < p; j++)
                            means[mRow + j] += Unsafe.Add(ref dSpan, dRow + j);
                    }
                    for (int c = 0; c < k; c++)
                    {
                        if (sizes[c] > 0)
                        {
                            double inv = 1.0 / sizes[c];
                            int mRow = c * p;
                            for (int j = 0; j < p; j++)
                                means[mRow + j] *= inv;
                        }
                    }
                    for (int i = 0; i < n; i++)
                    {
                        int cRow = classIndex[i] * p;
                        int dRow = i * p;
                        for (int j = 0; j < p; j++)
                        {
                            double diff = Unsafe.Add(ref dSpan, dRow + j) - means[cRow + j];
                            squares[cRow + j] += diff * diff;
                        }
                    }
                }

                for (int c1 = 0; c1 < k; c1++)
                {
                    int n1 = sizes[c1];
                    if (n1 < 2) continue;
                    int r1 = c1 * p;
                    double invN1m1 = 1.0 / (n1 - 1);
                    double invN1 = 1.0 / n1;
                    for (int c2 = c1 + 1; c2 < k; c2++)
                    {
                        int n2 = sizes[c2];
                        if (n2 < 2) continue;
                        int r2 = c2 * p;
                        double invN2m1 = 1.0 / (n2 - 1);
                        double invN2 = 1.0 / n2;

                        for (int j = 0; j < p; j++)
                        {
                            double a = squares[r1 + j] * invN1m1 * invN1;
                            double b = squares[r2 + j] * invN2m1 * invN2;
                            double seSq = a + b;
                            double se = Math.Sqrt(seSq);
                            if (se >= eps)
                            {
                                double t = (means[r1 + j] - means[r2 + j]) / se;
                                double absT = Math.Abs(t);
                                if (absT > bestAbsT[j])
                                {
                                    bestAbsT[j] = absT;
                                    bestT[j] = t;
                                    bestDf[j] = (seSq * seSq) / (a * a * invN1m1 + b * b * invN2m1);
                                    hasBest[j] = true;
                                }
                            }
                        }
                    }
                }

                // Compute two-sided Student-t p-values once for the winning (bestT, bestDf) per feature
                var tTensor = new Tensor<T>(new[] { p });
                var dfTensor = new Tensor<T>(new[] { p });
                var tSpan = tTensor.Data.Span;
                var dfSpan = dfTensor.Data.Span;
                if (isDouble)
                {
                    ref double tRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(tSpan));
                    ref double dfRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dfSpan));
                    for (int j = 0; j < p; j++)
                    {
                        Unsafe.Add(ref tRef, j) = bestT[j];
                        Unsafe.Add(ref dfRef, j) = bestDf[j];
                    }
                }
                else
                {
                    ref float tRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(tSpan));
                    ref float dfRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dfSpan));
                    for (int j = 0; j < p; j++)
                    {
                        Unsafe.Add(ref tRef, j) = (float)bestT[j];
                        Unsafe.Add(ref dfRef, j) = (float)bestDf[j];
                    }
                }

                var pValTensor = FilterStatisticTensorOps.StudentTTwoSided(tTensor, dfTensor);
                var pvSrc = pValTensor.Data.Span;

                var tVec = new Vector<T>(p);
                var pVec = new Vector<T>(p);
                var tvSpan = tVec.AsWritableSpan();
                var pvSpan = pVec.AsWritableSpan();
                if (isDouble)
                {
                    ref double tvRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(tvSpan));
                    ref double pvDst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(pvSpan));
                    ref double pvIn = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(pvSrc));
                    for (int j = 0; j < p; j++)
                    {
                        Unsafe.Add(ref tvRef, j) = bestAbsT[j];
                        Unsafe.Add(ref pvDst, j) = hasBest[j] ? Unsafe.Add(ref pvIn, j) : 1.0;
                    }
                }
                else
                {
                    ref float tvRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(tvSpan));
                    ref float pvDst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(pvSpan));
                    ref float pvIn = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(pvSrc));
                    for (int j = 0; j < p; j++)
                    {
                        Unsafe.Add(ref tvRef, j) = (float)bestAbsT[j];
                        Unsafe.Add(ref pvDst, j) = hasBest[j] ? Unsafe.Add(ref pvIn, j) : 1.0f;
                    }
                }

                _tStatistics = tVec;
                _pValues = pVec;

                int selCount = Math.Min(_nFeaturesToSelect, p);
                for (int j = 0; j < p; j++) idxBuf[j] = j;
                Array.Sort(idxBuf, 0, p, Comparer<int>.Create((a, b) =>
                {
                    int cmp = bestAbsT[b].CompareTo(bestAbsT[a]);
                    return cmp != 0 ? cmp : a.CompareTo(b);
                }));
                var selected = new int[selCount];
                Array.Copy(idxBuf, 0, selected, 0, selCount);
                Array.Sort(selected);
                _selectedIndices = selected;
                IsFitted = true;
            }
            finally
            {
                ArrayPool<int>.Shared.Return(sizes);
                ArrayPool<double>.Shared.Return(means);
                ArrayPool<double>.Shared.Return(squares);
                ArrayPool<double>.Shared.Return(bestT);
                ArrayPool<double>.Shared.Return(bestAbsT);
                ArrayPool<double>.Shared.Return(bestDf);
                ArrayPool<bool>.Shared.Return(hasBest);
                ArrayPool<int>.Shared.Return(idxBuf);
            }
        }
        finally
        {
            ArrayPool<int>.Shared.Return(classIndex);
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
            throw new InvalidOperationException("TTestSelector has not been fitted.");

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
        throw new NotSupportedException("TTestSelector does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("TTestSelector has not been fitted.");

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
