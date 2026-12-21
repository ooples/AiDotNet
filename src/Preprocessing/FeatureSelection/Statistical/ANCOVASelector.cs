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
/// ANCOVA (Analysis of Covariance) based Feature Selection.
/// </summary>
/// <remarks>
/// <para>
/// Selects features based on ANCOVA, which combines ANOVA with regression
/// to control for confounding continuous covariates.
/// </para>
/// <para><b>For Beginners:</b> ANCOVA tests group differences while accounting
/// for the effect of one or more continuous covariates. This helps isolate the
/// true effect of categorical grouping by removing the influence of confounding
/// variables. Features with significant adjusted F-statistics are selected.
/// </para>
/// </remarks>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class ANCOVASelector<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, ISupervisedFeatureSelector<T>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;
    private readonly int _covariateIndex;

    private Vector<T>? _adjustedFStatistics;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    /// <inheritdoc />
    public int NFeaturesToSelect => _nFeaturesToSelect;
    public int CovariateIndex => _covariateIndex;
    public Vector<T>? AdjustedFStatistics => _adjustedFStatistics;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public ANCOVASelector(
        int nFeaturesToSelect = 10,
        int covariateIndex = 0,
        int[]? columnIndices = null)
        : base(columnIndices)
    {
        if (nFeaturesToSelect < 1)
            throw new ArgumentException("Number of features must be at least 1.", nameof(nFeaturesToSelect));

        _nFeaturesToSelect = nFeaturesToSelect;
        _covariateIndex = covariateIndex;
    }

    /// <inheritdoc />
    protected override void FitCore(Matrix<T> data)
    {
        throw new InvalidOperationException(
            "ANCOVASelector requires target values. Use Fit(Matrix<T> data, Vector<T> target) instead.");
    }

    /// <inheritdoc />
    public void Fit(Matrix<T> data, Vector<T> target)
    {
        if (data.Rows != target.Length)
            throw new ArgumentException("Target length must match rows in data.");

        _nInputFeatures = data.Columns;
        int n = data.Rows;
        int p = data.Columns;

        if (_covariateIndex < 0 || _covariateIndex >= p)
            throw new ArgumentException("Covariate index is out of range.");

        if (Engine.GetType() == typeof(CpuEngine) && !GraphMode.IsActive && GradientTape<T>.Current is null
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)) && n > 0 && p > 0)
        {
            FitCpuFast(data, target, n, p);
            return;
        }

        // One-way ANCOVA of each feature on the classes with the covariate (common within-class slope):
        // F = ((RSS_cov - RSS_full) / (k - 1)) / (RSS_full / (n - k - 1)), where RSS_full = Wyy - Wxy^2 / Wxx
        // uses the within-class sums of squares and RSS_cov = Tyy - Txy^2 / Txx the total ones.
        PreprocessingTensorOps.ClassLabels(target, out var classes, out var classIndex);
        int k = classes.Length;
        int dfBetween = k - 1;
        int dfWithin = n - k - 1; // -1 for covariate

        var scores = PreprocessingTensorOps.Filled(new[] { p }, NumOps.Zero);
        if (dfWithin > 0 && dfBetween > 0)
        {
            var x = Tensor<T>.FromMatrix(data);
            var membership = PreprocessingTensorOps.ClassOneHot<T>(classIndex, k);
            var classMeans = SelectorTensorOps.GroupMeans(membership, x, out _);
            var within = Engine.TensorSubtract(x, Engine.TensorIndexSelect(classMeans, new Tensor<int>(classIndex, new[] { n }), 0));
            var total = FilterStatisticTensorOps.CenterColumns(x);

            var rssFull = ResidualAfterCovariate(within);
            var rssCovariate = ResidualAfterCovariate(total);
            var msBetween = Engine.TensorDivideScalar(
                Engine.TensorMax(Engine.TensorSubtract(rssCovariate, rssFull), NumOps.Zero), NumOps.FromDouble(dfBetween));
            var msWithin = Engine.TensorDivideScalar(rssFull, NumOps.FromDouble(dfWithin));
            scores = SelectorTensorOps.SeparationRatio(msBetween, msWithin, 1e-10);
        }

        // The covariate itself scores 0 and is never selected
        // (a one-hot position mask: compared as T, the column indices past 2048 are not exact in Half and
        // would match the covariate index too)
        var notCovariate = PreprocessingTensorOps.Not(Engine.Reshape(Engine.TensorOneHot<T>(
            new Tensor<int>(new[] { _covariateIndex }, new[] { 1 }), p), new[] { p }));
        scores = SelectorTensorOps.ZeroUnless(notCovariate, scores);
        _adjustedFStatistics = scores.ToVector();

        int numToSelect = Math.Min(_nFeaturesToSelect, p - 1); // Exclude covariate
        _selectedIndices = PreprocessingTensorOps.StableOrder(scores, descending: true)
            .Where(j => j != _covariateIndex)
            .Take(numToSelect)
            .OrderBy(j => j)
            .ToArray();

        IsFitted = true;
    }

    private void FitCpuFast(Matrix<T> data, Vector<T> target, int n, int p)
    {
        bool isDouble = typeof(T) == typeof(double);
        double eps = NumOps.ToDouble(PreprocessingTensorOps.Tolerance<T>(1e-10));
        var targetSpan = target.AsSpan();
        var dataSpan = data.AsSpan();

        var classIndex = ArrayPool<int>.Shared.Rent(n);
        var scores = ArrayPool<double>.Shared.Rent(p);
        var idxBuf = ArrayPool<int>.Shared.Rent(p);
        try
        {
            Array.Clear(scores, 0, p);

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
            int dfBetween = k - 1;
            int dfWithin = n - k - 1;

            if (dfWithin > 0 && dfBetween > 0)
            {
                uniqueList.Sort();
                classMap.Clear();
                for (int c = 0; c < k; c++)
                    classMap[uniqueList[c]] = c;

                var classCounts = ArrayPool<int>.Shared.Rent(k);
                var classMeans = ArrayPool<double>.Shared.Rent(k * p);
                var totalMeans = ArrayPool<double>.Shared.Rent(p);
                var wSyy = ArrayPool<double>.Shared.Rent(p);
                var wSxy = ArrayPool<double>.Shared.Rent(p);
                var tSyy = ArrayPool<double>.Shared.Rent(p);
                var tSxy = ArrayPool<double>.Shared.Rent(p);
                try
                {
                    Array.Clear(classCounts, 0, k);
                    Array.Clear(classMeans, 0, k * p);
                    Array.Clear(totalMeans, 0, p);
                    Array.Clear(wSyy, 0, p);
                    Array.Clear(wSxy, 0, p);
                    Array.Clear(tSyy, 0, p);
                    Array.Clear(tSxy, 0, p);

                    if (isDouble)
                    {
                        ref double ySpan = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(targetSpan));
                        for (int i = 0; i < n; i++)
                        {
                            int c = classMap[(int)Math.Round(Unsafe.Add(ref ySpan, i))];
                            classIndex[i] = c;
                            classCounts[c]++;
                        }
                        ref double dSpan = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dataSpan));
                        for (int i = 0; i < n; i++)
                        {
                            int cOff = classIndex[i] * p;
                            int dOff = i * p;
                            for (int j = 0; j < p; j++)
                            {
                                double v = Unsafe.Add(ref dSpan, dOff + j);
                                classMeans[cOff + j] += v;
                                totalMeans[j] += v;
                            }
                        }
                    }
                    else
                    {
                        ref float ySpan = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(targetSpan));
                        for (int i = 0; i < n; i++)
                        {
                            int c = classMap[(int)Math.Round((double)Unsafe.Add(ref ySpan, i))];
                            classIndex[i] = c;
                            classCounts[c]++;
                        }
                        ref float dSpan = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dataSpan));
                        for (int i = 0; i < n; i++)
                        {
                            int cOff = classIndex[i] * p;
                            int dOff = i * p;
                            for (int j = 0; j < p; j++)
                            {
                                double v = Unsafe.Add(ref dSpan, dOff + j);
                                classMeans[cOff + j] += v;
                                totalMeans[j] += v;
                            }
                        }
                    }

                    double invN = 1.0 / n;
                    for (int j = 0; j < p; j++)
                        totalMeans[j] *= invN;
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

                    int covIdx = _covariateIndex;
                    double covTotalMean = totalMeans[covIdx];
                    double wSxx = 0.0;
                    double tSxx = 0.0;

                    if (isDouble)
                    {
                        ref double dSpan = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dataSpan));
                        for (int i = 0; i < n; i++)
                        {
                            int cOff = classIndex[i] * p;
                            int dOff = i * p;
                            double covVal = Unsafe.Add(ref dSpan, dOff + covIdx);
                            double wCov = covVal - classMeans[cOff + covIdx];
                            double tCov = covVal - covTotalMean;
                            wSxx += wCov * wCov;
                            tSxx += tCov * tCov;
                            for (int j = 0; j < p; j++)
                            {
                                double v = Unsafe.Add(ref dSpan, dOff + j);
                                double wv = v - classMeans[cOff + j];
                                double tv = v - totalMeans[j];
                                wSyy[j] += wv * wv;
                                wSxy[j] += wv * wCov;
                                tSyy[j] += tv * tv;
                                tSxy[j] += tv * tCov;
                            }
                        }
                    }
                    else
                    {
                        ref float dSpan = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dataSpan));
                        for (int i = 0; i < n; i++)
                        {
                            int cOff = classIndex[i] * p;
                            int dOff = i * p;
                            double covVal = Unsafe.Add(ref dSpan, dOff + covIdx);
                            double wCov = covVal - classMeans[cOff + covIdx];
                            double tCov = covVal - covTotalMean;
                            wSxx += wCov * wCov;
                            tSxx += tCov * tCov;
                            for (int j = 0; j < p; j++)
                            {
                                double v = Unsafe.Add(ref dSpan, dOff + j);
                                double wv = v - classMeans[cOff + j];
                                double tv = v - totalMeans[j];
                                wSyy[j] += wv * wv;
                                wSxy[j] += wv * wCov;
                                tSyy[j] += tv * tv;
                                tSxy[j] += tv * tCov;
                            }
                        }
                    }

                    bool wCovOk = wSxx > eps;
                    bool tCovOk = tSxx > eps;
                    double invWSxx = wCovOk ? 1.0 / wSxx : 0.0;
                    double invTSxx = tCovOk ? 1.0 / tSxx : 0.0;
                    double invDfBetween = 1.0 / dfBetween;
                    double invDfWithin = 1.0 / dfWithin;

                    for (int j = 0; j < p; j++)
                    {
                        if (j == covIdx)
                        {
                            scores[j] = 0.0;
                            continue;
                        }
                        double rssFull = wCovOk ? wSyy[j] - (wSxy[j] * wSxy[j]) * invWSxx : wSyy[j];
                        if (rssFull < 0.0) rssFull = 0.0;
                        double rssCov = tCovOk ? tSyy[j] - (tSxy[j] * tSxy[j]) * invTSxx : tSyy[j];
                        if (rssCov < 0.0) rssCov = 0.0;

                        double diff = rssCov - rssFull;
                        double msBetween = (diff > 0.0 ? diff : 0.0) * invDfBetween;
                        double msWithin = rssFull * invDfWithin;
                        if (msWithin > eps)
                            scores[j] = msBetween / msWithin;
                        else if (msBetween > eps)
                            scores[j] = double.PositiveInfinity;
                        else
                            scores[j] = 0.0;
                    }
                }
                finally
                {
                    ArrayPool<int>.Shared.Return(classCounts);
                    ArrayPool<double>.Shared.Return(classMeans);
                    ArrayPool<double>.Shared.Return(totalMeans);
                    ArrayPool<double>.Shared.Return(wSyy);
                    ArrayPool<double>.Shared.Return(wSxy);
                    ArrayPool<double>.Shared.Return(tSyy);
                    ArrayPool<double>.Shared.Return(tSxy);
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
            _adjustedFStatistics = scoreVec;

            int nonCovCount = 0;
            for (int j = 0; j < p; j++)
            {
                if (j != _covariateIndex)
                    idxBuf[nonCovCount++] = j;
            }
            Array.Sort(idxBuf, 0, nonCovCount, Comparer<int>.Create((a, b) =>
            {
                int cmp = scores[b].CompareTo(scores[a]);
                return cmp != 0 ? cmp : a.CompareTo(b);
            }));
            int numToSelect = Math.Min(_nFeaturesToSelect, nonCovCount);
            var selected = new int[numToSelect];
            Array.Copy(idxBuf, 0, selected, 0, numToSelect);
            Array.Sort(selected);
            _selectedIndices = selected;
            IsFitted = true;
        }
        finally
        {
            ArrayPool<int>.Shared.Return(classIndex);
            ArrayPool<double>.Shared.Return(scores);
            ArrayPool<int>.Shared.Return(idxBuf);
        }
    }

    /// <summary>
    /// Residual sum of squares of every column of a centred [n, p] tensor after a no-intercept regression on its
    /// covariate column: <c>Syy - Sxy^2 / Sxx</c>, or <c>Syy</c> when <c>Sxx</c> is not above 1e-10.
    /// </summary>
    private Tensor<T> ResidualAfterCovariate(Tensor<T> centered)
    {
        int n = centered.Shape[0];
        int p = centered.Shape[1];
        var covariate = Engine.TensorSliceAxis(centered, 1, _covariateIndex);
        var syy = SelectorTensorOps.ColumnSumOfSquares(centered);
        T sxx = PreprocessingTensorOps.SumOfSquares(covariate);
        if (!NumOps.GreaterThan(sxx, PreprocessingTensorOps.Tolerance<T>(1e-10)))
            return syy;

        var sxy = Engine.Reshape(Engine.TensorMatMul(Engine.TensorTranspose(centered),
            Engine.Reshape(covariate, new[] { n, 1 })), new[] { p });
        return Engine.TensorMax(Engine.TensorSubtract(syy,
            Engine.TensorDivideScalar(Engine.TensorMultiply(sxy, sxy), sxx)), NumOps.Zero);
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
            throw new InvalidOperationException("ANCOVASelector has not been fitted.");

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
        throw new NotSupportedException("ANCOVASelector does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("ANCOVASelector has not been fitted.");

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
