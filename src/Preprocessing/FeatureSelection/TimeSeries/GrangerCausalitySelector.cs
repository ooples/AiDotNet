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

namespace AiDotNet.Preprocessing.FeatureSelection.TimeSeries;

/// <summary>
/// Granger Causality-based Feature Selection.
/// </summary>
/// <remarks>
/// <para>
/// Uses Granger causality tests to select features that help predict the target
/// beyond what the target's own history can predict.
/// </para>
/// <para><b>For Beginners:</b> Granger causality asks: does knowing a feature's
/// past values help predict the target better than just knowing the target's own
/// past? Features that "Granger-cause" the target have genuine predictive value
/// for forecasting.
/// </para>
/// </remarks>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class GrangerCausalitySelector<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, ISupervisedFeatureSelector<T>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;
    private readonly int _maxLag;

    private Vector<T>? _grangerFScores;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    /// <inheritdoc />
    public int NFeaturesToSelect => _nFeaturesToSelect;
    public int MaxLag => _maxLag;
    public Vector<T>? GrangerFScores => _grangerFScores;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public GrangerCausalitySelector(
        int nFeaturesToSelect = 10,
        int maxLag = 5,
        int[]? columnIndices = null)
        : base(columnIndices)
    {
        if (nFeaturesToSelect < 1)
            throw new ArgumentException("Number of features must be at least 1.", nameof(nFeaturesToSelect));
        if (maxLag < 1)
            throw new ArgumentException("Max lag must be at least 1.", nameof(maxLag));

        _nFeaturesToSelect = nFeaturesToSelect;
        _maxLag = maxLag;
    }

    /// <inheritdoc />
    protected override void FitCore(Matrix<T> data)
    {
        throw new InvalidOperationException(
            "GrangerCausalitySelector requires target values. Use Fit(Matrix<T> data, Vector<T> target) instead.");
    }

    /// <inheritdoc />
    public void Fit(Matrix<T> data, Vector<T> target)
    {
        if (data.Rows != target.Length)
            throw new ArgumentException("Target length must match rows in data.");

        _nInputFeatures = data.Columns;
        int n = data.Rows;
        int p = data.Columns;
        int effectiveN = n - _maxLag;

        if (effectiveN < 0)
            throw new ArgumentException("Data must have at least maxLag rows.", nameof(data));

        if (Engine.GetType() == typeof(CpuEngine) && !GraphMode.IsActive && GradientTape<T>.Current is null
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)) && effectiveN > 0 && p > 0)
        {
            FitCpuFast(data, target, n, p, effectiveN);
            return;
        }

        // Granger (1969) causality F-test as statsmodels grangercausalitytests ("ssr_ftest"): OLS with a constant of
        // y_t on its own lags (restricted) and on its own lags plus the feature's lags (unrestricted);
        // F = ((RSS_r - RSS_u) / lag) / (RSS_u / (nobs - 2 lag - 1)) with nobs = n - lag.
        var scores = PreprocessingTensorOps.Filled(new[] { p }, NumOps.Zero);
        int dfUnrestricted = effectiveN - 2 * _maxLag - 1;
        if (effectiveN > 0 && p > 0)
        {
            var x = Tensor<T>.FromMatrix(data);
            var y = Engine.Reshape(Tensor<T>.FromVector(target), new[] { n, 1 });
            var response = Engine.TensorSlice(y, new[] { _maxLag, 0 }, new[] { effectiveN, 1 });

            // Compute restricted model RSS (autoregressive model on Y only)
            var restrictedDesign = Engine.TensorConcatenate(new[]
            {
                PreprocessingTensorOps.Filled(new[] { effectiveN, 1 }, NumOps.One), LagColumns(y, effectiveN)
            }, 1);
            T rssRestricted = ComputeRSS(restrictedDesign, response).GetFlat(0);

            // For each feature, compute unrestricted model RSS (Y lags + X_j lags)
            var rssUnrestricted = new Tensor<T>[p];
            for (int j = 0; j < p; j++)
            {
                var featureLags = LagColumns(Engine.Reshape(Engine.TensorSliceAxis(x, 1, j), new[] { n, 1 }), effectiveN);
                rssUnrestricted[j] = ComputeRSS(Engine.TensorConcatenate(new[] { restrictedDesign, featureLags }, 1), response);
            }

            if (dfUnrestricted > 0)
            {
                var rss = Engine.TensorConcatenate(rssUnrestricted, 0);
                var usable = Engine.TensorGreaterThan(rss, PreprocessingTensorOps.Tolerance<T>(1e-10));
                var safeRss = Engine.TensorWhere(usable, rss, PreprocessingTensorOps.Filled(new[] { p }, NumOps.One));
                var numerator = Engine.TensorDivideScalar(
                    Engine.TensorAddScalar(Engine.TensorNegate(rss), rssRestricted), NumOps.FromDouble(_maxLag));
                var fStat = Engine.TensorDivide(numerator,
                    Engine.TensorDivideScalar(safeRss, NumOps.FromDouble(dfUnrestricted)));
                scores = SelectorTensorOps.ZeroUnless(usable, Engine.TensorMax(fStat, NumOps.Zero));
            }
        }

        _grangerFScores = scores.ToVector();
        _selectedIndices = PreprocessingTensorOps.TopKIndicesSorted(scores, Math.Min(_nFeaturesToSelect, p));

        IsFitted = true;
    }

    private void FitCpuFast(Matrix<T> data, Vector<T> target, int n, int p, int effectiveN)
    {
        int kRestricted = 1 + _maxLag;
        int kUnrestricted = 1 + 2 * _maxLag;
        int rRowsMax = Math.Min(effectiveN, kUnrestricted);

        var yFull = ArrayPool<double>.Shared.Rent(n);
        var response = ArrayPool<double>.Shared.Rent(effectiveN);
        var restrictedBase = ArrayPool<double>.Shared.Rent(effectiveN * kRestricted);
        var designWork = ArrayPool<double>.Shared.Rent(effectiveN * kUnrestricted);
        var qtyWork = ArrayPool<double>.Shared.Rent(effectiveN);
        var wWork = ArrayPool<double>.Shared.Rent(rRowsMax * kUnrestricted);
        var sWork = ArrayPool<double>.Shared.Rent(kUnrestricted);
        var scores = ArrayPool<double>.Shared.Rent(p);
        var idxBuf = ArrayPool<int>.Shared.Rent(p);
        try
        {
            bool isDouble = typeof(T) == typeof(double);
            double eps = NumOps.ToDouble(PreprocessingTensorOps.Tolerance<T>(1e-10));
            var targetSpan = target.AsSpan();
            if (isDouble)
            {
                ref double ySpan = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(targetSpan));
                for (int i = 0; i < n; i++)
                    yFull[i] = Unsafe.Add(ref ySpan, i);
            }
            else
            {
                ref float ySpan = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(targetSpan));
                for (int i = 0; i < n; i++)
                    yFull[i] = Unsafe.Add(ref ySpan, i);
            }

            double yTy = 0.0;
            for (int t = 0; t < effectiveN; t++)
            {
                double yt = yFull[_maxLag + t];
                response[t] = yt;
                yTy += yt * yt;
            }

            // Column-major restricted design: col 0 = 1s, col 1+l = y[_maxLag - l - 1 + t]
            for (int t = 0; t < effectiveN; t++)
                restrictedBase[t] = 1.0;
            for (int l = 0; l < _maxLag; l++)
            {
                int colOff = (1 + l) * effectiveN;
                int lagOff = _maxLag - l - 1;
                for (int t = 0; t < effectiveN; t++)
                    restrictedBase[colOff + t] = yFull[lagOff + t];
            }

            Array.Copy(restrictedBase, 0, designWork, 0, effectiveN * kRestricted);
            double rssRestricted = ComputeRssCpu(designWork, effectiveN, kRestricted, response, yTy, qtyWork, wWork, sWork, eps);

            Array.Clear(scores, 0, p);
            int dfUnrestricted = effectiveN - 2 * _maxLag - 1;
            if (dfUnrestricted > 0)
            {
                var dataSpan = data.AsSpan();
                double invMaxLag = 1.0 / _maxLag;
                double invDf = 1.0 / dfUnrestricted;

                for (int j = 0; j < p; j++)
                {
                    Array.Copy(restrictedBase, 0, designWork, 0, effectiveN * kRestricted);
                    if (isDouble)
                    {
                        ref double dSpan = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dataSpan));
                        for (int l = 0; l < _maxLag; l++)
                        {
                            int colOff = (kRestricted + l) * effectiveN;
                            int lagOff = _maxLag - l - 1;
                            for (int t = 0; t < effectiveN; t++)
                                designWork[colOff + t] = Unsafe.Add(ref dSpan, (lagOff + t) * p + j);
                        }
                    }
                    else
                    {
                        ref float dSpan = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dataSpan));
                        for (int l = 0; l < _maxLag; l++)
                        {
                            int colOff = (kRestricted + l) * effectiveN;
                            int lagOff = _maxLag - l - 1;
                            for (int t = 0; t < effectiveN; t++)
                                designWork[colOff + t] = Unsafe.Add(ref dSpan, (lagOff + t) * p + j);
                        }
                    }

                    double rssUnrestricted = ComputeRssCpu(designWork, effectiveN, kUnrestricted, response, yTy, qtyWork, wWork, sWork, eps);
                    if (rssUnrestricted > eps)
                    {
                        double fStat = ((rssRestricted - rssUnrestricted) * invMaxLag) / (rssUnrestricted * invDf);
                        scores[j] = fStat > 0.0 ? fStat : 0.0;
                    }
                }
            }

            var scoreVec = new Vector<T>(p);
            var svSpan = scoreVec.AsWritableSpan();
            if (isDouble)
            {
                ref double svD = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(svSpan));
                for (int j = 0; j < p; j++)
                    Unsafe.Add(ref svD, j) = scores[j];
            }
            else
            {
                ref float svF = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(svSpan));
                for (int j = 0; j < p; j++)
                    Unsafe.Add(ref svF, j) = (float)scores[j];
            }
            _grangerFScores = scoreVec;

            int k = Math.Min(_nFeaturesToSelect, p);
            for (int j = 0; j < p; j++)
                idxBuf[j] = j;
            Array.Sort(idxBuf, 0, p, Comparer<int>.Create((a, b) =>
            {
                int cmp = scores[b].CompareTo(scores[a]);
                return cmp != 0 ? cmp : a.CompareTo(b);
            }));

            var selected = new int[k];
            Array.Copy(idxBuf, 0, selected, 0, k);
            Array.Sort(selected);
            _selectedIndices = selected;
            IsFitted = true;
        }
        finally
        {
            ArrayPool<double>.Shared.Return(yFull);
            ArrayPool<double>.Shared.Return(response);
            ArrayPool<double>.Shared.Return(restrictedBase);
            ArrayPool<double>.Shared.Return(designWork);
            ArrayPool<double>.Shared.Return(qtyWork);
            ArrayPool<double>.Shared.Return(wWork);
            ArrayPool<double>.Shared.Return(sWork);
            ArrayPool<double>.Shared.Return(scores);
            ArrayPool<int>.Shared.Return(idxBuf);
        }
    }

    private static double ComputeRssCpu(
        double[] a,
        int m,
        int k,
        double[] response,
        double yTy,
        double[] qty,
        double[] w,
        double[] s,
        double eps)
    {
        Array.Copy(response, 0, qty, 0, m);
        int rRows = Math.Min(m, k);

        // Householder QR of column-major A [m, k], applying reflectors to qty
        for (int c = 0; c < rRows; c++)
        {
            int colOff = c * m;
            double normSq = 0.0;
            for (int r = c; r < m; r++)
            {
                double v = a[colOff + r];
                normSq += v * v;
            }
            if (normSq <= 1e-30)
                continue;

            double norm = Math.Sqrt(normSq);
            double acc = a[colOff + c];
            double alpha = acc >= 0.0 ? -norm : norm;
            double v0 = acc - alpha;
            double vNormSq = v0 * v0 + (normSq - acc * acc);
            if (vNormSq <= 1e-30)
                continue;

            double beta = 2.0 / vNormSq;
            a[colOff + c] = alpha;

            for (int j = c + 1; j < k; j++)
            {
                int jOff = j * m;
                double dot = v0 * a[jOff + c];
                for (int r = c + 1; r < m; r++)
                    dot += a[colOff + r] * a[jOff + r];
                double scale = beta * dot;
                a[jOff + c] -= scale * v0;
                for (int r = c + 1; r < m; r++)
                    a[jOff + r] -= scale * a[colOff + r];
            }

            double yDot = v0 * qty[c];
            for (int r = c + 1; r < m; r++)
                yDot += a[colOff + r] * qty[r];
            double yScale = beta * yDot;
            qty[c] -= yScale * v0;
            for (int r = c + 1; r < m; r++)
                qty[r] -= yScale * a[colOff + r];
        }

        // Copy upper triangular R [rRows, k] into column-major W [rRows, k]
        for (int c = 0; c < k; c++)
        {
            int aOff = c * m;
            int wOff = c * rRows;
            int lim = c < rRows ? c + 1 : rRows;
            for (int r = 0; r < lim; r++)
                w[wOff + r] = a[aOff + r];
            for (int r = lim; r < rRows; r++)
                w[wOff + r] = 0.0;
        }

        // One-sided Jacobi SVD on columns of W [rRows, k]
        for (int sweep = 0; sweep < 30; sweep++)
        {
            bool rotated = false;
            for (int pIdx = 0; pIdx < k - 1; pIdx++)
            {
                int pOff = pIdx * rRows;
                for (int qIdx = pIdx + 1; qIdx < k; qIdx++)
                {
                    int qOff = qIdx * rRows;
                    double gpp = 0.0, gqq = 0.0, gpq = 0.0;
                    for (int r = 0; r < rRows; r++)
                    {
                        double wp = w[pOff + r];
                        double wq = w[qOff + r];
                        gpp += wp * wp;
                        gqq += wq * wq;
                        gpq += wp * wq;
                    }
                    double thresh = 1e-14 * Math.Sqrt(gpp * gqq);
                    if (Math.Abs(gpq) <= thresh)
                        continue;

                    double tau = (gqq - gpp) / (2.0 * gpq);
                    double t = tau >= 0.0
                        ? 1.0 / (tau + Math.Sqrt(1.0 + tau * tau))
                        : -1.0 / (-tau + Math.Sqrt(1.0 + tau * tau));
                    double cos = 1.0 / Math.Sqrt(1.0 + t * t);
                    double sin = t * cos;

                    for (int r = 0; r < rRows; r++)
                    {
                        double wp = w[pOff + r];
                        double wq = w[qOff + r];
                        w[pOff + r] = cos * wp - sin * wq;
                        w[qOff + r] = sin * wp + cos * wq;
                    }
                    rotated = true;
                }
            }
            if (!rotated)
                break;
        }

        double sMax = 0.0;
        for (int c = 0; c < k; c++)
        {
            int wOff = c * rRows;
            double normSq = 0.0;
            for (int r = 0; r < rRows; r++)
            {
                double v = w[wOff + r];
                normSq += v * v;
            }
            double sc = Math.Sqrt(normSq);
            s[c] = sc;
            if (sc > sMax) sMax = sc;
        }

        double sCut = sMax * eps;
        double explained = 0.0;
        for (int c = 0; c < k; c++)
        {
            double sc = s[c];
            if (sc > sCut)
            {
                int wOff = c * rRows;
                double dot = 0.0;
                for (int r = 0; r < rRows; r++)
                    dot += w[wOff + r] * qty[r];
                double proj = dot / sc;
                explained += proj * proj;
            }
        }

        double rss = yTy - explained;
        return rss > 0.0 ? rss : 0.0;
    }

    /// <summary>
    /// The lags 1 .. maxLag of an [n, 1] series aligned with the targets <c>t = maxLag .. n - 1</c>:
    /// column l holds rows <c>maxLag - l - 1 .. maxLag - l - 2 + effectiveN</c>, as [effectiveN, maxLag].
    /// </summary>
    private Tensor<T> LagColumns(Tensor<T> series, int effectiveN)
    {
        var columns = new Tensor<T>[_maxLag];
        for (int l = 0; l < _maxLag; l++)
            columns[l] = Engine.TensorSlice(series, new[] { _maxLag - l - 1, 0 }, new[] { effectiveN, 1 });
        return Engine.TensorConcatenate(columns, 1);
    }

    /// <summary>
    /// Residual sum of squares of the least-squares fit of <paramref name="y"/> ([m, 1]) on
    /// <paramref name="design"/> ([m, k]) as a [1] tensor: <c>y'y - sum_i (u_i' y)^2</c> over the left singular
    /// vectors whose singular value is above 1e-10 times the largest (a pseudo-inverse fit, so collinear columns
    /// such as a constant feature are handled like numpy.linalg.lstsq).
    /// </summary>
    private Tensor<T> ComputeRSS(Tensor<T> design, Tensor<T> y)
    {
        var (u, s, _) = PreprocessingTensorOps.Svd(design, false);
        var kept = Engine.TensorGreaterThan(s,
            NumOps.Multiply(Engine.TensorMaxValue(s), PreprocessingTensorOps.Tolerance<T>(1e-10)));
        var projections = Engine.Reshape(Engine.TensorMatMul(Engine.TensorTranspose(u), y), new[] { s.Length });
        T explained = Engine.TensorSum(Engine.TensorMultiply(kept, Engine.TensorMultiply(projections, projections)));
        T rss = NumOps.Subtract(PreprocessingTensorOps.SumOfSquares(y), explained);
        return PreprocessingTensorOps.Filled(new[] { 1 }, NumOps.GreaterThan(rss, NumOps.Zero) ? rss : NumOps.Zero);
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
            throw new InvalidOperationException("GrangerCausalitySelector has not been fitted.");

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
        throw new NotSupportedException("GrangerCausalitySelector does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("GrangerCausalitySelector has not been fitted.");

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
