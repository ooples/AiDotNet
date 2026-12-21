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
/// Trend-based feature selection for time series data.
/// </summary>
/// <remarks>
/// <para>
/// Trend-based feature selection identifies features that exhibit significant
/// temporal trends (upward or downward movement over time). Features with strong
/// trends may be useful for long-term forecasting or detecting changes.
/// </para>
/// <para><b>For Beginners:</b> This method looks for features that are consistently
/// going up or down over time, like a stock price in a bull market. Features without
/// clear direction (just random fluctuation) score low. It's useful when you care
/// about the overall trajectory, not just short-term patterns.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type for calculations.</typeparam>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class TrendFS<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;
    private readonly bool _absoluteTrend;

    private Vector<T>? _trendScores;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    /// <inheritdoc />
    public int NFeaturesToSelect => _nFeaturesToSelect;
    public bool AbsoluteTrend => _absoluteTrend;
    public Vector<T>? TrendScores => _trendScores;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public TrendFS(
        int nFeaturesToSelect = 10,
        bool absoluteTrend = true,
        int[]? columnIndices = null)
        : base(columnIndices)
    {
        if (nFeaturesToSelect < 1)
            throw new ArgumentException("Number of features must be at least 1.", nameof(nFeaturesToSelect));

        _nFeaturesToSelect = nFeaturesToSelect;
        _absoluteTrend = absoluteTrend;
    }

    /// <inheritdoc />
    protected override void FitCore(Matrix<T> data)
    {
        _nInputFeatures = data.Columns;
        int n = data.Rows;
        int p = data.Columns;

        if (n < 2)
        {
            _trendScores = new Vector<T>(p);
            _selectedIndices = Enumerable.Range(0, Math.Min(_nFeaturesToSelect, p)).ToArray();
            IsFitted = true;
            return;
        }

        if (Engine.GetType() == typeof(CpuEngine) && !GraphMode.IsActive && GradientTape<T>.Current is null
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)) && p > 0)
        {
            FitCpuFast(data, n, p);
            return;
        }

        // Time variable (0, 1, 2, ..., n-1), centred and divided by its norm sqrt(sum (t - mean)^2) =
        // sqrt(n (n^2 - 1) / 12), known in closed form: that sum of squares passes Half's 65504 from n = 59
        double tMean = (n - 1) / 2.0;
        double tNorm = Math.Sqrt(n * ((double)n * n - 1) / 12.0);
        var unitTime = Engine.Reshape(Engine.TensorDivideScalar(Engine.TensorSubtractScalar(
            Engine.TensorArange<T>(0, n, 1), NumOps.FromDouble(tMean)), NumOps.FromDouble(tNorm)), new[] { n, 1 });
        var unitTimeWide = Engine.TensorBroadcastTo(unitTime, new[] { n, p });

        // Linear regression slope (trend) of every feature on time: sum(x_c t_c) / sum(t_c^2) = projection / tNorm
        var centered = FilterStatisticTensorOps.CenterColumns(Tensor<T>.FromMatrix(data));
        var projection = Engine.ReduceSum(Engine.TensorMultiply(centered, unitTimeWide), new[] { 0 }, false);
        var slope = Engine.TensorDivideScalar(projection, NumOps.FromDouble(tNorm));

        // Compute R-squared to measure trend strength (the fit slope t_c = projection unitTime)
        var residual = Engine.TensorSubtract(centered, Engine.TensorMultiply(
            unitTimeWide, Engine.TensorBroadcastTo(Engine.Reshape(projection, new[] { 1, p }), new[] { n, p })));
        // (as means, which leave R^2 = 1 - ssResidual / ssTotal unchanged: the sums overflow Half while the means fit)
        var ssTotal = SelectorTensorOps.ColumnMeanOfSquares(centered, n);
        var ssResidual = SelectorTensorOps.ColumnMeanOfSquares(residual, n);
        var fitted = Engine.TensorGreaterThan(ssTotal, PreprocessingTensorOps.Tolerance<T>(1e-10));
        var safeTotal = Engine.TensorWhere(fitted, ssTotal, PreprocessingTensorOps.Filled(new[] { p }, NumOps.One));
        var rSquared = SelectorTensorOps.ZeroUnless(fitted, PreprocessingTensorOps.OneMinus(Engine.TensorDivide(ssResidual, safeTotal)));

        // Score combines trend magnitude and fit quality
        var trendMagnitude = _absoluteTrend ? Engine.TensorAbs(slope) : slope;
        var scores = Engine.TensorMultiply(trendMagnitude, Engine.TensorSqrt(rSquared));
        _trendScores = scores.ToVector();

        // Select top features by trend score (by magnitude)
        _selectedIndices = PreprocessingTensorOps.TopKIndicesSorted(
            _absoluteTrend ? scores : Engine.TensorAbs(scores), Math.Min(_nFeaturesToSelect, p));
        IsFitted = true;
    }

    private void FitCpuFast(Matrix<T> data, int n, int p)
    {
        bool isDouble = typeof(T) == typeof(double);
        double eps = NumOps.ToDouble(PreprocessingTensorOps.Tolerance<T>(1e-10));
        double tMean = (n - 1) * 0.5;
        double tNorm = Math.Sqrt(n * ((double)n * n - 1.0) / 12.0);
        double invTNorm = 1.0 / tNorm;
        double invN = 1.0 / n;

        var means = ArrayPool<double>.Shared.Rent(p);
        var proj = ArrayPool<double>.Shared.Rent(p);
        var ssTot = ArrayPool<double>.Shared.Rent(p);
        var scores = ArrayPool<double>.Shared.Rent(p);
        var idxBuf = ArrayPool<int>.Shared.Rent(p);
        try
        {
            Array.Clear(means, 0, p);
            Array.Clear(proj, 0, p);
            Array.Clear(ssTot, 0, p);

            var dataSpan = data.AsSpan();
            if (isDouble)
            {
                ref double dSpan = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dataSpan));
                for (int i = 0; i < n; i++)
                {
                    int rowOff = i * p;
                    for (int j = 0; j < p; j++)
                        means[j] += Unsafe.Add(ref dSpan, rowOff + j);
                }
                for (int j = 0; j < p; j++) means[j] *= invN;
                for (int i = 0; i < n; i++)
                {
                    double ut = (i - tMean) * invTNorm;
                    int rowOff = i * p;
                    for (int j = 0; j < p; j++)
                    {
                        double c = Unsafe.Add(ref dSpan, rowOff + j) - means[j];
                        proj[j] += c * ut;
                        ssTot[j] += c * c;
                    }
                }
            }
            else
            {
                ref float dSpan = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dataSpan));
                for (int i = 0; i < n; i++)
                {
                    int rowOff = i * p;
                    for (int j = 0; j < p; j++)
                        means[j] += Unsafe.Add(ref dSpan, rowOff + j);
                }
                for (int j = 0; j < p; j++) means[j] *= invN;
                for (int i = 0; i < n; i++)
                {
                    double ut = (i - tMean) * invTNorm;
                    int rowOff = i * p;
                    for (int j = 0; j < p; j++)
                    {
                        double c = Unsafe.Add(ref dSpan, rowOff + j) - means[j];
                        proj[j] += c * ut;
                        ssTot[j] += c * c;
                    }
                }
            }

            // Note: ||x_c - proj * u||^2 = ||x_c||^2 - proj^2 since ||u|| = 1, so R^2 = proj^2 / ssTot
            for (int j = 0; j < p; j++)
            {
                double meanSqTot = ssTot[j] * invN;
                if (meanSqTot > eps)
                {
                    double slope = proj[j] * invTNorm;
                    double rSq = (proj[j] * proj[j]) / ssTot[j];
                    if (rSq < 0.0) rSq = 0.0;
                    else if (rSq > 1.0) rSq = 1.0;
                    double mag = _absoluteTrend ? Math.Abs(slope) : slope;
                    scores[j] = mag * Math.Sqrt(rSq);
                }
                else
                {
                    scores[j] = 0.0;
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
            _trendScores = scoreVec;

            int k = Math.Min(_nFeaturesToSelect, p);
            for (int j = 0; j < p; j++) idxBuf[j] = j;
            Array.Sort(idxBuf, 0, p, Comparer<int>.Create((a, b) =>
            {
                double va = _absoluteTrend ? scores[a] : Math.Abs(scores[a]);
                double vb = _absoluteTrend ? scores[b] : Math.Abs(scores[b]);
                int cmp = vb.CompareTo(va);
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
            ArrayPool<double>.Shared.Return(means);
            ArrayPool<double>.Shared.Return(proj);
            ArrayPool<double>.Shared.Return(ssTot);
            ArrayPool<double>.Shared.Return(scores);
            ArrayPool<int>.Shared.Return(idxBuf);
        }
    }

    /// <inheritdoc />
    protected override Matrix<T> TransformCore(Matrix<T> data)
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("TrendFS has not been fitted.");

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
        throw new NotSupportedException("TrendFS does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("TrendFS has not been fitted.");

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
