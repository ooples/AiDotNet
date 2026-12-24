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

namespace AiDotNet.Preprocessing.FeatureSelection.Temporal;

/// <summary>
/// Seasonality based Feature Selection.
/// </summary>
/// <remarks>
/// <para>
/// Selects features based on the presence of seasonal (periodic) patterns,
/// identifying features with repeating cycles.
/// </para>
/// <para><b>For Beginners:</b> Seasonal features show repeating patterns (like
/// higher sales every December). This selector finds features with strong
/// periodic behavior using spectral analysis.
/// </para>
/// </remarks>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class SeasonalitySelector<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;
    private readonly int _minPeriod;
    private readonly int _maxPeriod;

    private Vector<T>? _seasonalityStrengths;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    /// <inheritdoc />
    public int NFeaturesToSelect => _nFeaturesToSelect;
    public int MinPeriod => _minPeriod;
    public int MaxPeriod => _maxPeriod;
    public Vector<T>? SeasonalityStrengths => _seasonalityStrengths;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public SeasonalitySelector(
        int nFeaturesToSelect = 10,
        int minPeriod = 2,
        int maxPeriod = 12,
        int[]? columnIndices = null)
        : base(columnIndices)
    {
        if (nFeaturesToSelect < 1)
            throw new ArgumentException("Number of features must be at least 1.", nameof(nFeaturesToSelect));

        _nFeaturesToSelect = nFeaturesToSelect;
        _minPeriod = minPeriod;
        _maxPeriod = maxPeriod;
    }

    /// <inheritdoc />
    protected override void FitCore(Matrix<T> data)
    {
        _nInputFeatures = data.Columns;
        int n = data.Rows;
        int p = data.Columns;

        var engine = Engine;
        int effectiveMaxPeriod = Math.Min(_maxPeriod, n / 2);

        if ((typeof(T) == typeof(double) || typeof(T) == typeof(float)) &&
            engine.GetType() == typeof(CpuEngine) &&
            !GraphMode.IsActive &&
            GradientTape<T>.Current is null &&
            n > 0 &&
            p > 0)
        {
            FitCpuDirect(data, n, p, effectiveMaxPeriod);
            IsFitted = true;
            return;
        }

        var centered = FilterStatisticTensorOps.CenterColumns(Tensor<T>.FromMatrix(data));
        var totalVariance = SelectorTensorOps.ColumnSumOfSquares(centered);

        // Largest DFT power (|X(1/period)|^2 / n) over the candidate periods
        var maxPower = PreprocessingTensorOps.Filled(new[] { p }, NumOps.Zero);
        if (effectiveMaxPeriod >= _minPeriod)
        {
            var periods = engine.TensorArange<T>(_minPeriod, effectiveMaxPeriod + 1, 1);
            var frequencies = engine.TensorDivide(
                PreprocessingTensorOps.Filled(periods.Shape.ToArray(), NumOps.One), periods);
            var power = engine.TensorDivideScalar(
                SelectorTensorOps.FrequencyPower(centered, frequencies), NumOps.FromDouble(n));
            maxPower = engine.TensorMax(maxPower, engine.ReduceMax(power, new[] { 0 }, false));
        }

        // Seasonality strength as ratio of max periodic power to total variance (near-constant columns score 0)
        var strengths = SelectorTensorOps.ZeroUnless(
            PreprocessingTensorOps.AtLeast(totalVariance, NumOps.FromDouble(1e-10)),
            engine.TensorDivide(maxPower, totalVariance));
        _seasonalityStrengths = strengths.ToVector();
        _selectedIndices = PreprocessingTensorOps.TopKIndicesSorted(strengths, Math.Min(_nFeaturesToSelect, p));

        IsFitted = true;
    }

    public new Matrix<T> FitTransform(Matrix<T> data)
    {
        Fit(data);
        return Transform(data);
    }

    /// <inheritdoc />
    protected override Matrix<T> TransformCore(Matrix<T> data)
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("SeasonalitySelector has not been fitted.");

        if (Engine.GetType() == typeof(CpuEngine) && !GraphMode.IsActive && GradientTape<T>.Current is null)
            return SelectColumnsDirect(data, _selectedIndices);

        return PreprocessingTensorOps.SelectColumns(data, _selectedIndices);
    }

    private void FitCpuDirect(Matrix<T> data, int n, int p, int effectiveMaxPeriod)
    {
        var centered = ArrayPool<double>.Shared.Rent(n * p);
        var means = ArrayPool<double>.Shared.Rent(p);
        var totalVar = ArrayPool<double>.Shared.Rent(p);
        var maxPower = ArrayPool<double>.Shared.Rent(p);
        var re = ArrayPool<double>.Shared.Rent(p);
        var im = ArrayPool<double>.Shared.Rent(p);
        var scores = ArrayPool<double>.Shared.Rent(p);

        try
        {
            Array.Clear(means, 0, p);
            Array.Clear(totalVar, 0, p);
            Array.Clear(maxPower, 0, p);

            var dataSpan = data.AsSpan();
            if (typeof(T) == typeof(double))
            {
                ref double xRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dataSpan));
                for (int i = 0; i < n; i++)
                {
                    int rowBase = i * p;
                    for (int j = 0; j < p; j++)
                        means[j] += Unsafe.Add(ref xRef, rowBase + j);
                }

                double invN = 1.0 / n;
                for (int j = 0; j < p; j++)
                    means[j] *= invN;

                for (int i = 0; i < n; i++)
                {
                    int rowBase = i * p;
                    for (int j = 0; j < p; j++)
                    {
                        double c = Unsafe.Add(ref xRef, rowBase + j) - means[j];
                        centered[rowBase + j] = c;
                        totalVar[j] += c * c;
                    }
                }
            }
            else
            {
                ref float xRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dataSpan));
                for (int i = 0; i < n; i++)
                {
                    int rowBase = i * p;
                    for (int j = 0; j < p; j++)
                        means[j] += Unsafe.Add(ref xRef, rowBase + j);
                }

                double invN = 1.0 / n;
                for (int j = 0; j < p; j++)
                    means[j] *= invN;

                for (int i = 0; i < n; i++)
                {
                    int rowBase = i * p;
                    for (int j = 0; j < p; j++)
                    {
                        double c = Unsafe.Add(ref xRef, rowBase + j) - means[j];
                        centered[rowBase + j] = c;
                        totalVar[j] += c * c;
                    }
                }
            }

            if (effectiveMaxPeriod >= _minPeriod)
            {
                double invN = 1.0 / n;
                double twoPi = 2.0 * Math.PI;
                for (int period = _minPeriod; period <= effectiveMaxPeriod; period++)
                {
                    Array.Clear(re, 0, p);
                    Array.Clear(im, 0, p);
                    double omega = twoPi / period;

                    for (int t = 0; t < n; t++)
                    {
                        double angle = omega * t;
                        double cosA = Math.Cos(angle);
                        double sinA = Math.Sin(angle);
                        int rowBase = t * p;
                        for (int j = 0; j < p; j++)
                        {
                            double v = centered[rowBase + j];
                            re[j] += cosA * v;
                            im[j] += sinA * v;
                        }
                    }

                    for (int j = 0; j < p; j++)
                    {
                        double pwr = (re[j] * re[j] + im[j] * im[j]) * invN;
                        if (pwr > maxPower[j])
                            maxPower[j] = pwr;
                    }
                }
            }

            var scoreVec = new Vector<T>(p);
            var scoreSpan = scoreVec.AsWritableSpan();
            if (typeof(T) == typeof(double))
            {
                ref double outRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(scoreSpan));
                for (int j = 0; j < p; j++)
                {
                    double s = totalVar[j] >= 1e-10 ? maxPower[j] / totalVar[j] : 0.0;
                    scores[j] = s;
                    Unsafe.Add(ref outRef, j) = s;
                }
            }
            else
            {
                ref float outRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(scoreSpan));
                for (int j = 0; j < p; j++)
                {
                    float s = totalVar[j] >= 1e-10 ? (float)(maxPower[j] / totalVar[j]) : 0f;
                    scores[j] = s;
                    Unsafe.Add(ref outRef, j) = s;
                }
            }

            _seasonalityStrengths = scoreVec;
            _selectedIndices = TopKIndicesSortedDirect(scores, p, Math.Min(_nFeaturesToSelect, p));
        }
        finally
        {
            ArrayPool<double>.Shared.Return(centered);
            ArrayPool<double>.Shared.Return(means);
            ArrayPool<double>.Shared.Return(totalVar);
            ArrayPool<double>.Shared.Return(maxPower);
            ArrayPool<double>.Shared.Return(re);
            ArrayPool<double>.Shared.Return(im);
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
        throw new NotSupportedException("SeasonalitySelector does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("SeasonalitySelector has not been fitted.");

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
