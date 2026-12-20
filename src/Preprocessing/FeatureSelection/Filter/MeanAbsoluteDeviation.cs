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

namespace AiDotNet.Preprocessing.FeatureSelection.Filter;

/// <summary>
/// Mean Absolute Deviation (MAD) for robust unsupervised feature selection.
/// </summary>
/// <remarks>
/// <para>
/// Mean Absolute Deviation measures dispersion as the average distance from the mean.
/// Unlike variance/standard deviation, MAD is more robust to outliers because it
/// doesn't square the deviations.
/// </para>
/// <para><b>For Beginners:</b> MAD tells you on average how far each value is from
/// the mean. Features with low MAD are nearly constant and probably not useful.
/// Unlike standard deviation, MAD isn't overly influenced by extreme outliers,
/// making it a safer choice for messy data.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type for calculations.</typeparam>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class MeanAbsoluteDeviation<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;
    private readonly double _minMAD;
    private readonly bool _useMedian;

    private Vector<T>? _madValues;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    /// <inheritdoc />
    public int NFeaturesToSelect => _nFeaturesToSelect;
    public Vector<T>? MADValues => _madValues;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public MeanAbsoluteDeviation(
        int nFeaturesToSelect = 10,
        double minMAD = 0.0,
        bool useMedian = false,
        int[]? columnIndices = null)
        : base(columnIndices)
    {
        if (nFeaturesToSelect < 1)
            throw new ArgumentException("Number of features must be at least 1.", nameof(nFeaturesToSelect));

        _nFeaturesToSelect = nFeaturesToSelect;
        _minMAD = minMAD;
        _useMedian = useMedian;
    }

    /// <inheritdoc />
    protected override void FitCore(Matrix<T> data)
    {
        _nInputFeatures = data.Columns;
        int n = data.Rows;

        if (Engine.GetType() == typeof(CpuEngine)
            && !GraphMode.IsActive
            && GradientTape<T>.Current is null
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            FitCpuFast(data, n, data.Columns);
            return;
        }

        var engine = Engine;
        var x = FilterStatisticTensorOps.AsTensor(data);

        // Centre of every feature: the median (more robust; the mean of the two middle values for even n)
        // or the mean
        var center = _useMedian
            ? FilterStatisticTensorOps.ColumnQuantile(x, 0.5)
            : FilterStatisticTensorOps.ColumnMeans(x);

        // Mean absolute deviation from the centre
        var mad = engine.ReduceMean(
            engine.TensorAbs(engine.TensorSubtract(x, FilterStatisticTensorOps.RowBroadcast(center, n))), new[] { 0 }, false);
        _madValues = mad.ToVector();

        // Select features above threshold or top by MAD
        _selectedIndices = FilterStatisticTensorOps.CandidatesOrTopK(mad, NumOps.FromDouble(_minMAD), _nFeaturesToSelect);

        IsFitted = true;
    }

    /// <inheritdoc />
    protected override Matrix<T> TransformCore(Matrix<T> data)
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("MeanAbsoluteDeviation has not been fitted.");

        if (Engine.GetType() == typeof(CpuEngine)
            && !GraphMode.IsActive
            && GradientTape<T>.Current is null
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            return SelectColumnsCpuFast(data, _selectedIndices);
        }

        return FilterStatisticTensorOps.SelectColumns(data, _selectedIndices);
    }

    private void FitCpuFast(Matrix<T> data, int n, int p)
    {
        if (n == 0 || p == 0)
        {
            _madValues = new Vector<T>(p);
            int numSel = Math.Min(_nFeaturesToSelect, p);
            var sel = new int[numSel];
            for (int k = 0; k < numSel; k++) sel[k] = k;
            _selectedIndices = sel;
            IsFitted = true;
            return;
        }

        bool isDouble = typeof(T) == typeof(double);
        double[] colBuf = ArrayPool<double>.Shared.Rent(n);
        double[] scores = ArrayPool<double>.Shared.Rent(p);
        int[] order = ArrayPool<int>.Shared.Rent(p);
        try
        {
            ReadOnlySpan<double> xSpanD = isDouble ? Unsafe.As<Matrix<double>>(data).AsSpan() : default;
            ReadOnlySpan<float> xSpanF = !isDouble ? Unsafe.As<Matrix<float>>(data).AsSpan() : default;
            ref double xRefD = ref (isDouble ? ref MemoryMarshal.GetReference(xSpanD) : ref Unsafe.NullRef<double>());
            ref float xRefF = ref (!isDouble ? ref MemoryMarshal.GetReference(xSpanF) : ref Unsafe.NullRef<float>());

            double invN = 1.0 / n;
            double medPos = 0.5 * (n - 1);
            int medLo = (int)Math.Floor(medPos);
            int medHi = medLo + 1 < n ? medLo + 1 : n - 1;
            double medFrac = medPos - medLo;

            for (int j = 0; j < p; j++)
            {
                double center;
                if (_useMedian)
                {
                    for (int i = 0; i < n; i++)
                    {
                        colBuf[i] = isDouble
                            ? Unsafe.Add(ref xRefD, i * p + j)
                            : Unsafe.Add(ref xRefF, i * p + j);
                    }
                    Array.Sort(colBuf, 0, n);
                    center = colBuf[medLo] + medFrac * (colBuf[medHi] - colBuf[medLo]);

                    double absSum = 0.0;
                    for (int i = 0; i < n; i++)
                        absSum += Math.Abs(colBuf[i] - center);
                    scores[j] = absSum * invN;
                }
                else
                {
                    double sum = 0.0;
                    for (int i = 0; i < n; i++)
                    {
                        double v = isDouble
                            ? Unsafe.Add(ref xRefD, i * p + j)
                            : Unsafe.Add(ref xRefF, i * p + j);
                        colBuf[i] = v;
                        sum += v;
                    }
                    center = sum * invN;

                    double absSum = 0.0;
                    for (int i = 0; i < n; i++)
                        absSum += Math.Abs(colBuf[i] - center);
                    scores[j] = absSum * invN;
                }
            }

            var madVec = new Vector<T>(p);
            if (isDouble)
            {
                Span<double> dst = Unsafe.As<Vector<double>>(madVec).AsWritableSpan();
                for (int j = 0; j < p; j++) dst[j] = scores[j];
            }
            else
            {
                Span<float> dst = Unsafe.As<Vector<float>>(madVec).AsWritableSpan();
                for (int j = 0; j < p; j++) dst[j] = (float)scores[j];
            }

            int limit = Math.Min(_nFeaturesToSelect, p);
            int candCount = 0;
            for (int j = 0; j < p; j++)
            {
                if (scores[j] >= _minMAD)
                    order[candCount++] = j;
            }

            int[] selected;
            if (candCount >= limit)
            {
                Array.Sort(order, 0, candCount, Comparer<int>.Create((i1, i2) =>
                {
                    int cmp = scores[i2].CompareTo(scores[i1]);
                    return cmp != 0 ? cmp : i1.CompareTo(i2);
                }));
                int take = Math.Min(candCount, limit);
                selected = new int[take];
                for (int k = 0; k < take; k++) selected[k] = order[k];
                Array.Sort(selected);
            }
            else
            {
                for (int j = 0; j < p; j++) order[j] = j;
                Array.Sort(order, 0, p, Comparer<int>.Create((i1, i2) =>
                {
                    int cmp = scores[i2].CompareTo(scores[i1]);
                    return cmp != 0 ? cmp : i1.CompareTo(i2);
                }));
                selected = new int[limit];
                for (int k = 0; k < limit; k++) selected[k] = order[k];
                Array.Sort(selected);
            }

            _madValues = madVec;
            _selectedIndices = selected;
            IsFitted = true;
        }
        finally
        {
            ArrayPool<double>.Shared.Return(colBuf);
            ArrayPool<double>.Shared.Return(scores);
            ArrayPool<int>.Shared.Return(order);
        }
    }

    private static Matrix<T> SelectColumnsCpuFast(Matrix<T> data, int[] selectedIndices)
    {
        int n = data.Rows;
        int p = data.Columns;
        int k = selectedIndices.Length;
        for (int c = 0; c < k; c++)
        {
            if ((uint)selectedIndices[c] >= (uint)p)
                throw new ArgumentOutOfRangeException(nameof(data),
                    $"Selected column index {selectedIndices[c]} is out of range for input with {p} columns.");
        }
        var result = new Matrix<T>(n, k);
        if (n == 0 || k == 0)
            return result;

        if (typeof(T) == typeof(double))
        {
            ReadOnlySpan<double> src = Unsafe.As<Matrix<double>>(data).AsSpan();
            Span<double> dst = Unsafe.As<Matrix<double>>(result).AsWritableSpan();
            ref double srcRef = ref MemoryMarshal.GetReference(src);
            ref double dstRef = ref MemoryMarshal.GetReference(dst);
            for (int i = 0; i < n; i++)
            {
                int sRow = i * p;
                int dRow = i * k;
                for (int c = 0; c < k; c++)
                    Unsafe.Add(ref dstRef, dRow + c) = Unsafe.Add(ref srcRef, sRow + selectedIndices[c]);
            }
        }
        else
        {
            ReadOnlySpan<float> src = Unsafe.As<Matrix<float>>(data).AsSpan();
            Span<float> dst = Unsafe.As<Matrix<float>>(result).AsWritableSpan();
            ref float srcRef = ref MemoryMarshal.GetReference(src);
            ref float dstRef = ref MemoryMarshal.GetReference(dst);
            for (int i = 0; i < n; i++)
            {
                int sRow = i * p;
                int dRow = i * k;
                for (int c = 0; c < k; c++)
                    Unsafe.Add(ref dstRef, dRow + c) = Unsafe.Add(ref srcRef, sRow + selectedIndices[c]);
            }
        }

        return result;
    }

    /// <inheritdoc />
    protected override Matrix<T> InverseTransformCore(Matrix<T> data)
    {
        throw new NotSupportedException("MeanAbsoluteDeviation does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("MeanAbsoluteDeviation has not been fitted.");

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
