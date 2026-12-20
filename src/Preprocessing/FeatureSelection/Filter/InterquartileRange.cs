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
/// Interquartile Range (IQR) for robust unsupervised feature selection.
/// </summary>
/// <remarks>
/// <para>
/// The interquartile range is the difference between the 75th and 25th percentiles.
/// It measures the spread of the middle 50% of data and is extremely robust to outliers.
/// </para>
/// <para><b>For Beginners:</b> IQR focuses on the "typical" range of values, ignoring
/// the extreme high and low values. A feature with small IQR has most values bunched
/// together and may not be discriminative. IQR is great for data with outliers because
/// it completely ignores them.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type for calculations.</typeparam>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class InterquartileRange<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;
    private readonly double _minIQR;

    private Vector<T>? _iqrValues;
    private Vector<T>? _q1Values;
    private Vector<T>? _q3Values;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    /// <inheritdoc />
    public int NFeaturesToSelect => _nFeaturesToSelect;
    public Vector<T>? IQRValues => _iqrValues;
    public Vector<T>? Q1Values => _q1Values;
    public Vector<T>? Q3Values => _q3Values;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public InterquartileRange(
        int nFeaturesToSelect = 10,
        double minIQR = 0.0,
        int[]? columnIndices = null)
        : base(columnIndices)
    {
        if (nFeaturesToSelect < 1)
            throw new ArgumentException("Number of features must be at least 1.", nameof(nFeaturesToSelect));

        _nFeaturesToSelect = nFeaturesToSelect;
        _minIQR = minIQR;
    }

    /// <inheritdoc />
    protected override void FitCore(Matrix<T> data)
    {
        _nInputFeatures = data.Columns;

        if (Engine.GetType() == typeof(CpuEngine)
            && !GraphMode.IsActive
            && GradientTape<T>.Current is null
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            FitCpuFast(data, data.Rows, data.Columns);
            return;
        }

        var engine = Engine;
        var x = FilterStatisticTensorOps.AsTensor(data);

        // Q1 and Q3 of every feature using linear interpolation
        var q1 = FilterStatisticTensorOps.ColumnQuantile(x, 0.25);
        var q3 = FilterStatisticTensorOps.ColumnQuantile(x, 0.75);
        var iqr = engine.TensorSubtract(q3, q1);
        _q1Values = q1.ToVector();
        _q3Values = q3.ToVector();
        _iqrValues = iqr.ToVector();

        // Select features above threshold or top by IQR
        _selectedIndices = FilterStatisticTensorOps.CandidatesOrTopK(iqr, NumOps.FromDouble(_minIQR), _nFeaturesToSelect);

        IsFitted = true;
    }

    /// <inheritdoc />
    protected override Matrix<T> TransformCore(Matrix<T> data)
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("InterquartileRange has not been fitted.");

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
            _q1Values = new Vector<T>(p);
            _q3Values = new Vector<T>(p);
            _iqrValues = new Vector<T>(p);
            int numSel = Math.Min(_nFeaturesToSelect, p);
            var sel = new int[numSel];
            for (int k = 0; k < numSel; k++) sel[k] = k;
            _selectedIndices = sel;
            IsFitted = true;
            return;
        }

        bool isDouble = typeof(T) == typeof(double);
        double[] colBuf = ArrayPool<double>.Shared.Rent(n);
        double[] q1Arr = ArrayPool<double>.Shared.Rent(p);
        double[] q3Arr = ArrayPool<double>.Shared.Rent(p);
        double[] iqrArr = ArrayPool<double>.Shared.Rent(p);
        int[] order = ArrayPool<int>.Shared.Rent(p);
        try
        {
            ReadOnlySpan<double> xSpanD = isDouble ? Unsafe.As<Matrix<double>>(data).AsSpan() : default;
            ReadOnlySpan<float> xSpanF = !isDouble ? Unsafe.As<Matrix<float>>(data).AsSpan() : default;
            ref double xRefD = ref (isDouble ? ref MemoryMarshal.GetReference(xSpanD) : ref Unsafe.NullRef<double>());
            ref float xRefF = ref (!isDouble ? ref MemoryMarshal.GetReference(xSpanF) : ref Unsafe.NullRef<float>());

            double pos1 = 0.25 * (n - 1);
            int lo1 = (int)Math.Floor(pos1);
            int hi1 = lo1 + 1 < n ? lo1 + 1 : n - 1;
            double frac1 = pos1 - lo1;

            double pos3 = 0.75 * (n - 1);
            int lo3 = (int)Math.Floor(pos3);
            int hi3 = lo3 + 1 < n ? lo3 + 1 : n - 1;
            double frac3 = pos3 - lo3;

            for (int j = 0; j < p; j++)
            {
                for (int i = 0; i < n; i++)
                {
                    colBuf[i] = isDouble
                        ? Unsafe.Add(ref xRefD, i * p + j)
                        : Unsafe.Add(ref xRefF, i * p + j);
                }
                Array.Sort(colBuf, 0, n);
                double q1 = colBuf[lo1] + frac1 * (colBuf[hi1] - colBuf[lo1]);
                double q3 = colBuf[lo3] + frac3 * (colBuf[hi3] - colBuf[lo3]);
                q1Arr[j] = q1;
                q3Arr[j] = q3;
                iqrArr[j] = q3 - q1;
            }

            var q1Vec = new Vector<T>(p);
            var q3Vec = new Vector<T>(p);
            var iqrVec = new Vector<T>(p);
            if (isDouble)
            {
                Span<double> q1Dst = Unsafe.As<Vector<double>>(q1Vec).AsWritableSpan();
                Span<double> q3Dst = Unsafe.As<Vector<double>>(q3Vec).AsWritableSpan();
                Span<double> iqrDst = Unsafe.As<Vector<double>>(iqrVec).AsWritableSpan();
                for (int j = 0; j < p; j++)
                {
                    q1Dst[j] = q1Arr[j];
                    q3Dst[j] = q3Arr[j];
                    iqrDst[j] = iqrArr[j];
                }
            }
            else
            {
                Span<float> q1Dst = Unsafe.As<Vector<float>>(q1Vec).AsWritableSpan();
                Span<float> q3Dst = Unsafe.As<Vector<float>>(q3Vec).AsWritableSpan();
                Span<float> iqrDst = Unsafe.As<Vector<float>>(iqrVec).AsWritableSpan();
                for (int j = 0; j < p; j++)
                {
                    q1Dst[j] = (float)q1Arr[j];
                    q3Dst[j] = (float)q3Arr[j];
                    iqrDst[j] = (float)iqrArr[j];
                }
            }

            int limit = Math.Min(_nFeaturesToSelect, p);
            int candCount = 0;
            for (int j = 0; j < p; j++)
            {
                if (iqrArr[j] >= _minIQR)
                    order[candCount++] = j;
            }

            int[] selected;
            if (candCount >= limit)
            {
                Array.Sort(order, 0, candCount, Comparer<int>.Create((i1, i2) =>
                {
                    int cmp = iqrArr[i2].CompareTo(iqrArr[i1]);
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
                    int cmp = iqrArr[i2].CompareTo(iqrArr[i1]);
                    return cmp != 0 ? cmp : i1.CompareTo(i2);
                }));
                selected = new int[limit];
                for (int k = 0; k < limit; k++) selected[k] = order[k];
                Array.Sort(selected);
            }

            _q1Values = q1Vec;
            _q3Values = q3Vec;
            _iqrValues = iqrVec;
            _selectedIndices = selected;
            IsFitted = true;
        }
        finally
        {
            ArrayPool<double>.Shared.Return(colBuf);
            ArrayPool<double>.Shared.Return(q1Arr);
            ArrayPool<double>.Shared.Return(q3Arr);
            ArrayPool<double>.Shared.Return(iqrArr);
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
        throw new NotSupportedException("InterquartileRange does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("InterquartileRange has not been fitted.");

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
