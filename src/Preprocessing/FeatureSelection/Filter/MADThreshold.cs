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
/// Median Absolute Deviation (MAD) threshold feature selection.
/// </summary>
/// <remarks>
/// <para>
/// Removes features whose Median Absolute Deviation is below a threshold. MAD
/// is a robust measure of spread that is less sensitive to outliers than variance.
/// </para>
/// <para><b>For Beginners:</b> Instead of using variance (which can be skewed by
/// extreme values), MAD looks at how far typical values are from the middle value.
/// This makes it better for data with outliers. Features with low MAD are nearly
/// constant and don't provide useful information.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type for calculations.</typeparam>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class MADThreshold<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, IFeatureSelector<T>
{
    private readonly double _threshold;

    private Vector<T>? _madValues;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    public double Threshold => _threshold;
    public Vector<T>? MADValues => _madValues;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public MADThreshold(
        double threshold = 0.0,
        int[]? columnIndices = null)
        : base(columnIndices)
    {
        if (threshold < 0)
            throw new ArgumentException("Threshold must be non-negative.", nameof(threshold));

        _threshold = threshold;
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

        // MAD = median |x - median(x)| per feature (scipy.stats.median_abs_deviation, scale 1); the median of an
        // even number of values is the mean of the two middle ones
        var median = FilterStatisticTensorOps.ColumnQuantile(x, 0.5);
        var deviations = engine.TensorAbs(engine.TensorSubtract(x, FilterStatisticTensorOps.RowBroadcast(median, n)));
        var mad = FilterStatisticTensorOps.ColumnQuantile(deviations, 0.5);
        _madValues = mad.ToVector();

        _selectedIndices = FilterStatisticTensorOps.MaskPositions(engine.TensorGreaterThan(mad, NumOps.FromDouble(_threshold)));

        IsFitted = true;
    }

    /// <inheritdoc />
    protected override Matrix<T> TransformCore(Matrix<T> data)
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("MADThreshold has not been fitted.");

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
            _selectedIndices = Array.Empty<int>();
            IsFitted = true;
            return;
        }

        bool isDouble = typeof(T) == typeof(double);
        double[] colBuf = ArrayPool<double>.Shared.Rent(n);
        int[] selBuf = ArrayPool<int>.Shared.Rent(p);
        try
        {
            ReadOnlySpan<double> xSpanD = isDouble ? Unsafe.As<Matrix<double>>(data).AsSpan() : default;
            ReadOnlySpan<float> xSpanF = !isDouble ? Unsafe.As<Matrix<float>>(data).AsSpan() : default;
            ref double xRefD = ref (isDouble ? ref MemoryMarshal.GetReference(xSpanD) : ref Unsafe.NullRef<double>());
            ref float xRefF = ref (!isDouble ? ref MemoryMarshal.GetReference(xSpanF) : ref Unsafe.NullRef<float>());

            double medPos = 0.5 * (n - 1);
            int medLo = (int)Math.Floor(medPos);
            int medHi = medLo + 1 < n ? medLo + 1 : n - 1;
            double medFrac = medPos - medLo;

            var madVec = new Vector<T>(p);
            Span<double> madDstD = isDouble ? Unsafe.As<Vector<double>>(madVec).AsWritableSpan() : default;
            Span<float> madDstF = !isDouble ? Unsafe.As<Vector<float>>(madVec).AsWritableSpan() : default;
            int selCount = 0;

            for (int j = 0; j < p; j++)
            {
                for (int i = 0; i < n; i++)
                {
                    colBuf[i] = isDouble
                        ? Unsafe.Add(ref xRefD, i * p + j)
                        : Unsafe.Add(ref xRefF, i * p + j);
                }

                Array.Sort(colBuf, 0, n);
                double median = colBuf[medLo] + medFrac * (colBuf[medHi] - colBuf[medLo]);

                for (int i = 0; i < n; i++)
                    colBuf[i] = Math.Abs(colBuf[i] - median);

                Array.Sort(colBuf, 0, n);
                double mad = colBuf[medLo] + medFrac * (colBuf[medHi] - colBuf[medLo]);

                if (isDouble)
                {
                    madDstD[j] = mad;
                    if (mad > _threshold) selBuf[selCount++] = j;
                }
                else
                {
                    float madF = (float)mad;
                    madDstF[j] = madF;
                    if (madF > (float)_threshold) selBuf[selCount++] = j;
                }
            }

            var selected = new int[selCount];
            Array.Copy(selBuf, 0, selected, 0, selCount);

            _madValues = madVec;
            _selectedIndices = selected;
            IsFitted = true;
        }
        finally
        {
            ArrayPool<double>.Shared.Return(colBuf);
            ArrayPool<int>.Shared.Return(selBuf);
        }
    }

    private static Matrix<T> SelectColumnsCpuFast(Matrix<T> data, int[] selectedIndices)
    {
        int n = data.Rows;
        int p = data.Columns;
        int k = selectedIndices.Length;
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
        throw new NotSupportedException("MADThreshold does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("MADThreshold has not been fitted.");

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
