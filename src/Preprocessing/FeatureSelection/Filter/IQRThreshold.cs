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
/// Interquartile Range (IQR) threshold feature selection.
/// </summary>
/// <remarks>
/// <para>
/// Removes features whose IQR is below a threshold. IQR measures the spread of
/// the middle 50% of data and is robust to outliers.
/// </para>
/// <para><b>For Beginners:</b> IQR is the range between the 25th and 75th percentile.
/// It tells you how spread out the "typical" values are, ignoring extreme high or
/// low values. Features with small IQR have values clustered tightly together and
/// may not be useful for distinguishing samples.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type for calculations.</typeparam>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class IQRThreshold<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, IFeatureSelector<T>
{
    private readonly double _threshold;

    private double[]? _iqrValues;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    public double Threshold => _threshold;
    public double[]? IQRValues => _iqrValues;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public IQRThreshold(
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
        int p = data.Columns;

        if (Engine.GetType() == typeof(CpuEngine)
            && !GraphMode.IsActive
            && GradientTape<T>.Current is null
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            FitCpuFast(data, n, p);
            return;
        }

        _iqrValues = new double[p];

        if (n == 0 || p == 0)
        {
            _selectedIndices = Array.Empty<int>();
            IsFitted = true;
            return;
        }

        double[] xFlat = ConversionsHelper.ToDoubles<T>(data.AsSpan());
        int q1Index = n / 4;
        int q3Index = 3 * n / 4;

        using (new NoGradScope<double>())
        {
            var xTensor = new Tensor<double>(xFlat, new[] { n, p });
            var (sorted, _) = Engine.TensorSort(xTensor, 0, false);
            var q1 = Engine.TensorSliceAxis(sorted, 0, q1Index);
            var q3 = Engine.TensorSliceAxis(sorted, 0, q3Index);
            var iqr = Engine.TensorSubtract(q3, q1);
            iqr.AsSpan().CopyTo(_iqrValues);
        }

        _selectedIndices = Enumerable.Range(0, p)
            .Where(j => _iqrValues[j] > _threshold)
            .ToArray();

        IsFitted = true;
    }

    /// <inheritdoc />
    protected override Matrix<T> TransformCore(Matrix<T> data)
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("IQRThreshold has not been fitted.");

        if (Engine.GetType() == typeof(CpuEngine)
            && !GraphMode.IsActive
            && GradientTape<T>.Current is null
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            return SelectColumnsCpuFast(data, _selectedIndices);
        }

        int numRows = data.Rows;
        int numCols = _selectedIndices.Length;
        var result = new T[numRows, numCols];

        for (int i = 0; i < numRows; i++)
            for (int j = 0; j < numCols; j++)
                result[i, j] = data[i, _selectedIndices[j]];

        return new Matrix<T>(result);
    }

    private void FitCpuFast(Matrix<T> data, int n, int p)
    {
        var iqrValues = new double[p];
        if (n == 0 || p == 0)
        {
            _iqrValues = iqrValues;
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

            int q1Index = n / 4;
            int q3Index = 3 * n / 4;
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
                double iqr = colBuf[q3Index] - colBuf[q1Index];
                iqrValues[j] = iqr;
                if (iqr > _threshold)
                    selBuf[selCount++] = j;
            }

            var selected = new int[selCount];
            Array.Copy(selBuf, 0, selected, 0, selCount);

            _iqrValues = iqrValues;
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
        if (k == 0)
            return result;

        int[] indices = ArrayPool<int>.Shared.Rent(k);
        try
        {
            for (int c = 0; c < k; c++)
            {
                int column = selectedIndices[c];
                if ((uint)column >= (uint)p)
                    throw new ArgumentOutOfRangeException(nameof(selectedIndices));
                indices[c] = column;
            }

            if (n == 0)
                return result;

            var srcSpan = data.AsSpan();
            var dstSpan = result.AsWritableSpan();
            ref T srcRef = ref MemoryMarshal.GetReference(srcSpan);
            ref T dstRef = ref MemoryMarshal.GetReference(dstSpan);

            for (int r = 0; r < n; r++)
            {
                int srcRow = r * p;
                int dstRow = r * k;
                for (int c = 0; c < k; c++)
                    Unsafe.Add(ref dstRef, dstRow + c) = Unsafe.Add(ref srcRef, srcRow + indices[c]);
            }

            return result;
        }
        finally
        {
            ArrayPool<int>.Shared.Return(indices);
        }
    }

    /// <inheritdoc />
    protected override Matrix<T> InverseTransformCore(Matrix<T> data)
    {
        throw new NotSupportedException("IQRThreshold does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("IQRThreshold has not been fitted.");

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
