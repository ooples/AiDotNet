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
/// Variance Threshold feature selection.
/// </summary>
/// <remarks>
/// <para>
/// Removes features whose variance is below a specified threshold. Features with
/// low variance contain little information and are unlikely to be predictive.
/// </para>
/// <para><b>For Beginners:</b> If a feature has almost the same value for every
/// sample, it can't help distinguish between them. This method removes features
/// that are too "flat" or constant. A variance of 0 means the feature is exactly
/// the same for all samples.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type for calculations.</typeparam>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class VarianceThreshold<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, IFeatureSelector<T>
{
    private readonly double _threshold;

    private Vector<T>? _variances;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    public double Threshold => _threshold;
    public Vector<T>? Variances => _variances;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public VarianceThreshold(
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

        if (Engine.GetType() == typeof(CpuEngine)
            && !GraphMode.IsActive
            && GradientTape<T>.Current is null
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            FitCpuFast(data, data.Rows, data.Columns);
            return;
        }

        // Population variance (divisor n) of every feature
        var variances = FilterStatisticTensorOps.ColumnPopulationVariance(FilterStatisticTensorOps.AsTensor(data));
        _variances = variances.ToVector();

        _selectedIndices = FilterStatisticTensorOps.MaskPositions(
            Engine.TensorGreaterThan(variances, NumOps.FromDouble(_threshold)));

        IsFitted = true;
    }

    /// <inheritdoc />
    protected override Matrix<T> TransformCore(Matrix<T> data)
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("VarianceThreshold has not been fitted.");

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
            _variances = new Vector<T>(p);
            _selectedIndices = Array.Empty<int>();
            IsFitted = true;
            return;
        }

        bool isDouble = typeof(T) == typeof(double);
        double[] sums = ArrayPool<double>.Shared.Rent(p);
        double[] sumSq = ArrayPool<double>.Shared.Rent(p);
        int[] selBuf = ArrayPool<int>.Shared.Rent(p);
        try
        {
            Array.Clear(sums, 0, p);
            Array.Clear(sumSq, 0, p);

            if (isDouble)
            {
                ReadOnlySpan<double> src = Unsafe.As<Matrix<double>>(data).AsSpan();
                ref double srcRef = ref MemoryMarshal.GetReference(src);
                for (int i = 0; i < n; i++)
                {
                    int row = i * p;
                    for (int j = 0; j < p; j++)
                        sums[j] += Unsafe.Add(ref srcRef, row + j);
                }

                double invN = 1.0 / n;
                for (int j = 0; j < p; j++) sums[j] *= invN;

                for (int i = 0; i < n; i++)
                {
                    int row = i * p;
                    for (int j = 0; j < p; j++)
                    {
                        double d = Unsafe.Add(ref srcRef, row + j) - sums[j];
                        sumSq[j] += d * d;
                    }
                }

                var varVec = new Vector<T>(p);
                Span<double> dst = Unsafe.As<Vector<double>>(varVec).AsWritableSpan();
                int selCount = 0;
                for (int j = 0; j < p; j++)
                {
                    double v = sumSq[j] * invN;
                    dst[j] = v;
                    if (v > _threshold) selBuf[selCount++] = j;
                }

                var selected = new int[selCount];
                Array.Copy(selBuf, 0, selected, 0, selCount);
                _variances = varVec;
                _selectedIndices = selected;
            }
            else
            {
                ReadOnlySpan<float> src = Unsafe.As<Matrix<float>>(data).AsSpan();
                ref float srcRef = ref MemoryMarshal.GetReference(src);
                for (int i = 0; i < n; i++)
                {
                    int row = i * p;
                    for (int j = 0; j < p; j++)
                        sums[j] += Unsafe.Add(ref srcRef, row + j);
                }

                double invN = 1.0 / n;
                for (int j = 0; j < p; j++) sums[j] *= invN;

                for (int i = 0; i < n; i++)
                {
                    int row = i * p;
                    for (int j = 0; j < p; j++)
                    {
                        double d = Unsafe.Add(ref srcRef, row + j) - sums[j];
                        sumSq[j] += d * d;
                    }
                }

                var varVec = new Vector<T>(p);
                Span<float> dst = Unsafe.As<Vector<float>>(varVec).AsWritableSpan();
                float threshF = (float)_threshold;
                int selCount = 0;
                for (int j = 0; j < p; j++)
                {
                    float v = (float)(sumSq[j] * invN);
                    dst[j] = v;
                    if (v > threshF) selBuf[selCount++] = j;
                }

                var selected = new int[selCount];
                Array.Copy(selBuf, 0, selected, 0, selCount);
                _variances = varVec;
                _selectedIndices = selected;
            }

            IsFitted = true;
        }
        finally
        {
            ArrayPool<double>.Shared.Return(sums);
            ArrayPool<double>.Shared.Return(sumSq);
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
        throw new NotSupportedException("VarianceThreshold does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("VarianceThreshold has not been fitted.");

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
