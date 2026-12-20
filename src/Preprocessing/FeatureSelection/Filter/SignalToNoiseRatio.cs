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
/// Signal-to-Noise Ratio (SNR) for binary classification feature selection.
/// </summary>
/// <remarks>
/// <para>
/// SNR measures the ratio of the difference in class means to the sum of their
/// standard deviations. Higher SNR indicates features where classes are well
/// separated relative to their internal variation.
/// </para>
/// <para><b>For Beginners:</b> Think of the "signal" as the difference between
/// class averages (what distinguishes them) and "noise" as the variation within
/// each class (what makes it hard to tell them apart). A high SNR means the
/// distinguishing signal is much stronger than the confusing noise.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type for calculations.</typeparam>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class SignalToNoiseRatio<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, ISupervisedFeatureSelector<T>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;
    private readonly double _minSNR;

    private Vector<T>? _snrValues;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    /// <inheritdoc />
    public int NFeaturesToSelect => _nFeaturesToSelect;
    public Vector<T>? SNRValues => _snrValues;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public SignalToNoiseRatio(
        int nFeaturesToSelect = 10,
        double minSNR = 0.0,
        int[]? columnIndices = null)
        : base(columnIndices)
    {
        if (nFeaturesToSelect < 1)
            throw new ArgumentException("Number of features must be at least 1.", nameof(nFeaturesToSelect));

        _nFeaturesToSelect = nFeaturesToSelect;
        _minSNR = minSNR;
    }

    /// <inheritdoc />
    protected override void FitCore(Matrix<T> data)
    {
        throw new InvalidOperationException(
            "SignalToNoiseRatio requires target values. Use Fit(Matrix<T> data, Vector<T> target) instead.");
    }

    /// <inheritdoc />
    public void Fit(Matrix<T> data, Vector<T> target)
    {
        if (data.Rows != target.Length)
            throw new ArgumentException("Target length must match rows in data.");

        _nInputFeatures = data.Columns;
        int n = data.Rows;
        int p = data.Columns;
        var engine = Engine;

        if (n > 0 && p > 0 &&
            engine.GetType() == typeof(CpuEngine) &&
            !GraphMode.IsActive &&
            GradientTape<T>.Current is null &&
            (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            FitFastCpu(data, target, n, p);
            IsFitted = true;
            return;
        }

        // Separate samples by class (binary)
        var class0 = FilterStatisticTensorOps.BelowMask(target, 0.5, out int n0);
        var class1 = PreprocessingTensorOps.OneMinus(class0);
        int n1 = n - n0;

        if (n0 == 0 || n1 == 0)
            throw new ArgumentException("Both classes must have at least one sample.");

        // Class means and (population) standard deviations of every feature
        var x = FilterStatisticTensorOps.AsTensor(data);
        var (mean0, ss0) = FilterStatisticTensorOps.MaskedColumnMoments(x, class0, n0);
        var (mean1, ss1) = FilterStatisticTensorOps.MaskedColumnMoments(x, class1, n1);
        var std0 = engine.TensorSqrt(engine.TensorDivideScalar(ss0, NumOps.FromDouble(n0)));
        var std1 = engine.TensorSqrt(engine.TensorDivideScalar(ss1, NumOps.FromDouble(n1)));

        // Signal-to-Noise Ratio |mean0 - mean1| / (std0 + std1); classes that do not overlap at all have
        // infinite SNR, a constant feature 0
        var snr = FilterStatisticTensorOps.SeparationAwareRatio(
            engine.TensorAbs(engine.TensorSubtract(mean0, mean1)), engine.TensorAdd(std0, std1), 1e-10);
        _snrValues = snr.ToVector();

        // Select features above threshold or top by SNR
        _selectedIndices = FilterStatisticTensorOps.CandidatesOrTopK(snr, NumOps.FromDouble(_minSNR), _nFeaturesToSelect);

        IsFitted = true;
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
            throw new InvalidOperationException("SignalToNoiseRatio has not been fitted.");

        if (data.Rows > 0 && _selectedIndices.Length > 0 &&
            Engine.GetType() == typeof(CpuEngine) &&
            !GraphMode.IsActive &&
            GradientTape<T>.Current is null &&
            (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            return SelectColumnsFastCpu(data, _selectedIndices);
        }

        return FilterStatisticTensorOps.SelectColumns(data, _selectedIndices);
    }

    private void FitFastCpu(Matrix<T> data, Vector<T> target, int n, int p)
    {
        byte[] isGroup0 = ArrayPool<byte>.Shared.Rent(n);
        double[] mean0 = ArrayPool<double>.Shared.Rent(p);
        double[] mean1 = ArrayPool<double>.Shared.Rent(p);
        double[] ss0 = ArrayPool<double>.Shared.Rent(p);
        double[] ss1 = ArrayPool<double>.Shared.Rent(p);
        double[] snrArr = ArrayPool<double>.Shared.Rent(p);

        try
        {
            int n0 = 0;
            var ySpan = target.AsSpan();
            bool isDouble = typeof(T) == typeof(double);
            if (isDouble)
            {
                ref double yRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(ySpan));
                for (int i = 0; i < n; i++)
                {
                    if (Unsafe.Add(ref yRef, i) < 0.5) { isGroup0[i] = 1; n0++; }
                    else isGroup0[i] = 0;
                }
            }
            else
            {
                ref float yRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(ySpan));
                for (int i = 0; i < n; i++)
                {
                    if (Unsafe.Add(ref yRef, i) < 0.5f) { isGroup0[i] = 1; n0++; }
                    else isGroup0[i] = 0;
                }
            }

            int n1 = n - n0;
            if (n0 == 0 || n1 == 0)
                throw new ArgumentException("Both classes must have at least one sample.");

            Array.Clear(mean0, 0, p);
            Array.Clear(mean1, 0, p);
            Array.Clear(ss0, 0, p);
            Array.Clear(ss1, 0, p);

            var dataSpan = data.AsSpan();
            double invN0 = 1.0 / n0;
            double invN1 = 1.0 / n1;
            if (isDouble)
            {
                ref double dRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dataSpan));
                for (int i = 0; i < n; i++)
                {
                    int rowOff = i * p;
                    double[] targetSum = isGroup0[i] != 0 ? mean0 : mean1;
                    for (int f = 0; f < p; f++)
                        targetSum[f] += Unsafe.Add(ref dRef, rowOff + f);
                }
                for (int f = 0; f < p; f++)
                {
                    mean0[f] *= invN0;
                    mean1[f] *= invN1;
                }
                for (int i = 0; i < n; i++)
                {
                    int rowOff = i * p;
                    if (isGroup0[i] != 0)
                    {
                        for (int f = 0; f < p; f++)
                        {
                            double diff = Unsafe.Add(ref dRef, rowOff + f) - mean0[f];
                            ss0[f] += diff * diff;
                        }
                    }
                    else
                    {
                        for (int f = 0; f < p; f++)
                        {
                            double diff = Unsafe.Add(ref dRef, rowOff + f) - mean1[f];
                            ss1[f] += diff * diff;
                        }
                    }
                }
            }
            else
            {
                ref float dRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dataSpan));
                for (int i = 0; i < n; i++)
                {
                    int rowOff = i * p;
                    double[] targetSum = isGroup0[i] != 0 ? mean0 : mean1;
                    for (int f = 0; f < p; f++)
                        targetSum[f] += Unsafe.Add(ref dRef, rowOff + f);
                }
                for (int f = 0; f < p; f++)
                {
                    mean0[f] *= invN0;
                    mean1[f] *= invN1;
                }
                for (int i = 0; i < n; i++)
                {
                    int rowOff = i * p;
                    if (isGroup0[i] != 0)
                    {
                        for (int f = 0; f < p; f++)
                        {
                            double diff = Unsafe.Add(ref dRef, rowOff + f) - mean0[f];
                            ss0[f] += diff * diff;
                        }
                    }
                    else
                    {
                        for (int f = 0; f < p; f++)
                        {
                            double diff = Unsafe.Add(ref dRef, rowOff + f) - mean1[f];
                            ss1[f] += diff * diff;
                        }
                    }
                }
            }

            double eps = isDouble ? 1e-10 : 1e-10f;
            int candCount = 0;
            for (int f = 0; f < p; f++)
            {
                double stdSum = Math.Sqrt(ss0[f] * invN0) + Math.Sqrt(ss1[f] * invN1);
                double absDiff = Math.Abs(mean0[f] - mean1[f]);
                double snr;
                if (stdSum > eps)
                    snr = absDiff / stdSum;
                else if (absDiff > eps)
                    snr = double.PositiveInfinity;
                else
                    snr = 0.0;
                snrArr[f] = snr;
                if (snr >= _minSNR) candCount++;
            }

            var snrVec = new Vector<T>(p);
            var snrSpan = snrVec.AsWritableSpan();
            if (isDouble)
            {
                ref double sRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(snrSpan));
                for (int f = 0; f < p; f++) Unsafe.Add(ref sRef, f) = snrArr[f];
            }
            else
            {
                ref float sRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(snrSpan));
                for (int f = 0; f < p; f++) Unsafe.Add(ref sRef, f) = (float)snrArr[f];
            }

            _snrValues = snrVec;
            int k = Math.Min(_nFeaturesToSelect, p);
            if (candCount >= k)
            {
                int[] order = ArrayPool<int>.Shared.Rent(candCount);
                try
                {
                    int idx = 0;
                    for (int f = 0; f < p; f++)
                        if (snrArr[f] >= _minSNR) order[idx++] = f;
                    Array.Sort(order, 0, candCount, Comparer<int>.Create((a, b) =>
                    {
                        int cmp = snrArr[b].CompareTo(snrArr[a]);
                        return cmp != 0 ? cmp : a.CompareTo(b);
                    }));
                    var selected = new int[k];
                    Array.Copy(order, 0, selected, 0, k);
                    Array.Sort(selected);
                    _selectedIndices = selected;
                }
                finally
                {
                    ArrayPool<int>.Shared.Return(order);
                }
            }
            else
            {
                _selectedIndices = SelectTopKIndicesSorted(snrArr, p, k);
            }
        }
        finally
        {
            ArrayPool<byte>.Shared.Return(isGroup0);
            ArrayPool<double>.Shared.Return(mean0);
            ArrayPool<double>.Shared.Return(mean1);
            ArrayPool<double>.Shared.Return(ss0);
            ArrayPool<double>.Shared.Return(ss1);
            ArrayPool<double>.Shared.Return(snrArr);
        }
    }

    private static int[] SelectTopKIndicesSorted(double[] scores, int p, int k)
    {
        int[] order = ArrayPool<int>.Shared.Rent(p);
        try
        {
            for (int i = 0; i < p; i++) order[i] = i;
            Array.Sort(order, 0, p, Comparer<int>.Create((a, b) =>
            {
                int cmp = scores[b].CompareTo(scores[a]);
                return cmp != 0 ? cmp : a.CompareTo(b);
            }));
            var selected = new int[k];
            Array.Copy(order, 0, selected, 0, k);
            Array.Sort(selected);
            return selected;
        }
        finally
        {
            ArrayPool<int>.Shared.Return(order);
        }
    }

    private static Matrix<T> SelectColumnsFastCpu(Matrix<T> data, int[] selectedIndices)
    {
        int rows = data.Rows;
        int srcCols = data.Columns;
        int dstCols = selectedIndices.Length;
        for (int c = 0; c < dstCols; c++)
        {
            if ((uint)selectedIndices[c] >= (uint)srcCols)
                throw new ArgumentOutOfRangeException(nameof(data),
                    $"Selected column index {selectedIndices[c]} is out of range for input with {srcCols} columns.");
        }
        var result = new Matrix<T>(rows, dstCols);
        var srcSpan = data.AsSpan();
        var dstSpan = result.AsWritableSpan();

        if (typeof(T) == typeof(double))
        {
            ref double sRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(srcSpan));
            ref double dRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dstSpan));
            for (int r = 0; r < rows; r++)
            {
                int sOff = r * srcCols;
                int dOff = r * dstCols;
                for (int c = 0; c < dstCols; c++)
                    Unsafe.Add(ref dRef, dOff + c) = Unsafe.Add(ref sRef, sOff + selectedIndices[c]);
            }
        }
        else
        {
            ref float sRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(srcSpan));
            ref float dRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dstSpan));
            for (int r = 0; r < rows; r++)
            {
                int sOff = r * srcCols;
                int dOff = r * dstCols;
                for (int c = 0; c < dstCols; c++)
                    Unsafe.Add(ref dRef, dOff + c) = Unsafe.Add(ref sRef, sOff + selectedIndices[c]);
            }
        }

        return result;
    }

    /// <inheritdoc />
    protected override Matrix<T> InverseTransformCore(Matrix<T> data)
    {
        throw new NotSupportedException("SignalToNoiseRatio does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("SignalToNoiseRatio has not been fitted.");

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
