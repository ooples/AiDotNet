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
using AiDotNet.Preprocessing.FeatureSelection.Helpers;

namespace AiDotNet.Preprocessing.FeatureSelection.Quantile;

/// <summary>
/// Quantile Dispersion (QCD) based Feature Selection.
/// </summary>
/// <remarks>
/// <para>
/// Selects features based on the Quartile Coefficient of Dispersion,
/// a robust measure of relative variability: QCD = (Q3 - Q1) / (Q3 + Q1)
/// </para>
/// <para><b>For Beginners:</b> QCD measures spread relative to the central location,
/// similar to coefficient of variation but using quartiles instead of mean/std.
/// It's robust to outliers and works well when data contains extreme values.
/// Values range from 0 (no spread) to 1 (maximum relative spread).
/// </para>
/// </remarks>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class QuantileDispersionSelector<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;

    private Vector<T>? _qcdValues;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    /// <inheritdoc />
    public int NFeaturesToSelect => _nFeaturesToSelect;
    public Vector<T>? QCDValues => _qcdValues;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public QuantileDispersionSelector(
        int nFeaturesToSelect = 10,
        int[]? columnIndices = null)
        : base(columnIndices)
    {
        if (nFeaturesToSelect < 1)
            throw new ArgumentException("Number of features must be at least 1.", nameof(nFeaturesToSelect));

        _nFeaturesToSelect = nFeaturesToSelect;
    }

    /// <inheritdoc />
    protected override void FitCore(Matrix<T> data)
    {
        _nInputFeatures = data.Columns;
        int p = data.Columns;

        if (TryFitDirectCpu(data, data.Rows, p))
        {
            IsFitted = true;
            return;
        }

        var engine = Engine;
        var x = Tensor<T>.FromMatrix(data);
        var q1 = FilterStatisticTensorOps.ColumnQuantile(x, 0.25);
        var q3 = FilterStatisticTensorOps.ColumnQuantile(x, 0.75);

        // QCD = (Q3 - Q1) / |Q3 + Q1|; where Q1 and Q3 cancel out (|Q3 + Q1| < 1e-10), the IQR itself
        var iqr = engine.TensorSubtract(q3, q1);
        var absSum = engine.TensorAbs(engine.TensorAdd(q3, q1));
        var cancels = engine.TensorLessThan(absSum, NumOps.FromDouble(1e-10));
        var safeSum = engine.TensorWhere(cancels, PreprocessingTensorOps.Filled(new[] { p }, NumOps.One), absSum);
        var qcd = engine.TensorWhere(cancels, iqr, engine.TensorDivide(iqr, safeSum));
        _qcdValues = qcd.ToVector();

        int numToSelect = Math.Min(_nFeaturesToSelect, p);
        _selectedIndices = PreprocessingTensorOps.TopKIndicesSorted(qcd, numToSelect);

        IsFitted = true;
    }

    private bool TryFitDirectCpu(Matrix<T> data, int n, int p)
    {
        if (Engine.GetType() != typeof(CpuEngine) || GraphMode.IsActive || GradientTape<T>.Current is not null)
        {
            return false;
        }

        bool isDouble = typeof(T) == typeof(double);
        if (!isDouble && typeof(T) != typeof(float))
        {
            return false;
        }

        if (n <= 0 || p <= 0)
        {
            return false;
        }

        var scoresVec = new Vector<T>(p);
        var scoresArr = scoresVec.AsWritableSpan();
        var dataSpan = data.AsSpan();
        double[] colBuf = ArrayPool<double>.Shared.Rent(n);
        double[] scoreVals = ArrayPool<double>.Shared.Rent(p);
        int[] order = ArrayPool<int>.Shared.Rent(p);

        try
        {
            double pos1 = 0.25 * (n - 1);
            int lo1 = (int)pos1;
            int hi1 = lo1 + 1 < n ? lo1 + 1 : lo1;
            double frac1 = pos1 - lo1;

            double pos3 = 0.75 * (n - 1);
            int lo3 = (int)pos3;
            int hi3 = lo3 + 1 < n ? lo3 + 1 : lo3;
            double frac3 = pos3 - lo3;

            if (isDouble)
            {
                ref double dRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dataSpan));
                ref double sRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(scoresArr));

                for (int j = 0; j < p; j++)
                {
                    for (int i = 0; i < n; i++) colBuf[i] = Unsafe.Add(ref dRef, i * p + j);
                    Array.Sort(colBuf, 0, n);
                    double q1 = colBuf[lo1] + frac1 * (colBuf[hi1] - colBuf[lo1]);
                    double q3 = colBuf[lo3] + frac3 * (colBuf[hi3] - colBuf[lo3]);
                    double iqr = q3 - q1;
                    double absSum = Math.Abs(q3 + q1);
                    double qcd = absSum < 1e-10 ? iqr : iqr / absSum;
                    Unsafe.Add(ref sRef, j) = qcd;
                    scoreVals[j] = qcd;
                    order[j] = j;
                }
            }
            else
            {
                ref float dRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dataSpan));
                ref float sRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(scoresArr));

                for (int j = 0; j < p; j++)
                {
                    for (int i = 0; i < n; i++) colBuf[i] = Unsafe.Add(ref dRef, i * p + j);
                    Array.Sort(colBuf, 0, n);
                    double q1 = colBuf[lo1] + frac1 * (colBuf[hi1] - colBuf[lo1]);
                    double q3 = colBuf[lo3] + frac3 * (colBuf[hi3] - colBuf[lo3]);
                    double iqr = q3 - q1;
                    double absSum = Math.Abs(q3 + q1);
                    float qcd = absSum < 1e-10 ? (float)iqr : (float)(iqr / absSum);
                    Unsafe.Add(ref sRef, j) = qcd;
                    scoreVals[j] = qcd;
                    order[j] = j;
                }
            }

            Array.Sort(order, 0, p, Comparer<int>.Create((a, b) =>
            {
                int cmp = scoreVals[b].CompareTo(scoreVals[a]);
                return cmp != 0 ? cmp : a.CompareTo(b);
            }));

            int numToSelect = Math.Min(_nFeaturesToSelect, p);
            var selected = new int[numToSelect];
            Array.Copy(order, 0, selected, 0, numToSelect);
            Array.Sort(selected);
            _selectedIndices = selected;
        }
        finally
        {
            ArrayPool<double>.Shared.Return(colBuf);
            ArrayPool<double>.Shared.Return(scoreVals);
            ArrayPool<int>.Shared.Return(order);
        }

        _qcdValues = scoresVec;
        return true;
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
            throw new InvalidOperationException("QuantileDispersionSelector has not been fitted.");

        if (Engine.GetType() == typeof(CpuEngine) && !GraphMode.IsActive && GradientTape<T>.Current is null &&
            (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            int rows = data.Rows;
            int srcCols = data.Columns;
            int dstCols = _selectedIndices.Length;
            foreach (int index in _selectedIndices)
            {
                if ((uint)index >= (uint)srcCols)
                    throw new ArgumentException($"Selected column {index} is outside the {srcCols}-column input.", nameof(data));
            }
            var result = new Matrix<T>(rows, dstCols);
            var srcSpan = data.AsSpan();
            var dstSpan = result.AsWritableSpan();

            if (typeof(T) == typeof(double))
            {
                ref double srcRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(srcSpan));
                ref double dstRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dstSpan));
                for (int i = 0; i < rows; i++)
                {
                    int srcRow = i * srcCols;
                    int dstRow = i * dstCols;
                    for (int k = 0; k < dstCols; k++)
                    {
                        Unsafe.Add(ref dstRef, dstRow + k) = Unsafe.Add(ref srcRef, srcRow + _selectedIndices[k]);
                    }
                }
            }
            else
            {
                ref float srcRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(srcSpan));
                ref float dstRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dstSpan));
                for (int i = 0; i < rows; i++)
                {
                    int srcRow = i * srcCols;
                    int dstRow = i * dstCols;
                    for (int k = 0; k < dstCols; k++)
                    {
                        Unsafe.Add(ref dstRef, dstRow + k) = Unsafe.Add(ref srcRef, srcRow + _selectedIndices[k]);
                    }
                }
            }

            return result;
        }

        return PreprocessingTensorOps.SelectColumns(data, _selectedIndices);
    }

    /// <inheritdoc />
    protected override Matrix<T> InverseTransformCore(Matrix<T> data)
    {
        throw new NotSupportedException("QuantileDispersionSelector does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("QuantileDispersionSelector has not been fitted.");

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
