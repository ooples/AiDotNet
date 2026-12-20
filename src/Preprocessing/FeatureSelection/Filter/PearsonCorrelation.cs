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
/// Pearson Correlation for feature selection based on linear relationships.
/// </summary>
/// <remarks>
/// <para>
/// Measures the linear relationship between features and target using Pearson's r.
/// Values range from -1 (perfect negative correlation) to +1 (perfect positive correlation).
/// </para>
/// <para><b>For Beginners:</b> Pearson correlation tells you how well a straight line
/// can describe the relationship between a feature and the target. If r is close to 1
/// or -1, the feature moves predictably with the target (up together or opposite).
/// If r is near 0, there's no linear relationship (though there could be a curved one).
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type for calculations.</typeparam>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class PearsonCorrelation<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, ISupervisedFeatureSelector<T>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;
    private readonly double _minCorrelation;

    private Vector<T>? _correlations;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    /// <inheritdoc />
    public int NFeaturesToSelect => _nFeaturesToSelect;
    public Vector<T>? Correlations => _correlations;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public PearsonCorrelation(
        int nFeaturesToSelect = 10,
        double minCorrelation = 0.0,
        int[]? columnIndices = null)
        : base(columnIndices)
    {
        if (nFeaturesToSelect < 1)
            throw new ArgumentException("Number of features must be at least 1.", nameof(nFeaturesToSelect));

        _nFeaturesToSelect = nFeaturesToSelect;
        _minCorrelation = minCorrelation;
    }

    /// <inheritdoc />
    protected override void FitCore(Matrix<T> data)
    {
        throw new InvalidOperationException(
            "PearsonCorrelation requires target values. Use Fit(Matrix<T> data, Vector<T> target) instead.");
    }

    /// <inheritdoc />
    public void Fit(Matrix<T> data, Vector<T> target)
    {
        if (data.Rows != target.Length)
            throw new ArgumentException("Target length must match rows in data.");

        _nInputFeatures = data.Columns;
        int n = data.Rows;
        int p = data.Columns;

        if (n > 0 && p > 0 &&
            Engine.GetType() == typeof(CpuEngine) &&
            !GraphMode.IsActive &&
            GradientTape<T>.Current is null &&
            (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            FitCpuFast(data, target, n, p);
            IsFitted = true;
            return;
        }

        var x = FilterStatisticTensorOps.AsTensor(data);
        var y = FilterStatisticTensorOps.AsTensor(target);
        // r on columns scaled to unit largest deviation: the raw centred sums of squares overflow Half once a
        // deviation passes 256 (r came out 0 or NaN); 0 for a constant column or target
        var correlations = FeatureScoringTensorOps.Correlation(x, y);
        _correlations = correlations.ToVector();
        _selectedIndices = FilterStatisticTensorOps.CandidatesOrTopK(
            Engine.TensorAbs(correlations), NumOps.FromDouble(_minCorrelation), Math.Min(_nFeaturesToSelect, p));
        IsFitted = true;
    }

    private void FitCpuFast(Matrix<T> data, Vector<T> target, int n, int p)
    {
        bool isDouble = typeof(T) == typeof(double);
        double invN = 1.0 / n;

        double[] yCentered = ArrayPool<double>.Shared.Rent(n);
        double[] corrArr = ArrayPool<double>.Shared.Rent(p);
        int[] order = ArrayPool<int>.Shared.Rent(p);

        try
        {
            double yMin = double.PositiveInfinity;
            double yMax = double.NegativeInfinity;
            double ySum = 0.0;
            if (isDouble)
            {
                ref double yRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(target.AsSpan()));
                for (int i = 0; i < n; i++)
                {
                    double v = Unsafe.Add(ref yRef, i);
                    if (v < yMin) yMin = v;
                    if (v > yMax) yMax = v;
                    ySum += v;
                }
                double yMean = ySum * invN;
                for (int i = 0; i < n; i++)
                    yCentered[i] = Unsafe.Add(ref yRef, i) - yMean;
            }
            else
            {
                ref float yRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(target.AsSpan()));
                for (int i = 0; i < n; i++)
                {
                    double v = Unsafe.Add(ref yRef, i);
                    if (v < yMin) yMin = v;
                    if (v > yMax) yMax = v;
                    ySum += v;
                }
                double yMean = ySum * invN;
                for (int i = 0; i < n; i++)
                    yCentered[i] = Unsafe.Add(ref yRef, i) - yMean;
            }

            double yMaxAbs = 0.0;
            for (int i = 0; i < n; i++)
            {
                double ay = Math.Abs(yCentered[i]);
                if (ay > yMaxAbs) yMaxAbs = ay;
            }

            if (yMax == yMin || !(yMaxAbs > 0.0))
            {
                Array.Clear(corrArr, 0, p);
            }
            else
            {
                double syy = 0.0;
                for (int i = 0; i < n; i++)
                {
                    double dy = yCentered[i] / yMaxAbs;
                    yCentered[i] = dy;
                    syy += dy * dy;
                }

                double sqrtSyy = Math.Sqrt(syy);
                ref T xBase = ref MemoryMarshal.GetReference(data.AsSpan());
                for (int j = 0; j < p; j++)
                {
                    double xMin = double.PositiveInfinity;
                    double xMax = double.NegativeInfinity;
                    double xSum = 0.0;
                    if (isDouble)
                    {
                        ref double xRef = ref Unsafe.As<T, double>(ref xBase);
                        for (int i = 0; i < n; i++)
                        {
                            double v = Unsafe.Add(ref xRef, i * p + j);
                            if (v < xMin) xMin = v;
                            if (v > xMax) xMax = v;
                            xSum += v;
                        }
                        if (xMax == xMin)
                        {
                            corrArr[j] = 0.0;
                            continue;
                        }
                        double xMean = xSum * invN;
                        double xMaxAbs = Math.Max(Math.Abs(xMax - xMean), Math.Abs(xMin - xMean));
                        if (!(xMaxAbs > 0.0))
                        {
                            corrArr[j] = 0.0;
                            continue;
                        }
                        double sxx = 0.0;
                        double sxy = 0.0;
                        for (int i = 0; i < n; i++)
                        {
                            double dx = (Unsafe.Add(ref xRef, i * p + j) - xMean) / xMaxAbs;
                            sxx += dx * dx;
                            sxy += dx * yCentered[i];
                        }
                        double denom = Math.Sqrt(sxx) * sqrtSyy;
                        corrArr[j] = denom > 0.0 ? (sxy / denom) : 0.0;
                    }
                    else
                    {
                        ref float xRef = ref Unsafe.As<T, float>(ref xBase);
                        for (int i = 0; i < n; i++)
                        {
                            double v = Unsafe.Add(ref xRef, i * p + j);
                            if (v < xMin) xMin = v;
                            if (v > xMax) xMax = v;
                            xSum += v;
                        }
                        if (xMax == xMin)
                        {
                            corrArr[j] = 0.0;
                            continue;
                        }
                        double xMean = xSum * invN;
                        double xMaxAbs = Math.Max(Math.Abs(xMax - xMean), Math.Abs(xMin - xMean));
                        if (!(xMaxAbs > 0.0))
                        {
                            corrArr[j] = 0.0;
                            continue;
                        }
                        double sxx = 0.0;
                        double sxy = 0.0;
                        for (int i = 0; i < n; i++)
                        {
                            double dx = (Unsafe.Add(ref xRef, i * p + j) - xMean) / xMaxAbs;
                            sxx += dx * dx;
                            sxy += dx * yCentered[i];
                        }
                        double denom = Math.Sqrt(sxx) * sqrtSyy;
                        corrArr[j] = denom > 0.0 ? (sxy / denom) : 0.0;
                    }
                }
            }

            var corrVec = new Vector<T>(p);
            if (isDouble)
            {
                ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(corrVec.AsWritableSpan()));
                for (int j = 0; j < p; j++)
                    Unsafe.Add(ref dst, j) = corrArr[j];
            }
            else
            {
                ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(corrVec.AsWritableSpan()));
                for (int j = 0; j < p; j++)
                    Unsafe.Add(ref dst, j) = (float)corrArr[j];
            }
            _correlations = corrVec;

            int topK = Math.Min(_nFeaturesToSelect, p);
            double minCorr = isDouble ? _minCorrelation : (float)_minCorrelation;
            int candCount = 0;
            for (int j = 0; j < p; j++)
            {
                double absVal = Math.Abs(isDouble ? corrArr[j] : (float)corrArr[j]);
                if (!double.IsNaN(absVal) && absVal >= minCorr)
                    order[candCount++] = j;
            }

            int sortLen;
            if (candCount >= topK)
            {
                sortLen = candCount;
            }
            else
            {
                for (int j = 0; j < p; j++)
                    order[j] = j;
                sortLen = p;
            }

            Array.Sort(order, 0, sortLen, Comparer<int>.Create((a, b) =>
            {
                double va = Math.Abs(isDouble ? corrArr[a] : (float)corrArr[a]);
                double vb = Math.Abs(isDouble ? corrArr[b] : (float)corrArr[b]);
                if (double.IsNaN(va)) return double.IsNaN(vb) ? a.CompareTo(b) : 1;
                if (double.IsNaN(vb)) return -1;
                int cmp = vb.CompareTo(va);
                return cmp != 0 ? cmp : a.CompareTo(b);
            }));

            var selected = new int[topK];
            Array.Copy(order, 0, selected, 0, topK);
            Array.Sort(selected);
            _selectedIndices = selected;
        }
        finally
        {
            ArrayPool<int>.Shared.Return(order);
            ArrayPool<double>.Shared.Return(corrArr);
            ArrayPool<double>.Shared.Return(yCentered);
        }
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
            throw new InvalidOperationException("PearsonCorrelation has not been fitted.");

        if (Engine.GetType() == typeof(CpuEngine) &&
            !GraphMode.IsActive &&
            GradientTape<T>.Current is null &&
            (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            int rows = data.Rows;
            int cols = data.Columns;
            int outCols = _selectedIndices.Length;
            for (int c = 0; c < outCols; c++)
            {
                if ((uint)_selectedIndices[c] >= (uint)cols)
                    throw new ArgumentOutOfRangeException(nameof(data),
                        $"Selected column index {_selectedIndices[c]} is out of range for input with {cols} columns.");
            }
            var result = new Matrix<T>(rows, outCols);
            if (rows > 0 && outCols > 0)
            {
                if (typeof(T) == typeof(double))
                {
                    ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(data.AsSpan()));
                    ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                    for (int r = 0; r < rows; r++)
                    {
                        int srcRow = r * cols;
                        int dstRow = r * outCols;
                        for (int c = 0; c < outCols; c++)
                            Unsafe.Add(ref dst, dstRow + c) = Unsafe.Add(ref src, srcRow + _selectedIndices[c]);
                    }
                }
                else
                {
                    ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(data.AsSpan()));
                    ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                    for (int r = 0; r < rows; r++)
                    {
                        int srcRow = r * cols;
                        int dstRow = r * outCols;
                        for (int c = 0; c < outCols; c++)
                            Unsafe.Add(ref dst, dstRow + c) = Unsafe.Add(ref src, srcRow + _selectedIndices[c]);
                    }
                }
            }
            return result;
        }

        return FilterStatisticTensorOps.SelectColumns(data, _selectedIndices);
    }

    /// <inheritdoc />
    protected override Matrix<T> InverseTransformCore(Matrix<T> data)
    {
        throw new NotSupportedException("PearsonCorrelation does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("PearsonCorrelation has not been fitted.");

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
