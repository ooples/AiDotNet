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
/// Symmetric Uncertainty Feature Selection.
/// </summary>
/// <remarks>
/// <para>
/// Symmetric Uncertainty is a normalized version of mutual information that
/// measures the correlation between features and targets. It ranges from 0
/// (no correlation) to 1 (perfect correlation) and is symmetric.
/// </para>
/// <para><b>For Beginners:</b> Think of this as measuring how well knowing
/// one value helps predict another. Unlike regular correlation, it works
/// for any type of relationship (not just linear) and always gives a value
/// between 0 and 1, making it easy to compare different features.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type for calculations.</typeparam>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class SymmetricUncertainty<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, ISupervisedFeatureSelector<T>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;
    private readonly int _nBins;

    private Vector<T>? _uncertaintyScores;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    /// <inheritdoc />
    public int NFeaturesToSelect => _nFeaturesToSelect;
    public Vector<T>? UncertaintyScores => _uncertaintyScores;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public SymmetricUncertainty(
        int nFeaturesToSelect = 10,
        int nBins = 10,
        int[]? columnIndices = null)
        : base(columnIndices)
    {
        if (nFeaturesToSelect < 1)
            throw new ArgumentException("Number of features must be at least 1.", nameof(nFeaturesToSelect));
        if (nBins < 2)
            throw new ArgumentException("Number of bins must be at least 2.", nameof(nBins));

        _nFeaturesToSelect = nFeaturesToSelect;
        _nBins = nBins;
    }

    /// <inheritdoc />
    protected override void FitCore(Matrix<T> data)
    {
        throw new InvalidOperationException(
            "SymmetricUncertainty requires target values. Use Fit(Matrix<T> data, Vector<T> target) instead.");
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

        // the target is binned on the same equal-width grid as the features
        var targetCodes = FeatureScoringTensorOps.RangeBins(
            Engine.Reshape(FilterStatisticTensorOps.AsTensor(target), new[] { target.Length, 1 }), _nBins);
        var info = new DiscreteInformation<T>(
            FeatureScoringTensorOps.RangeBins(FilterStatisticTensorOps.AsTensor(data), _nBins), _nBins,
            Engine.Reshape(FeatureScoringTensorOps.OneHot<T>(targetCodes, _nBins), new[] { target.Length, _nBins }));
        var scores = info.SymmetricUncertainty();
        _uncertaintyScores = scores.ToVector();
        _selectedIndices = PreprocessingTensorOps.TopKIndicesSorted(scores, Math.Min(_nFeaturesToSelect, p));
        IsFitted = true;
    }

    private void FitCpuFast(Matrix<T> data, Vector<T> target, int n, int p)
    {
        int bins = _nBins;
        int binScale = bins - 1;
        bool isDouble = typeof(T) == typeof(double);
        double invN = 1.0 / n;

        int[] yCodes = ArrayPool<int>.Shared.Rent(n);
        int[] yCounts = ArrayPool<int>.Shared.Rent(bins);
        int[] xCounts = ArrayPool<int>.Shared.Rent(bins);
        int[] jointCounts = ArrayPool<int>.Shared.Rent(bins * bins);
        double[] scores = ArrayPool<double>.Shared.Rent(p);
        int[] order = ArrayPool<int>.Shared.Rent(p);

        try
        {
            double yMin = double.PositiveInfinity;
            double yMax = double.NegativeInfinity;
            if (isDouble)
            {
                ref double yRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(target.AsSpan()));
                for (int i = 0; i < n; i++)
                {
                    double v = Unsafe.Add(ref yRef, i);
                    if (v < yMin) yMin = v;
                    if (v > yMax) yMax = v;
                }
            }
            else
            {
                ref float yRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(target.AsSpan()));
                for (int i = 0; i < n; i++)
                {
                    double v = Unsafe.Add(ref yRef, i);
                    if (v < yMin) yMin = v;
                    if (v > yMax) yMax = v;
                }
            }

            double yScale = 1.0;
            double yRange = yMax - yMin;
            if (double.IsInfinity(yRange))
            {
                yScale = 0.5;
                yMin *= yScale;
                yMax *= yScale;
                yRange = yMax - yMin;
            }
            bool yHasRange = yRange > 1e-10;
            Array.Clear(yCounts, 0, bins);
            if (isDouble)
            {
                ref double yRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(target.AsSpan()));
                for (int i = 0; i < n; i++)
                {
                    int b = 0;
                    if (yHasRange)
                    {
                        double pos = (Unsafe.Add(ref yRef, i) * yScale - yMin) / yRange * binScale;
                        b = (int)Math.Truncate(pos);
                        if (b < 0) b = 0;
                        else if (b >= bins) b = binScale;
                    }
                    yCodes[i] = b;
                    yCounts[b]++;
                }
            }
            else
            {
                ref float yRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(target.AsSpan()));
                for (int i = 0; i < n; i++)
                {
                    int b = 0;
                    if (yHasRange)
                    {
                        double pos = (Unsafe.Add(ref yRef, i) * yScale - yMin) / yRange * binScale;
                        b = (int)Math.Truncate(pos);
                        if (b < 0) b = 0;
                        else if (b >= bins) b = binScale;
                    }
                    yCodes[i] = b;
                    yCounts[b]++;
                }
            }

            double hY = 0.0;
            for (int b = 0; b < bins; b++)
            {
                int cnt = yCounts[b];
                if (cnt > 0)
                {
                    double prob = cnt * invN;
                    hY -= prob * Math.Log(prob);
                }
            }

            int bbSize = bins * bins;
            ref T xBase = ref MemoryMarshal.GetReference(data.AsSpan());
            for (int j = 0; j < p; j++)
            {
                double minVal = double.PositiveInfinity;
                double maxVal = double.NegativeInfinity;
                if (isDouble)
                {
                    ref double xRef = ref Unsafe.As<T, double>(ref xBase);
                    for (int i = 0; i < n; i++)
                    {
                        double v = Unsafe.Add(ref xRef, i * p + j);
                        if (v < minVal) minVal = v;
                        if (v > maxVal) maxVal = v;
                    }
                }
                else
                {
                    ref float xRef = ref Unsafe.As<T, float>(ref xBase);
                    for (int i = 0; i < n; i++)
                    {
                        double v = Unsafe.Add(ref xRef, i * p + j);
                        if (v < minVal) minVal = v;
                        if (v > maxVal) maxVal = v;
                    }
                }

                double xScale = 1.0;
                double range = maxVal - minVal;
                if (double.IsInfinity(range))
                {
                    xScale = 0.5;
                    minVal *= xScale;
                    maxVal *= xScale;
                    range = maxVal - minVal;
                }
                bool hasRange = range > 1e-10;
                Array.Clear(xCounts, 0, bins);
                Array.Clear(jointCounts, 0, bbSize);

                if (isDouble)
                {
                    ref double xRef = ref Unsafe.As<T, double>(ref xBase);
                    for (int i = 0; i < n; i++)
                    {
                        int b = 0;
                        if (hasRange)
                        {
                            double pos = (Unsafe.Add(ref xRef, i * p + j) * xScale - minVal) / range * binScale;
                            b = (int)Math.Truncate(pos);
                            if (b < 0) b = 0;
                            else if (b >= bins) b = binScale;
                        }
                        xCounts[b]++;
                        jointCounts[b * bins + yCodes[i]]++;
                    }
                }
                else
                {
                    ref float xRef = ref Unsafe.As<T, float>(ref xBase);
                    for (int i = 0; i < n; i++)
                    {
                        int b = 0;
                        if (hasRange)
                        {
                            double pos = (Unsafe.Add(ref xRef, i * p + j) * xScale - minVal) / range * binScale;
                            b = (int)Math.Truncate(pos);
                            if (b < 0) b = 0;
                            else if (b >= bins) b = binScale;
                        }
                        xCounts[b]++;
                        jointCounts[b * bins + yCodes[i]]++;
                    }
                }

                double hx = 0.0;
                for (int b = 0; b < bins; b++)
                {
                    int cnt = xCounts[b];
                    if (cnt > 0)
                    {
                        double prob = cnt * invN;
                        hx -= prob * Math.Log(prob);
                    }
                }

                double hxy = 0.0;
                for (int idx = 0; idx < bbSize; idx++)
                {
                    int cnt = jointCounts[idx];
                    if (cnt > 0)
                    {
                        double prob = cnt * invN;
                        hxy -= prob * Math.Log(prob);
                    }
                }

                double denom = hx + hY;
                scores[j] = denom > 1e-10 ? (2.0 * (hx + hY - hxy) / denom) : 0.0;
            }

            var scoreVec = new Vector<T>(p);
            if (isDouble)
            {
                ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(scoreVec.AsWritableSpan()));
                for (int j = 0; j < p; j++)
                    Unsafe.Add(ref dst, j) = scores[j];
            }
            else
            {
                ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(scoreVec.AsWritableSpan()));
                for (int j = 0; j < p; j++)
                    Unsafe.Add(ref dst, j) = (float)scores[j];
            }
            _uncertaintyScores = scoreVec;

            int topK = Math.Min(_nFeaturesToSelect, p);
            for (int j = 0; j < p; j++)
                order[j] = j;
            Array.Sort(order, 0, p, Comparer<int>.Create((a, b) =>
            {
                double va = isDouble ? scores[a] : (float)scores[a];
                double vb = isDouble ? scores[b] : (float)scores[b];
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
            ArrayPool<double>.Shared.Return(scores);
            ArrayPool<int>.Shared.Return(jointCounts);
            ArrayPool<int>.Shared.Return(xCounts);
            ArrayPool<int>.Shared.Return(yCounts);
            ArrayPool<int>.Shared.Return(yCodes);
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
            throw new InvalidOperationException("SymmetricUncertainty has not been fitted.");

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
        throw new NotSupportedException("SymmetricUncertainty does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("SymmetricUncertainty has not been fitted.");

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
