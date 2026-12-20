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
/// Kendall Tau correlation for feature selection based on concordant pairs.
/// </summary>
/// <remarks>
/// <para>
/// Kendall's Tau measures the ordinal association between features and target by
/// comparing pairs of observations. It counts concordant pairs (both values increase
/// or both decrease) versus discordant pairs (one increases while the other decreases).
/// </para>
/// <para><b>For Beginners:</b> Kendall Tau looks at every pair of data points and asks:
/// when the feature goes up, does the target also go up? If most pairs agree (concordant),
/// the correlation is high. Unlike Pearson, it doesn't assume linear relationships and
/// is very robust to outliers. It's especially good for ordinal or ranked data.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type for calculations.</typeparam>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class KendallTau<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, ISupervisedFeatureSelector<T>, IFixedCountFeatureSelector<T>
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

    public KendallTau(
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
            "KendallTau requires target values. Use Fit(Matrix<T> data, Vector<T> target) instead.");
    }

    /// <inheritdoc />
    public void Fit(Matrix<T> data, Vector<T> target)
    {
        if (data.Rows != target.Length)
            throw new ArgumentException("Target length must match rows in data.");

        _nInputFeatures = data.Columns;
        int n = data.Rows;
        int p = data.Columns;

        if (n > 1 && p > 0 &&
            Engine.GetType() == typeof(CpuEngine) &&
            !GraphMode.IsActive &&
            GradientTape<T>.Current is null &&
            (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            FitFastCpu(data, target, n, p);
            IsFitted = true;
            return;
        }

        // pair counts and sign sums run in double, as master did: they pass 2048 (n > 45) in Half, and the 1e-10
        // tie tolerance is 0 in Half, which made no pair tied
        var x = FilterStatisticTensorOps.AsTensor(data).Cast<double>();
        var y = FilterStatisticTensorOps.AsTensor(target).Cast<double>();
        const double tolerance = 1e-10;

        // the n x n pair grid runs one block of rows at a time and is reduced at once, so only a block x n slice is
        // ever held (four full [n, n] grids of double were 3.2 GB at 10000 rows)
        var signSums = new double[p];
        var tieSums = new double[p];
        double yTiedSum = 0;
        foreach (var block in FeatureScoringTensorOps.RowBlocks(Enumerable.Range(0, n).ToArray(), n))
        {
            int start = block[0];
            var (yTied, ySign) = PairSigns(y, start, block.Length, tolerance);
            yTiedSum += Engine.TensorSum(yTied);
            for (int j = 0; j < p; j++)
            {
                var (xTied, xSign) = PairSigns(PreprocessingTensorOps.ColumnVector(x, j), start, block.Length, tolerance);
                signSums[j] += Engine.TensorSum(Engine.TensorMultiply(xSign, ySign));
                tieSums[j] += Engine.TensorSum(xTied);
            }
        }

        double pairs = (double)n * (n - 1) / 2;
        double yTies = (yTiedSum - n) * 0.5;
        var xTies = Engine.TensorMultiplyScalar(Engine.TensorSubtractScalar(new Tensor<double>(tieSums, new[] { p }), (double)n), 0.5);
        var numerator = Engine.TensorMultiplyScalar(new Tensor<double>(signSums, new[] { p }), 0.5);
        var untiedX = Engine.TensorNegate(Engine.TensorSubtractScalar(xTies, pairs));
        var denominator = Engine.TensorMultiplyScalar(Engine.TensorSqrt(untiedX), Math.Sqrt(pairs - yTies));
        var correlations = FilterStatisticTensorOps.GuardedDivide(numerator, denominator, 1e-10, 0.0).Cast<T>();
        _correlations = correlations.ToVector();
        _selectedIndices = FilterStatisticTensorOps.CandidatesOrTopK(
            Engine.TensorAbs(correlations), NumOps.FromDouble(_minCorrelation), Math.Min(_nFeaturesToSelect, p));
        IsFitted = true;
    }

    // For the rows i in [start, start + count) and every k of a 1-D tensor: 1 where |v[k] - v[i]| < tolerance, and
    // the sign of v[k] - v[i] (0 when tied); [count, n].
    private (Tensor<double> Tied, Tensor<double> Sign) PairSigns(Tensor<double> values, int start, int count, double tolerance)
    {
        int n = values.Length;
        var difference = Engine.TensorSubtract(
            FilterStatisticTensorOps.RowBroadcast(values, count),
            FilterStatisticTensorOps.ColumnBroadcast(Engine.TensorNarrow(values, 0, start, count), n));
        var tied = Engine.TensorLessThan(Engine.TensorAbs(difference), tolerance);
        return (tied, Engine.TensorMultiply(Engine.TensorSign(difference), PreprocessingTensorOps.OneMinus(tied)));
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
            throw new InvalidOperationException("KendallTau has not been fitted.");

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
        const double tolerance = 1e-10;
        double[] yVals = ArrayPool<double>.Shared.Rent(n);
        double[] xCol = ArrayPool<double>.Shared.Rent(n);
        double[] corrs = ArrayPool<double>.Shared.Rent(p);
        double[] absCorrs = ArrayPool<double>.Shared.Rent(p);
        sbyte[]? ySigns = n <= 1024 ? ArrayPool<sbyte>.Shared.Rent(n * n) : null;

        try
        {
            var ySpan = target.AsSpan();
            bool isDouble = typeof(T) == typeof(double);
            if (isDouble)
            {
                ref double yRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(ySpan));
                for (int i = 0; i < n; i++) yVals[i] = Unsafe.Add(ref yRef, i);
            }
            else
            {
                ref float yRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(ySpan));
                for (int i = 0; i < n; i++) yVals[i] = Unsafe.Add(ref yRef, i);
            }

            long yTies = 0;
            if (ySigns is not null)
            {
                for (int i = 0; i < n; i++)
                {
                    double yi = yVals[i];
                    int rowOff = i * n;
                    for (int j = i + 1; j < n; j++)
                    {
                        double dy = yVals[j] - yi;
                        if (Math.Abs(dy) < tolerance)
                        {
                            ySigns[rowOff + j] = 0;
                            yTies++;
                        }
                        else
                        {
                            ySigns[rowOff + j] = dy > 0.0 ? (sbyte)1 : (sbyte)-1;
                        }
                    }
                }
            }
            else
            {
                for (int i = 0; i < n; i++)
                {
                    double yi = yVals[i];
                    for (int j = i + 1; j < n; j++)
                    {
                        if (Math.Abs(yVals[j] - yi) < tolerance) yTies++;
                    }
                }
            }

            double pairs = (double)n * (n - 1) * 0.5;
            double sqrtUntiedY = Math.Sqrt(pairs - yTies);
            double minCorr = isDouble ? _minCorrelation : (float)_minCorrelation;
            var dataSpan = data.AsSpan();
            int candCount = 0;

            for (int f = 0; f < p; f++)
            {
                if (isDouble)
                {
                    ref double dRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dataSpan));
                    for (int i = 0; i < n; i++) xCol[i] = Unsafe.Add(ref dRef, i * p + f);
                }
                else
                {
                    ref float dRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dataSpan));
                    for (int i = 0; i < n; i++) xCol[i] = Unsafe.Add(ref dRef, i * p + f);
                }

                long signSum = 0;
                long xTies = 0;
                if (ySigns is not null)
                {
                    for (int i = 0; i < n; i++)
                    {
                        double xi = xCol[i];
                        int rowOff = i * n;
                        for (int j = i + 1; j < n; j++)
                        {
                            double dx = xCol[j] - xi;
                            if (Math.Abs(dx) < tolerance)
                            {
                                xTies++;
                            }
                            else
                            {
                                sbyte ys = ySigns[rowOff + j];
                                if (ys != 0)
                                    signSum += dx > 0.0 ? ys : -ys;
                            }
                        }
                    }
                }
                else
                {
                    for (int i = 0; i < n; i++)
                    {
                        double xi = xCol[i];
                        double yi = yVals[i];
                        for (int j = i + 1; j < n; j++)
                        {
                            double dx = xCol[j] - xi;
                            if (Math.Abs(dx) < tolerance)
                            {
                                xTies++;
                            }
                            else
                            {
                                double dy = yVals[j] - yi;
                                if (Math.Abs(dy) >= tolerance)
                                    signSum += (dx > 0.0) == (dy > 0.0) ? 1 : -1;
                            }
                        }
                    }
                }

                double denom = Math.Sqrt(pairs - xTies) * sqrtUntiedY;
                double tau = denom > 1e-10 ? signSum / denom : 0.0;
                corrs[f] = tau;
                double absTau = isDouble ? Math.Abs(tau) : Math.Abs((float)tau);
                absCorrs[f] = absTau;
                if (absTau >= minCorr) candCount++;
            }

            var cVec = new Vector<T>(p);
            var cSpan = cVec.AsWritableSpan();
            if (isDouble)
            {
                ref double cRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(cSpan));
                for (int f = 0; f < p; f++) Unsafe.Add(ref cRef, f) = corrs[f];
            }
            else
            {
                ref float cRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(cSpan));
                for (int f = 0; f < p; f++) Unsafe.Add(ref cRef, f) = (float)corrs[f];
            }

            _correlations = cVec;
            int k = Math.Min(_nFeaturesToSelect, p);
            if (candCount >= k)
            {
                int[] order = ArrayPool<int>.Shared.Rent(candCount);
                try
                {
                    int idx = 0;
                    for (int f = 0; f < p; f++)
                        if (absCorrs[f] >= minCorr) order[idx++] = f;
                    Array.Sort(order, 0, candCount, Comparer<int>.Create((a, b) =>
                    {
                        int cmp = absCorrs[b].CompareTo(absCorrs[a]);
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
                _selectedIndices = SelectTopKIndicesSorted(absCorrs, p, k);
            }
        }
        finally
        {
            ArrayPool<double>.Shared.Return(yVals);
            ArrayPool<double>.Shared.Return(xCol);
            ArrayPool<double>.Shared.Return(corrs);
            ArrayPool<double>.Shared.Return(absCorrs);
            if (ySigns is not null) ArrayPool<sbyte>.Shared.Return(ySigns);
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
        throw new NotSupportedException("KendallTau does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("KendallTau has not been fitted.");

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
