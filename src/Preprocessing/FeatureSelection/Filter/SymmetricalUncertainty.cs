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
/// Symmetrical Uncertainty for feature selection based on normalized mutual information.
/// </summary>
/// <remarks>
/// <para>
/// Symmetrical Uncertainty normalizes mutual information to the range [0, 1] by considering
/// the entropy of both variables. It measures how much knowing one variable reduces
/// uncertainty about the other, symmetrically.
/// </para>
/// <para><b>For Beginners:</b> Mutual information tells you how much one variable reveals
/// about another, but the raw value depends on the variables' complexity. Symmetrical
/// Uncertainty fixes this by scaling the value between 0 and 1, where 0 means no
/// relationship and 1 means perfect predictability in both directions.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type for calculations.</typeparam>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class SymmetricalUncertainty<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, ISupervisedFeatureSelector<T>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;
    private readonly int _nBins;
    private readonly double _minSU;

    private Vector<T>? _suValues;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    /// <inheritdoc />
    public int NFeaturesToSelect => _nFeaturesToSelect;
    public Vector<T>? SUValues => _suValues;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public SymmetricalUncertainty(
        int nFeaturesToSelect = 10,
        int nBins = 10,
        double minSU = 0.0,
        int[]? columnIndices = null)
        : base(columnIndices)
    {
        if (nFeaturesToSelect < 1)
            throw new ArgumentException("Number of features must be at least 1.", nameof(nFeaturesToSelect));

        _nFeaturesToSelect = nFeaturesToSelect;
        _nBins = nBins;
        _minSU = minSU;
    }

    /// <inheritdoc />
    protected override void FitCore(Matrix<T> data)
    {
        throw new InvalidOperationException(
            "SymmetricalUncertainty requires target values. Use Fit(Matrix<T> data, Vector<T> target) instead.");
    }

    /// <inheritdoc />
    public void Fit(Matrix<T> data, Vector<T> target)
    {
        if (data.Rows != target.Length)
            throw new ArgumentException("Target length must match rows in data.");

        _nInputFeatures = data.Columns;
        int p = data.Columns;

        if (Engine.GetType() == typeof(CpuEngine)
            && !GraphMode.IsActive
            && GradientTape<T>.Current is null
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            FitCpuFast(data, target, data.Rows, p);
            return;
        }

        var info = DiscreteInformation<T>.ForTarget(
            FeatureScoringTensorOps.ScaledBins(FilterStatisticTensorOps.AsTensor(data), _nBins), _nBins, target);

        // information gain clipped at 0, as master did
        var gain = Engine.TensorMax(info.Relevance(), NumOps.Zero);
        var scores = FilterStatisticTensorOps.GuardedDivide(
            Engine.TensorMultiplyScalar(gain, NumOps.FromDouble(2)),
            Engine.TensorAddScalar(info.FeatureEntropy(), info.TargetEntropy), 1e-10, NumOps.Zero);
        _suValues = scores.ToVector();
        _selectedIndices = FilterStatisticTensorOps.CandidatesOrTopK(
            scores, NumOps.FromDouble(_minSU), Math.Min(_nFeaturesToSelect, p));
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
            throw new InvalidOperationException("SymmetricalUncertainty has not been fitted.");

        if (Engine.GetType() == typeof(CpuEngine)
            && !GraphMode.IsActive
            && GradientTape<T>.Current is null
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            return SelectColumnsCpuFast(data, _selectedIndices);
        }

        return FilterStatisticTensorOps.SelectColumns(data, _selectedIndices);
    }

    private void FitCpuFast(Matrix<T> data, Vector<T> target, int n, int p)
    {
        if (n == 0 || p == 0)
        {
            _suValues = new Vector<T>(p);
            int numSel = Math.Min(_nFeaturesToSelect, p);
            var sel = new int[numSel];
            for (int k = 0; k < numSel; k++) sel[k] = k;
            _selectedIndices = sel;
            IsFitted = true;
            return;
        }

        bool isDouble = typeof(T) == typeof(double);
        int bins = _nBins;
        int[] yCodes = ArrayPool<int>.Shared.Rent(n);
        var classMap = new Dictionary<double, int>();
        int classCount = 0;

        ReadOnlySpan<double> ySpanD = isDouble ? Unsafe.As<Vector<double>>(target).AsSpan() : default;
        ReadOnlySpan<float> ySpanF = !isDouble ? Unsafe.As<Vector<float>>(target).AsSpan() : default;
        for (int i = 0; i < n; i++)
        {
            double yv = (int)Math.Round(isDouble ? ySpanD[i] : ySpanF[i]);
            if (!classMap.TryGetValue(yv, out int cid))
            {
                cid = classCount++;
                classMap[yv] = cid;
            }
            yCodes[i] = cid;
        }

        int[] yCounts = ArrayPool<int>.Shared.Rent(Math.Max(1, classCount));
        int[] xCounts = ArrayPool<int>.Shared.Rent(bins);
        int[] joint = ArrayPool<int>.Shared.Rent(Math.Max(1, bins * classCount));
        double[] scores = ArrayPool<double>.Shared.Rent(p);
        int[] order = ArrayPool<int>.Shared.Rent(p);
        try
        {
            Array.Clear(yCounts, 0, classCount);
            for (int i = 0; i < n; i++)
                yCounts[yCodes[i]]++;

            double invN = 1.0 / n;
            double hy = 0.0;
            for (int c = 0; c < classCount; c++)
            {
                int yc = yCounts[c];
                if (yc > 0)
                {
                    double py = yc * invN;
                    hy -= py * Math.Log(py);
                }
            }

            ReadOnlySpan<double> xSpanD = isDouble ? Unsafe.As<Matrix<double>>(data).AsSpan() : default;
            ReadOnlySpan<float> xSpanF = !isDouble ? Unsafe.As<Matrix<float>>(data).AsSpan() : default;
            ref double xRefD = ref (isDouble ? ref MemoryMarshal.GetReference(xSpanD) : ref Unsafe.NullRef<double>());
            ref float xRefF = ref (!isDouble ? ref MemoryMarshal.GetReference(xSpanF) : ref Unsafe.NullRef<float>());

            int jointLen = bins * classCount;
            for (int j = 0; j < p; j++)
            {
                order[j] = j;
                double xMin = isDouble ? Unsafe.Add(ref xRefD, j) : Unsafe.Add(ref xRefF, j);
                double xMax = xMin;
                for (int i = 1; i < n; i++)
                {
                    double v = isDouble ? Unsafe.Add(ref xRefD, i * p + j) : Unsafe.Add(ref xRefF, i * p + j);
                    if (v < xMin) xMin = v;
                    if (v > xMax) xMax = v;
                }

                Array.Clear(xCounts, 0, bins);
                Array.Clear(joint, 0, jointLen);
                double xRange = xMax - xMin;
                double xScale = xRange > 1e-10 ? bins / xRange : 0.0;
                for (int i = 0; i < n; i++)
                {
                    double v = isDouble ? Unsafe.Add(ref xRefD, i * p + j) : Unsafe.Add(ref xRefF, i * p + j);
                    int xb = xScale == 0.0 ? 0 : (int)Math.Truncate((v - xMin) * xScale);
                    if (xb < 0) xb = 0;
                    else if (xb >= bins) xb = bins - 1;
                    xCounts[xb]++;
                    joint[xb * classCount + yCodes[i]]++;
                }

                double hx = 0.0;
                double mi = 0.0;
                for (int xb = 0; xb < bins; xb++)
                {
                    int xc = xCounts[xb];
                    if (xc == 0) continue;
                    double px = xc * invN;
                    hx -= px * Math.Log(px);
                    int rowBase = xb * classCount;
                    for (int c = 0; c < classCount; c++)
                    {
                        int jc = joint[rowBase + c];
                        if (jc == 0) continue;
                        double pxy = jc * invN;
                        double py = yCounts[c] * invN;
                        mi += pxy * Math.Log(pxy / (px * py));
                    }
                }

                double gain = mi > 0.0 ? mi : 0.0;
                double denom = hx + hy;
                scores[j] = denom > 1e-10 ? (2.0 * gain) / denom : 0.0;
            }

            var scoreVec = new Vector<T>(p);
            if (isDouble)
            {
                Span<double> dst = Unsafe.As<Vector<double>>(scoreVec).AsWritableSpan();
                for (int j = 0; j < p; j++) dst[j] = scores[j];
            }
            else
            {
                Span<float> dst = Unsafe.As<Vector<float>>(scoreVec).AsWritableSpan();
                for (int j = 0; j < p; j++) dst[j] = (float)scores[j];
            }

            // Match FilterStatisticTensorOps.CandidatesOrTopK(scores, _minSU, Math.Min(_nFeaturesToSelect, p))
            int limit = Math.Min(_nFeaturesToSelect, p);
            int candCount = 0;
            for (int j = 0; j < p; j++)
            {
                if (scores[j] >= _minSU)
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

            _suValues = scoreVec;
            _selectedIndices = selected;
            IsFitted = true;
        }
        finally
        {
            ArrayPool<int>.Shared.Return(yCodes);
            ArrayPool<int>.Shared.Return(yCounts);
            ArrayPool<int>.Shared.Return(xCounts);
            ArrayPool<int>.Shared.Return(joint);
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
        throw new NotSupportedException("SymmetricalUncertainty does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("SymmetricalUncertainty has not been fitted.");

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
