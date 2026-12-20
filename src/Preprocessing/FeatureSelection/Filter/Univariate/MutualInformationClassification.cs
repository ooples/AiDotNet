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

namespace AiDotNet.Preprocessing.FeatureSelection.Filter.Univariate;

/// <summary>
/// Mutual Information for classification feature selection.
/// </summary>
/// <remarks>
/// <para>
/// Measures the mutual information between each feature and the target class.
/// Captures any kind of dependency (linear or nonlinear) between features and target.
/// </para>
/// <para><b>For Beginners:</b> Mutual information measures how much knowing a feature
/// tells you about the class. If knowing the feature value significantly reduces
/// uncertainty about the class, the mutual information is high. Unlike correlation,
/// it can capture any type of relationship, not just linear ones.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type for calculations.</typeparam>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class MutualInformationClassification<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, ISupervisedFeatureSelector<T>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;
    private readonly int _nBins;
    private readonly bool _discreteFeatures;

    private Vector<T>? _mutualInfoScores;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    /// <inheritdoc />
    public int NFeaturesToSelect => _nFeaturesToSelect;
    public Vector<T>? MutualInfoScores => _mutualInfoScores;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public MutualInformationClassification(
        int nFeaturesToSelect = 10,
        int nBins = 10,
        bool discreteFeatures = false,
        int[]? columnIndices = null)
        : base(columnIndices)
    {
        if (nFeaturesToSelect < 1)
            throw new ArgumentException("Number of features must be at least 1.", nameof(nFeaturesToSelect));
        if (nBins < 2)
            throw new ArgumentException("Number of bins must be at least 2.", nameof(nBins));

        _nFeaturesToSelect = nFeaturesToSelect;
        _nBins = nBins;
        _discreteFeatures = discreteFeatures;
    }

    /// <inheritdoc />
    protected override void FitCore(Matrix<T> data)
    {
        throw new InvalidOperationException(
            "MutualInformationClassification requires target values. Use Fit(Matrix<T> data, Vector<T> target) instead.");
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

        var x = FilterStatisticTensorOps.AsTensor(data);
        int levels = _nBins;
        var codes = _discreteFeatures
            ? FeatureScoringTensorOps.DistinctValueCodes(x, out levels)
            : FeatureScoringTensorOps.ScaledBins(x, _nBins);
        var scores = Engine.TensorMax(DiscreteInformation<T>.ForTarget(codes, levels, target).Relevance(), NumOps.Zero);
        _mutualInfoScores = scores.ToVector();
        _selectedIndices = PreprocessingTensorOps.TopKIndicesSorted(scores, Math.Min(_nFeaturesToSelect, p));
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
            throw new InvalidOperationException("MutualInformationClassification has not been fitted.");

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
            _mutualInfoScores = new Vector<T>(p);
            int numSel = Math.Min(_nFeaturesToSelect, p);
            var sel = new int[numSel];
            for (int k = 0; k < numSel; k++) sel[k] = k;
            _selectedIndices = sel;
            IsFitted = true;
            return;
        }

        bool isDouble = typeof(T) == typeof(double);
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
        double[] scores = ArrayPool<double>.Shared.Rent(p);
        int[] order = ArrayPool<int>.Shared.Rent(p);
        int bins = _nBins;
        int[] xCounts = ArrayPool<int>.Shared.Rent(Math.Max(bins, _discreteFeatures ? n : bins));
        int[] joint = ArrayPool<int>.Shared.Rent(Math.Max(1, (_discreteFeatures ? n : bins) * classCount));
        try
        {
            Array.Clear(yCounts, 0, classCount);
            for (int i = 0; i < n; i++)
                yCounts[yCodes[i]]++;

            ReadOnlySpan<double> xSpanD = isDouble ? Unsafe.As<Matrix<double>>(data).AsSpan() : default;
            ReadOnlySpan<float> xSpanF = !isDouble ? Unsafe.As<Matrix<float>>(data).AsSpan() : default;
            ref double xRefD = ref (isDouble ? ref MemoryMarshal.GetReference(xSpanD) : ref Unsafe.NullRef<double>());
            ref float xRefF = ref (!isDouble ? ref MemoryMarshal.GetReference(xSpanF) : ref Unsafe.NullRef<float>());

            double invN = 1.0 / n;
            Dictionary<double, int>? valMap = _discreteFeatures ? new Dictionary<double, int>() : null;

            for (int j = 0; j < p; j++)
            {
                order[j] = j;
                int xLevels;
                if (_discreteFeatures && valMap is not null)
                {
                    valMap.Clear();
                    xLevels = 0;
                    for (int i = 0; i < n; i++)
                    {
                        double v = isDouble ? Unsafe.Add(ref xRefD, i * p + j) : Unsafe.Add(ref xRefF, i * p + j);
                        if (!valMap.TryGetValue(v, out int code))
                        {
                            code = xLevels++;
                            valMap[v] = code;
                            xCounts[code] = 0;
                            Array.Clear(joint, code * classCount, classCount);
                        }
                        xCounts[code]++;
                        joint[code * classCount + yCodes[i]]++;
                    }
                }
                else
                {
                    xLevels = bins;
                    double xMin = isDouble ? Unsafe.Add(ref xRefD, j) : Unsafe.Add(ref xRefF, j);
                    double xMax = xMin;
                    for (int i = 1; i < n; i++)
                    {
                        double v = isDouble ? Unsafe.Add(ref xRefD, i * p + j) : Unsafe.Add(ref xRefF, i * p + j);
                        if (v < xMin) xMin = v;
                        if (v > xMax) xMax = v;
                    }

                    Array.Clear(xCounts, 0, bins);
                    Array.Clear(joint, 0, bins * classCount);
                    double xRange = xMax - xMin;
                    bool hasRange = xRange > 1e-10;
                    for (int i = 0; i < n; i++)
                    {
                        double v = isDouble ? Unsafe.Add(ref xRefD, i * p + j) : Unsafe.Add(ref xRefF, i * p + j);
                        int xb = !hasRange ? 0 : (int)Math.Truncate(((v - xMin) / xRange) * bins);
                        if (xb < 0) xb = 0;
                        else if (xb >= bins) xb = bins - 1;
                        xCounts[xb]++;
                        joint[xb * classCount + yCodes[i]]++;
                    }
                }

                double mi = 0.0;
                for (int xb = 0; xb < xLevels; xb++)
                {
                    int xc = xCounts[xb];
                    if (xc == 0) continue;
                    double px = xc * invN;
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
                scores[j] = mi > 0.0 ? mi : 0.0;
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

            Array.Sort(order, 0, p, Comparer<int>.Create((i1, i2) =>
            {
                int cmp = scores[i2].CompareTo(scores[i1]);
                return cmp != 0 ? cmp : i1.CompareTo(i2);
            }));

            int numToSelect = Math.Min(_nFeaturesToSelect, p);
            var selected = new int[numToSelect];
            for (int k = 0; k < numToSelect; k++)
                selected[k] = order[k];
            Array.Sort(selected);

            _mutualInfoScores = scoreVec;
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
                throw new ArgumentOutOfRangeException(nameof(selectedIndices),
                    $"Selected column index {selectedIndices[c]} is out of range for matrix with {p} columns.");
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
        throw new NotSupportedException("MutualInformationClassification does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("MutualInformationClassification has not been fitted.");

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
