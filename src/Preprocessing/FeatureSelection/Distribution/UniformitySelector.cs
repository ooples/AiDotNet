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

namespace AiDotNet.Preprocessing.FeatureSelection.Distribution;

/// <summary>
/// Uniformity based Feature Selection.
/// </summary>
/// <remarks>
/// <para>
/// Selects features based on how uniformly distributed their values are,
/// using entropy as a measure of uniformity.
/// </para>
/// <para><b>For Beginners:</b> A uniform distribution has equal probability for
/// all values in a range. This selector measures how close each feature is to
/// being uniformly distributed. High uniformity means values are evenly spread out,
/// while low uniformity means some values are much more common than others.
/// </para>
/// </remarks>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class UniformitySelector<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;
    private readonly int _nBins;
    private readonly bool _preferUniform;

    private Vector<T>? _uniformityScores;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    /// <inheritdoc />
    public int NFeaturesToSelect => _nFeaturesToSelect;
    public int NBins => _nBins;
    public bool PreferUniform => _preferUniform;
    public Vector<T>? UniformityScores => _uniformityScores;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public UniformitySelector(
        int nFeaturesToSelect = 10,
        int nBins = 20,
        bool preferUniform = true,
        int[]? columnIndices = null)
        : base(columnIndices)
    {
        if (nFeaturesToSelect < 1)
            throw new ArgumentException("Number of features must be at least 1.", nameof(nFeaturesToSelect));
        if (nBins < 2)
            throw new ArgumentException("Number of bins must be at least 2.", nameof(nBins));

        _nFeaturesToSelect = nFeaturesToSelect;
        _nBins = nBins;
        _preferUniform = preferUniform;
    }

    /// <inheritdoc />
    protected override void FitCore(Matrix<T> data)
    {
        _nInputFeatures = data.Columns;
        int n = data.Rows;
        int p = data.Columns;

        if (n > 0 && p > 0 &&
            Engine.GetType() == typeof(CpuEngine) &&
            !GraphMode.IsActive &&
            GradientTape<T>.Current is null &&
            (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            FitDirectCpu(data, n, p);
            return;
        }

        var engine = Engine;
        var X = Tensor<T>.FromMatrix(data);

        // Maximum entropy for uniform distribution with _nBins bins
        double maxEntropy = Math.Log(_nBins) / Math.Log(2);

        // Histogram entropy (bits) of every feature; constant features have zero uniformity
        var binCounts = FeatureScoringTensorOps.RangeBinCounts(X, _nBins, out var constant);
        var entropy = FeatureScoringTensorOps.EntropyBits(binCounts, n);

        // Uniformity score = entropy / max_entropy (normalized)
        var zeros = new Tensor<T>(new[] { p });
        var scores = maxEntropy > 0
            ? engine.TensorWhere(constant, zeros, engine.TensorDivideScalar(entropy, NumOps.FromDouble(maxEntropy)))
            : zeros;
        _uniformityScores = scores.ToVector();

        int numToSelect = Math.Min(_nFeaturesToSelect, p);

        if (_preferUniform)
        {
            // Prefer features with high uniformity
            _selectedIndices = PreprocessingTensorOps.TopKIndicesSorted(scores, numToSelect);
        }
        else
        {
            // Prefer features with low uniformity (more concentrated), among those with positive uniformity
            var positive = new HashSet<int>(PreprocessingTensorOps.MaskPositions(engine.TensorGreaterThan(scores, NumOps.Zero)));
            _selectedIndices = PreprocessingTensorOps.StableOrder(scores, descending: false)
                .Where(j => positive.Contains(j))
                .Take(numToSelect)
                .OrderBy(x => x)
                .ToArray();
        }

        IsFitted = true;
    }

    private void FitDirectCpu(Matrix<T> data, int n, int p)
    {
        bool isDouble = typeof(T) == typeof(double);
        int bins = _nBins;
        var dataSpan = data.AsSpan();
        ref double dData = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dataSpan));
        ref float fData = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dataSpan));

        double maxEntropy = Math.Log(bins) / Math.Log(2.0);
        double invLn2 = 1.0 / Math.Log(2.0);
        double invN = 1.0 / n;
        double binsMinus1 = bins - 1;

        int[] counts = ArrayPool<int>.Shared.Rent(bins);
        double[] scores = ArrayPool<double>.Shared.Rent(p);

        try
        {
            for (int j = 0; j < p; j++)
            {
                double cMin = isDouble ? Unsafe.Add(ref dData, j) : Unsafe.Add(ref fData, j);
                double cMax = cMin;
                for (int i = 1; i < n; i++)
                {
                    double v = isDouble ? Unsafe.Add(ref dData, i * p + j) : Unsafe.Add(ref fData, i * p + j);
                    if (v < cMin) cMin = v;
                    if (v > cMax) cMax = v;
                }

                double range = cMax - cMin;
                if (range < 1e-10 || maxEntropy <= 0.0)
                {
                    scores[j] = 0.0;
                    continue;
                }

                Array.Clear(counts, 0, bins);
                if (isDouble)
                {
                    for (int i = 0; i < n; i++)
                    {
                        double v = Unsafe.Add(ref dData, i * p + j);
                        int b = (int)Math.Truncate(((v - cMin) / range) * binsMinus1);
                        if (b < 0) b = 0;
                        else if (b >= bins) b = bins - 1;
                        counts[b]++;
                    }
                }
                else
                {
                    float fMin = (float)cMin;
                    float fRange = (float)range;
                    float fBinsMinus1 = (float)binsMinus1;
                    for (int i = 0; i < n; i++)
                    {
                        float v = Unsafe.Add(ref fData, i * p + j);
                        int b = (int)Math.Truncate(((v - fMin) / fRange) * fBinsMinus1);
                        if (b < 0) b = 0;
                        else if (b >= bins) b = bins - 1;
                        counts[b]++;
                    }
                }

                double entropy = 0.0;
                for (int b = 0; b < bins; b++)
                {
                    int cnt = counts[b];
                    if (cnt > 0)
                    {
                        double prob = cnt * invN;
                        entropy -= prob * Math.Log(prob) * invLn2;
                    }
                }
                scores[j] = entropy / maxEntropy;
            }

            var scoreVec = new Vector<T>(p);
            var scoreSpan = scoreVec.AsWritableSpan();
            if (isDouble)
            {
                ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(scoreSpan));
                for (int j = 0; j < p; j++)
                    Unsafe.Add(ref dst, j) = scores[j];
            }
            else
            {
                ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(scoreSpan));
                for (int j = 0; j < p; j++)
                {
                    float f = (float)scores[j];
                    scores[j] = f;
                    Unsafe.Add(ref dst, j) = f;
                }
            }
            _uniformityScores = scoreVec;

            int numToSelect = Math.Min(_nFeaturesToSelect, p);
            int[] order = ArrayPool<int>.Shared.Rent(p);
            try
            {
                if (_preferUniform)
                {
                    for (int j = 0; j < p; j++) order[j] = j;
                    Array.Sort(order, 0, p, Comparer<int>.Create((aIdx, bIdx) =>
                    {
                        int cmp = scores[bIdx].CompareTo(scores[aIdx]);
                        return cmp != 0 ? cmp : aIdx.CompareTo(bIdx);
                    }));
                    var selected = new int[numToSelect];
                    Array.Copy(order, 0, selected, 0, numToSelect);
                    Array.Sort(selected);
                    _selectedIndices = selected;
                }
                else
                {
                    int posCount = 0;
                    for (int j = 0; j < p; j++)
                    {
                        if (scores[j] > 0.0)
                            order[posCount++] = j;
                    }
                    Array.Sort(order, 0, posCount, Comparer<int>.Create((aIdx, bIdx) =>
                    {
                        int cmp = scores[aIdx].CompareTo(scores[bIdx]);
                        return cmp != 0 ? cmp : aIdx.CompareTo(bIdx);
                    }));
                    int take = Math.Min(numToSelect, posCount);
                    var selected = new int[take];
                    Array.Copy(order, 0, selected, 0, take);
                    Array.Sort(selected);
                    _selectedIndices = selected;
                }
            }
            finally
            {
                ArrayPool<int>.Shared.Return(order);
            }

            IsFitted = true;
        }
        finally
        {
            ArrayPool<int>.Shared.Return(counts);
            ArrayPool<double>.Shared.Return(scores);
        }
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
            throw new InvalidOperationException("UniformitySelector has not been fitted.");

        if (Engine.GetType() == typeof(CpuEngine) &&
            !GraphMode.IsActive &&
            GradientTape<T>.Current is null &&
            (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            int n = data.Rows;
            int p = data.Columns;
            int k = _selectedIndices.Length;
            foreach (int index in _selectedIndices)
            {
                if ((uint)index >= (uint)p)
                    throw new ArgumentOutOfRangeException(
                        nameof(data), "A selected column is outside the input matrix.");
            }
            var result = new Matrix<T>(n, k);
            var srcSpan = data.AsSpan();
            var dstSpan = result.AsWritableSpan();
            if (typeof(T) == typeof(double))
            {
                ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(srcSpan));
                ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dstSpan));
                for (int i = 0; i < n; i++)
                {
                    int sRow = i * p;
                    int dRow = i * k;
                    for (int c = 0; c < k; c++)
                        Unsafe.Add(ref dst, dRow + c) = Unsafe.Add(ref src, sRow + _selectedIndices[c]);
                }
            }
            else
            {
                ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(srcSpan));
                ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dstSpan));
                for (int i = 0; i < n; i++)
                {
                    int sRow = i * p;
                    int dRow = i * k;
                    for (int c = 0; c < k; c++)
                        Unsafe.Add(ref dst, dRow + c) = Unsafe.Add(ref src, sRow + _selectedIndices[c]);
                }
            }
            return result;
        }

        return PreprocessingTensorOps.SelectColumns(data, _selectedIndices);
    }

    /// <inheritdoc />
    protected override Matrix<T> InverseTransformCore(Matrix<T> data)
    {
        throw new NotSupportedException("UniformitySelector does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("UniformitySelector has not been fitted.");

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
