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

namespace AiDotNet.Preprocessing.FeatureSelection.Entropy;

/// <summary>
/// Renyi Entropy based Feature Selection.
/// </summary>
/// <remarks>
/// <para>
/// Selects features based on their Renyi entropy, which generalizes Shannon entropy
/// with a tunable parameter alpha.
/// </para>
/// <para><b>For Beginners:</b> Renyi entropy is a family of entropy measures. With
/// alpha=1, it equals Shannon entropy. Different alpha values emphasize different
/// aspects of the distribution - low alpha focuses on rare events, high alpha on
/// common events.
/// </para>
/// </remarks>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class RenyiEntropySelector<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;
    private readonly int _nBins;
    private readonly double _alpha;

    private Vector<T>? _renyiEntropies;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    /// <inheritdoc />
    public int NFeaturesToSelect => _nFeaturesToSelect;
    public int NBins => _nBins;
    public double Alpha => _alpha;
    public Vector<T>? RenyiEntropies => _renyiEntropies;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public RenyiEntropySelector(
        int nFeaturesToSelect = 10,
        int nBins = 10,
        double alpha = 2.0,
        int[]? columnIndices = null)
        : base(columnIndices)
    {
        if (nFeaturesToSelect < 1)
            throw new ArgumentException("Number of features must be at least 1.", nameof(nFeaturesToSelect));
        if (alpha <= 0 || Math.Abs(alpha - 1) < 1e-10)
            throw new ArgumentException("Alpha must be positive and not equal to 1.", nameof(alpha));

        _nFeaturesToSelect = nFeaturesToSelect;
        _nBins = nBins;
        _alpha = alpha;
    }

    /// <inheritdoc />
    protected override void FitCore(Matrix<T> data)
    {
        _nInputFeatures = data.Columns;
        int n = data.Rows;
        int p = data.Columns;

        if (n > 0 && p > 0 && _nBins > 0 &&
            Engine.GetType() == typeof(CpuEngine) &&
            !GraphMode.IsActive &&
            GradientTape<T>.Current is null &&
            (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            FitDirectCpu(data, n, p);
            return;
        }

        var engine = Engine;
        const double floor = 1e-10;

        // Discretize: bin = min(bins - 1, trunc((v - min) / range * bins)), 0 when the column is constant. The
        // probabilities, powers and normalization are in double and only the entropies cast to T: in Half,
        // alpha = 1.0001 rounds to 1 while 1 - alpha stays nonzero, which made every entropy 0.
        var counts = FeatureScoringTensorOps.BinCounts(
            FeatureScoringTensorOps.RangeBinOneHot(Tensor<T>.FromMatrix(data), _nBins, _nBins), _nBins).Cast<double>();
        var probabilities = engine.TensorDivideScalar(counts, (double)n);

        // Compute Renyi entropy: H_alpha(X) = 1/(1-alpha) * log2(sum(p^alpha)) over bins with p above 1e-10
        var shape = new[] { p, _nBins };
        var sumPowAlpha = engine.ReduceSum(engine.TensorWhere(engine.TensorGreaterThan(probabilities, floor),
            engine.TensorPower(probabilities, _alpha), new Tensor<double>(shape)), new[] { 1 }, false);
        var usable = engine.TensorGreaterThan(sumPowAlpha, floor);
        var safeSum = engine.TensorWhere(usable, sumPowAlpha, PreprocessingTensorOps.Filled(new[] { p }, 1.0));
        var renyiEntropies = engine.TensorWhere(usable,
            engine.TensorDivideScalar(engine.TensorLog2(safeSum), 1 - _alpha), new Tensor<double>(new[] { p })).Cast<T>();
        _renyiEntropies = renyiEntropies.ToVector();
        // Select features with highest entropy (most informative)
        int numToSelect = Math.Min(_nFeaturesToSelect, p);
        _selectedIndices = PreprocessingTensorOps.TopKIndicesSorted(renyiEntropies, numToSelect);

        IsFitted = true;
    }

    private void FitDirectCpu(Matrix<T> data, int n, int p)
    {
        bool isDouble = typeof(T) == typeof(double);
        int bins = _nBins;
        double invN = 1.0 / n;
        double invLn2 = 1.0 / Math.Log(2.0);
        double invOneMinusAlpha = 1.0 / (1.0 - _alpha);

        var dataSpan = data.AsSpan();
        ref double dData = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dataSpan));
        ref float fData = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dataSpan));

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

                double cRange = cMax - cMin;
                if (!(isDouble ? cRange > 1e-10 : (float)cRange > 1e-10f))
                {
                    // All samples in bin 0 -> p_0 = 1 => log2(1^alpha) / (1 - alpha) = 0
                    scores[j] = 0.0;
                    continue;
                }

                Array.Clear(counts, 0, bins);
                if (isDouble)
                {
                    for (int i = 0; i < n; i++)
                    {
                        double v = Unsafe.Add(ref dData, i * p + j);
                        int b = (int)Math.Truncate(((v - cMin) / cRange) * bins);
                        if (b < 0) b = 0;
                        else if (b >= bins) b = bins - 1;
                        counts[b]++;
                    }
                }
                else
                {
                    float fcMin = (float)cMin;
                    float fcRange = (float)cRange;
                    float fBins = bins;
                    for (int i = 0; i < n; i++)
                    {
                        float v = Unsafe.Add(ref fData, i * p + j);
                        int b = (int)Math.Truncate(((v - fcMin) / fcRange) * fBins);
                        if (b < 0) b = 0;
                        else if (b >= bins) b = bins - 1;
                        counts[b]++;
                    }
                }

                double sumPowAlpha = 0.0;
                for (int b = 0; b < bins; b++)
                {
                    int cnt = counts[b];
                    if (cnt > 0)
                    {
                        double prob = cnt * invN;
                        if (prob > 1e-10)
                            sumPowAlpha += Math.Pow(prob, _alpha);
                    }
                }

                scores[j] = sumPowAlpha > 1e-10
                    ? (Math.Log(sumPowAlpha) * invLn2) * invOneMinusAlpha
                    : 0.0;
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
                    Unsafe.Add(ref dst, j) = (float)scores[j];
            }
            _renyiEntropies = scoreVec;

            int numToSelect = Math.Min(_nFeaturesToSelect, p);
            int[] order = ArrayPool<int>.Shared.Rent(p);
            try
            {
                for (int j = 0; j < p; j++) order[j] = j;
                Array.Sort(order, 0, p, Comparer<int>.Create((aIdx, bIdx) =>
                {
                    int cmp = isDouble
                        ? scores[bIdx].CompareTo(scores[aIdx])
                        : ((float)scores[bIdx]).CompareTo((float)scores[aIdx]);
                    return cmp != 0 ? cmp : aIdx.CompareTo(bIdx);
                }));
                var selected = new int[numToSelect];
                Array.Copy(order, 0, selected, 0, numToSelect);
                Array.Sort(selected);
                _selectedIndices = selected;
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
            throw new InvalidOperationException("RenyiEntropySelector has not been fitted.");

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
                    throw new ArgumentOutOfRangeException(nameof(data), "A selected column is outside the input matrix.");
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
        throw new NotSupportedException("RenyiEntropySelector does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("RenyiEntropySelector has not been fitted.");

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
