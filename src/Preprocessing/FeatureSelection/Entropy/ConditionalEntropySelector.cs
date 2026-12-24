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
/// Conditional Entropy based Feature Selection.
/// </summary>
/// <remarks>
/// <para>
/// Selects features based on their ability to reduce uncertainty about the target,
/// measured by conditional entropy H(Y|X).
/// </para>
/// <para><b>For Beginners:</b> Conditional entropy measures how much uncertainty
/// remains about the target after knowing a feature's value. Features that reduce
/// uncertainty the most (lower conditional entropy) are most informative.
/// </para>
/// </remarks>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class ConditionalEntropySelector<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, ISupervisedFeatureSelector<T>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;
    private readonly int _nBins;

    private Vector<T>? _entropyReductions;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    /// <inheritdoc />
    public int NFeaturesToSelect => _nFeaturesToSelect;
    public int NBins => _nBins;
    public Vector<T>? EntropyReductions => _entropyReductions;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public ConditionalEntropySelector(
        int nFeaturesToSelect = 10,
        int nBins = 10,
        int[]? columnIndices = null)
        : base(columnIndices)
    {
        if (nFeaturesToSelect < 1)
            throw new ArgumentException("Number of features must be at least 1.", nameof(nFeaturesToSelect));

        _nFeaturesToSelect = nFeaturesToSelect;
        _nBins = nBins;
    }

    /// <inheritdoc />
    protected override void FitCore(Matrix<T> data)
    {
        throw new InvalidOperationException(
            "ConditionalEntropySelector requires target values. Use Fit(Matrix<T> data, Vector<T> target) instead.");
    }

    /// <inheritdoc />
    public void Fit(Matrix<T> data, Vector<T> target)
    {
        if (data.Rows != target.Length)
            throw new ArgumentException("Target length must match rows in data.");

        _nInputFeatures = data.Columns;
        int n = data.Rows;
        int p = data.Columns;

        if (n > 0 && p > 0 && _nBins > 0 &&
            Engine.GetType() == typeof(CpuEngine) &&
            !GraphMode.IsActive &&
            GradientTape<T>.Current is null &&
            (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            FitDirectCpu(data, target, n, p);
            return;
        }

        var engine = Engine;
        // Counts, probabilities and entropies are taken in double and only the entropy reductions cast to T: a Half
        // row count past 65504 is infinite, which made every joint probability 0 and H(Y|X) 0 for every feature
        double count = n;

        // Discretize target and features: bin = min(bins - 1, trunc((v - min) / range * bins)), 0 when constant
        var yBins = FeatureScoringTensorOps.RangeBinOneHot(
            engine.Reshape(Tensor<T>.FromVector(target), new[] { n, 1 }), _nBins, _nBins).Cast<double>();
        var xBins = FeatureScoringTensorOps.RangeBinOneHot(Tensor<T>.FromMatrix(data), _nBins, _nBins).Cast<double>();

        // Compute H(Y)
        double hY = engine.TensorSum(FeatureScoringTensorOps.EntropyBits(
            FeatureScoringTensorOps.BinCounts(yBins, _nBins), n));

        // Compute H(Y|X) = -sum p(x, y) log2 p(y | x) over the non-empty joint cells
        var joint = FeatureScoringTensorOps.JointBinCounts(xBins, yBins, _nBins);
        var cellShape = new[] { p, _nBins, _nBins };
        var xCounts = engine.TensorBroadcastTo(engine.Reshape(
            FeatureScoringTensorOps.BinCounts(xBins, _nBins), new[] { p, _nBins, 1 }), cellShape);
        var occupied = engine.TensorGreaterThan(joint, 0.0);
        var safeXCounts = engine.TensorWhere(occupied, xCounts, PreprocessingTensorOps.Filled(cellShape, 1.0));
        var conditional = engine.TensorDivide(joint, safeXCounts);
        var safeConditional = engine.TensorWhere(occupied, conditional, PreprocessingTensorOps.Filled(cellShape, 1.0));
        var terms = engine.TensorMultiply(engine.TensorDivideScalar(joint, count), engine.TensorLog(safeConditional));
        var hYGivenX = engine.TensorDivideScalar(engine.TensorNegate(engine.ReduceSum(terms, new[] { 1, 2 }, false)),
            Math.Log(2));

        // Information gain: I(Y;X) = H(Y) - H(Y|X)
        var entropyReductions = engine.TensorAddScalar(engine.TensorNegate(hYGivenX), hY).Cast<T>();
        _entropyReductions = entropyReductions.ToVector();

        int numToSelect = Math.Min(_nFeaturesToSelect, p);
        _selectedIndices = PreprocessingTensorOps.TopKIndicesSorted(entropyReductions, numToSelect);

        IsFitted = true;
    }

    private void FitDirectCpu(Matrix<T> data, Vector<T> target, int n, int p)
    {
        bool isDouble = typeof(T) == typeof(double);
        int bins = _nBins;
        double invN = 1.0 / n;
        double invLn2 = 1.0 / Math.Log(2.0);

        var dataSpan = data.AsSpan();
        var targetSpan = target.AsSpan();
        ref double dData = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dataSpan));
        ref float fData = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dataSpan));
        ref double dTarget = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(targetSpan));
        ref float fTarget = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(targetSpan));

        int[] yBin = ArrayPool<int>.Shared.Rent(n);
        int[] yCounts = ArrayPool<int>.Shared.Rent(bins);
        int[] xCounts = ArrayPool<int>.Shared.Rent(bins);
        int[] joint = ArrayPool<int>.Shared.Rent(bins * bins);
        double[] scores = ArrayPool<double>.Shared.Rent(p);

        try
        {
            Array.Clear(yCounts, 0, bins);

            // Bin target: min(bins - 1, trunc((v - min) / range * bins))
            double tMin = isDouble ? dTarget : fTarget;
            double tMax = tMin;
            for (int i = 1; i < n; i++)
            {
                double v = isDouble ? Unsafe.Add(ref dTarget, i) : Unsafe.Add(ref fTarget, i);
                if (v < tMin) tMin = v;
                if (v > tMax) tMax = v;
            }
            double tRange = tMax - tMin;
            if (!(isDouble ? tRange > 1e-10 : (float)tRange > 1e-10f))
            {
                Array.Clear(yBin, 0, n);
                yCounts[0] = n;
            }
            else if (isDouble)
            {
                for (int i = 0; i < n; i++)
                {
                    double v = Unsafe.Add(ref dTarget, i);
                    int b = (int)Math.Truncate(((v - tMin) / tRange) * bins);
                    if (b < 0) b = 0;
                    else if (b >= bins) b = bins - 1;
                    yBin[i] = b;
                    yCounts[b]++;
                }
            }
            else
            {
                float ftMin = (float)tMin;
                float ftRange = (float)tRange;
                float fBins = bins;
                for (int i = 0; i < n; i++)
                {
                    float v = Unsafe.Add(ref fTarget, i);
                    int b = (int)Math.Truncate(((v - ftMin) / ftRange) * fBins);
                    if (b < 0) b = 0;
                    else if (b >= bins) b = bins - 1;
                    yBin[i] = b;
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
                    hY -= prob * Math.Log(prob) * invLn2;
                }
            }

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
                    // Constant column: H(Y|X) == H(Y) => reduction == 0
                    scores[j] = 0.0;
                    continue;
                }

                Array.Clear(xCounts, 0, bins);
                Array.Clear(joint, 0, bins * bins);

                if (isDouble)
                {
                    for (int i = 0; i < n; i++)
                    {
                        double v = Unsafe.Add(ref dData, i * p + j);
                        int bx = (int)Math.Truncate(((v - cMin) / cRange) * bins);
                        if (bx < 0) bx = 0;
                        else if (bx >= bins) bx = bins - 1;
                        xCounts[bx]++;
                        joint[bx * bins + yBin[i]]++;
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
                        int bx = (int)Math.Truncate(((v - fcMin) / fcRange) * fBins);
                        if (bx < 0) bx = 0;
                        else if (bx >= bins) bx = bins - 1;
                        xCounts[bx]++;
                        joint[bx * bins + yBin[i]]++;
                    }
                }

                double hYGivenX = 0.0;
                for (int bx = 0; bx < bins; bx++)
                {
                    int xc = xCounts[bx];
                    if (xc == 0) continue;
                    double invXc = 1.0 / xc;
                    int rowOff = bx * bins;
                    for (int by = 0; by < bins; by++)
                    {
                        int jc = joint[rowOff + by];
                        if (jc > 0)
                            hYGivenX -= (jc * invN) * Math.Log(jc * invXc);
                    }
                }
                hYGivenX *= invLn2;

                scores[j] = hY - hYGivenX;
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
            _entropyReductions = scoreVec;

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
            ArrayPool<int>.Shared.Return(yBin);
            ArrayPool<int>.Shared.Return(yCounts);
            ArrayPool<int>.Shared.Return(xCounts);
            ArrayPool<int>.Shared.Return(joint);
            ArrayPool<double>.Shared.Return(scores);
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
            throw new InvalidOperationException("ConditionalEntropySelector has not been fitted.");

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
        throw new NotSupportedException("ConditionalEntropySelector does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("ConditionalEntropySelector has not been fitted.");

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
