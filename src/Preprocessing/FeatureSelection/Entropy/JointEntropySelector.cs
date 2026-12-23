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
/// Joint Entropy based Feature Selection.
/// </summary>
/// <remarks>
/// <para>
/// Selects features based on their joint entropy with the target, favoring
/// features that share information with the target.
/// </para>
/// <para><b>For Beginners:</b> Joint entropy measures the total randomness when
/// considering a feature and target together. Lower joint entropy relative to
/// individual entropies indicates the feature and target are related.
/// </para>
/// </remarks>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class JointEntropySelector<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, ISupervisedFeatureSelector<T>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;
    private readonly int _nBins;

    private Vector<T>? _normalizedMutualInfo;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    /// <inheritdoc />
    public int NFeaturesToSelect => _nFeaturesToSelect;
    public int NBins => _nBins;
    public Vector<T>? NormalizedMutualInfo => _normalizedMutualInfo;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public JointEntropySelector(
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
            "JointEntropySelector requires target values. Use Fit(Matrix<T> data, Vector<T> target) instead.");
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

        // Discretize target and features: bin = min(bins - 1, trunc((v - min) / range * bins)), 0 when constant
        var yBins = FeatureScoringTensorOps.RangeBinOneHot(
            engine.Reshape(Tensor<T>.FromVector(target), new[] { n, 1 }), _nBins, _nBins);
        var xBins = FeatureScoringTensorOps.RangeBinOneHot(Tensor<T>.FromMatrix(data), _nBins, _nBins);

        // Compute H(Y), H(X) and the joint entropy H(X,Y) (bits)
        T hY = engine.TensorSum(FeatureScoringTensorOps.EntropyBits(
            FeatureScoringTensorOps.BinCounts(yBins, _nBins), n));
        var hX = FeatureScoringTensorOps.EntropyBits(FeatureScoringTensorOps.BinCounts(xBins, _nBins), n);
        var hXY = FeatureScoringTensorOps.EntropyBits(engine.Reshape(
            FeatureScoringTensorOps.JointBinCounts(xBins, yBins, _nBins), new[] { p, _nBins * _nBins }), n);

        // Mutual information I(X;Y) = H(X) + H(Y) - H(X,Y), normalized by the mean entropy (0 when not above 1e-10)
        var entropySum = engine.TensorAddScalar(hX, hY);
        var mi = engine.TensorSubtract(entropySum, hXY);
        var avgEntropy = engine.TensorDivideScalar(entropySum, NumOps.FromDouble(2));
        var usable = engine.TensorGreaterThan(avgEntropy, PreprocessingTensorOps.Tolerance<T>(1e-10));
        var normalizedMutualInfo = engine.TensorWhere(usable,
            engine.TensorDivide(mi, engine.TensorWhere(usable, avgEntropy, PreprocessingTensorOps.Filled(new[] { p }, NumOps.One))),
            new Tensor<T>(new[] { p }));
        _normalizedMutualInfo = normalizedMutualInfo.ToVector();

        int numToSelect = Math.Min(_nFeaturesToSelect, p);
        _selectedIndices = PreprocessingTensorOps.TopKIndicesSorted(normalizedMutualInfo, numToSelect);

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

            int bins2 = bins * bins;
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
                    scores[j] = 0.0;
                    continue;
                }

                Array.Clear(xCounts, 0, bins);
                Array.Clear(joint, 0, bins2);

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

                double hX = 0.0;
                for (int bx = 0; bx < bins; bx++)
                {
                    int xc = xCounts[bx];
                    if (xc > 0)
                    {
                        double prob = xc * invN;
                        hX -= prob * Math.Log(prob) * invLn2;
                    }
                }

                double hXY = 0.0;
                for (int idx = 0; idx < bins2; idx++)
                {
                    int jc = joint[idx];
                    if (jc > 0)
                    {
                        double prob = jc * invN;
                        hXY -= prob * Math.Log(prob) * invLn2;
                    }
                }

                double entropySum = hX + hY;
                double avgEntropy = 0.5 * entropySum;
                scores[j] = avgEntropy > 1e-10 ? (entropySum - hXY) / avgEntropy : 0.0;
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
            _normalizedMutualInfo = scoreVec;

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
            throw new InvalidOperationException("JointEntropySelector has not been fitted.");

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
        throw new NotSupportedException("JointEntropySelector does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("JointEntropySelector has not been fitted.");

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
