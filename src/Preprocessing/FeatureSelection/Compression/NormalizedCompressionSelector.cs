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

namespace AiDotNet.Preprocessing.FeatureSelection.Compression;

/// <summary>
/// Normalized Compression Distance based Feature Selection.
/// </summary>
/// <remarks>
/// <para>
/// Selects features based on their normalized compression distance to the target,
/// approximating Kolmogorov complexity for feature relevance.
/// </para>
/// <para><b>For Beginners:</b> This measures how much "shared information" exists
/// between a feature and the target. Features that compress well together with
/// the target share more mutual information.
/// </para>
/// </remarks>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class NormalizedCompressionSelector<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, ISupervisedFeatureSelector<T>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;
    private readonly int _nBins;

    private Vector<T>? _ncdScores;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    /// <inheritdoc />
    public int NFeaturesToSelect => _nFeaturesToSelect;
    public Vector<T>? NCDScores => _ncdScores;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public NormalizedCompressionSelector(
        int nFeaturesToSelect = 10,
        int nBins = 20,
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
            "NormalizedCompressionSelector requires target values. Use Fit(Matrix<T> data, Vector<T> target) instead.");
    }

    /// <inheritdoc />
    public void Fit(Matrix<T> data, Vector<T> target)
    {
        if (data.Rows != target.Length)
            throw new ArgumentException("Target length must match rows in data.");

        _nInputFeatures = data.Columns;
        int n = data.Rows;
        int p = data.Columns;

        if (TryFitDirectCpu(data, target, n, p))
        {
            IsFitted = true;
            return;
        }

        var engine = Engine;
        var X = Tensor<T>.FromMatrix(data);
        var y = engine.Reshape(Tensor<T>.FromVector(target), new[] { n, 1 });

        // Equal-width histograms of every feature and of the target ((near-)constant ones have entropy 0)
        var oneHotX = PreprocessingTensorOps.EqualWidthBinOneHot(X, _nBins, out var xVarying);
        var oneHotY = PreprocessingTensorOps.EqualWidthBinOneHot(y, _nBins, out var yVaryingMask);
        bool yVarying = PreprocessingTensorOps.CountNonZero(yVaryingMask) > 0;
        var entropyX = engine.TensorMultiply(
            FeatureScoringTensorOps.EntropyBits(FeatureScoringTensorOps.BinCounts(oneHotX, _nBins), n), xVarying);
        var entropyY = yVarying
            ? FeatureScoringTensorOps.EntropyBits(FeatureScoringTensorOps.BinCounts(oneHotY, _nBins), n)
            : new Tensor<T>(new[] { 1 });
        var entropyYRow = engine.TensorBroadcastTo(entropyY, new[] { p });

        // Joint entropy H(X, Y) from the joint histogram; with a constant X it is H(Y), with a constant Y it is H(X)
        Tensor<T> jointEntropy;
        if (yVarying)
        {
            // Counted exactly (a Half matmul of the 0/1 one-hots stops counting at 2048)
            var jointCounts = engine.Reshape(
                FeatureScoringTensorOps.JointBinCounts(oneHotX, oneHotY, _nBins), new[] { p, _nBins * _nBins });
            jointEntropy = engine.TensorWhere(xVarying, FeatureScoringTensorOps.EntropyBits(jointCounts, n), entropyYRow);
        }
        else
        {
            jointEntropy = entropyX;
        }

        // NCD approximation: lower NCD means more similarity
        // We use mutual information instead: higher means more relevant
        var mi = engine.TensorMax(
            engine.TensorSubtract(engine.TensorAdd(entropyX, entropyYRow), jointEntropy), NumOps.Zero);
        _ncdScores = mi.ToVector();

        int numToSelect = Math.Min(_nFeaturesToSelect, p);
        _selectedIndices = PreprocessingTensorOps.TopKIndicesSorted(mi, numToSelect);

        IsFitted = true;
    }

    private bool TryFitDirectCpu(Matrix<T> data, Vector<T> target, int n, int p)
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

        if (n <= 0 || p <= 0 || _nBins <= 0)
        {
            return false;
        }

        int bins = _nBins;
        int binsSq = bins * bins;
        var scoresVec = new Vector<T>(p);
        var scoresArr = scoresVec.AsWritableSpan();
        var dataSpan = data.AsSpan();
        var targetSpan = target.AsSpan();

        int[] targetBins = ArrayPool<int>.Shared.Rent(n);
        int[] targetCounts = ArrayPool<int>.Shared.Rent(bins);
        int[] featCounts = ArrayPool<int>.Shared.Rent(bins);
        int[] jointCounts = ArrayPool<int>.Shared.Rent(binsSq);

        double invN = 1.0 / n;
        double invLn2 = 1.0 / Math.Log(2.0);

        try
        {
            bool yVarying;
            double entropyY = 0.0;
            Array.Clear(targetCounts, 0, bins);

            if (isDouble)
            {
                ref double tRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(targetSpan));
                double tMin = Unsafe.Add(ref tRef, 0);
                double tMax = tMin;
                for (int i = 1; i < n; i++)
                {
                    double tv = Unsafe.Add(ref tRef, i);
                    if (tv < tMin) tMin = tv;
                    if (tv > tMax) tMax = tv;
                }

                double tRange = tMax - tMin;
                yVarying = tRange >= 1e-10;
                if (yVarying)
                {
                    double tWidth = (tRange / bins) + 1e-10;
                    for (int i = 0; i < n; i++)
                    {
                        double tv = Unsafe.Add(ref tRef, i);
                        double scaled = (tv - tMin) / tWidth;
                        if (double.IsNaN(scaled))
                        {
                            targetBins[i] = -1;
                            continue;
                        }

                        int tb = (int)Math.Floor(scaled);
                        if (tb >= bins) tb = bins - 1;
                        if (tb < 0)
                        {
                            targetBins[i] = -1;
                            continue;
                        }

                        targetBins[i] = tb;
                        targetCounts[tb]++;
                    }

                    for (int b = 0; b < bins; b++)
                    {
                        int c = targetCounts[b];
                        if (c > 0)
                        {
                            double prob = c * invN;
                            entropyY -= prob * Math.Log(prob);
                        }
                    }

                    entropyY *= invLn2;
                }
            }
            else
            {
                ref float tRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(targetSpan));
                float tMin = Unsafe.Add(ref tRef, 0);
                float tMax = tMin;
                for (int i = 1; i < n; i++)
                {
                    float tv = Unsafe.Add(ref tRef, i);
                    if (tv < tMin) tMin = tv;
                    if (tv > tMax) tMax = tv;
                }

                float tRange = tMax - tMin;
                yVarying = tRange >= 1e-10f;
                if (yVarying)
                {
                    float tWidth = (tRange / bins) + 1e-10f;
                    for (int i = 0; i < n; i++)
                    {
                        float tv = Unsafe.Add(ref tRef, i);
                        float scaled = (tv - tMin) / tWidth;
                        if (float.IsNaN(scaled))
                        {
                            targetBins[i] = -1;
                            continue;
                        }

                        int tb = (int)Math.Floor(scaled);
                        if (tb >= bins) tb = bins - 1;
                        if (tb < 0)
                        {
                            targetBins[i] = -1;
                            continue;
                        }

                        targetBins[i] = tb;
                        targetCounts[tb]++;
                    }

                    for (int b = 0; b < bins; b++)
                    {
                        int c = targetCounts[b];
                        if (c > 0)
                        {
                            double prob = c * invN;
                            entropyY -= prob * Math.Log(prob);
                        }
                    }

                    entropyY *= invLn2;
                }
            }

            if (!yVarying)
            {
                scoresArr.Clear();
                _ncdScores = scoresVec;
                _selectedIndices = SelectTopKDirect(scoresVec, Math.Min(_nFeaturesToSelect, p));
                return true;
            }

            if (isDouble)
            {
                ref double dRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dataSpan));
                ref double sRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(scoresArr));

                for (int j = 0; j < p; j++)
                {
                    double fMin = Unsafe.Add(ref dRef, j);
                    double fMax = fMin;
                    for (int i = 1; i < n; i++)
                    {
                        double v = Unsafe.Add(ref dRef, i * p + j);
                        if (v < fMin) fMin = v;
                        if (v > fMax) fMax = v;
                    }

                    double fRange = fMax - fMin;
                    if (fRange < 1e-10)
                    {
                        Unsafe.Add(ref sRef, j) = 0.0;
                        continue;
                    }

                    double fWidth = (fRange / bins) + 1e-10;
                    Array.Clear(featCounts, 0, bins);
                    Array.Clear(jointCounts, 0, binsSq);

                    for (int i = 0; i < n; i++)
                    {
                        double v = Unsafe.Add(ref dRef, i * p + j);
                        double scaled = (v - fMin) / fWidth;
                        if (double.IsNaN(scaled)) continue;
                        int fb = (int)Math.Floor(scaled);
                        if (fb >= bins) fb = bins - 1;
                        if (fb < 0) continue;
                        featCounts[fb]++;
                        int tb = targetBins[i];
                        if (tb >= 0)
                        {
                            jointCounts[fb * bins + tb]++;
                        }
                    }

                    double entropyX = 0.0;
                    for (int fb = 0; fb < bins; fb++)
                    {
                        int c = featCounts[fb];
                        if (c > 0)
                        {
                            double prob = c * invN;
                            entropyX -= prob * Math.Log(prob);
                        }
                    }

                    entropyX *= invLn2;

                    double jointEntropy = 0.0;
                    for (int idx = 0; idx < binsSq; idx++)
                    {
                        int c = jointCounts[idx];
                        if (c > 0)
                        {
                            double prob = c * invN;
                            jointEntropy -= prob * Math.Log(prob);
                        }
                    }

                    jointEntropy *= invLn2;
                    double mi = entropyX + entropyY - jointEntropy;
                    Unsafe.Add(ref sRef, j) = mi > 0.0 ? mi : 0.0;
                }
            }
            else
            {
                ref float dRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dataSpan));
                ref float sRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(scoresArr));

                for (int j = 0; j < p; j++)
                {
                    float fMin = Unsafe.Add(ref dRef, j);
                    float fMax = fMin;
                    for (int i = 1; i < n; i++)
                    {
                        float v = Unsafe.Add(ref dRef, i * p + j);
                        if (v < fMin) fMin = v;
                        if (v > fMax) fMax = v;
                    }

                    float fRange = fMax - fMin;
                    if (fRange < 1e-10f)
                    {
                        Unsafe.Add(ref sRef, j) = 0f;
                        continue;
                    }

                    float fWidth = (fRange / bins) + 1e-10f;
                    Array.Clear(featCounts, 0, bins);
                    Array.Clear(jointCounts, 0, binsSq);

                    for (int i = 0; i < n; i++)
                    {
                        float v = Unsafe.Add(ref dRef, i * p + j);
                        float scaled = (v - fMin) / fWidth;
                        if (float.IsNaN(scaled)) continue;
                        int fb = (int)Math.Floor(scaled);
                        if (fb >= bins) fb = bins - 1;
                        if (fb < 0) continue;
                        featCounts[fb]++;
                        int tb = targetBins[i];
                        if (tb >= 0)
                        {
                            jointCounts[fb * bins + tb]++;
                        }
                    }

                    double entropyX = 0.0;
                    for (int fb = 0; fb < bins; fb++)
                    {
                        int c = featCounts[fb];
                        if (c > 0)
                        {
                            double prob = c * invN;
                            entropyX -= prob * Math.Log(prob);
                        }
                    }

                    entropyX *= invLn2;

                    double jointEntropy = 0.0;
                    for (int idx = 0; idx < binsSq; idx++)
                    {
                        int c = jointCounts[idx];
                        if (c > 0)
                        {
                            double prob = c * invN;
                            jointEntropy -= prob * Math.Log(prob);
                        }
                    }

                    jointEntropy *= invLn2;
                    double mi = entropyX + entropyY - jointEntropy;
                    Unsafe.Add(ref sRef, j) = mi > 0.0 ? (float)mi : 0f;
                }
            }
        }
        finally
        {
            ArrayPool<int>.Shared.Return(targetBins);
            ArrayPool<int>.Shared.Return(targetCounts);
            ArrayPool<int>.Shared.Return(featCounts);
            ArrayPool<int>.Shared.Return(jointCounts);
        }

        _ncdScores = scoresVec;
        _selectedIndices = SelectTopKDirect(scoresVec, Math.Min(_nFeaturesToSelect, p));
        return true;
    }

    private static int[] SelectTopKDirect(Vector<T> scores, int k)
    {
        int p = scores.Length;
        if (k <= 0 || p == 0)
        {
            return Array.Empty<int>();
        }

        var idx = ArrayPool<int>.Shared.Rent(p);
        var vals = ArrayPool<double>.Shared.Rent(p);
        try
        {
            var span = scores.AsSpan();
            if (typeof(T) == typeof(double))
            {
                ref double sRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(span));
                for (int i = 0; i < p; i++)
                {
                    idx[i] = i;
                    vals[i] = Unsafe.Add(ref sRef, i);
                }
            }
            else
            {
                ref float sRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(span));
                for (int i = 0; i < p; i++)
                {
                    idx[i] = i;
                    vals[i] = Unsafe.Add(ref sRef, i);
                }
            }

            Array.Sort(idx, 0, p, Comparer<int>.Create((a, b) =>
            {
                int cmp = vals[b].CompareTo(vals[a]);
                return cmp != 0 ? cmp : a.CompareTo(b);
            }));

            var result = new int[k];
            Array.Copy(idx, 0, result, 0, k);
            Array.Sort(result);
            return result;
        }
        finally
        {
            ArrayPool<int>.Shared.Return(idx);
            ArrayPool<double>.Shared.Return(vals);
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
            throw new InvalidOperationException("NormalizedCompressionSelector has not been fitted.");

        if (Engine.GetType() == typeof(CpuEngine) && !GraphMode.IsActive && GradientTape<T>.Current is null &&
            (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            int rows = data.Rows;
            int srcCols = data.Columns;
            int dstCols = _selectedIndices.Length;
            foreach (int index in _selectedIndices)
            {
                if ((uint)index >= (uint)srcCols)
                    throw new ArgumentOutOfRangeException(
                        nameof(data), "A selected column is outside the input matrix.");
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
        throw new NotSupportedException("NormalizedCompressionSelector does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("NormalizedCompressionSelector has not been fitted.");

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
