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
using AiDotNet.Preprocessing.FeatureSelection.Helpers;

namespace AiDotNet.Preprocessing.FeatureSelection.Information;

/// <summary>
/// Conditional Entropy-based Feature Selection.
/// </summary>
/// <remarks>
/// <para>
/// Selects features that minimize the conditional entropy of the target
/// given the feature, maximizing the information about the target.
/// </para>
/// <para><b>For Beginners:</b> Conditional entropy measures the uncertainty
/// remaining about the target after knowing a feature's value. Features that
/// reduce uncertainty the most (lower conditional entropy) are more useful.
/// </para>
/// </remarks>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class ConditionalEntropySelector<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, ISupervisedFeatureSelector<T>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;
    private readonly int _nBins;

    private Vector<T>? _conditionalEntropies;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    /// <inheritdoc />
    public int NFeaturesToSelect => _nFeaturesToSelect;
    public Vector<T>? ConditionalEntropies => _conditionalEntropies;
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
        if (n == 0)
            throw new InvalidOperationException("Sequence contains no elements");

        if (TryFitDirectCpu(data, target, n, p))
        {
            IsFitted = true;
            return;
        }

        // Discretize every feature and the target into equal-width bins
        var xBins = FeatureSelectionInformationOps.EqualWidthBins(Tensor<T>.FromMatrix(data), _nBins);
        var yBins = FeatureSelectionInformationOps.EqualWidthBins(target, _nBins);

        // H(Y|X) = sum over x of P(x) * H(Y|X=x), in bits
        var counts = FeatureSelectionInformationOps.JointCounts<T>(xBins, _nBins, yBins, _nBins);
        var entropies = FeatureSelectionInformationOps.ToBits(FeatureSelectionInformationOps.ConditionalEntropy(counts, n));
        _conditionalEntropies = entropies.ToVector();

        int numToSelect = Math.Min(_nFeaturesToSelect, p);
        // Select features with LOWEST conditional entropy (most information)
        _selectedIndices = PreprocessingTensorOps.BottomKIndicesSorted(entropies, numToSelect);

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

        if (p <= 0 || _nBins <= 0)
        {
            return false;
        }

        int bins = _nBins;
        int binsSq = bins * bins;
        var scoresVec = new Vector<T>(p);
        var scoresArr = scoresVec.AsWritableSpan();
        var dataSpan = data.AsSpan();
        var targetSpan = target.AsSpan();

        int[] yBins = ArrayPool<int>.Shared.Rent(n);
        int[] xCounts = ArrayPool<int>.Shared.Rent(bins);
        int[] jointCounts = ArrayPool<int>.Shared.Rent(binsSq);
        double invN = 1.0 / n;
        double invLn2 = 1.0 / Math.Log(2.0);

        try
        {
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

                double tRange = (tMax - tMin) + 1e-10;
                for (int i = 0; i < n; i++)
                {
                    int b = (int)Math.Floor(((Unsafe.Add(ref tRef, i) - tMin) / tRange) * bins);
                    if (b < 0) b = 0;
                    else if (b >= bins) b = bins - 1;
                    yBins[i] = b;
                }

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

                    double fRange = (fMax - fMin) + 1e-10;
                    Array.Clear(xCounts, 0, bins);
                    Array.Clear(jointCounts, 0, binsSq);

                    for (int i = 0; i < n; i++)
                    {
                        int fb = (int)Math.Floor(((Unsafe.Add(ref dRef, i * p + j) - fMin) / fRange) * bins);
                        if (fb < 0) fb = 0;
                        else if (fb >= bins) fb = bins - 1;
                        xCounts[fb]++;
                        jointCounts[fb * bins + yBins[i]]++;
                    }

                    double ce = 0.0;
                    for (int a = 0; a < bins; a++)
                    {
                        int ca = xCounts[a];
                        if (ca == 0) continue;
                        double pa = ca * invN;
                        double invCa = 1.0 / ca;
                        int rowOffset = a * bins;
                        double condH = 0.0;
                        for (int b = 0; b < bins; b++)
                        {
                            int cab = jointCounts[rowOffset + b];
                            if (cab > 0)
                            {
                                double pba = cab * invCa;
                                condH -= pba * Math.Log(pba);
                            }
                        }

                        ce += pa * condH;
                    }

                    Unsafe.Add(ref sRef, j) = ce * invLn2;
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

                float tRange = (tMax - tMin) + 1e-10f;
                for (int i = 0; i < n; i++)
                {
                    int b = (int)Math.Floor(((Unsafe.Add(ref tRef, i) - tMin) / tRange) * bins);
                    if (b < 0) b = 0;
                    else if (b >= bins) b = bins - 1;
                    yBins[i] = b;
                }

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

                    float fRange = (fMax - fMin) + 1e-10f;
                    Array.Clear(xCounts, 0, bins);
                    Array.Clear(jointCounts, 0, binsSq);

                    for (int i = 0; i < n; i++)
                    {
                        int fb = (int)Math.Floor(((Unsafe.Add(ref dRef, i * p + j) - fMin) / fRange) * bins);
                        if (fb < 0) fb = 0;
                        else if (fb >= bins) fb = bins - 1;
                        xCounts[fb]++;
                        jointCounts[fb * bins + yBins[i]]++;
                    }

                    double ce = 0.0;
                    for (int a = 0; a < bins; a++)
                    {
                        int ca = xCounts[a];
                        if (ca == 0) continue;
                        double pa = ca * invN;
                        double invCa = 1.0 / ca;
                        int rowOffset = a * bins;
                        double condH = 0.0;
                        for (int b = 0; b < bins; b++)
                        {
                            int cab = jointCounts[rowOffset + b];
                            if (cab > 0)
                            {
                                double pba = cab * invCa;
                                condH -= pba * Math.Log(pba);
                            }
                        }

                        ce += pa * condH;
                    }

                    Unsafe.Add(ref sRef, j) = (float)(ce * invLn2);
                }
            }
        }
        finally
        {
            ArrayPool<int>.Shared.Return(yBins);
            ArrayPool<int>.Shared.Return(xCounts);
            ArrayPool<int>.Shared.Return(jointCounts);
        }

        _conditionalEntropies = scoresVec;
        _selectedIndices = SelectBottomKDirect(scoresVec, Math.Min(_nFeaturesToSelect, p));
        return true;
    }

    private static int[] SelectBottomKDirect(Vector<T> scores, int k)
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
                int cmp = vals[a].CompareTo(vals[b]);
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
            throw new InvalidOperationException("ConditionalEntropySelector has not been fitted.");

        if (Engine.GetType() == typeof(CpuEngine) && !GraphMode.IsActive && GradientTape<T>.Current is null &&
            (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            int rows = data.Rows;
            int srcCols = data.Columns;
            int dstCols = _selectedIndices.Length;
            if (rows > 0)
            {
                for (int k = 0; k < dstCols; k++)
                {
                    if ((uint)_selectedIndices[k] >= (uint)srcCols)
                        throw new ArgumentOutOfRangeException(nameof(data), $"Column index {_selectedIndices[k]} is out of range [0, {srcCols}).");
                }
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
