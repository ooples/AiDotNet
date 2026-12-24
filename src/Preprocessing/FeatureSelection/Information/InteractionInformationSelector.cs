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
/// Interaction Information-based Feature Selection.
/// </summary>
/// <remarks>
/// <para>
/// Selects features based on their interaction information with the target,
/// capturing synergistic and redundant relationships between feature pairs.
/// </para>
/// <para><b>For Beginners:</b> Interaction information measures whether two
/// features together tell us more (synergy) or less (redundancy) about the
/// target than we'd expect from their individual contributions. This helps
/// find features that work well together.
/// </para>
/// </remarks>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class InteractionInformationSelector<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, ISupervisedFeatureSelector<T>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;
    private readonly int _nBins;

    private Vector<T>? _interactionScores;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    /// <inheritdoc />
    public int NFeaturesToSelect => _nFeaturesToSelect;
    public Vector<T>? InteractionScores => _interactionScores;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public InteractionInformationSelector(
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
            "InteractionInformationSelector requires target values. Use Fit(Matrix<T> data, Vector<T> target) instead.");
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

        var engine = Engine;

        // Discretize all features and target
        var xBins = FeatureSelectionInformationOps.EqualWidthBins(Tensor<T>.FromMatrix(data), _nBins);
        var yBins = FeatureSelectionInformationOps.EqualWidthBins(target, _nBins);

        // Compute individual mutual information I(X_j;Y) in bits
        var mi = FeatureSelectionInformationOps.ToBits(FeatureSelectionInformationOps.MutualInformation(
            FeatureSelectionInformationOps.JointCounts<T>(xBins, _nBins, yBins, _nBins), n));

        // Joint mutual information I(X_j,X_k;Y) for every pair, one row of partners per feature
        var jointRows = new Tensor<T>[p];
        for (int j = 0; j < p; j++)
        {
            var pairs = FeatureSelectionInformationOps.Combine(engine.TensorSlice(xBins, new[] { 0, j }, new[] { n, 1 }), xBins, _nBins);
            jointRows[j] = FeatureSelectionInformationOps.ToBits(FeatureSelectionInformationOps.MutualInformation(
                FeatureSelectionInformationOps.JointCounts<T>(pairs, _nBins * _nBins, yBins, _nBins), n));
        }

        // I(X;Y;Z) = I(X;Y) + I(Z;Y) - I(X,Z;Y); each feature adds its average |interaction| with the others
        var scores = mi;
        if (p > 1)
        {
            var joint = engine.TensorStack(jointRows, 0);
            var interaction = engine.TensorAbs(engine.TensorSubtract(
                engine.TensorAdd(
                    engine.TensorBroadcastTo(engine.Reshape(mi, new[] { p, 1 }), new[] { p, p }),
                    engine.TensorBroadcastTo(engine.Reshape(mi, new[] { 1, p }), new[] { p, p })),
                joint));
            var offDiagonal = PreprocessingTensorOps.OneMinus(engine.TensorEye<T>(p));
            var total = engine.ReduceSum(engine.TensorMultiply(interaction, offDiagonal), new[] { 1 }, false);
            scores = engine.TensorAdd(mi, engine.TensorDivideScalar(total, FeatureSelectionTensorOps.Count<T>(p - 1)));
        }

        _interactionScores = scores.ToVector();

        int numToSelect = Math.Min(_nFeaturesToSelect, p);
        _selectedIndices = PreprocessingTensorOps.TopKIndicesSorted(scores, numToSelect);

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

        int bins = _nBins;
        if (p <= 0 || bins <= 0 || (long)bins * bins * bins > 65536)
        {
            return false;
        }

        int binsSq = bins * bins;
        int binsCube = binsSq * bins;
        var scoresVec = new Vector<T>(p);
        var scoresArr = scoresVec.AsWritableSpan();
        var dataSpan = data.AsSpan();
        var targetSpan = target.AsSpan();

        int[] yBins = ArrayPool<int>.Shared.Rent(n);
        int[] yCounts = ArrayPool<int>.Shared.Rent(bins);
        int[] xBins = ArrayPool<int>.Shared.Rent(p * n);
        int[] xCounts = ArrayPool<int>.Shared.Rent(bins);
        int[] joint2 = ArrayPool<int>.Shared.Rent(binsSq);
        int[] pairCounts = ArrayPool<int>.Shared.Rent(binsSq);
        int[] joint3 = ArrayPool<int>.Shared.Rent(binsCube);
        double[] mi = ArrayPool<double>.Shared.Rent(p);
        double[] interSum = ArrayPool<double>.Shared.Rent(p);
        double invN = 1.0 / n;
        double invLn2 = 1.0 / Math.Log(2.0);

        try
        {
            Array.Clear(yCounts, 0, bins);
            Array.Clear(interSum, 0, p);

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
                    yCounts[b]++;
                }

                ref double dRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dataSpan));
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
                    Array.Clear(joint2, 0, binsSq);
                    int xBase = j * n;

                    for (int i = 0; i < n; i++)
                    {
                        int fb = (int)Math.Floor(((Unsafe.Add(ref dRef, i * p + j) - fMin) / fRange) * bins);
                        if (fb < 0) fb = 0;
                        else if (fb >= bins) fb = bins - 1;
                        xBins[xBase + i] = fb;
                        xCounts[fb]++;
                        joint2[fb * bins + yBins[i]]++;
                    }

                    mi[j] = ComputeMiBits(joint2, xCounts, bins, yCounts, bins, invN, invLn2);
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
                    yCounts[b]++;
                }

                ref float dRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dataSpan));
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
                    Array.Clear(joint2, 0, binsSq);
                    int xBase = j * n;

                    for (int i = 0; i < n; i++)
                    {
                        int fb = (int)Math.Floor(((Unsafe.Add(ref dRef, i * p + j) - fMin) / fRange) * bins);
                        if (fb < 0) fb = 0;
                        else if (fb >= bins) fb = bins - 1;
                        xBins[xBase + i] = fb;
                        xCounts[fb]++;
                        joint2[fb * bins + yBins[i]]++;
                    }

                    mi[j] = ComputeMiBits(joint2, xCounts, bins, yCounts, bins, invN, invLn2);
                }
            }

            // Symmetric pairwise joint MI I(X_j, X_k; Y) for j < k
            if (p > 1)
            {
                for (int j = 0; j < p - 1; j++)
                {
                    int jBase = j * n;
                    double miJ = mi[j];
                    for (int k = j + 1; k < p; k++)
                    {
                        int kBase = k * n;
                        Array.Clear(pairCounts, 0, binsSq);
                        Array.Clear(joint3, 0, binsCube);

                        for (int i = 0; i < n; i++)
                        {
                            int pairBin = xBins[jBase + i] * bins + xBins[kBase + i];
                            pairCounts[pairBin]++;
                            joint3[pairBin * bins + yBins[i]]++;
                        }

                        double jointMi = ComputeMiBits(joint3, pairCounts, binsSq, yCounts, bins, invN, invLn2);
                        double absInter = Math.Abs(miJ + mi[k] - jointMi);
                        interSum[j] += absInter;
                        interSum[k] += absInter;
                    }
                }
            }

            double invPm1 = p > 1 ? 1.0 / (p - 1) : 0.0;
            if (isDouble)
            {
                ref double sRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(scoresArr));
                for (int j = 0; j < p; j++)
                {
                    Unsafe.Add(ref sRef, j) = p > 1 ? mi[j] + interSum[j] * invPm1 : mi[j];
                }
            }
            else
            {
                ref float sRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(scoresArr));
                for (int j = 0; j < p; j++)
                {
                    Unsafe.Add(ref sRef, j) = (float)(p > 1 ? mi[j] + interSum[j] * invPm1 : mi[j]);
                }
            }
        }
        finally
        {
            ArrayPool<int>.Shared.Return(yBins);
            ArrayPool<int>.Shared.Return(yCounts);
            ArrayPool<int>.Shared.Return(xBins);
            ArrayPool<int>.Shared.Return(xCounts);
            ArrayPool<int>.Shared.Return(joint2);
            ArrayPool<int>.Shared.Return(pairCounts);
            ArrayPool<int>.Shared.Return(joint3);
            ArrayPool<double>.Shared.Return(mi);
            ArrayPool<double>.Shared.Return(interSum);
        }

        _interactionScores = scoresVec;
        _selectedIndices = SelectTopKDirect(scoresVec, Math.Min(_nFeaturesToSelect, p));
        return true;
    }

    private static double ComputeMiBits(
        int[] joint,
        int[] aCounts,
        int aCard,
        int[] bCounts,
        int bCard,
        double invN,
        double invLn2)
    {
        double sum = 0.0;
        for (int a = 0; a < aCard; a++)
        {
            int ca = aCounts[a];
            if (ca == 0) continue;
            double pa = ca * invN;
            int rowOffset = a * bCard;
            for (int b = 0; b < bCard; b++)
            {
                int cab = joint[rowOffset + b];
                if (cab > 0)
                {
                    double pab = cab * invN;
                    double pb = bCounts[b] * invN;
                    sum += pab * Math.Log(pab / (pa * pb));
                }
            }
        }

        return sum * invLn2;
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
            throw new InvalidOperationException("InteractionInformationSelector has not been fitted.");

        if (Engine.GetType() == typeof(CpuEngine) && !GraphMode.IsActive && GradientTape<T>.Current is null &&
            (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            int rows = data.Rows;
            int srcCols = data.Columns;
            int dstCols = _selectedIndices.Length;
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
        throw new NotSupportedException("InteractionInformationSelector does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("InteractionInformationSelector has not been fitted.");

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
