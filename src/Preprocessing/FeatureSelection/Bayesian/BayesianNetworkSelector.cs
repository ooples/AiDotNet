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

namespace AiDotNet.Preprocessing.FeatureSelection.Bayesian;

/// <summary>
/// Bayesian Network structure-based Feature Selection.
/// </summary>
/// <remarks>
/// <para>
/// Selects features based on their connections in a learned Bayesian network
/// structure, identifying features directly connected to the target.
/// </para>
/// <para><b>For Beginners:</b> A Bayesian network shows how variables depend on
/// each other. This selector finds features that have direct probabilistic
/// relationships with the target - these are the features that matter most
/// for prediction.
/// </para>
/// </remarks>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class BayesianNetworkSelector<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, ISupervisedFeatureSelector<T>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;
    private readonly int _maxParents;

    private Vector<T>? _connectionStrengths;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    /// <inheritdoc />
    public int NFeaturesToSelect => _nFeaturesToSelect;
    public int MaxParents => _maxParents;
    public Vector<T>? ConnectionStrengths => _connectionStrengths;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public BayesianNetworkSelector(
        int nFeaturesToSelect = 10,
        int maxParents = 3,
        int[]? columnIndices = null)
        : base(columnIndices)
    {
        if (nFeaturesToSelect < 1)
            throw new ArgumentException("Number of features must be at least 1.", nameof(nFeaturesToSelect));

        _nFeaturesToSelect = nFeaturesToSelect;
        _maxParents = maxParents;
    }

    /// <inheritdoc />
    protected override void FitCore(Matrix<T> data)
    {
        throw new InvalidOperationException(
            "BayesianNetworkSelector requires target values. Use Fit(Matrix<T> data, Vector<T> target) instead.");
    }

    // Upper bound on the elements of one block of the pairwise joint histogram ([p * nBins, block * nBins]).
    private const int PairBlockElements = 1 << 22;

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
        int nBins = Math.Max(5, (int)Math.Sqrt(n / 5.0));
        var X = Tensor<T>.FromMatrix(data);
        var y = engine.Reshape(Tensor<T>.FromVector(target), new[] { n, 1 });
        var xBins = PreprocessingTensorOps.EqualWidthBinOneHot(X, nBins, out var xVarying);
        var yBins = PreprocessingTensorOps.EqualWidthBinOneHot(y, nBins, out var yVarying);

        // Mutual information between each feature and the target ([p])
        var miWithTarget = engine.TensorMultiply(
            engine.Reshape(PreprocessingTensorOps.HistogramMutualInformation(xBins, yBins, nBins), new[] { p }),
            engine.TensorMultiply(xVarying, engine.TensorBroadcastTo(yVarying, new[] { p })));

        // Conditional mutual information (Markov blanket approximation):
        // redundancy(j, k) = min(MI(j; y), MI(k; y), MI(j; k)) over k != j, maximised over k. The pairwise MI runs
        // over bounded blocks of k: all pairs at once is a [p * nBins, p * nBins] joint histogram (3.2 GB of doubles
        // for 2000 features in 10 bins). Constant columns carry no information.
        int blockWidth = Math.Max(1, PairBlockElements / Math.Max(1, p * nBins * nBins));
        var maxRedundancy = new Tensor<T>(new[] { p });
        for (int start = 0; start < p; start += blockWidth)
        {
            int width = Math.Min(blockWidth, p - start);
            var blockBins = engine.TensorSlice(xBins, new[] { 0, start * nBins }, new[] { n, width * nBins });
            var blockVarying = engine.TensorSlice(xVarying, new[] { start }, new[] { width });
            var blockTarget = engine.TensorSlice(miWithTarget, new[] { start }, new[] { width });
            var miPairs = engine.TensorMultiply(
                PreprocessingTensorOps.HistogramMutualInformation(xBins, blockBins, nBins),
                engine.TensorOuter(xVarying, blockVarying));
            var redundancy = engine.TensorMin(
                engine.TensorMin(
                    engine.TensorBroadcastTo(engine.Reshape(miWithTarget, new[] { p, 1 }), new[] { p, width }),
                    engine.TensorBroadcastTo(engine.Reshape(blockTarget, new[] { 1, width }), new[] { p, width })),
                miPairs);

            // k = start + c is feature j itself on row start + c of column c
            var self = engine.TensorTranspose(engine.TensorOneHot<T>(
                new Tensor<int>(Enumerable.Range(start, width).ToArray(), new[] { width }), p));
            var offDiagonal = PreprocessingTensorOps.Not(self);
            maxRedundancy = engine.TensorMax(maxRedundancy,
                engine.ReduceMax(engine.TensorMultiply(redundancy, offDiagonal), new[] { 1 }, false));
        }

        // Connection strength = direct MI minus redundancy
        var strengths = engine.TensorMax(
            engine.TensorSubtract(miWithTarget, engine.TensorMultiplyScalar(maxRedundancy, NumOps.FromDouble(0.5))),
            NumOps.Zero);
        _connectionStrengths = strengths.ToVector();

        int numToSelect = Math.Min(_nFeaturesToSelect, p);
        _selectedIndices = PreprocessingTensorOps.TopKIndicesSorted(strengths, numToSelect);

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

        if (n <= 0 || p <= 0)
        {
            return false;
        }

        int nBins = Math.Max(5, (int)Math.Sqrt(n / 5.0));
        int binsSq = nBins * nBins;
        var scoresVec = new Vector<T>(p);
        var scoresArr = scoresVec.AsWritableSpan();
        var dataSpan = data.AsSpan();
        var targetSpan = target.AsSpan();

        int[] yBins = ArrayPool<int>.Shared.Rent(n);
        int[] yCounts = ArrayPool<int>.Shared.Rent(nBins);
        int[] xBins = ArrayPool<int>.Shared.Rent(p * n);
        int[] xCounts = ArrayPool<int>.Shared.Rent(p * nBins);
        byte[] xVarying = ArrayPool<byte>.Shared.Rent(p);
        double[] miWithTarget = ArrayPool<double>.Shared.Rent(p);
        double[] maxRedundancy = ArrayPool<double>.Shared.Rent(p);
        int[] jointCounts = ArrayPool<int>.Shared.Rent(binsSq);

        double invN = 1.0 / n;
        double invLn2 = 1.0 / Math.Log(2.0);

        try
        {
            Array.Clear(yCounts, 0, nBins);
            bool yVarying;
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
                    double tWidth = (tRange / nBins) + 1e-10;
                    for (int i = 0; i < n; i++)
                    {
                        double scaled = (Unsafe.Add(ref tRef, i) - tMin) / tWidth;
                        if (double.IsNaN(scaled)) { yBins[i] = -1; continue; }
                        int b = (int)Math.Floor(scaled);
                        if (b >= nBins) b = nBins - 1;
                        if (b < 0) { yBins[i] = -1; continue; }
                        yBins[i] = b;
                        yCounts[b]++;
                    }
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
                    float tWidth = (tRange / nBins) + 1e-10f;
                    for (int i = 0; i < n; i++)
                    {
                        float scaled = (Unsafe.Add(ref tRef, i) - tMin) / tWidth;
                        if (float.IsNaN(scaled)) { yBins[i] = -1; continue; }
                        int b = (int)Math.Floor(scaled);
                        if (b >= nBins) b = nBins - 1;
                        if (b < 0) { yBins[i] = -1; continue; }
                        yBins[i] = b;
                        yCounts[b]++;
                    }
                }
            }

            if (!yVarying)
            {
                scoresArr.Clear();
                _connectionStrengths = scoresVec;
                _selectedIndices = SelectTopKDirect(scoresVec, Math.Min(_nFeaturesToSelect, p));
                return true;
            }

            Array.Clear(xCounts, 0, p * nBins);
            Array.Clear(maxRedundancy, 0, p);

            if (isDouble)
            {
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

                    double fRange = fMax - fMin;
                    if (fRange < 1e-10)
                    {
                        xVarying[j] = 0;
                        miWithTarget[j] = 0.0;
                        continue;
                    }

                    xVarying[j] = 1;
                    double fWidth = (fRange / nBins) + 1e-10;
                    int xBase = j * n;
                    int cBase = j * nBins;
                    Array.Clear(jointCounts, 0, binsSq);

                    for (int i = 0; i < n; i++)
                    {
                        double scaled = (Unsafe.Add(ref dRef, i * p + j) - fMin) / fWidth;
                        if (double.IsNaN(scaled)) { xBins[xBase + i] = -1; continue; }
                        int fb = (int)Math.Floor(scaled);
                        if (fb >= nBins) fb = nBins - 1;
                        if (fb < 0) { xBins[xBase + i] = -1; continue; }
                        xBins[xBase + i] = fb;
                        xCounts[cBase + fb]++;
                        int tb = yBins[i];
                        if (tb >= 0) jointCounts[fb * nBins + tb]++;
                    }

                    miWithTarget[j] = ComputeMiBits(jointCounts, xCounts, cBase, yCounts, 0, nBins, invN, invLn2);
                }
            }
            else
            {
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

                    float fRange = fMax - fMin;
                    if (fRange < 1e-10f)
                    {
                        xVarying[j] = 0;
                        miWithTarget[j] = 0.0;
                        continue;
                    }

                    xVarying[j] = 1;
                    float fWidth = (fRange / nBins) + 1e-10f;
                    int xBase = j * n;
                    int cBase = j * nBins;
                    Array.Clear(jointCounts, 0, binsSq);

                    for (int i = 0; i < n; i++)
                    {
                        float scaled = (Unsafe.Add(ref dRef, i * p + j) - fMin) / fWidth;
                        if (float.IsNaN(scaled)) { xBins[xBase + i] = -1; continue; }
                        int fb = (int)Math.Floor(scaled);
                        if (fb >= nBins) fb = nBins - 1;
                        if (fb < 0) { xBins[xBase + i] = -1; continue; }
                        xBins[xBase + i] = fb;
                        xCounts[cBase + fb]++;
                        int tb = yBins[i];
                        if (tb >= 0) jointCounts[fb * nBins + tb]++;
                    }

                    miWithTarget[j] = ComputeMiBits(jointCounts, xCounts, cBase, yCounts, 0, nBins, invN, invLn2);
                }
            }

            // Symmetric pairwise redundancy: redundancy(j, k) = min(MI(j;y), MI(k;y), MI(j;k))
            for (int j = 0; j < p - 1; j++)
            {
                if (xVarying[j] == 0) continue;
                double miJ = miWithTarget[j];
                if (miJ <= 0.0) continue;
                int jBase = j * n;
                int jCBase = j * nBins;

                for (int k = j + 1; k < p; k++)
                {
                    if (xVarying[k] == 0) continue;
                    double miK = miWithTarget[k];
                    double minTarget = miJ < miK ? miJ : miK;
                    if (minTarget <= maxRedundancy[j] && minTarget <= maxRedundancy[k])
                    {
                        continue;
                    }

                    int kBase = k * n;
                    Array.Clear(jointCounts, 0, binsSq);
                    for (int i = 0; i < n; i++)
                    {
                        int bj = xBins[jBase + i];
                        int bk = xBins[kBase + i];
                        if (bj >= 0 && bk >= 0)
                        {
                            jointCounts[bj * nBins + bk]++;
                        }
                    }

                    double miPair = ComputeMiBits(jointCounts, xCounts, jCBase, xCounts, k * nBins, nBins, invN, invLn2);
                    double red = minTarget < miPair ? minTarget : miPair;
                    if (red > maxRedundancy[j]) maxRedundancy[j] = red;
                    if (red > maxRedundancy[k]) maxRedundancy[k] = red;
                }
            }

            if (isDouble)
            {
                ref double sRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(scoresArr));
                for (int j = 0; j < p; j++)
                {
                    double val = miWithTarget[j] - 0.5 * maxRedundancy[j];
                    Unsafe.Add(ref sRef, j) = val > 0.0 ? val : 0.0;
                }
            }
            else
            {
                ref float sRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(scoresArr));
                for (int j = 0; j < p; j++)
                {
                    double val = miWithTarget[j] - 0.5 * maxRedundancy[j];
                    Unsafe.Add(ref sRef, j) = val > 0.0 ? (float)val : 0f;
                }
            }
        }
        finally
        {
            ArrayPool<int>.Shared.Return(yBins);
            ArrayPool<int>.Shared.Return(yCounts);
            ArrayPool<int>.Shared.Return(xBins);
            ArrayPool<int>.Shared.Return(xCounts);
            ArrayPool<byte>.Shared.Return(xVarying);
            ArrayPool<double>.Shared.Return(miWithTarget);
            ArrayPool<double>.Shared.Return(maxRedundancy);
            ArrayPool<int>.Shared.Return(jointCounts);
        }

        _connectionStrengths = scoresVec;
        _selectedIndices = SelectTopKDirect(scoresVec, Math.Min(_nFeaturesToSelect, p));
        return true;
    }

    private static double ComputeMiBits(
        int[] jointCounts,
        int[] countsA,
        int offsetA,
        int[] countsB,
        int offsetB,
        int nBins,
        double invN,
        double invLn2)
    {
        double mi = 0.0;
        for (int a = 0; a < nBins; a++)
        {
            int ca = countsA[offsetA + a];
            if (ca == 0) continue;
            double pa = ca * invN;
            int rowOffset = a * nBins;
            for (int b = 0; b < nBins; b++)
            {
                int cab = jointCounts[rowOffset + b];
                if (cab > 0)
                {
                    double pab = cab * invN;
                    double pb = countsB[offsetB + b] * invN;
                    mi += pab * Math.Log(pab / (pa * pb) + 1e-10);
                }
            }
        }

        mi *= invLn2;
        return mi > 0.0 ? mi : 0.0;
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
            throw new InvalidOperationException("BayesianNetworkSelector has not been fitted.");

        foreach (int column in _selectedIndices)
        {
            if ((uint)column >= (uint)data.Columns)
                throw new ArgumentOutOfRangeException(nameof(data), $"Selected feature index {column} is outside the input columns [0, {data.Columns}).");
        }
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
        throw new NotSupportedException("BayesianNetworkSelector does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("BayesianNetworkSelector has not been fitted.");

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
