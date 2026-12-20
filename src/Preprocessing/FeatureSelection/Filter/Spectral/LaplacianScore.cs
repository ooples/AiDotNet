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

namespace AiDotNet.Preprocessing.FeatureSelection.Filter.Spectral;

/// <summary>
/// Laplacian Score for unsupervised feature selection.
/// </summary>
/// <remarks>
/// <para>
/// Laplacian Score evaluates features based on their ability to preserve locality
/// in the data. Features with low Laplacian Score preserve local structure well,
/// meaning similar samples have similar feature values.
/// </para>
/// <para><b>For Beginners:</b> The Laplacian Score measures how smoothly a feature
/// varies across similar data points. A good feature should have similar values
/// for nearby points (like neighbors having similar house prices). Features that
/// jump around randomly between neighbors score poorly.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type for calculations.</typeparam>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class LaplacianScore<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;
    private readonly int _nNeighbors;
    private readonly double _kernelWidth;

    private Vector<T>? _laplacianScores;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    /// <inheritdoc />
    public int NFeaturesToSelect => _nFeaturesToSelect;
    public int NNeighbors => _nNeighbors;
    public Vector<T>? LaplacianScores => _laplacianScores;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public LaplacianScore(
        int nFeaturesToSelect = 10,
        int nNeighbors = 5,
        double kernelWidth = 1.0,
        int[]? columnIndices = null)
        : base(columnIndices)
    {
        if (nFeaturesToSelect < 1)
            throw new ArgumentException("Number of features must be at least 1.", nameof(nFeaturesToSelect));
        if (nNeighbors < 1)
            throw new ArgumentException("Number of neighbors must be at least 1.", nameof(nNeighbors));

        _nFeaturesToSelect = nFeaturesToSelect;
        _nNeighbors = nNeighbors;
        _kernelWidth = kernelWidth;
    }

    /// <inheritdoc />
    protected override void FitCore(Matrix<T> data)
    {
        _nInputFeatures = data.Columns;
        int n = data.Rows;
        int p = data.Columns;
        var engine = Engine;
        if (n > 1 && p > 0 && n <= 2048 &&
            engine.GetType() == typeof(CpuEngine) &&
            !GraphMode.IsActive &&
            GradientTape<T>.Current is null &&
            (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            FitFastCpu(data, n, p);
            IsFitted = true;
            return;
        }

        var x = FilterStatisticTensorOps.AsTensor(data);

        // k-nearest-neighbour graph with heat-kernel weights exp(-||x_i - x_j||^2 / t^2), symmetric
        var weights = FeatureScoringTensorOps.KnnGaussianAffinity(x, _nNeighbors, 1.0 / (_kernelWidth * _kernelWidth));
        var degree = engine.ReduceSum(weights, new[] { 1 }, false);

        // f~ = f - (f'D1 / 1'D1) 1, score = f~' L f~ / f~' D f~ with L = D - W (He, Cai and Niyogi 2005)
        // The score does not change when a feature is scaled, so f~ is divided by its largest magnitude before the
        // quadratic forms (a constant feature stays all zero), and the mean is taken with the degree shares d / 1'D1:
        // the raw sums d f~^2 and d f overflowed Half once the deviations passed a few hundred (score NaN)
        var degreeRow = engine.Reshape(degree, new[] { 1, n });
        var shares = FilterStatisticTensorOps.GuardedDivide(
            degree, FilterStatisticTensorOps.FilledLike(degree, engine.TensorSum(degree)), 0.0, NumOps.Zero);
        var mean = engine.Reshape(engine.TensorMatMul(engine.Reshape(shares, new[] { 1, n }), x), new[] { p });
        var deviation = engine.TensorSubtract(x, FilterStatisticTensorOps.RowBroadcast(mean, n));
        var spread = engine.ReduceMax(engine.TensorAbs(deviation), new[] { 0 }, false);
        var safeSpread = engine.TensorWhere(
            engine.TensorGreaterThan(spread, NumOps.Zero), spread, FilterStatisticTensorOps.FilledLike(spread, NumOps.One));
        var centered = engine.TensorDivide(deviation, FilterStatisticTensorOps.RowBroadcast(safeSpread, n));
        var denominator = engine.Reshape(engine.TensorMatMul(degreeRow, engine.TensorSquare(centered)), new[] { p });
        var smoothness = engine.ReduceSum(
            engine.TensorMultiply(centered, engine.TensorMatMul(weights, centered)), new[] { 0 }, false);
        var numerator = engine.TensorSubtract(denominator, smoothness);
        var scores = FilterStatisticTensorOps.GuardedDivide(numerator, denominator, 1e-10, NumOps.MaxValue);
        _laplacianScores = scores.ToVector();

        // Lower is better
        _selectedIndices = PreprocessingTensorOps.BottomKIndicesSorted(scores, Math.Min(_nFeaturesToSelect, p));

        IsFitted = true;
    }

    /// <inheritdoc />
    protected override Matrix<T> TransformCore(Matrix<T> data)
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("LaplacianScore has not been fitted.");

        if (data.Rows > 0 && _selectedIndices.Length > 0 &&
            Engine.GetType() == typeof(CpuEngine) &&
            !GraphMode.IsActive &&
            GradientTape<T>.Current is null &&
            (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            return SelectColumnsFastCpu(data, _selectedIndices);
        }

        return FilterStatisticTensorOps.SelectColumns(data, _selectedIndices);
    }

    private void FitFastCpu(Matrix<T> data, int n, int p)
    {
        int k = Math.Min(_nNeighbors, n - 1);
        double[] xRowMajor = ArrayPool<double>.Shared.Rent(n * p);
        double[] distSq = ArrayPool<double>.Shared.Rent(n * n);
        byte[] linked = ArrayPool<byte>.Shared.Rent(n * n);
        double[] topD = ArrayPool<double>.Shared.Rent(k);
        int[] topI = ArrayPool<int>.Shared.Rent(k);
        double[] degree = ArrayPool<double>.Shared.Rent(n);
        double[] shares = ArrayPool<double>.Shared.Rent(n);
        double[] centered = ArrayPool<double>.Shared.Rent(n);
        double[] scores = ArrayPool<double>.Shared.Rent(p);
        int maxEdges = Math.Min(n * n, 2 * n * k);
        int[] edgeU = ArrayPool<int>.Shared.Rent(maxEdges);
        int[] edgeV = ArrayPool<int>.Shared.Rent(maxEdges);
        double[] edgeW = ArrayPool<double>.Shared.Rent(maxEdges);

        try
        {
            var dataSpan = data.AsSpan();
            bool isDouble = typeof(T) == typeof(double);
            int np = n * p;
            if (isDouble)
            {
                ref double dRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dataSpan));
                for (int i = 0; i < np; i++) xRowMajor[i] = Unsafe.Add(ref dRef, i);
            }
            else
            {
                ref float dRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dataSpan));
                for (int i = 0; i < np; i++) xRowMajor[i] = Unsafe.Add(ref dRef, i);
            }

            for (int i = 0; i < n; i++)
            {
                int iOff = i * p;
                distSq[i * n + i] = 0.0;
                for (int j = i + 1; j < n; j++)
                {
                    int jOff = j * p;
                    double d2 = 0.0;
                    for (int f = 0; f < p; f++)
                    {
                        double diff = xRowMajor[iOff + f] - xRowMajor[jOff + f];
                        d2 += diff * diff;
                    }
                    distSq[i * n + j] = d2;
                    distSq[j * n + i] = d2;
                }
            }

            Array.Clear(linked, 0, n * n);
            for (int i = 0; i < n; i++)
            {
                int rowOff = i * n;
                int found = 0;
                for (int j = 0; j < n; j++)
                {
                    if (j == i) continue;
                    double d2 = distSq[rowOff + j];
                    if (found < k)
                    {
                        int pos = found;
                        while (pos > 0)
                        {
                            double prevD = topD[pos - 1];
                            int prevIdx = topI[pos - 1];
                            if (d2 < prevD || (d2 == prevD && j < prevIdx))
                            {
                                topD[pos] = prevD;
                                topI[pos] = prevIdx;
                                pos--;
                            }
                            else
                            {
                                break;
                            }
                        }
                        topD[pos] = d2;
                        topI[pos] = j;
                        found++;
                    }
                    else
                    {
                        int last = k - 1;
                        if (d2 < topD[last] || (d2 == topD[last] && j < topI[last]))
                        {
                            int pos = last;
                            while (pos > 0)
                            {
                                double prevD = topD[pos - 1];
                                int prevIdx = topI[pos - 1];
                                if (d2 < prevD || (d2 == prevD && j < prevIdx))
                                {
                                    topD[pos] = prevD;
                                    topI[pos] = prevIdx;
                                    pos--;
                                }
                                else
                                {
                                    break;
                                }
                            }
                            topD[pos] = d2;
                            topI[pos] = j;
                        }
                    }
                }

                for (int ni = 0; ni < found; ni++)
                {
                    int nb = topI[ni];
                    linked[rowOff + nb] = 1;
                    linked[nb * n + i] = 1;
                }
            }

            double negCoeff = -1.0 / (_kernelWidth * _kernelWidth);
            Array.Clear(degree, 0, n);
            int edgeCount = 0;
            for (int i = 0; i < n; i++)
            {
                int rowOff = i * n;
                for (int j = i + 1; j < n; j++)
                {
                    if (linked[rowOff + j] != 0)
                    {
                        double w = Math.Exp(distSq[rowOff + j] * negCoeff);
                        edgeU[edgeCount] = i;
                        edgeV[edgeCount] = j;
                        edgeW[edgeCount] = w;
                        edgeCount++;
                        degree[i] += w;
                        degree[j] += w;
                    }
                }
            }

            double totalDeg = 0.0;
            for (int i = 0; i < n; i++) totalDeg += degree[i];
            if (totalDeg > 0.0)
            {
                double invTotalDeg = 1.0 / totalDeg;
                for (int i = 0; i < n; i++) shares[i] = degree[i] * invTotalDeg;
            }
            else
            {
                Array.Clear(shares, 0, n);
            }

            double maxFallback = isDouble ? double.MaxValue : float.MaxValue;
            for (int f = 0; f < p; f++)
            {
                double mean = 0.0;
                for (int i = 0; i < n; i++)
                    mean += shares[i] * xRowMajor[i * p + f];

                double spread = 0.0;
                for (int i = 0; i < n; i++)
                {
                    double dev = xRowMajor[i * p + f] - mean;
                    centered[i] = dev;
                    double ad = Math.Abs(dev);
                    if (ad > spread) spread = ad;
                }

                if (spread > 0.0)
                {
                    double invSpread = 1.0 / spread;
                    if (!double.IsInfinity(invSpread))
                    {
                        for (int i = 0; i < n; i++) centered[i] *= invSpread;
                    }
                    else
                    {
                        for (int i = 0; i < n; i++) centered[i] /= spread;
                    }
                }

                double denom = 0.0;
                for (int i = 0; i < n; i++)
                    denom += degree[i] * centered[i] * centered[i];

                if (denom > 1e-10)
                {
                    double smoothness = 0.0;
                    for (int e = 0; e < edgeCount; e++)
                        smoothness += 2.0 * edgeW[e] * centered[edgeU[e]] * centered[edgeV[e]];
                    scores[f] = (denom - smoothness) / denom;
                }
                else
                {
                    scores[f] = maxFallback;
                }
            }

            var lVec = new Vector<T>(p);
            var lSpan = lVec.AsWritableSpan();
            if (isDouble)
            {
                ref double lRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(lSpan));
                for (int f = 0; f < p; f++) Unsafe.Add(ref lRef, f) = scores[f];
            }
            else
            {
                ref float lRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(lSpan));
                for (int f = 0; f < p; f++) Unsafe.Add(ref lRef, f) = (float)scores[f];
            }

            _laplacianScores = lVec;
            _selectedIndices = SelectBottomKIndicesSorted(scores, p, Math.Min(_nFeaturesToSelect, p), isDouble);
        }
        finally
        {
            ArrayPool<double>.Shared.Return(xRowMajor);
            ArrayPool<double>.Shared.Return(distSq);
            ArrayPool<byte>.Shared.Return(linked);
            ArrayPool<double>.Shared.Return(topD);
            ArrayPool<int>.Shared.Return(topI);
            ArrayPool<double>.Shared.Return(degree);
            ArrayPool<double>.Shared.Return(shares);
            ArrayPool<double>.Shared.Return(centered);
            ArrayPool<double>.Shared.Return(scores);
            ArrayPool<int>.Shared.Return(edgeU);
            ArrayPool<int>.Shared.Return(edgeV);
            ArrayPool<double>.Shared.Return(edgeW);
        }
    }

    private static int[] SelectBottomKIndicesSorted(double[] scores, int p, int k, bool isDouble)
    {
        int[] order = ArrayPool<int>.Shared.Rent(p);
        try
        {
            for (int i = 0; i < p; i++) order[i] = i;
            Array.Sort(order, 0, p, Comparer<int>.Create((a, b) =>
            {
                int cmp = isDouble
                    ? scores[a].CompareTo(scores[b])
                    : ((float)scores[a]).CompareTo((float)scores[b]);
                return cmp != 0 ? cmp : a.CompareTo(b);
            }));
            var selected = new int[k];
            Array.Copy(order, 0, selected, 0, k);
            Array.Sort(selected);
            return selected;
        }
        finally
        {
            ArrayPool<int>.Shared.Return(order);
        }
    }

    private static Matrix<T> SelectColumnsFastCpu(Matrix<T> data, int[] selectedIndices)
    {
        int rows = data.Rows;
        int srcCols = data.Columns;
        int dstCols = selectedIndices.Length;
        for (int c = 0; c < dstCols; c++)
        {
            if ((uint)selectedIndices[c] >= (uint)srcCols)
                throw new ArgumentOutOfRangeException(nameof(selectedIndices), $"Column index {selectedIndices[c]} is out of range [0, {srcCols}).");
        }
        var result = new Matrix<T>(rows, dstCols);
        var srcSpan = data.AsSpan();
        var dstSpan = result.AsWritableSpan();

        if (typeof(T) == typeof(double))
        {
            ref double sRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(srcSpan));
            ref double dRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dstSpan));
            for (int r = 0; r < rows; r++)
            {
                int sOff = r * srcCols;
                int dOff = r * dstCols;
                for (int c = 0; c < dstCols; c++)
                    Unsafe.Add(ref dRef, dOff + c) = Unsafe.Add(ref sRef, sOff + selectedIndices[c]);
            }
        }
        else
        {
            ref float sRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(srcSpan));
            ref float dRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dstSpan));
            for (int r = 0; r < rows; r++)
            {
                int sOff = r * srcCols;
                int dOff = r * dstCols;
                for (int c = 0; c < dstCols; c++)
                    Unsafe.Add(ref dRef, dOff + c) = Unsafe.Add(ref sRef, sOff + selectedIndices[c]);
            }
        }

        return result;
    }

    /// <inheritdoc />
    protected override Matrix<T> InverseTransformCore(Matrix<T> data)
    {
        throw new NotSupportedException("LaplacianScore does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("LaplacianScore has not been fitted.");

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
