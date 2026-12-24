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

namespace AiDotNet.Preprocessing.FeatureSelection.Manifold;

/// <summary>
/// Laplacian Score Feature Selection.
/// </summary>
/// <remarks>
/// <para>
/// Uses the Laplacian Score to select features that best preserve the local
/// structure of the data. Features with lower Laplacian scores are considered
/// more important.
/// </para>
/// <para><b>For Beginners:</b> The Laplacian score measures how much a feature
/// changes between nearby points. Features that are smooth (don't change much
/// between neighbors) have low Laplacian scores and are considered more
/// important for preserving local structure.
/// </para>
/// </remarks>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class LaplacianScoreSelector<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;
    private readonly int _nNeighbors;
    private readonly double _sigma;

    private Vector<T>? _laplacianScores;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    /// <inheritdoc />
    public int NFeaturesToSelect => _nFeaturesToSelect;
    public Vector<T>? LaplacianScores => _laplacianScores;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public LaplacianScoreSelector(
        int nFeaturesToSelect = 10,
        int nNeighbors = 10,
        double sigma = 1.0,
        int[]? columnIndices = null)
        : base(columnIndices)
    {
        if (nFeaturesToSelect < 1)
            throw new ArgumentException("Number of features must be at least 1.", nameof(nFeaturesToSelect));

        _nFeaturesToSelect = nFeaturesToSelect;
        _nNeighbors = nNeighbors;
        _sigma = sigma;
    }

    /// <inheritdoc />
    protected override void FitCore(Matrix<T> data)
    {
        _nInputFeatures = data.Columns;
        int n = data.Rows;
        int p = data.Columns;

        var engine = Engine;
        int k = Math.Min(_nNeighbors, n - 1);

        if ((typeof(T) == typeof(double) || typeof(T) == typeof(float)) &&
            engine.GetType() == typeof(CpuEngine) &&
            !GraphMode.IsActive &&
            GradientTape<T>.Current is null &&
            n > 0 &&
            p > 0)
        {
            FitCpuDirect(data, n, p, k);
            IsFitted = true;
            return;
        }

        var x = Tensor<T>.FromMatrix(data);

        // k-NN heat-kernel similarity graph, symmetrized (i ~ j when either is among the other's neighbours)
        var squaredDistances = FeatureSelectionTensorOps.PairwiseSquaredDistances(x);
        var neighbors = FeatureSelectionTensorOps.KNearestMask(squaredDistances, k);
        var adjacency = engine.TensorMax(neighbors, engine.TensorTranspose(neighbors));
        var heat = engine.TensorExp(engine.TensorDivideScalar(
            engine.TensorNegate(squaredDistances), NumOps.FromDouble(2 * _sigma * _sigma)));
        var w = engine.TensorMultiply(adjacency, heat);

        // Degrees D = W 1
        var degree = engine.ReduceSum(w, new[] { 1 }, true); // [n, 1]
        T degreeSum = engine.TensorSum(degree);

        // f~ = f - (f'D1 / 1'D1) 1 for every feature column f
        var weighted = engine.TensorMultiply(x, degree);
        var alpha = engine.TensorDivideScalar(
            engine.ReduceSum(weighted, new[] { 0 }, true), NumOps.Add(degreeSum, NumOps.FromDouble(1e-10)));
        var centered = engine.TensorSubtract(x, alpha);

        // Laplacian score = f~'L f~ / f~'D f~ with L = D - W
        var denominator = engine.ReduceSum(engine.TensorMultiply(engine.TensorSquare(centered), degree), new[] { 0 }, false);
        var smoothness = engine.ReduceSum(engine.TensorMultiply(centered, engine.TensorMatMul(w, centered)), new[] { 0 }, false);
        var numerator = engine.TensorSubtract(denominator, smoothness);
        var defined = engine.TensorGreaterThan(denominator, NumOps.FromDouble(1e-10));
        var safeDenominator = engine.TensorWhere(defined, denominator, PreprocessingTensorOps.Filled(new[] { p }, NumOps.One));
        var scores = engine.TensorWhere(
            defined, engine.TensorDivide(numerator, safeDenominator), PreprocessingTensorOps.Filled(new[] { p }, NumOps.MaxValue));
        _laplacianScores = scores.ToVector();

        // Select features with LOWEST Laplacian scores
        int numToSelect = Math.Min(_nFeaturesToSelect, p);
        _selectedIndices = PreprocessingTensorOps.BottomKIndicesSorted(scores, numToSelect);

        IsFitted = true;
    }

    /// <inheritdoc />
    protected override Matrix<T> TransformCore(Matrix<T> data)
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("LaplacianScoreSelector has not been fitted.");

        if (Engine.GetType() == typeof(CpuEngine) && !GraphMode.IsActive && GradientTape<T>.Current is null)
            return SelectColumnsDirect(data, _selectedIndices);

        return PreprocessingTensorOps.SelectColumns(data, _selectedIndices);
    }

    private void FitCpuDirect(Matrix<T> data, int n, int p, int k)
    {
        int np = n * p;
        int nn = n * n;
        var xBuf = ArrayPool<double>.Shared.Rent(np);
        var dist2 = ArrayPool<double>.Shared.Rent(nn);
        var adj = ArrayPool<byte>.Shared.Rent(nn);
        var wBuf = ArrayPool<double>.Shared.Rent(nn);
        var deg = ArrayPool<double>.Shared.Rent(n);
        var centered = ArrayPool<double>.Shared.Rent(np);
        var denom = ArrayPool<double>.Shared.Rent(p);
        var smooth = ArrayPool<double>.Shared.Rent(p);
        var scores = ArrayPool<double>.Shared.Rent(p);
        double[]? heapD = k > 0 ? ArrayPool<double>.Shared.Rent(k) : null;
        int[]? heapI = k > 0 ? ArrayPool<int>.Shared.Rent(k) : null;

        try
        {
            var dataSpan = data.AsSpan();
            if (typeof(T) == typeof(double))
            {
                ref double xRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dataSpan));
                for (int idx = 0; idx < np; idx++)
                    xBuf[idx] = Unsafe.Add(ref xRef, idx);
            }
            else
            {
                ref float xRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dataSpan));
                for (int idx = 0; idx < np; idx++)
                    xBuf[idx] = Unsafe.Add(ref xRef, idx);
            }

            // Pairwise squared Euclidean distances (symmetric, exact zero diagonal)
            for (int i = 0; i < n; i++)
            {
                int iOff = i * p;
                dist2[i * n + i] = 0.0;
                for (int j = i + 1; j < n; j++)
                {
                    int jOff = j * p;
                    double sum = 0.0;
                    for (int col = 0; col < p; col++)
                    {
                        double d = xBuf[iOff + col] - xBuf[jOff + col];
                        sum += d * d;
                    }

                    dist2[i * n + j] = sum;
                    dist2[j * n + i] = sum;
                }
            }

            // Symmetrized k-NN mask (excluding self; ties broken by lower column index)
            Array.Clear(adj, 0, nn);
            if (k > 0 && heapD is not null && heapI is not null)
            {
                for (int i = 0; i < n; i++)
                {
                    int rowBase = i * n;
                    int count = 0;
                    for (int j = 0; j < n; j++)
                    {
                        if (j == i)
                            continue;

                        double d = dist2[rowBase + j];
                        if (count < k)
                        {
                            int pos = count++;
                            while (pos > 0)
                            {
                                int parent = (pos - 1) >> 1;
                                double pd = heapD[parent];
                                int pi = heapI[parent];
                                if (pd > d || (pd == d && pi > j))
                                    break;
                                heapD[pos] = pd;
                                heapI[pos] = pi;
                                pos = parent;
                            }
                            heapD[pos] = d;
                            heapI[pos] = j;
                        }
                        else if (d < heapD[0] || (d == heapD[0] && j < heapI[0]))
                        {
                            int pos = 0;
                            while (true)
                            {
                                int left = (pos << 1) + 1;
                                if (left >= k)
                                    break;
                                int worst = left;
                                int right = left + 1;
                                if (right < k && (heapD[right] > heapD[left] || (heapD[right] == heapD[left] && heapI[right] > heapI[left])))
                                    worst = right;
                                double wd = heapD[worst];
                                int wi = heapI[worst];
                                if (d > wd || (d == wd && j > wi))
                                    break;
                                heapD[pos] = wd;
                                heapI[pos] = wi;
                                pos = worst;
                            }
                            heapD[pos] = d;
                            heapI[pos] = j;
                        }
                    }

                    for (int m = 0; m < count; m++)
                    {
                        int nb = heapI[m];
                        adj[rowBase + nb] = 1;
                        adj[nb * n + i] = 1;
                    }
                }
            }

            // Heat-kernel weights and node degrees D = W 1
            double twoSigmaSq = 2.0 * _sigma * _sigma;
            double degSum = 0.0;
            for (int i = 0; i < n; i++)
            {
                int rowBase = i * n;
                double dRow = 0.0;
                for (int j = 0; j < n; j++)
                {
                    if (adj[rowBase + j] != 0)
                    {
                        double wVal = Math.Exp(-dist2[rowBase + j] / twoSigmaSq);
                        wBuf[rowBase + j] = wVal;
                        dRow += wVal;
                    }
                    else
                    {
                        wBuf[rowBase + j] = 0.0;
                    }
                }
                deg[i] = dRow;
                degSum += dRow;
            }

            // Weighted centering: f~ = f - (f'D1 / (1'D1 + 1e-10)) 1
            double denomDeg = degSum + 1e-10;
            for (int col = 0; col < p; col++)
            {
                double wSum = 0.0;
                for (int i = 0; i < n; i++)
                    wSum += xBuf[i * p + col] * deg[i];
                double alpha = wSum / denomDeg;
                double dCol = 0.0;
                for (int i = 0; i < n; i++)
                {
                    double c = xBuf[i * p + col] - alpha;
                    centered[i * p + col] = c;
                    dCol += c * c * deg[i];
                }
                denom[col] = dCol;
                smooth[col] = 0.0;
            }

            // Smoothness: f~' W f~ (iterating only over non-zero graph edges)
            for (int i = 0; i < n; i++)
            {
                int iAdj = i * n;
                int iOff = i * p;
                for (int j = 0; j < n; j++)
                {
                    if (adj[iAdj + j] == 0)
                        continue;
                    double wij = wBuf[iAdj + j];
                    int jOff = j * p;
                    for (int col = 0; col < p; col++)
                        smooth[col] += centered[iOff + col] * wij * centered[jOff + col];
                }
            }

            double maxFallback = typeof(T) == typeof(float) ? (double)float.MaxValue : double.MaxValue;
            var scoreVec = new Vector<T>(p);
            var scoreSpan = scoreVec.AsWritableSpan();
            if (typeof(T) == typeof(double))
            {
                ref double outRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(scoreSpan));
                for (int col = 0; col < p; col++)
                {
                    double dVal = denom[col];
                    double s = dVal > 1e-10 ? (dVal - smooth[col]) / dVal : maxFallback;
                    scores[col] = s;
                    Unsafe.Add(ref outRef, col) = s;
                }
            }
            else
            {
                ref float outRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(scoreSpan));
                for (int col = 0; col < p; col++)
                {
                    double dVal = denom[col];
                    double s = dVal > 1e-10 ? (dVal - smooth[col]) / dVal : maxFallback;
                    float sf = (float)s;
                    scores[col] = sf;
                    Unsafe.Add(ref outRef, col) = sf;
                }
            }

            _laplacianScores = scoreVec;

            int numToSelect = Math.Min(_nFeaturesToSelect, p);
            _selectedIndices = BottomKIndicesSortedDirect(scores, p, numToSelect);
        }
        finally
        {
            ArrayPool<double>.Shared.Return(xBuf);
            ArrayPool<double>.Shared.Return(dist2);
            ArrayPool<byte>.Shared.Return(adj);
            ArrayPool<double>.Shared.Return(wBuf);
            ArrayPool<double>.Shared.Return(deg);
            ArrayPool<double>.Shared.Return(centered);
            ArrayPool<double>.Shared.Return(denom);
            ArrayPool<double>.Shared.Return(smooth);
            ArrayPool<double>.Shared.Return(scores);
            if (heapD is not null)
                ArrayPool<double>.Shared.Return(heapD);
            if (heapI is not null)
                ArrayPool<int>.Shared.Return(heapI);
        }
    }

    private static int[] BottomKIndicesSortedDirect(double[] scores, int p, int k)
    {
        if (k <= 0 || p <= 0)
            return Array.Empty<int>();
        if (k >= p)
        {
            var all = new int[p];
            for (int i = 0; i < p; i++)
                all[i] = i;
            return all;
        }

        // Max-heap keeping the k smallest (score, index) pairs; worst is at root
        var heapVal = ArrayPool<double>.Shared.Rent(k);
        var heapIdx = ArrayPool<int>.Shared.Rent(k);
        try
        {
            for (int i = 0; i < k; i++)
            {
                double v = scores[i];
                int pos = i;
                while (pos > 0)
                {
                    int parent = (pos - 1) >> 1;
                    double pv = heapVal[parent];
                    int pi = heapIdx[parent];
                    if (pv > v || (pv == v && pi > i))
                        break;
                    heapVal[pos] = pv;
                    heapIdx[pos] = pi;
                    pos = parent;
                }
                heapVal[pos] = v;
                heapIdx[pos] = i;
            }

            for (int i = k; i < p; i++)
            {
                double v = scores[i];
                double rootV = heapVal[0];
                int rootI = heapIdx[0];
                if (v < rootV || (v == rootV && i < rootI))
                {
                    int pos = 0;
                    while (true)
                    {
                        int left = (pos << 1) + 1;
                        if (left >= k)
                            break;
                        int worst = left;
                        int right = left + 1;
                        if (right < k && (heapVal[right] > heapVal[left] || (heapVal[right] == heapVal[left] && heapIdx[right] > heapIdx[left])))
                            worst = right;
                        double wv = heapVal[worst];
                        int wi = heapIdx[worst];
                        if (v > wv || (v == wv && i > wi))
                            break;
                        heapVal[pos] = wv;
                        heapIdx[pos] = wi;
                        pos = worst;
                    }
                    heapVal[pos] = v;
                    heapIdx[pos] = i;
                }
            }

            var result = new int[k];
            Array.Copy(heapIdx, 0, result, 0, k);
            Array.Sort(result);
            return result;
        }
        finally
        {
            ArrayPool<double>.Shared.Return(heapVal);
            ArrayPool<int>.Shared.Return(heapIdx);
        }
    }

    private static Matrix<T> SelectColumnsDirect(Matrix<T> data, int[] columns)
    {
        int rows = data.Rows;
        int srcCols = data.Columns;
        int dstCols = columns.Length;
        for (int k = 0; k < dstCols; k++)
        {
            if ((uint)columns[k] >= (uint)srcCols)
                throw new ArgumentOutOfRangeException(nameof(data), $"Column index {columns[k]} is out of range [0, {srcCols}).");
        }
        var result = new Matrix<T>(rows, dstCols);
        if (rows == 0 || dstCols == 0)
            return result;

        var srcSpan = data.AsSpan();
        var dstSpan = result.AsWritableSpan();
        for (int i = 0; i < rows; i++)
        {
            int srcRow = i * srcCols;
            int dstRow = i * dstCols;
            for (int j = 0; j < dstCols; j++)
                dstSpan[dstRow + j] = srcSpan[srcRow + columns[j]];
        }
        return result;
    }

    /// <inheritdoc />
    protected override Matrix<T> InverseTransformCore(Matrix<T> data)
    {
        throw new NotSupportedException("LaplacianScoreSelector does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("LaplacianScoreSelector has not been fitted.");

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
