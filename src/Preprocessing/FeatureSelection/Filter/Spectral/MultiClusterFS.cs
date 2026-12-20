using System.Buffers;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using AiDotNet.Helpers;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Enums;
using AiDotNet.Attributes;

namespace AiDotNet.Preprocessing.FeatureSelection.Filter.Spectral;

/// <summary>
/// Multi-Cluster Feature Selection (MCFS) using spectral analysis for unsupervised feature selection.
/// </summary>
/// <remarks>
/// <para>
/// MCFS uses spectral clustering to discover the underlying cluster structure of the data,
/// then selects features that best preserve this structure. It combines spectral embedding
/// with sparse regression to select informative features.
/// </para>
/// <para><b>For Beginners:</b> MCFS first discovers natural groups (clusters) in your data
/// without knowing the labels. Then it picks features that best explain these groupings.
/// If a feature helps distinguish between clusters, it's selected. This is useful when
/// you have no labels but want to find discriminative features.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type for calculations.</typeparam>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class MultiClusterFS<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;
    private readonly int _nClusters;
    private readonly int _nNeighbors;
    private readonly double _sigma;
    private readonly int? _randomState;

    private Vector<T>? _mcfsScores;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    /// <inheritdoc />
    public int NFeaturesToSelect => _nFeaturesToSelect;
    public int NClusters => _nClusters;
    public Vector<T>? McfsScores => _mcfsScores;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public MultiClusterFS(
        int nFeaturesToSelect = 10,
        int nClusters = 5,
        int nNeighbors = 5,
        double sigma = 1.0,
        int? randomState = null,
        int[]? columnIndices = null)
        : base(columnIndices)
    {
        if (nFeaturesToSelect < 1)
            throw new ArgumentException("Number of features must be at least 1.", nameof(nFeaturesToSelect));

        _nFeaturesToSelect = nFeaturesToSelect;
        _nClusters = nClusters;
        _nNeighbors = nNeighbors;
        _sigma = sigma;
        _randomState = randomState;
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
            FitCoreCpuFast(data, n, p);
            IsFitted = true;
            return;
        }

        var engine = Engine;
        var x = FilterStatisticTensorOps.AsTensor(data);

        var random = _randomState.HasValue
            ? RandomHelper.CreateSeededRandom(_randomState.Value)
            : RandomHelper.CreateSecureRandom();

        // k-NN graph with Gaussian weights exp(-d^2 / (2 sigma^2)) and its normalised affinity D^-1/2 W D^-1/2
        var W = FeatureScoringTensorOps.KnnGaussianAffinity(x, _nNeighbors, 1.0 / (2 * _sigma * _sigma));
        var D = engine.ReduceSum(W, new[] { 1 }, false);
        var dInvSqrt = FilterStatisticTensorOps.GuardedDivide(
            FilterStatisticTensorOps.FilledLike(D, NumOps.One), engine.TensorSqrt(D), Math.Sqrt(1e-10), NumOps.Zero);
        var L = engine.TensorMultiply(W, engine.TensorOuter(dInvSqrt, dInvSqrt));

        // Eigenvectors by power iteration from random starts
        int k = Math.Min(_nClusters, n - 1);
        var starts = FeatureScoringTensorOps.CenteredUniformStarts<T>(random, Math.Max(k, 0), n);
        var eigenvectors = FeatureScoringTensorOps.PowerIteration(L, starts, 50, keepPreviousOnZeroNorm: true);

        // standardised features (population std); score = max_k |f' v_k| / n. A constant feature is centred to 0 and
        // scores 0: keeping its raw values (as master did) scored |c sum(v)| / n, which grows with the constant c and
        // ranked a column of 1000s above every informative feature
        var centered = FilterStatisticTensorOps.CenterColumns(x);
        var std = typeof(T) == typeof(float)
            ? engine.TensorSqrt(FilterStatisticTensorOps.ColumnPopulationVariance(x.Cast<double>())).Cast<T>()
            : engine.TensorSqrt(FilterStatisticTensorOps.ColumnPopulationVariance(x));
        var scale = FilterStatisticTensorOps.GuardedDivide(FilterStatisticTensorOps.FilledLike(std, NumOps.One), std, 1e-10, NumOps.Zero);
        var standardized = engine.TensorMultiply(centered, FilterStatisticTensorOps.RowBroadcast(scale, n));
        var scores = eigenvectors.Count == 0
            ? new Tensor<T>(new[] { p })
            : engine.ReduceMax(engine.TensorDivideScalar(engine.TensorAbs(engine.TensorMatMul(
                engine.TensorTranspose(standardized), engine.TensorConcatenate(eigenvectors.ToArray(), 1))), NumOps.FromDouble(n)),
                new[] { 1 }, false);
        scores = engine.TensorMax(scores, NumOps.Zero);
        _mcfsScores = scores.ToVector();

        // Select features with highest MCFS scores
        _selectedIndices = PreprocessingTensorOps.TopKIndicesSorted(scores, Math.Min(_nFeaturesToSelect, p));

        IsFitted = true;
    }

    private void FitCoreCpuFast(Matrix<T> data, int n, int p)
    {
        bool isDouble = typeof(T) == typeof(double);
        var random = _randomState.HasValue
            ? RandomHelper.CreateSeededRandom(_randomState.Value)
            : RandomHelper.CreateSecureRandom();

        int kEig = Math.Min(_nClusters, n - 1);
        if (kEig <= 0)
        {
            _mcfsScores = new Vector<T>(p);
            int tk = Math.Min(_nFeaturesToSelect, p);
            var sel = new int[tk];
            for (int i = 0; i < tk; i++) sel[i] = i;
            _selectedIndices = sel;
            return;
        }

        int nn = n * n;
        double negCoeff = -1.0 / (2.0 * _sigma * _sigma);
        int kNn = Math.Min(Math.Max(0, _nNeighbors), Math.Max(0, n - 1));

        double[] mat = ArrayPool<double>.Shared.Rent(nn);
        bool[] linked = ArrayPool<bool>.Shared.Rent(nn);
        double[] dInvSqrt = ArrayPool<double>.Shared.Rent(n);
        double[] eigVecs = ArrayPool<double>.Shared.Rent(kEig * n);
        double[] prod = ArrayPool<double>.Shared.Rent(n);
        double[] colBuf = ArrayPool<double>.Shared.Rent(n);
        double[] scores = ArrayPool<double>.Shared.Rent(p);
        int[] order = ArrayPool<int>.Shared.Rent(p);
        int[] bestIdx = ArrayPool<int>.Shared.Rent(Math.Max(1, kNn));
        double[] bestDist = ArrayPool<double>.Shared.Rent(Math.Max(1, kNn));

        try
        {
            ref T xBase = ref MemoryMarshal.GetReference(data.AsSpan());
            if (isDouble)
            {
                ref double xRef = ref Unsafe.As<T, double>(ref xBase);
                for (int i = 0; i < n; i++)
                {
                    mat[i * n + i] = 0.0;
                    int iOff = i * p;
                    for (int j = i + 1; j < n; j++)
                    {
                        int jOff = j * p;
                        double acc = 0.0;
                        for (int f = 0; f < p; f++)
                        {
                            double diff = Unsafe.Add(ref xRef, iOff + f) - Unsafe.Add(ref xRef, jOff + f);
                            acc += diff * diff;
                        }
                        mat[i * n + j] = acc;
                        mat[j * n + i] = acc;
                    }
                }
            }
            else
            {
                ref float xRef = ref Unsafe.As<T, float>(ref xBase);
                for (int i = 0; i < n; i++)
                {
                    mat[i * n + i] = 0.0;
                    int iOff = i * p;
                    for (int j = i + 1; j < n; j++)
                    {
                        int jOff = j * p;
                        double acc = 0.0;
                        for (int f = 0; f < p; f++)
                        {
                            double diff = Unsafe.Add(ref xRef, iOff + f) - Unsafe.Add(ref xRef, jOff + f);
                            acc += diff * diff;
                        }
                        mat[i * n + j] = acc;
                        mat[j * n + i] = acc;
                    }
                }
            }

            Array.Clear(linked, 0, nn);
            if (kNn > 0)
            {
                for (int i = 0; i < n; i++)
                {
                    int count = 0;
                    int rowOff = i * n;
                    for (int j = 0; j < n; j++)
                    {
                        if (j == i) continue;
                        double d = mat[rowOff + j];
                        if (count < kNn)
                        {
                            int pos = count++;
                            while (pos > 0 && (d < bestDist[pos - 1] || (d == bestDist[pos - 1] && j < bestIdx[pos - 1])))
                            {
                                bestDist[pos] = bestDist[pos - 1];
                                bestIdx[pos] = bestIdx[pos - 1];
                                pos--;
                            }
                            bestDist[pos] = d;
                            bestIdx[pos] = j;
                        }
                        else if (d < bestDist[kNn - 1] || (d == bestDist[kNn - 1] && j < bestIdx[kNn - 1]))
                        {
                            int pos = kNn - 1;
                            while (pos > 0 && (d < bestDist[pos - 1] || (d == bestDist[pos - 1] && j < bestIdx[pos - 1])))
                            {
                                bestDist[pos] = bestDist[pos - 1];
                                bestIdx[pos] = bestIdx[pos - 1];
                                pos--;
                            }
                            bestDist[pos] = d;
                            bestIdx[pos] = j;
                        }
                    }

                    for (int m = 0; m < count; m++)
                    {
                        int nb = bestIdx[m];
                        linked[rowOff + nb] = true;
                        linked[nb * n + i] = true;
                    }
                }
            }

            // Build W in-place and compute D^-1/2
            for (int i = 0; i < n; i++)
            {
                int rowOff = i * n;
                double rowSum = 0.0;
                for (int j = 0; j < n; j++)
                {
                    if (linked[rowOff + j])
                    {
                        double w = Math.Exp(mat[rowOff + j] * negCoeff);
                        mat[rowOff + j] = w;
                        rowSum += w;
                    }
                    else
                    {
                        mat[rowOff + j] = 0.0;
                    }
                }
                double sr = Math.Sqrt(rowSum);
                dInvSqrt[i] = sr > 1e-5 ? (1.0 / sr) : 0.0;
            }

            // L = D^-1/2 W D^-1/2 in-place
            for (int i = 0; i < n; i++)
            {
                int rowOff = i * n;
                double di = dInvSqrt[i];
                for (int j = 0; j < n; j++)
                    mat[rowOff + j] *= di * dInvSqrt[j];
            }

            // Draw kEig start vectors in exact same order as CenteredUniformStarts
            for (int s = 0; s < kEig; s++)
            {
                int sOff = s * n;
                for (int i = 0; i < n; i++)
                    eigVecs[sOff + i] = random.NextDouble() - 0.5;
            }

            // Power iteration with Gram-Schmidt deflation (50 iterations, keepPreviousOnZeroNorm = true)
            for (int s = 0; s < kEig; s++)
            {
                int vOff = s * n;
                for (int iter = 0; iter < 50; iter++)
                {
                    for (int i = 0; i < n; i++)
                    {
                        int rowOff = i * n;
                        double acc = 0.0;
                        for (int j = 0; j < n; j++)
                            acc += mat[rowOff + j] * eigVecs[vOff + j];
                        prod[i] = acc;
                    }

                    for (int prev = 0; prev < s; prev++)
                    {
                        int pOff = prev * n;
                        double dot = 0.0;
                        for (int i = 0; i < n; i++)
                            dot += eigVecs[pOff + i] * prod[i];
                        for (int i = 0; i < n; i++)
                            prod[i] -= eigVecs[pOff + i] * dot;
                    }

                    double normSq = 0.0;
                    for (int i = 0; i < n; i++)
                        normSq += prod[i] * prod[i];
                    double norm = Math.Sqrt(normSq);
                    if (norm > 1e-10)
                    {
                        double invNorm = 1.0 / norm;
                        for (int i = 0; i < n; i++)
                            eigVecs[vOff + i] = prod[i] * invNorm;
                    }
                }
            }

            double invN = 1.0 / n;
            for (int f = 0; f < p; f++)
            {
                double sum = 0.0;
                if (isDouble)
                {
                    ref double xRef = ref Unsafe.As<T, double>(ref xBase);
                    for (int i = 0; i < n; i++)
                    {
                        double v = Unsafe.Add(ref xRef, i * p + f);
                        colBuf[i] = v;
                        sum += v;
                    }
                }
                else
                {
                    ref float xRef = ref Unsafe.As<T, float>(ref xBase);
                    for (int i = 0; i < n; i++)
                    {
                        double v = Unsafe.Add(ref xRef, i * p + f);
                        colBuf[i] = v;
                        sum += v;
                    }
                }

                double mean = sum * invN;
                double ss = 0.0;
                for (int i = 0; i < n; i++)
                {
                    double d = colBuf[i] - mean;
                    colBuf[i] = d;
                    ss += d * d;
                }

                double std = Math.Sqrt(ss * invN);
                if (!(std > 1e-10))
                {
                    scores[f] = 0.0;
                    continue;
                }

                double invStd = 1.0 / std;
                for (int i = 0; i < n; i++)
                    colBuf[i] *= invStd;

                double maxScore = 0.0;
                for (int s = 0; s < kEig; s++)
                {
                    int vOff = s * n;
                    double dot = 0.0;
                    for (int i = 0; i < n; i++)
                        dot += colBuf[i] * eigVecs[vOff + i];
                    double sc = Math.Abs(dot) * invN;
                    if (sc > maxScore)
                        maxScore = sc;
                }
                scores[f] = maxScore;
            }

            var scoreVec = new Vector<T>(p);
            if (isDouble)
            {
                ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(scoreVec.AsWritableSpan()));
                for (int f = 0; f < p; f++)
                    Unsafe.Add(ref dst, f) = scores[f];
            }
            else
            {
                ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(scoreVec.AsWritableSpan()));
                for (int f = 0; f < p; f++)
                    Unsafe.Add(ref dst, f) = (float)scores[f];
            }
            _mcfsScores = scoreVec;

            int topK = Math.Min(_nFeaturesToSelect, p);
            for (int f = 0; f < p; f++)
                order[f] = f;
            Array.Sort(order, 0, p, Comparer<int>.Create((a, b) =>
            {
                double va = isDouble ? scores[a] : (float)scores[a];
                double vb = isDouble ? scores[b] : (float)scores[b];
                bool aNan = double.IsNaN(va);
                bool bNan = double.IsNaN(vb);
                if (aNan != bNan) return aNan ? 1 : -1;
                int cmp = vb.CompareTo(va);
                return cmp != 0 ? cmp : a.CompareTo(b);
            }));

            var selected = new int[topK];
            Array.Copy(order, 0, selected, 0, topK);
            Array.Sort(selected);
            _selectedIndices = selected;
        }
        finally
        {
            ArrayPool<double>.Shared.Return(bestDist);
            ArrayPool<int>.Shared.Return(bestIdx);
            ArrayPool<int>.Shared.Return(order);
            ArrayPool<double>.Shared.Return(scores);
            ArrayPool<double>.Shared.Return(colBuf);
            ArrayPool<double>.Shared.Return(prod);
            ArrayPool<double>.Shared.Return(eigVecs);
            ArrayPool<double>.Shared.Return(dInvSqrt);
            ArrayPool<bool>.Shared.Return(linked);
            ArrayPool<double>.Shared.Return(mat);
        }
    }

    /// <inheritdoc />
    protected override Matrix<T> TransformCore(Matrix<T> data)
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("MultiClusterFS has not been fitted.");

        if (Engine.GetType() == typeof(CpuEngine) &&
            !GraphMode.IsActive &&
            GradientTape<T>.Current is null &&
            (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            int rows = data.Rows;
            int cols = data.Columns;
            int outCols = _selectedIndices.Length;
            for (int c = 0; c < outCols; c++)
            {
                if ((uint)_selectedIndices[c] >= (uint)cols)
                    throw new ArgumentOutOfRangeException(nameof(data), $"Column index {_selectedIndices[c]} is out of range [0, {cols}).");
            }
            var result = new Matrix<T>(rows, outCols);
            if (rows > 0 && outCols > 0)
            {
                if (typeof(T) == typeof(double))
                {
                    ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(data.AsSpan()));
                    ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                    for (int r = 0; r < rows; r++)
                    {
                        int srcRow = r * cols;
                        int dstRow = r * outCols;
                        for (int c = 0; c < outCols; c++)
                            Unsafe.Add(ref dst, dstRow + c) = Unsafe.Add(ref src, srcRow + _selectedIndices[c]);
                    }
                }
                else
                {
                    ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(data.AsSpan()));
                    ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                    for (int r = 0; r < rows; r++)
                    {
                        int srcRow = r * cols;
                        int dstRow = r * outCols;
                        for (int c = 0; c < outCols; c++)
                            Unsafe.Add(ref dst, dstRow + c) = Unsafe.Add(ref src, srcRow + _selectedIndices[c]);
                    }
                }
            }
            return result;
        }

        return FilterStatisticTensorOps.SelectColumns(data, _selectedIndices);
    }

    /// <inheritdoc />
    protected override Matrix<T> InverseTransformCore(Matrix<T> data)
    {
        throw new NotSupportedException("MultiClusterFS does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("MultiClusterFS has not been fitted.");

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
