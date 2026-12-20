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
/// SPEC (Spectral Feature Selection) for unsupervised feature selection.
/// </summary>
/// <remarks>
/// <para>
/// SPEC ranks features based on their consistency with the structure of the data
/// as captured by a similarity graph's spectral representation. It uses the
/// eigenvectors of the graph Laplacian to evaluate feature quality.
/// </para>
/// <para>
/// The score is phi3 of Zhao and Liu (2007), "Spectral Feature Selection for Supervised and Unsupervised
/// Learning" (ICML): for the normalised Laplacian <c>L = I - D^-1/2 W D^-1/2</c> of a k-nearest-neighbour Gaussian
/// graph, <c>sum_{j=2..k} (2 - lambda_j) (f^ . xi_j)^2</c> over its smallest eigenpairs (eigenvalues ascending, the
/// trivial first one skipped) with <c>f^ = D^1/2 f / ||D^1/2 f||</c>; <c>k</c> is <c>nEigenvectors</c>. Features
/// that vary smoothly over the graph score highest.
/// </para>
/// <para><b>For Beginners:</b> SPEC builds a graph where similar data points are
/// connected. It then looks at the graph's "shape" (via eigenvectors) and asks:
/// which features align well with this structure? Features that respect the natural
/// groupings in the data get high scores.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type for calculations.</typeparam>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class SPEC<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;
    private readonly int _nNeighbors;
    private readonly double _sigma;
    private readonly int _nEigenvectors;

    private Vector<T>? _specScores;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    /// <inheritdoc />
    public int NFeaturesToSelect => _nFeaturesToSelect;
    public Vector<T>? SpecScores => _specScores;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public SPEC(
        int nFeaturesToSelect = 10,
        int nNeighbors = 5,
        double sigma = 1.0,
        int nEigenvectors = 3,
        int[]? columnIndices = null)
        : base(columnIndices)
    {
        if (nFeaturesToSelect < 1)
            throw new ArgumentException("Number of features must be at least 1.", nameof(nFeaturesToSelect));

        _nFeaturesToSelect = nFeaturesToSelect;
        _nNeighbors = nNeighbors;
        _sigma = sigma;
        _nEigenvectors = nEigenvectors;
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

        // k-nearest-neighbour graph with Gaussian weights exp(-d^2 / (2 sigma^2))
        var W = FeatureScoringTensorOps.KnnGaussianAffinity(x, _nNeighbors, 1.0 / (2 * _sigma * _sigma));
        var D = engine.ReduceSum(W, new[] { 1 }, false);

        // normalised Laplacian L = I - D^-1/2 W D^-1/2 (rows without edges keep only the identity)
        var dInvSqrt = FilterStatisticTensorOps.GuardedDivide(
            FilterStatisticTensorOps.FilledLike(D, NumOps.One), engine.TensorSqrt(D), Math.Sqrt(1e-10), NumOps.Zero);
        var L = engine.TensorSubtract(engine.TensorEye<T>(n), engine.TensorMultiply(W, engine.TensorOuter(dInvSqrt, dInvSqrt)));

        // Zhao and Liu (2007), "Spectral Feature Selection for Supervised and Unsupervised Learning", score phi3:
        // sum over the eigenpairs j = 2..k of L in ascending eigenvalue order of (2 - lambda_j) (f^ . xi_j)^2, with
        // f^ = D^1/2 f / ||D^1/2 f|| (the first eigenpair, lambda = 0 and xi proportional to D^1/2 1, is skipped).
        // Larger is better. k is nEigenvectors, capped at n.
        int k = Math.Min(_nEigenvectors, n);
        Tensor<T> scores;
        if (k < 2 || p == 0)
        {
            scores = new Tensor<T>(new[] { p });
        }
        else
        {
            var (values, vectors) = PreprocessingTensorOps.SymmetricEigh(L);
            var index = engine.TensorArange<int>(1, k, 1);
            var xi = engine.TensorIndexSelect(vectors, index, 1);
            var weight = engine.TensorSubtract(
                FilterStatisticTensorOps.Filled(new[] { k - 1 }, NumOps.FromDouble(2)), engine.TensorIndexSelect(values, index, 0));

            // D^1/2 f, scaled by its largest magnitude before the norm (f^ does not change, and the squares stay
            // inside Half's range); a feature that is 0 on every connected row has no direction and scores 0
            var weighted = engine.TensorMultiply(x, FilterStatisticTensorOps.ColumnBroadcast(engine.TensorSqrt(D), p));
            var largest = PreprocessingTensorOps.ColumnMax(engine.TensorAbs(weighted));
            var scaled = FilterStatisticTensorOps.GuardedDivide(
                weighted, FilterStatisticTensorOps.RowBroadcast(largest, n), 0, NumOps.Zero);
            var norm = engine.TensorSqrt(engine.ReduceSum(engine.TensorSquare(scaled), new[] { 0 }, false));
            var unit = FilterStatisticTensorOps.GuardedDivide(scaled, FilterStatisticTensorOps.RowBroadcast(norm, n), 0, NumOps.Zero);
            var alpha = engine.TensorMatMul(engine.TensorTranspose(unit), xi);
            scores = engine.ReduceSum(
                engine.TensorMultiply(engine.TensorSquare(alpha), FilterStatisticTensorOps.RowBroadcast(weight, p)),
                new[] { 1 }, false);
        }

        _specScores = scores.ToVector();

        _selectedIndices = PreprocessingTensorOps.TopKIndicesSorted(scores, Math.Min(_nFeaturesToSelect, p));

        IsFitted = true;
    }

    private void FitCoreCpuFast(Matrix<T> data, int n, int p)
    {
        bool isDouble = typeof(T) == typeof(double);
        int kEig = Math.Min(_nEigenvectors, n);
        if (kEig < 2)
        {
            var zeroVec = new Vector<T>(p);
            _specScores = zeroVec;
            int tk = Math.Min(_nFeaturesToSelect, p);
            var sel = new int[tk];
            for (int i = 0; i < tk; i++) sel[i] = i;
            _selectedIndices = sel;
            return;
        }

        int nn = n * n;
        double negCoeff = -1.0 / (2.0 * _sigma * _sigma);
        int kNn = Math.Min(Math.Max(0, _nNeighbors), Math.Max(0, n - 1));

        double[] distSq = ArrayPool<double>.Shared.Rent(nn);
        bool[] linked = ArrayPool<bool>.Shared.Rent(nn);
        double[] dArr = ArrayPool<double>.Shared.Rent(n);
        double[] dSqrt = ArrayPool<double>.Shared.Rent(n);
        double[] dInvSqrt = ArrayPool<double>.Shared.Rent(n);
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
                    distSq[i * n + i] = 0.0;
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
                        distSq[i * n + j] = acc;
                        distSq[j * n + i] = acc;
                    }
                }
            }
            else
            {
                ref float xRef = ref Unsafe.As<T, float>(ref xBase);
                for (int i = 0; i < n; i++)
                {
                    distSq[i * n + i] = 0.0;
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
                        distSq[i * n + j] = acc;
                        distSq[j * n + i] = acc;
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
                        double d = distSq[rowOff + j];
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

            // Overwrite distSq with W in-place and compute D
            for (int i = 0; i < n; i++)
            {
                int rowOff = i * n;
                double rowSum = 0.0;
                for (int j = 0; j < n; j++)
                {
                    if (linked[rowOff + j])
                    {
                        double w = Math.Exp(distSq[rowOff + j] * negCoeff);
                        if (!isDouble)
                            w = (float)w;
                        distSq[rowOff + j] = w;
                        rowSum += w;
                    }
                    else
                    {
                        distSq[rowOff + j] = 0.0;
                    }
                }
                dArr[i] = rowSum;
                double sr = Math.Sqrt(rowSum);
                dSqrt[i] = sr;
                dInvSqrt[i] = sr > 1e-5 ? (1.0 / sr) : 0.0;
            }

            var laplacian = new Tensor<T>(new[] { n, n });
            if (isDouble)
            {
                ref double lDst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(laplacian.AsWritableSpan()));
                for (int i = 0; i < n; i++)
                {
                    int rowOff = i * n;
                    double di = dInvSqrt[i];
                    for (int j = 0; j < n; j++)
                    {
                        double val = (i == j ? 1.0 : 0.0) - distSq[rowOff + j] * di * dInvSqrt[j];
                        Unsafe.Add(ref lDst, rowOff + j) = val;
                    }
                }
            }
            else
            {
                ref float lDst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(laplacian.AsWritableSpan()));
                for (int i = 0; i < n; i++)
                {
                    int rowOff = i * n;
                    double di = dInvSqrt[i];
                    for (int j = 0; j < n; j++)
                    {
                        double val = (i == j ? 1.0 : 0.0) - distSq[rowOff + j] * di * dInvSqrt[j];
                        Unsafe.Add(ref lDst, rowOff + j) = (float)val;
                    }
                }
            }

            var (values, vectors) = PreprocessingTensorOps.SymmetricEigh(laplacian);
            int eigCount = kEig - 1;
            double[] eigWeights = ArrayPool<double>.Shared.Rent(eigCount);
            double[] xiCols = ArrayPool<double>.Shared.Rent(eigCount * n);
            try
            {
                if (isDouble)
                {
                    ref double valRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(values.AsSpan()));
                    ref double vecRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(vectors.AsSpan()));
                    for (int m = 0; m < eigCount; m++)
                    {
                        int col = m + 1;
                        eigWeights[m] = 2.0 - Unsafe.Add(ref valRef, col);
                        int dstOff = m * n;
                        for (int i = 0; i < n; i++)
                            xiCols[dstOff + i] = Unsafe.Add(ref vecRef, i * n + col);
                    }
                }
                else
                {
                    ref float valRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(values.AsSpan()));
                    ref float vecRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(vectors.AsSpan()));
                    for (int m = 0; m < eigCount; m++)
                    {
                        int col = m + 1;
                        eigWeights[m] = 2.0 - Unsafe.Add(ref valRef, col);
                        int dstOff = m * n;
                        for (int i = 0; i < n; i++)
                            xiCols[dstOff + i] = Unsafe.Add(ref vecRef, i * n + col);
                    }
                }

                for (int f = 0; f < p; f++)
                {
                    double largest = 0.0;
                    if (isDouble)
                    {
                        ref double xRef = ref Unsafe.As<T, double>(ref xBase);
                        for (int i = 0; i < n; i++)
                        {
                            double wv = Unsafe.Add(ref xRef, i * p + f) * dSqrt[i];
                            colBuf[i] = wv;
                            double av = Math.Abs(wv);
                            if (av > largest) largest = av;
                        }
                    }
                    else
                    {
                        ref float xRef = ref Unsafe.As<T, float>(ref xBase);
                        for (int i = 0; i < n; i++)
                        {
                            double wv = Unsafe.Add(ref xRef, i * p + f) * dSqrt[i];
                            colBuf[i] = wv;
                            double av = Math.Abs(wv);
                            if (av > largest) largest = av;
                        }
                    }

                    if (!(largest > 0.0))
                    {
                        scores[f] = 0.0;
                        continue;
                    }

                    double invLargest = 1.0 / largest;
                    double normSq = 0.0;
                    if (!double.IsInfinity(invLargest))
                    {
                        for (int i = 0; i < n; i++)
                        {
                            double s = colBuf[i] * invLargest;
                            colBuf[i] = s;
                            normSq += s * s;
                        }
                    }
                    else
                    {
                        for (int i = 0; i < n; i++)
                        {
                            double s = colBuf[i] / largest;
                            colBuf[i] = s;
                            normSq += s * s;
                        }
                    }

                    double norm = Math.Sqrt(normSq);
                    if (!(norm > 0.0))
                    {
                        scores[f] = 0.0;
                        continue;
                    }

                    double invNorm = 1.0 / norm;
                    for (int i = 0; i < n; i++)
                        colBuf[i] *= invNorm;

                    double sc = 0.0;
                    for (int m = 0; m < eigCount; m++)
                    {
                        int xiOff = m * n;
                        double dot = 0.0;
                        for (int i = 0; i < n; i++)
                            dot += colBuf[i] * xiCols[xiOff + i];
                        sc += dot * dot * eigWeights[m];
                    }
                    scores[f] = sc;
                }
            }
            finally
            {
                ArrayPool<double>.Shared.Return(xiCols);
                ArrayPool<double>.Shared.Return(eigWeights);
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
            _specScores = scoreVec;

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
            ArrayPool<double>.Shared.Return(dInvSqrt);
            ArrayPool<double>.Shared.Return(dSqrt);
            ArrayPool<double>.Shared.Return(dArr);
            ArrayPool<bool>.Shared.Return(linked);
            ArrayPool<double>.Shared.Return(distSq);
        }
    }

    /// <inheritdoc />
    protected override Matrix<T> TransformCore(Matrix<T> data)
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("SPEC has not been fitted.");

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
        throw new NotSupportedException("SPEC does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("SPEC has not been fitted.");

        var mask = new bool[_nInputFeatures];
        foreach (int idx in _selectedIndices)
            mask[idx] = true;

        return mask;
    }

    /// <inheritdoc />
    public override string[] GetFeatureNamesOut(string[]? inputFeatureNames = null)
    {
        if (_selectedIndices is null) return Array.Empty<string>();

        if (inputFeatureNames is null)
            return _selectedIndices.Select(i => $"Feature{i}").ToArray();

        return _selectedIndices
            .Where(i => i < inputFeatureNames.Length)
            .Select(i => inputFeatureNames[i])
            .ToArray();
    }
}
