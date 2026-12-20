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
/// Multi-Cluster Feature Selection using spectral graph analysis.
/// </summary>
/// <remarks>
/// <para>
/// MCFS uses spectral analysis to find features that preserve the multi-cluster
/// structure in data. It computes cluster indicators via spectral clustering
/// and then selects features using sparse regression with L1 regularization.
/// </para>
/// <para><b>For Beginners:</b> MCFS finds features that help preserve the natural
/// groupings (clusters) in your data. It first discovers hidden cluster structures
/// using spectral methods, then picks features that best capture those clusters.
/// Great when you don't have labels but want features that preserve data structure.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type for calculations.</typeparam>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class MCFS<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;
    private readonly int _nClusters;
    private readonly int _nNeighbors;
    private readonly double _alpha;
    private readonly int? _randomState;

    private Vector<T>? _mcfsScores;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    /// <inheritdoc />
    public int NFeaturesToSelect => _nFeaturesToSelect;
    public Vector<T>? MCFSScores => _mcfsScores;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public MCFS(
        int nFeaturesToSelect = 10,
        int nClusters = 5,
        int nNeighbors = 5,
        double alpha = 1.0,
        int? randomState = null,
        int[]? columnIndices = null)
        : base(columnIndices)
    {
        if (nFeaturesToSelect < 1)
            throw new ArgumentException("Number of features must be at least 1.", nameof(nFeaturesToSelect));
        if (nClusters < 2)
            throw new ArgumentException("Number of clusters must be at least 2.", nameof(nClusters));

        _nFeaturesToSelect = nFeaturesToSelect;
        _nClusters = nClusters;
        _nNeighbors = nNeighbors;
        _alpha = alpha;
        _randomState = randomState;
    }

    /// <inheritdoc />
    protected override void FitCore(Matrix<T> data)
    {
        _nInputFeatures = data.Columns;
        int n = data.Rows;
        int p = data.Columns;

        if (Engine.GetType() == typeof(CpuEngine)
            && !GraphMode.IsActive
            && GradientTape<T>.Current is null
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            FitCpuFast(data, n, p);
            return;
        }

        var engine = Engine;
        var x = FilterStatisticTensorOps.AsTensor(data);

        // k-NN affinity graph with heat-kernel weights exp(-d^2 / (2 sigma_i^2)), sigma_i the mean distance from
        // instance i to its k neighbours (1 when that is 0); symmetrised with the larger weight. The exponent is
        // (d / sigma_i)^2 / 2, divided before it is squared: d^2 and sigma_i^2 overflow Half once the distances pass
        // 256 (inf / inf = NaN, and NaN times the 0 of the neighbour mask stayed NaN). The neighbour distances are
        // picked with a where, not a mask product, and the sigma cut-off is one Half can hold (1e-10 is 0 there).
        var distances = engine.TensorCDist(x, x, 2.0);
        var neighbours = FeatureScoringTensorOps.KnnMask(distances, _nNeighbors);
        var neighbourCount = engine.ReduceSum(neighbours, new[] { 1 }, false);
        var sigma = FilterStatisticTensorOps.GuardedDivide(
            engine.ReduceSum(FeatureScoringTensorOps.KeepOrFill(distances, neighbours, NumOps.Zero), new[] { 1 }, false),
            neighbourCount, 0.0, NumOps.Zero);
        sigma = engine.TensorWhere(engine.TensorLessThan(sigma, FeatureScoringTensorOps.Tiny<T>(1e-10)),
            FilterStatisticTensorOps.FilledLike(sigma, NumOps.One), sigma);
        var scaledDistance = engine.TensorDivide(distances, FilterStatisticTensorOps.ColumnBroadcast(sigma, n));
        var kernel = engine.TensorExp(
            engine.TensorMultiplyScalar(engine.TensorSquare(scaledDistance), NumOps.FromDouble(-0.5)));
        var directed = FeatureScoringTensorOps.KeepOrFill(kernel, neighbours, NumOps.Zero);
        var affinity = engine.TensorMax(directed, engine.TensorTranspose(directed));

        var propagation = Propagation(affinity);

        // Bottom k eigenvectors of L (cluster indicators): power iteration on I - L from random starts
        var rand = _randomState.HasValue
            ? RandomHelper.CreateSeededRandom(_randomState.Value)
            : RandomHelper.CreateSecureRandom();
        var starts = FeatureScoringTensorOps.CenteredUniformStarts<T>(rand, _nClusters, n);
        var indicators = engine.TensorConcatenate(
            FeatureScoringTensorOps.PowerIteration(propagation, starts, 100, keepPreviousOnZeroNorm: false).ToArray(), 1);

        // Per feature and cluster indicator the regression coefficient cov / var, soft-thresholded by alpha / n;
        // score = the norm of those coefficients over the clusters. Each feature is divided by its largest deviation
        // s first, cov(x, u) / var(x) = cov(x / s, u) / var(x / s) / s: the raw sum of squares overflowed Half once
        // the deviations passed a few hundred (var = inf scored the feature 0). A feature counts when its sum of
        // squared deviations is above 1e-10, i.e. s sqrt(sum (x / s)^2) is above 1e-5.
        var deviation = FilterStatisticTensorOps.CenterColumns(x);
        var spread = engine.ReduceMax(engine.TensorAbs(deviation), new[] { 0 }, false);
        var safeSpread = engine.TensorWhere(
            engine.TensorGreaterThan(spread, NumOps.Zero), spread, FilterStatisticTensorOps.FilledLike(spread, NumOps.One));
        var centered = engine.TensorDivide(deviation, FilterStatisticTensorOps.RowBroadcast(safeSpread, n));
        var centeredIndicators = FilterStatisticTensorOps.CenterColumns(indicators);
        var covariance = engine.TensorMatMul(engine.TensorTranspose(centered), centeredIndicators);
        var variance = engine.ReduceSum(engine.TensorSquare(centered), new[] { 0 }, false);
        var informativeFeature = engine.TensorGreaterThan(
            engine.TensorMultiply(spread, engine.TensorSqrt(variance)), NumOps.FromDouble(1e-5));
        var safeVariance = engine.TensorWhere(
            engine.TensorGreaterThan(variance, NumOps.Zero), variance, FilterStatisticTensorOps.FilledLike(variance, NumOps.One));
        var coefficient = engine.TensorAbs(engine.TensorDivide(
            engine.TensorDivide(covariance, FilterStatisticTensorOps.ColumnBroadcast(safeVariance, _nClusters)),
            FilterStatisticTensorOps.ColumnBroadcast(safeSpread, _nClusters)));
        var sparse = engine.TensorMax(engine.TensorSubtractScalar(coefficient, NumOps.FromDouble(_alpha / n)), NumOps.Zero);
        var informative = FilterStatisticTensorOps.ColumnBroadcast(informativeFeature, _nClusters);
        var scores = engine.TensorSqrt(engine.ReduceSum(
            engine.TensorSquare(engine.TensorMultiply(sparse, informative)), new[] { 1 }, false));
        _mcfsScores = scores.ToVector();

        // Select top features
        _selectedIndices = PreprocessingTensorOps.TopKIndicesSorted(scores, Math.Min(_nFeaturesToSelect, p));

        IsFitted = true;
    }

    public new Matrix<T> FitTransform(Matrix<T> data)
    {
        FitCore(data);
        return Transform(data);
    }

    /// <summary>
    /// I - L for the normalised Laplacian L = I - D^-1/2 A D^-1/2 of an affinity [n, n] (degrees offset by 1e-10),
    /// scaled by rows then columns: for an isolated sample the outer product of the two 1/sqrt(eps) factors
    /// overflows Half and 0 * inf gave NaN, and 1e-10 itself is 0 in Half.
    /// </summary>
    internal static Tensor<T> Propagation(Tensor<T> affinity)
    {
        var engine = AiDotNetEngine.Current;
        int n = affinity.Shape[0];
        var degreeScale = engine.TensorReciprocal(engine.TensorSqrt(
            engine.TensorAddScalar(engine.ReduceSum(affinity, new[] { 1 }, false), FeatureScoringTensorOps.Tiny<T>(1e-10))));
        var rows = engine.TensorMultiply(
            affinity, engine.TensorBroadcastTo(engine.Reshape(degreeScale, new[] { n, 1 }), new[] { n, n }));
        return engine.TensorMultiply(
            rows, engine.TensorBroadcastTo(engine.Reshape(degreeScale, new[] { 1, n }), new[] { n, n }));
    }

    /// <inheritdoc />
    protected override Matrix<T> TransformCore(Matrix<T> data)
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("MCFS has not been fitted.");

        if (Engine.GetType() == typeof(CpuEngine)
            && !GraphMode.IsActive
            && GradientTape<T>.Current is null
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            return SelectColumnsCpuFast(data, _selectedIndices);
        }

        return FilterStatisticTensorOps.SelectColumns(data, _selectedIndices);
    }

    private void FitCpuFast(Matrix<T> data, int n, int p)
    {
        if (n == 0 || p == 0)
        {
            _mcfsScores = new Vector<T>(p);
            int numSel = Math.Min(_nFeaturesToSelect, p);
            var sel = new int[numSel];
            for (int k = 0; k < numSel; k++) sel[k] = k;
            _selectedIndices = sel;
            IsFitted = true;
            return;
        }

        bool isDouble = typeof(T) == typeof(double);
        int kClusters = _nClusters;
        int kNbrs = Math.Min(_nNeighbors, Math.Max(0, n - 1));
        int nn = n * n;

        double[] xBuf = ArrayPool<double>.Shared.Rent(n * p);
        double[] dist = ArrayPool<double>.Shared.Rent(nn);
        double[] directed = ArrayPool<double>.Shared.Rent(nn);
        double[] prop = ArrayPool<double>.Shared.Rent(nn);
        double[] degScale = ArrayPool<double>.Shared.Rent(n);
        double[] rowDists = ArrayPool<double>.Shared.Rent(n);
        int[] rowIdx = ArrayPool<int>.Shared.Rent(n);
        double[] indicators = ArrayPool<double>.Shared.Rent(kClusters * n);
        double[] vCur = ArrayPool<double>.Shared.Rent(n);
        double[] vProd = ArrayPool<double>.Shared.Rent(n);
        double[] scores = ArrayPool<double>.Shared.Rent(p);
        int[] order = ArrayPool<int>.Shared.Rent(p);
        try
        {
            if (isDouble)
            {
                ReadOnlySpan<double> src = Unsafe.As<Matrix<double>>(data).AsSpan();
                src.CopyTo(xBuf.AsSpan(0, n * p));
            }
            else
            {
                ReadOnlySpan<float> src = Unsafe.As<Matrix<float>>(data).AsSpan();
                for (int i = 0; i < n * p; i++) xBuf[i] = src[i];
            }

            // Pairwise Euclidean distances
            for (int i = 0; i < n; i++)
            {
                dist[i * n + i] = 0.0;
                int rowI = i * p;
                for (int m = i + 1; m < n; m++)
                {
                    int rowM = m * p;
                    double sumSq = 0.0;
                    for (int j = 0; j < p; j++)
                    {
                        double d = xBuf[rowI + j] - xBuf[rowM + j];
                        sumSq += d * d;
                    }
                    double euclidean = Math.Sqrt(sumSq);
                    dist[i * n + m] = euclidean;
                    dist[m * n + i] = euclidean;
                }
            }

            Array.Clear(directed, 0, nn);
            for (int i = 0; i < n; i++)
            {
                int rowOff = i * n;
                int cnt = 0;
                for (int m = 0; m < n; m++)
                {
                    if (m == i) continue;
                    rowDists[cnt] = dist[rowOff + m];
                    rowIdx[cnt] = m;
                    cnt++;
                }

                if (kNbrs > 0 && cnt > 0)
                {
                    // Partial selection sort for kNbrs smallest (ties to lower index)
                    int actualK = Math.Min(kNbrs, cnt);
                    for (int a = 0; a < actualK; a++)
                    {
                        int best = a;
                        double bestD = rowDists[a];
                        int bestIdx = rowIdx[a];
                        for (int b = a + 1; b < cnt; b++)
                        {
                            double bd = rowDists[b];
                            int bi = rowIdx[b];
                            if (bd < bestD || (bd == bestD && bi < bestIdx))
                            {
                                best = b;
                                bestD = bd;
                                bestIdx = bi;
                            }
                        }
                        if (best != a)
                        {
                            rowDists[best] = rowDists[a];
                            rowDists[a] = bestD;
                            rowIdx[best] = rowIdx[a];
                            rowIdx[a] = bestIdx;
                        }
                    }

                    double distSum = 0.0;
                    for (int a = 0; a < actualK; a++) distSum += rowDists[a];
                    double sigma = distSum / actualK;
                    if (sigma < 1e-10) sigma = 1.0;
                    double invSigma = 1.0 / sigma;

                    for (int a = 0; a < actualK; a++)
                    {
                        double scaled = rowDists[a] * invSigma;
                        directed[rowOff + rowIdx[a]] = Math.Exp(-0.5 * scaled * scaled);
                    }
                }
            }

            // Symmetrize with max and compute propagation D^-1/2 A D^-1/2
            for (int i = 0; i < n; i++)
            {
                int rowOff = i * n;
                double deg = 0.0;
                for (int m = 0; m < n; m++)
                {
                    double a1 = directed[rowOff + m];
                    double a2 = directed[m * n + i];
                    double w = a1 >= a2 ? a1 : a2;
                    prop[rowOff + m] = w;
                    deg += w;
                }
                degScale[i] = 1.0 / Math.Sqrt(deg + 1e-10);
            }

            for (int i = 0; i < n; i++)
            {
                int rowOff = i * n;
                double di = degScale[i];
                for (int m = 0; m < n; m++)
                    prop[rowOff + m] *= di * degScale[m];
            }

            // Random starts matching FeatureScoringTensorOps.CenteredUniformStarts
            var rand = _randomState.HasValue
                ? RandomHelper.CreateSeededRandom(_randomState.Value)
                : RandomHelper.CreateSecureRandom();
            for (int c = 0; c < kClusters; c++)
            {
                int cOff = c * n;
                for (int i = 0; i < n; i++)
                    indicators[cOff + i] = rand.NextDouble() - 0.5;
            }

            // Power iteration (100 steps, keepPreviousOnZeroNorm: false)
            for (int c = 0; c < kClusters; c++)
            {
                int cOff = c * n;
                Array.Copy(indicators, cOff, vCur, 0, n);
                for (int iter = 0; iter < 100; iter++)
                {
                    for (int i = 0; i < n; i++)
                    {
                        int rowOff = i * n;
                        double sum = 0.0;
                        for (int m = 0; m < n; m++)
                            sum += prop[rowOff + m] * vCur[m];
                        vProd[i] = sum;
                    }

                    for (int prev = 0; prev < c; prev++)
                    {
                        int pOff = prev * n;
                        double dot = 0.0;
                        for (int i = 0; i < n; i++)
                            dot += indicators[pOff + i] * vProd[i];
                        for (int i = 0; i < n; i++)
                            vProd[i] -= dot * indicators[pOff + i];
                    }

                    double normSq = 0.0;
                    for (int i = 0; i < n; i++)
                        normSq += vProd[i] * vProd[i];
                    double norm = Math.Sqrt(normSq);
                    if (norm > 1e-10)
                    {
                        double invNorm = 1.0 / norm;
                        for (int i = 0; i < n; i++)
                            vCur[i] = vProd[i] * invNorm;
                    }
                    else
                    {
                        Array.Copy(vProd, 0, vCur, 0, n);
                    }
                }
                Array.Copy(vCur, 0, indicators, cOff, n);
            }

            // Center indicators per cluster
            double invN = 1.0 / n;
            for (int c = 0; c < kClusters; c++)
            {
                int cOff = c * n;
                double mean = 0.0;
                for (int i = 0; i < n; i++) mean += indicators[cOff + i];
                mean *= invN;
                for (int i = 0; i < n; i++) indicators[cOff + i] -= mean;
            }

            // Per-feature sparse regression score
            double alphaOverN = _alpha * invN;
            for (int j = 0; j < p; j++)
            {
                order[j] = j;
                double mean = 0.0;
                for (int i = 0; i < n; i++) mean += xBuf[i * p + j];
                mean *= invN;

                double spread = 0.0;
                for (int i = 0; i < n; i++)
                {
                    double dev = xBuf[i * p + j] - mean;
                    vCur[i] = dev;
                    double ad = Math.Abs(dev);
                    if (ad > spread) spread = ad;
                }

                double safeSpread = spread > 0.0 ? spread : 1.0;
                double invSpread = 1.0 / safeSpread;
                double variance = 0.0;
                for (int i = 0; i < n; i++)
                {
                    double u = vCur[i] * invSpread;
                    vCur[i] = u;
                    variance += u * u;
                }

                if (!(spread * Math.Sqrt(variance) > 1e-5))
                {
                    scores[j] = 0.0;
                    continue;
                }

                double invDenom = 1.0 / ((variance > 0.0 ? variance : 1.0) * safeSpread);
                double scoreSq = 0.0;
                for (int c = 0; c < kClusters; c++)
                {
                    int cOff = c * n;
                    double cov = 0.0;
                    for (int i = 0; i < n; i++)
                        cov += vCur[i] * indicators[cOff + i];
                    double coeff = Math.Abs(cov * invDenom);
                    double sp = coeff - alphaOverN;
                    if (sp > 0.0)
                        scoreSq += sp * sp;
                }
                scores[j] = Math.Sqrt(scoreSq);
            }

            var scoreVec = new Vector<T>(p);
            if (isDouble)
            {
                Span<double> dst = Unsafe.As<Vector<double>>(scoreVec).AsWritableSpan();
                for (int j = 0; j < p; j++) dst[j] = scores[j];
            }
            else
            {
                Span<float> dst = Unsafe.As<Vector<float>>(scoreVec).AsWritableSpan();
                for (int j = 0; j < p; j++) dst[j] = (float)scores[j];
            }

            Array.Sort(order, 0, p, Comparer<int>.Create((i1, i2) =>
            {
                int cmp = scores[i2].CompareTo(scores[i1]);
                return cmp != 0 ? cmp : i1.CompareTo(i2);
            }));

            int numToSelect = Math.Min(_nFeaturesToSelect, p);
            var selected = new int[numToSelect];
            for (int k = 0; k < numToSelect; k++)
                selected[k] = order[k];
            Array.Sort(selected);

            _mcfsScores = scoreVec;
            _selectedIndices = selected;
            IsFitted = true;
        }
        finally
        {
            ArrayPool<double>.Shared.Return(xBuf);
            ArrayPool<double>.Shared.Return(dist);
            ArrayPool<double>.Shared.Return(directed);
            ArrayPool<double>.Shared.Return(prop);
            ArrayPool<double>.Shared.Return(degScale);
            ArrayPool<double>.Shared.Return(rowDists);
            ArrayPool<int>.Shared.Return(rowIdx);
            ArrayPool<double>.Shared.Return(indicators);
            ArrayPool<double>.Shared.Return(vCur);
            ArrayPool<double>.Shared.Return(vProd);
            ArrayPool<double>.Shared.Return(scores);
            ArrayPool<int>.Shared.Return(order);
        }
    }

    private static Matrix<T> SelectColumnsCpuFast(Matrix<T> data, int[] selectedIndices)
    {
        int n = data.Rows;
        int p = data.Columns;
        int k = selectedIndices.Length;
        var result = new Matrix<T>(n, k);
        if (n == 0 || k == 0)
            return result;

        if (typeof(T) == typeof(double))
        {
            ReadOnlySpan<double> src = Unsafe.As<Matrix<double>>(data).AsSpan();
            Span<double> dst = Unsafe.As<Matrix<double>>(result).AsWritableSpan();
            ref double srcRef = ref MemoryMarshal.GetReference(src);
            ref double dstRef = ref MemoryMarshal.GetReference(dst);
            for (int i = 0; i < n; i++)
            {
                int sRow = i * p;
                int dRow = i * k;
                for (int c = 0; c < k; c++)
                    Unsafe.Add(ref dstRef, dRow + c) = Unsafe.Add(ref srcRef, sRow + selectedIndices[c]);
            }
        }
        else
        {
            ReadOnlySpan<float> src = Unsafe.As<Matrix<float>>(data).AsSpan();
            Span<float> dst = Unsafe.As<Matrix<float>>(result).AsWritableSpan();
            ref float srcRef = ref MemoryMarshal.GetReference(src);
            ref float dstRef = ref MemoryMarshal.GetReference(dst);
            for (int i = 0; i < n; i++)
            {
                int sRow = i * p;
                int dRow = i * k;
                for (int c = 0; c < k; c++)
                    Unsafe.Add(ref dstRef, dRow + c) = Unsafe.Add(ref srcRef, sRow + selectedIndices[c]);
            }
        }

        return result;
    }

    /// <inheritdoc />
    protected override Matrix<T> InverseTransformCore(Matrix<T> data)
    {
        throw new NotSupportedException("MCFS does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("MCFS has not been fitted.");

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
