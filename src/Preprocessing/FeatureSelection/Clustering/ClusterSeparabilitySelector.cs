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

namespace AiDotNet.Preprocessing.FeatureSelection.Clustering;

/// <summary>
/// Cluster Separability based Feature Selection.
/// </summary>
/// <remarks>
/// <para>
/// Selects features based on how well they separate natural clusters in the data,
/// measuring the ratio of between-cluster to within-cluster variance.
/// </para>
/// <para><b>For Beginners:</b> Good features should make clusters easy to tell apart.
/// This selector finds features where different groups of data are far from each
/// other but points within each group are close together.
/// </para>
/// </remarks>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class ClusterSeparabilitySelector<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;
    private readonly int _nClusters;

    private Vector<T>? _separabilityScores;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    /// <inheritdoc />
    public int NFeaturesToSelect => _nFeaturesToSelect;
    public int NClusters => _nClusters;
    public Vector<T>? SeparabilityScores => _separabilityScores;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public ClusterSeparabilitySelector(
        int nFeaturesToSelect = 10,
        int nClusters = 3,
        int[]? columnIndices = null)
        : base(columnIndices)
    {
        if (nFeaturesToSelect < 1)
            throw new ArgumentException("Number of features must be at least 1.", nameof(nFeaturesToSelect));

        _nFeaturesToSelect = nFeaturesToSelect;
        _nClusters = nClusters;
    }

    /// <inheritdoc />
    protected override void FitCore(Matrix<T> data)
    {
        _nInputFeatures = data.Columns;
        int n = data.Rows;
        int p = data.Columns;

        if (n > 0 && p > 0 && _nClusters > 0 &&
            Engine.GetType() == typeof(CpuEngine) &&
            !GraphMode.IsActive &&
            GradientTape<T>.Current is null &&
            (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            FitDirectCpu(data, n, p);
            return;
        }

        var X = Tensor<T>.FromMatrix(data);

        // Simple k-means clustering to find natural clusters, then the separability of every feature. Half and
        // BFloat16 run in float and the scores are cast back once: the between- and within-cluster sums pass
        // Half's 65504 (4000 rows at +-20 give 1.6e6) though their ratio does not
        int numToSelect = Math.Min(_nFeaturesToSelect, p);
        if (PreprocessingTensorOps.IsNarrowFloat<T>())
        {
            var wide = X.Cast<float>();
            var wideScores = ComputeSeparability(wide, SimpleKMeans(wide, n, _nClusters), _nClusters);
            _separabilityScores = wideScores.Cast<T>().ToVector();
            _selectedIndices = PreprocessingTensorOps.TopKIndicesSorted(wideScores, numToSelect);
        }
        else if (typeof(T) == typeof(float))
        {
            var wide = X.Cast<double>();
            var wideScores = ComputeSeparability(wide, SimpleKMeans(wide, n, _nClusters), _nClusters);
            _separabilityScores = wideScores.Cast<T>().ToVector();
            _selectedIndices = PreprocessingTensorOps.TopKIndicesSorted(wideScores, numToSelect);
        }
        else
        {
            var scores = ComputeSeparability(X, SimpleKMeans(X, n, _nClusters), _nClusters);
            _separabilityScores = scores.ToVector();
            _selectedIndices = PreprocessingTensorOps.TopKIndicesSorted(scores, numToSelect);
        }

        IsFitted = true;
    }

    private void FitDirectCpu(Matrix<T> data, int n, int p)
    {
        bool isDouble = typeof(T) == typeof(double);
        int k = _nClusters;
        var dataSpan = data.AsSpan();
        ref double dData = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dataSpan));
        ref float fData = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dataSpan));

        double[] centroids = ArrayPool<double>.Shared.Rent(k * p);
        double[] nextCentroids = ArrayPool<double>.Shared.Rent(k * p);
        int[] counts = ArrayPool<int>.Shared.Rent(k);
        int[] labels = ArrayPool<int>.Shared.Rent(n);
        double[] globalMean = ArrayPool<double>.Shared.Rent(p);
        double[] ssw = ArrayPool<double>.Shared.Rent(p);
        double[] scores = ArrayPool<double>.Shared.Rent(p);

        try
        {
            // Initialize centroids by spreading evenly
            for (int c = 0; c < k; c++)
            {
                int srcRow = ((c * n) / k) * p;
                int dstOff = c * p;
                if (isDouble)
                {
                    for (int j = 0; j < p; j++)
                        centroids[dstOff + j] = Unsafe.Add(ref dData, srcRow + j);
                }
                else
                {
                    for (int j = 0; j < p; j++)
                        centroids[dstOff + j] = Unsafe.Add(ref fData, srcRow + j);
                }
            }

            // 10 iterations of k-means
            for (int iter = 0; iter < 10; iter++)
            {
                Array.Clear(counts, 0, k);
                Array.Clear(nextCentroids, 0, k * p);

                for (int i = 0; i < n; i++)
                {
                    int rowOff = i * p;
                    int bestC = 0;
                    double bestDist = double.PositiveInfinity;
                    for (int c = 0; c < k; c++)
                    {
                        int cOff = c * p;
                        double dist = 0.0;
                        if (isDouble)
                        {
                            for (int j = 0; j < p; j++)
                            {
                                double diff = Unsafe.Add(ref dData, rowOff + j) - centroids[cOff + j];
                                dist += diff * diff;
                            }
                        }
                        else
                        {
                            for (int j = 0; j < p; j++)
                            {
                                double diff = Unsafe.Add(ref fData, rowOff + j) - centroids[cOff + j];
                                dist += diff * diff;
                            }
                        }
                        if (dist < bestDist)
                        {
                            bestDist = dist;
                            bestC = c;
                        }
                    }

                    labels[i] = bestC;
                    counts[bestC]++;
                    int dstOff = bestC * p;
                    if (isDouble)
                    {
                        for (int j = 0; j < p; j++)
                            nextCentroids[dstOff + j] += Unsafe.Add(ref dData, rowOff + j);
                    }
                    else
                    {
                        for (int j = 0; j < p; j++)
                            nextCentroids[dstOff + j] += Unsafe.Add(ref fData, rowOff + j);
                    }
                }

                for (int c = 0; c < k; c++)
                {
                    int cOff = c * p;
                    if (counts[c] > 0)
                    {
                        double invC = 1.0 / counts[c];
                        for (int j = 0; j < p; j++)
                            centroids[cOff + j] = nextCentroids[cOff + j] * invC;
                    }
                    else
                    {
                        Array.Clear(centroids, cOff, p);
                    }
                }
            }

            // Global mean from final cluster sums/counts
            Array.Clear(globalMean, 0, p);
            for (int c = 0; c < k; c++)
            {
                int cOff = c * p;
                for (int j = 0; j < p; j++)
                    globalMean[j] += nextCentroids[cOff + j];
            }
            double invN = 1.0 / n;
            for (int j = 0; j < p; j++)
                globalMean[j] *= invN;

            // Within-cluster sum of squares (SSW)
            Array.Clear(ssw, 0, p);
            for (int i = 0; i < n; i++)
            {
                int rowOff = i * p;
                int cOff = labels[i] * p;
                if (isDouble)
                {
                    for (int j = 0; j < p; j++)
                    {
                        double diff = Unsafe.Add(ref dData, rowOff + j) - centroids[cOff + j];
                        ssw[j] += diff * diff;
                    }
                }
                else
                {
                    for (int j = 0; j < p; j++)
                    {
                        double diff = Unsafe.Add(ref fData, rowOff + j) - centroids[cOff + j];
                        ssw[j] += diff * diff;
                    }
                }
            }

            // Between-cluster sum of squares (SSB) and ratio SSB / SSW
            for (int j = 0; j < p; j++)
            {
                double gm = globalMean[j];
                double ssbJ = 0.0;
                for (int c = 0; c < k; c++)
                {
                    if (counts[c] > 0)
                    {
                        double dm = centroids[c * p + j] - gm;
                        ssbJ += dm * dm * counts[c];
                    }
                }
                scores[j] = ssw[j] > 1e-10 ? ssbJ / ssw[j] : 0.0;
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
            _separabilityScores = scoreVec;

            int numToSelect = Math.Min(_nFeaturesToSelect, p);
            int[] order = ArrayPool<int>.Shared.Rent(p);
            try
            {
                for (int j = 0; j < p; j++) order[j] = j;
                Array.Sort(order, 0, p, Comparer<int>.Create((aIdx, bIdx) =>
                {
                    int cmp = scores[bIdx].CompareTo(scores[aIdx]);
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
            ArrayPool<double>.Shared.Return(centroids);
            ArrayPool<double>.Shared.Return(nextCentroids);
            ArrayPool<int>.Shared.Return(counts);
            ArrayPool<int>.Shared.Return(labels);
            ArrayPool<double>.Shared.Return(globalMean);
            ArrayPool<double>.Shared.Return(ssw);
            ArrayPool<double>.Shared.Return(scores);
        }
    }

    private static int[] SimpleKMeans<TC>(Tensor<TC> X, int n, int nClusters)
    {
        var engine = AiDotNet.Tensors.Engines.AiDotNetEngine.Current;

        // Initialize centroids by spreading evenly
        var initial = new int[nClusters];
        for (int k = 0; k < nClusters; k++)
            initial[k] = (k * n) / nClusters;
        var centroids = engine.TensorIndexSelect(X, new Tensor<int>(initial, new[] { nClusters }), 0);

        // Run a few iterations of k-means
        var labels = new int[n];
        for (int iter = 0; iter < 10; iter++)
        {
            // Assign points to nearest centroid (first centroid among ties)
            labels = FeatureScoringTensorOps.FirstArgMinPerRow(FeatureScoringTensorOps.SquaredDistances(X, centroids));

            // Update centroids; an empty cluster's centroid becomes 0
            var membership = PreprocessingTensorOps.ClassOneHot<TC>(labels, nClusters);
            centroids = FeatureScoringTensorOps.GroupMeans(membership, X, out _);
        }

        return labels;
    }

    private static Tensor<TC> ComputeSeparability<TC>(Tensor<TC> X, int[] labels, int nClusters)
    {
        var engine = AiDotNet.Tensors.Engines.AiDotNetEngine.Current;

        int p = X.Shape[1];

        // Cluster means and sizes
        var membership = PreprocessingTensorOps.ClassOneHot<TC>(labels, nClusters);
        var clusterMeans = FeatureScoringTensorOps.GroupMeans(membership, X, out var clusterCounts);

        // Global mean
        var globalMean = engine.ReduceMean(X, new[] { 0 }, true);

        // Between-cluster variance
        var meanDiff = engine.TensorSubtract(clusterMeans, engine.TensorBroadcastTo(globalMean, new[] { nClusters, p }));
        var weighted = engine.TensorMultiply(engine.TensorSquare(meanDiff),
            engine.TensorBroadcastTo(engine.Reshape(clusterCounts, new[] { nClusters, 1 }), new[] { nClusters, p }));
        var ssb = engine.ReduceSum(weighted, new[] { 0 }, false);

        // Within-cluster variance
        var within = engine.TensorSubtract(X, engine.TensorMatMul(membership, clusterMeans));
        var ssw = engine.ReduceSum(engine.TensorSquare(within), new[] { 0 }, false);

        return engine.TensorWhere(engine.TensorGreaterThan(ssw, PreprocessingTensorOps.Tolerance<TC>(1e-10)),
            engine.TensorDivide(ssb, ssw), new Tensor<TC>(new[] { p }));
    }

    public new Matrix<T> FitTransform(Matrix<T> data)
    {
        Fit(data);
        return Transform(data);
    }

    /// <inheritdoc />
    protected override Matrix<T> TransformCore(Matrix<T> data)
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("ClusterSeparabilitySelector has not been fitted.");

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
                    throw new ArgumentOutOfRangeException(
                        nameof(data), "A selected column is outside the input matrix.");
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
        throw new NotSupportedException("ClusterSeparabilitySelector does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("ClusterSeparabilitySelector has not been fitted.");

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
