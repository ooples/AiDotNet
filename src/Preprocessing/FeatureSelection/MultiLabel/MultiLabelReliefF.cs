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
using AiDotNet.Preprocessing.FeatureSelection.Helpers;

namespace AiDotNet.Preprocessing.FeatureSelection.MultiLabel;

/// <summary>
/// Multi-Label ReliefF for multi-label feature selection.
/// </summary>
/// <remarks>
/// <para>
/// Multi-Label ReliefF extends the ReliefF algorithm to handle multi-label
/// classification problems where each instance can belong to multiple classes
/// simultaneously. It considers label correlations when computing feature weights.
/// </para>
/// <para><b>For Beginners:</b> In multi-label problems (like tagging photos with
/// multiple keywords), a single image might be "sunset", "beach", and "romantic"
/// all at once. This algorithm finds features that help distinguish between
/// different label combinations, not just individual labels.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type for calculations.</typeparam>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class MultiLabelReliefF<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, ISupervisedFeatureSelector<T>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;
    private readonly int _nNeighbors;
    private readonly int _nIterations;
    private readonly int? _randomState;

    private Vector<T>? _featureWeights;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    /// <inheritdoc />
    public int NFeaturesToSelect => _nFeaturesToSelect;
    public int NNeighbors => _nNeighbors;
    public int NIterations => _nIterations;
    public Vector<T>? FeatureWeights => _featureWeights;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public MultiLabelReliefF(
        int nFeaturesToSelect = 10,
        int nNeighbors = 10,
        int nIterations = 100,
        int? randomState = null,
        int[]? columnIndices = null)
        : base(columnIndices)
    {
        if (nFeaturesToSelect < 1)
            throw new ArgumentException("Number of features must be at least 1.", nameof(nFeaturesToSelect));
        if (nNeighbors < 1)
            throw new ArgumentException("Number of neighbors must be at least 1.", nameof(nNeighbors));

        _nFeaturesToSelect = nFeaturesToSelect;
        _nNeighbors = nNeighbors;
        _nIterations = nIterations;
        _randomState = randomState;
    }

    /// <inheritdoc />
    protected override void FitCore(Matrix<T> data)
    {
        throw new InvalidOperationException(
            "MultiLabelReliefF requires label matrix. Use Fit(Matrix<T> data, Matrix<T> labels) instead.");
    }

    public void Fit(Matrix<T> data, Matrix<T> labels)
    {
        if (data.Rows != labels.Rows)
            throw new ArgumentException("Number of samples must match between data and labels.");

        _nInputFeatures = data.Columns;
        int n = data.Rows;
        int p = data.Columns;
        int numLabels = labels.Columns;

        if (n > 0 && p > 0 && numLabels > 0
            && Engine.GetType() == typeof(CpuEngine)
            && !GraphMode.IsActive
            && GradientTape<T>.Current is null
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            FitCpuFast(data, labels, n, p, numLabels);
            return;
        }

        var random = _randomState.HasValue
            ? RandomHelper.CreateSeededRandom(_randomState.Value)
            : RandomHelper.CreateSecureRandom();

        var engine = Engine;

        // Binary label vectors for each instance, and how many labels each one has
        var labelVectors = engine.TensorGreaterThan(Tensor<T>.FromMatrix(labels), NumOps.FromDouble(0.5)); // [n, L]
        var labelCounts = engine.ReduceSum(labelVectors, new[] { 1 }, false); // [n]

        // ReliefF differences are scaled by the feature range (Kononenko 1994); a constant feature never differs
        var X = Tensor<T>.FromMatrix(data);
        var range = engine.Reshape(engine.TensorSubtract(PreprocessingTensorOps.ColumnMax(X), PreprocessingTensorOps.ColumnMin(X)), new[] { 1, p });
        var safeRange = engine.TensorWhere(engine.TensorGreaterThan(range, NumOps.Zero), range, PreprocessingTensorOps.Filled(new[] { 1, p }, NumOps.One));
        var scaled = engine.TensorDivide(X, safeRange);

        var weights = new Tensor<T>(new[] { 1, p });
        var everyRow = PreprocessingTensorOps.Filled(new[] { n }, NumOps.One);
        T half = NumOps.FromDouble(0.5);

        // Main ReliefF loop
        int numIterations = Math.Min(_nIterations, n);
        for (int iter = 0; iter < numIterations; iter++)
        {
            int idx = random.Next(n);
            var notSelf = engine.TensorSubtract(everyRow, FeatureSelectionTensorOps.OneHot<T>(idx, n));

            // Jaccard label similarity with every other instance
            var own = engine.TensorSlice(labelVectors, new[] { idx, 0 }, new[] { 1, numLabels });
            var intersection = engine.Reshape(engine.TensorMatMul(labelVectors, engine.TensorTranspose(own)), new[] { n });
            var union = engine.TensorSubtract(
                engine.TensorAdd(labelCounts, engine.TensorBroadcastTo(engine.TensorSlice(labelCounts, new[] { idx }, new[] { 1 }), new[] { n })),
                intersection);
            var hasUnion = engine.TensorGreaterThan(union, NumOps.Zero);
            var similarity = engine.TensorWhere(hasUnion,
                engine.TensorDivide(intersection, engine.TensorWhere(hasUnion, union, everyRow)), new Tensor<T>(new[] { n }));

            // Euclidean distances over the range-scaled features (larger closeness = nearer)
            var differences = engine.TensorAbs(engine.TensorSubtract(
                scaled, engine.TensorBroadcastTo(engine.TensorSlice(scaled, new[] { idx, 0 }, new[] { 1, p }), new[] { n, p })));
            var closeness = engine.TensorNegate(engine.TensorSqrt(engine.ReduceSum(engine.TensorSquare(differences), new[] { 1 }, false)));

            // Nearest hits (similar labels) and nearest misses (dissimilar labels), ties by index
            var similar = engine.TensorGreaterThan(similarity, half);
            var hits = FeatureSelectionTensorOps.TopKWhere(closeness, engine.TensorMultiply(notSelf, similar), _nNeighbors);
            var misses = FeatureSelectionTensorOps.TopKWhere(closeness, engine.TensorMultiply(notSelf, PreprocessingTensorOps.OneMinus(similar)), _nNeighbors);

            // Update feature weights: each neighbour's difference weighted by (1 - similarity)
            var dissimilarity = PreprocessingTensorOps.OneMinus(similarity);
            var hitContrib = NeighbourContribution(differences, dissimilarity, hits, p);
            var missContrib = NeighbourContribution(differences, dissimilarity, misses, p);
            weights = engine.TensorAdd(weights, engine.TensorSubtract(
                engine.TensorDivideScalar(missContrib, FeatureSelectionTensorOps.Count<T>(Math.Max(1, misses.Length))),
                engine.TensorDivideScalar(hitContrib, FeatureSelectionTensorOps.Count<T>(Math.Max(1, hits.Length)))));
        }

        // Normalize weights
        var featureWeights = engine.Reshape(engine.TensorDivideScalar(weights, FeatureSelectionTensorOps.Count<T>(numIterations)), new[] { p });
        _featureWeights = featureWeights.ToVector();

        // Select top features
        int numToSelect = Math.Min(_nFeaturesToSelect, p);
        _selectedIndices = PreprocessingTensorOps.TopKIndicesSorted(featureWeights, numToSelect);

        IsFitted = true;
    }

    /// <summary>Sum over the neighbours of |difference| * (1 - similarity), per feature ([1, p]).</summary>
    private Tensor<T> NeighbourContribution(Tensor<T> differences, Tensor<T> dissimilarity, int[] neighbours, int p)
    {
        var engine = Engine;
        if (neighbours.Length == 0)
            return new Tensor<T>(new[] { 1, p });

        var index = new Tensor<int>(neighbours, new[] { neighbours.Length });
        var rows = engine.TensorIndexSelect(differences, index, 0); // [k, p]
        var factor = engine.Reshape(engine.TensorIndexSelect(dissimilarity, index, 0), new[] { 1, neighbours.Length });
        return engine.TensorMatMul(factor, rows);
    }

    /// <inheritdoc />
    public void Fit(Matrix<T> data, Vector<T> target)
    {
        // Convert single-label to multi-label format: one indicator column per distinct (rounded) label, ascending
        var classIds = FeatureSelectionInformationOps.ClassIndices(Engine.TensorRound(Tensor<T>.FromVector(target)), out int numLabels);
        var indicators = Engine.TensorOneHot<T>(classIds, numLabels);
        Fit(data, indicators.ToMatrix());
    }

    public Matrix<T> FitTransform(Matrix<T> data, Matrix<T> labels)
    {
        Fit(data, labels);
        return Transform(data);
    }

    public Matrix<T> FitTransform(Matrix<T> data, Vector<T> target)
    {
        Fit(data, target);
        return Transform(data);
    }

    /// <inheritdoc />
    protected override Matrix<T> TransformCore(Matrix<T> data)
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("MultiLabelReliefF has not been fitted.");

        if (Engine.GetType() == typeof(CpuEngine)
            && !GraphMode.IsActive
            && GradientTape<T>.Current is null
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            return SelectColumnsCpuFast(data, _selectedIndices);
        }

        return PreprocessingTensorOps.SelectColumns(data, _selectedIndices);
    }

    private void FitCpuFast(Matrix<T> data, Matrix<T> labels, int n, int p, int numLabels)
    {
        var random = _randomState.HasValue
            ? RandomHelper.CreateSeededRandom(_randomState.Value)
            : RandomHelper.CreateSecureRandom();

        byte[] labelBin = ArrayPool<byte>.Shared.Rent(n * numLabels);
        int[] labelCounts = ArrayPool<int>.Shared.Rent(n);
        double[] scaled = ArrayPool<double>.Shared.Rent(n * p);
        double[] weights = ArrayPool<double>.Shared.Rent(p);
        double[] similarity = ArrayPool<double>.Shared.Rent(n);
        double[] closeness = ArrayPool<double>.Shared.Rent(n);
        int[] hitBuf = ArrayPool<int>.Shared.Rent(n);
        int[] missBuf = ArrayPool<int>.Shared.Rent(n);
        try
        {
            var dataSpan = data.AsSpan();
            var labelSpan = labels.AsSpan();

            if (typeof(T) == typeof(double))
            {
                ref double lRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(labelSpan));
                for (int r = 0; r < n; r++)
                {
                    int rowOff = r * numLabels;
                    int cnt = 0;
                    for (int l = 0; l < numLabels; l++)
                    {
                        byte b = Unsafe.Add(ref lRef, rowOff + l) > 0.5 ? (byte)1 : (byte)0;
                        labelBin[rowOff + l] = b;
                        cnt += b;
                    }
                    labelCounts[r] = cnt;
                }

                ref double dRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dataSpan));
                for (int j = 0; j < p; j++)
                {
                    double cMin = double.PositiveInfinity, cMax = double.NegativeInfinity;
                    for (int r = 0; r < n; r++)
                    {
                        double v = Unsafe.Add(ref dRef, r * p + j);
                        if (v < cMin) cMin = v;
                        if (v > cMax) cMax = v;
                    }
                    double rng = cMax - cMin;
                    double invRange = rng > 0.0 ? 1.0 / rng : 1.0;
                    for (int r = 0; r < n; r++)
                        scaled[r * p + j] = Unsafe.Add(ref dRef, r * p + j) * invRange;
                }
            }
            else
            {
                ref float lRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(labelSpan));
                for (int r = 0; r < n; r++)
                {
                    int rowOff = r * numLabels;
                    int cnt = 0;
                    for (int l = 0; l < numLabels; l++)
                    {
                        byte b = Unsafe.Add(ref lRef, rowOff + l) > 0.5f ? (byte)1 : (byte)0;
                        labelBin[rowOff + l] = b;
                        cnt += b;
                    }
                    labelCounts[r] = cnt;
                }

                ref float dRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dataSpan));
                for (int j = 0; j < p; j++)
                {
                    double cMin = double.PositiveInfinity, cMax = double.NegativeInfinity;
                    for (int r = 0; r < n; r++)
                    {
                        double v = Unsafe.Add(ref dRef, r * p + j);
                        if (v < cMin) cMin = v;
                        if (v > cMax) cMax = v;
                    }
                    double rng = cMax - cMin;
                    double invRange = rng > 0.0 ? 1.0 / rng : 1.0;
                    for (int r = 0; r < n; r++)
                        scaled[r * p + j] = Unsafe.Add(ref dRef, r * p + j) * invRange;
                }
            }

            Array.Clear(weights, 0, p);
            int numIterations = Math.Min(_nIterations, n);

            for (int iter = 0; iter < numIterations; iter++)
            {
                int idx = random.Next(n);
                int idxLabOff = idx * numLabels;
                int idxCnt = labelCounts[idx];
                int idxFeatOff = idx * p;
                int hitCount = 0;
                int missCount = 0;

                for (int r = 0; r < n; r++)
                {
                    if (r == idx)
                    {
                        similarity[r] = 1.0;
                        closeness[r] = 0.0;
                        continue;
                    }

                    int rLabOff = r * numLabels;
                    int inter = 0;
                    for (int l = 0; l < numLabels; l++)
                        inter += labelBin[rLabOff + l] & labelBin[idxLabOff + l];
                    int uni = labelCounts[r] + idxCnt - inter;
                    double sim = uni > 0 ? (double)inter / uni : 0.0;
                    similarity[r] = sim;

                    int rFeatOff = r * p;
                    double sq = 0.0;
                    for (int j = 0; j < p; j++)
                    {
                        double diff = scaled[rFeatOff + j] - scaled[idxFeatOff + j];
                        sq += diff * diff;
                    }
                    closeness[r] = -Math.Sqrt(sq);

                    if (sim > 0.5) hitBuf[hitCount++] = r;
                    else missBuf[missCount++] = r;
                }

                if (hitCount > 0)
                {
                    Array.Sort(hitBuf, 0, hitCount, Comparer<int>.Create((a, b) =>
                    {
                        int cmp = closeness[b].CompareTo(closeness[a]);
                        return cmp != 0 ? cmp : a.CompareTo(b);
                    }));
                    int kHits = Math.Min(_nNeighbors, hitCount);
                    double invKHits = 1.0 / kHits;
                    for (int h = 0; h < kHits; h++)
                    {
                        int nb = hitBuf[h];
                        double factor = (1.0 - similarity[nb]) * invKHits;
                        int nbOff = nb * p;
                        for (int j = 0; j < p; j++)
                            weights[j] -= factor * Math.Abs(scaled[nbOff + j] - scaled[idxFeatOff + j]);
                    }
                }

                if (missCount > 0)
                {
                    Array.Sort(missBuf, 0, missCount, Comparer<int>.Create((a, b) =>
                    {
                        int cmp = closeness[b].CompareTo(closeness[a]);
                        return cmp != 0 ? cmp : a.CompareTo(b);
                    }));
                    int kMisses = Math.Min(_nNeighbors, missCount);
                    double invKMisses = 1.0 / kMisses;
                    for (int m = 0; m < kMisses; m++)
                    {
                        int nb = missBuf[m];
                        double factor = (1.0 - similarity[nb]) * invKMisses;
                        int nbOff = nb * p;
                        for (int j = 0; j < p; j++)
                            weights[j] += factor * Math.Abs(scaled[nbOff + j] - scaled[idxFeatOff + j]);
                    }
                }
            }

            double invIter = numIterations > 0 ? 1.0 / numIterations : 1.0;
            var wVec = new Vector<T>(p);
            var wSpan = wVec.AsWritableSpan();
            if (typeof(T) == typeof(double))
            {
                ref double wRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(wSpan));
                for (int j = 0; j < p; j++)
                {
                    double v = weights[j] * invIter;
                    weights[j] = v;
                    Unsafe.Add(ref wRef, j) = v;
                }
            }
            else
            {
                ref float wRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(wSpan));
                for (int j = 0; j < p; j++)
                {
                    double v = weights[j] * invIter;
                    weights[j] = v;
                    Unsafe.Add(ref wRef, j) = (float)v;
                }
            }
            _featureWeights = wVec;

            int numToSelect = Math.Min(_nFeaturesToSelect, p);
            int[] order = new int[p];
            for (int j = 0; j < p; j++) order[j] = j;
            Array.Sort(order, (a, b) =>
            {
                int cmp = weights[b].CompareTo(weights[a]);
                return cmp != 0 ? cmp : a.CompareTo(b);
            });
            var selected = new int[numToSelect];
            Array.Copy(order, selected, numToSelect);
            Array.Sort(selected);
            _selectedIndices = selected;
            IsFitted = true;
        }
        finally
        {
            ArrayPool<byte>.Shared.Return(labelBin);
            ArrayPool<int>.Shared.Return(labelCounts);
            ArrayPool<double>.Shared.Return(scaled);
            ArrayPool<double>.Shared.Return(weights);
            ArrayPool<double>.Shared.Return(similarity);
            ArrayPool<double>.Shared.Return(closeness);
            ArrayPool<int>.Shared.Return(hitBuf);
            ArrayPool<int>.Shared.Return(missBuf);
        }
    }

    private static Matrix<T> SelectColumnsCpuFast(Matrix<T> data, int[] selectedIndices)
    {
        int n = data.Rows;
        int p = data.Columns;
        int k = selectedIndices.Length;
        var result = new Matrix<T>(n, k);
        if (k == 0)
            return result;

        int[] indices = ArrayPool<int>.Shared.Rent(k);
        try
        {
            for (int c = 0; c < k; c++)
            {
                int column = selectedIndices[c];
                if ((uint)column >= (uint)p)
                    throw new ArgumentOutOfRangeException(nameof(selectedIndices));
                indices[c] = column;
            }

            if (n == 0)
                return result;

            var srcSpan = data.AsSpan();
            var dstSpan = result.AsWritableSpan();
            ref T srcRef = ref MemoryMarshal.GetReference(srcSpan);
            ref T dstRef = ref MemoryMarshal.GetReference(dstSpan);

            for (int r = 0; r < n; r++)
            {
                int srcRow = r * p;
                int dstRow = r * k;
                for (int c = 0; c < k; c++)
                    Unsafe.Add(ref dstRef, dstRow + c) = Unsafe.Add(ref srcRef, srcRow + indices[c]);
            }

            return result;
        }
        finally
        {
            ArrayPool<int>.Shared.Return(indices);
        }
    }

    /// <inheritdoc />
    protected override Matrix<T> InverseTransformCore(Matrix<T> data)
    {
        throw new NotSupportedException("MultiLabelReliefF does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("MultiLabelReliefF has not been fitted.");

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
