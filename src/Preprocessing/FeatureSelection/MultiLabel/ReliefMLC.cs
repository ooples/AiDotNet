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
/// Relief for Multi-Label Classification (ReliefMLC).
/// </summary>
/// <remarks>
/// <para>
/// Extends the Relief algorithm to handle multi-label problems. Uses Hamming
/// distance on label sets to determine similarity between instances.
/// </para>
/// <para><b>For Beginners:</b> Standard Relief compares single labels to find
/// hits/misses. ReliefMLC compares label sets, accounting for partial overlap
/// in multi-label scenarios.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type for calculations.</typeparam>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class ReliefMLC<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, IFixedCountFeatureSelector<T>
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
    public Vector<T>? FeatureWeights => _featureWeights;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public ReliefMLC(
        int nFeaturesToSelect = 10,
        int nNeighbors = 5,
        int nIterations = -1,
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
            "ReliefMLC requires target values. Use Fit(Matrix<T> data, Matrix<T> targets) instead.");
    }

    public void Fit(Matrix<T> data, Matrix<T> targets)
    {
        if (data.Rows != targets.Rows)
            throw new ArgumentException("Target rows must match data rows.");

        _nInputFeatures = data.Columns;
        int n = data.Rows;
        int p = data.Columns;
        int nLabels = targets.Columns;
        int m = _nIterations > 0 ? Math.Min(_nIterations, n) : n;

        var random = _randomState.HasValue
            ? RandomHelper.CreateSeededRandom(_randomState.Value)
            : RandomHelper.CreateSecureRandom();

        var engine = Engine;

        if ((typeof(T) == typeof(double) || typeof(T) == typeof(float)) &&
            engine.GetType() == typeof(CpuEngine) &&
            !GraphMode.IsActive &&
            GradientTape<T>.Current is null &&
            n > 0 &&
            p > 0 &&
            nLabels > 0)
        {
            FitCpuDirect(data, targets, n, p, nLabels, m, random);
            IsFitted = true;
            return;
        }

        // Normalize features by their range; a feature whose range is below 1e-10 is ignored
        var X = Tensor<T>.FromMatrix(data);
        var range = engine.Reshape(engine.TensorSubtract(PreprocessingTensorOps.ColumnMax(X), PreprocessingTensorOps.ColumnMin(X)), new[] { 1, p });
        var used = PreprocessingTensorOps.OneMinus(engine.TensorLessThan(range, NumOps.FromDouble(1e-10)));
        var safeRange = engine.TensorWhere(used, range, PreprocessingTensorOps.Filled(new[] { 1, p }, NumOps.One));
        var scaled = engine.TensorMultiply(engine.TensorDivide(X, safeRange), engine.TensorBroadcastTo(used, new[] { n, p }));

        // Extract label sets
        var labelSets = engine.TensorGreaterThan(Tensor<T>.FromMatrix(targets), NumOps.FromDouble(0.5)); // [n, L]
        var labelCounts = engine.ReduceSum(labelSets, new[] { 1 }, false); // [n]
        var everyRow = PreprocessingTensorOps.Filled(new[] { n }, NumOps.One);
        int k = Math.Min(_nNeighbors, Math.Max(n - 1, 0));
        var weights = new Tensor<T>(new[] { 1, p });
        T two = NumOps.FromDouble(2);

        // Sample m instances
        var sampleIndices = Enumerable.Range(0, n).OrderBy(_ => random.Next()).Take(m).ToList();

        foreach (int ri in sampleIndices)
        {
            // Find k nearest neighbors based on the range-scaled Euclidean distance (ties by index)
            var differences = engine.TensorAbs(engine.TensorSubtract(
                scaled, engine.TensorBroadcastTo(engine.TensorSlice(scaled, new[] { ri, 0 }, new[] { 1, p }), new[] { n, p })));
            var closeness = engine.TensorNegate(engine.TensorSqrt(engine.ReduceSum(engine.TensorSquare(differences), new[] { 1 }, false)));
            var notSelf = engine.TensorSubtract(everyRow, FeatureSelectionTensorOps.OneHot<T>(ri, n));
            var neighbors = FeatureSelectionTensorOps.TopKWhere(closeness, notSelf, k);
            if (neighbors.Length == 0)
                continue;

            // Jaccard label similarity (1 when neither instance has a label)
            var index = new Tensor<int>(neighbors, new[] { neighbors.Length });
            var own = engine.TensorSlice(labelSets, new[] { ri, 0 }, new[] { 1, nLabels });
            var neighbourLabels = engine.TensorIndexSelect(labelSets, index, 0); // [k, L]
            var intersection = engine.Reshape(engine.TensorMatMul(neighbourLabels, engine.TensorTranspose(own)), new[] { neighbors.Length });
            var union = engine.TensorSubtract(
                engine.TensorAdd(engine.TensorIndexSelect(labelCounts, index, 0),
                    engine.TensorBroadcastTo(engine.TensorSlice(labelCounts, new[] { ri }, new[] { 1 }), new[] { neighbors.Length })),
                intersection);
            var hasUnion = engine.TensorGreaterThan(union, NumOps.Zero);
            var neighbourOnes = PreprocessingTensorOps.Filled(new[] { neighbors.Length }, NumOps.One);
            var similarity = engine.TensorWhere(hasUnion, engine.TensorDivide(intersection, engine.TensorWhere(hasUnion, union, neighbourOnes)), neighbourOnes);

            // Similar labels (hit) subtract the difference, different labels (miss) add it:
            // (1 - s) * diff - s * diff = (1 - 2s) * diff
            var factor = engine.TensorSubtract(neighbourOnes, engine.TensorMultiplyScalar(similarity, two));
            weights = engine.TensorAdd(weights, engine.TensorMatMul(
                engine.Reshape(factor, new[] { 1, neighbors.Length }), engine.TensorIndexSelect(differences, index, 0)));
        }

        // Normalize weights
        var featureWeights = engine.Reshape(engine.TensorDivideScalar(weights,
            NumOps.Multiply(FeatureSelectionTensorOps.Count<T>(m), FeatureSelectionTensorOps.Count<T>(_nNeighbors))), new[] { p });
        _featureWeights = featureWeights.ToVector();

        int nToSelect = Math.Min(_nFeaturesToSelect, p);
        _selectedIndices = PreprocessingTensorOps.TopKIndicesSorted(featureWeights, nToSelect);

        IsFitted = true;
    }

    public Matrix<T> FitTransform(Matrix<T> data, Matrix<T> targets)
    {
        Fit(data, targets);
        return Transform(data);
    }

    /// <inheritdoc />
    protected override Matrix<T> TransformCore(Matrix<T> data)
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("ReliefMLC has not been fitted.");

        if (Engine.GetType() == typeof(CpuEngine) && !GraphMode.IsActive && GradientTape<T>.Current is null)
            return SelectColumnsDirect(data, _selectedIndices);

        return PreprocessingTensorOps.SelectColumns(data, _selectedIndices);
    }

    private void FitCpuDirect(Matrix<T> data, Matrix<T> targets, int n, int p, int nLabels, int m, Random random)
    {
        int np = n * p;
        int k = Math.Min(_nNeighbors, Math.Max(n - 1, 0));

        var scaled = ArrayPool<double>.Shared.Rent(np);
        var minVals = ArrayPool<double>.Shared.Rent(p);
        var maxVals = ArrayPool<double>.Shared.Rent(p);
        var binLabels = ArrayPool<byte>.Shared.Rent(n * nLabels);
        var labelCounts = ArrayPool<int>.Shared.Rent(n);
        var weights = ArrayPool<double>.Shared.Rent(p);
        double[]? heapD = k > 0 ? ArrayPool<double>.Shared.Rent(k) : null;
        int[]? heapI = k > 0 ? ArrayPool<int>.Shared.Rent(k) : null;

        try
        {
            for (int j = 0; j < p; j++)
            {
                minVals[j] = double.PositiveInfinity;
                maxVals[j] = double.NegativeInfinity;
                weights[j] = 0.0;
            }

            var dataSpan = data.AsSpan();
            var targetSpan = targets.AsSpan();

            if (typeof(T) == typeof(double))
            {
                ref double xRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dataSpan));
                for (int i = 0; i < n; i++)
                {
                    int rowBase = i * p;
                    for (int j = 0; j < p; j++)
                    {
                        double v = Unsafe.Add(ref xRef, rowBase + j);
                        scaled[rowBase + j] = v;
                        if (v < minVals[j]) minVals[j] = v;
                        if (v > maxVals[j]) maxVals[j] = v;
                    }
                }

                ref double tRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(targetSpan));
                for (int i = 0; i < n; i++)
                {
                    int rowBase = i * nLabels;
                    int cnt = 0;
                    for (int l = 0; l < nLabels; l++)
                    {
                        byte b = Unsafe.Add(ref tRef, rowBase + l) > 0.5 ? (byte)1 : (byte)0;
                        binLabels[rowBase + l] = b;
                        cnt += b;
                    }
                    labelCounts[i] = cnt;
                }
            }
            else
            {
                ref float xRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dataSpan));
                for (int i = 0; i < n; i++)
                {
                    int rowBase = i * p;
                    for (int j = 0; j < p; j++)
                    {
                        double v = Unsafe.Add(ref xRef, rowBase + j);
                        scaled[rowBase + j] = v;
                        if (v < minVals[j]) minVals[j] = v;
                        if (v > maxVals[j]) maxVals[j] = v;
                    }
                }

                ref float tRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(targetSpan));
                for (int i = 0; i < n; i++)
                {
                    int rowBase = i * nLabels;
                    int cnt = 0;
                    for (int l = 0; l < nLabels; l++)
                    {
                        byte b = Unsafe.Add(ref tRef, rowBase + l) > 0.5f ? (byte)1 : (byte)0;
                        binLabels[rowBase + l] = b;
                        cnt += b;
                    }
                    labelCounts[i] = cnt;
                }
            }

            // Reuse minVals as scale factor (1/range or 0 if range < 1e-10)
            for (int j = 0; j < p; j++)
            {
                double r = maxVals[j] - minVals[j];
                double cutoff = 1e-10;
                if (typeof(T) == typeof(float))
                {
                    r = (float)r;
                    cutoff = (float)cutoff;
                }
                minVals[j] = r >= cutoff ? 1.0 / r : 0.0;
            }

            for (int i = 0; i < n; i++)
            {
                int rowBase = i * p;
                for (int j = 0; j < p; j++)
                    scaled[rowBase + j] *= minVals[j];
            }

            var sampleIndices = Enumerable.Range(0, n).OrderBy(_ => random.Next()).Take(m).ToArray();

            if (k > 0 && heapD is not null && heapI is not null)
            {
                for (int sIdx = 0; sIdx < sampleIndices.Length; sIdx++)
                {
                    int ri = sampleIndices[sIdx];
                    int riBase = ri * p;
                    int count = 0;

                    for (int j = 0; j < n; j++)
                    {
                        if (j == ri)
                            continue;

                        int jBase = j * p;
                        double d2 = 0.0;
                        for (int col = 0; col < p; col++)
                        {
                            double diff = scaled[jBase + col] - scaled[riBase + col];
                            d2 += diff * diff;
                        }

                        if (count < k)
                        {
                            int pos = count++;
                            while (pos > 0)
                            {
                                int parent = (pos - 1) >> 1;
                                double pd = heapD[parent];
                                int pi = heapI[parent];
                                if (pd > d2 || (pd == d2 && pi > j))
                                    break;
                                heapD[pos] = pd;
                                heapI[pos] = pi;
                                pos = parent;
                            }
                            heapD[pos] = d2;
                            heapI[pos] = j;
                        }
                        else if (d2 < heapD[0] || (d2 == heapD[0] && j < heapI[0]))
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
                                if (d2 > wd || (d2 == wd && j > wi))
                                    break;
                                heapD[pos] = wd;
                                heapI[pos] = wi;
                                pos = worst;
                            }
                            heapD[pos] = d2;
                            heapI[pos] = j;
                        }
                    }

                    int riLabelBase = ri * nLabels;
                    int riCount = labelCounts[ri];
                    for (int h = 0; h < count; h++)
                    {
                        int nb = heapI[h];
                        int nbLabelBase = nb * nLabels;
                        int inter = 0;
                        for (int l = 0; l < nLabels; l++)
                            inter += binLabels[riLabelBase + l] & binLabels[nbLabelBase + l];
                        int union = riCount + labelCounts[nb] - inter;
                        double sim = union > 0 ? (double)inter / union : 1.0;
                        double factor = 1.0 - 2.0 * sim;

                        int nbBase = nb * p;
                        for (int col = 0; col < p; col++)
                            weights[col] += factor * Math.Abs(scaled[nbBase + col] - scaled[riBase + col]);
                    }
                }
            }

            double denom = (double)m * _nNeighbors;
            var wVec = new Vector<T>(p);
            var wSpan = wVec.AsWritableSpan();
            if (typeof(T) == typeof(double))
            {
                ref double outRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(wSpan));
                for (int j = 0; j < p; j++)
                {
                    double v = weights[j] / denom;
                    weights[j] = v;
                    Unsafe.Add(ref outRef, j) = v;
                }
            }
            else
            {
                ref float outRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(wSpan));
                for (int j = 0; j < p; j++)
                {
                    float v = (float)(weights[j] / denom);
                    weights[j] = v;
                    Unsafe.Add(ref outRef, j) = v;
                }
            }

            _featureWeights = wVec;
            int nToSelect = Math.Min(_nFeaturesToSelect, p);
            _selectedIndices = TopKIndicesSortedDirect(weights, p, nToSelect);
        }
        finally
        {
            ArrayPool<double>.Shared.Return(scaled);
            ArrayPool<double>.Shared.Return(minVals);
            ArrayPool<double>.Shared.Return(maxVals);
            ArrayPool<byte>.Shared.Return(binLabels);
            ArrayPool<int>.Shared.Return(labelCounts);
            ArrayPool<double>.Shared.Return(weights);
            if (heapD is not null)
                ArrayPool<double>.Shared.Return(heapD);
            if (heapI is not null)
                ArrayPool<int>.Shared.Return(heapI);
        }
    }

    private static int[] TopKIndicesSortedDirect(double[] scores, int p, int k)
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
                    if (pv < v || (pv == v && pi > i))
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
                if (v > rootV || (v == rootV && i < rootI))
                {
                    int pos = 0;
                    while (true)
                    {
                        int left = (pos << 1) + 1;
                        if (left >= k)
                            break;
                        int smallest = left;
                        int right = left + 1;
                        if (right < k && (heapVal[right] < heapVal[left] || (heapVal[right] == heapVal[left] && heapIdx[right] > heapIdx[left])))
                            smallest = right;
                        double sv = heapVal[smallest];
                        int si = heapIdx[smallest];
                        if (v < sv || (v == sv && i > si))
                            break;
                        heapVal[pos] = sv;
                        heapIdx[pos] = si;
                        pos = smallest;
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
        throw new NotSupportedException("ReliefMLC does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("ReliefMLC has not been fitted.");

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
