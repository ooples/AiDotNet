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

namespace AiDotNet.Preprocessing.FeatureSelection.Filter.Distance;

/// <summary>
/// ReliefF feature selection algorithm.
/// </summary>
/// <remarks>
/// <para>
/// ReliefF is a feature weighting algorithm that estimates feature quality based on
/// how well features distinguish between instances that are near each other.
/// </para>
/// <para>
/// For each randomly sampled instance, ReliefF:
/// 1. Finds k nearest neighbors from the same class (hits)
/// 2. Finds k nearest neighbors from each different class (misses)
/// 3. Updates feature weights based on distance differences
/// </para>
/// <para><b>For Beginners:</b> ReliefF scores each feature by asking:
/// "Does this feature help distinguish different classes?"
///
/// If instances from the same class have similar values but instances from
/// different classes have different values, the feature gets a high score.
///
/// Unlike correlation-based methods, ReliefF can detect feature interactions
/// and works well with non-linear relationships.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type for calculations (e.g., float, double).</typeparam>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class ReliefF<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, ISupervisedFeatureSelector<T>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;
    private readonly int _nNeighbors;
    private readonly int _nIterations;
    private readonly int? _randomState;

    // Fitted parameters
    private Vector<T>? _featureWeights;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    /// <summary>
    /// Gets the number of features to select.
    /// </summary>
    public int NFeaturesToSelect => _nFeaturesToSelect;

    /// <summary>
    /// Gets the number of nearest neighbors used.
    /// </summary>
    public int NNeighbors => _nNeighbors;

    /// <summary>
    /// Gets the computed feature weights.
    /// </summary>
    public Vector<T>? FeatureWeights => _featureWeights;

    /// <summary>
    /// Gets the indices of selected features.
    /// </summary>
    public int[]? SelectedIndices => _selectedIndices;

    /// <summary>
    /// Gets whether this transformer supports inverse transformation.
    /// </summary>
    public override bool SupportsInverseTransform => false;

    /// <summary>
    /// Creates a new instance of <see cref="ReliefF{T}"/>.
    /// </summary>
    /// <param name="nFeaturesToSelect">Number of features to select. Defaults to 10.</param>
    /// <param name="nNeighbors">Number of nearest neighbors (k). Defaults to 10.</param>
    /// <param name="nIterations">Number of sampling iterations. Defaults to all samples.</param>
    /// <param name="randomState">Random seed for reproducibility.</param>
    /// <param name="columnIndices">The column indices to evaluate, or null for all columns.</param>
    public ReliefF(
        int nFeaturesToSelect = 10,
        int nNeighbors = 10,
        int nIterations = -1,
        int? randomState = null,
        int[]? columnIndices = null)
        : base(columnIndices)
    {
        if (nFeaturesToSelect < 1)
        {
            throw new ArgumentException("Number of features to select must be at least 1.", nameof(nFeaturesToSelect));
        }

        if (nNeighbors < 1)
        {
            throw new ArgumentException("Number of neighbors must be at least 1.", nameof(nNeighbors));
        }

        _nFeaturesToSelect = nFeaturesToSelect;
        _nNeighbors = nNeighbors;
        _nIterations = nIterations;
        _randomState = randomState;
    }

    /// <summary>
    /// Fits the selector (requires target via specialized Fit method).
    /// </summary>
    protected override void FitCore(Matrix<T> data)
    {
        throw new InvalidOperationException(
            "ReliefF requires target values for fitting. Use Fit(Matrix<T> data, Vector<T> target) instead.");
    }

    /// <summary>
    /// Fits ReliefF by computing feature weights.
    /// </summary>
    /// <param name="data">The feature matrix.</param>
    /// <param name="target">The target values (class labels).</param>
    public void Fit(Matrix<T> data, Vector<T> target)
    {
        if (data.Rows != target.Length)
        {
            throw new ArgumentException("Target length must match the number of rows in data.");
        }

        _nInputFeatures = data.Columns;
        int n = data.Rows;
        int p = data.Columns;

        var engine = Engine;
        if (n > 1 && p > 0 &&
            engine.GetType() == typeof(CpuEngine) &&
            !GraphMode.IsActive &&
            GradientTape<T>.Current is null &&
            (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            FitFastCpu(data, target, n, p);
            IsFitted = true;
            return;
        }

        var X = Tensor<T>.FromMatrix(data);
        var y = Tensor<T>.FromVector(target);
        var featureShape = new[] { p };

        // Normalize features to [0, 1] for distance computation (0 for a column whose range is not above 1e-10)
        var minVals = PreprocessingTensorOps.ColumnMin(X);
        var range = engine.TensorSubtract(PreprocessingTensorOps.ColumnMax(X), minVals);
        var varying = engine.TensorGreaterThan(range, PreprocessingTensorOps.Tolerance<T>(1e-10));
        var safeRange = engine.TensorWhere(varying, range, PreprocessingTensorOps.Filled(featureShape, NumOps.One));
        var Xnorm = engine.TensorMultiply(
            engine.TensorDivide(engine.TensorSubtract(X, engine.TensorBroadcastTo(engine.Reshape(minVals, new[] { 1, p }), new[] { n, p })),
                engine.TensorBroadcastTo(engine.Reshape(safeRange, new[] { 1, p }), new[] { n, p })),
            engine.TensorBroadcastTo(engine.Reshape(varying, new[] { 1, p }), new[] { n, p }));

        // Get class information (distinct target values) and the miss coefficients
        // prior_c / (1 - prior_class) for every other class c (0 on the diagonal)
        var classLabels = PreprocessingTensorOps.SortedUnique(y);
        int numClasses = classLabels.Length;
        var classIndexTensor = PreprocessingTensorOps.LookupSorted(classLabels, y, out _);
        var classIndex = classIndexTensor.AsSpan().ToArray();
        var classPriors = engine.TensorDivideScalar(
            PreprocessingTensorOps.CategoryCounts<T>(classIndexTensor, numClasses), NumOps.FromDouble(n));
        var eye = engine.TensorEye<T>(numClasses);
        var missCoefficients = engine.TensorWhere(eye, new Tensor<T>(new[] { numClasses, numClasses }),
            engine.TensorOuter(engine.TensorReciprocal(PreprocessingTensorOps.OneMinus(classPriors)), classPriors));

        // Number of iterations
        int m = _nIterations > 0 ? _nIterations : n;
        int k = Math.Min(_nNeighbors, n - 1);
        T scale = NumOps.FromDouble(1.0 / ((double)m * k));
        var zeroRow = new Tensor<T>(new[] { 1, p });

        var random = _randomState.HasValue
            ? RandomHelper.CreateSeededRandom(_randomState.Value)
            : RandomHelper.CreateSecureRandom();

        // ReliefF algorithm
        var weights = new Tensor<T>(featureShape);
        for (int iter = 0; iter < m; iter++)
        {
            int idx = random.Next(n);
            int instanceClass = classIndex[idx];
            var instance = PreprocessingTensorOps.Row(Xnorm, idx);
            var absDiffs = engine.TensorAbs(engine.TensorSubtract(Xnorm, engine.TensorBroadcastTo(instance, new[] { n, p })));

            // k nearest neighbours of every class (Euclidean, ties in index order), excluding the instance
            var order = PreprocessingTensorOps.StableOrder(
                engine.TensorSqrt(engine.ReduceSum(engine.TensorSquare(
                    engine.TensorSubtract(Xnorm, engine.TensorBroadcastTo(instance, new[] { n, p }))), new[] { 1 }, false)),
                descending: false);
            var neighbours = new List<int>[numClasses];
            for (int c = 0; c < numClasses; c++)
                neighbours[c] = new List<int>();
            foreach (int candidate in order)
            {
                var bucket = neighbours[classIndex[candidate]];
                if (candidate != idx && bucket.Count < k)
                    bucket.Add(candidate);
            }

            // Per-class sums of |x_idx - x_neighbour| ([numClasses, p])
            var classSums = new Tensor<T>[numClasses];
            for (int c = 0; c < numClasses; c++)
            {
                classSums[c] = neighbours[c].Count == 0
                    ? zeroRow
                    : engine.ReduceSum(engine.TensorIndexSelect(absDiffs,
                        new Tensor<int>(neighbours[c].ToArray(), new[] { neighbours[c].Count }), 0), new[] { 0 }, true);
            }

            // Hits (same class) decrease the weight; misses (other classes, prior-weighted) increase it
            var hitSum = engine.Reshape(classSums[instanceClass], featureShape);
            var missSum = engine.Reshape(engine.TensorMatMul(PreprocessingTensorOps.Row(missCoefficients, instanceClass),
                engine.TensorConcatenate(classSums, 0)), featureShape);
            weights = engine.TensorAdd(weights, engine.TensorSubtract(
                engine.TensorMultiplyScalar(missSum, scale), engine.TensorMultiplyScalar(hitSum, scale)));
        }

        _featureWeights = weights.ToVector();

        // Select top features
        int nToSelect = Math.Min(_nFeaturesToSelect, p);
        _selectedIndices = PreprocessingTensorOps.TopKIndicesSorted(weights, nToSelect);

        IsFitted = true;
    }
    /// <summary>
    /// Fits and transforms the data.
    /// </summary>
    public Matrix<T> FitTransform(Matrix<T> data, Vector<T> target)
    {
        Fit(data, target);
        return Transform(data);
    }

    /// <summary>
    /// Transforms the data by selecting ReliefF-ranked features.
    /// </summary>
    protected override Matrix<T> TransformCore(Matrix<T> data)
    {
        if (_selectedIndices is null)
        {
            throw new InvalidOperationException("ReliefF has not been fitted.");
        }

        if (data.Rows > 0 && _selectedIndices.Length > 0 &&
            Engine.GetType() == typeof(CpuEngine) &&
            !GraphMode.IsActive &&
            GradientTape<T>.Current is null &&
            (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            return SelectColumnsFastCpu(data, _selectedIndices);
        }

        return PreprocessingTensorOps.SelectColumns(data, _selectedIndices);
    }

    private void FitFastCpu(Matrix<T> data, Vector<T> target, int n, int p)
    {
        double tol = NumOps.ToDouble(PreprocessingTensorOps.Tolerance<T>(1e-10));
        int np = n * p;
        double[] xNorm = ArrayPool<double>.Shared.Rent(np);
        double[] yRaw = ArrayPool<double>.Shared.Rent(n);
        double[] ySorted = ArrayPool<double>.Shared.Rent(n);
        int[] classIndex = ArrayPool<int>.Shared.Rent(n);
        double[] weights = ArrayPool<double>.Shared.Rent(p);
        int[]? classCounts = null;
        double[]? missCoeff = null;
        double[]? neighDist = null;
        int[]? neighIdx = null;
        int[]? neighCount = null;

        try
        {
            var dataSpan = data.AsSpan();
            if (typeof(T) == typeof(double))
            {
                ref double dRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dataSpan));
                for (int f = 0; f < p; f++)
                {
                    double minVal = Unsafe.Add(ref dRef, f);
                    double maxVal = minVal;
                    for (int i = 1; i < n; i++)
                    {
                        double v = Unsafe.Add(ref dRef, i * p + f);
                        if (v < minVal) minVal = v;
                        if (v > maxVal) maxVal = v;
                    }
                    double range = maxVal - minVal;
                    if (range > tol)
                    {
                        double invRange = 1.0 / range;
                        for (int i = 0; i < n; i++)
                            xNorm[i * p + f] = (Unsafe.Add(ref dRef, i * p + f) - minVal) * invRange;
                    }
                    else
                    {
                        for (int i = 0; i < n; i++)
                            xNorm[i * p + f] = 0.0;
                    }
                }
            }
            else
            {
                ref float dRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dataSpan));
                for (int f = 0; f < p; f++)
                {
                    double minVal = Unsafe.Add(ref dRef, f);
                    double maxVal = minVal;
                    for (int i = 1; i < n; i++)
                    {
                        double v = Unsafe.Add(ref dRef, i * p + f);
                        if (v < minVal) minVal = v;
                        if (v > maxVal) maxVal = v;
                    }
                    double range = maxVal - minVal;
                    if (range > tol)
                    {
                        double invRange = 1.0 / range;
                        for (int i = 0; i < n; i++)
                            xNorm[i * p + f] = (Unsafe.Add(ref dRef, i * p + f) - minVal) * invRange;
                    }
                    else
                    {
                        for (int i = 0; i < n; i++)
                            xNorm[i * p + f] = 0.0;
                    }
                }
            }

            var ySpan = target.AsSpan();
            if (typeof(T) == typeof(double))
            {
                ref double yRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(ySpan));
                for (int i = 0; i < n; i++)
                {
                    double v = Unsafe.Add(ref yRef, i);
                    yRaw[i] = v;
                    ySorted[i] = v;
                }
            }
            else
            {
                ref float yRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(ySpan));
                for (int i = 0; i < n; i++)
                {
                    double v = Unsafe.Add(ref yRef, i);
                    yRaw[i] = v;
                    ySorted[i] = v;
                }
            }

            Array.Sort(ySorted, 0, n);
            int numClasses = 0;
            for (int i = 0; i < n; i++)
            {
                if (i == 0 || ySorted[i] != ySorted[i - 1])
                    ySorted[numClasses++] = ySorted[i];
            }

            classCounts = ArrayPool<int>.Shared.Rent(numClasses);
            Array.Clear(classCounts, 0, numClasses);
            for (int i = 0; i < n; i++)
            {
                int c = Array.BinarySearch(ySorted, 0, numClasses, yRaw[i]);
                classIndex[i] = c;
                classCounts[c]++;
            }

            missCoeff = ArrayPool<double>.Shared.Rent(numClasses * numClasses);
            double invN = 1.0 / n;
            for (int ic = 0; ic < numClasses; ic++)
            {
                double denom = 1.0 - classCounts[ic] * invN;
                double invDenom = denom > 0.0 ? 1.0 / denom : 0.0;
                int rowOff = ic * numClasses;
                for (int c = 0; c < numClasses; c++)
                {
                    missCoeff[rowOff + c] = c == ic ? 0.0 : (classCounts[c] * invN) * invDenom;
                }
            }

            int m = _nIterations > 0 ? _nIterations : n;
            int k = Math.Min(_nNeighbors, n - 1);
            double scale = 1.0 / ((double)m * k);

            var random = _randomState.HasValue
                ? RandomHelper.CreateSeededRandom(_randomState.Value)
                : RandomHelper.CreateSecureRandom();

            neighDist = ArrayPool<double>.Shared.Rent(numClasses * k);
            neighIdx = ArrayPool<int>.Shared.Rent(numClasses * k);
            neighCount = ArrayPool<int>.Shared.Rent(numClasses);
            Array.Clear(weights, 0, p);
            // Sorted insertion is cheapest for a few neighbours, but costs O(k) per candidate; a large k (up to
            // n - 1) uses a bounded max-heap per class instead and sorts the retained neighbours afterwards, so
            // they are accumulated in the same (distance, row) order either way.
            bool useHeap = k > InsertionNeighborLimit;

            for (int iter = 0; iter < m; iter++)
            {
                int idx = random.Next(n);
                int ic = classIndex[idx];
                int idxOff = idx * p;
                Array.Clear(neighCount, 0, numClasses);

                for (int j = 0; j < n; j++)
                {
                    if (j == idx) continue;
                    int jOff = j * p;
                    double distSq = 0.0;
                    for (int f = 0; f < p; f++)
                    {
                        double diff = xNorm[jOff + f] - xNorm[idxOff + f];
                        distSq += diff * diff;
                    }

                    int c = classIndex[j];
                    int cnt = neighCount[c];
                    int baseOff = c * k;
                    if (useHeap)
                    {
                        if (cnt < k)
                        {
                            HeapPush(neighDist, neighIdx, baseOff, cnt, distSq, j);
                            neighCount[c] = cnt + 1;
                        }
                        else if (NeighborAfter(neighDist[baseOff], neighIdx[baseOff], distSq, j))
                        {
                            HeapSiftDown(neighDist, neighIdx, baseOff, k, distSq, j);
                        }
                    }
                    else if (cnt < k)
                    {
                        int pos = cnt;
                        while (pos > 0)
                        {
                            double prevD = neighDist[baseOff + pos - 1];
                            int prevIdx = neighIdx[baseOff + pos - 1];
                            if (distSq < prevD || (distSq == prevD && j < prevIdx))
                            {
                                neighDist[baseOff + pos] = prevD;
                                neighIdx[baseOff + pos] = prevIdx;
                                pos--;
                            }
                            else
                            {
                                break;
                            }
                        }
                        neighDist[baseOff + pos] = distSq;
                        neighIdx[baseOff + pos] = j;
                        neighCount[c] = cnt + 1;
                    }
                    else
                    {
                        int last = baseOff + k - 1;
                        if (distSq < neighDist[last] || (distSq == neighDist[last] && j < neighIdx[last]))
                        {
                            int pos = k - 1;
                            while (pos > 0)
                            {
                                double prevD = neighDist[baseOff + pos - 1];
                                int prevIdx = neighIdx[baseOff + pos - 1];
                                if (distSq < prevD || (distSq == prevD && j < prevIdx))
                                {
                                    neighDist[baseOff + pos] = prevD;
                                    neighIdx[baseOff + pos] = prevIdx;
                                    pos--;
                                }
                                else
                                {
                                    break;
                                }
                            }
                            neighDist[baseOff + pos] = distSq;
                            neighIdx[baseOff + pos] = j;
                        }
                    }
                }

                if (useHeap)
                {
                    for (int c = 0; c < numClasses; c++)
                        HeapSortAscending(neighDist, neighIdx, c * k, neighCount[c]);
                }

                int coeffRow = ic * numClasses;
                for (int c = 0; c < numClasses; c++)
                {
                    int cnt = neighCount[c];
                    if (cnt == 0) continue;
                    double coeff = c == ic ? -scale : missCoeff[coeffRow + c] * scale;
                    int baseOff = c * k;
                    for (int ni = 0; ni < cnt; ni++)
                    {
                        int nbOff = neighIdx[baseOff + ni] * p;
                        for (int f = 0; f < p; f++)
                            weights[f] += coeff * Math.Abs(xNorm[nbOff + f] - xNorm[idxOff + f]);
                    }
                }
            }

            var wVec = new Vector<T>(p);
            var wSpan = wVec.AsWritableSpan();
            if (typeof(T) == typeof(double))
            {
                ref double wRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(wSpan));
                for (int f = 0; f < p; f++)
                    Unsafe.Add(ref wRef, f) = weights[f];
            }
            else
            {
                ref float wRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(wSpan));
                for (int f = 0; f < p; f++)
                    Unsafe.Add(ref wRef, f) = (float)weights[f];
            }

            _featureWeights = wVec;
            _selectedIndices = SelectTopKIndicesSorted(weights, p, Math.Min(_nFeaturesToSelect, p));
        }
        finally
        {
            ArrayPool<double>.Shared.Return(xNorm);
            ArrayPool<double>.Shared.Return(yRaw);
            ArrayPool<double>.Shared.Return(ySorted);
            ArrayPool<int>.Shared.Return(classIndex);
            ArrayPool<double>.Shared.Return(weights);
            if (classCounts is not null) ArrayPool<int>.Shared.Return(classCounts);
            if (missCoeff is not null) ArrayPool<double>.Shared.Return(missCoeff);
            if (neighDist is not null) ArrayPool<double>.Shared.Return(neighDist);
            if (neighIdx is not null) ArrayPool<int>.Shared.Return(neighIdx);
            if (neighCount is not null) ArrayPool<int>.Shared.Return(neighCount);
        }
    }

    private const int InsertionNeighborLimit = 16;

    // Whether neighbour (dA, iA) orders after (dB, iB): farther, or equally far with a higher row index.
    private static bool NeighborAfter(double dA, int iA, double dB, int iB) => dA > dB || (dA == dB && iA > iB);

    // Adds (d, j) to the max-heap (by distance, then row) held in dist/idx[baseOff .. baseOff + count).
    private static void HeapPush(double[] dist, int[] idx, int baseOff, int count, double d, int j)
    {
        int pos = count;
        while (pos > 0)
        {
            int parent = (pos - 1) >> 1;
            double pd = dist[baseOff + parent];
            int pi = idx[baseOff + parent];
            if (!NeighborAfter(d, j, pd, pi)) break;
            dist[baseOff + pos] = pd;
            idx[baseOff + pos] = pi;
            pos = parent;
        }
        dist[baseOff + pos] = d;
        idx[baseOff + pos] = j;
    }

    // Replaces the root of the max-heap of size count with (d, j) and restores the heap order.
    private static void HeapSiftDown(double[] dist, int[] idx, int baseOff, int count, double d, int j)
    {
        int pos = 0;
        while (true)
        {
            int child = 2 * pos + 1;
            if (child >= count) break;
            int right = child + 1;
            if (right < count && NeighborAfter(dist[baseOff + right], idx[baseOff + right], dist[baseOff + child], idx[baseOff + child]))
                child = right;
            if (!NeighborAfter(dist[baseOff + child], idx[baseOff + child], d, j)) break;
            dist[baseOff + pos] = dist[baseOff + child];
            idx[baseOff + pos] = idx[baseOff + child];
            pos = child;
        }
        dist[baseOff + pos] = d;
        idx[baseOff + pos] = j;
    }

    // Sorts the max-heap of size count ascending by (distance, row) in place.
    private static void HeapSortAscending(double[] dist, int[] idx, int baseOff, int count)
    {
        for (int end = count - 1; end > 0; end--)
        {
            double d = dist[baseOff + end];
            int j = idx[baseOff + end];
            dist[baseOff + end] = dist[baseOff];
            idx[baseOff + end] = idx[baseOff];
            HeapSiftDown(dist, idx, baseOff, end, d, j);
        }
    }

    private static int[] SelectTopKIndicesSorted(double[] scores, int p, int k) =>
        FilterFastPathOps.TopKIndicesSorted<T>(scores, p, k);

    private static Matrix<T> SelectColumnsFastCpu(Matrix<T> data, int[] selectedIndices)
    {
        int rows = data.Rows;
        int srcCols = data.Columns;
        FilterFastPathOps.ValidateSelectedColumns(selectedIndices, srcCols);
        int dstCols = selectedIndices.Length;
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

    /// <summary>
    /// Inverse transformation is not supported.
    /// </summary>
    protected override Matrix<T> InverseTransformCore(Matrix<T> data)
    {
        throw new NotSupportedException("ReliefF does not support inverse transformation.");
    }

    /// <summary>
    /// Gets a boolean mask indicating which features are selected.
    /// </summary>
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
        {
            throw new InvalidOperationException("ReliefF has not been fitted.");
        }

        var mask = new bool[_nInputFeatures];
        foreach (int idx in _selectedIndices)
        {
            mask[idx] = true;
        }

        return mask;
    }

    /// <summary>
    /// Gets the output feature names after transformation.
    /// </summary>
    public override string[] GetFeatureNamesOut(string[]? inputFeatureNames = null)
    {
        if (_selectedIndices is null)
        {
            return Array.Empty<string>();
        }

        if (inputFeatureNames is null)
        {
            return _selectedIndices.Select(i => $"Feature{i}").ToArray();
        }

        return _selectedIndices
            .Where(i => i < inputFeatureNames.Length)
            .Select(i => inputFeatureNames[i])
            .ToArray();
    }
}
