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

namespace AiDotNet.Preprocessing.Encoders;

/// <summary>
/// Encodes categorical features using ordered (CatBoost-style) target encoding.
/// </summary>
/// <remarks>
/// <para>
/// CatBoostEncoder applies an ordered approach to target encoding that prevents
/// target leakage by only using target values from previous samples when encoding.
/// This is the same technique used in the CatBoost gradient boosting library.
/// </para>
/// <para>
/// For each sample, the encoding is computed as:
/// (sum of targets for previous samples with same category + prior) / (count + 1)
/// </para>
/// <para><b>For Beginners:</b> Regular target encoding can "cheat" by using future
/// information. CatBoost encoding prevents this:
/// - When encoding row 10, it only uses data from rows 1-9
/// - Row 1 always gets the prior (global mean) since there's nothing before it
/// - This prevents overfitting and works better with gradient boosting
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type for calculations (e.g., float, double).</typeparam>
[ComponentType(ComponentType.Encoder)]
[PipelineStage(PipelineStage.Preprocessing)]
public class CatBoostEncoder<T> : TransformerBase<T, Matrix<T>, Matrix<T>>
{
    private readonly double _prior;
    private readonly int _randomState;
    private readonly CatBoostHandleUnknown _handleUnknown;

    // Fitted parameters
    private Dictionary<int, CategoryValueMap<T>>? _categoryStats;
    private T _globalMean = MathHelper.GetNumericOperations<T>().Zero;
    private int _nInputFeatures;

    /// <summary>
    /// Gets the prior value (regularization).
    /// </summary>
    public double Prior => _prior;

    /// <summary>
    /// Gets how unknown categories are handled.
    /// </summary>
    public CatBoostHandleUnknown HandleUnknown => _handleUnknown;

    /// <summary>
    /// Gets the global target mean.
    /// </summary>
    public T GlobalMean => _globalMean;

    /// <summary>
    /// Gets whether this transformer supports inverse transformation.
    /// </summary>
    public override bool SupportsInverseTransform => false;

    /// <summary>
    /// Creates a new instance of <see cref="CatBoostEncoder{T}"/>.
    /// </summary>
    /// <param name="prior">Prior weight for regularization. Higher values add more smoothing. Defaults to 1.0.</param>
    /// <param name="handleUnknown">How to handle unknown categories. Defaults to UseGlobalMean.</param>
    /// <param name="randomState">Random seed for shuffling order. Defaults to 0.</param>
    /// <param name="columnIndices">The column indices to encode, or null for all columns.</param>
    public CatBoostEncoder(
        double prior = 1.0,
        CatBoostHandleUnknown handleUnknown = CatBoostHandleUnknown.UseGlobalMean,
        int randomState = 0,
        int[]? columnIndices = null)
        : base(columnIndices)
    {
        if (prior < 0)
        {
            throw new ArgumentException("Prior must be non-negative.", nameof(prior));
        }

        _prior = prior;
        _handleUnknown = handleUnknown;
        _randomState = randomState;
    }

    /// <summary>
    /// Fits the encoder (requires target via specialized Fit method).
    /// </summary>
    protected override void FitCore(Matrix<T> data)
    {
        throw new InvalidOperationException(
            "CatBoostEncoder requires target values for fitting. Use Fit(Matrix<T> data, Vector<T> target) instead.");
    }

    /// <summary>
    /// Fits the encoder by computing category statistics.
    /// </summary>
    /// <param name="data">The feature matrix to fit.</param>
    /// <param name="target">The target values.</param>
    public void Fit(Matrix<T> data, Vector<T> target)
    {
        if (data.Rows != target.Length)
        {
            throw new ArgumentException("Target length must match the number of rows in data.");
        }

        _nInputFeatures = data.Columns;
        var engine = Engine;
        var columnsToProcess = GetColumnsToProcess(_nInputFeatures);

        if (data.Rows > 0 && engine.GetType() == typeof(CpuEngine) && !GraphMode.IsActive && GradientTape<T>.Current is null)
        {
            if (typeof(T) == typeof(double))
            {
                FitDouble(data, target, columnsToProcess);
                IsFitted = true;
                return;
            }
            if (typeof(T) == typeof(float))
            {
                FitFloat(data, target, columnsToProcess);
                IsFitted = true;
                return;
            }
        }

        // Compute global mean
        var y = Tensor<T>.FromVector(target);
        _globalMean = engine.TensorMean(y);
        T prior = NumOps.FromDouble(_prior);
        T priorMean = NumOps.Multiply(prior, _globalMean);

        // Full category statistics (for transform on new data): (sum + prior * mean) / (count + prior)
        _categoryStats = new Dictionary<int, CategoryValueMap<T>>();
        foreach (int col in columnsToProcess)
        {
            _categoryStats[col] = CategoryValueMap<T>.FromTargetStatistics(PreprocessingTensorOps.Column(data, col), y,
                (counts, sums) => engine.TensorDivide(engine.TensorAddScalar(sums, priorMean), engine.TensorAddScalar(counts, prior)));
        }

        IsFitted = true;
    }

    private void FitDouble(Matrix<T> data, Vector<T> target, int[] columnsToProcess)
    {
        int numRows = data.Rows;
        int numCols = data.Columns;
        ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(data.AsSpan()));
        ref double tgt = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(target.AsSpan()));

        double totalSum = 0.0;
        for (int r = 0; r < numRows; r++) totalSum += Unsafe.Add(ref tgt, r);
        double globalMean = totalSum / numRows;
        _globalMean = Unsafe.As<double, T>(ref globalMean);
        double prior = _prior;
        double priorMean = prior * globalMean;

        _categoryStats = new Dictionary<int, CategoryValueMap<T>>(columnsToProcess.Length);
        double[] keys = ArrayPool<double>.Shared.Rent(numRows);
        double[] vals = ArrayPool<double>.Shared.Rent(numRows);
        try
        {
            foreach (int col in columnsToProcess)
            {
                for (int r = 0; r < numRows; r++)
                {
                    keys[r] = Unsafe.Add(ref src, r * numCols + col);
                    vals[r] = Unsafe.Add(ref tgt, r);
                }

                Array.Sort(keys, vals, 0, numRows);

                int nUnique = 1;
                double prev = keys[0];
                for (int r = 1; r < numRows; r++)
                {
                    if (!SortedCategorySearch.SameCategory(keys[r], prev))
                    {
                        nUnique++;
                        prev = keys[r];
                    }
                }

                var catsVec = new Vector<T>(nUnique);
                var encVec = new Vector<T>(nUnique);
                ref double dstCats = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(catsVec.AsWritableSpan()));
                ref double dstEnc = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(encVec.AsWritableSpan()));

                int outIdx = 0;
                int start = 0;
                while (start < numRows)
                {
                    double cat = keys[start];
                    double sum = vals[start];
                    int end = start + 1;
                    while (end < numRows && SortedCategorySearch.SameCategory(keys[end], cat))
                    {
                        sum += vals[end];
                        end++;
                    }
                    int count = end - start;
                    Unsafe.Add(ref dstCats, outIdx) = cat;
                    Unsafe.Add(ref dstEnc, outIdx) = (sum + priorMean) / (count + prior);
                    outIdx++;
                    start = end;
                }

                _categoryStats[col] = new CategoryValueMap<T>(catsVec, encVec);
            }
        }
        finally
        {
            ArrayPool<double>.Shared.Return(keys);
            ArrayPool<double>.Shared.Return(vals);
        }
    }

    private void FitFloat(Matrix<T> data, Vector<T> target, int[] columnsToProcess)
    {
        int numRows = data.Rows;
        int numCols = data.Columns;
        ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(data.AsSpan()));
        ref float tgt = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(target.AsSpan()));

        float totalSum = 0.0f;
        for (int r = 0; r < numRows; r++) totalSum += Unsafe.Add(ref tgt, r);
        float globalMean = totalSum / numRows;
        _globalMean = Unsafe.As<float, T>(ref globalMean);
        float prior = (float)_prior;
        float priorMean = prior * globalMean;

        _categoryStats = new Dictionary<int, CategoryValueMap<T>>(columnsToProcess.Length);
        float[] keys = ArrayPool<float>.Shared.Rent(numRows);
        float[] vals = ArrayPool<float>.Shared.Rent(numRows);
        try
        {
            foreach (int col in columnsToProcess)
            {
                for (int r = 0; r < numRows; r++)
                {
                    keys[r] = Unsafe.Add(ref src, r * numCols + col);
                    vals[r] = Unsafe.Add(ref tgt, r);
                }

                Array.Sort(keys, vals, 0, numRows);

                int nUnique = 1;
                float prev = keys[0];
                for (int r = 1; r < numRows; r++)
                {
                    if (!SortedCategorySearch.SameCategory(keys[r], prev))
                    {
                        nUnique++;
                        prev = keys[r];
                    }
                }

                var catsVec = new Vector<T>(nUnique);
                var encVec = new Vector<T>(nUnique);
                ref float dstCats = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(catsVec.AsWritableSpan()));
                ref float dstEnc = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(encVec.AsWritableSpan()));

                int outIdx = 0;
                int start = 0;
                while (start < numRows)
                {
                    float cat = keys[start];
                    float sum = vals[start];
                    int end = start + 1;
                    while (end < numRows && SortedCategorySearch.SameCategory(keys[end], cat))
                    {
                        sum += vals[end];
                        end++;
                    }
                    int count = end - start;
                    Unsafe.Add(ref dstCats, outIdx) = cat;
                    Unsafe.Add(ref dstEnc, outIdx) = (sum + priorMean) / (count + prior);
                    outIdx++;
                    start = end;
                }

                _categoryStats[col] = new CategoryValueMap<T>(catsVec, encVec);
            }
        }
        finally
        {
            ArrayPool<float>.Shared.Return(keys);
            ArrayPool<float>.Shared.Return(vals);
        }
    }

    /// <summary>
    /// Fits and transforms using ordered target encoding (CatBoost style).
    /// </summary>
    /// <param name="data">The feature matrix.</param>
    /// <param name="target">The target values.</param>
    /// <returns>The encoded data with ordered target statistics.</returns>
    public Matrix<T> FitTransform(Matrix<T> data, Vector<T> target)
    {
        Fit(data, target);
        return TransformWithTarget(data, target);
    }

    /// <summary>
    /// Transforms training data using ordered encoding (only uses previous samples).
    /// </summary>
    /// <param name="data">The data to transform.</param>
    /// <param name="target">The target values (for ordered calculation).</param>
    /// <returns>The encoded data.</returns>
    public Matrix<T> TransformWithTarget(Matrix<T> data, Vector<T> target)
    {
        if (_categoryStats is null)
        {
            throw new InvalidOperationException("Encoder has not been fitted.");
        }

        if (data.Rows != target.Length)
        {
            throw new ArgumentException("Target length must match data rows.");
        }

        var engine = Engine;
        if (engine.GetType() == typeof(CpuEngine) && !GraphMode.IsActive && GradientTape<T>.Current is null)
        {
            if (typeof(T) == typeof(double))
                return TransformWithTargetDouble(data, target);
            if (typeof(T) == typeof(float))
                return TransformWithTargetFloat(data, target);
        }

        int numRows = data.Rows;
        int numColumns = data.Columns;
        var processSet = new HashSet<int>(GetColumnsToProcess(numColumns));
        var y = Tensor<T>.FromVector(target);
        T prior = NumOps.FromDouble(_prior);
        T priorMean = NumOps.Multiply(prior, _globalMean);

        // Create shuffled order for randomization; orderPosition[row] is when the row is visited
        var random = RandomHelper.CreateSeededRandom(_randomState);
        var order = Enumerable.Range(0, numRows).ToArray();
        for (int i = numRows - 1; i > 0; i--)
        {
            int j = random.Next(i + 1);
            (order[i], order[j]) = (order[j], order[i]);
        }

        var orderPosition = new int[numRows];
        for (int t = 0; t < numRows; t++)
            orderPosition[order[t]] = t;

        var columns = new List<Tensor<T>>(numColumns);
        for (int col = 0; col < numColumns; col++)
        {
            var column = PreprocessingTensorOps.Column(data, col);
            if (processSet.Contains(col) && numRows > 0)
            {
                column = OrderedEncoding(column, y, orderPosition, priorMean, prior);
            }

            columns.Add(column);
        }

        return PreprocessingTensorOps.StackColumns(columns, numRows);
    }

    private Matrix<T> TransformWithTargetDouble(Matrix<T> data, Vector<T> target)
    {
        int numRows = data.Rows;
        int numCols = data.Columns;
        var result = new Matrix<T>(numRows, numCols);
        if (numRows == 0 || numCols == 0) return result;

        var processSet = new HashSet<int>(GetColumnsToProcess(numCols));
        ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(data.AsSpan()));
        ref double tgt = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(target.AsSpan()));
        ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));

        T gmT = _globalMean;
        double globalMean = Unsafe.As<T, double>(ref gmT);
        double prior = _prior;
        double priorMean = prior * globalMean;

        int[] order = ArrayPool<int>.Shared.Rent(numRows);
        int[] orderPosition = ArrayPool<int>.Shared.Rent(numRows);
        double[] uniq = ArrayPool<double>.Shared.Rent(numRows);
        long[] sortKeys = ArrayPool<long>.Shared.Rent(numRows);
        int[] visit = ArrayPool<int>.Shared.Rent(numRows);
        try
        {
            var random = RandomHelper.CreateSeededRandom(_randomState);
            for (int i = 0; i < numRows; i++) order[i] = i;
            for (int i = numRows - 1; i > 0; i--)
            {
                int j = random.Next(i + 1);
                (order[i], order[j]) = (order[j], order[i]);
            }
            for (int t = 0; t < numRows; t++) orderPosition[order[t]] = t;

            for (int col = 0; col < numCols; col++)
            {
                if (!processSet.Contains(col))
                {
                    for (int r = 0; r < numRows; r++)
                    {
                        int pos = r * numCols + col;
                        Unsafe.Add(ref dst, pos) = Unsafe.Add(ref src, pos);
                    }
                    continue;
                }

                for (int r = 0; r < numRows; r++)
                {
                    uniq[r] = Unsafe.Add(ref src, r * numCols + col);
                }
                Array.Sort(uniq, 0, numRows);
                int nUnique = 1;
                for (int r = 1; r < numRows; r++)
                {
                    if (!SortedCategorySearch.SameCategory(uniq[r], uniq[nUnique - 1]))
                    {
                        uniq[nUnique++] = uniq[r];
                    }
                }

                ref double uniqRef = ref MemoryMarshal.GetReference(uniq.AsSpan());
                for (int r = 0; r < numRows; r++)
                {
                    int catIdx = BinarySearchDouble(ref uniqRef, nUnique, Unsafe.Add(ref src, r * numCols + col));
                    if (catIdx < 0)
                        throw new InvalidOperationException("CatBoostEncoder: a training value is missing from its own category table.");
                    sortKeys[r] = (long)catIdx * numRows + orderPosition[r];
                    visit[r] = r;
                }
                Array.Sort(sortKeys, visit, 0, numRows);

                long prevCat = -1;
                double runningSum = 0.0;
                int runningCount = 0;
                for (int t = 0; t < numRows; t++)
                {
                    long cat = sortKeys[t] / numRows;
                    if (cat != prevCat)
                    {
                        prevCat = cat;
                        runningSum = 0.0;
                        runningCount = 0;
                    }
                    int row = visit[t];
                    Unsafe.Add(ref dst, row * numCols + col) = (runningSum + priorMean) / (runningCount + prior);
                    runningSum += Unsafe.Add(ref tgt, row);
                    runningCount++;
                }
            }
        }
        finally
        {
            ArrayPool<int>.Shared.Return(order);
            ArrayPool<int>.Shared.Return(orderPosition);
            ArrayPool<double>.Shared.Return(uniq);
            ArrayPool<long>.Shared.Return(sortKeys);
            ArrayPool<int>.Shared.Return(visit);
        }

        return result;
    }

    private Matrix<T> TransformWithTargetFloat(Matrix<T> data, Vector<T> target)
    {
        int numRows = data.Rows;
        int numCols = data.Columns;
        var result = new Matrix<T>(numRows, numCols);
        if (numRows == 0 || numCols == 0) return result;

        var processSet = new HashSet<int>(GetColumnsToProcess(numCols));
        ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(data.AsSpan()));
        ref float tgt = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(target.AsSpan()));
        ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));

        T gmT = _globalMean;
        float globalMean = Unsafe.As<T, float>(ref gmT);
        float prior = (float)_prior;
        float priorMean = prior * globalMean;

        int[] order = ArrayPool<int>.Shared.Rent(numRows);
        int[] orderPosition = ArrayPool<int>.Shared.Rent(numRows);
        float[] uniq = ArrayPool<float>.Shared.Rent(numRows);
        long[] sortKeys = ArrayPool<long>.Shared.Rent(numRows);
        int[] visit = ArrayPool<int>.Shared.Rent(numRows);
        try
        {
            var random = RandomHelper.CreateSeededRandom(_randomState);
            for (int i = 0; i < numRows; i++) order[i] = i;
            for (int i = numRows - 1; i > 0; i--)
            {
                int j = random.Next(i + 1);
                (order[i], order[j]) = (order[j], order[i]);
            }
            for (int t = 0; t < numRows; t++) orderPosition[order[t]] = t;

            for (int col = 0; col < numCols; col++)
            {
                if (!processSet.Contains(col))
                {
                    for (int r = 0; r < numRows; r++)
                    {
                        int pos = r * numCols + col;
                        Unsafe.Add(ref dst, pos) = Unsafe.Add(ref src, pos);
                    }
                    continue;
                }

                for (int r = 0; r < numRows; r++)
                {
                    uniq[r] = Unsafe.Add(ref src, r * numCols + col);
                }
                Array.Sort(uniq, 0, numRows);
                int nUnique = 1;
                for (int r = 1; r < numRows; r++)
                {
                    if (!SortedCategorySearch.SameCategory(uniq[r], uniq[nUnique - 1]))
                    {
                        uniq[nUnique++] = uniq[r];
                    }
                }

                ref float uniqRef = ref MemoryMarshal.GetReference(uniq.AsSpan());
                for (int r = 0; r < numRows; r++)
                {
                    int catIdx = BinarySearchFloat(ref uniqRef, nUnique, Unsafe.Add(ref src, r * numCols + col));
                    if (catIdx < 0)
                        throw new InvalidOperationException("CatBoostEncoder: a training value is missing from its own category table.");
                    sortKeys[r] = (long)catIdx * numRows + orderPosition[r];
                    visit[r] = r;
                }
                Array.Sort(sortKeys, visit, 0, numRows);

                long prevCat = -1;
                float runningSum = 0.0f;
                int runningCount = 0;
                for (int t = 0; t < numRows; t++)
                {
                    long cat = sortKeys[t] / numRows;
                    if (cat != prevCat)
                    {
                        prevCat = cat;
                        runningSum = 0.0f;
                        runningCount = 0;
                    }
                    int row = visit[t];
                    Unsafe.Add(ref dst, row * numCols + col) = (runningSum + priorMean) / (runningCount + prior);
                    runningSum += Unsafe.Add(ref tgt, row);
                    runningCount++;
                }
            }
        }
        finally
        {
            ArrayPool<int>.Shared.Return(order);
            ArrayPool<int>.Shared.Return(orderPosition);
            ArrayPool<float>.Shared.Return(uniq);
            ArrayPool<long>.Shared.Return(sortKeys);
            ArrayPool<int>.Shared.Return(visit);
        }

        return result;
    }

    /// <summary>
    /// Ordered target encoding of one column: each row is encoded from the target sum and count of the rows of
    /// its category visited before it, <c>(sum + prior * mean) / (count + prior)</c>.
    /// </summary>
    private Tensor<T> OrderedEncoding(Tensor<T> column, Tensor<T> y, int[] orderPosition, T priorMean, T prior)
    {
        var engine = Engine;
        int numRows = column.Length;
        var categories = PreprocessingTensorOps.SortedUnique(column);
        var category = PreprocessingTensorOps.LookupSorted(categories, column, out _).AsSpan().ToArray();

        // Visit the rows grouped by category and, within a category, in shuffled order
        var keys = new long[numRows];
        var visit = new int[numRows];
        for (int r = 0; r < numRows; r++)
        {
            keys[r] = (long)category[r] * numRows + orderPosition[r];
            visit[r] = r;
        }

        Array.Sort(keys, visit);

        // Start of each category run in the visit order, and each row's place in the visit order
        var runStart = new int[numRows];
        var previousCount = new int[numRows];
        var visitPosition = new int[numRows];
        for (int t = 0; t < numRows; t++)
        {
            bool newRun = t == 0 || category[visit[t]] != category[visit[t - 1]];
            runStart[t] = newRun ? t : runStart[t - 1];
            previousCount[t] = t - runStart[t];
            visitPosition[visit[t]] = t;
        }

        // Target sum of the earlier rows of the same category: an exclusive prefix sum restarted at every category
        // run. Each run gets its own cumulative sum (shifted by one row) so a NaN or infinite target, or the
        // rounding of a long running total, never leaks into another category, as with master's per-category sums.
        var visited = engine.TensorIndexSelect(y, new Tensor<int>(visit, new[] { numRows }), 0);
        var runs = new List<Tensor<T>>();
        for (int start = 0; start < numRows;)
        {
            int end = start + 1;
            while (end < numRows && runStart[end] == start)
                end++;

            int length = end - start;
            var first = new Tensor<T>(new[] { 1 });
            runs.Add(length == 1
                ? first
                : engine.TensorConcatenate(new[]
                {
                    first,
                    engine.TensorCumSum(engine.TensorSlice(visited, new[] { start }, new[] { length - 1 }), 0),
                }, 0));
            start = end;
        }

        var previousSum = runs.Count == 1 ? runs[0] : engine.TensorConcatenate(runs.ToArray(), 0);

        // Ordered target encoding formula
        var encoded = engine.TensorDivide(
            engine.TensorAddScalar(previousSum, priorMean),
            engine.TensorAddScalar(new Tensor<int>(previousCount, new[] { numRows }).Cast<T>(), prior));
        return engine.TensorIndexSelect(encoded, new Tensor<int>(visitPosition, new[] { numRows }), 0);
    }

    /// <summary>
    /// Transforms new data using full category statistics.
    /// </summary>
    /// <param name="data">The data to transform.</param>
    /// <returns>The encoded data.</returns>
    protected override Matrix<T> TransformCore(Matrix<T> data)
    {
        if (_categoryStats is null)
        {
            throw new InvalidOperationException("Encoder has not been fitted.");
        }

        if (Engine.GetType() == typeof(CpuEngine) && !GraphMode.IsActive && GradientTape<T>.Current is null)
        {
            if (typeof(T) == typeof(double))
                return TransformCoreDouble(data);
            if (typeof(T) == typeof(float))
                return TransformCoreFloat(data);
        }

        var processSet = new HashSet<int>(GetColumnsToProcess(data.Columns));
        return CategoryValueMap<T>.EncodeColumns(data, processSet, _categoryStats, _ => _globalMean,
            _handleUnknown == CatBoostHandleUnknown.Error);
    }

    private Matrix<T> TransformCoreDouble(Matrix<T> data)
    {
        var mapDict = _categoryStats ?? throw new InvalidOperationException("Encoder has not been fitted.");
        int numRows = data.Rows;
        int numCols = data.Columns;
        var result = new Matrix<T>(numRows, numCols);
        if (numRows == 0 || numCols == 0) return result;

        var processSet = new HashSet<int>(GetColumnsToProcess(numCols));
        ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(data.AsSpan()));
        ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
        T gmT = _globalMean;
        double fallback = Unsafe.As<T, double>(ref gmT);
        bool throwOnUnknown = _handleUnknown == CatBoostHandleUnknown.Error;

        for (int j = 0; j < numCols; j++)
        {
            if (!processSet.Contains(j))
            {
                for (int r = 0; r < numRows; r++)
                {
                    int pos = r * numCols + j;
                    Unsafe.Add(ref dst, pos) = Unsafe.Add(ref src, pos);
                }
                continue;
            }

            if (!mapDict.TryGetValue(j, out var map) || map.Count == 0)
            {
                if (throwOnUnknown)
                    throw new ArgumentException($"Unknown category value: {Unsafe.Add(ref src, j)} in column {j}");
                for (int r = 0; r < numRows; r++) Unsafe.Add(ref dst, r * numCols + j) = fallback;
                continue;
            }

            int nCats = map.Count;
            ref double cats = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(map.Categories.AsSpan()));
            ref double encVals = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(map.Values.AsSpan()));
            for (int r = 0; r < numRows; r++)
            {
                int pos = r * numCols + j;
                double val = Unsafe.Add(ref src, pos);
                int idx = BinarySearchDouble(ref cats, nCats, val);
                if (idx >= 0) Unsafe.Add(ref dst, pos) = Unsafe.Add(ref encVals, idx);
                else
                {
                    if (throwOnUnknown)
                        throw new ArgumentException($"Unknown category value: {val} in column {j}");
                    Unsafe.Add(ref dst, pos) = fallback;
                }
            }
        }
        return result;
    }

    private Matrix<T> TransformCoreFloat(Matrix<T> data)
    {
        var mapDict = _categoryStats ?? throw new InvalidOperationException("Encoder has not been fitted.");
        int numRows = data.Rows;
        int numCols = data.Columns;
        var result = new Matrix<T>(numRows, numCols);
        if (numRows == 0 || numCols == 0) return result;

        var processSet = new HashSet<int>(GetColumnsToProcess(numCols));
        ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(data.AsSpan()));
        ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
        T gmT = _globalMean;
        float fallback = Unsafe.As<T, float>(ref gmT);
        bool throwOnUnknown = _handleUnknown == CatBoostHandleUnknown.Error;

        for (int j = 0; j < numCols; j++)
        {
            if (!processSet.Contains(j))
            {
                for (int r = 0; r < numRows; r++)
                {
                    int pos = r * numCols + j;
                    Unsafe.Add(ref dst, pos) = Unsafe.Add(ref src, pos);
                }
                continue;
            }

            if (!mapDict.TryGetValue(j, out var map) || map.Count == 0)
            {
                if (throwOnUnknown)
                    throw new ArgumentException($"Unknown category value: {Unsafe.Add(ref src, j)} in column {j}");
                for (int r = 0; r < numRows; r++) Unsafe.Add(ref dst, r * numCols + j) = fallback;
                continue;
            }

            int nCats = map.Count;
            ref float cats = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(map.Categories.AsSpan()));
            ref float encVals = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(map.Values.AsSpan()));
            for (int r = 0; r < numRows; r++)
            {
                int pos = r * numCols + j;
                float val = Unsafe.Add(ref src, pos);
                int idx = BinarySearchFloat(ref cats, nCats, val);
                if (idx >= 0) Unsafe.Add(ref dst, pos) = Unsafe.Add(ref encVals, idx);
                else
                {
                    if (throwOnUnknown)
                        throw new ArgumentException($"Unknown category value: {val} in column {j}");
                    Unsafe.Add(ref dst, pos) = fallback;
                }
            }
        }
        return result;
    }

    private static int BinarySearchDouble(ref double sorted, int length, double value)
        => SortedCategorySearch.IndexOf(ref sorted, length, value);

    private static int BinarySearchFloat(ref float sorted, int length, float value)
        => SortedCategorySearch.IndexOf(ref sorted, length, value);

    /// <summary>
    /// Inverse transformation is not supported.
    /// </summary>
    protected override Matrix<T> InverseTransformCore(Matrix<T> data)
    {
        throw new NotSupportedException("CatBoostEncoder does not support inverse transformation.");
    }

    /// <summary>
    /// Gets the output feature names after transformation.
    /// </summary>
    public override string[] GetFeatureNamesOut(string[]? inputFeatureNames = null)
    {
        return inputFeatureNames ?? Array.Empty<string>();
    }
}

/// <summary>
/// Specifies how to handle unknown categories during transformation.
/// </summary>
public enum CatBoostHandleUnknown
{
    /// <summary>
    /// Use the global target mean for unknown categories.
    /// </summary>
    UseGlobalMean,

    /// <summary>
    /// Raise an error when an unknown category is encountered.
    /// </summary>
    Error
}
