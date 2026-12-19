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

namespace AiDotNet.Preprocessing.Encoders;

/// <summary>
/// Encodes categorical features using leave-one-out target encoding.
/// </summary>
/// <remarks>
/// <para>
/// LeaveOneOutEncoder is similar to TargetEncoder but uses leave-one-out statistics
/// to prevent overfitting. For each sample, the encoding is computed using all other
/// samples in the same category, excluding the current sample.
/// </para>
/// <para>
/// This reduces the risk of target leakage during training while still capturing
/// the relationship between categories and the target variable.
/// </para>
/// <para><b>For Beginners:</b> Regular target encoding can overfit because it uses
/// the same data to encode and train. Leave-one-out encoding prevents this:
/// - When encoding row 1, it uses the average of all OTHER rows with the same category
/// - This prevents the model from "cheating" by memorizing individual samples
///
/// Example: If "Category A" has 3 samples with targets [1, 0, 1]:
/// - Row 1 gets encoded as average of [0, 1] = 0.5
/// - Row 2 gets encoded as average of [1, 1] = 1.0
/// - Row 3 gets encoded as average of [1, 0] = 0.5
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type for calculations (e.g., float, double).</typeparam>
[ComponentType(ComponentType.Encoder)]
[PipelineStage(PipelineStage.Preprocessing)]
public class LeaveOneOutEncoder<T> : TransformerBase<T, Matrix<T>, Matrix<T>>
{
    private readonly double _smoothing;
    private readonly LeaveOneOutHandleUnknown _handleUnknown;

    // Fitted parameters
    private Dictionary<int, CategoryStatistics>? _categoryStats;
    private T _globalMean = MathHelper.GetNumericOperations<T>().Zero;
    private int _nInputFeatures;

    /// <summary>
    /// Gets the smoothing parameter.
    /// </summary>
    public double Smoothing => _smoothing;

    /// <summary>
    /// Gets how unknown categories are handled.
    /// </summary>
    public LeaveOneOutHandleUnknown HandleUnknown => _handleUnknown;

    /// <summary>
    /// Gets the global target mean.
    /// </summary>
    public T GlobalMean => _globalMean;

    /// <summary>
    /// Gets whether this transformer supports inverse transformation.
    /// </summary>
    public override bool SupportsInverseTransform => false;

    /// <summary>
    /// Creates a new instance of <see cref="LeaveOneOutEncoder{T}"/>.
    /// </summary>
    /// <param name="smoothing">Smoothing parameter for regularization. Defaults to 1.0.</param>
    /// <param name="handleUnknown">How to handle unknown categories. Defaults to UseGlobalMean.</param>
    /// <param name="columnIndices">The column indices to encode, or null for all columns.</param>
    public LeaveOneOutEncoder(
        double smoothing = 1.0,
        LeaveOneOutHandleUnknown handleUnknown = LeaveOneOutHandleUnknown.UseGlobalMean,
        int[]? columnIndices = null)
        : base(columnIndices)
    {
        if (smoothing < 0)
        {
            throw new ArgumentException("Smoothing must be non-negative.", nameof(smoothing));
        }

        _smoothing = smoothing;
        _handleUnknown = handleUnknown;
    }

    /// <summary>
    /// Fits the encoder (requires target via specialized Fit method).
    /// </summary>
    protected override void FitCore(Matrix<T> data)
    {
        throw new InvalidOperationException(
            "LeaveOneOutEncoder requires target values for fitting. Use Fit(Matrix<T> data, Vector<T> target) instead.");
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

        // Compute category statistics (per-category target sums and counts)
        _categoryStats = new Dictionary<int, CategoryStatistics>();
        foreach (int col in columnsToProcess)
        {
            var column = PreprocessingTensorOps.Column(data, col);
            var categories = PreprocessingTensorOps.SortedUnique(column);
            var position = PreprocessingTensorOps.LookupSorted(categories, column, out _);
            _categoryStats[col] = new CategoryStatistics(
                categories,
                PreprocessingTensorOps.CategorySums(position, y, categories.Length),
                PreprocessingTensorOps.CategoryCounts<T>(position, categories.Length));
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

        _categoryStats = new Dictionary<int, CategoryStatistics>(columnsToProcess.Length);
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
                    if (keys[r] != prev) { nUnique++; prev = keys[r]; }
                }

                var catsVec = new Vector<T>(nUnique);
                var sumsVec = new Vector<T>(nUnique);
                var cntsVec = new Vector<T>(nUnique);
                ref double dstCats = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(catsVec.AsWritableSpan()));
                ref double dstSums = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(sumsVec.AsWritableSpan()));
                ref double dstCnts = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(cntsVec.AsWritableSpan()));

                int outIdx = 0;
                int start = 0;
                while (start < numRows)
                {
                    double cat = keys[start];
                    double sum = vals[start];
                    int end = start + 1;
                    while (end < numRows && keys[end] == cat) { sum += vals[end]; end++; }
                    Unsafe.Add(ref dstCats, outIdx) = cat;
                    Unsafe.Add(ref dstSums, outIdx) = sum;
                    Unsafe.Add(ref dstCnts, outIdx) = end - start;
                    outIdx++;
                    start = end;
                }

                _categoryStats[col] = new CategoryStatistics(
                    Tensor<T>.FromVector(catsVec),
                    Tensor<T>.FromVector(sumsVec),
                    Tensor<T>.FromVector(cntsVec));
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

        _categoryStats = new Dictionary<int, CategoryStatistics>(columnsToProcess.Length);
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
                    if (keys[r] != prev) { nUnique++; prev = keys[r]; }
                }

                var catsVec = new Vector<T>(nUnique);
                var sumsVec = new Vector<T>(nUnique);
                var cntsVec = new Vector<T>(nUnique);
                ref float dstCats = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(catsVec.AsWritableSpan()));
                ref float dstSums = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(sumsVec.AsWritableSpan()));
                ref float dstCnts = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(cntsVec.AsWritableSpan()));

                int outIdx = 0;
                int start = 0;
                while (start < numRows)
                {
                    float cat = keys[start];
                    float sum = vals[start];
                    int end = start + 1;
                    while (end < numRows && keys[end] == cat) { sum += vals[end]; end++; }
                    Unsafe.Add(ref dstCats, outIdx) = cat;
                    Unsafe.Add(ref dstSums, outIdx) = sum;
                    Unsafe.Add(ref dstCnts, outIdx) = end - start;
                    outIdx++;
                    start = end;
                }

                _categoryStats[col] = new CategoryStatistics(
                    Tensor<T>.FromVector(catsVec),
                    Tensor<T>.FromVector(sumsVec),
                    Tensor<T>.FromVector(cntsVec));
            }
        }
        finally
        {
            ArrayPool<float>.Shared.Return(keys);
            ArrayPool<float>.Shared.Return(vals);
        }
    }

    /// <summary>
    /// Fits and transforms using leave-one-out encoding.
    /// </summary>
    /// <param name="data">The feature matrix.</param>
    /// <param name="target">The target values.</param>
    /// <returns>The encoded data with leave-one-out statistics.</returns>
    public Matrix<T> FitTransform(Matrix<T> data, Vector<T> target)
    {
        Fit(data, target);
        return TransformWithTarget(data, target);
    }

    /// <summary>
    /// Transforms the data using leave-one-out encoding (requires target for training data).
    /// </summary>
    /// <param name="data">The data to transform.</param>
    /// <param name="target">The target values (for leave-one-out calculation).</param>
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
        var globalMean = PreprocessingTensorOps.Filled(new[] { numRows }, _globalMean);
        T smoothing = NumOps.FromDouble(_smoothing);
        T smoothedPrior = NumOps.Multiply(smoothing, _globalMean);
        var columns = new List<Tensor<T>>(numColumns);

        for (int j = 0; j < numColumns; j++)
        {
            var column = PreprocessingTensorOps.Column(data, j);
            if (processSet.Contains(j))
            {
                if (_categoryStats.TryGetValue(j, out var stats) && stats.Categories.Length > 0 && numRows > 0)
                {
                    // Leave-one-out: exclude the current sample from the statistics of its category
                    var position = PreprocessingTensorOps.LookupSorted(stats.Categories, column, out var found);
                    var looSum = engine.TensorSubtract(engine.TensorIndexSelect(stats.Sums, position, 0), y);
                    var looCount = engine.TensorSubtractScalar(engine.TensorIndexSelect(stats.Counts, position, 0), NumOps.One);
                    var looMean = engine.TensorDivide(looSum, looCount);

                    // Apply smoothing; the only sample of its category uses the global mean
                    var smoothed = engine.TensorDivide(
                        engine.TensorAddScalar(engine.TensorMultiply(looCount, looMean), smoothedPrior),
                        engine.TensorAddScalar(looCount, smoothing));
                    var encoded = engine.TensorWhere(engine.TensorGreaterThan(looCount, NumOps.Zero), smoothed, globalMean);
                    column = engine.TensorWhere(found, encoded, globalMean);
                }
                else
                {
                    column = globalMean;
                }
            }

            columns.Add(column);
        }

        return PreprocessingTensorOps.StackColumns(columns, numRows);
    }

    private Matrix<T> TransformWithTargetDouble(Matrix<T> data, Vector<T> target)
    {
        var statsDict = _categoryStats ?? throw new InvalidOperationException("Encoder has not been fitted.");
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
        double smoothing = _smoothing;
        double smoothedPrior = smoothing * globalMean;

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

            if (!statsDict.TryGetValue(j, out var stats) || stats.Categories.Length == 0)
            {
                for (int r = 0; r < numRows; r++) Unsafe.Add(ref dst, r * numCols + j) = globalMean;
                continue;
            }

            int nCats = stats.Categories.Length;
            ref double cats = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(stats.Categories.AsSpan()));
            ref double sums = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(stats.Sums.AsSpan()));
            ref double counts = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(stats.Counts.AsSpan()));

            for (int r = 0; r < numRows; r++)
            {
                int pos = r * numCols + j;
                double val = Unsafe.Add(ref src, pos);
                int idx = BinarySearchDouble(ref cats, nCats, val);
                if (idx >= 0)
                {
                    double looCount = Unsafe.Add(ref counts, idx) - 1.0;
                    if (looCount > 0.0)
                    {
                        double looSum = Unsafe.Add(ref sums, idx) - Unsafe.Add(ref tgt, r);
                        Unsafe.Add(ref dst, pos) = (looSum + smoothedPrior) / (looCount + smoothing);
                        continue;
                    }
                }
                Unsafe.Add(ref dst, pos) = globalMean;
            }
        }
        return result;
    }

    private Matrix<T> TransformWithTargetFloat(Matrix<T> data, Vector<T> target)
    {
        var statsDict = _categoryStats ?? throw new InvalidOperationException("Encoder has not been fitted.");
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
        float smoothing = (float)_smoothing;
        float smoothedPrior = smoothing * globalMean;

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

            if (!statsDict.TryGetValue(j, out var stats) || stats.Categories.Length == 0)
            {
                for (int r = 0; r < numRows; r++) Unsafe.Add(ref dst, r * numCols + j) = globalMean;
                continue;
            }

            int nCats = stats.Categories.Length;
            ref float cats = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(stats.Categories.AsSpan()));
            ref float sums = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(stats.Sums.AsSpan()));
            ref float counts = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(stats.Counts.AsSpan()));

            for (int r = 0; r < numRows; r++)
            {
                int pos = r * numCols + j;
                float val = Unsafe.Add(ref src, pos);
                int idx = BinarySearchFloat(ref cats, nCats, val);
                if (idx >= 0)
                {
                    float looCount = Unsafe.Add(ref counts, idx) - 1.0f;
                    if (looCount > 0.0f)
                    {
                        float looSum = Unsafe.Add(ref sums, idx) - Unsafe.Add(ref tgt, r);
                        Unsafe.Add(ref dst, pos) = (looSum + smoothedPrior) / (looCount + smoothing);
                        continue;
                    }
                }
                Unsafe.Add(ref dst, pos) = globalMean;
            }
        }
        return result;
    }

    /// <summary>
    /// Transforms new data using full category statistics (for test data).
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

        // Use full category statistics for test data: (count * mean + smoothing * global) / (count + smoothing)
        var engine = Engine;
        T smoothing = NumOps.FromDouble(_smoothing);
        T smoothedPrior = NumOps.Multiply(smoothing, _globalMean);
        var maps = new Dictionary<int, CategoryValueMap<T>>();
        foreach (var entry in _categoryStats)
        {
            var stats = entry.Value;
            var mean = engine.TensorDivide(stats.Sums, stats.Counts);
            var encoded = engine.TensorDivide(
                engine.TensorAddScalar(engine.TensorMultiply(stats.Counts, mean), smoothedPrior),
                engine.TensorAddScalar(stats.Counts, smoothing));
            maps[entry.Key] = new CategoryValueMap<T>(stats.Categories, encoded);
        }

        var processSet = new HashSet<int>(GetColumnsToProcess(data.Columns));
        return CategoryValueMap<T>.EncodeColumns(data, processSet, maps, _ => _globalMean,
            _handleUnknown == LeaveOneOutHandleUnknown.Error);
    }

    private Matrix<T> TransformCoreDouble(Matrix<T> data)
    {
        var statsDict = _categoryStats ?? throw new InvalidOperationException("Encoder has not been fitted.");
        int numRows = data.Rows;
        int numCols = data.Columns;
        var result = new Matrix<T>(numRows, numCols);
        if (numRows == 0 || numCols == 0) return result;

        var processSet = new HashSet<int>(GetColumnsToProcess(numCols));
        ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(data.AsSpan()));
        ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));

        T gmT = _globalMean;
        double globalMean = Unsafe.As<T, double>(ref gmT);
        double smoothing = _smoothing;
        double smoothedPrior = smoothing * globalMean;
        bool throwOnUnknown = _handleUnknown == LeaveOneOutHandleUnknown.Error;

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

            if (!statsDict.TryGetValue(j, out var stats) || stats.Categories.Length == 0)
            {
                if (throwOnUnknown)
                    throw new ArgumentException($"Unknown category value: {Unsafe.Add(ref src, j)} in column {j}");
                for (int r = 0; r < numRows; r++) Unsafe.Add(ref dst, r * numCols + j) = globalMean;
                continue;
            }

            int nCats = stats.Categories.Length;
            ref double cats = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(stats.Categories.AsSpan()));
            ref double sums = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(stats.Sums.AsSpan()));
            ref double counts = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(stats.Counts.AsSpan()));

            for (int r = 0; r < numRows; r++)
            {
                int pos = r * numCols + j;
                double val = Unsafe.Add(ref src, pos);
                int idx = BinarySearchDouble(ref cats, nCats, val);
                if (idx >= 0)
                {
                    Unsafe.Add(ref dst, pos) = (Unsafe.Add(ref sums, idx) + smoothedPrior) / (Unsafe.Add(ref counts, idx) + smoothing);
                }
                else
                {
                    if (throwOnUnknown)
                        throw new ArgumentException($"Unknown category value: {val} in column {j}");
                    Unsafe.Add(ref dst, pos) = globalMean;
                }
            }
        }
        return result;
    }

    private Matrix<T> TransformCoreFloat(Matrix<T> data)
    {
        var statsDict = _categoryStats ?? throw new InvalidOperationException("Encoder has not been fitted.");
        int numRows = data.Rows;
        int numCols = data.Columns;
        var result = new Matrix<T>(numRows, numCols);
        if (numRows == 0 || numCols == 0) return result;

        var processSet = new HashSet<int>(GetColumnsToProcess(numCols));
        ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(data.AsSpan()));
        ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));

        T gmT = _globalMean;
        float globalMean = Unsafe.As<T, float>(ref gmT);
        float smoothing = (float)_smoothing;
        float smoothedPrior = smoothing * globalMean;
        bool throwOnUnknown = _handleUnknown == LeaveOneOutHandleUnknown.Error;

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

            if (!statsDict.TryGetValue(j, out var stats) || stats.Categories.Length == 0)
            {
                if (throwOnUnknown)
                    throw new ArgumentException($"Unknown category value: {Unsafe.Add(ref src, j)} in column {j}");
                for (int r = 0; r < numRows; r++) Unsafe.Add(ref dst, r * numCols + j) = globalMean;
                continue;
            }

            int nCats = stats.Categories.Length;
            ref float cats = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(stats.Categories.AsSpan()));
            ref float sums = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(stats.Sums.AsSpan()));
            ref float counts = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(stats.Counts.AsSpan()));

            for (int r = 0; r < numRows; r++)
            {
                int pos = r * numCols + j;
                float val = Unsafe.Add(ref src, pos);
                int idx = BinarySearchFloat(ref cats, nCats, val);
                if (idx >= 0)
                {
                    Unsafe.Add(ref dst, pos) = (Unsafe.Add(ref sums, idx) + smoothedPrior) / (Unsafe.Add(ref counts, idx) + smoothing);
                }
                else
                {
                    if (throwOnUnknown)
                        throw new ArgumentException($"Unknown category value: {val} in column {j}");
                    Unsafe.Add(ref dst, pos) = globalMean;
                }
            }
        }
        return result;
    }

    private static int BinarySearchDouble(ref double sorted, int length, double value)
    {
        int lo = 0;
        int hi = length - 1;
        while (lo <= hi)
        {
            int mid = lo + ((hi - lo) >> 1);
            double c = Unsafe.Add(ref sorted, mid);
            if (c == value) return mid;
            if (c < value) lo = mid + 1;
            else hi = mid - 1;
        }
        return -1;
    }

    private static int BinarySearchFloat(ref float sorted, int length, float value)
    {
        int lo = 0;
        int hi = length - 1;
        while (lo <= hi)
        {
            int mid = lo + ((hi - lo) >> 1);
            float c = Unsafe.Add(ref sorted, mid);
            if (c == value) return mid;
            if (c < value) lo = mid + 1;
            else hi = mid - 1;
        }
        return -1;
    }

    private sealed class CategoryStatistics
    {
        public CategoryStatistics(Tensor<T> categories, Tensor<T> sums, Tensor<T> counts)
        {
            // Engine results kept across calls: copy them out of any tensor arena
            Categories = CategoryValueMap<T>.Owned(categories);
            Sums = CategoryValueMap<T>.Owned(sums);
            Counts = CategoryValueMap<T>.Owned(counts);
        }

        public Tensor<T> Categories { get; }

        public Tensor<T> Sums { get; }

        public Tensor<T> Counts { get; }
    }

    /// <summary>
    /// Inverse transformation is not supported.
    /// </summary>
    protected override Matrix<T> InverseTransformCore(Matrix<T> data)
    {
        throw new NotSupportedException("LeaveOneOutEncoder does not support inverse transformation.");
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
public enum LeaveOneOutHandleUnknown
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
