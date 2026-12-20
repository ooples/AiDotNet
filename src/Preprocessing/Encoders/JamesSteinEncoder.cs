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
/// Encodes categorical features using James-Stein shrinkage estimation.
/// </summary>
/// <remarks>
/// <para>
/// JamesSteinEncoder uses Bayesian shrinkage to blend category-specific target means
/// with the global mean. Categories with more samples get weights closer to their
/// own mean, while rare categories shrink toward the global mean.
/// </para>
/// <para>
/// The shrinkage formula: encoded = (1 - B) * category_mean + B * global_mean
/// where B is the shrinkage factor based on sample size and variance.
/// </para>
/// <para><b>For Beginners:</b> This encoder balances between:
/// - Trusting category-specific averages (when we have lots of data)
/// - Falling back to the overall average (when category data is sparse)
/// - The balance is determined automatically using statistical theory
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type for calculations (e.g., float, double).</typeparam>
[ComponentType(ComponentType.Encoder)]
[PipelineStage(PipelineStage.Preprocessing)]
public class JamesSteinEncoder<T> : TransformerBase<T, Matrix<T>, Matrix<T>>
{
    private readonly JamesSteinHandleUnknown _handleUnknown;

    // Fitted parameters
    private Dictionary<int, CategoryValueMap<T>>? _encodingMap;
    private T _globalMean = MathHelper.GetNumericOperations<T>().Zero;
    private int _nInputFeatures;

    /// <summary>
    /// Gets how unknown categories are handled.
    /// </summary>
    public JamesSteinHandleUnknown HandleUnknown => _handleUnknown;

    /// <summary>
    /// Gets the global target mean.
    /// </summary>
    public T GlobalMean => _globalMean;

    /// <summary>
    /// Gets whether this transformer supports inverse transformation.
    /// </summary>
    public override bool SupportsInverseTransform => false;

    /// <summary>
    /// Creates a new instance of <see cref="JamesSteinEncoder{T}"/>.
    /// </summary>
    /// <param name="handleUnknown">How to handle unknown categories. Defaults to UseGlobalMean.</param>
    /// <param name="columnIndices">The column indices to encode, or null for all columns.</param>
    public JamesSteinEncoder(
        JamesSteinHandleUnknown handleUnknown = JamesSteinHandleUnknown.UseGlobalMean,
        int[]? columnIndices = null)
        : base(columnIndices)
    {
        _handleUnknown = handleUnknown;
    }

    /// <summary>
    /// Fits the encoder (requires target via specialized Fit method).
    /// </summary>
    protected override void FitCore(Matrix<T> data)
    {
        throw new InvalidOperationException(
            "JamesSteinEncoder requires target values for fitting. Use Fit(Matrix<T> data, Vector<T> target) instead.");
    }

    /// <summary>
    /// Fits the encoder by computing James-Stein shrinkage estimates.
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

        if (data.Rows > 1 && engine.GetType() == typeof(CpuEngine) && !GraphMode.IsActive && GradientTape<T>.Current is null)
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

        // Compute global mean and variance
        int n = target.Length;
        var y = Tensor<T>.FromVector(target);
        _globalMean = engine.TensorMean(y);
        T globalMean = _globalMean;
        // sigma = ||y - mean|| / sqrt(n - 1), from the max-scaled norm: the sum of squares itself overflows Half once
        // the deviations pass 256 / sqrt(n). sigma^2 < eps is tested as sigma < sqrt(eps).
        T eps = PreprocessingTensorOps.Tolerance<T>(1e-10);
        T globalStd = NumOps.Divide(
            PreprocessingTensorOps.RowNorms(engine.Reshape(engine.TensorSubtractScalar(y, globalMean), new[] { 1, n }))[0],
            NumOps.FromDouble(Math.Sqrt(n - 1)));
        T rootEps = NumOps.Sqrt(eps);
        bool degenerateVariance = NumOps.LessThan(globalStd, rootEps);
        T two = NumOps.FromDouble(2);

        _encodingMap = new Dictionary<int, CategoryValueMap<T>>();
        foreach (int col in columnsToProcess)
        {
            _encodingMap[col] = CategoryValueMap<T>.FromTargetStatistics(PreprocessingTensorOps.Column(data, col), y, (counts, sums) =>
            {
                var categoryMean = engine.TensorDivide(sums, counts);
                var full = PreprocessingTensorOps.Filled(new[] { counts.Length }, NumOps.One);

                // James-Stein shrinkage B = clamp(1 - (count - 2) * sigma^2 / (count * (mean - grand_mean)^2), 0, 1);
                // full shrinkage to the global mean for count <= 2, a degenerate variance or a vanishing denominator
                Tensor<T> shrinkage = full;
                if (!degenerateVariance)
                {
                    // (count - 2) sigma^2 / (count d^2) with d = mean - grand_mean, formed as
                    // ((count - 2) / count) (sigma / |d|)^2: the denominator count d^2 overflows Half (65504) for
                    // 300 rows 20 apart, which made B 1 (full shrinkage) where it is 0.005. The guard
                    // count d^2 >= eps is taken as |d| sqrt(count) >= sqrt(eps) for the same reason.
                    var gap = engine.TensorAbs(engine.TensorSubtractScalar(categoryMean, globalMean));
                    var ratio = engine.TensorMultiply(
                        engine.TensorDivide(engine.TensorSubtractScalar(counts, two), counts),
                        engine.TensorSquare(engine.TensorDivide(PreprocessingTensorOps.Filled(new[] { counts.Length }, globalStd), gap)));
                    var partial = engine.TensorClamp(PreprocessingTensorOps.OneMinus(ratio), NumOps.Zero, NumOps.One);
                    var shrinkable = engine.TensorMultiply(
                        engine.TensorGreaterThan(counts, two),
                        PreprocessingTensorOps.AtLeast(engine.TensorMultiply(gap, engine.TensorSqrt(counts)), rootEps));
                    shrinkage = engine.TensorWhere(shrinkable, partial, full);
                }

                // (1 - B) * category_mean + B * global_mean
                return engine.TensorAdd(
                    engine.TensorMultiply(PreprocessingTensorOps.OneMinus(shrinkage), categoryMean),
                    engine.TensorMultiplyScalar(shrinkage, globalMean));
            });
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

        double globalStd = ScaledStdDouble(ref tgt, numRows, globalMean);
        T epsT = PreprocessingTensorOps.Tolerance<T>(1e-10);
        double rootEps = Math.Sqrt(Unsafe.As<T, double>(ref epsT));
        bool degenerateVariance = globalStd < rootEps;

        _encodingMap = new Dictionary<int, CategoryValueMap<T>>(columnsToProcess.Length);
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
                    if (!SortedCategorySearch.SameCategory(keys[r], prev)) { nUnique++; prev = keys[r]; }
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
                    while (end < numRows && SortedCategorySearch.SameCategory(keys[end], cat)) { sum += vals[end]; end++; }
                    int count = end - start;
                    double catMean = sum / count;
                    double shrinkage = 1.0;
                    if (!degenerateVariance && count > 2)
                    {
                        double gap = Math.Abs(catMean - globalMean);
                        if (gap * Math.Sqrt(count) >= rootEps)
                        {
                            double sdOverGap = globalStd / gap;
                            double ratio = ((count - 2.0) / count) * sdOverGap * sdOverGap;
                            shrinkage = 1.0 - ratio;
                            if (shrinkage < 0.0) shrinkage = 0.0;
                            else if (shrinkage > 1.0) shrinkage = 1.0;
                        }
                    }
                    Unsafe.Add(ref dstCats, outIdx) = cat;
                    Unsafe.Add(ref dstEnc, outIdx) = (1.0 - shrinkage) * catMean + shrinkage * globalMean;
                    outIdx++;
                    start = end;
                }

                _encodingMap[col] = new CategoryValueMap<T>(catsVec, encVec);
            }
        }
        finally
        {
            ArrayPool<double>.Shared.Return(keys);
            ArrayPool<double>.Shared.Return(vals);
        }
    }

    /// <summary>
    /// sigma = ||y - mean|| / sqrt(n - 1) from the max-scaled norm, as the tensor fit does through
    /// <c>PreprocessingTensorOps.RowNorms</c>: squaring the raw deviations overflows once they pass ~1e154,
    /// which made sigma infinite and the shrinkage zero.
    /// </summary>
    private static double ScaledStdDouble(ref double tgt, int numRows, double globalMean)
    {
        double scale = 0.0;
        for (int r = 0; r < numRows; r++)
        {
            double diff = Unsafe.Add(ref tgt, r) - globalMean;
            if (double.IsNaN(diff)) return double.NaN;
            double ad = Math.Abs(diff);
            if (ad > scale) scale = ad;
        }
        if (scale == 0.0) return 0.0;
        if (double.IsInfinity(scale)) return double.PositiveInfinity;

        double invScale = 1.0 / scale;
        bool divide = double.IsInfinity(invScale);
        double sum = 0.0;
        for (int r = 0; r < numRows; r++)
        {
            double diff = Unsafe.Add(ref tgt, r) - globalMean;
            double u = divide ? diff / scale : diff * invScale;
            sum += u * u;
        }
        return scale * Math.Sqrt(sum) / Math.Sqrt(numRows - 1);
    }

    /// <summary>Float counterpart of <see cref="ScaledStdDouble"/>, with the deviations and norm in float.</summary>
    private static double ScaledStdFloat(ref float tgt, int numRows, float globalMean)
    {
        float scale = 0.0f;
        for (int r = 0; r < numRows; r++)
        {
            float diff = Unsafe.Add(ref tgt, r) - globalMean;
            if (float.IsNaN(diff)) return double.NaN;
            float ad = Math.Abs(diff);
            if (ad > scale) scale = ad;
        }
        if (scale == 0.0f) return 0.0;
        if (float.IsInfinity(scale)) return double.PositiveInfinity;

        float invScale = 1.0f / scale;
        bool divide = float.IsInfinity(invScale);
        double sum = 0.0;
        for (int r = 0; r < numRows; r++)
        {
            float diff = Unsafe.Add(ref tgt, r) - globalMean;
            float u = divide ? diff / scale : diff * invScale;
            sum += u * u;
        }
        float norm = scale * (float)Math.Sqrt(sum);
        return norm / (float)Math.Sqrt(numRows - 1);
    }

    private void FitFloat(Matrix<T> data, Vector<T> target, int[] columnsToProcess)
    {
        int numRows = data.Rows;
        int numCols = data.Columns;
        ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(data.AsSpan()));
        ref float tgt = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(target.AsSpan()));

        double totalSum = 0.0;
        for (int r = 0; r < numRows; r++) totalSum += Unsafe.Add(ref tgt, r);
        float globalMean = (float)(totalSum / numRows);
        _globalMean = Unsafe.As<float, T>(ref globalMean);

        double globalStd = ScaledStdFloat(ref tgt, numRows, globalMean);
        T epsT = PreprocessingTensorOps.Tolerance<T>(1e-10);
        double rootEps = Math.Sqrt(Unsafe.As<T, float>(ref epsT));
        bool degenerateVariance = globalStd < rootEps;

        _encodingMap = new Dictionary<int, CategoryValueMap<T>>(columnsToProcess.Length);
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
                    if (!SortedCategorySearch.SameCategory(keys[r], prev)) { nUnique++; prev = keys[r]; }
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
                    double sum = vals[start];
                    int end = start + 1;
                    while (end < numRows && SortedCategorySearch.SameCategory(keys[end], cat)) { sum += vals[end]; end++; }
                    int count = end - start;
                    double catMean = sum / count;
                    double shrinkage = 1.0;
                    if (!degenerateVariance && count > 2)
                    {
                        double gap = Math.Abs(catMean - globalMean);
                        if (gap * Math.Sqrt(count) >= rootEps)
                        {
                            double sdOverGap = globalStd / gap;
                            double ratio = ((count - 2.0) / count) * sdOverGap * sdOverGap;
                            shrinkage = 1.0 - ratio;
                            if (shrinkage < 0.0) shrinkage = 0.0;
                            else if (shrinkage > 1.0) shrinkage = 1.0;
                        }
                    }
                    Unsafe.Add(ref dstCats, outIdx) = cat;
                    Unsafe.Add(ref dstEnc, outIdx) = (float)((1.0 - shrinkage) * catMean + shrinkage * globalMean);
                    outIdx++;
                    start = end;
                }

                _encodingMap[col] = new CategoryValueMap<T>(catsVec, encVec);
            }
        }
        finally
        {
            ArrayPool<float>.Shared.Return(keys);
            ArrayPool<float>.Shared.Return(vals);
        }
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
    /// Transforms the data using fitted encodings.
    /// </summary>
    protected override Matrix<T> TransformCore(Matrix<T> data)
    {
        if (_encodingMap is null)
        {
            throw new InvalidOperationException("JamesSteinEncoder has not been fitted.");
        }

        if (Engine.GetType() == typeof(CpuEngine) && !GraphMode.IsActive && GradientTape<T>.Current is null)
        {
            if (typeof(T) == typeof(double))
                return TransformCoreDouble(data);
            if (typeof(T) == typeof(float))
                return TransformCoreFloat(data);
        }

        var processSet = new HashSet<int>(GetColumnsToProcess(data.Columns));
        return CategoryValueMap<T>.EncodeColumns(data, processSet, _encodingMap, _ => _globalMean,
            _handleUnknown == JamesSteinHandleUnknown.Error);
    }

    private Matrix<T> TransformCoreDouble(Matrix<T> data)
    {
        var mapDict = _encodingMap ?? throw new InvalidOperationException("JamesSteinEncoder has not been fitted.");
        int numRows = data.Rows;
        int numCols = data.Columns;
        var result = new Matrix<T>(numRows, numCols);
        if (numRows == 0 || numCols == 0) return result;

        var processSet = new HashSet<int>(GetColumnsToProcess(numCols));
        ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(data.AsSpan()));
        ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
        T gmT = _globalMean;
        double fallback = Unsafe.As<T, double>(ref gmT);
        bool throwOnUnknown = _handleUnknown == JamesSteinHandleUnknown.Error;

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
        var mapDict = _encodingMap ?? throw new InvalidOperationException("JamesSteinEncoder has not been fitted.");
        int numRows = data.Rows;
        int numCols = data.Columns;
        var result = new Matrix<T>(numRows, numCols);
        if (numRows == 0 || numCols == 0) return result;

        var processSet = new HashSet<int>(GetColumnsToProcess(numCols));
        ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(data.AsSpan()));
        ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
        T gmT = _globalMean;
        float fallback = Unsafe.As<T, float>(ref gmT);
        bool throwOnUnknown = _handleUnknown == JamesSteinHandleUnknown.Error;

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
        throw new NotSupportedException("JamesSteinEncoder does not support inverse transformation.");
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
/// Specifies how to handle unknown categories in JamesSteinEncoder.
/// </summary>
public enum JamesSteinHandleUnknown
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
