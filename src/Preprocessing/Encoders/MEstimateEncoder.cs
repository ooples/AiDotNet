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
/// Encodes categorical features using M-estimate regularization.
/// </summary>
/// <remarks>
/// <para>
/// MEstimateEncoder applies M-estimate smoothing to target encoding, which adds
/// a regularization parameter 'm' that controls shrinkage toward the global mean.
/// </para>
/// <para>
/// The formula: encoded = (n * category_mean + m * global_mean) / (n + m)
/// where n is the count of samples in the category and m is the smoothing parameter.
/// </para>
/// <para><b>For Beginners:</b> M-estimate is like adding 'm' fake samples:
/// - Each fake sample has the global mean as its target
/// - Categories with few samples get pulled toward the global mean
/// - Categories with many samples stay close to their actual mean
/// - Higher m = more smoothing toward global mean
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type for calculations (e.g., float, double).</typeparam>
[ComponentType(ComponentType.Encoder)]
[PipelineStage(PipelineStage.Preprocessing)]
public class MEstimateEncoder<T> : TransformerBase<T, Matrix<T>, Matrix<T>>
{
    private readonly double _m;
    private readonly MEstimateHandleUnknown _handleUnknown;

    // Fitted parameters
    private Dictionary<int, CategoryValueMap<T>>? _encodingMap;
    private T _globalMean = MathHelper.GetNumericOperations<T>().Zero;
    private int _nInputFeatures;

    /// <summary>
    /// Gets the smoothing parameter m.
    /// </summary>
    public double M => _m;

    /// <summary>
    /// Gets how unknown categories are handled.
    /// </summary>
    public MEstimateHandleUnknown HandleUnknown => _handleUnknown;

    /// <summary>
    /// Gets the global target mean.
    /// </summary>
    public T GlobalMean => _globalMean;

    /// <summary>
    /// Gets whether this transformer supports inverse transformation.
    /// </summary>
    public override bool SupportsInverseTransform => false;

    /// <summary>
    /// Creates a new instance of <see cref="MEstimateEncoder{T}"/>.
    /// </summary>
    /// <param name="m">Smoothing parameter (number of virtual samples). Defaults to 1.0.</param>
    /// <param name="handleUnknown">How to handle unknown categories. Defaults to UseGlobalMean.</param>
    /// <param name="columnIndices">The column indices to encode, or null for all columns.</param>
    public MEstimateEncoder(
        double m = 1.0,
        MEstimateHandleUnknown handleUnknown = MEstimateHandleUnknown.UseGlobalMean,
        int[]? columnIndices = null)
        : base(columnIndices)
    {
        if (m < 0)
        {
            throw new ArgumentException("Smoothing parameter m must be non-negative.", nameof(m));
        }

        _m = m;
        _handleUnknown = handleUnknown;
    }

    /// <summary>
    /// Fits the encoder (requires target via specialized Fit method).
    /// </summary>
    protected override void FitCore(Matrix<T> data)
    {
        throw new InvalidOperationException(
            "MEstimateEncoder requires target values for fitting. Use Fit(Matrix<T> data, Vector<T> target) instead.");
    }

    /// <summary>
    /// Fits the encoder by computing M-estimate encodings.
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
        T m = NumOps.FromDouble(_m);
        T prior = NumOps.Multiply(m, _globalMean);

        // M-estimate per category: (sum + m * prior) / (count + m)
        _encodingMap = new Dictionary<int, CategoryValueMap<T>>();
        foreach (int col in columnsToProcess)
        {
            _encodingMap[col] = CategoryValueMap<T>.FromTargetStatistics(PreprocessingTensorOps.Column(data, col), y,
                (counts, sums) => engine.TensorDivide(engine.TensorAddScalar(sums, prior), engine.TensorAddScalar(counts, m)));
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
        for (int r = 0; r < numRows; r++)
        {
            totalSum += Unsafe.Add(ref tgt, r);
        }
        double globalMean = totalSum / numRows;
        _globalMean = Unsafe.As<double, T>(ref globalMean);
        double m = _m;
        double prior = m * globalMean;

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
                    if (keys[r] != prev)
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
                    while (end < numRows && keys[end] == cat)
                    {
                        sum += vals[end];
                        end++;
                    }
                    int count = end - start;
                    Unsafe.Add(ref dstCats, outIdx) = cat;
                    Unsafe.Add(ref dstEnc, outIdx) = (sum + prior) / (count + m);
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

    private void FitFloat(Matrix<T> data, Vector<T> target, int[] columnsToProcess)
    {
        int numRows = data.Rows;
        int numCols = data.Columns;
        ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(data.AsSpan()));
        ref float tgt = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(target.AsSpan()));

        float totalSum = 0.0f;
        for (int r = 0; r < numRows; r++)
        {
            totalSum += Unsafe.Add(ref tgt, r);
        }
        float globalMean = totalSum / numRows;
        _globalMean = Unsafe.As<float, T>(ref globalMean);
        float m = (float)_m;
        float prior = m * globalMean;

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
                    if (keys[r] != prev)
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
                    while (end < numRows && keys[end] == cat)
                    {
                        sum += vals[end];
                        end++;
                    }
                    int count = end - start;
                    Unsafe.Add(ref dstCats, outIdx) = cat;
                    Unsafe.Add(ref dstEnc, outIdx) = (sum + prior) / (count + m);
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
            throw new InvalidOperationException("MEstimateEncoder has not been fitted.");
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
            _handleUnknown == MEstimateHandleUnknown.Error);
    }

    private Matrix<T> TransformCoreDouble(Matrix<T> data)
    {
        var mapDict = _encodingMap ?? throw new InvalidOperationException("MEstimateEncoder has not been fitted.");
        int numRows = data.Rows;
        int numCols = data.Columns;
        var result = new Matrix<T>(numRows, numCols);
        if (numRows == 0 || numCols == 0) return result;

        var processSet = new HashSet<int>(GetColumnsToProcess(numCols));
        ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(data.AsSpan()));
        ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
        T gmT = _globalMean;
        double fallback = Unsafe.As<T, double>(ref gmT);
        bool throwOnUnknown = _handleUnknown == MEstimateHandleUnknown.Error;

        for (int j = 0; j < numCols; j++)
        {
            if (!processSet.Contains(j))
            {
                for (int r = 0; r < numRows; r++)
                {
                    int idx = r * numCols + j;
                    Unsafe.Add(ref dst, idx) = Unsafe.Add(ref src, idx);
                }
                continue;
            }

            if (!mapDict.TryGetValue(j, out var map) || map.Count == 0)
            {
                if (throwOnUnknown)
                    throw new ArgumentException($"Unknown category value: {Unsafe.Add(ref src, j)} in column {j}");
                for (int r = 0; r < numRows; r++)
                {
                    Unsafe.Add(ref dst, r * numCols + j) = fallback;
                }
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
                if (idx >= 0)
                {
                    Unsafe.Add(ref dst, pos) = Unsafe.Add(ref encVals, idx);
                }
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
        var mapDict = _encodingMap ?? throw new InvalidOperationException("MEstimateEncoder has not been fitted.");
        int numRows = data.Rows;
        int numCols = data.Columns;
        var result = new Matrix<T>(numRows, numCols);
        if (numRows == 0 || numCols == 0) return result;

        var processSet = new HashSet<int>(GetColumnsToProcess(numCols));
        ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(data.AsSpan()));
        ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
        T gmT = _globalMean;
        float fallback = Unsafe.As<T, float>(ref gmT);
        bool throwOnUnknown = _handleUnknown == MEstimateHandleUnknown.Error;

        for (int j = 0; j < numCols; j++)
        {
            if (!processSet.Contains(j))
            {
                for (int r = 0; r < numRows; r++)
                {
                    int idx = r * numCols + j;
                    Unsafe.Add(ref dst, idx) = Unsafe.Add(ref src, idx);
                }
                continue;
            }

            if (!mapDict.TryGetValue(j, out var map) || map.Count == 0)
            {
                if (throwOnUnknown)
                    throw new ArgumentException($"Unknown category value: {Unsafe.Add(ref src, j)} in column {j}");
                for (int r = 0; r < numRows; r++)
                {
                    Unsafe.Add(ref dst, r * numCols + j) = fallback;
                }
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
                if (idx >= 0)
                {
                    Unsafe.Add(ref dst, pos) = Unsafe.Add(ref encVals, idx);
                }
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

    /// <summary>
    /// Inverse transformation is not supported.
    /// </summary>
    protected override Matrix<T> InverseTransformCore(Matrix<T> data)
    {
        throw new NotSupportedException("MEstimateEncoder does not support inverse transformation.");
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
/// Specifies how to handle unknown categories in MEstimateEncoder.
/// </summary>
public enum MEstimateHandleUnknown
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
