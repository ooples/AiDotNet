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
/// Encodes categorical features using frequency counts.
/// </summary>
/// <remarks>
/// <para>
/// CountEncoder replaces each category with its frequency count (number of occurrences)
/// in the training data. This creates a continuous feature that captures category popularity.
/// </para>
/// <para>
/// Options include normalizing counts to probabilities (0-1 range) or log-transforming
/// the counts to handle highly skewed distributions.
/// </para>
/// <para><b>For Beginners:</b> Instead of creating multiple columns, frequency encoding
/// replaces each category with how often it appears:
/// - Category "common" appearing 1000 times → 1000 (or 0.5 if normalized)
/// - Category "rare" appearing 10 times → 10 (or 0.005 if normalized)
///
/// This is useful when the popularity of a category is predictive of the target.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type for calculations (e.g., float, double).</typeparam>
[ComponentType(ComponentType.Encoder)]
[PipelineStage(PipelineStage.Preprocessing)]
public class CountEncoder<T> : TransformerBase<T, Matrix<T>, Matrix<T>>
{
    private readonly bool _normalize;
    private readonly bool _logTransform;
    private readonly CountEncoderHandleUnknown _handleUnknown;
    private readonly double _unknownValue;

    // Fitted parameters
    private Dictionary<int, CategoryValueMap<T>>? _countMaps;
    private int _nInputFeatures;
    private int _nTrainingSamples;

    /// <summary>
    /// Gets whether counts are normalized to probabilities.
    /// </summary>
    public bool Normalize => _normalize;

    /// <summary>
    /// Gets whether counts are log-transformed.
    /// </summary>
    public bool LogTransform => _logTransform;

    /// <summary>
    /// Gets how unknown categories are handled.
    /// </summary>
    public CountEncoderHandleUnknown HandleUnknown => _handleUnknown;

    /// <summary>
    /// Gets the count maps for each column.
    /// </summary>
    public Dictionary<int, CategoryValueMap<T>>? CountMaps => _countMaps;

    /// <summary>
    /// Gets whether this transformer supports inverse transformation.
    /// </summary>
    public override bool SupportsInverseTransform => false;

    /// <summary>
    /// Creates a new instance of <see cref="CountEncoder{T}"/>.
    /// </summary>
    /// <param name="normalize">If true, normalize counts to probabilities (0-1). Defaults to false.</param>
    /// <param name="logTransform">If true, apply log1p transform to counts. Defaults to false.</param>
    /// <param name="handleUnknown">How to handle unknown categories. Defaults to UseValue.</param>
    /// <param name="unknownValue">Value to use for unknown categories when HandleUnknown is UseValue. Defaults to 1.</param>
    /// <param name="columnIndices">The column indices to encode, or null for all columns.</param>
    public CountEncoder(
        bool normalize = false,
        bool logTransform = false,
        CountEncoderHandleUnknown handleUnknown = CountEncoderHandleUnknown.UseValue,
        double unknownValue = 1.0,
        int[]? columnIndices = null)
        : base(columnIndices)
    {
        if (unknownValue < 0)
        {
            throw new ArgumentException("Unknown value must be non-negative.", nameof(unknownValue));
        }

        _normalize = normalize;
        _logTransform = logTransform;
        _handleUnknown = handleUnknown;
        _unknownValue = unknownValue;
    }

    /// <summary>
    /// Learns the frequency counts from the training data.
    /// </summary>
    /// <param name="data">The training data matrix.</param>
    protected override void FitCore(Matrix<T> data)
    {
        _nInputFeatures = data.Columns;
        _nTrainingSamples = data.Rows;
        var engine = Engine;
        var columnsToProcess = GetColumnsToProcess(_nInputFeatures);

        if (engine.GetType() == typeof(CpuEngine) && !GraphMode.IsActive && GradientTape<T>.Current is null && _nTrainingSamples > 0)
        {
            if (typeof(T) == typeof(double))
            {
                FitCoreDouble(data, columnsToProcess);
                return;
            }
            if (typeof(T) == typeof(float))
            {
                FitCoreFloat(data, columnsToProcess);
                return;
            }
        }

        _countMaps = new Dictionary<int, CategoryValueMap<T>>();
        T trainingSamples = NumOps.FromDouble(_nTrainingSamples);

        foreach (int col in columnsToProcess)
        {
            // Count occurrences of each category
            var column = PreprocessingTensorOps.Column(data, col);
            var categories = PreprocessingTensorOps.SortedUnique(column);
            var position = PreprocessingTensorOps.LookupSorted(categories, column, out _);
            var counts = PreprocessingTensorOps.CategoryCounts<T>(position, categories.Length);

            // Apply normalization and log1p transform if requested
            if (_normalize)
                counts = engine.TensorDivideScalar(counts, trainingSamples);
            if (_logTransform)
                counts = engine.TensorLog1p(counts);

            _countMaps[col] = new CategoryValueMap<T>(categories, counts);
        }
    }

    /// <summary>
    /// Transforms the data by replacing categories with their counts/frequencies.
    /// </summary>
    /// <param name="data">The data to transform.</param>
    /// <returns>The transformed data with count values.</returns>
    protected override Matrix<T> TransformCore(Matrix<T> data)
    {
        if (_countMaps is null)
        {
            throw new InvalidOperationException("Encoder has not been fitted.");
        }

        int numRows = data.Rows;
        int numColumns = data.Columns;
        var processSet = new HashSet<int>(GetColumnsToProcess(numColumns));

        // Encoded value of an unknown category (UseValue)
        double unknownVal = _unknownValue;
        if (_normalize)
            unknownVal = _unknownValue / _nTrainingSamples;
        if (_logTransform)
            unknownVal = Math.Log(1 + unknownVal);

        if (Engine.GetType() == typeof(CpuEngine) && !GraphMode.IsActive && GradientTape<T>.Current is null)
        {
            T unknownScalar = NumOps.FromDouble(unknownVal);
            return CategoryValueMap<T>.EncodeColumns(data, processSet, _countMaps, _ => unknownScalar,
                _handleUnknown == CountEncoderHandleUnknown.Error);
        }

        var unknown = PreprocessingTensorOps.Filled(new[] { numRows }, NumOps.FromDouble(unknownVal));

        var columns = new List<Tensor<T>>(numColumns);
        for (int j = 0; j < numColumns; j++)
        {
            var column = PreprocessingTensorOps.Column(data, j);
            if (processSet.Contains(j))
            {
                if (_countMaps.TryGetValue(j, out var countMap))
                {
                    var encoded = countMap.Map(column, unknown, out var found);
                    ThrowOnUnknown(column, found, j);
                    column = encoded;
                }
                else
                {
                    ThrowOnUnknown(column, new Tensor<T>(new[] { numRows }), j);
                    column = unknown;
                }
            }

            columns.Add(column);
        }

        return PreprocessingTensorOps.StackColumns(columns, numRows);
    }

    private void ThrowOnUnknown(Tensor<T> column, Tensor<T> found, int columnIndex)
    {
        if (_handleUnknown != CountEncoderHandleUnknown.Error)
            return;

        var missing = PreprocessingTensorOps.MaskPositions(PreprocessingTensorOps.Not(found));
        if (missing.Length > 0)
            throw new ArgumentException($"Unknown category value: {column.GetFlat(missing[0])} in column {columnIndex}");
    }

    private void FitCoreDouble(Matrix<T> data, int[] columnsToProcess)
    {
        int rows = data.Rows;
        int cols = data.Columns;
        _countMaps = new Dictionary<int, CategoryValueMap<T>>(columnsToProcess.Length);
        ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(data.AsSpan()));
        double[] buf = ArrayPool<double>.Shared.Rent(rows);
        double invN = 1.0 / rows;
        try
        {
            for (int ci = 0; ci < columnsToProcess.Length; ci++)
            {
                int col = columnsToProcess[ci];
                for (int r = 0; r < rows; r++)
                {
                    buf[r] = Unsafe.Add(ref src, r * cols + col);
                }
                Array.Sort(buf, 0, rows);

                // Count unique values
                int unique = 1;
                for (int r = 1; r < rows; r++)
                {
                    if (buf[r] != buf[r - 1] && !(double.IsNaN(buf[r]) && double.IsNaN(buf[r - 1])))
                    {
                        unique++;
                    }
                }

                var catVec = new Vector<T>(unique);
                var valVec = new Vector<T>(unique);
                ref double cDst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(catVec.AsWritableSpan()));
                ref double vDst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(valVec.AsWritableSpan()));

                int u = 0;
                int runStart = 0;
                for (int r = 1; r <= rows; r++)
                {
                    if (r == rows || (buf[r] != buf[r - 1] && !(double.IsNaN(buf[r]) && double.IsNaN(buf[r - 1]))))
                    {
                        double cnt = r - runStart;
                        if (_normalize) cnt *= invN;
                        if (_logTransform) cnt = Math.Log(1.0 + cnt);
                        Unsafe.Add(ref cDst, u) = buf[runStart];
                        Unsafe.Add(ref vDst, u) = cnt;
                        u++;
                        runStart = r;
                    }
                }

                _countMaps[col] = new CategoryValueMap<T>(catVec, valVec);
            }
        }
        finally
        {
            ArrayPool<double>.Shared.Return(buf);
        }
    }

    private void FitCoreFloat(Matrix<T> data, int[] columnsToProcess)
    {
        int rows = data.Rows;
        int cols = data.Columns;
        _countMaps = new Dictionary<int, CategoryValueMap<T>>(columnsToProcess.Length);
        ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(data.AsSpan()));
        float[] buf = ArrayPool<float>.Shared.Rent(rows);
        float invN = 1f / rows;
        try
        {
            for (int ci = 0; ci < columnsToProcess.Length; ci++)
            {
                int col = columnsToProcess[ci];
                for (int r = 0; r < rows; r++)
                {
                    buf[r] = Unsafe.Add(ref src, r * cols + col);
                }
                Array.Sort(buf, 0, rows);

                int unique = 1;
                for (int r = 1; r < rows; r++)
                {
                    if (buf[r] != buf[r - 1] && !(float.IsNaN(buf[r]) && float.IsNaN(buf[r - 1])))
                    {
                        unique++;
                    }
                }

                var catVec = new Vector<T>(unique);
                var valVec = new Vector<T>(unique);
                ref float cDst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(catVec.AsWritableSpan()));
                ref float vDst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(valVec.AsWritableSpan()));

                int u = 0;
                int runStart = 0;
                for (int r = 1; r <= rows; r++)
                {
                    if (r == rows || (buf[r] != buf[r - 1] && !(float.IsNaN(buf[r]) && float.IsNaN(buf[r - 1]))))
                    {
                        float cnt = r - runStart;
                        if (_normalize) cnt *= invN;
                        if (_logTransform) cnt = (float)Math.Log(1.0 + cnt);
                        Unsafe.Add(ref cDst, u) = buf[runStart];
                        Unsafe.Add(ref vDst, u) = cnt;
                        u++;
                        runStart = r;
                    }
                }

                _countMaps[col] = new CategoryValueMap<T>(catVec, valVec);
            }
        }
        finally
        {
            ArrayPool<float>.Shared.Return(buf);
        }
    }

    /// <summary>
    /// Inverse transformation is not supported for frequency encoding.
    /// </summary>
    protected override Matrix<T> InverseTransformCore(Matrix<T> data)
    {
        throw new NotSupportedException("CountEncoder does not support inverse transformation.");
    }

    /// <summary>
    /// Gets the output feature names after transformation.
    /// </summary>
    public override string[] GetFeatureNamesOut(string[]? inputFeatureNames = null)
    {
        if (inputFeatureNames is null)
        {
            var names = new string[_nInputFeatures];
            for (int i = 0; i < _nInputFeatures; i++)
            {
                names[i] = $"x{i}";
            }
            return names;
        }

        return inputFeatureNames;
    }
}

/// <summary>
/// Specifies how to handle unknown categories during transformation.
/// </summary>
public enum CountEncoderHandleUnknown
{
    /// <summary>
    /// Use a specified value for unknown categories.
    /// </summary>
    UseValue,

    /// <summary>
    /// Raise an error when an unknown category is encountered.
    /// </summary>
    Error
}
