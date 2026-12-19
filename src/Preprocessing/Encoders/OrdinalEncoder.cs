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
/// Specifies how to handle unknown categories during transformation.
/// </summary>
public enum UnknownValueHandling
{
    /// <summary>
    /// Raise an error when an unknown category is encountered.
    /// </summary>
    Error,

    /// <summary>
    /// Use a specific value for unknown categories.
    /// </summary>
    UseEncodedValue
}

/// <summary>
/// Encodes categorical values as ordinal integers with optional custom ordering.
/// </summary>
/// <remarks>
/// <para>
/// OrdinalEncoder transforms categorical values to consecutive integers based on order.
/// Unlike LabelEncoder, it can accept custom category orderings and handle unknown values.
/// </para>
/// <para><b>For Beginners:</b> This encoder converts categories to ordered numbers:
/// - You can specify the order of categories
/// - Useful when categories have a natural ordering (e.g., low, medium, high)
///
/// Example with custom order ["small", "medium", "large"]:
/// ["large", "small", "medium", "large"] → [2, 0, 1, 2]
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type for calculations (e.g., float, double).</typeparam>
[ComponentType(ComponentType.Encoder)]
[PipelineStage(PipelineStage.Preprocessing)]
public class OrdinalEncoder<T> : TransformerBase<T, Matrix<T>, Matrix<T>>
{
    private readonly List<Vector<T>>? _categories;
    private readonly UnknownValueHandling _handleUnknown;
    private readonly double _unknownValue;

    // Fitted parameters: mapping from value to ordinal for each column
    private List<Tensor<T>>? _ordinalCategories;
    private List<Tensor<T>>? _sortedCategories;
    private List<Tensor<T>>? _sortedOrdinals;

    /// <summary>
    /// Gets how unknown categories are handled.
    /// </summary>
    public UnknownValueHandling HandleUnknown => _handleUnknown;

    /// <summary>
    /// Gets the value used for unknown categories.
    /// </summary>
    public double UnknownValue => _unknownValue;

    /// <summary>
    /// Gets whether this transformer supports inverse transformation.
    /// </summary>
    public override bool SupportsInverseTransform => true;

    /// <summary>
    /// Creates a new instance of <see cref="OrdinalEncoder{T}"/>.
    /// </summary>
    /// <param name="categories">Optional list of category orderings for each column. If null, categories are inferred from data.</param>
    /// <param name="handleUnknown">How to handle unknown categories. Defaults to Error.</param>
    /// <param name="unknownValue">The value to use for unknown categories when handling is UseEncodedValue. Defaults to -1.</param>
    /// <param name="columnIndices">The column indices to encode, or null for all columns.</param>
    public OrdinalEncoder(
        List<Vector<T>>? categories = null,
        UnknownValueHandling handleUnknown = UnknownValueHandling.Error,
        double unknownValue = -1,
        int[]? columnIndices = null)
        : base(columnIndices)
    {
        _categories = categories;
        _handleUnknown = handleUnknown;
        _unknownValue = unknownValue;
    }

    /// <summary>
    /// Learns the encoding mapping from the training data or uses provided categories.
    /// </summary>
    /// <param name="data">The training data matrix where each column is a feature.</param>
    protected override void FitCore(Matrix<T> data)
    {
        int numColumns = data.Columns;
        var columnsToProcess = new HashSet<int>(GetColumnsToProcess(numColumns));

        _ordinalCategories = new List<Tensor<T>>();
        _sortedCategories = new List<Tensor<T>>();
        _sortedOrdinals = new List<Tensor<T>>();

        for (int col = 0; col < numColumns; col++)
        {
            Tensor<T> categoryOrder;
            if (!columnsToProcess.Contains(col))
            {
                categoryOrder = new Tensor<T>(new[] { 0 });
            }
            else if (_categories is not null && col < _categories.Count && _categories[col].Length > 0)
            {
                // Use provided category ordering
                categoryOrder = Tensor<T>.FromVector(_categories[col]);
            }
            else
            {
                // Infer from data (sorted)
                categoryOrder = PreprocessingTensorOps.SortedUnique(PreprocessingTensorOps.Column(data, col));
            }

            // Sorted view of the categories (for lookups) with the ordinal of each sorted entry
            _ordinalCategories.Add(CategoryValueMap<T>.Owned(categoryOrder));
            if (categoryOrder.Length == 0)
            {
                _sortedCategories.Add(categoryOrder);
                _sortedOrdinals.Add(categoryOrder);
            }
            else
            {
                // A repeated category keeps its last ordinal (later entries overwrite earlier ones): ties are
                // ordered last index first, so the lookup finds the last occurrence
                var orderIndex = PreprocessingTensorOps.StableOrder(categoryOrder, descending: false, lastAmongTies: true);
                var order = new Tensor<int>(orderIndex, new[] { orderIndex.Length });
                _sortedCategories.Add(CategoryValueMap<T>.Owned(Engine.TensorIndexSelect(categoryOrder, order, 0)));
                _sortedOrdinals.Add(CategoryValueMap<T>.Owned(order.Cast<T>()));
            }
        }
    }

    /// <summary>
    /// Transforms the data by replacing categorical values with their ordinal integers.
    /// </summary>
    /// <param name="data">The data to transform.</param>
    /// <returns>The transformed data with ordinal values.</returns>
    protected override Matrix<T> TransformCore(Matrix<T> data)
    {
        if (_ordinalCategories is null || _sortedCategories is null || _sortedOrdinals is null)
        {
            throw new InvalidOperationException("Encoder has not been fitted.");
        }

        var engine = Engine;
        int numRows = data.Rows;
        int numColumns = data.Columns;
        if (numRows == 0 || numColumns == 0)
        {
            return new Matrix<T>(numRows, numColumns);
        }

        if (engine.GetType() == typeof(CpuEngine) && !GraphMode.IsActive && GradientTape<T>.Current is null)
        {
            if (typeof(T) == typeof(double))
            {
                return TransformCoreDouble(data, _ordinalCategories, _sortedCategories, _sortedOrdinals, GetColumnsToProcess(numColumns), _handleUnknown, _unknownValue);
            }
            if (typeof(T) == typeof(float))
            {
                return TransformCoreFloat(data, _ordinalCategories, _sortedCategories, _sortedOrdinals, GetColumnsToProcess(numColumns), _handleUnknown, (float)_unknownValue);
            }
        }

        var processSet = new HashSet<int>(GetColumnsToProcess(numColumns));
        var unknown = PreprocessingTensorOps.Filled(new[] { numRows }, NumOps.FromDouble(_unknownValue));
        var columns = new List<Tensor<T>>(numColumns);

        for (int j = 0; j < numColumns; j++)
        {
            var column = PreprocessingTensorOps.Column(data, j);
            if (processSet.Contains(j) && _ordinalCategories[j].Length > 0)
            {
                var position = PreprocessingTensorOps.LookupSorted(_sortedCategories[j], column, out var found);
                var ordinals = engine.TensorIndexSelect(_sortedOrdinals[j], position, 0);

                if (_handleUnknown == UnknownValueHandling.Error)
                {
                    var missing = PreprocessingTensorOps.MaskPositions(PreprocessingTensorOps.Not(found));
                    if (missing.Length > 0)
                        throw new ArgumentException($"Unknown category value: {column.GetFlat(missing[0])} in column {j}");
                }

                column = engine.TensorWhere(found, ordinals, unknown);
            }

            columns.Add(column);
        }

        return PreprocessingTensorOps.StackColumns(columns, numRows);
    }

    /// <summary>
    /// Reverses the ordinal encoding to recover original values.
    /// </summary>
    /// <param name="data">The ordinal-encoded data.</param>
    /// <returns>The data with original categorical values.</returns>
    protected override Matrix<T> InverseTransformCore(Matrix<T> data)
    {
        if (_ordinalCategories is null)
        {
            throw new InvalidOperationException("Encoder has not been fitted.");
        }

        int numRows = data.Rows;
        int numColumns = data.Columns;
        if (numRows == 0 || numColumns == 0)
        {
            return new Matrix<T>(numRows, numColumns);
        }

        if (Engine.GetType() == typeof(CpuEngine) && !GraphMode.IsActive && GradientTape<T>.Current is null)
        {
            if (typeof(T) == typeof(double))
            {
                return InverseTransformCoreDouble(data, _ordinalCategories, GetColumnsToProcess(numColumns));
            }
            if (typeof(T) == typeof(float))
            {
                return InverseTransformCoreFloat(data, _ordinalCategories, GetColumnsToProcess(numColumns));
            }
        }

        var processSet = new HashSet<int>(GetColumnsToProcess(numColumns));
        var columns = new List<Tensor<T>>(numColumns);

        for (int j = 0; j < numColumns; j++)
        {
            var column = PreprocessingTensorOps.Column(data, j);
            if (processSet.Contains(j) && _ordinalCategories[j].Length > 0)
            {
                // The ordinal is the value truncated toward zero; unknown ordinals keep their value
                column = PreprocessingTensorOps.GatherCategories(_ordinalCategories[j], column);
            }

            columns.Add(column);
        }

        return PreprocessingTensorOps.StackColumns(columns, numRows);
    }

    private static Matrix<T> TransformCoreDouble(
        Matrix<T> data,
        List<Tensor<T>> ordinalCategories,
        List<Tensor<T>> sortedCategories,
        List<Tensor<T>> sortedOrdinals,
        int[] selectedCols,
        UnknownValueHandling handleUnknown,
        double unknownValue)
    {
        int rows = data.Rows;
        int cols = data.Columns;
        var result = new Matrix<T>(rows, cols);
        bool[] encoded = ArrayPool<bool>.Shared.Rent(cols);
        try
        {
            Array.Clear(encoded, 0, cols);
            for (int i = 0; i < selectedCols.Length; i++)
            {
                int c = selectedCols[i];
                if (ordinalCategories[c].Length > 0) encoded[c] = true;
            }

            ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(data.AsSpan()));
            ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));

            for (int c = 0; c < cols; c++)
            {
                if (!encoded[c])
                {
                    for (int r = 0; r < rows; r++)
                    {
                        int idx = r * cols + c;
                        Unsafe.Add(ref dst, idx) = Unsafe.Add(ref src, idx);
                    }
                    continue;
                }

                var sCat = sortedCategories[c];
                int nCat = sCat.Length;
                ref double cats = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(sCat.AsSpan()));
                ref double ords = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(sortedOrdinals[c].AsSpan()));

                for (int r = 0; r < rows; r++)
                {
                    int idx = r * cols + c;
                    double v = Unsafe.Add(ref src, idx);
                    int pos = LowerBoundMatchDouble(ref cats, nCat, v);
                    if (pos < 0)
                    {
                        if (handleUnknown == UnknownValueHandling.Error)
                        {
                            throw new ArgumentException($"Unknown category value: {v} in column {c}");
                        }
                        Unsafe.Add(ref dst, idx) = unknownValue;
                    }
                    else
                    {
                        Unsafe.Add(ref dst, idx) = Unsafe.Add(ref ords, pos);
                    }
                }
            }
        }
        finally
        {
            ArrayPool<bool>.Shared.Return(encoded);
        }
        return result;
    }

    private static Matrix<T> TransformCoreFloat(
        Matrix<T> data,
        List<Tensor<T>> ordinalCategories,
        List<Tensor<T>> sortedCategories,
        List<Tensor<T>> sortedOrdinals,
        int[] selectedCols,
        UnknownValueHandling handleUnknown,
        float unknownValue)
    {
        int rows = data.Rows;
        int cols = data.Columns;
        var result = new Matrix<T>(rows, cols);
        bool[] encoded = ArrayPool<bool>.Shared.Rent(cols);
        try
        {
            Array.Clear(encoded, 0, cols);
            for (int i = 0; i < selectedCols.Length; i++)
            {
                int c = selectedCols[i];
                if (ordinalCategories[c].Length > 0) encoded[c] = true;
            }

            ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(data.AsSpan()));
            ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));

            for (int c = 0; c < cols; c++)
            {
                if (!encoded[c])
                {
                    for (int r = 0; r < rows; r++)
                    {
                        int idx = r * cols + c;
                        Unsafe.Add(ref dst, idx) = Unsafe.Add(ref src, idx);
                    }
                    continue;
                }

                var sCat = sortedCategories[c];
                int nCat = sCat.Length;
                ref float cats = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(sCat.AsSpan()));
                ref float ords = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(sortedOrdinals[c].AsSpan()));

                for (int r = 0; r < rows; r++)
                {
                    int idx = r * cols + c;
                    float v = Unsafe.Add(ref src, idx);
                    int pos = LowerBoundMatchFloat(ref cats, nCat, v);
                    if (pos < 0)
                    {
                        if (handleUnknown == UnknownValueHandling.Error)
                        {
                            throw new ArgumentException($"Unknown category value: {v} in column {c}");
                        }
                        Unsafe.Add(ref dst, idx) = unknownValue;
                    }
                    else
                    {
                        Unsafe.Add(ref dst, idx) = Unsafe.Add(ref ords, pos);
                    }
                }
            }
        }
        finally
        {
            ArrayPool<bool>.Shared.Return(encoded);
        }
        return result;
    }

    private static Matrix<T> InverseTransformCoreDouble(Matrix<T> data, List<Tensor<T>> ordinalCategories, int[] selectedCols)
    {
        int rows = data.Rows;
        int cols = data.Columns;
        var result = new Matrix<T>(rows, cols);
        bool[] encoded = ArrayPool<bool>.Shared.Rent(cols);
        try
        {
            Array.Clear(encoded, 0, cols);
            for (int i = 0; i < selectedCols.Length; i++)
            {
                int c = selectedCols[i];
                if (ordinalCategories[c].Length > 0) encoded[c] = true;
            }

            ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(data.AsSpan()));
            ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));

            for (int c = 0; c < cols; c++)
            {
                if (!encoded[c])
                {
                    for (int r = 0; r < rows; r++)
                    {
                        int idx = r * cols + c;
                        Unsafe.Add(ref dst, idx) = Unsafe.Add(ref src, idx);
                    }
                    continue;
                }

                var catT = ordinalCategories[c];
                int nCat = catT.Length;
                ref double cats = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(catT.AsSpan()));

                for (int r = 0; r < rows; r++)
                {
                    int idx = r * cols + c;
                    double v = Unsafe.Add(ref src, idx);
                    if (!double.IsNaN(v))
                    {
                        double tr = Math.Truncate(v);
                        if (tr >= 0.0 && tr < nCat)
                        {
                            Unsafe.Add(ref dst, idx) = Unsafe.Add(ref cats, (int)tr);
                            continue;
                        }
                    }
                    Unsafe.Add(ref dst, idx) = v;
                }
            }
        }
        finally
        {
            ArrayPool<bool>.Shared.Return(encoded);
        }
        return result;
    }

    private static Matrix<T> InverseTransformCoreFloat(Matrix<T> data, List<Tensor<T>> ordinalCategories, int[] selectedCols)
    {
        int rows = data.Rows;
        int cols = data.Columns;
        var result = new Matrix<T>(rows, cols);
        bool[] encoded = ArrayPool<bool>.Shared.Rent(cols);
        try
        {
            Array.Clear(encoded, 0, cols);
            for (int i = 0; i < selectedCols.Length; i++)
            {
                int c = selectedCols[i];
                if (ordinalCategories[c].Length > 0) encoded[c] = true;
            }

            ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(data.AsSpan()));
            ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));

            for (int c = 0; c < cols; c++)
            {
                if (!encoded[c])
                {
                    for (int r = 0; r < rows; r++)
                    {
                        int idx = r * cols + c;
                        Unsafe.Add(ref dst, idx) = Unsafe.Add(ref src, idx);
                    }
                    continue;
                }

                var catT = ordinalCategories[c];
                int nCat = catT.Length;
                ref float cats = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(catT.AsSpan()));

                for (int r = 0; r < rows; r++)
                {
                    int idx = r * cols + c;
                    float v = Unsafe.Add(ref src, idx);
                    if (!float.IsNaN(v))
                    {
                        double tr = Math.Truncate(v);
                        if (tr >= 0.0 && tr < nCat)
                        {
                            Unsafe.Add(ref dst, idx) = Unsafe.Add(ref cats, (int)tr);
                            continue;
                        }
                    }
                    Unsafe.Add(ref dst, idx) = v;
                }
            }
        }
        finally
        {
            ArrayPool<bool>.Shared.Return(encoded);
        }
        return result;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static int LowerBoundMatchDouble(ref double sorted, int len, double target)
    {
        if (double.IsNaN(target)) return -1;
        int lo = 0;
        int hi = len;
        while (lo < hi)
        {
            int mid = lo + ((hi - lo) >> 1);
            if (Unsafe.Add(ref sorted, mid) < target) lo = mid + 1;
            else hi = mid;
        }
        return lo < len && Unsafe.Add(ref sorted, lo) == target ? lo : -1;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static int LowerBoundMatchFloat(ref float sorted, int len, float target)
    {
        if (float.IsNaN(target)) return -1;
        int lo = 0;
        int hi = len;
        while (lo < hi)
        {
            int mid = lo + ((hi - lo) >> 1);
            if (Unsafe.Add(ref sorted, mid) < target) lo = mid + 1;
            else hi = mid;
        }
        return lo < len && Unsafe.Add(ref sorted, lo) == target ? lo : -1;
    }

    /// <summary>
    /// Gets the output feature names after transformation.
    /// </summary>
    /// <param name="inputFeatureNames">The input feature names.</param>
    /// <returns>The same feature names (OrdinalEncoder doesn't change number of features).</returns>
    public override string[] GetFeatureNamesOut(string[]? inputFeatureNames = null)
    {
        return inputFeatureNames ?? Array.Empty<string>();
    }
}
