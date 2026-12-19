using System.Buffers;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using AiDotNet.Helpers;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Preprocessing.Encoders;

/// <summary>
/// The fitted encoding of one categorical column: its distinct category values (sorted ascending) and the
/// encoded value of each category.
/// </summary>
/// <typeparam name="T">The numeric type of the data.</typeparam>
/// <remarks>
/// <para><b>For Beginners:</b> Category <c>Categories[i]</c> is replaced by <c>Values[i]</c> when the column is
/// transformed. For example a count encoder stores how often each category appeared, and a target encoder
/// stores each category's (smoothed) target mean.</para>
/// </remarks>
public sealed class CategoryValueMap<T>
{
    /// <summary>Creates a map from sorted distinct categories and their encoded values.</summary>
    /// <param name="categories">The distinct category values, sorted ascending.</param>
    /// <param name="values">The encoded value of each category (same length as <paramref name="categories"/>).</param>
    public CategoryValueMap(Vector<T> categories, Vector<T> values)
    {
        if (categories.Length != values.Length)
            throw new ArgumentException("Each category needs exactly one encoded value.", nameof(values));

        Categories = categories;
        Values = values;
        SortedCategories = Tensor<T>.FromVector(categories);
        ValueTensor = Tensor<T>.FromVector(values);
    }

    internal CategoryValueMap(Tensor<T> sortedCategories, Tensor<T> values)
    {
        if (sortedCategories.Length != values.Length)
            throw new ArgumentException("Each category needs exactly one encoded value.", nameof(values));

        // The inputs are engine results; keep copies so later engine calls cannot reuse their buffers
        SortedCategories = Owned(sortedCategories);
        ValueTensor = Owned(values);
        Categories = SortedCategories.ToVector();
        Values = ValueTensor.ToVector();
    }

    /// <summary>
    /// A garbage-collected copy of <paramref name="value"/> for fitted state kept across calls: an engine result may
    /// live in a tensor arena buffer that is handed out again after the fit returns.
    /// </summary>
    internal static Tensor<T> Owned(Tensor<T> value) => new Tensor<T>(value.Shape.ToArray(), value.ToVector());

    /// <summary>Gets the distinct category values, sorted ascending.</summary>
    public Vector<T> Categories { get; }

    /// <summary>Gets the encoded value of each category.</summary>
    public Vector<T> Values { get; }

    /// <summary>Gets the number of categories.</summary>
    public int Count => Categories.Length;

    internal Tensor<T> SortedCategories { get; }

    internal Tensor<T> ValueTensor { get; }

    /// <summary>
    /// Encodes <paramref name="column"/>: each known category becomes its value and every other entry takes
    /// <paramref name="fallback"/>; <paramref name="found"/> is a 0/1 mask of the known entries.
    /// </summary>
    internal Tensor<T> Map(Tensor<T> column, Tensor<T> fallback, out Tensor<T> found)
    {
        var position = PreprocessingTensorOps.LookupSorted(SortedCategories, column, out found);
        if (SortedCategories.Length == 0 || column.Length == 0)
            return fallback;

        var engine = AiDotNet.Tensors.Engines.AiDotNetEngine.Current;
        return engine.TensorWhere(found, engine.TensorIndexSelect(ValueTensor, position, 0), fallback);
    }

    /// <summary>
    /// Encodes the given columns of <paramref name="data"/> through their maps (other columns pass through).
    /// Unknown categories, and every entry of a column without a map, take <paramref name="unknownValue"/> for
    /// that column, or throw <see cref="ArgumentException"/> when <paramref name="throwOnUnknown"/> is set.
    /// </summary>
    internal static Matrix<T> EncodeColumns(
        Matrix<T> data,
        ICollection<int> columnsToEncode,
        IReadOnlyDictionary<int, CategoryValueMap<T>> maps,
        Func<int, T> unknownValue,
        bool throwOnUnknown)
    {
        int numRows = data.Rows;
        int numColumns = data.Columns;
        if (numRows == 0 || numColumns == 0)
        {
            return new Matrix<T>(numRows, numColumns);
        }

        if (AiDotNetEngine.Current.GetType() == typeof(CpuEngine) && !GraphMode.IsActive && GradientTape<T>.Current is null)
        {
            if (typeof(T) == typeof(double))
            {
                return EncodeColumnsDouble(data, columnsToEncode, maps, unknownValue, throwOnUnknown);
            }
            if (typeof(T) == typeof(float))
            {
                return EncodeColumnsFloat(data, columnsToEncode, maps, unknownValue, throwOnUnknown);
            }
        }

        var columns = new List<Tensor<T>>(numColumns);

        for (int j = 0; j < numColumns; j++)
        {
            var raw = PreprocessingTensorOps.Column(data, j);
            if (!columnsToEncode.Contains(j))
            {
                columns.Add(raw);
                continue;
            }

            var fallback = PreprocessingTensorOps.Filled(new[] { numRows }, unknownValue(j));
            Tensor<T> found;
            Tensor<T> encoded;
            if (maps.TryGetValue(j, out var map))
            {
                encoded = map.Map(raw, fallback, out found);
            }
            else
            {
                found = new Tensor<T>(new[] { numRows });
                encoded = fallback;
            }

            if (throwOnUnknown)
            {
                var missing = PreprocessingTensorOps.MaskPositions(PreprocessingTensorOps.Not(found));
                if (missing.Length > 0)
                    throw new ArgumentException($"Unknown category value: {raw.GetFlat(missing[0])} in column {j}");
            }

            columns.Add(encoded);
        }

        return PreprocessingTensorOps.StackColumns(columns, numRows);
    }

    private static Matrix<T> EncodeColumnsDouble(
        Matrix<T> data,
        ICollection<int> columnsToEncode,
        IReadOnlyDictionary<int, CategoryValueMap<T>> maps,
        Func<int, T> unknownValue,
        bool throwOnUnknown)
    {
        int rows = data.Rows;
        int cols = data.Columns;
        var result = new Matrix<T>(rows, cols);
        ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(data.AsSpan()));
        ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));

        for (int c = 0; c < cols; c++)
        {
            if (!columnsToEncode.Contains(c))
            {
                for (int r = 0; r < rows; r++)
                {
                    int idx = r * cols + c;
                    Unsafe.Add(ref dst, idx) = Unsafe.Add(ref src, idx);
                }
                continue;
            }

            T unkVal = unknownValue(c);
            double fallback = Unsafe.As<T, double>(ref unkVal);
            if (!maps.TryGetValue(c, out var map) || map.Count == 0)
            {
                if (throwOnUnknown && rows > 0)
                {
                    throw new ArgumentException($"Unknown category value: {Unsafe.Add(ref src, c)} in column {c}");
                }
                for (int r = 0; r < rows; r++)
                {
                    Unsafe.Add(ref dst, r * cols + c) = fallback;
                }
                continue;
            }

            int nCat = map.Count;
            ref double cats = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(map.SortedCategories.AsSpan()));
            ref double vals = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(map.ValueTensor.AsSpan()));

            for (int r = 0; r < rows; r++)
            {
                int idx = r * cols + c;
                double v = Unsafe.Add(ref src, idx);
                int pos = BinarySearchDouble(ref cats, nCat, v);
                if (pos < 0)
                {
                    if (throwOnUnknown)
                    {
                        throw new ArgumentException($"Unknown category value: {v} in column {c}");
                    }
                    Unsafe.Add(ref dst, idx) = fallback;
                }
                else
                {
                    Unsafe.Add(ref dst, idx) = Unsafe.Add(ref vals, pos);
                }
            }
        }

        return result;
    }

    private static Matrix<T> EncodeColumnsFloat(
        Matrix<T> data,
        ICollection<int> columnsToEncode,
        IReadOnlyDictionary<int, CategoryValueMap<T>> maps,
        Func<int, T> unknownValue,
        bool throwOnUnknown)
    {
        int rows = data.Rows;
        int cols = data.Columns;
        var result = new Matrix<T>(rows, cols);
        ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(data.AsSpan()));
        ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));

        for (int c = 0; c < cols; c++)
        {
            if (!columnsToEncode.Contains(c))
            {
                for (int r = 0; r < rows; r++)
                {
                    int idx = r * cols + c;
                    Unsafe.Add(ref dst, idx) = Unsafe.Add(ref src, idx);
                }
                continue;
            }

            T unkVal = unknownValue(c);
            float fallback = Unsafe.As<T, float>(ref unkVal);
            if (!maps.TryGetValue(c, out var map) || map.Count == 0)
            {
                if (throwOnUnknown && rows > 0)
                {
                    throw new ArgumentException($"Unknown category value: {Unsafe.Add(ref src, c)} in column {c}");
                }
                for (int r = 0; r < rows; r++)
                {
                    Unsafe.Add(ref dst, r * cols + c) = fallback;
                }
                continue;
            }

            int nCat = map.Count;
            ref float cats = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(map.SortedCategories.AsSpan()));
            ref float vals = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(map.ValueTensor.AsSpan()));

            for (int r = 0; r < rows; r++)
            {
                int idx = r * cols + c;
                float v = Unsafe.Add(ref src, idx);
                int pos = BinarySearchFloat(ref cats, nCat, v);
                if (pos < 0)
                {
                    if (throwOnUnknown)
                    {
                        throw new ArgumentException($"Unknown category value: {v} in column {c}");
                    }
                    Unsafe.Add(ref dst, idx) = fallback;
                }
                else
                {
                    Unsafe.Add(ref dst, idx) = Unsafe.Add(ref vals, pos);
                }
            }
        }

        return result;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static int BinarySearchDouble(ref double sorted, int len, double target)
    {
        if (double.IsNaN(target)) return -1;
        int lo = 0;
        int hi = len - 1;
        while (lo <= hi)
        {
            int mid = lo + ((hi - lo) >> 1);
            double mv = Unsafe.Add(ref sorted, mid);
            if (mv < target) lo = mid + 1;
            else if (mv > target) hi = mid - 1;
            else return mid;
        }
        return -1;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static int BinarySearchFloat(ref float sorted, int len, float target)
    {
        if (float.IsNaN(target)) return -1;
        int lo = 0;
        int hi = len - 1;
        while (lo <= hi)
        {
            int mid = lo + ((hi - lo) >> 1);
            float mv = Unsafe.Add(ref sorted, mid);
            if (mv < target) lo = mid + 1;
            else if (mv > target) hi = mid - 1;
            else return mid;
        }
        return -1;
    }

    /// <summary>
    /// Fits a map for one column: the sorted distinct categories with, per category, the row count and the
    /// sum of <paramref name="target"/>; <paramref name="encode"/> turns those (counts, sums) into the encoded values.
    /// </summary>
    internal static CategoryValueMap<T> FromTargetStatistics(
        Tensor<T> column, Tensor<T> target, Func<Tensor<T>, Tensor<T>, Tensor<T>> encode)
    {
        var categories = PreprocessingTensorOps.SortedUnique(column);
        var position = PreprocessingTensorOps.LookupSorted(categories, column, out _);
        var counts = PreprocessingTensorOps.CategoryCounts<T>(position, categories.Length);
        var sums = PreprocessingTensorOps.CategorySums(position, target, categories.Length);
        return new CategoryValueMap<T>(categories, encode(counts, sums));
    }
}
