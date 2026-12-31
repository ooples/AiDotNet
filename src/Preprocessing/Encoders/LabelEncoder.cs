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
/// Encodes categorical values as integer labels (0, 1, 2, ...).
/// </summary>
/// <remarks>
/// <para>
/// LabelEncoder transforms categorical values to consecutive integers.
/// Each unique value is assigned a unique integer starting from 0.
/// This is useful for encoding target labels or ordinal features.
/// </para>
/// <para><b>For Beginners:</b> This encoder converts categories to numbers:
/// - Each unique value gets a unique number starting from 0
/// - Values are sorted alphabetically/numerically before encoding
///
/// Example:
/// ["cat", "dog", "cat", "bird", "dog"] → [1, 2, 1, 0, 2]
/// (Mapping: bird=0, cat=1, dog=2)
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type for calculations (e.g., float, double).</typeparam>
[ComponentType(ComponentType.Encoder)]
[PipelineStage(PipelineStage.Preprocessing)]
public class LabelEncoder<T> : TransformerBase<T, Matrix<T>, Matrix<T>>
{
    // Fitted parameters: mapping from value to label for each column
    private List<Tensor<T>>? _categories;

    /// <summary>
    /// Gets the number of unique classes for each encoded column.
    /// </summary>
    public int[]? NClasses
    {
        get
        {
            return _categories?.Select(c => c.Length).ToArray();
        }
    }

    /// <summary>
    /// Gets whether this transformer supports inverse transformation.
    /// </summary>
    public override bool SupportsInverseTransform => true;

    /// <summary>
    /// Creates a new instance of <see cref="LabelEncoder{T}"/>.
    /// </summary>
    /// <param name="columnIndices">The column indices to encode, or null for all columns.</param>
    public LabelEncoder(int[]? columnIndices = null)
        : base(columnIndices)
    {
    }

    /// <summary>
    /// Learns the encoding mapping from the training data.
    /// </summary>
    /// <param name="data">The training data matrix where each column is a feature.</param>
    protected override void FitCore(Matrix<T> data)
    {
        if (Engine.GetType() == typeof(CpuEngine) && !GraphMode.IsActive && GradientTape<T>.Current is null)
        {
            if (typeof(T) == typeof(double))
            {
                FitCoreDouble(data);
                return;
            }
            if (typeof(T) == typeof(float))
            {
                FitCoreFloat(data);
                return;
            }
        }

        int numColumns = data.Columns;
        var columnsToProcess = new HashSet<int>(GetColumnsToProcess(numColumns));

        // Sorted distinct values per processed column; the label of a value is its position
        _categories = new List<Tensor<T>>();
        for (int col = 0; col < numColumns; col++)
        {
            _categories.Add(CategoryValueMap<T>.Owned(columnsToProcess.Contains(col)
                ? PreprocessingTensorOps.SortedUnique(PreprocessingTensorOps.Column(data, col))
                : new Tensor<T>(new[] { 0 })));
        }
    }

    private void FitCoreDouble(Matrix<T> data)
    {
        int numRows = data.Rows;
        int numCols = data.Columns;
        var selectedCols = GetColumnsToProcess(numCols);
        bool[] processMask = ArrayPool<bool>.Shared.Rent(numCols);
        double[] colBuf = numRows > 0 ? ArrayPool<double>.Shared.Rent(numRows) : Array.Empty<double>();
        try
        {
            Array.Clear(processMask, 0, numCols);
            for (int i = 0; i < selectedCols.Length; i++)
                processMask[selectedCols[i]] = true;

            _categories = new List<Tensor<T>>(numCols);
            ref double src = ref (numRows > 0 && numCols > 0
                ? ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(data.AsSpan()))
                : ref Unsafe.NullRef<double>());

            for (int col = 0; col < numCols; col++)
            {
                if (!processMask[col] || numRows == 0)
                {
                    _categories.Add(new Tensor<T>(new[] { 0 }));
                    continue;
                }

                for (int r = 0; r < numRows; r++)
                    colBuf[r] = Unsafe.Add(ref src, r * numCols + col);

                Array.Sort(colBuf, 0, numRows);
                int uniqueCount = DeduplicateSortedDouble(colBuf, numRows);
                var catTensor = new Tensor<T>(new[] { uniqueCount });
                ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(catTensor.AsWritableSpan()));
                for (int i = 0; i < uniqueCount; i++)
                    Unsafe.Add(ref dst, i) = colBuf[i];
                _categories.Add(catTensor);
            }
        }
        finally
        {
            ArrayPool<bool>.Shared.Return(processMask);
            if (numRows > 0) ArrayPool<double>.Shared.Return(colBuf);
        }
    }

    private void FitCoreFloat(Matrix<T> data)
    {
        int numRows = data.Rows;
        int numCols = data.Columns;
        var selectedCols = GetColumnsToProcess(numCols);
        bool[] processMask = ArrayPool<bool>.Shared.Rent(numCols);
        float[] colBuf = numRows > 0 ? ArrayPool<float>.Shared.Rent(numRows) : Array.Empty<float>();
        try
        {
            Array.Clear(processMask, 0, numCols);
            for (int i = 0; i < selectedCols.Length; i++)
                processMask[selectedCols[i]] = true;

            _categories = new List<Tensor<T>>(numCols);
            ref float src = ref (numRows > 0 && numCols > 0
                ? ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(data.AsSpan()))
                : ref Unsafe.NullRef<float>());

            for (int col = 0; col < numCols; col++)
            {
                if (!processMask[col] || numRows == 0)
                {
                    _categories.Add(new Tensor<T>(new[] { 0 }));
                    continue;
                }

                for (int r = 0; r < numRows; r++)
                    colBuf[r] = Unsafe.Add(ref src, r * numCols + col);

                Array.Sort(colBuf, 0, numRows);
                int uniqueCount = DeduplicateSortedFloat(colBuf, numRows);
                var catTensor = new Tensor<T>(new[] { uniqueCount });
                ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(catTensor.AsWritableSpan()));
                for (int i = 0; i < uniqueCount; i++)
                    Unsafe.Add(ref dst, i) = colBuf[i];
                _categories.Add(catTensor);
            }
        }
        finally
        {
            ArrayPool<bool>.Shared.Return(processMask);
            if (numRows > 0) ArrayPool<float>.Shared.Return(colBuf);
        }
    }

    private static int DeduplicateSortedDouble(double[] sorted, int count)
    {
        if (count <= 0) return 0;
        int write = 0;
        double prev = sorted[0];
        bool prevNaN = double.IsNaN(prev);
        sorted[write++] = prev;
        for (int i = 1; i < count; i++)
        {
            double cur = sorted[i];
            bool curNaN = double.IsNaN(cur);
            if (curNaN)
            {
                if (!prevNaN)
                {
                    sorted[write++] = cur;
                    prevNaN = true;
                }
            }
            else if (prevNaN || cur != prev)
            {
                sorted[write++] = cur;
                prev = cur;
                prevNaN = false;
            }
        }
        return write;
    }

    private static int DeduplicateSortedFloat(float[] sorted, int count)
    {
        if (count <= 0) return 0;
        int write = 0;
        float prev = sorted[0];
        bool prevNaN = float.IsNaN(prev);
        sorted[write++] = prev;
        for (int i = 1; i < count; i++)
        {
            float cur = sorted[i];
            bool curNaN = float.IsNaN(cur);
            if (curNaN)
            {
                if (!prevNaN)
                {
                    sorted[write++] = cur;
                    prevNaN = true;
                }
            }
            else if (prevNaN || cur != prev)
            {
                sorted[write++] = cur;
                prev = cur;
                prevNaN = false;
            }
        }
        return write;
    }

    /// <summary>
    /// Transforms the data by replacing categorical values with their integer labels.
    /// </summary>
    /// <param name="data">The data to transform.</param>
    /// <returns>The transformed data with integer labels.</returns>
    protected override Matrix<T> TransformCore(Matrix<T> data)
    {
        if (_categories is null)
        {
            throw new InvalidOperationException("Encoder has not been fitted.");
        }

        var engine = Engine;
        if (engine.GetType() == typeof(CpuEngine) && !GraphMode.IsActive && GradientTape<T>.Current is null)
        {
            if (typeof(T) == typeof(double))
                return TransformCoreDouble(data);
            if (typeof(T) == typeof(float))
                return TransformCoreFloat(data);
        }

        int numRows = data.Rows;
        int numColumns = data.Columns;
        var processSet = new HashSet<int>(GetColumnsToProcess(numColumns));
        var unknown = PreprocessingTensorOps.Filled(new[] { numRows }, NumOps.FromDouble(-1));
        var columns = new List<Tensor<T>>(numColumns);

        for (int j = 0; j < numColumns; j++)
        {
            var column = PreprocessingTensorOps.Column(data, j);
            if (processSet.Contains(j) && _categories[j].Length > 0)
            {
                // Unknown values get -1
                var labels = PreprocessingTensorOps.LookupSorted(_categories[j], column, out var found);
                column = engine.TensorWhere(found, labels.Cast<T>(), unknown);
            }

            columns.Add(column);
        }

        return PreprocessingTensorOps.StackColumns(columns, numRows);
    }

    /// <summary>
    /// Reverses the label encoding to recover original values.
    /// </summary>
    /// <param name="data">The label-encoded data.</param>
    /// <returns>The data with original categorical values.</returns>
    protected override Matrix<T> InverseTransformCore(Matrix<T> data)
    {
        if (_categories is null)
        {
            throw new InvalidOperationException("Encoder has not been fitted.");
        }

        var engine = Engine;
        if (engine.GetType() == typeof(CpuEngine) && !GraphMode.IsActive && GradientTape<T>.Current is null)
        {
            if (typeof(T) == typeof(double))
                return InverseTransformCoreDouble(data);
            if (typeof(T) == typeof(float))
                return InverseTransformCoreFloat(data);
        }

        int numRows = data.Rows;
        int numColumns = data.Columns;
        var processSet = new HashSet<int>(GetColumnsToProcess(numColumns));
        var columns = new List<Tensor<T>>(numColumns);

        for (int j = 0; j < numColumns; j++)
        {
            var column = PreprocessingTensorOps.Column(data, j);
            if (processSet.Contains(j) && _categories[j].Length > 0)
            {
                // The label is the value truncated toward zero; unknown labels keep their value
                column = PreprocessingTensorOps.GatherCategories(_categories[j], column);
            }

            columns.Add(column);
        }

        return PreprocessingTensorOps.StackColumns(columns, numRows);
    }

    private Matrix<T> TransformCoreDouble(Matrix<T> data)
    {
        var categories = _categories ?? throw new InvalidOperationException("Encoder has not been fitted.");
        int numRows = data.Rows;
        int numCols = data.Columns;
        var result = new Matrix<T>(numRows, numCols);
        if (numRows == 0 || numCols == 0) return result;

        var selectedCols = GetColumnsToProcess(numCols);
        bool[] processMask = ArrayPool<bool>.Shared.Rent(numCols);
        try
        {
            Array.Clear(processMask, 0, numCols);
            for (int i = 0; i < selectedCols.Length; i++)
                processMask[selectedCols[i]] = true;

            ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(data.AsSpan()));
            ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));

            for (int j = 0; j < numCols; j++)
            {
                // Unselected columns pass through without touching the fitted table (it may not cover them).
                int nCats = processMask[j] ? categories[j].Length : 0;
                if (!processMask[j] || nCats == 0)
                {
                    for (int r = 0; r < numRows; r++)
                    {
                        int pos = r * numCols + j;
                        Unsafe.Add(ref dst, pos) = Unsafe.Add(ref src, pos);
                    }
                    continue;
                }

                ref double cats = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(categories[j].AsSpan()));
                for (int r = 0; r < numRows; r++)
                {
                    int pos = r * numCols + j;
                    double val = Unsafe.Add(ref src, pos);
                    int idx = BinarySearchDouble(ref cats, nCats, val);
                    Unsafe.Add(ref dst, pos) = idx >= 0 ? idx : -1.0;
                }
            }
        }
        finally
        {
            ArrayPool<bool>.Shared.Return(processMask);
        }

        return result;
    }

    private Matrix<T> TransformCoreFloat(Matrix<T> data)
    {
        var categories = _categories ?? throw new InvalidOperationException("Encoder has not been fitted.");
        int numRows = data.Rows;
        int numCols = data.Columns;
        var result = new Matrix<T>(numRows, numCols);
        if (numRows == 0 || numCols == 0) return result;

        var selectedCols = GetColumnsToProcess(numCols);
        bool[] processMask = ArrayPool<bool>.Shared.Rent(numCols);
        try
        {
            Array.Clear(processMask, 0, numCols);
            for (int i = 0; i < selectedCols.Length; i++)
                processMask[selectedCols[i]] = true;

            ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(data.AsSpan()));
            ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));

            for (int j = 0; j < numCols; j++)
            {
                // Unselected columns pass through without touching the fitted table (it may not cover them).
                int nCats = processMask[j] ? categories[j].Length : 0;
                if (!processMask[j] || nCats == 0)
                {
                    for (int r = 0; r < numRows; r++)
                    {
                        int pos = r * numCols + j;
                        Unsafe.Add(ref dst, pos) = Unsafe.Add(ref src, pos);
                    }
                    continue;
                }

                ref float cats = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(categories[j].AsSpan()));
                for (int r = 0; r < numRows; r++)
                {
                    int pos = r * numCols + j;
                    float val = Unsafe.Add(ref src, pos);
                    int idx = BinarySearchFloat(ref cats, nCats, val);
                    Unsafe.Add(ref dst, pos) = idx >= 0 ? idx : -1.0f;
                }
            }
        }
        finally
        {
            ArrayPool<bool>.Shared.Return(processMask);
        }

        return result;
    }

    private Matrix<T> InverseTransformCoreDouble(Matrix<T> data)
    {
        var categories = _categories ?? throw new InvalidOperationException("Encoder has not been fitted.");
        int numRows = data.Rows;
        int numCols = data.Columns;
        var result = new Matrix<T>(numRows, numCols);
        if (numRows == 0 || numCols == 0) return result;

        var selectedCols = GetColumnsToProcess(numCols);
        bool[] processMask = ArrayPool<bool>.Shared.Rent(numCols);
        try
        {
            Array.Clear(processMask, 0, numCols);
            for (int i = 0; i < selectedCols.Length; i++)
                processMask[selectedCols[i]] = true;

            ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(data.AsSpan()));
            ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));

            for (int j = 0; j < numCols; j++)
            {
                // Unselected columns pass through without touching the fitted table (it may not cover them).
                int nCats = processMask[j] ? categories[j].Length : 0;
                if (!processMask[j] || nCats == 0)
                {
                    for (int r = 0; r < numRows; r++)
                    {
                        int pos = r * numCols + j;
                        Unsafe.Add(ref dst, pos) = Unsafe.Add(ref src, pos);
                    }
                    continue;
                }

                ref double cats = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(categories[j].AsSpan()));
                for (int r = 0; r < numRows; r++)
                {
                    int pos = r * numCols + j;
                    double val = Unsafe.Add(ref src, pos);
                    if (!double.IsNaN(val) && !double.IsInfinity(val))
                    {
                        double trunc = Math.Truncate(val);
                        if (trunc >= 0.0 && trunc < nCats)
                        {
                            Unsafe.Add(ref dst, pos) = Unsafe.Add(ref cats, (int)trunc);
                            continue;
                        }
                    }
                    Unsafe.Add(ref dst, pos) = val;
                }
            }
        }
        finally
        {
            ArrayPool<bool>.Shared.Return(processMask);
        }

        return result;
    }

    private Matrix<T> InverseTransformCoreFloat(Matrix<T> data)
    {
        var categories = _categories ?? throw new InvalidOperationException("Encoder has not been fitted.");
        int numRows = data.Rows;
        int numCols = data.Columns;
        var result = new Matrix<T>(numRows, numCols);
        if (numRows == 0 || numCols == 0) return result;

        var selectedCols = GetColumnsToProcess(numCols);
        bool[] processMask = ArrayPool<bool>.Shared.Rent(numCols);
        try
        {
            Array.Clear(processMask, 0, numCols);
            for (int i = 0; i < selectedCols.Length; i++)
                processMask[selectedCols[i]] = true;

            ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(data.AsSpan()));
            ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));

            for (int j = 0; j < numCols; j++)
            {
                // Unselected columns pass through without touching the fitted table (it may not cover them).
                int nCats = processMask[j] ? categories[j].Length : 0;
                if (!processMask[j] || nCats == 0)
                {
                    for (int r = 0; r < numRows; r++)
                    {
                        int pos = r * numCols + j;
                        Unsafe.Add(ref dst, pos) = Unsafe.Add(ref src, pos);
                    }
                    continue;
                }

                ref float cats = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(categories[j].AsSpan()));
                for (int r = 0; r < numRows; r++)
                {
                    int pos = r * numCols + j;
                    float val = Unsafe.Add(ref src, pos);
                    if (!float.IsNaN(val) && !float.IsInfinity(val))
                    {
                        double trunc = Math.Truncate(val);
                        if (trunc >= 0.0 && trunc < nCats)
                        {
                            Unsafe.Add(ref dst, pos) = Unsafe.Add(ref cats, (int)trunc);
                            continue;
                        }
                    }
                    Unsafe.Add(ref dst, pos) = val;
                }
            }
        }
        finally
        {
            ArrayPool<bool>.Shared.Return(processMask);
        }

        return result;
    }

    private static int BinarySearchDouble(ref double sorted, int length, double value)
        => SortedCategorySearch.IndexOf(ref sorted, length, value);

    private static int BinarySearchFloat(ref float sorted, int length, float value)
        => SortedCategorySearch.IndexOf(ref sorted, length, value);

    /// <summary>
    /// Gets the output feature names after transformation.
    /// </summary>
    /// <param name="inputFeatureNames">The input feature names.</param>
    /// <returns>The same feature names (LabelEncoder doesn't change number of features).</returns>
    public override string[] GetFeatureNamesOut(string[]? inputFeatureNames = null)
    {
        return inputFeatureNames ?? Array.Empty<string>();
    }
}
