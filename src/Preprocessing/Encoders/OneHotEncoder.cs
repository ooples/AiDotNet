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
public enum OneHotUnknownHandling
{
    /// <summary>
    /// Raise an error when an unknown category is encountered.
    /// </summary>
    Error,

    /// <summary>
    /// Ignore unknown categories (all zeros in the one-hot encoding).
    /// </summary>
    Ignore
}

/// <summary>
/// Encodes categorical values as one-hot (binary) vectors.
/// </summary>
/// <remarks>
/// <para>
/// OneHotEncoder transforms categorical values into binary indicator columns.
/// Each unique category value becomes a separate column with 1s and 0s indicating presence.
/// This encoding is required for many machine learning algorithms that cannot work directly with categories.
/// </para>
/// <para><b>For Beginners:</b> This encoder converts categories into binary columns:
/// - Each unique value gets its own column
/// - A 1 indicates the category is present, 0 means it's not
///
/// Example for colors [red, green, blue, red]:
/// Becomes:
/// [1, 0, 0]  (red)
/// [0, 1, 0]  (green)
/// [0, 0, 1]  (blue)
/// [1, 0, 0]  (red)
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type for calculations (e.g., float, double).</typeparam>
[ComponentType(ComponentType.Encoder)]
[PipelineStage(PipelineStage.Preprocessing)]
public class OneHotEncoder<T> : TransformerBase<T, Matrix<T>, Matrix<T>>
{
    private readonly bool _dropFirst;
    private readonly OneHotUnknownHandling _handleUnknown;

    // Fitted parameters
    private List<Vector<T>>? _categories;
    private int _nInputFeatures;
    private int _nOutputFeatures;
    private List<int>? _featureIndicesStart;

    /// <summary>
    /// Gets whether the first category is dropped (to avoid multicollinearity).
    /// </summary>
    public bool DropFirst => _dropFirst;

    /// <summary>
    /// Gets how unknown categories are handled.
    /// </summary>
    public OneHotUnknownHandling HandleUnknown => _handleUnknown;

    /// <summary>
    /// Gets the number of output features after transformation.
    /// </summary>
    public int NOutputFeatures => _nOutputFeatures;

    /// <summary>
    /// Gets the categories for each encoded column.
    /// </summary>
    public List<Vector<T>>? Categories => _categories;

    /// <summary>
    /// Gets whether this transformer supports inverse transformation.
    /// </summary>
    public override bool SupportsInverseTransform => true;

    /// <summary>
    /// Creates a new instance of <see cref="OneHotEncoder{T}"/>.
    /// </summary>
    /// <param name="dropFirst">If true, drops the first category to avoid multicollinearity. Defaults to false.</param>
    /// <param name="handleUnknown">How to handle unknown categories. Defaults to Error.</param>
    /// <param name="columnIndices">The column indices to encode, or null for all columns.</param>
    public OneHotEncoder(
        bool dropFirst = false,
        OneHotUnknownHandling handleUnknown = OneHotUnknownHandling.Error,
        int[]? columnIndices = null)
        : base(columnIndices)
    {
        _dropFirst = dropFirst;
        _handleUnknown = handleUnknown;
    }

    /// <summary>
    /// Learns the categories from the training data.
    /// </summary>
    /// <param name="data">The training data matrix where each column is a feature.</param>
    protected override void FitCore(Matrix<T> data)
    {
        _nInputFeatures = data.Columns;
        int[] selectedCols = GetColumnsToProcess(_nInputFeatures);

        if (typeof(T) == typeof(double)
            && Engine.GetType() == typeof(CpuEngine)
            && !GraphMode.IsActive
            && GradientTape<T>.Current is null)
        {
            FitCoreDouble(data, selectedCols);
            return;
        }

        var columnsToProcess = new HashSet<int>(selectedCols);

        _categories = new List<Vector<T>>();
        _featureIndicesStart = new List<int>();
        int currentOutputIndex = 0;

        for (int col = 0; col < _nInputFeatures; col++)
        {
            _featureIndicesStart.Add(currentOutputIndex);

            if (!columnsToProcess.Contains(col))
            {
                // Pass-through column (not encoded)
                _categories.Add(new Vector<T>(0));
                currentOutputIndex += 1;
                continue;
            }

            // Sorted distinct values are the categories
            var sortedCategories = PreprocessingTensorOps.SortedUnique(PreprocessingTensorOps.Column(data, col));
            _categories.Add(sortedCategories.ToVector());

            // Calculate output columns for this feature
            int nOutputCols = _dropFirst ? sortedCategories.Length - 1 : sortedCategories.Length;
            nOutputCols = Math.Max(1, nOutputCols); // At least 1 column
            currentOutputIndex += nOutputCols;
        }

        _nOutputFeatures = currentOutputIndex;
    }

    private void FitCoreDouble(Matrix<T> data, int[] selectedCols)
    {
        int rows = data.Rows;
        int cols = _nInputFeatures;
        bool[] selected = ArrayPool<bool>.Shared.Rent(cols);
        try
        {
            Array.Clear(selected, 0, cols);
            for (int i = 0; i < selectedCols.Length; i++)
            {
                selected[selectedCols[i]] = true;
            }

            var sets = new HashSet<double>?[cols];
            for (int col = 0; col < cols; col++)
            {
                if (selected[col]) sets[col] = new HashSet<double>();
            }

            if (rows > 0 && cols > 0)
            {
                ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(data.AsSpan()));
                for (int r = 0; r < rows; r++)
                {
                    int rowOff = r * cols;
                    for (int col = 0; col < cols; col++)
                    {
                        var set = sets[col];
                        if (set is not null)
                        {
                            set.Add(Unsafe.Add(ref src, rowOff + col));
                        }
                    }
                }
            }

            _categories = new List<Vector<T>>(cols);
            _featureIndicesStart = new List<int>(cols);
            int currentOutputIndex = 0;

            for (int col = 0; col < cols; col++)
            {
                _featureIndicesStart.Add(currentOutputIndex);
                var set = sets[col];
                if (set is null)
                {
                    _categories.Add(new Vector<T>(0));
                    currentOutputIndex += 1;
                    continue;
                }

                int count = set.Count;
                var vec = new Vector<T>(count);
                if (count > 0)
                {
                    var arr = new double[count];
                    set.CopyTo(arr);
                    Array.Sort(arr);
                    ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(vec.AsWritableSpan()));
                    for (int i = 0; i < count; i++)
                    {
                        Unsafe.Add(ref dst, i) = arr[i];
                    }
                }
                _categories.Add(vec);

                int nOutputCols = _dropFirst ? count - 1 : count;
                nOutputCols = Math.Max(1, nOutputCols);
                currentOutputIndex += nOutputCols;
            }

            _nOutputFeatures = currentOutputIndex;
        }
        finally
        {
            ArrayPool<bool>.Shared.Return(selected);
        }
    }

    /// <summary>
    /// Transforms the data by applying one-hot encoding.
    /// </summary>
    /// <param name="data">The data to transform.</param>
    /// <returns>The one-hot encoded data.</returns>
    protected override Matrix<T> TransformCore(Matrix<T> data)
    {
        if (_categories is null || _featureIndicesStart is null)
        {
            throw new InvalidOperationException("Encoder has not been fitted.");
        }

        var engine = Engine;
        int numRows = data.Rows;
        if (numRows == 0 || _nOutputFeatures == 0)
        {
            return new Matrix<T>(numRows, _nOutputFeatures);
        }

        if (engine.GetType() == typeof(CpuEngine) && !GraphMode.IsActive && GradientTape<T>.Current is null
            && data.Columns >= _nInputFeatures && FittedLayoutIsCurrent())
        {
            if (typeof(T) == typeof(double))
            {
                return TransformCoreDouble(data, _categories, _featureIndicesStart, GetColumnsToProcess(_nInputFeatures), _nInputFeatures, _nOutputFeatures, _dropFirst, _handleUnknown);
            }
            if (typeof(T) == typeof(float))
            {
                return TransformCoreFloat(data, _categories, _featureIndicesStart, GetColumnsToProcess(_nInputFeatures), _nInputFeatures, _nOutputFeatures, _dropFirst, _handleUnknown);
            }
        }

        var processSet = new HashSet<int>(GetColumnsToProcess(_nInputFeatures));
        var blocks = new List<Tensor<T>>(_nInputFeatures);

        for (int col = 0; col < _nInputFeatures; col++)
        {
            var column = PreprocessingTensorOps.Column(data, col);
            int nCategories = _categories[col].Length;

            if (!processSet.Contains(col) || nCategories == 0)
            {
                // Pass-through: copy value directly
                blocks.Add(engine.Reshape(column, new[] { numRows, 1 }));
                continue;
            }

            var position = PreprocessingTensorOps.LookupSorted(Tensor<T>.FromVector(_categories[col]), column, out var found);
            if (_handleUnknown == OneHotUnknownHandling.Error)
            {
                var missing = PreprocessingTensorOps.MaskPositions(PreprocessingTensorOps.Not(found));
                if (missing.Length > 0)
                    throw new ArgumentException($"Unknown category value: {column.GetFlat(missing[0])} in column {col}");
            }

            // One-hot rows; unknown values (Ignore) leave all zeros
            var oneHot = numRows == 0
                ? new Tensor<T>(new[] { 0, nCategories })
                : engine.TensorMultiply(
                    engine.TensorOneHot<T>(position, nCategories),
                    engine.TensorBroadcastTo(engine.Reshape(found, new[] { numRows, 1 }), new[] { numRows, nCategories }));

            if (!_dropFirst)
                blocks.Add(oneHot);
            else if (nCategories > 1)
                blocks.Add(engine.TensorSlice(oneHot, new[] { 0, 1 }, new[] { numRows, nCategories - 1 })); // first category is the reference
            else
                blocks.Add(new Tensor<T>(new[] { numRows, 1 }));
        }

        if (blocks.Count == 0)
            return new Matrix<T>(numRows, 0);
        return engine.TensorConcatenate(blocks.ToArray(), 1).ToMatrix();
    }

    /// <summary>
    /// Reverses the one-hot encoding to recover original categorical values.
    /// </summary>
    /// <param name="data">The one-hot encoded data.</param>
    /// <returns>The original categorical data.</returns>
    protected override Matrix<T> InverseTransformCore(Matrix<T> data)
    {
        if (_categories is null || _featureIndicesStart is null)
        {
            throw new InvalidOperationException("Encoder has not been fitted.");
        }

        var engine = Engine;
        int numRows = data.Rows;
        if (numRows == 0 || _nInputFeatures == 0)
        {
            return new Matrix<T>(numRows, _nInputFeatures);
        }

        if (engine.GetType() == typeof(CpuEngine) && !GraphMode.IsActive && GradientTape<T>.Current is null
            && data.Columns >= _nOutputFeatures && FittedLayoutIsCurrent())
        {
            if (typeof(T) == typeof(double))
            {
                return InverseTransformCoreDouble(data, _categories, _featureIndicesStart, GetColumnsToProcess(_nInputFeatures), _nInputFeatures, _dropFirst);
            }
            if (typeof(T) == typeof(float))
            {
                return InverseTransformCoreFloat(data, _categories, _featureIndicesStart, GetColumnsToProcess(_nInputFeatures), _nInputFeatures, _dropFirst);
            }
        }

        var processSet = new HashSet<int>(GetColumnsToProcess(_nInputFeatures));
        var X = Tensor<T>.FromMatrix(data);
        var columns = new List<Tensor<T>>(_nInputFeatures);
        T half = NumOps.FromDouble(0.5);

        for (int col = 0; col < _nInputFeatures; col++)
        {
            int outputStart = _featureIndicesStart[col];
            int nCategories = _categories[col].Length;

            if (!processSet.Contains(col) || nCategories == 0)
            {
                // Pass-through: copy value back
                columns.Add(PreprocessingTensorOps.ColumnVector(X, outputStart));
                continue;
            }

            var categories = Tensor<T>.FromVector(_categories[col]);
            if (_dropFirst && nCategories == 1)
            {
                // Only the dropped reference category exists
                columns.Add(engine.TensorIndexSelect(categories, new Tensor<int>(new int[numRows], new[] { numRows }), 0));
                continue;
            }

            // The category is the first column above 0.5 (shifted by one when the first category is dropped)
            int width = _dropFirst ? nCategories - 1 : nCategories;
            var hot = engine.TensorGreaterThan(engine.TensorSlice(X, new[] { 0, outputStart }, new[] { numRows, width }), half);
            int[] first = PreprocessingTensorOps.FirstNonZeroPerRow(hot);

            var index = new int[numRows];
            var known = new bool[numRows];
            for (int i = 0; i < numRows; i++)
            {
                bool any = first[i] < width;
                index[i] = _dropFirst ? (any ? first[i] + 1 : 0) : (any ? first[i] : 0);
                known[i] = _dropFirst || any;
            }

            // Unknown - return 0
            var values = engine.TensorIndexSelect(categories, new Tensor<int>(index, new[] { numRows }), 0);
            columns.Add(engine.TensorWhere(known, values, new Tensor<T>(new[] { numRows })));
        }

        return PreprocessingTensorOps.StackColumns(columns, numRows);
    }

    /// <summary>
    /// True when the live <see cref="Categories"/> and the current column selection still give the block layout
    /// recorded at fit. The typed CPU kernels index straight into that layout, so an edited category vector or
    /// selection leaves the call on the generic path, which sizes every block from the current state.
    /// </summary>
    private bool FittedLayoutIsCurrent()
    {
        var categories = _categories;
        var starts = _featureIndicesStart;
        if (categories is null || starts is null || categories.Count != _nInputFeatures || starts.Count != _nInputFeatures)
            return false;

        var selected = GetColumnsToProcess(_nInputFeatures);
        bool[] isSelected = ArrayPool<bool>.Shared.Rent(_nInputFeatures);
        try
        {
            Array.Clear(isSelected, 0, _nInputFeatures);
            for (int i = 0; i < selected.Length; i++)
            {
                int c = selected[i];
                if (c >= 0 && c < _nInputFeatures) isSelected[c] = true;
            }

            int offset = 0;
            for (int col = 0; col < _nInputFeatures; col++)
            {
                if (starts[col] != offset) return false;
                var vec = categories[col];
                if (vec is null) return false;
                int n = vec.Length;
                offset += isSelected[col] && n > 0 ? Math.Max(1, _dropFirst ? n - 1 : n) : 1;
            }

            return offset == _nOutputFeatures;
        }
        finally
        {
            ArrayPool<bool>.Shared.Return(isSelected);
        }
    }

    private static Matrix<T> TransformCoreDouble(
        Matrix<T> data,
        List<Vector<T>> categories,
        List<int> featureStarts,
        int[] selectedCols,
        int nIn,
        int nOut,
        bool dropFirst,
        OneHotUnknownHandling handleUnknown)
    {
        int rows = data.Rows;
        int inCols = data.Columns;
        var result = new Matrix<T>(rows, nOut);
        bool[] encoded = ArrayPool<bool>.Shared.Rent(nIn);
        try
        {
            Array.Clear(encoded, 0, nIn);
            for (int i = 0; i < selectedCols.Length; i++)
            {
                int c = selectedCols[i];
                if (c < nIn && categories[c].Length > 0) encoded[c] = true;
            }

            ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(data.AsSpan()));
            ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));

            for (int r = 0; r < rows; r++)
            {
                int srcRowOff = r * inCols;
                int dstRowOff = r * nOut;
                for (int col = 0; col < nIn; col++)
                {
                    int outStart = featureStarts[col];
                    double v = Unsafe.Add(ref src, srcRowOff + col);
                    if (!encoded[col])
                    {
                        Unsafe.Add(ref dst, dstRowOff + outStart) = v;
                        continue;
                    }

                    var catVec = categories[col];
                    int nCat = catVec.Length;
                    ref double cats = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(catVec.AsSpan()));
                    int idx = BinarySearchDouble(ref cats, nCat, v);
                    if (idx < 0)
                    {
                        if (handleUnknown == OneHotUnknownHandling.Error)
                        {
                            throw new ArgumentException($"Unknown category value: {v} in column {col}");
                        }
                        continue;
                    }

                    if (!dropFirst)
                    {
                        Unsafe.Add(ref dst, dstRowOff + outStart + idx) = 1.0;
                    }
                    else if (nCat > 1 && idx > 0)
                    {
                        Unsafe.Add(ref dst, dstRowOff + outStart + idx - 1) = 1.0;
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
        List<Vector<T>> categories,
        List<int> featureStarts,
        int[] selectedCols,
        int nIn,
        int nOut,
        bool dropFirst,
        OneHotUnknownHandling handleUnknown)
    {
        int rows = data.Rows;
        int inCols = data.Columns;
        var result = new Matrix<T>(rows, nOut);
        bool[] encoded = ArrayPool<bool>.Shared.Rent(nIn);
        try
        {
            Array.Clear(encoded, 0, nIn);
            for (int i = 0; i < selectedCols.Length; i++)
            {
                int c = selectedCols[i];
                if (c < nIn && categories[c].Length > 0) encoded[c] = true;
            }

            ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(data.AsSpan()));
            ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));

            for (int col = 0; col < nIn; col++)
            {
                int outStart = featureStarts[col];
                if (!encoded[col])
                {
                    for (int r = 0; r < rows; r++)
                    {
                        Unsafe.Add(ref dst, r * nOut + outStart) = Unsafe.Add(ref src, r * inCols + col);
                    }
                    continue;
                }

                var catVec = categories[col];
                int nCat = catVec.Length;
                ref float cats = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(catVec.AsSpan()));

                for (int r = 0; r < rows; r++)
                {
                    float v = Unsafe.Add(ref src, r * inCols + col);
                    int idx = BinarySearchFloat(ref cats, nCat, v);
                    if (idx < 0)
                    {
                        if (handleUnknown == OneHotUnknownHandling.Error)
                        {
                            throw new ArgumentException($"Unknown category value: {v} in column {col}");
                        }
                        continue;
                    }

                    if (!dropFirst)
                    {
                        Unsafe.Add(ref dst, r * nOut + outStart + idx) = 1f;
                    }
                    else if (nCat > 1 && idx > 0)
                    {
                        Unsafe.Add(ref dst, r * nOut + outStart + idx - 1) = 1f;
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

    private static Matrix<T> InverseTransformCoreDouble(
        Matrix<T> data,
        List<Vector<T>> categories,
        List<int> featureStarts,
        int[] selectedCols,
        int nIn,
        bool dropFirst)
    {
        int rows = data.Rows;
        int inCols = data.Columns;
        var result = new Matrix<T>(rows, nIn);
        bool[] encoded = ArrayPool<bool>.Shared.Rent(nIn);
        try
        {
            Array.Clear(encoded, 0, nIn);
            for (int i = 0; i < selectedCols.Length; i++)
            {
                int c = selectedCols[i];
                if (c < nIn && categories[c].Length > 0) encoded[c] = true;
            }

            ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(data.AsSpan()));
            ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));

            for (int col = 0; col < nIn; col++)
            {
                int outStart = featureStarts[col];
                if (!encoded[col])
                {
                    for (int r = 0; r < rows; r++)
                    {
                        Unsafe.Add(ref dst, r * nIn + col) = Unsafe.Add(ref src, r * inCols + outStart);
                    }
                    continue;
                }

                var catVec = categories[col];
                int nCat = catVec.Length;
                ref double cats = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(catVec.AsSpan()));
                if (dropFirst && nCat == 1)
                {
                    double cat0 = cats;
                    for (int r = 0; r < rows; r++) Unsafe.Add(ref dst, r * nIn + col) = cat0;
                    continue;
                }

                int width = dropFirst ? nCat - 1 : nCat;
                for (int r = 0; r < rows; r++)
                {
                    int srcOff = r * inCols + outStart;
                    int foundIdx = -1;
                    for (int w = 0; w < width; w++)
                    {
                        if (Unsafe.Add(ref src, srcOff + w) > 0.5)
                        {
                            foundIdx = w;
                            break;
                        }
                    }

                    if (dropFirst)
                    {
                        Unsafe.Add(ref dst, r * nIn + col) = foundIdx >= 0 ? Unsafe.Add(ref cats, foundIdx + 1) : cats;
                    }
                    else
                    {
                        Unsafe.Add(ref dst, r * nIn + col) = foundIdx >= 0 ? Unsafe.Add(ref cats, foundIdx) : 0.0;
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

    private static Matrix<T> InverseTransformCoreFloat(
        Matrix<T> data,
        List<Vector<T>> categories,
        List<int> featureStarts,
        int[] selectedCols,
        int nIn,
        bool dropFirst)
    {
        int rows = data.Rows;
        int inCols = data.Columns;
        var result = new Matrix<T>(rows, nIn);
        bool[] encoded = ArrayPool<bool>.Shared.Rent(nIn);
        try
        {
            Array.Clear(encoded, 0, nIn);
            for (int i = 0; i < selectedCols.Length; i++)
            {
                int c = selectedCols[i];
                if (c < nIn && categories[c].Length > 0) encoded[c] = true;
            }

            ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(data.AsSpan()));
            ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));

            for (int col = 0; col < nIn; col++)
            {
                int outStart = featureStarts[col];
                if (!encoded[col])
                {
                    for (int r = 0; r < rows; r++)
                    {
                        Unsafe.Add(ref dst, r * nIn + col) = Unsafe.Add(ref src, r * inCols + outStart);
                    }
                    continue;
                }

                var catVec = categories[col];
                int nCat = catVec.Length;
                ref float cats = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(catVec.AsSpan()));
                if (dropFirst && nCat == 1)
                {
                    float cat0 = cats;
                    for (int r = 0; r < rows; r++) Unsafe.Add(ref dst, r * nIn + col) = cat0;
                    continue;
                }

                int width = dropFirst ? nCat - 1 : nCat;
                for (int r = 0; r < rows; r++)
                {
                    int srcOff = r * inCols + outStart;
                    int foundIdx = -1;
                    for (int w = 0; w < width; w++)
                    {
                        if (Unsafe.Add(ref src, srcOff + w) > 0.5f)
                        {
                            foundIdx = w;
                            break;
                        }
                    }

                    if (dropFirst)
                    {
                        Unsafe.Add(ref dst, r * nIn + col) = foundIdx >= 0 ? Unsafe.Add(ref cats, foundIdx + 1) : cats;
                    }
                    else
                    {
                        Unsafe.Add(ref dst, r * nIn + col) = foundIdx >= 0 ? Unsafe.Add(ref cats, foundIdx) : 0f;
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

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static int BinarySearchDouble(ref double sorted, int len, double target)
        => SortedCategorySearch.IndexOf(ref sorted, len, target);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static int BinarySearchFloat(ref float sorted, int len, float target)
        => SortedCategorySearch.IndexOf(ref sorted, len, target);

    /// <summary>
    /// Gets the output feature names after transformation.
    /// </summary>
    /// <param name="inputFeatureNames">The input feature names.</param>
    /// <returns>The output feature names with category suffixes.</returns>
    public override string[] GetFeatureNamesOut(string[]? inputFeatureNames = null)
    {
        if (_categories is null || _featureIndicesStart is null)
        {
            return Array.Empty<string>();
        }

        var columnsToProcess = GetColumnsToProcess(_nInputFeatures);
        var processSet = new HashSet<int>(columnsToProcess);

        var names = new List<string>();

        for (int col = 0; col < _nInputFeatures; col++)
        {
            string baseName = inputFeatureNames is not null && col < inputFeatureNames.Length
                ? inputFeatureNames[col]
                : $"x{col}";

            if (!processSet.Contains(col) || _categories[col].Length == 0)
            {
                // Pass-through column
                names.Add(baseName);
                continue;
            }

            // Add names for each category
            int startIdx = _dropFirst ? 1 : 0;
            var categoryValues = _categories[col].ToArray();
            for (int c = startIdx; c < categoryValues.Length; c++)
            {
                names.Add($"{baseName}_{categoryValues[c]}");
            }
        }

        return names.ToArray();
    }
}
