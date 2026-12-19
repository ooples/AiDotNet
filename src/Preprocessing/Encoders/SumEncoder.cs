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
/// Encodes categorical features using sum (deviation) coding.
/// </summary>
/// <remarks>
/// <para>
/// SumEncoder (also known as deviation coding or effect coding) compares each level
/// to the grand mean of the dependent variable. The last category serves as the
/// reference and is encoded as -1 in all columns.
/// </para>
/// <para>
/// For k categories, creates k-1 columns. Unlike one-hot encoding:
/// - Each category (except reference) gets 1 in its column, 0 elsewhere
/// - The reference category gets -1 in ALL columns
/// - The sum of coefficients equals 0
/// </para>
/// <para><b>For Beginners:</b> Sum coding is useful in ANOVA-style analysis:
/// - Shows how each category differs from the overall average
/// - The reference category's effect is the negative sum of others
/// - Coefficients are easier to interpret as deviations from mean
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type for calculations (e.g., float, double).</typeparam>
[ComponentType(ComponentType.Encoder)]
[PipelineStage(PipelineStage.Preprocessing)]
public class SumEncoder<T> : TransformerBase<T, Matrix<T>, Matrix<T>>
{
    private readonly SumEncoderHandleUnknown _handleUnknown;

    // Fitted parameters
    private Dictionary<int, Tensor<T>>? _categories;
    private Dictionary<int, Tensor<T>>? _contrastMatrices;
    private int _nInputFeatures;
    private int _nOutputFeatures;

    /// <summary>
    /// Gets how unknown categories are handled.
    /// </summary>
    public SumEncoderHandleUnknown HandleUnknown => _handleUnknown;

    /// <summary>
    /// Gets the number of output features.
    /// </summary>
    public int NOutputFeatures => _nOutputFeatures;

    /// <summary>
    /// Gets whether this transformer supports inverse transformation.
    /// </summary>
    public override bool SupportsInverseTransform => false;

    /// <summary>
    /// Creates a new instance of <see cref="SumEncoder{T}"/>.
    /// </summary>
    /// <param name="handleUnknown">How to handle unknown categories. Defaults to UseZeros.</param>
    /// <param name="columnIndices">The column indices to encode, or null for all columns.</param>
    public SumEncoder(
        SumEncoderHandleUnknown handleUnknown = SumEncoderHandleUnknown.UseZeros,
        int[]? columnIndices = null)
        : base(columnIndices)
    {
        _handleUnknown = handleUnknown;
    }

    /// <summary>
    /// Fits the encoder by learning categories.
    /// </summary>
    protected override void FitCore(Matrix<T> data)
    {
        _nInputFeatures = data.Columns;
        var columnsToProcess = GetColumnsToProcess(_nInputFeatures);

        _categories = new Dictionary<int, Tensor<T>>();
        _contrastMatrices = new Dictionary<int, Tensor<T>>();

        foreach (int col in columnsToProcess)
        {
            var column = PreprocessingTensorOps.Column(data, col);
            var sortedCategories = column.Length == 0 ? new Tensor<T>(new[] { 0 }) : PreprocessingTensorOps.SortedUnique(column);
            _categories[col] = CategoryValueMap<T>.Owned(sortedCategories);

            // Sum coding: category c < k - 1 is 1 in column c and 0 elsewhere; the reference (last)
            // category is -1 in all columns
            int k = sortedCategories.Length;
            _contrastMatrices[col] = CategoryValueMap<T>.Owned(PreprocessingTensorOps.RationalMatrix<T>(k, Math.Max(1, k - 1),
                (row, c) => row == k - 1 ? -1 : row == c ? 1 : 0,
                _ => 1));
        }

        // Calculate total output features
        _nOutputFeatures = 0;
        var processSet = new HashSet<int>(columnsToProcess);

        for (int col = 0; col < _nInputFeatures; col++)
        {
            if (processSet.Contains(col))
            {
                int nCategories = _categories[col].Length;
                // k-1 columns for k categories (sum coding)
                _nOutputFeatures += Math.Max(1, nCategories - 1);
            }
            else
            {
                _nOutputFeatures += 1;
            }
        }

        IsFitted = true;
    }

    /// <summary>
    /// Transforms the data using sum coding.
    /// </summary>
    protected override Matrix<T> TransformCore(Matrix<T> data)
    {
        if (_categories is null || _contrastMatrices is null)
        {
            throw new InvalidOperationException("SumEncoder has not been fitted.");
        }

        int numRows = data.Rows;
        if (_nInputFeatures == 0 || _nOutputFeatures == 0)
            return new Matrix<T>(numRows, 0);

        var engine = Engine;
        if (engine.GetType() == typeof(CpuEngine) && !GraphMode.IsActive && GradientTape<T>.Current is null)
        {
            if (typeof(T) == typeof(double))
                return TransformCoreDouble(data);
            if (typeof(T) == typeof(float))
                return TransformCoreFloat(data);
        }

        var processSet = new HashSet<int>(GetColumnsToProcess(_nInputFeatures));
        var blocks = new List<Tensor<T>>(_nInputFeatures);

        for (int j = 0; j < _nInputFeatures; j++)
        {
            var column = PreprocessingTensorOps.Column(data, j);
            if (!processSet.Contains(j))
            {
                blocks.Add(engine.Reshape(column, new[] { numRows, 1 }));
                continue;
            }

            // Known categories take their contrast row; unknown ones are zeros (or throw)
            blocks.Add(PreprocessingTensorOps.ContrastBlock(_categories[j], _contrastMatrices[j], column,
                _handleUnknown == SumEncoderHandleUnknown.Error, j));
        }

        if (blocks.Count == 0)
            return new Matrix<T>(numRows, 0);
        return engine.TensorConcatenate(blocks.ToArray(), 1).ToMatrix();
    }

    private Matrix<T> TransformCoreDouble(Matrix<T> data)
    {
        var categoriesMap = _categories ?? throw new InvalidOperationException("SumEncoder has not been fitted.");
        var contrastMap = _contrastMatrices ?? throw new InvalidOperationException("SumEncoder has not been fitted.");

        int numRows = data.Rows;
        int numCols = data.Columns;
        int outCols = _nOutputFeatures;
        var result = new Matrix<T>(numRows, outCols);
        if (numRows == 0) return result;

        var processSet = new HashSet<int>(GetColumnsToProcess(_nInputFeatures));
        ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(data.AsSpan()));
        ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
        bool throwOnUnknown = _handleUnknown == SumEncoderHandleUnknown.Error;

        int outCol = 0;
        for (int j = 0; j < _nInputFeatures; j++)
        {
            if (!processSet.Contains(j))
            {
                for (int r = 0; r < numRows; r++)
                {
                    Unsafe.Add(ref dst, r * outCols + outCol) = Unsafe.Add(ref src, r * numCols + j);
                }
                outCol++;
                continue;
            }

            var catsTensor = categoriesMap[j];
            var contrastTensor = contrastMap[j];
            int nCats = catsTensor.Length;
            int nBlockCols = Math.Max(1, nCats - 1);
            ref double cats = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(catsTensor.AsSpan()));
            ref double contrast = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(contrastTensor.AsSpan()));

            for (int r = 0; r < numRows; r++)
            {
                double val = Unsafe.Add(ref src, r * numCols + j);
                int idx = BinarySearchDouble(ref cats, nCats, val);
                if (idx < 0)
                {
                    if (throwOnUnknown)
                        throw new ArgumentException($"Unknown category value: {val} in column {j}");
                    continue;
                }

                int contrastBase = idx * nBlockCols;
                int dstBase = r * outCols + outCol;
                for (int c = 0; c < nBlockCols; c++)
                {
                    Unsafe.Add(ref dst, dstBase + c) = Unsafe.Add(ref contrast, contrastBase + c);
                }
            }

            outCol += nBlockCols;
        }

        return result;
    }

    private Matrix<T> TransformCoreFloat(Matrix<T> data)
    {
        var categoriesMap = _categories ?? throw new InvalidOperationException("SumEncoder has not been fitted.");
        var contrastMap = _contrastMatrices ?? throw new InvalidOperationException("SumEncoder has not been fitted.");

        int numRows = data.Rows;
        int numCols = data.Columns;
        int outCols = _nOutputFeatures;
        var result = new Matrix<T>(numRows, outCols);
        if (numRows == 0) return result;

        var processSet = new HashSet<int>(GetColumnsToProcess(_nInputFeatures));
        ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(data.AsSpan()));
        ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
        bool throwOnUnknown = _handleUnknown == SumEncoderHandleUnknown.Error;

        int outCol = 0;
        for (int j = 0; j < _nInputFeatures; j++)
        {
            if (!processSet.Contains(j))
            {
                for (int r = 0; r < numRows; r++)
                {
                    Unsafe.Add(ref dst, r * outCols + outCol) = Unsafe.Add(ref src, r * numCols + j);
                }
                outCol++;
                continue;
            }

            var catsTensor = categoriesMap[j];
            var contrastTensor = contrastMap[j];
            int nCats = catsTensor.Length;
            int nBlockCols = Math.Max(1, nCats - 1);
            ref float cats = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(catsTensor.AsSpan()));
            ref float contrast = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(contrastTensor.AsSpan()));

            for (int r = 0; r < numRows; r++)
            {
                float val = Unsafe.Add(ref src, r * numCols + j);
                int idx = BinarySearchFloat(ref cats, nCats, val);
                if (idx < 0)
                {
                    if (throwOnUnknown)
                        throw new ArgumentException($"Unknown category value: {val} in column {j}");
                    continue;
                }

                int contrastBase = idx * nBlockCols;
                int dstBase = r * outCols + outCol;
                for (int c = 0; c < nBlockCols; c++)
                {
                    Unsafe.Add(ref dst, dstBase + c) = Unsafe.Add(ref contrast, contrastBase + c);
                }
            }

            outCol += nBlockCols;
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
        throw new NotSupportedException("SumEncoder does not support inverse transformation.");
    }

    /// <summary>
    /// Gets the output feature names after transformation.
    /// </summary>
    public override string[] GetFeatureNamesOut(string[]? inputFeatureNames = null)
    {
        if (_categories is null)
        {
            return Array.Empty<string>();
        }

        var names = new List<string>();
        var columnsToProcess = GetColumnsToProcess(_nInputFeatures);
        var processSet = new HashSet<int>(columnsToProcess);

        for (int col = 0; col < _nInputFeatures; col++)
        {
            string baseName = inputFeatureNames is not null && col < inputFeatureNames.Length
                ? inputFeatureNames[col]
                : $"x{col}";

            if (processSet.Contains(col))
            {
                var categories = _categories[col];
                int nCols = Math.Max(1, categories.Length - 1);

                for (int c = 0; c < nCols; c++)
                {
                    names.Add($"{baseName}_sum_{c}");
                }
            }
            else
            {
                names.Add(baseName);
            }
        }

        return names.ToArray();
    }
}

/// <summary>
/// Specifies how to handle unknown categories in SumEncoder.
/// </summary>
public enum SumEncoderHandleUnknown
{
    /// <summary>
    /// Encode unknown categories as all zeros.
    /// </summary>
    UseZeros,

    /// <summary>
    /// Raise an error when an unknown category is encountered.
    /// </summary>
    Error
}
