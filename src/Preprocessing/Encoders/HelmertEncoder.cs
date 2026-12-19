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
/// Encodes categorical features using Helmert coding.
/// </summary>
/// <remarks>
/// <para>
/// HelmertEncoder compares each level of a categorical variable to the mean of
/// all subsequent levels. This is useful when you want to understand how each
/// level differs from the average of all levels that come after it.
/// </para>
/// <para>
/// For k categories, creates k-1 columns. Column i compares level i to the
/// mean of levels i+1 through k.
/// </para>
/// <para><b>For Beginners:</b> Helmert coding is useful when order matters:
/// - Compares each level to the "future average"
/// - First level vs. average of all others
/// - Second level vs. average of third, fourth, etc.
/// - Good for detecting trends or cumulative effects
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type for calculations (e.g., float, double).</typeparam>
[ComponentType(ComponentType.Encoder)]
[PipelineStage(PipelineStage.Preprocessing)]
public class HelmertEncoder<T> : TransformerBase<T, Matrix<T>, Matrix<T>>
{
    private readonly HelmertHandleUnknown _handleUnknown;
    private readonly bool _reversed;

    // Fitted parameters
    private Dictionary<int, Tensor<T>>? _categories;
    private Dictionary<int, Tensor<T>>? _contrastMatrices;
    private int _nInputFeatures;
    private int _nOutputFeatures;

    /// <summary>
    /// Gets how unknown categories are handled.
    /// </summary>
    public HelmertHandleUnknown HandleUnknown => _handleUnknown;

    /// <summary>
    /// Gets whether reversed Helmert coding is used.
    /// </summary>
    public bool Reversed => _reversed;

    /// <summary>
    /// Gets the number of output features.
    /// </summary>
    public int NOutputFeatures => _nOutputFeatures;

    /// <summary>
    /// Gets whether this transformer supports inverse transformation.
    /// </summary>
    public override bool SupportsInverseTransform => false;

    /// <summary>
    /// Creates a new instance of <see cref="HelmertEncoder{T}"/>.
    /// </summary>
    /// <param name="handleUnknown">How to handle unknown categories. Defaults to UseZeros.</param>
    /// <param name="reversed">If true, compare each level to mean of previous levels. Defaults to false.</param>
    /// <param name="columnIndices">The column indices to encode, or null for all columns.</param>
    public HelmertEncoder(
        HelmertHandleUnknown handleUnknown = HelmertHandleUnknown.UseZeros,
        bool reversed = false,
        int[]? columnIndices = null)
        : base(columnIndices)
    {
        _handleUnknown = handleUnknown;
        _reversed = reversed;
    }

    /// <summary>
    /// Fits the encoder by learning categories and building contrast matrices.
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

            // Build the contrast matrix (one zero column when there are fewer than two levels)
            int k = sortedCategories.Length;
            _contrastMatrices[col] = CategoryValueMap<T>.Owned(
                k > 1 ? (_reversed ? BuildReversedHelmertMatrix(k) : BuildHelmertMatrix(k)) : new Tensor<T>(new[] { k, 1 }));
        }

        // Calculate total output features
        _nOutputFeatures = 0;
        var processSet = new HashSet<int>(columnsToProcess);

        for (int col = 0; col < _nInputFeatures; col++)
        {
            if (processSet.Contains(col))
            {
                int nCategories = _categories[col].Length;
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
    /// Standard Helmert contrast matrix: compares each level to the mean of subsequent levels.
    /// Contrast col gives level col the weight nSubsequent / (nSubsequent + 1), each later level
    /// -1 / (nSubsequent + 1) and earlier levels 0, where nSubsequent = k - col - 1.
    /// </summary>
    private static Tensor<T> BuildHelmertMatrix(int k) =>
        PreprocessingTensorOps.RationalMatrix<T>(k, k - 1,
            (row, col) => row < col ? 0 : row == col ? k - col - 1 : -1,
            col => k - col);

    /// <summary>
    /// Reversed Helmert contrast matrix: compares each level to the mean of previous levels.
    /// Contrast col gives levels 0..col the weight -1 / (nPrevious + 1), level col + 1 the weight
    /// nPrevious / (nPrevious + 1) and later levels 0, where nPrevious = col + 1.
    /// </summary>
    private static Tensor<T> BuildReversedHelmertMatrix(int k) =>
        PreprocessingTensorOps.RationalMatrix<T>(k, k - 1,
            (row, col) => row < col + 1 ? -1 : row == col + 1 ? col + 1 : 0,
            col => col + 2);

    /// <summary>
    /// Transforms the data using Helmert coding.
    /// </summary>
    protected override Matrix<T> TransformCore(Matrix<T> data)
    {
        if (_categories is null || _contrastMatrices is null)
        {
            throw new InvalidOperationException("HelmertEncoder has not been fitted.");
        }

        var engine = Engine;
        int numRows = data.Rows;
        if (numRows == 0 || _nOutputFeatures == 0)
        {
            return new Matrix<T>(numRows, _nOutputFeatures);
        }

        if (engine.GetType() == typeof(CpuEngine) && !GraphMode.IsActive && GradientTape<T>.Current is null)
        {
            if (typeof(T) == typeof(double))
            {
                return TransformCoreDouble(data, _categories, _contrastMatrices, GetColumnsToProcess(_nInputFeatures), _nInputFeatures, _nOutputFeatures, _handleUnknown);
            }
            if (typeof(T) == typeof(float))
            {
                return TransformCoreFloat(data, _categories, _contrastMatrices, GetColumnsToProcess(_nInputFeatures), _nInputFeatures, _nOutputFeatures, _handleUnknown);
            }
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
                _handleUnknown == HelmertHandleUnknown.Error, j));
        }

        if (blocks.Count == 0)
            return new Matrix<T>(numRows, 0);
        return engine.TensorConcatenate(blocks.ToArray(), 1).ToMatrix();
    }

    private static Matrix<T> TransformCoreDouble(
        Matrix<T> data,
        Dictionary<int, Tensor<T>> categories,
        Dictionary<int, Tensor<T>> contrastMatrices,
        int[] selectedCols,
        int nIn,
        int nOut,
        HelmertHandleUnknown handleUnknown)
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
                if (c < nIn) encoded[c] = true;
            }

            ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(data.AsSpan()));
            ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));

            int outCol = 0;
            for (int col = 0; col < nIn; col++)
            {
                if (!encoded[col])
                {
                    for (int r = 0; r < rows; r++)
                    {
                        Unsafe.Add(ref dst, r * nOut + outCol) = Unsafe.Add(ref src, r * inCols + col);
                    }
                    outCol += 1;
                    continue;
                }

                var catT = categories[col];
                var matT = contrastMatrices[col];
                int nCat = catT.Length;
                int width = matT.Shape[1];
                ref double cats = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(catT.AsSpan()));
                ref double mat = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(matT.AsSpan()));

                for (int r = 0; r < rows; r++)
                {
                    double v = Unsafe.Add(ref src, r * inCols + col);
                    int idx = BinarySearchDouble(ref cats, nCat, v);
                    if (idx < 0)
                    {
                        if (handleUnknown == HelmertHandleUnknown.Error)
                        {
                            throw new ArgumentException($"Unknown category value: {v} in column {col}");
                        }
                        continue;
                    }

                    int matRow = idx * width;
                    int dstBase = r * nOut + outCol;
                    for (int w = 0; w < width; w++)
                    {
                        Unsafe.Add(ref dst, dstBase + w) = Unsafe.Add(ref mat, matRow + w);
                    }
                }

                outCol += width;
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
        Dictionary<int, Tensor<T>> categories,
        Dictionary<int, Tensor<T>> contrastMatrices,
        int[] selectedCols,
        int nIn,
        int nOut,
        HelmertHandleUnknown handleUnknown)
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
                if (c < nIn) encoded[c] = true;
            }

            ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(data.AsSpan()));
            ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));

            int outCol = 0;
            for (int col = 0; col < nIn; col++)
            {
                if (!encoded[col])
                {
                    for (int r = 0; r < rows; r++)
                    {
                        Unsafe.Add(ref dst, r * nOut + outCol) = Unsafe.Add(ref src, r * inCols + col);
                    }
                    outCol += 1;
                    continue;
                }

                var catT = categories[col];
                var matT = contrastMatrices[col];
                int nCat = catT.Length;
                int width = matT.Shape[1];
                ref float cats = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(catT.AsSpan()));
                ref float mat = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(matT.AsSpan()));

                for (int r = 0; r < rows; r++)
                {
                    float v = Unsafe.Add(ref src, r * inCols + col);
                    int idx = BinarySearchFloat(ref cats, nCat, v);
                    if (idx < 0)
                    {
                        if (handleUnknown == HelmertHandleUnknown.Error)
                        {
                            throw new ArgumentException($"Unknown category value: {v} in column {col}");
                        }
                        continue;
                    }

                    int matRow = idx * width;
                    int dstBase = r * nOut + outCol;
                    for (int w = 0; w < width; w++)
                    {
                        Unsafe.Add(ref dst, dstBase + w) = Unsafe.Add(ref mat, matRow + w);
                    }
                }

                outCol += width;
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
    /// Inverse transformation is not supported.
    /// </summary>
    protected override Matrix<T> InverseTransformCore(Matrix<T> data)
    {
        throw new NotSupportedException("HelmertEncoder does not support inverse transformation.");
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
                string suffix = _reversed ? "rev_helmert" : "helmert";

                for (int c = 0; c < nCols; c++)
                {
                    names.Add($"{baseName}_{suffix}_{c}");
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
/// Specifies how to handle unknown categories in HelmertEncoder.
/// </summary>
public enum HelmertHandleUnknown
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
