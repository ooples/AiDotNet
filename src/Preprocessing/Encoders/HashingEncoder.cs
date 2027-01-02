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
/// Encodes categorical features using feature hashing (hashing trick).
/// </summary>
/// <remarks>
/// <para>
/// HashingEncoder uses a hash function to map categories to a fixed number of columns.
/// This is useful for high-cardinality categorical features where one-hot encoding
/// would create too many columns.
/// </para>
/// <para>
/// Unlike other encoders, HashingEncoder doesn't need to store the category mappings,
/// making it memory-efficient and able to handle previously unseen categories.
/// </para>
/// <para><b>For Beginners:</b> Instead of creating one column per category:
/// - Hash encoding creates a fixed number of columns (e.g., 8)
/// - Each category is hashed to one of these columns
/// - Multiple categories may share the same column (collision)
///
/// Pros: Fixed memory, handles new categories, fast
/// Cons: Information loss from collisions, not reversible
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type for calculations (e.g., float, double).</typeparam>
[ComponentType(ComponentType.Encoder)]
[PipelineStage(PipelineStage.Preprocessing)]
public class HashingEncoder<T> : TransformerBase<T, Matrix<T>, Matrix<T>>
{
    private readonly int _nComponents;
    private readonly bool _alternateSign;

    private int _nInputFeatures;
    private int _nOutputFeatures;
    private List<int>? _featureIndicesStart;

    // The column selection captured at fit. ColumnIndices is a caller-owned array, so an element changed after
    // fit must not turn a one-cell pass-through block into an _nComponents-wide hash block (or back).
    private bool[]? _fittedSelection;

    /// <summary>
    /// Gets the number of hash components (output features per encoded column).
    /// </summary>
    public int NComponents => _nComponents;

    /// <summary>
    /// Gets whether alternate signs are used for hash collisions.
    /// </summary>
    public bool AlternateSign => _alternateSign;

    /// <summary>
    /// Gets whether this transformer supports inverse transformation.
    /// </summary>
    public override bool SupportsInverseTransform => false;

    /// <summary>
    /// Creates a new instance of <see cref="HashingEncoder{T}"/>.
    /// </summary>
    /// <param name="nComponents">Number of output features per encoded column. Defaults to 8.</param>
    /// <param name="alternateSign">If true, use alternate signs to reduce collision bias. Defaults to true.</param>
    /// <param name="columnIndices">The column indices to encode, or null for all columns.</param>
    public HashingEncoder(
        int nComponents = 8,
        bool alternateSign = true,
        int[]? columnIndices = null)
        : base(columnIndices)
    {
        if (nComponents < 1)
        {
            throw new ArgumentException("Number of components must be at least 1.", nameof(nComponents));
        }

        _nComponents = nComponents;
        _alternateSign = alternateSign;
    }

    /// <summary>
    /// Computes the output feature structure.
    /// </summary>
    /// <param name="data">The training data matrix.</param>
    protected override void FitCore(Matrix<T> data)
    {
        _nInputFeatures = data.Columns;
        var columnsToProcess = GetColumnsToProcess(_nInputFeatures);
        var processSet = new HashSet<int>(columnsToProcess);
        _fittedSelection = new bool[_nInputFeatures];
        foreach (int c in columnsToProcess)
        {
            if (c >= 0 && c < _nInputFeatures) _fittedSelection[c] = true;
        }

        _featureIndicesStart = new List<int>();
        int currentOutputIndex = 0;

        for (int col = 0; col < _nInputFeatures; col++)
        {
            _featureIndicesStart.Add(currentOutputIndex);

            if (processSet.Contains(col))
            {
                currentOutputIndex += _nComponents;
            }
            else
            {
                currentOutputIndex += 1; // Pass-through
            }
        }

        _nOutputFeatures = currentOutputIndex;
    }

    /// <summary>
    /// Transforms the data using feature hashing.
    /// </summary>
    /// <param name="data">The data to transform.</param>
    /// <returns>The hash-encoded data.</returns>
    protected override Matrix<T> TransformCore(Matrix<T> data)
    {
        if (_featureIndicesStart is null)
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

        int numRows = data.Rows;
        int numCols = data.Columns;
        int outCols = _nOutputFeatures;
        var result = new Matrix<T>(numRows, outCols);
        GetColumnsToProcess(numCols); // validates the selection against this input; the layout uses the fitted one

        var dataValues = ConversionsHelper.ToDoubles<T>(data.AsSpan());
        var hashedBuckets = new double[numRows * outCols];

        for (int i = 0; i < numRows; i++)
        {
            int rowSrc = i * numCols;
            int rowDst = i * outCols;
            for (int col = 0; col < numCols; col++)
            {
                if (IsFittedSelection(col) == false)
                {
                    continue;
                }

                int outputStart = _featureIndicesStart[col];
                double value = dataValues[rowSrc + col];

                // Hash the value
                int hash = ComputeHash(col, value);
                int bucket = Math.Abs(hash) % _nComponents;

                // Determine sign (for alternate sign mode)
                double sign = 1.0;
                if (_alternateSign)
                {
                    sign = (hash >= 0) ? 1.0 : -1.0;
                }

                hashedBuckets[rowDst + outputStart + bucket] += sign;
            }
        }

        ConversionsHelper.FromDoubles<T>(hashedBuckets, result.AsWritableSpan());

        var dataSpan = data.AsSpan();
        var resultSpan = result.AsWritableSpan();
        for (int col = 0; col < numCols; col++)
        {
            if (IsFittedSelection(col))
            {
                continue;
            }

            int outputStart = _featureIndicesStart[col];
            for (int i = 0; i < numRows; i++)
            {
                resultSpan[i * outCols + outputStart] = dataSpan[i * numCols + col];
            }
        }

        return result;
    }

    private Matrix<T> TransformCoreDouble(Matrix<T> data)
    {
        var starts = _featureIndicesStart ?? throw new InvalidOperationException("Encoder has not been fitted.");
        int numRows = data.Rows;
        int numCols = data.Columns;
        int outCols = _nOutputFeatures;
        var result = new Matrix<T>(numRows, outCols);
        if (numRows == 0 || numCols == 0) return result;

        GetColumnsToProcess(numCols); // validates the selection against this input; the layout uses the fitted one
        bool[] isProcessed = new bool[numCols];
        int[] startArr = new int[numCols];
        for (int col = 0; col < numCols; col++)
        {
            isProcessed[col] = IsFittedSelection(col);
            startArr[col] = starts[col];
        }

        ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(data.AsSpan()));
        ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
        int nComponents = _nComponents;
        bool altSign = _alternateSign;

        for (int i = 0; i < numRows; i++)
        {
            int rowSrc = i * numCols;
            int rowDst = i * outCols;
            for (int col = 0; col < numCols; col++)
            {
                int outputStart = startArr[col];
                double value = Unsafe.Add(ref src, rowSrc + col);

                if (!isProcessed[col])
                {
                    Unsafe.Add(ref dst, rowDst + outputStart) = value;
                    continue;
                }

                int hash = ComputeHash(col, value);
                int bucket = Math.Abs(hash) % nComponents;
                double sign = altSign ? ((hash >= 0) ? 1.0 : -1.0) : 1.0;
                Unsafe.Add(ref dst, rowDst + outputStart + bucket) += sign;
            }
        }

        return result;
    }

    private Matrix<T> TransformCoreFloat(Matrix<T> data)
    {
        var starts = _featureIndicesStart ?? throw new InvalidOperationException("Encoder has not been fitted.");
        int numRows = data.Rows;
        int numCols = data.Columns;
        int outCols = _nOutputFeatures;
        var result = new Matrix<T>(numRows, outCols);
        if (numRows == 0 || numCols == 0) return result;

        GetColumnsToProcess(numCols); // validates the selection against this input; the layout uses the fitted one
        bool[] isProcessed = new bool[numCols];
        int[] startArr = new int[numCols];
        for (int col = 0; col < numCols; col++)
        {
            isProcessed[col] = IsFittedSelection(col);
            startArr[col] = starts[col];
        }

        ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(data.AsSpan()));
        ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
        int nComponents = _nComponents;
        bool altSign = _alternateSign;

        for (int i = 0; i < numRows; i++)
        {
            int rowSrc = i * numCols;
            int rowDst = i * outCols;
            for (int col = 0; col < numCols; col++)
            {
                int outputStart = startArr[col];
                float value = Unsafe.Add(ref src, rowSrc + col);

                if (!isProcessed[col])
                {
                    Unsafe.Add(ref dst, rowDst + outputStart) = value;
                    continue;
                }

                int hash = ComputeHash(col, (double)value);
                int bucket = Math.Abs(hash) % nComponents;
                float sign = altSign ? ((hash >= 0) ? 1.0f : -1.0f) : 1.0f;
                Unsafe.Add(ref dst, rowDst + outputStart + bucket) += sign;
            }
        }

        return result;
    }

    private int ComputeHash(int columnIndex, double value)
    {
        // Combine column index and value using MurmurHash3 finalizer for uniform distribution.
        // The original multiply-add hash (17*31+x) never overflows for typical positive double
        // hash codes (~1 billion), so the sign bit is never set, making alternateSign ineffective.
        // IMPORTANT: Must use logical (unsigned) right shift, not arithmetic right shift.
        // Arithmetic right shift (>>) sign-extends, corrupting the bit mixing and causing bias.
        unchecked
        {
            int h = value.GetHashCode();
            // Mix column index using golden ratio constant for better separation
            h ^= columnIndex * (int)0x9e3779b9;
            // MurmurHash3 32-bit finalizer (logical right shift via uint cast)
            h ^= (int)((uint)h >> 16);
            h *= (int)0x85ebca6b;
            h ^= (int)((uint)h >> 13);
            h *= (int)0xc2b2ae35;
            h ^= (int)((uint)h >> 16);
            return h;
        }
    }

    /// <summary>
    /// Inverse transformation is not supported for hash encoding.
    /// </summary>
    private bool IsFittedSelection(int col)
    {
        var mask = _fittedSelection;
        return mask is not null && col >= 0 && col < mask.Length && mask[col];
    }

    protected override Matrix<T> InverseTransformCore(Matrix<T> data)
    {
        throw new NotSupportedException("HashingEncoder does not support inverse transformation.");
    }

    /// <summary>
    /// Gets the output feature names after transformation.
    /// </summary>
    public override string[] GetFeatureNamesOut(string[]? inputFeatureNames = null)
    {
        if (_featureIndicesStart is null)
        {
            return Array.Empty<string>();
        }

        var names = new List<string>();

        for (int col = 0; col < _nInputFeatures; col++)
        {
            string baseName = inputFeatureNames is not null && col < inputFeatureNames.Length
                ? inputFeatureNames[col]
                : $"x{col}";

            if (!IsFittedSelection(col))
            {
                names.Add(baseName);
                continue;
            }

            for (int h = 0; h < _nComponents; h++)
            {
                names.Add($"{baseName}_hash{h}");
            }
        }

        return names.ToArray();
    }
}
