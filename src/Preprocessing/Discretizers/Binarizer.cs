using System.Buffers;
using System.Runtime.CompilerServices;
using SysVector = System.Numerics.Vector;
using VecDouble = System.Numerics.Vector<double>;
using VecFloat = System.Numerics.Vector<float>;
using System.Runtime.InteropServices;
using AiDotNet.Helpers;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Enums;
using AiDotNet.Attributes;

namespace AiDotNet.Preprocessing.Discretizers;

/// <summary>
/// Binarizes features based on a threshold value.
/// </summary>
/// <remarks>
/// <para>
/// Binarization transforms continuous values to binary (0 or 1) based on a threshold.
/// Values greater than the threshold become 1, values less than or equal become 0.
/// </para>
/// <para><b>For Beginners:</b> This transformer converts any values to just 0s and 1s:
/// - If a value is above the threshold → 1
/// - If a value is at or below the threshold → 0
///
/// Example with threshold=5: [3, 6, 2, 8, 5] → [0, 1, 0, 1, 0]
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type for calculations (e.g., float, double).</typeparam>
[ComponentType(ComponentType.Encoder)]
[PipelineStage(PipelineStage.Preprocessing)]
public class Binarizer<T> : TransformerBase<T, Matrix<T>, Matrix<T>>
{
    private readonly T _threshold;

    /// <summary>
    /// Gets the threshold value used for binarization.
    /// </summary>
    public T Threshold => _threshold;

    /// <summary>
    /// Gets whether this transformer supports inverse transformation.
    /// </summary>
    /// <remarks>
    /// Binarization is a lossy transformation - the original values cannot be recovered.
    /// </remarks>
    public override bool SupportsInverseTransform => false;

    /// <summary>
    /// Creates a new instance of <see cref="Binarizer{T}"/> with a default threshold of 0.
    /// </summary>
    /// <param name="columnIndices">The column indices to binarize, or null for all columns.</param>
    public Binarizer(int[]? columnIndices = null)
        : this(0.0, columnIndices)
    {
    }

    /// <summary>
    /// Creates a new instance of <see cref="Binarizer{T}"/> with a custom threshold.
    /// </summary>
    /// <param name="threshold">The threshold value. Values greater than this become 1, others become 0.</param>
    /// <param name="columnIndices">The column indices to binarize, or null for all columns.</param>
    public Binarizer(double threshold, int[]? columnIndices = null)
        : base(columnIndices)
    {
        _threshold = NumOps.FromDouble(threshold);
    }

    /// <summary>
    /// Fits the binarizer to the training data.
    /// </summary>
    /// <param name="data">The training data matrix.</param>
    /// <remarks>
    /// Binarization is a stateless transformation - fitting does nothing except validate the data.
    /// </remarks>
    protected override void FitCore(Matrix<T> data)
    {
        // Binarizer is stateless - nothing to learn from data
        // The threshold is set at construction time
    }

    /// <summary>
    /// Transforms the data by applying threshold binarization.
    /// </summary>
    /// <param name="data">The data to transform.</param>
    /// <returns>The binarized data (0s and 1s).</returns>
    protected override Matrix<T> TransformCore(Matrix<T> data)
    {
        int numRows = data.Rows;
        int numColumns = data.Columns;
        // Explicit column indices are validated even for empty input, as before the fast-path dispatch.
        if (ColumnIndices is { Length: > 0 }) _ = GetColumnsToProcess(numColumns);
        if (numRows == 0 || numColumns == 0)
        {
            return new Matrix<T>(numRows, numColumns);
        }

        if (Engine.GetType() == typeof(CpuEngine) && !GraphMode.IsActive && GradientTape<T>.Current is null)
        {
            if (typeof(T) == typeof(double))
            {
                return TransformCoreDouble(data, NumOps.ToDouble(_threshold), GetColumnsToProcess(numColumns));
            }
            if (typeof(T) == typeof(float))
            {
                return TransformCoreFloat(data, (float)NumOps.ToDouble(_threshold), GetColumnsToProcess(numColumns));
            }
        }

        var processSet = new HashSet<int>(GetColumnsToProcess(numColumns));
        var columns = new List<Tensor<T>>(numColumns);

        for (int j = 0; j < numColumns; j++)
        {
            var column = PreprocessingTensorOps.Column(data, j);

            // Values > threshold -> 1, otherwise -> 0
            columns.Add(processSet.Contains(j) ? Engine.TensorGreaterThan(column, _threshold) : column);
        }

        return PreprocessingTensorOps.StackColumns(columns, numRows);
    }

    private static Matrix<T> TransformCoreDouble(Matrix<T> data, double threshold, int[] selectedCols)
    {
        int rows = data.Rows;
        int cols = data.Columns;
        var result = new Matrix<T>(rows, cols);
        bool allCols = PreprocessingFastPath.CoversAllColumns(selectedCols, cols);
        bool[]? selected = allCols ? null : ArrayPool<bool>.Shared.Rent(cols);
        try
        {
            if (selected is not null)
            {
                Array.Clear(selected, 0, cols);
                for (int i = 0; i < selectedCols.Length; i++) selected[selectedCols[i]] = true;
            }

            ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(data.AsSpan()));
            ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
            if (selected is null)
            {
                int total = rows * cols;
                int i = 0;
                if (SysVector.IsHardwareAccelerated && total >= VecDouble.Count)
                {
                    int vecCount = VecDouble.Count;
                    var vThresh = new VecDouble(threshold);
                    var vOne = VecDouble.One;
                    var vZero = VecDouble.Zero;
                    int limit = total - vecCount;
                    for (; i <= limit; i += vecCount)
                    {
                        var v = Unsafe.ReadUnaligned<VecDouble>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref src, i)));
                        var res = SysVector.ConditionalSelect(SysVector.GreaterThan(v, vThresh), vOne, vZero);
                        Unsafe.WriteUnaligned(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref dst, i)), res);
                    }
                }
                for (; i < total; i++)
                {
                    Unsafe.Add(ref dst, i) = Unsafe.Add(ref src, i) > threshold ? 1.0 : 0.0;
                }
            }
            else
            {
                for (int r = 0; r < rows; r++)
                {
                    int rowOff = r * cols;
                    for (int c = 0; c < cols; c++)
                    {
                        double v = Unsafe.Add(ref src, rowOff + c);
                        Unsafe.Add(ref dst, rowOff + c) = selected[c] ? (v > threshold ? 1.0 : 0.0) : v;
                    }
                }
            }
        }
        finally
        {
            if (selected is not null) ArrayPool<bool>.Shared.Return(selected);
        }
        return result;
    }

    private static Matrix<T> TransformCoreFloat(Matrix<T> data, float threshold, int[] selectedCols)
    {
        int rows = data.Rows;
        int cols = data.Columns;
        var result = new Matrix<T>(rows, cols);
        bool allCols = PreprocessingFastPath.CoversAllColumns(selectedCols, cols);
        bool[]? selected = allCols ? null : ArrayPool<bool>.Shared.Rent(cols);
        try
        {
            if (selected is not null)
            {
                Array.Clear(selected, 0, cols);
                for (int i = 0; i < selectedCols.Length; i++) selected[selectedCols[i]] = true;
            }

            ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(data.AsSpan()));
            ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
            if (selected is null)
            {
                int total = rows * cols;
                int i = 0;
                if (SysVector.IsHardwareAccelerated && total >= VecFloat.Count)
                {
                    int vecCount = VecFloat.Count;
                    var vThresh = new VecFloat(threshold);
                    var vOne = VecFloat.One;
                    var vZero = VecFloat.Zero;
                    int limit = total - vecCount;
                    for (; i <= limit; i += vecCount)
                    {
                        var v = Unsafe.ReadUnaligned<VecFloat>(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref src, i)));
                        var res = SysVector.ConditionalSelect(SysVector.GreaterThan(v, vThresh), vOne, vZero);
                        Unsafe.WriteUnaligned(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref dst, i)), res);
                    }
                }
                for (; i < total; i++)
                {
                    Unsafe.Add(ref dst, i) = Unsafe.Add(ref src, i) > threshold ? 1f : 0f;
                }
            }
            else
            {
                for (int r = 0; r < rows; r++)
                {
                    int rowOff = r * cols;
                    for (int c = 0; c < cols; c++)
                    {
                        float v = Unsafe.Add(ref src, rowOff + c);
                        Unsafe.Add(ref dst, rowOff + c) = selected[c] ? (v > threshold ? 1f : 0f) : v;
                    }
                }
            }
        }
        finally
        {
            if (selected is not null) ArrayPool<bool>.Shared.Return(selected);
        }
        return result;
    }

    /// <summary>
    /// Inverse transformation is not supported for binarization.
    /// </summary>
    /// <param name="data">The binarized data.</param>
    /// <returns>Never returns - always throws.</returns>
    /// <exception cref="NotSupportedException">Always thrown because binarization is lossy.</exception>
    protected override Matrix<T> InverseTransformCore(Matrix<T> data)
    {
        throw new NotSupportedException(
            "Binarizer does not support inverse transformation. " +
            "Binarization is a lossy transformation - the original values cannot be recovered.");
    }

    /// <summary>
    /// Gets the output feature names after transformation.
    /// </summary>
    /// <param name="inputFeatureNames">The input feature names.</param>
    /// <returns>The same feature names (Binarizer doesn't change number of features).</returns>
    public override string[] GetFeatureNamesOut(string[]? inputFeatureNames = null)
    {
        return inputFeatureNames ?? Array.Empty<string>();
    }
}
