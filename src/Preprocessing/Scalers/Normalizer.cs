using System.Buffers;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using SNVector = System.Numerics.Vector;
using SNVectorD = System.Numerics.Vector<double>;
using SNVectorF = System.Numerics.Vector<float>;
using AiDotNet.Helpers;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.LinearAlgebra;
using Newtonsoft.Json;
using AiDotNet.Enums;
using AiDotNet.Attributes;

namespace AiDotNet.Preprocessing.Scalers;

/// <summary>
/// Specifies the norm to use for sample normalization.
/// </summary>
public enum NormType
{
    /// <summary>
    /// L1 norm (Manhattan distance) - sum of absolute values.
    /// </summary>
    L1,

    /// <summary>
    /// L2 norm (Euclidean distance) - square root of sum of squares.
    /// </summary>
    L2,

    /// <summary>
    /// Max norm (Chebyshev distance) - maximum absolute value.
    /// </summary>
    Max
}

/// <summary>
/// Normalizes samples (rows) individually to unit norm (L1, L2, or Max).
/// </summary>
/// <remarks>
/// <para>
/// Unlike scalers that operate on columns (features), this normalizer operates on rows (samples).
/// Each sample is scaled to have a unit norm (length of 1) in the specified norm type.
/// This is useful when the magnitude of samples varies but their direction matters.
/// </para>
/// <para><b>For Beginners:</b> This normalizer scales each row so its "length" equals 1:
/// - L1 norm: The sum of absolute values equals 1
/// - L2 norm: The Euclidean length (sqrt of sum of squares) equals 1
/// - Max norm: The maximum absolute value equals 1
///
/// Example with L2 norm: [3, 4] has length 5, so it becomes [0.6, 0.8] (length = 1)
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type for calculations (e.g., float, double).</typeparam>
[ComponentType(ComponentType.Scaler)]
[PipelineStage(PipelineStage.Preprocessing)]
public class Normalizer<T> : TransformerBase<T, Matrix<T>, Matrix<T>>
{
    [JsonProperty]
    private readonly NormType _normType;

    /// <summary>
    /// Gets the norm type used for normalization.
    /// </summary>
    [JsonIgnore]
    public NormType NormType => _normType;

    /// <summary>
    /// Gets whether this transformer supports inverse transformation.
    /// </summary>
    /// <remarks>
    /// Inverse transform is not supported because the original row norms are not stored.
    /// </remarks>
    public override bool SupportsInverseTransform => false;

    /// <summary>
    /// Creates a new instance of <see cref="Normalizer{T}"/>.
    /// </summary>
    /// <param name="normType">The type of norm to use (L1, L2, or Max). Defaults to L2.</param>
    /// <param name="columnIndices">The column indices to include in normalization, or null for all columns.</param>
    public Normalizer(NormType normType = NormType.L2, int[]? columnIndices = null)
        : base(columnIndices)
    {
        _normType = normType;
    }

    /// <summary>
    /// Fits the normalizer to the training data.
    /// </summary>
    /// <param name="data">The training data matrix.</param>
    /// <remarks>
    /// Normalizer is stateless for transformation - fitting validates the data structure.
    /// </remarks>
    protected override void FitCore(Matrix<T> data)
    {
        // Normalizer is stateless - each row is normalized independently
        // No parameters need to be learned from training data
    }

    /// <summary>
    /// Transforms the data by normalizing each row to unit norm.
    /// </summary>
    /// <param name="data">The data to transform.</param>
    /// <returns>The normalized data where each row has unit norm.</returns>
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
            int[]? selectedCols = ColumnIndices is null ? null : GetColumnsToProcess(numColumns);
            if (typeof(T) == typeof(double))
            {
                return TransformCoreDouble(data, selectedCols, _normType);
            }
            if (typeof(T) == typeof(float))
            {
                return TransformCoreFloat(data, selectedCols, _normType);
            }
        }

        var mask = ScalerTensorOps.ColumnMask<T>(numColumns, GetColumnsToProcess(numColumns));

        // Row norms over the selected columns; like scikit-learn's normalize, a norm below 10 * eps is treated
        // as 1 so an all-zero row stays zero.
        var x = Tensor<T>.FromMatrix(data);
        // Half is normalized in float (see ScalerTensorOps.ReducesInFloat): the squares of entries past 256 and
        // row sums past 65504 overflow Half, which zeroed rows whose unit-norm values are representable.
        var normalized = ScalerTensorOps.ReducesInFloat<T>()
            ? NormalizeRows(x.Cast<float>(), mask.Cast<float>()).Cast<T>()
            : NormalizeRows(x, mask);
        return ScalerTensorOps.MergeColumns(mask, normalized, data);
    }

    /// <summary>
    /// Every row of <paramref name="x"/> ([n, p]) divided by its norm over the columns selected by the 0/1
    /// <paramref name="columnMask"/> ([p]).
    /// </summary>
    private Tensor<TW> NormalizeRows<TW>(Tensor<TW> x, Tensor<TW> columnMask)
    {
        var shape = x.Shape.ToArray();
        // Unselected entries are replaced by 0, not multiplied by it: NaN * 0 and Inf * 0 are NaN, which would
        // poison the norm of the selected columns.
        var selected = Engine.TensorWhere(ScalerTensorOps.BroadcastRow(columnMask, shape[0]), x, new Tensor<TW>(shape));
        // scikit-learn's _handle_zeros_in_scale with the eps of the data's dtype T, not of the wider TW
        var norm = ScalerTensorOps.HandleZerosInScale(
            CalculateRowNorms(selected), null, ScalerTensorOps.MachineEpsilon<T>());
        return Engine.TensorDivide(x, Engine.TensorBroadcastTo(norm, shape));
    }

    /// <summary>The <see cref="NormType"/> norm of every row of <paramref name="x"/>, as [n, 1].</summary>
    private Tensor<TW> CalculateRowNorms<TW>(Tensor<TW> x)
    {
        var axis = new[] { 1 };
        switch (_normType)
        {
            case NormType.L1:
                return Engine.ReduceSum(Engine.TensorAbs(x), axis, true);
            case NormType.L2:
                return Engine.TensorSqrt(Engine.ReduceSum(Engine.TensorSquare(x), axis, true));
            case NormType.Max:
                return Engine.ReduceMax(Engine.TensorAbs(x), axis, true);
            default:
                throw new ArgumentException($"Unknown norm type: {_normType}");
        }
    }

    private static Matrix<T> TransformCoreDouble(Matrix<T> data, int[]? selectedCols, NormType normType)
    {
        int rows = data.Rows;
        int cols = data.Columns;
        var result = new Matrix<T>(rows, cols);
        double thresh = 10.0 * ScalerTensorOps.Float64Epsilon;
        bool allCols = selectedCols is null || PreprocessingFastPath.CoversAllColumns(selectedCols, cols);

        ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(data.AsSpan()));
        ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));

        if (allCols)
        {
            int vecSize = SNVectorD.Count;
            int simdEnd = cols - (cols % vecSize);

            if (normType != NormType.L2 && normType != NormType.L1 && normType != NormType.Max)
            {
                throw new ArgumentException($"Unknown norm type: {normType}");
            }

            for (int r = 0; r < rows; r++)
            {
                int rowOff = r * cols;
                double norm = 0.0;
                if (normType == NormType.L2)
                {
                    var sumVec = SNVectorD.Zero;
                    int c = 0;
                    for (; c < simdEnd; c += vecSize)
                    {
                        var vVec = Unsafe.ReadUnaligned<SNVectorD>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref src, rowOff + c)));
                        sumVec += vVec * vVec;
                    }
                    double sumSq = 0.0;
                    for (int i = 0; i < vecSize; i++) sumSq += sumVec[i];
                    for (; c < cols; c++)
                    {
                        double v = Unsafe.Add(ref src, rowOff + c);
                        sumSq += v * v;
                    }
                    norm = Math.Sqrt(sumSq);
                }
                else if (normType == NormType.L1)
                {
                    var sumVec = SNVectorD.Zero;
                    int c = 0;
                    for (; c < simdEnd; c += vecSize)
                    {
                        var vVec = Unsafe.ReadUnaligned<SNVectorD>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref src, rowOff + c)));
                        sumVec += SNVector.Abs(vVec);
                    }
                    double sumAbs = 0.0;
                    for (int i = 0; i < vecSize; i++) sumAbs += sumVec[i];
                    for (; c < cols; c++)
                    {
                        sumAbs += Math.Abs(Unsafe.Add(ref src, rowOff + c));
                    }
                    norm = sumAbs;
                }
                else
                {
                    var maxVec = SNVectorD.Zero;
                    int c = 0;
                    for (; c < simdEnd; c += vecSize)
                    {
                        var absVec = SNVector.Abs(Unsafe.ReadUnaligned<SNVectorD>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref src, rowOff + c))));
                        var updateMask = SNVector.BitwiseOr(SNVector.GreaterThan(absVec, maxVec), SNVector.OnesComplement(SNVector.Equals(absVec, absVec)));
                        maxVec = SNVector.ConditionalSelect(updateMask, absVec, maxVec);
                    }
                    double maxAbs = 0.0;
                    for (int i = 0; i < vecSize; i++)
                    {
                        double lane = maxVec[i];
                        if (double.IsNaN(lane) || lane > maxAbs) maxAbs = lane;
                    }
                    for (; c < cols; c++)
                    {
                        double a = Math.Abs(Unsafe.Add(ref src, rowOff + c));
                        if (double.IsNaN(a) || a > maxAbs) maxAbs = a;
                    }
                    norm = maxAbs;
                }

                if (norm < thresh) norm = 1.0;

                if (norm == 1.0)
                {
                    Unsafe.CopyBlockUnaligned(
                        ref Unsafe.As<double, byte>(ref Unsafe.Add(ref dst, rowOff)),
                        ref Unsafe.As<double, byte>(ref Unsafe.Add(ref src, rowOff)),
                        (uint)(cols * sizeof(double)));
                }
                else
                {
                    var normVec = new SNVectorD(norm);
                    int c = 0;
                    for (; c < simdEnd; c += vecSize)
                    {
                        var vVec = Unsafe.ReadUnaligned<SNVectorD>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref src, rowOff + c)));
                        Unsafe.WriteUnaligned(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref dst, rowOff + c)), vVec / normVec);
                    }
                    for (; c < cols; c++)
                    {
                        Unsafe.Add(ref dst, rowOff + c) = Unsafe.Add(ref src, rowOff + c) / norm;
                    }
                }
            }

            return result;
        }

        bool[] selected = ArrayPool<bool>.Shared.Rent(cols);
        try
        {
            Array.Clear(selected, 0, cols);
            for (int i = 0; i < selectedCols!.Length; i++)
            {
                selected[selectedCols[i]] = true;
            }

            for (int r = 0; r < rows; r++)
            {
                int rowOff = r * cols;
                double norm = 0.0;
                if (normType == NormType.L2)
                {
                    double sumSq = 0.0;
                    for (int c = 0; c < cols; c++)
                    {
                        if (!selected[c]) continue;
                        double v = Unsafe.Add(ref src, rowOff + c);
                        sumSq += v * v;
                    }
                    norm = Math.Sqrt(sumSq);
                }
                else if (normType == NormType.L1)
                {
                    double sumAbs = 0.0;
                    for (int c = 0; c < cols; c++)
                    {
                        if (!selected[c]) continue;
                        sumAbs += Math.Abs(Unsafe.Add(ref src, rowOff + c));
                    }
                    norm = sumAbs;
                }
                else if (normType == NormType.Max)
                {
                    double maxAbs = 0.0;
                    for (int c = 0; c < cols; c++)
                    {
                        if (!selected[c]) continue;
                        double a = Math.Abs(Unsafe.Add(ref src, rowOff + c));
                        if (double.IsNaN(a) || a > maxAbs) maxAbs = a;
                    }
                    norm = maxAbs;
                }
                else
                {
                    throw new ArgumentException($"Unknown norm type: {normType}");
                }

                if (norm < thresh) norm = 1.0;

                for (int c = 0; c < cols; c++)
                {
                    double v = Unsafe.Add(ref src, rowOff + c);
                    Unsafe.Add(ref dst, rowOff + c) = selected[c] ? v / norm : v;
                }
            }
        }
        finally
        {
            ArrayPool<bool>.Shared.Return(selected);
        }

        return result;
    }

    private static Matrix<T> TransformCoreFloat(Matrix<T> data, int[]? selectedCols, NormType normType)
    {
        int rows = data.Rows;
        int cols = data.Columns;
        var result = new Matrix<T>(rows, cols);
        float thresh = (float)(10.0 * ScalerTensorOps.MachineEpsilon<float>());
        bool allCols = selectedCols is null || PreprocessingFastPath.CoversAllColumns(selectedCols, cols);

        ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(data.AsSpan()));
        ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));

        if (allCols)
        {
            int vecSize = SNVectorF.Count;
            int simdEnd = cols - (cols % vecSize);

            if (normType != NormType.L2 && normType != NormType.L1 && normType != NormType.Max)
            {
                throw new ArgumentException($"Unknown norm type: {normType}");
            }

            for (int r = 0; r < rows; r++)
            {
                int rowOff = r * cols;
                float norm = 0f;
                if (normType == NormType.L2)
                {
                    var sumVec = SNVectorF.Zero;
                    int c = 0;
                    for (; c < simdEnd; c += vecSize)
                    {
                        var vVec = Unsafe.ReadUnaligned<SNVectorF>(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref src, rowOff + c)));
                        sumVec += vVec * vVec;
                    }
                    float sumSq = 0f;
                    for (int i = 0; i < vecSize; i++) sumSq += sumVec[i];
                    for (; c < cols; c++)
                    {
                        float v = Unsafe.Add(ref src, rowOff + c);
                        sumSq += v * v;
                    }
                    norm = (float)Math.Sqrt(sumSq);
                }
                else if (normType == NormType.L1)
                {
                    var sumVec = SNVectorF.Zero;
                    int c = 0;
                    for (; c < simdEnd; c += vecSize)
                    {
                        var vVec = Unsafe.ReadUnaligned<SNVectorF>(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref src, rowOff + c)));
                        sumVec += SNVector.Abs(vVec);
                    }
                    float sumAbs = 0f;
                    for (int i = 0; i < vecSize; i++) sumAbs += sumVec[i];
                    for (; c < cols; c++)
                    {
                        sumAbs += Math.Abs(Unsafe.Add(ref src, rowOff + c));
                    }
                    norm = sumAbs;
                }
                else
                {
                    var maxVec = SNVectorF.Zero;
                    int c = 0;
                    for (; c < simdEnd; c += vecSize)
                    {
                        var absVec = SNVector.Abs(Unsafe.ReadUnaligned<SNVectorF>(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref src, rowOff + c))));
                        var updateMask = SNVector.BitwiseOr(SNVector.GreaterThan(absVec, maxVec), SNVector.OnesComplement(SNVector.Equals(absVec, absVec)));
                        maxVec = SNVector.ConditionalSelect(updateMask, absVec, maxVec);
                    }
                    float maxAbs = 0f;
                    for (int i = 0; i < vecSize; i++)
                    {
                        float lane = maxVec[i];
                        if (float.IsNaN(lane) || lane > maxAbs) maxAbs = lane;
                    }
                    for (; c < cols; c++)
                    {
                        float a = Math.Abs(Unsafe.Add(ref src, rowOff + c));
                        if (float.IsNaN(a) || a > maxAbs) maxAbs = a;
                    }
                    norm = maxAbs;
                }

                if (norm < thresh) norm = 1f;

                if (norm == 1f)
                {
                    Unsafe.CopyBlockUnaligned(
                        ref Unsafe.As<float, byte>(ref Unsafe.Add(ref dst, rowOff)),
                        ref Unsafe.As<float, byte>(ref Unsafe.Add(ref src, rowOff)),
                        (uint)(cols * sizeof(float)));
                }
                else
                {
                    var normVec = new SNVectorF(norm);
                    int c = 0;
                    for (; c < simdEnd; c += vecSize)
                    {
                        var vVec = Unsafe.ReadUnaligned<SNVectorF>(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref src, rowOff + c)));
                        Unsafe.WriteUnaligned(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref dst, rowOff + c)), vVec / normVec);
                    }
                    for (; c < cols; c++)
                    {
                        Unsafe.Add(ref dst, rowOff + c) = Unsafe.Add(ref src, rowOff + c) / norm;
                    }
                }
            }

            return result;
        }

        bool[] selected = ArrayPool<bool>.Shared.Rent(cols);
        try
        {
            Array.Clear(selected, 0, cols);
            for (int i = 0; i < selectedCols!.Length; i++)
            {
                selected[selectedCols[i]] = true;
            }

            for (int r = 0; r < rows; r++)
            {
                int rowOff = r * cols;
                float norm = 0f;
                if (normType == NormType.L2)
                {
                    float sumSq = 0f;
                    for (int c = 0; c < cols; c++)
                    {
                        if (!selected[c]) continue;
                        float v = Unsafe.Add(ref src, rowOff + c);
                        sumSq += v * v;
                    }
                    norm = (float)Math.Sqrt(sumSq);
                }
                else if (normType == NormType.L1)
                {
                    float sumAbs = 0f;
                    for (int c = 0; c < cols; c++)
                    {
                        if (!selected[c]) continue;
                        sumAbs += Math.Abs(Unsafe.Add(ref src, rowOff + c));
                    }
                    norm = sumAbs;
                }
                else if (normType == NormType.Max)
                {
                    float maxAbs = 0f;
                    for (int c = 0; c < cols; c++)
                    {
                        if (!selected[c]) continue;
                        float a = Math.Abs(Unsafe.Add(ref src, rowOff + c));
                        if (float.IsNaN(a) || a > maxAbs) maxAbs = a;
                    }
                    norm = maxAbs;
                }
                else
                {
                    throw new ArgumentException($"Unknown norm type: {normType}");
                }

                if (norm < thresh) norm = 1f;

                for (int c = 0; c < cols; c++)
                {
                    float v = Unsafe.Add(ref src, rowOff + c);
                    Unsafe.Add(ref dst, rowOff + c) = selected[c] ? v / norm : v;
                }
            }
        }
        finally
        {
            ArrayPool<bool>.Shared.Return(selected);
        }

        return result;
    }

    /// <summary>
    /// Inverse transformation is not supported for sample normalization.
    /// </summary>
    /// <param name="data">The normalized data.</param>
    /// <returns>Never returns - always throws.</returns>
    /// <exception cref="NotSupportedException">Always thrown because sample norms are not stored.</exception>
    protected override Matrix<T> InverseTransformCore(Matrix<T> data)
    {
        throw new NotSupportedException(
            "Normalizer does not support inverse transformation. " +
            "The original row norms are not stored during transformation.");
    }

    /// <summary>
    /// Gets the output feature names after transformation.
    /// </summary>
    /// <param name="inputFeatureNames">The input feature names.</param>
    /// <returns>The same feature names (Normalizer doesn't change number of features).</returns>
    public override string[] GetFeatureNamesOut(string[]? inputFeatureNames = null)
    {
        return inputFeatureNames ?? Array.Empty<string>();
    }
}
