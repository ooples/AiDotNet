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
/// Scales each feature by its maximum absolute value.
/// </summary>
/// <remarks>
/// <para>
/// Max absolute scaling transforms each feature by dividing by its maximum absolute value,
/// resulting in features with values in the range [-1, 1]. This scaler does not shift or center
/// the data, so it preserves sparsity.
/// </para>
/// <para><b>For Beginners:</b> This scaler divides each feature by its largest absolute value:
/// - The largest value (positive or negative) becomes 1 or -1
/// - All other values are proportionally scaled
/// - Zero values remain zero (preserves sparsity)
///
/// This is useful when:
/// - You have sparse data and want to preserve zeros
/// - You don't want to center your data
/// - You want values bounded between -1 and 1
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type for calculations (e.g., float, double).</typeparam>
[ComponentType(ComponentType.Scaler)]
[PipelineStage(PipelineStage.Preprocessing)]
public class MaxAbsScaler<T> : TransformerBase<T, Matrix<T>, Matrix<T>>
{
    [JsonProperty]
    [AiDotNet.Attributes.FittedParameter]
    private Vector<T>? _maxAbs;

    /// <summary>
    /// Gets the maximum absolute value of each feature computed during fitting.
    /// </summary>
    [JsonIgnore]
    public Vector<T>? MaxAbsolute => _maxAbs;

    /// <summary>
    /// Gets whether this transformer supports inverse transformation.
    /// </summary>
    public override bool SupportsInverseTransform => true;

    /// <summary>
    /// Creates a new instance of <see cref="MaxAbsScaler{T}"/>.
    /// </summary>
    /// <param name="columnIndices">The column indices to scale, or null for all columns.</param>
    public MaxAbsScaler(int[]? columnIndices = null)
        : base(columnIndices)
    {
    }

    /// <summary>
    /// Computes the maximum absolute value of each feature from the training data.
    /// </summary>
    /// <param name="data">The training data matrix where each column is a feature.</param>
    protected override void FitCore(Matrix<T> data)
    {
        int numColumns = data.Columns;
        // Explicit column indices are validated even for empty input, as before the fast-path dispatch.
        if (ColumnIndices is { Length: > 0 }) _ = GetColumnsToProcess(numColumns);
        if (data.Rows == 0 || numColumns == 0)
        {
            _maxAbs = ScalerTensorOps.FilledVector(numColumns, NumOps.One);
            return;
        }

        if (Engine.GetType() == typeof(CpuEngine) && !GraphMode.IsActive && GradientTape<T>.Current is null)
        {
            int[]? selectedCols = ColumnIndices is null ? null : GetColumnsToProcess(numColumns);
            if (typeof(T) == typeof(double))
            {
                FitCoreDouble(data, selectedCols);
                return;
            }
            if (typeof(T) == typeof(float))
            {
                FitCoreFloat(data, selectedCols);
                return;
            }
        }

        var mask = ScalerTensorOps.ColumnMask<T>(numColumns, GetColumnsToProcess(numColumns));

        // scikit-learn: max_abs_ = nanmax(|X|), and scale_ treats a zero (or sub-10-eps) maximum as 1.
        var maxAbs = ScalerTensorOps.NanColumnMax(Engine.TensorAbs(Tensor<T>.FromMatrix(data)));
        _maxAbs = ScalerTensorOps.MaskedParameters(mask, ScalerTensorOps.HandleZerosInScale(maxAbs), NumOps.One);
    }

    /// <summary>
    /// Transforms the data by applying max absolute scaling.
    /// </summary>
    /// <param name="data">The data to transform.</param>
    /// <returns>The scaled data.</returns>
    protected override Matrix<T> TransformCore(Matrix<T> data)
    {
        if (_maxAbs is null)
        {
            throw new InvalidOperationException("Scaler has not been fitted.");
        }

        if (Engine.GetType() == typeof(CpuEngine) && !GraphMode.IsActive && GradientTape<T>.Current is null)
        {
            if (typeof(T) == typeof(double))
            {
                return TransformCoreDouble(data, _maxAbs, inverse: false);
            }
            if (typeof(T) == typeof(float))
            {
                return TransformCoreFloat(data, _maxAbs, inverse: false);
            }
        }

        // Unprocessed columns have scale 1, so x / 1 leaves them exactly unchanged.
        return ScalerTensorOps.ShiftThenScale(data, ScalerTensorOps.FilledVector(_maxAbs.Length, NumOps.Zero), _maxAbs);
    }

    /// <summary>
    /// Reverses the max absolute scaling transformation.
    /// </summary>
    /// <param name="data">The scaled data.</param>
    /// <returns>The original-scale data.</returns>
    protected override Matrix<T> InverseTransformCore(Matrix<T> data)
    {
        if (_maxAbs is null)
        {
            throw new InvalidOperationException("Scaler has not been fitted.");
        }

        if (Engine.GetType() == typeof(CpuEngine) && !GraphMode.IsActive && GradientTape<T>.Current is null)
        {
            if (typeof(T) == typeof(double))
            {
                return TransformCoreDouble(data, _maxAbs, inverse: true);
            }
            if (typeof(T) == typeof(float))
            {
                return TransformCoreFloat(data, _maxAbs, inverse: true);
            }
        }

        return ScalerTensorOps.ScaleThenShift(data, _maxAbs, ScalerTensorOps.FilledVector(_maxAbs.Length, NumOps.Zero));
    }

    private void FitCoreDouble(Matrix<T> data, int[]? selectedCols)
    {
        int rows = data.Rows;
        int cols = data.Columns;
        var maxVec = new Vector<T>(cols);
        ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(maxVec.AsWritableSpan()));
        double thresh = 10.0 * ScalerTensorOps.Float64Epsilon;
        ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(data.AsSpan()));

        if (selectedCols is null || PreprocessingFastPath.CoversAllColumns(selectedCols, cols))
        {
            for (int c = 0; c < cols; c++) Unsafe.Add(ref dst, c) = double.MinValue;

            int vecSize = SNVectorD.Count;
            int simdEnd = cols - (cols % vecSize);

            for (int r = 0; r < rows; r++)
            {
                int rowOff = r * cols;
                int c = 0;
                for (; c < simdEnd; c += vecSize)
                {
                    var vVec = Unsafe.ReadUnaligned<SNVectorD>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref src, rowOff + c)));
                    var absVec = SNVector.Abs(vVec);
                    var curVec = Unsafe.ReadUnaligned<SNVectorD>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref dst, c)));
                    var gtMask = SNVector.GreaterThan(absVec, curVec);
                    Unsafe.WriteUnaligned(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref dst, c)), SNVector.ConditionalSelect(gtMask, absVec, curVec));
                }
                for (; c < cols; c++)
                {
                    double v = Math.Abs(Unsafe.Add(ref src, rowOff + c));
                    if (!double.IsNaN(v) && v > Unsafe.Add(ref dst, c))
                    {
                        Unsafe.Add(ref dst, c) = v;
                    }
                }
            }

            for (int c = 0; c < cols; c++)
            {
                if (Unsafe.Add(ref dst, c) < thresh)
                {
                    Unsafe.Add(ref dst, c) = 1.0;
                }
            }
        }
        else
        {
            bool[] selected = ArrayPool<bool>.Shared.Rent(cols);
            try
            {
                Array.Clear(selected, 0, cols);
                for (int c = 0; c < cols; c++) Unsafe.Add(ref dst, c) = 1.0;
                for (int i = 0; i < selectedCols.Length; i++)
                {
                    int col = selectedCols[i];
                    selected[col] = true;
                    Unsafe.Add(ref dst, col) = double.MinValue;
                }

                for (int r = 0; r < rows; r++)
                {
                    int rowOff = r * cols;
                    for (int c = 0; c < cols; c++)
                    {
                        if (!selected[c]) continue;
                        double v = Math.Abs(Unsafe.Add(ref src, rowOff + c));
                        if (!double.IsNaN(v) && v > Unsafe.Add(ref dst, c))
                        {
                            Unsafe.Add(ref dst, c) = v;
                        }
                    }
                }

                for (int c = 0; c < cols; c++)
                {
                    if (selected[c] && Unsafe.Add(ref dst, c) < thresh)
                    {
                        Unsafe.Add(ref dst, c) = 1.0;
                    }
                }
            }
            finally
            {
                ArrayPool<bool>.Shared.Return(selected);
            }
        }

        _maxAbs = maxVec;
    }

    private void FitCoreFloat(Matrix<T> data, int[]? selectedCols)
    {
        int rows = data.Rows;
        int cols = data.Columns;
        var maxVec = new Vector<T>(cols);
        ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(maxVec.AsWritableSpan()));
        float thresh = (float)(10.0 * ScalerTensorOps.MachineEpsilon<float>());
        ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(data.AsSpan()));

        if (selectedCols is null || PreprocessingFastPath.CoversAllColumns(selectedCols, cols))
        {
            for (int c = 0; c < cols; c++) Unsafe.Add(ref dst, c) = float.MinValue;

            int vecSize = SNVectorF.Count;
            int simdEnd = cols - (cols % vecSize);

            for (int r = 0; r < rows; r++)
            {
                int rowOff = r * cols;
                int c = 0;
                for (; c < simdEnd; c += vecSize)
                {
                    var vVec = Unsafe.ReadUnaligned<SNVectorF>(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref src, rowOff + c)));
                    var absVec = SNVector.Abs(vVec);
                    var curVec = Unsafe.ReadUnaligned<SNVectorF>(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref dst, c)));
                    var gtMask = SNVector.GreaterThan(absVec, curVec);
                    Unsafe.WriteUnaligned(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref dst, c)), SNVector.ConditionalSelect(gtMask, absVec, curVec));
                }
                for (; c < cols; c++)
                {
                    float v = Math.Abs(Unsafe.Add(ref src, rowOff + c));
                    if (!float.IsNaN(v) && v > Unsafe.Add(ref dst, c))
                    {
                        Unsafe.Add(ref dst, c) = v;
                    }
                }
            }

            for (int c = 0; c < cols; c++)
            {
                if (Unsafe.Add(ref dst, c) < thresh)
                {
                    Unsafe.Add(ref dst, c) = 1f;
                }
            }
        }
        else
        {
            bool[] selected = ArrayPool<bool>.Shared.Rent(cols);
            try
            {
                Array.Clear(selected, 0, cols);
                for (int c = 0; c < cols; c++) Unsafe.Add(ref dst, c) = 1f;
                for (int i = 0; i < selectedCols.Length; i++)
                {
                    int col = selectedCols[i];
                    selected[col] = true;
                    Unsafe.Add(ref dst, col) = float.MinValue;
                }

                for (int r = 0; r < rows; r++)
                {
                    int rowOff = r * cols;
                    for (int c = 0; c < cols; c++)
                    {
                        if (!selected[c]) continue;
                        float v = Math.Abs(Unsafe.Add(ref src, rowOff + c));
                        if (!float.IsNaN(v) && v > Unsafe.Add(ref dst, c))
                        {
                            Unsafe.Add(ref dst, c) = v;
                        }
                    }
                }

                for (int c = 0; c < cols; c++)
                {
                    if (selected[c] && Unsafe.Add(ref dst, c) < thresh)
                    {
                        Unsafe.Add(ref dst, c) = 1f;
                    }
                }
            }
            finally
            {
                ArrayPool<bool>.Shared.Return(selected);
            }
        }

        _maxAbs = maxVec;
    }

    private static Matrix<T> TransformCoreDouble(Matrix<T> data, Vector<T> maxAbs, bool inverse)
    {
        ScalerTensorOps.EnsureColumnCount(data, maxAbs.Length);
        int rows = data.Rows;
        int cols = data.Columns;
        var result = new Matrix<T>(rows, cols);
        if (rows == 0 || cols == 0) return result;

        ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(data.AsSpan()));
        ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
        ref double sRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(maxAbs.AsSpan()));

        int vecSize = SNVectorD.Count;
        int simdEnd = cols - (cols % vecSize);

        if (inverse)
        {
            for (int r = 0; r < rows; r++)
            {
                int rowOff = r * cols;
                int c = 0;
                for (; c < simdEnd; c += vecSize)
                {
                    var vVec = Unsafe.ReadUnaligned<SNVectorD>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref src, rowOff + c)));
                    var sVec = Unsafe.ReadUnaligned<SNVectorD>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref sRef, c)));
                    Unsafe.WriteUnaligned(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref dst, rowOff + c)), vVec * sVec);
                }
                for (; c < cols; c++)
                {
                    Unsafe.Add(ref dst, rowOff + c) = Unsafe.Add(ref src, rowOff + c) * Unsafe.Add(ref sRef, c);
                }
            }
        }
        else
        {
            for (int r = 0; r < rows; r++)
            {
                int rowOff = r * cols;
                int c = 0;
                for (; c < simdEnd; c += vecSize)
                {
                    var vVec = Unsafe.ReadUnaligned<SNVectorD>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref src, rowOff + c)));
                    var sVec = Unsafe.ReadUnaligned<SNVectorD>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref sRef, c)));
                    Unsafe.WriteUnaligned(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref dst, rowOff + c)), vVec / sVec);
                }
                for (; c < cols; c++)
                {
                    Unsafe.Add(ref dst, rowOff + c) = Unsafe.Add(ref src, rowOff + c) / Unsafe.Add(ref sRef, c);
                }
            }
        }

        return result;
    }

    private static Matrix<T> TransformCoreFloat(Matrix<T> data, Vector<T> maxAbs, bool inverse)
    {
        ScalerTensorOps.EnsureColumnCount(data, maxAbs.Length);
        int rows = data.Rows;
        int cols = data.Columns;
        var result = new Matrix<T>(rows, cols);
        if (rows == 0 || cols == 0) return result;

        ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(data.AsSpan()));
        ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
        ref float sRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(maxAbs.AsSpan()));

        int vecSize = SNVectorF.Count;
        int simdEnd = cols - (cols % vecSize);

        if (inverse)
        {
            for (int r = 0; r < rows; r++)
            {
                int rowOff = r * cols;
                int c = 0;
                for (; c < simdEnd; c += vecSize)
                {
                    var vVec = Unsafe.ReadUnaligned<SNVectorF>(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref src, rowOff + c)));
                    var sVec = Unsafe.ReadUnaligned<SNVectorF>(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref sRef, c)));
                    Unsafe.WriteUnaligned(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref dst, rowOff + c)), vVec * sVec);
                }
                for (; c < cols; c++)
                {
                    Unsafe.Add(ref dst, rowOff + c) = Unsafe.Add(ref src, rowOff + c) * Unsafe.Add(ref sRef, c);
                }
            }
        }
        else
        {
            for (int r = 0; r < rows; r++)
            {
                int rowOff = r * cols;
                int c = 0;
                for (; c < simdEnd; c += vecSize)
                {
                    var vVec = Unsafe.ReadUnaligned<SNVectorF>(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref src, rowOff + c)));
                    var sVec = Unsafe.ReadUnaligned<SNVectorF>(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref sRef, c)));
                    Unsafe.WriteUnaligned(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref dst, rowOff + c)), vVec / sVec);
                }
                for (; c < cols; c++)
                {
                    Unsafe.Add(ref dst, rowOff + c) = Unsafe.Add(ref src, rowOff + c) / Unsafe.Add(ref sRef, c);
                }
            }
        }

        return result;
    }

    /// <summary>
    /// Gets the output feature names after transformation.
    /// </summary>
    /// <param name="inputFeatureNames">The input feature names.</param>
    /// <returns>The same feature names (MaxAbsScaler doesn't change number of features).</returns>
    public override string[] GetFeatureNamesOut(string[]? inputFeatureNames = null)
    {
        return inputFeatureNames ?? Array.Empty<string>();
    }
}
