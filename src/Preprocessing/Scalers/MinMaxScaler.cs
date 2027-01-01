using System.Buffers;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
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
/// Scales features to a given range, typically [0, 1].
/// </summary>
/// <remarks>
/// <para>
/// Min-max scaling transforms features by scaling each feature to a given range.
/// The default range is [0, 1]. The transformation is: X_scaled = (X - X_min) / (X_max - X_min) * (max - min) + min
/// </para>
/// <para><b>For Beginners:</b> This scaler squishes all your data into a specific range:
/// - The smallest value becomes the minimum of the range (default 0)
/// - The largest value becomes the maximum of the range (default 1)
/// - Everything else is proportionally scaled in between
///
/// This is useful when:
/// - Your algorithm requires data in a specific range
/// - You want to preserve the relationships between values
/// - You don't want outliers to heavily influence the scaling
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type for calculations (e.g., float, double).</typeparam>
[ComponentType(ComponentType.Scaler)]
[PipelineStage(PipelineStage.Preprocessing)]
public class MinMaxScaler<T> : TransformerBase<T, Matrix<T>, Matrix<T>>
{
    [JsonProperty]
    [AiDotNet.Attributes.FittedParameter]
    private Vector<T>? _dataMin;
    [JsonProperty]
    [AiDotNet.Attributes.FittedParameter]
    private Vector<T>? _dataMax;
    [JsonProperty]
    private readonly T _featureRangeMin;
    [JsonProperty]
    private readonly T _featureRangeMax;

    /// <summary>
    /// Gets the minimum value of each feature computed during fitting.
    /// </summary>
    [JsonIgnore]
    public Vector<T>? DataMin => _dataMin;

    /// <summary>
    /// Gets the maximum value of each feature computed during fitting.
    /// </summary>
    [JsonIgnore]
    public Vector<T>? DataMax => _dataMax;

    /// <summary>
    /// Gets the minimum value of the target feature range.
    /// </summary>
    [JsonIgnore]
    public T FeatureRangeMin => _featureRangeMin;

    /// <summary>
    /// Gets the maximum value of the target feature range.
    /// </summary>
    [JsonIgnore]
    public T FeatureRangeMax => _featureRangeMax;

    /// <summary>
    /// Gets whether this transformer supports inverse transformation.
    /// </summary>
    public override bool SupportsInverseTransform => true;

    /// <summary>
    /// Creates a new instance of <see cref="MinMaxScaler{T}"/> with default range [0, 1].
    /// </summary>
    /// <param name="columnIndices">The column indices to scale, or null for all columns.</param>
    [JsonConstructor]
    public MinMaxScaler(int[]? columnIndices = null)
        : this(0.0, 1.0, columnIndices)
    {
    }

    /// <summary>
    /// Creates a new instance of <see cref="MinMaxScaler{T}"/> with a custom range.
    /// </summary>
    /// <param name="featureRangeMin">The minimum value of the target range.</param>
    /// <param name="featureRangeMax">The maximum value of the target range.</param>
    /// <param name="columnIndices">The column indices to scale, or null for all columns.</param>
    public MinMaxScaler(double featureRangeMin, double featureRangeMax, int[]? columnIndices = null)
        : base(columnIndices)
    {
        if (featureRangeMin >= featureRangeMax)
        {
            throw new ArgumentException(
                $"Feature range minimum ({featureRangeMin}) must be less than maximum ({featureRangeMax}).");
        }

        _featureRangeMin = NumOps.FromDouble(featureRangeMin);
        _featureRangeMax = NumOps.FromDouble(featureRangeMax);
    }

    /// <summary>
    /// Computes the minimum and maximum of each feature from the training data.
    /// </summary>
    /// <param name="data">The training data matrix where each column is a feature.</param>
    protected override void FitCore(Matrix<T> data)
    {
        int numColumns = data.Columns;
        // Explicit column indices are validated even for empty input, as before the fast-path dispatch.
        if (ColumnIndices is { Length: > 0 }) _ = GetColumnsToProcess(numColumns);
        if (data.Rows == 0 || numColumns == 0)
        {
            _dataMin = ScalerTensorOps.FilledVector(numColumns, NumOps.Zero);
            _dataMax = ScalerTensorOps.FilledVector(numColumns, NumOps.One);
            return;
        }

        if (Engine.GetType() == typeof(CpuEngine) && !GraphMode.IsActive && GradientTape<T>.Current is null)
        {
            if (typeof(T) == typeof(double))
            {
                FitCoreDouble(data, GetColumnsToProcess(numColumns));
                return;
            }
            if (typeof(T) == typeof(float))
            {
                FitCoreFloat(data, GetColumnsToProcess(numColumns));
                return;
            }
        }

        var mask = ScalerTensorOps.ColumnMask<T>(numColumns, GetColumnsToProcess(numColumns));

        // scikit-learn: data_min_ / data_max_ are nanmin / nanmax (NaN is treated as missing).
        var x = Tensor<T>.FromMatrix(data);
        _dataMin = ScalerTensorOps.MaskedParameters(mask, ScalerTensorOps.NanColumnMin(x), NumOps.Zero);
        _dataMax = ScalerTensorOps.MaskedParameters(mask, ScalerTensorOps.NanColumnMax(x), NumOps.One);
    }

    /// <summary>
    /// scikit-learn's per-column affine map: <c>scale_ = (max - min) / data_range</c> and
    /// <c>min_ = min - data_min * scale_</c>, where a zero data range counts as 1, so a constant column maps
    /// to the bottom of the feature range.
    /// </summary>
    private (Vector<T> Scale, Vector<T> Offset) ComputeAffine(Vector<T> dataMin, Vector<T> dataMax)
    {
        var low = Tensor<T>.FromVector(dataMin);
        var range = ScalerTensorOps.HandleZerosInScale(Engine.TensorSubtract(Tensor<T>.FromVector(dataMax), low));
        var scale = Engine.TensorDivide(
            PreprocessingTensorOps.Filled(range.Shape.ToArray(), NumOps.Subtract(_featureRangeMax, _featureRangeMin)),
            range);
        var offset = Engine.TensorSubtract(
            PreprocessingTensorOps.Filled(range.Shape.ToArray(), _featureRangeMin), Engine.TensorMultiply(low, scale));
        return (scale.ToVector(), offset.ToVector());
    }

    /// <summary>
    /// Transforms the data by applying min-max scaling.
    /// </summary>
    /// <param name="data">The data to transform.</param>
    /// <returns>The scaled data.</returns>
    protected override Matrix<T> TransformCore(Matrix<T> data)
    {
        if (_dataMin is null || _dataMax is null)
        {
            throw new InvalidOperationException("Scaler has not been fitted.");
        }

        if (Engine.GetType() == typeof(CpuEngine) && !GraphMode.IsActive && GradientTape<T>.Current is null)
        {
            if (typeof(T) == typeof(double))
            {
                return TransformCoreDouble(data, _dataMin, _dataMax, GetColumnsToProcess(data.Columns), inverse: false);
            }
            if (typeof(T) == typeof(float))
            {
                return TransformCoreFloat(data, _dataMin, _dataMax, GetColumnsToProcess(data.Columns), inverse: false);
            }
        }

        // X_scaled = X * scale_ + min_ on the processed columns; the other columns pass through.
        var (scale, offset) = ComputeAffine(_dataMin, _dataMax);
        var scaled = ScalerTensorOps.ScaleThenShift(data, scale, offset);
        var mask = ScalerTensorOps.ColumnMask<T>(data.Columns, GetColumnsToProcess(data.Columns));
        return ScalerTensorOps.MergeColumns(mask, Tensor<T>.FromMatrix(scaled), data);
    }

    /// <summary>
    /// Reverses the min-max scaling transformation.
    /// </summary>
    /// <param name="data">The scaled data.</param>
    /// <returns>The original-scale data.</returns>
    protected override Matrix<T> InverseTransformCore(Matrix<T> data)
    {
        if (_dataMin is null || _dataMax is null)
        {
            throw new InvalidOperationException("Scaler has not been fitted.");
        }

        if (Engine.GetType() == typeof(CpuEngine) && !GraphMode.IsActive && GradientTape<T>.Current is null)
        {
            if (typeof(T) == typeof(double))
            {
                return TransformCoreDouble(data, _dataMin, _dataMax, GetColumnsToProcess(data.Columns), inverse: true);
            }
            if (typeof(T) == typeof(float))
            {
                return TransformCoreFloat(data, _dataMin, _dataMax, GetColumnsToProcess(data.Columns), inverse: true);
            }
        }

        // X = (X_scaled - min_) / scale_ on the processed columns; the other columns pass through.
        var (scale, offset) = ComputeAffine(_dataMin, _dataMax);
        var restored = ScalerTensorOps.ShiftThenScale(data, offset, scale);
        var mask = ScalerTensorOps.ColumnMask<T>(data.Columns, GetColumnsToProcess(data.Columns));
        return ScalerTensorOps.MergeColumns(mask, Tensor<T>.FromMatrix(restored), data);
    }

    private void FitCoreDouble(Matrix<T> data, int[] selectedCols)
    {
        int rows = data.Rows;
        int cols = data.Columns;
        var minVec = new Vector<T>(cols);
        var maxVec = new Vector<T>(cols);
        ref double minDst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(minVec.AsWritableSpan()));
        ref double maxDst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(maxVec.AsWritableSpan()));

        bool[] selected = ArrayPool<bool>.Shared.Rent(cols);
        try
        {
            Array.Clear(selected, 0, cols);
            for (int c = 0; c < cols; c++)
            {
                Unsafe.Add(ref minDst, c) = 0.0;
                Unsafe.Add(ref maxDst, c) = 1.0;
            }
            for (int i = 0; i < selectedCols.Length; i++)
            {
                int col = selectedCols[i];
                selected[col] = true;
                // NaN = no observation yet, so the first non-NaN value (even an infinity) seeds the extrema,
                // as NanColumnMin / NanColumnMax do; the finite sentinels apply only to an all-NaN column.
                Unsafe.Add(ref minDst, col) = double.NaN;
                Unsafe.Add(ref maxDst, col) = double.NaN;
            }

            ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(data.AsSpan()));
            bool allSelected = true;
            for (int c = 0; c < cols; c++)
            {
                if (!selected[c])
                {
                    allSelected = false;
                    break;
                }
            }
            if (allSelected)
            {
                int vecSize = System.Numerics.Vector<double>.Count;
                int simdEnd = cols - (cols % vecSize);
                for (int r = 0; r < rows; r++)
                {
                    int rowOff = r * cols;
                    int c = 0;
                    for (; c < simdEnd; c += vecSize)
                    {
                        var vVec = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref src, rowOff + c)));
                        var curMin = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref minDst, c)));
                        var curMax = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref maxDst, c)));
                        var vValid = System.Numerics.Vector.Equals(vVec, vVec);
                        var minValid = System.Numerics.Vector.Equals(curMin, curMin);
                        var maxValid = System.Numerics.Vector.Equals(curMax, curMax);
                        var takeMin = System.Numerics.Vector.BitwiseAnd(vValid, System.Numerics.Vector.BitwiseOr(System.Numerics.Vector.LessThan(vVec, curMin), System.Numerics.Vector.OnesComplement(minValid)));
                        var takeMax = System.Numerics.Vector.BitwiseAnd(vValid, System.Numerics.Vector.BitwiseOr(System.Numerics.Vector.GreaterThan(vVec, curMax), System.Numerics.Vector.OnesComplement(maxValid)));
                        Unsafe.WriteUnaligned(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref minDst, c)), System.Numerics.Vector.ConditionalSelect(takeMin, vVec, curMin));
                        Unsafe.WriteUnaligned(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref maxDst, c)), System.Numerics.Vector.ConditionalSelect(takeMax, vVec, curMax));
                    }
                    for (; c < cols; c++)
                    {
                        double v = Unsafe.Add(ref src, rowOff + c);
                        if (!double.IsNaN(v))
                        {
                            ref double mn = ref Unsafe.Add(ref minDst, c);
                            ref double mx = ref Unsafe.Add(ref maxDst, c);
                            if (v < mn || double.IsNaN(mn)) mn = v;
                            if (v > mx || double.IsNaN(mx)) mx = v;
                        }
                    }
                }
            }
            else
            {
                for (int r = 0; r < rows; r++)
                {
                    int rowOff = r * cols;
                    for (int c = 0; c < cols; c++)
                    {
                        if (!selected[c]) continue;
                        double v = Unsafe.Add(ref src, rowOff + c);
                        if (!double.IsNaN(v))
                        {
                            ref double mn = ref Unsafe.Add(ref minDst, c);
                            ref double mx = ref Unsafe.Add(ref maxDst, c);
                            if (v < mn || double.IsNaN(mn)) mn = v;
                            if (v > mx || double.IsNaN(mx)) mx = v;
                        }
                    }
                }
            }

            for (int c = 0; c < cols; c++)
            {
                if (!selected[c]) continue;
                if (double.IsNaN(Unsafe.Add(ref minDst, c))) Unsafe.Add(ref minDst, c) = double.MaxValue;
                if (double.IsNaN(Unsafe.Add(ref maxDst, c))) Unsafe.Add(ref maxDst, c) = double.MinValue;
            }
        }
        finally
        {
            ArrayPool<bool>.Shared.Return(selected);
        }

        _dataMin = minVec;
        _dataMax = maxVec;
    }

    private void FitCoreFloat(Matrix<T> data, int[] selectedCols)
    {
        int rows = data.Rows;
        int cols = data.Columns;
        var minVec = new Vector<T>(cols);
        var maxVec = new Vector<T>(cols);
        ref float minDst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(minVec.AsWritableSpan()));
        ref float maxDst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(maxVec.AsWritableSpan()));

        bool[] selected = ArrayPool<bool>.Shared.Rent(cols);
        try
        {
            Array.Clear(selected, 0, cols);
            for (int c = 0; c < cols; c++)
            {
                Unsafe.Add(ref minDst, c) = 0f;
                Unsafe.Add(ref maxDst, c) = 1f;
            }
            for (int i = 0; i < selectedCols.Length; i++)
            {
                int col = selectedCols[i];
                selected[col] = true;
                // NaN = no observation yet, so the first non-NaN value (even an infinity) seeds the extrema,
                // as NanColumnMin / NanColumnMax do; the finite sentinels apply only to an all-NaN column.
                Unsafe.Add(ref minDst, col) = float.NaN;
                Unsafe.Add(ref maxDst, col) = float.NaN;
            }

            ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(data.AsSpan()));
            for (int r = 0; r < rows; r++)
            {
                int rowOff = r * cols;
                for (int c = 0; c < cols; c++)
                {
                    if (!selected[c]) continue;
                    float v = Unsafe.Add(ref src, rowOff + c);
                    if (!float.IsNaN(v))
                    {
                        ref float mn = ref Unsafe.Add(ref minDst, c);
                        ref float mx = ref Unsafe.Add(ref maxDst, c);
                        if (v < mn || float.IsNaN(mn)) mn = v;
                        if (v > mx || float.IsNaN(mx)) mx = v;
                    }
                }
            }

            for (int c = 0; c < cols; c++)
            {
                if (!selected[c]) continue;
                if (float.IsNaN(Unsafe.Add(ref minDst, c))) Unsafe.Add(ref minDst, c) = float.MaxValue;
                if (float.IsNaN(Unsafe.Add(ref maxDst, c))) Unsafe.Add(ref maxDst, c) = float.MinValue;
            }
        }
        finally
        {
            ArrayPool<bool>.Shared.Return(selected);
        }

        _dataMin = minVec;
        _dataMax = maxVec;
    }

    private Matrix<T> TransformCoreDouble(Matrix<T> data, Vector<T> dataMin, Vector<T> dataMax, int[] selectedCols, bool inverse)
    {
        ScalerTensorOps.EnsureColumnCount(data, dataMin.Length);
        PreprocessingFastPath.EnsureParameterWidth(dataMax, data.Columns, nameof(dataMax));
        int rows = data.Rows;
        int cols = data.Columns;
        var result = new Matrix<T>(rows, cols);
        if (rows == 0 || cols == 0) return result;

        double fMin = NumOps.ToDouble(_featureRangeMin);
        double fRange = NumOps.ToDouble(_featureRangeMax) - fMin;
        double thresh = 10.0 * ScalerTensorOps.Float64Epsilon;

        bool[] selected = ArrayPool<bool>.Shared.Rent(cols);
        double[] scales = ArrayPool<double>.Shared.Rent(cols);
        double[] offsets = ArrayPool<double>.Shared.Rent(cols);
        try
        {
            Array.Clear(selected, 0, cols);
            for (int i = 0; i < selectedCols.Length; i++)
            {
                selected[selectedCols[i]] = true;
            }

            ref double minRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dataMin.AsSpan()));
            ref double maxRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dataMax.AsSpan()));
            for (int c = 0; c < cols; c++)
            {
                if (!selected[c]) continue;
                double low = Unsafe.Add(ref minRef, c);
                double range = Unsafe.Add(ref maxRef, c) - low;
                if (range < thresh) range = 1.0;
                double sc = fRange / range;
                scales[c] = sc;
                offsets[c] = fMin - low * sc;
            }

            ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(data.AsSpan()));
            ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
            bool allSelected = true;
            for (int c = 0; c < cols; c++)
            {
                if (!selected[c])
                {
                    allSelected = false;
                    break;
                }
            }
            if (allSelected)
            {
                ref double scRef = ref scales[0];
                ref double offRef = ref offsets[0];
                int simdWidth = System.Numerics.Vector<double>.Count;
                if (!inverse)
                {
                    for (int r = 0; r < rows; r++)
                    {
                        int rowOff = r * cols;
                        int c = 0;
                        for (; c <= cols - simdWidth; c += simdWidth)
                        {
                            var v = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref src, rowOff + c)));
                            var sc = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref scRef, c)));
                            var off = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref offRef, c)));
                            Unsafe.WriteUnaligned(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref dst, rowOff + c)), v * sc + off);
                        }
                        for (; c < cols; c++)
                        {
                            Unsafe.Add(ref dst, rowOff + c) = Unsafe.Add(ref src, rowOff + c) * Unsafe.Add(ref scRef, c) + Unsafe.Add(ref offRef, c);
                        }
                    }
                }
                else
                {
                    for (int r = 0; r < rows; r++)
                    {
                        int rowOff = r * cols;
                        int c = 0;
                        for (; c <= cols - simdWidth; c += simdWidth)
                        {
                            var v = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref src, rowOff + c)));
                            var sc = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref scRef, c)));
                            var off = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref offRef, c)));
                            Unsafe.WriteUnaligned(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref dst, rowOff + c)), (v - off) / sc);
                        }
                        for (; c < cols; c++)
                        {
                            Unsafe.Add(ref dst, rowOff + c) = (Unsafe.Add(ref src, rowOff + c) - Unsafe.Add(ref offRef, c)) / Unsafe.Add(ref scRef, c);
                        }
                    }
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
                        if (selected[c])
                        {
                            v = inverse ? (v - offsets[c]) / scales[c] : v * scales[c] + offsets[c];
                        }
                        Unsafe.Add(ref dst, rowOff + c) = v;
                    }
                }
            }
        }
        finally
        {
            ArrayPool<bool>.Shared.Return(selected);
            ArrayPool<double>.Shared.Return(scales);
            ArrayPool<double>.Shared.Return(offsets);
        }

        return result;
    }

    private Matrix<T> TransformCoreFloat(Matrix<T> data, Vector<T> dataMin, Vector<T> dataMax, int[] selectedCols, bool inverse)
    {
        ScalerTensorOps.EnsureColumnCount(data, dataMin.Length);
        PreprocessingFastPath.EnsureParameterWidth(dataMax, data.Columns, nameof(dataMax));
        int rows = data.Rows;
        int cols = data.Columns;
        var result = new Matrix<T>(rows, cols);
        if (rows == 0 || cols == 0) return result;

        float fMin = (float)NumOps.ToDouble(_featureRangeMin);
        float fRange = (float)NumOps.ToDouble(_featureRangeMax) - fMin;
        float thresh = (float)(10.0 * ScalerTensorOps.MachineEpsilon<float>());

        bool[] selected = ArrayPool<bool>.Shared.Rent(cols);
        float[] scales = ArrayPool<float>.Shared.Rent(cols);
        float[] offsets = ArrayPool<float>.Shared.Rent(cols);
        try
        {
            Array.Clear(selected, 0, cols);
            for (int i = 0; i < selectedCols.Length; i++)
            {
                selected[selectedCols[i]] = true;
            }

            ref float minRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dataMin.AsSpan()));
            ref float maxRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dataMax.AsSpan()));
            for (int c = 0; c < cols; c++)
            {
                if (!selected[c]) continue;
                float low = Unsafe.Add(ref minRef, c);
                float range = Unsafe.Add(ref maxRef, c) - low;
                if (range < thresh) range = 1f;
                float sc = fRange / range;
                scales[c] = sc;
                offsets[c] = fMin - low * sc;
            }

            ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(data.AsSpan()));
            ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
            for (int r = 0; r < rows; r++)
            {
                int rowOff = r * cols;
                for (int c = 0; c < cols; c++)
                {
                    float v = Unsafe.Add(ref src, rowOff + c);
                    if (selected[c])
                    {
                        v = inverse ? (v - offsets[c]) / scales[c] : v * scales[c] + offsets[c];
                    }
                    Unsafe.Add(ref dst, rowOff + c) = v;
                }
            }
        }
        finally
        {
            ArrayPool<bool>.Shared.Return(selected);
            ArrayPool<float>.Shared.Return(scales);
            ArrayPool<float>.Shared.Return(offsets);
        }

        return result;
    }

    /// <summary>
    /// Gets the output feature names after transformation.
    /// </summary>
    /// <param name="inputFeatureNames">The input feature names.</param>
    /// <returns>The same feature names (MinMaxScaler doesn't change number of features).</returns>
    public override string[] GetFeatureNamesOut(string[]? inputFeatureNames = null)
    {
        return inputFeatureNames ?? Array.Empty<string>();
    }
}
