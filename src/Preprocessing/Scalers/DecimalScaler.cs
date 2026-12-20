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
/// Scales features by dividing by the smallest power of 10 greater than the max absolute value.
/// </summary>
/// <remarks>
/// <para>
/// Decimal scaling transforms values to fall between -1 and 1 by dividing by an appropriate power of 10.
/// This preserves the relative decimal positions and signs of values.
/// </para>
/// <para><b>For Beginners:</b> This scaler adjusts numbers to show them in appropriate decimal places:
/// - If your largest value is 750, it divides everything by 1,000
/// - So 750 becomes 0.75, 42 becomes 0.042, etc.
/// - All values end up between -1 and 1
///
/// This is useful when you want to keep relative sizes clear and decimal places meaningful.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type for calculations (e.g., float, double).</typeparam>
[ComponentType(ComponentType.Scaler)]
[PipelineStage(PipelineStage.Preprocessing)]
public class DecimalScaler<T> : TransformerBase<T, Matrix<T>, Matrix<T>>
{
    [JsonProperty]
    [AiDotNet.Attributes.FittedParameter]
    private Vector<T>? _scale;

    /// <summary>
    /// Gets the power-of-10 scale factor for each feature computed during fitting.
    /// </summary>
    [JsonIgnore]
    public Vector<T>? Scale => _scale;

    /// <summary>
    /// Gets whether this transformer supports inverse transformation.
    /// </summary>
    public override bool SupportsInverseTransform => true;

    /// <summary>
    /// Creates a new instance of <see cref="DecimalScaler{T}"/>.
    /// </summary>
    /// <param name="columnIndices">The column indices to scale, or null for all columns.</param>
    public DecimalScaler(int[]? columnIndices = null)
        : base(columnIndices)
    {
    }

    /// <summary>
    /// Computes the power-of-10 scale factor for each feature from the training data.
    /// </summary>
    /// <param name="data">The training data matrix where each column is a feature.</param>
    protected override void FitCore(Matrix<T> data)
    {
        int numColumns = data.Columns;
        // Explicit column indices are validated even for empty input, as before the fast-path dispatch.
        if (ColumnIndices is { Length: > 0 }) _ = GetColumnsToProcess(numColumns);
        if (data.Rows == 0 || numColumns == 0)
        {
            _scale = ScalerTensorOps.FilledVector(numColumns, NumOps.One);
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

        // Decimal scaling (Han & Kamber): scale = 10^j for the smallest j >= 0 with max|x| / 10^j < 1, i.e. the
        // smallest power of ten strictly above max|x|. NaN does not take part in the maximum.
        var maxAbs = Engine.TensorMax(
            ScalerTensorOps.NanColumnMax(Engine.TensorAbs(Tensor<T>.FromMatrix(data))), NumOps.Zero);
        T ten = NumOps.FromDouble(10.0);
        var tens = PreprocessingTensorOps.Filled(maxAbs.Shape.ToArray(), ten);
        var log10 = Engine.TensorDivideScalar(Engine.TensorLog(maxAbs), NumOps.Log(ten));
        var exponent = Engine.TensorMax(Engine.TensorAddScalar(Engine.TensorFloor(log10), NumOps.One), NumOps.Zero);
        var scale = Engine.TensorPower(tens, exponent);

        // log10 can land a hair off an exact power of ten; step the power once either way to fix it.
        var tooSmall = Engine.TensorGreaterEqual(maxAbs, scale);
        scale = Engine.TensorWhere(tooSmall, Engine.TensorMultiplyScalar(scale, ten), scale);
        var lower = Engine.TensorDivideScalar(scale, ten);
        var tooLarge = Engine.TensorMultiply(
            Engine.TensorLessThan(maxAbs, lower), Engine.TensorGreaterEqual(lower, PreprocessingTensorOps.Filled(lower.Shape.ToArray(), NumOps.One)));
        scale = Engine.TensorWhere(tooLarge, lower, scale);

        _scale = ScalerTensorOps.MaskedParameters(mask, scale, NumOps.One);
    }

    /// <summary>
    /// Transforms the data by applying decimal scaling.
    /// </summary>
    /// <param name="data">The data to transform.</param>
    /// <returns>The scaled data with values between -1 and 1.</returns>
    protected override Matrix<T> TransformCore(Matrix<T> data)
    {
        if (_scale is null)
        {
            throw new InvalidOperationException("Scaler has not been fitted.");
        }

        if (Engine.GetType() == typeof(CpuEngine) && !GraphMode.IsActive && GradientTape<T>.Current is null)
        {
            if (typeof(T) == typeof(double))
            {
                return TransformCoreDouble(data, _scale, inverse: false);
            }
            if (typeof(T) == typeof(float))
            {
                return TransformCoreFloat(data, _scale, inverse: false);
            }
        }

        // Unprocessed columns have scale 1, so x / 1 leaves them exactly unchanged.
        return ScalerTensorOps.ShiftThenScale(data, ScalerTensorOps.FilledVector(_scale.Length, NumOps.Zero), _scale);
    }

    /// <summary>
    /// Reverses the decimal scaling transformation.
    /// </summary>
    /// <param name="data">The scaled data.</param>
    /// <returns>The original-scale data.</returns>
    protected override Matrix<T> InverseTransformCore(Matrix<T> data)
    {
        if (_scale is null)
        {
            throw new InvalidOperationException("Scaler has not been fitted.");
        }

        if (Engine.GetType() == typeof(CpuEngine) && !GraphMode.IsActive && GradientTape<T>.Current is null)
        {
            if (typeof(T) == typeof(double))
            {
                return TransformCoreDouble(data, _scale, inverse: true);
            }
            if (typeof(T) == typeof(float))
            {
                return TransformCoreFloat(data, _scale, inverse: true);
            }
        }

        return ScalerTensorOps.ScaleThenShift(data, _scale, ScalerTensorOps.FilledVector(_scale.Length, NumOps.Zero));
    }

    private void FitCoreDouble(Matrix<T> data, int[] selectedCols)
    {
        int rows = data.Rows;
        int cols = data.Columns;
        var scaleVec = new Vector<T>(cols);
        ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(scaleVec.AsWritableSpan()));
        for (int c = 0; c < cols; c++) Unsafe.Add(ref dst, c) = 1.0;

        bool[] selected = ArrayPool<bool>.Shared.Rent(cols);
        double[] maxAbs = ArrayPool<double>.Shared.Rent(cols);
        try
        {
            Array.Clear(selected, 0, cols);
            Array.Clear(maxAbs, 0, cols);
            for (int i = 0; i < selectedCols.Length; i++) selected[selectedCols[i]] = true;

            ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(data.AsSpan()));
            for (int r = 0; r < rows; r++)
            {
                int rowOff = r * cols;
                for (int c = 0; c < cols; c++)
                {
                    if (!selected[c]) continue;
                    double v = Math.Abs(Unsafe.Add(ref src, rowOff + c));
                    if (!double.IsNaN(v) && v > maxAbs[c]) maxAbs[c] = v;
                }
            }

            for (int c = 0; c < cols; c++)
            {
                if (!selected[c]) continue;
                double m = maxAbs[c];
                if (m <= 0.0)
                {
                    Unsafe.Add(ref dst, c) = 1.0;
                    continue;
                }
                // Smallest power of ten (>= 10^0) strictly above m. Start from floor(log10 m) and step up: when
                // Math.Log10 rounds up just below 1e308, floor + 1 would overflow Math.Pow to +Infinity although
                // 1e308 is the answer. Stepping stops at +Infinity only when the power is not representable.
                double exp = Math.Max(0.0, Math.Floor(Math.Log10(m)));
                double scale = Math.Pow(10.0, exp);
                while (m >= scale && !double.IsPositiveInfinity(scale)) scale *= 10.0;
                Unsafe.Add(ref dst, c) = scale;
            }
        }
        finally
        {
            ArrayPool<bool>.Shared.Return(selected);
            ArrayPool<double>.Shared.Return(maxAbs);
        }

        _scale = scaleVec;
    }

    private void FitCoreFloat(Matrix<T> data, int[] selectedCols)
    {
        int rows = data.Rows;
        int cols = data.Columns;
        var scaleVec = new Vector<T>(cols);
        ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(scaleVec.AsWritableSpan()));
        for (int c = 0; c < cols; c++) Unsafe.Add(ref dst, c) = 1f;

        bool[] selected = ArrayPool<bool>.Shared.Rent(cols);
        float[] maxAbs = ArrayPool<float>.Shared.Rent(cols);
        try
        {
            Array.Clear(selected, 0, cols);
            Array.Clear(maxAbs, 0, cols);
            for (int i = 0; i < selectedCols.Length; i++) selected[selectedCols[i]] = true;

            ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(data.AsSpan()));
            for (int r = 0; r < rows; r++)
            {
                int rowOff = r * cols;
                for (int c = 0; c < cols; c++)
                {
                    if (!selected[c]) continue;
                    float v = Math.Abs(Unsafe.Add(ref src, rowOff + c));
                    if (!float.IsNaN(v) && v > maxAbs[c]) maxAbs[c] = v;
                }
            }

            for (int c = 0; c < cols; c++)
            {
                if (!selected[c]) continue;
                float m = maxAbs[c];
                if (m <= 0f)
                {
                    Unsafe.Add(ref dst, c) = 1f;
                    continue;
                }
                double exp = Math.Floor(Math.Log10(m)) + 1.0;
                if (exp < 0.0) exp = 0.0;
                float scale = (float)Math.Pow(10.0, exp);
                if (m >= scale) scale *= 10f;
                float lower = scale / 10f;
                if (m < lower && lower >= 1f) scale = lower;
                Unsafe.Add(ref dst, c) = scale;
            }
        }
        finally
        {
            ArrayPool<bool>.Shared.Return(selected);
            ArrayPool<float>.Shared.Return(maxAbs);
        }

        _scale = scaleVec;
    }

    private static Matrix<T> TransformCoreDouble(Matrix<T> data, Vector<T> scaleVec, bool inverse)
    {
        ScalerTensorOps.EnsureColumnCount(data, scaleVec.Length);
        int rows = data.Rows;
        int cols = data.Columns;
        var result = new Matrix<T>(rows, cols);
        if (rows == 0 || cols == 0) return result;

        ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(data.AsSpan()));
        ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
        ref double sRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(scaleVec.AsSpan()));

        for (int r = 0; r < rows; r++)
        {
            int rowOff = r * cols;
            for (int c = 0; c < cols; c++)
            {
                double v = Unsafe.Add(ref src, rowOff + c);
                Unsafe.Add(ref dst, rowOff + c) = inverse ? v * Unsafe.Add(ref sRef, c) : v / Unsafe.Add(ref sRef, c);
            }
        }

        return result;
    }

    private static Matrix<T> TransformCoreFloat(Matrix<T> data, Vector<T> scaleVec, bool inverse)
    {
        ScalerTensorOps.EnsureColumnCount(data, scaleVec.Length);
        int rows = data.Rows;
        int cols = data.Columns;
        var result = new Matrix<T>(rows, cols);
        if (rows == 0 || cols == 0) return result;

        ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(data.AsSpan()));
        ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
        ref float sRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(scaleVec.AsSpan()));

        for (int r = 0; r < rows; r++)
        {
            int rowOff = r * cols;
            for (int c = 0; c < cols; c++)
            {
                float v = Unsafe.Add(ref src, rowOff + c);
                Unsafe.Add(ref dst, rowOff + c) = inverse ? v * Unsafe.Add(ref sRef, c) : v / Unsafe.Add(ref sRef, c);
            }
        }

        return result;
    }

    /// <summary>
    /// Gets the output feature names after transformation.
    /// </summary>
    /// <param name="inputFeatureNames">The input feature names.</param>
    /// <returns>The same feature names (DecimalScaler doesn't change number of features).</returns>
    public override string[] GetFeatureNamesOut(string[]? inputFeatureNames = null)
    {
        return inputFeatureNames ?? Array.Empty<string>();
    }
}
