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
/// Applies logarithmic transformation to features, useful for data spanning multiple orders of magnitude.
/// </summary>
/// <remarks>
/// <para>
/// Log scaling transforms data using natural logarithm, which compresses the range of values.
/// It shifts negative values to ensure all inputs are positive, then applies log scaling.
/// This is particularly useful for exponentially distributed data.
/// </para>
/// <para><b>For Beginners:</b> Log normalization measures percentages rather than absolute amounts:
/// - With regular measurement, going from 1 to 10 and from 10 to 100 look very different
/// - With logarithmic measurement, both represent a "10× increase" and appear as equal steps
///
/// Example: [1,000, 10,000, 100,000, 1,000,000] becomes evenly spaced values.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type for calculations (e.g., float, double).</typeparam>
[ComponentType(ComponentType.Scaler)]
[PipelineStage(PipelineStage.Preprocessing)]
public class LogScaler<T> : TransformerBase<T, Matrix<T>, Matrix<T>>
{
    [JsonProperty]
    [AiDotNet.Attributes.FittedParameter]
    private Vector<T>? _shift;
    [JsonProperty]
    [AiDotNet.Attributes.FittedParameter]
    private Vector<T>? _logMin;
    [JsonProperty]
    [AiDotNet.Attributes.FittedParameter]
    private Vector<T>? _logRange;

    /// <summary>
    /// Gets the shift applied to each feature to ensure positive values.
    /// </summary>
    [JsonIgnore]
    public Vector<T>? Shift => _shift;

    /// <summary>
    /// Gets whether this transformer supports inverse transformation.
    /// </summary>
    public override bool SupportsInverseTransform => true;

    /// <summary>
    /// Creates a new instance of <see cref="LogScaler{T}"/>.
    /// </summary>
    /// <param name="columnIndices">The column indices to scale, or null for all columns.</param>
    public LogScaler(int[]? columnIndices = null)
        : base(columnIndices)
    {
    }

    /// <summary>
    /// Computes the shift and log range for each feature from the training data.
    /// </summary>
    /// <param name="data">The training data matrix where each column is a feature.</param>
    protected override void FitCore(Matrix<T> data)
    {
        int numColumns = data.Columns;
        // Explicit column indices are validated even for empty input, as before the fast-path dispatch.
        if (ColumnIndices is { Length: > 0 }) _ = GetColumnsToProcess(numColumns);
        if (data.Rows == 0 || numColumns == 0)
        {
            _shift = ScalerTensorOps.FilledVector(numColumns, NumOps.Zero);
            _logMin = ScalerTensorOps.FilledVector(numColumns, NumOps.Zero);
            _logRange = ScalerTensorOps.FilledVector(numColumns, NumOps.One);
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
        _shift = ScalerTensorOps.FilledVector(numColumns, NumOps.Zero);
        _logMin = ScalerTensorOps.FilledVector(numColumns, NumOps.Zero);
        _logRange = ScalerTensorOps.FilledVector(numColumns, NumOps.One);

        // Column min / max (NaN is treated as missing), shifted so the minimum is at least 1 when it is not
        // already positive.
        var x = Tensor<T>.FromMatrix(data);
        var min = ScalerTensorOps.NanColumnMin(x);
        var max = ScalerTensorOps.NanColumnMax(x);
        var zeros = new Tensor<T>(min.Shape.ToArray());
        var shift = Engine.TensorWhere(
            Engine.TensorGreaterThan(min, NumOps.Zero), zeros, Engine.TensorAddScalar(Engine.TensorNegate(min), NumOps.One));

        var logMin = Engine.TensorLog(Engine.TensorAdd(min, shift));
        var logRange = Engine.TensorSubtract(Engine.TensorLog(Engine.TensorAdd(max, shift)), logMin);

        // Prevent division by zero
        var flat = Engine.TensorEquals(logRange, NumOps.Zero);
        logRange = Engine.TensorWhere(flat, PreprocessingTensorOps.Filled(logRange.Shape.ToArray(), NumOps.One), logRange);

        _shift = ScalerTensorOps.MaskedParameters(mask, shift, NumOps.Zero);
        _logMin = ScalerTensorOps.MaskedParameters(mask, logMin, NumOps.Zero);
        _logRange = ScalerTensorOps.MaskedParameters(mask, logRange, NumOps.One);
    }

    /// <summary>
    /// Transforms the data by applying log scaling.
    /// </summary>
    /// <param name="data">The data to transform.</param>
    /// <returns>The log-scaled data normalized to [0, 1].</returns>
    protected override Matrix<T> TransformCore(Matrix<T> data)
    {
        if (_shift is null || _logMin is null || _logRange is null)
        {
            throw new InvalidOperationException("Scaler has not been fitted.");
        }

        ScalerTensorOps.EnsureColumnCount(data, _shift.Length);
        int numRows = data.Rows;
        int numColumns = data.Columns;
        if (numRows == 0 || numColumns == 0)
        {
            return new Matrix<T>(numRows, numColumns);
        }

        if (Engine.GetType() == typeof(CpuEngine) && !GraphMode.IsActive && GradientTape<T>.Current is null)
        {
            if (typeof(T) == typeof(double))
            {
                return TransformCoreDouble(data, _shift, _logMin, _logRange, GetColumnsToProcess(numColumns));
            }
            if (typeof(T) == typeof(float))
            {
                return TransformCoreFloat(data, _shift, _logMin, _logRange, GetColumnsToProcess(numColumns));
            }
        }

        // (log(x + shift) - logMin) / logRange, and 0 where x + shift is not positive (log undefined) or NaN.
        var shifted = Engine.TensorAdd(Tensor<T>.FromMatrix(data), ScalerTensorOps.BroadcastRow(_shift, numRows));
        var scaled = Engine.TensorDivide(
            Engine.TensorSubtract(Engine.TensorLog(shifted), ScalerTensorOps.BroadcastRow(_logMin, numRows)),
            ScalerTensorOps.BroadcastRow(_logRange, numRows));
        var zeros = new Tensor<T>(shifted.Shape.ToArray());
        scaled = Engine.TensorWhere(Engine.TensorLessEqual(shifted, zeros), zeros, scaled);
        scaled = Engine.TensorWhere(Engine.TensorIsNan(shifted), zeros, scaled);

        var mask = ScalerTensorOps.ColumnMask<T>(numColumns, GetColumnsToProcess(numColumns));
        return ScalerTensorOps.MergeColumns(mask, scaled, data);
    }

    /// <summary>
    /// Reverses the log scaling transformation.
    /// </summary>
    /// <param name="data">The scaled data.</param>
    /// <returns>The original-scale data.</returns>
    protected override Matrix<T> InverseTransformCore(Matrix<T> data)
    {
        if (_shift is null || _logMin is null || _logRange is null)
        {
            throw new InvalidOperationException("Scaler has not been fitted.");
        }

        ScalerTensorOps.EnsureColumnCount(data, _shift.Length);
        int numRows = data.Rows;
        int numColumns = data.Columns;
        if (numRows == 0 || numColumns == 0)
        {
            return new Matrix<T>(numRows, numColumns);
        }

        if (Engine.GetType() == typeof(CpuEngine) && !GraphMode.IsActive && GradientTape<T>.Current is null)
        {
            if (typeof(T) == typeof(double))
            {
                return InverseTransformCoreDouble(data, _shift, _logMin, _logRange, GetColumnsToProcess(numColumns));
            }
            if (typeof(T) == typeof(float))
            {
                return InverseTransformCoreFloat(data, _shift, _logMin, _logRange, GetColumnsToProcess(numColumns));
            }
        }

        // Reverse: exp(value * logRange + logMin) - shift
        var logValue = Engine.TensorAdd(
            Engine.TensorMultiply(Tensor<T>.FromMatrix(data), ScalerTensorOps.BroadcastRow(_logRange, numRows)),
            ScalerTensorOps.BroadcastRow(_logMin, numRows));
        var restored = Engine.TensorSubtract(Engine.TensorExp(logValue), ScalerTensorOps.BroadcastRow(_shift, numRows));

        var mask = ScalerTensorOps.ColumnMask<T>(numColumns, GetColumnsToProcess(numColumns));
        return ScalerTensorOps.MergeColumns(mask, restored, data);
    }

    private void FitCoreDouble(Matrix<T> data, int[] selectedCols)
    {
        int rows = data.Rows;
        int cols = data.Columns;
        var shiftVec = new Vector<T>(cols);
        var logMinVec = new Vector<T>(cols);
        var logRangeVec = new Vector<T>(cols);
        ref double shDst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(shiftVec.AsWritableSpan()));
        ref double lmDst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(logMinVec.AsWritableSpan()));
        ref double lrDst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(logRangeVec.AsWritableSpan()));

        bool[] selected = ArrayPool<bool>.Shared.Rent(cols);
        double[] mins = ArrayPool<double>.Shared.Rent(cols);
        double[] maxs = ArrayPool<double>.Shared.Rent(cols);
        try
        {
            Array.Clear(selected, 0, cols);
            for (int c = 0; c < cols; c++)
            {
                Unsafe.Add(ref shDst, c) = 0.0;
                Unsafe.Add(ref lmDst, c) = 0.0;
                Unsafe.Add(ref lrDst, c) = 1.0;
            }
            for (int i = 0; i < selectedCols.Length; i++)
            {
                int col = selectedCols[i];
                selected[col] = true;
                // NaN = no observation yet, so the first non-NaN value (even an infinity) seeds the extrema,
                // as NanColumnMin / NanColumnMax do; the finite sentinels apply only to an all-NaN column.
                mins[col] = double.NaN;
                maxs[col] = double.NaN;
            }

            ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(data.AsSpan()));
            for (int r = 0; r < rows; r++)
            {
                int rowOff = r * cols;
                for (int c = 0; c < cols; c++)
                {
                    if (!selected[c]) continue;
                    double v = Unsafe.Add(ref src, rowOff + c);
                    if (!double.IsNaN(v))
                    {
                        if (v < mins[c] || double.IsNaN(mins[c])) mins[c] = v;
                        if (v > maxs[c] || double.IsNaN(maxs[c])) maxs[c] = v;
                    }
                }
            }

            for (int c = 0; c < cols; c++)
            {
                if (!selected[c]) continue;
                double min = double.IsNaN(mins[c]) ? double.MaxValue : mins[c];
                double max = double.IsNaN(maxs[c]) ? double.MinValue : maxs[c];
                double sh = min > 0.0 ? 0.0 : -min + 1.0;
                double lm = Math.Log(min + sh);
                double lr = Math.Log(max + sh) - lm;
                if (lr == 0.0) lr = 1.0;
                Unsafe.Add(ref shDst, c) = sh;
                Unsafe.Add(ref lmDst, c) = lm;
                Unsafe.Add(ref lrDst, c) = lr;
            }
        }
        finally
        {
            ArrayPool<bool>.Shared.Return(selected);
            ArrayPool<double>.Shared.Return(mins);
            ArrayPool<double>.Shared.Return(maxs);
        }

        _shift = shiftVec;
        _logMin = logMinVec;
        _logRange = logRangeVec;
    }

    private void FitCoreFloat(Matrix<T> data, int[] selectedCols)
    {
        int rows = data.Rows;
        int cols = data.Columns;
        var shiftVec = new Vector<T>(cols);
        var logMinVec = new Vector<T>(cols);
        var logRangeVec = new Vector<T>(cols);
        ref float shDst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(shiftVec.AsWritableSpan()));
        ref float lmDst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(logMinVec.AsWritableSpan()));
        ref float lrDst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(logRangeVec.AsWritableSpan()));

        bool[] selected = ArrayPool<bool>.Shared.Rent(cols);
        float[] mins = ArrayPool<float>.Shared.Rent(cols);
        float[] maxs = ArrayPool<float>.Shared.Rent(cols);
        try
        {
            Array.Clear(selected, 0, cols);
            for (int c = 0; c < cols; c++)
            {
                Unsafe.Add(ref shDst, c) = 0f;
                Unsafe.Add(ref lmDst, c) = 0f;
                Unsafe.Add(ref lrDst, c) = 1f;
            }
            for (int i = 0; i < selectedCols.Length; i++)
            {
                int col = selectedCols[i];
                selected[col] = true;
                // NaN = no observation yet, so the first non-NaN value (even an infinity) seeds the extrema,
                // as NanColumnMin / NanColumnMax do; the finite sentinels apply only to an all-NaN column.
                mins[col] = float.NaN;
                maxs[col] = float.NaN;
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
                        if (v < mins[c] || float.IsNaN(mins[c])) mins[c] = v;
                        if (v > maxs[c] || float.IsNaN(maxs[c])) maxs[c] = v;
                    }
                }
            }

            for (int c = 0; c < cols; c++)
            {
                if (!selected[c]) continue;
                float min = float.IsNaN(mins[c]) ? float.MaxValue : mins[c];
                float max = float.IsNaN(maxs[c]) ? float.MinValue : maxs[c];
                float sh = min > 0f ? 0f : -min + 1f;
                float lm = (float)Math.Log(min + sh);
                float lr = (float)Math.Log(max + sh) - lm;
                if (lr == 0f) lr = 1f;
                Unsafe.Add(ref shDst, c) = sh;
                Unsafe.Add(ref lmDst, c) = lm;
                Unsafe.Add(ref lrDst, c) = lr;
            }
        }
        finally
        {
            ArrayPool<bool>.Shared.Return(selected);
            ArrayPool<float>.Shared.Return(mins);
            ArrayPool<float>.Shared.Return(maxs);
        }

        _shift = shiftVec;
        _logMin = logMinVec;
        _logRange = logRangeVec;
    }

    private static Matrix<T> TransformCoreDouble(Matrix<T> data, Vector<T> shiftVec, Vector<T> logMinVec, Vector<T> logRangeVec, int[] selectedCols)
    {
        PreprocessingFastPath.EnsureParameterWidth(logMinVec, data.Columns, nameof(logMinVec));
        PreprocessingFastPath.EnsureParameterWidth(logRangeVec, data.Columns, nameof(logRangeVec));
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
            ref double shRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(shiftVec.AsSpan()));
            ref double lmRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(logMinVec.AsSpan()));
            ref double lrRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(logRangeVec.AsSpan()));

            for (int r = 0; r < rows; r++)
            {
                int rowOff = r * cols;
                for (int c = 0; c < cols; c++)
                {
                    double x = Unsafe.Add(ref src, rowOff + c);
                    if (selected is not null && !selected[c])
                    {
                        Unsafe.Add(ref dst, rowOff + c) = x;
                        continue;
                    }
                    double shifted = x + Unsafe.Add(ref shRef, c);
                    if (double.IsNaN(shifted) || shifted <= 0.0)
                    {
                        Unsafe.Add(ref dst, rowOff + c) = 0.0;
                    }
                    else
                    {
                        Unsafe.Add(ref dst, rowOff + c) = (Math.Log(shifted) - Unsafe.Add(ref lmRef, c)) / Unsafe.Add(ref lrRef, c);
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

    private static Matrix<T> TransformCoreFloat(Matrix<T> data, Vector<T> shiftVec, Vector<T> logMinVec, Vector<T> logRangeVec, int[] selectedCols)
    {
        PreprocessingFastPath.EnsureParameterWidth(logMinVec, data.Columns, nameof(logMinVec));
        PreprocessingFastPath.EnsureParameterWidth(logRangeVec, data.Columns, nameof(logRangeVec));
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
            ref float shRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(shiftVec.AsSpan()));
            ref float lmRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(logMinVec.AsSpan()));
            ref float lrRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(logRangeVec.AsSpan()));

            for (int r = 0; r < rows; r++)
            {
                int rowOff = r * cols;
                for (int c = 0; c < cols; c++)
                {
                    float x = Unsafe.Add(ref src, rowOff + c);
                    if (selected is not null && !selected[c])
                    {
                        Unsafe.Add(ref dst, rowOff + c) = x;
                        continue;
                    }
                    float shifted = x + Unsafe.Add(ref shRef, c);
                    if (float.IsNaN(shifted) || shifted <= 0f)
                    {
                        Unsafe.Add(ref dst, rowOff + c) = 0f;
                    }
                    else
                    {
                        Unsafe.Add(ref dst, rowOff + c) = ((float)Math.Log(shifted) - Unsafe.Add(ref lmRef, c)) / Unsafe.Add(ref lrRef, c);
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

    private static Matrix<T> InverseTransformCoreDouble(Matrix<T> data, Vector<T> shiftVec, Vector<T> logMinVec, Vector<T> logRangeVec, int[] selectedCols)
    {
        PreprocessingFastPath.EnsureParameterWidth(logMinVec, data.Columns, nameof(logMinVec));
        PreprocessingFastPath.EnsureParameterWidth(logRangeVec, data.Columns, nameof(logRangeVec));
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
            ref double shRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(shiftVec.AsSpan()));
            ref double lmRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(logMinVec.AsSpan()));
            ref double lrRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(logRangeVec.AsSpan()));

            for (int r = 0; r < rows; r++)
            {
                int rowOff = r * cols;
                for (int c = 0; c < cols; c++)
                {
                    double x = Unsafe.Add(ref src, rowOff + c);
                    if (selected is not null && !selected[c])
                    {
                        Unsafe.Add(ref dst, rowOff + c) = x;
                        continue;
                    }
                    Unsafe.Add(ref dst, rowOff + c) = Math.Exp(x * Unsafe.Add(ref lrRef, c) + Unsafe.Add(ref lmRef, c)) - Unsafe.Add(ref shRef, c);
                }
            }
        }
        finally
        {
            if (selected is not null) ArrayPool<bool>.Shared.Return(selected);
        }
        return result;
    }

    private static Matrix<T> InverseTransformCoreFloat(Matrix<T> data, Vector<T> shiftVec, Vector<T> logMinVec, Vector<T> logRangeVec, int[] selectedCols)
    {
        PreprocessingFastPath.EnsureParameterWidth(logMinVec, data.Columns, nameof(logMinVec));
        PreprocessingFastPath.EnsureParameterWidth(logRangeVec, data.Columns, nameof(logRangeVec));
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
            ref float shRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(shiftVec.AsSpan()));
            ref float lmRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(logMinVec.AsSpan()));
            ref float lrRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(logRangeVec.AsSpan()));

            for (int r = 0; r < rows; r++)
            {
                int rowOff = r * cols;
                for (int c = 0; c < cols; c++)
                {
                    float x = Unsafe.Add(ref src, rowOff + c);
                    if (selected is not null && !selected[c])
                    {
                        Unsafe.Add(ref dst, rowOff + c) = x;
                        continue;
                    }
                    Unsafe.Add(ref dst, rowOff + c) = (float)Math.Exp(x * Unsafe.Add(ref lrRef, c) + Unsafe.Add(ref lmRef, c)) - Unsafe.Add(ref shRef, c);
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
    /// Gets the output feature names after transformation.
    /// </summary>
    /// <param name="inputFeatureNames">The input feature names.</param>
    /// <returns>The same feature names (LogScaler doesn't change number of features).</returns>
    public override string[] GetFeatureNamesOut(string[]? inputFeatureNames = null)
    {
        return inputFeatureNames ?? Array.Empty<string>();
    }
}
