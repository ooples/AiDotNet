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
/// Applies logarithmic transformation followed by mean-variance standardization.
/// </summary>
/// <remarks>
/// <para>
/// Log-mean-variance scaling combines logarithmic transformation with z-score standardization.
/// It first applies log transformation (with shift for negative values), then standardizes
/// using mean and standard deviation. This is ideal for data spanning multiple orders of magnitude.
/// </para>
/// <para><b>For Beginners:</b> This scaler is perfect for highly skewed or exponentially distributed data:
/// - First, it takes the log of values (compressing large differences)
/// - Then, it standardizes to zero mean and unit variance
///
/// Example: [1000, 10000, 100000, 1000000] → after log: [6.9, 9.2, 11.5, 13.8] → standardized
/// This makes patterns in exponential data much easier to detect.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type for calculations (e.g., float, double).</typeparam>
[ComponentType(ComponentType.Scaler)]
[PipelineStage(PipelineStage.Preprocessing)]
public class LogMeanVarianceScaler<T> : TransformerBase<T, Matrix<T>, Matrix<T>>
{
    [JsonProperty]
    [AiDotNet.Attributes.FittedParameter]
    private Vector<T>? _shift;
    [JsonProperty]
    [AiDotNet.Attributes.FittedParameter]
    private Vector<T>? _logMean;
    [JsonProperty]
    [AiDotNet.Attributes.FittedParameter]
    private Vector<T>? _logStdDev;

    [JsonProperty]
    private readonly T _epsilon;

    /// <summary>
    /// Gets the shift applied to each feature to ensure positive values.
    /// </summary>
    public Vector<T>? Shift => _shift;

    /// <summary>
    /// Gets the mean of log-transformed values for each feature.
    /// </summary>
    public Vector<T>? LogMean => _logMean;

    /// <summary>
    /// Gets the standard deviation of log-transformed values for each feature.
    /// </summary>
    public Vector<T>? LogStdDev => _logStdDev;

    /// <summary>
    /// Gets whether this transformer supports inverse transformation.
    /// </summary>
    public override bool SupportsInverseTransform => true;

    /// <summary>
    /// Creates a new instance of <see cref="LogMeanVarianceScaler{T}"/>.
    /// </summary>
    /// <param name="columnIndices">The column indices to scale, or null for all columns.</param>
    public LogMeanVarianceScaler(int[]? columnIndices = null)
        : base(columnIndices)
    {
        // 1e-10 rounds to 0 in Half, which would leave a constant column with a zero standard deviation
        _epsilon = PreprocessingTensorOps.Tolerance<T>(1e-10);
    }

    /// <summary>
    /// Computes the shift, log mean, and log standard deviation for each feature.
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
            _logMean = ScalerTensorOps.FilledVector(numColumns, NumOps.Zero);
            _logStdDev = ScalerTensorOps.FilledVector(numColumns, NumOps.One);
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
        _logMean = ScalerTensorOps.FilledVector(numColumns, NumOps.Zero);
        _logStdDev = ScalerTensorOps.FilledVector(numColumns, NumOps.One);

        // Shift each column so its minimum (NaN is treated as missing) is at least 1 + epsilon when it is not
        // already positive, then take the mean and population standard deviation of log(x + shift).
        var x = Tensor<T>.FromMatrix(data);
        var min = ScalerTensorOps.NanColumnMin(x);
        var zeros = new Tensor<T>(min.Shape.ToArray());
        var shift = Engine.TensorWhere(
            Engine.TensorGreaterThan(min, NumOps.Zero),
            zeros,
            Engine.TensorAddScalar(Engine.TensorNegate(min), NumOps.Add(NumOps.One, _epsilon)));

        var logValues = Engine.TensorLog(Engine.TensorAdd(x, ScalerTensorOps.BroadcastRow(shift, data.Rows)));
        // The variance is floored at epsilon: sqrt(variance > eps ? variance : eps) = (std > sqrt(eps) ? std : sqrt(eps))
        var (logMean, std, _) = ScalerTensorOps.NanColumnMoments(logValues);
        T stdFloor = NumOps.Sqrt(_epsilon);
        var logStdDev = Engine.TensorWhere(
            Engine.TensorGreaterThan(std, stdFloor), std, PreprocessingTensorOps.Filled(std.Shape.ToArray(), stdFloor));

        _shift = ScalerTensorOps.MaskedParameters(mask, shift, NumOps.Zero);
        _logMean = ScalerTensorOps.MaskedParameters(mask, logMean, NumOps.Zero);
        _logStdDev = ScalerTensorOps.MaskedParameters(mask, logStdDev, NumOps.One);
    }

    /// <summary>
    /// Transforms the data by applying log transformation and standardization.
    /// </summary>
    /// <param name="data">The data to transform.</param>
    /// <returns>The log-standardized data.</returns>
    protected override Matrix<T> TransformCore(Matrix<T> data)
    {
        if (_shift is null || _logMean is null || _logStdDev is null)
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
                return TransformCoreDouble(data, _shift, _logMean, _logStdDev, GetColumnsToProcess(numColumns));
            }
            if (typeof(T) == typeof(float))
            {
                return TransformCoreFloat(data, _shift, _logMean, _logStdDev, GetColumnsToProcess(numColumns));
            }
        }

        // Apply shift, log, then standardize; 0 where x + shift is not positive or the result is NaN.
        var shifted = Engine.TensorAdd(Tensor<T>.FromMatrix(data), ScalerTensorOps.BroadcastRow(_shift, numRows));
        var scaled = Engine.TensorDivide(
            Engine.TensorSubtract(Engine.TensorLog(shifted), ScalerTensorOps.BroadcastRow(_logMean, numRows)),
            ScalerTensorOps.BroadcastRow(_logStdDev, numRows));
        var zeros = new Tensor<T>(shifted.Shape.ToArray());
        scaled = Engine.TensorWhere(Engine.TensorLessEqual(shifted, zeros), zeros, scaled);
        scaled = Engine.TensorWhere(Engine.TensorIsNan(scaled), zeros, scaled);

        var mask = ScalerTensorOps.ColumnMask<T>(numColumns, GetColumnsToProcess(numColumns));
        return ScalerTensorOps.MergeColumns(mask, scaled, data);
    }

    /// <summary>
    /// Reverses the log-mean-variance scaling transformation.
    /// </summary>
    /// <param name="data">The scaled data.</param>
    /// <returns>The original-scale data.</returns>
    protected override Matrix<T> InverseTransformCore(Matrix<T> data)
    {
        if (_shift is null || _logMean is null || _logStdDev is null)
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
                return InverseTransformCoreDouble(data, _shift, _logMean, _logStdDev, GetColumnsToProcess(numColumns));
            }
            if (typeof(T) == typeof(float))
            {
                return InverseTransformCoreFloat(data, _shift, _logMean, _logStdDev, GetColumnsToProcess(numColumns));
            }
        }

        // Reverse: un-standardize, exp, then remove shift
        var logValue = Engine.TensorAdd(
            Engine.TensorMultiply(Tensor<T>.FromMatrix(data), ScalerTensorOps.BroadcastRow(_logStdDev, numRows)),
            ScalerTensorOps.BroadcastRow(_logMean, numRows));
        var restored = Engine.TensorSubtract(Engine.TensorExp(logValue), ScalerTensorOps.BroadcastRow(_shift, numRows));

        var mask = ScalerTensorOps.ColumnMask<T>(numColumns, GetColumnsToProcess(numColumns));
        return ScalerTensorOps.MergeColumns(mask, restored, data);
    }

    private void FitCoreDouble(Matrix<T> data, int[] selectedCols)
    {
        int rows = data.Rows;
        int cols = data.Columns;
        var shiftVec = new Vector<T>(cols);
        var lmVec = new Vector<T>(cols);
        var lsVec = new Vector<T>(cols);
        ref double shDst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(shiftVec.AsWritableSpan()));
        ref double lmDst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(lmVec.AsWritableSpan()));
        ref double lsDst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(lsVec.AsWritableSpan()));

        double eps = NumOps.ToDouble(_epsilon);
        double stdFloor = Math.Sqrt(eps);

        bool[] selected = ArrayPool<bool>.Shared.Rent(cols);
        double[] mins = ArrayPool<double>.Shared.Rent(cols);
        double[] sums = ArrayPool<double>.Shared.Rent(cols);
        double[] sqSums = ArrayPool<double>.Shared.Rent(cols);
        int[] counts = ArrayPool<int>.Shared.Rent(cols);
        try
        {
            Array.Clear(selected, 0, cols);
            Array.Clear(sums, 0, cols);
            Array.Clear(sqSums, 0, cols);
            Array.Clear(counts, 0, cols);
            for (int c = 0; c < cols; c++)
            {
                Unsafe.Add(ref shDst, c) = 0.0;
                Unsafe.Add(ref lmDst, c) = 0.0;
                Unsafe.Add(ref lsDst, c) = 1.0;
            }
            for (int i = 0; i < selectedCols.Length; i++)
            {
                int col = selectedCols[i];
                selected[col] = true;
                mins[col] = double.MaxValue;
            }

            ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(data.AsSpan()));
            for (int r = 0; r < rows; r++)
            {
                int rowOff = r * cols;
                for (int c = 0; c < cols; c++)
                {
                    if (!selected[c]) continue;
                    double v = Unsafe.Add(ref src, rowOff + c);
                    if (!double.IsNaN(v) && v < mins[c]) mins[c] = v;
                }
            }

            for (int c = 0; c < cols; c++)
            {
                if (!selected[c]) continue;
                double min = mins[c];
                Unsafe.Add(ref shDst, c) = min > 0.0 ? 0.0 : -min + (1.0 + eps);
            }

            for (int r = 0; r < rows; r++)
            {
                int rowOff = r * cols;
                for (int c = 0; c < cols; c++)
                {
                    if (!selected[c]) continue;
                    double v = Unsafe.Add(ref src, rowOff + c);
                    if (!double.IsNaN(v))
                    {
                        double lv = Math.Log(v + Unsafe.Add(ref shDst, c));
                        if (!double.IsNaN(lv))
                        {
                            sums[c] += lv;
                            counts[c]++;
                        }
                    }
                }
            }

            for (int c = 0; c < cols; c++)
            {
                if (!selected[c]) continue;
                int n = counts[c];
                Unsafe.Add(ref lmDst, c) = n > 0 ? sums[c] / n : double.NaN;
            }

            for (int r = 0; r < rows; r++)
            {
                int rowOff = r * cols;
                for (int c = 0; c < cols; c++)
                {
                    if (!selected[c] || counts[c] == 0) continue;
                    double v = Unsafe.Add(ref src, rowOff + c);
                    if (!double.IsNaN(v))
                    {
                        double lv = Math.Log(v + Unsafe.Add(ref shDst, c));
                        if (!double.IsNaN(lv))
                        {
                            double diff = lv - Unsafe.Add(ref lmDst, c);
                            sqSums[c] += diff * diff;
                        }
                    }
                }
            }

            for (int c = 0; c < cols; c++)
            {
                if (!selected[c]) continue;
                int n = counts[c];
                double std = n > 0 ? Math.Sqrt(sqSums[c] / n) : double.NaN;
                Unsafe.Add(ref lsDst, c) = std > stdFloor ? std : stdFloor;
            }
        }
        finally
        {
            ArrayPool<bool>.Shared.Return(selected);
            ArrayPool<double>.Shared.Return(mins);
            ArrayPool<double>.Shared.Return(sums);
            ArrayPool<double>.Shared.Return(sqSums);
            ArrayPool<int>.Shared.Return(counts);
        }

        _shift = shiftVec;
        _logMean = lmVec;
        _logStdDev = lsVec;
    }

    private void FitCoreFloat(Matrix<T> data, int[] selectedCols)
    {
        int rows = data.Rows;
        int cols = data.Columns;
        var shiftVec = new Vector<T>(cols);
        var lmVec = new Vector<T>(cols);
        var lsVec = new Vector<T>(cols);
        ref float shDst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(shiftVec.AsWritableSpan()));
        ref float lmDst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(lmVec.AsWritableSpan()));
        ref float lsDst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(lsVec.AsWritableSpan()));

        float eps = (float)NumOps.ToDouble(_epsilon);
        float stdFloor = (float)Math.Sqrt(eps);

        bool[] selected = ArrayPool<bool>.Shared.Rent(cols);
        float[] mins = ArrayPool<float>.Shared.Rent(cols);
        double[] sums = ArrayPool<double>.Shared.Rent(cols);
        double[] means = ArrayPool<double>.Shared.Rent(cols);
        double[] sqSums = ArrayPool<double>.Shared.Rent(cols);
        int[] counts = ArrayPool<int>.Shared.Rent(cols);
        try
        {
            Array.Clear(selected, 0, cols);
            Array.Clear(sums, 0, cols);
            Array.Clear(sqSums, 0, cols);
            Array.Clear(counts, 0, cols);
            for (int c = 0; c < cols; c++)
            {
                Unsafe.Add(ref shDst, c) = 0f;
                Unsafe.Add(ref lmDst, c) = 0f;
                Unsafe.Add(ref lsDst, c) = 1f;
            }
            for (int i = 0; i < selectedCols.Length; i++)
            {
                int col = selectedCols[i];
                selected[col] = true;
                mins[col] = float.MaxValue;
            }

            ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(data.AsSpan()));
            for (int r = 0; r < rows; r++)
            {
                int rowOff = r * cols;
                for (int c = 0; c < cols; c++)
                {
                    if (!selected[c]) continue;
                    float v = Unsafe.Add(ref src, rowOff + c);
                    if (!float.IsNaN(v) && v < mins[c]) mins[c] = v;
                }
            }

            for (int c = 0; c < cols; c++)
            {
                if (!selected[c]) continue;
                float min = mins[c];
                Unsafe.Add(ref shDst, c) = min > 0f ? 0f : -min + (1f + eps);
            }

            for (int r = 0; r < rows; r++)
            {
                int rowOff = r * cols;
                for (int c = 0; c < cols; c++)
                {
                    if (!selected[c]) continue;
                    float v = Unsafe.Add(ref src, rowOff + c);
                    if (!float.IsNaN(v))
                    {
                        float lv = (float)Math.Log(v + Unsafe.Add(ref shDst, c));
                        if (!float.IsNaN(lv))
                        {
                            sums[c] += lv;
                            counts[c]++;
                        }
                    }
                }
            }

            for (int c = 0; c < cols; c++)
            {
                if (!selected[c]) continue;
                int n = counts[c];
                double m = n > 0 ? sums[c] / n : double.NaN;
                means[c] = m;
                Unsafe.Add(ref lmDst, c) = (float)m;
            }

            for (int r = 0; r < rows; r++)
            {
                int rowOff = r * cols;
                for (int c = 0; c < cols; c++)
                {
                    if (!selected[c] || counts[c] == 0) continue;
                    float v = Unsafe.Add(ref src, rowOff + c);
                    if (!float.IsNaN(v))
                    {
                        float lv = (float)Math.Log(v + Unsafe.Add(ref shDst, c));
                        if (!float.IsNaN(lv))
                        {
                            double diff = lv - means[c];
                            sqSums[c] += diff * diff;
                        }
                    }
                }
            }

            for (int c = 0; c < cols; c++)
            {
                if (!selected[c]) continue;
                int n = counts[c];
                float std = n > 0 ? (float)Math.Sqrt(sqSums[c] / n) : float.NaN;
                Unsafe.Add(ref lsDst, c) = std > stdFloor ? std : stdFloor;
            }
        }
        finally
        {
            ArrayPool<bool>.Shared.Return(selected);
            ArrayPool<float>.Shared.Return(mins);
            ArrayPool<double>.Shared.Return(sums);
            ArrayPool<double>.Shared.Return(means);
            ArrayPool<double>.Shared.Return(sqSums);
            ArrayPool<int>.Shared.Return(counts);
        }

        _shift = shiftVec;
        _logMean = lmVec;
        _logStdDev = lsVec;
    }

    private static Matrix<T> TransformCoreDouble(Matrix<T> data, Vector<T> shiftVec, Vector<T> lmVec, Vector<T> lsVec, int[] selectedCols)
    {
        PreprocessingFastPath.EnsureParameterWidth(lmVec, data.Columns, nameof(lmVec));
        PreprocessingFastPath.EnsureParameterWidth(lsVec, data.Columns, nameof(lsVec));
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
            ref double lmRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(lmVec.AsSpan()));
            ref double lsRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(lsVec.AsSpan()));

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
                        double v = (Math.Log(shifted) - Unsafe.Add(ref lmRef, c)) / Unsafe.Add(ref lsRef, c);
                        Unsafe.Add(ref dst, rowOff + c) = double.IsNaN(v) ? 0.0 : v;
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

    private static Matrix<T> TransformCoreFloat(Matrix<T> data, Vector<T> shiftVec, Vector<T> lmVec, Vector<T> lsVec, int[] selectedCols)
    {
        PreprocessingFastPath.EnsureParameterWidth(lmVec, data.Columns, nameof(lmVec));
        PreprocessingFastPath.EnsureParameterWidth(lsVec, data.Columns, nameof(lsVec));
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
            ref float lmRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(lmVec.AsSpan()));
            ref float lsRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(lsVec.AsSpan()));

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
                        float v = ((float)Math.Log(shifted) - Unsafe.Add(ref lmRef, c)) / Unsafe.Add(ref lsRef, c);
                        Unsafe.Add(ref dst, rowOff + c) = float.IsNaN(v) ? 0f : v;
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

    private static Matrix<T> InverseTransformCoreDouble(Matrix<T> data, Vector<T> shiftVec, Vector<T> lmVec, Vector<T> lsVec, int[] selectedCols)
    {
        PreprocessingFastPath.EnsureParameterWidth(lmVec, data.Columns, nameof(lmVec));
        PreprocessingFastPath.EnsureParameterWidth(lsVec, data.Columns, nameof(lsVec));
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
            ref double lmRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(lmVec.AsSpan()));
            ref double lsRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(lsVec.AsSpan()));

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
                    Unsafe.Add(ref dst, rowOff + c) = Math.Exp(x * Unsafe.Add(ref lsRef, c) + Unsafe.Add(ref lmRef, c)) - Unsafe.Add(ref shRef, c);
                }
            }
        }
        finally
        {
            if (selected is not null) ArrayPool<bool>.Shared.Return(selected);
        }
        return result;
    }

    private static Matrix<T> InverseTransformCoreFloat(Matrix<T> data, Vector<T> shiftVec, Vector<T> lmVec, Vector<T> lsVec, int[] selectedCols)
    {
        PreprocessingFastPath.EnsureParameterWidth(lmVec, data.Columns, nameof(lmVec));
        PreprocessingFastPath.EnsureParameterWidth(lsVec, data.Columns, nameof(lsVec));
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
            ref float lmRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(lmVec.AsSpan()));
            ref float lsRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(lsVec.AsSpan()));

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
                    Unsafe.Add(ref dst, rowOff + c) = (float)Math.Exp(x * Unsafe.Add(ref lsRef, c) + Unsafe.Add(ref lmRef, c)) - Unsafe.Add(ref shRef, c);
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
    /// <returns>The same feature names (LogMeanVarianceScaler doesn't change number of features).</returns>
    public override string[] GetFeatureNamesOut(string[]? inputFeatureNames = null)
    {
        return inputFeatureNames ?? Array.Empty<string>();
    }
}
