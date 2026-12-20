using System.Buffers;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using AiDotNet.Helpers;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Enums;
using AiDotNet.Attributes;
using AiDotNet.Preprocessing.Scalers;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Compilation;

namespace AiDotNet.Preprocessing.OutlierHandling;

/// <summary>
/// Winsorizes data by replacing extreme values with percentile bounds.
/// </summary>
/// <remarks>
/// <para>
/// Winsorizer is a statistical technique that limits extreme values in the data
/// to reduce the effect of outliers. Unlike trimming (which removes outliers),
/// Winsorization replaces them with less extreme values.
/// </para>
/// <para>
/// This is equivalent to OutlierClipper but follows the traditional Winsorization
/// terminology where you specify the percentage of data to Winsorize at each tail.
/// </para>
/// <para><b>For Beginners:</b> Winsorization is named after biostatistician Charles Winsor.
/// Instead of removing outliers, it replaces them with the nearest "normal" values:
/// - If you Winsorize at 5%, the bottom 5% of values become equal to the 5th percentile
/// - The top 5% of values become equal to the 95th percentile
///
/// This preserves sample size while reducing outlier impact.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type for calculations (e.g., float, double).</typeparam>
[ComponentType(ComponentType.Encoder)]
[PipelineStage(PipelineStage.Preprocessing)]
public class Winsorizer<T> : TransformerBase<T, Matrix<T>, Matrix<T>>
{
    private readonly double _lowerLimit;
    private readonly double _upperLimit;
    private readonly WinsorizerLimitType _limitType;

    // Fitted parameters
    private Vector<T>? _lowerBounds;
    private Vector<T>? _upperBounds;
    private int _nInputFeatures;

    /// <summary>
    /// Gets the lower limit value.
    /// </summary>
    public double LowerLimit => _lowerLimit;

    /// <summary>
    /// Gets the upper limit value.
    /// </summary>
    public double UpperLimit => _upperLimit;

    /// <summary>
    /// Gets the type of limit (percentile or IQR).
    /// </summary>
    public WinsorizerLimitType LimitType => _limitType;

    /// <summary>
    /// Gets the computed lower bounds for each feature.
    /// </summary>
    public Vector<T>? LowerBounds => _lowerBounds;

    /// <summary>
    /// Gets the computed upper bounds for each feature.
    /// </summary>
    public Vector<T>? UpperBounds => _upperBounds;

    /// <summary>
    /// Gets whether this transformer supports inverse transformation.
    /// </summary>
    public override bool SupportsInverseTransform => false;

    /// <summary>
    /// Creates a new instance of <see cref="Winsorizer{T}"/>.
    /// </summary>
    /// <param name="lowerLimit">Lower limit. For percentile type: 0-50. For IQR type: multiplier (e.g., 1.5). Defaults to 5.</param>
    /// <param name="upperLimit">Upper limit. For percentile type: 50-100. For IQR type: multiplier (e.g., 1.5). Defaults to 95.</param>
    /// <param name="limitType">Type of limits to use. Defaults to Percentile.</param>
    /// <param name="columnIndices">The column indices to Winsorize, or null for all columns.</param>
    public Winsorizer(
        double lowerLimit = 5.0,
        double upperLimit = 95.0,
        WinsorizerLimitType limitType = WinsorizerLimitType.Percentile,
        int[]? columnIndices = null)
        : base(columnIndices)
    {
        _limitType = limitType;

        if (limitType == WinsorizerLimitType.Percentile)
        {
            if (lowerLimit < 0 || lowerLimit > 50)
            {
                throw new ArgumentException("Lower percentile must be between 0 and 50.", nameof(lowerLimit));
            }

            if (upperLimit < 50 || upperLimit > 100)
            {
                throw new ArgumentException("Upper percentile must be between 50 and 100.", nameof(upperLimit));
            }

            if (lowerLimit >= upperLimit)
            {
                throw new ArgumentException("Lower limit must be less than upper limit.");
            }
        }
        else // IQR type
        {
            if (lowerLimit < 0)
            {
                throw new ArgumentException("IQR multiplier must be non-negative.", nameof(lowerLimit));
            }

            if (upperLimit < 0)
            {
                throw new ArgumentException("IQR multiplier must be non-negative.", nameof(upperLimit));
            }
        }

        _lowerLimit = lowerLimit;
        _upperLimit = upperLimit;
    }

    /// <summary>
    /// Computes the Winsorization bounds for each feature.
    /// </summary>
    /// <param name="data">The training data matrix.</param>
    protected override void FitCore(Matrix<T> data)
    {
        _nInputFeatures = data.Columns;
        if (Engine.GetType() == typeof(CpuEngine) && !GraphMode.IsActive && GradientTape<T>.Current is null
            && data.Rows > 0 && _nInputFeatures > 0)
        {
            if (typeof(T) == typeof(double))
            {
                FitCoreDouble(data, GetColumnsToProcess(_nInputFeatures));
                return;
            }
            if (typeof(T) == typeof(float))
            {
                FitCoreFloat(data, GetColumnsToProcess(_nInputFeatures));
                return;
            }
        }

        var mask = ScalerTensorOps.ColumnMask<T>(_nInputFeatures, GetColumnsToProcess(_nInputFeatures));

        // Percentile limits: linearly interpolated percentiles (numpy / pandas default); IQR limits:
        // Q1 - lower * IQR and Q3 + upper * IQR (feature-engine's Winsorizer). NaN is ignored; an empty column
        // gets 0. Pass-through columns get the widest bounds.
        Tensor<T> lower;
        Tensor<T> upper;
        if (data.Rows == 0 || _nInputFeatures == 0)
        {
            lower = new Tensor<T>(new[] { _nInputFeatures });
            upper = new Tensor<T>(new[] { _nInputFeatures });
        }
        else if (_limitType == WinsorizerLimitType.Percentile)
        {
            var x = Tensor<T>.FromMatrix(data);
            lower = Engine.TensorNanQuantile(x, _lowerLimit / 100.0, 0, false, QuantileInterpolation.Linear);
            upper = Engine.TensorNanQuantile(x, _upperLimit / 100.0, 0, false, QuantileInterpolation.Linear);
        }
        else // IQR type
        {
            var x = Tensor<T>.FromMatrix(data);
            var q1 = Engine.TensorNanQuantile(x, 0.25, 0, false, QuantileInterpolation.Linear);
            var q3 = Engine.TensorNanQuantile(x, 0.75, 0, false, QuantileInterpolation.Linear);
            var iqr = Engine.TensorSubtract(q3, q1);
            lower = Engine.TensorSubtract(q1, Engine.TensorMultiplyScalar(iqr, NumOps.FromDouble(_lowerLimit)));
            upper = Engine.TensorAdd(q3, Engine.TensorMultiplyScalar(iqr, NumOps.FromDouble(_upperLimit)));
        }

        _lowerBounds = ScalerTensorOps.MaskedParameters(mask, lower, NumOps.MinValue);
        _upperBounds = ScalerTensorOps.MaskedParameters(mask, upper, NumOps.MaxValue);
    }

    /// <summary>
    /// Winsorizes the data by replacing extreme values with bounds.
    /// </summary>
    /// <param name="data">The data to transform.</param>
    /// <returns>The Winsorized data.</returns>
    protected override Matrix<T> TransformCore(Matrix<T> data)
    {
        if (_lowerBounds is null || _upperBounds is null)
        {
            throw new InvalidOperationException("Winsorizer has not been fitted.");
        }

        ScalerTensorOps.EnsureColumnCount(data, _lowerBounds.Length);
        if (data.Rows == 0 || data.Columns == 0)
        {
            return new Matrix<T>(data.Rows, data.Columns);
        }

        if (Engine.GetType() == typeof(CpuEngine) && !GraphMode.IsActive && GradientTape<T>.Current is null)
        {
            if (typeof(T) == typeof(double))
            {
                return TransformCoreDouble(data, _lowerBounds, _upperBounds, GetColumnsToProcess(data.Columns));
            }
            if (typeof(T) == typeof(float))
            {
                return TransformCoreFloat(data, _lowerBounds, _upperBounds, GetColumnsToProcess(data.Columns));
            }
        }

        // Clip to bounds on the processed columns; the other columns pass through.
        var clipped = ScalerTensorOps.ClipColumns(Tensor<T>.FromMatrix(data), _lowerBounds, _upperBounds);
        var mask = ScalerTensorOps.ColumnMask<T>(data.Columns, GetColumnsToProcess(data.Columns));
        return ScalerTensorOps.MergeColumns(mask, clipped, data);
    }

    private void FitCoreDouble(Matrix<T> data, int[] selectedCols)
    {
        int rows = data.Rows;
        int cols = data.Columns;
        var lowVec = new Vector<T>(cols);
        var highVec = new Vector<T>(cols);
        ref double lDst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(lowVec.AsWritableSpan()));
        ref double uDst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(highVec.AsWritableSpan()));
        for (int c = 0; c < cols; c++)
        {
            Unsafe.Add(ref lDst, c) = double.MinValue;
            Unsafe.Add(ref uDst, c) = double.MaxValue;
        }

        double[] buf = ArrayPool<double>.Shared.Rent(rows);
        try
        {
            ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(data.AsSpan()));
            bool isPct = _limitType == WinsorizerLimitType.Percentile;
            double qLow = isPct ? _lowerLimit / 100.0 : 0.25;
            double qHigh = isPct ? _upperLimit / 100.0 : 0.75;

            for (int i = 0; i < selectedCols.Length; i++)
            {
                int col = selectedCols[i];
                int count = 0;
                for (int r = 0; r < rows; r++)
                {
                    double v = Unsafe.Add(ref src, r * cols + col);
                    if (!double.IsNaN(v)) buf[count++] = v;
                }

                if (count == 0)
                {
                    Unsafe.Add(ref lDst, col) = double.NaN;
                    Unsafe.Add(ref uDst, col) = double.NaN;
                    continue;
                }

                Array.Sort(buf, 0, count);
                double lo = LinearQuantileDouble(buf, count, qLow);
                double hi = LinearQuantileDouble(buf, count, qHigh);
                if (!isPct)
                {
                    double iqr = hi - lo;
                    lo -= _lowerLimit * iqr;
                    hi += _upperLimit * iqr;
                }
                Unsafe.Add(ref lDst, col) = lo;
                Unsafe.Add(ref uDst, col) = hi;
            }
        }
        finally
        {
            ArrayPool<double>.Shared.Return(buf);
        }

        _lowerBounds = lowVec;
        _upperBounds = highVec;
    }

    private void FitCoreFloat(Matrix<T> data, int[] selectedCols)
    {
        int rows = data.Rows;
        int cols = data.Columns;
        var lowVec = new Vector<T>(cols);
        var highVec = new Vector<T>(cols);
        ref float lDst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(lowVec.AsWritableSpan()));
        ref float uDst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(highVec.AsWritableSpan()));
        for (int c = 0; c < cols; c++)
        {
            Unsafe.Add(ref lDst, c) = float.MinValue;
            Unsafe.Add(ref uDst, c) = float.MaxValue;
        }

        float[] buf = ArrayPool<float>.Shared.Rent(rows);
        try
        {
            ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(data.AsSpan()));
            bool isPct = _limitType == WinsorizerLimitType.Percentile;
            double qLow = isPct ? _lowerLimit / 100.0 : 0.25;
            double qHigh = isPct ? _upperLimit / 100.0 : 0.75;
            float lowMult = (float)_lowerLimit;
            float highMult = (float)_upperLimit;

            for (int i = 0; i < selectedCols.Length; i++)
            {
                int col = selectedCols[i];
                int count = 0;
                for (int r = 0; r < rows; r++)
                {
                    float v = Unsafe.Add(ref src, r * cols + col);
                    if (!float.IsNaN(v)) buf[count++] = v;
                }

                if (count == 0)
                {
                    Unsafe.Add(ref lDst, col) = float.NaN;
                    Unsafe.Add(ref uDst, col) = float.NaN;
                    continue;
                }

                Array.Sort(buf, 0, count);
                float lo = LinearQuantileFloat(buf, count, qLow);
                float hi = LinearQuantileFloat(buf, count, qHigh);
                if (!isPct)
                {
                    float iqr = hi - lo;
                    lo -= lowMult * iqr;
                    hi += highMult * iqr;
                }
                Unsafe.Add(ref lDst, col) = lo;
                Unsafe.Add(ref uDst, col) = hi;
            }
        }
        finally
        {
            ArrayPool<float>.Shared.Return(buf);
        }

        _lowerBounds = lowVec;
        _upperBounds = highVec;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static double LinearQuantileDouble(double[] sorted, int count, double q)
    {
        // Same form as the reference TensorNanQuantile (Linear): (1 - w) * x[floor] + w * x[ceil]. The weighted
        // endpoints cannot overflow for finite inputs (the difference form overflows for opposite-sign extremes)
        // and an integral position reads a single element (no 0 * Infinity from a neighbour).
        double pos = q * (count - 1);
        int lo = (int)Math.Floor(pos);
        int hi = (int)Math.Ceiling(pos);
        double w = pos - lo;
        return (1 - w) * sorted[lo] + w * sorted[hi];
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static float LinearQuantileFloat(float[] sorted, int count, double q)
    {
        // Evaluated in double and narrowed once, as the reference TensorNanQuantile does.
        double pos = q * (count - 1);
        int lo = (int)Math.Floor(pos);
        int hi = (int)Math.Ceiling(pos);
        double w = pos - lo;
        return (float)((1 - w) * (double)sorted[lo] + w * (double)sorted[hi]);
    }

    private static Matrix<T> TransformCoreDouble(Matrix<T> data, Vector<T> lowVec, Vector<T> highVec, int[] selectedCols)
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
            ref double lRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(lowVec.AsSpan()));
            ref double uRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(highVec.AsSpan()));

            for (int r = 0; r < rows; r++)
            {
                int rowOff = r * cols;
                for (int c = 0; c < cols; c++)
                {
                    double v = Unsafe.Add(ref src, rowOff + c);
                    if (selected is null || selected[c])
                    {
                        double hi = Unsafe.Add(ref uRef, c);
                        double lo = Unsafe.Add(ref lRef, c);
                        if (v > hi) v = hi;
                        if (v < lo) v = lo;
                    }
                    Unsafe.Add(ref dst, rowOff + c) = v;
                }
            }
        }
        finally
        {
            if (selected is not null) ArrayPool<bool>.Shared.Return(selected);
        }
        return result;
    }

    private static Matrix<T> TransformCoreFloat(Matrix<T> data, Vector<T> lowVec, Vector<T> highVec, int[] selectedCols)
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
            ref float lRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(lowVec.AsSpan()));
            ref float uRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(highVec.AsSpan()));

            for (int r = 0; r < rows; r++)
            {
                int rowOff = r * cols;
                for (int c = 0; c < cols; c++)
                {
                    float v = Unsafe.Add(ref src, rowOff + c);
                    if (selected is null || selected[c])
                    {
                        float hi = Unsafe.Add(ref uRef, c);
                        float lo = Unsafe.Add(ref lRef, c);
                        if (v > hi) v = hi;
                        if (v < lo) v = lo;
                    }
                    Unsafe.Add(ref dst, rowOff + c) = v;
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
    /// Inverse transformation is not supported.
    /// </summary>
    protected override Matrix<T> InverseTransformCore(Matrix<T> data)
    {
        throw new NotSupportedException("Winsorizer does not support inverse transformation.");
    }

    /// <summary>
    /// Gets the output feature names after transformation.
    /// </summary>
    public override string[] GetFeatureNamesOut(string[]? inputFeatureNames = null)
    {
        return inputFeatureNames ?? Array.Empty<string>();
    }
}

/// <summary>
/// Specifies how Winsorization limits are calculated.
/// </summary>
public enum WinsorizerLimitType
{
    /// <summary>
    /// Use percentile values directly (e.g., 5th and 95th percentile).
    /// </summary>
    Percentile,

    /// <summary>
    /// Use IQR-based limits (Q1 - k*IQR, Q3 + k*IQR where k is the limit value).
    /// </summary>
    IQR
}
