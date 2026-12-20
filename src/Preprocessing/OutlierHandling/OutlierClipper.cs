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
/// Clips outliers to specified percentile bounds.
/// </summary>
/// <remarks>
/// <para>
/// OutlierClipper clips values below a lower percentile and above an upper percentile
/// to those percentile values. This reduces the impact of extreme outliers while
/// preserving the overall data distribution.
/// </para>
/// <para><b>For Beginners:</b> Outliers are extreme values that are far from most of your data.
/// They can distort your model's learning. Clipping replaces extreme values with more
/// reasonable bounds:
/// - Values below the 1st percentile → replaced with 1st percentile value
/// - Values above the 99th percentile → replaced with 99th percentile value
///
/// Example: Income data where most people earn $30K-$200K but a few billionaires
/// would be clipped to prevent the model from being skewed by extreme wealth.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type for calculations (e.g., float, double).</typeparam>
[ComponentType(ComponentType.Encoder)]
[PipelineStage(PipelineStage.Preprocessing)]
public class OutlierClipper<T> : TransformerBase<T, Matrix<T>, Matrix<T>>
{
    private readonly double _lowerPercentile;
    private readonly double _upperPercentile;

    // Fitted parameters
    private Vector<T>? _lowerBounds;
    private Vector<T>? _upperBounds;
    private int _nInputFeatures;

    /// <summary>
    /// Gets the lower percentile (values below this are clipped).
    /// </summary>
    public double LowerPercentile => _lowerPercentile;

    /// <summary>
    /// Gets the upper percentile (values above this are clipped).
    /// </summary>
    public double UpperPercentile => _upperPercentile;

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
    /// Creates a new instance of <see cref="OutlierClipper{T}"/>.
    /// </summary>
    /// <param name="lowerPercentile">Lower percentile bound (0-100). Values below are clipped. Defaults to 1.</param>
    /// <param name="upperPercentile">Upper percentile bound (0-100). Values above are clipped. Defaults to 99.</param>
    /// <param name="columnIndices">The column indices to clip, or null for all columns.</param>
    public OutlierClipper(
        double lowerPercentile = 1.0,
        double upperPercentile = 99.0,
        int[]? columnIndices = null)
        : base(columnIndices)
    {
        if (lowerPercentile < 0 || lowerPercentile > 100)
        {
            throw new ArgumentException("Lower percentile must be between 0 and 100.", nameof(lowerPercentile));
        }

        if (upperPercentile < 0 || upperPercentile > 100)
        {
            throw new ArgumentException("Upper percentile must be between 0 and 100.", nameof(upperPercentile));
        }

        if (lowerPercentile >= upperPercentile)
        {
            throw new ArgumentException("Lower percentile must be less than upper percentile.");
        }

        _lowerPercentile = lowerPercentile;
        _upperPercentile = upperPercentile;
    }

    /// <summary>
    /// Computes the percentile bounds for each feature.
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

        // Linearly interpolated percentiles (numpy's default), ignoring NaN; an empty column gets 0.
        // Pass-through columns get the widest bounds.
        Tensor<T> lower;
        Tensor<T> upper;
        if (data.Rows == 0 || _nInputFeatures == 0)
        {
            lower = new Tensor<T>(new[] { _nInputFeatures });
            upper = new Tensor<T>(new[] { _nInputFeatures });
        }
        else
        {
            var x = Tensor<T>.FromMatrix(data);
            lower = Engine.TensorNanQuantile(x, _lowerPercentile / 100.0, 0, false, QuantileInterpolation.Linear);
            upper = Engine.TensorNanQuantile(x, _upperPercentile / 100.0, 0, false, QuantileInterpolation.Linear);
        }

        _lowerBounds = ScalerTensorOps.MaskedParameters(mask, lower, NumOps.MinValue);
        _upperBounds = ScalerTensorOps.MaskedParameters(mask, upper, NumOps.MaxValue);
    }

    /// <summary>
    /// Clips values to the computed percentile bounds.
    /// </summary>
    /// <param name="data">The data to transform.</param>
    /// <returns>The data with outliers clipped.</returns>
    protected override Matrix<T> TransformCore(Matrix<T> data)
    {
        if (_lowerBounds is null || _upperBounds is null)
        {
            throw new InvalidOperationException("Clipper has not been fitted.");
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

        double qLow = _lowerPercentile / 100.0;
        double qHigh = _upperPercentile / 100.0;
        double[] buf = ArrayPool<double>.Shared.Rent(rows);
        try
        {
            ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(data.AsSpan()));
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
                Unsafe.Add(ref lDst, col) = LinearQuantileDouble(buf, count, qLow);
                Unsafe.Add(ref uDst, col) = LinearQuantileDouble(buf, count, qHigh);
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

        double qLow = _lowerPercentile / 100.0;
        double qHigh = _upperPercentile / 100.0;
        float[] buf = ArrayPool<float>.Shared.Rent(rows);
        try
        {
            ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(data.AsSpan()));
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
                Unsafe.Add(ref lDst, col) = LinearQuantileFloat(buf, count, qLow);
                Unsafe.Add(ref uDst, col) = LinearQuantileFloat(buf, count, qHigh);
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
        throw new NotSupportedException("OutlierClipper does not support inverse transformation.");
    }

    /// <summary>
    /// Gets the output feature names after transformation.
    /// </summary>
    public override string[] GetFeatureNamesOut(string[]? inputFeatureNames = null)
    {
        return inputFeatureNames ?? Array.Empty<string>();
    }
}
