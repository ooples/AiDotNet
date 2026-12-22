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
/// Clips outliers using the Interquartile Range (IQR) method.
/// </summary>
/// <remarks>
/// <para>
/// IQRClipper identifies outliers using the IQR method:
/// - Lower bound = Q1 - k * IQR
/// - Upper bound = Q3 + k * IQR
/// where IQR = Q3 - Q1 and k is the multiplier (default 1.5).
/// </para>
/// <para>
/// This is the same method used in box plots for identifying outliers.
/// A multiplier of 1.5 identifies "mild" outliers, while 3.0 identifies "extreme" outliers.
/// </para>
/// <para><b>For Beginners:</b> The IQR is the range where the middle 50% of data falls.
/// Values outside 1.5× this range are considered outliers:
/// - Q1 (25th percentile): 25% of data is below this value
/// - Q3 (75th percentile): 75% of data is below this value
/// - IQR = Q3 - Q1: The spread of the middle 50%
/// - Outliers: Values below Q1 - 1.5×IQR or above Q3 + 1.5×IQR
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type for calculations (e.g., float, double).</typeparam>
[ComponentType(ComponentType.Encoder)]
[PipelineStage(PipelineStage.Preprocessing)]
public class IQRClipper<T> : TransformerBase<T, Matrix<T>, Matrix<T>>
{
    private readonly double _multiplier;

    // Fitted parameters
    private Vector<T>? _lowerBounds;
    private Vector<T>? _upperBounds;
    private Vector<T>? _q1Values;
    private Vector<T>? _q3Values;
    private Vector<T>? _iqrValues;

    /// <summary>
    /// Gets the IQR multiplier for determining outlier boundaries.
    /// </summary>
    public double Multiplier => _multiplier;

    /// <summary>
    /// Gets the fitted lower bounds for each feature.
    /// </summary>
    public Vector<T>? LowerBounds => _lowerBounds;

    /// <summary>
    /// Gets the fitted upper bounds for each feature.
    /// </summary>
    public Vector<T>? UpperBounds => _upperBounds;

    /// <summary>
    /// Gets the Q1 (25th percentile) values for each feature.
    /// </summary>
    public Vector<T>? Q1Values => _q1Values;

    /// <summary>
    /// Gets the Q3 (75th percentile) values for each feature.
    /// </summary>
    public Vector<T>? Q3Values => _q3Values;

    /// <summary>
    /// Gets the IQR values for each feature.
    /// </summary>
    public Vector<T>? IQRValues => _iqrValues;

    /// <summary>
    /// Gets whether this transformer supports inverse transformation.
    /// </summary>
    public override bool SupportsInverseTransform => false;

    /// <summary>
    /// Creates a new instance of <see cref="IQRClipper{T}"/>.
    /// </summary>
    /// <param name="multiplier">The IQR multiplier (default 1.5 for mild outliers, 3.0 for extreme).</param>
    /// <param name="columnIndices">The column indices to clip, or null for all columns.</param>
    public IQRClipper(
        double multiplier = 1.5,
        int[]? columnIndices = null)
        : base(columnIndices)
    {
        if (multiplier <= 0)
        {
            throw new ArgumentException("Multiplier must be positive.", nameof(multiplier));
        }

        _multiplier = multiplier;
    }

    /// <summary>
    /// Fits the clipper by computing IQR bounds for each feature.
    /// </summary>
    /// <param name="data">The training data matrix.</param>
    protected override void FitCore(Matrix<T> data)
    {
        int numColumns = data.Columns;
        if (Engine.GetType() == typeof(CpuEngine) && !GraphMode.IsActive && GradientTape<T>.Current is null
            && data.Rows > 0 && numColumns > 0)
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
        T zero = NumOps.Zero;

        // Q1 / Q3 are the linearly interpolated 25th / 75th percentiles (numpy's default), ignoring NaN; an
        // empty column gets 0.
        Tensor<T> q1;
        Tensor<T> q3;
        if (data.Rows == 0 || numColumns == 0)
        {
            q1 = new Tensor<T>(new[] { numColumns });
            q3 = new Tensor<T>(new[] { numColumns });
        }
        else
        {
            var x = Tensor<T>.FromMatrix(data);
            q1 = Engine.TensorNanQuantile(x, 0.25, 0, false, QuantileInterpolation.Linear);
            q3 = Engine.TensorNanQuantile(x, 0.75, 0, false, QuantileInterpolation.Linear);
        }

        var iqr = Engine.TensorSubtract(q3, q1);
        var spread = Engine.TensorMultiplyScalar(iqr, NumOps.FromDouble(_multiplier));
        _q1Values = ScalerTensorOps.MaskedParameters(mask, q1, zero);
        _q3Values = ScalerTensorOps.MaskedParameters(mask, q3, zero);
        _iqrValues = ScalerTensorOps.MaskedParameters(mask, iqr, zero);

        // Non-processed columns get infinite bounds (no clipping).
        _lowerBounds = ScalerTensorOps.MaskedParameters(
            mask, Engine.TensorSubtract(q1, spread), NumOps.FromDouble(double.NegativeInfinity));
        _upperBounds = ScalerTensorOps.MaskedParameters(
            mask, Engine.TensorAdd(q3, spread), NumOps.FromDouble(double.PositiveInfinity));
    }

    /// <summary>
    /// Transforms the data by clipping values outside IQR bounds.
    /// </summary>
    /// <param name="data">The data to transform.</param>
    /// <returns>The transformed data with outliers clipped.</returns>
    protected override Matrix<T> TransformCore(Matrix<T> data)
    {
        if (_lowerBounds is null || _upperBounds is null)
        {
            throw new InvalidOperationException("IQRClipper has not been fitted.");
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
                return TransformCoreDouble(data, _lowerBounds, _upperBounds);
            }
            if (typeof(T) == typeof(float))
            {
                return TransformCoreFloat(data, _lowerBounds, _upperBounds);
            }
        }

        return ScalerTensorOps.ClipColumns(Tensor<T>.FromMatrix(data), _lowerBounds, _upperBounds).ToMatrix();
    }

    /// <summary>
    /// Inverse transformation is not supported.
    /// </summary>
    protected override Matrix<T> InverseTransformCore(Matrix<T> data)
    {
        throw new NotSupportedException("IQRClipper does not support inverse transformation.");
    }

    /// <summary>
    /// Gets the output feature names after transformation.
    /// </summary>
    public override string[] GetFeatureNamesOut(string[]? inputFeatureNames = null)
    {
        return inputFeatureNames ?? Array.Empty<string>();
    }

    /// <summary>
    /// Gets a mask indicating which values are outliers in the input data.
    /// </summary>
    /// <param name="data">The data to check for outliers.</param>
    /// <returns>A boolean matrix where true indicates an outlier.</returns>
    public bool[,] GetOutlierMask(Matrix<T> data)
    {
        if (_lowerBounds is null || _upperBounds is null)
        {
            throw new InvalidOperationException("IQRClipper has not been fitted.");
        }

        ScalerTensorOps.EnsureColumnCount(data, _lowerBounds.Length);
        if (data.Rows == 0 || data.Columns == 0)
        {
            return new bool[data.Rows, data.Columns];
        }

        if (Engine.GetType() == typeof(CpuEngine) && !GraphMode.IsActive && GradientTape<T>.Current is null)
        {
            if (typeof(T) == typeof(double))
            {
                return GetOutlierMaskDouble(data, _lowerBounds, _upperBounds);
            }
            if (typeof(T) == typeof(float))
            {
                return GetOutlierMaskFloat(data, _lowerBounds, _upperBounds);
            }
        }

        return ScalerTensorOps.ToBoolMatrix(
            ScalerTensorOps.OutsideMask(Tensor<T>.FromMatrix(data), _lowerBounds, _upperBounds));
    }

    /// <summary>
    /// Counts the number of outliers per feature.
    /// </summary>
    /// <param name="data">The data to analyze.</param>
    /// <returns>Array of outlier counts per feature.</returns>
    public int[] CountOutliersPerFeature(Matrix<T> data)
    {
        if (_lowerBounds is null || _upperBounds is null)
        {
            throw new InvalidOperationException("IQRClipper has not been fitted.");
        }

        ScalerTensorOps.EnsureColumnCount(data, _lowerBounds.Length);
        if (data.Rows == 0 || data.Columns == 0)
        {
            return new int[data.Columns];
        }

        if (Engine.GetType() == typeof(CpuEngine) && !GraphMode.IsActive && GradientTape<T>.Current is null)
        {
            if (typeof(T) == typeof(double))
            {
                return CountOutliersDouble(data, _lowerBounds, _upperBounds);
            }
            if (typeof(T) == typeof(float))
            {
                return CountOutliersFloat(data, _lowerBounds, _upperBounds);
            }
        }

        return ScalerTensorOps.CountPerColumn(
            ScalerTensorOps.OutsideMask(Tensor<T>.FromMatrix(data), _lowerBounds, _upperBounds));
    }

    private void FitCoreDouble(Matrix<T> data, int[] selectedCols)
    {
        int rows = data.Rows;
        int cols = data.Columns;
        var q1Vec = new Vector<T>(cols);
        var q3Vec = new Vector<T>(cols);
        var iqrVec = new Vector<T>(cols);
        var lowVec = new Vector<T>(cols);
        var highVec = new Vector<T>(cols);
        ref double q1Dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(q1Vec.AsWritableSpan()));
        ref double q3Dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(q3Vec.AsWritableSpan()));
        ref double iqrDst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(iqrVec.AsWritableSpan()));
        ref double lDst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(lowVec.AsWritableSpan()));
        ref double uDst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(highVec.AsWritableSpan()));
        for (int c = 0; c < cols; c++)
        {
            Unsafe.Add(ref q1Dst, c) = 0.0;
            Unsafe.Add(ref q3Dst, c) = 0.0;
            Unsafe.Add(ref iqrDst, c) = 0.0;
            Unsafe.Add(ref lDst, c) = double.NegativeInfinity;
            Unsafe.Add(ref uDst, c) = double.PositiveInfinity;
        }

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
                    Unsafe.Add(ref q1Dst, col) = double.NaN;
                    Unsafe.Add(ref q3Dst, col) = double.NaN;
                    Unsafe.Add(ref iqrDst, col) = double.NaN;
                    Unsafe.Add(ref lDst, col) = double.NaN;
                    Unsafe.Add(ref uDst, col) = double.NaN;
                    continue;
                }

                Array.Sort(buf, 0, count);
                double q1 = LinearQuantileDouble(buf, count, 0.25);
                double q3 = LinearQuantileDouble(buf, count, 0.75);
                double iqr = q3 - q1;
                double spread = iqr * _multiplier;
                Unsafe.Add(ref q1Dst, col) = q1;
                Unsafe.Add(ref q3Dst, col) = q3;
                Unsafe.Add(ref iqrDst, col) = iqr;
                Unsafe.Add(ref lDst, col) = q1 - spread;
                Unsafe.Add(ref uDst, col) = q3 + spread;
            }
        }
        finally
        {
            ArrayPool<double>.Shared.Return(buf);
        }

        _q1Values = q1Vec;
        _q3Values = q3Vec;
        _iqrValues = iqrVec;
        _lowerBounds = lowVec;
        _upperBounds = highVec;
    }

    private void FitCoreFloat(Matrix<T> data, int[] selectedCols)
    {
        int rows = data.Rows;
        int cols = data.Columns;
        var q1Vec = new Vector<T>(cols);
        var q3Vec = new Vector<T>(cols);
        var iqrVec = new Vector<T>(cols);
        var lowVec = new Vector<T>(cols);
        var highVec = new Vector<T>(cols);
        ref float q1Dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(q1Vec.AsWritableSpan()));
        ref float q3Dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(q3Vec.AsWritableSpan()));
        ref float iqrDst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(iqrVec.AsWritableSpan()));
        ref float lDst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(lowVec.AsWritableSpan()));
        ref float uDst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(highVec.AsWritableSpan()));
        for (int c = 0; c < cols; c++)
        {
            Unsafe.Add(ref q1Dst, c) = 0f;
            Unsafe.Add(ref q3Dst, c) = 0f;
            Unsafe.Add(ref iqrDst, c) = 0f;
            Unsafe.Add(ref lDst, c) = float.NegativeInfinity;
            Unsafe.Add(ref uDst, c) = float.PositiveInfinity;
        }

        float mult = (float)_multiplier;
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
                    Unsafe.Add(ref q1Dst, col) = float.NaN;
                    Unsafe.Add(ref q3Dst, col) = float.NaN;
                    Unsafe.Add(ref iqrDst, col) = float.NaN;
                    Unsafe.Add(ref lDst, col) = float.NaN;
                    Unsafe.Add(ref uDst, col) = float.NaN;
                    continue;
                }

                Array.Sort(buf, 0, count);
                float q1 = LinearQuantileFloat(buf, count, 0.25);
                float q3 = LinearQuantileFloat(buf, count, 0.75);
                float iqr = q3 - q1;
                float spread = iqr * mult;
                Unsafe.Add(ref q1Dst, col) = q1;
                Unsafe.Add(ref q3Dst, col) = q3;
                Unsafe.Add(ref iqrDst, col) = iqr;
                Unsafe.Add(ref lDst, col) = q1 - spread;
                Unsafe.Add(ref uDst, col) = q3 + spread;
            }
        }
        finally
        {
            ArrayPool<float>.Shared.Return(buf);
        }

        _q1Values = q1Vec;
        _q3Values = q3Vec;
        _iqrValues = iqrVec;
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

    private static Matrix<T> TransformCoreDouble(Matrix<T> data, Vector<T> lowVec, Vector<T> highVec)
    {
        int rows = data.Rows;
        int cols = data.Columns;
        var result = new Matrix<T>(rows, cols);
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
                double hi = Unsafe.Add(ref uRef, c);
                double lo = Unsafe.Add(ref lRef, c);
                if (v > hi) v = hi;
                if (v < lo) v = lo;
                Unsafe.Add(ref dst, rowOff + c) = v;
            }
        }
        return result;
    }

    private static Matrix<T> TransformCoreFloat(Matrix<T> data, Vector<T> lowVec, Vector<T> highVec)
    {
        int rows = data.Rows;
        int cols = data.Columns;
        var result = new Matrix<T>(rows, cols);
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
                float hi = Unsafe.Add(ref uRef, c);
                float lo = Unsafe.Add(ref lRef, c);
                if (v > hi) v = hi;
                if (v < lo) v = lo;
                Unsafe.Add(ref dst, rowOff + c) = v;
            }
        }
        return result;
    }

    private static bool[,] GetOutlierMaskDouble(Matrix<T> data, Vector<T> lowVec, Vector<T> highVec)
    {
        int rows = data.Rows;
        int cols = data.Columns;
        var result = new bool[rows, cols];
        ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(data.AsSpan()));
        ref double lRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(lowVec.AsSpan()));
        ref double uRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(highVec.AsSpan()));
        for (int r = 0; r < rows; r++)
        {
            int rowOff = r * cols;
            for (int c = 0; c < cols; c++)
            {
                double v = Unsafe.Add(ref src, rowOff + c);
                result[r, c] = v < Unsafe.Add(ref lRef, c) || v > Unsafe.Add(ref uRef, c);
            }
        }
        return result;
    }

    private static bool[,] GetOutlierMaskFloat(Matrix<T> data, Vector<T> lowVec, Vector<T> highVec)
    {
        int rows = data.Rows;
        int cols = data.Columns;
        var result = new bool[rows, cols];
        ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(data.AsSpan()));
        ref float lRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(lowVec.AsSpan()));
        ref float uRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(highVec.AsSpan()));
        for (int r = 0; r < rows; r++)
        {
            int rowOff = r * cols;
            for (int c = 0; c < cols; c++)
            {
                float v = Unsafe.Add(ref src, rowOff + c);
                result[r, c] = v < Unsafe.Add(ref lRef, c) || v > Unsafe.Add(ref uRef, c);
            }
        }
        return result;
    }

    private static int[] CountOutliersDouble(Matrix<T> data, Vector<T> lowVec, Vector<T> highVec)
    {
        int rows = data.Rows;
        int cols = data.Columns;
        var counts = new int[cols];
        ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(data.AsSpan()));
        ref double lRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(lowVec.AsSpan()));
        ref double uRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(highVec.AsSpan()));
        for (int r = 0; r < rows; r++)
        {
            int rowOff = r * cols;
            for (int c = 0; c < cols; c++)
            {
                double v = Unsafe.Add(ref src, rowOff + c);
                if (v < Unsafe.Add(ref lRef, c) || v > Unsafe.Add(ref uRef, c)) counts[c]++;
            }
        }
        return counts;
    }

    private static int[] CountOutliersFloat(Matrix<T> data, Vector<T> lowVec, Vector<T> highVec)
    {
        int rows = data.Rows;
        int cols = data.Columns;
        var counts = new int[cols];
        ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(data.AsSpan()));
        ref float lRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(lowVec.AsSpan()));
        ref float uRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(highVec.AsSpan()));
        for (int r = 0; r < rows; r++)
        {
            int rowOff = r * cols;
            for (int c = 0; c < cols; c++)
            {
                float v = Unsafe.Add(ref src, rowOff + c);
                if (v < Unsafe.Add(ref lRef, c) || v > Unsafe.Add(ref uRef, c)) counts[c]++;
            }
        }
        return counts;
    }
}
