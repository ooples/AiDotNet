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
/// Clips outliers based on Median Absolute Deviation (MAD) bounds.
/// </summary>
/// <remarks>
/// <para>
/// MADClipper identifies outliers using the Median Absolute Deviation, which is more robust
/// to outliers than standard deviation-based methods. Values with modified Z-scores exceeding
/// the threshold are clipped to the boundary values.
/// </para>
/// <para>
/// <b>How It Works:</b>
/// For each feature:
/// 1. Calculate the median
/// 2. Calculate MAD = median(|x - median|)
/// 3. Calculate modified Z-score = 0.6745 * (x - median) / MAD
/// 4. Clip values where |modified Z-score| > threshold
/// </para>
/// <para>
/// <b>Why MAD is Better Than Z-Score for Outliers:</b>
/// The traditional Z-score uses mean and standard deviation, which are themselves
/// affected by outliers. MAD uses medians, which are resistant to extreme values.
/// This makes MAD better at detecting outliers when your data already contains
/// significant outliers.
/// </para>
/// <para>
/// <b>For Beginners:</b> Think of the median as the "middle value" when you sort your data.
/// MAD measures how spread out your data is from this middle value. Unlike the average,
/// the median isn't pulled toward extreme values, so MAD gives a more reliable measure
/// of spread when outliers are present.
/// </para>
/// <para>
/// <b>Common Thresholds:</b>
/// - 2.5: Aggressive (more values treated as outliers)
/// - 3.5: Standard (recommended default)
/// - 5.0: Conservative (only extreme outliers)
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type for calculations (e.g., float, double).</typeparam>
[ComponentType(ComponentType.Encoder)]
[PipelineStage(PipelineStage.Preprocessing)]
public class MADClipper<T> : TransformerBase<T, Matrix<T>, Matrix<T>>
{
    /// <summary>
    /// Constant for converting MAD to a consistent estimate of the standard deviation for normal data:
    /// 1 / Phi^-1(3/4) = 1.4826022185..., the factor scipy.stats.median_abs_deviation(scale='normal') uses.
    /// </summary>
    private const double MADScaleFactor = 1.0 / ModifiedZScoreConstant;

    /// <summary>
    /// The constant of Iglewicz and Hoaglin's modified Z-score: the 0.75 quantile of the standard normal,
    /// Phi^-1(3/4) (published rounded to 0.6745), so k * (x - median) / MAD is comparable to a Z-score.
    /// </summary>
    private const double ModifiedZScoreConstant = 0.6744897501960817;

    private readonly double _threshold;

    // Fitted parameters
    private Vector<T>? _medians;
    private Vector<T>? _mads;
    private Vector<T>? _lowerBounds;
    private Vector<T>? _upperBounds;
    private int _nInputFeatures;

    /// <summary>
    /// Gets the modified Z-score threshold for clipping.
    /// </summary>
    public double Threshold => _threshold;

    /// <summary>
    /// Gets the computed medians for each feature.
    /// </summary>
    public Vector<T>? Medians => _medians;

    /// <summary>
    /// Gets the computed MAD values for each feature.
    /// </summary>
    public Vector<T>? MADs => _mads;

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
    /// Creates a new instance of <see cref="MADClipper{T}"/>.
    /// </summary>
    /// <param name="threshold">The modified Z-score threshold. Values beyond this are clipped. Defaults to 3.5.</param>
    /// <param name="columnIndices">The column indices to clip, or null for all columns.</param>
    public MADClipper(double threshold = 3.5, int[]? columnIndices = null)
        : base(columnIndices)
    {
        if (threshold <= 0)
        {
            throw new ArgumentException("Threshold must be positive.", nameof(threshold));
        }

        _threshold = threshold;
    }

    /// <summary>
    /// Computes the median and MAD for each feature.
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

        // Median and MAD = median(|x - median|), ignoring NaN; an empty column gets 0.
        Tensor<T> median;
        Tensor<T> mad;
        if (data.Rows == 0 || _nInputFeatures == 0)
        {
            median = new Tensor<T>(new[] { _nInputFeatures });
            mad = new Tensor<T>(new[] { _nInputFeatures });
        }
        else
        {
            var x = Tensor<T>.FromMatrix(data);
            median = Engine.TensorNanQuantile(x, 0.5, 0, false, QuantileInterpolation.Linear);
            var deviation = Engine.TensorAbs(Engine.TensorSubtract(x, ScalerTensorOps.BroadcastRow(median, data.Rows)));
            mad = Engine.TensorNanQuantile(deviation, 0.5, 0, false, QuantileInterpolation.Linear);
        }

        _medians = ScalerTensorOps.MaskedParameters(mask, median, NumOps.Zero);
        _mads = ScalerTensorOps.MaskedParameters(mask, mad, NumOps.One);

        // Modified Z-score = Phi^-1(3/4) * (x - median) / MAD, so |M| <= threshold means
        // x in median -/+ threshold * MAD / Phi^-1(3/4). A zero MAD (all values equal) and the pass-through
        // columns get the widest bounds (no clipping).
        var spread = Engine.TensorMultiplyScalar(mad, NumOps.FromDouble(_threshold * MADScaleFactor));
        var clips = Engine.TensorMultiply(mask, Engine.TensorGreaterThan(mad, NumOps.Zero));
        _lowerBounds = ScalerTensorOps.MaskedParameters(clips, Engine.TensorSubtract(median, spread), NumOps.MinValue);
        _upperBounds = ScalerTensorOps.MaskedParameters(clips, Engine.TensorAdd(median, spread), NumOps.MaxValue);
    }

    /// <summary>
    /// Clips values to the computed MAD bounds.
    /// </summary>
    /// <param name="data">The data to transform.</param>
    /// <returns>The data with outliers clipped.</returns>
    protected override Matrix<T> TransformCore(Matrix<T> data)
    {
        if (_lowerBounds is null || _upperBounds is null)
        {
            throw new InvalidOperationException("MADClipper has not been fitted.");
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

    /// <summary>
    /// Inverse transformation is not supported.
    /// </summary>
    protected override Matrix<T> InverseTransformCore(Matrix<T> data)
    {
        throw new NotSupportedException("MADClipper does not support inverse transformation.");
    }

    /// <summary>
    /// Gets the output feature names after transformation.
    /// </summary>
    public override string[] GetFeatureNamesOut(string[]? inputFeatureNames = null)
    {
        return inputFeatureNames ?? Array.Empty<string>();
    }

    /// <summary>
    /// Calculates the modified Z-scores for all values in the data.
    /// </summary>
    /// <param name="data">The data to calculate modified Z-scores for.</param>
    /// <returns>A matrix of modified Z-scores.</returns>
    public Matrix<T> GetModifiedZScores(Matrix<T> data)
    {
        if (_medians is null || _mads is null)
        {
            throw new InvalidOperationException("MADClipper has not been fitted.");
        }

        ScalerTensorOps.EnsureColumnCount(data, _medians.Length);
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
                return GetModifiedZScoresDouble(data, _medians, _mads, GetColumnsToProcess(numColumns));
            }
            if (typeof(T) == typeof(float))
            {
                return GetModifiedZScoresFloat(data, _medians, _mads, GetColumnsToProcess(numColumns));
            }
        }

        // Modified Z-score = Phi^-1(3/4) * (x - median) / MAD on processed columns with MAD > 0, otherwise 0.
        var mad = Tensor<T>.FromVector(_mads);
        var positive = Engine.TensorGreaterThan(mad, NumOps.Zero);
        var scored = Engine.TensorMultiply(
            ScalerTensorOps.ColumnMask<T>(numColumns, GetColumnsToProcess(numColumns)), positive);
        var safeMad = Engine.TensorWhere(positive, mad, PreprocessingTensorOps.Filled(mad.Shape.ToArray(), NumOps.One));
        var centered = Engine.TensorSubtract(Tensor<T>.FromMatrix(data), ScalerTensorOps.BroadcastRow(_medians, numRows));
        var z = Engine.TensorMultiplyScalar(
            Engine.TensorDivide(centered, ScalerTensorOps.BroadcastRow(safeMad, numRows)),
            NumOps.FromDouble(ModifiedZScoreConstant));
        return Engine.TensorWhere(
            ScalerTensorOps.BroadcastRow(scored, numRows), z, new Tensor<T>(new[] { numRows, numColumns })).ToMatrix();
    }

    /// <summary>
    /// Gets a boolean mask indicating which values are outliers.
    /// </summary>
    /// <param name="data">The data to check for outliers.</param>
    /// <returns>A 2D boolean array where true indicates an outlier.</returns>
    public bool[,] GetOutlierMask(Matrix<T> data)
    {
        if (_lowerBounds is null || _upperBounds is null)
        {
            throw new InvalidOperationException("MADClipper has not been fitted.");
        }

        ScalerTensorOps.EnsureColumnCount(data, _lowerBounds.Length);
        int numRows = data.Rows;
        int numColumns = data.Columns;
        if (numRows == 0 || numColumns == 0)
        {
            return new bool[numRows, numColumns];
        }

        if (Engine.GetType() == typeof(CpuEngine) && !GraphMode.IsActive && GradientTape<T>.Current is null)
        {
            if (typeof(T) == typeof(double))
            {
                return GetOutlierMaskDouble(data, _lowerBounds, _upperBounds, GetColumnsToProcess(numColumns));
            }
            if (typeof(T) == typeof(float))
            {
                return GetOutlierMaskFloat(data, _lowerBounds, _upperBounds, GetColumnsToProcess(numColumns));
            }
        }

        var outside = ScalerTensorOps.OutsideMask(Tensor<T>.FromMatrix(data), _lowerBounds, _upperBounds);
        var mask = ScalerTensorOps.ColumnMask<T>(numColumns, GetColumnsToProcess(numColumns));
        return ScalerTensorOps.ToBoolMatrix(Engine.TensorMultiply(outside, ScalerTensorOps.BroadcastRow(mask, numRows)));
    }

    private void FitCoreDouble(Matrix<T> data, int[] selectedCols)
    {
        int rows = data.Rows;
        int cols = data.Columns;
        var medVec = new Vector<T>(cols);
        var madVec = new Vector<T>(cols);
        var lowVec = new Vector<T>(cols);
        var highVec = new Vector<T>(cols);
        ref double mDst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(medVec.AsWritableSpan()));
        ref double dDst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(madVec.AsWritableSpan()));
        ref double lDst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(lowVec.AsWritableSpan()));
        ref double uDst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(highVec.AsWritableSpan()));
        for (int c = 0; c < cols; c++)
        {
            Unsafe.Add(ref mDst, c) = 0.0;
            Unsafe.Add(ref dDst, c) = 1.0;
            Unsafe.Add(ref lDst, c) = double.MinValue;
            Unsafe.Add(ref uDst, c) = double.MaxValue;
        }

        double scale = _threshold * MADScaleFactor;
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
                    Unsafe.Add(ref mDst, col) = double.NaN;
                    Unsafe.Add(ref dDst, col) = double.NaN;
                    continue;
                }

                Array.Sort(buf, 0, count);
                double med = LinearMedianDouble(buf, count);
                for (int k = 0; k < count; k++)
                {
                    buf[k] = Math.Abs(buf[k] - med);
                }
                Array.Sort(buf, 0, count);
                double mad = LinearMedianDouble(buf, count);

                Unsafe.Add(ref mDst, col) = med;
                Unsafe.Add(ref dDst, col) = mad;
                if (mad > 0.0)
                {
                    double spread = mad * scale;
                    Unsafe.Add(ref lDst, col) = med - spread;
                    Unsafe.Add(ref uDst, col) = med + spread;
                }
            }
        }
        finally
        {
            ArrayPool<double>.Shared.Return(buf);
        }

        _medians = medVec;
        _mads = madVec;
        _lowerBounds = lowVec;
        _upperBounds = highVec;
    }

    private void FitCoreFloat(Matrix<T> data, int[] selectedCols)
    {
        int rows = data.Rows;
        int cols = data.Columns;
        var medVec = new Vector<T>(cols);
        var madVec = new Vector<T>(cols);
        var lowVec = new Vector<T>(cols);
        var highVec = new Vector<T>(cols);
        ref float mDst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(medVec.AsWritableSpan()));
        ref float dDst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(madVec.AsWritableSpan()));
        ref float lDst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(lowVec.AsWritableSpan()));
        ref float uDst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(highVec.AsWritableSpan()));
        for (int c = 0; c < cols; c++)
        {
            Unsafe.Add(ref mDst, c) = 0f;
            Unsafe.Add(ref dDst, c) = 1f;
            Unsafe.Add(ref lDst, c) = float.MinValue;
            Unsafe.Add(ref uDst, c) = float.MaxValue;
        }

        float scale = (float)(_threshold * MADScaleFactor);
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
                    Unsafe.Add(ref mDst, col) = float.NaN;
                    Unsafe.Add(ref dDst, col) = float.NaN;
                    continue;
                }

                Array.Sort(buf, 0, count);
                float med = LinearMedianFloat(buf, count);
                for (int k = 0; k < count; k++)
                {
                    buf[k] = Math.Abs(buf[k] - med);
                }
                Array.Sort(buf, 0, count);
                float mad = LinearMedianFloat(buf, count);

                Unsafe.Add(ref mDst, col) = med;
                Unsafe.Add(ref dDst, col) = mad;
                if (mad > 0f)
                {
                    float spread = mad * scale;
                    Unsafe.Add(ref lDst, col) = med - spread;
                    Unsafe.Add(ref uDst, col) = med + spread;
                }
            }
        }
        finally
        {
            ArrayPool<float>.Shared.Return(buf);
        }

        _medians = medVec;
        _mads = madVec;
        _lowerBounds = lowVec;
        _upperBounds = highVec;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static double LinearMedianDouble(double[] sorted, int count)
    {
        int mid = count >> 1;
        // Weighted endpoints as in the reference TensorNanQuantile: the sum form overflows for two MaxValue entries.
        return (count & 1) == 1 ? sorted[mid] : 0.5 * sorted[mid - 1] + 0.5 * sorted[mid];
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static float LinearMedianFloat(float[] sorted, int count)
    {
        int mid = count >> 1;
        // Evaluated in double and narrowed once, as the reference TensorNanQuantile does (no float overflow).
        return (count & 1) == 1 ? sorted[mid] : (float)(0.5 * sorted[mid - 1] + 0.5 * (double)sorted[mid]);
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

    private static Matrix<T> GetModifiedZScoresDouble(Matrix<T> data, Vector<T> medVec, Vector<T> madVec, int[] selectedCols)
    {
        int rows = data.Rows;
        int cols = data.Columns;
        var result = new Matrix<T>(rows, cols);
        bool[] active = ArrayPool<bool>.Shared.Rent(cols);
        try
        {
            Array.Clear(active, 0, cols);
            ref double mRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(medVec.AsSpan()));
            ref double dRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(madVec.AsSpan()));
            for (int i = 0; i < selectedCols.Length; i++)
            {
                int col = selectedCols[i];
                if (Unsafe.Add(ref dRef, col) > 0.0) active[col] = true;
            }

            ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(data.AsSpan()));
            ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
            for (int r = 0; r < rows; r++)
            {
                int rowOff = r * cols;
                for (int c = 0; c < cols; c++)
                {
                    Unsafe.Add(ref dst, rowOff + c) = active[c]
                        ? (Unsafe.Add(ref src, rowOff + c) - Unsafe.Add(ref mRef, c)) / Unsafe.Add(ref dRef, c) * ModifiedZScoreConstant
                        : 0.0;
                }
            }
        }
        finally
        {
            ArrayPool<bool>.Shared.Return(active);
        }
        return result;
    }

    private static Matrix<T> GetModifiedZScoresFloat(Matrix<T> data, Vector<T> medVec, Vector<T> madVec, int[] selectedCols)
    {
        int rows = data.Rows;
        int cols = data.Columns;
        var result = new Matrix<T>(rows, cols);
        bool[] active = ArrayPool<bool>.Shared.Rent(cols);
        try
        {
            Array.Clear(active, 0, cols);
            ref float mRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(medVec.AsSpan()));
            ref float dRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(madVec.AsSpan()));
            for (int i = 0; i < selectedCols.Length; i++)
            {
                int col = selectedCols[i];
                if (Unsafe.Add(ref dRef, col) > 0f) active[col] = true;
            }

            float k = (float)ModifiedZScoreConstant;
            ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(data.AsSpan()));
            ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
            for (int r = 0; r < rows; r++)
            {
                int rowOff = r * cols;
                for (int c = 0; c < cols; c++)
                {
                    Unsafe.Add(ref dst, rowOff + c) = active[c]
                        ? (Unsafe.Add(ref src, rowOff + c) - Unsafe.Add(ref mRef, c)) / Unsafe.Add(ref dRef, c) * k
                        : 0f;
                }
            }
        }
        finally
        {
            ArrayPool<bool>.Shared.Return(active);
        }
        return result;
    }

    private static bool[,] GetOutlierMaskDouble(Matrix<T> data, Vector<T> lowVec, Vector<T> highVec, int[] selectedCols)
    {
        int rows = data.Rows;
        int cols = data.Columns;
        var result = new bool[rows, cols];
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
            ref double lRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(lowVec.AsSpan()));
            ref double uRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(highVec.AsSpan()));
            for (int r = 0; r < rows; r++)
            {
                int rowOff = r * cols;
                for (int c = 0; c < cols; c++)
                {
                    if (selected is not null && !selected[c]) continue;
                    double v = Unsafe.Add(ref src, rowOff + c);
                    result[r, c] = v < Unsafe.Add(ref lRef, c) || v > Unsafe.Add(ref uRef, c);
                }
            }
        }
        finally
        {
            if (selected is not null) ArrayPool<bool>.Shared.Return(selected);
        }
        return result;
    }

    private static bool[,] GetOutlierMaskFloat(Matrix<T> data, Vector<T> lowVec, Vector<T> highVec, int[] selectedCols)
    {
        int rows = data.Rows;
        int cols = data.Columns;
        var result = new bool[rows, cols];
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
            ref float lRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(lowVec.AsSpan()));
            ref float uRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(highVec.AsSpan()));
            for (int r = 0; r < rows; r++)
            {
                int rowOff = r * cols;
                for (int c = 0; c < cols; c++)
                {
                    if (selected is not null && !selected[c]) continue;
                    float v = Unsafe.Add(ref src, rowOff + c);
                    result[r, c] = v < Unsafe.Add(ref lRef, c) || v > Unsafe.Add(ref uRef, c);
                }
            }
        }
        finally
        {
            if (selected is not null) ArrayPool<bool>.Shared.Return(selected);
        }
        return result;
    }
}
